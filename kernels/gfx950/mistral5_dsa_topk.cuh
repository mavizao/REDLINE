/**
 * @file mistral5_dsa_topk.cuh
 * @brief Top-K do indexador DSA: um lançamento por linha inteira ou dois, com a linha em fatias.
 *
 * Um workgroup de 1024 threads guarda as chaves da linha inteira, ou de uma fatia dela, em registradores (até 64 por thread) e acha o pivô exato
 * por histogramas de 2048 faixas sobre o intervalo real das chaves, que se estreita a cada nível. Linhas maiores são divididas em fatias contíguas; cada fatia
 * emite as suas `topk` melhores em ordem de índice, e o mesmo kernel escolhe entre as candidatas.
 * @llmdoc Maiores pontuações, empate pelo menor índice, saída em ordem crescente de índice, NaN no topo.
 */
#pragma once

/// Todos os bits ligados quando `a < b` (valores pequenos), sem ocupar um par de SGPRs com a máscara da comparação.
__device__ __forceinline__ uint32_t mascara_menor(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>(static_cast<int32_t>(a - b) >> 31);
}

/// Soma inclusiva dentro da wave64 por DPP e `readlane` (zero `ds_bpermute`); `total` recebe a soma da wave.
__device__ __forceinline__ uint32_t soma_prefixo_wave64(uint32_t v, uint32_t& total) {
    v += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x111, 0xF, 0xF, true));
    v += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x112, 0xF, 0xF, true));
    v += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x114, 0xF, 0xF, true));
    v += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x118, 0xF, 0xF, true));
    const uint32_t r0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 15));
    const uint32_t r1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 31));
    const uint32_t r2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 47));
    const uint32_t r3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 63));
    const uint32_t lane = threadIdx.x & 63u;
    v += (r0 & mascara_menor(15u, lane)) + (r1 & mascara_menor(31u, lane)) + (r2 & mascara_menor(47u, lane));
    total = r0 + r1 + r2 + r3;
    asm volatile("" : "+v"(v));  // fecha aqui a vida dos quatro SGPRs de `readlane`
    return v;
}

/// Máximo sem sinal da wave64 (o mínimo sai de `~max(~v)`).
__device__ __forceinline__ uint32_t maximo_u32_wave64(uint32_t v) {
    auto mx = [](uint32_t a, uint32_t b) { return a > b ? a : b; };
    v = mx(v, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x111, 0xF, 0xF, false)));
    v = mx(v, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x112, 0xF, 0xF, false)));
    v = mx(v, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x114, 0xF, 0xF, false)));
    v = mx(v, static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x118, 0xF, 0xF, false)));
    const uint32_t r0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 15));
    const uint32_t r1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 31));
    const uint32_t r2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 47));
    const uint32_t r3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 63));
    return mx(mx(r0, r1), mx(r2, r3));
}

/// Quatro valores de 32 bits a partir de qualquer endereço múltiplo de 4 bytes, que é o que a carga de 16 bytes da placa exige.
typedef uint32_t QuadSolto __attribute__((ext_vector_type(4), aligned(4)));

/// Papel do lançamento: linha inteira, uma fatia dela (emite chave e índice) ou junção das fatias (lê chave e índice).
enum : int { kTopkLinha = 0, kTopkFatia = 1, kTopkJuncao = 2 };

/**
 * @brief Top-K exato de uma linha, ou de uma fatia dela, por workgroup.
 *
 * @tparam NB Blocos de 4096 posições por token (`1..16`); cada thread segura `4 * NB` chaves.
 * @tparam Papel `kTopkLinha`, `kTopkFatia` ou `kTopkJuncao`.
 * @param entrada Pontuações `[M, n_linha]` FP32 ou, na junção, chaves `[M, n_linha]` uint32.
 * @param entrada_idx Índices `[M, n_linha]` das candidatas (só na junção).
 * @param saida_chave Chaves `[M, n_fatias, topk]` das candidatas (só na fatia).
 * @param saida_idx Índices `[M, topk]`, ou `[M, n_fatias, topk]` na fatia, em ordem crescente.
 * @param n_linha Posições por linha, com qualquer valor a partir de `topk`.
 * @param topk Quantidade selecionada.
 * @param passo Posições por fatia, múltiplo de 4 (`n_linha` quando não há fatias).
 * @param n_fatias Fatias por linha.
 * @llmdoc 8,3 KiB de LDS, uma ida à memória na entrada, zero `ds_bpermute`, zero spill. Quando a fatia não é múltipla de 4, a
 *         última leitura recua para terminar no fim dela, e as posições repetidas são ignoradas: nada é lido fora da fatia.
 */
template <int NB, int Papel>
__launch_bounds__(1024, 1)
__global__ void kernel_m5_dsa_topk_f32(
    const uint32_t* __restrict__ entrada,
    const int32_t* __restrict__ entrada_idx,
    uint32_t* __restrict__ saida_chave,
    int32_t* __restrict__ saida_idx,
    int n_linha,
    int topk,
    int passo,
    int n_fatias
) {
    constexpr uint32_t kFaixas = 2048u;
    constexpr uint32_t kZero = 0x80000000u;  // chave de +0.0f, comum depois da ReLU do indexador
    constexpr uint32_t kNinf = 0x007FFFFFu;  // chave de -INF, usada nas posições além da sequência
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 6;
    const uint32_t lane = tid & 63u;
    const int ini_fatia = static_cast<int>(blockIdx.y) * passo;
    const uint32_t n = static_cast<uint32_t>((n_linha - ini_fatia < passo) ? n_linha - ini_fatia : passo);
    const int64_t ini = static_cast<int64_t>(blockIdx.x) * n_linha + ini_fatia;
    // Primeira posição lida pelo quarteto `q`: quem passaria do fim da fatia recua até ele.
    auto ini_quarteto = [&](uint32_t q) __attribute__((always_inline)) -> uint32_t { return min(q * 4u, n - 4u); };
    const int64_t ini_saida = (static_cast<int64_t>(blockIdx.x) * n_fatias + blockIdx.y) * topk;
    int32_t* saida = saida_idx + ini_saida;
    uint32_t* chaves = saida_chave + ini_saida;

    __shared__ uint32_t lds_hist[kFaixas];
    __shared__ uint32_t lds_onda[2][16];
    __shared__ uint32_t lds_piv[2];
    __shared__ uint32_t lds_bloco[NB][16];

    uint4 v[NB];
    int4 vi[Papel == kTopkJuncao ? NB : 1];
    #pragma unroll
    for (int j = 0; j < NB; ++j) {
        const uint32_t p = static_cast<uint32_t>(j) * 1024u + tid;
        const int64_t e = ini + ini_quarteto(p);
        const QuadSolto a = *reinterpret_cast<const QuadSolto*>(entrada + e);
        v[j] = make_uint4(a.x, a.y, a.z, a.w);
        if (Papel == kTopkJuncao) {
            const QuadSolto b = *reinterpret_cast<const QuadSolto*>(entrada_idx + e);
            vi[j] = make_int4(static_cast<int>(b.x), static_cast<int>(b.y), static_cast<int>(b.z), static_cast<int>(b.w));
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    // Posição inexistente recebe a chave 0, que nenhuma pontuação produz e que fica abaixo de -INF.
    uint32_t k[NB][4];
    uint32_t mx = 0u, mn = 0u;
    uint32_t n_extremos = 0u;  // quantas são -INF (16 bits baixos) e quantas passam de zero (16 bits altos)
    uint32_t n_zero = 0u;
    #pragma unroll
    for (int j = 0; j < NB; ++j) {
        const uint32_t p = static_cast<uint32_t>(j) * 1024u + tid;
        const uint32_t repetidas = p * 4u - ini_quarteto(p);  // posições de quartetos anteriores; 4 ou mais além do fim da fatia
        const uint32_t c[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lida = (Papel == kTopkJuncao) ? c[i] : f32_para_chave_topk(__uint_as_float(c[i]));
            const uint32_t ch = lida & mascara_menor(repetidas, static_cast<uint32_t>(i) + 1u);  // sem máscara de comparação em SGPR
            k[j][i] = ch;
            const bool finita = ch > kNinf;
            n_extremos += (ch == kNinf) ? 1u : 0u;
            n_extremos += (ch > kZero) ? 0x10000u : 0u;
            n_zero += (ch == kZero) ? 1u : 0u;
            mx = (ch > mx) ? ch : mx;
            const uint32_t inv = finita ? ~ch : 0u;
            mn = (inv > mn) ? inv : mn;
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    uint32_t tot_extremos, tot_zero;
    soma_prefixo_wave64(n_extremos, tot_extremos);
    soma_prefixo_wave64(n_zero, tot_zero);
    mx = maximo_u32_wave64(mx);
    mn = maximo_u32_wave64(mn);
    if (lane == 0u) {
        lds_onda[0][wid] = mx;
        lds_onda[1][wid] = mn;
        lds_hist[wid] = tot_extremos;
        lds_hist[wid + 16u] = tot_zero;
    }
    __syncthreads();
    uint32_t hi = 0u, lo_inv = 0u, infinitas = 0u, positivas = 0u, zeros_tot = 0u;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        const uint32_t a = lds_onda[0][w], b = lds_onda[1][w];
        hi = (a > hi) ? a : hi;
        lo_inv = (b > lo_inv) ? b : lo_inv;
        infinitas += lds_hist[w] & 0xFFFFu;  // separadas aqui: a soma do grupo chega a 65.536 e não cabe em 16 bits
        positivas += lds_hist[w] >> 16;
        zeros_tot += lds_hist[w + 16];
    }
    __syncthreads();

    uint32_t piv, n_iguais;
    const uint32_t alvo = static_cast<uint32_t>(topk);
    const uint32_t validas = n - infinitas;
    if (validas <= alvo) {
        piv = kNinf;
        n_iguais = alvo - validas;
    } else if (positivas <= alvo && alvo <= positivas + zeros_tot) {
        // O corte cai nos zeros que a ReLU do indexador deixa: não há o que procurar.
        piv = kZero;
        n_iguais = alvo - positivas;
    } else {
        uint32_t lo = ~lo_inv;
        uint32_t falta = alvo;
        #pragma unroll 1
        for (;;) {
            const uint32_t faixa = hi - lo;
            const uint32_t bits = faixa ? (32u - static_cast<uint32_t>(__clz(static_cast<int>(faixa)))) : 0u;
            const uint32_t desl = (bits > 11u) ? (bits - 11u) : 0u;
            lds_hist[tid] = 0u;
            lds_hist[tid + 1024u] = 0u;
            __syncthreads();
            uint32_t zeros = 0u;
            uint32_t zero = kZero;
            asm volatile("" : "+s"(zero));  // mantém as comparações dentro do laço; fora dele seriam 32 pares de SGPRs vivos
            #pragma unroll
            for (int j = 0; j < NB; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t ch = k[j][i];
                    if (ch == zero) ++zeros;
                    else if (ch - lo <= faixa) atomicAdd(&lds_hist[(ch - lo) >> desl], 1u);
                }
            }
            if (zeros && kZero - lo <= faixa) atomicAdd(&lds_hist[(kZero - lo) >> desl], zeros);
            __syncthreads();

            // Soma das faixas da mais alta para a mais baixa: a thread `t` cuida de `2047 - 2t` e `2046 - 2t`.
            const uint32_t f1 = 2047u - 2u * tid;
            const uint32_t h1 = lds_hist[f1];
            const uint32_t h0 = lds_hist[f1 - 1u];
            uint32_t tot;
            uint32_t ate = soma_prefixo_wave64(h1 + h0, tot);
            if (lane == 0u) lds_onda[0][wid] = tot;
            __syncthreads();
            #pragma unroll
            for (uint32_t w = 0u; w < 15u; ++w) {
                ate += lds_onda[0][w] & mascara_menor(w, wid);
            }
            const uint32_t antes = ate - h1 - h0;
            if (antes < falta && falta <= ate) {
                const bool alta = falta <= antes + h1;
                lds_piv[0] = alta ? f1 : f1 - 1u;
                lds_piv[1] = alta ? antes : antes + h1;
            }
            __syncthreads();
            const uint32_t f = lds_piv[0];
            const uint32_t acima = lds_piv[1];
            const uint32_t cont = lds_hist[f];
            __syncthreads();
            const uint32_t base = lo + (f << desl);
            falta -= acima;
            if (falta == cont) {
                piv = base - 1u;
                n_iguais = 0u;
                break;
            }
            if (desl == 0u) {
                piv = base;
                n_iguais = falta;
                break;
            }
            const uint32_t largura = 1u << desl;
            if (hi - base >= largura) hi = base + largura - 1u;
            lo = base;
        }
    }

    // Marcas da thread, oito blocos por palavra: o bit `4 (j % 8) + i` da palavra `j / 8` é o elemento `i` do bloco `j`.
    constexpr int kPalavras = (NB + 7) / 8;
    auto marcar = [&](bool iguais, uint32_t (&m)[kPalavras]) __attribute__((always_inline)) {
        #pragma unroll
        for (int q = 0; q < kPalavras; ++q) m[q] = 0u;
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t b = 1u << (4 * (j & 7) + i);
                m[j >> 3] |= (iguais ? (k[j][i] == piv) : (k[j][i] > piv)) ? b : 0u;
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    };
    // Quantas marcas vêm antes das desta thread, na ordem do índice (bloco, thread, componente).
    uint32_t antes_de[NB];
    auto ordenar = [&](const uint32_t (&m)[kPalavras]) __attribute__((always_inline)) {
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            uint32_t tot;
            const uint32_t meu = static_cast<uint32_t>(__popc((m[j >> 3] >> (4 * (j & 7))) & 15u));
            antes_de[j] = soma_prefixo_wave64(meu, tot) - meu;
            if (lane == 0u) lds_bloco[j][wid] = tot;
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
        uint32_t acc = 0u;
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            antes_de[j] += acc;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                const uint32_t s = lds_bloco[j][w];
                antes_de[j] += s & mascara_menor(w, wid);
                acc += s;
            }
            asm volatile("" : "+v"(antes_de[j]));
        }
        __syncthreads();
    };

    uint32_t sel[kPalavras];
    marcar(false, sel);
    if (n_iguais) {
        uint32_t ig[kPalavras];
        marcar(true, ig);
        ordenar(ig);
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            const uint32_t livres = (antes_de[j] < n_iguais) ? n_iguais - antes_de[j] : 0u;
            uint32_t m = (ig[j >> 3] >> (4 * (j & 7))) & 15u;
            // Fica com as `livres` primeiras marcas do bloco.
            while (static_cast<uint32_t>(__popc(m)) > livres) m &= ~(1u << (31 - __clz(static_cast<int>(m))));
            sel[j >> 3] |= m << (4 * (j & 7));
        }
    }
    ordenar(sel);
    uint32_t tid_emissao = tid;
    asm volatile("" : "+v"(tid_emissao));  // calcula a posição só aqui; antes disso ela ocuparia um registrador durante a busca
    #pragma unroll
    for (int j = 0; j < NB; ++j) {
        const int32_t p = ini_fatia + static_cast<int32_t>(ini_quarteto(static_cast<uint32_t>(j) * 1024u + tid_emissao));
        const int32_t ci[4] = {vi[Papel == kTopkJuncao ? j : 0].x, vi[Papel == kTopkJuncao ? j : 0].y,
                               vi[Papel == kTopkJuncao ? j : 0].z, vi[Papel == kTopkJuncao ? j : 0].w};
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            asm volatile("" : "+v"(sel[j >> 3]));  // impede que as 32 comparações subam juntas e esgotem os SGPRs
            const uint32_t m = (sel[j >> 3] >> (4 * (j & 7))) & 15u;
            if (m & (1u << i)) {
                const uint32_t o = antes_de[j] + static_cast<uint32_t>(__popc(m & ((1u << i) - 1u)));
                saida[o] = (Papel == kTopkJuncao) ? ci[i] : p + static_cast<int32_t>(i);
                if (Papel == kTopkFatia) chaves[o] = k[j][i];
            }
        }
        __builtin_amdgcn_sched_barrier(0);  // um bloco por vez: as chaves da fatia seguem vivas e não sobra registrador
    }
}

/// Lança um papel do Top-K com o menor número de blocos que cobre `passo` posições.
template <int Papel>
static int lancar_topk(
    const uint32_t* entrada, const int32_t* entrada_idx, uint32_t* saida_chave, int32_t* saida_idx,
    int M, int n_linha, int topk, int passo, int n_fatias, hipStream_t st
) {
    const int nb = (passo + 4095) / 4096;
    const dim3 grade(M, n_fatias), grupo(1024);
    auto lancar = [&](auto blocos) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(kernel_m5_dsa_topk_f32<decltype(blocos)::value, Papel>), grade, grupo, 0, st,
                           entrada, entrada_idx, saida_chave, saida_idx, n_linha, topk, passo, n_fatias);
    };
    if (nb <= 1) lancar(std::integral_constant<int, 1>{});
    else if (nb <= 2) lancar(std::integral_constant<int, 2>{});
    else if (nb <= 4) lancar(std::integral_constant<int, 4>{});
    else if (nb <= 6) lancar(std::integral_constant<int, 6>{});
    else if (nb <= 8) lancar(std::integral_constant<int, 8>{});
    else if (Papel == kTopkFatia && nb <= 16) lancar(std::integral_constant<int, Papel == kTopkFatia ? 16 : 8>{});
    else return -1;
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Top-K por linha: um lançamento com `n_fatias == 1` (até 32.768 posições) e dois com 2 a 16 fatias (até 1.048.576).
 *
 * @param scores Pontuações `[M, n_linha]` FP32, com `n_linha` de `max(topk, 4)` a 1.048.576.
 * @param cand_chave Rascunho `[M, n_fatias * topk]` de 32 bits (só com fatias).
 * @param cand_idx Rascunho `[M, n_fatias * topk]` int32 (só com fatias).
 * @param topk_idx Saída `[M, topk]` int32 em ordem crescente de índice.
 * @return Código `hipError_t`; `-1`, sem lançar nada, com parâmetro inválido ou fatia maior que o kernel comporta.
 */
extern "C" int mk_m5_dsa_topk_f32(
    const void* scores, void* cand_chave, void* cand_idx, void* topk_idx, int M, int n_linha, int topk, int n_fatias, void* stream
) {
    if (!scores || !topk_idx || M < 1 || topk < 1 || topk > n_linha || n_linha < 4 || n_fatias < 1 || n_fatias > 16) return -1;
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const uint32_t* e = static_cast<const uint32_t*>(scores);
    int32_t* o = static_cast<int32_t*>(topk_idx);
    if (n_fatias == 1) return lancar_topk<kTopkLinha>(e, nullptr, nullptr, o, M, n_linha, topk, n_linha, 1, st);
    const int passo = ((n_linha + n_fatias - 1) / n_fatias + 3) & ~3;
    const int ultima = n_linha - passo * (n_fatias - 1);
    if (!cand_chave || !cand_idx || ultima < topk || ultima < 4) return -1;  // toda fatia entrega `topk` candidatas
    uint32_t* cc = static_cast<uint32_t*>(cand_chave);
    int32_t* ci = static_cast<int32_t*>(cand_idx);
    const int rc = lancar_topk<kTopkFatia>(e, nullptr, cc, ci, M, n_linha, topk, passo, n_fatias, st);
    if (rc) return rc;
    return lancar_topk<kTopkJuncao>(cc, ci, nullptr, o, M, n_fatias * topk, topk, n_fatias * topk, 1, st);
}
