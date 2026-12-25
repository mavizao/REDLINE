/**
 * @file mistral5_dsa_topk.cuh
 * @brief Top-K exato (`0-ULP`) do indexador DSA com recorte dinâmico por `seq_lens`, até `32` fatias adaptativas e junção em árvore 2-níveis.
 *
 * Um workgroup de 1024 threads guarda as chaves da linha inteira, ou de uma fatia dela, em registradores (até 64 por thread)
 * e acha o pivô exato por histogramas de 2048 faixas sobre o intervalo real das chaves, que se estreita a cada nível.
 * Linhas maiores são divididas em `2..32` fatias contíguas; cada fatia emite as suas `topk` melhores em ordem crescente de índice,
 * e o mesmo kernel nos papéis de junção intermediária (`kTopkJuncaoFatia`) e junção final (`kTopkJuncao`) escolhe entre as candidatas
 * (com árvore `nf -> 4 -> 1` em `mk_m5_dsa_topk_seq_arvore_f32` quando `M <= 8`, `nf >= 12` e o buffer comporta `nf + 4` fatias).
 * Quando `seq_lens` é fornecido, cada token `m` varre estritamente `[0, min(n_linha, seq_lens[m]))`, preservando `0-ULP`
 * 100% bit-exato inclusive em lotes mistos onde alguma vaga tem `seq_lens[m] <= topk`.
 *
 * @package kernels.gfx950.mistral5_dsa_topk
 * @llmdoc Maiores pontuações, empate pelo menor índice, saída em ordem crescente de índice, NaN no topo (D-R32-1).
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

/// Papel do lançamento: linha inteira, fatia da linha, junção final ou sub-fatia intermediária de junção em árvore.
enum : int { kTopkLinha = 0, kTopkFatia = 1, kTopkJuncao = 2, kTopkJuncaoFatia = 3 };

/**
 * @brief Top-K exato de uma linha, fatia ou etapa de junção por workgroup (`1..32` fatias, com `seq_lens` dinâmico opcional).
 *
 * @tparam NB Blocos de 4096 posições por token (`1..16`); cada thread segura `4 * NB` chaves.
 * @tparam Papel `kTopkLinha`, `kTopkFatia`, `kTopkJuncao` ou `kTopkJuncaoFatia`.
 * @param entrada Pontuações `[M, n_linha]` FP32 ou, nas junções, chaves `[M, n_linha]` uint32.
 * @param entrada_idx Índices `[M, n_linha]` das candidatas (lidos sob demanda no epílogo das junções).
 * @param seq_lens Comprimentos causais por token `[M]` int32 (`nullptr` = usa a linha inteira `n_cols_orig`).
 * @param saida_chave Chaves `[M, n_fatias, topk]` das candidatas (em `kTopkFatia` e `kTopkJuncaoFatia`).
 * @param saida_idx Índices `[M, topk]`, ou `[M, n_fatias, topk]` em `kTopkFatia`/`kTopkJuncaoFatia`, em ordem crescente.
 * @param n_linha Passo entre linhas de `entrada` (`n_cols` em `Linha`/`Fatia`, `n_slots_in * topk` nas junções).
 * @param topk Quantidade selecionada.
 * @param passo Posições máximas por fatia/sub-fatia em `kTopkFatia` e `kTopkJuncaoFatia`, múltiplo de 4.
 * @param n_fatias Fatias deste lançamento (`1` em `Linha`/`Juncao`, `2..32` em `Fatia`, `4` em `JuncaoFatia`).
 * @param n_cols_orig Largura original do bucket `scores` (usada para clampar `seq_lens[m]`).
 * @param n_fatias_orig Número de fatias da Fase 1 sobre `scores` (usado nas junções quando `seq_lens != nullptr`).
 * @llmdoc `8,3 KiB` LDS, `<= 128` VGPRs em todos os `NB = 1..16`, zero `ds_bpermute`, zero spill.
 */
template <int NB, int Papel>
__launch_bounds__(1024, 1)
__global__ void kernel_m5_dsa_topk_f32(
    const uint32_t* __restrict__ entrada,
    const int32_t* __restrict__ entrada_idx,
    const int32_t* __restrict__ seq_lens,
    uint32_t* __restrict__ saida_chave,
    int32_t* __restrict__ saida_idx,
    int n_linha,
    int topk,
    int passo,
    int n_fatias,
    int n_cols_orig,
    int n_fatias_orig
) {
    constexpr bool kLeChaves   = (Papel == kTopkJuncao || Papel == kTopkJuncaoFatia);
    constexpr bool kEmiteFatia = (Papel == kTopkFatia  || Papel == kTopkJuncaoFatia);
    constexpr uint32_t kFaixas = 2048u;
    constexpr uint32_t kZero = 0x80000000u;  // chave de +0.0f, comum depois da ReLU do indexador
    constexpr uint32_t kNinf = 0x007FFFFFu;  // chave de -INF, usada nas posições além da sequência
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 6;
    const uint32_t lane = tid & 63u;
    const int tok       = static_cast<int>(blockIdx.x);

    int ini_fatia = 0;
    uint32_t n = 0u;
    const int64_t ini_saida = (static_cast<int64_t>(tok) * n_fatias + blockIdx.y) * topk;
    int32_t* saida = saida_idx + ini_saida;
    uint32_t* chaves = kEmiteFatia ? (saida_chave + ini_saida) : nullptr;

    int n_real = kLeChaves ? n_cols_orig : n_linha;
    if (seq_lens != nullptr) {
        n_real = seq_lens[tok];
        if (n_real < 0) n_real = 0;
        if (n_real > n_cols_orig) n_real = n_cols_orig;
    }

    // Lote misto com vaga curta (n_real <= topk): no contrato baseline (-Inf na cauda >= n_real),
    // todas as posições 0..topk-1 vencem estritamente qualquer posição >= topk por valor ou desempate de menor índice!
    if (n_real <= topk) {
        if constexpr (!kEmiteFatia) {
            for (int i = static_cast<int>(tid); i < topk; i += 1024) {
                saida[i] = i;
            }
        }
        return;
    }

    if constexpr (Papel == kTopkLinha) {
        ini_fatia = 0;
        n = static_cast<uint32_t>(n_real);
    } else if constexpr (Papel == kTopkFatia) {
        ini_fatia = static_cast<int>(blockIdx.y) * passo;
        if (ini_fatia >= n_real) {
            if (seq_lens == nullptr) {
                for (uint32_t i = tid; i < static_cast<uint32_t>(topk); i += 1024u) {
                    chaves[i] = 0u;
                    saida[i]  = -1;
                }
            }
            return;
        }
        const int rest = n_real - ini_fatia;
        n = static_cast<uint32_t>((rest < passo) ? rest : passo);
        const int64_t ini_f = static_cast<int64_t>(tok) * n_linha + ini_fatia;
        // Fatia com <= topk itens (ex.: fatia de fronteira causal ou 32 fatias em 49152): copia direto sem histograma!
        if (n <= static_cast<uint32_t>(topk)) {
            for (uint32_t i = tid; i < static_cast<uint32_t>(topk); i += 1024u) {
                if (i < n) {
                    chaves[i] = f32_para_chave_topk(__uint_as_float(entrada[ini_f + i]));
                    saida[i]  = ini_fatia + static_cast<int32_t>(i);
                } else {
                    chaves[i] = 0u;
                    saida[i]  = -1;
                }
            }
            return;
        }
    } else if constexpr (Papel == kTopkJuncaoFatia) {
        ini_fatia = static_cast<int>(blockIdx.y) * passo;
        int n_tot_cand = n_linha;
        if (seq_lens != nullptr) {
            const int passo_f = ((n_cols_orig + n_fatias_orig - 1) / n_fatias_orig + 3) & ~3;
            const int n_fatias_ativas = (n_real + passo_f - 1) / passo_f;
            n_tot_cand = n_fatias_ativas * topk;
        }
        if (ini_fatia >= n_tot_cand) {
            if (seq_lens == nullptr) {
                for (uint32_t i = tid; i < static_cast<uint32_t>(topk); i += 1024u) {
                    chaves[i] = 0u;
                    saida[i]  = -1;
                }
            }
            return;
        }
        const int rest = n_tot_cand - ini_fatia;
        n = static_cast<uint32_t>((rest < passo) ? rest : passo);
        const int64_t ini_f = static_cast<int64_t>(tok) * n_linha + ini_fatia;
        if (n <= static_cast<uint32_t>(topk)) {
            for (uint32_t i = tid; i < static_cast<uint32_t>(topk); i += 1024u) {
                if (i < n) {
                    chaves[i] = entrada[ini_f + i];
                    saida[i]  = entrada_idx[ini_f + i];
                } else {
                    chaves[i] = 0u;
                    saida[i]  = -1;
                }
            }
            return;
        }
    } else {
        // Papel == kTopkJuncao: lê apenas os slots ativos [0 .. n_slots_ativos-1] que cobrem [0, n_real)!
        if (seq_lens == nullptr) {
            n = static_cast<uint32_t>(n_linha);
        } else {
            const int passo_f = ((n_cols_orig + n_fatias_orig - 1) / n_fatias_orig + 3) & ~3;
            const int n_fatias_ativas = (n_real + passo_f - 1) / passo_f;
            const int n_slots_in = n_linha / topk;
            const int f_por_slot = (n_fatias_orig + n_slots_in - 1) / n_slots_in;
            const int n_slots_ativos = (n_fatias_ativas + f_por_slot - 1) / f_por_slot;
            n = static_cast<uint32_t>(n_slots_ativos * topk);
            if (n <= static_cast<uint32_t>(topk)) {
                const int64_t ini_j = static_cast<int64_t>(tok) * n_linha;
                for (uint32_t i = tid; i < static_cast<uint32_t>(topk); i += 1024u) {
                    saida[i] = entrada_idx[ini_j + i];
                }
                return;
            }
        }
    }

    const int64_t ini = static_cast<int64_t>(tok) * n_linha + ini_fatia;
    const uint32_t recuo_lim = (n >= 4u) ? (n - 4u) : 0u;
    // Primeira posição lida pelo quarteto `q`: quem passaria do fim da fatia recua até ele.
    auto ini_quarteto = [&](uint32_t q) __attribute__((always_inline)) -> uint32_t { return min(q * 4u, recuo_lim); };

    __shared__ uint32_t lds_hist[kFaixas];
    __shared__ uint32_t lds_onda[2][16];
    __shared__ uint32_t lds_piv[2];
    __shared__ uint32_t lds_bloco[NB][16];

    uint4 v[NB];
    if (n >= 4u) {
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            const uint32_t p = static_cast<uint32_t>(j) * 1024u + tid;
            const int64_t e = ini + ini_quarteto(p);
            const QuadSolto a = *reinterpret_cast<const QuadSolto*>(entrada + e);
            v[j] = make_uint4(a.x, a.y, a.z, a.w);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            const uint32_t b0 = (static_cast<uint32_t>(j) * 1024u + tid) * 4u;
            v[j] = make_uint4(
                (b0 + 0u < n) ? entrada[ini + b0 + 0u] : 0u,
                (b0 + 1u < n) ? entrada[ini + b0 + 1u] : 0u,
                (b0 + 2u < n) ? entrada[ini + b0 + 2u] : 0u,
                (b0 + 3u < n) ? entrada[ini + b0 + 3u] : 0u
            );
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    // Posição inexistente recebe a chave 0, que nenhuma pontuação produz e que fica abaixo de -INF.
    uint32_t k[NB][4];
    uint32_t mx = 0u, mn = 0u;
    uint32_t n_extremos = 0u;  // quantas são finitas/NaN > -INF (16 bits baixos) e quantas passam de zero (16 bits altos)
    uint32_t n_zero = 0u;
    #pragma unroll
    for (int j = 0; j < NB; ++j) {
        const uint32_t p = static_cast<uint32_t>(j) * 1024u + tid;
        const uint32_t repetidas = (n >= 4u) ? (p * 4u - ini_quarteto(p)) : 0u;
        const uint32_t c[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t pos_el = p * 4u + static_cast<uint32_t>(i);
            const uint32_t lida = kLeChaves ? c[i] : f32_para_chave_topk(__uint_as_float(c[i]));
            const uint32_t masc = (n >= 4u)
                ? mascara_menor(repetidas, static_cast<uint32_t>(i) + 1u)
                : mascara_menor(pos_el, n);
            const uint32_t ch = lida & masc;
            k[j][i] = ch;
            const bool finita = ch > kNinf;
            n_extremos += finita ? 1u : 0u;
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
    uint32_t hi = 0u, lo_inv = 0u, validas = 0u, positivas = 0u, zeros_tot = 0u;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        const uint32_t a = lds_onda[0][w], b = lds_onda[1][w];
        hi = (a > hi) ? a : hi;
        lo_inv = (b > lo_inv) ? b : lo_inv;
        validas += lds_hist[w] & 0xFFFFu;  // <= 4096 por wave64, somadas em 32 bits (imune a chaves 0u de fatias curtas!)
        positivas += lds_hist[w] >> 16;
        zeros_tot += lds_hist[w + 16];
    }
    __syncthreads();

    uint32_t piv, n_iguais;
    const uint32_t alvo = static_cast<uint32_t>(topk);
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
        const uint32_t q_idx = static_cast<uint32_t>(j) * 1024u + tid_emissao;
        const uint32_t off_q = (n >= 4u) ? ini_quarteto(q_idx) : (q_idx * 4u);
        const int32_t p = ini_fatia + static_cast<int32_t>(off_q);
        asm volatile("" : "+v"(sel[j >> 3]));  // impede que as comparações subam juntas e esgotem os SGPRs
        const uint32_t m = (sel[j >> 3] >> (4 * (j & 7))) & 15u;
        if (m != 0u) {
            int32_t ci[4] = {0, 0, 0, 0};
            if constexpr (kLeChaves) {
                if (n >= 4u) {
                    const QuadSolto b = *reinterpret_cast<const QuadSolto*>(entrada_idx + ini + off_q);
                    ci[0] = static_cast<int32_t>(b.x);
                    ci[1] = static_cast<int32_t>(b.y);
                    ci[2] = static_cast<int32_t>(b.z);
                    ci[3] = static_cast<int32_t>(b.w);
                } else {
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        ci[u] = (off_q + u < n) ? entrada_idx[ini + off_q + u] : 0;
                    }
                }
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (m & (1u << i)) {
                    const uint32_t o = antes_de[j] + static_cast<uint32_t>(__popc(m & ((1u << i) - 1u)));
                    saida[o] = kLeChaves ? ci[i] : (p + static_cast<int32_t>(i));
                    if constexpr (kEmiteFatia) chaves[o] = k[j][i];
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

/// Lança um papel do Top-K com o menor número de blocos `NB` (`1..16`) que cobre `passo` posições.
template <int Papel>
static int lancar_topk(
    const uint32_t* entrada, const int32_t* entrada_idx, const int32_t* seq_lens,
    uint32_t* saida_chave, int32_t* saida_idx,
    int M, int n_linha, int topk, int passo, int n_fatias, int n_cols_orig, int n_fatias_orig, hipStream_t st
) {
    const int nb = (passo + 4095) / 4096;
    const dim3 grade(M, n_fatias), grupo(1024);
    auto lancar = [&](auto blocos) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(kernel_m5_dsa_topk_f32<decltype(blocos)::value, Papel>), grade, grupo, 0, st,
                           entrada, entrada_idx, seq_lens, saida_chave, saida_idx,
                           n_linha, topk, passo, n_fatias, n_cols_orig, n_fatias_orig);
    };
    if (nb <= 1) lancar(std::integral_constant<int, 1>{});
    else if (nb <= 2) lancar(std::integral_constant<int, 2>{});
    else if (nb <= 4) lancar(std::integral_constant<int, 4>{});
    else if (nb <= 6) lancar(std::integral_constant<int, 6>{});
    else if (nb <= 8) lancar(std::integral_constant<int, 8>{});
    else if (Papel != kTopkLinha && Papel != kTopkJuncaoFatia && nb <= 16) lancar(std::integral_constant<int, 16>{});
    else return -1;
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Escolhe o número ótimo de fatias (`1..32`) para o Top-K DSA visando saturar os 256 CUs da MI350X.
 *
 * Equilibra o paralelismo da Fase 1 (`M * n_fatias` CTAs, `Occ=1` com `1024` threads/CTA) contra o custo da junção
 * (`nf -> 1` quando `max_fatias < 20` ou `nf -> 4 -> 1` quando `max_fatias >= 20` em `M <= 8`), evitando `NB >= 8`
 * na junção single-CTA sem árvore e deixando folga de `4` slots (`nf <= 24` em buffers de `32` fatias) para a junção em árvore.
 *
 * @param M Número de tokens no lote (`>= 1`).
 * @param n_linha Largura do bucket `scores` (`>= topk`).
 * @param topk Quantidade selecionada (`2048`).
 * @param max_fatias Teto permitido pelo buffer de candidatas por linha (`1..32`, ex.: `16` sem árvore ou `32` com árvore).
 * @return Número de fatias recomendado (`1..min(32, max_fatias)`).
 * @llmdoc Pura aritmética O(1) determinística; segura para consulta na montagem de HIP Graphs.
 */
extern "C" int mk_m5_dsa_topk_fatias_otimo(int M, int n_linha, int topk, int max_fatias) {
    if (M < 1 || topk < 1 || n_linha <= topk || max_fatias <= 1) return 1;
    int teto = (max_fatias > 32) ? 32 : max_fatias;
    // Teto estrutural para que a junção comporte `n_fatias * topk <= 65536` (`NB <= 16`)
    const int teto_juncao = 65536 / topk;
    if (teto > teto_juncao) teto = teto_juncao;
    if (teto <= 1) return 1;

    // Piso obrigatório de fatias: NB=8 (32768) em kTopkLinha ou NB=16 (65536) em kTopkFatia
    const int min_f = (n_linha <= 32768) ? 1 : ((n_linha + 65535) / 65536);
    if (min_f > teto) return min_f;

    if (n_linha <= 16384) {
        return (M <= 4 && n_linha >= 8192 && n_linha < 16384 && teto >= 2) ? 2 : 1;
    }
    int alvo_f = 1;
    if (n_linha <= 24576) {
        alvo_f = (M <= 8) ? 8 : 2;
    } else if (n_linha <= 32768) {
        alvo_f = (M <= 16) ? 4 : 2;
    } else if (n_linha <= 65536) {
        alvo_f = (M >= 32 && n_linha >= 57344) ? 4 : 8;
    } else if (n_linha <= 131072) {
        alvo_f = (M <= 8 && teto >= 20) ? 16 : 8;
    } else if (n_linha <= 262144) {
        alvo_f = (M <= 8 && teto >= 28) ? 24 : 16;
    } else {
        alvo_f = (M <= 8 && teto >= 28 && min_f <= 24) ? 24 : ((teto >= 32) ? 32 : 16);
    }
    if (alvo_f < min_f) alvo_f = min_f;
    if (alvo_f > teto)  alvo_f = teto;

    while (alvo_f > 1) {
        const int passo = ((n_linha + alvo_f - 1) / alvo_f + 3) & ~3;
        if (passo >= 4 && passo <= 65536) break;
        --alvo_f;
    }
    return (alvo_f < min_f) ? min_f : alvo_f;
}

/**
 * @brief Top-K exato por linha com limite dinâmico `seq_lens[m]` e junção em árvore 2-níveis (`nf -> 4 -> 1`) quando há folga no buffer.
 *
 * Quando `nf >= 12` (`M <= 8`) ou `nf >= 16 && n_linha >= 262144` (`M <= 16`), e `cap_fatias_buf >= nf + 4`, particiona a redução
 * das `nf` fatias da Fase 1 em `4` sub-fatias paralelas (`kTopkJuncaoFatia`, gravando na região disjunta `cand_* + M * nf * topk`)
 * seguidas de uma junção final compacta `4 -> 1` (`NB = 2`, `8192` elementos em L2), preservando `0-ULP` 100% bit-idêntico em todos
 * os cenários (empates, `NaN`, `-Inf` e lotes mistos com `seq_lens[m] <= topk`).
 *
 * @param scores Pontuações `[M, n_linha]` FP32.
 * @param seq_lens Comprimentos causais `[M]` int32 na GPU (`nullptr` = varre todas as `n_linha` colunas).
 * @param cand_chave Rascunho com capacidade para ao menos `M * cap_fatias_buf * topk` uint32 (quando `nf > 1`).
 * @param cand_idx Rascunho com capacidade para ao menos `M * cap_fatias_buf * topk` int32 (quando `nf > 1`).
 * @param topk_idx Saída `[M, topk]` int32 em ordem estritamente crescente de índice.
 * @param M Número de tokens (`>= 1`).
 * @param n_linha Passo entre linhas de `scores` (`>= max(topk, 4)`).
 * @param topk Quantidade selecionada (`1..32768`, ex.: `2048`).
 * @param n_fatias Fatias por linha (`1..32`, ou `0` para escolha automática ciente de `cap_fatias_buf`).
 * @param cap_fatias_buf Capacidade em fatias por token alocada em `cand_chave` e `cand_idx` (ex.: `32`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros inválidos).
 * @llmdoc Paridade `0-ULP` garantida para qualquer `n_fatias in 1..32`, qualquer `cap_fatias_buf >= nf` e qualquer `seq_lens[m]`.
 */
extern "C" int mk_m5_dsa_topk_seq_arvore_f32(
    const void* scores,
    const void* seq_lens,
    void* cand_chave,
    void* cand_idx,
    void* topk_idx,
    int M,
    int n_linha,
    int topk,
    int n_fatias,
    int cap_fatias_buf,
    void* stream
) {
    if (!scores || !topk_idx || M < 1 || topk < 1 || topk > n_linha || n_linha < 4 ||
        n_fatias < 0 || n_fatias > 32 || cap_fatias_buf < 1) {
        return -1;
    }
    const int teto_auto = (cap_fatias_buf > 32) ? 32 : cap_fatias_buf;
    const int min_f = (n_linha + 65535) / 65536;
    int nf = (n_fatias == 0) ? mk_m5_dsa_topk_fatias_otimo(M, n_linha, topk, teto_auto) : n_fatias;
    const bool usar_arvore = ((M <= 8 && nf >= 12) || (M <= 16 && nf >= 16 && n_linha >= 262144));
    if (n_fatias == 0 && usar_arvore && cap_fatias_buf >= 16 &&
        nf > cap_fatias_buf - 4 && (cap_fatias_buf - 4) >= min_f) {
        nf = cap_fatias_buf - 4;
    }
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const uint32_t* e = static_cast<const uint32_t*>(scores);
    const int32_t* sl = static_cast<const int32_t*>(seq_lens);
    int32_t* o = static_cast<int32_t*>(topk_idx);
    if (nf == 1) {
        return lancar_topk<kTopkLinha>(e, nullptr, sl, nullptr, o, M, n_linha, topk, n_linha, 1, n_linha, 1, st);
    }
    if (cap_fatias_buf < nf) return -1;
    const int passo = ((n_linha + nf - 1) / nf + 3) & ~3;
    if (!cand_chave || !cand_idx || passo < 4 || passo > 65536 || nf * topk > 65536) return -1;
    uint32_t* cc = static_cast<uint32_t*>(cand_chave);
    int32_t* ci = static_cast<int32_t*>(cand_idx);
    const int rc = lancar_topk<kTopkFatia>(e, nullptr, sl, cc, ci, M, n_linha, topk, passo, nf, n_linha, nf, st);
    if (rc) return rc;

    constexpr int kFatiasInterm = 4;
    const int f_por_grupo = (nf + kFatiasInterm - 1) / kFatiasInterm;
    const int passo_interm = f_por_grupo * topk;
    if (usar_arvore && cap_fatias_buf >= nf + kFatiasInterm &&
        passo_interm <= 32768 && kFatiasInterm * topk <= 32768) {
        uint32_t* cc_interm = cc + static_cast<int64_t>(M) * nf * topk;
        int32_t*  ci_interm = ci + static_cast<int64_t>(M) * nf * topk;
        const int rc_int = lancar_topk<kTopkJuncaoFatia>(
            cc, ci, sl, cc_interm, ci_interm,
            M, nf * topk, topk, passo_interm, kFatiasInterm, n_linha, nf, st
        );
        if (rc_int) return rc_int;
        return lancar_topk<kTopkJuncao>(
            cc_interm, ci_interm, sl, nullptr, o,
            M, kFatiasInterm * topk, topk, kFatiasInterm * topk, 1, n_linha, nf, st
        );
    }
    return lancar_topk<kTopkJuncao>(cc, ci, sl, nullptr, o, M, nf * topk, topk, nf * topk, 1, n_linha, nf, st);
}

/**
 * @brief Top-K exato por linha com limite dinâmico `seq_lens[m]` na GPU e suporte de `1` a `32` fatias (ou `0` = auto).
 *
 * Quando `seq_lens != nullptr`, cada token `m` varre apenas `[0, min(n_linha, max(0, seq_lens[m])))`,
 * evitando ler o restante do bucket HIP Graph e tratando lotes mistos onde `seq_lens[m] <= topk` com paridade
 * `0-ULP` 100% bit-idêntica (`[0, 1, ..., topk - 1]`).
 *
 * @param scores Pontuações `[M, n_linha]` FP32.
 * @param seq_lens Comprimentos causais `[M]` int32 na GPU (`nullptr` = varre todas as `n_linha` colunas).
 * @param cand_chave Rascunho `[M, n_fatias * topk]` uint32 (obrigatório quando `n_fatias > 1`).
 * @param cand_idx Rascunho `[M, n_fatias * topk]` int32 (obrigatório quando `n_fatias > 1`).
 * @param topk_idx Saída `[M, topk]` int32 em ordem estritamente crescente de índice.
 * @param M Número de tokens (`>= 1`).
 * @param n_linha Passo entre linhas de `scores` (`>= max(topk, 4)`).
 * @param topk Quantidade selecionada (`1..32768`, ex.: `2048`).
 * @param n_fatias Fatias por linha (`1..32`, ou `0` para escolha automática até `16` fatias).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros inválidos).
 * @llmdoc Paridade `0-ULP` garantida para qualquer `n_fatias in 1..32` e qualquer `seq_lens[m]`.
 */
extern "C" int mk_m5_dsa_topk_seq_f32(
    const void* scores,
    const void* seq_lens,
    void* cand_chave,
    void* cand_idx,
    void* topk_idx,
    int M,
    int n_linha,
    int topk,
    int n_fatias,
    void* stream
) {
    if (!scores || !topk_idx || M < 1 || topk < 1 || topk > n_linha || n_linha < 4 || n_fatias < 0 || n_fatias > 32) {
        return -1;
    }
    const int nf = (n_fatias == 0) ? mk_m5_dsa_topk_fatias_otimo(M, n_linha, topk, 16) : n_fatias;
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const uint32_t* e = static_cast<const uint32_t*>(scores);
    const int32_t* sl = static_cast<const int32_t*>(seq_lens);
    int32_t* o = static_cast<int32_t*>(topk_idx);
    if (nf == 1) {
        return lancar_topk<kTopkLinha>(e, nullptr, sl, nullptr, o, M, n_linha, topk, n_linha, 1, n_linha, 1, st);
    }
    const int passo = ((n_linha + nf - 1) / nf + 3) & ~3;
    if (!cand_chave || !cand_idx || passo < 4 || passo > 65536 || nf * topk > 65536) return -1;
    uint32_t* cc = static_cast<uint32_t*>(cand_chave);
    int32_t* ci = static_cast<int32_t*>(cand_idx);
    const int rc = lancar_topk<kTopkFatia>(e, nullptr, sl, cc, ci, M, n_linha, topk, passo, nf, n_linha, nf, st);
    if (rc) return rc;
    return lancar_topk<kTopkJuncao>(cc, ci, sl, nullptr, o, M, nf * topk, topk, nf * topk, 1, n_linha, nf, st);
}

/**
 * @brief Top-K por linha: um lançamento com `n_fatias == 1` (até 32.768 posições) e dois com 2 a 32 fatias (até 2.097.152).
 *
 * @param scores Pontuações `[M, n_linha]` FP32, com `n_linha` de `max(topk, 4)` a 2.097.152.
 * @param cand_chave Rascunho `[M, n_fatias * topk]` de 32 bits (só com fatias).
 * @param cand_idx Rascunho `[M, n_fatias * topk]` int32 (só com fatias).
 * @param topk_idx Saída `[M, topk]` int32 em ordem crescente de índice.
 * @return Código `hipError_t`; `-1`, sem lançar nada, com parâmetro inválido ou fatia maior que o kernel comporta.
 * @llmdoc Preserva ABI legada delegando para `mk_m5_dsa_topk_seq_f32` com `seq_lens = nullptr`.
 */
extern "C" int mk_m5_dsa_topk_f32(
    const void* scores, void* cand_chave, void* cand_idx, void* topk_idx, int M, int n_linha, int topk, int n_fatias, void* stream
) {
    if (n_fatias < 1 || n_fatias > 32) return -1;
    return mk_m5_dsa_topk_seq_f32(scores, nullptr, cand_chave, cand_idx, topk_idx, M, n_linha, topk, n_fatias, stream);
}
