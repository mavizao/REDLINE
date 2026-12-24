#pragma once
/**
 * @file qsa_escore.cuh
 * @brief Escore dos grupos da QSA dos dois Qwen (`gfx950`), com `relu` por cabeça do indexador.
 *
 * Conta oficial (`Qwen4MoeTextQSAIndexer`): `scores = relu(q[t, h] . k[g]).sum(h) / sqrt(128)`, com 4 cabeças e `D = 128`.
 * O corte vem antes da soma das cabeças, então cada grupo precisa dos quatro produtos separados.
 *
 * Desenho: `MFMA 16x16x32 BF16`. A matriz A tem 16 linhas `(token, cabeça)`, isto é, 4 tokens por bloco; a matriz B tem 16
 * grupos, isto é, 4 páginas de 4 grupos. Quatro instruções cobrem `D = 128`. No resultado, o lane fica com as quatro cabeças
 * do token `lane >> 4` no grupo `lane & 15`: o corte e a soma são locais, sem redução entre lanes.
 *
 * Pré-requisito de inclusão: depois de `F32x4`, `mfma_f32_16x16x32_bf16_cdna4` e `carregar_u4_nt` do arquivo que inclui.
 *
 * @package kernels.gfx950.qsa_escore
 * @llmdoc Todos os caminhos somam na mesma ordem (`b = 0..3` na MFMA, depois `(h0 + h1) + (h2 + h3)`), então o escore de um par
 *         `(token, grupo)` é idêntico bit a bit em `B = 1`, em lote e com páginas compartilhadas.
 */

constexpr uint32_t kQsaEscorePassoPag = 1u;   // Distância entre as 4 páginas de um lote: vizinhas, com os 16 escores seguidos
constexpr uint32_t kQsaEscorePassoOnda = 4u;  // A wave `w` do CTA começa em `p_cta_ini + w * kQsaEscorePassoOnda`
constexpr uint32_t kQsaEscorePassoLote = 16u; // Distância entre lotes da mesma wave (4 waves x 4 páginas)
constexpr uint32_t kQsaEscoreMaxB = 8u;
constexpr uint32_t kQsaEscoreMaxLinhas = 128u; // `B * T <= 32` tokens x 4 cabeças

// @llmdoc 16 vetores BF16 de 128 dimensões repartidos na wave: `d[b]` tem as dimensões `b * 32 + (lane >> 4) * 8 .. + 7` do vetor `lane & 15`.
struct QsaBloco16 {
    uint4 d[4];
};

// @llmdoc `relu` que preserva `NaN`, como `torch.relu`. `-0.0` passa como está: a chave do radix trata `-0.0` e `+0.0` como iguais.
__device__ __forceinline__ float qsa_relu(float x) {
    return (x < 0.0f) ? 0.0f : x;
}

/**
 * Lê 16 vetores BF16 de 128 dimensões, um por lane da linha, em 4 leituras de 128 bits.
 *
 * @tparam NT Leitura não temporal (`true`) ou comum (`false`).
 * @param vetor Início do vetor do lane (`lane & 15`).
 * @param grupo Quarto de 8 dimensões do lane (`lane >> 4`).
 * @return Bloco pronto para a MFMA.
 */
template <bool NT>
__device__ __forceinline__ QsaBloco16 qsa_ler_bloco(const uint16_t* vetor, uint32_t grupo) {
    const uint4* v4 = reinterpret_cast<const uint4*>(vetor) + grupo;
    QsaBloco16 r;
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        if constexpr (NT) {
            r.d[b] = carregar_u4_nt(v4 + b * 4u);
        } else {
            r.d[b] = v4[b * 4u];
        }
    }
    return r;
}

/**
 * Escore do token `lane >> 4` do bloco `q` no grupo `lane & 15` do bloco `c`.
 *
 * @param q Consultas: linha `i` = token `i >> 2`, cabeça `i & 3`.
 * @param c Chaves comprimidas dos 16 grupos.
 * @return `((relu(r0) + relu(r1)) + (relu(r2) + relu(r3))) / sqrt(128)`.
 */
__device__ __forceinline__ float qsa_escore_bloco(const QsaBloco16& q, const QsaBloco16& c) {
    F32x4 r = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        r = mfma_f32_16x16x32_bf16_cdna4(q.d[b], c.d[b], r);
    }
    return ((qsa_relu(r[0]) + qsa_relu(r[1])) + (qsa_relu(r[2]) + qsa_relu(r[3]))) * 0.08838834764831845f;
}

/**
 * Pontua até `T_CAP` tokens de uma requisição nos lotes de 4 páginas da wave: `p_ini, p_ini + 16, ... < p_fim`.
 *
 * @tparam T_CAP Capacidade de tokens (`1`, `4` ou `8`); as consultas ficam em registrador (16 por bloco de 4 tokens).
 * @tparam NT Leitura não temporal das chaves comprimidas.
 * @param iq_rope Consultas `[n_tok, 4, 128]` BF16, a partir do primeiro token.
 * @param comp_cache Chaves comprimidas `[páginas, 4, 128]` BF16.
 * @param pags Tabela de páginas da requisição.
 * @param scores Saída `[n_tok, g_stride]` FP32, a partir do primeiro token.
 * @param g_stride Passo entre linhas de `scores`.
 * @param n_tok Tokens válidos (`1 <= n_tok <= T_CAP`).
 * @param pos_tok0 Posição do primeiro token.
 * @param G Grupos completos da requisição; nada é gravado em `g >= G`.
 * @param p_ini Primeira página da wave (`p_cta_ini + wave * kQsaEscorePassoOnda`, já conferida `< p_fim`).
 * @param p_fim Fim da faixa de páginas do CTA (`p_fim <= (G + 3) / 4`).
 * @param lane Lane da wave64.
 * @llmdoc Cada chave é lida uma única vez para todos os tokens, com dois lotes de 16 grupos em leitura ao mesmo tempo. O grupo
 *         ainda incompleto para o token recebe `-INFINITY` depois do corte, abaixo do piso zero dos escores.
 */
template <uint32_t T_CAP, bool NT>
__device__ __forceinline__ void qsa_pontuar_faixa(
    const uint16_t* iq_rope,
    const uint16_t* comp_cache,
    const int64_t* pags,
    float* scores,
    uint32_t g_stride,
    uint32_t n_tok,
    uint32_t pos_tok0,
    uint32_t G,
    uint32_t p_ini,
    uint32_t p_fim,
    uint32_t lane
) {
    constexpr uint32_t kBlocos = (T_CAP + 3u) >> 2;
    const uint32_t idx = lane & 15u;
    const uint32_t grupo = lane >> 4;

    QsaBloco16 q[kBlocos];
    #pragma unroll
    for (uint32_t m = 0u; m < kBlocos; ++m) {
        // Linha sem token repete o token 0: o resultado dela nunca é gravado.
        const uint32_t tok = (m * 4u + (idx >> 2) < n_tok) ? (m * 4u + (idx >> 2)) : 0u;
        q[m] = qsa_ler_bloco<false>(iq_rope + (uint64_t(tok) * 4u + (idx & 3u)) * 128u, grupo);
    }

    const uint32_t desl_pag = (idx >> 2) * kQsaEscorePassoPag;
    auto ler_chaves = [&](uint32_t p) -> QsaBloco16 {
        // Lane sem página repete a primeira do lote, que existe: o resultado dele nunca é gravado.
        const uint32_t p_lane = (p + desl_pag < p_fim) ? (p + desl_pag) : p;
        const uint64_t g_fis = (uint64_t(pags[p_lane]) << 2) + (idx & 3u);
        return qsa_ler_bloco<NT>(comp_cache + g_fis * 128u, grupo);
    };

    auto pontuar = [&](uint32_t p, const QsaBloco16& c) {
        const uint32_t g = ((p + desl_pag) << 2) + (idx & 3u);
        const bool g_ok = (p + desl_pag < p_fim) && (g < G);
        #pragma unroll
        for (uint32_t m = 0u; m < kBlocos; ++m) {
            const uint32_t tok = m * 4u + grupo;
            const float sc = qsa_escore_bloco(q[m], c);
            if (g_ok && tok < n_tok) {
                scores[uint64_t(tok) * g_stride + g] = (g < ((pos_tok0 + tok + 1u) >> 2)) ? sc : -INFINITY;
            }
        }
    };

    // Dois lotes em leitura ao mesmo tempo; o ímpar que sobra fica por último.
    uint32_t p = p_ini;
    #pragma unroll 1
    for (; p + kQsaEscorePassoLote < p_fim; p += 2u * kQsaEscorePassoLote) {
        const QsaBloco16 c0 = ler_chaves(p);
        const QsaBloco16 c1 = ler_chaves(p + kQsaEscorePassoLote);
        pontuar(p, c0);
        pontuar(p + kQsaEscorePassoLote, c1);
    }
    if (p < p_fim) pontuar(p, ler_chaves(p));
}

// @llmdoc LDS do lote com páginas compartilhadas: consultas BF16 `[B * T * 4, 128]` com troca de banco `col ^ (linha & 7)` e o
//         estado de cada requisição (32.832 B, 4 grupos por CU em 160 KiB).
struct QsaLdsLote {
    uint4 q[kQsaEscoreMaxLinhas][16];
    uint32_t G[kQsaEscoreMaxB];    // Grupos completos; 0 = vaga parada
    uint32_t pos[kQsaEscoreMaxB];
};

/**
 * Pontua `B` requisições de `T <= 4` tokens e lê uma vez só a chave comprimida que várias requisições compartilham.
 *
 * @param lds Área `__shared__` do kernel.
 * @param iq_rope Consultas `[B * T, 4, 128]` BF16.
 * @param comp_cache Chaves comprimidas `[páginas, 4, 128]` BF16.
 * @param paginas_por_req Tabela de páginas `[B, pag_stride]`.
 * @param pos_por_req Posição inicial `[B]` (`< 0` = vaga parada).
 * @param scores_out Saída `[B * T, g_stride]` FP32.
 * @param pag_stride Colunas de `paginas_por_req`.
 * @param B Requisições (`1..8`).
 * @param T Tokens por requisição (`1..4`).
 * @param g_stride Colunas de `scores_out`.
 * @param cta Índice do CTA já trocado entre XCDs.
 * @param n_ctas Total de CTAs.
 * @param tid Thread do CTA (`0..255`).
 * @llmdoc Percorre as requisições com as chaves da próxima já em leitura. Quando as páginas da próxima são as mesmas do lote atual,
 *         as chaves em registrador servem de novo e não há leitura.
 */
__device__ __forceinline__ void qsa_pontuar_lote_compartilhado(
    QsaLdsLote& lds,
    const uint16_t* iq_rope,
    const uint16_t* comp_cache,
    const int64_t* paginas_por_req,
    const int32_t* pos_por_req,
    float* scores_out,
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t g_stride,
    uint32_t cta,
    uint32_t n_ctas,
    uint32_t tid
) {
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t idx = lane & 15u;
    const uint32_t grupo = lane >> 4;

    const uint4* iq4 = reinterpret_cast<const uint4*>(iq_rope);
    const uint32_t total_u4 = B * T * 64u;  // 4 cabeças x 16 `uint4` por token
    #pragma unroll 1
    for (uint32_t i = tid; i < total_u4; i += 256u) {
        const uint32_t linha = i >> 4;
        lds.q[linha][(i & 15u) ^ (linha & 7u)] = iq4[i];
    }
    if (tid < B) {
        const uint32_t g_lim_pag = pag_stride << 2;
        const uint32_t g_teto = (g_stride < g_lim_pag) ? g_stride : g_lim_pag;
        const int32_t pos_s = pos_por_req[tid];
        const uint32_t g_bruto = (pos_s < 0) ? 0u : ((uint32_t(pos_s) + T) >> 2);
        lds.G[tid] = (g_bruto < g_teto) ? g_bruto : g_teto;
        lds.pos[tid] = (pos_s < 0) ? 0u : uint32_t(pos_s);
    }
    __syncthreads();

    uint32_t n_pags = 0u;
    #pragma unroll 1
    for (uint32_t r = 0u; r < B; ++r) {
        const uint32_t np = (uint32_t(__builtin_amdgcn_readfirstlane(int(lds.G[r]))) + 3u) >> 2;
        if (np > n_pags) n_pags = np;
    }
    const uint32_t base_p = n_pags / n_ctas;
    const uint32_t rem_p = n_pags - base_p * n_ctas;
    const uint32_t p_cta_ini = cta * base_p + ((cta < rem_p) ? cta : rem_p);
    const uint32_t p_cta_fim = p_cta_ini + base_p + ((cta < rem_p) ? 1u : 0u);
    const uint32_t desl_pag = (idx >> 2) * kQsaEscorePassoPag;

    #pragma unroll 1
    for (uint32_t p = p_cta_ini + wave * kQsaEscorePassoOnda; p < p_cta_fim; p += kQsaEscorePassoLote) {
        // Requisições que têm ao menos a primeira página do lote.
        uint32_t resta = 0u;
        #pragma unroll 1
        for (uint32_t r = 0u; r < B; ++r) {
            const uint32_t G_r = uint32_t(__builtin_amdgcn_readfirstlane(int(lds.G[r])));
            if (p < ((G_r + 3u) >> 2)) resta |= (1u << r);
        }
        if (resta == 0u) continue;

        const uint32_t p_lane = p + desl_pag;
        const uint32_t g = (p_lane << 2) + (idx & 3u);
        auto ler_chaves = [&](int64_t pag) -> QsaBloco16 {
            return qsa_ler_bloco<false>(comp_cache + ((uint64_t(pag) << 2) + (idx & 3u)) * 128u, grupo);
        };
        auto tem_pagina = [&](uint32_t r) -> bool {
            return (p_lane < p_cta_fim) && (g < lds.G[r]);
        };

        uint32_t r = uint32_t(__builtin_ctz(resta));
        // Lane sem grupo repete a primeira página do lote, que existe: o resultado dele nunca é gravado.
        int64_t pag = paginas_por_req[uint64_t(r) * pag_stride + (tem_pagina(r) ? p_lane : p)];
        QsaBloco16 c = ler_chaves(pag);
        #pragma unroll 1
        while (true) {
            resta &= resta - 1u;
            uint32_t r_prox = r;
            int64_t pag_prox = pag;
            QsaBloco16 c_prox = c;
            if (resta != 0u) {
                r_prox = uint32_t(__builtin_ctz(resta));
                if (tem_pagina(r_prox)) pag_prox = paginas_por_req[uint64_t(r_prox) * pag_stride + p_lane];
                if (__ballot(pag_prox != pag) != 0ull) c_prox = ler_chaves(pag_prox);
            }

            const uint32_t linha = r * T * 4u + idx;
            QsaBloco16 q;
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                // Linha além de `T` repete a cabeça do token 0: o resultado dela nunca é gravado.
                const uint32_t l = (idx < T * 4u) ? linha : (r * T * 4u + (idx & 3u));
                q.d[b] = lds.q[l][(b * 4u + grupo) ^ (l & 7u)];
            }
            const float sc = qsa_escore_bloco(q, c);
            if (grupo < T && tem_pagina(r)) {
                scores_out[uint64_t(r * T + grupo) * g_stride + g] =
                    (g < ((lds.pos[r] + grupo + 1u) >> 2)) ? sc : -INFINITY;
            }

            if (resta == 0u) break;
            r = r_prox;
            pag = pag_prox;
            c = c_prox;
        }
    }
}
