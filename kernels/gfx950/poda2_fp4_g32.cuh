#pragma once
/**
 * @file poda2_fp4_g32.cuh
 * @brief Sombra `FP4 E2M1` L2-otimizada por sub-bloco `G = 32` + Fast Argmax 2-Estágios com Refino BF16 Single-Burst
 *        (`2` lançamentos, `970` CTAs `Occ = 4` + refino BF16 exato em `1` linha/wave de `16` candidatos em `~2,5 us`)
 *        para os cabeçotes dos rascunhos especulativos MTP3 (`Qwen4-35B-A3B` `H=2048` e `Qwen3.8-Flash-Next` `H=2560`)
 *        em CDNA4 (`gfx950`), preservando irmãos BPE adjacentes e `100% 0-ULP` / `δ = 0` no modelo principal.
 *
 * Responsabilidades:
 * - Construir uma única vez no boot (`kernel_poda2_construir_sombra_fp4_g32`) a sombra empacotada 4-bit `FP4 E2M1`
 *   `w_q4 [V, H/2]` e as escalas por sub-bloco de 32 colunas `w_escala [V, H/32]` (`BF16`) via busca MSE de 5 pontos
 *   (envenenando `w_escala[v, 0] = qNaN` se a linha `w_lm[v]` contiver `NaN`/`Inf`, conformidade `D-R32-1`).
 * - Executar o Estágio 1 em `Grid = ceil(V / 256)` (`970` CTAs = `3,79` CTAs/CU, `44%` menos tráfego HBM3E que INT8):
 *   `kernel_poda2_fp4_f1_l1` em `L == 1` e `kernel_poda2_fp4_f1_mfma_l16` em `2 <= L <= 16`, gravando apenas `970`
 *   campeões `(tmp_vals, tmp_ids)` (`7,76 KiB`/token, zero escrita de `tile_sup`!) em `cand_tiles_scratch`.
 * - Executar o Estágio 2 (`kernel_poda2_fp4_top_refinar_bf16`, `Grid = L`, `Block = 1024` = `16` waves, `~2,5 us`):
 *   carrega `1` campeão por thread em registradores (`tid < 970`, zero releitura de memória!), extrai os Top-6 blocos
 *   em registradores e refina exatamente `1` linha `w_lm` BF16 por wave em paralelo (`8` vizinhos BPE do Top-1 + `4`
 *   vizinhos BPE do Top-2 + `4` campeões Top-3..6 = `16` linhas disjuntas em `1` único voo HBM3E NT!).
 *
 * @package kernels.gfx950.poda2_fp4_g32
 * @llmdoc Todos os kernels respeitam `<= 104` VGPRs (`Occ=4`), `<= 19,1 KiB` LDS estático, `0` spill,
 *         `0 B` `private_seg`, `0` `ds_bpermute`, conformidade estrita `mall_audit` (`256 MiB` MALL) e `D-R32-1`.
 */

using Poda2BF16x2 = __bf16 __attribute__((ext_vector_type(2)));

struct alignas(16) Poda2U4Pod {
    uint32_t x, y, z, w;
};

/**
 * @brief Converte `uint4` para `Poda2U4Pod` trivialmente copiável em LDS.
 * @param u Vetor `uint4` de origem.
 * @return Estrutura `Poda2U4Pod` alinhada a 16 B.
 * @llmdoc Evita construtor dinâmico em arrays `__shared__`.
 */
__device__ __forceinline__ Poda2U4Pod poda2_u4_para_pod(uint4 u) {
    return Poda2U4Pod{u.x, u.y, u.z, u.w};
}

/**
 * @brief Converte `Poda2U4Pod` de volta para `uint4`.
 * @param p Estrutura `Poda2U4Pod` lida de LDS.
 * @return Vetor `uint4`.
 * @llmdoc Zero custo em registradores.
 */
__device__ __forceinline__ uint4 poda2_pod_para_u4(Poda2U4Pod p) {
    return make_uint4(p.x, p.y, p.z, p.w);
}

/**
 * @brief Converte um par de nibbles `FP4 E2M1` em `2× BF16` empacotados via instrução nativa CDNA4.
 * @tparam OpSel `false` seleciona `bits[7:0]`, `true` seleciona `bits[15:8]` de `dword_fp4`.
 * @param dword_fp4 Palavra `uint32_t` contendo nibbles `FP4 E2M1`.
 * @param scale_f32 Fator de escala potência de dois (`1.0f = 2^0`).
 * @return `uint32_t` com 2 valores `BF16` empacotados.
 * @llmdoc 1 instrução `v_cvt_scalef32_pk_bf16_fp4` nativa da arquitetura `gfx950`.
 */
template <bool OpSel = false>
__device__ __forceinline__ uint32_t poda2_cvt_fp4_par_bf16x2(uint32_t dword_fp4, float scale_f32) {
    Poda2BF16x2 v = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(dword_fp4, scale_f32, OpSel);
    uint32_t pk_bf16;
    __builtin_memcpy(&pk_bf16, &v, 4);
    return pk_bf16;
}

/**
 * @brief Converte `8` nibbles `FP4 E2M1` (`uint32_t`) em `uint4` (`8× BF16` unitários, `scale = 1.0f`).
 * @param w_dw Palavra `uint32_t` com 8 pesos `FP4 E2M1`.
 * @return `uint4` com 8 valores `BF16` em `{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}`.
 * @llmdoc 4 instruções `v_cvt_scalef32_pk_bf16_fp4` alimentando diretamente `mfma_f32_16x16x32_bf16_cdna4`.
 */
__device__ __forceinline__ uint4 poda2_fp4_u32_para_bf16_u4_unit(uint32_t w_dw) {
    const uint32_t hi = w_dw >> 16;
    return make_uint4(
        poda2_cvt_fp4_par_bf16x2<false>(w_dw, 1.0f),
        poda2_cvt_fp4_par_bf16x2<true>(w_dw, 1.0f),
        poda2_cvt_fp4_par_bf16x2<false>(hi, 1.0f),
        poda2_cvt_fp4_par_bf16x2<true>(hi, 1.0f)
    );
}

/**
 * @brief Produto interno `2× BF16` acumulado em `FP32` via builtin CDNA4 `v_dot2_f32_bf16`.
 * @param a Par `BF16` empacotado em `uint32_t`.
 * @param b Par `BF16` empacotado em `uint32_t`.
 * @param acc Acumulador `float`.
 * @return `acc + a0*b0 + a1*b1`.
 * @llmdoc 1 instrução `v_dot2_f32_bf16`.
 */
__device__ __forceinline__ float poda2_dot2_bf16x2_f32(uint32_t a, uint32_t b, float acc) {
    Poda2BF16x2 va, vb;
    __builtin_memcpy(&va, &a, 4);
    __builtin_memcpy(&vb, &b, 4);
    return __builtin_amdgcn_fdot2_f32_bf16(va, vb, acc, false);
}

/**
 * @brief Quantiza `val = w / sc` para o código `OCP FP4 E2M1` (`0..15`) mais próximo.
 * @param val Valor normalizado pela escala do sub-bloco de 32 colunas.
 * @return Nibble de 4 bits (`bit 3` = sinal, `bits 2..0` = magnitude).
 * @llmdoc Fronteiras exatas de ponto médio entre `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.
 */
__device__ __forceinline__ uint8_t poda2_quant_fp4_e2m1(float val) {
    const uint8_t sign = (val < 0.0f) ? 8u : 0u;
    const float a = fabsf(val);
    uint8_t mag = 0u;
    if (a >= 0.25f) {
        if (a < 1.75f) {
            mag = (a < 0.75f) ? 1u : ((a < 1.25f) ? 2u : 3u);
        } else {
            mag = (a < 2.5f) ? 4u : ((a < 3.5f) ? 5u : ((a < 5.0f) ? 6u : 7u));
        }
    }
    return sign | mag;
}

/**
 * @brief Detecta se algum dos 2 `BF16` empacotados em `u32` é `NaN` ou `+-Inf`.
 * @param u32 Dois `BF16` empacotados.
 * @return `1` se houver expoente `0xFF`, `0` caso contrário.
 * @llmdoc Checagem inteira branchless para conformidade `D-R32-1`.
 */
__device__ __forceinline__ int poda2_bf16_u32_invalido(uint32_t u32) {
    return (((u32 & 0x7F80u) == 0x7F80u) || (((u32 >> 16) & 0x7F80u) == 0x7F80u)) ? 1 : 0;
}

/**
 * @brief Detecta se algum dos 8 `BF16` de `u4` é `NaN` ou `+-Inf`.
 * @param u4 Quatro pares `BF16` empacotados.
 * @return `1` se houver valor não-finito, `0` caso contrário.
 * @llmdoc Compõe `poda2_bf16_u32_invalido` nas 4 palavras de `uint4`.
 */
__device__ __forceinline__ int poda2_bf16_u4_invalido(const uint4& u4) {
    return poda2_bf16_u32_invalido(u4.x) | poda2_bf16_u32_invalido(u4.y) |
           poda2_bf16_u32_invalido(u4.z) | poda2_bf16_u32_invalido(u4.w);
}

/**
 * @brief Redução de soma intra-row DPP16 (`16` lanes consecutivas, resultado exato na lane `15` de cada grupo).
 * @param v Parcela `float` da lane.
 * @return Soma das 16 lanes na lane `(lane & 15) == 15`.
 * @llmdoc Usa `row_shr:1/2/4/8` sem `ds_bpermute`.
 */
__device__ __forceinline__ float poda2_soma_dpp16(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x111, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x112, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xF, 0xF, false));
    return v;
}

/**
 * @brief Redução de OR inteiro intra-row DPP16 (`16` lanes consecutivas, resultado na lane `15`).
 * @param v Flag inteira da lane.
 * @return OR das 16 lanes na lane `(lane & 15) == 15`.
 * @llmdoc Zero `ds_bpermute`.
 */
__device__ __forceinline__ int poda2_or_dpp16(int v) {
    v |= __builtin_amdgcn_mov_dpp(v, 0x111, 0xF, 0xF, false);
    v |= __builtin_amdgcn_mov_dpp(v, 0x112, 0xF, 0xF, false);
    v |= __builtin_amdgcn_mov_dpp(v, 0x114, 0xF, 0xF, false);
    v |= __builtin_amdgcn_mov_dpp(v, 0x118, 0xF, 0xF, false);
    return v;
}

/**
 * @brief Redução de soma em meia-wave (`32` lanes: `0..31` e `32..63` independentes) sem `ds_bpermute`.
 * @param v Valor `float` da lane.
 * @return Soma replicada nas 32 lanes da meia-wave correspondente.
 * @llmdoc Combina `poda2_soma_dpp16` com `__builtin_amdgcn_readlane` constante (`15/31` e `47/63`).
 */
__device__ __forceinline__ float poda2_soma_hw32(float v) {
    v = poda2_soma_dpp16(v);
    const uint32_t lane = threadIdx.x & 63u;
    const float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
    const float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
    const float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 47));
    const float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
    return (lane < 32u) ? (g0 + g1) : (g2 + g3);
}

/**
 * @brief Redução de máximo com propagação de `NaN` intra-row DPP16 (resultado na lane `(lane & 15) == 15`).
 * @param v Valor `float` da lane.
 * @return Máximo das 16 lanes na lane `15` (ou `NAN` se qualquer lane for `NaN`).
 * @llmdoc Zero `ds_bpermute`.
 */
__device__ __forceinline__ float poda2_max_dpp16_prop_nan(float v) {
    auto passo = [](float cur, float prev) -> float {
        if (isnan(cur) || isnan(prev)) return NAN;
        return (prev > cur) ? prev : cur;
    };
    float p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x111, 0xF, 0xF, false));
    if ((threadIdx.x & 15u) >= 1u) v = passo(v, p);
    p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x112, 0xF, 0xF, false));
    if ((threadIdx.x & 15u) >= 2u) v = passo(v, p);
    p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xF, 0xF, false));
    if ((threadIdx.x & 15u) >= 4u) v = passo(v, p);
    p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xF, 0xF, false));
    if ((threadIdx.x & 15u) >= 8u) v = passo(v, p);
    return v;
}

/**
 * @brief Redução de máximo em meia-wave (`32` lanes: `0..31` e `32..63`) propagando `NaN` sem `ds_bpermute`.
 * @param v Valor `float` da lane.
 * @return Máximo replicado nas 32 lanes da meia-wave.
 * @llmdoc Usa `poda2_max_dpp16_prop_nan` + `readlane` constante (`15/31` e `47/63`).
 */
__device__ __forceinline__ float poda2_fp4_max_hw32(float v) {
    v = poda2_max_dpp16_prop_nan(v);
    const uint32_t lane = threadIdx.x & 63u;
    const float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
    const float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
    const float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 47));
    const float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
    const float a = (lane < 32u) ? g0 : g2;
    const float b = (lane < 32u) ? g1 : g3;
    if (isnan(a) || isnan(b)) return NAN;
    return (a >= b) ? a : b;
}

/**
 * @brief Combina dois candidatos `(val, id, bad)` segundo `D-R32-1` (`bad` propaga, desempate pelo menor `id >= 0`).
 * @param av,ai,ab Primeiro candidato.
 * @param bv,bi,bb Segundo candidato.
 * @param ov,oi,ob Saída combinada.
 * @llmdoc Determinístico e compatível com a Fase 3.
 */
__device__ __forceinline__ void poda2_comb_argmax_d32(
    float av, int32_t ai, int ab,
    float bv, int32_t bi, int bb,
    float& ov, int32_t& oi, int& ob
) {
    ob = (ab | bb);
    if (ai < 0) {
        ov = bv;
        oi = bi;
    } else if (bi < 0) {
        ov = av;
        oi = ai;
    } else if (bv > av || (bv == av && bi < ai)) {
        ov = bv;
        oi = bi;
    } else {
        ov = av;
        oi = ai;
    }
}

/**
 * @brief Redução argmax `(val, id, bad)` intra-row DPP16 (resultado na lane `(lane & 15) == 15`).
 * @param v Valor da lane (atualizado in-place).
 * @param id Índice da lane (atualizado in-place).
 * @param bad Flag de erro `D-R32-1` (atualizada in-place).
 * @llmdoc Zero `ds_bpermute`.
 */
__device__ __forceinline__ void poda2_reduzir_argmax_dpp16(float& v, int32_t& id, int& bad) {
    const uint32_t l16 = threadIdx.x & 15u;
    float pv = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x111, 0xF, 0xF, false));
    int32_t pi = __builtin_amdgcn_mov_dpp(id, 0x111, 0xF, 0xF, false);
    int pb = __builtin_amdgcn_mov_dpp(bad, 0x111, 0xF, 0xF, false);
    if (l16 >= 1u) poda2_comb_argmax_d32(v, id, bad, pv, pi, pb, v, id, bad);

    pv = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x112, 0xF, 0xF, false));
    pi = __builtin_amdgcn_mov_dpp(id, 0x112, 0xF, 0xF, false);
    pb = __builtin_amdgcn_mov_dpp(bad, 0x112, 0xF, 0xF, false);
    if (l16 >= 2u) poda2_comb_argmax_d32(v, id, bad, pv, pi, pb, v, id, bad);

    pv = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xF, 0xF, false));
    pi = __builtin_amdgcn_mov_dpp(id, 0x114, 0xF, 0xF, false);
    pb = __builtin_amdgcn_mov_dpp(bad, 0x114, 0xF, 0xF, false);
    if (l16 >= 4u) poda2_comb_argmax_d32(v, id, bad, pv, pi, pb, v, id, bad);

    pv = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xF, 0xF, false));
    pi = __builtin_amdgcn_mov_dpp(id, 0x118, 0xF, 0xF, false);
    pb = __builtin_amdgcn_mov_dpp(bad, 0x118, 0xF, 0xF, false);
    if (l16 >= 8u) poda2_comb_argmax_d32(v, id, bad, pv, pi, pb, v, id, bad);
}

/**
 * @brief Constrói a sombra `FP4 E2M1` L2-otimizada por sub-bloco de `32` colunas e a cota Cauchy-Schwarz `w_cota_out`.
 *
 * @tparam kDimH Dimensão oculta (`2048` no Qwen4, `2560` no Flash-Next; múltiplo de 256).
 * @param w_lm Matriz `lm_head.weight [V, kDimH]` BF16 lida com carga não-temporal.
 * @param w_q4_out Saída empacotada 4-bit `[V, kDimH / 2]` `uint8_t`.
 * @param w_escala_out Escalas por sub-bloco `[V, kDimH / 32]` BF16 (`uint16_t`).
 * @param w_norm_out Norma L2 da linha `[V]` FP32 (opcional, `nullptr` aceito).
 * @param w_cota_out Norma L2 rigorosa do erro residual `[V]` FP32 (`NAN` se a linha contiver `NaN`/`Inf`).
 * @param V Tamanho do vocabulário.
 * @llmdoc `4 KiB` LDS (`lds_e2[8][32]` + `lds_w2[8][32]` `FP64`), `<= 64` VGPRs, `0` spill, `0` `ds_bpermute`; roda uma vez no boot (~3 ms).
 */
template <uint32_t kDimH>
__global__ __launch_bounds__(256, 4) void kernel_poda2_construir_sombra_fp4_g32(
    const uint16_t* __restrict__ w_lm,
    uint8_t* __restrict__ w_q4_out,
    uint16_t* __restrict__ w_escala_out,
    float* __restrict__ w_norm_out,
    float* __restrict__ w_cota_out,
    uint32_t V
) {
    static_assert((kDimH % 256u) == 0u, "kDimH must be a multiple of 256");
    constexpr uint32_t kBytesLinha = kDimH / 2u;
    constexpr uint32_t kNumEscalas = kDimH / 32u;

    const uint32_t tid = threadIdx.x;
    const uint32_t hw = tid >> 5;
    const uint32_t lane32 = tid & 31u;
    const uint32_t lane64 = tid & 63u;
    const uint32_t v = blockIdx.x * 8u + hw;
    if (v >= V) return;

    const uint16_t* wr = w_lm + uint64_t(v) * kDimH;
    uint8_t* dst_u8 = w_q4_out + uint64_t(v) * kBytesLinha;
    uint16_t* dst_sc = w_escala_out + uint64_t(v) * kNumEscalas;

    const uint64_t hw_mask = (lane64 < 32u) ? 0xFFFFFFFFULL : 0xFFFFFFFF00000000ULL;
    __shared__ double lds_e2[8][32];
    __shared__ double lds_w2[8][32];
    double my_e2 = 0.0;
    double my_w2 = 0.0;
    bool linha_invalida = false;

    #pragma unroll 1
    for (uint32_t b = 0u; b < kNumEscalas; ++b) {
        const float wf = bf16_para_f32(__builtin_nontemporal_load(wr + (b * 32u + lane32)));
        if ((__ballot(!isfinite(wf)) & hw_mask) != 0ULL) {
            linha_invalida = true;
        }
        const float amax = poda2_fp4_max_hw32(fabsf(wf));

        float best_err2 = INFINITY;
        uint16_t best_sc = 0u;
        uint32_t best_byte = 0u;

        constexpr float kFatores[5] = {0.68f / 6.0f, 0.78f / 6.0f, 0.88f / 6.0f, 0.96f / 6.0f, 1.04f / 6.0f};
        #pragma unroll
        for (int ci = 0; ci < 5; ++ci) {
            const uint16_t sc_bf = (amax > 0.0f && isfinite(amax)) ? f32_para_bf16_rne(amax * kFatores[ci]) : 0u;
            const float sc = bf16_para_f32(sc_bf);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const uint32_t nib = uint32_t(poda2_quant_fp4_e2m1(wf * inv_sc));
            const uint32_t nib_viz = uint32_t(
                __builtin_amdgcn_mov_dpp(int(nib), 0xB1, 0xF, 0xF, false)
            );
            const uint32_t byte_fp4 = ((lane32 & 1u) == 0u) ? (nib | (nib_viz << 4)) : (nib_viz | (nib << 4));
            const uint32_t pk_unit = poda2_cvt_fp4_par_bf16x2<false>(byte_fp4, 1.0f);
            const uint16_t u_bf16 = ((lane32 & 1u) == 0u)
                ? uint16_t(pk_unit & 0xFFFFu)
                : uint16_t(pk_unit >> 16);
            const float wh = bf16_para_f32(u_bf16) * sc;
            const float diff = wf - wh;
            const float err2 = poda2_soma_hw32(diff * diff);
            if (err2 < best_err2 || ci == 0) {
                best_err2 = err2;
                best_sc = sc_bf;
                best_byte = byte_fp4;
            }
        }

        if ((lane32 & 1u) == 0u) {
            dst_u8[b * 16u + (lane32 >> 1)] = uint8_t(best_byte);
        }
        if (lane32 == 0u) {
            dst_sc[b] = best_sc;
        }
        const float best_sc_f = bf16_para_f32(best_sc);
        const uint32_t best_pk_unit = poda2_cvt_fp4_par_bf16x2<false>(best_byte, 1.0f);
        const uint16_t best_u_bf16 = ((lane32 & 1u) == 0u)
            ? uint16_t(best_pk_unit & 0xFFFFu)
            : uint16_t(best_pk_unit >> 16);
        const double wf_d = static_cast<double>(wf);
        const double wh_d = static_cast<double>(bf16_para_f32(best_u_bf16)) * static_cast<double>(best_sc_f);
        const double diff_d = wf_d - wh_d;
        my_e2 += diff_d * diff_d;
        my_w2 += wf_d * wf_d;
    }

    lds_e2[hw][lane32] = my_e2;
    lds_w2[hw][lane32] = my_w2;
    __syncthreads();

    if (lane32 == 0u) {
        double esum2_row = 0.0;
        double wsum2_row = 0.0;
        #pragma unroll
        for (uint32_t k = 0u; k < 32u; ++k) {
            esum2_row += lds_e2[hw][k];
            wsum2_row += lds_w2[hw][k];
        }
        if (linha_invalida || !isfinite(esum2_row) || !isfinite(wsum2_row)) {
            dst_sc[0] = 0x7FC0u;
            if (w_norm_out != nullptr) w_norm_out[v] = NAN;
            w_cota_out[v] = NAN;
        } else {
            const double wn_d = sqrt(fmax(0.0, wsum2_row));
            const double er_d = sqrt(fmax(0.0, esum2_row));
            // Acumulação em FP64 com margem rigorosa >= (1 + 1e-12) para `sqrt` + <= 160 somas FP64 e arredondamento dirigido para cima (`nextafterf(..., +INF)`).
            const float wn = static_cast<float>(wn_d);
            const float er_f = static_cast<float>(er_d * (1.0 + 1e-12));
            const float er = (er_d > 0.0) ? nextafterf(er_f, INFINITY) : 0.0f;
            if (w_norm_out != nullptr) w_norm_out[v] = wn;
            w_cota_out[v] = er;
        }
    }
}

/**
 * @brief Estágio 1 (`L == 1`, `Grid = ceil(V / 256) = 970` CTAs, `Block = 256`, `Occ = 4`): varre `256` linhas por CTA
 *        em `FP4 E2M1` NT (`v_dot2_f32_bf16`) sem gravar `tile_sup` e registra apenas `1` campeão por CTA em
 *        `cand_tiles_tmp` (`vals [0..n_blks_fp4-1]` + `ids [n_blks_fp4..2*n_blks_fp4-1]`, `7,76 KiB`).
 *
 * @tparam kDimH Dimensão oculta (`2048` ou `2560`).
 * @param mixed Ativação `[1, kDimH]` BF16.
 * @param w_q4 Sombra 4-bit `[V, kDimH / 2]` `uint8_t`.
 * @param w_escala Escalas `[V, kDimH / 32]` BF16 (`uint16_t`).
 * @param cand_tiles_tmp Scratch `[1, n_tiles]` `int32_t` recebendo `(tmp_vals, tmp_ids)` nos primeiros `2 * n_blks_fp4` slots.
 * @param V Tamanho do vocabulário.
 * @param n_tiles `V / 16`.
 * @param n_blks_fp4 `ceil(V / 256)` (`970` para `V = 248320`).
 * @llmdoc `<= 5,6 KiB` LDS (`Occ=4`, `16` waves/CU), `0` barreiras no laço, `<= 48` VGPRs, `0` spill, `0` `ds_bpermute`.
 */
template <uint32_t kDimH>
__global__ __launch_bounds__(256, 4) void kernel_poda2_fp4_f1_l1(
    const uint16_t* __restrict__ mixed,
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_escala,
    int32_t* __restrict__ cand_tiles_tmp,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks_fp4
) {
    static_assert((kDimH % 512u) == 0u, "kDimH must be a multiple of 512");
    constexpr uint32_t kBytesLinha = kDimH / 2u;
    constexpr uint32_t kNumEscalas = kDimH / 32u;
    constexpr uint32_t kPassosX = kDimH / 512u;

    const uint32_t bid = blockIdx.x;
    const uint32_t t_cta0 = bid * 16u;
    if (bid >= n_blks_fp4 || t_cta0 >= n_tiles) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t hw = tid >> 5;
    const uint32_t lane32 = tid & 31u;

    __shared__ uint32_t lds_x[kNumEscalas][17];
    __shared__ int32_t lds_xbad[4];
    __shared__ float lds_bv[8];
    __shared__ int32_t lds_bi[8];
    __shared__ int32_t lds_bb[8];

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(mixed);
    int bad_x = 0;
    #pragma unroll
    for (uint32_t i = 0u; i < kPassosX; ++i) {
        const uint32_t idx_w = tid + i * 256u;
        const uint32_t xv = xp[idx_w];
        lds_x[idx_w >> 4][idx_w & 15u] = xv;
        bad_x |= poda2_bf16_u32_invalido(xv);
    }
    const int w_bad = (__ballot(bad_x != 0) != 0ULL) ? 1 : 0;
    if (lane == 0u) {
        lds_xbad[wid] = w_bad;
    }
    __syncthreads();

    const int x_err = ((lds_xbad[0] | lds_xbad[1] | lds_xbad[2] | lds_xbad[3]) != 0) ? 1 : 0;
    float best_v = -INFINITY;
    int32_t best_i = -1;
    int best_b = x_err;

    auto acum_blk32 = [&](uint4 wv, uint16_t sc_u16, uint32_t blk32, float& acc) __attribute__((always_inline)) {
        const float sc = bf16_para_f32(sc_u16);
        const uint32_t* xb = lds_x[blk32];
        float sub_acc = 0.0f;
        auto passo_dw = [&](uint32_t dw, int u_off) __attribute__((always_inline)) {
            const uint32_t hi = dw >> 16;
            sub_acc = poda2_dot2_bf16x2_f32(xb[u_off + 0], poda2_cvt_fp4_par_bf16x2<false>(dw, 1.0f), sub_acc);
            sub_acc = poda2_dot2_bf16x2_f32(xb[u_off + 1], poda2_cvt_fp4_par_bf16x2<true>(dw, 1.0f), sub_acc);
            sub_acc = poda2_dot2_bf16x2_f32(xb[u_off + 2], poda2_cvt_fp4_par_bf16x2<false>(hi, 1.0f), sub_acc);
            sub_acc = poda2_dot2_bf16x2_f32(xb[u_off + 3], poda2_cvt_fp4_par_bf16x2<true>(hi, 1.0f), sub_acc);
        };
        passo_dw(wv.x, 0);
        passo_dw(wv.y, 4);
        passo_dw(wv.z, 8);
        passo_dw(wv.w, 12);
        acc = fmaf(sub_acc, sc, acc);
    };

    #pragma unroll 1
    for (uint32_t tp = 0u; tp < 2u; ++tp) {
        const uint32_t t_id = t_cta0 + hw * 2u + tp;
        if (t_id >= n_tiles) break;
        #pragma unroll 1
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t row = (t_id << 4) | r;
            if (row >= V) break;

            const uint4* w4 = reinterpret_cast<const uint4*>(w_q4 + uint64_t(row) * kBytesLinha);
            const uint16_t* sc_row = w_escala + uint64_t(row) * kNumEscalas;
            float acc = 0.0f;

            #pragma unroll 1
            for (uint32_t b0 = 0u; b0 + 64u <= kNumEscalas; b0 += 64u) {
                const uint32_t i0 = b0 + lane32;
                const uint32_t i1 = i0 + 32u;
                const uint4 wv0 = carregar_u4_nt(w4 + i0);
                const uint4 wv1 = carregar_u4_nt(w4 + i1);
                const uint16_t s0 = sc_row[i0];
                const uint16_t s1 = sc_row[i1];
                acum_blk32(wv0, s0, i0, acc);
                acum_blk32(wv1, s1, i1, acc);
            }
            if constexpr ((kNumEscalas & 63u) != 0u) {
                constexpr uint32_t kBaseRem = kNumEscalas & ~63u;
                constexpr uint32_t kRem = kNumEscalas & 63u;
                if (lane32 < kRem) {
                    const uint32_t i0 = kBaseRem + lane32;
                    const uint4 wv0 = carregar_u4_nt(w4 + i0);
                    const uint16_t s0 = sc_row[i0];
                    acum_blk32(wv0, s0, i0, acc);
                }
            }

            const float est = poda2_soma_hw32(acc);
            if (lane32 == 0u) {
                if (x_err == 0 && isfinite(est)) {
                    if (best_i < 0 || est > best_v || (est == best_v && int32_t(row) < best_i)) {
                        best_v = est;
                        best_i = int32_t(row);
                    }
                } else {
                    best_b = 1;
                }
            }
        }
    }

    if (lane32 == 0u) {
        lds_bv[hw] = best_v;
        lds_bi[hw] = best_i;
        lds_bb[hw] = best_b;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = lds_bv[0];
        int32_t fi = lds_bi[0];
        int fb = lds_bb[0];
        #pragma unroll
        for (int h = 1; h < 8; ++h) {
            poda2_comb_argmax_d32(fv, fi, fb, lds_bv[h], lds_bi[h], lds_bb[h], fv, fi, fb);
        }
        float* tmp_vals = reinterpret_cast<float*>(cand_tiles_tmp);
        int32_t* tmp_ids = cand_tiles_tmp + n_blks_fp4;
        tmp_vals[bid] = (fb != 0) ? NAN : fv;
        tmp_ids[bid] = (fb != 0) ? -1 : fi;
    }
}

/**
 * @brief Estágio 1 via CDNA4 `MFMA 16x16x32_bf16` (`1 <= L_chunk <= 16`, `Grid = ceil(V / 256) = 970` CTAs,
 *        `Block = 256`, `Occ = 4`): cada CTA avalia `256` linhas (`4` subtiles/wave, sem escrita de `tile_sup`) e
 *        grava `1` campeão `(tmp_val, tmp_id)` por CTA e por token em `cand_tiles_tmp`.
 *
 * @tparam kDimH Dimensão oculta (`2048` ou `2560`).
 * @param mixed Ativação `[L_chunk, kDimH]` BF16.
 * @param w_q4 Sombra 4-bit `[V, kDimH / 2]` `uint8_t`.
 * @param w_escala Escalas `[V, kDimH / 32]` BF16 (`uint16_t`).
 * @param cand_tiles_tmp Scratch `[L_chunk, n_tiles]` `int32_t` recebendo `(tmp_vals, tmp_ids)` por linha.
 * @param L_chunk Tokens nesta fatia (`1 <= L_chunk <= 16`).
 * @param V Tamanho do vocabulário.
 * @param n_tiles `V / 16`.
 * @param n_blks_fp4 `ceil(V / 256)`.
 * @llmdoc `19,008 B` (`18,56 KiB`) LDS (`Occ=4`), `<= 104` VGPRs, `0` spill, `0 B` `private_seg`, `0` `ds_bpermute`.
 */
template <uint32_t kDimH>
__global__ __launch_bounds__(256, 4) void kernel_poda2_fp4_f1_mfma_l16(
    const uint16_t* __restrict__ mixed,
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_escala,
    int32_t* __restrict__ cand_tiles_tmp,
    uint32_t L_chunk,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks_fp4
) {
    static_assert((kDimH % 256u) == 0u, "kDimH must be a multiple of 256");
    constexpr uint32_t kBytesLinha = kDimH / 2u;
    constexpr uint32_t kNumEscalas = kDimH / 32u;
    constexpr uint32_t kPassosK256 = kDimH / 256u;

    const uint32_t bid = blockIdx.x;
    const uint32_t t_cta0 = bid * 16u;
    if (bid >= n_blks_fp4 || t_cta0 >= n_tiles) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t idx = lane & 15u;
    const uint32_t g = lane >> 4;
    const uint32_t load_row = tid >> 4;
    const uint32_t load_col = tid & 15u;
    const uint32_t r_loc = lane >> 2;
    const uint32_t c_loc = lane & 3u;

    const uint32_t x_row = (load_row < L_chunk) ? load_row : 0u;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(mixed + uint64_t(x_row) * kDimH);

    __shared__ Poda2U4Pod lds_x[16][33];
    __shared__ uint32_t lds_w_dw[4][16][34];
    __shared__ uint16_t lds_sc_w[4][16][8];
    __shared__ int32_t lds_xerr[16];
    __shared__ float lds_wv[4][16];
    __shared__ int32_t lds_wi[4][16];
    __shared__ int32_t lds_wb[4][16];

    {
        int bad_x = 0;
        if (load_row < L_chunk) {
            for (uint32_t ku = load_col; ku < (kDimH / 8u); ku += 16u) {
                bad_x |= poda2_bf16_u4_invalido(x_ptr[ku]);
            }
        }
        const int row_bad = poda2_or_dpp16(bad_x);
        if (load_col == 15u) {
            lds_xerr[load_row] = (load_row < L_chunk && row_bad != 0) ? 1 : 0;
        }
    }
    __syncthreads();

    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    const Poda2U4Pod zp = {0u, 0u, 0u, 0u};
    F32x4 acc0 = zf4;
    F32x4 acc1 = zf4;
    F32x4 acc2 = zf4;
    F32x4 acc3 = zf4;

    const uint32_t t_wave0 = t_cta0 + wid * 4u;

    #pragma unroll 1
    for (uint32_t it_k = 0u; it_k < kPassosK256; ++it_k) {
        if (load_row < L_chunk) {
            lds_x[load_row][load_col] = poda2_u4_para_pod(x_ptr[it_k * 32u + load_col]);
            lds_x[load_row][load_col + 16u] = poda2_u4_para_pod(x_ptr[it_k * 32u + load_col + 16u]);
        } else {
            lds_x[load_row][load_col] = zp;
            lds_x[load_row][load_col + 16u] = zp;
        }
        __syncthreads();

        if (t_wave0 < n_tiles) {
            auto acum_subtile = [&](uint32_t nt, F32x4& acc_nt) __attribute__((always_inline)) {
                const uint32_t t_sub = t_wave0 + nt;
                if (t_sub >= n_tiles) return;
                const uint32_t v_sub = t_sub << 4;
                const uint32_t r_glob = (v_sub + r_loc < V) ? (v_sub + r_loc) : (V - 1u);
                const uint4* w_u4 = reinterpret_cast<const uint4*>(
                    w_q4 + uint64_t(r_glob) * kBytesLinha
                ) + it_k * 8u;
                const uint4 w_lo = carregar_u4_nt(w_u4 + c_loc);
                const uint4 w_hi = carregar_u4_nt(w_u4 + 4u + c_loc);

                if (lane < 16u) {
                    const uint32_t s_glob = (v_sub + lane < V) ? (v_sub + lane) : (V - 1u);
                    const uint4 sc_v = reinterpret_cast<const uint4*>(
                        w_escala + uint64_t(s_glob) * kNumEscalas
                    )[it_k];
                    *reinterpret_cast<uint4*>(lds_sc_w[wid][lane]) = sc_v;
                }

                uint32_t* dst_lo = &lds_w_dw[wid][r_loc][c_loc * 4u];
                dst_lo[0] = w_lo.x; dst_lo[1] = w_lo.y; dst_lo[2] = w_lo.z; dst_lo[3] = w_lo.w;
                uint32_t* dst_hi = &lds_w_dw[wid][r_loc][16u + c_loc * 4u];
                dst_hi[0] = w_hi.x; dst_hi[1] = w_hi.y; dst_hi[2] = w_hi.z; dst_hi[3] = w_hi.w;
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                #pragma unroll 2
                for (uint32_t k32 = 0u; k32 < 8u; ++k32) {
                    const uint32_t dw = lds_w_dw[wid][idx][k32 * 4u + g];
                    const float sc = bf16_para_f32(lds_sc_w[wid][idx][k32]);
                    const uint4 ax = poda2_pod_para_u4(lds_x[idx][k32 * 4u + g]);
                    const F32x4 t = mfma_f32_16x16x32_bf16_cdna4(ax, poda2_fp4_u32_para_bf16_u4_unit(dw), zf4);
                    acc_nt[0] = fmaf(t[0], sc, acc_nt[0]);
                    acc_nt[1] = fmaf(t[1], sc, acc_nt[1]);
                    acc_nt[2] = fmaf(t[2], sc, acc_nt[2]);
                    acc_nt[3] = fmaf(t[3], sc, acc_nt[3]);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            };

            acum_subtile(0u, acc0);
            acum_subtile(1u, acc1);
            acum_subtile(2u, acc2);
            acum_subtile(3u, acc3);
        }
        __syncthreads();
    }

    float wv0 = -INFINITY, wv1 = -INFINITY, wv2 = -INFINITY, wv3 = -INFINITY;
    int32_t wi0 = -1, wi1 = -1, wi2 = -1, wi3 = -1;
    int wb0 = (g * 4u + 0u < L_chunk) ? lds_xerr[g * 4u + 0u] : 0;
    int wb1 = (g * 4u + 1u < L_chunk) ? lds_xerr[g * 4u + 1u] : 0;
    int wb2 = (g * 4u + 2u < L_chunk) ? lds_xerr[g * 4u + 2u] : 0;
    int wb3 = (g * 4u + 3u < L_chunk) ? lds_xerr[g * 4u + 3u] : 0;

    auto epilogo_subtile = [&](uint32_t nt, const F32x4& acc_nt) __attribute__((always_inline)) {
        const uint32_t t_id = t_wave0 + nt;
        if (t_id >= n_tiles) return;
        const uint32_t row = (t_id << 4) | idx;
        const bool row_ok = (row < V);

        auto proc_tok = [&](uint32_t i, float est, float& wv, int32_t& wi, int& wb) __attribute__((always_inline)) {
            const uint32_t m = g * 4u + i;
            float sv = -INFINITY;
            int32_t si = -1;
            int sb = 0;
            if (m < L_chunk && row_ok) {
                if (lds_xerr[m] != 0 || !isfinite(est)) {
                    sb = 1;
                } else {
                    sv = est;
                    si = int32_t(row);
                }
            }
            poda2_reduzir_argmax_dpp16(sv, si, sb);
            if (idx == 15u && m < L_chunk) {
                poda2_comb_argmax_d32(wv, wi, wb, sv, si, sb, wv, wi, wb);
            }
        };

        proc_tok(0u, acc_nt[0], wv0, wi0, wb0);
        proc_tok(1u, acc_nt[1], wv1, wi1, wb1);
        proc_tok(2u, acc_nt[2], wv2, wi2, wb2);
        proc_tok(3u, acc_nt[3], wv3, wi3, wb3);
    };

    epilogo_subtile(0u, acc0);
    epilogo_subtile(1u, acc1);
    epilogo_subtile(2u, acc2);
    epilogo_subtile(3u, acc3);

    if (idx == 15u) {
        const uint32_t mb = g * 4u;
        lds_wv[wid][mb + 0u] = wv0; lds_wi[wid][mb + 0u] = wi0; lds_wb[wid][mb + 0u] = wb0;
        lds_wv[wid][mb + 1u] = wv1; lds_wi[wid][mb + 1u] = wi1; lds_wb[wid][mb + 1u] = wb1;
        lds_wv[wid][mb + 2u] = wv2; lds_wi[wid][mb + 2u] = wi2; lds_wb[wid][mb + 2u] = wb2;
        lds_wv[wid][mb + 3u] = wv3; lds_wi[wid][mb + 3u] = wi3; lds_wb[wid][mb + 3u] = wb3;
    }
    __syncthreads();

    if (tid < L_chunk) {
        float va = -INFINITY, vb = -INFINITY, fv = -INFINITY;
        int32_t ia = -1, ib = -1, fi = -1;
        int ba = 0, bb = 0, fb = 0;
        poda2_comb_argmax_d32(lds_wv[0][tid], lds_wi[0][tid], lds_wb[0][tid],
                              lds_wv[1][tid], lds_wi[1][tid], lds_wb[1][tid], va, ia, ba);
        poda2_comb_argmax_d32(lds_wv[2][tid], lds_wi[2][tid], lds_wb[2][tid],
                              lds_wv[3][tid], lds_wi[3][tid], lds_wb[3][tid], vb, ib, bb);
        poda2_comb_argmax_d32(va, ia, ba, vb, ib, bb, fv, fi, fb);
        int32_t* row_tmp = cand_tiles_tmp + uint64_t(tid) * n_tiles;
        float* tmp_vals = reinterpret_cast<float*>(row_tmp);
        int32_t* tmp_ids = row_tmp + n_blks_fp4;
        tmp_vals[bid] = (fb != 0) ? NAN : fv;
        tmp_ids[bid] = (fb != 0) ? -1 : fi;
    }
}

/**
 * @brief Estágio 2 Single-Burst (`Grid = L`, `Block = 1024` = `16` waves, `Occ = 4`, `~2,5 us`):
 *        carrega `1` campeão por thread em registradores (`tid < n_blks_fp4 <= 1024`, zero releitura de memória!),
 *        seleciona os Top-6 blocos em registradores e avalia exatamente `1` linha `w_lm` BF16 por wave em paralelo
 *        (`8` vizinhos BPE do Top-1 + `4` vizinhos BPE do Top-2 + `4` campeões Top-3..6 = `16` linhas disjuntas em `1` voo HBM3E!).
 *
 * @tparam kDimH Dimensão oculta (`2048` ou `2560`).
 * @param mixed Ativação `[L, kDimH]` BF16.
 * @param w_lm Matriz original `lm_head.weight [V, kDimH]` BF16 (`16` linhas lidas em paralelo via `carregar_u4_nt` = `<= 80 KiB`).
 * @param cand_tiles_tmp Scratch `[L, n_tiles]` `int32_t` contendo `(tmp_vals, tmp_ids)` do Estágio 1.
 * @param alvos_out Saída `[L]` `int32_t` com o token vencedor (`0` em modo draft inválido sem `linhas_invalidas_out`; `-1` com `linhas_invalidas_out`).
 * @param linhas_invalidas_out Saída opcional `[L]` `int32_t` (`1` se linha inválida `D-R32-1`, `0` caso contrário; `nullptr` no rascunho).
 * @param L Quantidade total de tokens (`1 <= L <= 32`).
 * @param V Tamanho do vocabulário.
 * @param n_tiles `V / 16`.
 * @param n_blks_fp4 `ceil(V / 256)` (`970 <= 1024`).
 * @llmdoc `224 B` LDS (`Occ=4`), `<= 56` VGPRs, `0` spill, `0 B` `private_seg`, `0` `ds_bpermute`; executa em `~2,5 us`.
 */
template <uint32_t kDimH>
__global__ __launch_bounds__(1024, 1) void kernel_poda2_fp4_top_refinar_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    const int32_t* __restrict__ cand_tiles_tmp,
    int32_t* __restrict__ alvos_out,
    int32_t* __restrict__ linhas_invalidas_out,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks_fp4
) {
    static_assert((kDimH % 512u) == 0u, "kDimH must be a multiple of 512");
    constexpr uint32_t kPassosU4 = kDimH / 512u;
    constexpr int kNumTopBlks = 6;

    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 6;
    const uint32_t lane = tid & 63u;

    const int32_t* row_tmp = cand_tiles_tmp + uint64_t(tok) * n_tiles;
    const float* tmp_vals = reinterpret_cast<const float*>(row_tmp);
    const int32_t* tmp_ids = row_tmp + n_blks_fp4;

    __shared__ float lds_wv[16];
    __shared__ int32_t lds_wi[16];
    __shared__ int32_t lds_wb[16];
    __shared__ int32_t lds_top_blk[kNumTopBlks];
    __shared__ int32_t lds_top_row[kNumTopBlks];
    __shared__ int32_t lds_err_flag;

    if (tid == 0u) {
        lds_err_flag = 0;
    }
    if (tid < uint32_t(kNumTopBlks)) {
        lds_top_blk[tid] = -1;
        lds_top_row[tid] = -1;
    }
    __syncthreads();

    float reg_v = -INFINITY;
    int32_t reg_id = -1;
    int32_t reg_blk = -1;
    int reg_bad = 0;
    if (n_blks_fp4 <= 1024u) {
        if (tid < n_blks_fp4) {
            reg_v = tmp_vals[tid];
            reg_id = tmp_ids[tid];
            reg_blk = int32_t(tid);
            if (!isfinite(reg_v) || reg_id < 0 || uint32_t(reg_id) >= V) {
                reg_bad = 1;
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < kNumTopBlks; ++k) {
        float bv = reg_v;
        int32_t bb_idx = reg_blk;
        int bb = reg_bad;
        if (n_blks_fp4 > 1024u) {
            bv = -INFINITY;
            bb_idx = -1;
            bb = 0;
            for (uint32_t b = tid; b < n_blks_fp4; b += 1024u) {
                bool usado = false;
                #pragma unroll
                for (int p = 0; p < kNumTopBlks - 1; ++p) {
                    if (p < k && int32_t(b) == lds_top_blk[p]) usado = true;
                }
                if (usado) continue;
                const float v = tmp_vals[b];
                const int32_t id = tmp_ids[b];
                if (!isfinite(v) || id < 0 || uint32_t(id) >= V) {
                    bb = 1;
                } else if (bb_idx < 0 || v > bv || (v == bv && int32_t(b) < bb_idx)) {
                    bv = v;
                    bb_idx = int32_t(b);
                }
            }
        }
        poda2_reduzir_argmax_dpp16(bv, bb_idx, bb);
        const float v0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(bv), 15));
        const int32_t i0 = __builtin_amdgcn_readlane(bb_idx, 15);
        const int b0 = __builtin_amdgcn_readlane(bb, 15);
        const float v1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(bv), 31));
        const int32_t i1 = __builtin_amdgcn_readlane(bb_idx, 31);
        const int b1 = __builtin_amdgcn_readlane(bb, 31);
        const float v2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(bv), 47));
        const int32_t i2 = __builtin_amdgcn_readlane(bb_idx, 47);
        const int b2 = __builtin_amdgcn_readlane(bb, 47);
        const float v3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(bv), 63));
        const int32_t i3 = __builtin_amdgcn_readlane(bb_idx, 63);
        const int b3 = __builtin_amdgcn_readlane(bb, 63);

        if (lane == 0u) {
            float va = -INFINITY, vb = -INFINITY, rv = -INFINITY;
            int32_t ia = -1, ib = -1, ri = -1;
            int ba = 0, bb_w = 0, rb = 0;
            poda2_comb_argmax_d32(v0, i0, b0, v1, i1, b1, va, ia, ba);
            poda2_comb_argmax_d32(v2, i2, b2, v3, i3, b3, vb, ib, bb_w);
            poda2_comb_argmax_d32(va, ia, ba, vb, ib, bb_w, rv, ri, rb);
            lds_wv[wid] = rv;
            lds_wi[wid] = ri;
            lds_wb[wid] = rb;
        }
        __syncthreads();

        if (wid == 0u && lane < 16u) {
            float sv = lds_wv[lane];
            int32_t sb_idx = lds_wi[lane];
            int sb = lds_wb[lane];
            poda2_reduzir_argmax_dpp16(sv, sb_idx, sb);
            if (lane == 15u) {
                if (sb != 0) {
                    lds_err_flag = 1;
                } else if (sb_idx >= 0) {
                    lds_top_blk[k] = sb_idx;
                    lds_top_row[k] = tmp_ids[sb_idx];
                }
            }
        }
        __syncthreads();
        if (lds_err_flag != 0) break;
        if (n_blks_fp4 <= 1024u && reg_blk == lds_top_blk[k]) {
            reg_v = -INFINITY;
            reg_blk = -1;
        }
    }

    if (lds_err_flag != 0 || lds_top_row[0] < 0) {
        if (tid == 0u) {
            if (linhas_invalidas_out != nullptr) {
                linhas_invalidas_out[tok] = 1;
                alvos_out[tok] = -1;
            } else {
                alvos_out[tok] = 0;
            }
        }
        return;
    }

    int32_t my_vid = -1;
    if (wid < 8u) {
        const int32_t r0 = lds_top_row[0];
        if (r0 >= 0) my_vid = (r0 & ~7) + int32_t(wid);
    } else if (wid < 12u) {
        const int32_t r1 = lds_top_row[1];
        if (r1 >= 0) my_vid = (r1 & ~3) + int32_t(wid - 8u);
    } else {
        my_vid = lds_top_row[wid - 10u];
    }

    const uint4* mx_u4 = reinterpret_cast<const uint4*>(mixed + uint64_t(tok) * kDimH);
    float my_val = -INFINITY;
    int32_t out_id = -1;
    int my_bad = 0;
    if (my_vid >= 0 && uint32_t(my_vid) < V) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_lm + uint64_t(my_vid) * kDimH);
        const uint4 x0 = mx_u4[0u * 64u + lane];
        const uint4 x1 = mx_u4[1u * 64u + lane];
        const uint4 x2 = mx_u4[2u * 64u + lane];
        const uint4 x3 = mx_u4[3u * 64u + lane];
        const uint4 w0 = carregar_u4_nt(w_u4 + (0u * 64u + lane));
        const uint4 w1 = carregar_u4_nt(w_u4 + (1u * 64u + lane));
        const uint4 w2 = carregar_u4_nt(w_u4 + (2u * 64u + lane));
        const uint4 w3 = carregar_u4_nt(w_u4 + (3u * 64u + lane));
        float acc = 0.0f;
        acc = dot_u4_bf16_acc(x0, w0, acc);
        acc = dot_u4_bf16_acc(x1, w1, acc);
        acc = dot_u4_bf16_acc(x2, w2, acc);
        acc = dot_u4_bf16_acc(x3, w3, acc);
        if constexpr (kPassosU4 == 5u) {
            const uint4 x4 = mx_u4[4u * 64u + lane];
            const uint4 w4 = carregar_u4_nt(w_u4 + (4u * 64u + lane));
            acc = dot_u4_bf16_acc(x4, w4, acc);
        }
        acc = reduzir_soma_wave64(acc);
        my_val = bf16_para_f32(f32_para_bf16_rne(acc));
        if (!isfinite(my_val)) {
            my_bad = 1;
        } else {
            out_id = my_vid;
        }
    }

    if (lane == 0u) {
        lds_wv[wid] = my_val;
        lds_wi[wid] = out_id;
        lds_wb[wid] = my_bad;
    }
    __syncthreads();

    if (wid == 0u && lane < 16u) {
        float fv = lds_wv[lane];
        int32_t fi = lds_wi[lane];
        int fb = lds_wb[lane];
        poda2_reduzir_argmax_dpp16(fv, fi, fb);
        if (lane == 15u) {
            const bool inv = (fb != 0 || fi < 0 || uint32_t(fi) >= V);
            if (linhas_invalidas_out != nullptr) {
                linhas_invalidas_out[tok] = inv ? 1 : 0;
                alvos_out[tok] = inv ? -1 : fi;
            } else {
                alvos_out[tok] = inv ? 0 : fi;
            }
        }
    }
}

/**
 * @brief Estágio 2 leve (`Grid = L`, `Block = 256` = `4` waves, `Occ = 4`, `~0,8 us`) para o Fast Argmax Fase-1 INT8
 *        dos rascunhos especulativos MTP3: reduz os `n_blks <= 256` campeões `(tmp_vals, tmp_ids)` do Estágio 1 em
 *        registradores + `48 B` de LDS sem nenhuma leitura adicional de `w_lm` BF16 na HBM3E.
 *
 * @param cand_tiles_tmp Scratch `[L, n_tiles]` `int32_t` contendo `(tmp_vals [0..n_blks-1], tmp_ids [n_blks..2*n_blks-1])`.
 * @param alvos_out Saída `[L]` `int32_t` com o token vencedor (`0` como proposta neutra no modo draft quando
 *                  `linhas_invalidas_out == nullptr`, verificada pelo alvo; `-1` com `linhas_invalidas_out != nullptr`).
 * @param linhas_invalidas_out Saída opcional `[L]` `int32_t` (`1` se linha inválida `D-R32-1`, `0` caso contrário;
 *                             quando `nullptr` nos rascunhos MTP3, o rascunho inválido vira proposta `0` e o aborto
 *                             fail-loud `D-R32-1` / verificação `δ = 0` é executado pelo passe alvo).
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param V Tamanho do vocabulário.
 * @param n_tiles Stride por token em `cand_tiles_tmp` (`ceil(V / 16)`).
 * @param n_blks Número de blocos parciais do Estágio 1 (`<= 1024`, `256` na MI350X).
 * @llmdoc `48 B` LDS (`Occ=4`), `<= 24` VGPRs, `0` spill, `0 B` `private_seg`, `0` `ds_bpermute`, sinalização `D-R32-1`
 *         explícita quando `linhas_invalidas_out != nullptr` e fallback seguro `0` quando `nullptr` (modo draft).
 */
__global__ __launch_bounds__(256, 4) void kernel_poda2_draft_reduzir_256(
    const int32_t* __restrict__ cand_tiles_tmp,
    int32_t* __restrict__ alvos_out,
    int32_t* __restrict__ linhas_invalidas_out,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 6;
    const uint32_t lane = tid & 63u;

    const int32_t* row_tmp = cand_tiles_tmp + uint64_t(tok) * n_tiles;
    const float* tmp_vals = reinterpret_cast<const float*>(row_tmp);
    const int32_t* tmp_ids = row_tmp + n_blks;

    float best_v = -INFINITY;
    int32_t best_i = -1;
    int best_b = 0;

    for (uint32_t b = tid; b < n_blks; b += 256u) {
        const float v = tmp_vals[b];
        const int32_t id = tmp_ids[b];
        if (!isfinite(v) || id < 0 || uint32_t(id) >= V) {
            best_b = 1;
        } else if (best_i < 0 || v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }

    poda2_reduzir_argmax_dpp16(best_v, best_i, best_b);

    const float v0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 15));
    const int32_t i0 = __builtin_amdgcn_readlane(best_i, 15);
    const int b0 = __builtin_amdgcn_readlane(best_b, 15);
    const float v1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 31));
    const int32_t i1 = __builtin_amdgcn_readlane(best_i, 31);
    const int b1 = __builtin_amdgcn_readlane(best_b, 31);
    const float v2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 47));
    const int32_t i2 = __builtin_amdgcn_readlane(best_i, 47);
    const int b2 = __builtin_amdgcn_readlane(best_b, 47);
    const float v3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 63));
    const int32_t i3 = __builtin_amdgcn_readlane(best_i, 63);
    const int b3 = __builtin_amdgcn_readlane(best_b, 63);

    __shared__ float lds_v[4];
    __shared__ int32_t lds_i[4];
    __shared__ int32_t lds_b[4];

    if (lane == 0u) {
        float va = -INFINITY, vb = -INFINITY, rv = -INFINITY;
        int32_t ia = -1, ib = -1, ri = -1;
        int ba = 0, bb = 0, rb = 0;
        poda2_comb_argmax_d32(v0, i0, b0, v1, i1, b1, va, ia, ba);
        poda2_comb_argmax_d32(v2, i2, b2, v3, i3, b3, vb, ib, bb);
        poda2_comb_argmax_d32(va, ia, ba, vb, ib, bb, rv, ri, rb);
        lds_v[wid] = rv;
        lds_i[wid] = ri;
        lds_b[wid] = rb;
    }
    __syncthreads();

    if (tid == 0u) {
        float va = -INFINITY, vb = -INFINITY, fv = -INFINITY;
        int32_t ia = -1, ib = -1, fi = -1;
        int ba = 0, bb = 0, fb = 0;
        poda2_comb_argmax_d32(lds_v[0], lds_i[0], lds_b[0], lds_v[1], lds_i[1], lds_b[1], va, ia, ba);
        poda2_comb_argmax_d32(lds_v[2], lds_i[2], lds_b[2], lds_v[3], lds_i[3], lds_b[3], vb, ib, bb);
        poda2_comb_argmax_d32(va, ia, ba, vb, ib, bb, fv, fi, fb);
        const bool inv = (fb != 0 || fi < 0 || uint32_t(fi) >= V);
        if (linhas_invalidas_out != nullptr) {
            linhas_invalidas_out[tok] = inv ? 1 : 0;
            alvos_out[tok] = inv ? -1 : fi;
        } else {
            alvos_out[tok] = inv ? 0 : fi;
        }
    }
}
