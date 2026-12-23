#pragma once
/**
 * @file mistral5_decode_fusoes.cuh
 * @brief Fusões CDNA4 (`gfx950` / AMD Instinct MI350X, 256 CUs, 160 KiB LDS/CU) para o caminho quente de decode/speculative do Mistral 5 Flash MXFP4.
 *
 * Conteúdo:
 * 1. **MoE `gate + down` Split-K (`Split-K = 4`) + Roteador/Agrupador Rápido (`WG = 256`)**:
 *    - `kernel_m5_gemm_bf16_gate_down_sk_fase1_nt` + `kernel_m5_gemm_bf16_gate_down_sk_fase2_nt` +
 *      `mk_m5_gemm_bf16_gate_down_sk_decode_nt`: eleva `gate_down` (`N = 2048 = 512 + 1536`, `K = 5632`)
 *      de `128` CTAs para `dim3(128, 4) = 512` CTAs (`2.0` CTAs/CU exatos em 256 CUs), suportando `M = 1..32`
 *      com double-buffer LDS (`33.5 KiB`, `Occ=4`), emitindo `logits_f32 [M, 512]` FP32 e `z_bf16 [M, 1536]` BF16.
 *    - `kernel_m5_moe_rotear_rapido_w256`, `kernel_m5_moe_agrupar_rapido_m16`, `kernel_m5_moe_agrupar_rapido_m32`,
 *      `kernel_m5_moe_rotear_agrupar_rapido_m16`, `kernel_m5_moe_rotear_agrupar_rapido_m32` e launchers C
 *      `mk_m5_moe_rotear_agrupar_fast`, `mk_m5_moe_rotear_rapido_w256`, `mk_m5_moe_agrupar_rapido`:
 *      roteamento `WG=256` (2 experts/thread) e agrupamento `WG=256` via bitmap de 512 bits (`uint64_t mask[8]` +
 *      `__ballot` + `__popcll` + prefix-sum em registradores, 100% determinístico em ordem crescente de `eid`),
 *      com fusão em 1 único disparo para `M = 1..4`.
 * 2. **Leitura Strided Zero-Unpack para GDP (`qkv_gate_db [M, 30880]`) e DSA (`qkv_idx [M, 8840]`)**:
 *    - GDP strided: `kernel_m5_gdp_conv1d_silu_strided_dec_bf16`, `kernel_m5_gdp_hh3_strided_fp32`,
 *      `kernel_m5_gdp_conv1d_spec_strided_bf16`, `kernel_m5_gdp_hh3_spec_strided_fp32`,
 *      `mk_m5_gdp_completo_strided_bf16` e `mk_m5_gdp_spec_strided_bf16` lendo diretamente a matriz fundida
 *      `[M, 30880]` (`28160 qkv | 2560 gate | 40 decay | 120 beta`), eliminando `unpack_gdp_qkv` e o 2º GEMM `w_decay_beta`.
 *    - DSA strided: `kernel_m5_dsa_kv_write_strided_fp8`, `kernel_m5_dsa_kv_write_strided_bf16`,
 *      `kernel_m5_dsa_indexer_k_write_strided_fp8` e seus launchers `mk_m5_dsa_*_strided_*` lendo diretamente
 *      `qkv_idx [M, 8840]` (`8192 Q | 256 K | 256 V | 128 ik | 8 iw`).
 * 3. **PODA2 Draft Fast Argmax Fase 1 (`mk_m5_poda2_draft_argmax_fase1_bf16`)**:
 *    - Reduz diretamente o argmax aproximado INT8 por bloco de `256` colunas do vocabulário (`1024` pares `(val, id)`
 *      para `V = 262144`) + redução final de `M` CTAs (`~2.5 us`), suportando `M = 1..32`, eliminando escrita de
 *      `hi_out [M, V]`, `coletar_cands`, `refinar_eval64` e `reduce64` nos rascunhos MTP (verificados 100% lossless
 *      `δ=0` pelo trunk depois), com detecção e propagação estrita D-R32-1 (`NaN`/`Inf`).
 *
 * Pré-requisito de inclusão:
 * - Deve ser incluído em `mistral5_kernels.hip` após o fechamento do `namespace` anônimo de helpers internos
 *   (para acesso a `bf16_para_f32`, `f32_para_bf16`, `carregar_u4_nt`, `dot2_bf16x2_f32`, `reduzir_soma_dpp16`,
 *   `broadcast_dpp16`, `reduzir_soma_wave64`, `reduzir_soma_halfwave32`, `reduzir_max_wave64`,
 *   `f32_para_fp8_e4m3fn`, `e8m0_para_f32`, `amax_para_e8m0`, `mfma_f32_16x16x32_bf16_cdna4`,
 *   `F32x4`, `U4Pod`, `u4_para_pod`, `pod_para_u4`, `kernel_m5_mamba2_onorm_bf16` e constantes `k*M5`).
 *
 * Restrições ELF/ISA CDNA4 (`gfx950`) cumpridas em todos os kernels:
 * - Zero `ds_bpermute` / `ds_permute` (reduções exclusivamente via DPP `mov_dpp`, `readlane` constante, `__ballot`/`__popcll` e LDS).
 * - Zero VGPR/SGPR spill, zero `private_segment_fixed_size`, `0` AGPR, `<= 128` VGPRs, propagação estrita D-R32-1.
 *
 * @package kernels.gfx950.mistral5_decode_fusoes
 * @llmdoc Módulo modular CDNA4 com fusões de decode/speculative (`gate_down` Split-K, roteador/agrupador rápido WG=256,
 *         GDP/DSA strided zero-unpack e PODA2 Draft Fast Argmax Fase 1) incluído por `mistral5_kernels.hip`.
 */

static constexpr int kGdpConvDimM5       = 28160; // 40*128 (Q) + 40*3*128 (K) + 40*3*64 (V)
static constexpr int kGdpGateDimM5       = 2560;  // 40*64 (wo_gate)
static constexpr int kGdpDecayDimM5      = 40;    // 40 (w_decay)
static constexpr int kGdpBetaDimM5       = 120;   // 40*3 (w_beta)
static constexpr int kGdpOffGateM5       = kGdpConvDimM5;                          // 28160
static constexpr int kGdpOffDecayM5      = kGdpOffGateM5 + kGdpGateDimM5;          // 30720
static constexpr int kGdpOffBetaM5       = kGdpOffDecayM5 + kGdpDecayDimM5;        // 30760
static constexpr int kGdpQkvGateDbDimM5  = kGdpOffBetaM5 + kGdpBetaDimM5;          // 30880

static constexpr int kDsaOffKM5          = 8192;  // 32*256 (Q)
static constexpr int kDsaOffVM5          = 8448;  // 8192 + 256 (K)
static constexpr int kDsaOffIdxKM5       = 8704;  // 8448 + 256 (V)
static constexpr int kDsaOffIdxWM5       = 8832;  // 8704 + 128 (ik)
static constexpr int kDsaQkvIdxDimM5     = 8840;  // 8832 + 8 (iw)

static constexpr int kGateDownNTotalM5   = kNumEspMoeM5 + kLatenteMoeM5;           // 2048
static constexpr int kGateDownSplitKM5   = 4;
static constexpr int kGateDownSliceU4M5  = (kDimOcultaM5 / 8) / kGateDownSplitKM5; // 704 / 4 = 176 uint4 = 11 * 16

/**
 * @brief Verifica se algum dos 8 elementos BF16 contidos em `u` é `NaN` ou `+/-Inf` (expoente `0xFF` em BF16).
 *
 * @param u Vetor `uint4` com 8 valores BF16 empacotados em 4 palavras de 32 bits.
 * @return `1` se existir ao menos um `NaN`/`Inf`, `0` se todos os 8 valores forem finitos.
 * @llmdoc Usa teste bitwise direto `(bits & 0x7F80) == 0x7F80` sem conversão para FP32 (D-R32-1).
 */
__device__ __forceinline__ int m5_bf16_u4_invalido(uint4 u) {
    auto par_bad = [](uint32_t w) -> int {
        return (((w & 0x7F80u) == 0x7F80u) || ((w & 0x7F800000u) == 0x7F800000u)) ? 1 : 0;
    };
    return par_bad(u.x) | par_bad(u.y) | par_bad(u.z) | par_bad(u.w);
}

/**
 * @brief Verifica se algum dos 2 elementos BF16 contidos em `w` é `NaN` ou `+/-Inf`.
 *
 * @param w Palavra `uint32_t` com 2 valores BF16.
 * @return `1` se houver `NaN`/`Inf`, `0` caso contrário.
 * @llmdoc Detecção D-R32-1 em 2 instruções bitwise por par de BF16.
 */
__device__ __forceinline__ int m5_bf16_u32_invalido(uint32_t w) {
    return (((w & 0x7F80u) == 0x7F80u) || ((w & 0x7F800000u) == 0x7F800000u)) ? 1 : 0;
}

/**
 * @brief Converte 8 pesos `int8_t` (empacotados em `d0, d1`) exatamente (`0-ULP`) em 8 BF16 empacotados em `uint4`.
 *
 * @param d0 4 primeiros `int8_t` empacotados em `uint32_t`.
 * @param d1 4 próximos `int8_t` empacotados em `uint32_t`.
 * @return Vetor `uint4` contendo 8 valores BF16 exatos prontos para `mfma_f32_16x16x32_bf16_cdna4`.
 * @llmdoc Todo inteiro em `[-128, 127]` tem representação BF16 bit-exata (16 bits baixos de FP32 são sempre zero).
 */
__device__ __forceinline__ uint4 m5_u32x2_i8_para_bf16_u4(uint32_t d0, uint32_t d1) {
    auto p2 = [](uint32_t w) -> uint32_t {
        const uint32_t ua = __float_as_uint(static_cast<float>(static_cast<int8_t>(w & 0xFFu))) >> 16;
        const uint32_t ub = __float_as_uint(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu))) & 0xFFFF0000u;
        return ua | ub;
    };
    return make_uint4(p2(d0), p2(d0 >> 16), p2(d1), p2(d1 >> 16));
}

/**
 * @brief Combina dois candidatos `(valor, indice, erro)` escolhendo o maior valor com desempate pelo menor índice e propagação D-R32-1.
 *
 * @param v0 Valor do candidato 0.
 * @param i0 Índice do candidato 0 (`< 0` significa vazio).
 * @param b0 Bandeira de erro D-R32-1 do candidato 0.
 * @param v1 Valor do candidato 1.
 * @param i1 Índice do candidato 1 (`< 0` significa vazio).
 * @param b1 Bandeira de erro D-R32-1 do candidato 1.
 * @param ov Valor vencedor de saída.
 * @param oi Índice vencedor de saída.
 * @param ob Bandeira de erro combinada (`b0 | b1`).
 * @llmdoc Operação associativa e determinística para reduções DPP16/readlane no PODA2 Draft Argmax.
 */
__device__ __forceinline__ void m5_comb_argmax_d32(
    float v0,
    int32_t i0,
    int b0,
    float v1,
    int32_t i1,
    int b1,
    float& ov,
    int32_t& oi,
    int& ob
) {
    ob = b0 | b1;
    if (i1 < 0) {
        ov = v0;
        oi = i0;
    } else if (i0 < 0 || v1 > v0 || (v1 == v0 && i1 < i0)) {
        ov = v1;
        oi = i1;
    } else {
        ov = v0;
        oi = i0;
    }
}

/**
 * @brief Redução OR inteira em 16 lanes via DPP16 (`mov_dpp`, zero `ds_bpermute`).
 *
 * @param v Valor inteiro (`0` ou `1`) da lane.
 * @return OR lógico das 16 lanes do grupo disponível na lane `lane % 16 == 15`.
 * @llmdoc Usado para consolidar flags D-R32-1 de finitude por linha sem LDS.
 */
__device__ __forceinline__ int m5_reduzir_or_dpp16(int v) {
    v |= __builtin_amdgcn_mov_dpp(v, 0x111, 0xF, 0xF, false);
    v |= __builtin_amdgcn_mov_dpp(v, 0x112, 0xF, 0xF, false);
    v |= __builtin_amdgcn_mov_dpp(v, 0x114, 0xF, 0xF, false);
    v |= __builtin_amdgcn_mov_dpp(v, 0x118, 0xF, 0xF, false);
    return v;
}

/**
 * @brief Redução argmax determinística em 16 lanes via DPP16 (`mov_dpp`, zero `ds_bpermute`).
 *
 * @param v Valor float32 da lane (atualizado com o vencedor na lane `lane % 16 == 15`).
 * @param id Índice int32 da lane (atualizado com o vencedor na lane `lane % 16 == 15`).
 * @param bad Bandeira D-R32-1 da lane (atualizada com o OR na lane `lane % 16 == 15`).
 * @llmdoc Executa 4 passos DPP16 (`row_shr:1,2,4,8`) preservando desempate pelo menor índice e propagação de erro.
 */
__device__ __forceinline__ void m5_reduzir_argmax_dpp16(float& v, int32_t& id, int& bad) {
    {
        const float pv   = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x111, 0xF, 0xF, false));
        const int32_t pi = __builtin_amdgcn_mov_dpp(id,  0x111, 0xF, 0xF, false);
        const int pb     = __builtin_amdgcn_mov_dpp(bad, 0x111, 0xF, 0xF, false);
        m5_comb_argmax_d32(v, id, bad, pv, pi, pb, v, id, bad);
    }
    {
        const float pv   = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x112, 0xF, 0xF, false));
        const int32_t pi = __builtin_amdgcn_mov_dpp(id,  0x112, 0xF, 0xF, false);
        const int pb     = __builtin_amdgcn_mov_dpp(bad, 0x112, 0xF, 0xF, false);
        m5_comb_argmax_d32(v, id, bad, pv, pi, pb, v, id, bad);
    }
    {
        const float pv   = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xF, 0xF, false));
        const int32_t pi = __builtin_amdgcn_mov_dpp(id,  0x114, 0xF, 0xF, false);
        const int pb     = __builtin_amdgcn_mov_dpp(bad, 0x114, 0xF, 0xF, false);
        m5_comb_argmax_d32(v, id, bad, pv, pi, pb, v, id, bad);
    }
    {
        const float pv   = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xF, 0xF, false));
        const int32_t pi = __builtin_amdgcn_mov_dpp(id,  0x118, 0xF, 0xF, false);
        const int pb     = __builtin_amdgcn_mov_dpp(bad, 0x118, 0xF, 0xF, false);
        m5_comb_argmax_d32(v, id, bad, pv, pi, pb, v, id, bad);
    }
}

// ============================================================================
// 1. ITEM (b): GATE+DOWN SPLIT-K=4 (512 CTAs) + ROTEADOR/AGRUPADOR RÁPIDO WG=256
// ============================================================================

/**
 * @brief Fase 1 da GEMM BF16 fundida `gate + moe_down` com `Split-K = 4` (`dim3(128, 4) = 512` CTAs = 2 CTAs/CU em 256 CUs).
 *
 * Cada fatia `sp in 0..3` percorre exatamente `1408` elementos BF16 (`176 uint4 = 11` passos de `BK = 128` BF16,
 * `4` waves × `32` BF16 = `44` MFMAs `16x16x32_bf16` por fatia) usando double-buffer LDS (`33.5 KiB`, `Occ=4`),
 * cargas non-temporal (`carregar_u4_nt`) 100% coalescidas (`256 B = 4` cache lines/linha) e suporte unificado a
 * `M = 1..32` (`acc0` para `0..15` e `acc1` condicional para `16..31`).
 *
 * @param x_bf16 Ativações `[M, 5632]` BF16 (`1 <= M <= 32`).
 * @param w_gd_bf16 Pesos fundidos `[2048, 5632]` BF16 (`0..511` = `gate`, `512..2047` = `moe_down`).
 * @param splitk_parc_f32 Buffer parcial `[M, 4, 2048]` FP32 (`<= 1 MiB` em `M = 32`).
 * @param M Número de tokens (`1..32`).
 * @llmdoc `34,304 B` (`33.5 KiB`) LDS (`Occ=4`), `<= 64` VGPRs, `0` AGPR, `0` spill, `0` `private_seg`, `0` `ds_bpermute`,
 *         100% determinístico (zero `atomicAdd` FP32).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_gate_down_sk_fase1_nt(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_gd_bf16,
    float* __restrict__ splitk_parc_f32,
    int M
) {
    const int n0 = static_cast<int>(blockIdx.x) * 16;
    const int sp = static_cast<int>(blockIdx.y);
    if (n0 >= kGateDownNTotalM5 || sp >= kGateDownSplitKM5) return;

    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int wid      = tid >> 6;                      // 0..3
    const int lane     = tid & 63;                      // 0..63
    const int idx      = lane & 15;                     // 0..15
    const int g        = lane >> 4;                     // 0..3
    const int load_row = tid >> 4;                      // 0..15
    const int load_col = tid & 15;                      // 0..15 (16 uint4 = 256 B contíguos!)

    const bool tem_hi = (M > 16);
    const int w_row   = n0 + load_row;
    const int x_row0  = (load_row < M) ? load_row : 0;
    const int x_row1  = (load_row + 16 < M) ? (load_row + 16) : 0;

    const uint4* w_ptr  = reinterpret_cast<const uint4*>(w_gd_bf16 + static_cast<int64_t>(w_row)  * kDimOcultaM5);
    const uint4* x_ptr0 = reinterpret_cast<const uint4*>(x_bf16    + static_cast<int64_t>(x_row0) * kDimOcultaM5);
    const uint4* x_ptr1 = reinterpret_cast<const uint4*>(x_bf16    + static_cast<int64_t>(x_row1) * kDimOcultaM5);

    __shared__ U4Pod lds_w[2][16][17];   //  8704 B (passo 17 -> 0 conflitos de banco)
    __shared__ U4Pod lds_x[2][32][17];   // 17408 B
    __shared__ float lds_red[4][32][16]; //  8192 B (Total = 34304 B = 33.5 KiB -> Occ=4!)

    const int ku_base = sp * kGateDownSliceU4M5; // sp * 176
    const int k0 = wid * 4 + g;                  // 0..15 (4 waves x 32 BF16 = 128 BF16/iter)

    // Prólogo: carrega iteração 0 em buf = 0
    lds_w[0][load_row][load_col] = u4_para_pod(carregar_u4_nt(w_ptr + ku_base + load_col));
    lds_x[0][load_row][load_col] = u4_para_pod(x_ptr0[ku_base + load_col]);
    if (tem_hi) {
        lds_x[0][16 + load_row][load_col] = u4_para_pod(x_ptr1[ku_base + load_col]);
    }
    __syncthreads();

    F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    // 176 uint4 / 16 uint4 = 11 iterações exatas (44 MFMAs de K=32 por fatia!)
    #pragma unroll 1
    for (int it = 0; it < 11; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;

        uint4 pw  = make_uint4(0u, 0u, 0u, 0u);
        uint4 px0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 px1 = make_uint4(0u, 0u, 0u, 0u);
        if (it + 1 < 11) {
            const int ku_n = ku_base + (it + 1) * 16;
            pw  = carregar_u4_nt(w_ptr + ku_n + load_col);
            px0 = x_ptr0[ku_n + load_col];
            if (tem_hi) {
                px1 = x_ptr1[ku_n + load_col];
            }
        }

        const uint4 b0 = pod_para_u4(lds_w[cur][idx][k0]);
        acc0 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_x[cur][idx][k0]), b0, acc0);
        if (tem_hi) {
            acc1 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_x[cur][16 + idx][k0]), b0, acc1);
        }

        if (it + 1 < 11) {
            lds_w[nxt][load_row][load_col] = u4_para_pod(pw);
            lds_x[nxt][load_row][load_col] = u4_para_pod(px0);
            if (tem_hi) {
                lds_x[nxt][16 + load_row][load_col] = u4_para_pod(px1);
            }
            __syncthreads();
        }
    }

    // Redução determinística das 4 waves em LDS
    lds_red[wid][g * 4 + 0][idx] = acc0[0];
    lds_red[wid][g * 4 + 1][idx] = acc0[1];
    lds_red[wid][g * 4 + 2][idx] = acc0[2];
    lds_red[wid][g * 4 + 3][idx] = acc0[3];
    if (tem_hi) {
        lds_red[wid][16 + g * 4 + 0][idx] = acc1[0];
        lds_red[wid][16 + g * 4 + 1][idx] = acc1[1];
        lds_red[wid][16 + g * 4 + 2][idx] = acc1[2];
        lds_red[wid][16 + g * 4 + 3][idx] = acc1[3];
    }
    __syncthreads();

    const int col = n0 + idx;
    if (wid == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int out_r = g * 4 + i;
            if (out_r < M) {
                const float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                  (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                splitk_parc_f32[(static_cast<int64_t>(out_r) * kGateDownSplitKM5 + sp) * kGateDownNTotalM5 + col] = val;
            }
        }
    } else if (wid == 1 && tem_hi) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int out_r = 16 + g * 4 + i;
            if (out_r < M) {
                const float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                  (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                splitk_parc_f32[(static_cast<int64_t>(out_r) * kGateDownSplitKM5 + sp) * kGateDownNTotalM5 + col] = val;
            }
        }
    }
}

/**
 * @brief Fase 2 da GEMM BF16 fundida `gate + moe_down` (`Split-K = 4`): reduz os 4 parciais e grava `logits_f32` e `z_bf16`.
 *
 * Grid: `dim3(8, M)`, Block: `dim3(256)` (`8 * 256 = 2048` colunas exatas).
 * Blocos `0..1` (`col < 512`) gravam `logits_f32 [M, 512]` FP32 e blocos `2..7` (`col >= 512`) gravam
 * `z_bf16 [M, 1536]` BF16, com zero divergência intra-CTA e redução binária determinística `(p0+p2)+(p1+p3)`.
 *
 * @param splitk_parc_f32 Buffer parcial `[M, 4, 2048]` FP32 gerado pela Fase 1.
 * @param logits_f32 Saída do roteador `[M, 512]` FP32.
 * @param z_bf16 Saída latente MoE `[M, 1536]` BF16.
 * @param M Número de tokens (`1..32`).
 * @llmdoc `0 B` LDS, `<= 16` VGPRs, `0` spill, `0` `ds_bpermute`, 100% coalescido (~2.5 us).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_gate_down_sk_fase2_nt(
    const float* __restrict__ splitk_parc_f32,
    float* __restrict__ logits_f32,
    uint16_t* __restrict__ z_bf16,
    int M
) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= M || col >= kGateDownNTotalM5) return;

    const float* base = splitk_parc_f32 + static_cast<int64_t>(tok) * (kGateDownSplitKM5 * kGateDownNTotalM5) + col;
    const float p0 = base[0 * kGateDownNTotalM5];
    const float p1 = base[1 * kGateDownNTotalM5];
    const float p2 = base[2 * kGateDownNTotalM5];
    const float p3 = base[3 * kGateDownNTotalM5];
    const float s  = (p0 + p2) + (p1 + p3);

    if (col < kNumEspMoeM5) {
        logits_f32[static_cast<int64_t>(tok) * kNumEspMoeM5 + col] = s;
    } else {
        z_bf16[static_cast<int64_t>(tok) * kLatenteMoeM5 + (col - kNumEspMoeM5)] = f32_para_bf16(s);
    }
}

/**
 * @brief Lança `gate + moe_down` BF16 Split-K (`Split-K = 4`, `512` CTAs saturando 256 CUs) para `M = 1..32`.
 *
 * @param x_bf16 Ativações `[M, 5632]` BF16.
 * @param w_gd_bf16 Pesos fundidos `[2048, 5632]` BF16 (`0..511` = `gate`, `512..2047` = `down`).
 * @param splitk_parc_f32 Scratch parcial FP32 `[M, 4, 2048]` (`<= 1 MiB` em `M = 32`).
 * @param logits_f32 Saída FP32 `[M, 512]`.
 * @param z_bf16 Saída BF16 `[M, 1536]`.
 * @param M Número de tokens (`1..32`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso ou `M == 0`, `-1` se ponteiros/parâmetros inválidos).
 * @llmdoc Satura 256 CUs (`512` CTAs = 2 CTAs/CU exatos), 100% HIP-Graph-safe, `<= 1 ULP` BF16 (contrato D-R28-2).
 */
extern "C" int mk_m5_gemm_bf16_gate_down_sk_decode_nt(
    const void* x_bf16,
    const void* w_gd_bf16,
    void* splitk_parc_f32,
    void* logits_f32,
    void* z_bf16,
    int M,
    void* stream
) {
    if (M < 0 || M > 32) return -1;
    if (M == 0) return 0;
    if (!x_bf16 || !w_gd_bf16 || !splitk_parc_f32 || !logits_f32 || !z_bf16) return -1;

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_gate_down_sk_fase1_nt,
        dim3(kGateDownNTotalM5 / 16, kGateDownSplitKM5), dim3(256), 0, st,
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(w_gd_bf16),
        static_cast<float*>(splitk_parc_f32),
        M
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_gate_down_sk_fase2_nt,
        dim3(kGateDownNTotalM5 / 256, M), dim3(256), 0, st,
        static_cast<const float*>(splitk_parc_f32),
        static_cast<float*>(logits_f32),
        static_cast<uint16_t*>(z_bf16),
        M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Helper de redução máxima `(ord, tie)` intra-wave64 usando exclusivamente DPP16 + `readlane` constante.
 *
 * @param bo Chave ordenada uint32 da lane (atualizada com o máximo da wave).
 * @param bt Chave de desempate `511 - e` da lane (atualizada com o vencedor da wave).
 * @llmdoc Zero `ds_bpermute`; desempate determinístico estrito pelo menor índice de especialista.
 */
__device__ __forceinline__ void m5_reduzir_max_roteador_wave64(uint32_t& bo, uint32_t& bt) {
    {
        const uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x111, 0xF, 0xF, false));
        const uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x111, 0xF, 0xF, false));
        if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
    }
    {
        const uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x112, 0xF, 0xF, false));
        const uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x112, 0xF, 0xF, false));
        if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
    }
    {
        const uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x114, 0xF, 0xF, false));
        const uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x114, 0xF, 0xF, false));
        if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
    }
    {
        const uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x118, 0xF, 0xF, false));
        const uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x118, 0xF, 0xF, false));
        if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
    }

    uint32_t o0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 15));
    uint32_t t0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 15));
    const uint32_t o1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 31));
    const uint32_t t1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 31));
    uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 47));
    uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 47));
    const uint32_t o3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 63));
    const uint32_t t3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 63));
    if (o1 > o0 || (o1 == o0 && t1 > t0)) { o0 = o1; t0 = t1; }
    if (o3 > o2 || (o3 == o2 && t3 > t2)) { o2 = o3; t2 = t3; }
    if (o2 > o0 || (o2 == o0 && t2 > t0)) { o0 = o2; t0 = t2; }
    bo = o0;
    bt = t0;
}

/**
 * @brief Roteador MoE sigmoide normalizado top-10 acelerado com `WG = 256` (4 waves/CTA = apenas 2 experts/thread!).
 *
 * Grid: `dim3(M)`, Block: `dim3(256)` (`4` waves cooperam nos 512 especialistas do token `blockIdx.x`).
 * Corta 4× o trabalho sequencial por thread em relação à versão 1-wave (`8 -> 2` experts/thread),
 * usando apenas `36 B` de LDS e `<= 24` VGPRs, mantendo paridade `0-ULP` bit-idêntica a `kernel_m5_moe_rotear_sigmoid_topk10`.
 *
 * @param logits Logits FP32 `[M, 512]`.
 * @param biases Vieses FP32 `[512]`.
 * @param topk_ids Saída int32 `[M, 10]`.
 * @param topk_weights Saída float32 `[M, 10]`.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens.
 * @llmdoc `36 B` LDS (`Occ=4`), `<= 24` VGPRs, `0` spill, `0` `private_seg`, `0` `ds_bpermute`, `0-ULP` determinístico.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_rotear_rapido_w256(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    float routed_scale,
    int M
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63
    const float* row = logits + static_cast<int64_t>(tok) * kNumEspMoeM5;

    auto chave_ord = [](float key) -> uint32_t {
        const uint32_t u = isnan(key) ? 0x7F800000u : __float_as_uint(key);
        return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    };

    const int e0 = tid;
    const int e1 = tid + 256;
    const float lg0 = row[e0];
    const float lg1 = row[e1];
    uint32_t ord0 = chave_ord(lg0 + biases[e0]);
    uint32_t ord1 = chave_ord(lg1 + biases[e1]);
    uint32_t tie0 = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e0);
    uint32_t tie1 = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e1);

    __shared__ uint32_t lds_wo[4];  // 16 B
    __shared__ uint32_t lds_wt[4];  // 16 B
    __shared__ float    lds_win_lg; //  4 B (Total = 36 B!)

    int32_t my_id  = 0;
    float   my_sig = 0.0f;
    float   soma_sig = 0.0f;

    #pragma unroll 1
    for (int k = 0; k < kTopKMoeM5; ++k) {
        uint32_t bo = ord0;
        uint32_t bt = tie0;
        if (ord1 > bo || (ord1 == bo && tie1 > bt)) {
            bo = ord1;
            bt = tie1;
        }
        m5_reduzir_max_roteador_wave64(bo, bt);
        if (lane == 0) {
            lds_wo[wid] = bo;
            lds_wt[wid] = bt;
        }
        __syncthreads();

        uint32_t o0 = lds_wo[0], t0 = lds_wt[0];
        const uint32_t o1 = lds_wo[1], t1 = lds_wt[1];
        uint32_t o2 = lds_wo[2], t2 = lds_wt[2];
        const uint32_t o3 = lds_wo[3], t3 = lds_wt[3];
        if (o1 > o0 || (o1 == o0 && t1 > t0)) { o0 = o1; t0 = t1; }
        if (o3 > o2 || (o3 == o2 && t3 > t2)) { o2 = o3; t2 = t3; }
        if (o2 > o0 || (o2 == o0 && t2 > t0)) { o0 = o2; t0 = t2; }

        const int win_e = kNumEspMoeM5 - 1 - static_cast<int>(t0);
        if (tid == (win_e & 255)) {
            if (win_e < 256) {
                ord0 = 0u;
                tie0 = 0u;
                lds_win_lg = lg0;
            } else {
                ord1 = 0u;
                tie1 = 0u;
                lds_win_lg = lg1;
            }
        }
        __syncthreads();

        const float sg = 1.0f / (1.0f + expf(-lds_win_lg));
        soma_sig += sg;
        if (tid == k) {
            my_id  = win_e;
            my_sig = sg;
        }
    }

    if (tid < kTopKMoeM5) {
        const float inv_s = (soma_sig > 0.0f) ? (routed_scale / soma_sig) : 0.0f;
        topk_ids[static_cast<int64_t>(tok) * kTopKMoeM5 + tid]     = my_id;
        topk_weights[static_cast<int64_t>(tok) * kTopKMoeM5 + tid] = my_sig * inv_s;
    }
}

/**
 * @brief Agrupador MoE rápido em GPU (`WG = 256`, `stride_tks = 16`, `M <= 16`) via bitmap de 512 bits + `__popcll`.
 *
 * Elimina 100% o laço serial `O(64)` e reduz de 4 para 2 barreiras `__syncthreads()`:
 * constrói `lds_mask[8]` via `__ballot(lds_cnt[e] > 0)`, executa prefix-sum de 8 palavras com `__popcll`
 * em registradores e emite `uniq_eid`, `uniq_cnt` e `uniq_tks` em ordem estritamente crescente de `eid`.
 *
 * @param topk_ids Índices `[M, 10]` int32.
 * @param uniq_eid Saída `[M * 10]` int32 com especialistas únicos em ordem crescente.
 * @param uniq_cnt Saída `[M * 10]` int32 (`1..16`).
 * @param uniq_tks Saída `[M * 10, 16]` int32 (stride `16`).
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param M Número de tokens (`1..16`).
 * @llmdoc `10,304 B` (`10.06 KiB`) LDS (`Occ=4`), `<= 32` VGPRs, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_agrupar_rapido_m16(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ uniq_eid,
    int32_t* __restrict__ uniq_cnt,
    int32_t* __restrict__ uniq_tks,
    int32_t* __restrict__ d_n_unicos,
    int M
) {
    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int wid   = tid >> 6;                      // 0..3
    const int lane  = tid & 63;                      // 0..63
    const int total = M * kTopKMoeM5;                // <= 160

    __shared__ uint32_t lds_cnt[kNumEspMoeM5];     // 2048 B
    __shared__ uint8_t  lds_tks[kNumEspMoeM5][16]; // 8192 B
    __shared__ uint64_t lds_mask[8];               //   64 B (Total = 10304 B = 10.06 KiB!)

    lds_cnt[tid]       = 0u;
    lds_cnt[tid + 256] = 0u;
    __syncthreads();

    if (tid < total) {
        const int e = topk_ids[tid];
        if (e >= 0 && e < kNumEspMoeM5) {
            const uint32_t pos = atomicAdd(&lds_cnt[e], 1u);
            if (pos < 16u) {
                lds_tks[e][pos] = static_cast<uint8_t>(tid);
            }
        }
    }
    __syncthreads();

    // Bitmap de 512 bits sem atômicos via __ballot (8 palavras de 64 bits)
    const int e_lo = wid * 64 + lane;
    const int e_hi = 256 + e_lo;
    const uint32_t c_lo = lds_cnt[e_lo];
    const uint32_t c_hi = lds_cnt[e_hi];
    const uint64_t m_lo = __ballot(c_lo > 0u);
    const uint64_t m_hi = __ballot(c_hi > 0u);
    if (lane == 0) {
        lds_mask[wid]     = m_lo;
        lds_mask[4 + wid] = m_hi;
    }
    __syncthreads();

    // Prefix-sum em O(1) de 8 palavras via __popcll em registradores (zero loop serial!)
    const uint32_t p0 = static_cast<uint32_t>(__popcll(lds_mask[0]));
    const uint32_t p1 = static_cast<uint32_t>(__popcll(lds_mask[1]));
    const uint32_t p2 = static_cast<uint32_t>(__popcll(lds_mask[2]));
    const uint32_t p3 = static_cast<uint32_t>(__popcll(lds_mask[3]));
    const uint32_t p4 = static_cast<uint32_t>(__popcll(lds_mask[4]));
    const uint32_t p5 = static_cast<uint32_t>(__popcll(lds_mask[5]));
    const uint32_t p6 = static_cast<uint32_t>(__popcll(lds_mask[6]));
    const uint32_t p7 = static_cast<uint32_t>(__popcll(lds_mask[7]));

    const uint32_t o1 = p0;
    const uint32_t o2 = o1 + p1;
    const uint32_t o3 = o2 + p2;
    const uint32_t o4 = o3 + p3;
    const uint32_t o5 = o4 + p4;
    const uint32_t o6 = o5 + p5;
    const uint32_t o7 = o6 + p6;
    const uint32_t tot_nu = o7 + p7;

    if (tid == 0) {
        d_n_unicos[0] = static_cast<int32_t>(tot_nu);
    }

    const uint64_t below = (1ULL << lane) - 1ULL;
    const uint32_t off_lo = (wid == 0) ? 0u : ((wid == 1) ? o1 : ((wid == 2) ? o2 : o3));
    const uint32_t off_hi = (wid == 0) ? o4 : ((wid == 1) ? o5 : ((wid == 2) ? o6 : o7));

    if (c_lo > 0u) {
        const uint32_t u = off_lo + static_cast<uint32_t>(__popcll(m_lo & below));
        const uint32_t c = (c_lo > 16u) ? 16u : c_lo;
        uniq_eid[u] = e_lo;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * 16;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds_tks[e_lo][j]);
        }
    }
    if (c_hi > 0u) {
        const uint32_t u = off_hi + static_cast<uint32_t>(__popcll(m_hi & below));
        const uint32_t c = (c_hi > 16u) ? 16u : c_hi;
        uniq_eid[u] = e_hi;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * 16;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds_tks[e_hi][j]);
        }
    }
}

/**
 * @brief Agrupador MoE rápido em GPU (`WG = 256`, `stride_tks = 32`, `M <= 32`) via bitmap de 512 bits + `__popcll`.
 *
 * Mesma arquitetura bitmap de 512 bits + `__ballot` + `__popcll` de `kernel_m5_moe_agrupar_rapido_m16`,
 * escalada para `M * 10 <= 320` com `uint16_t lds_tks[512][32]` (`34.06 KiB` LDS -> `Occ=4` em 160 KiB CDNA4!).
 *
 * @param topk_ids Índices `[M, 10]` int32.
 * @param uniq_eid Saída `[M * 10]` int32 com especialistas únicos em ordem crescente.
 * @param uniq_cnt Saída `[M * 10]` int32 (`1..32`).
 * @param uniq_tks Saída `[M * 10, 32]` int32 (stride `32`).
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param M Número de tokens (`1..32`).
 * @llmdoc `34,880 B` (`34.06 KiB`) LDS (`Occ=4`), `<= 32` VGPRs, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_agrupar_rapido_m32(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ uniq_eid,
    int32_t* __restrict__ uniq_cnt,
    int32_t* __restrict__ uniq_tks,
    int32_t* __restrict__ d_n_unicos,
    int M
) {
    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int wid   = tid >> 6;                      // 0..3
    const int lane  = tid & 63;                      // 0..63
    const int total = M * kTopKMoeM5;                // <= 320

    __shared__ uint32_t lds_cnt[kNumEspMoeM5];     //  2048 B
    __shared__ uint16_t lds_tks[kNumEspMoeM5][32]; // 32768 B
    __shared__ uint64_t lds_mask[8];               //    64 B (Total = 34880 B = 34.06 KiB -> Occ=4!)

    lds_cnt[tid]       = 0u;
    lds_cnt[tid + 256] = 0u;
    __syncthreads();

    for (int tk = tid; tk < total; tk += 256) {
        const int e = topk_ids[tk];
        if (e >= 0 && e < kNumEspMoeM5) {
            const uint32_t pos = atomicAdd(&lds_cnt[e], 1u);
            if (pos < 32u) {
                lds_tks[e][pos] = static_cast<uint16_t>(tk);
            }
        }
    }
    __syncthreads();

    const int e_lo = wid * 64 + lane;
    const int e_hi = 256 + e_lo;
    const uint32_t c_lo = lds_cnt[e_lo];
    const uint32_t c_hi = lds_cnt[e_hi];
    const uint64_t m_lo = __ballot(c_lo > 0u);
    const uint64_t m_hi = __ballot(c_hi > 0u);
    if (lane == 0) {
        lds_mask[wid]     = m_lo;
        lds_mask[4 + wid] = m_hi;
    }
    __syncthreads();

    const uint32_t p0 = static_cast<uint32_t>(__popcll(lds_mask[0]));
    const uint32_t p1 = static_cast<uint32_t>(__popcll(lds_mask[1]));
    const uint32_t p2 = static_cast<uint32_t>(__popcll(lds_mask[2]));
    const uint32_t p3 = static_cast<uint32_t>(__popcll(lds_mask[3]));
    const uint32_t p4 = static_cast<uint32_t>(__popcll(lds_mask[4]));
    const uint32_t p5 = static_cast<uint32_t>(__popcll(lds_mask[5]));
    const uint32_t p6 = static_cast<uint32_t>(__popcll(lds_mask[6]));
    const uint32_t p7 = static_cast<uint32_t>(__popcll(lds_mask[7]));

    const uint32_t o1 = p0;
    const uint32_t o2 = o1 + p1;
    const uint32_t o3 = o2 + p2;
    const uint32_t o4 = o3 + p3;
    const uint32_t o5 = o4 + p4;
    const uint32_t o6 = o5 + p5;
    const uint32_t o7 = o6 + p6;
    const uint32_t tot_nu = o7 + p7;

    if (tid == 0) {
        d_n_unicos[0] = static_cast<int32_t>(tot_nu);
    }

    const uint64_t below = (1ULL << lane) - 1ULL;
    const uint32_t off_lo = (wid == 0) ? 0u : ((wid == 1) ? o1 : ((wid == 2) ? o2 : o3));
    const uint32_t off_hi = (wid == 0) ? o4 : ((wid == 1) ? o5 : ((wid == 2) ? o6 : o7));

    if (c_lo > 0u) {
        const uint32_t u = off_lo + static_cast<uint32_t>(__popcll(m_lo & below));
        const uint32_t c = (c_lo > 32u) ? 32u : c_lo;
        uniq_eid[u] = e_lo;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * 32;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds_tks[e_lo][j]);
        }
    }
    if (c_hi > 0u) {
        const uint32_t u = off_hi + static_cast<uint32_t>(__popcll(m_hi & below));
        const uint32_t c = (c_hi > 32u) ? 32u : c_hi;
        uniq_eid[u] = e_hi;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * 32;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds_tks[e_hi][j]);
        }
    }
}

/**
 * @brief Kernel fundido 1-disparo `rotear + agrupar` (`WG = 256`, `stride_tks = 16`) para `M = 1..4` (zero round-trip global!).
 *
 * Para `M == 1`, todas as 4 waves cooperam (2 experts/thread) e já agrupam via bitmap de 512 bits em LDS no mesmo CTA.
 * Para `2 <= M <= 4`, cada uma das `M` waves roteia 1 token em paralelo (zero `__syncthreads()` durante o top-10),
 * grava `topk_ids`/`topk_weights`, popula `lds_cnt`/`lds_tks` e reduz o bitmap `lds_mask[8]` via `__ballot` + `__popcll`!
 *
 * @param logits Logits FP32 `[M, 512]`.
 * @param biases Vieses FP32 `[512]`.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_weights Saída `[M, 10]` float32.
 * @param uniq_eid Saída `[M * 10]` int32 em ordem crescente de `eid`.
 * @param uniq_cnt Saída `[M * 10]` int32 (`1..16`).
 * @param uniq_tks Saída `[M * 10, 16]` int32.
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens (`1..4`).
 * @llmdoc `10,340 B` (`10.10 KiB`) LDS (`Occ=4`), `<= 48` VGPRs, `0` spill, `0` `private_seg`, `0` `ds_bpermute`, 1 único launch.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_rotear_agrupar_rapido_m16(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ uniq_eid,
    int32_t* __restrict__ uniq_cnt,
    int32_t* __restrict__ uniq_tks,
    int32_t* __restrict__ d_n_unicos,
    float routed_scale,
    int M
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63

    __shared__ uint32_t lds_cnt[kNumEspMoeM5];     // 2048 B
    __shared__ uint8_t  lds_tks[kNumEspMoeM5][16]; // 8192 B
    __shared__ uint64_t lds_mask[8];               //   64 B
    __shared__ uint32_t lds_wo[4];                 //   16 B
    __shared__ uint32_t lds_wt[4];                 //   16 B
    __shared__ float    lds_win_lg;                //    4 B (Total = 10340 B = 10.10 KiB -> Occ=4!)

    lds_cnt[tid]       = 0u;
    lds_cnt[tid + 256] = 0u;
    __syncthreads();

    auto chave_ord = [](float key) -> uint32_t {
        const uint32_t u = isnan(key) ? 0x7F800000u : __float_as_uint(key);
        return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    };

    if (M == 1) {
        const int e0 = tid;
        const int e1 = tid + 256;
        const float lg0 = logits[e0];
        const float lg1 = logits[e1];
        uint32_t ord0 = chave_ord(lg0 + biases[e0]);
        uint32_t ord1 = chave_ord(lg1 + biases[e1]);
        uint32_t tie0 = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e0);
        uint32_t tie1 = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e1);

        int32_t my_id = 0;
        float my_sig  = 0.0f;
        float soma_sig = 0.0f;

        #pragma unroll 1
        for (int k = 0; k < kTopKMoeM5; ++k) {
            uint32_t bo = ord0;
            uint32_t bt = tie0;
            if (ord1 > bo || (ord1 == bo && tie1 > bt)) { bo = ord1; bt = tie1; }
            m5_reduzir_max_roteador_wave64(bo, bt);
            if (lane == 0) {
                lds_wo[wid] = bo;
                lds_wt[wid] = bt;
            }
            __syncthreads();

            uint32_t o0 = lds_wo[0], t0 = lds_wt[0];
            const uint32_t o1 = lds_wo[1], t1 = lds_wt[1];
            uint32_t o2 = lds_wo[2], t2 = lds_wt[2];
            const uint32_t o3 = lds_wo[3], t3 = lds_wt[3];
            if (o1 > o0 || (o1 == o0 && t1 > t0)) { o0 = o1; t0 = t1; }
            if (o3 > o2 || (o3 == o2 && t3 > t2)) { o2 = o3; t2 = t3; }
            if (o2 > o0 || (o2 == o0 && t2 > t0)) { o0 = o2; t0 = t2; }

            const int win_e = kNumEspMoeM5 - 1 - static_cast<int>(t0);
            if (tid == (win_e & 255)) {
                if (win_e < 256) {
                    ord0 = 0u;
                    tie0 = 0u;
                    lds_win_lg = lg0;
                } else {
                    ord1 = 0u;
                    tie1 = 0u;
                    lds_win_lg = lg1;
                }
            }
            __syncthreads();

            const float sg = 1.0f / (1.0f + expf(-lds_win_lg));
            soma_sig += sg;
            if (tid == k) {
                my_id  = win_e;
                my_sig = sg;
            }
        }

        if (tid < kTopKMoeM5) {
            const float inv_s = (soma_sig > 0.0f) ? (routed_scale / soma_sig) : 0.0f;
            topk_ids[tid]     = my_id;
            topk_weights[tid] = my_sig * inv_s;
            lds_cnt[my_id]    = 1u;
            lds_tks[my_id][0] = static_cast<uint8_t>(tid);
        }
        __syncthreads();
    } else {
        // 2 <= M <= 4: 1 wave64 por token em paralelo, zero __syncthreads() durante o top-10!
        if (wid < M) {
            const int tok = wid;
            const float* row = logits + static_cast<int64_t>(tok) * kNumEspMoeM5;
            uint32_t ord_loc[8];
            uint32_t tie_loc[8];
            float logs_loc[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = lane + j * 64;
                const float lg = row[e];
                logs_loc[j] = lg;
                ord_loc[j]  = chave_ord(lg + biases[e]);
                tie_loc[j]  = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e);
            }

            int32_t my_id = 0;
            float my_sig  = 0.0f;
            float soma_sig = 0.0f;
            #pragma unroll 1
            for (int k = 0; k < kTopKMoeM5; ++k) {
                uint32_t bo = 0u, bt = 0u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ord_loc[j] > bo || (ord_loc[j] == bo && tie_loc[j] > bt)) {
                        bo = ord_loc[j];
                        bt = tie_loc[j];
                    }
                }
                m5_reduzir_max_roteador_wave64(bo, bt);
                const int win_e    = kNumEspMoeM5 - 1 - static_cast<int>(bt);
                const int win_lane = win_e & 63;
                const int win_j    = win_e >> 6;
                float win_lg = 0.0f;
                if (lane == win_lane) {
                    // Loop desenrolado evita 100% indexação dinâmica em private_segment!
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j == win_j) {
                            ord_loc[j] = 0u;
                            tie_loc[j] = 0u;
                            win_lg = logs_loc[j];
                        }
                    }
                }
                const float lg_bcast = reduzir_soma_wave64(win_lg);
                const float sg = 1.0f / (1.0f + expf(-lg_bcast));
                soma_sig += sg;
                if (lane == k) {
                    my_id  = win_e;
                    my_sig = sg;
                }
            }
            if (lane < kTopKMoeM5) {
                const float inv_s = (soma_sig > 0.0f) ? (routed_scale / soma_sig) : 0.0f;
                const int tk = tok * kTopKMoeM5 + lane;
                topk_ids[tk]     = my_id;
                topk_weights[tk] = my_sig * inv_s;
                const uint32_t pos = atomicAdd(&lds_cnt[my_id], 1u);
                if (pos < 16u) {
                    lds_tks[my_id][pos] = static_cast<uint8_t>(tk);
                }
            }
        }
        __syncthreads();
    }

    const int e_lo = wid * 64 + lane;
    const int e_hi = 256 + e_lo;
    const uint32_t c_lo = lds_cnt[e_lo];
    const uint32_t c_hi = lds_cnt[e_hi];
    const uint64_t m_lo = __ballot(c_lo > 0u);
    const uint64_t m_hi = __ballot(c_hi > 0u);
    if (lane == 0) {
        lds_mask[wid]     = m_lo;
        lds_mask[4 + wid] = m_hi;
    }
    __syncthreads();

    const uint32_t p0 = static_cast<uint32_t>(__popcll(lds_mask[0]));
    const uint32_t p1 = static_cast<uint32_t>(__popcll(lds_mask[1]));
    const uint32_t p2 = static_cast<uint32_t>(__popcll(lds_mask[2]));
    const uint32_t p3 = static_cast<uint32_t>(__popcll(lds_mask[3]));
    const uint32_t p4 = static_cast<uint32_t>(__popcll(lds_mask[4]));
    const uint32_t p5 = static_cast<uint32_t>(__popcll(lds_mask[5]));
    const uint32_t p6 = static_cast<uint32_t>(__popcll(lds_mask[6]));
    const uint32_t p7 = static_cast<uint32_t>(__popcll(lds_mask[7]));

    const uint32_t o1 = p0;
    const uint32_t o2 = o1 + p1;
    const uint32_t o3 = o2 + p2;
    const uint32_t o4 = o3 + p3;
    const uint32_t o5 = o4 + p4;
    const uint32_t o6 = o5 + p5;
    const uint32_t o7 = o6 + p6;
    const uint32_t tot_nu = o7 + p7;

    if (tid == 0) {
        d_n_unicos[0] = static_cast<int32_t>(tot_nu);
    }

    const uint64_t below = (1ULL << lane) - 1ULL;
    const uint32_t off_lo = (wid == 0) ? 0u : ((wid == 1) ? o1 : ((wid == 2) ? o2 : o3));
    const uint32_t off_hi = (wid == 0) ? o4 : ((wid == 1) ? o5 : ((wid == 2) ? o6 : o7));

    if (c_lo > 0u) {
        const uint32_t u = off_lo + static_cast<uint32_t>(__popcll(m_lo & below));
        const uint32_t c = (c_lo > 16u) ? 16u : c_lo;
        uniq_eid[u] = e_lo;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * 16;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds_tks[e_lo][j]);
        }
    }
    if (c_hi > 0u) {
        const uint32_t u = off_hi + static_cast<uint32_t>(__popcll(m_hi & below));
        const uint32_t c = (c_hi > 16u) ? 16u : c_hi;
        uniq_eid[u] = e_hi;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * 16;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds_tks[e_hi][j]);
        }
    }
}

/**
 * @brief Kernel fundido 1-disparo `rotear + agrupar` (`WG = 256`, `stride_tks = 32`) para `M = 1..4`.
 *
 * Versão gêmea de `kernel_m5_moe_rotear_agrupar_rapido_m16` gravando `uniq_tks` com passo `32` (`[M*10, 32]`),
 * mantendo `4.10 KiB` LDS (`M <= 4` tem no máximo 4 entradas/especialista!) e `Occ=4`.
 *
 * @param logits Logits FP32 `[M, 512]`.
 * @param biases Vieses FP32 `[512]`.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_weights Saída `[M, 10]` float32.
 * @param uniq_eid Saída `[M * 10]` int32 em ordem crescente de `eid`.
 * @param uniq_cnt Saída `[M * 10]` int32 (`1..4`).
 * @param uniq_tks Saída `[M * 10, 32]` int32 (stride `32`).
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens (`1..4`).
 * @llmdoc `4,196 B` (`4.10 KiB`) LDS (`Occ=4`), `<= 48` VGPRs, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_rotear_agrupar_rapido_m32(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ uniq_eid,
    int32_t* __restrict__ uniq_cnt,
    int32_t* __restrict__ uniq_tks,
    int32_t* __restrict__ d_n_unicos,
    float routed_scale,
    int M
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63

    __shared__ uint32_t lds_cnt[kNumEspMoeM5];    // 2048 B
    __shared__ uint8_t  lds_tks[kNumEspMoeM5][4]; // 2048 B (M <= 4 -> no máximo 4 tokens/especialista!)
    __shared__ uint64_t lds_mask[8];              //   64 B
    __shared__ uint32_t lds_wo[4];                //   16 B
    __shared__ uint32_t lds_wt[4];                //   16 B
    __shared__ float    lds_win_lg;               //    4 B (Total = 4196 B = 4.10 KiB -> Occ=4!)

    lds_cnt[tid]       = 0u;
    lds_cnt[tid + 256] = 0u;
    __syncthreads();

    auto chave_ord = [](float key) -> uint32_t {
        const uint32_t u = isnan(key) ? 0x7F800000u : __float_as_uint(key);
        return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    };

    if (M == 1) {
        const int e0 = tid;
        const int e1 = tid + 256;
        const float lg0 = logits[e0];
        const float lg1 = logits[e1];
        uint32_t ord0 = chave_ord(lg0 + biases[e0]);
        uint32_t ord1 = chave_ord(lg1 + biases[e1]);
        uint32_t tie0 = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e0);
        uint32_t tie1 = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e1);

        int32_t my_id = 0;
        float my_sig  = 0.0f;
        float soma_sig = 0.0f;

        #pragma unroll 1
        for (int k = 0; k < kTopKMoeM5; ++k) {
            uint32_t bo = ord0;
            uint32_t bt = tie0;
            if (ord1 > bo || (ord1 == bo && tie1 > bt)) { bo = ord1; bt = tie1; }
            m5_reduzir_max_roteador_wave64(bo, bt);
            if (lane == 0) {
                lds_wo[wid] = bo;
                lds_wt[wid] = bt;
            }
            __syncthreads();

            uint32_t o0 = lds_wo[0], t0 = lds_wt[0];
            const uint32_t o1 = lds_wo[1], t1 = lds_wt[1];
            uint32_t o2 = lds_wo[2], t2 = lds_wt[2];
            const uint32_t o3 = lds_wo[3], t3 = lds_wt[3];
            if (o1 > o0 || (o1 == o0 && t1 > t0)) { o0 = o1; t0 = t1; }
            if (o3 > o2 || (o3 == o2 && t3 > t2)) { o2 = o3; t2 = t3; }
            if (o2 > o0 || (o2 == o0 && t2 > t0)) { o0 = o2; t0 = t2; }

            const int win_e = kNumEspMoeM5 - 1 - static_cast<int>(t0);
            if (tid == (win_e & 255)) {
                if (win_e < 256) {
                    ord0 = 0u;
                    tie0 = 0u;
                    lds_win_lg = lg0;
                } else {
                    ord1 = 0u;
                    tie1 = 0u;
                    lds_win_lg = lg1;
                }
            }
            __syncthreads();

            const float sg = 1.0f / (1.0f + expf(-lds_win_lg));
            soma_sig += sg;
            if (tid == k) {
                my_id  = win_e;
                my_sig = sg;
            }
        }

        if (tid < kTopKMoeM5) {
            const float inv_s = (soma_sig > 0.0f) ? (routed_scale / soma_sig) : 0.0f;
            topk_ids[tid]     = my_id;
            topk_weights[tid] = my_sig * inv_s;
            lds_cnt[my_id]    = 1u;
            lds_tks[my_id][0] = static_cast<uint8_t>(tid);
        }
        __syncthreads();
    } else {
        if (wid < M) {
            const int tok = wid;
            const float* row = logits + static_cast<int64_t>(tok) * kNumEspMoeM5;
            uint32_t ord_loc[8];
            uint32_t tie_loc[8];
            float logs_loc[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = lane + j * 64;
                const float lg = row[e];
                logs_loc[j] = lg;
                ord_loc[j]  = chave_ord(lg + biases[e]);
                tie_loc[j]  = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e);
            }

            int32_t my_id = 0;
            float my_sig  = 0.0f;
            float soma_sig = 0.0f;
            #pragma unroll 1
            for (int k = 0; k < kTopKMoeM5; ++k) {
                uint32_t bo = 0u, bt = 0u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ord_loc[j] > bo || (ord_loc[j] == bo && tie_loc[j] > bt)) {
                        bo = ord_loc[j];
                        bt = tie_loc[j];
                    }
                }
                m5_reduzir_max_roteador_wave64(bo, bt);
                const int win_e    = kNumEspMoeM5 - 1 - static_cast<int>(bt);
                const int win_lane = win_e & 63;
                const int win_j    = win_e >> 6;
                float win_lg = 0.0f;
                if (lane == win_lane) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j == win_j) {
                            ord_loc[j] = 0u;
                            tie_loc[j] = 0u;
                            win_lg = logs_loc[j];
                        }
                    }
                }
                const float lg_bcast = reduzir_soma_wave64(win_lg);
                const float sg = 1.0f / (1.0f + expf(-lg_bcast));
                soma_sig += sg;
                if (lane == k) {
                    my_id  = win_e;
                    my_sig = sg;
                }
            }
            if (lane < kTopKMoeM5) {
                const float inv_s = (soma_sig > 0.0f) ? (routed_scale / soma_sig) : 0.0f;
                const int tk = tok * kTopKMoeM5 + lane;
                topk_ids[tk]     = my_id;
                topk_weights[tk] = my_sig * inv_s;
                const uint32_t pos = atomicAdd(&lds_cnt[my_id], 1u);
                if (pos < 4u) {
                    lds_tks[my_id][pos] = static_cast<uint8_t>(tk);
                }
            }
        }
        __syncthreads();
    }

    const int e_lo = wid * 64 + lane;
    const int e_hi = 256 + e_lo;
    const uint32_t c_lo = lds_cnt[e_lo];
    const uint32_t c_hi = lds_cnt[e_hi];
    const uint64_t m_lo = __ballot(c_lo > 0u);
    const uint64_t m_hi = __ballot(c_hi > 0u);
    if (lane == 0) {
        lds_mask[wid]     = m_lo;
        lds_mask[4 + wid] = m_hi;
    }
    __syncthreads();

    const uint32_t p0 = static_cast<uint32_t>(__popcll(lds_mask[0]));
    const uint32_t p1 = static_cast<uint32_t>(__popcll(lds_mask[1]));
    const uint32_t p2 = static_cast<uint32_t>(__popcll(lds_mask[2]));
    const uint32_t p3 = static_cast<uint32_t>(__popcll(lds_mask[3]));
    const uint32_t p4 = static_cast<uint32_t>(__popcll(lds_mask[4]));
    const uint32_t p5 = static_cast<uint32_t>(__popcll(lds_mask[5]));
    const uint32_t p6 = static_cast<uint32_t>(__popcll(lds_mask[6]));
    const uint32_t p7 = static_cast<uint32_t>(__popcll(lds_mask[7]));

    const uint32_t o1 = p0;
    const uint32_t o2 = o1 + p1;
    const uint32_t o3 = o2 + p2;
    const uint32_t o4 = o3 + p3;
    const uint32_t o5 = o4 + p4;
    const uint32_t o6 = o5 + p5;
    const uint32_t o7 = o6 + p6;
    const uint32_t tot_nu = o7 + p7;

    if (tid == 0) {
        d_n_unicos[0] = static_cast<int32_t>(tot_nu);
    }

    const uint64_t below = (1ULL << lane) - 1ULL;
    const uint32_t off_lo = (wid == 0) ? 0u : ((wid == 1) ? o1 : ((wid == 2) ? o2 : o3));
    const uint32_t off_hi = (wid == 0) ? o4 : ((wid == 1) ? o5 : ((wid == 2) ? o6 : o7));

    if (c_lo > 0u) {
        const uint32_t u = off_lo + static_cast<uint32_t>(__popcll(m_lo & below));
        const uint32_t c = (c_lo > 4u) ? 4u : c_lo;
        uniq_eid[u] = e_lo;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * 32;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds_tks[e_lo][j]);
        }
    }
    if (c_hi > 0u) {
        const uint32_t u = off_hi + static_cast<uint32_t>(__popcll(m_hi & below));
        const uint32_t c = (c_hi > 4u) ? 4u : c_hi;
        uniq_eid[u] = e_hi;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * 32;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds_tks[e_hi][j]);
        }
    }
}

/**
 * @brief Lança roteamento rápido `WG = 256` (2 experts/thread) isoladamente.
 *
 * @param logits_f32 Logits FP32 `[M, 512]`.
 * @param biases_f32 Vieses FP32 `[512]`.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_w Saída `[M, 10]` float32.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens (`>= 0`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Bit-idêntico `0-ULP` a `mk_m5_moe_rotear_sigmoid_topk10` com 4× menor trabalho serial por thread.
 */
extern "C" int mk_m5_moe_rotear_rapido_w256(
    const void* logits_f32,
    const void* biases_f32,
    void* topk_ids,
    void* topk_w,
    float routed_scale,
    int M,
    void* stream
) {
    if (M < 0) return -1;
    if (M == 0) return 0;
    if (!logits_f32 || !biases_f32 || !topk_ids || !topk_w) return -1;
    hipLaunchKernelGGL(
        kernel_m5_moe_rotear_rapido_w256,
        dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const float*>(logits_f32),
        static_cast<const float*>(biases_f32),
        static_cast<int32_t*>(topk_ids),
        static_cast<float*>(topk_w),
        routed_scale, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança agrupamento rápido `WG = 256` (bitmap 512-bit + `__popcll`) isoladamente.
 *
 * @param topk_ids Índices `[M, 10]` int32.
 * @param uniq_eid Saída `[M * 10]` int32.
 * @param uniq_cnt Saída `[M * 10]` int32.
 * @param uniq_tks Saída `[M * 10, stride_tks]` int32.
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param M Número de tokens (`1..32`).
 * @param stride_tks Passo de `uniq_tks` (`16`, `32` ou `0` para automático: `16` se `M <= 16`, `32` caso contrário).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Substitui `kernel_m5_moe_agrupar_m16`/`m32` eliminando o laço serial `O(64)` (~2 us).
 */
extern "C" int mk_m5_moe_agrupar_rapido(
    const void* topk_ids,
    void* uniq_eid,
    void* uniq_cnt,
    void* uniq_tks,
    void* d_n_unicos,
    int M,
    int stride_tks,
    void* stream
) {
    if (M < 0 || M > 32) return -1;
    if (M == 0) return 0;
    if (!topk_ids || !uniq_eid || !uniq_cnt || !uniq_tks || !d_n_unicos) return -1;
    const int st_eff = (stride_tks == 0) ? ((M <= 16) ? 16 : 32) : stride_tks;
    if ((st_eff != 16 && st_eff != 32) || (st_eff == 16 && M > 16)) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (st_eff == 16) {
        hipLaunchKernelGGL(
            kernel_m5_moe_agrupar_rapido_m16,
            dim3(1), dim3(256), 0, st,
            static_cast<const int32_t*>(topk_ids),
            static_cast<int32_t*>(uniq_eid),
            static_cast<int32_t*>(uniq_cnt),
            static_cast<int32_t*>(uniq_tks),
            static_cast<int32_t*>(d_n_unicos),
            M
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_moe_agrupar_rapido_m32,
            dim3(1), dim3(256), 0, st,
            static_cast<const int32_t*>(topk_ids),
            static_cast<int32_t*>(uniq_eid),
            static_cast<int32_t*>(uniq_cnt),
            static_cast<int32_t*>(uniq_tks),
            static_cast<int32_t*>(d_n_unicos),
            M
        );
    }
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança roteamento + agrupamento MoE ultra-rápido (`WG = 256`) para `M = 1..32` (100% compatível com `uniq_*`).
 *
 * Para `M = 1..4`, despacha o kernel fundido em 1 único lançamento (`kernel_m5_moe_rotear_agrupar_rapido_m16`/`_m32`),
 * eliminando 1 kernel launch e o round-trip global de `topk_ids`. Para `5 <= M <= 32`, despacha `rotear_rapido_w256`
 * em `M` CUs paralelos seguido de `agrupar_rapido_m16`/`_m32` (`WG = 256`, bitmap 512 bits + `__popcll`).
 *
 * @param logits_f32 Logits FP32 `[M, 512]`.
 * @param biases_f32 Vieses FP32 `[512]`.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_w Saída `[M, 10]` float32.
 * @param uniq_eid Saída `[M * 10]` int32 em ordem crescente de `eid`.
 * @param uniq_cnt Saída `[M * 10]` int32.
 * @param uniq_tks Saída `[M * 10, stride_tks]` int32.
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens (`1..32`).
 * @param stride_tks Passo de `uniq_tks` (`16`, `32` ou `0` para automático: `16` se `M <= 16`, `32` se `17..32`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc 100% determinístico e HIP-Graph-safe; reduz `rotear + agrupar` de `~17 us` para `~5–6 us` por camada MoE.
 */
extern "C" int mk_m5_moe_rotear_agrupar_fast(
    const void* logits_f32,
    const void* biases_f32,
    void* topk_ids,
    void* topk_w,
    void* uniq_eid,
    void* uniq_cnt,
    void* uniq_tks,
    void* d_n_unicos,
    float routed_scale,
    int M,
    int stride_tks,
    void* stream
) {
    if (M < 0 || M > 32) return -1;
    if (M == 0) return 0;
    if (!logits_f32 || !biases_f32 || !topk_ids || !topk_w || !uniq_eid || !uniq_cnt || !uniq_tks || !d_n_unicos) {
        return -1;
    }
    const int st_eff = (stride_tks == 0) ? ((M <= 16) ? 16 : 32) : stride_tks;
    if ((st_eff != 16 && st_eff != 32) || (st_eff == 16 && M > 16)) return -1;

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (M <= 4) {
        if (st_eff == 16) {
            hipLaunchKernelGGL(
                kernel_m5_moe_rotear_agrupar_rapido_m16,
                dim3(1), dim3(256), 0, st,
                static_cast<const float*>(logits_f32),
                static_cast<const float*>(biases_f32),
                static_cast<int32_t*>(topk_ids),
                static_cast<float*>(topk_w),
                static_cast<int32_t*>(uniq_eid),
                static_cast<int32_t*>(uniq_cnt),
                static_cast<int32_t*>(uniq_tks),
                static_cast<int32_t*>(d_n_unicos),
                routed_scale, M
            );
        } else {
            hipLaunchKernelGGL(
                kernel_m5_moe_rotear_agrupar_rapido_m32,
                dim3(1), dim3(256), 0, st,
                static_cast<const float*>(logits_f32),
                static_cast<const float*>(biases_f32),
                static_cast<int32_t*>(topk_ids),
                static_cast<float*>(topk_w),
                static_cast<int32_t*>(uniq_eid),
                static_cast<int32_t*>(uniq_cnt),
                static_cast<int32_t*>(uniq_tks),
                static_cast<int32_t*>(d_n_unicos),
                routed_scale, M
            );
        }
        return static_cast<int>(hipGetLastError());
    }

    hipLaunchKernelGGL(
        kernel_m5_moe_rotear_rapido_w256,
        dim3(M), dim3(256), 0, st,
        static_cast<const float*>(logits_f32),
        static_cast<const float*>(biases_f32),
        static_cast<int32_t*>(topk_ids),
        static_cast<float*>(topk_w),
        routed_scale, M
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    if (st_eff == 16) {
        hipLaunchKernelGGL(
            kernel_m5_moe_agrupar_rapido_m16,
            dim3(1), dim3(256), 0, st,
            static_cast<const int32_t*>(topk_ids),
            static_cast<int32_t*>(uniq_eid),
            static_cast<int32_t*>(uniq_cnt),
            static_cast<int32_t*>(uniq_tks),
            static_cast<int32_t*>(d_n_unicos),
            M
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_moe_agrupar_rapido_m32,
            dim3(1), dim3(256), 0, st,
            static_cast<const int32_t*>(topk_ids),
            static_cast<int32_t*>(uniq_eid),
            static_cast<int32_t*>(uniq_cnt),
            static_cast<int32_t*>(uniq_tks),
            static_cast<int32_t*>(d_n_unicos),
            M
        );
    }
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 2. ITEM (d): LEITURA STRIDED ZERO-UNPACK PARA GDP [M, 30880] E DSA [M, 8840]
// ============================================================================

/**
 * @brief Convolução causal depthwise k=4 + SiLU in-place para GDP sobre tensor fundido `qkv_gate_db [B * T, stride_cols]`.
 *
 * Opera diretamente nas colunas `[0..28159]` de `qkv_gate_db` preservando intactas as colunas `gate [28160..30719]`,
 * `decay [30720..30759]` e `beta [30760..30879]`, e atualiza `conv_state [max_slots, 28160, 3]` in-place.
 *
 * @param qkv_gate_db Tensor fundido `[B * T, stride_cols]` BF16 (in-place nas colunas `0..28159`).
 * @param conv_state Estado de convolução `[max_slots, 28160, 3]` BF16.
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param B Número de sequências.
 * @param T Tokens por sequência.
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 30880`).
 * @llmdoc `0 B` LDS, `<= 24` VGPRs, `0` `ds_bpermute`, `0-ULP` bit-idêntico a `kernel_m5_gdp_conv1d_silu_bf16`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_conv1d_silu_strided_dec_bf16(
    uint16_t* __restrict__ qkv_gate_db,
    uint16_t* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_w,
    const int32_t* __restrict__ slot_ids,
    int B,
    int T,
    int stride_cols
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B || c >= kGdpConvDimM5) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const uint16_t* w = conv_w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_para_f32(w[0]);
    const float w1 = bf16_para_f32(w[1]);
    const float w2 = bf16_para_f32(w[2]);
    const float w3 = bf16_para_f32(w[3]);

    uint16_t* st = conv_state + (static_cast<int64_t>(slot) * kGdpConvDimM5 + c) * 3;
    uint16_t u0 = st[0];
    uint16_t u1 = st[1];
    uint16_t u2 = st[2];
    float s0 = bf16_para_f32(u0);
    float s1 = bf16_para_f32(u1);
    float s2 = bf16_para_f32(u2);

    for (int t = 0; t < T; ++t) {
        const int64_t off = static_cast<int64_t>(b * T + t) * stride_cols + c;
        const uint16_t ux = qkv_gate_db[off];
        const float x = bf16_para_f32(ux);
        float acc = 0.0f;
        acc = fmaf(s0, w0, acc);
        acc = fmaf(s1, w1, acc);
        acc = fmaf(s2, w2, acc);
        acc = fmaf(x,  w3, acc);
        const float y = acc / (1.0f + expf(-acc));
        qkv_gate_db[off] = f32_para_bf16(y);

        s0 = s1; s1 = s2; s2 = x;
        u0 = u1; u1 = u2; u2 = ux;
    }

    st[0] = u0;
    st[1] = u1;
    st[2] = u2;
}

/**
 * @brief Recorrência GDP Householder-3 em FP32 lendo diretamente `qkv_gate_db [B * T, stride_cols]` (zero unpack!).
 *
 * Grid: `dim3(40 * 8, B)`, Block: `dim3(64)` (`1` wave64/CTA, `0 B` LDS, `0` barreiras).
 * Lê `q [0..5119]`, `k [5120..20479]`, `v [20480..28159]`, `decay [30720..30759]` e `beta [30760..30879]`
 * diretamente da mesma linha `qkv_gate_db[tok * stride_cols]`.
 *
 * @param qkv_gate_db Tensor fundido `[B * T, stride_cols]` BF16 pós-conv1d+SiLU nas colunas `0..28159`.
 * @param a_log Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias Parâmetro `dt_bias` `[40]` BF16.
 * @param S_pool Pool de estados recorrentes `[max_slots, 40, 64, 128]` FP32 (atualizado in-place).
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param out_f32 Saída bruta `[B * T, 40, 64]` FP32.
 * @param B Número de sequências.
 * @param T Tokens por sequência.
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 30880`, múltiplo de 8 para alinhamento `uint4`).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @llmdoc `0 B` LDS, `0` `__syncthreads()`, `0` `ds_bpermute`, `0-ULP` bit-idêntico a `kernel_m5_gdp_hh3_fp32`.
 */
__launch_bounds__(64, 4)
__global__ void kernel_m5_gdp_hh3_strided_fp32(
    const uint16_t* __restrict__ qkv_gate_db,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    float* __restrict__ S_pool,
    const int32_t* __restrict__ slot_ids,
    float* __restrict__ out_f32,
    int B,
    int T,
    int stride_cols,
    float lower_bound
) {
    const int h      = static_cast<int>(blockIdx.x) >> 3; // 0..39
    const int v_tile = static_cast<int>(blockIdx.x) & 7;  // 0..7
    const int b      = static_cast<int>(blockIdx.y);
    if (b >= B || h >= kGdpCabecasM5) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int lane    = static_cast<int>(threadIdx.x); // 0..63
    const int v_loc   = lane >> 4;                     // 0..3
    const int k_lane  = lane & 15;                     // 0..15
    const int v_glob0 = v_tile * 8 + v_loc;
    const int v_glob1 = v_glob0 + 4;

    const int64_t s_head_base = (static_cast<int64_t>(slot) * kGdpCabecasM5 + h) * kGdpDimVM5;
    float* S_row0 = S_pool + (s_head_base + v_glob0) * kGdpDimKM5;
    float* S_row1 = S_pool + (s_head_base + v_glob1) * kGdpDimKM5;

    float s0[8], s1[8];
    {
        const float4* src0 = reinterpret_cast<const float4*>(S_row0 + k_lane * 8);
        const float4* src1 = reinterpret_cast<const float4*>(S_row1 + k_lane * 8);
        const float4 p00 = src0[0], p01 = src0[1];
        const float4 p10 = src1[0], p11 = src1[1];
        s0[0] = p00.x; s0[1] = p00.y; s0[2] = p00.z; s0[3] = p00.w;
        s0[4] = p01.x; s0[5] = p01.y; s0[6] = p01.z; s0[7] = p01.w;
        s1[0] = p10.x; s1[1] = p10.y; s1[2] = p10.z; s1[3] = p10.w;
        s1[4] = p11.x; s1[5] = p11.y; s1[6] = p11.z; s1[7] = p11.w;
    }

    const float exp_alog = expf(bf16_para_f32(a_log[h]));
    const float dtb      = bf16_para_f32(dt_bias[h]);
    constexpr float kQScale = 0.08838834764831844f; // 128^-0.5

    auto unpack_u4_bf16 = [](uint4 u, float dst[8]) {
        dst[0] = bf16_para_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
        dst[1] = bf16_para_f32(static_cast<uint16_t>(u.x >> 16));
        dst[2] = bf16_para_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
        dst[3] = bf16_para_f32(static_cast<uint16_t>(u.y >> 16));
        dst[4] = bf16_para_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
        dst[5] = bf16_para_f32(static_cast<uint16_t>(u.z >> 16));
        dst[6] = bf16_para_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
        dst[7] = bf16_para_f32(static_cast<uint16_t>(u.w >> 16));
    };

    for (int t = 0; t < T; ++t) {
        const int tok = b * T + t;
        const uint16_t* row_t = qkv_gate_db + static_cast<int64_t>(tok) * stride_cols;

        const float dx    = bf16_para_f32(row_t[kGdpOffDecayM5 + h]) + dtb;
        const float sp    = (dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx;
        const float g_dec = expf(fmaxf(-exp_alog * sp, lower_bound));

        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            if (hh == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s0[i] *= g_dec;
                    s1[i] *= g_dec;
                }
            }
            const uint4* k4 = reinterpret_cast<const uint4*>(row_t + 5120 + (h * 3 + hh) * 128);
            float kv[8];
            unpack_u4_bf16(k4[k_lane], kv);

            float kn2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) kn2 = fmaf(kv[i], kv[i], kn2);
            const float k_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(kn2)) + 1e-6f);

            float pred0 = 0.0f;
            float pred1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] *= k_inv;
                pred0 = fmaf(s0[i], kv[i], pred0);
                pred1 = fmaf(s1[i], kv[i], pred1);
            }
            const float pred0_tot = broadcast_dpp16(reduzir_soma_dpp16(pred0));
            const float pred1_tot = broadcast_dpp16(reduzir_soma_dpp16(pred1));

            const float bh_log = bf16_para_f32(row_t[kGdpOffBetaM5 + h * 3 + hh]);
            const float bh     = 1.0f / (1.0f + expf(-bh_log));
            const uint16_t* vh = row_t + 20480 + (h * 3 + hh) * 64;
            const float delta0 = (bf16_para_f32(vh[v_glob0]) - pred0_tot) * bh;
            const float delta1 = (bf16_para_f32(vh[v_glob1]) - pred1_tot) * bh;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = fmaf(delta0, kv[i], s0[i]);
                s1[i] = fmaf(delta1, kv[i], s1[i]);
            }
        }

        const uint4* q4 = reinterpret_cast<const uint4*>(row_t + h * 128);
        float qv[8];
        unpack_u4_bf16(q4[k_lane], qv);

        float qn2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qn2 = fmaf(qv[i], qv[i], qn2);
        const float q_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(qn2)) + 1e-6f) * kQScale;

        float ot0 = 0.0f;
        float ot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float qhat = qv[i] * q_inv;
            ot0 = fmaf(s0[i], qhat, ot0);
            ot1 = fmaf(s1[i], qhat, ot1);
        }
        ot0 = reduzir_soma_dpp16(ot0);
        ot1 = reduzir_soma_dpp16(ot1);
        if (k_lane == 15) {
            float* out_h = out_f32 + (static_cast<int64_t>(tok) * kGdpCabecasM5 + h) * kGdpDimVM5;
            out_h[v_glob0] = ot0;
            out_h[v_glob1] = ot1;
        }
    }

    float4* dst0 = reinterpret_cast<float4*>(S_row0 + k_lane * 8);
    float4* dst1 = reinterpret_cast<float4*>(S_row1 + k_lane * 8);
    dst0[0] = make_float4(s0[0], s0[1], s0[2], s0[3]);
    dst0[1] = make_float4(s0[4], s0[5], s0[6], s0[7]);
    dst1[0] = make_float4(s1[0], s1[1], s1[2], s1[3]);
    dst1[1] = make_float4(s1[4], s1[5], s1[6], s1[7]);
}

/**
 * @brief Convolução causal depthwise k=4 + SiLU especulativa in-place sobre `qkv_gate_db [B * T, stride_cols]` (zero unpack!).
 *
 * NÃO muta `conv_state`; grava o histórico bruto `[B, 28160, 3 + T]` em `conv_ring` para commit O(1) após verificação.
 *
 * @param qkv_gate_db Tensor fundido `[B * T, stride_cols]` BF16 (in-place nas colunas `0..28159`).
 * @param conv_state Estado persistente `[max_slots, 28160, 3]` BF16 (somente leitura).
 * @param conv_ring Buffer de histórico `[B, 28160, 3 + T]` BF16.
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param B Número de sequências.
 * @param T Tamanho do bloco especulativo (`1..8`).
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 30880`).
 * @llmdoc `0 B` LDS, `<= 24` VGPRs, `0` `ds_bpermute`, `0-ULP` bit-idêntico a `kernel_m5_gdp_conv1d_spec_bf16`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_conv1d_spec_strided_bf16(
    uint16_t* __restrict__ qkv_gate_db,
    const uint16_t* __restrict__ conv_state,
    uint16_t* __restrict__ conv_ring,
    const uint16_t* __restrict__ conv_w,
    const int32_t* __restrict__ slot_ids,
    int B,
    int T,
    int stride_cols
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B || c >= kGdpConvDimM5) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const uint16_t* w = conv_w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_para_f32(w[0]);
    const float w1 = bf16_para_f32(w[1]);
    const float w2 = bf16_para_f32(w[2]);
    const float w3 = bf16_para_f32(w[3]);

    const uint16_t* st = conv_state + (static_cast<int64_t>(slot) * kGdpConvDimM5 + c) * 3;
    const int stride_ring = 3 + T;
    uint16_t* ring = conv_ring + (static_cast<int64_t>(b) * kGdpConvDimM5 + c) * stride_ring;

    const uint16_t u0 = st[0], u1 = st[1], u2 = st[2];
    ring[0] = u0;
    ring[1] = u1;
    ring[2] = u2;
    float s0 = bf16_para_f32(u0);
    float s1 = bf16_para_f32(u1);
    float s2 = bf16_para_f32(u2);

    for (int t = 0; t < T; ++t) {
        const int64_t off = static_cast<int64_t>(b * T + t) * stride_cols + c;
        const uint16_t ux = qkv_gate_db[off];
        ring[3 + t] = ux;
        const float x = bf16_para_f32(ux);
        const float acc = fmaf(x, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)));
        qkv_gate_db[off] = f32_para_bf16(acc / (1.0f + expf(-acc)));
        s0 = s1; s1 = s2; s2 = x;
    }
}

/**
 * @brief Recorrência GDP Householder-3 especulativa em FP32 lendo diretamente `qkv_gate_db [B * T, stride_cols]` (zero unpack!).
 *
 * NÃO muta `S_pool`; grava snapshot exato em `S_snap [B, T, 40, 64, 128]` após cada passo `t` para commit O(1).
 *
 * @param qkv_gate_db Tensor fundido `[B * T, stride_cols]` BF16 pós-conv1d+SiLU nas colunas `0..28159`.
 * @param a_log Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias Parâmetro `dt_bias` `[40]` BF16.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32 (somente leitura).
 * @param S_snap Snapshots por passo `[B, T, 40, 64, 128]` FP32.
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param out_f32 Saída `[B * T, 40, 64]` FP32.
 * @param B Número de sequências.
 * @param T Passos especulativos (`1..8`).
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 30880`, múltiplo de 8).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @llmdoc `0 B` LDS, `0` `__syncthreads()`, `0` `ds_bpermute`, `0-ULP` bit-idêntico a `kernel_m5_gdp_hh3_spec_fp32`.
 */
__launch_bounds__(64, 4)
__global__ void kernel_m5_gdp_hh3_spec_strided_fp32(
    const uint16_t* __restrict__ qkv_gate_db,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const float* __restrict__ S_pool,
    float* __restrict__ S_snap,
    const int32_t* __restrict__ slot_ids,
    float* __restrict__ out_f32,
    int B,
    int T,
    int stride_cols,
    float lower_bound
) {
    const int h      = static_cast<int>(blockIdx.x) >> 3;
    const int v_tile = static_cast<int>(blockIdx.x) & 7;
    const int b      = static_cast<int>(blockIdx.y);
    if (b >= B || h >= kGdpCabecasM5) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int lane    = static_cast<int>(threadIdx.x); // 0..63
    const int v_loc   = lane >> 4;                     // 0..3
    const int k_lane  = lane & 15;                     // 0..15
    const int v_glob0 = v_tile * 8 + v_loc;
    const int v_glob1 = v_glob0 + 4;

    const int64_t s_head_base = (static_cast<int64_t>(slot) * kGdpCabecasM5 + h) * kGdpDimVM5;
    const float* S_row0 = S_pool + (s_head_base + v_glob0) * kGdpDimKM5;
    const float* S_row1 = S_pool + (s_head_base + v_glob1) * kGdpDimKM5;

    float s0[8], s1[8];
    {
        const float4* src0 = reinterpret_cast<const float4*>(S_row0 + k_lane * 8);
        const float4* src1 = reinterpret_cast<const float4*>(S_row1 + k_lane * 8);
        const float4 p00 = src0[0], p01 = src0[1];
        const float4 p10 = src1[0], p11 = src1[1];
        s0[0] = p00.x; s0[1] = p00.y; s0[2] = p00.z; s0[3] = p00.w;
        s0[4] = p01.x; s0[5] = p01.y; s0[6] = p01.z; s0[7] = p01.w;
        s1[0] = p10.x; s1[1] = p10.y; s1[2] = p10.z; s1[3] = p10.w;
        s1[4] = p11.x; s1[5] = p11.y; s1[6] = p11.z; s1[7] = p11.w;
    }

    const float exp_alog = expf(bf16_para_f32(a_log[h]));
    const float dtb      = bf16_para_f32(dt_bias[h]);
    constexpr float kQScale = 0.08838834764831844f;

    auto unpack_u4_bf16 = [](uint4 u, float dst[8]) {
        dst[0] = bf16_para_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
        dst[1] = bf16_para_f32(static_cast<uint16_t>(u.x >> 16));
        dst[2] = bf16_para_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
        dst[3] = bf16_para_f32(static_cast<uint16_t>(u.y >> 16));
        dst[4] = bf16_para_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
        dst[5] = bf16_para_f32(static_cast<uint16_t>(u.z >> 16));
        dst[6] = bf16_para_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
        dst[7] = bf16_para_f32(static_cast<uint16_t>(u.w >> 16));
    };

    for (int t = 0; t < T; ++t) {
        const int tok = b * T + t;
        const uint16_t* row_t = qkv_gate_db + static_cast<int64_t>(tok) * stride_cols;

        const float dx    = bf16_para_f32(row_t[kGdpOffDecayM5 + h]) + dtb;
        const float sp    = (dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx;
        const float g_dec = expf(fmaxf(-exp_alog * sp, lower_bound));

        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            if (hh == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s0[i] *= g_dec;
                    s1[i] *= g_dec;
                }
            }
            const uint4* k4 = reinterpret_cast<const uint4*>(row_t + 5120 + (h * 3 + hh) * 128);
            float kv[8];
            unpack_u4_bf16(k4[k_lane], kv);

            float kn2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) kn2 = fmaf(kv[i], kv[i], kn2);
            const float k_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(kn2)) + 1e-6f);

            float pred0 = 0.0f;
            float pred1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] *= k_inv;
                pred0 = fmaf(s0[i], kv[i], pred0);
                pred1 = fmaf(s1[i], kv[i], pred1);
            }
            const float pred0_tot = broadcast_dpp16(reduzir_soma_dpp16(pred0));
            const float pred1_tot = broadcast_dpp16(reduzir_soma_dpp16(pred1));

            const float bh     = 1.0f / (1.0f + expf(-bf16_para_f32(row_t[kGdpOffBetaM5 + h * 3 + hh])));
            const uint16_t* vh = row_t + 20480 + (h * 3 + hh) * 64;
            const float delta0 = (bf16_para_f32(vh[v_glob0]) - pred0_tot) * bh;
            const float delta1 = (bf16_para_f32(vh[v_glob1]) - pred1_tot) * bh;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = fmaf(delta0, kv[i], s0[i]);
                s1[i] = fmaf(delta1, kv[i], s1[i]);
            }
        }

        const int64_t snap_head_base = ((static_cast<int64_t>(b) * T + t) * kGdpCabecasM5 + h) * kGdpDimVM5;
        float4* snap4_0 = reinterpret_cast<float4*>(S_snap + (snap_head_base + v_glob0) * kGdpDimKM5 + k_lane * 8);
        float4* snap4_1 = reinterpret_cast<float4*>(S_snap + (snap_head_base + v_glob1) * kGdpDimKM5 + k_lane * 8);
        snap4_0[0] = make_float4(s0[0], s0[1], s0[2], s0[3]);
        snap4_0[1] = make_float4(s0[4], s0[5], s0[6], s0[7]);
        snap4_1[0] = make_float4(s1[0], s1[1], s1[2], s1[3]);
        snap4_1[1] = make_float4(s1[4], s1[5], s1[6], s1[7]);

        const uint4* q4 = reinterpret_cast<const uint4*>(row_t + h * 128);
        float qv[8];
        unpack_u4_bf16(q4[k_lane], qv);

        float qn2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qn2 = fmaf(qv[i], qv[i], qn2);
        const float q_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(qn2)) + 1e-6f) * kQScale;

        float ot0 = 0.0f;
        float ot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float qhat = qv[i] * q_inv;
            ot0 = fmaf(s0[i], qhat, ot0);
            ot1 = fmaf(s1[i], qhat, ot1);
        }
        ot0 = reduzir_soma_dpp16(ot0);
        ot1 = reduzir_soma_dpp16(ot1);
        if (k_lane == 15) {
            float* out_h = out_f32 + (static_cast<int64_t>(tok) * kGdpCabecasM5 + h) * kGdpDimVM5;
            out_h[v_glob0] = ot0;
            out_h[v_glob1] = ot1;
        }
    }
}

/**
 * @brief Lança cadeia GDP completa zero-unpack lendo diretamente `qkv_gate_db [B * T, 30880]` BF16!
 *
 * Encadeia `conv1d_silu_strided` (in-place em `[0..28159]`) -> `hh3_strided` -> `mamba2_onorm` (com `stride_gate = 30880`),
 * eliminando completamente `mk_m5_unpack_gdp_qkv_bf16` e o 2º GEMM separado `w_decay_beta`.
 *
 * @param qkv_gate_db Buffer fundido `[B * T, 30880]` BF16 (`28160 qkv | 2560 gate | 40 decay | 120 beta`; `qkv` atualizado in-place).
 * @param conv_state Estado de convolução `[max_slots, 28160, 3]` BF16.
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param a_log `A_log` `[40]` BF16.
 * @param dt_bias `dt_bias` `[40]` BF16.
 * @param S_pool Pool de estados `[max_slots, 40, 64, 128]` FP32.
 * @param slot_ids Slots `[B]` int32.
 * @param out_f32 Intermediário `[B * T, 40, 64]` FP32.
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências.
 * @param T Tokens por sequência.
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc 100% HIP-Graph-safe e `0-ULP` bit-idêntico a `mk_m5_unpack_gdp_qkv_bf16` + `mk_m5_gdp_completo_bf16`.
 */
extern "C" int mk_m5_gdp_completo_strided_bf16(
    void* qkv_gate_db,
    void* conv_state,
    const void* conv_w,
    const void* a_log,
    const void* dt_bias,
    void* S_pool,
    const void* slot_ids,
    void* out_f32,
    const void* o_norm_w,
    void* out_bf16,
    int B,
    int T,
    float lower_bound,
    float eps,
    void* stream
) {
    if (B < 0 || T < 0) return -1;
    if (B == 0 || T == 0) return 0;
    if (!qkv_gate_db || !conv_state || !conv_w || !a_log || !dt_bias ||
        !S_pool || !slot_ids || !out_f32 || !o_norm_w || !out_bf16) {
        return -1;
    }

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_gdp_conv1d_silu_strided_dec_bf16,
        dim3((kGdpConvDimM5 + 255) / 256, B), dim3(256), 0, st,
        static_cast<uint16_t*>(qkv_gate_db),
        static_cast<uint16_t*>(conv_state),
        static_cast<const uint16_t*>(conv_w),
        static_cast<const int32_t*>(slot_ids),
        B, T, kGdpQkvGateDbDimM5
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        kernel_m5_gdp_hh3_strided_fp32,
        dim3(kGdpCabecasM5 * 8, B), dim3(64), 0, st,
        static_cast<const uint16_t*>(qkv_gate_db),
        static_cast<const uint16_t*>(a_log),
        static_cast<const uint16_t*>(dt_bias),
        static_cast<float*>(S_pool),
        static_cast<const int32_t*>(slot_ids),
        static_cast<float*>(out_f32),
        B, T, kGdpQkvGateDbDimM5, lower_bound
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    const int M = B * T;
    const uint16_t* gate_ptr = static_cast<const uint16_t*>(qkv_gate_db) + kGdpOffGateM5;
    hipLaunchKernelGGL(
        kernel_m5_mamba2_onorm_bf16,
        dim3((M * kGdpCabecasM5 + 3) / 4), dim3(256), 0, st,
        static_cast<const float*>(out_f32),
        gate_ptr,
        static_cast<const uint16_t*>(o_norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M, kGdpQkvGateDbDimM5
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança cadeia GDP especulativa zero-unpack lendo diretamente `qkv_gate_db [B * T, 30880]` BF16!
 *
 * Preserva `conv_state` e `S_pool` intactos, grava `conv_ring` e `S_snap` para commit O(1) via `mk_m5_gdp_commit_spec_all`,
 * e elimina `mk_m5_unpack_gdp_qkv_bf16` + o 2º GEMM `w_decay_beta` nas 40 camadas GDP especulativas.
 *
 * @param qkv_gate_db Buffer fundido `[B * T, 30880]` BF16 (`28160 qkv | 2560 gate | 40 decay | 120 beta`; `qkv` atualizado in-place).
 * @param conv_state Estado persistente `[max_slots, 28160, 3]` BF16 (somente leitura).
 * @param conv_ring Buffer de histórico `[B, 28160, 3 + T]` BF16.
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param a_log `A_log` `[40]` BF16.
 * @param dt_bias `dt_bias` `[40]` BF16.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32 (somente leitura).
 * @param S_snap Snapshots `[B, T, 40, 64, 128]` FP32.
 * @param slot_ids Slots `[B]` int32.
 * @param out_f32 Intermediário `[B * T, 40, 64]` FP32.
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências.
 * @param T Tamanho do bloco especulativo (`1..8`).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc 100% HIP-Graph-safe e `0-ULP` bit-idêntico a `mk_m5_unpack_gdp_qkv_bf16` + `mk_m5_gdp_spec_bf16`.
 */
extern "C" int mk_m5_gdp_spec_strided_bf16(
    void* qkv_gate_db,
    const void* conv_state,
    void* conv_ring,
    const void* conv_w,
    const void* a_log,
    const void* dt_bias,
    const void* S_pool,
    void* S_snap,
    const void* slot_ids,
    void* out_f32,
    const void* o_norm_w,
    void* out_bf16,
    int B,
    int T,
    float lower_bound,
    float eps,
    void* stream
) {
    if (B < 0 || T < 0) return -1;
    if (B == 0 || T == 0) return 0;
    if (!qkv_gate_db || !conv_state || !conv_ring || !conv_w || !a_log || !dt_bias ||
        !S_pool || !S_snap || !slot_ids || !out_f32 || !o_norm_w || !out_bf16) {
        return -1;
    }

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_gdp_conv1d_spec_strided_bf16,
        dim3((kGdpConvDimM5 + 255) / 256, B), dim3(256), 0, st,
        static_cast<uint16_t*>(qkv_gate_db),
        static_cast<const uint16_t*>(conv_state),
        static_cast<uint16_t*>(conv_ring),
        static_cast<const uint16_t*>(conv_w),
        static_cast<const int32_t*>(slot_ids),
        B, T, kGdpQkvGateDbDimM5
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        kernel_m5_gdp_hh3_spec_strided_fp32,
        dim3(kGdpCabecasM5 * 8, B), dim3(64), 0, st,
        static_cast<const uint16_t*>(qkv_gate_db),
        static_cast<const uint16_t*>(a_log),
        static_cast<const uint16_t*>(dt_bias),
        static_cast<const float*>(S_pool),
        static_cast<float*>(S_snap),
        static_cast<const int32_t*>(slot_ids),
        static_cast<float*>(out_f32),
        B, T, kGdpQkvGateDbDimM5, lower_bound
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    const int M = B * T;
    const uint16_t* gate_ptr = static_cast<const uint16_t*>(qkv_gate_db) + kGdpOffGateM5;
    hipLaunchKernelGGL(
        kernel_m5_mamba2_onorm_bf16,
        dim3((M * kGdpCabecasM5 + 3) / 4), dim3(256), 0, st,
        static_cast<const float*>(out_f32),
        gate_ptr,
        static_cast<const uint16_t*>(o_norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M, kGdpQkvGateDbDimM5
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Grava K e V (`D=256`) no cache paginado FP8 (`528 B/tok`) lendo diretamente `qkv_idx [M, stride_cols]` (zero unpack!).
 *
 * Lê `K` em `[8192..8447]` e `V` em `[8448..8703]` de cada linha `qkv_idx[tok * stride_cols]` (`stride_cols = 8840`
 * ou `8704`), quantizando em 4 grupos de 128 elementos para FP8 E4M3FN + 4 escalas FP32 potência de 2.
 *
 * @param qkv_idx Tensor fundido `[M, stride_cols]` BF16 (`8192 Q | 256 K | 256 V | 128 ik | 8 iw`).
 * @param kv_cache Cache paginado FP8 `[num_pags, tam_pagina, 528]` uint8.
 * @param slot_map Índice físico plano por token `[M]` int32.
 * @param M Número de tokens.
 * @param tam_pagina Tokens por página KV (`64`).
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 8704`, padrão `8840`).
 * @llmdoc `8 B` LDS (`Occ=4`), `0` `ds_bpermute`, `0-ULP` bit-idêntico a `kernel_m5_dsa_kv_write_fp8`.
 */
__launch_bounds__(128, 4)
__global__ void kernel_m5_dsa_kv_write_strided_fp8(
    const uint16_t* __restrict__ qkv_idx,
    uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ slot_map,
    int M,
    int tam_pagina,
    int stride_cols
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;
    const int slot = slot_map[tok];
    if (slot < 0) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 6;                      // 0..1
    const int lane = tid & 63;

    const int pag = slot / tam_pagina;
    const int off = slot % tam_pagina;
    uint8_t* dst = kv_cache + (static_cast<int64_t>(pag) * tam_pagina + off) * kDsaFp8LinhaBytes;
    float* dst_sc = reinterpret_cast<float*>(dst + 512);
    const uint16_t* row_t = qkv_idx + static_cast<int64_t>(tok) * stride_cols;

    __shared__ float lds_max[2];
    for (int part = 0; part < 2; ++part) {
        const uint16_t* src = row_t + ((part == 0) ? kDsaOffKM5 : kDsaOffVM5);
        for (int grp = 0; grp < 2; ++grp) {
            const float x  = bf16_para_f32(src[grp * 128 + tid]);
            const float wm = reduzir_max_wave64(fabsf(x));
            if (lane == 0) lds_max[wid] = wm;
            __syncthreads();
            const float amax = (isnan(lds_max[0]) || isnan(lds_max[1])) ? NAN : fmaxf(lds_max[0], lds_max[1]);
            const uint8_t e8 = amax_para_e8m0(amax, 0.0f);
            const float sc   = e8m0_para_f32(e8);
            const float inv  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            dst[part * 256 + grp * 128 + tid] = f32_para_fp8_e4m3fn(x * inv);
            if (tid == 0) dst_sc[part * 2 + grp] = sc;
            __syncthreads();
        }
    }
}

/**
 * @brief Grava K e V (`D=256`) no cache paginado BF16 (MTP) lendo diretamente `qkv_idx [M, stride_cols]` (zero unpack!).
 *
 * @param qkv_idx Tensor fundido `[M, stride_cols]` BF16 (`K` em `8192..8447`, `V` em `8448..8703`).
 * @param k_cache Cache K `[num_pags, tam_pag, 256]` BF16.
 * @param v_cache Cache V `[num_pags, tam_pag, 256]` BF16.
 * @param slot_map Índice físico plano por token `[M]` int32.
 * @param M Número de tokens.
 * @param tam_pag Tokens por página KV (`64`).
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 8704`, padrão `8840`).
 * @llmdoc `0 B` LDS, 100% coalescido, `0-ULP` bit-idêntico a `kernel_m5_dsa_kv_write_bf16`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_kv_write_strided_bf16(
    const uint16_t* __restrict__ qkv_idx,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ slot_map,
    int M,
    int tam_pag,
    int stride_cols
) {
    const int tok = static_cast<int>(blockIdx.x);
    const int d   = static_cast<int>(threadIdx.x);
    if (tok >= M || d >= 256) return;
    const int slot = slot_map[tok];
    if (slot < 0) return;
    const int pag = slot / tam_pag;
    const int off = slot % tam_pag;
    const int64_t dst_off = (static_cast<int64_t>(pag) * tam_pag + off) * 256 + d;
    const uint16_t* row_t = qkv_idx + static_cast<int64_t>(tok) * stride_cols;
    k_cache[dst_off] = row_t[kDsaOffKM5 + d];
    v_cache[dst_off] = row_t[kDsaOffVM5 + d];
}

/**
 * @brief LayerNorm (`D=128`) + quantização FP8 UE8M0 + escrita paginada do cache K do indexador DSA (`132 B/tok`) lendo diretamente `qkv_idx [M, stride_cols]`.
 *
 * @param qkv_idx Tensor fundido `[M, stride_cols]` BF16 (`ik` em `[col_off .. col_off + 127]`, padrão `8704` para `stride_cols = 8840`).
 * @param ln_w Peso LayerNorm `[128]` BF16.
 * @param ln_b Viés LayerNorm `[128]` BF16.
 * @param idx_cache Cache paginado `[num_pags, tam_pag, 132]` uint8.
 * @param slot_map Índice físico plano por token `[M]` int32.
 * @param eps Épsilon (`1e-6f`).
 * @param amax_floor Piso de amax (`1e-10f`).
 * @param M Número de tokens.
 * @param tam_pag Tokens por página KV (`64`).
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= col_off + 128`).
 * @param col_off Coluna inicial de `ik` dentro da linha (`8704` em `qkv_idx`).
 * @llmdoc `24 B` LDS (`Occ=4`), `0` `ds_bpermute`, `0-ULP` bit-idêntico a `kernel_m5_dsa_indexer_k_write_fp8`.
 */
__launch_bounds__(128, 4)
__global__ void kernel_m5_dsa_indexer_k_write_strided_fp8(
    const uint16_t* __restrict__ qkv_idx,
    const uint16_t* __restrict__ ln_w,
    const uint16_t* __restrict__ ln_b,
    uint8_t* __restrict__ idx_cache,
    const int32_t* __restrict__ slot_map,
    float eps,
    float amax_floor,
    int M,
    int tam_pag,
    int stride_cols,
    int col_off
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;
    const int slot = slot_map[tok];
    if (slot < 0) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    const float v = bf16_para_f32(qkv_idx[static_cast<int64_t>(tok) * stride_cols + col_off + tid]);
    __shared__ float lds_sum[2];
    __shared__ float lds_var[2];
    __shared__ float lds_max[2];
    const float ws = reduzir_soma_wave64(v);
    if (lane == 0) lds_sum[wid] = ws;
    __syncthreads();
    const float mean = (lds_sum[0] + lds_sum[1]) * (1.0f / 128.0f);
    const float diff = v - mean;
    const float wv   = reduzir_soma_wave64(diff * diff);
    if (lane == 0) lds_var[wid] = wv;
    __syncthreads();
    const float inv    = rsqrtf((lds_var[0] + lds_var[1]) * (1.0f / 128.0f) + eps);
    const float norm_v = bf16_para_f32(f32_para_bf16(diff * inv * bf16_para_f32(ln_w[tid]) + bf16_para_f32(ln_b[tid])));

    const float wm = reduzir_max_wave64(fabsf(norm_v));
    if (lane == 0) lds_max[wid] = wm;
    __syncthreads();
    const float amax = (isnan(lds_max[0]) || isnan(lds_max[1])) ? NAN : fmaxf(lds_max[0], lds_max[1]);
    const uint8_t e8 = amax_para_e8m0(amax, amax_floor);
    const float sc   = e8m0_para_f32(e8);
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    const int pag = slot / tam_pag;
    const int off = slot % tam_pag;
    uint8_t* dst = idx_cache + (static_cast<int64_t>(pag) * tam_pag + off) * 132;
    dst[tid] = f32_para_fp8_e4m3fn(norm_v * inv_sc);
    if (tid == 0) {
        *reinterpret_cast<float*>(dst + 128) = sc;
    }
}

/**
 * @brief Lança escrita paginada FP8 do cache KV DSA (`528 B/tok`) diretamente de `qkv_idx [M, 8840]`.
 *
 * @param qkv_idx Tensor fundido `[M, stride_cols]` BF16 (`K` em `8192..8447`, `V` em `8448..8703`).
 * @param kv_cache Cache paginado FP8 `[num_pags, tam_pagina, 528]` uint8.
 * @param slot_map Índices físicos planos `[M]` int32.
 * @param M Número de tokens (`>= 0`).
 * @param tam_pagina Tokens por página (`> 0`).
 * @param stride_cols Passo entre linhas (`0` usa padrão `8840`, senão exige `>= 8704`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Elimina cópia de `k_c` e `v_c`; 100% HIP-Graph-safe e `0-ULP` bit-idêntico a `mk_m5_dsa_kv_write_fp8`.
 */
extern "C" int mk_m5_dsa_kv_write_strided_fp8(
    const void* qkv_idx,
    void* kv_cache,
    const void* slot_map,
    int M,
    int tam_pagina,
    int stride_cols,
    void* stream
) {
    if (M < 0 || tam_pagina <= 0) return -1;
    if (M == 0) return 0;
    const int sc_eff = (stride_cols == 0) ? kDsaQkvIdxDimM5 : stride_cols;
    if (!qkv_idx || !kv_cache || !slot_map || sc_eff < (kDsaOffVM5 + 256)) return -1;
    hipLaunchKernelGGL(
        kernel_m5_dsa_kv_write_strided_fp8,
        dim3(M), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qkv_idx),
        static_cast<uint8_t*>(kv_cache),
        static_cast<const int32_t*>(slot_map),
        M, tam_pagina, sc_eff
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança escrita paginada BF16 do cache KV DSA (MTP) diretamente de `qkv_idx [M, 8840]`.
 *
 * @param qkv_idx Tensor fundido `[M, stride_cols]` BF16 (`K` em `8192..8447`, `V` em `8448..8703`).
 * @param k_cache Cache K `[num_pags, tam_pag, 256]` BF16.
 * @param v_cache Cache V `[num_pags, tam_pag, 256]` BF16.
 * @param slot_map Índices físicos planos `[M]` int32.
 * @param M Número de tokens (`>= 0`).
 * @param tam_pag Tokens por página (`> 0`).
 * @param stride_cols Passo entre linhas (`0` usa padrão `8840`, senão exige `>= 8704`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Elimina cópia de `k_c` e `v_c` no MTP; 100% HIP-Graph-safe e `0-ULP` bit-idêntico a `mk_m5_dsa_kv_write_bf16`.
 */
extern "C" int mk_m5_dsa_kv_write_strided_bf16(
    const void* qkv_idx,
    void* k_cache,
    void* v_cache,
    const void* slot_map,
    int M,
    int tam_pag,
    int stride_cols,
    void* stream
) {
    if (M < 0 || tam_pag <= 0) return -1;
    if (M == 0) return 0;
    const int sc_eff = (stride_cols == 0) ? kDsaQkvIdxDimM5 : stride_cols;
    if (!qkv_idx || !k_cache || !v_cache || !slot_map || sc_eff < (kDsaOffVM5 + 256)) return -1;
    hipLaunchKernelGGL(
        kernel_m5_dsa_kv_write_strided_bf16,
        dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qkv_idx),
        static_cast<uint16_t*>(k_cache),
        static_cast<uint16_t*>(v_cache),
        static_cast<const int32_t*>(slot_map),
        M, tam_pag, sc_eff
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança LayerNorm + quantização FP8 + escrita paginada do cache K do indexador DSA (`132 B/tok`) diretamente de `qkv_idx [M, 8840]`.
 *
 * @param qkv_idx Tensor fundido `[M, stride_cols]` BF16 (`ik` em `[col_off .. col_off + 127]`).
 * @param ln_w Peso LayerNorm `[128]` BF16.
 * @param ln_b Viés LayerNorm `[128]` BF16.
 * @param idx_cache Cache paginado `[num_pags, tam_pag, 132]` uint8.
 * @param slot_map Índices físicos planos `[M]` int32.
 * @param eps Épsilon (`1e-6f`).
 * @param amax_floor Piso de amax (`1e-10f`).
 * @param M Número de tokens (`>= 0`).
 * @param tam_pag Tokens por página (`> 0`).
 * @param stride_cols Passo entre linhas (`0` usa padrão `8840` com `col_off = 8704`).
 * @param col_off Coluna inicial de `ik` (ignorado quando `stride_cols == 0`, usando `8704`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Elimina cópia de `ik_c`; 100% HIP-Graph-safe e `0-ULP` bit-idêntico a `mk_m5_dsa_indexer_k_write_fp8`.
 */
extern "C" int mk_m5_dsa_indexer_k_write_strided_fp8(
    const void* qkv_idx,
    const void* ln_w,
    const void* ln_b,
    void* idx_cache,
    const void* slot_map,
    float eps,
    float amax_floor,
    int M,
    int tam_pag,
    int stride_cols,
    int col_off,
    void* stream
) {
    if (M < 0 || tam_pag <= 0) return -1;
    if (M == 0) return 0;
    const int sc_eff  = (stride_cols == 0) ? kDsaQkvIdxDimM5 : stride_cols;
    const int off_eff = (stride_cols == 0) ? kDsaOffIdxKM5   : col_off;
    if (!qkv_idx || !ln_w || !ln_b || !idx_cache || !slot_map || off_eff < 0 || off_eff + 128 > sc_eff) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_m5_dsa_indexer_k_write_strided_fp8,
        dim3(M), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qkv_idx),
        static_cast<const uint16_t*>(ln_w),
        static_cast<const uint16_t*>(ln_b),
        static_cast<uint8_t*>(idx_cache),
        static_cast<const int32_t*>(slot_map),
        eps, amax_floor, M, tam_pag, sc_eff, off_eff
    );
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 3. ITEM (e): PODA2 DRAFT FAST ARGMAX FASE 1 (M = 1..32, SEM REFINO BF16)
// ============================================================================

/**
 * @brief PODA2 Draft Fast Argmax Fase 1 (`M == 1`): reduz `256` linhas de `W_i8` por CTA -> 1 par `(val, id)`!
 *
 * Grid: `dim3((V + 255) / 256)` (`1024` CTAs em `V = 262144` = `4` CTAs/CU exatos em 256 CUs!).
 * Carrega `h_bf16 [5632]` em `11 KiB` de LDS uma única vez para todas as `256` linhas (`16×` menos leituras de `h`),
 * evita 100% a escrita de `hi_out [V]` (`1 MiB`) e os `16k` `atomicMax`, e em `blockIdx.x == 0` valida finitude
 * D-R32-1 de `h_bf16` gravando `err_out[0]` (zero kernel extra de Fase 0!).
 *
 * @param h_bf16 Ativação `[1, 5632]` BF16.
 * @param w_i8 Sombra INT8 `[V, 5632]` int8.
 * @param w_scale Escala por linha `[V]` FP32.
 * @param x_scale_buf Buffer opcional `[1]` FP32 (recebe `1.0f` em `blockIdx.x == 0` quando não-nulo).
 * @param scratch_vals Saída parcial `[n_blks]` FP32 (`n_blks = ceil(V / 256)`).
 * @param scratch_ids Saída parcial `[n_blks]` int32.
 * @param err_out Bandeira D-R32-1 `[1]` int32 (gravada por `blockIdx.x == 0`).
 * @param V Vocabulário (`262144`).
 * @llmdoc `11,376 B` (`11.11 KiB`) LDS (`Occ=4`), `<= 48` VGPRs, `0` AGPR, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_draft_f1_i8_m1_nt(
    const uint16_t* __restrict__ h_bf16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    float* __restrict__ x_scale_buf,
    float* __restrict__ scratch_vals,
    int32_t* __restrict__ scratch_ids,
    int32_t* __restrict__ err_out,
    int V
) {
    const int blk    = static_cast<int>(blockIdx.x);
    const int v_base = blk * 256;
    if (v_base >= V) return;

    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int hw     = tid >> 5;                      // 0..7
    const int lane32 = tid & 31;                      // 0..31

    __shared__ uint32_t lds_x[kDimOcultaM5 / 2]; // 11264 B
    __shared__ float    lds_bv[8];               //    32 B
    __shared__ int32_t  lds_bi[8];               //    32 B
    __shared__ int32_t  lds_bb[8];               //    32 B
    __shared__ int32_t  lds_xbad[4];             //    16 B (Total = 11376 B -> Occ=4!)

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(h_bf16);
    int bad_x = 0;
    #pragma unroll
    for (int i = 0; i < 11; ++i) {
        const uint32_t xv = xp[tid + i * 256];
        lds_x[tid + i * 256] = xv;
        if (blk == 0) {
            bad_x |= m5_bf16_u32_invalido(xv);
        }
    }
    if (blk == 0) {
        const int w_bad = (__ballot(bad_x != 0) != 0ULL) ? 1 : 0;
        if ((tid & 63) == 0) {
            lds_xbad[tid >> 6] = w_bad;
        }
    }
    __syncthreads();

    if (blk == 0 && tid == 0) {
        err_out[0] = (lds_xbad[0] | lds_xbad[1] | lds_xbad[2] | lds_xbad[3]) ? 1 : 0;
        if (x_scale_buf != nullptr) {
            x_scale_buf[0] = 1.0f;
        }
    }

    constexpr int kU4 = kDimOcultaM5 / 16; // 352 = 11 * 32 exato!
    auto pack_i8_bf16x2 = [](int8_t a, int8_t b) -> uint32_t {
        const uint32_t ua = __float_as_uint(static_cast<float>(a)) >> 16;
        const uint32_t ub = __float_as_uint(static_cast<float>(b)) & 0xFFFF0000u;
        return ua | ub;
    };

    float   best_v = -INFINITY;
    int32_t best_i = -1;
    int     best_b = 0;

    #pragma unroll 1
    for (int rep = 0; rep < 32; ++rep) {
        const int row = v_base + rep * 8 + hw;
        if (row >= V) break;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(row) * kDimOcultaM5);

        float acc = 0.0f;
        auto acum_u4 = [&](uint4 wv, int xb_off) {
            const uint32_t* xb = lds_x + xb_off;
            acc = dot2_bf16x2_f32(xb[0], pack_i8_bf16x2(static_cast<int8_t>(wv.x & 0xFFu),         static_cast<int8_t>((wv.x >> 8) & 0xFFu)),  acc);
            acc = dot2_bf16x2_f32(xb[1], pack_i8_bf16x2(static_cast<int8_t>((wv.x >> 16) & 0xFFu), static_cast<int8_t>((wv.x >> 24) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[2], pack_i8_bf16x2(static_cast<int8_t>(wv.y & 0xFFu),         static_cast<int8_t>((wv.y >> 8) & 0xFFu)),  acc);
            acc = dot2_bf16x2_f32(xb[3], pack_i8_bf16x2(static_cast<int8_t>((wv.y >> 16) & 0xFFu), static_cast<int8_t>((wv.y >> 24) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[4], pack_i8_bf16x2(static_cast<int8_t>(wv.z & 0xFFu),         static_cast<int8_t>((wv.z >> 8) & 0xFFu)),  acc);
            acc = dot2_bf16x2_f32(xb[5], pack_i8_bf16x2(static_cast<int8_t>((wv.z >> 16) & 0xFFu), static_cast<int8_t>((wv.z >> 24) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[6], pack_i8_bf16x2(static_cast<int8_t>(wv.w & 0xFFu),         static_cast<int8_t>((wv.w >> 8) & 0xFFu)),  acc);
            acc = dot2_bf16x2_f32(xb[7], pack_i8_bf16x2(static_cast<int8_t>((wv.w >> 16) & 0xFFu), static_cast<int8_t>((wv.w >> 24) & 0xFFu)), acc);
        };

        int i = lane32;
        #pragma unroll 1
        for (; i + 32 < kU4; i += 64) {
            const uint4 wv0 = carregar_u4_nt(w4 + i);
            const uint4 wv1 = carregar_u4_nt(w4 + i + 32);
            acum_u4(wv0, i * 8);
            acum_u4(wv1, (i + 32) * 8);
        }
        {
            const uint4 wv0 = carregar_u4_nt(w4 + i);
            acum_u4(wv0, i * 8);
        }
        acc = reduzir_soma_halfwave32(acc);
        if (lane32 == 0) {
            const float approx = acc * w_scale[row];
            if (!isfinite(approx)) {
                best_b = 1;
            } else if (best_i < 0 || approx > best_v || (approx == best_v && row < best_i)) {
                best_v = approx;
                best_i = row;
            }
        }
    }

    if (lane32 == 0) {
        lds_bv[hw] = best_v;
        lds_bi[hw] = best_i;
        lds_bb[hw] = best_b;
    }
    __syncthreads();

    if (tid == 0) {
        float   fv = lds_bv[0];
        int32_t fi = lds_bi[0];
        int     fb = lds_bb[0];
        #pragma unroll
        for (int h = 1; h < 8; ++h) {
            m5_comb_argmax_d32(fv, fi, fb, lds_bv[h], lds_bi[h], lds_bb[h], fv, fi, fb);
        }
        scratch_vals[blk] = (fb != 0) ? NAN : fv;
        scratch_ids[blk]  = (fb != 0) ? -1  : fi;
    }
}

/**
 * @brief PODA2 Draft Fast Argmax Fase 1 multi-token (`MC = 2, 3, 4`): lê `W_i8` 1 única vez para `MC` tokens e reduz `256` linhas/CTA!
 *
 * @tparam MC Número fixo de tokens (`2`, `3` ou `4`).
 * @param h_bf16 Ativações `[MC, 5632]` BF16.
 * @param w_i8 Sombra INT8 `[V, 5632]` int8.
 * @param w_scale Escala por linha `[V]` FP32.
 * @param x_scale_buf Buffer opcional `[MC]` FP32 (recebe `1.0f` em `blockIdx.x == 0` quando não-nulo).
 * @param scratch_vals Saída parcial `[MC, n_blks]` FP32.
 * @param scratch_ids Saída parcial `[MC, n_blks]` int32.
 * @param err_out Bandeiras D-R32-1 `[MC]` int32 (gravadas por `blockIdx.x == 0`).
 * @param V Vocabulário (`262144`).
 * @llmdoc `MC * 11 KiB` LDS (`<= 44.5 KiB`, `Occ>=3` em 160 KiB CDNA4), `0` AGPR, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
template <int MC>
__launch_bounds__(256, 2)
__global__ void kernel_m5_poda2_draft_f1_i8_mc_nt(
    const uint16_t* __restrict__ h_bf16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    float* __restrict__ x_scale_buf,
    float* __restrict__ scratch_vals,
    int32_t* __restrict__ scratch_ids,
    int32_t* __restrict__ err_out,
    int V
) {
    const int blk    = static_cast<int>(blockIdx.x);
    const int n_blks = static_cast<int>(gridDim.x);
    const int v_base = blk * 256;
    if (v_base >= V) return;

    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int hw     = tid >> 5;                      // 0..7
    const int lane32 = tid & 31;                      // 0..31

    constexpr int kXWords = kDimOcultaM5 / 2; // 2816 uint32 = 11 KiB/token
    __shared__ uint32_t lds_x[MC][kXWords];
    __shared__ float    lds_bv[MC][8];
    __shared__ int32_t  lds_bi[MC][8];
    __shared__ int32_t  lds_bb[MC][8];
    __shared__ int32_t  lds_xbad[MC][4];

    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(h_bf16 + static_cast<int64_t>(m) * kDimOcultaM5);
        int bad_x = 0;
        #pragma unroll
        for (int i = 0; i < 11; ++i) {
            const uint32_t xv = xp[tid + i * 256];
            lds_x[m][tid + i * 256] = xv;
            if (blk == 0) {
                bad_x |= m5_bf16_u32_invalido(xv);
            }
        }
        if (blk == 0) {
            const int w_bad = (__ballot(bad_x != 0) != 0ULL) ? 1 : 0;
            if ((tid & 63) == 0) {
                lds_xbad[m][tid >> 6] = w_bad;
            }
        }
    }
    __syncthreads();

    if (blk == 0 && tid < MC) {
        err_out[tid] = (lds_xbad[tid][0] | lds_xbad[tid][1] | lds_xbad[tid][2] | lds_xbad[tid][3]) ? 1 : 0;
        if (x_scale_buf != nullptr) {
            x_scale_buf[tid] = 1.0f;
        }
    }

    constexpr int kU4 = kDimOcultaM5 / 16; // 352 = 11 * 32 exato!
    auto pack_i8_bf16x2 = [](int8_t a, int8_t b) -> uint32_t {
        const uint32_t ua = __float_as_uint(static_cast<float>(a)) >> 16;
        const uint32_t ub = __float_as_uint(static_cast<float>(b)) & 0xFFFF0000u;
        return ua | ub;
    };

    float   best_v[MC];
    int32_t best_i[MC];
    int     best_b[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        best_v[m] = -INFINITY;
        best_i[m] = -1;
        best_b[m] = 0;
    }

    #pragma unroll 1
    for (int rep = 0; rep < 32; ++rep) {
        const int row = v_base + rep * 8 + hw;
        if (row >= V) break;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(row) * kDimOcultaM5);

        float acc[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

        auto acum_u4 = [&](uint4 wv, int xb_off) {
            const uint32_t wbf0 = pack_i8_bf16x2(static_cast<int8_t>(wv.x & 0xFFu),         static_cast<int8_t>((wv.x >> 8) & 0xFFu));
            const uint32_t wbf1 = pack_i8_bf16x2(static_cast<int8_t>((wv.x >> 16) & 0xFFu), static_cast<int8_t>((wv.x >> 24) & 0xFFu));
            const uint32_t wbf2 = pack_i8_bf16x2(static_cast<int8_t>(wv.y & 0xFFu),         static_cast<int8_t>((wv.y >> 8) & 0xFFu));
            const uint32_t wbf3 = pack_i8_bf16x2(static_cast<int8_t>((wv.y >> 16) & 0xFFu), static_cast<int8_t>((wv.y >> 24) & 0xFFu));
            const uint32_t wbf4 = pack_i8_bf16x2(static_cast<int8_t>(wv.z & 0xFFu),         static_cast<int8_t>((wv.z >> 8) & 0xFFu));
            const uint32_t wbf5 = pack_i8_bf16x2(static_cast<int8_t>((wv.z >> 16) & 0xFFu), static_cast<int8_t>((wv.z >> 24) & 0xFFu));
            const uint32_t wbf6 = pack_i8_bf16x2(static_cast<int8_t>(wv.w & 0xFFu),         static_cast<int8_t>((wv.w >> 8) & 0xFFu));
            const uint32_t wbf7 = pack_i8_bf16x2(static_cast<int8_t>((wv.w >> 16) & 0xFFu), static_cast<int8_t>((wv.w >> 24) & 0xFFu));
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint32_t* xb = lds_x[m] + xb_off;
                acc[m] = dot2_bf16x2_f32(xb[0], wbf0, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[1], wbf1, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[2], wbf2, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[3], wbf3, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[4], wbf4, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[5], wbf5, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[6], wbf6, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[7], wbf7, acc[m]);
            }
        };

        int i = lane32;
        #pragma unroll 1
        for (; i + 32 < kU4; i += 64) {
            const uint4 wv0 = carregar_u4_nt(w4 + i);
            const uint4 wv1 = carregar_u4_nt(w4 + i + 32);
            acum_u4(wv0, i * 8);
            acum_u4(wv1, (i + 32) * 8);
        }
        {
            const uint4 wv0 = carregar_u4_nt(w4 + i);
            acum_u4(wv0, i * 8);
        }

        const float sc = w_scale[row];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = reduzir_soma_halfwave32(acc[m]);
            if (lane32 == 0) {
                const float approx = s * sc;
                if (!isfinite(approx)) {
                    best_b[m] = 1;
                } else if (best_i[m] < 0 || approx > best_v[m] || (approx == best_v[m] && row < best_i[m])) {
                    best_v[m] = approx;
                    best_i[m] = row;
                }
            }
        }
    }

    if (lane32 == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            lds_bv[m][hw] = best_v[m];
            lds_bi[m][hw] = best_i[m];
            lds_bb[m][hw] = best_b[m];
        }
    }
    __syncthreads();

    if (tid < MC) {
        float   fv = lds_bv[tid][0];
        int32_t fi = lds_bi[tid][0];
        int     fb = lds_bb[tid][0];
        #pragma unroll
        for (int h = 1; h < 8; ++h) {
            m5_comb_argmax_d32(fv, fi, fb, lds_bv[tid][h], lds_bi[tid][h], lds_bb[tid][h], fv, fi, fb);
        }
        const int64_t out_off = static_cast<int64_t>(tid) * n_blks + blk;
        scratch_vals[out_off] = (fb != 0) ? NAN : fv;
        scratch_ids[out_off]  = (fb != 0) ? -1  : fi;
    }
}

/**
 * @brief PODA2 Draft Fast Argmax Fase 1 via CDNA4 `MFMA 16x16x32_bf16` (`5 <= M <= 16`): `256` linhas/CTA -> 1 par `(val, id)`/token!
 *
 * Grid: `dim3((V + 255) / 256)` (`1024` CTAs = `4` CTAs/CU exatos). Percorre até `16` subtiles de `16` linhas,
 * reduz os 16 candidatos de cada subtile diretamente via DPP16 (`m5_reduzir_argmax_dpp16`, zero LDS extra!) e
 * emite apenas `1` `float` + `1` `int32` por `(token, bloco)` em `scratch_vals`/`scratch_ids`.
 *
 * @param h_bf16 Ativações `[M, 5632]` BF16 (`1 <= M <= 16`).
 * @param w_i8 Sombra INT8 `[V, 5632]` int8.
 * @param w_scale Escala por linha `[V]` FP32.
 * @param x_scale_buf Buffer opcional `[M]` FP32 (recebe `1.0f` em `blockIdx.x == 0` quando não-nulo).
 * @param scratch_vals Saída parcial `[M, n_blks]` FP32.
 * @param scratch_ids Saída parcial `[M, n_blks]` int32.
 * @param err_out Bandeiras D-R32-1 `[M]` int32 (gravadas por `blockIdx.x == 0`).
 * @param M Número de tokens (`1..16`).
 * @param V Vocabulário (`262144`).
 * @llmdoc `16,896 B` (`16.5 KiB`) LDS (`Occ=4`), `<= 80` VGPRs, `0` AGPR, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_draft_f1_i8_mfma_m16_nt(
    const uint16_t* __restrict__ h_bf16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    float* __restrict__ x_scale_buf,
    float* __restrict__ scratch_vals,
    int32_t* __restrict__ scratch_ids,
    int32_t* __restrict__ err_out,
    int M,
    int V
) {
    const int blk    = static_cast<int>(blockIdx.x);
    const int n_blks = static_cast<int>(gridDim.x);
    const int v_base = blk * 256;
    if (v_base >= V) return;

    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int wid      = tid >> 6;                      // 0..3
    const int lane     = tid & 63;                      // 0..63
    const int idx      = lane & 15;                     // 0..15
    const int g        = lane >> 4;                     // 0..3
    const int load_row = tid >> 4;                      // 0..15 (também m_loc no epílogo!)
    const int load_col = tid & 15;                      // 0..15 (também v_loc no epílogo!)

    const int x_row    = (load_row < M) ? load_row : 0;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(h_bf16 + static_cast<int64_t>(x_row) * kDimOcultaM5);

    __shared__ U4Pod lds_x[16][33];      // 8448 B
    __shared__ U4Pod lds_w[16][17];      // 4352 B
    __shared__ float lds_red[4][16][16]; // 4096 B (Total = 16896 B = 16.5 KiB -> Occ=4!)

    const int xk0     = wid * 8 + g;
    const int xk1     = wid * 8 + 4 + g;
    const int wk0     = wid * 4 + (g >> 1);
    const int wk1     = wid * 4 + 2 + (g >> 1);
    const int hi_half = g & 1;

    float   blk_v = -INFINITY;
    int32_t blk_i = -1;
    int     blk_b = 0;

    #pragma unroll 1
    for (int sub = 0; sub < 16; ++sub) {
        const int v_sub = v_base + sub * 16;
        if (v_sub >= V) break;

        const int w_row    = (v_sub + load_row < V) ? (v_sub + load_row) : (V - 1);
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(w_row) * kDimOcultaM5);

        F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        int bad_x = 0;

        uint4 pw  = carregar_u4_nt(w_ptr + load_col);
        uint4 px0 = x_ptr[load_col];
        uint4 px1 = x_ptr[load_col + 16];

        // K = 5632 = 22 * 256 exato
        #pragma unroll 1
        for (int it_next = 1; it_next < 22; ++it_next) {
            if (blk == 0 && sub == 0 && load_row < M) {
                bad_x |= m5_bf16_u4_invalido(px0) | m5_bf16_u4_invalido(px1);
            }
            lds_w[load_row][load_col]      = u4_para_pod(pw);
            lds_x[load_row][load_col]      = u4_para_pod(px0);
            lds_x[load_row][load_col + 16] = u4_para_pod(px1);
            __syncthreads();

            pw  = carregar_u4_nt(w_ptr + it_next * 16 + load_col);
            px0 = x_ptr[it_next * 32 + load_col];
            px1 = x_ptr[it_next * 32 + load_col + 16];

            const uint4 a0     = pod_para_u4(lds_x[idx][xk0]);
            const U4Pod w0_raw = lds_w[idx][wk0];
            const uint4 b0     = m5_u32x2_i8_para_bf16_u4(hi_half ? w0_raw.z : w0_raw.x, hi_half ? w0_raw.w : w0_raw.y);
            acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);

            const uint4 a1     = pod_para_u4(lds_x[idx][xk1]);
            const U4Pod w1_raw = lds_w[idx][wk1];
            const uint4 b1     = m5_u32x2_i8_para_bf16_u4(hi_half ? w1_raw.z : w1_raw.x, hi_half ? w1_raw.w : w1_raw.y);
            acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
            __syncthreads();
        }

        if (blk == 0 && sub == 0 && load_row < M) {
            bad_x |= m5_bf16_u4_invalido(px0) | m5_bf16_u4_invalido(px1);
        }
        lds_w[load_row][load_col]      = u4_para_pod(pw);
        lds_x[load_row][load_col]      = u4_para_pod(px0);
        lds_x[load_row][load_col + 16] = u4_para_pod(px1);
        __syncthreads();

        {
            const uint4 a0     = pod_para_u4(lds_x[idx][xk0]);
            const U4Pod w0_raw = lds_w[idx][wk0];
            const uint4 b0     = m5_u32x2_i8_para_bf16_u4(hi_half ? w0_raw.z : w0_raw.x, hi_half ? w0_raw.w : w0_raw.y);
            acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);

            const uint4 a1     = pod_para_u4(lds_x[idx][xk1]);
            const U4Pod w1_raw = lds_w[idx][wk1];
            const uint4 b1     = m5_u32x2_i8_para_bf16_u4(hi_half ? w1_raw.z : w1_raw.x, hi_half ? w1_raw.w : w1_raw.y);
            acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
        }

        if (blk == 0 && sub == 0) {
            const int row_bad = m5_reduzir_or_dpp16(bad_x);
            if (load_col == 15 && load_row < M) {
                err_out[load_row] = (row_bad != 0) ? 1 : 0;
                if (x_scale_buf != nullptr) {
                    x_scale_buf[load_row] = 1.0f;
                }
            }
        }

        lds_red[wid][g * 4 + 0][idx] = acc[0];
        lds_red[wid][g * 4 + 1][idx] = acc[1];
        lds_red[wid][g * 4 + 2][idx] = acc[2];
        lds_red[wid][g * 4 + 3][idx] = acc[3];
        __syncthreads();

        const int m   = load_row;
        const int row = v_sub + load_col;
        float   sv = -INFINITY;
        int32_t si = -1;
        int     sb = 0;
        if (m < M && row < V) {
            const float val = (lds_red[0][m][load_col] + lds_red[2][m][load_col]) +
                              (lds_red[1][m][load_col] + lds_red[3][m][load_col]);
            const float approx = val * w_scale[row];
            if (!isfinite(approx)) {
                sb = 1;
            } else {
                sv = approx;
                si = row;
            }
        }
        m5_reduzir_argmax_dpp16(sv, si, sb);
        if (load_col == 15 && m < M) {
            m5_comb_argmax_d32(blk_v, blk_i, blk_b, sv, si, sb, blk_v, blk_i, blk_b);
        }
        __syncthreads();
    }

    if (load_col == 15 && load_row < M) {
        const int64_t out_off = static_cast<int64_t>(load_row) * n_blks + blk;
        scratch_vals[out_off] = (blk_b != 0) ? NAN : blk_v;
        scratch_ids[out_off]  = (blk_b != 0) ? -1  : blk_i;
    }
}

/**
 * @brief PODA2 Draft Fast Argmax Fase 1 via CDNA4 `MFMA 16x16x32_bf16` (`17 <= M <= 32`): `256` linhas/CTA -> 1 par `(val, id)`/token!
 *
 * Grid: `dim3((V + 255) / 256)` (`1024` CTAs = `4` CTAs/CU exatos). Reutiliza cada tile `W_i8` convertido em `acc0` (`0..15`)
 * e `acc1` (`16..31`) ao longo dos `16` subtiles de `16` linhas, reduzindo via DPP16 sem LDS extra (`28.75 KiB` LDS -> `Occ=4`).
 *
 * @param h_bf16 Ativações `[M, 5632]` BF16 (`17 <= M <= 32`).
 * @param w_i8 Sombra INT8 `[V, 5632]` int8.
 * @param w_scale Escala por linha `[V]` FP32.
 * @param x_scale_buf Buffer opcional `[M]` FP32 (recebe `1.0f` em `blockIdx.x == 0` quando não-nulo).
 * @param scratch_vals Saída parcial `[M, n_blks]` FP32.
 * @param scratch_ids Saída parcial `[M, n_blks]` int32.
 * @param err_out Bandeiras D-R32-1 `[M]` int32 (gravadas por `blockIdx.x == 0`).
 * @param M Número de tokens (`17..32`).
 * @param V Vocabulário (`262144`).
 * @llmdoc `29,440 B` (`28.75 KiB`) LDS (`Occ=4`), `<= 96` VGPRs, `0` AGPR, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_draft_f1_i8_mfma_m32_nt(
    const uint16_t* __restrict__ h_bf16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    float* __restrict__ x_scale_buf,
    float* __restrict__ scratch_vals,
    int32_t* __restrict__ scratch_ids,
    int32_t* __restrict__ err_out,
    int M,
    int V
) {
    const int blk    = static_cast<int>(blockIdx.x);
    const int n_blks = static_cast<int>(gridDim.x);
    const int v_base = blk * 256;
    if (v_base >= V) return;

    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int wid      = tid >> 6;                      // 0..3
    const int lane     = tid & 63;                      // 0..63
    const int idx      = lane & 15;                     // 0..15
    const int g        = lane >> 4;                     // 0..3
    const int load_row = tid >> 4;                      // 0..15
    const int load_col = tid & 15;                      // 0..15

    const int x_row0    = (load_row < M) ? load_row : 0;
    const int x_row1    = (load_row + 16 < M) ? (load_row + 16) : 0;
    const uint4* x_ptr0 = reinterpret_cast<const uint4*>(h_bf16 + static_cast<int64_t>(x_row0) * kDimOcultaM5);
    const uint4* x_ptr1 = reinterpret_cast<const uint4*>(h_bf16 + static_cast<int64_t>(x_row1) * kDimOcultaM5);

    __shared__ U4Pod lds_x[32][33];      // 16896 B
    __shared__ U4Pod lds_w[16][17];      //  4352 B
    __shared__ float lds_red[4][32][16]; //  8192 B (Total = 29440 B = 28.75 KiB -> Occ=4!)

    const int xk0     = wid * 8 + g;
    const int xk1     = wid * 8 + 4 + g;
    const int wk0     = wid * 4 + (g >> 1);
    const int wk1     = wid * 4 + 2 + (g >> 1);
    const int hi_half = g & 1;

    float   blk_v0 = -INFINITY, blk_v1 = -INFINITY;
    int32_t blk_i0 = -1,        blk_i1 = -1;
    int     blk_b0 = 0,         blk_b1 = 0;

    #pragma unroll 1
    for (int sub = 0; sub < 16; ++sub) {
        const int v_sub = v_base + sub * 16;
        if (v_sub >= V) break;

        const int w_row    = (v_sub + load_row < V) ? (v_sub + load_row) : (V - 1);
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(w_row) * kDimOcultaM5);

        F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        int bad_x0 = 0;
        int bad_x1 = 0;

        uint4 pw = carregar_u4_nt(w_ptr + load_col);

        // K = 5632 = 22 * 256 exato
        #pragma unroll 1
        for (int it = 0; it < 22; ++it) {
            const uint4 x00 = x_ptr0[it * 32 + load_col];
            const uint4 x01 = x_ptr0[it * 32 + load_col + 16];
            const uint4 x10 = x_ptr1[it * 32 + load_col];
            const uint4 x11 = x_ptr1[it * 32 + load_col + 16];
            if (blk == 0 && sub == 0) {
                if (load_row < M)      bad_x0 |= m5_bf16_u4_invalido(x00) | m5_bf16_u4_invalido(x01);
                if (load_row + 16 < M) bad_x1 |= m5_bf16_u4_invalido(x10) | m5_bf16_u4_invalido(x11);
            }
            lds_w[load_row][load_col]           = u4_para_pod(pw);
            lds_x[load_row][load_col]           = u4_para_pod(x00);
            lds_x[load_row][load_col + 16]      = u4_para_pod(x01);
            lds_x[load_row + 16][load_col]      = u4_para_pod(x10);
            lds_x[load_row + 16][load_col + 16] = u4_para_pod(x11);
            __syncthreads();

            if (it + 1 < 22) {
                pw = carregar_u4_nt(w_ptr + (it + 1) * 16 + load_col);
            }

            const U4Pod w0_raw = lds_w[idx][wk0];
            const uint4 b0     = m5_u32x2_i8_para_bf16_u4(hi_half ? w0_raw.z : w0_raw.x, hi_half ? w0_raw.w : w0_raw.y);
            acc0 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_x[idx][xk0]),      b0, acc0);
            acc1 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_x[16 + idx][xk0]), b0, acc1);

            const U4Pod w1_raw = lds_w[idx][wk1];
            const uint4 b1     = m5_u32x2_i8_para_bf16_u4(hi_half ? w1_raw.z : w1_raw.x, hi_half ? w1_raw.w : w1_raw.y);
            acc0 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_x[idx][xk1]),      b1, acc0);
            acc1 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_x[16 + idx][xk1]), b1, acc1);
            __syncthreads();
        }

        if (blk == 0 && sub == 0) {
            const int rb0 = m5_reduzir_or_dpp16(bad_x0);
            const int rb1 = m5_reduzir_or_dpp16(bad_x1);
            if (load_col == 15) {
                if (load_row < M) {
                    err_out[load_row] = (rb0 != 0) ? 1 : 0;
                    if (x_scale_buf != nullptr) x_scale_buf[load_row] = 1.0f;
                }
                if (load_row + 16 < M) {
                    err_out[load_row + 16] = (rb1 != 0) ? 1 : 0;
                    if (x_scale_buf != nullptr) x_scale_buf[load_row + 16] = 1.0f;
                }
            }
        }

        lds_red[wid][g * 4 + 0][idx]      = acc0[0];
        lds_red[wid][g * 4 + 1][idx]      = acc0[1];
        lds_red[wid][g * 4 + 2][idx]      = acc0[2];
        lds_red[wid][g * 4 + 3][idx]      = acc0[3];
        lds_red[wid][16 + g * 4 + 0][idx] = acc1[0];
        lds_red[wid][16 + g * 4 + 1][idx] = acc1[1];
        lds_red[wid][16 + g * 4 + 2][idx] = acc1[2];
        lds_red[wid][16 + g * 4 + 3][idx] = acc1[3];
        __syncthreads();

        const int row = v_sub + load_col;
        const float sc_r = (row < V) ? w_scale[row] : 0.0f;

        // Metade 0: tokens 0..15
        {
            const int m = load_row;
            float   sv = -INFINITY;
            int32_t si = -1;
            int     sb = 0;
            if (m < M && row < V) {
                const float val = (lds_red[0][m][load_col] + lds_red[2][m][load_col]) +
                                  (lds_red[1][m][load_col] + lds_red[3][m][load_col]);
                const float approx = val * sc_r;
                if (!isfinite(approx)) { sb = 1; } else { sv = approx; si = row; }
            }
            m5_reduzir_argmax_dpp16(sv, si, sb);
            if (load_col == 15 && m < M) {
                m5_comb_argmax_d32(blk_v0, blk_i0, blk_b0, sv, si, sb, blk_v0, blk_i0, blk_b0);
            }
        }
        // Metade 1: tokens 16..31
        {
            const int m = load_row + 16;
            float   sv = -INFINITY;
            int32_t si = -1;
            int     sb = 0;
            if (m < M && row < V) {
                const float val = (lds_red[0][m][load_col] + lds_red[2][m][load_col]) +
                                  (lds_red[1][m][load_col] + lds_red[3][m][load_col]);
                const float approx = val * sc_r;
                if (!isfinite(approx)) { sb = 1; } else { sv = approx; si = row; }
            }
            m5_reduzir_argmax_dpp16(sv, si, sb);
            if (load_col == 15 && m < M) {
                m5_comb_argmax_d32(blk_v1, blk_i1, blk_b1, sv, si, sb, blk_v1, blk_i1, blk_b1);
            }
        }
        __syncthreads();
    }

    if (load_col == 15) {
        if (load_row < M) {
            const int64_t out_off0 = static_cast<int64_t>(load_row) * n_blks + blk;
            scratch_vals[out_off0] = (blk_b0 != 0) ? NAN : blk_v0;
            scratch_ids[out_off0]  = (blk_b0 != 0) ? -1  : blk_i0;
        }
        if (load_row + 16 < M) {
            const int64_t out_off1 = static_cast<int64_t>(load_row + 16) * n_blks + blk;
            scratch_vals[out_off1] = (blk_b1 != 0) ? NAN : blk_v1;
            scratch_ids[out_off1]  = (blk_b1 != 0) ? -1  : blk_i1;
        }
    }
}

/**
 * @brief PODA2 Draft Fast Argmax Fase 2: reduz `n_blks` (`1024`) pares `(val, id)` por token em 1 CTA de 256 threads (~2.5 us).
 *
 * Consolida a bandeira `err_out[tok]` da Fase 1 (D-R32-1 sobre `h_bf16`) com eventuais `NaN`/erros propagados
 * nos `n_blks` parciais e grava `tok_out[tok]` e `err_out[tok]` (`0` = OK, `1` = NaN/Inf).
 *
 * @param scratch_vals Valores máximos por bloco `[M, n_blks]` FP32.
 * @param scratch_ids Índices vencedores por bloco `[M, n_blks]` int32.
 * @param tok_out Token argmax aproximado `[M]` int32 (`-1` em erro D-R32-1).
 * @param err_out Bandeira D-R32-1 `[M]` int32 (in/out).
 * @param M Número de tokens (`1..32`).
 * @param n_blks Número de blocos por token (`ceil(V / 256)`, ex.: `1024`).
 * @llmdoc `48 B` LDS (`Occ=4`), `<= 24` VGPRs, `0` spill, `0` `private_seg`, `0` `ds_bpermute`, determinístico.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_draft_argmax_fase2(
    const float* __restrict__ scratch_vals,
    const int32_t* __restrict__ scratch_ids,
    int32_t* __restrict__ tok_out,
    int32_t* __restrict__ err_out,
    int M,
    int n_blks
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63

    const float*   vals_row = scratch_vals + static_cast<int64_t>(tok) * n_blks;
    const int32_t* ids_row  = scratch_ids  + static_cast<int64_t>(tok) * n_blks;

    float   best_v = -INFINITY;
    int32_t best_i = -1;
    int     best_b = 0;

    for (int b = tid; b < n_blks; b += 256) {
        const float   v  = vals_row[b];
        const int32_t id = ids_row[b];
        if (!isfinite(v) || id < 0) {
            best_b = 1;
        } else if (best_i < 0 || v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }

    m5_reduzir_argmax_dpp16(best_v, best_i, best_b);

    const float   v0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 15));
    const int32_t i0 = __builtin_amdgcn_readlane(best_i, 15);
    const int     b0 = __builtin_amdgcn_readlane(best_b, 15);
    const float   v1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 31));
    const int32_t i1 = __builtin_amdgcn_readlane(best_i, 31);
    const int     b1 = __builtin_amdgcn_readlane(best_b, 31);
    const float   v2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 47));
    const int32_t i2 = __builtin_amdgcn_readlane(best_i, 47);
    const int     b2 = __builtin_amdgcn_readlane(best_b, 47);
    const float   v3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 63));
    const int32_t i3 = __builtin_amdgcn_readlane(best_i, 63);
    const int     b3 = __builtin_amdgcn_readlane(best_b, 63);

    __shared__ float   lds_v[4]; // 16 B
    __shared__ int32_t lds_i[4]; // 16 B
    __shared__ int32_t lds_b[4]; // 16 B (Total = 48 B!)

    if (lane == 0) {
        float va = -INFINITY, vb = -INFINITY, rv = -INFINITY;
        int32_t ia = -1, ib = -1, ri = -1;
        int ba = 0, bb = 0, rb = 0;
        m5_comb_argmax_d32(v0, i0, b0, v1, i1, b1, va, ia, ba);
        m5_comb_argmax_d32(v2, i2, b2, v3, i3, b3, vb, ib, bb);
        m5_comb_argmax_d32(va, ia, ba, vb, ib, bb, rv, ri, rb);
        lds_v[wid] = rv;
        lds_i[wid] = ri;
        lds_b[wid] = rb;
    }
    __syncthreads();

    if (tid == 0) {
        float va = -INFINITY, vb = -INFINITY, fv = -INFINITY;
        int32_t ia = -1, ib = -1, fi = -1;
        int ba = 0, bb = 0, fb = 0;
        m5_comb_argmax_d32(lds_v[0], lds_i[0], lds_b[0], lds_v[1], lds_i[1], lds_b[1], va, ia, ba);
        m5_comb_argmax_d32(lds_v[2], lds_i[2], lds_b[2], lds_v[3], lds_i[3], lds_b[3], vb, ib, bb);
        m5_comb_argmax_d32(va, ia, ba, vb, ib, bb, fv, fi, fb);

        const int err_prev = err_out[tok];
        if (err_prev != 0 || fb != 0 || fi < 0 || !isfinite(fv)) {
            err_out[tok] = 1;
            tok_out[tok] = -1;
        } else {
            err_out[tok] = 0;
            tok_out[tok] = fi;
        }
    }
}

/**
 * @brief Lança PODA2 Draft Fast Argmax Fase 1 para rascunhos MTP (`M = 1..32`), pulando `coletar`/`refinar`/`reduce`!
 *
 * Reduz diretamente cada bloco de `256` colunas do vocabulário (`n_blks = ceil(V / 256) = 1024`) para
 * `1` par `(val, id)` em `scratch_vals`/`scratch_ids` (`<= M * 1024` elementos) e executa 1 kernel final
 * de `M` CTAs (`~2.5 us`), economizando escrita de `hi_out [M, V]` e ~180 us por passo de draft MTP
 * (o Trunk mantém verificação 100% lossless `δ=0`). Propaga estritamente D-R32-1 (`err_out[tok] = 1` se `h_bf16`
 * ou `w_scale` contiver NaN/Inf).
 *
 * @param h_bf16 Estados ocultos `[M, 5632]` BF16.
 * @param w_i8 Sombra INT8 `[V, 5632]` int8.
 * @param w_scale Escalas por linha `[V]` FP32.
 * @param x_scale_buf Buffer opcional `[M]` FP32 (pode ser `nullptr`; preenchido com `1.0f` quando não-nulo).
 * @param scratch_vals Scratch FP32 com capacidade `>= M * ceil(V / 256)` floats (`<= 128 KiB` em `M=32, V=262144`).
 * @param scratch_ids Scratch int32 com capacidade `>= M * ceil(V / 256)` int32 (`<= 128 KiB` em `M=32, V=262144`).
 * @param tok_out Saída argmax `[M]` int32 (`-1` se erro D-R32-1).
 * @param err_out Bandeiras D-R32-1 `[M]` int32 (`0` = OK, `1` = NaN/Inf).
 * @param M Número de tokens (`1..32`).
 * @param V Vocabulário (`> 0`, ex.: `262144`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso ou `M == 0`, `-1` se ponteiros/parâmetros inválidos).
 * @llmdoc 2 kernels HIP-Graph-safe, `0` spill, `<= 96` VGPRs, `0` AGPR, `0` `private_seg`, `0` `ds_bpermute`, D-R32-1 estrito.
 */
extern "C" int mk_m5_poda2_draft_argmax_fase1_bf16(
    const void* h_bf16,
    const void* w_i8,
    const void* w_scale,
    void* x_scale_buf,
    void* scratch_vals,
    void* scratch_ids,
    void* tok_out,
    void* err_out,
    int M,
    int V,
    void* stream
) {
    if (M < 0 || M > 32 || V <= 0) return -1;
    if (M == 0) return 0;
    if (!h_bf16 || !w_i8 || !w_scale || !scratch_vals || !scratch_ids || !tok_out || !err_out) {
        return -1;
    }

    const int n_blks = (V + 255) / 256;
    hipStream_t st   = reinterpret_cast<hipStream_t>(stream);

    if (M == 1) {
        hipLaunchKernelGGL(
            kernel_m5_poda2_draft_f1_i8_m1_nt,
            dim3(n_blks), dim3(256), 0, st,
            static_cast<const uint16_t*>(h_bf16),
            static_cast<const int8_t*>(w_i8),
            static_cast<const float*>(w_scale),
            static_cast<float*>(x_scale_buf),
            static_cast<float*>(scratch_vals),
            static_cast<int32_t*>(scratch_ids),
            static_cast<int32_t*>(err_out),
            V
        );
    } else if (M == 2) {
        hipLaunchKernelGGL(
            (kernel_m5_poda2_draft_f1_i8_mc_nt<2>),
            dim3(n_blks), dim3(256), 0, st,
            static_cast<const uint16_t*>(h_bf16),
            static_cast<const int8_t*>(w_i8),
            static_cast<const float*>(w_scale),
            static_cast<float*>(x_scale_buf),
            static_cast<float*>(scratch_vals),
            static_cast<int32_t*>(scratch_ids),
            static_cast<int32_t*>(err_out),
            V
        );
    } else if (M == 3) {
        hipLaunchKernelGGL(
            (kernel_m5_poda2_draft_f1_i8_mc_nt<3>),
            dim3(n_blks), dim3(256), 0, st,
            static_cast<const uint16_t*>(h_bf16),
            static_cast<const int8_t*>(w_i8),
            static_cast<const float*>(w_scale),
            static_cast<float*>(x_scale_buf),
            static_cast<float*>(scratch_vals),
            static_cast<int32_t*>(scratch_ids),
            static_cast<int32_t*>(err_out),
            V
        );
    } else if (M == 4) {
        hipLaunchKernelGGL(
            (kernel_m5_poda2_draft_f1_i8_mc_nt<4>),
            dim3(n_blks), dim3(256), 0, st,
            static_cast<const uint16_t*>(h_bf16),
            static_cast<const int8_t*>(w_i8),
            static_cast<const float*>(w_scale),
            static_cast<float*>(x_scale_buf),
            static_cast<float*>(scratch_vals),
            static_cast<int32_t*>(scratch_ids),
            static_cast<int32_t*>(err_out),
            V
        );
    } else if (M <= 16) {
        hipLaunchKernelGGL(
            kernel_m5_poda2_draft_f1_i8_mfma_m16_nt,
            dim3(n_blks), dim3(256), 0, st,
            static_cast<const uint16_t*>(h_bf16),
            static_cast<const int8_t*>(w_i8),
            static_cast<const float*>(w_scale),
            static_cast<float*>(x_scale_buf),
            static_cast<float*>(scratch_vals),
            static_cast<int32_t*>(scratch_ids),
            static_cast<int32_t*>(err_out),
            M, V
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_poda2_draft_f1_i8_mfma_m32_nt,
            dim3(n_blks), dim3(256), 0, st,
            static_cast<const uint16_t*>(h_bf16),
            static_cast<const int8_t*>(w_i8),
            static_cast<const float*>(w_scale),
            static_cast<float*>(x_scale_buf),
            static_cast<float*>(scratch_vals),
            static_cast<int32_t*>(scratch_ids),
            static_cast<int32_t*>(err_out),
            M, V
        );
    }

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        kernel_m5_poda2_draft_argmax_fase2,
        dim3(M), dim3(256), 0, st,
        static_cast<const float*>(scratch_vals),
        static_cast<const int32_t*>(scratch_ids),
        static_cast<int32_t*>(tok_out),
        static_cast<int32_t*>(err_out),
        M, n_blks
    );
    return static_cast<int>(hipGetLastError());
}
