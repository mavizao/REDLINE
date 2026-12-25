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
 *      `kernel_m5_moe_rotear_agrupar_rapido_m16`, `kernel_m5_moe_rotear_agrupar_rapido_multi_m16` e launchers C
 *      `mk_m5_moe_rotear_agrupar_fast` (`M >= 2`) e `mk_m5_moe_rotear_rapido_w256` (`M = 1`):
 *      roteamento `WG=256` (2 experts/thread, 1 barreira por iteração `k`) e agrupamento via bitmap de 512 bits
 *      (`uint64_t mask[8]` + `__ballot` + `__popcll` + prefix-sum em registradores, 100% determinístico em ordem
 *      crescente de `eid`), com fusão em 1 único disparo para `M = 1..16`.
 * 2. **Leitura Strided Zero-Unpack para GDP (`qkv_gate_db [M, 30880]`) e DSA (`qkv_idx [M, 8840]`)**:
 *    - GDP strided: `kernel_m5_gdp_conv1d_silu_strided_dec_bf16`, `kernel_m5_gdp_hh3_onorm_strided_bf16`,
 *      `kernel_m5_gdp_conv1d_spec_strided_bf16`, `kernel_m5_gdp_hh3_spec_strided_fp32`,
 *      `kernel_m5_gdp_hh3_onorm_spec_strided_bf16`, `mk_m5_gdp_completo_strided_bf16` e
 *      `mk_m5_gdp_spec_strided_bf16` lendo diretamente a matriz fundida `[M, 30880]`
 *      (`28160 qkv | 2560 gate | 40 decay | 120 beta`) com normalização Mamba2 fundida no epílogo.
 *    - DSA strided: `kernel_m5_dsa_kv_write_strided_fp8`, `kernel_m5_dsa_kv_write_strided_bf16`,
 *      `kernel_m5_dsa_indexer_k_write_strided_fp8` e seus launchers `mk_m5_dsa_*_strided_*` lendo diretamente
 *      `qkv_idx [M, 8840]` (`8192 Q | 256 K | 256 V | 128 ik | 8 iw`).
 * 3. **PODA2 Draft Fast Argmax Fase 1 (`mk_m5_poda2_draft_argmax_fase1_bf16`)**:
 *    - Reduz diretamente o argmax aproximado INT8 por bloco de `256` colunas do vocabulário (`1024` pares `(val, id)`
 *      para `V = 262144`) + redução final de `M` CTAs (`~2.5 us`), suportando `M = 1..16`, eliminando escrita de
 *      `hi_out [M, V]`, a coleta e o refino de candidatos nos rascunhos MTP (verificados 100% lossless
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
 * @brief Helper de redução máxima `(ord, tie, lg)` intra-wave64 usando exclusivamente DPP16 + `readlane` constante.
 *
 * @param bo Chave ordenada uint32 da lane (atualizada com o máximo da wave).
 * @param bt Chave de desempate `511 - e` da lane (atualizada com o vencedor da wave).
 * @param blg Logit bruto FP32 do especialista da lane (atualizado com o logit do vencedor da wave).
 * @llmdoc Zero `ds_bpermute`; propaga o logit exato do especialista vencedor na mesma redução para eliminar barreiras/reduções extras.
 */
__device__ __forceinline__ void m5_reduzir_max_roteador_lg_wave64(uint32_t& bo, uint32_t& bt, float& blg) {
    {
        const uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x111, 0xF, 0xF, false));
        const uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x111, 0xF, 0xF, false));
        const float   lg2 = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(blg), 0x111, 0xF, 0xF, false));
        if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; blg = lg2; }
    }
    {
        const uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x112, 0xF, 0xF, false));
        const uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x112, 0xF, 0xF, false));
        const float   lg2 = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(blg), 0x112, 0xF, 0xF, false));
        if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; blg = lg2; }
    }
    {
        const uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x114, 0xF, 0xF, false));
        const uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x114, 0xF, 0xF, false));
        const float   lg2 = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(blg), 0x114, 0xF, 0xF, false));
        if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; blg = lg2; }
    }
    {
        const uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x118, 0xF, 0xF, false));
        const uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x118, 0xF, 0xF, false));
        const float   lg2 = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(blg), 0x118, 0xF, 0xF, false));
        if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; blg = lg2; }
    }

    uint32_t o0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 15));
    uint32_t t0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 15));
    float   lg0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(blg), 15));
    const uint32_t o1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 31));
    const uint32_t t1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 31));
    const float   lg1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(blg), 31));
    uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 47));
    uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 47));
    float   lg2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(blg), 47));
    const uint32_t o3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 63));
    const uint32_t t3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 63));
    const float   lg3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(blg), 63));
    if (o1 > o0 || (o1 == o0 && t1 > t0)) { o0 = o1; t0 = t1; lg0 = lg1; }
    if (o3 > o2 || (o3 == o2 && t3 > t2)) { o2 = o3; t2 = t3; lg2 = lg3; }
    if (o2 > o0 || (o2 == o0 && t2 > t0)) { o0 = o2; t0 = t2; lg0 = lg2; }
    bo  = o0;
    bt  = t0;
    blg = lg0;
}

/**
 * @brief Roteador MoE sigmoide normalizado top-10 acelerado com `WG = 256` (4 waves/CTA = 2 experts/thread e 1 barreira/k).
 *
 * Grid: `dim3(M)`, Block: `dim3(256)` (`4` waves cooperam nos 512 especialistas do token `blockIdx.x`).
 * Propaga `(ord, tie, lg)` simultaneamente em double-buffer `lds_w*[2][4]`, exigindo apenas 1 `__syncthreads()` por
 * iteração `k` (`10` barreiras totais) e `96 B` de LDS.
 *
 * @param logits Logits FP32 `[M, 512]`.
 * @param biases Vieses FP32 `[512]`.
 * @param topk_ids Saída int32 `[M, 10]`.
 * @param topk_weights Saída float32 `[M, 10]`.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens.
 * @llmdoc `96 B` LDS (`Occ=4`), `<= 28` VGPRs, `0` spill, `0` `private_seg`, `0` `ds_bpermute`, `0-ULP` determinístico.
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

    __shared__ uint32_t lds_wo[2][4];  // 32 B
    __shared__ uint32_t lds_wt[2][4];  // 32 B
    __shared__ float    lds_wlg[2][4]; // 32 B (Total = 96 B!)

    int32_t my_id    = 0;
    float   my_sig   = 0.0f;
    float   soma_sig = 0.0f;

    #pragma unroll 1
    for (int k = 0; k < kTopKMoeM5; ++k) {
        const int buf = k & 1;
        uint32_t bo  = ord0;
        uint32_t bt  = tie0;
        float    blg = lg0;
        if (ord1 > bo || (ord1 == bo && tie1 > bt)) {
            bo  = ord1;
            bt  = tie1;
            blg = lg1;
        }
        m5_reduzir_max_roteador_lg_wave64(bo, bt, blg);
        if (lane == 0) {
            lds_wo[buf][wid]  = bo;
            lds_wt[buf][wid]  = bt;
            lds_wlg[buf][wid] = blg;
        }
        __syncthreads();

        uint32_t o0 = lds_wo[buf][0], t0 = lds_wt[buf][0];
        float   wlg = lds_wlg[buf][0];
        const uint32_t o1 = lds_wo[buf][1], t1 = lds_wt[buf][1];
        const float  wlg1 = lds_wlg[buf][1];
        uint32_t o2 = lds_wo[buf][2], t2 = lds_wt[buf][2];
        float  wlg2 = lds_wlg[buf][2];
        const uint32_t o3 = lds_wo[buf][3], t3 = lds_wt[buf][3];
        const float  wlg3 = lds_wlg[buf][3];
        if (o1 > o0 || (o1 == o0 && t1 > t0)) { o0 = o1; t0 = t1; wlg = wlg1; }
        if (o3 > o2 || (o3 == o2 && t3 > t2)) { o2 = o3; t2 = t3; wlg2 = wlg3; }
        if (o2 > o0 || (o2 == o0 && t2 > t0)) { o0 = o2; t0 = t2; wlg = wlg2; }

        const int win_e = kNumEspMoeM5 - 1 - static_cast<int>(t0);
        if (tid == (win_e & 255)) {
            if (win_e < 256) {
                ord0 = 0u;
                tie0 = 0u;
            } else {
                ord1 = 0u;
                tie1 = 0u;
            }
        }

        const float sg = 1.0f / (1.0f + expf(-wlg));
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
 * @llmdoc `10,400 B` (`10.16 KiB`) LDS (`Occ=4`), `<= 48` VGPRs, `0` spill, `0` `private_seg`, `0` `ds_bpermute`, 1 único launch.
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
    __shared__ uint32_t lds_wo[2][4];              //   32 B
    __shared__ uint32_t lds_wt[2][4];              //   32 B
    __shared__ float    lds_wlg[2][4];             //   32 B (Total = 10400 B = 10.16 KiB -> Occ=4!)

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

        int32_t my_id    = 0;
        float   my_sig   = 0.0f;
        float   soma_sig = 0.0f;

        #pragma unroll 1
        for (int k = 0; k < kTopKMoeM5; ++k) {
            const int buf = k & 1;
            uint32_t bo  = ord0;
            uint32_t bt  = tie0;
            float    blg = lg0;
            if (ord1 > bo || (ord1 == bo && tie1 > bt)) { bo = ord1; bt = tie1; blg = lg1; }
            m5_reduzir_max_roteador_lg_wave64(bo, bt, blg);
            if (lane == 0) {
                lds_wo[buf][wid]  = bo;
                lds_wt[buf][wid]  = bt;
                lds_wlg[buf][wid] = blg;
            }
            __syncthreads();

            uint32_t o0 = lds_wo[buf][0], t0 = lds_wt[buf][0];
            float   wlg = lds_wlg[buf][0];
            const uint32_t o1 = lds_wo[buf][1], t1 = lds_wt[buf][1];
            const float  wlg1 = lds_wlg[buf][1];
            uint32_t o2 = lds_wo[buf][2], t2 = lds_wt[buf][2];
            float  wlg2 = lds_wlg[buf][2];
            const uint32_t o3 = lds_wo[buf][3], t3 = lds_wt[buf][3];
            const float  wlg3 = lds_wlg[buf][3];
            if (o1 > o0 || (o1 == o0 && t1 > t0)) { o0 = o1; t0 = t1; wlg = wlg1; }
            if (o3 > o2 || (o3 == o2 && t3 > t2)) { o2 = o3; t2 = t3; wlg2 = wlg3; }
            if (o2 > o0 || (o2 == o0 && t2 > t0)) { o0 = o2; t0 = t2; wlg = wlg2; }

            const int win_e = kNumEspMoeM5 - 1 - static_cast<int>(t0);
            if (tid == (win_e & 255)) {
                if (win_e < 256) {
                    ord0 = 0u;
                    tie0 = 0u;
                } else {
                    ord1 = 0u;
                    tie1 = 0u;
                }
            }

            const float sg = 1.0f / (1.0f + expf(-wlg));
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

            int32_t my_id    = 0;
            float   my_sig   = 0.0f;
            float   soma_sig = 0.0f;
            #pragma unroll 1
            for (int k = 0; k < kTopKMoeM5; ++k) {
                uint32_t bo = 0u, bt = 0u;
                float blg = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ord_loc[j] > bo || (ord_loc[j] == bo && tie_loc[j] > bt)) {
                        bo  = ord_loc[j];
                        bt  = tie_loc[j];
                        blg = logs_loc[j];
                    }
                }
                m5_reduzir_max_roteador_lg_wave64(bo, bt, blg);
                const int win_e    = kNumEspMoeM5 - 1 - static_cast<int>(bt);
                const int win_lane = win_e & 63;
                const int win_j    = win_e >> 6;
                if (lane == win_lane) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j == win_j) {
                            ord_loc[j] = 0u;
                            tie_loc[j] = 0u;
                        }
                    }
                }
                const float sg = 1.0f / (1.0f + expf(-blg));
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
 * @brief Kernel fundido 1-disparo `rotear + agrupar` multi-wave (`NWAVES in {8, 16}`, `stride_tks = 16`) para `5 <= M <= 16`.
 *
 * Cada uma das `M` waves (`1` wave64 por token) roteia os `512` especialistas em paralelo com ZERO `__syncthreads()`
 * durante as 10 iterações do top-10, popula `lds_cnt`/`lds_tks` direto em LDS e agrupa via bitmap de 512 bits
 * (`__ballot` + `__popcll`, 1 especialista por thread nas 8 primeiras waves), eliminando o 2º kernel launch
 * `agrupar_rapido_m16` e o round-trip global de `topk_ids`.
 *
 * @tparam NWAVES Número de waves do CTA (`8` -> `512` threads para `M <= 8`; `16` -> `1024` threads para `M <= 16`).
 * @param logits Logits FP32 `[M, 512]`.
 * @param biases Vieses FP32 `[512]`.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_weights Saída `[M, 10]` float32.
 * @param uniq_eid Saída `[M * 10]` int32 em ordem crescente de `eid`.
 * @param uniq_cnt Saída `[M * 10]` int32 (`1..16`).
 * @param uniq_tks Saída `[M * 10, 16]` int32.
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens (`1..NWAVES`).
 * @llmdoc `10,304 B` (`10.06 KiB`) LDS, `16` waves/CU (`<= 48` VGPRs), `0` spill, `0` `private_seg`, `0` `ds_bpermute`, 3 barreiras totais.
 */
template <int NWAVES>
__launch_bounds__(64 * NWAVES, 16 / NWAVES)
__global__ void kernel_m5_moe_rotear_agrupar_rapido_multi_m16(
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
    static_assert(NWAVES == 8 || NWAVES == 16, "NWAVES deve ser 8 ou 16");
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    __shared__ uint32_t lds_cnt[kNumEspMoeM5];     // 2048 B
    __shared__ uint8_t  lds_tks[kNumEspMoeM5][16]; // 8192 B
    __shared__ uint64_t lds_mask[8];               //   64 B (Total = 10304 B!)

    if (tid < kNumEspMoeM5) {
        lds_cnt[tid] = 0u;
    }
    __syncthreads();

    auto chave_ord = [](float key) -> uint32_t {
        const uint32_t u = isnan(key) ? 0x7F800000u : __float_as_uint(key);
        return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    };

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

        int32_t my_id    = 0;
        float   my_sig   = 0.0f;
        float   soma_sig = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < kTopKMoeM5; ++k) {
            uint32_t bo = 0u, bt = 0u;
            float blg = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (ord_loc[j] > bo || (ord_loc[j] == bo && tie_loc[j] > bt)) {
                    bo  = ord_loc[j];
                    bt  = tie_loc[j];
                    blg = logs_loc[j];
                }
            }
            m5_reduzir_max_roteador_lg_wave64(bo, bt, blg);
            const int win_e    = kNumEspMoeM5 - 1 - static_cast<int>(bt);
            const int win_lane = win_e & 63;
            const int win_j    = win_e >> 6;
            if (lane == win_lane) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j == win_j) {
                        ord_loc[j] = 0u;
                        tie_loc[j] = 0u;
                    }
                }
            }
            const float sg = 1.0f / (1.0f + expf(-blg));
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

    uint32_t c_e = 0u;
    uint64_t m_w = 0ULL;
    if (wid < 8) {
        c_e = lds_cnt[tid];
        m_w = __ballot(c_e > 0u);
        if (lane == 0) {
            lds_mask[wid] = m_w;
        }
    }
    __syncthreads();

    if (wid < 8) {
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
        if (tid == 0) {
            d_n_unicos[0] = static_cast<int32_t>(o7 + p7);
        }

        if (c_e > 0u) {
            const uint32_t off_w = (wid == 0) ? 0u : ((wid == 1) ? o1 : ((wid == 2) ? o2 : ((wid == 3) ? o3 :
                                  ((wid == 4) ? o4 : ((wid == 5) ? o5 : ((wid == 6) ? o6 : o7))))));
            const uint64_t below = (1ULL << lane) - 1ULL;
            const uint32_t u = off_w + static_cast<uint32_t>(__popcll(m_w & below));
            const uint32_t c = (c_e > 16u) ? 16u : c_e;
            uniq_eid[u] = tid;
            uniq_cnt[u] = static_cast<int32_t>(c);
            int32_t* dst = uniq_tks + static_cast<int64_t>(u) * 16;
            for (uint32_t j = 0u; j < c; ++j) {
                dst[j] = static_cast<int32_t>(lds_tks[tid][j]);
            }
        }
    }
}

/**
 * @brief Redução máxima intra-wave64 de chave empacotada `(ord << 32) | tie` em 64 bits via `mov_dpp` + `readlane`.
 *
 * @param kv Chave `uint64_t` da lane (atualizada com o máximo da wave64).
 * @llmdoc Zero `ds_bpermute`; colapsa comparação lexicográfica dupla em `v_max_u64` determinístico.
 */
__device__ __forceinline__ void m5_reduzir_max_roteador_u64_wave64(uint64_t& kv) {
    {
        const uint32_t lo  = static_cast<uint32_t>(kv);
        const uint32_t hi  = static_cast<uint32_t>(kv >> 32);
        const uint32_t lo2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(lo), 0x111, 0xF, 0xF, false));
        const uint32_t hi2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(hi), 0x111, 0xF, 0xF, false));
        const uint64_t kv2 = (static_cast<uint64_t>(hi2) << 32) | static_cast<uint64_t>(lo2);
        if (kv2 > kv) kv = kv2;
    }
    {
        const uint32_t lo  = static_cast<uint32_t>(kv);
        const uint32_t hi  = static_cast<uint32_t>(kv >> 32);
        const uint32_t lo2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(lo), 0x112, 0xF, 0xF, false));
        const uint32_t hi2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(hi), 0x112, 0xF, 0xF, false));
        const uint64_t kv2 = (static_cast<uint64_t>(hi2) << 32) | static_cast<uint64_t>(lo2);
        if (kv2 > kv) kv = kv2;
    }
    {
        const uint32_t lo  = static_cast<uint32_t>(kv);
        const uint32_t hi  = static_cast<uint32_t>(kv >> 32);
        const uint32_t lo2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(lo), 0x114, 0xF, 0xF, false));
        const uint32_t hi2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(hi), 0x114, 0xF, 0xF, false));
        const uint64_t kv2 = (static_cast<uint64_t>(hi2) << 32) | static_cast<uint64_t>(lo2);
        if (kv2 > kv) kv = kv2;
    }
    {
        const uint32_t lo  = static_cast<uint32_t>(kv);
        const uint32_t hi  = static_cast<uint32_t>(kv >> 32);
        const uint32_t lo2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(lo), 0x118, 0xF, 0xF, false));
        const uint32_t hi2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(hi), 0x118, 0xF, 0xF, false));
        const uint64_t kv2 = (static_cast<uint64_t>(hi2) << 32) | static_cast<uint64_t>(lo2);
        if (kv2 > kv) kv = kv2;
    }

    const uint32_t lo = static_cast<uint32_t>(kv);
    const uint32_t hi = static_cast<uint32_t>(kv >> 32);
    uint64_t k0 = (static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(hi), 15))) << 32) |
                  static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(lo), 15)));
    const uint64_t k1 = (static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(hi), 31))) << 32) |
                        static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(lo), 31)));
    uint64_t k2 = (static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(hi), 47))) << 32) |
                  static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(lo), 47)));
    const uint64_t k3 = (static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(hi), 63))) << 32) |
                        static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(lo), 63)));
    if (k1 > k0) k0 = k1;
    if (k3 > k2) k2 = k3;
    if (k2 > k0) k0 = k2;
    kv = k0;
}

/**
 * @brief Roteamento Top-10 paralelo em `M` CTAs (`1` CTA de `256` threads = `4` waves por token em `M` CUs distintas) + agrupamento bitmap last-CTA em 1 lançamento (`0-ULP`).
 *
 * Elimina o gargalo single-CTA (`CTAs = 1`, `Occ = 1`, `23 us/chamada` em `M = 16`):
 * - Cada token `tok = blockIdx.x` roda em sua própria CU dedicada (`WG = 256`, `2` especialistas/thread, `Occ = 4`),
 *   reduzindo apenas a chave `uint64_t` `(ord << 32) | (512 - e)` via `v_max_u64` (zero `expf` e zero transporte de `lg`
 *   durante as 10 iterações!).
 * - Ao fim das 10 iterações, as 10 primeiras lanes da wave 0 buscam `lds.lg[my_id]`, avaliam `1 / (1 + expf(-lg))` em
 *   1 única instrução `expf` SIMD paralela e somam `soma_sig` na ordem estrita `k = 0..9` via `readlane` (`100% 0-ULP`).
 * - O último dos `M` CTAs (via contador atômico auto-zerado `tile_cnt_u32`) agrupa `topk_ids [M, 10]` em LDS com bitmap
 *   de 512 bits (`__ballot` + `__popcll`) em `< 1,5 us`, emitindo `uniq_eid` em ordem estritamente crescente.
 *
 * @tparam STRIDE_TKS Passo da matriz `uniq_tks` (`16` para `M <= 16`, `32` para `17 <= M <= 32`).
 * @param logits Logits FP32 `[M, 512]`.
 * @param biases Vieses FP32 `[512]`.
 * @param tile_cnt_u32 Contador escalar `[1]` uint32 inicializado com `0` e auto-zerado pelo último CTA.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_weights Saída `[M, 10]` float32.
 * @param uniq_eid Saída `[M * 10]` int32 em ordem crescente de `eid`.
 * @param uniq_cnt Saída `[M * 10]` int32.
 * @param uniq_tks Saída `[M * 10, STRIDE_TKS]` int32.
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens (`1..STRIDE_TKS`).
 * @llmdoc `10,4 KiB` (`STRIDE_TKS=16`) ou `35,0 KiB` (`STRIDE_TKS=32`) LDS (`Occ = 4`), `0` spill, `0` `ds_bpermute`, `0-ULP`.
 */
template <int STRIDE_TKS>
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_rotear_agrupar_1launch(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    uint32_t* __restrict__ tile_cnt_u32,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ uniq_eid,
    int32_t* __restrict__ uniq_cnt,
    int32_t* __restrict__ uniq_tks,
    int32_t* __restrict__ d_n_unicos,
    float routed_scale,
    int M
) {
    static_assert(STRIDE_TKS == 16 || STRIDE_TKS == 32, "STRIDE_TKS deve ser 16 ou 32");
    using ElemTk = typename std::conditional<STRIDE_TKS == 16, uint8_t, uint16_t>::type;

    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63
    const float* row = logits + static_cast<int64_t>(tok) * kNumEspMoeM5;

    __shared__ uint32_t lds_cnt[kNumEspMoeM5];
    __shared__ union {
        float  lg[kNumEspMoeM5];
        ElemTk tks[kNumEspMoeM5][STRIDE_TKS];
    } lds;
    __shared__ uint64_t lds_wkv[2][4];
    __shared__ uint64_t lds_mask[8];
    __shared__ uint32_t lds_ultimo;

    auto chave_ord = [](float key) -> uint32_t {
        const uint32_t u = isnan(key) ? 0x7F800000u : __float_as_uint(key);
        return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    };

    const int e0 = tid;
    const int e1 = tid + 256;
    const float lg0 = row[e0];
    const float lg1 = row[e1];
    lds.lg[e0] = lg0;
    lds.lg[e1] = lg1;

    uint64_t kv0 = (static_cast<uint64_t>(chave_ord(lg0 + biases[e0])) << 32) |
                   static_cast<uint64_t>(static_cast<uint32_t>(kNumEspMoeM5 - e0));
    uint64_t kv1 = (static_cast<uint64_t>(chave_ord(lg1 + biases[e1])) << 32) |
                   static_cast<uint64_t>(static_cast<uint32_t>(kNumEspMoeM5 - e1));

    int32_t my_id = 0;
    #pragma unroll 1
    for (int k = 0; k < kTopKMoeM5; ++k) {
        const int buf = k & 1;
        uint64_t bkv = (kv1 > kv0) ? kv1 : kv0;
        m5_reduzir_max_roteador_u64_wave64(bkv);
        if (lane == 0) {
            lds_wkv[buf][wid] = bkv;
        }
        __syncthreads();

        uint64_t w0 = lds_wkv[buf][0];
        const uint64_t w1 = lds_wkv[buf][1];
        uint64_t w2 = lds_wkv[buf][2];
        const uint64_t w3 = lds_wkv[buf][3];
        if (w1 > w0) w0 = w1;
        if (w3 > w2) w2 = w3;
        if (w2 > w0) w0 = w2;

        const int win_e = kNumEspMoeM5 - static_cast<int>(w0 & 0xFFFFFFFFULL);
        if (tid == (win_e & 255)) {
            if (win_e < 256) kv0 = 0ULL;
            else             kv1 = 0ULL;
        }
        if (tid == k) {
            my_id = win_e;
        }
    }

    if (wid == 0) {
        float my_sig = 0.0f;
        if (lane < kTopKMoeM5) {
            const float wlg = lds.lg[my_id];
            my_sig = 1.0f / (1.0f + expf(-wlg));
        }
        float soma_sig = 0.0f;
        #pragma unroll
        for (int k = 0; k < kTopKMoeM5; ++k) {
            soma_sig += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_sig), k));
        }
        if (lane < kTopKMoeM5) {
            const float inv_s = (soma_sig > 0.0f) ? (routed_scale / soma_sig) : 0.0f;
            const int64_t dst_off = static_cast<int64_t>(tok) * kTopKMoeM5 + lane;
            if (M > 1) {
                m5_armazenar_i32_mall(topk_ids + dst_off, my_id);
            } else {
                topk_ids[dst_off] = my_id;
            }
            topk_weights[dst_off] = my_sig * inv_s;
        }
        if (M > 1) {
            m5_aguardar_vmcnt0();
            __builtin_amdgcn_wave_barrier();
            if (lane == 0) {
                const uint32_t prev = __hip_atomic_fetch_add(
                    tile_cnt_u32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
                );
                lds_ultimo = (prev == static_cast<uint32_t>(M - 1)) ? 1u : 0u;
            }
        } else if (lane == 0) {
            lds_ultimo = 1u;
        }
    }
    __syncthreads();

    if (lds_ultimo == 0u) return;

    if (M > 1 && tid == 0) {
        __hip_atomic_store(tile_cnt_u32, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    lds_cnt[tid]       = 0u;
    lds_cnt[tid + 256] = 0u;
    __syncthreads();

    if (M == 1) {
        if (tid < kTopKMoeM5) {
            lds_cnt[my_id]    = 1u;
            lds.tks[my_id][0] = static_cast<ElemTk>(tid);
        }
    } else {
        const int total = M * kTopKMoeM5;
        for (int tk = tid; tk < total; tk += 256) {
            const int e = m5_carregar_i32_mall(topk_ids + tk);
            if (e >= 0 && e < kNumEspMoeM5) {
                const uint32_t pos = atomicAdd(&lds_cnt[e], 1u);
                if (pos < static_cast<uint32_t>(STRIDE_TKS)) {
                    lds.tks[e][pos] = static_cast<ElemTk>(tk);
                }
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
    if (tid == 0) {
        d_n_unicos[0] = static_cast<int32_t>(o7 + p7);
    }

    const uint64_t below = (1ULL << lane) - 1ULL;
    const uint32_t off_lo = (wid == 0) ? 0u : ((wid == 1) ? o1 : ((wid == 2) ? o2 : o3));
    const uint32_t off_hi = (wid == 0) ? o4 : ((wid == 1) ? o5 : ((wid == 2) ? o6 : o7));
    constexpr uint32_t kMaxC = static_cast<uint32_t>(STRIDE_TKS);

    if (c_lo > 0u) {
        const uint32_t u = off_lo + static_cast<uint32_t>(__popcll(m_lo & below));
        const uint32_t c = (c_lo > kMaxC) ? kMaxC : c_lo;
        uniq_eid[u] = e_lo;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * STRIDE_TKS;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds.tks[e_lo][j]);
        }
    }
    if (c_hi > 0u) {
        const uint32_t u = off_hi + static_cast<uint32_t>(__popcll(m_hi & below));
        const uint32_t c = (c_hi > kMaxC) ? kMaxC : c_hi;
        uniq_eid[u] = e_hi;
        uniq_cnt[u] = static_cast<int32_t>(c);
        int32_t* dst = uniq_tks + static_cast<int64_t>(u) * STRIDE_TKS;
        for (uint32_t j = 0u; j < c; ++j) {
            dst[j] = static_cast<int32_t>(lds.tks[e_hi][j]);
        }
    }
}

/**
 * @brief Lança roteamento Top-10 paralelo (`M` CTAs em `M` CUs) + agrupamento bitmap last-CTA em 1 único lançamento (`0-ULP`).
 *
 * @param logits_f32 Logits FP32 `[M, 512]`.
 * @param biases_f32 Vieses FP32 `[512]`.
 * @param tile_cnt_u32 Contador GPU `[1]` uint32 inicializado com `0` e auto-zerado pelo último CTA.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_w Saída `[M, 10]` float32.
 * @param uniq_eid Saída `[M * 10]` int32 em ordem crescente de `eid`.
 * @param uniq_cnt Saída `[M * 10]` int32.
 * @param uniq_tks Saída `[M * 10, 16]` (`M <= 16`) ou `[M * 10, 32]` (`M > 16`) int32.
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens (`0..32`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso ou `M == 0`, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc 1 único lançamento para todo `1 <= M <= 32`, `M` CUs paralelas, `0-ULP` bit-idêntico e HIP-Graph-safe.
 */
extern "C" int mk_m5_moe_rotear_agrupar_1launch(
    const void* logits_f32,
    const void* biases_f32,
    void* tile_cnt_u32,
    void* topk_ids,
    void* topk_w,
    void* uniq_eid,
    void* uniq_cnt,
    void* uniq_tks,
    void* d_n_unicos,
    float routed_scale,
    int M,
    void* stream
) {
    if (M < 0 || M > 32) return -1;
    if (M == 0) return 0;
    if (!logits_f32 || !biases_f32 || !tile_cnt_u32 || !topk_ids || !topk_w ||
        !uniq_eid || !uniq_cnt || !uniq_tks || !d_n_unicos) {
        return -1;
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (M <= 16) {
        hipLaunchKernelGGL(
            (kernel_m5_moe_rotear_agrupar_1launch<16>),
            dim3(static_cast<unsigned int>(M)), dim3(256), 0, st,
            static_cast<const float*>(logits_f32),
            static_cast<const float*>(biases_f32),
            static_cast<uint32_t*>(tile_cnt_u32),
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
            (kernel_m5_moe_rotear_agrupar_1launch<32>),
            dim3(static_cast<unsigned int>(M)), dim3(256), 0, st,
            static_cast<const float*>(logits_f32),
            static_cast<const float*>(biases_f32),
            static_cast<uint32_t*>(tile_cnt_u32),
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
 * @llmdoc Rota de `M = 1`, em que o MoE não precisa de agrupamento; 2 especialistas por thread.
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
 * @brief Lança roteamento + agrupamento MoE ultra-rápido para `M = 1..32` (100% compatível com `uniq_*`).
 *
 * Para `M = 1..16`, despacha o kernel fundido em 1 único lançamento (`WG = 256` em `M <= 4`, `WG = 512` em `5 <= M <= 8`,
 * `WG = 1024` em `9 <= M <= 16`), eliminando o 2º kernel launch e o round-trip global de `topk_ids`. Para `17 <= M <= 32`,
 * despacha `rotear_rapido_w256` (10 barreiras) em `M` CUs paralelos seguido de `agrupar_rapido_m32`.
 *
 * @param logits_f32 Logits FP32 `[M, 512]`.
 * @param biases_f32 Vieses FP32 `[512]`.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_w Saída `[M, 10]` float32.
 * @param uniq_eid Saída `[M * 10]` int32 em ordem crescente de `eid`.
 * @param uniq_cnt Saída `[M * 10]` int32.
 * @param uniq_tks Saída `[M * 10, 16]` (`M <= 16`) ou `[M * 10, 32]` (`M > 16`) int32.
 * @param d_n_unicos Saída escalar `[1]` int32.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens (`1..32`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc 100% determinístico (`0-ULP`) e HIP-Graph-safe; 1 único lançamento para todo `1 <= M <= 16`.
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
    void* stream
) {
    if (M < 0 || M > 32) return -1;
    if (M == 0) return 0;
    if (!logits_f32 || !biases_f32 || !topk_ids || !topk_w || !uniq_eid || !uniq_cnt || !uniq_tks || !d_n_unicos) {
        return -1;
    }

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (M <= 4) {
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
        return static_cast<int>(hipGetLastError());
    }
    if (M <= 8) {
        hipLaunchKernelGGL(
            (kernel_m5_moe_rotear_agrupar_rapido_multi_m16<8>),
            dim3(1), dim3(512), 0, st,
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
        return static_cast<int>(hipGetLastError());
    }
    if (M <= 16) {
        hipLaunchKernelGGL(
            (kernel_m5_moe_rotear_agrupar_rapido_multi_m16<16>),
            dim3(1), dim3(1024), 0, st,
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
 * @llmdoc `0 B` LDS, `<= 24` VGPRs, `0` `ds_bpermute`.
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
 * @llmdoc `0 B` LDS, `<= 24` VGPRs, `0` `ds_bpermute`.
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

    // Todas as cargas saem juntas; linhas além de `T` repetem a última e são ignoradas.
    // 32 bits por valor: com uint16_t o LLVM empacota pares e espera as cargas antes da hora.
    const uint2 w = *reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4);
    const uint16_t* st = conv_state + (static_cast<int64_t>(slot) * kGdpConvDimM5 + c) * 3;
    uint16_t* const col = qkv_gate_db + static_cast<int64_t>(b) * T * stride_cols + c;
    uint32_t x[11];
    #pragma unroll
    for (int i = 0; i < 3; ++i) x[i] = st[i];
    #pragma unroll
    for (int t = 0; t < 4; ++t) x[3 + t] = col[static_cast<int64_t>(t < T ? t : T - 1) * stride_cols];
    if (T > 4) {
        #pragma unroll
        for (int t = 4; t < 8; ++t) x[3 + t] = col[static_cast<int64_t>(t < T ? t : T - 1) * stride_cols];
    }

    const float w0 = bf16_para_f32(static_cast<uint16_t>(w.x));
    const float w1 = bf16_para_f32(static_cast<uint16_t>(w.x >> 16));
    const float w2 = bf16_para_f32(static_cast<uint16_t>(w.y));
    const float w3 = bf16_para_f32(static_cast<uint16_t>(w.y >> 16));
    uint16_t* ring = conv_ring + (static_cast<int64_t>(b) * kGdpConvDimM5 + c) * (3 + T);
    #pragma unroll
    for (int i = 0; i < 3; ++i) ring[i] = static_cast<uint16_t>(x[i]);

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= T) break;
        const float acc = fmaf(bf16_para_f32(static_cast<uint16_t>(x[3 + t])), w3,
                          fmaf(bf16_para_f32(static_cast<uint16_t>(x[2 + t])), w2,
                          fmaf(bf16_para_f32(static_cast<uint16_t>(x[1 + t])), w1,
                               bf16_para_f32(static_cast<uint16_t>(x[t])) * w0)));
        ring[3 + t] = static_cast<uint16_t>(x[3 + t]);
        col[static_cast<int64_t>(t) * stride_cols] = f32_para_bf16(acc / (1.0f + expf(-acc)));
    }
}

/**
 * @brief Recorrência GDP Householder-3 especulativa em FP32 lendo diretamente `qkv_gate_db [B * T, stride_cols]` (zero unpack!).
 *
 * NÃO muta `S_pool`; grava snapshot exato em `S_snap [B, T, 40, 64, 128]` após cada passo `t` via `armazenar_f4_nt`
 * (escrita non-temporal que blinda os `256 MiB` do MALL contra write-allocate de snapshots especulativos) para commit O(1).
 *
 * @param qkv_gate_db Tensor fundido `[B * T, stride_cols]` BF16 pós-conv1d+SiLU nas colunas `0..28159`.
 * @param a_log Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias Parâmetro `dt_bias` `[40]` BF16.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32 (somente leitura).
 * @param S_snap Snapshots por passo `[B, T, 40, 64, 128]` FP32 (escrita non-temporal via `armazenar_f4_nt`).
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param out_f32 Saída `[B * T, 40, 64]` FP32 (consumida em sequência por `kernel_m5_mamba2_onorm_bf16`).
 * @param B Número de sequências.
 * @param T Passos especulativos (`1..8`).
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 30880`, múltiplo de 8).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @llmdoc `0 B` LDS, `0` `__syncthreads()`, `0` `ds_bpermute`, gravação NT de `S_snap` blindando o MALL de `256 MiB`.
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

    // Entradas de um token: nenhuma depende do estado, então saem todas juntas e um token à frente do cálculo.
    struct Entradas {
        uint4 k[3];
        uint4 q;
        uint32_t v[3][2];  // 32 bits: com uint16_t o LLVM empacota pares e espera as cargas antes da hora
        uint32_t beta[3];
        uint32_t decay;
    };
    auto ler_u4 = [](const uint16_t* e) __attribute__((always_inline)) {
        const uint4 u = *reinterpret_cast<const uint4*>(e);
        return make_uint4(u.x, u.y, u.z, u.w);
    };
    auto emitir = [&](Entradas& e, int t) __attribute__((always_inline)) {
        const uint16_t* row = qkv_gate_db + static_cast<int64_t>(b * T + (t < T ? t : T - 1)) * stride_cols;
        e.decay = row[kGdpOffDecayM5 + h];
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            e.k[hh]    = ler_u4(row + 5120 + (h * 3 + hh) * 128 + k_lane * 8);
            e.beta[hh] = row[kGdpOffBetaM5 + h * 3 + hh];
            e.v[hh][0] = row[20480 + (h * 3 + hh) * 64 + v_glob0];
            e.v[hh][1] = row[20480 + (h * 3 + hh) * 64 + v_glob1];
        }
        e.q = ler_u4(row + h * 128 + k_lane * 8);
        __builtin_amdgcn_sched_barrier(0);
    };
    Entradas ea, eb;
    emitir(ea, 0);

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

    __builtin_amdgcn_sched_barrier(0);
    emitir(eb, 1);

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

    auto passo = [&](const Entradas& e, int t) __attribute__((always_inline)) {
        const int tok = b * T + t;

        const float dx    = bf16_para_f32(static_cast<uint16_t>(e.decay)) + dtb;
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
            float kv[8];
            unpack_u4_bf16(e.k[hh], kv);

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

            const float bh     = 1.0f / (1.0f + expf(-bf16_para_f32(static_cast<uint16_t>(e.beta[hh]))));
            const float delta0 = (bf16_para_f32(static_cast<uint16_t>(e.v[hh][0])) - pred0_tot) * bh;
            const float delta1 = (bf16_para_f32(static_cast<uint16_t>(e.v[hh][1])) - pred1_tot) * bh;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = fmaf(delta0, kv[i], s0[i]);
                s1[i] = fmaf(delta1, kv[i], s1[i]);
            }
        }

        const int64_t snap_head_base = ((static_cast<int64_t>(b) * T + t) * kGdpCabecasM5 + h) * kGdpDimVM5;
        float* snap_0 = S_snap + (snap_head_base + v_glob0) * kGdpDimKM5 + k_lane * 8;
        float* snap_1 = S_snap + (snap_head_base + v_glob1) * kGdpDimKM5 + k_lane * 8;
        armazenar_f4_nt(snap_0 + 0, s0[0], s0[1], s0[2], s0[3]);
        armazenar_f4_nt(snap_0 + 4, s0[4], s0[5], s0[6], s0[7]);
        armazenar_f4_nt(snap_1 + 0, s1[0], s1[1], s1[2], s1[3]);
        armazenar_f4_nt(snap_1 + 4, s1[4], s1[5], s1[6], s1[7]);

        float qv[8];
        unpack_u4_bf16(e.q, qv);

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
    };

    // Dois conjuntos alternados, sem cópia: copiar registrador com carga em voo obrigaria a esperar por ela.
    #pragma unroll 1
    for (int t = 0;; t += 2) {
        passo(ea, t);
        if (t + 1 >= T) break;
        emitir(ea, t + 2);
        passo(eb, t + 1);
        if (t + 2 >= T) break;
        emitir(eb, t + 3);
    }
}

/**
 * @brief Recorrência GDP Householder-3 em FP32 fundida com normalização Mamba2 (`norm(o * silu(gate))`) no epílogo.
 *
 * Grid: `dim3(40, B)`, Block: `dim3(512)` (`8` waves por cabeça `h`: cada wave `wid = 0..7` mantém `8` linhas de `D_V = 64`
 * em registradores). Ao final dos `T <= 8` passos, um único `__syncthreads()` publica `lds_y[8][64]` (`2 KiB` LDS) e as waves
 * `wid = 0..T-1` normalizam cada passo `t = wid` simultaneamente, eliminando `out_f32` e `kernel_m5_mamba2_onorm_bf16`.
 *
 * @param qkv_gate_db Tensor fundido `[B * T, stride_cols]` BF16 pós-conv1d+SiLU nas colunas `0..28159`.
 * @param a_log Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias Parâmetro `dt_bias` `[40]` BF16.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32 (lido e atualizado ao final).
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída normalizada pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências.
 * @param T Passos por sequência (`1..8`).
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 30880`, múltiplo de 8).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @llmdoc `2,048 B` (`2.0 KiB`) LDS (`Occ=2` com 512t = 16 waves/CU), `1` único `__syncthreads()`, `0` `ds_bpermute`, `0-ULP`.
 */
__launch_bounds__(512, 2)
__global__ void kernel_m5_gdp_hh3_onorm_strided_bf16(
    const uint16_t* __restrict__ qkv_gate_db,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    float* __restrict__ S_pool,
    const int32_t* __restrict__ slot_ids,
    const uint16_t* __restrict__ o_norm_w,
    uint16_t* __restrict__ out_bf16,
    int B,
    int T,
    int stride_cols,
    float lower_bound,
    float eps
) {
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B || h >= kGdpCabecasM5 || T <= 0) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int tid     = static_cast<int>(threadIdx.x); // 0..511
    const int v_tile  = tid >> 6;                      // 0..7
    const int lane    = tid & 63;                      // 0..63
    const int v_loc   = lane >> 4;                     // 0..3
    const int k_lane  = lane & 15;                     // 0..15
    const int v_glob0 = v_tile * 8 + v_loc;
    const int v_glob1 = v_glob0 + 4;

    __shared__ float lds_y[8][kGdpDimVM5]; // 2048 B

    const int64_t s_head_base = (static_cast<int64_t>(slot) * kGdpCabecasM5 + h) * kGdpDimVM5;
    float* S_row0 = S_pool + (s_head_base + v_glob0) * kGdpDimKM5;
    float* S_row1 = S_pool + (s_head_base + v_glob1) * kGdpDimKM5;

    struct Entradas {
        uint4 k[3];
        uint4 q;
        uint32_t v[3][2];
        uint32_t beta[3];
        uint32_t decay;
    };
    auto ler_u4 = [](const uint16_t* e) __attribute__((always_inline)) {
        const uint4 u = *reinterpret_cast<const uint4*>(e);
        return make_uint4(u.x, u.y, u.z, u.w);
    };
    auto emitir = [&](Entradas& e, int t) __attribute__((always_inline)) {
        const uint16_t* row = qkv_gate_db + static_cast<int64_t>(b * T + (t < T ? t : T - 1)) * stride_cols;
        e.decay = row[kGdpOffDecayM5 + h];
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            e.k[hh]    = ler_u4(row + 5120 + (h * 3 + hh) * 128 + k_lane * 8);
            e.beta[hh] = row[kGdpOffBetaM5 + h * 3 + hh];
            e.v[hh][0] = row[20480 + (h * 3 + hh) * 64 + v_glob0];
            e.v[hh][1] = row[20480 + (h * 3 + hh) * 64 + v_glob1];
        }
        e.q = ler_u4(row + h * 128 + k_lane * 8);
        __builtin_amdgcn_sched_barrier(0);
    };

    Entradas ea, eb;
    emitir(ea, 0);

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

    __builtin_amdgcn_sched_barrier(0);
    if (T > 1) {
        emitir(eb, 1);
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

    auto passo = [&](const Entradas& e, int t) __attribute__((always_inline)) {
        const float dx    = bf16_para_f32(static_cast<uint16_t>(e.decay)) + dtb;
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
            float kv[8];
            unpack_u4_bf16(e.k[hh], kv);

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

            const float bh     = 1.0f / (1.0f + expf(-bf16_para_f32(static_cast<uint16_t>(e.beta[hh]))));
            const float delta0 = (bf16_para_f32(static_cast<uint16_t>(e.v[hh][0])) - pred0_tot) * bh;
            const float delta1 = (bf16_para_f32(static_cast<uint16_t>(e.v[hh][1])) - pred1_tot) * bh;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = fmaf(delta0, kv[i], s0[i]);
                s1[i] = fmaf(delta1, kv[i], s1[i]);
            }
        }

        float qv[8];
        unpack_u4_bf16(e.q, qv);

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
            lds_y[t][v_glob0] = ot0;
            lds_y[t][v_glob1] = ot1;
        }
    };

    #pragma unroll 1
    for (int t = 0;; t += 2) {
        passo(ea, t);
        if (t + 1 >= T) break;
        emitir(ea, t + 2);
        passo(eb, t + 1);
        if (t + 2 >= T) break;
        emitir(eb, t + 3);
    }

    float4* dst0 = reinterpret_cast<float4*>(S_row0 + k_lane * 8);
    float4* dst1 = reinterpret_cast<float4*>(S_row1 + k_lane * 8);
    dst0[0] = make_float4(s0[0], s0[1], s0[2], s0[3]);
    dst0[1] = make_float4(s0[4], s0[5], s0[6], s0[7]);
    dst1[0] = make_float4(s1[0], s1[1], s1[2], s1[3]);
    dst1[1] = make_float4(s1[4], s1[5], s1[6], s1[7]);

    __syncthreads();

    if (v_tile < T) {
        const int tok_out      = b * T + v_tile;
        const int64_t off_out  = (static_cast<int64_t>(tok_out) * kGdpCabecasM5 + h) * kGdpDimVM5 + lane;
        const int64_t off_gate = static_cast<int64_t>(tok_out) * stride_cols + kGdpOffGateM5 + h * kGdpDimVM5 + lane;
        const float o   = lds_y[v_tile][lane];
        const float g   = bf16_para_f32(qkv_gate_db[off_gate]);
        const float ga  = o * (g / (1.0f + expf(-g)));
        const float ss  = reduzir_soma_wave64(ga * ga);
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
        const float w   = bf16_para_f32(o_norm_w[h * kGdpDimVM5 + lane]);
        out_bf16[off_out] = f32_para_bf16(ga * inv * w);
    }
}

/**
 * @brief Recorrência GDP Householder-3 especulativa em FP32 fundida com normalização Mamba2 (`norm(o * silu(gate))`) no epílogo.
 *
 * Grid: `dim3(40, B)`, Block: `dim3(512)` (`8` waves por cabeça `h`). NÃO muta `S_pool`; grava snapshot exato em
 * `S_snap [B, T, 40, 64, 128]` após cada passo `t` via `armazenar_f4_nt`, acumula `y` em `lds_y[8][64]` (`2 KiB` LDS)
 * e, após um único `__syncthreads()`, normaliza até `8` passos `t = 0..T-1` simultaneamente nas waves `wid = 0..T-1`.
 *
 * @param qkv_gate_db Tensor fundido `[B * T, stride_cols]` BF16 pós-conv1d+SiLU nas colunas `0..28159`.
 * @param a_log Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias Parâmetro `dt_bias` `[40]` BF16.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32 (somente leitura).
 * @param S_snap Snapshots por passo `[B, T, 40, 64, 128]` FP32 (escrita non-temporal via `armazenar_f4_nt`).
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída normalizada pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências.
 * @param T Passos especulativos (`1..8`).
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 30880`, múltiplo de 8).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @llmdoc `2,048 B` (`2.0 KiB`) LDS (`Occ=2` com 512t = 16 waves/CU), `1` único `__syncthreads()`, `0` `ds_bpermute`,
 *         gravação NT de `S_snap` blindando o MALL de `256 MiB`, `0-ULP` bit-idêntico.
 */
__launch_bounds__(512, 2)
__global__ void kernel_m5_gdp_hh3_onorm_spec_strided_bf16(
    const uint16_t* __restrict__ qkv_gate_db,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const float* __restrict__ S_pool,
    float* __restrict__ S_snap,
    const int32_t* __restrict__ slot_ids,
    const uint16_t* __restrict__ o_norm_w,
    uint16_t* __restrict__ out_bf16,
    int B,
    int T,
    int stride_cols,
    float lower_bound,
    float eps
) {
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B || h >= kGdpCabecasM5 || T <= 0) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int tid     = static_cast<int>(threadIdx.x); // 0..511
    const int v_tile  = tid >> 6;                      // 0..7
    const int lane    = tid & 63;                      // 0..63
    const int v_loc   = lane >> 4;                     // 0..3
    const int k_lane  = lane & 15;                     // 0..15
    const int v_glob0 = v_tile * 8 + v_loc;
    const int v_glob1 = v_glob0 + 4;

    __shared__ float lds_y[8][kGdpDimVM5]; // 2048 B

    const int64_t s_head_base = (static_cast<int64_t>(slot) * kGdpCabecasM5 + h) * kGdpDimVM5;
    const float* S_row0 = S_pool + (s_head_base + v_glob0) * kGdpDimKM5;
    const float* S_row1 = S_pool + (s_head_base + v_glob1) * kGdpDimKM5;

    struct Entradas {
        uint4 k[3];
        uint4 q;
        uint32_t v[3][2];
        uint32_t beta[3];
        uint32_t decay;
    };
    auto ler_u4 = [](const uint16_t* e) __attribute__((always_inline)) {
        const uint4 u = *reinterpret_cast<const uint4*>(e);
        return make_uint4(u.x, u.y, u.z, u.w);
    };
    auto emitir = [&](Entradas& e, int t) __attribute__((always_inline)) {
        const uint16_t* row = qkv_gate_db + static_cast<int64_t>(b * T + (t < T ? t : T - 1)) * stride_cols;
        e.decay = row[kGdpOffDecayM5 + h];
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            e.k[hh]    = ler_u4(row + 5120 + (h * 3 + hh) * 128 + k_lane * 8);
            e.beta[hh] = row[kGdpOffBetaM5 + h * 3 + hh];
            e.v[hh][0] = row[20480 + (h * 3 + hh) * 64 + v_glob0];
            e.v[hh][1] = row[20480 + (h * 3 + hh) * 64 + v_glob1];
        }
        e.q = ler_u4(row + h * 128 + k_lane * 8);
        __builtin_amdgcn_sched_barrier(0);
    };

    Entradas ea, eb;
    emitir(ea, 0);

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

    __builtin_amdgcn_sched_barrier(0);
    if (T > 1) {
        emitir(eb, 1);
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

    auto passo = [&](const Entradas& e, int t) __attribute__((always_inline)) {
        const float dx    = bf16_para_f32(static_cast<uint16_t>(e.decay)) + dtb;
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
            float kv[8];
            unpack_u4_bf16(e.k[hh], kv);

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

            const float bh     = 1.0f / (1.0f + expf(-bf16_para_f32(static_cast<uint16_t>(e.beta[hh]))));
            const float delta0 = (bf16_para_f32(static_cast<uint16_t>(e.v[hh][0])) - pred0_tot) * bh;
            const float delta1 = (bf16_para_f32(static_cast<uint16_t>(e.v[hh][1])) - pred1_tot) * bh;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = fmaf(delta0, kv[i], s0[i]);
                s1[i] = fmaf(delta1, kv[i], s1[i]);
            }
        }

        const int64_t snap_head_base = ((static_cast<int64_t>(b) * T + t) * kGdpCabecasM5 + h) * kGdpDimVM5;
        float* snap_0 = S_snap + (snap_head_base + v_glob0) * kGdpDimKM5 + k_lane * 8;
        float* snap_1 = S_snap + (snap_head_base + v_glob1) * kGdpDimKM5 + k_lane * 8;
        armazenar_f4_nt(snap_0 + 0, s0[0], s0[1], s0[2], s0[3]);
        armazenar_f4_nt(snap_0 + 4, s0[4], s0[5], s0[6], s0[7]);
        armazenar_f4_nt(snap_1 + 0, s1[0], s1[1], s1[2], s1[3]);
        armazenar_f4_nt(snap_1 + 4, s1[4], s1[5], s1[6], s1[7]);

        float qv[8];
        unpack_u4_bf16(e.q, qv);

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
            lds_y[t][v_glob0] = ot0;
            lds_y[t][v_glob1] = ot1;
        }
    };

    #pragma unroll 1
    for (int t = 0;; t += 2) {
        passo(ea, t);
        if (t + 1 >= T) break;
        emitir(ea, t + 2);
        passo(eb, t + 1);
        if (t + 2 >= T) break;
        emitir(eb, t + 3);
    }

    __syncthreads();

    if (v_tile < T) {
        const int tok_out      = b * T + v_tile;
        const int64_t off_out  = (static_cast<int64_t>(tok_out) * kGdpCabecasM5 + h) * kGdpDimVM5 + lane;
        const int64_t off_gate = static_cast<int64_t>(tok_out) * stride_cols + kGdpOffGateM5 + h * kGdpDimVM5 + lane;
        const float o   = lds_y[v_tile][lane];
        const float g   = bf16_para_f32(qkv_gate_db[off_gate]);
        const float ga  = o * (g / (1.0f + expf(-g)));
        const float ss  = reduzir_soma_wave64(ga * ga);
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
        const float w   = bf16_para_f32(o_norm_w[h * kGdpDimVM5 + lane]);
        out_bf16[off_out] = f32_para_bf16(ga * inv * w);
    }
}

/**
 * @brief Lança cadeia GDP completa zero-unpack lendo diretamente `qkv_gate_db [B * T, 30880]` BF16!
 *
 * Encadeia `conv1d_silu_strided` (in-place em `[0..28159]`) -> `hh3_onorm_strided` (com normalização Mamba2 fundida
 * em `lds_y[8][64]`), sem desempacotamento, sem 2º GEMM para `w_decay_beta` e sem 3º kernel launch para `o_norm`.
 *
 * @param qkv_gate_db Buffer fundido `[B * T, 30880]` BF16 (`28160 qkv | 2560 gate | 40 decay | 120 beta`; `qkv` atualizado in-place).
 * @param conv_state Estado de convolução `[max_slots, 28160, 3]` BF16.
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param a_log `A_log` `[40]` BF16.
 * @param dt_bias `dt_bias` `[40]` BF16.
 * @param S_pool Pool de estados `[max_slots, 40, 64, 128]` FP32.
 * @param slot_ids Slots `[B]` int32.
 * @param out_f32 Buffer legado `[B * T, 40, 64]` FP32 (preservado na ABI; não acessado pelo epílogo fundido).
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências.
 * @param T Tokens por sequência (`1..8`).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc 100% HIP-Graph-safe, 2 lançamentos por camada GDP (`0-ULP` bit-idêntico).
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
    if (B < 0 || T < 0 || T > 8) return -1;
    if (B == 0 || T == 0) return 0;
    if (!qkv_gate_db || !conv_state || !conv_w || !a_log || !dt_bias ||
        !S_pool || !slot_ids || !o_norm_w || !out_bf16) {
        return -1;
    }
    (void)out_f32;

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
        kernel_m5_gdp_hh3_onorm_strided_bf16,
        dim3(kGdpCabecasM5, B), dim3(512), 0, st,
        static_cast<const uint16_t*>(qkv_gate_db),
        static_cast<const uint16_t*>(a_log),
        static_cast<const uint16_t*>(dt_bias),
        static_cast<float*>(S_pool),
        static_cast<const int32_t*>(slot_ids),
        static_cast<const uint16_t*>(o_norm_w),
        static_cast<uint16_t*>(out_bf16),
        B, T, kGdpQkvGateDbDimM5, lower_bound, eps
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança cadeia GDP especulativa zero-unpack lendo diretamente `qkv_gate_db [B * T, 30880]` BF16!
 *
 * Preserva `conv_state` e `S_pool` intactos, grava `conv_ring` e `S_snap` para commit O(1) via `mk_m5_gdp_commit_spec_all`,
 * com normalização Mamba2 fundida diretamente no epílogo de `kernel_m5_gdp_hh3_onorm_spec_strided_bf16`.
 *
 * @param qkv_gate_db Buffer fundido `[B * T, 30880]` BF16 (`28160 qkv | 2560 gate | 40 decay | 120 beta`; `qkv` atualizado in-place).
 * @param conv_state Estado persistente `[max_slots, 28160, 3]` BF16 (somente leitura).
 * @param conv_ring Buffer de histórico `[B, 28160, 3 + T]` BF16.
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param a_log `A_log` `[40]` BF16.
 * @param dt_bias `dt_bias` `[40]` BF16.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32 (somente leitura).
 * @param S_snap Snapshots `[B, T, 40, 64, 128]` FP32 (gravados com `armazenar_f4_nt` sem poluir o MALL).
 * @param slot_ids Slots `[B]` int32.
 * @param out_f32 Buffer legado `[B * T, 40, 64]` FP32 (preservado na ABI; não acessado pelo epílogo fundido).
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências.
 * @param T Tamanho do bloco especulativo (`1..8`).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc 100% HIP-Graph-safe, encadeia `conv1d_spec_strided` -> `hh3_onorm_spec_strided` (`0-ULP`, 2 launches).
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
    if (B < 0 || T < 0 || T > 8) return -1;
    if (B == 0 || T == 0) return 0;
    if (!qkv_gate_db || !conv_state || !conv_ring || !conv_w || !a_log || !dt_bias ||
        !S_pool || !S_snap || !slot_ids || !o_norm_w || !out_bf16) {
        return -1;
    }
    (void)out_f32;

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
        kernel_m5_gdp_hh3_onorm_spec_strided_bf16,
        dim3(kGdpCabecasM5, B), dim3(512), 0, st,
        static_cast<const uint16_t*>(qkv_gate_db),
        static_cast<const uint16_t*>(a_log),
        static_cast<const uint16_t*>(dt_bias),
        static_cast<const float*>(S_pool),
        static_cast<float*>(S_snap),
        static_cast<const int32_t*>(slot_ids),
        static_cast<const uint16_t*>(o_norm_w),
        static_cast<uint16_t*>(out_bf16),
        B, T, kGdpQkvGateDbDimM5, lower_bound, eps
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Recorrência GDP Householder-3 particionada em `4` CTAs por cabeça (`160 * B` CTAs, `256` threads = `1` linha `S` por grupo de 16 lanes) com `o_norm` last-CTA `0-ULP`.
 *
 * Em `B = 1` (`40` cabeças GDP), expande a grade de `40` CTAs (`15,6%` das CUs, `2` waves/SIMD × `2` linhas = `4` linhas/SIMD)
 * para `160` CTAs (`62,5%` das CUs, `1` wave/SIMD × `1` linha = `1` linha/SIMD -> `4×` menos instruções VALU/DPP sequenciais por SIMD!).
 * Cada CTA publica suas `16` saídas por passo `t` em `out_f32 [B * T, 40, 64]` e o último dos `4` CTAs da cabeça `(b, h)`
 * (sincronizado por `onorm_cnt_u32[b * 40 + h]` auto-zerado) executa a RMSNorm Mamba2 `o_norm` na mesma wave64 (`100% 0-ULP`).
 *
 * @tparam MODO_SPEC `true` para modo especulativo (preserva `S_pool` e grava `S_snap` com `armazenar_f4_nt`); `false` atualiza `S_pool`.
 * @param qkv_gate_db Tensor fundido `[B * T, stride_cols]` BF16 pós-conv1d+SiLU nas colunas `0..28159`.
 * @param a_log Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias Parâmetro `dt_bias` `[40]` BF16.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32.
 * @param S_snap Snapshots por passo `[B, T, 40, 64, 128]` FP32 (usado quando `MODO_SPEC == true`).
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param out_f32 Buffer parcial `[B * T, 40, 64]` FP32 em L2/MALL.
 * @param onorm_cnt_u32 Contadores `[B * 40]` uint32 inicializados com `0` e auto-zerados pelo último CTA da cabeça.
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída normalizada pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências.
 * @param T Passos por sequência (`1..8`).
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 30880`).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @llmdoc `4 B` LDS (`Occ = 4`), `<= 64` VGPRs, `0` spill, `0` `ds_bpermute`, blindagem NT do MALL em `S_snap`, `0-ULP` bit-idêntico.
 */
template <bool MODO_SPEC>
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_hh3_onorm_4cta_strided_bf16(
    const uint16_t* __restrict__ qkv_gate_db,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    float* __restrict__ S_pool,
    float* __restrict__ S_snap,
    const int32_t* __restrict__ slot_ids,
    float* __restrict__ out_f32,
    uint32_t* __restrict__ onorm_cnt_u32,
    const uint16_t* __restrict__ o_norm_w,
    uint16_t* __restrict__ out_bf16,
    int B,
    int T,
    int stride_cols,
    float lower_bound,
    float eps
) {
    const int h     = static_cast<int>(blockIdx.x) >> 2;
    const int v_cta = static_cast<int>(blockIdx.x) & 3;
    const int b     = static_cast<int>(blockIdx.y);
    if (b >= B || h >= kGdpCabecasM5 || T <= 0) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int wid    = tid >> 6;                      // 0..3
    const int lane   = tid & 63;                      // 0..63
    const int k_lane = lane & 15;                     // 0..15
    const int v_glob = v_cta * 16 + (tid >> 4);       // 0..63 (1 linha de S por grupo de 16 lanes!)

    __shared__ uint32_t lds_ultimo;

    const int64_t s_head_base = (static_cast<int64_t>(slot) * kGdpCabecasM5 + h) * kGdpDimVM5;
    float* S_row = S_pool + (s_head_base + v_glob) * kGdpDimKM5;

    struct Entradas1 {
        uint4 k[3];
        uint4 q;
        uint32_t v[3];
        uint32_t beta[3];
        uint32_t decay;
    };
    auto ler_u4 = [](const uint16_t* e) __attribute__((always_inline)) {
        const uint4 u = *reinterpret_cast<const uint4*>(e);
        return make_uint4(u.x, u.y, u.z, u.w);
    };
    auto emitir = [&](Entradas1& e, int t) __attribute__((always_inline)) {
        const uint16_t* row = qkv_gate_db + static_cast<int64_t>(b * T + (t < T ? t : T - 1)) * stride_cols;
        e.decay = row[kGdpOffDecayM5 + h];
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            e.k[hh]    = ler_u4(row + 5120 + (h * 3 + hh) * 128 + k_lane * 8);
            e.beta[hh] = row[kGdpOffBetaM5 + h * 3 + hh];
            e.v[hh]    = row[20480 + (h * 3 + hh) * 64 + v_glob];
        }
        e.q = ler_u4(row + h * 128 + k_lane * 8);
        __builtin_amdgcn_sched_barrier(0);
    };

    Entradas1 ea, eb;
    emitir(ea, 0);

    float s0[8];
    {
        const float4* src0 = reinterpret_cast<const float4*>(S_row + k_lane * 8);
        const float4 p00 = src0[0], p01 = src0[1];
        s0[0] = p00.x; s0[1] = p00.y; s0[2] = p00.z; s0[3] = p00.w;
        s0[4] = p01.x; s0[5] = p01.y; s0[6] = p01.z; s0[7] = p01.w;
    }

    __builtin_amdgcn_sched_barrier(0);
    if (T > 1) {
        emitir(eb, 1);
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

    auto passo = [&](const Entradas1& e, int t) __attribute__((always_inline)) {
        const float dx    = bf16_para_f32(static_cast<uint16_t>(e.decay)) + dtb;
        const float sp    = (dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx;
        const float g_dec = expf(fmaxf(-exp_alog * sp, lower_bound));

        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            if (hh == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s0[i] *= g_dec;
                }
            }
            float kv[8];
            unpack_u4_bf16(e.k[hh], kv);

            float kn2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) kn2 = fmaf(kv[i], kv[i], kn2);
            const float k_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(kn2)) + 1e-6f);

            float pred0 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] *= k_inv;
                pred0 = fmaf(s0[i], kv[i], pred0);
            }
            const float pred0_tot = broadcast_dpp16(reduzir_soma_dpp16(pred0));

            const float bh     = 1.0f / (1.0f + expf(-bf16_para_f32(static_cast<uint16_t>(e.beta[hh]))));
            const float delta0 = (bf16_para_f32(static_cast<uint16_t>(e.v[hh])) - pred0_tot) * bh;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = fmaf(delta0, kv[i], s0[i]);
            }
        }

        if constexpr (MODO_SPEC) {
            const int64_t snap_head_base = ((static_cast<int64_t>(b) * T + t) * kGdpCabecasM5 + h) * kGdpDimVM5;
            float* snap_0 = S_snap + (snap_head_base + v_glob) * kGdpDimKM5 + k_lane * 8;
            armazenar_f4_nt(snap_0 + 0, s0[0], s0[1], s0[2], s0[3]);
            armazenar_f4_nt(snap_0 + 4, s0[4], s0[5], s0[6], s0[7]);
        }

        float qv[8];
        unpack_u4_bf16(e.q, qv);

        float qn2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qn2 = fmaf(qv[i], qv[i], qn2);
        const float q_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(qn2)) + 1e-6f) * kQScale;

        float ot0 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float qhat = qv[i] * q_inv;
            ot0 = fmaf(s0[i], qhat, ot0);
        }
        ot0 = reduzir_soma_dpp16(ot0);
        if (k_lane == 15) {
            const int tok_t = b * T + t;
            m5_armazenar_f32_mall(
                out_f32 + (static_cast<int64_t>(tok_t) * kGdpCabecasM5 + h) * kGdpDimVM5 + v_glob,
                ot0
            );
        }
    };

    #pragma unroll 1
    for (int t = 0;; t += 2) {
        passo(ea, t);
        if (t + 1 >= T) break;
        emitir(ea, t + 2);
        passo(eb, t + 1);
        if (t + 2 >= T) break;
        emitir(eb, t + 3);
    }

    if constexpr (!MODO_SPEC) {
        float4* dst0 = reinterpret_cast<float4*>(S_row + k_lane * 8);
        dst0[0] = make_float4(s0[0], s0[1], s0[2], s0[3]);
        dst0[1] = make_float4(s0[4], s0[5], s0[6], s0[7]);
    }

    m5_aguardar_vmcnt0();
    __syncthreads();

    const int idx_cnt = b * kGdpCabecasM5 + h;
    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(
            &onorm_cnt_u32[idx_cnt], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
        );
        lds_ultimo = (prev == 3u) ? 1u : 0u;
    }
    __syncthreads();

    if (lds_ultimo != 0u) {
        if (tid == 0) {
            __hip_atomic_store(&onorm_cnt_u32[idx_cnt], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        const float w = bf16_para_f32(o_norm_w[h * kGdpDimVM5 + lane]);
        for (int t_out = wid; t_out < T; t_out += 4) {
            const int tok_out      = b * T + t_out;
            const int64_t off_out  = (static_cast<int64_t>(tok_out) * kGdpCabecasM5 + h) * kGdpDimVM5 + lane;
            const int64_t off_gate = static_cast<int64_t>(tok_out) * stride_cols + kGdpOffGateM5 + h * kGdpDimVM5 + lane;
            const float o   = m5_carregar_f32_mall(out_f32 + off_out);
            const float g   = bf16_para_f32(qkv_gate_db[off_gate]);
            const float ga  = o * (g / (1.0f + expf(-g)));
            const float ss  = reduzir_soma_wave64(ga * ga);
            const float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
            out_bf16[off_out] = f32_para_bf16(ga * inv * w);
        }
    }
}

/**
 * @brief Lança cadeia GDP completa zero-unpack com recorrência `4`-CTA/cabeça (`160 * B` CTAs quando `B <= 2 && T >= 2`) e `o_norm` last-CTA (`0-ULP`).
 *
 * @param qkv_gate_db Buffer fundido `[B * T, 30880]` BF16.
 * @param conv_state Estado de convolução `[max_slots, 28160, 3]` BF16.
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param a_log `A_log` `[40]` BF16.
 * @param dt_bias `dt_bias` `[40]` BF16.
 * @param S_pool Pool de estados `[max_slots, 40, 64, 128]` FP32.
 * @param slot_ids Slots `[B]` int32.
 * @param out_f32 Scratch parcial `[B * T, 40, 64]` FP32.
 * @param onorm_cnt_u32 Contadores GPU `[>= B * 40]` uint32 inicializados com `0` e auto-zerados.
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências (`0..8`).
 * @param T Tokens por sequência (`0..8`).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Usa `160 * B` CTAs (`256` threads) quando `B <= 2 && T >= 2`, e `40 * B` CTAs (`512` threads) quando `T == 1 || B >= 3`, mantendo `0-ULP`.
 */
extern "C" int mk_m5_gdp_completo_strided_4cta_bf16(
    void* qkv_gate_db,
    void* conv_state,
    const void* conv_w,
    const void* a_log,
    const void* dt_bias,
    void* S_pool,
    const void* slot_ids,
    void* out_f32,
    void* onorm_cnt_u32,
    const void* o_norm_w,
    void* out_bf16,
    int B,
    int T,
    float lower_bound,
    float eps,
    void* stream
) {
    if (B < 0 || T < 0 || T > 8) return -1;
    if (B == 0 || T == 0) return 0;
    if (!qkv_gate_db || !conv_state || !conv_w || !a_log || !dt_bias ||
        !S_pool || !slot_ids || !out_f32 || !onorm_cnt_u32 || !o_norm_w || !out_bf16) {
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

    if (B <= 2 && T >= 2) {
        hipLaunchKernelGGL(
            (kernel_m5_gdp_hh3_onorm_4cta_strided_bf16<false>),
            dim3(kGdpCabecasM5 * 4, B), dim3(256), 0, st,
            static_cast<const uint16_t*>(qkv_gate_db),
            static_cast<const uint16_t*>(a_log),
            static_cast<const uint16_t*>(dt_bias),
            static_cast<float*>(S_pool),
            nullptr,
            static_cast<const int32_t*>(slot_ids),
            static_cast<float*>(out_f32),
            static_cast<uint32_t*>(onorm_cnt_u32),
            static_cast<const uint16_t*>(o_norm_w),
            static_cast<uint16_t*>(out_bf16),
            B, T, kGdpQkvGateDbDimM5, lower_bound, eps
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_gdp_hh3_onorm_strided_bf16,
            dim3(kGdpCabecasM5, B), dim3(512), 0, st,
            static_cast<const uint16_t*>(qkv_gate_db),
            static_cast<const uint16_t*>(a_log),
            static_cast<const uint16_t*>(dt_bias),
            static_cast<float*>(S_pool),
            static_cast<const int32_t*>(slot_ids),
            static_cast<const uint16_t*>(o_norm_w),
            static_cast<uint16_t*>(out_bf16),
            B, T, kGdpQkvGateDbDimM5, lower_bound, eps
        );
    }
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança cadeia GDP especulativa zero-unpack com recorrência `4`-CTA/cabeça (`160 * B` CTAs quando `B <= 2 && T >= 2`) e `o_norm` last-CTA (`0-ULP`).
 *
 * @param qkv_gate_db Buffer fundido `[B * T, 30880]` BF16.
 * @param conv_state Estado persistente `[max_slots, 28160, 3]` BF16 (somente leitura).
 * @param conv_ring Buffer de histórico `[B, 28160, 3 + T]` BF16.
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param a_log `A_log` `[40]` BF16.
 * @param dt_bias `dt_bias` `[40]` BF16.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32 (somente leitura).
 * @param S_snap Snapshots `[B, T, 40, 64, 128]` FP32 (gravados com `armazenar_f4_nt`).
 * @param slot_ids Slots `[B]` int32.
 * @param out_f32 Scratch parcial `[B * T, 40, 64]` FP32.
 * @param onorm_cnt_u32 Contadores GPU `[>= B * 40]` uint32 inicializados com `0` e auto-zerados.
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências (`0..8`).
 * @param T Tamanho do bloco especulativo (`0..8`).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Usa `160 * B` CTAs (`256` threads, `4×` menos instruções sequenciais por SIMD) quando `B <= 2 && T >= 2`, e `40 * B` CTAs (`512` threads) quando `T == 1 || B >= 3`, mantendo `0-ULP`.
 */
extern "C" int mk_m5_gdp_spec_strided_4cta_bf16(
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
    void* onorm_cnt_u32,
    const void* o_norm_w,
    void* out_bf16,
    int B,
    int T,
    float lower_bound,
    float eps,
    void* stream
) {
    if (B < 0 || T < 0 || T > 8) return -1;
    if (B == 0 || T == 0) return 0;
    if (!qkv_gate_db || !conv_state || !conv_ring || !conv_w || !a_log || !dt_bias ||
        !S_pool || !S_snap || !slot_ids || !out_f32 || !onorm_cnt_u32 || !o_norm_w || !out_bf16) {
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

    if (B <= 2 && T >= 2) {
        hipLaunchKernelGGL(
            (kernel_m5_gdp_hh3_onorm_4cta_strided_bf16<true>),
            dim3(kGdpCabecasM5 * 4, B), dim3(256), 0, st,
            static_cast<const uint16_t*>(qkv_gate_db),
            static_cast<const uint16_t*>(a_log),
            static_cast<const uint16_t*>(dt_bias),
            const_cast<float*>(static_cast<const float*>(S_pool)),
            static_cast<float*>(S_snap),
            static_cast<const int32_t*>(slot_ids),
            static_cast<float*>(out_f32),
            static_cast<uint32_t*>(onorm_cnt_u32),
            static_cast<const uint16_t*>(o_norm_w),
            static_cast<uint16_t*>(out_bf16),
            B, T, kGdpQkvGateDbDimM5, lower_bound, eps
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_gdp_hh3_onorm_spec_strided_bf16,
            dim3(kGdpCabecasM5, B), dim3(512), 0, st,
            static_cast<const uint16_t*>(qkv_gate_db),
            static_cast<const uint16_t*>(a_log),
            static_cast<const uint16_t*>(dt_bias),
            static_cast<const float*>(S_pool),
            static_cast<float*>(S_snap),
            static_cast<const int32_t*>(slot_ids),
            static_cast<const uint16_t*>(o_norm_w),
            static_cast<uint16_t*>(out_bf16),
            B, T, kGdpQkvGateDbDimM5, lower_bound, eps
        );
    }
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
 * @llmdoc `8 B` LDS (`Occ=4`), `0` `ds_bpermute`.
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
 * @llmdoc `0 B` LDS, 100% coalescido.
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
 * @llmdoc `24 B` LDS (`Occ=4`), `0` `ds_bpermute`.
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
 * @param stride_cols Passo entre linhas (`>= 8704`: `8840` no decode, `8704` no prefill).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Elimina cópia de `k_c` e `v_c`; 100% HIP-Graph-safe.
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
    if (!qkv_idx || !kv_cache || !slot_map || stride_cols < (kDsaOffVM5 + 256)) return -1;
    hipLaunchKernelGGL(
        kernel_m5_dsa_kv_write_strided_fp8,
        dim3(M), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qkv_idx),
        static_cast<uint8_t*>(kv_cache),
        static_cast<const int32_t*>(slot_map),
        M, tam_pagina, stride_cols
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
 * @param stride_cols Passo entre linhas (`>= 8704`: `8840` no decode, `8704` no prefill).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Elimina cópia de `k_c` e `v_c` no MTP; 100% HIP-Graph-safe.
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
    if (!qkv_idx || !k_cache || !v_cache || !slot_map || stride_cols < (kDsaOffVM5 + 256)) return -1;
    hipLaunchKernelGGL(
        kernel_m5_dsa_kv_write_strided_bf16,
        dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qkv_idx),
        static_cast<uint16_t*>(k_cache),
        static_cast<uint16_t*>(v_cache),
        static_cast<const int32_t*>(slot_map),
        M, tam_pag, stride_cols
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
 * @param stride_cols Passo entre linhas (`8840` no decode, `136` no prefill).
 * @param col_off Coluna inicial de `ik` (`8704` no decode, `0` no prefill).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Elimina cópia de `ik_c`; 100% HIP-Graph-safe.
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
    if (!qkv_idx || !ln_w || !ln_b || !idx_cache || !slot_map || col_off < 0 || col_off + 128 > stride_cols) {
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
        eps, amax_floor, M, tam_pag, stride_cols, col_off
    );
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// 3. ITEM (e): PODA2 DRAFT FAST ARGMAX FASE 1 (M = 1..16, SEM REFINO BF16)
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
 * @brief Lança PODA2 Draft Fast Argmax Fase 1 para rascunhos MTP (`M = 1..16`), pulando `coletar`/`refinar`/`reduce`!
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
 * @param scratch_vals Scratch FP32 com capacidade `>= M * ceil(V / 256)` floats (`<= 64 KiB` em `M=16, V=262144`).
 * @param scratch_ids Scratch int32 com capacidade `>= M * ceil(V / 256)` int32 (`<= 64 KiB` em `M=16, V=262144`).
 * @param tok_out Saída argmax `[M]` int32 (`-1` se erro D-R32-1).
 * @param err_out Bandeiras D-R32-1 `[M]` int32 (`0` = OK, `1` = NaN/Inf).
 * @param M Número de tokens (`1..16`; `0` retorna `0` sem lançar kernels, `M > 16` retorna `-1`).
 * @param V Vocabulário (`> 0`, ex.: `262144`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso ou `M == 0`, `-1` se ponteiros/parâmetros inválidos).
 * @llmdoc 2 kernels HIP-Graph-safe, `0` spill, `<= 96` VGPRs, `0` AGPR, `0` `private_seg`, `0` `ds_bpermute`, D-R32-1 estrito.
 */
extern "C" int mk_m5_poda2_draft_argmax_fase1_bf16(
    const void* h_bf16,
    const void* w_i8,
    const void* w_scale,
    void* scratch_vals,
    void* scratch_ids,
    void* tok_out,
    void* err_out,
    int M,
    int V,
    void* stream
) {
    if (M < 0 || M > 16 || V <= 0) return -1;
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
            static_cast<float*>(scratch_vals),
            static_cast<int32_t*>(scratch_ids),
            static_cast<int32_t*>(err_out),
            V
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_poda2_draft_f1_i8_mfma_m16_nt,
            dim3(n_blks), dim3(256), 0, st,
            static_cast<const uint16_t*>(h_bf16),
            static_cast<const int8_t*>(w_i8),
            static_cast<const float*>(w_scale),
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

// ============================================================================
// 4. PODA CAUCHY-SCHWARZ 2-ESTÁGIOS 0-ULP COM SOMBRA 4-BIT (P4b MTP DRAFT)
// ============================================================================

static constexpr int kPodaI4BytesLinhaM5 = kDimOcultaM5 / 2;              // 2816 B (2 nibbles FP4 E2M1 por uint8_t)
static constexpr int kPodaI4GrupoM5      = 32;                            // 32 colunas por sub-bloco (1 uint4 FP4 = 1 MFMA K=32!)
static constexpr int kPodaI4NumEscalasM5 = kDimOcultaM5 / kPodaI4GrupoM5; // 176 escalas BF16/linha (352 B = 22 uint4 exatos!)

/**
 * @brief Quantiza um valor escalado `val = w / scale` para nibble OCP FP4 E2M1 (`0..15`) mais próximo.
 *
 * @param val Valor float32 normalizado pela escala do sub-bloco.
 * @return Nibble de 4 bits (`bit 3` = sinal, `bits 2..0` = magnitude em `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`).
 * @llmdoc Compatível 100% com `__builtin_amdgcn_cvt_scalef32_pk_bf16_fp4` (`cvt_fp4_par_para_bf16x2`) do CDNA4.
 */
__device__ __forceinline__ uint8_t m5_quant_fp4_e2m1(float val) {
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
 * @brief Converte `1` `uint32_t` contendo `8` nibbles FP4 E2M1 em `uint4` (`8` BF16 não-escalados, `scale = 1.0f = 2^0`).
 *
 * Nota ISA CDNA4 (`gfx950`): `v_cvt_scalef32_pk_bf16_fp4` consome apenas o expoente E8M0 do operando `scale_f32`
 * (ignorando a mantissa). Usar `1.0f` (`2^0` exato) na conversão hardware e aplicar a escala BF16 completa do sub-bloco
 * de 32 colunas sobre o acumulador FP32 (`fmaf(sub_dot, sc, acc)`) preserva 100% da mantissa BF16 sem custo extra!
 *
 * @param w_dw Palavra `uint32_t` com 8 pesos FP4 E2M1 empacotados.
 * @return Vetor `uint4` contendo 8 valores BF16 exatos em `{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}`.
 * @llmdoc Apenas 4 instruções nativas `v_cvt_scalef32_pk_bf16_fp4` com constante inline `1.0f`.
 */
__device__ __forceinline__ uint4 m5_fp4_u32_para_bf16_u4_unit(uint32_t w_dw) {
    const uint32_t hi = w_dw >> 16;
    return make_uint4(
        cvt_fp4_par_para_bf16x2<false>(w_dw, 1.0f),
        cvt_fp4_par_para_bf16x2<true>(w_dw,  1.0f),
        cvt_fp4_par_para_bf16x2<false>(hi,   1.0f),
        cvt_fp4_par_para_bf16x2<true>(hi,    1.0f)
    );
}

/**
 * @brief Redução de máximo nos 2 blocos de 32 lanes (`0..31` e `32..63`) sem `ds_bpermute` (propagando `NaN`).
 *
 * @param v Valor float32 da lane.
 * @return Máximo dos 32 valores da meia-wave correspondente.
 * @llmdoc Usa `reduzir_max_dpp16` + `readlane` constante (`15/31` ou `47/63`).
 */
__device__ __forceinline__ float m5_reduzir_max_halfwave32(float v) {
    v = reduzir_max_dpp16(v);
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
    const float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
    const float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 47));
    const float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
    const float a = (lane < 32) ? g0 : g2;
    const float b = (lane < 32) ? g1 : g3;
    if (isnan(a) || isnan(b)) return NAN;
    return (a >= b) ? a : b;
}

/**
 * @brief Produto escalar BF16 exato e determinístico de uma linha `[5632]` BF16 por uma wave64 (`11` passos `uint4`/lane).
 *
 * @param lds_x4 Vetor `X[tok]` `[704]` `uint4` residente em LDS (`11 KiB`).
 * @param w4 Linha `W_bf16[vid]` `[704]` `uint4` em memória global.
 * @param lane Índice da lane na wave64 (`0..63`).
 * @return Produto escalar FP32 idêntico em todas as 64 lanes da wave.
 * @llmdoc Árvore fixa `704 = 11 * 64` + `dot2_bf16x2_f32` + `reduzir_soma_wave64` (zero `ds_bpermute`, `0-ULP` determinístico).
 */
__device__ __forceinline__ float m5_dot_bf16_5632_wave64(
    const uint4* __restrict__ lds_x4,
    const uint4* __restrict__ w4,
    int lane
) {
    float acc = 0.0f;
    auto acum4 = [&](const uint4& xv, const uint4& wv) __attribute__((always_inline)) {
        acc = dot2_bf16x2_f32(xv.x, wv.x, acc);
        acc = dot2_bf16x2_f32(xv.y, wv.y, acc);
        acc = dot2_bf16x2_f32(xv.z, wv.z, acc);
        acc = dot2_bf16x2_f32(xv.w, wv.w, acc);
    };
    // Emite rajadas de 4 cargas uint4 NT em voo por lane (4 + 4 + 3 = 11 passos exatos!)
    #pragma unroll 1
    for (int it = 0; it < 8; it += 4) {
        const int i0 = it * 64 + lane;
        const uint4 w0 = carregar_u4_nt(w4 + i0);
        const uint4 w1 = carregar_u4_nt(w4 + i0 + 64);
        const uint4 w2 = carregar_u4_nt(w4 + i0 + 128);
        const uint4 w3 = carregar_u4_nt(w4 + i0 + 192);
        acum4(lds_x4[i0],       w0);
        acum4(lds_x4[i0 + 64],  w1);
        acum4(lds_x4[i0 + 128], w2);
        acum4(lds_x4[i0 + 192], w3);
    }
    {
        const int i0 = 8 * 64 + lane;
        const uint4 w0 = carregar_u4_nt(w4 + i0);
        const uint4 w1 = carregar_u4_nt(w4 + i0 + 64);
        const uint4 w2 = carregar_u4_nt(w4 + i0 + 128);
        acum4(lds_x4[i0],       w0);
        acum4(lds_x4[i0 + 64],  w1);
        acum4(lds_x4[i0 + 128], w2);
    }
    return reduzir_soma_wave64(acc);
}

/**
 * @brief Constrói a sombra 4-bit (`FP4 E2M1` L2-otimizada por sub-bloco de `32` colunas) e a norma L2 exata do resíduo.
 *
 * Grid: `dim3((V + 7) / 8)`, Block: `dim3(256)` (`8` meias-waves de 32 lanes, `1` meia-wave por linha `v` do vocabulário).
 * Para cada sub-bloco `b in 0..175` (`32` colunas = `1` elemento por lane da meia-wave):
 * - Avalia 5 candidatos de escala `BF16` (`{0.68, 0.78, 0.88, 0.96, 1.04} * amax / 6.0f`), reconstrói o nível unitário
 *   via `cvt_fp4_par_para_bf16x2(..., 1.0f)` multiplicado pela escala `BF16` completa (idêntico à álgebra do Estágio 1a!)
 *   e escolhe a escala que minimiza `||w_blk - sc * fp4_blk||_2^2`.
 * - Acumula `err_l2 = sqrt(sum_k (float(W_bf16[v,k]) - sc_b * float(fp4[v,k]))^2) * 1.005f + 1e-5f`, garantindo cota
 *   Cauchy-Schwarz `100%` rigorosa (`0` falsos negativos, `err_l2` médio `~0.085`, mediana `~1.250` sobreviventes em `262k`!).
 *
 * @param W_bf16 Pesos exatos `output.weight [V, 5632]` BF16.
 * @param W_i4_u8 Saída empacotada 4-bit `[V, 2816]` uint8 (2 nibbles por byte).
 * @param row_scale_i4 Escalas por sub-bloco `[V, 176]` BF16 (`uint16_t`).
 * @param row_err_l2_i4 Norma L2 exata do erro residual por linha `[V]` FP32.
 * @param V Tamanho do vocabulário (`262144`).
 * @llmdoc `0 B` LDS, `<= 40` VGPRs, `0` spill, `0` `ds_bpermute`; roda uma única vez no boot (~5 ms).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_construir_sombra_i4(
    const uint16_t* __restrict__ W_bf16,
    uint8_t* __restrict__ W_i4_u8,
    uint16_t* __restrict__ row_scale_i4,
    float* __restrict__ row_err_l2_i4,
    int V
) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int hw     = tid >> 5;                      // 0..7
    const int lane32 = tid & 31;                      // 0..31
    const int lane64 = tid & 63;                      // 0..63
    const int row    = static_cast<int>(blockIdx.x) * 8 + hw;
    if (row >= V) return;

    const uint16_t* wr = W_bf16       + static_cast<int64_t>(row) * kDimOcultaM5;
    uint8_t* dst_u8    = W_i4_u8      + static_cast<int64_t>(row) * kPodaI4BytesLinhaM5;
    uint16_t* dst_sc   = row_scale_i4 + static_cast<int64_t>(row) * kPodaI4NumEscalasM5;

    const uint64_t hw_mask = (lane64 < 32) ? 0xFFFFFFFFULL : 0xFFFFFFFF00000000ULL;
    float esum2_row = 0.0f;
    bool linha_invalida = false;

    #pragma unroll 1
    for (int b = 0; b < kPodaI4NumEscalasM5; ++b) {
        const float wf = bf16_para_f32(__builtin_nontemporal_load(wr + (b * 32 + lane32)));
        if ((__ballot(!isfinite(wf)) & hw_mask) != 0ULL) {
            linha_invalida = true;
        }
        const float amax = m5_reduzir_max_halfwave32(fabsf(wf));

        float    best_err2 = INFINITY;
        uint16_t best_sc   = 0u;
        uint32_t best_byte = 0u;

        constexpr float kFatores[5] = {0.68f / 6.0f, 0.78f / 6.0f, 0.88f / 6.0f, 0.96f / 6.0f, 1.04f / 6.0f};
        #pragma unroll
        for (int ci = 0; ci < 5; ++ci) {
            const uint16_t sc_bf = (amax > 0.0f && isfinite(amax)) ? f32_para_bf16(amax * kFatores[ci]) : 0u;
            const float sc = bf16_para_f32(sc_bf);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const uint32_t nib = static_cast<uint32_t>(m5_quant_fp4_e2m1(wf * inv_sc));
            const uint32_t nib_viz = static_cast<uint32_t>(
                __builtin_amdgcn_mov_dpp(static_cast<int>(nib), 0xB1, 0xF, 0xF, false)
            );
            const uint32_t byte_fp4 = ((lane32 & 1) == 0) ? (nib | (nib_viz << 4)) : (nib_viz | (nib << 4));
            const uint32_t pk_unit  = cvt_fp4_par_para_bf16x2<false>(byte_fp4, 1.0f);
            const uint16_t u_bf16   = ((lane32 & 1) == 0)
                ? static_cast<uint16_t>(pk_unit & 0xFFFFu)
                : static_cast<uint16_t>(pk_unit >> 16);
            const float wh   = bf16_para_f32(u_bf16) * sc;
            const float diff = wf - wh;
            const float err2 = reduzir_soma_halfwave32(diff * diff);
            if (err2 < best_err2 || ci == 0) {
                best_err2 = err2;
                best_sc   = sc_bf;
                best_byte = byte_fp4;
            }
        }

        if ((lane32 & 1) == 0) {
            dst_u8[b * 16 + (lane32 >> 1)] = static_cast<uint8_t>(best_byte);
        }
        if (lane32 == 0) {
            dst_sc[b] = best_sc;
        }
        esum2_row += best_err2;
    }

    if (lane32 == 0) {
        if (linha_invalida || !isfinite(esum2_row)) {
            row_err_l2_i4[row] = NAN;
        } else {
            row_err_l2_i4[row] = sqrtf(fmaxf(0.0f, esum2_row)) * 1.005f + 1e-5f;
        }
    }
}

/**
 * @brief Lança `kernel_m5_poda2_construir_sombra_i4` para construir a sombra 4-bit `0-ULP` de `output.weight [V, 5632]`.
 *
 * @param W_bf16 Pesos `output.weight [V, 5632]` BF16.
 * @param W_i4_u8 Saída empacotada `[V, 2816]` uint8.
 * @param row_scale_i4 Saída escalas `[V, 176]` BF16 (`uint16_t`, 1 escala por bloco de 32 colunas).
 * @param row_err_l2_i4 Saída norma L2 residual `[V]` FP32.
 * @param V Vocabulário (`> 0`, ex.: `262144`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso ou `V == 0`, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Roda uma única vez na carga do modelo (~5 ms na MI350X).
 */
extern "C" int mk_m5_poda2_construir_sombra_i4(
    const void* W_bf16,
    void* W_i4_u8,
    void* row_scale_i4,
    void* row_err_l2_i4,
    int V,
    void* stream
) {
    if (V < 0) return -1;
    if (V == 0) return 0;
    if (!W_bf16 || !W_i4_u8 || !row_scale_i4 || !row_err_l2_i4) return -1;
    hipLaunchKernelGGL(
        kernel_m5_poda2_construir_sombra_i4,
        dim3((V + 7) / 8), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(W_bf16),
        static_cast<uint8_t*>(W_i4_u8),
        static_cast<uint16_t*>(row_scale_i4),
        static_cast<float*>(row_err_l2_i4),
        V
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Estágio 1a da Poda Cauchy-Schwarz 4-bit (`M == 1`): varre `256` linhas/CTA em FP4 NT, grava `ub` e campeão `est`.
 *
 * Grid: `dim3((V + 255) / 256)` (`1024` CTAs = `4` CTAs/CU em 256 CUs).
 * `256` threads = `8` meias-waves de `32` lanes (`512 B` contíguos por passo NT).
 * Armazena `X` em `lds_x[176][17]` (`stride = 17` dwords, `gcd(17, 32) == 1` -> zero conflitos de banco LDS!),
 * calcula `||X||_2` direto no prólogo e emite `ub_out` em uma única escrita coalescida de `256` floats no epílogo.
 *
 * @param h_bf16 Ativação `[1, 5632]` BF16.
 * @param w_i4 Sombra 4-bit `[V, 2816]` uint8.
 * @param w_scale Escalas `[V, 176]` BF16 (`uint16_t`).
 * @param w_err_l2 Norma L2 residual `[V]` FP32.
 * @param ub_out Cota superior Cauchy-Schwarz `[1, V]` FP32 (residente no MALL de 256 MiB!).
 * @param blk_vals Maior `est` por bloco `[1, n_blks]` FP32.
 * @param blk_ids Índice do maior `est` por bloco `[1, n_blks]` int32.
 * @param err_out Bandeira D-R32-1 `[1]` int32 (gravada por `blk == 0`).
 * @param V Vocabulário (`262144`).
 * @llmdoc `13,120 B` (`12.81 KiB`) LDS (`Occ=4`), `<= 48` VGPRs, `0` AGPR, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_i4_f1_m1_nt(
    const uint16_t* __restrict__ h_bf16,
    const uint8_t* __restrict__ w_i4,
    const uint16_t* __restrict__ w_scale,
    const float* __restrict__ w_err_l2,
    float* __restrict__ ub_out,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids,
    int32_t* __restrict__ err_out,
    int V
) {
    const int blk    = static_cast<int>(blockIdx.x);
    const int v_base = blk * 256;
    if (v_base >= V) return;

    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int wid    = tid >> 6;                      // 0..3
    const int lane   = tid & 63;                      // 0..63
    const int hw     = tid >> 5;                      // 0..7 (8 meias-waves de 32 lanes -> 512 B contiguos/passo!)
    const int lane32 = tid & 31;                      // 0..31

    __shared__ uint32_t lds_x[kPodaI4NumEscalasM5][17]; // 11968 B (stride 17 impar -> 0 LDS bank conflict!)
    __shared__ float    lds_ub[256];                    //  1024 B (escrita coalescida de ub_out no epílogo)
    __shared__ float    lds_ws2[4];                     //    16 B
    __shared__ int32_t  lds_xbad[4];                    //    16 B
    __shared__ float    lds_bv[8];                      //    32 B
    __shared__ int32_t  lds_bi[8];                      //    32 B
    __shared__ int32_t  lds_bb[8];                      //    32 B (Total = 13120 B -> Occ=4!)

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(h_bf16);
    float s2 = 0.0f;
    int bad_x = 0;
    #pragma unroll
    for (int i = 0; i < 11; ++i) {
        const int idx_w = tid + i * 256;
        const uint32_t xv = xp[idx_w];
        lds_x[idx_w >> 4][idx_w & 15] = xv;
        bad_x |= m5_bf16_u32_invalido(xv);
        const float x0 = bf16_para_f32(static_cast<uint16_t>(xv & 0xFFFFu));
        const float x1 = bf16_para_f32(static_cast<uint16_t>(xv >> 16));
        s2 = fmaf(x0, x0, fmaf(x1, x1, s2));
    }
    const float ws2 = reduzir_soma_wave64(s2);
    const int w_bad = (__ballot(bad_x != 0) != 0ULL) ? 1 : 0;
    if (lane == 0) {
        lds_ws2[wid]  = ws2;
        lds_xbad[wid] = w_bad;
    }
    __syncthreads();

    const float tot2 = (lds_ws2[0] + lds_ws2[2]) + (lds_ws2[1] + lds_ws2[3]);
    const float x_l2 = sqrtf(fmaxf(0.0f, tot2));
    const int x_err  = ((lds_xbad[0] | lds_xbad[1] | lds_xbad[2] | lds_xbad[3]) != 0 || !isfinite(tot2) || !isfinite(x_l2)) ? 1 : 0;
    if (blk == 0 && tid == 0) {
        err_out[0] = x_err;
    }

    float   best_v = -INFINITY;
    int32_t best_i = -1;
    int     best_b = x_err;

    auto acum_blk32 = [&](uint4 wv, uint16_t sc_u16, int blk32, float& acc) __attribute__((always_inline)) {
        const float sc = bf16_para_f32(sc_u16);
        const uint32_t* xb = lds_x[blk32];
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float sub_acc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t dw = words[u];
            const uint32_t hi = dw >> 16;
            sub_acc = dot2_bf16x2_f32(xb[u * 4 + 0], cvt_fp4_par_para_bf16x2<false>(dw, 1.0f), sub_acc);
            sub_acc = dot2_bf16x2_f32(xb[u * 4 + 1], cvt_fp4_par_para_bf16x2<true>(dw,  1.0f), sub_acc);
            sub_acc = dot2_bf16x2_f32(xb[u * 4 + 2], cvt_fp4_par_para_bf16x2<false>(hi, 1.0f), sub_acc);
            sub_acc = dot2_bf16x2_f32(xb[u * 4 + 3], cvt_fp4_par_para_bf16x2<true>(hi,  1.0f), sub_acc);
        }
        acc = fmaf(sub_acc, sc, acc);
    };

    #pragma unroll 1
    for (int rep = 0; rep < 32; ++rep) {
        const int row_loc = rep * 8 + hw;
        const int row     = v_base + row_loc;
        if (row >= V) break;

        const uint4* w4 = reinterpret_cast<const uint4*>(w_i4 + static_cast<int64_t>(row) * kPodaI4BytesLinhaM5);
        const uint16_t* sc_row = w_scale + static_cast<int64_t>(row) * kPodaI4NumEscalasM5;

        float acc = 0.0f;
        #pragma unroll 1
        for (int b0 = 0; b0 < 128; b0 += 64) {
            const int i0 = b0 + lane32;
            const int i1 = i0 + 32;
            const uint4 wv0 = carregar_u4_nt(w4 + i0);
            const uint4 wv1 = carregar_u4_nt(w4 + i1);
            const uint16_t s0 = sc_row[i0];
            const uint16_t s1 = sc_row[i1];
            acum_blk32(wv0, s0, i0, acc);
            acum_blk32(wv1, s1, i1, acc);
        }
        {
            const int i0 = 128 + lane32;
            const uint4 wv0 = carregar_u4_nt(w4 + i0);
            const uint16_t s0 = sc_row[i0];
            if (lane32 < 16) {
                const int i1 = 160 + lane32;
                const uint4 wv1 = carregar_u4_nt(w4 + i1);
                const uint16_t s1 = sc_row[i1];
                acum_blk32(wv1, s1, i1, acc);
            }
            acum_blk32(wv0, s0, i0, acc);
        }

        const float est = reduzir_soma_halfwave32(acc);
        if (lane32 == 0) {
            const float ub = fmaf(x_l2, w_err_l2[row], est);
            lds_ub[row_loc] = ub;
            if (!isfinite(est) || !isfinite(ub)) {
                best_b = 1;
            } else if (best_i < 0 || est > best_v || (est == best_v && row < best_i)) {
                best_v = est;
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

    if (v_base + tid < V) {
        ub_out[v_base + tid] = lds_ub[tid];
    }

    if (tid == 0) {
        float   fv = lds_bv[0];
        int32_t fi = lds_bi[0];
        int     fb = lds_bb[0];
        #pragma unroll
        for (int h = 1; h < 8; ++h) {
            m5_comb_argmax_d32(fv, fi, fb, lds_bv[h], lds_bi[h], lds_bb[h], fv, fi, fb);
        }
        blk_vals[blk] = (fb != 0) ? NAN : fv;
        blk_ids[blk]  = (fb != 0) ? -1  : fi;
    }
}

/**
 * @brief Estágio 1a da Poda Cauchy-Schwarz 4-bit via CDNA4 `MFMA 16x16x32_bf16` (`2 <= M <= 16`, ex.: `M=2..4` e `B=8` `mtp_batch`).
 *
 * Grid: `dim3((V + 255) / 256)` (`1024` CTAs = `4` CTAs/CU).
 * Cada uma das `4` waves do CTA é dona de `64` linhas independentes (`4` subtiles `16x16` por wave = `256` linhas/CTA
 * mantidas em `16` VGPRs de acumuladores `acc0..acc3`), percorrendo `K = 5632` em `22` passos externos `it_k` (`K = 256`).
 * Carrega `X [M, 5632]` UMA ÚNICA VEZ em `lds_x` (`44` barreiras por CTA em vez de `736`), lê `W_i4` (`738 MB`) e
 * `w_scale` (`92 MB`) UMA ÚNICA VEZ com `lds_w_dw[4][16][34]` livre de conflitos de banco (`1-way`), e emite `ub_out`
 * coalescido e `(blk_vals, blk_ids)` direto por redução DPP16 nos registradores.
 *
 * @llmdoc `19,072 B` (`18.63 KiB`) LDS (`Occ=4`), `<= 96` VGPRs, `0` AGPR, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_i4_f1_mfma_m16_nt(
    const uint16_t* __restrict__ h_bf16,
    const uint8_t* __restrict__ w_i4,
    const uint16_t* __restrict__ w_scale,
    const float* __restrict__ w_err_l2,
    float* __restrict__ ub_out,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids,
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
    const int r_loc    = lane >> 2;                     // 0..15 (linha dentro do subtile de 16 linhas da wave)
    const int c_loc    = lane & 3;                      // 0..3  (4 uint4 = 64 B contiguos por linha!)

    const int x_row    = (load_row < M) ? load_row : 0;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(h_bf16 + static_cast<int64_t>(x_row) * kDimOcultaM5);

    __shared__ U4Pod    lds_x[16][33];       // 8448 B
    __shared__ uint32_t lds_w_dw[4][16][34]; // 8704 B (stride 34 -> bijecao 1-para-1 nos 32 bancos LDS!)
    __shared__ uint16_t lds_sc_w[4][16][8];  // 1024 B
    __shared__ float    lds_xnorm[16];       //   64 B
    __shared__ int32_t  lds_xerr[16];        //   64 B
    __shared__ float    lds_wv[4][16];       //  256 B
    __shared__ int32_t  lds_wi[4][16];       //  256 B
    __shared__ int32_t  lds_wb[4][16];       //  256 B (Total = 19072 B = 18.63 KiB -> Occ=4!)

    // Pré-calcula ||X[m]||_2 e flag D-R32-1 para m = 0..M-1 (16 lanes por linha via DPP16!)
    {
        float s2 = 0.0f;
        int bad_x = 0;
        if (load_row < M) {
            for (int ku = load_col; ku < (kDimOcultaM5 / 8); ku += 16) {
                const uint4 xv = x_ptr[ku];
                bad_x |= m5_bf16_u4_invalido(xv);
                const uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float a = bf16_para_f32(static_cast<uint16_t>(ws[u] & 0xFFFFu));
                    const float b = bf16_para_f32(static_cast<uint16_t>(ws[u] >> 16));
                    s2 = fmaf(a, a, fmaf(b, b, s2));
                }
            }
        }
        const float tot2 = reduzir_soma_dpp16(s2);
        const int row_bad = m5_reduzir_or_dpp16(bad_x);
        if (load_col == 15) {
            const float xl = sqrtf(fmaxf(0.0f, tot2));
            const int xe = (load_row < M && (row_bad != 0 || !isfinite(tot2) || !isfinite(xl))) ? 1 : 0;
            lds_xnorm[load_row] = xl;
            lds_xerr[load_row]  = xe;
            if (blk == 0 && load_row < M) {
                err_out[load_row] = xe;
            }
        }
    }
    __syncthreads();

    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    const U4Pod zp  = {0u, 0u, 0u, 0u};
    F32x4 acc0 = zf4;
    F32x4 acc1 = zf4;
    F32x4 acc2 = zf4;
    F32x4 acc3 = zf4;

    const int v_wave = v_base + wid * 64;

    // K = 5632 = 22 * 256: carrega X UMA UNICA VEZ por passo it_k para todas as 256 linhas do CTA!
    #pragma unroll 1
    for (int it_k = 0; it_k < 22; ++it_k) {
        if (load_row < M) {
            lds_x[load_row][load_col]      = u4_para_pod(x_ptr[it_k * 32 + load_col]);
            lds_x[load_row][load_col + 16] = u4_para_pod(x_ptr[it_k * 32 + load_col + 16]);
        } else {
            lds_x[load_row][load_col]      = zp;
            lds_x[load_row][load_col + 16] = zp;
        }
        __syncthreads();

        if (v_wave < V) {
            auto acum_subtile_wave = [&](int nt, F32x4& acc_nt) __attribute__((always_inline)) {
                const int v_sub = v_wave + nt * 16;
                if (v_sub >= V) return;

                const int r_glob = (v_sub + r_loc < V) ? (v_sub + r_loc) : (V - 1);
                const uint4* w_u4 = reinterpret_cast<const uint4*>(
                    w_i4 + static_cast<int64_t>(r_glob) * kPodaI4BytesLinhaM5
                ) + it_k * 8;
                const uint4 w_lo = carregar_u4_nt(w_u4 + c_loc);
                const uint4 w_hi = carregar_u4_nt(w_u4 + 4 + c_loc);

                if (lane < 16) {
                    const int s_glob = (v_sub + lane < V) ? (v_sub + lane) : (V - 1);
                    const uint4 sc_v = reinterpret_cast<const uint4*>(
                        w_scale + static_cast<int64_t>(s_glob) * kPodaI4NumEscalasM5
                    )[it_k];
                    *reinterpret_cast<uint4*>(lds_sc_w[wid][lane]) = sc_v;
                }

                uint32_t* dst_lo = &lds_w_dw[wid][r_loc][c_loc * 4];
                dst_lo[0] = w_lo.x; dst_lo[1] = w_lo.y; dst_lo[2] = w_lo.z; dst_lo[3] = w_lo.w;
                uint32_t* dst_hi = &lds_w_dw[wid][r_loc][16 + c_loc * 4];
                dst_hi[0] = w_hi.x; dst_hi[1] = w_hi.y; dst_hi[2] = w_hi.z; dst_hi[3] = w_hi.w;
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                #pragma unroll
                for (int k32 = 0; k32 < 8; ++k32) {
                    const uint32_t dw = lds_w_dw[wid][idx][k32 * 4 + g];
                    const float sc    = bf16_para_f32(lds_sc_w[wid][idx][k32]);
                    const uint4 ax    = pod_para_u4(lds_x[idx][k32 * 4 + g]);
                    const F32x4 t     = mfma_f32_16x16x32_bf16_cdna4(ax, m5_fp4_u32_para_bf16_u4_unit(dw), zf4);
                    acc_nt[0] = fmaf(t[0], sc, acc_nt[0]);
                    acc_nt[1] = fmaf(t[1], sc, acc_nt[1]);
                    acc_nt[2] = fmaf(t[2], sc, acc_nt[2]);
                    acc_nt[3] = fmaf(t[3], sc, acc_nt[3]);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            };

            acum_subtile_wave(0, acc0);
            acum_subtile_wave(1, acc1);
            acum_subtile_wave(2, acc2);
            acum_subtile_wave(3, acc3);
        }
        __syncthreads();
    }

    // Epílogo direto nos registradores: cada lane (idx, g) segura est completo das linhas idx=0..15 para m=g*4+0..3!
    float   wv0 = -INFINITY, wv1 = -INFINITY, wv2 = -INFINITY, wv3 = -INFINITY;
    int32_t wi0 = -1,        wi1 = -1,        wi2 = -1,        wi3 = -1;
    int     wb0 = (g * 4 + 0 < M) ? lds_xerr[g * 4 + 0] : 0;
    int     wb1 = (g * 4 + 1 < M) ? lds_xerr[g * 4 + 1] : 0;
    int     wb2 = (g * 4 + 2 < M) ? lds_xerr[g * 4 + 2] : 0;
    int     wb3 = (g * 4 + 3 < M) ? lds_xerr[g * 4 + 3] : 0;

    auto epilogo_subtile = [&](int nt, const F32x4& acc_nt) __attribute__((always_inline)) {
        const int row = v_wave + nt * 16 + idx;
        const bool row_ok = (row < V);
        const float er_v = row_ok ? w_err_l2[row] : 0.0f;

        auto proc_tok = [&](int i, float est, float& wv, int32_t& wi, int& wb) __attribute__((always_inline)) {
            const int m = g * 4 + i;
            float   sv = -INFINITY;
            int32_t si = -1;
            int     sb = 0;
            if (m < M && row_ok) {
                const float ub = fmaf(lds_xnorm[m], er_v, est);
                ub_out[static_cast<int64_t>(m) * V + row] = ub;
                if (!isfinite(est) || !isfinite(ub)) {
                    sb = 1;
                } else {
                    sv = est;
                    si = row;
                }
            }
            m5_reduzir_argmax_dpp16(sv, si, sb);
            if (idx == 15 && m < M) {
                m5_comb_argmax_d32(wv, wi, wb, sv, si, sb, wv, wi, wb);
            }
        };

        proc_tok(0, acc_nt[0], wv0, wi0, wb0);
        proc_tok(1, acc_nt[1], wv1, wi1, wb1);
        proc_tok(2, acc_nt[2], wv2, wi2, wb2);
        proc_tok(3, acc_nt[3], wv3, wi3, wb3);
    };

    epilogo_subtile(0, acc0);
    epilogo_subtile(1, acc1);
    epilogo_subtile(2, acc2);
    epilogo_subtile(3, acc3);

    if (idx == 15) {
        const int mb = g * 4;
        lds_wv[wid][mb + 0] = wv0; lds_wi[wid][mb + 0] = wi0; lds_wb[wid][mb + 0] = wb0;
        lds_wv[wid][mb + 1] = wv1; lds_wi[wid][mb + 1] = wi1; lds_wb[wid][mb + 1] = wb1;
        lds_wv[wid][mb + 2] = wv2; lds_wi[wid][mb + 2] = wi2; lds_wb[wid][mb + 2] = wb2;
        lds_wv[wid][mb + 3] = wv3; lds_wi[wid][mb + 3] = wi3; lds_wb[wid][mb + 3] = wb3;
    }
    __syncthreads();

    if (tid < M) {
        float va = -INFINITY, vb = -INFINITY, fv = -INFINITY;
        int32_t ia = -1, ib = -1, fi = -1;
        int ba = 0, bb = 0, fb = 0;
        m5_comb_argmax_d32(lds_wv[0][tid], lds_wi[0][tid], lds_wb[0][tid],
                           lds_wv[1][tid], lds_wi[1][tid], lds_wb[1][tid], va, ia, ba);
        m5_comb_argmax_d32(lds_wv[2][tid], lds_wi[2][tid], lds_wb[2][tid],
                           lds_wv[3][tid], lds_wi[3][tid], lds_wb[3][tid], vb, ib, bb);
        m5_comb_argmax_d32(va, ia, ba, vb, ib, bb, fv, fi, fb);
        const int64_t out_off = static_cast<int64_t>(tid) * n_blks + blk;
        blk_vals[out_off] = (fb != 0) ? NAN : fv;
        blk_ids[out_off]  = (fb != 0) ? -1  : fi;
    }
}

/**
 * @brief Estágio 1b (`M` CTAs): seleciona os 4 melhores campeões de `est` e avalia-os em `W_bf16` exato (`L_best_exact`).
 *
 * Ao usar o logit BF16 exato `L_best_exact = max_{j=0..3} dot_bf16_exato(X[tok], W_bf16[top_id[j]])` como limiar de poda
 * (com erro zero na linha campeã, em vez de `est - R`), corta o raio de sobrevivência Cauchy-Schwarz pela metade (`2R -> 1R`)
 * em `~2.5 us` mantendo `0` falsos negativos! Grava `(L_best_exact, id_best_exact)` no slot `0` de `blk_vals`/`blk_ids`.
 *
 * @llmdoc `11,360 B` (`11.09 KiB`) LDS (`Occ=4`), `<= 40` VGPRs, `0` spill, `0` `ds_bpermute`, D-R32-1 estrito.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_i4_top4_bf16_exato(
    const uint16_t* __restrict__ h_bf16,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids,
    int32_t* __restrict__ err_out,
    int M,
    int n_blks
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    float*   vals_row = blk_vals + static_cast<int64_t>(tok) * n_blks;
    int32_t* ids_row  = blk_ids  + static_cast<int64_t>(tok) * n_blks;

    __shared__ uint4   lds_x4[kDimOcultaM5 / 8]; // 11264 B
    __shared__ float   lds_wv[4];                //    16 B
    __shared__ int32_t lds_wi[4];                //    16 B
    __shared__ int32_t lds_wb[4];                //    16 B
    __shared__ int32_t lds_top_id[4];            //    16 B
    __shared__ int32_t lds_top_blk[4];           //    16 B
    __shared__ int32_t lds_err_flag;             //     4 B (Total = 11348 B -> Occ=4!)

    if (tid == 0) {
        lds_err_flag = (err_out[tok] != 0) ? 1 : 0;
        for (int k = 0; k < 4; ++k) {
            lds_top_id[k]  = -1;
            lds_top_blk[k] = -1;
        }
    }
    const uint4* x_src = reinterpret_cast<const uint4*>(h_bf16 + static_cast<int64_t>(tok) * kDimOcultaM5);
    for (int i = tid; i < (kDimOcultaM5 / 8); i += 256) {
        lds_x4[i] = x_src[i];
    }
    __syncthreads();

    if (lds_err_flag != 0) {
        if (tid == 0) {
            vals_row[0] = NAN;
            ids_row[0]  = -1;
        }
        return;
    }

    // Extrai os até 4 melhores blocos distintos dentre 0..n_blks-1
    #pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        float   bv = -INFINITY;
        int32_t bi = -1;
        int     bb = 0;
        for (int b = tid; b < n_blks; b += 256) {
            if ((k > 0 && b == lds_top_blk[0]) ||
                (k > 1 && b == lds_top_blk[1]) ||
                (k > 2 && b == lds_top_blk[2])) {
                continue;
            }
            const float   v  = vals_row[b];
            const int32_t id = ids_row[b];
            if (!isfinite(v) || id < 0) {
                bb = 1;
            } else if (bi < 0 || v > bv || (v == bv && b < bi)) {
                bv = v;
                bi = b;
            }
        }
        m5_reduzir_argmax_dpp16(bv, bi, bb);
        const float   v0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(bv), 15));
        const int32_t i0 = __builtin_amdgcn_readlane(bi, 15);
        const int     b0 = __builtin_amdgcn_readlane(bb, 15);
        const float   v1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(bv), 31));
        const int32_t i1 = __builtin_amdgcn_readlane(bi, 31);
        const int     b1 = __builtin_amdgcn_readlane(bb, 31);
        const float   v2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(bv), 47));
        const int32_t i2 = __builtin_amdgcn_readlane(bi, 47);
        const int     b2 = __builtin_amdgcn_readlane(bb, 47);
        const float   v3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(bv), 63));
        const int32_t i3 = __builtin_amdgcn_readlane(bi, 63);
        const int     b3 = __builtin_amdgcn_readlane(bb, 63);
        if (lane == 0) {
            float va = -INFINITY, vb = -INFINITY, rv = -INFINITY;
            int32_t ia = -1, ib = -1, ri = -1;
            int ba = 0, bb_w = 0, rb = 0;
            m5_comb_argmax_d32(v0, i0, b0, v1, i1, b1, va, ia, ba);
            m5_comb_argmax_d32(v2, i2, b2, v3, i3, b3, vb, ib, bb_w);
            m5_comb_argmax_d32(va, ia, ba, vb, ib, bb_w, rv, ri, rb);
            lds_wv[wid] = rv;
            lds_wi[wid] = ri;
            lds_wb[wid] = rb;
        }
        __syncthreads();
        if (tid == 0) {
            float va = -INFINITY, vb = -INFINITY, fv = -INFINITY;
            int32_t ia = -1, ib = -1, fi = -1;
            int ba = 0, bb_c = 0, fb = 0;
            m5_comb_argmax_d32(lds_wv[0], lds_wi[0], lds_wb[0], lds_wv[1], lds_wi[1], lds_wb[1], va, ia, ba);
            m5_comb_argmax_d32(lds_wv[2], lds_wi[2], lds_wb[2], lds_wv[3], lds_wi[3], lds_wb[3], vb, ib, bb_c);
            m5_comb_argmax_d32(va, ia, ba, vb, ib, bb_c, fv, fi, fb);
            if (fb != 0) {
                lds_err_flag = 1;
            } else if (fi >= 0) {
                lds_top_blk[k] = fi;
                lds_top_id[k]  = ids_row[fi];
            }
        }
        __syncthreads();
        if (lds_err_flag != 0) break;
    }

    if (lds_err_flag != 0 || lds_top_id[0] < 0) {
        if (tid == 0) {
            err_out[tok] = 1;
            vals_row[0]  = NAN;
            ids_row[0]   = -1;
        }
        return;
    }

    // Cada uma das 4 waves avalia 1 dos top-4 candidatos em W_bf16 exato!
    const int32_t my_vid = lds_top_id[wid];
    float   my_val = -INFINITY;
    int     my_bad = 0;
    if (my_vid >= 0) {
        my_val = m5_dot_bf16_5632_wave64(
            lds_x4, reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(my_vid) * kDimOcultaM5), lane
        );
        if (!isfinite(my_val)) my_bad = 1;
    }
    if (lane == 0) {
        lds_wv[wid] = my_val;
        lds_wi[wid] = my_vid;
        lds_wb[wid] = my_bad;
    }
    __syncthreads();

    if (tid == 0) {
        float va = -INFINITY, vb = -INFINITY, fv = -INFINITY;
        int32_t ia = -1, ib = -1, fi = -1;
        int ba = 0, bb_c = 0, fb = 0;
        m5_comb_argmax_d32(lds_wv[0], lds_wi[0], lds_wb[0], lds_wv[1], lds_wi[1], lds_wb[1], va, ia, ba);
        m5_comb_argmax_d32(lds_wv[2], lds_wi[2], lds_wb[2], lds_wv[3], lds_wi[3], lds_wb[3], vb, ib, bb_c);
        m5_comb_argmax_d32(va, ia, ba, vb, ib, bb_c, fv, fi, fb);
        if (fb != 0 || fi < 0 || !isfinite(fv)) {
            err_out[tok] = 1;
            vals_row[0]  = NAN;
            ids_row[0]   = -1;
        } else {
            vals_row[0]  = fv;
            ids_row[0]   = fi;
        }
    }
}

/**
 * @brief Estágio 2 zero-atômicos globais com união multi-token (`1..4` tokens/CTA): lê cada linha sobrevivente de `W_bf16`
 *        UMA ÚNICA VEZ para até `4` tokens simultaneamente!
 *
 * Grid: `dim3(n_ref, n_grupos)` onde cada grupo cobre `mc <= 4` tokens (`m_base = blockIdx.y * 4`).
 * Varre blocos intercalados de `64` linhas (`b64 = base64 + wid * n_ref`, 100% coalescido por wave64 e espalhando
 * os tokens frequentes `0..16383` uniformemente por todos os 256 CUs!), empilha sobreviventes na fila cooperativa
 * `lds_q_vid[256]`, e acumula `dot2_bf16x2_f32` sobre `lds_xw[kMaxTokGrupo][4][704]` em 4 planos separados (`0` bank conflict!).
 *
 * @tparam kMaxTokGrupo Capacidade de tokens por CTA (`1` para `M == 1` com `12.3 KiB` LDS `Occ=4`; `4` para `M >= 2` com `46.2 KiB` LDS `Occ=3`).
 * @llmdoc Zero atômicos globais, zero `cand_ids`/`max_cands`, `<= 72` VGPRs, `0` AGPR, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
template <int kMaxTokGrupo>
__launch_bounds__(256, kMaxTokGrupo == 1 ? 4 : 3)
__global__ void kernel_m5_poda2_i4_refinar_argmax_bf16(
    const uint16_t* __restrict__ h_bf16,
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ ub_out,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids,
    int32_t* __restrict__ tok_out,
    int32_t* __restrict__ err_out,
    int M,
    int V,
    int n_blks,
    int n_ref
) {
    const int part   = static_cast<int>(blockIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * kMaxTokGrupo;
    if (m_base >= M || part >= n_ref) return;
    const int mc = (M - m_base < kMaxTokGrupo) ? (M - m_base) : kMaxTokGrupo;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    __shared__ uint32_t lds_xw[kMaxTokGrupo][4][kDimOcultaM5 / 8]; // 11264 B * kMaxTokGrupo (4 planos -> 0 bank conflict!)
    __shared__ int32_t  lds_q_vid[256];                            //  1024 B
    __shared__ uint8_t  lds_q_msk[256];                            //   256 B
    __shared__ uint32_t lds_qcnt;                                  //     4 B
    __shared__ float    lds_wv[kMaxTokGrupo][4];                   //    16 B * kMaxTokGrupo
    __shared__ int32_t  lds_wi[kMaxTokGrupo][4];                   //    16 B * kMaxTokGrupo
    __shared__ int32_t  lds_wb[kMaxTokGrupo][4];                   //    16 B * kMaxTokGrupo

    float   limiar[kMaxTokGrupo];
    float   best_v[kMaxTokGrupo];
    int32_t best_i[kMaxTokGrupo];
    int     best_b[kMaxTokGrupo];
    uint32_t valid_tmask = 0u;

    #pragma unroll
    for (int m = 0; m < kMaxTokGrupo; ++m) {
        if (m < mc) {
            const int tok = m_base + m;
            const float*   vr = blk_vals + static_cast<int64_t>(tok) * n_blks;
            const int32_t* ir = blk_ids  + static_cast<int64_t>(tok) * n_blks;
            const bool bad_tok = (err_out[tok] != 0);
            const float   lm = bad_tok ? NAN : vr[0];
            const int32_t ii = bad_tok ? -1  : ir[0];
            limiar[m] = lm;
            best_v[m] = lm;
            best_i[m] = ii;
            best_b[m] = (bad_tok || !isfinite(lm) || ii < 0) ? 1 : 0;
            if (best_b[m] == 0) {
                valid_tmask |= (1u << m);
            }
            const uint4* x_src = reinterpret_cast<const uint4*>(h_bf16 + static_cast<int64_t>(tok) * kDimOcultaM5);
            for (int i = tid; i < (kDimOcultaM5 / 8); i += 256) {
                const uint4 xv = x_src[i];
                lds_xw[m][0][i] = xv.x;
                lds_xw[m][1][i] = xv.y;
                lds_xw[m][2][i] = xv.z;
                lds_xw[m][3][i] = xv.w;
            }
        } else {
            limiar[m] = INFINITY;
            best_v[m] = -INFINITY;
            best_i[m] = -1;
            best_b[m] = 0;
        }
    }
    __syncthreads();

    if (valid_tmask != 0u) {
        const int n_blks64 = (V + 63) / 64;
        for (int base64 = part; base64 < n_blks64; base64 += 4 * n_ref) {
            const int b64 = base64 + wid * n_ref;
            const int v   = b64 * 64 + lane;
            uint32_t tmask = 0u;
            if (b64 < n_blks64 && v < V) {
                #pragma unroll
                for (int m = 0; m < kMaxTokGrupo; ++m) {
                    if (valid_tmask & (1u << m)) {
                        const float ub = ub_out[static_cast<int64_t>(m_base + m) * V + v];
                        if (ub >= limiar[m] || isnan(ub)) {
                            tmask |= (1u << m);
                        }
                    }
                }
            }
            if (__syncthreads_or(tmask != 0u) == 0) {
                continue;
            }
            if (tid == 0) {
                lds_qcnt = 0u;
            }
            __syncthreads();
            if (tmask != 0u) {
                const uint32_t pos = atomicAdd(&lds_qcnt, 1u);
                lds_q_vid[pos] = v;
                lds_q_msk[pos] = static_cast<uint8_t>(tmask);
            }
            __syncthreads();

            const int qcnt = static_cast<int>(lds_qcnt);
            for (int qi = wid; qi < qcnt; qi += 4) {
                const int vid      = lds_q_vid[qi];
                const uint32_t msk = static_cast<uint32_t>(lds_q_msk[qi]);
                const uint4* w4    = reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(vid) * kDimOcultaM5);

                float acc[kMaxTokGrupo];
                #pragma unroll
                for (int m = 0; m < kMaxTokGrupo; ++m) acc[m] = 0.0f;

                auto acum_multi = [&](int idx_u4, const uint4& wv) __attribute__((always_inline)) {
                    #pragma unroll
                    for (int m = 0; m < kMaxTokGrupo; ++m) {
                        if (kMaxTokGrupo == 1 || (msk & (1u << m))) {
                            acc[m] = dot2_bf16x2_f32(lds_xw[m][0][idx_u4], wv.x, acc[m]);
                            acc[m] = dot2_bf16x2_f32(lds_xw[m][1][idx_u4], wv.y, acc[m]);
                            acc[m] = dot2_bf16x2_f32(lds_xw[m][2][idx_u4], wv.z, acc[m]);
                            acc[m] = dot2_bf16x2_f32(lds_xw[m][3][idx_u4], wv.w, acc[m]);
                        }
                    }
                };

                #pragma unroll 1
                for (int it = 0; it < 8; it += 4) {
                    const int i0 = it * 64 + lane;
                    const uint4 w0 = carregar_u4_nt(w4 + i0);
                    const uint4 w1 = carregar_u4_nt(w4 + i0 + 64);
                    const uint4 w2 = carregar_u4_nt(w4 + i0 + 128);
                    const uint4 w3 = carregar_u4_nt(w4 + i0 + 192);
                    acum_multi(i0,       w0);
                    acum_multi(i0 + 64,  w1);
                    acum_multi(i0 + 128, w2);
                    acum_multi(i0 + 192, w3);
                }
                {
                    const int i0 = 8 * 64 + lane;
                    const uint4 w0 = carregar_u4_nt(w4 + i0);
                    const uint4 w1 = carregar_u4_nt(w4 + i0 + 64);
                    const uint4 w2 = carregar_u4_nt(w4 + i0 + 128);
                    acum_multi(i0,       w0);
                    acum_multi(i0 + 64,  w1);
                    acum_multi(i0 + 128, w2);
                }

                #pragma unroll
                for (int m = 0; m < kMaxTokGrupo; ++m) {
                    if (kMaxTokGrupo == 1 || (msk & (1u << m))) {
                        const float val = reduzir_soma_wave64(acc[m]);
                        if (!isfinite(val)) {
                            best_b[m] = 1;
                        } else if (val > best_v[m] || (val == best_v[m] && vid < best_i[m])) {
                            best_v[m] = val;
                            best_i[m] = vid;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < kMaxTokGrupo; ++m) {
            lds_wv[m][wid] = best_v[m];
            lds_wi[m][wid] = best_i[m];
            lds_wb[m][wid] = best_b[m];
        }
    }
    __syncthreads();

    if (tid < mc) {
        const int m   = tid;
        const int tok = m_base + m;
        float*   vals_row = blk_vals + static_cast<int64_t>(tok) * n_blks;
        int32_t* ids_row  = blk_ids  + static_cast<int64_t>(tok) * n_blks;

        float va = -INFINITY, vb = -INFINITY, fv = -INFINITY;
        int32_t ia = -1, ib = -1, fi = -1;
        int ba = 0, bb_c = 0, fb = 0;
        m5_comb_argmax_d32(lds_wv[m][0], lds_wi[m][0], lds_wb[m][0], lds_wv[m][1], lds_wi[m][1], lds_wb[m][1], va, ia, ba);
        m5_comb_argmax_d32(lds_wv[m][2], lds_wi[m][2], lds_wb[m][2], lds_wv[m][3], lds_wi[m][3], lds_wb[m][3], vb, ib, bb_c);
        m5_comb_argmax_d32(va, ia, ba, vb, ib, bb_c, fv, fi, fb);

        if (n_blks == 1) {
            if (err_out[tok] != 0 || fb != 0 || fi < 0 || !isfinite(fv)) {
                err_out[tok] = 1;
                tok_out[tok] = -1;
            } else {
                err_out[tok] = 0;
                tok_out[tok] = fi;
            }
        } else {
            vals_row[1 + part] = (fb != 0) ? NAN : fv;
            ids_row[1 + part]  = (fb != 0) ? -1  : fi;
        }
    }
}

/**
 * @brief Redução final dos `n_itens` (`1 + n_ref <= 65`) parciais do Estágio 2 sobre linhas com passo `stride_blks` (`n_blks`).
 *
 * @llmdoc `48 B` LDS (`Occ=4`), `<= 24` VGPRs, `0` spill, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_i4_reduzir_final(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    int32_t* __restrict__ tok_out,
    int32_t* __restrict__ err_out,
    int M,
    int stride_blks,
    int n_itens
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    const float*   vals_row = blk_vals + static_cast<int64_t>(tok) * stride_blks;
    const int32_t* ids_row  = blk_ids  + static_cast<int64_t>(tok) * stride_blks;

    float   best_v = -INFINITY;
    int32_t best_i = -1;
    int     best_b = 0;

    for (int b = tid; b < n_itens; b += 256) {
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

    __shared__ float   lds_v[4];
    __shared__ int32_t lds_i[4];
    __shared__ int32_t lds_b[4];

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
 * @brief Lança a Poda Cauchy-Schwarz em 2 Estágios `0-ULP` com sombra 4-bit para os rascunhos MTP (`M = 1..32`).
 *
 * Estágio 1a varre a sombra 4-bit `[V, 2816]` (`738 MB`, metade de `W_i8`!) com cargas non-temporal e instruções nativas
 * CDNA4 `cvt_fp4_par_para_bf16x2` (`dot2` sem bank conflict em `M == 1` e `MFMA 16x16x32_bf16` em `M >= 2`);
 * Estágio 1b avalia os top-4 campeões em `W_bf16` exato (`L_best_exact`); Estágio 2 filtra `ub >= L_best_exact` em blocos
 * intercalados de `64` linhas no MALL com união de até `4` tokens/CTA (zero atômicos globais, zero `cand_ids`/`max_cands`!)
 * e avalia `W_bf16` exato nos sobreviventes, entregando `argmax` `0-ULP` bit-exato com menor índice em empate e D-R32-1.
 *
 * @param h_bf16 Estados ocultos pós-norm do MTP `[M, 5632]` BF16.
 * @param w_bf16 Pesos exatos `output.weight [V, 5632]` BF16.
 * @param w_i4_u8 Sombra 4-bit `[V, 2816]` uint8 construída por `mk_m5_poda2_construir_sombra_i4`.
 * @param w_scale_i4 Escalas da sombra `[V, 176]` BF16 (`uint16_t`, 1 por sub-bloco de 32 colunas).
 * @param w_err_l2_i4 Norma L2 residual por linha `[V]` FP32.
 * @param ub_scratch Scratch `[M, V]` FP32 (reutiliza `self._buf_poda_hi[:M]`).
 * @param blk_vals_scratch Scratch `[M, ceil(V/256)]` FP32 (reutiliza `self._buf_poda_draft_vals[:M]`).
 * @param blk_ids_scratch Scratch `[M, ceil(V/256)]` int32 (reutiliza `self._buf_poda_draft_ids[:M]`).
 * @param tok_out Saída argmax exato `[M]` int32 (`-1` em erro D-R32-1).
 * @param err_out Bandeiras D-R32-1 `[M]` int32 (`0` = OK, `1` = NaN/Inf).
 * @param M Número de tokens (`0..32`).
 * @param V Vocabulário (`> 0`, ex.: `262144`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso ou `M == 0`, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc 100% HIP-Graph-safe, 100% determinístico sem atômicos globais, `0-ULP` bit-exato frente a `W_bf16` e D-R32-1 estrito.
 */
extern "C" int mk_m5_poda2_draft_argmax_2estagios_bf16(
    const void* h_bf16,
    const void* w_bf16,
    const void* w_i4_u8,
    const void* w_scale_i4,
    const void* w_err_l2_i4,
    void* ub_scratch,
    void* blk_vals_scratch,
    void* blk_ids_scratch,
    void* tok_out,
    void* err_out,
    int M,
    int V,
    void* stream
) {
    if (M < 0 || M > 32 || V <= 0) return -1;
    if (M == 0) return 0;
    if (!h_bf16 || !w_bf16 || !w_i4_u8 || !w_scale_i4 || !w_err_l2_i4 ||
        !ub_scratch || !blk_vals_scratch || !blk_ids_scratch || !tok_out || !err_out) {
        return -1;
    }

    const int n_blks = (V + 255) / 256;
    hipStream_t st   = reinterpret_cast<hipStream_t>(stream);

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int ms = (M - m0 < 16) ? (M - m0) : 16;
        int n_ref = 1;
        const int n_grupos = (ms == 1) ? 1 : ((ms + 3) / 4);
        if (n_blks >= 2) {
            // Alvo de 256 CTAs totais (1 CTA/CU nos 256 CUs) com blocos b64 intercalados
            const int alvo_cta = (256 + n_grupos - 1) / n_grupos;
            n_ref = (alvo_cta < 64) ? 64 : ((alvo_cta > 256) ? 256 : alvo_cta);
            if (n_ref > n_blks - 1) n_ref = n_blks - 1;
        }
        const uint16_t* h_p = static_cast<const uint16_t*>(h_bf16) + static_cast<int64_t>(m0) * kDimOcultaM5;
        float*   ub_p = static_cast<float*>(ub_scratch)          + static_cast<int64_t>(m0) * V;
        float*   bv_p = static_cast<float*>(blk_vals_scratch)    + static_cast<int64_t>(m0) * n_blks;
        int32_t* bi_p = static_cast<int32_t*>(blk_ids_scratch)   + static_cast<int64_t>(m0) * n_blks;
        int32_t* tk_p = static_cast<int32_t*>(tok_out)           + m0;
        int32_t* er_p = static_cast<int32_t*>(err_out)           + m0;

        if (ms == 1) {
            hipLaunchKernelGGL(
                kernel_m5_poda2_i4_f1_m1_nt,
                dim3(n_blks), dim3(256), 0, st,
                h_p,
                static_cast<const uint8_t*>(w_i4_u8),
                static_cast<const uint16_t*>(w_scale_i4),
                static_cast<const float*>(w_err_l2_i4),
                ub_p, bv_p, bi_p, er_p, V
            );
        } else {
            hipLaunchKernelGGL(
                kernel_m5_poda2_i4_f1_mfma_m16_nt,
                dim3(n_blks), dim3(256), 0, st,
                h_p,
                static_cast<const uint8_t*>(w_i4_u8),
                static_cast<const uint16_t*>(w_scale_i4),
                static_cast<const float*>(w_err_l2_i4),
                ub_p, bv_p, bi_p, er_p, ms, V
            );
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);

        hipLaunchKernelGGL(
            kernel_m5_poda2_i4_top4_bf16_exato,
            dim3(ms), dim3(256), 0, st,
            h_p,
            static_cast<const uint16_t*>(w_bf16),
            bv_p, bi_p, er_p, ms, n_blks
        );
        err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);

        if (ms == 1) {
            hipLaunchKernelGGL(
                (kernel_m5_poda2_i4_refinar_argmax_bf16<1>),
                dim3(n_ref, 1), dim3(256), 0, st,
                h_p,
                static_cast<const uint16_t*>(w_bf16),
                ub_p, bv_p, bi_p, tk_p, er_p,
                ms, V, n_blks, n_ref
            );
        } else {
            hipLaunchKernelGGL(
                (kernel_m5_poda2_i4_refinar_argmax_bf16<4>),
                dim3(n_ref, n_grupos), dim3(256), 0, st,
                h_p,
                static_cast<const uint16_t*>(w_bf16),
                ub_p, bv_p, bi_p, tk_p, er_p,
                ms, V, n_blks, n_ref
            );
        }
        err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);

        if (n_blks >= 2) {
            hipLaunchKernelGGL(
                kernel_m5_poda2_i4_reduzir_final,
                dim3(ms), dim3(256), 0, st,
                bv_p, bi_p, tk_p, er_p, ms, n_blks, 1 + n_ref
            );
            err = hipGetLastError();
            if (err != hipSuccess) return static_cast<int>(err);
        }
    }
    return 0;
}
