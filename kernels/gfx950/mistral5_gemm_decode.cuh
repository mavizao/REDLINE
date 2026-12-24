#pragma once
/**
 * @file mistral5_gemm_decode.cuh
 * @brief Kernels GEMM BF16 de decode (`1 <= M <= 32`) e `gate_down` de altíssima banda HBM3E (`4–6+ TB/s`) para CDNA4 (`gfx950` / MI350X).
 *
 * Responsabilidades:
 * - Eliminar o compartilhamento cross-wave `lds.w` e cortar as barreiras `__syncthreads()` pela metade (`2 -> 1` por
 *   ladrilho `K = 256`): cada wave de 64 lanes carrega suas fatias de `W` em cachelines cheias de `128 B`
 *   (`8` lanes consecutivas × `16 B`, `r_sub = lane >> 3`, `c_u4 = lane & 7`) via `carregar_u4_nt`, permuta para o
 *   layout `(idx = lane & 15, g = lane >> 4)` da `v_mfma_f32_16x16x32_bf16` num buffer `lds_w_priv[4][16][8]`
 *   100% wave-privado (`8,0 KiB`, XOR-swizzle sem conflito de banco e ZERO `__syncthreads()`!) e reutiliza
 *   imediatamente os mesmos registradores para emitir o prefetch HBM3E da iteração seguinte antes das MFMAs.
 * - Manter apenas `X` em double-buffer sincronizado `lds.x[2][BM][32]` com XOR-swizzle (`16,0 KiB` em `BM=16`,
 *   `32,0 KiB` em `BM=32`), somado a `lds_w_priv` (`8,0 KiB` em 256t `Occ = 4`, `16,0 KiB` em 512t `Occ = 2`),
 *   garantindo sempre `16` waves/CU (`<= 96..160 KiB` LDS/CU) em `256` ou `512` threads/CTA!
 * - Preservar 100% a mesma ordem de acumulação por ladrilho de `K = 256` e a mesma árvore `(r[0] + r[2]) + (r[1] + r[3])`
 *   de `kernel_m5_gemm_bf16_mfma_nt` (`0-ULP` bit-exato frente ao kernel baseline para todo `NT in {1, 2, 4}` e `split_k`).
 * - Suportar `aplicar_relu2` (`clamped_relu2`) também na Fase 2 do Split-K (`kernel_m5_gemm_bf16_sk_fase2_relu2`),
 *   destravando Split-K para projeções ativadas como `moe_sh_w1` (`[1536, 5632]` e `[7168, 5632]`).
 * - Prover `mk_m5_gemm_bf16_gate_down_fast_nt` (`N = 2048 = 512 gates FP32 + 1536 down BF16`, `K = 5632`, `BN = 16`,
 *   `Split-K = 4` -> `128 * 4 = 512` CTAs = `2,0` CTAs/CU nos 256 CUs) com cachelines `128 B` e apenas `5..6` barreiras por fatia.
 *
 * Pré-requisito de inclusão:
 * - Incluído por `mistral5_kernels.hip` após o fechamento do `namespace` anônimo de helpers internos
 *   (`F32x4`, `U4Pod`, `u4_para_pod`, `pod_para_u4`, `mfma_f32_16x16x32_bf16_cdna4`, `carregar_u4_nt`,
 *   `f32_para_bf16`, `ativacao_clamped_relu2_bf16`, `kDimOcultaM5`, `kNumEspMoeM5`, `kLatenteMoeM5`).
 *
 * Restrições ELF/ISA CDNA4 (`gfx950`) cumpridas em todos os kernels:
 * - `__launch_bounds__(256, 4)` (256t) e `__launch_bounds__(512, 2)` (512t): `16` waves/CU, `<= 128` VGPRs, `0` AGPR,
 *   `0` spill VGPR/SGPR, `0` `private_segment_fixed_size`, `0` `ds_bpermute`.
 * - Conformidade estrita com `NUMERICAL-CONTRACT.md` (`0-ULP` vs baseline / `D-R28-2` / `D-R32-1`).
 *
 * @package kernels.gfx950.mistral5_gemm_decode
 * @llmdoc Kernels GEMM BF16 de decode `M <= 32` (`16` waves/CU, cachelines `128 B` NT, `lds_w_priv` 0-barreira, Split-K + `relu2`
 *         e `gate_down` 512 CTAs) incluídos por `mistral5_kernels.hip` e exportados via ABI C `extern "C"`.
 */

namespace {

static constexpr int kGemmFastGateDownN  = kNumEspMoeM5 + kLatenteMoeM5; // 2048
static constexpr int kGemmFastGateDownSK = 4;

/**
 * @brief Bijeção linear XCD-8 em `[0, total)` para concentrar fatias Split-K do mesmo bloco `N` no mesmo XCD.
 *
 * @param wg_id Índice linear do workgroup (`0 <= wg_id < total`).
 * @param total Total de workgroups da grade (`total >= 1`).
 * @return Índice lógico remapeado em `[0, total)`.
 * @llmdoc Quando usado apenas em `Split-K > 1` agrupando `(n_blk, sp=0..sk-1)`, retém parciais FP32 na L2 local do XCD para a Fase 2.
 */
__device__ __forceinline__ uint32_t m5_gemm_swizzle_xcd8(uint32_t wg_id, uint32_t total) {
    const uint32_t xcd  = wg_id & 7u;
    const uint32_t slot = wg_id >> 3;
    const uint32_t base = total >> 3;
    const uint32_t rem  = total & 7u;
    return xcd * base + ((xcd < rem) ? xcd : rem) + slot;
}

/**
 * @brief Kernel GEMM BF16 de decode CDNA4 (`16` waves/CU) com `BN = 16 * NGRPS * NT_GRP`, cachelines `128 B` NT e 1 barreira/`K=256`.
 *
 * Cada CTA possui `256 * NGRPS` threads (`4 * NGRPS` waves, `Occ = 4 / NGRPS` CTAs/CU = `16` waves/CU). Cada grupo
 * `grp in 0..NGRPS-1` de 4 waves (`wid = 0..3`) processa `NT_GRP` blocos de `16` linhas de `W`:
 * - `<1, 1, BM>` (`BN = 16`, `256` threads, `4` CTAs/CU)
 * - `<1, 2, BM>` (`BN = 32`, `256` threads, `4` CTAs/CU)
 * - `<2, 2, BM>` (`BN = 64`, `512` threads, `2` CTAs/CU = `16` waves/CU, `<= 96` VGPRs, `0` spill!)
 *
 * @tparam NGRPS Grupos de 4 waves por CTA (`1` -> `256` threads; `2` -> `512` threads).
 * @tparam NT_GRP Blocos de 16 linhas de `W` por grupo de 4 waves (`1` ou `2`).
 * @tparam BM Capacidade máxima de tokens (`16` ou `32`).
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C_out Saída `[M, N]` BF16 (`split_k == 1`) ou parciais `[M, split_k, N]` FP32 (`split_k > 1`).
 * @param M Número de tokens (`1 <= M <= BM`).
 * @param N Número de linhas de `W` (`N >= 1`, suporta múltiplos arbitrários como `8840` ou `30880`).
 * @param K Dimensão interna (múltiplo de `256`).
 * @param split_k Número de fatias em `K` (`1..8`).
 * @param aplicar_relu2 `1` para aplicar `clamped_relu2` quando `split_k == 1`.
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @llmdoc `16` waves/CU (`<= 106` VGPRs), `0-ULP` bit-idêntico a `kernel_m5_gemm_bf16_mfma_nt`.
 */
template <int NGRPS, int NT_GRP, int BM>
__launch_bounds__(256 * NGRPS, 4 / NGRPS)
__global__ void kernel_m5_gemm_bf16_fast_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    void* __restrict__ C_out,
    int M,
    int N,
    int K,
    int split_k,
    int aplicar_relu2,
    float clamp_scale
) {
    static_assert(NGRPS == 1 || NGRPS == 2, "NGRPS deve ser 1 ou 2");
    static_assert(NT_GRP == 1 || NT_GRP == 2, "NT_GRP deve ser 1 ou 2");
    static_assert(BM == 16 || BM == 32, "BM deve ser 16 ou 32");
    constexpr int kThreads = 256 * NGRPS;
    constexpr int kWaves   = 4 * NGRPS;
    constexpr int kNT      = NGRPS * NT_GRP;
    constexpr int kBN      = kNT * 16;
    constexpr int kBlksM   = BM / 16;                  // 1 (BM=16) ou 2 (BM=32)
    constexpr int kPassoX  = kThreads / 32;            // 8 (256 threads) ou 16 (512 threads)
    constexpr int kXPorT   = BM / kPassoX;             // 1, 2 ou 4 uint4 de X por thread

    // Quando split_k == 1, mantém blockIdx.x direto para espalhar linhas contíguas de W pelos 8 XCDs / 32 canais HBM3E.
    // Quando split_k > 1, agrupa as split_k fatias do mesmo n_blk no mesmo XCD para L2 hit local na Fase 2.
    const uint32_t nb_grid = gridDim.x;
    const uint32_t sk_grid = gridDim.y;
    int n_blk = static_cast<int>(blockIdx.x);
    int sp    = static_cast<int>(blockIdx.y);
    if (sk_grid > 1u) {
        const uint32_t wg_lin = blockIdx.y * nb_grid + blockIdx.x;
        const uint32_t swz    = m5_gemm_swizzle_xcd8(wg_lin, nb_grid * sk_grid);
        n_blk = static_cast<int>(swz / sk_grid);
        sp    = static_cast<int>(swz % sk_grid);
    }

    const int n0 = n_blk * kBN;
    if (n0 >= N || sp >= split_k) return;

    const int k_u4      = K >> 3;
    const int ladrilhos = K >> 8; // blocos de K = 256 BF16 (32 uint4)
    const int t_ini     = (sp * ladrilhos) / split_k;
    const int t_fim     = ((sp + 1) * ladrilhos) / split_k;
    if (t_ini >= t_fim) return;

    const int tid    = static_cast<int>(threadIdx.x); // 0..kThreads-1
    const int wave   = tid >> 6;                      // 0..kWaves-1
    const int grp    = wave >> 2;                     // 0..NGRPS-1
    const int wid    = wave & 3;                      // 0..3
    const int lane   = tid & 63;                      // 0..63
    const int idx    = lane & 15;                     // 0..15
    const int g      = lane >> 4;                     // 0..3

    // Geometria 100% coalescida de X: 32 threads consecutivas leem 32 uint4 = 512 B (4 cachelines de 128 B)!
    const int x_row_base = tid >> 5;                  // 0..kPassoX-1
    const int x_col      = tid & 31;                  // 0..31
    const uint4* x_base  = reinterpret_cast<const uint4*>(X) + x_col;

    // Geometria 100% coalescida de W: 8 lanes consecutivas leem 8 uint4 = 128 B (1 cacheline cheia)!
    const int r_sub = lane >> 3;                      // 0..7
    const int c_u4  = lane & 7;                       // 0..7

    const uint32_t ku4_u32 = static_cast<uint32_t>(k_u4);
    const uint4* w_base = reinterpret_cast<const uint4*>(W) + (wid * 8 + c_u4);
    uint32_t w_off0[NT_GRP];
    uint32_t w_off1[NT_GRP];
    #pragma unroll
    for (int nt = 0; nt < NT_GRP; ++nt) {
        const int r0 = n0 + (grp * NT_GRP + nt) * 16 + r_sub;
        const int r1 = r0 + 8;
        const int s0 = (r0 < N) ? r0 : (N - 1);
        const int s1 = (r1 < N) ? r1 : (N - 1);
        w_off0[nt] = static_cast<uint32_t>(s0) * ku4_u32;
        w_off1[nt] = static_cast<uint32_t>(s1) * ku4_u32;
    }

    uint32_t x_off[kXPorT];
    #pragma unroll
    for (int q = 0; q < kXPorT; ++q) {
        const int tok = x_row_base + q * kPassoX;
        const int s_tok = (tok < M) ? tok : 0;
        x_off[q] = static_cast<uint32_t>(s_tok) * ku4_u32;
    }

    __shared__ union {
        U4Pod x[2][BM][32];
        float red[kNT][4][BM][16];
    } lds;
    __shared__ U4Pod lds_w_priv[kWaves][16][8];

    uint4 px[kXPorT];
    uint4 pw[NT_GRP][2];

    auto emitir_x = [&](int t) __attribute__((always_inline)) {
        const uint32_t t_off = static_cast<uint32_t>(t) * 32u;
        #pragma unroll
        for (int q = 0; q < kXPorT; ++q) {
            px[q] = x_base[x_off[q] + t_off];
        }
    };
    auto gravar_x = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int q = 0; q < kXPorT; ++q) {
            const int r = x_row_base + q * kPassoX;
            lds.x[buf][r][x_col ^ (r & 15)] = u4_para_pod(px[q]);
        }
    };

    emitir_x(t_ini);
    __builtin_amdgcn_sched_barrier(0);
    {
        const uint32_t t_off = static_cast<uint32_t>(t_ini) * 32u;
        #pragma unroll
        for (int nt = 0; nt < NT_GRP; ++nt) {
            pw[nt][0] = carregar_u4_nt(w_base + (w_off0[nt] + t_off));
            pw[nt][1] = carregar_u4_nt(w_base + (w_off1[nt] + t_off));
        }
    }
    gravar_x(0);
    __syncthreads();

    F32x4 acc[NT_GRP][kBlksM];
    #pragma unroll
    for (int nt = 0; nt < NT_GRP; ++nt) {
        #pragma unroll
        for (int h = 0; h < kBlksM; ++h) {
            acc[nt][h] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    int cur = 0;
    const int t_last = t_fim - 1;
    #pragma unroll 1
    for (int t = t_ini; t < t_last; ++t) {
        const int nxt = cur ^ 1;
        const uint32_t t_nxt_off = static_cast<uint32_t>(t + 1) * 32u;

        emitir_x(t + 1);
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll
        for (int nt = 0; nt < NT_GRP; ++nt) {
            const int w_sw = c_u4 ^ r_sub;
            lds_w_priv[wave][r_sub][w_sw]     = u4_para_pod(pw[nt][0]);
            lds_w_priv[wave][r_sub + 8][w_sw] = u4_para_pod(pw[nt][1]);
            __builtin_amdgcn_wave_barrier();
            const uint4 b0 = pod_para_u4(lds_w_priv[wave][idx][g ^ (idx & 7)]);
            const uint4 b1 = pod_para_u4(lds_w_priv[wave][idx][(4 + g) ^ (idx & 7)]);
            __builtin_amdgcn_wave_barrier();

            pw[nt][0] = carregar_u4_nt(w_base + (w_off0[nt] + t_nxt_off));
            pw[nt][1] = carregar_u4_nt(w_base + (w_off1[nt] + t_nxt_off));

            #pragma unroll
            for (int h = 0; h < kBlksM; ++h) {
                const int r_a = h * 16 + idx;
                const uint4 a0 = pod_para_u4(lds.x[cur][r_a][(wid * 8 + g) ^ idx]);
                const uint4 a1 = pod_para_u4(lds.x[cur][r_a][(wid * 8 + 4 + g) ^ idx]);
                acc[nt][h] = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc[nt][h]);
                acc[nt][h] = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc[nt][h]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        gravar_x(nxt);
        cur = nxt;
        __syncthreads();
    }

    {
        #pragma unroll
        for (int nt = 0; nt < NT_GRP; ++nt) {
            const int w_sw = c_u4 ^ r_sub;
            lds_w_priv[wave][r_sub][w_sw]     = u4_para_pod(pw[nt][0]);
            lds_w_priv[wave][r_sub + 8][w_sw] = u4_para_pod(pw[nt][1]);
            __builtin_amdgcn_wave_barrier();
            const uint4 b0 = pod_para_u4(lds_w_priv[wave][idx][g ^ (idx & 7)]);
            const uint4 b1 = pod_para_u4(lds_w_priv[wave][idx][(4 + g) ^ (idx & 7)]);
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int h = 0; h < kBlksM; ++h) {
                const int r_a = h * 16 + idx;
                const uint4 a0 = pod_para_u4(lds.x[cur][r_a][(wid * 8 + g) ^ idx]);
                const uint4 a1 = pod_para_u4(lds.x[cur][r_a][(wid * 8 + 4 + g) ^ idx]);
                acc[nt][h] = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc[nt][h]);
                acc[nt][h] = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc[nt][h]);
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < NT_GRP; ++nt) {
        #pragma unroll
        for (int h = 0; h < kBlksM; ++h) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.red[grp * NT_GRP + nt][wid][h * 16 + g * 4 + i][idx] = acc[nt][h][i];
            }
        }
    }
    __syncthreads();

    const int v   = tid % kBN;
    const int col = n0 + v;
    if (col >= N) return;
    const int nt_out  = v >> 4;
    const int col_sub = v & 15;
    const float inv_clamp = 1.0f / clamp_scale;
    constexpr int kPassoM  = kThreads / kBN; // 16 (BN=16), 8 (BN=32), 8 (BN=64 com 512 threads!)
    constexpr int kVoltasM = BM / kPassoM;

    #pragma unroll
    for (int q = 0; q < kVoltasM; ++q) {
        const int m = (tid / kBN) + q * kPassoM;
        if (m < M) {
            const auto& r = lds.red[nt_out];
            const float s = (r[0][m][col_sub] + r[2][m][col_sub]) + (r[1][m][col_sub] + r[3][m][col_sub]);
            const int64_t destino = (static_cast<int64_t>(m) * split_k + sp) * N + col;
            if (split_k > 1) {
                static_cast<float*>(C_out)[destino] = s;
            } else {
                static_cast<uint16_t*>(C_out)[destino] = aplicar_relu2
                    ? ativacao_clamped_relu2_bf16(s, clamp_scale, inv_clamp)
                    : f32_para_bf16(s);
            }
        }
    }
}

/**
 * @brief Fase 2 do Split-K BF16 com afinidade XCD-8 e suporte fundido a `clamped_relu2` (`aplicar_relu2`).
 *
 * @param parciais Buffer parcial `[M, split_k, N]` FP32 gerado pela Fase 1.
 * @param C_out Saída final `[M, N]` BF16.
 * @param M Número de tokens (`1..32`).
 * @param N Número de colunas (`N >= 1`).
 * @param split_k Fatias de `K` a somar (`2..8`).
 * @param aplicar_relu2 `1` para aplicar `clamped_relu2(clamp_scale)` antes de gravar BF16.
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @llmdoc Soma determinística na ordem `sp = 0..split_k-1`; `0 B` LDS, `<= 16` VGPRs, `0` spill, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_sk_fase2_relu2(
    const float* __restrict__ parciais,
    uint16_t* __restrict__ C_out,
    int M,
    int N,
    int split_k,
    int aplicar_relu2,
    float clamp_scale
) {
    const int blk_n = static_cast<int>(m5_gemm_swizzle_xcd8(blockIdx.x, gridDim.x));
    const int tid   = static_cast<int>(threadIdx.x);
    const int col   = blk_n * 64 + (tid & 63);
    const int tok   = static_cast<int>(blockIdx.y) * 4 + (tid >> 6);
    if (tok >= M || col >= N) return;

    const float* base = parciais + static_cast<int64_t>(tok) * split_k * N + col;
    float s = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        s += base[static_cast<int64_t>(sp) * N];
    }
    C_out[static_cast<int64_t>(tok) * N + col] = aplicar_relu2
        ? ativacao_clamped_relu2_bf16(s, clamp_scale, 1.0f / clamp_scale)
        : f32_para_bf16(s);
}

/**
 * @brief Fase 1 da GEMM BF16 fundida `gate + moe_down` (`N = 2048, K = 5632, BN = 16 * NT, Split-K = 4` -> `512` CTAs em `NT=1`) com cachelines `128 B`.
 *
 * Divide os `22` ladrilhos de `K = 256` BF16 em `4` fatias (`5, 6, 5, 6` ladrilhos de `256` BF16), reduzindo as
 * barreiras de `11` para `5..6` por CTA, mantendo `2` CTAs/CU (`8` waves/CU em `NT = 1`, `128 * 4 = 512` CTAs) e
 * carregando `W` em cachelines cheias de `128 B` (`r_sub = lane >> 3`, `c_u4 = lane & 7`) através de `lds_w_priv` wave-privado sem `__syncthreads()`.
 *
 * @tparam NT Blocos de 16 linhas de `W` por CTA (`1` -> `BN = 16`, `512` CTAs; `2` -> `BN = 32`, `256` CTAs).
 * @tparam BM Capacidade máxima de tokens (`16` ou `32`).
 * @param x_bf16 Ativações `[M, 5632]` BF16.
 * @param w_gd_bf16 Pesos fundidos `[2048, 5632]` BF16 (`0..511` = `gate`, `512..2047` = `moe_down`).
 * @param splitk_parc_f32 Buffer parcial `[M, 4, 2048]` FP32.
 * @param M Número de tokens (`1 <= M <= BM`).
 * @llmdoc `24,0 KiB` (`BM=16`) ou `40,0 KiB` (`BM=32`) de LDS (`Occ = 4`), `128 * 4 = 512` CTAs (`2,0` CTAs/CU nos 256 CUs).
 */
template <int NT, int BM>
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_gate_down_fast_fase1_nt(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_gd_bf16,
    float* __restrict__ splitk_parc_f32,
    int M
) {
    static_assert(NT == 1 || NT == 2, "NT deve ser 1 ou 2");
    static_assert(BM == 16 || BM == 32, "BM deve ser 16 ou 32");
    constexpr int kBN    = NT * 16;
    constexpr int kBlksM = BM / 16;
    constexpr int kXPorT = BM / 8;
    constexpr int kKU4   = kDimOcultaM5 >> 3; // 704
    constexpr int kTiles = kDimOcultaM5 >> 8; // 22

    const uint32_t nb_grid = gridDim.x; // 64
    const uint32_t sk_grid = gridDim.y; // 4
    const uint32_t wg_lin  = blockIdx.y * nb_grid + blockIdx.x;
    const uint32_t swz     = m5_gemm_swizzle_xcd8(wg_lin, nb_grid * sk_grid);
    const int n_blk        = static_cast<int>(swz / sk_grid);
    const int sp           = static_cast<int>(swz % sk_grid);
    const int n0           = n_blk * kBN;

    const int t_ini = (sp * kTiles) / kGemmFastGateDownSK;
    const int t_fim = ((sp + 1) * kTiles) / kGemmFastGateDownSK;

    const int tid        = static_cast<int>(threadIdx.x);
    const int wid        = tid >> 6;
    const int lane       = tid & 63;
    const int idx        = lane & 15;
    const int g          = lane >> 4;
    const int x_row_base = tid >> 5;
    const int x_col      = tid & 31;
    const int r_sub      = lane >> 3;
    const int c_u4       = lane & 7;
    const int w_sw       = c_u4 ^ r_sub;
    const int rd_b0      = g ^ (idx & 7);
    const int rd_b1      = (4 + g) ^ (idx & 7);
    const int x_k0       = (wid * 8 + g) ^ idx;
    const int x_k1       = (wid * 8 + 4 + g) ^ idx;

    const uint4* x_base = reinterpret_cast<const uint4*>(x_bf16) + x_col;
    const uint4* w_base = reinterpret_cast<const uint4*>(w_gd_bf16) + (wid * 8 + c_u4);

    int64_t w_off0[NT];
    int64_t w_off1[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int r0 = n0 + nt * 16 + r_sub;
        w_off0[nt] = static_cast<int64_t>(r0) * kKU4;
        w_off1[nt] = static_cast<int64_t>(r0 + 8) * kKU4;
    }

    int64_t x_off[kXPorT];
    #pragma unroll
    for (int q = 0; q < kXPorT; ++q) {
        const int tok = x_row_base + q * 8;
        const int s_tok = (tok < M) ? tok : 0;
        x_off[q] = static_cast<int64_t>(s_tok) * kKU4;
    }

    __shared__ union {
        U4Pod x[2][BM][32];
        float red[NT][4][BM][16];
    } lds;
    __shared__ U4Pod lds_w_priv[4][16][8];

    uint4 px[kXPorT];
    uint4 pw[NT][2];

    auto emitir_x = [&](int t) __attribute__((always_inline)) {
        const int64_t t_off = static_cast<int64_t>(t) * 32;
        #pragma unroll
        for (int q = 0; q < kXPorT; ++q) {
            px[q] = x_base[x_off[q] + t_off];
        }
    };
    auto gravar_x = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int q = 0; q < kXPorT; ++q) {
            const int r = x_row_base + q * 8;
            lds.x[buf][r][x_col ^ (r & 15)] = u4_para_pod(px[q]);
        }
    };

    emitir_x(t_ini);
    __builtin_amdgcn_sched_barrier(0);
    {
        const int64_t t_off = static_cast<int64_t>(t_ini) * 32;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            pw[nt][0] = carregar_u4_nt(w_base + w_off0[nt] + t_off);
            pw[nt][1] = carregar_u4_nt(w_base + w_off1[nt] + t_off);
        }
    }
    gravar_x(0);
    __syncthreads();

    F32x4 acc[NT][kBlksM];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int h = 0; h < kBlksM; ++h) {
            acc[nt][h] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    int cur = 0;
    const int t_last = t_fim - 1;
    #pragma unroll 1
    for (int t = t_ini; t < t_last; ++t) {
        const int nxt = cur ^ 1;
        const int64_t t_nxt_off = static_cast<int64_t>(t + 1) * 32;

        emitir_x(t + 1);
        __builtin_amdgcn_sched_barrier(0);

        uint4 a0[kBlksM];
        uint4 a1[kBlksM];
        #pragma unroll
        for (int h = 0; h < kBlksM; ++h) {
            const int r_a = h * 16 + idx;
            a0[h] = pod_para_u4(lds.x[cur][r_a][x_k0]);
            a1[h] = pod_para_u4(lds.x[cur][r_a][x_k1]);
        }

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            lds_w_priv[wid][r_sub][w_sw]     = u4_para_pod(pw[nt][0]);
            lds_w_priv[wid][r_sub + 8][w_sw] = u4_para_pod(pw[nt][1]);
            __builtin_amdgcn_wave_barrier();
            const uint4 b0 = pod_para_u4(lds_w_priv[wid][idx][rd_b0]);
            const uint4 b1 = pod_para_u4(lds_w_priv[wid][idx][rd_b1]);
            __builtin_amdgcn_wave_barrier();

            pw[nt][0] = carregar_u4_nt(w_base + w_off0[nt] + t_nxt_off);
            pw[nt][1] = carregar_u4_nt(w_base + w_off1[nt] + t_nxt_off);

            #pragma unroll
            for (int h = 0; h < kBlksM; ++h) {
                acc[nt][h] = mfma_f32_16x16x32_bf16_cdna4(a0[h], b0, acc[nt][h]);
                acc[nt][h] = mfma_f32_16x16x32_bf16_cdna4(a1[h], b1, acc[nt][h]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        gravar_x(nxt);
        cur = nxt;
        __syncthreads();
    }

    {
        uint4 a0[kBlksM];
        uint4 a1[kBlksM];
        #pragma unroll
        for (int h = 0; h < kBlksM; ++h) {
            const int r_a = h * 16 + idx;
            a0[h] = pod_para_u4(lds.x[cur][r_a][x_k0]);
            a1[h] = pod_para_u4(lds.x[cur][r_a][x_k1]);
        }
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            lds_w_priv[wid][r_sub][w_sw]     = u4_para_pod(pw[nt][0]);
            lds_w_priv[wid][r_sub + 8][w_sw] = u4_para_pod(pw[nt][1]);
            __builtin_amdgcn_wave_barrier();
            const uint4 b0 = pod_para_u4(lds_w_priv[wid][idx][rd_b0]);
            const uint4 b1 = pod_para_u4(lds_w_priv[wid][idx][rd_b1]);
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int h = 0; h < kBlksM; ++h) {
                acc[nt][h] = mfma_f32_16x16x32_bf16_cdna4(a0[h], b0, acc[nt][h]);
                acc[nt][h] = mfma_f32_16x16x32_bf16_cdna4(a1[h], b1, acc[nt][h]);
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int h = 0; h < kBlksM; ++h) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.red[nt][wid][h * 16 + g * 4 + i][idx] = acc[nt][h][i];
            }
        }
    }
    __syncthreads();

    const int v       = tid % kBN;
    const int col     = n0 + v;
    const int nt_out  = v >> 4;
    const int col_sub = v & 15;
    constexpr int kPassoM  = 256 / kBN;
    constexpr int kVoltasM = BM / kPassoM;

    #pragma unroll
    for (int q = 0; q < kVoltasM; ++q) {
        const int m = (tid / kBN) + q * kPassoM;
        if (m < M) {
            const auto& r = lds.red[nt_out];
            const float val = (r[0][m][col_sub] + r[2][m][col_sub]) + (r[1][m][col_sub] + r[3][m][col_sub]);
            splitk_parc_f32[(static_cast<int64_t>(m) * kGemmFastGateDownSK + sp) * kGemmFastGateDownN + col] = val;
        }
    }
}

/**
 * @brief Fase 2 da GEMM BF16 `gate + moe_down` (`Split-K = 4`) com afinidade XCD-8 alinhada à Fase 1.
 *
 * @param splitk_parc_f32 Buffer parcial `[M, 4, 2048]` FP32.
 * @param logits_f32 Saída do roteador `[M, 512]` FP32.
 * @param z_bf16 Saída latente MoE `[M, 1536]` BF16.
 * @param M Número de tokens (`1..32`).
 * @llmdoc Redução binária determinística `(p0 + p2) + (p1 + p3)` com 100% L2 hit local por XCD.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_gate_down_fast_fase2_nt(
    const float* __restrict__ splitk_parc_f32,
    float* __restrict__ logits_f32,
    uint16_t* __restrict__ z_bf16,
    int M
) {
    const int blk_n = static_cast<int>(m5_gemm_swizzle_xcd8(blockIdx.x, gridDim.x)); // 0..31
    const int tid   = static_cast<int>(threadIdx.x);
    const int col   = blk_n * 64 + (tid & 63);
    const int tok   = static_cast<int>(blockIdx.y) * 4 + (tid >> 6);
    if (tok >= M || col >= kGemmFastGateDownN) return;

    const float* base = splitk_parc_f32 + static_cast<int64_t>(tok) * (kGemmFastGateDownSK * kGemmFastGateDownN) + col;
    const float p0 = base[0 * kGemmFastGateDownN];
    const float p1 = base[1 * kGemmFastGateDownN];
    const float p2 = base[2 * kGemmFastGateDownN];
    const float p3 = base[3 * kGemmFastGateDownN];
    const float s  = (p0 + p2) + (p1 + p3);

    if (col < kNumEspMoeM5) {
        logits_f32[static_cast<int64_t>(tok) * kNumEspMoeM5 + col] = s;
    } else {
        z_bf16[static_cast<int64_t>(tok) * kLatenteMoeM5 + (col - kNumEspMoeM5)] = f32_para_bf16(s);
    }
}

/**
 * @brief Despachante interno que seleciona `NT in {4, 2, 1}` (`BN in {64, 32, 16}`) e `BM in {16, 32}` sem cauda ruim.
 *
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C_out Destino BF16 (`split_k == 1`) ou parciais FP32 (`split_k > 1`).
 * @param M Número de tokens (`1..32`).
 * @param N Número de linhas de `W`.
 * @param K Dimensão interna (múltiplo de `256`).
 * @param split_k Fatias de `K` (`1..8`).
 * @param aplicar_relu2 `1` para aplicar `clamped_relu2` quando `split_k == 1`.
 * @param clamp_scale Escala `16.0f`.
 * @param st Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` convertido para `int` (`0` = sucesso).
 * @llmdoc Prioriza `BN = 64` quando a grade tem `>= 448` CTAs (ou `>= 224` sem tail wave ruim), recuando para `BN = 32` ou `16`.
 */
static inline int m5_lancar_gemm_bf16_fast_impl(
    const void* X,
    const void* W,
    void* C_out,
    int M,
    int N,
    int K,
    int split_k,
    int aplicar_relu2,
    float clamp_scale,
    hipStream_t st
) {
    // Para split_k == 1: em M <= 16 (onde KT=2 unrolla 512 BF16/barreira), K <= 2560 curto ou N > 24576
    // (onde 1.930 CTAs de BN=16 suavizam a cauda em 8/7 vs 4/3 CTAs/CU de BN=32), reutiliza m5_lancar_gemm_bf16
    // (mesma árvore (r0+r2)+(r1+r3) -> 0-ULP bit-idêntico!). Em M > 16 com 16384 <= N <= 24576 (ex.: dense_w1 N=22528),
    // despacha kernel_m5_gemm_bf16_fast_nt<1, 2, 32> (BN=32, 704 CTAs, 1 barreira/K=256).
    if (split_k == 1 && (M <= 16 || N < 16384 || N > 24576 || K <= 2560)) {
        return m5_lancar_gemm_bf16(X, W, C_out, M, N, K, 1, aplicar_relu2, clamp_scale, st);
    }

    const int ctas_bn64 = ((N + 63) / 64) * split_k;
    const int ctas_bn32 = ((N + 31) / 32) * split_k;

    auto disparar = [&](auto kernel, int bn, unsigned int nthreads) -> int {
        const unsigned int gx = static_cast<unsigned int>((N + bn - 1) / bn);
        const unsigned int gy = static_cast<unsigned int>(split_k);
        hipLaunchKernelGGL(
            kernel, dim3(gx, gy), dim3(nthreads), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W),
            C_out, M, N, K, split_k, aplicar_relu2, clamp_scale
        );
        return static_cast<int>(hipGetLastError());
    };

    // Na MI350X (256 CUs x 16 waves/CU = 4.096 slots de wave):
    // - BN=64 (512t = 8 waves/CTA -> 512 slots de CTA): em split_k==1 exige >= 512 CTAs (onda cheia sem CUs a 50%);
    //   em split_k > 1 aceita >= 416 CTAs sem cauda curta modulo 512.
    // - BN=32 (256t = 4 waves/CTA -> 1.024 slots de CTA): exige >= 448 CTAs sem cauda curta modulo 1.024.
    // - BN=16 (256t = 4 waves/CTA): maximiza waves ativas (>= 8 waves/CU) para matrizes menores.
    const bool usar_bn64 = (ctas_bn64 >= 512)
        ? (((ctas_bn64 & 511) == 0) || ((ctas_bn64 & 511) >= 256))
        : (split_k > 1 && ctas_bn64 >= 416);
    const bool usar_bn32 = !usar_bn64 && (ctas_bn32 >= 448) && (((ctas_bn32 & 1023) == 0) || ((ctas_bn32 & 1023) >= 352));

    if (M <= 16) {
        if (usar_bn64) return disparar(kernel_m5_gemm_bf16_fast_nt<2, 2, 16>, 64, 512u);
        if (usar_bn32) return disparar(kernel_m5_gemm_bf16_fast_nt<1, 2, 16>, 32, 256u);
        return disparar(kernel_m5_gemm_bf16_fast_nt<1, 1, 16>, 16, 256u);
    }
    if (usar_bn64) return disparar(kernel_m5_gemm_bf16_fast_nt<2, 2, 32>, 64, 512u);
    if (usar_bn32) return disparar(kernel_m5_gemm_bf16_fast_nt<1, 2, 32>, 32, 256u);
    return disparar(kernel_m5_gemm_bf16_fast_nt<1, 1, 32>, 16, 256u);
}

} // namespace

/**
 * @brief Lança GEMM BF16 rápida (`1 <= M <= 16`, `split_k == 1`) com cachelines `128 B` NT e suporte opcional a `clamped_relu2`.
 *
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C_out Saída `[M, N]` BF16.
 * @param M Número de tokens (`0..16`).
 * @param N Linhas de `W` (`>= 0`).
 * @param K Dimensão interna (múltiplo positivo de `256`).
 * @param aplicar_relu2 `1` para aplicar `clamped_relu2(clamp_scale)`.
 * @param clamp_scale Escala de saturação tanh (`> 0.0f` quando `aplicar_relu2 != 0`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return `0` em sucesso ou trabalho vazio (`M == 0 || N == 0`), `-1` em argumento inválido, ou código `hipError_t`.
 * @llmdoc `0-ULP` bit-idêntico a `mk_m5_gemm_bf16_mfma_m16_nt`, `Occ = 4`, HIP-Graph-safe.
 */
extern "C" int mk_m5_gemm_bf16_fast_m16_nt(
    const void* X,
    const void* W,
    void* C_out,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale,
    void* stream
) {
    if (M < 0 || M > 16 || N < 0 || K <= 0 || (K & 255) != 0) return -1;
    if (aplicar_relu2 && !(clamp_scale > 0.0f)) return -1;
    if (M == 0 || N == 0) return 0;
    if (!X || !W || !C_out) return -1;
    return m5_lancar_gemm_bf16_fast_impl(
        X, W, C_out, M, N, K, 1, aplicar_relu2, clamp_scale, reinterpret_cast<hipStream_t>(stream)
    );
}

/**
 * @brief Lança GEMM BF16 rápida Split-K em 2 fases (`1 <= M <= 16`) com cachelines `128 B` NT e suporte a `clamped_relu2` na Fase 2.
 *
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param parciais Scratch parcial `[M, split_k, N]` FP32.
 * @param C_out Saída `[M, N]` BF16.
 * @param M Número de tokens (`0..16`).
 * @param N Linhas de `W` (`>= 0`).
 * @param K Dimensão interna (múltiplo positivo de `256`, com `K / 256 >= split_k`).
 * @param split_k Fatias de `K` (`2..8`).
 * @param aplicar_relu2 `1` para fundir `clamped_relu2(clamp_scale)` na Fase 2.
 * @param clamp_scale Escala de saturação tanh (`> 0.0f` quando `aplicar_relu2 != 0`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return `0` em sucesso ou trabalho vazio, `-1` em argumento inválido, ou código `hipError_t`.
 * @llmdoc `0-ULP` bit-idêntico a `mk_m5_gemm_bf16_mfma_m16_sk_nt` (quando `aplicar_relu2 == 0`), saturando os 256 CUs.
 */
extern "C" int mk_m5_gemm_bf16_fast_m16_sk_nt(
    const void* X,
    const void* W,
    void* parciais,
    void* C_out,
    int M,
    int N,
    int K,
    int split_k,
    int aplicar_relu2,
    float clamp_scale,
    void* stream
) {
    if (M < 0 || M > 16 || N < 0 || K <= 0 || (K & 255) != 0 || split_k < 2 || split_k > 8) return -1;
    if ((K >> 8) < split_k) return -1;
    if (aplicar_relu2 && !(clamp_scale > 0.0f)) return -1;
    if (M == 0 || N == 0) return 0;
    if (!X || !W || !parciais || !C_out) return -1;

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const int err = m5_lancar_gemm_bf16_fast_impl(X, W, parciais, M, N, K, split_k, 0, 0.0f, st);
    if (err != 0) return err;

    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_sk_fase2_relu2,
        dim3(static_cast<unsigned int>((N + 63) / 64), static_cast<unsigned int>((M + 3) / 4)),
        dim3(256), 0, st,
        static_cast<const float*>(parciais),
        static_cast<uint16_t*>(C_out),
        M, N, split_k, aplicar_relu2, clamp_scale
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança GEMM BF16 rápida (`1 <= M <= 32`, `split_k == 1`) com cachelines `128 B` NT e suporte opcional a `clamped_relu2`.
 *
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C_out Saída `[M, N]` BF16.
 * @param M Número de tokens (`0..32`; despacha `BM=16` quando `M <= 16` e `BM=32` quando `17 <= M <= 32`).
 * @param N Linhas de `W` (`>= 0`).
 * @param K Dimensão interna (múltiplo positivo de `256`).
 * @param aplicar_relu2 `1` para aplicar `clamped_relu2(clamp_scale)`.
 * @param clamp_scale Escala de saturação tanh (`> 0.0f` quando `aplicar_relu2 != 0`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return `0` em sucesso ou trabalho vazio, `-1` em argumento inválido, ou código `hipError_t`.
 * @llmdoc `0-ULP` bit-idêntico a `mk_m5_gemm_bf16_mfma_m32_nt`, eliminando `<1, 1, 32>` com `BN=32/64` e `Occ = 4`.
 */
extern "C" int mk_m5_gemm_bf16_fast_m32_nt(
    const void* X,
    const void* W,
    void* C_out,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale,
    void* stream
) {
    if (M < 0 || M > 32 || N < 0 || K <= 0 || (K & 255) != 0) return -1;
    if (aplicar_relu2 && !(clamp_scale > 0.0f)) return -1;
    if (M == 0 || N == 0) return 0;
    if (!X || !W || !C_out) return -1;
    return m5_lancar_gemm_bf16_fast_impl(
        X, W, C_out, M, N, K, 1, aplicar_relu2, clamp_scale, reinterpret_cast<hipStream_t>(stream)
    );
}

/**
 * @brief Lança GEMM BF16 rápida Split-K em 2 fases (`1 <= M <= 32`) com cachelines `128 B` NT e suporte a `clamped_relu2` na Fase 2.
 *
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param parciais Scratch parcial `[M, split_k, N]` FP32.
 * @param C_out Saída `[M, N]` BF16.
 * @param M Número de tokens (`0..32`; despacha `BM=16` quando `M <= 16` e `BM=32` quando `17 <= M <= 32`).
 * @param N Linhas de `W` (`>= 0`).
 * @param K Dimensão interna (múltiplo positivo de `256`, com `K / 256 >= split_k`).
 * @param split_k Fatias de `K` (`2..8`).
 * @param aplicar_relu2 `1` para fundir `clamped_relu2(clamp_scale)` na Fase 2.
 * @param clamp_scale Escala de saturação tanh (`> 0.0f` quando `aplicar_relu2 != 0`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return `0` em sucesso ou trabalho vazio, `-1` em argumento inválido, ou código `hipError_t`.
 * @llmdoc `0-ULP` bit-idêntico a `mk_m5_gemm_bf16_mfma_m32_sk_nt` (quando `aplicar_relu2 == 0`), `Occ = 4`, L2 hit por XCD.
 */
extern "C" int mk_m5_gemm_bf16_fast_m32_sk_nt(
    const void* X,
    const void* W,
    void* parciais,
    void* C_out,
    int M,
    int N,
    int K,
    int split_k,
    int aplicar_relu2,
    float clamp_scale,
    void* stream
) {
    if (M < 0 || M > 32 || N < 0 || K <= 0 || (K & 255) != 0 || split_k < 2 || split_k > 8) return -1;
    if ((K >> 8) < split_k) return -1;
    if (aplicar_relu2 && !(clamp_scale > 0.0f)) return -1;
    if (M == 0 || N == 0) return 0;
    if (!X || !W || !parciais || !C_out) return -1;

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const int err = m5_lancar_gemm_bf16_fast_impl(X, W, parciais, M, N, K, split_k, 0, 0.0f, st);
    if (err != 0) return err;

    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_sk_fase2_relu2,
        dim3(static_cast<unsigned int>((N + 63) / 64), static_cast<unsigned int>((M + 3) / 4)),
        dim3(256), 0, st,
        static_cast<const float*>(parciais),
        static_cast<uint16_t*>(C_out),
        M, N, split_k, aplicar_relu2, clamp_scale
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança a projeção fundida `gate + moe_down` (`N = 2048, K = 5632, BN = 16, Split-K = 4` = `512` CTAs) com cachelines `128 B`.
 *
 * @param x_bf16 Ativações `[M, 5632]` BF16.
 * @param w_gd_bf16 Pesos fundidos `[2048, 5632]` BF16 (`0..511` = `gate`, `512..2047` = `moe_down`).
 * @param splitk_parc_f32 Scratch parcial `[M, 4, 2048]` FP32.
 * @param logits_f32 Saída do roteador `[M, 512]` FP32.
 * @param z_bf16 Saída latente MoE `[M, 1536]` BF16.
 * @param M Número de tokens (`0..32`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return `0` em sucesso ou `M == 0`, `-1` se parâmetros/ponteiros inválidos, ou código `hipError_t`.
 * @llmdoc Satura os 256 CUs com `128 * 4 = 512` CTAs (`2,0` CTAs/CU = `8` waves/CU), cachelines `128 B` NT e `lds_w_priv` sem barreiras extras.
 */
extern "C" int mk_m5_gemm_bf16_gate_down_fast_nt(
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
    if (M <= 16) {
        hipLaunchKernelGGL(
            (kernel_m5_gemm_bf16_gate_down_fast_fase1_nt<1, 16>),
            dim3(kGemmFastGateDownN / 16, kGemmFastGateDownSK), dim3(256), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint16_t*>(w_gd_bf16),
            static_cast<float*>(splitk_parc_f32),
            M
        );
    } else {
        hipLaunchKernelGGL(
            (kernel_m5_gemm_bf16_gate_down_fast_fase1_nt<1, 32>),
            dim3(kGemmFastGateDownN / 16, kGemmFastGateDownSK), dim3(256), 0, st,
            static_cast<const uint16_t*>(x_bf16),
            static_cast<const uint16_t*>(w_gd_bf16),
            static_cast<float*>(splitk_parc_f32),
            M
        );
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_gate_down_fast_fase2_nt,
        dim3(kGemmFastGateDownN / 64, static_cast<unsigned int>((M + 3) / 4)), dim3(256), 0, st,
        static_cast<const float*>(splitk_parc_f32),
        static_cast<float*>(logits_f32),
        static_cast<uint16_t*>(z_bf16),
        M
    );
    return static_cast<int>(hipGetLastError());
}
