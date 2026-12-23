#pragma once
/**
 * @file mistral5_moe_persist.cuh
 * @brief Kernels persistentes `BN=64` CDNA4 (`gfx950` / MI350X) para MoE Latente MXFP4 (`M=1..16` e `M=1..32`) sem CTAs mortos.
 *
 * Responsabilidades:
 * - Eliminar 100% dos CTAs mortos (`u >= d_n_unicos[0]`, que chegavam a 53% em `M=16` e 65% em `M=32`) via grade
 *   persistente calibrada para 256 CUs (MI350X) lendo `nu = d_n_unicos[0]` uma única vez por CTA.
 * - Reduzir em 4× as leituras redundantes de `h_inter [M, 10, 7168]` em `W2` elevando `BN` de `16 -> 64`
 *   (`96 -> 24` tiles/especialista, 4 waves × 16 saídas, zero redução cross-wave `lds_red`).
 * - Elevar `W1` para `BN=64` (`224 -> 112` tiles/especialista, 4 waves compartilhando `z_bf16` em LDS).
 * - Manter precisão 100% lossless (`<= 1 ULP` BF16, sem quantização de ativações para FP8 no decode), usando
 *   dequantização MXFP4->BF16 em registrador (`v_cvt_scalef32_pk_bf16_fp4`) + `__builtin_amdgcn_mfma_f32_16x16x32_bf16`
 *   e cargas non-temporal (`carregar_u4_nt`) para blindar o MALL de 256 MiB.
 * - Fornecer helpers inline de lançamento (`lancar_moe_m16_persist_mxfp4_bf16` e `lancar_moe_m32_persist_mxfp4_bf16`)
 *   100% HIP-Graph-safe com dimensionamento automático de grade para `M=1..32`.
 *
 * Restrições ELF/ISA CDNA4 (`gfx950`) respeitadas em todos os kernels:
 * - `__launch_bounds__(256, 4)` (4 waves/CTA, `Occ=4` = 16 waves/CU).
 * - `0` `private_segment_fixed_size`, `0` spill VGPR/SGPR, `0` AGPR, `0` `ds_bpermute`, `<= 96` VGPRs.
 * - Barreira dupla segura entre iterações `job` do laço persistente e zeramento/isolamento total de `lds_a`
 *   para impedir vazamento de estado entre especialistas consecutivos no mesmo CTA.
 *
 * Dependências esperadas do arquivo hospedeiro (`mistral5_kernels.hip`):
 * - `kOcultoMoeM5`, `kLatenteMoeM5`, `kTopKMoeM5`, `kNumEspMoeM5`, `F32x4`, `U4Pod`, `u4_para_pod`, `pod_para_u4`,
 *   `carregar_u4_nt`, `e8m0_para_f32`, `cvt_fp4_par_para_bf16x2`, `mfma_f32_16x16x32_bf16_cdna4`,
 *   `ativacao_clamped_relu2_bf16`.
 *
 * @package kernels.gfx950.mistral5_moe_persist
 * @llmdoc Cabeçalho HIP dedicado aos 4 kernels persistentes `BN=64` do MoE Latente MXFP4 (`M=1..16` e `M=1..32`)
 *         incluído por `mistral5_kernels.hip` dentro do namespace interno de kernels CDNA4.
 */

static constexpr int kMoePersistBN       = 64;
static constexpr int kMoePersistTilesW1  = kOcultoMoeM5 / kMoePersistBN;   // 7168 / 64 = 112
static constexpr int kMoePersistTilesW2  = kLatenteMoeM5 / kMoePersistBN;  // 1536 / 64 = 24
static constexpr int kMoePersistBlksW1   = kLatenteMoeM5 / 32;             // 1536 / 32 = 48 blocos MX
static constexpr int kMoePersistBlksW2   = kOcultoMoeM5 / 32;              // 7168 / 32 = 224 blocos MX

/**
 * @brief Dequantiza 1 palavra de 32 bits (8 pesos MXFP4 E2M1) para 8 valores BF16 empacotados em `uint4`.
 *
 * @param wv Palavra `uint32_t` contendo 4 pares E2M1 consecutivos.
 * @param su8 Escala E8M0 do bloco de 32 elementos.
 * @return Vetor `uint4` com 8 valores BF16 prontos para `mfma_f32_16x16x32_bf16_cdna4`.
 * @llmdoc Usa `e8m0_para_f32` + 4x `cvt_fp4_par_para_bf16x2` (`v_cvt_scalef32_pk_bf16_fp4`) em registradores,
 *         sem acesso à memória privada e sem perda de precisão nas ativações.
 */
__device__ __forceinline__ uint4 deq_mxfp4_dword_bf16x8(uint32_t wv, uint8_t su8) {
    const float sc = e8m0_para_f32(su8);
    const uint32_t wv_hi = wv >> 16;
    return make_uint4(
        cvt_fp4_par_para_bf16x2<false>(wv,    sc),
        cvt_fp4_par_para_bf16x2<true>(wv,     sc),
        cvt_fp4_par_para_bf16x2<false>(wv_hi, sc),
        cvt_fp4_par_para_bf16x2<true>(wv_hi,  sc)
    );
}

/**
 * @brief Kernel persistente `BN=64` para MoE W1 + Clamped Squared-ReLU (`1 <= M <= 16`) com zero CTAs mortos.
 *
 * Cada CTA possui 256 threads (4 waves × 16 saídas = `BN=64`, `112` tiles/especialista) e percorre
 * `total_jobs = d_n_unicos[0] * 112` em laço persistente (`job = blockIdx.x; job < total_jobs; job += gridDim.x`).
 * Em cada passo de `K_step = 256` BF16 (`8` blocos MX = `128 B/linha`, apenas `6` iterações sobre `K=1536`),
 * os pesos `w1_u8`/`s1_u8` são trazidos em linhas de 64B 100% coalescidas via `carregar_u4_nt` com prefetch de
 * registradores, enquanto `z_bf16` (até 16 tokens) é carregado 1 única vez em LDS para as 4 waves.
 *
 * Layout de LDS (`17,792 B` = `17.38 KiB` -> `Occ=4` garantido em 160 KiB/CU):
 * - `lds_w[64][34]` (`uint32_t`, `8,704 B`): passo `34` (`34 mod 32 = 2`) garante 0 conflitos de banco em leitura.
 * - `lds_s[64][2]`  (`uint32_t`, `512 B`): 8 escalas E8M0 empacotadas por linha.
 * - `lds_a[16][33]` (`U4Pod`, `8,448 B`): 16 tokens × 32 `uint4` (passo `33` -> 0 conflitos de banco).
 * - `lds_tk[16]` + `lds_tok[16]` (`128 B`): índices de saída e de token do especialista atual.
 *
 * @param z_bf16 Entrada latente `[M, 1536]` BF16.
 * @param uniq_eid Especialistas únicos ativos `[M * 10]` int32.
 * @param uniq_cnt Contagem de tokens por especialista `[M * 10]` int32 (`1..16`).
 * @param uniq_tks Índices planos `tk = tok*10 + k` `[M * 10, 16]` int32.
 * @param d_n_unicos Total real de especialistas únicos `[1]` int32.
 * @param w1_u8 Pesos empacotados `[512, 7168, 768]` uint8 (MXFP4 E2M1).
 * @param s1_u8 Escalas E8M0 `[512, 7168, 48]` uint8.
 * @param h_out Saída ativada `[M, 10, 7168]` BF16 (`clamped_relu2`).
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @llmdoc 100% lossless (`<= 1 ULP` BF16, mesma ordem MFMA de `kernel_m5_moe_m16_w1_mxfp4_bf16`), zero CTAs mortos,
 *         zero `private_seg`, zero `ds_bpermute`, zero AGPR, HIP-Graph-safe.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_m16_w1_persist_mxfp4_bf16(
    const uint16_t* __restrict__ z_bf16,
    const int32_t* __restrict__ uniq_eid,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_tks,
    const int32_t* __restrict__ d_n_unicos,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ s1_u8,
    uint16_t* __restrict__ h_out,
    float clamp_scale
) {
    const int nu = d_n_unicos[0];
    if (nu <= 0) return;

    const uint32_t total_jobs = static_cast<uint32_t>(nu) * static_cast<uint32_t>(kMoePersistTilesW1);
    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int wid      = tid >> 6;                      // 0..3
    const int lane     = tid & 63;
    const int idx      = lane & 15;                     // 0..15
    const int g        = lane >> 4;                     // 0..3
    const int load_row = tid >> 2;                      // 0..63 (64 linhas N)
    const int load_blk = tid & 3;                       // 0..3 (4 threads = 64 B = 1 linha de cache)
    const int a_row    = tid >> 4;                      // 0..15 (16 tokens)
    const int a_col    = tid & 15;                      // 0..15 (16 uint4 = 256 B)
    const int my_w_row = wid * 16 + idx;
    const float inv_clamp = 1.0f / clamp_scale;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    __shared__ uint32_t lds_w[64][34]; // 8704 B (8 blocos MX = 32 dwords/linha, passo 34 -> 0 conflitos na leitura)
    __shared__ uint32_t lds_s[64][2];  //  512 B (8 escalas E8M0 em 2 uint32 por linha)
    __shared__ U4Pod    lds_a[16][33]; // 8448 B (16 tokens x 256 BF16 = 32 uint4, passo 33 -> 0 conflitos)
    __shared__ int32_t  lds_tk[16];    //   64 B
    __shared__ int32_t  lds_tok[16];   //   64 B (Total = 17792 B = 17.38 KiB -> Occ=4!)

    #pragma unroll 1
    for (uint32_t job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const uint32_t u_u32  = job / static_cast<uint32_t>(kMoePersistTilesW1);
        const uint32_t tn_u32 = job - u_u32 * static_cast<uint32_t>(kMoePersistTilesW1);
        const int u  = static_cast<int>(u_u32);
        const int n0 = static_cast<int>(tn_u32) * kMoePersistBN;

        const int cnt_raw = uniq_cnt[u];
        if (cnt_raw <= 0) continue;
        const int cnt = (cnt_raw > 16) ? 16 : cnt_raw;
        const int eid = uniq_eid[u];
        const int32_t* tks_u = uniq_tks + static_cast<int64_t>(u) * 16;

        if (tid < 16) {
            const int tk = (tid < cnt) ? tks_u[tid] : 0;
            lds_tk[tid]  = tk;
            lds_tok[tid] = tk / kTopKMoeM5;
        }
        __syncthreads();

        const uint4* w_ptr = reinterpret_cast<const uint4*>(
            w1_u8 + (static_cast<int64_t>(eid) * kOcultoMoeM5 + (n0 + load_row)) * 768LL
        );
        const uint32_t* s_ptr = reinterpret_cast<const uint32_t*>(
            s1_u8 + (static_cast<int64_t>(eid) * kOcultoMoeM5 + (n0 + load_row)) * 48LL
        );
        const bool a_val = (a_row < cnt);
        const uint4* z4 = a_val
            ? reinterpret_cast<const uint4*>(z_bf16 + static_cast<int64_t>(lds_tok[a_row]) * kLatenteMoeM5)
            : nullptr;

        F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

        // Prefetch inicial: 8 blocos MX = 128 B/linha de pesos + 256 BF16/token de ativações
        uint4    pw0 = carregar_u4_nt(w_ptr + load_blk);
        uint4    pw1 = carregar_u4_nt(w_ptr + 4 + load_blk);
        uint32_t ps  = (load_blk < 2) ? __builtin_nontemporal_load(s_ptr + load_blk) : 0u;
        uint4    pa0 = a_val ? z4[a_col]      : zero4;
        uint4    pa1 = a_val ? z4[a_col + 16] : zero4;

        #pragma unroll 1
        for (int blk_next = 8; blk_next < kMoePersistBlksW1; blk_next += 8) {
            lds_w[load_row][load_blk * 4 +  0] = pw0.x;
            lds_w[load_row][load_blk * 4 +  1] = pw0.y;
            lds_w[load_row][load_blk * 4 +  2] = pw0.z;
            lds_w[load_row][load_blk * 4 +  3] = pw0.w;
            lds_w[load_row][load_blk * 4 + 16] = pw1.x;
            lds_w[load_row][load_blk * 4 + 17] = pw1.y;
            lds_w[load_row][load_blk * 4 + 18] = pw1.z;
            lds_w[load_row][load_blk * 4 + 19] = pw1.w;
            if (load_blk < 2) {
                lds_s[load_row][load_blk] = ps;
            }
            lds_a[a_row][a_col]      = u4_para_pod(pa0);
            lds_a[a_row][a_col + 16] = u4_para_pod(pa1);
            __syncthreads();

            pw0 = carregar_u4_nt(w_ptr + blk_next + load_blk);
            pw1 = carregar_u4_nt(w_ptr + blk_next + 4 + load_blk);
            ps  = (load_blk < 2) ? __builtin_nontemporal_load(s_ptr + (blk_next >> 2) + load_blk) : 0u;
            pa0 = a_val ? z4[blk_next * 4 + a_col]      : zero4;
            pa1 = a_val ? z4[blk_next * 4 + a_col + 16] : zero4;

            const uint32_t sp0 = lds_s[my_w_row][0];
            const uint32_t sp1 = lds_s[my_w_row][1];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t su8 = static_cast<uint8_t>((sp0 >> (b * 8)) & 0xFFu);
                acc = mfma_f32_16x16x32_bf16_cdna4(
                    pod_para_u4(lds_a[idx][b * 4 + g]),
                    deq_mxfp4_dword_bf16x8(lds_w[my_w_row][b * 4 + g], su8),
                    acc
                );
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t su8 = static_cast<uint8_t>((sp1 >> (b * 8)) & 0xFFu);
                acc = mfma_f32_16x16x32_bf16_cdna4(
                    pod_para_u4(lds_a[idx][(b + 4) * 4 + g]),
                    deq_mxfp4_dword_bf16x8(lds_w[my_w_row][(b + 4) * 4 + g], su8),
                    acc
                );
            }
            __syncthreads();
        }

        // Último bloco MX (40..47)
        lds_w[load_row][load_blk * 4 +  0] = pw0.x;
        lds_w[load_row][load_blk * 4 +  1] = pw0.y;
        lds_w[load_row][load_blk * 4 +  2] = pw0.z;
        lds_w[load_row][load_blk * 4 +  3] = pw0.w;
        lds_w[load_row][load_blk * 4 + 16] = pw1.x;
        lds_w[load_row][load_blk * 4 + 17] = pw1.y;
        lds_w[load_row][load_blk * 4 + 18] = pw1.z;
        lds_w[load_row][load_blk * 4 + 19] = pw1.w;
        if (load_blk < 2) {
            lds_s[load_row][load_blk] = ps;
        }
        lds_a[a_row][a_col]      = u4_para_pod(pa0);
        lds_a[a_row][a_col + 16] = u4_para_pod(pa1);
        __syncthreads();

        const uint32_t sp0 = lds_s[my_w_row][0];
        const uint32_t sp1 = lds_s[my_w_row][1];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t su8 = static_cast<uint8_t>((sp0 >> (b * 8)) & 0xFFu);
            acc = mfma_f32_16x16x32_bf16_cdna4(
                pod_para_u4(lds_a[idx][b * 4 + g]),
                deq_mxfp4_dword_bf16x8(lds_w[my_w_row][b * 4 + g], su8),
                acc
            );
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t su8 = static_cast<uint8_t>((sp1 >> (b * 8)) & 0xFFu);
            acc = mfma_f32_16x16x32_bf16_cdna4(
                pod_para_u4(lds_a[idx][(b + 4) * 4 + g]),
                deq_mxfp4_dword_bf16x8(lds_w[my_w_row][(b + 4) * 4 + g], su8),
                acc
            );
        }

        const int col = n0 + my_w_row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = g * 4 + i;
            if (r < cnt) {
                const int tk_out = lds_tk[r];
                h_out[static_cast<int64_t>(tk_out) * kOcultoMoeM5 + col] =
                    ativacao_clamped_relu2_bf16(acc[i], clamp_scale, inv_clamp);
            }
        }

        // Barreira de proteção antes de reutilizar LDS na próxima iteração persistente
        if (job + gridDim.x < total_jobs) {
            __syncthreads();
        }
    }
}

/**
 * @brief Kernel persistente `BN=64` para MoE W2 (`1 <= M <= 16`) com 4× menos leituras de `h_in` e zero CTAs mortos.
 *
 * Cada CTA possui 256 threads (4 waves × 16 saídas = `BN=64`, apenas `24` tiles/especialista vs `96` antes),
 * eliminando a redução entre waves (`lds_red`) e reduzindo em 4× o tráfego de leitura de `h_in [M, 10, 7168]`.
 * Percorre `K = 7168` (`224` blocos MX) em `28` iterações de `K_step = 256` BF16 (`8` blocos MX = `128 B/linha`)
 * com cargas non-temporal + prefetch de registradores sobreposto às 8 MFMAs por iteração.
 *
 * Layout de LDS (`17,792 B` = `17.38 KiB` -> `Occ=4` garantido em 160 KiB/CU):
 * - `lds_w[64][34]` (`8,704 B`), `lds_s[64][2]` (`512 B`), `lds_a[16][33]` (`8,448 B`),
 *   `lds_tk[16]` (`64 B`), `lds_tw[16]` (`64 B`, cache de `topk_weights`).
 *
 * @param h_in Saída ativada W1 `[M, 10, 7168]` BF16.
 * @param uniq_eid Especialistas únicos ativos `[M * 10]` int32.
 * @param uniq_cnt Contagem de tokens por especialista `[M * 10]` int32 (`1..16`).
 * @param uniq_tks Índices planos `tk = tok*10 + k` `[M * 10, 16]` int32.
 * @param d_n_unicos Total real de especialistas únicos `[1]` int32.
 * @param topk_weights Pesos roteados `[M, 10]` FP32.
 * @param w2_u8 Pesos empacotados `[512, 1536, 3584]` uint8 (MXFP4 E2M1).
 * @param s2_u8 Escalas E8M0 `[512, 1536, 224]` uint8.
 * @param parcial_f32 Saída ponderada `[M, 10, 1536]` FP32 (consumida por `kernel_m5_moe_reduzir10_rmsnorm_bf16`).
 * @llmdoc Paridade `<= 1 ULP` BF16 frente à referência FP32 (contrato D-R28-2), zero `lds_red`, zero CTAs mortos,
 *         zero `private_seg`, zero `ds_bpermute`, zero AGPR, HIP-Graph-safe.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_m16_w2_persist_mxfp4_bf16(
    const uint16_t* __restrict__ h_in,
    const int32_t* __restrict__ uniq_eid,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_tks,
    const int32_t* __restrict__ d_n_unicos,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    float* __restrict__ parcial_f32
) {
    const int nu = d_n_unicos[0];
    if (nu <= 0) return;

    const uint32_t total_jobs = static_cast<uint32_t>(nu) * static_cast<uint32_t>(kMoePersistTilesW2);
    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int wid      = tid >> 6;                      // 0..3
    const int lane     = tid & 63;
    const int idx      = lane & 15;                     // 0..15
    const int g        = lane >> 4;                     // 0..3
    const int load_row = tid >> 2;                      // 0..63
    const int load_blk = tid & 3;                       // 0..3
    const int a_row    = tid >> 4;                      // 0..15
    const int a_col    = tid & 15;                      // 0..15
    const int my_w_row = wid * 16 + idx;
    const uint4 zero4  = make_uint4(0u, 0u, 0u, 0u);

    __shared__ uint32_t lds_w[64][34]; // 8704 B
    __shared__ uint32_t lds_s[64][2];  //  512 B
    __shared__ U4Pod    lds_a[16][33]; // 8448 B
    __shared__ int32_t  lds_tk[16];    //   64 B
    __shared__ float    lds_tw[16];    //   64 B (Total = 17792 B = 17.38 KiB -> Occ=4!)

    #pragma unroll 1
    for (uint32_t job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const uint32_t u_u32  = job / static_cast<uint32_t>(kMoePersistTilesW2);
        const uint32_t tn_u32 = job - u_u32 * static_cast<uint32_t>(kMoePersistTilesW2);
        const int u  = static_cast<int>(u_u32);
        const int n0 = static_cast<int>(tn_u32) * kMoePersistBN;

        const int cnt_raw = uniq_cnt[u];
        if (cnt_raw <= 0) continue;
        const int cnt = (cnt_raw > 16) ? 16 : cnt_raw;
        const int eid = uniq_eid[u];
        const int32_t* tks_u = uniq_tks + static_cast<int64_t>(u) * 16;

        if (tid < 16) {
            const int tk = (tid < cnt) ? tks_u[tid] : 0;
            lds_tk[tid] = tk;
            lds_tw[tid] = (tid < cnt) ? topk_weights[tk] : 0.0f;
        }
        __syncthreads();

        const uint4* w_ptr = reinterpret_cast<const uint4*>(
            w2_u8 + (static_cast<int64_t>(eid) * kLatenteMoeM5 + (n0 + load_row)) * 3584LL
        );
        const uint32_t* s_ptr = reinterpret_cast<const uint32_t*>(
            s2_u8 + (static_cast<int64_t>(eid) * kLatenteMoeM5 + (n0 + load_row)) * 224LL
        );
        const bool a_val = (a_row < cnt);
        const uint4* h4 = a_val
            ? reinterpret_cast<const uint4*>(h_in + static_cast<int64_t>(lds_tk[a_row]) * kOcultoMoeM5)
            : nullptr;

        F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

        uint4    pw0 = carregar_u4_nt(w_ptr + load_blk);
        uint4    pw1 = carregar_u4_nt(w_ptr + 4 + load_blk);
        uint32_t ps  = (load_blk < 2) ? __builtin_nontemporal_load(s_ptr + load_blk) : 0u;
        uint4    pa0 = a_val ? h4[a_col]      : zero4;
        uint4    pa1 = a_val ? h4[a_col + 16] : zero4;

        #pragma unroll 1
        for (int blk_next = 8; blk_next < kMoePersistBlksW2; blk_next += 8) {
            lds_w[load_row][load_blk * 4 +  0] = pw0.x;
            lds_w[load_row][load_blk * 4 +  1] = pw0.y;
            lds_w[load_row][load_blk * 4 +  2] = pw0.z;
            lds_w[load_row][load_blk * 4 +  3] = pw0.w;
            lds_w[load_row][load_blk * 4 + 16] = pw1.x;
            lds_w[load_row][load_blk * 4 + 17] = pw1.y;
            lds_w[load_row][load_blk * 4 + 18] = pw1.z;
            lds_w[load_row][load_blk * 4 + 19] = pw1.w;
            if (load_blk < 2) {
                lds_s[load_row][load_blk] = ps;
            }
            lds_a[a_row][a_col]      = u4_para_pod(pa0);
            lds_a[a_row][a_col + 16] = u4_para_pod(pa1);
            __syncthreads();

            pw0 = carregar_u4_nt(w_ptr + blk_next + load_blk);
            pw1 = carregar_u4_nt(w_ptr + blk_next + 4 + load_blk);
            ps  = (load_blk < 2) ? __builtin_nontemporal_load(s_ptr + (blk_next >> 2) + load_blk) : 0u;
            pa0 = a_val ? h4[blk_next * 4 + a_col]      : zero4;
            pa1 = a_val ? h4[blk_next * 4 + a_col + 16] : zero4;

            const uint32_t sp0 = lds_s[my_w_row][0];
            const uint32_t sp1 = lds_s[my_w_row][1];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t su8 = static_cast<uint8_t>((sp0 >> (b * 8)) & 0xFFu);
                acc = mfma_f32_16x16x32_bf16_cdna4(
                    pod_para_u4(lds_a[idx][b * 4 + g]),
                    deq_mxfp4_dword_bf16x8(lds_w[my_w_row][b * 4 + g], su8),
                    acc
                );
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t su8 = static_cast<uint8_t>((sp1 >> (b * 8)) & 0xFFu);
                acc = mfma_f32_16x16x32_bf16_cdna4(
                    pod_para_u4(lds_a[idx][(b + 4) * 4 + g]),
                    deq_mxfp4_dword_bf16x8(lds_w[my_w_row][(b + 4) * 4 + g], su8),
                    acc
                );
            }
            __syncthreads();
        }

        // Último bloco MX (216..223)
        lds_w[load_row][load_blk * 4 +  0] = pw0.x;
        lds_w[load_row][load_blk * 4 +  1] = pw0.y;
        lds_w[load_row][load_blk * 4 +  2] = pw0.z;
        lds_w[load_row][load_blk * 4 +  3] = pw0.w;
        lds_w[load_row][load_blk * 4 + 16] = pw1.x;
        lds_w[load_row][load_blk * 4 + 17] = pw1.y;
        lds_w[load_row][load_blk * 4 + 18] = pw1.z;
        lds_w[load_row][load_blk * 4 + 19] = pw1.w;
        if (load_blk < 2) {
            lds_s[load_row][load_blk] = ps;
        }
        lds_a[a_row][a_col]      = u4_para_pod(pa0);
        lds_a[a_row][a_col + 16] = u4_para_pod(pa1);
        __syncthreads();

        const uint32_t sp0 = lds_s[my_w_row][0];
        const uint32_t sp1 = lds_s[my_w_row][1];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t su8 = static_cast<uint8_t>((sp0 >> (b * 8)) & 0xFFu);
            acc = mfma_f32_16x16x32_bf16_cdna4(
                pod_para_u4(lds_a[idx][b * 4 + g]),
                deq_mxfp4_dword_bf16x8(lds_w[my_w_row][b * 4 + g], su8),
                acc
            );
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t su8 = static_cast<uint8_t>((sp1 >> (b * 8)) & 0xFFu);
            acc = mfma_f32_16x16x32_bf16_cdna4(
                pod_para_u4(lds_a[idx][(b + 4) * 4 + g]),
                deq_mxfp4_dword_bf16x8(lds_w[my_w_row][(b + 4) * 4 + g], su8),
                acc
            );
        }

        const int col = n0 + my_w_row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = g * 4 + i;
            if (r < cnt) {
                const int tk_out = lds_tk[r];
                parcial_f32[static_cast<int64_t>(tk_out) * kLatenteMoeM5 + col] =
                    acc[i] * lds_tw[r];
            }
        }

        if (job + gridDim.x < total_jobs) {
            __syncthreads();
        }
    }
}

/**
 * @brief Kernel persistente `BN=64` para MoE W1 + Clamped Squared-ReLU (`1 <= M <= 32`, `uniq_tks` passo `32`).
 *
 * Mantém 2 acumuladores `F32x4` (`acc0` para tokens `0..15`, `acc1` para `16..31`) e desvia para o caminho rápido
 * de 1 acumulador quando `cnt <= 16` (pulando leituras de `z_bf16` e MFMAs da metade alta). Usa `K_step = 256`
 * (`8` blocos MX = `128 B/linha`, apenas `6` iterações em `K=1536`) com prefetch de pesos HBM3E (`pw0`, `pw1`, `ps`)
 * e sobreescrita determinística de todas as linhas ativas/inativas de `lds_a` a cada iteração (zero lixo residual
 * entre jobs persistentes).
 *
 * Layout de LDS (`26,368 B` = `25.75 KiB` -> `Occ=4` garantido em 160 KiB/CU):
 * - `lds_w[64][34]` (`8,704 B`), `lds_s[64][2]` (`512 B`), `lds_a[32][33]` (`16,896 B`),
 *   `lds_tk[32]` (`128 B`), `lds_tok[32]` (`128 B`).
 *
 * @param z_bf16 Entrada latente `[M, 1536]` BF16.
 * @param uniq_eid Especialistas únicos ativos `[M * 10]` int32.
 * @param uniq_cnt Contagem de tokens por especialista `[M * 10]` int32 (`1..32`).
 * @param uniq_tks Índices planos `tk = tok*10 + k` `[M * 10, 32]` int32.
 * @param d_n_unicos Total real de especialistas únicos `[1]` int32.
 * @param w1_u8 Pesos empacotados `[512, 7168, 768]` uint8 (MXFP4 E2M1).
 * @param s1_u8 Escalas E8M0 `[512, 7168, 48]` uint8.
 * @param h_out Saída ativada `[M, 10, 7168]` BF16 (`clamped_relu2`).
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @llmdoc 100% lossless (`<= 1 ULP` BF16), zero CTAs mortos, `25.75 KiB` LDS (`Occ=4`), `<= 96` VGPRs,
 *         zero spill, zero `private_seg`, zero `ds_bpermute`, zero AGPR, HIP-Graph-safe.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_m32_w1_persist_mxfp4_bf16(
    const uint16_t* __restrict__ z_bf16,
    const int32_t* __restrict__ uniq_eid,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_tks,
    const int32_t* __restrict__ d_n_unicos,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ s1_u8,
    uint16_t* __restrict__ h_out,
    float clamp_scale
) {
    const int nu = d_n_unicos[0];
    if (nu <= 0) return;

    const uint32_t total_jobs = static_cast<uint32_t>(nu) * static_cast<uint32_t>(kMoePersistTilesW1);
    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int wid      = tid >> 6;                      // 0..3
    const int lane     = tid & 63;
    const int idx      = lane & 15;                     // 0..15
    const int g        = lane >> 4;                     // 0..3
    const int load_row = tid >> 2;                      // 0..63
    const int load_blk = tid & 3;                       // 0..3
    const int a_row    = tid >> 4;                      // 0..15
    const int a_col    = tid & 15;                      // 0..15
    const int my_w_row = wid * 16 + idx;
    const float inv_clamp = 1.0f / clamp_scale;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    __shared__ uint32_t lds_w[64][34]; //  8704 B
    __shared__ uint32_t lds_s[64][2];  //   512 B
    __shared__ U4Pod    lds_a[32][33]; // 16896 B
    __shared__ int32_t  lds_tk[32];    //   128 B
    __shared__ int32_t  lds_tok[32];   //   128 B (Total = 26368 B = 25.75 KiB -> Occ=4!)

    #pragma unroll 1
    for (uint32_t job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const uint32_t u_u32  = job / static_cast<uint32_t>(kMoePersistTilesW1);
        const uint32_t tn_u32 = job - u_u32 * static_cast<uint32_t>(kMoePersistTilesW1);
        const int u  = static_cast<int>(u_u32);
        const int n0 = static_cast<int>(tn_u32) * kMoePersistBN;

        const int cnt_raw = uniq_cnt[u];
        if (cnt_raw <= 0) continue;
        const int cnt = (cnt_raw > 32) ? 32 : cnt_raw;
        const bool tem_hi = (cnt > 16);
        const int eid = uniq_eid[u];
        const int32_t* tks_u = uniq_tks + static_cast<int64_t>(u) * 32;

        if (tid < 32) {
            const int tk = (tid < cnt) ? tks_u[tid] : 0;
            lds_tk[tid]  = tk;
            lds_tok[tid] = tk / kTopKMoeM5;
        }
        __syncthreads();

        const uint4* w_ptr = reinterpret_cast<const uint4*>(
            w1_u8 + (static_cast<int64_t>(eid) * kOcultoMoeM5 + (n0 + load_row)) * 768LL
        );
        const uint32_t* s_ptr = reinterpret_cast<const uint32_t*>(
            s1_u8 + (static_cast<int64_t>(eid) * kOcultoMoeM5 + (n0 + load_row)) * 48LL
        );

        const bool a0_val = (a_row < cnt);
        const bool a1_val = (a_row + 16 < cnt);
        const uint4* z4_0 = a0_val
            ? reinterpret_cast<const uint4*>(z_bf16 + static_cast<int64_t>(lds_tok[a_row]) * kLatenteMoeM5)
            : nullptr;
        const uint4* z4_1 = a1_val
            ? reinterpret_cast<const uint4*>(z_bf16 + static_cast<int64_t>(lds_tok[a_row + 16]) * kLatenteMoeM5)
            : nullptr;

        F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

        uint4    pw0 = carregar_u4_nt(w_ptr + load_blk);
        uint4    pw1 = carregar_u4_nt(w_ptr + 4 + load_blk);
        uint32_t ps  = (load_blk < 2) ? __builtin_nontemporal_load(s_ptr + load_blk) : 0u;

        #pragma unroll 1
        for (int blk = 0; blk < kMoePersistBlksW1; blk += 8) {
            const int a_off = blk * 4 + a_col;
            const uint4 a00 = a0_val ? z4_0[a_off]      : zero4;
            const uint4 a01 = a0_val ? z4_0[a_off + 16] : zero4;

            lds_w[load_row][load_blk * 4 +  0] = pw0.x;
            lds_w[load_row][load_blk * 4 +  1] = pw0.y;
            lds_w[load_row][load_blk * 4 +  2] = pw0.z;
            lds_w[load_row][load_blk * 4 +  3] = pw0.w;
            lds_w[load_row][load_blk * 4 + 16] = pw1.x;
            lds_w[load_row][load_blk * 4 + 17] = pw1.y;
            lds_w[load_row][load_blk * 4 + 18] = pw1.z;
            lds_w[load_row][load_blk * 4 + 19] = pw1.w;
            if (load_blk < 2) {
                lds_s[load_row][load_blk] = ps;
            }
            lds_a[a_row][a_col]      = u4_para_pod(a00);
            lds_a[a_row][a_col + 16] = u4_para_pod(a01);
            if (tem_hi) {
                const uint4 a10 = a1_val ? z4_1[a_off]      : zero4;
                const uint4 a11 = a1_val ? z4_1[a_off + 16] : zero4;
                lds_a[a_row + 16][a_col]      = u4_para_pod(a10);
                lds_a[a_row + 16][a_col + 16] = u4_para_pod(a11);
            }
            __syncthreads();

            if (blk + 8 < kMoePersistBlksW1) {
                const int bn = blk + 8;
                pw0 = carregar_u4_nt(w_ptr + bn + load_blk);
                pw1 = carregar_u4_nt(w_ptr + bn + 4 + load_blk);
                ps  = (load_blk < 2) ? __builtin_nontemporal_load(s_ptr + (bn >> 2) + load_blk) : 0u;
            }

            const uint32_t sp0 = lds_s[my_w_row][0];
            const uint32_t sp1 = lds_s[my_w_row][1];
            if (!tem_hi) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t su8 = static_cast<uint8_t>((sp0 >> (b * 8)) & 0xFFu);
                    acc0 = mfma_f32_16x16x32_bf16_cdna4(
                        pod_para_u4(lds_a[idx][b * 4 + g]),
                        deq_mxfp4_dword_bf16x8(lds_w[my_w_row][b * 4 + g], su8),
                        acc0
                    );
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t su8 = static_cast<uint8_t>((sp1 >> (b * 8)) & 0xFFu);
                    acc0 = mfma_f32_16x16x32_bf16_cdna4(
                        pod_para_u4(lds_a[idx][(b + 4) * 4 + g]),
                        deq_mxfp4_dword_bf16x8(lds_w[my_w_row][(b + 4) * 4 + g], su8),
                        acc0
                    );
                }
            } else {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t su8 = static_cast<uint8_t>((sp0 >> (b * 8)) & 0xFFu);
                    const uint4 wb = deq_mxfp4_dword_bf16x8(lds_w[my_w_row][b * 4 + g], su8);
                    acc0 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_a[idx][b * 4 + g]),      wb, acc0);
                    acc1 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_a[16 + idx][b * 4 + g]), wb, acc1);
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t su8 = static_cast<uint8_t>((sp1 >> (b * 8)) & 0xFFu);
                    const uint4 wb = deq_mxfp4_dword_bf16x8(lds_w[my_w_row][(b + 4) * 4 + g], su8);
                    acc0 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_a[idx][(b + 4) * 4 + g]),      wb, acc0);
                    acc1 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_a[16 + idx][(b + 4) * 4 + g]), wb, acc1);
                }
            }

            if (blk + 8 < kMoePersistBlksW1) {
                __syncthreads();
            }
        }

        const int col = n0 + my_w_row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = g * 4 + i;
            if (r0 < cnt) {
                const int tk_out = lds_tk[r0];
                h_out[static_cast<int64_t>(tk_out) * kOcultoMoeM5 + col] =
                    ativacao_clamped_relu2_bf16(acc0[i], clamp_scale, inv_clamp);
            }
        }
        if (tem_hi) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r1 = 16 + g * 4 + i;
                if (r1 < cnt) {
                    const int tk_out = lds_tk[r1];
                    h_out[static_cast<int64_t>(tk_out) * kOcultoMoeM5 + col] =
                        ativacao_clamped_relu2_bf16(acc1[i], clamp_scale, inv_clamp);
                }
            }
        }

        if (job + gridDim.x < total_jobs) {
            __syncthreads();
        }
    }
}

/**
 * @brief Kernel persistente `BN=64` para MoE W2 (`1 <= M <= 32`, `uniq_tks` passo `32`) com 4× menos leituras de `h_in`.
 *
 * Resolve o principal gargalo medido no `rocprofv3` em `M=32` (65% CTAs mortos + 96 leituras redundantes de `h_inter`
 * por especialista em `BN=16`). Com `BN=64` (`24` tiles/especialista, 4 waves × 16 colunas, zero `lds_red`) e
 * `K_step = 256` (`28` iterações sobre `K=7168`, 128 B/linha de pesos HBM3E em voo por CTA), maximiza a banda
 * efetiva em HBM3E mantendo `25.75 KiB` LDS (`Occ=4`) e `<= 96` VGPRs.
 *
 * Layout de LDS (`26,368 B` = `25.75 KiB` -> `Occ=4` garantido em 160 KiB/CU):
 * - `lds_w[64][34]` (`8,704 B`), `lds_s[64][2]` (`512 B`), `lds_a[32][33]` (`16,896 B`),
 *   `lds_tk[32]` (`128 B`), `lds_tw[32]` (`128 B`).
 *
 * @param h_in Saída ativada W1 `[M, 10, 7168]` BF16.
 * @param uniq_eid Especialistas únicos ativos `[M * 10]` int32.
 * @param uniq_cnt Contagem de tokens por especialista `[M * 10]` int32 (`1..32`).
 * @param uniq_tks Índices planos `tk = tok*10 + k` `[M * 10, 32]` int32.
 * @param d_n_unicos Total real de especialistas únicos `[1]` int32.
 * @param topk_weights Pesos roteados `[M, 10]` FP32.
 * @param w2_u8 Pesos empacotados `[512, 1536, 3584]` uint8 (MXFP4 E2M1).
 * @param s2_u8 Escalas E8M0 `[512, 1536, 224]` uint8.
 * @param parcial_f32 Saída ponderada `[M, 10, 1536]` FP32.
 * @llmdoc Paridade `<= 1 ULP` BF16 frente à referência FP32 (contrato D-R28-2), zero `lds_red`, zero CTAs mortos,
 *         pula `acc1` quando `cnt <= 16`, `25.75 KiB` LDS (`Occ=4`), zero spill, zero `private_seg`, HIP-Graph-safe.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_m32_w2_persist_mxfp4_bf16(
    const uint16_t* __restrict__ h_in,
    const int32_t* __restrict__ uniq_eid,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_tks,
    const int32_t* __restrict__ d_n_unicos,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    float* __restrict__ parcial_f32
) {
    const int nu = d_n_unicos[0];
    if (nu <= 0) return;

    const uint32_t total_jobs = static_cast<uint32_t>(nu) * static_cast<uint32_t>(kMoePersistTilesW2);
    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int wid      = tid >> 6;                      // 0..3
    const int lane     = tid & 63;
    const int idx      = lane & 15;                     // 0..15
    const int g        = lane >> 4;                     // 0..3
    const int load_row = tid >> 2;                      // 0..63
    const int load_blk = tid & 3;                       // 0..3
    const int a_row    = tid >> 4;                      // 0..15
    const int a_col    = tid & 15;                      // 0..15
    const int my_w_row = wid * 16 + idx;
    const uint4 zero4  = make_uint4(0u, 0u, 0u, 0u);

    __shared__ uint32_t lds_w[64][34]; //  8704 B
    __shared__ uint32_t lds_s[64][2];  //   512 B
    __shared__ U4Pod    lds_a[32][33]; // 16896 B
    __shared__ int32_t  lds_tk[32];    //   128 B
    __shared__ float    lds_tw[32];    //   128 B (Total = 26368 B = 25.75 KiB -> Occ=4!)

    #pragma unroll 1
    for (uint32_t job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const uint32_t u_u32  = job / static_cast<uint32_t>(kMoePersistTilesW2);
        const uint32_t tn_u32 = job - u_u32 * static_cast<uint32_t>(kMoePersistTilesW2);
        const int u  = static_cast<int>(u_u32);
        const int n0 = static_cast<int>(tn_u32) * kMoePersistBN;

        const int cnt_raw = uniq_cnt[u];
        if (cnt_raw <= 0) continue;
        const int cnt = (cnt_raw > 32) ? 32 : cnt_raw;
        const bool tem_hi = (cnt > 16);
        const int eid = uniq_eid[u];
        const int32_t* tks_u = uniq_tks + static_cast<int64_t>(u) * 32;

        if (tid < 32) {
            const int tk = (tid < cnt) ? tks_u[tid] : 0;
            lds_tk[tid] = tk;
            lds_tw[tid] = (tid < cnt) ? topk_weights[tk] : 0.0f;
        }
        __syncthreads();

        const uint4* w_ptr = reinterpret_cast<const uint4*>(
            w2_u8 + (static_cast<int64_t>(eid) * kLatenteMoeM5 + (n0 + load_row)) * 3584LL
        );
        const uint32_t* s_ptr = reinterpret_cast<const uint32_t*>(
            s2_u8 + (static_cast<int64_t>(eid) * kLatenteMoeM5 + (n0 + load_row)) * 224LL
        );

        const bool a0_val = (a_row < cnt);
        const bool a1_val = (a_row + 16 < cnt);
        const uint4* h4_0 = a0_val
            ? reinterpret_cast<const uint4*>(h_in + static_cast<int64_t>(lds_tk[a_row]) * kOcultoMoeM5)
            : nullptr;
        const uint4* h4_1 = a1_val
            ? reinterpret_cast<const uint4*>(h_in + static_cast<int64_t>(lds_tk[a_row + 16]) * kOcultoMoeM5)
            : nullptr;

        F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

        uint4    pw0 = carregar_u4_nt(w_ptr + load_blk);
        uint4    pw1 = carregar_u4_nt(w_ptr + 4 + load_blk);
        uint32_t ps  = (load_blk < 2) ? __builtin_nontemporal_load(s_ptr + load_blk) : 0u;

        #pragma unroll 1
        for (int blk = 0; blk < kMoePersistBlksW2; blk += 8) {
            const int a_off = blk * 4 + a_col;
            const uint4 a00 = a0_val ? h4_0[a_off]      : zero4;
            const uint4 a01 = a0_val ? h4_0[a_off + 16] : zero4;

            lds_w[load_row][load_blk * 4 +  0] = pw0.x;
            lds_w[load_row][load_blk * 4 +  1] = pw0.y;
            lds_w[load_row][load_blk * 4 +  2] = pw0.z;
            lds_w[load_row][load_blk * 4 +  3] = pw0.w;
            lds_w[load_row][load_blk * 4 + 16] = pw1.x;
            lds_w[load_row][load_blk * 4 + 17] = pw1.y;
            lds_w[load_row][load_blk * 4 + 18] = pw1.z;
            lds_w[load_row][load_blk * 4 + 19] = pw1.w;
            if (load_blk < 2) {
                lds_s[load_row][load_blk] = ps;
            }
            lds_a[a_row][a_col]      = u4_para_pod(a00);
            lds_a[a_row][a_col + 16] = u4_para_pod(a01);
            if (tem_hi) {
                const uint4 a10 = a1_val ? h4_1[a_off]      : zero4;
                const uint4 a11 = a1_val ? h4_1[a_off + 16] : zero4;
                lds_a[a_row + 16][a_col]      = u4_para_pod(a10);
                lds_a[a_row + 16][a_col + 16] = u4_para_pod(a11);
            }
            __syncthreads();

            if (blk + 8 < kMoePersistBlksW2) {
                const int bn = blk + 8;
                pw0 = carregar_u4_nt(w_ptr + bn + load_blk);
                pw1 = carregar_u4_nt(w_ptr + bn + 4 + load_blk);
                ps  = (load_blk < 2) ? __builtin_nontemporal_load(s_ptr + (bn >> 2) + load_blk) : 0u;
            }

            const uint32_t sp0 = lds_s[my_w_row][0];
            const uint32_t sp1 = lds_s[my_w_row][1];
            if (!tem_hi) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t su8 = static_cast<uint8_t>((sp0 >> (b * 8)) & 0xFFu);
                    acc0 = mfma_f32_16x16x32_bf16_cdna4(
                        pod_para_u4(lds_a[idx][b * 4 + g]),
                        deq_mxfp4_dword_bf16x8(lds_w[my_w_row][b * 4 + g], su8),
                        acc0
                    );
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t su8 = static_cast<uint8_t>((sp1 >> (b * 8)) & 0xFFu);
                    acc0 = mfma_f32_16x16x32_bf16_cdna4(
                        pod_para_u4(lds_a[idx][(b + 4) * 4 + g]),
                        deq_mxfp4_dword_bf16x8(lds_w[my_w_row][(b + 4) * 4 + g], su8),
                        acc0
                    );
                }
            } else {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t su8 = static_cast<uint8_t>((sp0 >> (b * 8)) & 0xFFu);
                    const uint4 wb = deq_mxfp4_dword_bf16x8(lds_w[my_w_row][b * 4 + g], su8);
                    acc0 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_a[idx][b * 4 + g]),      wb, acc0);
                    acc1 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_a[16 + idx][b * 4 + g]), wb, acc1);
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t su8 = static_cast<uint8_t>((sp1 >> (b * 8)) & 0xFFu);
                    const uint4 wb = deq_mxfp4_dword_bf16x8(lds_w[my_w_row][(b + 4) * 4 + g], su8);
                    acc0 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_a[idx][(b + 4) * 4 + g]),      wb, acc0);
                    acc1 = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_a[16 + idx][(b + 4) * 4 + g]), wb, acc1);
                }
            }

            if (blk + 8 < kMoePersistBlksW2) {
                __syncthreads();
            }
        }

        const int col = n0 + my_w_row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = g * 4 + i;
            if (r0 < cnt) {
                const int tk_out = lds_tk[r0];
                parcial_f32[static_cast<int64_t>(tk_out) * kLatenteMoeM5 + col] =
                    acc0[i] * lds_tw[r0];
            }
        }
        if (tem_hi) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r1 = 16 + g * 4 + i;
                if (r1 < cnt) {
                    const int tk_out = lds_tk[r1];
                    parcial_f32[static_cast<int64_t>(tk_out) * kLatenteMoeM5 + col] =
                        acc1[i] * lds_tw[r1];
                }
            }
        }

        if (job + gridDim.x < total_jobs) {
            __syncthreads();
        }
    }
}

/**
 * @brief Lança os kernels persistentes `BN=64` de W1 e W2 para `1 <= M <= 16` com grade calibrada para 256 CUs.
 *
 * Escolhe `grid_w1 = min(1024, max_u * 112)` e `grid_w2 = min(768, max_u * 24)` com `max_u = min(M * 10, 512)`,
 * calibrado em ablativo real na MI350X (`DS_ON`: `-0.20 ms`, `DS_OFF`: `-0.48 ms` vs `768×512`), mantendo 100% de segurança com HIP Graphs.
 *
 * @param z_bf16 Entrada latente `[M, 1536]` BF16.
 * @param topk_weights Pesos roteados `[M, 10]` FP32.
 * @param w1_u8 Pesos W1 `[512, 7168, 768]` uint8.
 * @param s1_u8 Escalas W1 `[512, 7168, 48]` uint8.
 * @param w2_u8 Pesos W2 `[512, 1536, 3584]` uint8.
 * @param s2_u8 Escalas W2 `[512, 1536, 224]` uint8.
 * @param uniq_eid Especialistas únicos `[M * 10]` int32 (gerados por `kernel_m5_moe_agrupar_m16`).
 * @param uniq_cnt Contagens por grupo `[M * 10]` int32.
 * @param uniq_tks Índices `tk` `[M * 10, 16]` int32.
 * @param d_n_unicos Total de grupos ativos `[1]` int32.
 * @param h_inter Buffer intermediário ativado `[M, 10, 7168]` BF16.
 * @param parcial_f32 Saída ponderada `[M, 10, 1536]` FP32.
 * @param clamp_scale Escala tanh (`16.0f`).
 * @param M Número de tokens (`1..16`).
 * @param st Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`hipSuccess` se `M <= 0` ou ambos os lançamentos W1/W2 forem bem-sucedidos; erro do lançamento de W1 caso falhe, sem disparar W2).
 * @llmdoc Substitui os lançamentos `dim3(224, M*10)` e `dim3(96, M*10)` em `mk_m5_moe_m16_mxfp4_bf16` por
 *         grade persistente calibrada para MI350X (`dim3(256)` threads/CTA, `Occ=4`), verificando
 *         `hipGetLastError()` entre W1 e W2 para nunca mascarar erro de lançamento.
 */
inline hipError_t lancar_moe_m16_persist_mxfp4_bf16(
    const uint16_t* z_bf16,
    const float* topk_weights,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* uniq_eid,
    const int32_t* uniq_cnt,
    const int32_t* uniq_tks,
    const int32_t* d_n_unicos,
    uint16_t* h_inter,
    float* parcial_f32,
    float clamp_scale,
    int M,
    hipStream_t st
) {
    if (M <= 0) return hipSuccess;
    const int max_u = (M * kTopKMoeM5 < kNumEspMoeM5) ? (M * kTopKMoeM5) : kNumEspMoeM5;
    const int max_jobs_w1 = max_u * kMoePersistTilesW1;
    const int max_jobs_w2 = max_u * kMoePersistTilesW2;
    const int grid_w1 = (max_jobs_w1 < 1024) ? max_jobs_w1 : 1024;
    const int grid_w2 = (max_jobs_w2 < 768)  ? max_jobs_w2 : 768;

    hipLaunchKernelGGL(
        kernel_m5_moe_m16_w1_persist_mxfp4_bf16,
        dim3(static_cast<unsigned int>(grid_w1)), dim3(256), 0, st,
        z_bf16, uniq_eid, uniq_cnt, uniq_tks, d_n_unicos,
        w1_u8, s1_u8, h_inter, clamp_scale
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    hipLaunchKernelGGL(
        kernel_m5_moe_m16_w2_persist_mxfp4_bf16,
        dim3(static_cast<unsigned int>(grid_w2)), dim3(256), 0, st,
        h_inter, uniq_eid, uniq_cnt, uniq_tks, d_n_unicos,
        topk_weights, w2_u8, s2_u8, parcial_f32
    );
    return hipGetLastError();
}

/**
 * @brief Lança os kernels persistentes `BN=64` de W1 e W2 para `1 <= M <= 32` com grade calibrada para 256 CUs.
 *
 * Escolhe `grid_w1 = min(1024, max_u * 112)` e `grid_w2 = min(1024, max_u * 24)` (4 CTAs/CU = 100% de ocupação
 * em 256 CUs, calibrado em ablativo real na MI350X), mantendo 100% de compatibilidade com HIP Graphs.
 *
 * @param z_bf16 Entrada latente `[M, 1536]` BF16.
 * @param topk_weights Pesos roteados `[M, 10]` FP32.
 * @param w1_u8 Pesos W1 `[512, 7168, 768]` uint8.
 * @param s1_u8 Escalas W1 `[512, 7168, 48]` uint8.
 * @param w2_u8 Pesos W2 `[512, 1536, 3584]` uint8.
 * @param s2_u8 Escalas W2 `[512, 1536, 224]` uint8.
 * @param uniq_eid Especialistas únicos `[M * 10]` int32 (gerados por `kernel_m5_moe_agrupar_m32`).
 * @param uniq_cnt Contagens por grupo `[M * 10]` int32 (`1..32`).
 * @param uniq_tks Índices `tk` `[M * 10, 32]` int32.
 * @param d_n_unicos Total de grupos ativos `[1]` int32.
 * @param h_inter Buffer intermediário ativado `[M, 10, 7168]` BF16.
 * @param parcial_f32 Saída ponderada `[M, 10, 1536]` FP32.
 * @param clamp_scale Escala tanh (`16.0f`).
 * @param M Número de tokens (`1..32`).
 * @param st Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`hipSuccess` se `M <= 0` ou ambos os lançamentos W1/W2 forem bem-sucedidos; erro do lançamento de W1 caso falhe, sem disparar W2).
 * @llmdoc Substitui os lançamentos `dim3(224, M*10)` e `dim3(96, M*10)` em `mk_m5_moe_m32_mxfp4_bf16` por
 *         grade persistente calibrada para MI350X (`dim3(256)` threads/CTA, `Occ=4`), verificando
 *         `hipGetLastError()` entre W1 e W2 para nunca mascarar erro de lançamento.
 */
inline hipError_t lancar_moe_m32_persist_mxfp4_bf16(
    const uint16_t* z_bf16,
    const float* topk_weights,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* uniq_eid,
    const int32_t* uniq_cnt,
    const int32_t* uniq_tks,
    const int32_t* d_n_unicos,
    uint16_t* h_inter,
    float* parcial_f32,
    float clamp_scale,
    int M,
    hipStream_t st
) {
    if (M <= 0) return hipSuccess;
    const int max_u = (M * kTopKMoeM5 < kNumEspMoeM5) ? (M * kTopKMoeM5) : kNumEspMoeM5;
    const int max_jobs_w1 = max_u * kMoePersistTilesW1;
    const int max_jobs_w2 = max_u * kMoePersistTilesW2;
    const int grid_w1 = (max_jobs_w1 < 1024) ? max_jobs_w1 : 1024;
    const int grid_w2 = (max_jobs_w2 < 1024) ? max_jobs_w2 : 1024;

    hipLaunchKernelGGL(
        kernel_m5_moe_m32_w1_persist_mxfp4_bf16,
        dim3(static_cast<unsigned int>(grid_w1)), dim3(256), 0, st,
        z_bf16, uniq_eid, uniq_cnt, uniq_tks, d_n_unicos,
        w1_u8, s1_u8, h_inter, clamp_scale
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    hipLaunchKernelGGL(
        kernel_m5_moe_m32_w2_persist_mxfp4_bf16,
        dim3(static_cast<unsigned int>(grid_w2)), dim3(256), 0, st,
        h_inter, uniq_eid, uniq_cnt, uniq_tks, d_n_unicos,
        topk_weights, w2_u8, s2_u8, parcial_f32
    );
    return hipGetLastError();
}
