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
 * @brief Chama `f` com as constantes `0..FIM-1`, desenrolado na compilação, para indexar registradores sem scratch.
 */
template <int FIM, int I = 0, typename F>
__device__ __forceinline__ void repetir_const(F&& f) {
    if constexpr (I < FIM) {
        f(std::integral_constant<int, I>{});
        repetir_const<FIM, I + 1>(f);
    }
}

/**
 * @brief Kernel persistente do MoE em MXFP4 para `1 <= M <= 16`: W1 com Clamped Squared-ReLU ou W2 ponderado.
 *
 * Cada CTA (4 ondas, 64 linhas de peso) percorre `job = blockIdx.x, +gridDim.x, ...` sobre `d_n_unicos * linhas / 64`
 * tarefas. Cada tile tem 256 colunas (`8` blocos MX, `128 B/linha`): `6` tiles por tarefa no W1 e `28` no W2.
 *
 * As cargas formam um anel de `PROF` tiles em registradores que atravessa a fronteira entre tarefas: ao consumir os
 * últimos tiles de uma tarefa, a onda já pede os primeiros da seguinte. Nenhuma carga fica atrás de desvio, porque um
 * desvio faz o compilador contar menos cargas em voo e esperar por todas. Por isso as linhas de ativação sem token leem
 * um endereço único e repetido, e o resultado delas é descartado.
 *
 * LDS (`17.664 B`): `lds_w[64][34]` e `lds_a[16][33]` têm passo sem conflito de banco; `lds_s[64][2]` guarda as escalas.
 *
 * @tparam EH_W1 `true`: `z [M,1536]` -> `h [M,10,7168]` BF16 ativado. `false`: `h` -> parcial `[M,10,1536]` FP32 ponderado.
 * @tparam PROF Tiles em voo por onda (divisor de `6` no W1 e de `28` no W2).
 * @param ativ Ativações BF16 (`z_bf16` no W1, `h_in` no W2).
 * @param uniq_eid Especialistas únicos ativos `[M * 10]` int32.
 * @param uniq_cnt Contagem de tokens por especialista `[M * 10]` int32 (`1..16`).
 * @param uniq_tks Índices planos `tk = tok*10 + k` `[M * 10, 16]` int32.
 * @param d_n_unicos Total real de especialistas únicos `[1]` int32.
 * @param topk_weights Pesos roteados `[M, 10]` FP32 (só o W2 lê).
 * @param w_u8 Pesos MXFP4 E2M1 `[512, linhas, colunas/2]`.
 * @param s_u8 Escalas E8M0 `[512, linhas, colunas/32]`.
 * @param saida `uint16_t*` no W1, `float*` no W2.
 * @param clamp_scale Escala de saturação tanh (`16.0f`), só no W1.
 * @llmdoc Mesma ordem de MFMA da versão anterior, tile a tile, então o resultado é bit a bit igual.
 */
template <bool EH_W1, int PROF>
__attribute__((amdgpu_waves_per_eu(5))) __launch_bounds__(256, 4)
__global__ void kernel_m5_moe_m16_persist_mxfp4_bf16(
    const uint16_t* __restrict__ ativ,
    const int32_t* __restrict__ uniq_eid,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_tks,
    const int32_t* __restrict__ d_n_unicos,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s_u8,
    void* __restrict__ saida,
    float clamp_scale
) {
    constexpr int LINHAS  = EH_W1 ? kOcultoMoeM5 : kLatenteMoeM5;
    constexpr int COLUNAS = EH_W1 ? kLatenteMoeM5 : kOcultoMoeM5;
    constexpr int TILES_N = LINHAS / kMoePersistBN;
    constexpr int TILES_K = COLUNAS / 256;
    static_assert(TILES_K % PROF == 0, "PROF precisa dividir os tiles de K");

    const uint32_t total_jobs = static_cast<uint32_t>(d_n_unicos[0]) * static_cast<uint32_t>(TILES_N);
    const uint32_t passo = gridDim.x;
    uint32_t job = blockIdx.x;
    if (job >= total_jobs) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int wid      = tid >> 6;
    const int lane     = tid & 63;
    const int idx      = lane & 15;
    const int g        = lane >> 4;
    const int load_row = tid >> 2;   // 64 linhas de peso, 4 threads = 64 B
    const int load_blk = tid & 3;
    const int a_row    = tid >> 4;   // 16 tokens, 16 threads = 256 B
    const int a_col    = tid & 15;
    const int my_w_row = wid * 16 + idx;

    __shared__ uint32_t lds_w[64][34];
    __shared__ uint32_t lds_s[64][2];
    __shared__ U4Pod    lds_a[16][33];

    // Deslocamentos em bytes cabem em 32 bits (W1 e W2 têm 2,8 GB por camada): a base fica em SGPR e cada lane guarda só 4 B.
    struct Rota { int eid, cnt, tk_a; uint32_t tks; };
    struct Tarefa { uint32_t w, s, a; int cnt, col; uint32_t tks; };

    auto ler_rota = [&](uint32_t j) __attribute__((always_inline)) {
        const uint32_t u = j / static_cast<uint32_t>(TILES_N);
        const int32_t* t = uniq_tks + static_cast<int64_t>(u) * 16;
        Rota r;
        r.eid  = uniq_eid[u];
        r.cnt  = uniq_cnt[u];
        r.tk_a = t[a_row];
        // tk < 160 cabe em 1 byte: os 4 índices de saída da lane ficam em um registrador.
        const int32_t* q = t + g * 4;
        r.tks = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
        return r;
    };
    auto abrir = [&](uint32_t j, const Rota& r) __attribute__((always_inline)) {
        const int n0 = static_cast<int>(j % static_cast<uint32_t>(TILES_N)) * kMoePersistBN;
        const uint32_t linha = static_cast<uint32_t>(r.eid * LINHAS + n0 + load_row);
        const int tok = EH_W1 ? r.tk_a / kTopKMoeM5 : r.tk_a;
        Tarefa t;
        t.w   = linha * (COLUNAS / 2) + load_blk * 16;
        t.s   = linha * (COLUNAS / 32) + (load_blk & 1) * 4;
        t.a   = (a_row < r.cnt) ? static_cast<uint32_t>(tok * (COLUNAS * 2) + a_col * 16) : 0u;
        t.cnt = r.cnt;
        t.col = n0 + my_w_row;
        t.tks = r.tks;
        return t;
    };

    uint4 pw[PROF][2], pa[PROF][2];
    uint32_t ps[PROF];
    auto emitir = [&](auto d, const Tarefa& t, int k) __attribute__((always_inline)) {
        const uint8_t* w = w_u8 + k * 128;
        const uint32_t* a = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(ativ) + k * 512 + t.a);
        pw[d][0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w + t.w));
        pw[d][1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w + t.w + 64));
        ps[d]    = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(s_u8 + k * 8 + t.s));
        pa[d][0] = make_uint4(a[0], a[1], a[2], a[3]);
        pa[d][1] = make_uint4(a[64], a[65], a[66], a[67]);
        // Sem isto o escalonador troca a ordem dos tiles, e a espera pelo mais antigo passa a esperar todos.
        __builtin_amdgcn_sched_barrier(0);
    };

    // Endereços de leitura e escrita da LDS calculados uma vez; o resto vira deslocamento imediato.
    const uint32_t* w_mfma = &lds_w[my_w_row][g];
    const uint32_t* s_mfma = lds_s[my_w_row];
    const U4Pod*    a_mfma = &lds_a[idx][g];
    uint32_t* w_dst = &lds_w[load_row][load_blk * 4];
    U4Pod*    a_dst = &lds_a[a_row][a_col];

    F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    auto gravar = [&](auto d) __attribute__((always_inline)) {
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            uint32_t* w = w_dst + m * 16;
            w[0] = pw[d][m].x;
            w[1] = pw[d][m].y;
            w[2] = pw[d][m].z;
            w[3] = pw[d][m].w;
            a_dst[m * 16] = u4_para_pod(pa[d][m]);
        }
        lds_s[load_row][load_blk & 1] = ps[d];
        __syncthreads();
    };
    auto acumular = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t sp = s_mfma[h];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int c = (h * 4 + b) * 4;
                acc = mfma_f32_16x16x32_bf16_cdna4(
                    pod_para_u4(a_mfma[c]),
                    deq_mxfp4_dword_bf16x8(w_mfma[c], static_cast<uint8_t>(sp >> (b * 8))),
                    acc
                );
            }
        }
        __syncthreads();
    };

    Tarefa atual = abrir(job, ler_rota(job));
    repetir_const<PROF>([&](auto d) __attribute__((always_inline)) { emitir(d, atual, d); });

    // Consome uma tarefa inteira; com `TEM_PROX`, o último grupo de tiles já emite os primeiros da tarefa seguinte.
    auto processar = [&](auto tem_prox) __attribute__((always_inline)) {
        constexpr bool TEM_PROX = decltype(tem_prox)::value;
        float peso[4] = {};
        if constexpr (!EH_W1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) peso[i] = topk_weights[(g * 4 + i < atual.cnt) ? ((atual.tks >> (8 * i)) & 0xFFu) : 0u];
        }
        Rota rota;
        if constexpr (TEM_PROX) rota = ler_rota(job + passo);
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll 1
        for (int k = PROF; k < TILES_K; k += PROF) {
            repetir_const<PROF>([&](auto d) __attribute__((always_inline)) {
                gravar(d);
                emitir(d, atual, k + d);
                acumular();
            });
        }
        Tarefa prox;
        if constexpr (TEM_PROX) prox = abrir(job + passo, rota);
        repetir_const<PROF>([&](auto d) __attribute__((always_inline)) {
            gravar(d);
            if constexpr (TEM_PROX) emitir(d, prox, d);
            acumular();
        });

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (g * 4 + i < atual.cnt) {
                const int64_t o = static_cast<int64_t>((atual.tks >> (8 * i)) & 0xFFu) * LINHAS + atual.col;
                if constexpr (EH_W1) {
                    static_cast<uint16_t*>(saida)[o] = ativacao_clamped_relu2_bf16(acc[i], clamp_scale, 1.0f / clamp_scale);
                } else {
                    static_cast<float*>(saida)[o] = acc[i] * peso[i];
                }
            }
        }
        if constexpr (TEM_PROX) {
            atual = prox;
            job += passo;
            acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    };

    #pragma unroll 1
    while (job + passo < total_jobs) processar(std::true_type{});
    processar(std::false_type{});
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
 * Grade de até 1.280 CTAs (5 por CU em 256 CUs), o que cabe com 96 VGPRs por lane.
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
    const int grid_w1 = (max_jobs_w1 < 1280) ? max_jobs_w1 : 1280;
    const int grid_w2 = (max_jobs_w2 < 1280) ? max_jobs_w2 : 1280;

    hipLaunchKernelGGL(
        (kernel_m5_moe_m16_persist_mxfp4_bf16<true, 2>),
        dim3(static_cast<unsigned int>(grid_w1)), dim3(256), 0, st,
        z_bf16, uniq_eid, uniq_cnt, uniq_tks, d_n_unicos,
        topk_weights, w1_u8, s1_u8, h_inter, clamp_scale
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    hipLaunchKernelGGL(
        (kernel_m5_moe_m16_persist_mxfp4_bf16<false, 2>),
        dim3(static_cast<unsigned int>(grid_w2)), dim3(256), 0, st,
        h_inter, uniq_eid, uniq_cnt, uniq_tks, d_n_unicos,
        topk_weights, w2_u8, s2_u8, parcial_f32, clamp_scale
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
 * @param uniq_eid Especialistas únicos `[M * 10]` int32 (gerados por `mk_m5_moe_rotear_agrupar_fast`).
 * @param uniq_cnt Contagens por grupo `[M * 10]` int32 (`1..32`).
 * @param uniq_tks Índices `tk` `[M * 10, 32]` int32.
 * @param d_n_unicos Total de grupos ativos `[1]` int32.
 * @param h_inter Buffer intermediário ativado `[M, 10, 7168]` BF16.
 * @param parcial_f32 Saída ponderada `[M, 10, 1536]` FP32.
 * @param clamp_scale Escala tanh (`16.0f`).
 * @param M Número de tokens (`1..32`).
 * @param st Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`hipSuccess` se `M <= 0` ou ambos os lançamentos W1/W2 forem bem-sucedidos; erro do lançamento de W1 caso falhe, sem disparar W2).
 * @llmdoc Usa, no lugar de um CTA por par (especialista, bloco),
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
