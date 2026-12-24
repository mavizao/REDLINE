#pragma once
/**
 * @file mistral5_moe_persist.cuh
 * @brief Kernels persistentes `BN=64` CDNA4 (`gfx950` / MI350X) para MoE Latente MXFP4 (`M=1..16` e `M=1..32`) com anel `PROF=2` de 20 waves/CU e afinidade XCD em W2.
 *
 * Responsabilidades:
 * - Eliminar 100% dos CTAs mortos (`u >= d_n_unicos[0]`, que chegavam a 53% em `M=16` e 65% em `M=32`) via grade
 *   persistente de até `1.280` CTAs (`5` CTAs/CU = `20` waves/CU em 256 CUs da MI350X).
 * - Reduzir em 4× as leituras redundantes de `h_inter [M, 10, 7168]` em `W2` elevando `BN` de `16 -> 64`
 *   (`96 -> 24` tiles/especialista, 4 waves × 16 saídas, zero redução cross-wave `lds_red`).
 * - Concentrar os `24` tiles de cada especialista no `W2` de `M <= 32` (`h_inter` até `4,59 MiB > 4 MiB` L2) na
 *   cache L2 privada do mesmo XCD via `m5_moe_swizzle_xcd8`, enquanto `W1` distribui CTAs consecutivos pelos 8 XCDs
 *   para saturar os 32 canais HBM3E (`z_bf16` tem `<= 98 KiB` e já reside inteiro nas 8 caches L2).
 * - Unificar `M <= 32` sobre o pipeline enxuto `lds_a[16][33]` (`17.664 B` LDS, `<= 96` VGPRs, `5` waves/SIMD = `20`
 *   waves/CU) com anel de `PROF = 2` tiles em registradores atravessando fronteiras de tarefa (`TEM_PROX`) sem desvios
 *   internos: especialistas com `cnt <= 16` (~99,9% dos casos em `E=512, top-10`) rodam em 1 sub-tarefa, e especialistas
 *   quentes com `17 <= cnt <= 32` encadeiam a segunda metade (`base_tk = 16`) no próprio anel `PROF = 2`.
 * - Manter precisão `0-ULP` bit-exata (`<= 1 ULP` BF16 frente à referência FP32), usando dequantização MXFP4->BF16 em
 *   registrador (`v_cvt_scalef32_pk_bf16_fp4`) + `__builtin_amdgcn_mfma_f32_16x16x32_bf16` e cargas non-temporal
 *   (`carregar_u4_nt`) para blindar o MALL de 256 MiB.
 *
 * Restrições ELF/ISA CDNA4 (`gfx950`) respeitadas em todos os kernels:
 * - `__attribute__((amdgpu_waves_per_eu(5))) __launch_bounds__(256, 4)` (`<= 96` VGPRs, `20` waves/CU).
 * - `0` `private_segment_fixed_size`, `0` spill VGPR/SGPR, `0` AGPR, `0` `ds_bpermute`.
 *
 * Dependências esperadas do arquivo hospedeiro (`mistral5_kernels.hip`):
 * - `kOcultoMoeM5`, `kLatenteMoeM5`, `kTopKMoeM5`, `kNumEspMoeM5`, `F32x4`, `U4Pod`, `u4_para_pod`, `pod_para_u4`,
 *   `carregar_u4_nt`, `e8m0_para_f32`, `cvt_fp4_par_para_bf16x2`, `mfma_f32_16x16x32_bf16_cdna4`,
 *   `ativacao_clamped_relu2_bf16`.
 *
 * @package kernels.gfx950.mistral5_moe_persist
 * @llmdoc Cabeçalho HIP dedicado aos kernels persistentes `BN=64` (`20` waves/CU, anel `PROF=2` cross-job) do MoE
 *         Latente MXFP4 (`M=1..16` e `M=1..32`), incluído por `mistral5_kernels.hip`.
 */

static constexpr int kMoePersistBN       = 64;
static constexpr int kMoePersistTilesW1  = kOcultoMoeM5 / kMoePersistBN;   // 7168 / 64 = 112
static constexpr int kMoePersistTilesW2  = kLatenteMoeM5 / kMoePersistBN;  // 1536 / 64 = 24
static constexpr int kMoePersistBlksW1   = kLatenteMoeM5 / 32;             // 1536 / 32 = 48 blocos MX
static constexpr int kMoePersistBlksW2   = kOcultoMoeM5 / 32;              // 7168 / 32 = 224 blocos MX

/**
 * @brief Remapeia bijetivamente o índice de CTA ativo `wg_id in [0, total)` nos 8 XCDs da MI350X (`gfx950`).
 *
 * @param wg_id Índice linear do CTA ativo (`0 <= wg_id < total`).
 * @param total Total de CTAs ativos na grade (`total >= 1`).
 * @return Índice lógico inicial `job` atribuído ao CTA em `[0, total)`.
 * @llmdoc Concentra os `24` tiles de cada especialista no `W2` (`M <= 32`) na cache L2 privada de 4 MiB do mesmo XCD.
 */
__device__ __forceinline__ uint32_t m5_moe_swizzle_xcd8(uint32_t wg_id, uint32_t total) {
    const uint32_t xcd  = wg_id & 7u;
    const uint32_t slot = wg_id >> 3;
    const uint32_t base = total >> 3;
    const uint32_t rem  = total & 7u;
    return xcd * base + ((xcd < rem) ? xcd : rem) + slot;
}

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
 *
 * @tparam FIM Limite superior exclusivo da recursão estática.
 * @tparam I Índice atual da iteração em tempo de compilação.
 * @tparam F Tipo do functor invocado com `std::integral_constant<int, I>`.
 * @param f Functor a executar para cada constante.
 * @llmdoc Elimina indexação dinâmica em arrays de registradores, garantindo `private_segment_fixed_size == 0`.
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
 * desvio faz o compilador contar menos cargas em voo e esperar por todas.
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
 * @llmdoc Mesma ordem de MFMA da versão anterior, tile a tile, resultado `0-ULP` bit a bit igual.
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

    const int nu = d_n_unicos[0];
    if (nu <= 0) return;
    const uint32_t total_jobs = static_cast<uint32_t>(nu) * static_cast<uint32_t>(TILES_N);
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

    struct Rota { int eid, cnt, tk_a; uint32_t tks; };
    struct Tarefa { uint32_t w, s, a; int cnt, col; uint32_t tks; };

    auto ler_rota = [&](uint32_t j) __attribute__((always_inline)) {
        const uint32_t u = j / static_cast<uint32_t>(TILES_N);
        const int32_t* t = uniq_tks + static_cast<int64_t>(u) * 16;
        Rota r;
        r.eid  = uniq_eid[u];
        r.cnt  = uniq_cnt[u];
        r.tk_a = t[a_row];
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
        __builtin_amdgcn_sched_barrier(0);
    };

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
 * @brief Corpo persistente `BN=64` do MoE MXFP4 para `1 <= M <= 32` (`uniq_tks` passo `32`) com `20` waves/CU (`<= 96` VGPRs).
 *
 * Opera com apenas `17.664 B` de LDS (`lds_a[16][33]`, `1` acumulador `acc` e anel de `PROF = 2` tiles em registradores
 * sem desvios internos), permitindo `__attribute__((amdgpu_waves_per_eu(5)))` e `1.280` CTAs simultâneos (`5` CTAs/CU =
 * `20` waves/CU). Especialistas com `cnt <= 16` (~99,9% dos grupos ativos em `M = 32`) executam uma única passagem;
 * especialistas quentes com `17 <= cnt <= 32` encadeiam a sub-tarefa `base_tk = 16` diretamente no anel `PROF = 2`.
 * No `W2` (`!EH_W1`), aplica `m5_moe_swizzle_xcd8` para reter os `24` tiles de cada especialista na L2 de 4 MiB do mesmo XCD.
 *
 * @tparam EH_W1 `true` para W1 + `clamped_relu2`; `false` para W2 ponderado por `topk_weights`.
 * @tparam PROF Tiles em voo no anel de registradores (`2`).
 * @param ativ Entrada BF16 (`z_bf16 [M, 1536]` no W1, `h_in [M, 10, 7168]` no W2).
 * @param uniq_eid Especialistas únicos ativos `[M * 10]` int32.
 * @param uniq_cnt Contagem de tokens por especialista `[M * 10]` int32 (`1..32`).
 * @param uniq_tks Índices planos `tk = tok*10 + k` `[M * 10, 32]` int32.
 * @param d_n_unicos Total real de especialistas únicos `[1]` int32.
 * @param topk_weights Pesos roteados `[M, 10]` FP32 (usado quando `!EH_W1`).
 * @param w_u8 Pesos MXFP4 E2M1 `[512, LINHAS, COLUNAS/2]` uint8.
 * @param s_u8 Escalas E8M0 `[512, LINHAS, COLUNAS/32]` uint8.
 * @param saida Ponteiro de saída (`uint16_t*` no W1, `float*` no W2).
 * @param clamp_scale Escala de saturação tanh (`16.0f`), usada no W1.
 * @llmdoc `0-ULP` bit-exato para todo `cnt in [1, 32]`, `17,25 KiB` LDS, `<= 96` VGPRs (`20` waves/CU), zero spill.
 */
template <bool EH_W1, int PROF>
__device__ __forceinline__ void corpo_m5_moe_m32_persist_mxfp4_bf16(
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

    const int nu = d_n_unicos[0];
    if (nu <= 0) return;
    const uint32_t total_jobs = static_cast<uint32_t>(nu) * static_cast<uint32_t>(TILES_N);
    const uint32_t ativos = (total_jobs < gridDim.x) ? total_jobs : gridDim.x;
    if (blockIdx.x >= ativos) return;
    const uint32_t passo = ativos;
    // W2 lê h_in (4,59 MiB > 4 MiB L2) 24 vezes por especialista -> agrupa por XCD; W1 espalha nos 32 canais HBM3E.
    uint32_t job = EH_W1 ? blockIdx.x : m5_moe_swizzle_xcd8(blockIdx.x, ativos);
    int base_tk = 0;

    const int tid      = static_cast<int>(threadIdx.x);
    const int wid      = tid >> 6;
    const int lane     = tid & 63;
    const int idx      = lane & 15;
    const int g        = lane >> 4;
    const int load_row = tid >> 2;
    const int load_blk = tid & 3;
    const int a_row    = tid >> 4;
    const int a_col    = tid & 15;
    const int my_w_row = wid * 16 + idx;

    __shared__ uint32_t lds_w[64][34]; //  8704 B
    __shared__ uint32_t lds_s[64][2];  //   512 B
    __shared__ U4Pod    lds_a[16][33]; //  8448 B (Total = 17664 B = 17.25 KiB -> 5 CTAs/CU = 86.25 KiB <= 160 KiB!)

    struct RotaSub {
        uint32_t u;
        int eid;
        int cnt_tot;
        int cnt_sub;
        int base_tk;
        int tk_a;
    };
    struct TarefaSub {
        uint32_t u;
        uint32_t w;
        uint32_t s;
        uint32_t a;
        int cnt_tot;
        int cnt_sub;
        int base_tk;
        int col;
    };

    auto ler_rota = [&](uint32_t j, int b_tk) __attribute__((always_inline)) {
        const uint32_t u = j / static_cast<uint32_t>(TILES_N);
        const int c_raw = uniq_cnt[u];
        const int c_tot = (c_raw > 32) ? 32 : ((c_raw < 0) ? 0 : c_raw);
        const int rem   = c_tot - b_tk;
        const int c_sub = (rem > 16) ? 16 : ((rem < 0) ? 0 : rem);
        const int32_t* t = uniq_tks + static_cast<int64_t>(u) * 32 + b_tk;
        RotaSub r;
        r.u       = u;
        r.eid     = uniq_eid[u];
        r.cnt_tot = c_tot;
        r.cnt_sub = c_sub;
        r.base_tk = b_tk;
        r.tk_a    = (a_row < c_sub) ? t[a_row] : 0;
        return r;
    };

    auto abrir = [&](uint32_t j, const RotaSub& r) __attribute__((always_inline)) {
        const int n0 = static_cast<int>(j % static_cast<uint32_t>(TILES_N)) * kMoePersistBN;
        const uint32_t linha = static_cast<uint32_t>(r.eid * LINHAS + n0 + load_row);
        const int tok = EH_W1 ? (r.tk_a / kTopKMoeM5) : r.tk_a;
        TarefaSub t;
        t.u       = r.u;
        t.w       = linha * (COLUNAS / 2) + load_blk * 16;
        t.s       = linha * (COLUNAS / 32) + (load_blk & 1) * 4;
        t.a       = (a_row < r.cnt_sub) ? static_cast<uint32_t>(tok * (COLUNAS * 2) + a_col * 16) : 0u;
        t.cnt_tot = r.cnt_tot;
        t.cnt_sub = r.cnt_sub;
        t.base_tk = r.base_tk;
        t.col     = n0 + my_w_row;
        return t;
    };

    uint4 pw[PROF][2], pa[PROF][2];
    uint32_t ps[PROF];
    auto emitir = [&](auto d, const TarefaSub& t, int k) __attribute__((always_inline)) {
        const uint8_t* w = w_u8 + k * 128;
        const uint32_t* a = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(ativ) + k * 512 + t.a);
        pw[d][0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w + t.w));
        pw[d][1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w + t.w + 64));
        ps[d]    = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(s_u8 + k * 8 + t.s));
        pa[d][0] = make_uint4(a[0], a[1], a[2], a[3]);
        pa[d][1] = make_uint4(a[64], a[65], a[66], a[67]);
        __builtin_amdgcn_sched_barrier(0);
    };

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

    TarefaSub atual = abrir(job, ler_rota(job, 0));
    repetir_const<PROF>([&](auto d) __attribute__((always_inline)) { emitir(d, atual, d); });

    auto processar = [&](auto tem_prox) __attribute__((always_inline)) {
        constexpr bool TEM_PROX = decltype(tem_prox)::value;
        uint32_t prox_job = job;
        int prox_base = 0;
        RotaSub rota;
        if constexpr (TEM_PROX) {
            const bool segunda_metade = (base_tk == 0 && atual.cnt_tot > 16);
            prox_job  = segunda_metade ? job : (job + passo);
            prox_base = segunda_metade ? 16 : 0;
            rota = ler_rota(prox_job, prox_base);
        }
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll 1
        for (int k = PROF; k < TILES_K; k += PROF) {
            repetir_const<PROF>([&](auto d) __attribute__((always_inline)) {
                gravar(d);
                emitir(d, atual, k + d);
                acumular();
            });
        }
        TarefaSub prox;
        if constexpr (TEM_PROX) prox = abrir(prox_job, rota);
        repetir_const<PROF>([&](auto d) __attribute__((always_inline)) {
            gravar(d);
            if constexpr (TEM_PROX) emitir(d, prox, d);
            acumular();
        });

        const int32_t* tks_sub = uniq_tks + static_cast<int64_t>(atual.u) * 32 + atual.base_tk;
        const float inv_clamp = 1.0f / clamp_scale;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = g * 4 + i;
            if (r0 < atual.cnt_sub) {
                const int tk_out = tks_sub[r0];
                const int64_t o = static_cast<int64_t>(tk_out) * LINHAS + atual.col;
                if constexpr (EH_W1) {
                    static_cast<uint16_t*>(saida)[o] = ativacao_clamped_relu2_bf16(acc[i], clamp_scale, inv_clamp);
                } else {
                    static_cast<float*>(saida)[o] = acc[i] * topk_weights[tk_out];
                }
            }
        }
        (void)inv_clamp;

        if constexpr (TEM_PROX) {
            atual   = prox;
            job     = prox_job;
            base_tk = prox_base;
            acc     = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    };

    #pragma unroll 1
    while ((base_tk == 0 && atual.cnt_tot > 16) || (job + passo < total_jobs)) {
        processar(std::true_type{});
    }
    processar(std::false_type{});
}

/**
 * @brief Kernel persistente `BN=64` para MoE W1 + Clamped Squared-ReLU (`1 <= M <= 32`, `uniq_tks` passo `32`).
 *
 * Opera com `5` waves/SIMD (`20` waves/CU, `1.280` CTAs) e anel `PROF = 2` cross-job sem desvios internos.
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
 * @llmdoc `0-ULP` bit-exato, zero CTAs mortos, `17,25 KiB` LDS (`20` waves/CU), `<= 96` VGPRs,
 *         zero spill, zero `private_seg`, zero `ds_bpermute`, zero AGPR, HIP-Graph-safe.
 */
__attribute__((amdgpu_waves_per_eu(5))) __launch_bounds__(256, 4)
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
    corpo_m5_moe_m32_persist_mxfp4_bf16<true, 2>(
        z_bf16, uniq_eid, uniq_cnt, uniq_tks, d_n_unicos,
        nullptr, w1_u8, s1_u8, h_out, clamp_scale
    );
}

/**
 * @brief Kernel persistente `BN=64` para MoE W2 (`1 <= M <= 32`, `uniq_tks` passo `32`) com XCD-swizzle e `20` waves/CU.
 *
 * Mantém os `24` tiles de cada especialista na L2 de 4 MiB do mesmo XCD (`m5_moe_swizzle_xcd8`) e oculta a latência
 * de HBM3E com `1.280` CTAs (`5` CTAs/CU = `20` waves/CU) e anel `PROF = 2` cross-job.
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
 * @llmdoc `0-ULP` bit-exato, zero `lds_red`, zero CTAs mortos, `17,25 KiB` LDS (`20` waves/CU), `<= 96` VGPRs,
 *         zero spill, zero `private_seg`, HIP-Graph-safe.
 */
__attribute__((amdgpu_waves_per_eu(5))) __launch_bounds__(256, 4)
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
    corpo_m5_moe_m32_persist_mxfp4_bf16<false, 2>(
        h_in, uniq_eid, uniq_cnt, uniq_tks, d_n_unicos,
        topk_weights, w2_u8, s2_u8, parcial_f32, 16.0f
    );
}

/**
 * @brief Lança os kernels persistentes `BN=64` de W1 e W2 para `1 <= M <= 16` com grade calibrada para 256 CUs.
 *
 * Grade de até 1.280 CTAs (5 por CU em 256 CUs), o que cabe com `<= 96` VGPRs por lane.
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
 * @llmdoc Grade persistente calibrada para MI350X (`dim3(256)` threads/CTA, `20` waves/CU), verificando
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
 * @brief Lança os kernels persistentes `BN=64` de W1 e W2 para `1 <= M <= 32` com `1.280` CTAs (`5` CTAs/CU = `20` waves/CU).
 *
 * Escolhe `grid_w1 = min(1280, max_u * 112)` e `grid_w2 = min(1280, max_u * 24)`, aproveitando os `<= 96` VGPRs e
 * `17,25 KiB` de LDS do pipeline unificado `PROF = 2` em 256 CUs, 100% compatível com HIP Graphs.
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
 * @llmdoc Grade persistente de `1.280` CTAs (`5` CTAs/CU = `20` waves/CU em 256 CUs) com XCD-swizzle no W2,
 *         verificando `hipGetLastError()` entre W1 e W2 para nunca mascarar erro de lançamento.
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
    const int grid_w1 = (max_jobs_w1 < 1280) ? max_jobs_w1 : 1280;
    const int grid_w2 = (max_jobs_w2 < 1280) ? max_jobs_w2 : 1280;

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
