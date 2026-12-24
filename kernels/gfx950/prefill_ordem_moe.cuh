/**
 * @file prefill_ordem_moe.cuh
 * @brief Roteamento do MoE no prefill dos Qwen: top-K com histograma por fatia de tokens e ordenação por expert em um lançamento.
 *
 * O histograma por fatia dá a cada CTA de ordenação a base de cada expert, então nenhum CTA espera outro.
 * @llmdoc Incluído por `prefill.hip` depois dos auxiliares BF16. Zero spill e zero `ds_bpermute`.
 */
#pragma once

static constexpr uint32_t kFatiasOrdemMoe = 32u;  // fatias contíguas de tokens; uma por CTA de ordenação

/** @brief Tokens por fatia: `ceil(L / 32)`. */
__host__ __device__ __forceinline__ uint32_t tokens_por_fatia_moe(uint32_t L) {
    return (L + kFatiasOrdemMoe - 1u) / kFatiasOrdemMoe;
}

/**
 * @brief Top-K, softmax e histograma por fatia `cnts[E][32]`.
 *
 * Empate no top-K fica com o menor índice de expert, como em `torch.topk(..., sorted=True)`.
 *
 * @tparam E Experts (`512` ou `256`).
 * @tparam K Experts por token (`10` ou `8`).
 * @param logits Logits do roteador `[L, passo]` BF16.
 * @param ids Saída `[L, K]` int32.
 * @param pesos Saída `[L, K]` FP32.
 * @param cnts Histograma `[E, 32]` int32, zerado antes do lançamento.
 * @param L Tokens.
 * @param passo Colunas de `logits`.
 * @llmdoc Cada CTA atende uma única fatia (`blockIdx % 32`), e por isso soma o histograma dela em uma coluna só.
 */
template <uint32_t E, uint32_t K>
__global__ __launch_bounds__(256, 4) void kernel_moe_prefill_topk_hist_fatias_bf16(
    const uint16_t* __restrict__ logits,
    int32_t* __restrict__ ids,
    float* __restrict__ pesos,
    int32_t* __restrict__ cnts,
    uint32_t L,
    uint32_t passo
) {
    constexpr uint32_t ELEMS = E >> 6;
    __shared__ uint32_t s_hist[E];
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < E; e += 256u) s_hist[e] = 0u;
    __syncthreads();

    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t fatia = blockIdx.x % kFatiasOrdemMoe;
    const uint32_t por_fatia = tokens_por_fatia_moe(L);
    const uint32_t salto = (gridDim.x / kFatiasOrdemMoe) * 4u;
    const uint32_t fim = min(L, (fatia + 1u) * por_fatia);

    for (uint32_t tok = fatia * por_fatia + (blockIdx.x / kFatiasOrdemMoe) * 4u + wave; tok < fim; tok += salto) {
        const uint16_t* row = logits + uint64_t(tok) * passo;
        uint32_t ch[ELEMS];
        uint32_t local_max = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < ELEMS; ++i) {
            const uint32_t eid = (i << 6) + lane;
            ch[i] = (uint32_t(bf16_para_ord16_topk(row[eid])) << 16) | (0xffffu - eid);
            if (ch[i] > local_max) local_max = ch[i];
        }
        uint32_t my_id = 0u;
        float my_val = 0.0f;
        float max_v = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t best = reduzir_max_u32_wave64(local_max);
            const uint32_t best_eid = 0xffffu - (best & 0xffffu);
            const float best_val = ord16_topk_para_f32(uint16_t(best >> 16));
            if (k == 0u) max_v = best_val;
            if (lane == k) {
                my_id = best_eid;
                my_val = best_val;
            }
            if (lane == (best_eid & 63u)) {
                const uint32_t slot = best_eid >> 6;
                uint32_t novo_max = 0u;
                #pragma unroll
                for (uint32_t i = 0u; i < ELEMS; ++i) {
                    if (i == slot) ch[i] = 0u;
                    if (ch[i] > novo_max) novo_max = ch[i];
                }
                local_max = novo_max;
            }
        }
        const float e_val = (lane < K) ? expf(my_val - max_v) : 0.0f;
        const float sum_e = reduzir_soma_16(e_val);
        if (lane < K) {
            const uint64_t pos = uint64_t(tok) * K + lane;
            ids[pos] = int32_t(my_id);
            pesos[pos] = e_val / sum_e;
            atomicAdd(&s_hist[my_id], 1u);
        }
    }
    __syncthreads();
    for (uint32_t e = tid; e < E; e += 256u) {
        const uint32_t c = s_hist[e];
        if (c > 0u) atomicAdd(&cnts[e * kFatiasOrdemMoe + fatia], int32_t(c));
    }
}

/**
 * @brief Ordenação estável dos pares `(token, expert)` por expert e lista de tarefas `BM=64`, em um lançamento de 33 CTAs.
 *
 * Os CTAs `0..31` gravam a sua fatia: a base de cada expert sai do histograma global, sem esperar outro CTA.
 * O CTA `32` escreve `(expert, início, contagem)` de cada bloco e o total de blocos.
 *
 * @tparam E Experts (`512` ou `256`).
 * @tparam K Experts por token (`10` ou `8`).
 * @param ids Experts por token `[L, K]` int32.
 * @param pesos Pesos por token `[L, K]` FP32.
 * @param cnts Histograma por fatia `[E, 32]` int32.
 * @param ordem Saída `[L * K]` int64 com a posição original (`token * K + rota`) de cada posição ordenada.
 * @param tok_ord Saída `[L * K]` int64 com o token de cada posição ordenada.
 * @param w_ord Saída `[L * K]` FP32 com o peso de cada posição ordenada.
 * @param t_e Saída com o expert de cada bloco.
 * @param t_m0 Saída com a posição inicial de cada bloco.
 * @param t_cnt Saída com as linhas de cada bloco.
 * @param n_tar Saída com a quantidade de blocos.
 * @param L Tokens.
 * @llmdoc A ordem é a mesma de `argsort` estável: fatia, wave, linha e lane crescem com a posição original.
 */
template <uint32_t E, uint32_t K>
__global__ __launch_bounds__(256, 4) void kernel_moe_prefill_ordenar_tarefas(
    const int32_t* __restrict__ ids,
    const float* __restrict__ pesos,
    const int32_t* __restrict__ cnts,
    int64_t* __restrict__ ordem,
    int64_t* __restrict__ tok_ord,
    float* __restrict__ w_ord,
    int32_t* __restrict__ t_e,
    int32_t* __restrict__ t_m0,
    int32_t* __restrict__ t_cnt,
    int32_t* __restrict__ n_tar,
    uint32_t L
) {
    constexpr uint32_t M = E / 256u;              // experts por thread
    constexpr uint32_t BITS = (E == 512u) ? 9u : 8u;
    __shared__ uint32_t s_soma[2][256][2 * M];    // prefixos de linhas e de blocos, em dois lados
    __shared__ uint32_t s_pos[4][E];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t fatia = blockIdx.x;

    uint32_t total[M];
    uint32_t antes[M];
    uint32_t pre[2 * M];
    uint4 h[M][8];
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) {
        const uint4* p = reinterpret_cast<const uint4*>(cnts + (tid + m * 256u) * kFatiasOrdemMoe);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) h[m][i] = p[i];
    }
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) {
        total[m] = 0u;
        antes[m] = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t v[4] = {h[m][i].x, h[m][i].y, h[m][i].z, h[m][i].w};
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                total[m] += v[c];
                antes[m] += (i * 4u + c < fatia) ? v[c] : 0u;
            }
        }
        pre[2u * m] = total[m];
        pre[2u * m + 1u] = (total[m] + 63u) >> 6;
    }

    // Prefixo inclusivo entre as 256 threads (Hillis-Steele em LDS, dois lados).
    uint32_t lado = 0u;
    #pragma unroll 1
    for (uint32_t salto = 1u; salto < 256u; salto <<= 1) {
        #pragma unroll
        for (uint32_t q = 0u; q < 2u * M; ++q) s_soma[lado][tid][q] = pre[q];
        __syncthreads();
        if (tid >= salto) {
            #pragma unroll
            for (uint32_t q = 0u; q < 2u * M; ++q) pre[q] += s_soma[lado][tid - salto][q];
        }
        lado ^= 1u;
    }
    #pragma unroll
    for (uint32_t q = 0u; q < 2u * M; ++q) s_soma[lado][tid][q] = pre[q];
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        #pragma unroll
        for (uint32_t m = 0u; m < M; ++m) s_pos[w][tid + m * 256u] = 0u;
    }
    __syncthreads();
    uint32_t ini[M];
    uint32_t bloco[M];
    uint32_t soma_lin = 0u;
    uint32_t soma_blk = 0u;
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) {
        ini[m] = soma_lin + pre[2u * m] - total[m];
        bloco[m] = soma_blk + pre[2u * m + 1u] - ((total[m] + 63u) >> 6);
        soma_lin += s_soma[lado][255][2u * m];
        soma_blk += s_soma[lado][255][2u * m + 1u];
    }

    if (fatia == kFatiasOrdemMoe) {
        if (tid == 0u) *n_tar = int32_t(soma_blk);
        #pragma unroll
        for (uint32_t m = 0u; m < M; ++m) {
            #pragma unroll 1
            for (uint32_t b = 0u; b * 64u < total[m]; ++b) {
                t_e[bloco[m] + b] = int32_t(tid + m * 256u);
                t_m0[bloco[m] + b] = int32_t(ini[m] + b * 64u);
                t_cnt[bloco[m] + b] = int32_t(min(total[m] - b * 64u, 64u));
            }
        }
        return;
    }

    const uint32_t chaves = tokens_por_fatia_moe(L) * K;
    const uint32_t por_wave = ((chaves + 255u) >> 8) << 6;  // múltiplo de 64
    const uint32_t c0 = fatia * chaves + wave * por_wave;
    const uint32_t fim = min(L * K, min(c0 + por_wave, (fatia + 1u) * chaves));

    #pragma unroll 1
    for (uint32_t c = c0; c < fim; c += 64u) {
        if (c + lane < fim) atomicAdd(&s_pos[wave][uint32_t(ids[c + lane])], 1u);
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t e = tid + m * 256u;
        const uint32_t n0 = s_pos[0][e];
        const uint32_t n1 = s_pos[1][e];
        const uint32_t n2 = s_pos[2][e];
        const uint32_t base = ini[m] + antes[m];
        s_pos[0][e] = base;
        s_pos[1][e] = base + n0;
        s_pos[2][e] = base + n0 + n1;
        s_pos[3][e] = base + n0 + n1 + n2;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t c = c0; c < fim; c += 64u) {
        const uint32_t pos = c + lane;
        if (pos < fim) {
            const uint32_t e = uint32_t(ids[pos]);
            const float peso = pesos[pos];
            uint64_t iguais = __builtin_amdgcn_read_exec();
            #pragma unroll
            for (uint32_t b = 0u; b < BITS; ++b) {
                const bool um = ((e >> b) & 1u) != 0u;
                const uint64_t uns = __builtin_amdgcn_ballot_w64(um);
                iguais &= um ? uns : ~uns;
            }
            const uint32_t antes_l = __builtin_amdgcn_mbcnt_hi(uint32_t(iguais >> 32), __builtin_amdgcn_mbcnt_lo(uint32_t(iguais), 0u));
            const uint32_t destino = s_pos[wave][e] + antes_l;
            if ((iguais >> lane) == 1ull) s_pos[wave][e] = destino + 1u;  // último lane do grupo
            ordem[destino] = int64_t(pos);
            tok_ord[destino] = int64_t(pos / K);
            w_ord[destino] = peso;
        }
    }
}

/** @brief Zera `cnts [E, 32]` e lança `kernel_moe_prefill_topk_hist_fatias_bf16` (`E=512, K=10` ou `E=256, K=8`). */
extern "C" int mk_moe_prefill_topk_hist_fatias_bf16(
    const uint16_t* logits, int32_t* ids, float* pesos, int32_t* cnts, int L, int E, int passo, void* stream_ptr
) {
    if (!logits || !ids || !pesos || !cnts || L <= 0 || passo < E || (E != 512 && E != 256)) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const hipError_t rc = hipMemsetAsync(cnts, 0, size_t(E) * kFatiasOrdemMoe * sizeof(int32_t), stream);
    if (rc != hipSuccess) return int(rc);
    const uint32_t ctas = kFatiasOrdemMoe * min(32u, (tokens_por_fatia_moe(uint32_t(L)) + 3u) >> 2);
    if (E == 512) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(kernel_moe_prefill_topk_hist_fatias_bf16<512u, 10u>), dim3(ctas), dim3(256), 0, stream,
            logits, ids, pesos, cnts, uint32_t(L), uint32_t(passo));
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(kernel_moe_prefill_topk_hist_fatias_bf16<256u, 8u>), dim3(ctas), dim3(256), 0, stream,
            logits, ids, pesos, cnts, uint32_t(L), uint32_t(passo));
    }
    return int(hipGetLastError());
}

/** @brief Lança `kernel_moe_prefill_ordenar_tarefas` (`E=512, K=10` ou `E=256, K=8`). */
extern "C" int mk_moe_prefill_ordenar_tarefas(
    const int32_t* ids, const float* pesos, const int32_t* cnts, int64_t* ordem, int64_t* tok_ord, float* w_ord,
    int32_t* t_e, int32_t* t_m0, int32_t* t_cnt, int32_t* n_tar, int L, int E, void* stream_ptr
) {
    if (!ids || !pesos || !cnts || !ordem || !tok_ord || !w_ord || !t_e || !t_m0 || !t_cnt || !n_tar || L <= 0 || (E != 512 && E != 256)) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (E == 512) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(kernel_moe_prefill_ordenar_tarefas<512u, 10u>), dim3(kFatiasOrdemMoe + 1u), dim3(256), 0,
            stream, ids, pesos, cnts, ordem, tok_ord, w_ord, t_e, t_m0, t_cnt, n_tar, uint32_t(L));
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(kernel_moe_prefill_ordenar_tarefas<256u, 8u>), dim3(kFatiasOrdemMoe + 1u), dim3(256), 0,
            stream, ids, pesos, cnts, ordem, tok_ord, w_ord, t_e, t_m0, t_cnt, n_tar, uint32_t(L));
    }
    return int(hipGetLastError());
}
