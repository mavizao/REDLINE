/**
 * @file mistral5_dsa_prologo.cuh
 * @brief Prólogo do bloco DSA no decode em dois lançamentos: projeções (`QKV + idx` e `q` do indexador) e escritas de cache.
 *
 * O grafo tinha uma cadeia de seis nós entre a leitura do resíduo e os scores do indexador, embora os ramos sejam
 * independentes: `qkv_idx` depende só de `x_mixer`, e `q_idx` depende só da LayerNorm de `x_mixer` (gravada agora por
 * `kernel_m5_wide_write_read_norm_bf16`). Aqui cada par independente divide a grade de um único lançamento, sem recálculo.
 * @llmdoc Aritmética e ordem de redução idênticas às dos kernels separados (`0-ULP`), zero spill, zero `ds_bpermute`.
 */
#pragma once

static constexpr int kDsaQkvIdxDimM5 = 8840;  // 8192 Q + 256 K + 256 V + 128 ik + 8 iw
static constexpr int kDsaIdxQDimM5   = 1024;  // 8 cabeças * 128
static constexpr int kDsaIdxQSplitM5 = 4;     // fatias em K do `q` do indexador quando M >= 2

/**
 * @brief Projeções `qkv_idx [M, 8840]` e `q_idx` do indexador (`N=1024`) no mesmo lançamento, para `2 <= M <= 16`.
 *
 * Grade: `553` CTAs para `qkv_idx` (16 linhas cada, K inteiro) + `64 * 4` CTAs para `q_idx` (Split-K=4, parciais FP32).
 *
 * @param x Entrada `x_mixer [M, 5632]` BF16.
 * @param w_qkv Pesos `[8840, 5632]` BF16.
 * @param qkv_out Saída `[M, 8840]` BF16.
 * @param x_ln LayerNorm de `x_mixer` `[M, 5632]` BF16.
 * @param w_qb Pesos `wq_b [1024, 5632]` BF16.
 * @param qb_parc Parciais `[M, 4, 1024]` FP32, somadas por `kernel_m5_dsa_gravar_kv_idx_fp8`.
 * @param M Tokens.
 * @llmdoc 20,5 KiB de LDS por CTA (4 CTAs por CU); mesma sequência de MFMA dos kernels `m16_nt` e `m16_sk_fase1_nt`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_projetar_qkv_qb_mfma_nt(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_qkv,
    uint16_t* __restrict__ qkv_out,
    const uint16_t* __restrict__ x_ln,
    const uint16_t* __restrict__ w_qb,
    float* __restrict__ qb_parc,
    int M
) {
    constexpr int kCtasQkv = (kDsaQkvIdxDimM5 + 15) / 16;
    constexpr int kCtasQb  = kDsaIdxQDimM5 / 16;
    constexpr int kTiles   = kDimOcultaM5 / 256;

    const int bx = static_cast<int>(blockIdx.x);
    const bool eh_qkv = bx < kCtasQkv;
    const int  resto  = bx - kCtasQkv;
    const int  sp     = eh_qkv ? 0 : resto / kCtasQb;
    const int  n0     = (eh_qkv ? bx : resto % kCtasQb) * 16;
    const int  N      = eh_qkv ? kDsaQkvIdxDimM5 : kDsaIdxQDimM5;
    const int  ku_ini = eh_qkv ? 0 : ((sp * kTiles) / kDsaIdxQSplitM5) * 32;
    const int  ku_fim = eh_qkv ? kTiles * 32 : (((sp + 1) * kTiles) / kDsaIdxQSplitM5) * 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int idx = lane & 15;
    const int g   = lane >> 4;
    const int load_row = tid >> 4;
    const int load_col = tid & 15;

    const int w_row_raw = n0 + load_row;
    const int w_row = (w_row_raw < N) ? w_row_raw : (N - 1);
    const int x_row = (load_row < M) ? load_row : 0;
    const uint4* w_ptr = reinterpret_cast<const uint4*>((eh_qkv ? w_qkv : w_qb) + static_cast<int64_t>(w_row) * kDimOcultaM5);
    const uint4* x_ptr = reinterpret_cast<const uint4*>((eh_qkv ? x : x_ln) + static_cast<int64_t>(x_row) * kDimOcultaM5);

    __shared__ uint4 lds_w[16][33];
    __shared__ uint4 lds_x[16][33];
    __shared__ float lds_red[4][16][16];

    const int k0 = wid * 8 + g;
    const int k1 = wid * 8 + 4 + g;
    F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 pw0 = carregar_u4_nt(w_ptr + ku_ini + load_col);
    uint4 pw1 = carregar_u4_nt(w_ptr + ku_ini + load_col + 16);
    uint4 px0 = x_ptr[ku_ini + load_col];
    uint4 px1 = x_ptr[ku_ini + load_col + 16];
    #pragma unroll 1
    for (int ku_prox = ku_ini + 32; ; ku_prox += 32) {
        lds_w[load_row][load_col]      = pw0;
        lds_w[load_row][load_col + 16] = pw1;
        lds_x[load_row][load_col]      = px0;
        lds_x[load_row][load_col + 16] = px1;
        __syncthreads();
        const bool ha_prox = ku_prox < ku_fim;
        if (ha_prox) {
            pw0 = carregar_u4_nt(w_ptr + ku_prox + load_col);
            pw1 = carregar_u4_nt(w_ptr + ku_prox + load_col + 16);
            px0 = x_ptr[ku_prox + load_col];
            px1 = x_ptr[ku_prox + load_col + 16];
        }
        const uint4 a0 = lds_x[idx][k0];
        const uint4 b0 = lds_w[idx][k0];
        const uint4 a1 = lds_x[idx][k1];
        const uint4 b1 = lds_w[idx][k1];
        acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);
        acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
        __syncthreads();
        if (!ha_prox) break;
    }

    lds_red[wid][g * 4 + 0][idx] = acc[0];
    lds_red[wid][g * 4 + 1][idx] = acc[1];
    lds_red[wid][g * 4 + 2][idx] = acc[2];
    lds_red[wid][g * 4 + 3][idx] = acc[3];
    __syncthreads();

    if (wid == 0) {
        const int col = n0 + idx;
        if (col < N) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int out_r = g * 4 + i;
                if (out_r < M) {
                    const float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                      (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                    if (eh_qkv) {
                        qkv_out[static_cast<int64_t>(out_r) * N + col] = f32_para_bf16(val);
                    } else {
                        qb_parc[(static_cast<int64_t>(out_r) * kDsaIdxQSplitM5 + sp) * N + col] = val;
                    }
                }
            }
        }
    }
}

/**
 * @brief Projeções `qkv_idx` e `q_idx` no mesmo lançamento para `M == 1` (`1105` CTAs de 8 linhas + `256` CTAs de 4 linhas).
 *
 * @param x Entrada `x_mixer [1, 5632]` BF16.
 * @param w_qkv Pesos `[8840, 5632]` BF16.
 * @param qkv_out Saída `[1, 8840]` BF16.
 * @param x_ln LayerNorm de `x_mixer` `[1, 5632]` BF16.
 * @param w_qb Pesos `wq_b [1024, 5632]` BF16.
 * @param qb_out Saída `[1, 1024]` BF16.
 * @llmdoc Corpos compartilhados com `kernel_m5_gemv_bf16_nt` e `kernel_m5_gemv_bf16_narrow4_nt` (`0-ULP`).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_projetar_qkv_qb_gemv_nt(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_qkv,
    uint16_t* __restrict__ qkv_out,
    const uint16_t* __restrict__ x_ln,
    const uint16_t* __restrict__ w_qb,
    uint16_t* __restrict__ qb_out
) {
    constexpr int kCtasQkv = (kDsaQkvIdxDimM5 + 7) / 8;
    const int bx = static_cast<int>(blockIdx.x);
    if (bx < kCtasQkv) {
        corpo_gemv_bf16_nt<true>(bx, x, w_qkv, qkv_out, kDsaQkvIdxDimM5, kDimOcultaM5, 0, 16.0f);
    } else {
        corpo_gemv_bf16_narrow4_nt(bx - kCtasQkv, x_ln, w_qb, qb_out, kDsaIdxQDimM5, kDimOcultaM5);
    }
}

/**
 * @brief Escritas de cache do DSA (K, V e K do indexador) e soma das parciais de `q_idx` em um único lançamento.
 *
 * Os `M` primeiros CTAs gravam um token cada: waves 0..7 quantizam os quatro grupos de 128 de K e V em paralelo, e as
 * waves 8..9 fazem LayerNorm + FP8 do K do indexador. Os `2 * M` CTAs seguintes (só com `qb_parc`) somam as 4 fatias.
 *
 * @param qkv_idx Tensor fundido `[M, 8840]` BF16.
 * @param kv_cache Cache paginado FP8 `[num_pags, tam_pag, 528]`.
 * @param ln_w Peso da LayerNorm `[128]` BF16.
 * @param ln_b Viés da LayerNorm `[128]` BF16.
 * @param idx_cache Cache paginado `[num_pags, tam_pag, 132]`.
 * @param slot_map Índice físico plano por token `[M]`.
 * @param qb_parc Parciais `[M, 4, 1024]` FP32 ou `nullptr`.
 * @param qb_out Saída `q_idx [M, 1024]` BF16.
 * @param eps Épsilon da LayerNorm.
 * @param amax_floor Piso de amax do indexador.
 * @param M Tokens.
 * @param tam_pag Tokens por página.
 * @llmdoc Uma ida à memória no lugar de quatro em série; `0-ULP` frente a `dsa_kv_write` + `dsa_indexer_k_write` + `sk_fase2`.
 */
__launch_bounds__(640, 1)
__global__ void kernel_m5_dsa_gravar_kv_idx_fp8(
    const uint16_t* __restrict__ qkv_idx,
    uint8_t* __restrict__ kv_cache,
    const uint16_t* __restrict__ ln_w,
    const uint16_t* __restrict__ ln_b,
    uint8_t* __restrict__ idx_cache,
    const int32_t* __restrict__ slot_map,
    const float* __restrict__ qb_parc,
    uint16_t* __restrict__ qb_out,
    float eps,
    float amax_floor,
    int M,
    int tam_pag
) {
    const int bx  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..639
    if (bx >= M) {
        const int r   = bx - M;
        const int tok = r >> 1;
        const int col = (r & 1) * 640 + tid;
        if (col >= kDsaIdxQDimM5) return;
        const float* base = qb_parc + static_cast<int64_t>(tok) * kDsaIdxQSplitM5 * kDsaIdxQDimM5 + col;
        float s = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < kDsaIdxQSplitM5; ++sp) s += base[sp * kDsaIdxQDimM5];
        qb_out[static_cast<int64_t>(tok) * kDsaIdxQDimM5 + col] = f32_para_bf16(s);
        return;
    }

    const int slot = slot_map[bx];
    if (slot < 0) return;
    const int64_t pos = static_cast<int64_t>(slot / tam_pag) * tam_pag + slot % tam_pag;

    const int  grp    = tid >> 7;        // 0..1 = K, 2..3 = V, 4 = K do indexador
    const int  e      = tid & 127;
    const int  meia   = (tid >> 6) & 1;
    const int  lane   = tid & 63;
    const bool eh_idx = grp == 4;
    const float v = bf16_para_f32(qkv_idx[static_cast<int64_t>(bx) * kDsaQkvIdxDimM5 + kDsaOffKM5 + tid]);

    __shared__ float lds_sum[2];
    __shared__ float lds_var[2];
    __shared__ float lds_max[5][2];

    const float r1 = eh_idx ? reduzir_soma_wave64(v) : reduzir_max_wave64(fabsf(v));
    if (lane == 0) {
        if (eh_idx) lds_sum[meia] = r1;
        else        lds_max[grp][meia] = r1;
    }
    __syncthreads();

    float val = v;
    if (eh_idx) {
        const float mean = (lds_sum[0] + lds_sum[1]) * (1.0f / 128.0f);
        val = v - mean;
        const float wv = reduzir_soma_wave64(val * val);
        if (lane == 0) lds_var[meia] = wv;
    }
    __syncthreads();
    if (eh_idx) {
        const float inv = rsqrtf((lds_var[0] + lds_var[1]) * (1.0f / 128.0f) + eps);
        val = bf16_para_f32(f32_para_bf16(val * inv * bf16_para_f32(ln_w[e]) + bf16_para_f32(ln_b[e])));
        const float wm = reduzir_max_wave64(fabsf(val));
        if (lane == 0) lds_max[4][meia] = wm;
    }
    __syncthreads();

    const float m0 = lds_max[grp][0];
    const float m1 = lds_max[grp][1];
    const float amax = (isnan(m0) || isnan(m1)) ? NAN : fmaxf(m0, m1);
    const uint8_t e8 = amax_para_e8m0(amax, eh_idx ? amax_floor : 0.0f);
    const float sc   = e8m0_para_f32(e8);
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint8_t* linha = eh_idx ? (idx_cache + pos * 132) : (kv_cache + pos * kDsaFp8LinhaBytes);
    linha[eh_idx ? e : tid] = f32_para_fp8_e4m3fn(val * inv_sc);
    if (e == 0) {
        float* escalas = reinterpret_cast<float*>(linha + (eh_idx ? 128 : 512));
        escalas[eh_idx ? 0 : grp] = sc;
    }
}

/**
 * @brief Lança as projeções `qkv_idx` e `q_idx` do DSA para `1 <= M <= 16`.
 * @return Código `hipError_t` (`-1` se parâmetros inválidos).
 * @llmdoc Em `M >= 2`, `q_idx` sai como parciais em `qb_parc` e é somado por `mk_m5_dsa_gravar_kv_idx_fp8`.
 */
extern "C" int mk_m5_dsa_projetar_qkv_qb_bf16(
    const void* x, const void* w_qkv, void* qkv_out,
    const void* x_ln, const void* w_qb, void* qb_parc, void* qb_out,
    int M, void* stream
) {
    if (!x || !w_qkv || !qkv_out || !x_ln || !w_qb || !qb_parc || !qb_out || M < 1 || M > 16) return -1;
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const unsigned ctas_qkv = (kDsaQkvIdxDimM5 + 15) / 16;
    if (M == 1) {
        hipLaunchKernelGGL(
            kernel_m5_dsa_projetar_qkv_qb_gemv_nt, dim3((kDsaQkvIdxDimM5 + 7) / 8 + kDsaIdxQDimM5 / 4), dim3(256), 0, st,
            static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(w_qkv), static_cast<uint16_t*>(qkv_out),
            static_cast<const uint16_t*>(x_ln), static_cast<const uint16_t*>(w_qb), static_cast<uint16_t*>(qb_out)
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_dsa_projetar_qkv_qb_mfma_nt,
            dim3(ctas_qkv + (kDsaIdxQDimM5 / 16) * kDsaIdxQSplitM5), dim3(256), 0, st,
            static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(w_qkv), static_cast<uint16_t*>(qkv_out),
            static_cast<const uint16_t*>(x_ln), static_cast<const uint16_t*>(w_qb), static_cast<float*>(qb_parc), M
        );
    }
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança as escritas de cache do DSA e, com `qb_parc` não nulo, a soma das parciais de `q_idx`.
 * @return Código `hipError_t` (`-1` se parâmetros inválidos).
 * @llmdoc Substitui `dsa_kv_write_strided_fp8`, `dsa_indexer_k_write_strided_fp8` e `gemm_sk_fase2` no decode do DSA.
 */
extern "C" int mk_m5_dsa_gravar_kv_idx_fp8(
    const void* qkv_idx, void* kv_cache, const void* ln_w, const void* ln_b, void* idx_cache, const void* slot_map,
    const void* qb_parc, void* qb_out, float eps, float amax_floor, int M, int tam_pag, void* stream
) {
    if (!qkv_idx || !kv_cache || !ln_w || !ln_b || !idx_cache || !slot_map || M < 1 || tam_pag <= 0) return -1;
    if (qb_parc && !qb_out) return -1;
    hipLaunchKernelGGL(
        kernel_m5_dsa_gravar_kv_idx_fp8, dim3(qb_parc ? 3 * M : M), dim3(640), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qkv_idx), static_cast<uint8_t*>(kv_cache), static_cast<const uint16_t*>(ln_w),
        static_cast<const uint16_t*>(ln_b), static_cast<uint8_t*>(idx_cache), static_cast<const int32_t*>(slot_map),
        static_cast<const float*>(qb_parc), static_cast<uint16_t*>(qb_out), eps, amax_floor, M, tam_pag
    );
    return static_cast<int>(hipGetLastError());
}
