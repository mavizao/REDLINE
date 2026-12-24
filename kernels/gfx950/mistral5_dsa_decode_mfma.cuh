#pragma once
/**
 * @file mistral5_dsa_decode_mfma.cuh
 * @brief Kernels CDNA4 (`gfx950` / AMD Instinct MI350X) acelerados por `MFMA 16x16x32_bf16` e `v_cvt_pk_f32_fp8`
 *        para a rota de decode/speculative da atenção esparsa DSA MQA do Mistral 5 Flash MXFP4.
 *
 * Conteúdo:
 * 1. `kernel_m5_dsa_attn_splitkv_mfma_fase1_fp8` + `kernel_m5_dsa_attn_splitkv_mfma_fase1_bf16` +
 *    `mk_m5_dsa_attn_splitkv_mfma_bf16` / `mk_m5_dsa_attn_splitkv_strided_mfma_bf16`:
 *    Fase 1 Split-KV de atenção DSA MQA sobre cache paginado FP8 (`528 B/tok`) e BF16 (`k_cache`/`v_cache` `[num_pags, tam_pag, 256]`
 *    da camada `mtp_layers.0`), processando todas as `32` cabeças Q por CTA (`Grid(n_splits, M)`, `256` threads) com
 *    reúso integral de `K`/`V` em LDS (`BN=64`, swizzle XOR-8) e compatibilidade 100% com `kernel_m5_dsa_attn_splitkv_fase2_bf16`.
 * 2. `kernel_m5_dsa_indexer_scores_decode_mfma_fp8` + `mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8` +
 *    `mk_m5_dsa_indexer_scores_decode_seq_mfma_fp8`:
 *    Pontuações do indexador DSA em decode/spec (`B` requisições × `T in 1..8` tokens contíguos), carregando
 *    `K_idx [64, 128]` FP8 UMA ÚNICA VEZ em LDS por requisição (redução de `T×` no tráfego HBM3E) e multiplicando
 *    as `T * 8` cabeças Q via `MFMA 16x16x32_bf16` com early-exit causal imediato em SGPRs (omitindo escrita `-Inf` na cauda
 *    em `mk_m5_dsa_indexer_scores_decode_seq_mfma_fp8` quando consumido por `mk_m5_dsa_topk_seq_f32`).
 * 3. `kernel_m5_mtp_batch_gather_pass0_ultimo`: compacta o último token aceito de cada vaga no Pass 0 do MTP em lote.
 *
 * Pré-requisito de inclusão:
 * - Deve ser incluído em `mistral5_kernels.hip` após o fechamento do `namespace` anônimo de helpers internos
 *   (para acesso a `bf16_para_f32`, `f32_para_bf16`, `f32x2_para_bf16x2`, `U4Pod`, `u4_para_pod`, `pod_para_u4`,
 *   `F32x2`, `F32x4`, `mfma_f32_16x16x32_bf16_cdna4`, `fp8x2_e4m3fn_para_f32x2`,
 *   `reduzir_max_wave64`, `reduzir_soma_wave64`, `kDsaCabecasQM5`, `kDsaDimCabM5` e `kDsaFp8LinhaBytes`).
 *
 * Restrições ELF/ISA CDNA4 (`gfx950`):
 * - `<= 128` VGPRs, `0` AGPR, `0` spill, `0` `private_segment_fixed_size`, `0` `ds_bpermute`,
 *   `LDS <= 40 KiB` (`Occ=4` em 160 KiB CDNA4), propagação estrita D-R32-1 (`NaN`/`+Inf`).
 *
 * @package kernels.gfx950.mistral5_dsa_decode_mfma
 * @llmdoc Módulo modular CDNA4 para aceleração MFMA da atenção DSA Split-KV e do indexador de decode/spec
 *         no motor `MotorMistral5MI350`.
 */

/**
 * @brief Atenção Split-KV Fase 1 para DSA MQA sobre cache paginado FP8 (`528 B/tok`) via CDNA4 `MFMA 16x16x32_bf16`.
 *
 * Grid: `dim3(n_splits, M)`, CTA = `256` threads (`4` waves em grade `2x2`: `wm` = 2 grupos de 16 cabeças Q ×
 * `wn` = 2 fatias de 32 posições KV em `QK^T` e 2 fatias de 128 dimensões `D` em `PV`).
 * Cada CTA processa todas as `32` cabeças Q de `(tok, sp)` sobre o intervalo `[i_ini, i_fim)` em blocos `BN = 64`,
 * compartilhando integralmente a leitura e dequantização hardware (`v_cvt_pk_f32_fp8`) de `K` e `V` FP8 em LDS
 * (`36.94 KiB`, swizzle XOR-8). Emite `parcial_out [M, n_splits, 32, 256]` FP32 coalescido e
 * `parcial_lse [M, n_splits, 32]` FP32 100% compatíveis com `kernel_m5_dsa_attn_splitkv_fase2_bf16`.
 *
 * @param q_bf16 Queries `[M, 32, 256]` BF16.
 * @param kv_cache Cache paginado FP8 `[num_pags, tam_pag, 528]` uint8 (`[K 256B | V 256B | sk0, sk1, sv0, sv1]`).
 * @param block_table Tabela de páginas `[B, max_pags]` int32.
 * @param tok_to_req Mapeamento token -> requisição `[M]` int32.
 * @param seq_lens Comprimento causal por token `[M]` int32.
 * @param topk_indices Índices esparsos opcionais `[M, topk]` int32 (`nullptr` = atenção causal completa).
 * @param parcial_out Saída parcial normalizada `[M, n_splits, 32, 256]` FP32 (`0.0f` em split vazio, `NAN` se inválido).
 * @param parcial_lse Log-sum-exp parcial `[M, n_splits, 32]` FP32 (`-INFINITY` em split vazio, `NAN` se inválido).
 * @param M Número de tokens query.
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página KV.
 * @param topk Tamanho top-k (`2048`).
 * @param n_splits Número de fatias Split-KV.
 * @llmdoc `37824 B` (`36.94 KiB`) LDS (`Occ=4` em 160 KiB CDNA4), `<= 128` VGPRs, `0` AGPR, `0` spill,
 *         `0` `private_seg`, `0` `ds_bpermute`, `sum(P_bf16) == l_new` (viés zero) e D-R32-1 estrito (`NaN`/`+Inf`).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_attn_splitkv_mfma_fase1_fp8(
    const uint16_t* __restrict__ q_bf16,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ tok_to_req,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ parcial_out,
    float* __restrict__ parcial_lse,
    int M,
    int max_pags,
    int tam_pag,
    int topk,
    int n_splits,
    int q_stride
) {
    const int sp  = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= M || sp >= n_splits || n_splits <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63
    const int idx  = lane & 15;                     // 0..15
    const int g    = lane >> 4;                     // 0..3
    const int wm   = wid >> 1;                      // 0..1 -> cabeças [wm*16 .. wm*16 + 15]
    const int wn   = wid & 1;                       // 0..1 -> KV [wn*32 .. +31] em QK^T; D [wn*128 .. +127] em PV

    const int req  = tok_to_req[tok];
    const int slen = seq_lens[tok];
    const bool usar_topk = (topk_indices != nullptr && slen > topk);
    const int n_itens_raw = usar_topk ? topk : slen;
    const int n_itens = (n_itens_raw > 0) ? n_itens_raw : 0;
    const int chunk = (n_itens + n_splits - 1) / n_splits;
    const int i_ini = sp * chunk;
    const int i_fim = (i_ini + chunk < n_itens) ? (i_ini + chunk) : n_itens;

    const int64_t po_base = (static_cast<int64_t>(tok) * n_splits + sp) * (kDsaCabecasQM5 * kDsaDimCabM5);

    // Saída rápida para split vazio (100% compatível com kernel_m5_dsa_attn_splitkv_fase2_bf16)
    if (i_ini >= i_fim) {
        float4* out4 = reinterpret_cast<float4*>(parcial_out + po_base);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out4[i * 256 + tid] = z4;
        }
        if (tid < kDsaCabecasQM5) {
            parcial_lse[(static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + tid] = -INFINITY;
        }
        return;
    }

    const int32_t* bt = block_table + static_cast<int64_t>(req) * max_pags;
    const int32_t* tk_row = usar_topk ? (topk_indices + static_cast<int64_t>(tok) * topk) : nullptr;

    union LdsKvBuf {
        U4Pod k[64][16];   // 16384 B (meia fatia K [64, 128] BF16 com swizzle XOR-8)
        U4Pod vt[128][8];  // 16384 B (meia fatia V^T [128, 64] BF16 com swizzle XOR-8)
        float s[32][64];   //  8192 B (scores S [32, 64] FP32 entre K e V)
    };
    __shared__ uint4    lds_q[32][32];   // 16384 B (Q [32, 256] BF16 com swizzle XOR-8)
    __shared__ LdsKvBuf lds_kv;          // 16384 B
    __shared__ uint4    lds_p[32][8];    //  4096 B (P [32, 64] BF16 com swizzle XOR-8)
    __shared__ float    lds_m[32];       //   128 B
    __shared__ float    lds_l[32];       //   128 B
    __shared__ float    lds_alpha[32];   //   128 B
    __shared__ int64_t  lds_row_off[64]; //   512 B
    __shared__ uint8_t  lds_valid[64];   //    64 B (Total = 37824 B = 36.94 KiB -> Occ=4 em 160 KiB!)

    // Carrega Q[tok, 0..31, 0..255] uma única vez para lds_q (1024 uint4 = 4/thread, 100% coalescido)
    const int64_t q_row_stride = (q_stride > 0) ? static_cast<int64_t>(q_stride)
                                                : static_cast<int64_t>(kDsaCabecasQM5 * kDsaDimCabM5);
    const uint4* q_u4 = reinterpret_cast<const uint4*>(
        q_bf16 + static_cast<int64_t>(tok) * q_row_stride
    );
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        const int lin = tid + i * 256; // 0..1023
        const int h = lin >> 5;        // 0..31
        const int c = lin & 31;        // 0..31
        lds_q[h][c ^ (h & 7)] = q_u4[lin];
    }
    if (tid < kDsaCabecasQM5) {
        lds_m[tid] = -INFINITY;
        lds_l[tid] = 0.0f;
        lds_alpha[tid] = 0.0f;
    }
    __syncthreads();

    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc_o0 = zf4;
    F32x4 acc_o1 = zf4;
    F32x4 acc_o2 = zf4;
    F32x4 acc_o3 = zf4;
    F32x4 acc_o4 = zf4;
    F32x4 acc_o5 = zf4;
    F32x4 acc_o6 = zf4;
    F32x4 acc_o7 = zf4;

    const U4Pod zero_pod = U4Pod{0u, 0u, 0u, 0u};
    const int kv_j  = tid >> 2; // 0..63
    const int d_sub = tid & 3;  // 0..3 (32 elementos de D por metade)
    const int qr  = wm * 16 + idx;
    const int kr0 = wn * 32 + idx;
    const int kr1 = kr0 + 16;

    for (int t0 = i_ini; t0 < i_fim; t0 += 64) {
        // 1. Resolve endereços físicos dos até 64 tokens KV deste bloco dentro do split [i_ini, i_fim)
        if (tid < 64) {
            const int it = t0 + tid;
            int pos = -1;
            if (it < i_fim) {
                pos = (tk_row != nullptr) ? tk_row[it] : it;
            }
            if (pos >= 0 && pos < slen) {
                const int pag = bt[pos / tam_pag];
                const int off = pos % tam_pag;
                lds_valid[tid] = 1u;
                lds_row_off[tid] = (static_cast<int64_t>(pag) * tam_pag + off) * kDsaFp8LinhaBytes;
            } else {
                lds_valid[tid] = 0u;
                lds_row_off[tid] = 0LL;
            }
        }
        __syncthreads();

        // 2+3. Carrega K_fp8 em 2 metades de D=128 via v_cvt_pk_f32_fp8 e acumula S = Q @ K^T (8 MFMAs)
        F32x4 s0 = zf4;
        F32x4 s1 = zf4;
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            if (lds_valid[kv_j]) {
                const uint8_t* row = kv_cache + lds_row_off[kv_j];
                const float sk = reinterpret_cast<const float*>(row + 512)[kh];
                const uint4* k4 = reinterpret_cast<const uint4*>(row + kh * 128 + d_sub * 32);
                auto deq4 = [sk](uint32_t w) -> uint2 {
                    const F32x2 p0 = fp8x2_e4m3fn_para_f32x2<false>(w);
                    const F32x2 p1 = fp8x2_e4m3fn_para_f32x2<true>(w);
                    return make_uint2(
                        f32x2_para_bf16x2(p0[0] * sk, p0[1] * sk),
                        f32x2_para_bf16x2(p1[0] * sk, p1[1] * sk)
                    );
                };
                #pragma unroll 1
                for (int q = 0; q < 2; ++q) {
                    const uint4 fp8_16 = k4[q];
                    const uint2 a0 = deq4(fp8_16.x);
                    const uint2 a1 = deq4(fp8_16.y);
                    const uint2 a2 = deq4(fp8_16.z);
                    const uint2 a3 = deq4(fp8_16.w);
                    const int c0 = d_sub * 4 + q * 2;
                    lds_kv.k[kv_j][c0 ^ (kv_j & 7)]       = U4Pod{a0.x, a0.y, a1.x, a1.y};
                    lds_kv.k[kv_j][(c0 + 1) ^ (kv_j & 7)] = U4Pod{a2.x, a2.y, a3.x, a3.y};
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    lds_kv.k[kv_j][(d_sub * 4 + c) ^ (kv_j & 7)] = zero_pod;
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int cq = (kh * 4 + ks) * 4 + g;
                const int ck = ks * 4 + g;
                const uint4 qa  = lds_q[qr][cq ^ (qr & 7)];
                const uint4 kb0 = pod_para_u4(lds_kv.k[kr0][ck ^ (kr0 & 7)]);
                const uint4 kb1 = pod_para_u4(lds_kv.k[kr1][ck ^ (kr1 & 7)]);
                s0 = mfma_f32_16x16x32_bf16_cdna4(qa, kb0, s0);
                s1 = mfma_f32_16x16x32_bf16_cdna4(qa, kb1, s1);
            }
            __syncthreads();
        }

        // 4. Grava S escalado por 1/sqrt(256) = 0.0625f em lds_kv.s[32][64] (índices literais -> 0 B private!)
        {
            const bool v0 = (lds_valid[kr0] != 0u);
            const bool v1 = (lds_valid[kr1] != 0u);
            const int hb = wm * 16 + g * 4;
            lds_kv.s[hb + 0][kr0] = v0 ? (s0[0] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 1][kr0] = v0 ? (s0[1] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 2][kr0] = v0 ? (s0[2] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 3][kr0] = v0 ? (s0[3] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 0][kr1] = v1 ? (s1[0] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 1][kr1] = v1 ? (s1[1] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 2][kr1] = v1 ? (s1[2] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 3][kr1] = v1 ? (s1[3] * 0.0625f) : -INFINITY;
        }
        __syncthreads();

        // 5. Softmax online FP32 sobre as 32 cabeças (4 waves x 8 reps, sum(P_bf16) == l_new, D-R32-1 estrito)
        #pragma unroll 1
        for (int rep = 0; rep < 8; ++rep) {
            const int h = rep * 4 + wid;
            const float sv = lds_kv.s[h][lane];
            const float m_tile = reduzir_max_wave64(sv);
            const float m_prev = lds_m[h];
            const float l_prev = lds_l[h];

            const float m_new = (isnan(m_prev) || isnan(m_tile))
                ? NAN
                : ((m_tile > m_prev) ? m_tile : m_prev);
            const bool bad_m = isnan(m_new) || (isinf(m_new) && m_new > 0.0f);
            const float alpha = bad_m ? NAN : ((m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new));
            float p;
            if (bad_m) {
                p = NAN;
            } else if (m_new == -INFINITY) {
                p = 0.0f;
            } else {
                p = (sv == -INFINITY) ? 0.0f : expf(sv - m_new);
            }
            const uint16_t p_bf16 = f32_para_bf16(p);
            const float p_quant = bad_m ? NAN : bf16_para_f32(p_bf16);
            const float l_tile = reduzir_soma_wave64(p_quant);
            const float l_new = bad_m ? NAN : (l_prev * alpha + l_tile);

            uint16_t* p_u16 = reinterpret_cast<uint16_t*>(lds_p[h]);
            p_u16[(((lane >> 3) ^ (h & 7)) << 3) | (lane & 7)] = p_bf16;
            if (lane == 0) {
                lds_m[h] = m_new;
                lds_l[h] = l_new;
                lds_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // 6+7. Re-escala O e acumula O += P @ V em 2 metades de V^T (16 KiB LDS -> Occ=4, 100% VGPRs!)
        const float a0 = lds_alpha[wm * 16 + g * 4 + 0];
        const float a1 = lds_alpha[wm * 16 + g * 4 + 1];
        const float a2 = lds_alpha[wm * 16 + g * 4 + 2];
        const float a3 = lds_alpha[wm * 16 + g * 4 + 3];
        auto escala4 = [&](F32x4& acc) {
            acc[0] *= a0; acc[1] *= a1; acc[2] *= a2; acc[3] *= a3;
        };
        const uint4 pa0 = lds_p[qr][g ^ (qr & 7)];
        const uint4 pa1 = lds_p[qr][(4 + g) ^ (qr & 7)];

        const int u4_col = kv_j >> 3;
        const int elem   = kv_j & 7;
        const int side   = d_sub >> 1; // 0 -> wn=0 (D 0..127), 1 -> wn=1 (D 128..255)
        const int sub    = d_sub & 1;  // 0..1 -> 2 fatias de 32 elementos

        auto carrega_v_metade = [&](int vh) {
            if (lds_valid[kv_j]) {
                const uint8_t* row = kv_cache + lds_row_off[kv_j];
                const float sv = reinterpret_cast<const float*>(row + 512)[2 + side];
                const uint4* v4 = reinterpret_cast<const uint4*>(row + 256 + side * 128 + vh * 64 + sub * 32);
                auto grava_v4 = [&](uint32_t w, int d_base) {
                    const F32x2 p0 = fp8x2_e4m3fn_para_f32x2<false>(w);
                    const F32x2 p1 = fp8x2_e4m3fn_para_f32x2<true>(w);
                    reinterpret_cast<uint16_t*>(lds_kv.vt[d_base + 0])[(((u4_col ^ ((d_base + 0) & 7)) << 3) | elem)] =
                        f32_para_bf16(p0[0] * sv);
                    reinterpret_cast<uint16_t*>(lds_kv.vt[d_base + 1])[(((u4_col ^ ((d_base + 1) & 7)) << 3) | elem)] =
                        f32_para_bf16(p0[1] * sv);
                    reinterpret_cast<uint16_t*>(lds_kv.vt[d_base + 2])[(((u4_col ^ ((d_base + 2) & 7)) << 3) | elem)] =
                        f32_para_bf16(p1[0] * sv);
                    reinterpret_cast<uint16_t*>(lds_kv.vt[d_base + 3])[(((u4_col ^ ((d_base + 3) & 7)) << 3) | elem)] =
                        f32_para_bf16(p1[1] * sv);
                };
                #pragma unroll 1
                for (int q = 0; q < 2; ++q) {
                    const uint4 fp8_16 = v4[q];
                    const int db = d_sub * 32 + q * 16;
                    grava_v4(fp8_16.x, db +  0);
                    grava_v4(fp8_16.y, db +  4);
                    grava_v4(fp8_16.z, db +  8);
                    grava_v4(fp8_16.w, db + 12);
                }
            } else {
                #pragma unroll 1
                for (int i = 0; i < 32; ++i) {
                    const int d = d_sub * 32 + i;
                    reinterpret_cast<uint16_t*>(lds_kv.vt[d])[(((u4_col ^ (d & 7)) << 3) | elem)] = 0u;
                }
            }
            __syncthreads();
        };

        auto acum_dt_loc = [&](int dt_loc, F32x4& acc) {
            const int d_row = wn * 64 + dt_loc * 16 + idx;
            const int sw = d_row & 7;
            acc = mfma_f32_16x16x32_bf16_cdna4(pa0, pod_para_u4(lds_kv.vt[d_row][g ^ sw]),       acc);
            acc = mfma_f32_16x16x32_bf16_cdna4(pa1, pod_para_u4(lds_kv.vt[d_row][(4 + g) ^ sw]), acc);
        };

        carrega_v_metade(0);
        escala4(acc_o0); acum_dt_loc(0, acc_o0);
        escala4(acc_o1); acum_dt_loc(1, acc_o1);
        escala4(acc_o2); acum_dt_loc(2, acc_o2);
        escala4(acc_o3); acum_dt_loc(3, acc_o3);
        __syncthreads();

        carrega_v_metade(1);
        escala4(acc_o4); acum_dt_loc(0, acc_o4);
        escala4(acc_o5); acum_dt_loc(1, acc_o5);
        escala4(acc_o6); acum_dt_loc(2, acc_o6);
        escala4(acc_o7); acum_dt_loc(3, acc_o7);

        if (t0 + 64 < i_fim) {
            __syncthreads();
        }
    }

    // Epílogo coalescido em parcial_out [M, n_splits, 32, 256] FP32 e parcial_lse [M, n_splits, 32] FP32 (D-R32-1)
    auto gravar_head = [&](int i, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
        const int h = wm * 16 + g * 4 + i;
        const float mv = lds_m[h];
        const float lv = lds_l[h];
        const bool invalido = isnan(lv) || isnan(mv) || (isinf(mv) && mv > 0.0f) || isinf(lv);
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        float* out_h = parcial_out + po_base + static_cast<int64_t>(h) * kDsaDimCabM5;
        const int d_base = wn * 128 + idx;
        out_h[d_base +   0] = invalido ? NAN : (v0 * inv_l);
        out_h[d_base +  16] = invalido ? NAN : (v1 * inv_l);
        out_h[d_base +  32] = invalido ? NAN : (v2 * inv_l);
        out_h[d_base +  48] = invalido ? NAN : (v3 * inv_l);
        out_h[d_base +  64] = invalido ? NAN : (v4 * inv_l);
        out_h[d_base +  80] = invalido ? NAN : (v5 * inv_l);
        out_h[d_base +  96] = invalido ? NAN : (v6 * inv_l);
        out_h[d_base + 112] = invalido ? NAN : (v7 * inv_l);
    };
    gravar_head(0, acc_o0[0], acc_o1[0], acc_o2[0], acc_o3[0], acc_o4[0], acc_o5[0], acc_o6[0], acc_o7[0]);
    gravar_head(1, acc_o0[1], acc_o1[1], acc_o2[1], acc_o3[1], acc_o4[1], acc_o5[1], acc_o6[1], acc_o7[1]);
    gravar_head(2, acc_o0[2], acc_o1[2], acc_o2[2], acc_o3[2], acc_o4[2], acc_o5[2], acc_o6[2], acc_o7[2]);
    gravar_head(3, acc_o0[3], acc_o1[3], acc_o2[3], acc_o3[3], acc_o4[3], acc_o5[3], acc_o6[3], acc_o7[3]);

    if (tid < kDsaCabecasQM5) {
        const float mv = lds_m[tid];
        const float lv = lds_l[tid];
        const bool invalido = isnan(lv) || isnan(mv) || (isinf(mv) && mv > 0.0f) || isinf(lv);
        float lse_out;
        if (invalido) {
            lse_out = NAN;
        } else if (lv > 0.0f) {
            lse_out = mv + logf(lv);
        } else {
            lse_out = -INFINITY;
        }
        parcial_lse[(static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + tid] = lse_out;
    }
}

/**
 * @brief Detecta se algum dos 8 elementos BF16 empacotados em `u` é `NaN` (`(bits & 0x7FFF) > 0x7F80`).
 *
 * @param u Vetor `uint4` com 8 valores BF16.
 * @return `true` se existir ao menos um `NaN` em `u`, `false` caso contrário.
 * @llmdoc Usado para garantir propagação estrita D-R32-1 mesmo sob máscara causal/esparsa vazia.
 */
static __device__ __forceinline__ bool m5_u4_bf16_tem_nan(uint4 u) {
    auto par_nan = [](uint32_t w) -> bool {
        return ((w & 0x7FFFu) > 0x7F80u) || (((w >> 16) & 0x7FFFu) > 0x7F80u);
    };
    return par_nan(u.x) || par_nan(u.y) || par_nan(u.z) || par_nan(u.w);
}

/**
 * @brief Atenção Split-KV Fase 1 para DSA MQA sobre cache paginado BF16 (`mtp_layers.0`) via CDNA4 `MFMA 16x16x32_bf16`.
 *
 * Grid: `dim3(n_splits, M)`, CTA = `256` threads (`4` waves em grade `2x2`: `wm` = 2 grupos de 16 cabeças Q ×
 * `wn` = 2 fatias de 32 posições KV em `QK^T` e 2 fatias de 128 dimensões `D` em `PV`).
 * Carrega `k_cache [num_pags, tam_pag, 256]` BF16 e `v_cache [num_pags, tam_pag, 256]` BF16 diretamente para LDS
 * (`36.94 KiB`, swizzle XOR-8) uma única vez para todas as `32` cabeças Q (eliminando a releitura `8×` do kernel
 * escalar legado e toda conversão FP8->BF16), com `sum(P_bf16) == l_new` (viés zero em `V` constante) e
 * propagação estrita D-R32-1 inclusive em máscara vazia (`slen == 0` ou `topk_indices` vazio).
 *
 * @param q_bf16 Queries `[M, q_stride]` BF16 (`32 * 256 = 8192` elementos iniciais por linha).
 * @param k_cache Cache K paginado `[num_pags, tam_pag, 256]` BF16.
 * @param v_cache Cache V paginado `[num_pags, tam_pag, 256]` BF16.
 * @param block_table Tabela de páginas `[B, max_pags]` int32.
 * @param tok_to_req Mapeamento token -> requisição `[M]` int32.
 * @param seq_lens Comprimento causal por token `[M]` int32.
 * @param topk_indices Índices esparsos opcionais `[M, topk]` int32 (`nullptr` = atenção causal cheia).
 * @param parcial_out Saída parcial normalizada `[M, n_splits, 32, 256]` FP32.
 * @param parcial_lse Log-sum-exp parcial `[M, n_splits, 32]` FP32.
 * @param M Número de tokens query.
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página KV.
 * @param topk Tamanho top-k (`2048`).
 * @param n_splits Número de fatias Split-KV.
 * @param q_stride Passo em elementos BF16 entre linhas de `q_bf16` (`8192` contíguo ou `8840` direto de `qkv_idx`).
 * @llmdoc `37824 B` (`36.94 KiB`) LDS (`Occ=4` em 160 KiB CDNA4), `<= 96` VGPRs, `0` AGPR, `0` spill,
 *         `0` `private_seg`, `0` `ds_bpermute`, `sum(P_bf16) == l_new` e D-R32-1 estrito.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_attn_splitkv_mfma_fase1_bf16(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ tok_to_req,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ parcial_out,
    float* __restrict__ parcial_lse,
    int M,
    int max_pags,
    int tam_pag,
    int topk,
    int n_splits,
    int q_stride
) {
    const int sp  = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= M || sp >= n_splits || n_splits <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63
    const int idx  = lane & 15;                     // 0..15
    const int g    = lane >> 4;                     // 0..3
    const int wm   = wid >> 1;                      // 0..1 -> cabeças [wm*16 .. wm*16 + 15]
    const int wn   = wid & 1;                       // 0..1 -> KV [wn*32 .. +31] em QK^T; D [wn*128 .. +127] em PV

    const int req  = tok_to_req[tok];
    const int slen = seq_lens[tok];
    const bool usar_topk = (topk_indices != nullptr && slen > topk);
    const int n_itens_raw = usar_topk ? topk : slen;
    const int n_itens = (n_itens_raw > 0) ? n_itens_raw : 0;
    const int chunk = (n_itens + n_splits - 1) / n_splits;
    const int i_ini = sp * chunk;
    const int i_fim = (i_ini + chunk < n_itens) ? (i_ini + chunk) : n_itens;

    const int64_t po_base = (static_cast<int64_t>(tok) * n_splits + sp) * (kDsaCabecasQM5 * kDsaDimCabM5);
    const int64_t q_row_stride = (q_stride > 0) ? static_cast<int64_t>(q_stride)
                                                : static_cast<int64_t>(kDsaCabecasQM5 * kDsaDimCabM5);
    const uint4* q_u4 = reinterpret_cast<const uint4*>(
        q_bf16 + static_cast<int64_t>(tok) * q_row_stride
    );

    union LdsKvBufBf16 {
        U4Pod k[64][16];   // 16384 B (meia fatia K [64, 128] BF16 com swizzle XOR-8)
        U4Pod vt[128][8];  // 16384 B (meia fatia V^T [128, 64] BF16 com swizzle XOR-8)
        float s[32][64];   //  8192 B (scores S [32, 64] FP32 entre K e V)
    };
    __shared__ uint4        lds_q[32][32];   // 16384 B (Q [32, 256] BF16 com swizzle XOR-8)
    __shared__ LdsKvBufBf16 lds_kv;          // 16384 B
    __shared__ uint4        lds_p[32][8];    //  4096 B (P [32, 64] BF16 com swizzle XOR-8)
    __shared__ float        lds_m[32];       //   128 B
    __shared__ float        lds_l[32];       //   128 B
    __shared__ float        lds_alpha[32];   //   128 B
    __shared__ int64_t      lds_row_off[64]; //   512 B
    __shared__ uint8_t      lds_valid[64];   //    64 B (Total = 37824 B = 36.94 KiB -> Occ=4!)

    // Saída rápida para split vazio (propagando NaN de Q em sp == 0 se máscara global vazia D-R32-1)
    if (i_ini >= i_fim) {
        if (sp == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int lin = tid + i * 256;
                const int h = lin >> 5;
                const bool q_nan = m5_u4_bf16_tem_nan(q_u4[lin]);
                const uint64_t bmask = __ballot(q_nan);
                const bool h_nan = ((lane < 32) ? (bmask & 0xFFFFFFFFULL) : (bmask >> 32)) != 0ULL;
                if ((tid & 31) == 0) {
                    lds_m[h] = h_nan ? NAN : -INFINITY;
                }
            }
            __syncthreads();
            float4* out4 = reinterpret_cast<float4*>(parcial_out + po_base);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx4 = i * 256 + tid; // 0..2047 (64 float4 por cabeça)
                const int h = idx4 >> 6;
                const float fill = isnan(lds_m[h]) ? NAN : 0.0f;
                out4[idx4] = make_float4(fill, fill, fill, fill);
            }
            if (tid < kDsaCabecasQM5) {
                parcial_lse[(static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + tid] = lds_m[tid];
            }
            return;
        }
        float4* out4 = reinterpret_cast<float4*>(parcial_out + po_base);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out4[i * 256 + tid] = z4;
        }
        if (tid < kDsaCabecasQM5) {
            parcial_lse[(static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + tid] = -INFINITY;
        }
        return;
    }

    const int32_t* bt = block_table + static_cast<int64_t>(req) * max_pags;
    const int32_t* tk_row = usar_topk ? (topk_indices + static_cast<int64_t>(tok) * topk) : nullptr;

    // Carrega Q[tok, 0..31, 0..255] uma única vez para lds_q e inicializa lds_m com detecção D-R32-1 de NaN em Q
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        const int lin = tid + i * 256; // 0..1023
        const int h = lin >> 5;        // 0..31
        const int c = lin & 31;        // 0..31
        const uint4 qv = q_u4[lin];
        lds_q[h][c ^ (h & 7)] = qv;
        const uint64_t bmask = __ballot(m5_u4_bf16_tem_nan(qv));
        const bool h_nan = ((lane < 32) ? (bmask & 0xFFFFFFFFULL) : (bmask >> 32)) != 0ULL;
        if (c == 0) {
            lds_m[h] = h_nan ? NAN : -INFINITY;
            lds_l[h] = 0.0f;
            lds_alpha[h] = 0.0f;
        }
    }
    __syncthreads();

    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc_o0 = zf4;
    F32x4 acc_o1 = zf4;
    F32x4 acc_o2 = zf4;
    F32x4 acc_o3 = zf4;
    F32x4 acc_o4 = zf4;
    F32x4 acc_o5 = zf4;
    F32x4 acc_o6 = zf4;
    F32x4 acc_o7 = zf4;

    const U4Pod zero_pod = U4Pod{0u, 0u, 0u, 0u};
    const int kv_j  = tid >> 2; // 0..63
    const int d_sub = tid & 3;  // 0..3 (32 elementos BF16 por metade)
    const int qr  = wm * 16 + idx;
    const int kr0 = wn * 32 + idx;
    const int kr1 = kr0 + 16;

    for (int t0 = i_ini; t0 < i_fim; t0 += 64) {
        // 1. Resolve offsets em elementos BF16 dos até 64 tokens KV deste bloco dentro do split [i_ini, i_fim)
        if (tid < 64) {
            const int it = t0 + tid;
            int pos = -1;
            if (it < i_fim) {
                pos = (tk_row != nullptr) ? tk_row[it] : it;
            }
            if (pos >= 0 && pos < slen) {
                const int pag = bt[pos / tam_pag];
                const int off = pos % tam_pag;
                lds_valid[tid] = 1u;
                lds_row_off[tid] = (static_cast<int64_t>(pag) * tam_pag + off) * static_cast<int64_t>(kDsaDimCabM5);
            } else {
                lds_valid[tid] = 0u;
                lds_row_off[tid] = 0LL;
            }
        }
        __syncthreads();

        // 2+3. Carrega K_bf16 diretamente em 2 metades de D=128 (zero conversão!) e acumula S = Q @ K^T (8 MFMAs)
        F32x4 s0 = zf4;
        F32x4 s1 = zf4;
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            if (lds_valid[kv_j]) {
                const uint4* k4 = reinterpret_cast<const uint4*>(
                    k_cache + lds_row_off[kv_j] + kh * 128 + d_sub * 32
                );
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    lds_kv.k[kv_j][(d_sub * 4 + c) ^ (kv_j & 7)] = u4_para_pod(k4[c]);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    lds_kv.k[kv_j][(d_sub * 4 + c) ^ (kv_j & 7)] = zero_pod;
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int cq = (kh * 4 + ks) * 4 + g;
                const int ck = ks * 4 + g;
                const uint4 qa  = lds_q[qr][cq ^ (qr & 7)];
                const uint4 kb0 = pod_para_u4(lds_kv.k[kr0][ck ^ (kr0 & 7)]);
                const uint4 kb1 = pod_para_u4(lds_kv.k[kr1][ck ^ (kr1 & 7)]);
                s0 = mfma_f32_16x16x32_bf16_cdna4(qa, kb0, s0);
                s1 = mfma_f32_16x16x32_bf16_cdna4(qa, kb1, s1);
            }
            __syncthreads();
        }

        // 4. Grava S escalado por 1/sqrt(256) = 0.0625f em lds_kv.s[32][64] (0 B private_seg!)
        {
            const bool v0 = (lds_valid[kr0] != 0u);
            const bool v1 = (lds_valid[kr1] != 0u);
            const int hb = wm * 16 + g * 4;
            lds_kv.s[hb + 0][kr0] = v0 ? (s0[0] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 1][kr0] = v0 ? (s0[1] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 2][kr0] = v0 ? (s0[2] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 3][kr0] = v0 ? (s0[3] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 0][kr1] = v1 ? (s1[0] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 1][kr1] = v1 ? (s1[1] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 2][kr1] = v1 ? (s1[2] * 0.0625f) : -INFINITY;
            lds_kv.s[hb + 3][kr1] = v1 ? (s1[3] * 0.0625f) : -INFINITY;
        }
        __syncthreads();

        // 5. Softmax online FP32 sobre as 32 cabeças (sum(P_bf16) == l_new, D-R32-1 estrito)
        #pragma unroll 1
        for (int rep = 0; rep < 8; ++rep) {
            const int h = rep * 4 + wid;
            const float sv = lds_kv.s[h][lane];
            const float m_tile = reduzir_max_wave64(sv);
            const float m_prev = lds_m[h];
            const float l_prev = lds_l[h];

            const float m_new = (isnan(m_prev) || isnan(m_tile))
                ? NAN
                : ((m_tile > m_prev) ? m_tile : m_prev);
            const bool bad_m = isnan(m_new) || (isinf(m_new) && m_new > 0.0f);
            const float alpha = bad_m ? NAN : ((m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new));
            float p;
            if (bad_m) {
                p = NAN;
            } else if (m_new == -INFINITY) {
                p = 0.0f;
            } else {
                p = (sv == -INFINITY) ? 0.0f : expf(sv - m_new);
            }
            const uint16_t p_bf16 = f32_para_bf16(p);
            const float p_quant = bad_m ? NAN : bf16_para_f32(p_bf16);
            const float l_tile = reduzir_soma_wave64(p_quant);
            const float l_new = bad_m ? NAN : (l_prev * alpha + l_tile);

            uint16_t* p_u16 = reinterpret_cast<uint16_t*>(lds_p[h]);
            p_u16[(((lane >> 3) ^ (h & 7)) << 3) | (lane & 7)] = p_bf16;
            if (lane == 0) {
                lds_m[h] = m_new;
                lds_l[h] = l_new;
                lds_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // 6+7. Re-escala O e acumula O += P @ V carregando V_bf16 direto em 2 metades de V^T (16 KiB LDS -> Occ=4!)
        const float a0 = lds_alpha[wm * 16 + g * 4 + 0];
        const float a1 = lds_alpha[wm * 16 + g * 4 + 1];
        const float a2 = lds_alpha[wm * 16 + g * 4 + 2];
        const float a3 = lds_alpha[wm * 16 + g * 4 + 3];
        auto escala4 = [&](F32x4& acc) {
            acc[0] *= a0; acc[1] *= a1; acc[2] *= a2; acc[3] *= a3;
        };
        const uint4 pa0 = lds_p[qr][g ^ (qr & 7)];
        const uint4 pa1 = lds_p[qr][(4 + g) ^ (qr & 7)];

        const int u4_col = kv_j >> 3;
        const int elem   = kv_j & 7;
        const int side   = d_sub >> 1; // 0 -> wn=0 (D 0..127), 1 -> wn=1 (D 128..255)
        const int sub    = d_sub & 1;  // 0..1 -> 2 fatias de 32 elementos BF16

        auto carrega_v_metade = [&](int vh) {
            if (lds_valid[kv_j]) {
                const uint4* v4 = reinterpret_cast<const uint4*>(
                    v_cache + lds_row_off[kv_j] + side * 128 + vh * 64 + sub * 32
                );
                auto grava_par_bf16 = [&](uint32_t w, int d_base) {
                    reinterpret_cast<uint16_t*>(lds_kv.vt[d_base + 0])[(((u4_col ^ ((d_base + 0) & 7)) << 3) | elem)] =
                        static_cast<uint16_t>(w & 0xFFFFu);
                    reinterpret_cast<uint16_t*>(lds_kv.vt[d_base + 1])[(((u4_col ^ ((d_base + 1) & 7)) << 3) | elem)] =
                        static_cast<uint16_t>(w >> 16);
                };
                #pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    const uint4 v_u4 = v4[c];
                    const int db = d_sub * 32 + c * 8;
                    grava_par_bf16(v_u4.x, db + 0);
                    grava_par_bf16(v_u4.y, db + 2);
                    grava_par_bf16(v_u4.z, db + 4);
                    grava_par_bf16(v_u4.w, db + 6);
                }
            } else {
                #pragma unroll 1
                for (int i = 0; i < 32; ++i) {
                    const int d = d_sub * 32 + i;
                    reinterpret_cast<uint16_t*>(lds_kv.vt[d])[(((u4_col ^ (d & 7)) << 3) | elem)] = 0u;
                }
            }
            __syncthreads();
        };

        auto acum_dt_loc = [&](int dt_loc, F32x4& acc) {
            const int d_row = wn * 64 + dt_loc * 16 + idx;
            const int sw = d_row & 7;
            acc = mfma_f32_16x16x32_bf16_cdna4(pa0, pod_para_u4(lds_kv.vt[d_row][g ^ sw]),       acc);
            acc = mfma_f32_16x16x32_bf16_cdna4(pa1, pod_para_u4(lds_kv.vt[d_row][(4 + g) ^ sw]), acc);
        };

        carrega_v_metade(0);
        escala4(acc_o0); acum_dt_loc(0, acc_o0);
        escala4(acc_o1); acum_dt_loc(1, acc_o1);
        escala4(acc_o2); acum_dt_loc(2, acc_o2);
        escala4(acc_o3); acum_dt_loc(3, acc_o3);
        __syncthreads();

        carrega_v_metade(1);
        escala4(acc_o4); acum_dt_loc(0, acc_o4);
        escala4(acc_o5); acum_dt_loc(1, acc_o5);
        escala4(acc_o6); acum_dt_loc(2, acc_o6);
        escala4(acc_o7); acum_dt_loc(3, acc_o7);

        if (t0 + 64 < i_fim) {
            __syncthreads();
        }
    }

    // Epílogo coalescido em parcial_out [M, n_splits, 32, 256] FP32 e parcial_lse [M, n_splits, 32] FP32 (D-R32-1)
    auto gravar_head = [&](int i, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
        const int h = wm * 16 + g * 4 + i;
        const float mv = lds_m[h];
        const float lv = lds_l[h];
        const bool invalido = isnan(lv) || isnan(mv) || (isinf(mv) && mv > 0.0f) || isinf(lv);
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        float* out_h = parcial_out + po_base + static_cast<int64_t>(h) * kDsaDimCabM5;
        const int d_base = wn * 128 + idx;
        out_h[d_base +   0] = invalido ? NAN : (v0 * inv_l);
        out_h[d_base +  16] = invalido ? NAN : (v1 * inv_l);
        out_h[d_base +  32] = invalido ? NAN : (v2 * inv_l);
        out_h[d_base +  48] = invalido ? NAN : (v3 * inv_l);
        out_h[d_base +  64] = invalido ? NAN : (v4 * inv_l);
        out_h[d_base +  80] = invalido ? NAN : (v5 * inv_l);
        out_h[d_base +  96] = invalido ? NAN : (v6 * inv_l);
        out_h[d_base + 112] = invalido ? NAN : (v7 * inv_l);
    };
    gravar_head(0, acc_o0[0], acc_o1[0], acc_o2[0], acc_o3[0], acc_o4[0], acc_o5[0], acc_o6[0], acc_o7[0]);
    gravar_head(1, acc_o0[1], acc_o1[1], acc_o2[1], acc_o3[1], acc_o4[1], acc_o5[1], acc_o6[1], acc_o7[1]);
    gravar_head(2, acc_o0[2], acc_o1[2], acc_o2[2], acc_o3[2], acc_o4[2], acc_o5[2], acc_o6[2], acc_o7[2]);
    gravar_head(3, acc_o0[3], acc_o1[3], acc_o2[3], acc_o3[3], acc_o4[3], acc_o5[3], acc_o6[3], acc_o7[3]);

    if (tid < kDsaCabecasQM5) {
        const float mv = lds_m[tid];
        const float lv = lds_l[tid];
        const bool invalido = isnan(lv) || isnan(mv) || (isinf(mv) && mv > 0.0f) || isinf(lv);
        float lse_out;
        if (invalido) {
            lse_out = NAN;
        } else if (lv > 0.0f) {
            lse_out = mv + logf(lv);
        } else {
            lse_out = -INFINITY;
        }
        parcial_lse[(static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + tid] = lse_out;
    }
}

/**
 * @brief Lança atenção DSA MQA Split-KV acelerada por `MFMA 16x16x32_bf16` sobre cache paginado BF16 (`mtp_layers.0`).
 *
 * Substitui diretamente `mk_m5_dsa_attn_splitkv_bf16` escalar com a mesma assinatura de 17 argumentos,
 * lendo `Q` contíguo (`q_stride = 8192` ou `0`) ou strided direto de `qkv_idx [M, 8840]` (`q_stride = 8840`),
 * reutilizando `kernel_m5_dsa_attn_splitkv_fase2_bf16` para redução log-sum-exp.
 *
 * @param q_bf16 Queries `[M, q_stride]` BF16.
 * @param k_cache Cache K paginado `[num_pags, tam_pag, 256]` BF16.
 * @param v_cache Cache V paginado `[num_pags, tam_pag, 256]` BF16.
 * @param block_table Tabela de páginas `[B, max_pags]` int32.
 * @param tok_to_req Mapeamento token -> requisição `[M]` int32.
 * @param seq_lens Comprimento causal `[M]` int32.
 * @param topk_indices Índices esparsos `[M, topk]` int32 (`nullptr` = causal cheia).
 * @param parcial_out Scratch `[M, n_splits, 32, 256]` FP32.
 * @param parcial_lse Scratch `[M, n_splits, 32]` FP32.
 * @param out_bf16 Saída `[M, 32, 256]` BF16.
 * @param M Número de tokens query.
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página KV.
 * @param topk Tamanho top-k (`2048`).
 * @param n_splits Número de fatias Split-KV.
 * @param q_stride Passo entre linhas de `q_bf16` (`0` ou `>= 8192`, ex.: `8840` para `qkv_idx`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso ou trabalho vazio, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc 100% HIP-Graph-safe, zero unpack de `Q`, `sum(P_bf16) == l_new` (viés zero) e D-R32-1 estrito.
 */
extern "C" int mk_m5_dsa_attn_splitkv_mfma_bf16(
    const void* q_bf16,
    const void* k_cache,
    const void* v_cache,
    const void* block_table,
    const void* tok_to_req,
    const void* seq_lens,
    const void* topk_indices,
    void* parcial_out,
    void* parcial_lse,
    void* out_bf16,
    int M,
    int max_pags,
    int tam_pag,
    int topk,
    int n_splits,
    int q_stride,
    void* stream
) {
    if (M < 0 || n_splits < 0 || max_pags <= 0 || tam_pag <= 0 || topk <= 0) return -1;
    if (q_stride != 0 && q_stride < kDsaCabecasQM5 * kDsaDimCabM5) return -1;
    if (M == 0 || n_splits == 0) return 0;
    if (!q_bf16 || !k_cache || !v_cache || !block_table || !tok_to_req || !seq_lens ||
        !parcial_out || !parcial_lse || !out_bf16) {
        return -1;
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_dsa_attn_splitkv_mfma_fase1_bf16,
        dim3(n_splits, M), dim3(256), 0, st,
        static_cast<const uint16_t*>(q_bf16),
        static_cast<const uint16_t*>(k_cache),
        static_cast<const uint16_t*>(v_cache),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<const int32_t*>(topk_indices),
        static_cast<float*>(parcial_out),
        static_cast<float*>(parcial_lse),
        M, max_pags, tam_pag, topk, n_splits, q_stride
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_dsa_attn_splitkv_fase2_bf16,
        dim3(kDsaCabecasQM5, M), dim3(256), 0, st,
        static_cast<const float*>(parcial_out),
        static_cast<const float*>(parcial_lse),
        static_cast<uint16_t*>(out_bf16),
        M, n_splits
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Variante explícita `strided` de `mk_m5_dsa_attn_splitkv_mfma_bf16` (simétrica a `mk_m5_dsa_attn_splitkv_strided_fp8`).
 * @return Código `hipError_t`.
 * @llmdoc Exige `q_stride >= 8192` e delega integralmente para `mk_m5_dsa_attn_splitkv_mfma_bf16`.
 */
extern "C" int mk_m5_dsa_attn_splitkv_strided_mfma_bf16(
    const void* q_bf16,
    const void* k_cache,
    const void* v_cache,
    const void* block_table,
    const void* tok_to_req,
    const void* seq_lens,
    const void* topk_indices,
    void* parcial_out,
    void* parcial_lse,
    void* out_bf16,
    int M,
    int max_pags,
    int tam_pag,
    int topk,
    int n_splits,
    int q_stride,
    void* stream
) {
    if (q_stride < kDsaCabecasQM5 * kDsaDimCabM5) return -1;
    return mk_m5_dsa_attn_splitkv_mfma_bf16(
        q_bf16, k_cache, v_cache, block_table, tok_to_req, seq_lens, topk_indices,
        parcial_out, parcial_lse, out_bf16, M, max_pags, tam_pag, topk, n_splits, q_stride, stream
    );
}

/// Vetor de 16 bytes alinhado a 4 bytes para cargas vetorizadas `dwordx4` em linhas FP8 de `132 B` (`132 % 16 == 4`).
typedef uint32_t M5IdxQuadAlign4 __attribute__((ext_vector_type(4), aligned(4)));

/**
 * @brief Pontuações do indexador DSA em decode/spec (`B` requisições × `T in 1..8` tokens contíguos) via CDNA4 `MFMA 16x16x32_bf16`.
 *
 * Grid: `dim3((max_seq + 63) / 64, B)`, CTA = `256` threads (`4` waves, `__launch_bounds__(256, 4)`).
 * Cada CTA `(pos_blk, b)` processa `64` posições KV `[pos0 .. pos0+63]` para todos os `T` tokens da requisição `b`:
 * - Early-exit coalescido com `-INFINITY` quando `pos0 >= max_{t} seq_lens[b*T + t]` (custo zero no padding de `ctx_cap`).
 * - Os `T` tokens do bloco são sempre da mesma requisição: lê `K_idx [64, 128]` FP8 (`132 B/tok`)
 *   UMA ÚNICA VEZ via `v_cvt_pk_f32_fp8` para LDS (`16 KiB` XOR-8), empacota as `T * 8` cabeças Q em `n_tiles_m = ceil(T*8/16)`
 *   tiles de `16` linhas (`1..4` tiles), executa `MFMA 16x16x32_bf16` reutilizando `K` em registradores, aplica
 *   `ReLU` preservando `NaN` (D-R32-1) e reduz as 8 cabeças por token em LDS sem conflitos de banco e sem `ds_bpermute`.
 *
 * @tparam kOmitirCaudaNinf Quando `true`, CTAs com `pos0 >= max_slen` encerram imediatamente na 1ª checagem escalar
 *         sem gravar `-INFINITY` em `scores_out` (para consumo pareado com `mk_m5_dsa_topk_seq_f32`, que limita
 *         estritamente a leitura a `[0, seq_lens[tok])`). Quando `false`, preenche `-INFINITY` até `max_seq`.
 * @param q_idx Queries do indexador `[B * T, 8, 128]` BF16.
 * @param w_idx Pesos do indexador `[B * T, 8]` BF16 (escalados internamente por `0.03125f = 1/32`).
 * @param idx_cache Cache paginado FP8 `[num_pags, tam_pag, 132]` uint8.
 * @param block_table Tabela de páginas `[num_reqs, max_pags]` int32.
 * @param tok_to_req Mapeamento token -> requisição `[B * T]` int32.
 * @param seq_lens Comprimento causal por token `[B * T]` int32.
 * @param scores_out Saída `[B * T, max_seq]` FP32.
 * @param B Número de requisições no lote.
 * @param T Número de tokens contíguos por requisição (`1..8`).
 * @param max_seq Largura de `scores_out`.
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página KV.
 * @llmdoc `33056 B` (`32.28 KiB`) LDS (`Occ=4` em 160 KiB CDNA4), `<= 80` VGPRs, `0` AGPR, `0` spill, `0` `private_seg`,
 *         `0` `ds_bpermute`, early-exit uniforme em SGPRs antes de LDS/barreiras e propagação estrita D-R32-1.
 */
template <bool kOmitirCaudaNinf = false>
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_indexer_scores_decode_mfma_fp8(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ w_idx,
    const uint8_t* __restrict__ idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ tok_to_req,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int B,
    int T,
    int max_seq,
    int max_pags,
    int tam_pag,
    int w_stride
) {
    const int pos0 = static_cast<int>(blockIdx.x) * 64;
    const int b    = static_cast<int>(blockIdx.y);
    if (b >= B || pos0 >= max_seq || T <= 0 || T > 8) return;

    const int tok0 = b * T;
    int max_slen = seq_lens[tok0];
    #pragma unroll 1
    for (int t = 1; t < T; ++t) {
        const int sl = seq_lens[tok0 + t];
        if (sl > max_slen) max_slen = sl;
    }
    if (max_slen < 0) max_slen = 0;

    // Early-exit causal imediato em SGPRs antes de tocar em w_idx, tok_to_req, LDS ou __syncthreads()!
    if (pos0 >= max_slen) {
        if constexpr (!kOmitirCaudaNinf) {
            const int tid_e  = static_cast<int>(threadIdx.x);
            const int wid_e  = tid_e >> 6;
            const int lane_e = tid_e & 63;
            const int pos    = pos0 + lane_e;
            if (pos < max_seq) {
                #pragma unroll 1
                for (int t = wid_e; t < T; t += 4) {
                    scores_out[static_cast<int64_t>(tok0 + t) * max_seq + pos] = -INFINITY;
                }
            }
        }
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3 -> posições KV [wid*16 .. wid*16 + 15]
    const int lane = tid & 63;                      // 0..63
    const int idx  = lane & 15;                     // 0..15
    const int g    = lane >> 4;                     // 0..3

    constexpr float kWScale = 0.03125f; // 128^-0.5 * 8^-0.5 = 1 / 32

    union LdsKpBuf {
        U4Pod k[64][16];     // 16384 B (64 pos KV x 128 BF16 com swizzle XOR-8)
        float part[16][80];  //  5120 B (até 8 tokens x 2 metades de 4 cabeças x 64 pos, stride 80 -> 0 bank conflicts!)
    };
    __shared__ U4Pod    lds_q[64][16]; // 16384 B (até 8 tokens x 8 cabeças = 64 linhas x 128 BF16, XOR-8)
    __shared__ LdsKpBuf lds_kp;        // 16384 B
    __shared__ float    lds_iw[64];    //   256 B (pesos w_idx já escalados por 1/32)
    __shared__ int32_t  lds_slen[8];   //    32 B (Total = 33056 B = 32.28 KiB -> Occ=4 em 160 KiB!)

    if (tid < T) {
        lds_slen[tid] = seq_lens[tok0 + tid];
    }
    if (tid < 64) {
        const int tw = tid >> 3;
        const int hw = tid & 7;
        lds_iw[tid] = (tw < T)
            ? (bf16_para_f32(w_idx[static_cast<int64_t>(tok0 + tw) * w_stride + hw]) * kWScale)
            : 0.0f;
    }
    __syncthreads();

    const int req0 = tok_to_req[tok0];
    const U4Pod zero_pod = U4Pod{0u, 0u, 0u, 0u};
    const int n_q_rows  = T * 8;                  // 8..64
    const int n_tiles_m = (n_q_rows + 15) >> 4;   // 1..4
    const int n_q_pad   = n_tiles_m * 16;         // 16, 32, 48 ou 64

    // 1. Carrega Q_idx [T * 8, 128] BF16 de forma 100% coalescida para lds_q (com zero-pad até n_q_pad)
    {
        const uint4* q_base = reinterpret_cast<const uint4*>(
            q_idx + static_cast<int64_t>(tok0) * (8 * 128)
        );
        const int total_u4 = n_q_pad * 16;
        #pragma unroll 1
        for (int lin = tid; lin < total_u4; lin += 256) {
            const int r = lin >> 4;
            const int c = lin & 15;
            lds_q[r][c ^ (r & 7)] = (r < n_q_rows) ? u4_para_pod(q_base[lin]) : zero_pod;
        }
    }

    // 2. Carrega e dequantiza K_idx [64, 128] FP8 UMA ÚNICA VEZ via v_cvt_pk_f32_fp8 -> lds_kp.k[64][16]
    {
        const int kv_j  = tid >> 2; // 0..63
        const int c_grp = tid & 3;  // 0..3 -> 32 FP8 bytes = 2 cargas dwordx4 alinhadas a 4 B
        const int pos   = pos0 + kv_j;
        const int32_t* bt = block_table + static_cast<int64_t>(req0) * max_pags;
        if (pos < max_slen && pos < max_seq) {
            const int pag = (tam_pag == 64) ? bt[static_cast<int>(blockIdx.x)] : bt[pos / tam_pag];
            const int off = (tam_pag == 64) ? kv_j                             : (pos % tam_pag);
            const uint8_t* krow = idx_cache + (static_cast<int64_t>(pag) * tam_pag + off) * 132LL;
            const float ksc = *reinterpret_cast<const float*>(krow + 128);
            const M5IdxQuadAlign4* k128 = reinterpret_cast<const M5IdxQuadAlign4*>(krow + c_grp * 32);
            const M5IdxQuadAlign4 q0 = k128[0];
            const M5IdxQuadAlign4 q1 = k128[1];
            const uint32_t w_arr[8] = {q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w0 = w_arr[u * 2 + 0];
                const uint32_t w1 = w_arr[u * 2 + 1];
                const F32x2 p0 = fp8x2_e4m3fn_para_f32x2<false>(w0);
                const F32x2 p1 = fp8x2_e4m3fn_para_f32x2<true>(w0);
                const F32x2 p2 = fp8x2_e4m3fn_para_f32x2<false>(w1);
                const F32x2 p3 = fp8x2_e4m3fn_para_f32x2<true>(w1);
                const uint32_t x0 = f32x2_para_bf16x2(p0[0] * ksc, p0[1] * ksc);
                const uint32_t x1 = f32x2_para_bf16x2(p1[0] * ksc, p1[1] * ksc);
                const uint32_t x2 = f32x2_para_bf16x2(p2[0] * ksc, p2[1] * ksc);
                const uint32_t x3 = f32x2_para_bf16x2(p3[0] * ksc, p3[1] * ksc);
                lds_kp.k[kv_j][(c_grp * 4 + u) ^ (kv_j & 7)] = U4Pod{x0, x1, x2, x3};
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                lds_kp.k[kv_j][(c_grp * 4 + u) ^ (kv_j & 7)] = zero_pod;
            }
        }
    }
    __syncthreads();

    // 3. Mantém K da wave (16 posições KV x 128 BF16) em registradores e multiplica pelos 1..4 tiles de Q via MFMA
    const int kr  = wid * 16 + idx; // 0..63
    const int ksw = kr & 7;
    const uint4 kb0 = pod_para_u4(lds_kp.k[kr][( 0 + g) ^ ksw]);
    const uint4 kb1 = pod_para_u4(lds_kp.k[kr][( 4 + g) ^ ksw]);
    const uint4 kb2 = pod_para_u4(lds_kp.k[kr][( 8 + g) ^ ksw]);
    const uint4 kb3 = pod_para_u4(lds_kp.k[kr][(12 + g) ^ ksw]);

    auto relu_nan = [](float x) -> float {
        return isnan(x) ? x : fmaxf(x, 0.0f);
    };

    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    auto calc_tile = [&](int mt) -> float {
        const int qr  = mt * 16 + idx;
        const int qsw = qr & 7;
        F32x4 dot = zf4;
        dot = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_q[qr][( 0 + g) ^ qsw]), kb0, dot);
        dot = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_q[qr][( 4 + g) ^ qsw]), kb1, dot);
        dot = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_q[qr][( 8 + g) ^ qsw]), kb2, dot);
        dot = mfma_f32_16x16x32_bf16_cdna4(pod_para_u4(lds_q[qr][(12 + g) ^ qsw]), kb3, dot);
        const int w_base = mt * 16 + g * 4;
        float s = 0.0f;
        s = fmaf(lds_iw[w_base + 0], relu_nan(dot[0]), s);
        s = fmaf(lds_iw[w_base + 1], relu_nan(dot[1]), s);
        s = fmaf(lds_iw[w_base + 2], relu_nan(dot[2]), s);
        s = fmaf(lds_iw[w_base + 3], relu_nan(dot[3]), s);
        return s;
    };

    const float p0 = calc_tile(0);
    const float p1 = (n_tiles_m > 1) ? calc_tile(1) : 0.0f;
    const float p2 = (n_tiles_m > 2) ? calc_tile(2) : 0.0f;
    const float p3 = (n_tiles_m > 3) ? calc_tile(3) : 0.0f;
    __syncthreads();

    // 4. Reduz as 2 metades de 4 cabeças (h=0..3 + h=4..7) via lds_kp.part[16][80] (0 bank conflicts, 0 ds_bpermute)
    const int half  = g & 1;  // 0 -> cabeças 0..3, 1 -> cabeças 4..7
    const int t_off = g >> 1; // 0 -> token par do tile, 1 -> token ímpar do tile
    if (0 + t_off < T) lds_kp.part[(0 + t_off) * 2 + half][kr] = p0;
    if (2 + t_off < T) lds_kp.part[(2 + t_off) * 2 + half][kr] = p1;
    if (4 + t_off < T) lds_kp.part[(4 + t_off) * 2 + half][kr] = p2;
    if (6 + t_off < T) lds_kp.part[(6 + t_off) * 2 + half][kr] = p3;
    __syncthreads();

    // 5. Escrita 100% coalescida em scores_out [B * T, max_seq] FP32 com máscara causal exata
    const int pos = pos0 + lane;
    if (pos < max_seq) {
        #pragma unroll 1
        for (int t = wid; t < T; t += 4) {
            const float sc = (pos < lds_slen[t])
                ? (lds_kp.part[t * 2 + 0][lane] + lds_kp.part[t * 2 + 1][lane])
                : -INFINITY;
            scores_out[static_cast<int64_t>(tok0 + t) * max_seq + pos] = sc;
        }
    }
}

/**
 * @brief Lança as pontuações do indexador DSA em decode/spec lendo `w_idx` direto de `qkv_idx` (zero unpack!).
 *
 * @param q_idx Queries do indexador `[B * T, 8, 128]` BF16.
 * @param w_idx Ponteiro para o início dos 8 pesos `iw` da linha 0 (ex.: `qkv_idx + 8832`) com stride `w_stride`.
 * @param idx_cache Cache paginado FP8 `[num_pags, tam_pag, 132]` uint8.
 * @param block_table Tabela de páginas `[num_reqs, max_pags]` int32.
 * @param tok_to_req Mapeamento token -> requisição `[B * T]` int32.
 * @param seq_lens Comprimento causal `[B * T]` int32.
 * @param scores_out Saída `[B * T, max_seq]` FP32.
 * @param B Número de requisições (`>= 0`).
 * @param T Tokens por requisição (`0..8`).
 * @param max_seq Largura de `scores_out`.
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página KV.
 * @param w_stride Passo em elementos BF16 entre linhas de `w_idx` (`8840` para `qkv_idx`).
 * @param stream Stream HIP.
 * @return Código `hipError_t`.
 * @llmdoc Elimina cópia intermediária de `iw [M, 8]` quando a projeção fundida `qkv_idx [M, 8840]` está ativa.
 */
extern "C" int mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8(
    const void* q_idx,
    const void* w_idx,
    const void* idx_cache,
    const void* block_table,
    const void* tok_to_req,
    const void* seq_lens,
    void* scores_out,
    int B,
    int T,
    int max_seq,
    int max_pags,
    int tam_pag,
    int w_stride,
    void* stream
) {
    if (B < 0 || T < 0 || max_seq < 0 || T > 8 || max_pags <= 0 || tam_pag <= 0 || w_stride < 8) return -1;
    if (B == 0 || T == 0 || max_seq == 0) return 0;
    if (!q_idx || !w_idx || !idx_cache || !block_table || !tok_to_req || !seq_lens || !scores_out) {
        return -1;
    }
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_m5_dsa_indexer_scores_decode_mfma_fp8<false>),
        dim3((max_seq + 63) / 64, B), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(q_idx),
        static_cast<const uint16_t*>(w_idx),
        static_cast<const uint8_t*>(idx_cache),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<float*>(scores_out),
        B, T, max_seq, max_pags, tam_pag, w_stride
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança as pontuações do indexador DSA com early-exit zero-escrita além de `max_t seq_lens[b*T + t]`.
 *
 * Pareado estritamente com `mk_m5_dsa_topk_seq_f32` (que restringe a varredura de cada token `m` a `[0, seq_lens[m])`),
 * eliminando 100% da escrita de `-INFINITY` nos blocos de padding acima do comprimento real da requisição dentro do
 * bucket do HIP Graph (`0-ULP` bit-idêntico!).
 *
 * @param q_idx Queries do indexador `[B * T, 8, 128]` BF16.
 * @param w_idx Ponteiro inicial de `iw` com passo `w_stride` (`8840` para `qkv_idx`).
 * @param idx_cache Cache paginado FP8 `[num_pags, tam_pag, 132]` uint8.
 * @param block_table Tabela de páginas `[num_reqs, max_pags]` int32.
 * @param tok_to_req Mapeamento token -> requisição `[B * T]` int32.
 * @param seq_lens Comprimento causal `[B * T]` int32.
 * @param scores_out Saída `[B * T, max_seq]` FP32 (escrita garantida em `[0, ceil(max_slen/64)*64)`).
 * @param B Número de requisições (`>= 0`).
 * @param T Tokens por requisição (`0..8`).
 * @param max_seq Largura do bucket `scores_out`.
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página KV.
 * @param w_stride Passo em elementos BF16 entre linhas de `w_idx`.
 * @param stream Stream HIP.
 * @return Código `hipError_t`.
 * @llmdoc Corta até 50% das escritas HBM3E em buckets HIP Graph parcialmente ocupados sem alterar 1 bit do Top-K.
 */
extern "C" int mk_m5_dsa_indexer_scores_decode_seq_mfma_fp8(
    const void* q_idx,
    const void* w_idx,
    const void* idx_cache,
    const void* block_table,
    const void* tok_to_req,
    const void* seq_lens,
    void* scores_out,
    int B,
    int T,
    int max_seq,
    int max_pags,
    int tam_pag,
    int w_stride,
    void* stream
) {
    if (B < 0 || T < 0 || max_seq < 0 || T > 8 || max_pags <= 0 || tam_pag <= 0 || w_stride < 8) return -1;
    if (B == 0 || T == 0 || max_seq == 0) return 0;
    if (!q_idx || !w_idx || !idx_cache || !block_table || !tok_to_req || !seq_lens || !scores_out) {
        return -1;
    }
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_m5_dsa_indexer_scores_decode_mfma_fp8<true>),
        dim3((max_seq + 63) / 64, B), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(q_idx),
        static_cast<const uint16_t*>(w_idx),
        static_cast<const uint8_t*>(idx_cache),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<float*>(scores_out),
        B, T, max_seq, max_pags, tam_pag, w_stride
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Reúne apenas o último token aceito de cada uma das `B` vagas no Pass 0 do MTP em lote (`[B*T] -> [B]`).
 *
 * Seleciona `src = b * T + clamp(n_aceitos[b] - 1, 0, T - 1)` e copia de forma coalescida (`uint4`)
 * `qkv_idx [B, 8840]`, `x_norm [B, 5632]`, `res [B, 5632]`, `seq_lens [B]` e `tok_to_req [B]`,
 * permitindo rodar indexador, Top-K, atenção DSA, MoE MXFP4 e cabeça apenas nos `B` tokens finais
 * após gravar KV e indexador de todos os `B*T` tokens aceitos!
 *
 * @param qkv_in Entrada `[B*T, 8840]` BF16.
 * @param xnorm_in Entrada `[B*T, 5632]` BF16.
 * @param res_in Entrada `[B*T, 5632]` BF16.
 * @param seq_in Entrada `[B*T]` int32.
 * @param t2r_in Entrada `[B*T]` int32.
 * @param n_aceitos Número de tokens aceitos por vaga `[B]` int32 (`1..T`).
 * @param qkv_out Saída compacta `[B, 8840]` BF16.
 * @param xnorm_out Saída compacta `[B, 5632]` BF16.
 * @param res_out Saída compacta `[B, 5632]` BF16.
 * @param seq_out Saída compacta `[B]` int32.
 * @param t2r_out Saída compacta `[B]` int32.
 * @param B Número de vagas.
 * @param T Tamanho do bloco especulativo.
 * @llmdoc 1 único lançamento `dim3(10, B)` × `256` threads (~4 us), 0 B LDS, 0 spill, 100% HIP-Graph-safe.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_mtp_batch_gather_pass0_ultimo(
    const uint16_t* __restrict__ qkv_in,
    const uint16_t* __restrict__ xnorm_in,
    const uint16_t* __restrict__ res_in,
    const int32_t* __restrict__ seq_in,
    const int32_t* __restrict__ t2r_in,
    const int32_t* __restrict__ n_aceitos,
    uint16_t* __restrict__ qkv_out,
    uint16_t* __restrict__ xnorm_out,
    uint16_t* __restrict__ res_out,
    int32_t* __restrict__ seq_out,
    int32_t* __restrict__ t2r_out,
    int B,
    int T
) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    int na = n_aceitos[b];
    if (na < 1) na = 1;
    if (na > T) na = T;
    const int src_tok = b * T + (na - 1);
    const int u = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    // Total uint4 por vaga: 1105 (qkv_idx 8840) + 704 (xnorm 5632) + 704 (res 5632) = 2513 uint4
    if (u == 0) {
        seq_out[b] = seq_in[src_tok];
        t2r_out[b] = t2r_in[src_tok];
    }
    if (u < 1105) {
        const uint4* s = reinterpret_cast<const uint4*>(qkv_in + static_cast<int64_t>(src_tok) * 8840LL);
        uint4* d = reinterpret_cast<uint4*>(qkv_out + static_cast<int64_t>(b) * 8840LL);
        d[u] = s[u];
    } else if (u < 1105 + 704) {
        const int c = u - 1105;
        const uint4* s = reinterpret_cast<const uint4*>(xnorm_in + static_cast<int64_t>(src_tok) * 5632LL);
        uint4* d = reinterpret_cast<uint4*>(xnorm_out + static_cast<int64_t>(b) * 5632LL);
        d[c] = s[c];
    } else if (u < 1105 + 1408) {
        const int c = u - (1105 + 704);
        const uint4* s = reinterpret_cast<const uint4*>(res_in + static_cast<int64_t>(src_tok) * 5632LL);
        uint4* d = reinterpret_cast<uint4*>(res_out + static_cast<int64_t>(b) * 5632LL);
        d[c] = s[c];
    }
}

/**
 * @brief Lança `kernel_m5_mtp_batch_gather_pass0_ultimo` para compactar o Pass 0 MTP de `B*T` para `B` tokens.
 * @return Código `hipError_t`.
 * @llmdoc Elimina computação de atenção DSA, MoE MXFP4 e cabeça em `B*(T-1)` tokens descartados no Pass 0 MTP.
 */
extern "C" int mk_m5_mtp_batch_gather_pass0_ultimo(
    const void* qkv_in,
    const void* xnorm_in,
    const void* res_in,
    const void* seq_in,
    const void* t2r_in,
    const void* n_aceitos,
    void* qkv_out,
    void* xnorm_out,
    void* res_out,
    void* seq_out,
    void* t2r_out,
    int B,
    int T,
    void* stream
) {
    if (B < 0 || T <= 0) return -1;
    if (B == 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_mtp_batch_gather_pass0_ultimo,
        dim3((2513 + 255) / 256, B), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qkv_in),
        static_cast<const uint16_t*>(xnorm_in),
        static_cast<const uint16_t*>(res_in),
        static_cast<const int32_t*>(seq_in),
        static_cast<const int32_t*>(t2r_in),
        static_cast<const int32_t*>(n_aceitos),
        static_cast<uint16_t*>(qkv_out),
        static_cast<uint16_t*>(xnorm_out),
        static_cast<uint16_t*>(res_out),
        static_cast<int32_t*>(seq_out),
        static_cast<int32_t*>(t2r_out),
        B, T
    );
    return static_cast<int>(hipGetLastError());
}
