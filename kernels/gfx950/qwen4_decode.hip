// Kernels do decode do Qwen4-35B-A3B-FP8 na MI350X (`gfx950`, CDNA4, 256 CUs, OCP FP8 E4M3FN), todos capturáveis em HIP Graph:
// a posição é lida na GPU (`pos_ptr`, `pos_por_req`), então dois grafos (`<= 2048` e `> 2048`) cobrem qualquer contexto.
// 1. HC: `mk_q4_hc_norm_down_silu_bf16`, `mk_q4_hc_up_mix_inject_bf16`;
// 2. GDN com replay: `mk_q4_gdn_passo_fundido_replay_bf16`, `mk_q4_gdn_commit_replay_slots`, `mk_q4_commit_conv_e_marcar_replay_batched`;
// 3. QSA Split-KV com `raw_key_cache` circular por slot: `mk_q4_qsa_norm_rope_scatter_pool_cauda_bf16`,
//    `mk_q4_qsa_indexer_paginado_top512` e `mk_q4_qsa_atencao_decode_splitkv_bf16` em `B=1` (`L <= 8`); `mk_q4_qsa_batched_cauda_bf16` em `B >= 2`;
// 4. MoE FP8: `mk_q4_moe_rotear_silu_quant_a`, `mk_q4_moe_decode_gate_up_*`, `mk_q4_moe_decode_down_scatter_*` e o epílogo
//    `mk_q4_moe_shared_down_reduce_hc_injetar_bf16`;
// 5. Projeções: `mk_q4_gemm_skinny_bf16`, `mk_q4_gemm_skinny_duplo_bf16`, `mk_q4_out_proj_hc_injetar_bf16`;
// 6. PLE: `mk_q4_ple_hash_gather_batched_bf16`, `mk_q4_ple_decode_batched_bf16`;
// 7. Cabeça: `mk_q4_lm_head_poda2_argmax_bf16`, `mk_q4_lm_head_poda2_topk_logits_bf16`, `mk_q4_lm_head_logits_lote_bf16`;
// 8. Verificação, amostragem Leviathan (`δ = 0`), penalidade de presença, prólogo do MTP e empacotamento da saída.
//
// @package megakernel.native.gfx950
// @llmdoc Compilado com `hipcc -O3 -shared -fPIC --offload-arch=gfx950 -Wall -Wextra -Werror -Wno-unused-parameter -std=c++17`
//         gerando `qwen4_decode.so`. Formas: `H=2048, HC=8192, E=256, topk=8, I=512, HQ=16, HKV=2, D=256, HV=32`; `L = B * T <= 32`.
//         Reduções e varreduras por DPP, sem `ds_bpermute`, sem spill e com até 128 VGPRs por kernel. A ordem associativa das
//         somas FP32 muda com a faixa de `L`, porque cada faixa tem o seu Split-K.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr uint32_t kQwen4DecodeAbiVersao = 18u;
constexpr uint32_t kMaxLDec = 32u;
constexpr uint32_t kMaxRDec = 256u;
constexpr uint32_t kMaxBLote = 8u;
constexpr uint32_t kGdnCamadasQ4 = 30u;
constexpr uint32_t kGdnHvQ4 = 32u;
constexpr uint32_t kGdnReplayStrideF4Q4 = 65u;   // 260 floats = 65 float4 alinhados a 16 B ([0]=dec, [1..3]=0, [4..131]=k, [132..259]=delta)

#if defined(__clang__)
using F32x4 = float __attribute__((ext_vector_type(4)));
using BF16x4 = short __attribute__((ext_vector_type(4)));
using BF16x8 = short __attribute__((ext_vector_type(8)));
using I32x8 = int32_t __attribute__((ext_vector_type(8)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
#else
using F32x4 = float __attribute__((vector_size(16)));
using BF16x4 = short __attribute__((vector_size(8)));
using BF16x8 = short __attribute__((vector_size(16)));
using I32x8 = int32_t __attribute__((vector_size(32)));
#endif

// @llmdoc MFMA nativa CDNA4 (`gfx950`) BF16 `16x16x32` fundindo um par sequencial `(a0, b0)` + `(a1, b1)` de
//         `16x16x16bf16_1k` em 1 única instrução (`2,01x` throughput, `0-ULP` na mesma ordem algébrica).
__device__ __forceinline__ F32x4 mfma_par_bf16x4_16x16x32_cdna4(
    BF16x4 a0,
    BF16x4 a1,
    BF16x4 b0,
    BF16x4 b1,
    F32x4 acc
) {
    const BF16x8 va = {a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]};
    const BF16x8 vb = {b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]};
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(va, vb, acc, 0, 0, 0);
}

// @llmdoc MFMA nativa CDNA4 (`gfx950`) BF16 `16x16x32` (2,01x throughput sobre `16x16x16bf16_1k`, 1 `uint4` = 8 BF16/lane).
__device__ __forceinline__ F32x4 mfma_f32_16x16x32_bf16_cdna4(
    const uint4& a_u4,
    const uint4& b_u4,
    F32x4 acc
) {
    const U32x4 va = {a_u4.x, a_u4.y, a_u4.z, a_u4.w};
    const U32x4 vb = {b_u4.x, b_u4.y, b_u4.z, b_u4.w};
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
        __builtin_bit_cast(BF16x8, va),
        __builtin_bit_cast(BF16x8, vb),
        acc, 0, 0, 0
    );
}

// @llmdoc Sobrecarga CDNA4 (`gfx950`) BF16 `16x16x32` aceitando dois `uint64_t` (4+4 BF16 de `i8x4_para_bf16x4_u64`).
__device__ __forceinline__ F32x4 mfma_f32_16x16x32_bf16_u64_cdna4(
    const uint4& a_u4,
    uint64_t b_lo,
    uint64_t b_hi,
    F32x4 acc
) {
    const uint4 b_u4 = make_uint4(
        uint32_t(b_lo), uint32_t(b_lo >> 32),
        uint32_t(b_hi), uint32_t(b_hi >> 32)
    );
    return mfma_f32_16x16x32_bf16_cdna4(a_u4, b_u4, acc);
}

// @llmdoc MFMA nativa CDNA4 (`gfx950`) OCP FP8 E4M3FN `16x16x128` (4,00x throughput sobre `16x16x32_fp8_fp8`,
//         zero `ds_swizzle`, 2 `uint4` = 32 B/lane cobrindo um bloco `K=128` inteiro em 1 instrução).
__device__ __forceinline__ F32x4 mfma_f32_16x16x128_fp8_cdna4(
    const uint4& a0,
    const uint4& a1,
    const uint4& w0,
    const uint4& w1,
    F32x4 acc
) {
    const I32x8 va = {
        int32_t(a0.x), int32_t(a0.y), int32_t(a0.z), int32_t(a0.w),
        int32_t(a1.x), int32_t(a1.y), int32_t(a1.z), int32_t(a1.w)
    };
    const I32x8 vb = {
        int32_t(w0.x), int32_t(w0.y), int32_t(w0.z), int32_t(w0.w),
        int32_t(w1.x), int32_t(w1.y), int32_t(w1.z), int32_t(w1.w)
    };
    return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va, vb, acc, 0, 0, 0, 0, 0, 0);
}

// @llmdoc Leitura streaming não-temporal de 128 bits (`uint4`) em HBM3 sem poluir L1/L2/L3 (`lm_head`, `gemm_skinny N>3072`, `out_proj`).
__device__ __forceinline__ uint4 carregar_u4_nt(const uint4* ptr) {
#if defined(__clang__)
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *ptr;
#endif
}

// @llmdoc Ponteiros explícitos no espaço de endereçamento global (`address_space(1)` em AMDGPU) para eliminar
//         instruções `flat_*` com verificação de abertura ao desreferenciar ponteiros carregados de tabelas `uint64_t*`.
#if defined(__clang__)
template <typename T>
using PtrGlobal = T __attribute__((address_space(1)))*;
template <typename T>
using PtrGlobalConst = const T __attribute__((address_space(1)))*;
#else
template <typename T>
using PtrGlobal = T*;
template <typename T>
using PtrGlobalConst = const T*;
#endif

// @llmdoc Leitura temporal de 128 bits (`float4`) em `address_space(1)` via `F32x4` nativo (0 `flat_*`).
__device__ __forceinline__ float4 carregar_f4_global(PtrGlobalConst<F32x4> ptr) {
    const F32x4 v = *ptr;
    return make_float4(v[0], v[1], v[2], v[3]);
}

#if defined(__clang__)
// @llmdoc Leitura temporal de 128 bits (`uint4`) em `address_space(1)` via `U32x4` nativo (0 `flat_*`, base SGPR preservada).
__device__ __forceinline__ uint4 carregar_u4_global(PtrGlobalConst<U32x4> ptr) {
    const U32x4 v = *ptr;
    return make_uint4(v[0], v[1], v[2], v[3]);
}

// @llmdoc Leitura streaming não-temporal de 128 bits (`uint4`) em `address_space(1)` (0 `flat_*`, base SGPR preservada).
__device__ __forceinline__ uint4 carregar_u4_nt(PtrGlobalConst<uint4> ptr) {
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<PtrGlobalConst<U32x4>>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
#endif

// @llmdoc Escrita temporal de 128 bits (`float4`) em `address_space(1)` via `F32x4` nativo (0 `flat_*`).
__device__ __forceinline__ void armazenar_f4_global(PtrGlobal<F32x4> ptr, float4 v) {
    *ptr = F32x4{v.x, v.y, v.z, v.w};
}

// @llmdoc Leitura streaming não-temporal de 128 bits (`float4`) em `address_space(1)` (0 `flat_*`, sem poluição L2/L3).
__device__ __forceinline__ float4 carregar_f4_nt(PtrGlobalConst<F32x4> ptr) {
#if defined(__clang__)
    const F32x4 v = __builtin_nontemporal_load(ptr);
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    return carregar_f4_global(ptr);
#endif
}

// @llmdoc Escrita streaming não-temporal de 128 bits (`float4`) em `address_space(1)` (0 `flat_*`, evita write-allocate L2/L3).
__device__ __forceinline__ void armazenar_f4_nt(PtrGlobal<F32x4> ptr, float4 v) {
#if defined(__clang__)
    const F32x4 vec = F32x4{v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(vec, ptr);
#else
    armazenar_f4_global(ptr, v);
#endif
}

// Remapeia de forma bijetiva um índice linear de CTA `wg_id in [0, total)` para os 8 XCDs da MI350X,
// concentrando fatias contíguas de trabalho (colunas `g_i`/`g_h` e blocos consecutivos do mesmo expert MoE) na L2
// de 4 MiB/XCD sem alterar a ABI nem a geometria de lançamento `dim3(...)`.
// @param wg_id Índice linear do workgroup ativo (`0 <= wg_id < total`).
// @param total Quantidade total de workgroups ativos no grid (`total >= 1`).
// @return Índice linear remapeado em `[0, total)` (bijeção exata para todo `total >= 1`).
// @llmdoc Wave 7B (Qwen4 v22): bijeção XCD-8 idêntica à validada em silício no Prefill v13 (`task-19712`).
__device__ __forceinline__ uint32_t swizzle_xcd8_linear(uint32_t wg_id, uint32_t total) {
    const uint32_t xcd = wg_id & 7u;
    const uint32_t slot = wg_id >> 3;
    const uint32_t base = total >> 3;
    const uint32_t rem = total & 7u;
    return xcd * base + ((xcd < rem) ? xcd : rem) + slot;
}

// @llmdoc Mantém ponteiro uniforme de wave em par SGPR no `address_space(1)` (0 `flat_*`, 0 `v_add_co_u32` 64-bit).
__device__ __forceinline__ PtrGlobalConst<uint8_t> ptr_para_sgpr_u8(const uint8_t* p) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = uint32_t(__builtin_amdgcn_readfirstlane(int(uint32_t(addr))));
    const uint32_t hi = uint32_t(__builtin_amdgcn_readfirstlane(int(uint32_t(addr >> 32))));
    return reinterpret_cast<PtrGlobalConst<uint8_t>>(uint64_t(lo) | (uint64_t(hi) << 32));
}

__device__ __forceinline__ float bf16_para_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_para_bf16_rne(float x) {
    return __builtin_bit_cast(uint16_t, static_cast<__bf16>(x));
}

// @llmdoc Controles DPP: borboletas intra-linha sem `ds_bpermute` nem `s_waitcnt`.
constexpr int kDppXor1 = 0xB1;         // quad_perm:[1,0,3,2]
constexpr int kDppXor2 = 0x4E;         // quad_perm:[2,3,0,1]
constexpr int kDppMeioEspelho = 0x141; // row_half_mirror (parceiro xor 4 após xor 1,2)
constexpr int kDppEspelho = 0x140;     // row_mirror (parceiro xor 8 após xor 1,2,4)

// @llmdoc Move registrador `uint32_t` entre lanes na mesma linha de 16 via instrução DPP.
template <int CTRL>
__device__ __forceinline__ uint32_t dpp_mover_u32(uint32_t v) {
    return uint32_t(__builtin_amdgcn_mov_dpp(int(v), CTRL, 0xF, 0xF, false));
}

// @llmdoc Move registrador `float` entre lanes na mesma linha de 16 via instrução DPP.
template <int CTRL>
__device__ __forceinline__ float dpp_mover_f32(float v) {
    return __uint_as_float(dpp_mover_u32<CTRL>(__float_as_uint(v)));
}

// @llmdoc Lê `float` de um lane fixo da wave64 para SGPR sem tráfego de LDS (`v_readlane_b32`).
__device__ __forceinline__ float ler_lane_f32(float v, int lane_src) {
    return __uint_as_float(uint32_t(__builtin_amdgcn_readlane(int(__float_as_uint(v)), lane_src)));
}

// @llmdoc Redução de soma em wave64 via DPP + `v_readlane_b32` (0 `ds_bpermute`, 0 `s_waitcnt`).
__device__ __forceinline__ float reduzir_soma_wave64(float v) {
    v += dpp_mover_f32<kDppXor1>(v);
    v += dpp_mover_f32<kDppXor2>(v);
    v += dpp_mover_f32<kDppMeioEspelho>(v);
    v += dpp_mover_f32<kDppEspelho>(v);
    const float r0 = ler_lane_f32(v, 0);
    const float r1 = ler_lane_f32(v, 16);
    const float r2 = ler_lane_f32(v, 32);
    const float r3 = ler_lane_f32(v, 48);
    return (r0 + r1) + (r2 + r3);
}

// @llmdoc Redução de soma em sub-wave32 (`lanes 0..31` e `32..63` independentes) via DPP + `v_readlane_b32`.
__device__ __forceinline__ float reduzir_soma_subwave32(float v) {
    v += dpp_mover_f32<kDppXor1>(v);
    v += dpp_mover_f32<kDppXor2>(v);
    v += dpp_mover_f32<kDppMeioEspelho>(v);
    v += dpp_mover_f32<kDppEspelho>(v);
    const float r0 = ler_lane_f32(v, 0);
    const float r1 = ler_lane_f32(v, 16);
    const float r2 = ler_lane_f32(v, 32);
    const float r3 = ler_lane_f32(v, 48);
    return (__lane_id() & 32u) ? (r2 + r3) : (r0 + r1);
}

// @llmdoc Redução de soma em sub-wave16 (cada linha de 16 lanes independente) via DPP (`0 ds_bpermute`, `0 LDS`).
__device__ __forceinline__ float reduzir_soma_subwave16(float v) {
    v += dpp_mover_f32<kDppXor1>(v);
    v += dpp_mover_f32<kDppXor2>(v);
    v += dpp_mover_f32<kDppMeioEspelho>(v);
    v += dpp_mover_f32<kDppEspelho>(v);
    return v;
}

// @llmdoc Redução de máximo `uint32_t` em wave64 via DPP + `v_readlane_b32` (`0 ds_bpermute`, `0 s_waitcnt`).
__device__ __forceinline__ uint32_t reduzir_max_wave64_u32(uint32_t v) {
    const uint32_t x1 = dpp_mover_u32<kDppXor1>(v);
    v = (x1 > v) ? x1 : v;
    const uint32_t x2 = dpp_mover_u32<kDppXor2>(v);
    v = (x2 > v) ? x2 : v;
    const uint32_t x4 = dpp_mover_u32<kDppMeioEspelho>(v);
    v = (x4 > v) ? x4 : v;
    const uint32_t x8 = dpp_mover_u32<kDppEspelho>(v);
    v = (x8 > v) ? x8 : v;
    const uint32_t r0 = uint32_t(__builtin_amdgcn_readlane(int(v), 0));
    const uint32_t r1 = uint32_t(__builtin_amdgcn_readlane(int(v), 16));
    const uint32_t r2 = uint32_t(__builtin_amdgcn_readlane(int(v), 32));
    const uint32_t r3 = uint32_t(__builtin_amdgcn_readlane(int(v), 48));
    const uint32_t m01 = (r1 > r0) ? r1 : r0;
    const uint32_t m23 = (r3 > r2) ? r3 : r2;
    return (m23 > m01) ? m23 : m01;
}

__device__ __forceinline__ float dot_u4_bf16_acc(uint4 a, uint4 b, float acc) {
    const uint32_t ax[4] = {a.x, a.y, a.z, a.w};
    const uint32_t bx[4] = {b.x, b.y, b.z, b.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc = fmaf(bf16_para_f32(uint16_t(ax[j])), bf16_para_f32(uint16_t(bx[j])), acc);
        acc = fmaf(bf16_para_f32(uint16_t(ax[j] >> 16)), bf16_para_f32(uint16_t(bx[j] >> 16)), acc);
    }
    return acc;
}

__device__ __forceinline__ float accum_normed_dot_u4(
    uint4 px,
    uint4 pw_norm,
    uint4 pw_down,
    float inv_rms,
    float acc,
    uint4& normed_out_u4
) {
    const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
    const uint32_t an[4] = {pw_norm.x, pw_norm.y, pw_norm.z, pw_norm.w};
    const uint32_t ad[4] = {pw_down.x, pw_down.y, pw_down.z, pw_down.w};
    uint32_t ao[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x0 = bf16_para_f32(uint16_t(ax[j]));
        const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
        const float w0 = 1.0f + bf16_para_f32(uint16_t(an[j]));
        const float w1 = 1.0f + bf16_para_f32(uint16_t(an[j] >> 16));
        const uint16_t n0_bf = f32_para_bf16_rne(x0 * inv_rms * w0);
        const uint16_t n1_bf = f32_para_bf16_rne(x1 * inv_rms * w1);
        ao[j] = uint32_t(n0_bf) | (uint32_t(n1_bf) << 16);
        acc = fmaf(bf16_para_f32(n0_bf), bf16_para_f32(uint16_t(ad[j])), acc);
        acc = fmaf(bf16_para_f32(n1_bf), bf16_para_f32(uint16_t(ad[j] >> 16)), acc);
    }
    normed_out_u4 = make_uint4(ao[0], ao[1], ao[2], ao[3]);
    return acc;
}

__device__ __forceinline__ uint16_t bf16_de_i8(int8_t b) {
    // Todo int8 em [-128, 127] tem os 16 bits inferiores de float32 nulos: deslocamento >> 16 é bit-exato.
    return uint16_t(__float_as_uint(float(b)) >> 16);
}

__device__ __forceinline__ uint64_t i8x4_para_bf16x4_u64(uint32_t pack4) {
    const uint16_t b0 = bf16_de_i8(int8_t(pack4 & 0xffu));
    const uint16_t b1 = bf16_de_i8(int8_t((pack4 >> 8) & 0xffu));
    const uint16_t b2 = bf16_de_i8(int8_t((pack4 >> 16) & 0xffu));
    const uint16_t b3 = bf16_de_i8(int8_t((pack4 >> 24) & 0xffu));
    return uint64_t(b0) | (uint64_t(b1) << 16) | (uint64_t(b2) << 32) | (uint64_t(b3) << 48);
}

__device__ __forceinline__ float dot_f32x16_i8_acc(const float* x16, uint4 q16, float acc) {
    const uint32_t qx[4] = {q16.x, q16.y, q16.z, q16.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t qw = qx[j];
        acc = fmaf(x16[j * 4 + 0], float(int8_t(qw & 0xffu)), acc);
        acc = fmaf(x16[j * 4 + 1], float(int8_t((qw >> 8) & 0xffu)), acc);
        acc = fmaf(x16[j * 4 + 2], float(int8_t((qw >> 16) & 0xffu)), acc);
        acc = fmaf(x16[j * 4 + 3], float(int8_t((qw >> 24) & 0xffu)), acc);
    }
    return acc;
}

// @llmdoc Retorna o máximo FP32 entre `a` e `b` com propagação explícita de `NaN` (regra D-R32-1:
//         ao contrário de `fmaxf` IEEE que descarta um único `NaN`, qualquer entrada `NaN` resulta em `NAN`).
__device__ __forceinline__ float fmax_propagar_nan_f32(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

__device__ __forceinline__ float fmaxf_prop_nan(float a, float b) {
    return fmax_propagar_nan_f32(a, b);
}

// @llmdoc Satura `ac_raw` para o intervalo `[1, T]` como guarda de segurança contra índices fora dos limites.
//         Contrato obrigatório do host: todo chamador deve gravar `1 <= aceitos <= T` em `aceitos_por_req`
//         (inclusive slots de padding devem gravar `1`, nunca `0`, pois `ac_raw < 1` é saturado para `1`).
__device__ __forceinline__ uint32_t clampear_aceitos_req_q4(int32_t ac_raw, uint32_t T) {
    if (ac_raw < 1) return 1u;
    const uint32_t ac = uint32_t(ac_raw);
    return (ac > T) ? T : ac;
}

__device__ __forceinline__ float reduzir_max_subwave16_prop_nan(float v) {
    v = fmaxf_prop_nan(v, dpp_mover_f32<kDppXor1>(v));
    v = fmaxf_prop_nan(v, dpp_mover_f32<kDppXor2>(v));
    v = fmaxf_prop_nan(v, dpp_mover_f32<kDppMeioEspelho>(v));
    v = fmaxf_prop_nan(v, dpp_mover_f32<kDppEspelho>(v));
    return v;
}

// @llmdoc Redução de máximo em wave64 via DPP + `v_readlane_b32` (0 `ds_bpermute`, 0 `s_waitcnt`).
__device__ __forceinline__ float reduzir_max_wave64(float v) {
    v = fmaxf(v, dpp_mover_f32<kDppXor1>(v));
    v = fmaxf(v, dpp_mover_f32<kDppXor2>(v));
    v = fmaxf(v, dpp_mover_f32<kDppMeioEspelho>(v));
    v = fmaxf(v, dpp_mover_f32<kDppEspelho>(v));
    const float r0 = ler_lane_f32(v, 0);
    const float r1 = ler_lane_f32(v, 16);
    const float r2 = ler_lane_f32(v, 32);
    const float r3 = ler_lane_f32(v, 48);
    return fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
}

// @llmdoc Redução de máximo NaN-propagante em wave64 via DPP + `v_readlane_b32` (0 `ds_bpermute`, 0 `s_waitcnt`).
__device__ __forceinline__ float reduzir_max_wave64_prop_nan(float v) {
    v = fmaxf_prop_nan(v, dpp_mover_f32<kDppXor1>(v));
    v = fmaxf_prop_nan(v, dpp_mover_f32<kDppXor2>(v));
    v = fmaxf_prop_nan(v, dpp_mover_f32<kDppMeioEspelho>(v));
    v = fmaxf_prop_nan(v, dpp_mover_f32<kDppEspelho>(v));
    const float r0 = ler_lane_f32(v, 0);
    const float r1 = ler_lane_f32(v, 16);
    const float r2 = ler_lane_f32(v, 32);
    const float r3 = ler_lane_f32(v, 48);
    return fmaxf_prop_nan(fmaxf_prop_nan(r0, r1), fmaxf_prop_nan(r2, r3));
}

// @llmdoc Redução de máximo `uint32_t` em grupo de `TPG` (`64` ou `32`) lanes via DPP + `v_readlane_b32`.
template <uint32_t TPG>
__device__ __forceinline__ uint32_t reduzir_max_u32_dpp(uint32_t v) {
    static_assert(TPG == 64u || TPG == 32u, "TPG must be 64 or 32");
    uint32_t o = dpp_mover_u32<kDppXor1>(v);
    v = (o > v) ? o : v;
    o = dpp_mover_u32<kDppXor2>(v);
    v = (o > v) ? o : v;
    o = dpp_mover_u32<kDppMeioEspelho>(v);
    v = (o > v) ? o : v;
    o = dpp_mover_u32<kDppEspelho>(v);
    v = (o > v) ? o : v;
    const uint32_t r0 = uint32_t(__builtin_amdgcn_readlane(int(v), 0));
    const uint32_t r1 = uint32_t(__builtin_amdgcn_readlane(int(v), 16));
    const uint32_t r2 = uint32_t(__builtin_amdgcn_readlane(int(v), 32));
    const uint32_t r3 = uint32_t(__builtin_amdgcn_readlane(int(v), 48));
    const uint32_t m01 = (r1 > r0) ? r1 : r0;
    const uint32_t m23 = (r3 > r2) ? r3 : r2;
    if constexpr (TPG == 64u) {
        return (m23 > m01) ? m23 : m01;
    } else {
        return (__lane_id() & 32u) ? m23 : m01;
    }
}

// @llmdoc Varredura de soma inclusiva `int32_t` em wave64 via `update_dpp` (`row_shr:1/2/4/8`) + `readlane` (0 `ds_bpermute`, 0 `saveexec`).
__device__ __forceinline__ int32_t varredura_inclusiva_wave64_i32(int32_t v, uint32_t lane) {
    v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xF, 0xF, true);
    const int32_t s0 = __builtin_amdgcn_readlane(v, 15);
    const int32_t s1 = __builtin_amdgcn_readlane(v, 31);
    const int32_t s2 = __builtin_amdgcn_readlane(v, 47);
    const uint32_t linha = lane >> 4;
    const int32_t soma_ant = ((linha >= 1u) ? s0 : 0) + ((linha >= 2u) ? s1 : 0) + ((linha >= 3u) ? s2 : 0);
    return v + soma_ant;
}

// @llmdoc Varredura de soma inclusiva `uint32_t` em wave64 via `update_dpp` (`row_shr:1/2/4/8`) + `readlane` (`0 ds_bpermute`).
__device__ __forceinline__ uint32_t varredura_inclusiva_wave64_u32(uint32_t v, uint32_t lane) {
    v += __builtin_amdgcn_update_dpp(0u, v, 0x111, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x112, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x114, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x118, 0xF, 0xF, true);
    const uint32_t s0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int32_t>(v), 15));
    const uint32_t s1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int32_t>(v), 31));
    const uint32_t s2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int32_t>(v), 47));
    const uint32_t linha = lane >> 4;
    const uint32_t soma_ant = ((linha >= 1u) ? s0 : 0u) + ((linha >= 2u) ? s1 : 0u) + ((linha >= 3u) ? s2 : 0u);
    return v + soma_ant;
}

// @llmdoc Empacota `(valor BF16, índice 0..255)` em chave `uint32_t` monotônica bit-exata para `eh_melhor_topk_f32`
//         de forma 100% branchless (0 `s_and_saveexec_b64`, permitindo agrupamento paralelo de `global_load_ushort`):
//         NaN (`0xffff`) > +inf (`0xff80`) > +finito > +-0.0 (`0x8000`) > -finito > -inf (`0x007f`) > sentinela `0`;
//         em empate (inclusive entre dois NaNs ou +-0.0), menor índice `idx` gera maior `255 - idx` e vence.
__device__ __forceinline__ uint32_t bf16_para_chave_topk_u32(uint16_t b, uint32_t idx) {
    const uint32_t u = uint32_t(b);
    const uint32_t neg_mask = uint32_t(-int32_t(u >> 15));
    const uint32_t xor_mask = (neg_mask & 0xffffu) | 0x8000u;
    uint32_t k16 = u ^ xor_mask;
    const uint32_t eh_neg0 = uint32_t(-int32_t(u == 0x8000u));
    k16 = (k16 & ~eh_neg0) | (0x8000u & eh_neg0);
    const uint32_t eh_nan = uint32_t(-int32_t((u & 0x7fffu) > 0x7f80u));
    k16 = (k16 & ~eh_nan) | (0xffffu & eh_nan);
    return (k16 << 8) | (255u - idx);
}

// @llmdoc Decodifica chave empacotada `uint32_t` de `bf16_para_chave_topk_u32` de volta para `float` exato (100% branchless).
__device__ __forceinline__ float chave_topk_u32_para_f32(uint32_t chave) {
    const uint32_t k16 = chave >> 8;
    const uint32_t neg_mask = uint32_t(-int32_t((k16 >> 15) ^ 1u));
    const uint32_t xor_mask = (neg_mask & 0xffffu) | 0x8000u;
    uint32_t b = k16 ^ xor_mask;
    const uint32_t eh_nan = uint32_t(-int32_t(k16 == 0xffffu));
    b = (b & ~eh_nan) | (0x7fc0u & eh_nan);
    return bf16_para_f32(uint16_t(b));
}

// @llmdoc Quantiza um bloco de 128 floats (`2` elementos por lane numa wave64) para OCP FP8 E4M3FN (CDNA4 gfx950, escala 1×128):
//         reduz `max(|x|)` com propagação de `NaN` via `reduzir_max_wave64_prop_nan`, grava `escala = max(maximo, 1e-10f) / 448.0f`
//         em `*sa_slot` (lane 0), converte o par via `__builtin_amdgcn_cvt_pk_fp8_f32` e força `0x7Fu` em qualquer `NaN`.
__device__ __forceinline__ void quantizar_par_fp8_1x128(
    float x0,
    float x1,
    uint32_t lane,
    float* sa_slot,
    uint8_t* dst0,
    uint8_t* dst1
) {
    const float abs_par = (isnan(x0) || isnan(x1)) ? NAN : fmaxf(fabsf(x0), fabsf(x1));
    const float maximo = reduzir_max_wave64_prop_nan(abs_par);
    const bool bloco_nan = isnan(maximo);
    const float escala = bloco_nan ? NAN : (fmaxf(maximo, 1e-10f) * (1.0f / 448.0f));
    if (lane == 0u) *sa_slot = escala;
    const float inv = __builtin_amdgcn_rcpf(escala);
    const float s0 = x0 * inv;
    const float s1 = x1 * inv;
    const float a = fminf(448.0f, fmaxf(-448.0f, s0));
    const float b = fminf(448.0f, fmaxf(-448.0f, s1));
    const uint32_t bits = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    *dst0 = (bloco_nan || isnan(x0) || isnan(s0)) ? uint8_t(0x7fu) : uint8_t(bits);
    *dst1 = (bloco_nan || isnan(x1) || isnan(s1)) ? uint8_t(0x7fu) : uint8_t(bits >> 8);
}

// @llmdoc Variante coalescida `global_store_short` (128 B/wave em vez de 2× `global_store_byte`) para pares contíguos `(2*lane, 2*lane+1)`,
//         delegando 100% à helper única `quantizar_par_fp8_1x128` (sem duplicar `__builtin_amdgcn_cvt_pk_fp8_f32`).
__device__ __forceinline__ void quantizar_par_fp8_1x128_u16(
    float x0,
    float x1,
    uint32_t lane,
    float* sa_slot,
    uint16_t* dst_u16
) {
    uint8_t q0 = 0u;
    uint8_t q1 = 0u;
    quantizar_par_fp8_1x128(x0, x1, lane, sa_slot, &q0, &q1);
    *dst_u16 = uint16_t(q0) | (uint16_t(q1) << 8);
}

// @llmdoc Converte bits brutos IEEE-754 FP32 em chave `uint32_t` ordenável sem branch (`NaN -> 0xffffffff`, `-0.0 == +0.0`,
//         mínimo válido `-inf -> 0x007fffff`, logo `0u` é sentinela impossível para qualquer float32 válido).
__device__ __forceinline__ uint32_t uint_float_para_chave_radix_ord(uint32_t u) {
    const uint32_t abs_u = u & 0x7fffffffu;
    if (u == 0x80000000u) u = 0u;
    const uint32_t mask = uint32_t(int32_t(u) >> 31) | 0x80000000u;
    const uint32_t ord = u ^ mask;
    return (abs_u > 0x7f800000u) ? 0xffffffffu : ord;
}

__device__ __forceinline__ uint32_t float_para_chave_radix_ord(float x) {
    return uint_float_para_chave_radix_ord(__float_as_uint(x));
}

// @llmdoc Prefixo exclusivo + total de 16 contadores de wave em 1 `ds_read_b32` + 4 DPP (`row_shr:1/2/4/8`) + 2 `readlane` (`0 ds_bpermute`).
__device__ __forceinline__ void somar_prefixo_16_dpp(
    const uint32_t (&arr)[16],
    uint32_t lane,
    uint32_t wave_s,
    uint32_t& out_off,
    uint32_t& out_tot
) {
    const uint32_t v = (lane < 16u) ? arr[lane] : 0u;
    int32_t s = int32_t(v);
    s += __builtin_amdgcn_update_dpp(0, s, 0x111, 0xF, 0xF, true);
    s += __builtin_amdgcn_update_dpp(0, s, 0x112, 0xF, 0xF, true);
    s += __builtin_amdgcn_update_dpp(0, s, 0x114, 0xF, 0xF, true);
    s += __builtin_amdgcn_update_dpp(0, s, 0x118, 0xF, 0xF, true);
    const uint32_t exc = uint32_t(s) - v;
    out_off = uint32_t(__builtin_amdgcn_readlane(int(exc), int(wave_s)));
    out_tot = uint32_t(__builtin_amdgcn_readlane(s, 15));
}

// @llmdoc Acumula 4 buckets `uint32_t` por lane em `lds_hist` removendo até 2 buckets quentes da wave via `__ballot`+`__popcll`
//         (corta contenção de `ds_add_u32` em até 64× quando scores reais se concentram em poucos expoentes) + coalescência intra-thread.
__device__ __forceinline__ void acumular_hist4_wave(
    uint32_t* lds_hist,
    uint32_t lane,
    uint32_t b0,
    uint32_t b1_i,
    uint32_t b2_i,
    uint32_t b3_i
) {
    const uint64_t m_act = __ballot(true);
    const uint32_t fl0 = uint32_t(__builtin_ctzll(m_act));
    const uint32_t b_hot = uint32_t(__builtin_amdgcn_readlane(int(b0), int(fl0)));
    const bool h0 = (b0 == b_hot);
    const bool h1 = (b1_i == b_hot);
    const bool h2 = (b2_i == b_hot);
    const bool h3 = (b3_i == b_hot);
    const uint32_t cnt_hot =
        uint32_t(__popcll(__ballot(h0))) + uint32_t(__popcll(__ballot(h1))) +
        uint32_t(__popcll(__ballot(h2))) + uint32_t(__popcll(__ballot(h3)));
    if (lane == fl0) {
        atomicAdd(&lds_hist[b_hot], cnt_hot);
    }
    if (h0) b0 = 0xffffffffu;
    if (h1) b1_i = 0xffffffffu;
    if (h2) b2_i = 0xffffffffu;
    if (h3) b3_i = 0xffffffffu;

    const uint32_t rem_any =
        (b0 != 0xffffffffu) ? b0 : ((b1_i != 0xffffffffu) ? b1_i : ((b2_i != 0xffffffffu) ? b2_i : b3_i));
    const uint64_t m_rem = __ballot(rem_any != 0xffffffffu);
    if (m_rem == 0ull) return;

    const uint32_t fl1 = uint32_t(__builtin_ctzll(m_rem));
    const uint32_t b_hot2 = uint32_t(__builtin_amdgcn_readlane(int(rem_any), int(fl1)));
    const bool p0 = (b0 == b_hot2);
    const bool p1 = (b1_i == b_hot2);
    const bool p2 = (b2_i == b_hot2);
    const bool p3 = (b3_i == b_hot2);
    const uint32_t cnt_hot2 =
        uint32_t(__popcll(__ballot(p0))) + uint32_t(__popcll(__ballot(p1))) +
        uint32_t(__popcll(__ballot(p2))) + uint32_t(__popcll(__ballot(p3)));
    if (lane == fl1) {
        atomicAdd(&lds_hist[b_hot2], cnt_hot2);
    }
    if (p0) b0 = 0xffffffffu;
    if (p1) b1_i = 0xffffffffu;
    if (p2) b2_i = 0xffffffffu;
    if (p3) b3_i = 0xffffffffu;

    if (b0 != 0xffffffffu) {
        uint32_t c0 = 1u;
        if (b1_i == b0) { ++c0; b1_i = 0xffffffffu; }
        if (b2_i == b0) { ++c0; b2_i = 0xffffffffu; }
        if (b3_i == b0) { ++c0; b3_i = 0xffffffffu; }
        atomicAdd(&lds_hist[b0], c0);
    }
    if (b1_i != 0xffffffffu) {
        uint32_t c1 = 1u;
        if (b2_i == b1_i) { ++c1; b2_i = 0xffffffffu; }
        if (b3_i == b1_i) { ++c1; b3_i = 0xffffffffu; }
        atomicAdd(&lds_hist[b1_i], c1);
    }
    if (b2_i != 0xffffffffu) {
        uint32_t c2 = 1u;
        if (b3_i == b2_i) { ++c2; b3_i = 0xffffffffu; }
        atomicAdd(&lds_hist[b2_i], c2);
    }
    if (b3_i != 0xffffffffu) {
        atomicAdd(&lds_hist[b3_i], 1u);
    }
}

// @llmdoc Acumula 1 bucket condicional por lane em `hist` com skip rápido de wave vazia e coalescência do bucket quente (`0 ds_bpermute`).
__device__ __forceinline__ void acumular_hist1_wave(
    uint32_t* hist,
    uint32_t lane,
    bool hit,
    uint32_t bucket
) {
    const uint64_t m_hit = __ballot(hit);
    if (m_hit == 0ull) return;
    const uint32_t fl = uint32_t(__builtin_ctzll(m_hit));
    const uint32_t b_hot = uint32_t(__builtin_amdgcn_readlane(int(bucket), int(fl)));
    const uint64_t m_same = __ballot(hit && (bucket == b_hot));
    if (lane == fl) {
        atomicAdd(&hist[b_hot], uint32_t(__popcll(m_same)));
    }
    if (hit && (bucket != b_hot)) {
        atomicAdd(&hist[bucket], 1u);
    }
}

// Comparador NaN-aware para top-k decrescente (regra D-R32-1 / `torch.topk(..., largest=True)`):
// NaN vence finito; entre dois NaNs vence o menor índice; entre finitos vence maior valor e menor índice no empate.
__device__ __forceinline__ bool eh_melhor_topk_f32(float v, int32_t i, float bv, int32_t bi) {
    const bool v_nan = isnan(v);
    const bool bv_nan = isnan(bv);
    if (v_nan) return !bv_nan || (i < bi);
    if (bv_nan) return false;
    return (v > bv) || (v == bv && i < bi);
}

// =================================================================================================
// 1. HYPER-CONNECTIONS FUNDIDOS PARA DECODE QWEN4 (`H=2048, HC=8192`)
// =================================================================================================

// 1.0a. Kernel 1 HC Fundido (`norm + w_down + silu(bf16(bf16(dot) * 0.25))`):
//       Substitui `mk_hc_norm_bf16_q4` + `F.linear(w_down)` + `mk_hc_silu_div4_inplace_bf16` em 1 único launch.
//       Grid = 256 (1 CTA por linha `n` de `w_down [256, 8192]`), Block = 256 (4 waves64).
//       Cada ramo `r = 0..3` possui 2048 elementos BF16 (exatamente 1 `uint4` coalescido por thread!).
//       Pré-carrega toda a linha `w_down[n, :]` (4,19 MB totais, 1× na HBM3) antes do cálculo da Gemma RMSNorm
//       por ramo (`H=2048, eps=1e-6`), grava `normed_out` cooperativamente sem corrida pelos CTAs `0..31`
//       (fatia única `(r, l)` por CTA) e reduz o produto escalar com apenas 2 `__syncthreads()` e 0 spill.
template <uint32_t L_CAP>
__global__ __launch_bounds__(256, 2) void kernel_q4_hc_norm_down_silu_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    uint16_t* __restrict__ down_out,
    uint32_t L
) {
    const uint32_t n = blockIdx.x;
    if (n >= 256u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    const uint4* wd_row_u4 = reinterpret_cast<const uint4*>(w_down + uint64_t(n) * 8192u);
    const uint4 wd[4] = {
        wd_row_u4[0u * 256u + tid],
        wd_row_u4[1u * 256u + tid],
        wd_row_u4[2u * 256u + tid],
        wd_row_u4[3u * 256u + tid],
    };

    __shared__ float lds_sq[4][L_CAP][4];
    __shared__ float lds_dot[L_CAP][4];

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint32_t l = 0u; l < L_CAP; ++l) {
            if (l < L) {
                const uint4 px = reinterpret_cast<const uint4*>(x + (uint64_t(l) * 4u + r) * 2048u)[tid];
                const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
                float sq = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v0 = bf16_para_f32(uint16_t(ax[j]));
                    const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                    sq = fmaf(v0, v0, sq);
                    sq = fmaf(v1, v1, sq);
                }
                sq = reduzir_soma_wave64(sq);
                if (lane == 0u) lds_sq[r][l][wave] = sq;
            }
        }
    }
    __syncthreads();

    float acc[L_CAP];
    #pragma unroll
    for (uint32_t l = 0u; l < L_CAP; ++l) acc[l] = 0.0f;

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint4 pw_norm = reinterpret_cast<const uint4*>(w_norm + uint64_t(r) * 2048u)[tid];
        #pragma unroll
        for (uint32_t l = 0u; l < L_CAP; ++l) {
            if (l < L) {
                const float soma_sq =
                    lds_sq[r][l][0] + lds_sq[r][l][1] + lds_sq[r][l][2] + lds_sq[r][l][3];
                const float inv_rms = rsqrtf(soma_sq * (1.0f / 2048.0f) + 1e-6f);
                const uint4 px = reinterpret_cast<const uint4*>(x + (uint64_t(l) * 4u + r) * 2048u)[tid];
                uint4 normed_u4;
                acc[l] = accum_normed_dot_u4(px, pw_norm, wd[r], inv_rms, acc[l], normed_u4);
                if (n == r * 8u + l) {
                    uint4* dst_u4 = reinterpret_cast<uint4*>(normed_out + (uint64_t(l) * 4u + r) * 2048u);
                    dst_u4[tid] = normed_u4;
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t l = 0u; l < L_CAP; ++l) {
        if (l < L) {
            const float s = reduzir_soma_wave64(acc[l]);
            if (lane == 0u) lds_dot[l][wave] = s;
        }
    }
    __syncthreads();

    if (tid < L) {
        const float tot = lds_dot[tid][0] + lds_dot[tid][1] + lds_dot[tid][2] + lds_dot[tid][3];
        const uint16_t down_bf = f32_para_bf16_rne(tot);
        const float v = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(down_bf) * 0.25f));
        down_out[uint64_t(tid) * 256u + n] = f32_para_bf16_rne(v * (1.0f / (1.0f + expf(-v))));
    }
}

// 1.0b. Kernel 2 HC Fundido (`w_up + sigmoid + hc_mix` + `raw_inject` em paralelo no mesmo launch):
//       Grid = 260 (com `w_inject`) ou 256 (sem `w_inject`, mixer final), Block = 256 (4 waves64, Occ=2):
//       - CTAs 0..255: 8 sub-waves de 32 lanes por CTA (`sub = tid >> 5` -> 8 colunas `d = bid*8 + sub`,
//         `k_grp = tid & 31` -> 1 `uint4` = 8 BF16/lane cobrindo K=256). Lê `w_up` 1× (4,19 MB coalescido),
//         mantém `down[0..L-1, k_grp*8..+7]` em registradores (zero LDS, zero `__syncthreads()`!), aplica
//         arredondamento BF16 intermediário exato de `up` + `sigmoid(up)` + `0.25 * sum_r normed * g`.
//       - CTAs 256..259: computam `raw_inject_out[l, b]` (`b = bid - 256`) em paralelo na 2ª vaga `Occ=2` das CUs sem
//         `atomicAdd`, 100% determinístico e oculto sob a leitura de `w_up`. Zero VGPR/SGPR spill.
template <uint32_t L_CAP>
__global__ __launch_bounds__(256, 2) void kernel_q4_hc_up_mix_inject_bf16(
    const uint16_t* __restrict__ normed,
    const uint16_t* __restrict__ down,
    const uint16_t* __restrict__ w_up,
    const uint16_t* __restrict__ w_inject,
    uint16_t* __restrict__ mixed_out,
    uint16_t* __restrict__ raw_inject_out,
    uint32_t L
) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (bid < 256u) {
        const uint32_t sub = tid >> 5;
        const uint32_t k_grp = tid & 31u;
        const uint32_t d = bid * 8u + sub;

        const uint4 wu[4] = {
            reinterpret_cast<const uint4*>(w_up + uint64_t(0u * 2048u + d) * 256u)[k_grp],
            reinterpret_cast<const uint4*>(w_up + uint64_t(1u * 2048u + d) * 256u)[k_grp],
            reinterpret_cast<const uint4*>(w_up + uint64_t(2u * 2048u + d) * 256u)[k_grp],
            reinterpret_cast<const uint4*>(w_up + uint64_t(3u * 2048u + d) * 256u)[k_grp],
        };

        uint4 dl[L_CAP];
        float mix_acc[L_CAP];
        #pragma unroll
        for (uint32_t l = 0u; l < L_CAP; ++l) {
            mix_acc[l] = 0.0f;
            if (l < L) {
                dl[l] = reinterpret_cast<const uint4*>(down + uint64_t(l) * 256u)[k_grp];
            }
        }

        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint32_t l = 0u; l < L_CAP; ++l) {
                if (l < L) {
                    float p = dot_u4_bf16_acc(dl[l], wu[r], 0.0f);
                    p = reduzir_soma_subwave32(p);
                    if (k_grp == 0u) {
                        const float up_v = bf16_para_f32(f32_para_bf16_rne(p));
                        const float g = 1.0f / (1.0f + expf(-up_v));
                        const float nv = bf16_para_f32(normed[uint64_t(l) * 8192u + r * 2048u + d]);
                        mix_acc[l] = fmaf(nv, g, mix_acc[l]);
                    }
                }
            }
        }

        if (k_grp == 0u) {
            #pragma unroll
            for (uint32_t l = 0u; l < L_CAP; ++l) {
                if (l < L) {
                    mixed_out[uint64_t(l) * 2048u + d] = f32_para_bf16_rne(mix_acc[l] * 0.25f);
                }
            }
        }
        return;
    }

    const uint32_t b = bid - 256u;
    if (b >= 4u || w_inject == nullptr || raw_inject_out == nullptr) return;

    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint4* wi_u4 = reinterpret_cast<const uint4*>(w_inject + uint64_t(b) * 8192u);
    const uint4 wi[4] = {
        wi_u4[0u * 256u + tid],
        wi_u4[1u * 256u + tid],
        wi_u4[2u * 256u + tid],
        wi_u4[3u * 256u + tid],
    };

    float inj[L_CAP];
    #pragma unroll
    for (uint32_t l = 0u; l < L_CAP; ++l) inj[l] = 0.0f;

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint32_t l = 0u; l < L_CAP; ++l) {
            if (l < L) {
                const uint4 nv = reinterpret_cast<const uint4*>(
                    normed + (uint64_t(l) * 4u + r) * 2048u
                )[tid];
                inj[l] = dot_u4_bf16_acc(nv, wi[r], inj[l]);
            }
        }
    }

    __shared__ float lds_inj[L_CAP][4];
    #pragma unroll
    for (uint32_t l = 0u; l < L_CAP; ++l) {
        if (l < L) {
            const float s = reduzir_soma_wave64(inj[l]);
            if (lane == 0u) lds_inj[l][wave] = s;
        }
    }
    __syncthreads();

    if (tid < L) {
        const float tot = lds_inj[tid][0] + lds_inj[tid][1] + lds_inj[tid][2] + lds_inj[tid][3];
        raw_inject_out[uint64_t(tid) * 4u + b] = f32_para_bf16_rne(tot);
    }
}

// 1.0c-w16. Macro-Kernel 1 HC FUSED Onda 1 (`Block = 1024`, 16 waves/CTA = 4 waves/SIMD!) para `5 <= L <= 16` (`B=1 T=8`):
//           Grid = (16, 4, 4) = 256 CTAs com `swizzle_xcd8_linear(wg_lin, 256u)`.
//           - Cada wave normaliza EXATAMENTE 1 token (`l = wave_s`, ZERO loop!) com 4 waves/SIMD escondendo latência L2;
//           - Todos os loads L2 (`w_norm` + `x`) são emitidos ANTES do único `uint4` HBM3 NT `reg_w` (`asm memory`),
//             eliminando stalls `vmcnt(0)` atrás de HBM3;
//           - `lds_norm[16][128]` (`16 KiB`) + `lds_w[16][128]` (`16 KiB`) + `lds_red[16][16][16]` (`16 KiB`) =
//             `48 KiB <= 64 KiB` (apenas 2 `__syncthreads()` totais, 2 MFMAs/wave, redução em árvore determinística).
// @llmdoc Campanha 2 Onda 1 (Frente B) HC K1 `5<=L<=16`: promove `Block=256 (1 wave/SIMD)` para `Block=1024 (4 waves/SIMD)`,
//         1 token/wave sem laço, 1 `uint4` NT `w_down`/wave, 2 barreiras totais (`48 KiB` LDS), 0 `flat_*` e 0 spill.
__global__ __launch_bounds__(1024, 1) void kernel_q4_hc_norm_down_mfma_w16_l16_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    float* __restrict__ parcial_down,
    uint32_t L
) {
    if (blockIdx.x >= 16u || blockIdx.y >= 4u || blockIdx.z >= 4u) return;
    const uint32_t wg_lin = (blockIdx.z * 4u + blockIdx.y) * 16u + blockIdx.x;
    const uint32_t swz_lin = swizzle_xcd8_linear(wg_lin, 256u);
    const uint32_t n_blk = swz_lin & 15u;          // 0..15 -> 16 linhas de w_down [256, 8192]
    const uint32_t r     = (swz_lin >> 4) & 3u;    // 0..3  -> ramo HC
    const uint32_t sk    = swz_lin >> 6;           // 0..3  -> fatia K de 512 elementos

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;    // 0..63 -> 512 BF16 contíguos
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    __shared__ union {
        uint4 u4[16][64];
        uint64_t u64[16][128];
    } lds_norm;                              // 16.384 B (`ds_write_b128` XOR `lane ^ wave_s`, sem swap, 0 conflito 1-way!)
    __shared__ union {
        uint4 u4[16][64];
        uint64_t u64[16][128];
    } lds_w;                                 // 16.384 B (`ds_write_b128` XOR `lane ^ wave_s`, sem swap, 0 conflito 1-way!)
    __shared__ float lds_red[16][16][16];    // 16.384 B -> total 49.152 B (`48 KiB <= 64 KiB`, 2 barreiras!)

    const uint32_t k_sk_base = sk * 512u;
    const uint16_t* w_down_base = w_down + uint64_t(r) * 2048u + k_sk_base;
    const uint32_t w_row = n_blk * 16u + wave_s;

    // Todos os loads L2 (`w_norm` e `x` do único token `wave_s`) ANTES do load HBM3 NT `reg_w`.
    uint4 px[4];
    uint4 pw = make_uint4(0u, 0u, 0u, 0u);
    if (wave_s < L) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + (uint64_t(wave_s) * 4u + r) * 2048u);
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            px[it] = x_u4[it * 64u + lane];
        }
        pw = reinterpret_cast<const uint4*>(w_norm + uint64_t(r) * 2048u + k_sk_base)[lane];
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" ::: "memory");

    const uint4 reg_w = carregar_u4_nt(
        reinterpret_cast<const uint4*>(w_down_base + uint64_t(w_row) * 8192u) + lane
    );
    __builtin_amdgcn_sched_barrier(0);

    const uint32_t lane_sw = lane ^ wave_s;

    if (wave_s < L) {
        float sq0 = 0.0f;
        float sq1 = 0.0f;
        uint4 px_sk = px[0];
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            if (it == sk) px_sk = px[it];
            const uint32_t ax[4] = {px[it].x, px[it].y, px[it].z, px[it].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq0 = fmaf(v0, v0, sq0);
                sq1 = fmaf(v1, v1, sq1);
            }
        }
        const float sq = reduzir_soma_wave64(sq0 + sq1);
        const float ir = rsqrtf(sq * (1.0f / 2048.0f) + 1e-6f);

        const uint32_t ax[4] = {px_sk.x, px_sk.y, px_sk.z, px_sk.w};
        const uint32_t aw[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_para_f32(uint16_t(ax[j]));
            const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            const float w0 = 1.0f + bf16_para_f32(uint16_t(aw[j]));
            const float w1 = 1.0f + bf16_para_f32(uint16_t(aw[j] >> 16));
            ao[j] = uint32_t(f32_para_bf16_rne(x0 * ir * w0)) |
                    (uint32_t(f32_para_bf16_rne(x1 * ir * w1)) << 16);
        }
        const uint4 out_u4 = make_uint4(ao[0], ao[1], ao[2], ao[3]);
        if (n_blk == 0u) {
            const uint64_t off_xl = (uint64_t(wave_s) * 4u + r) * 2048u + k_sk_base;
            reinterpret_cast<uint4*>(normed_out + off_xl)[lane] = out_u4;
        }
        lds_norm.u4[wave_s][lane_sw] = out_u4;
    } else {
        lds_norm.u4[wave_s][lane_sw] = make_uint4(0u, 0u, 0u, 0u);
    }

    lds_w.u4[wave_s][lane_sw] = reg_w;
    __syncthreads();  // Barreira #1: `lds_norm` e `lds_w` prontos!

    // CDNA4 `16x16x32_bf16`: 1 única MFMA por wave (512 BF16 / 16 waves = 32 BF16/wave)!
    const uint32_t col_u4 = wave_s * 4u + grupo;
    const uint32_t col_u4_sw = col_u4 ^ off16;
    const uint4 bw = lds_w.u4[off16][col_u4_sw];
    const uint4 ax = lds_norm.u4[off16][col_u4_sw];
    const F32x4 acc = mfma_f32_16x16x32_bf16_cdna4(ax, bw, F32x4{0.0f, 0.0f, 0.0f, 0.0f});

    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l = (grupo << 2) + reg;
        lds_red[wave_s][l][off16] = acc[reg];
    }
    __syncthreads();  // Barreira #2 (última!): redução determinística em árvore das 16 waves.

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            tot += (lds_red[w + 0u][l][n_loc] + lds_red[w + 1u][l][n_loc]) +
                   (lds_red[w + 2u][l][n_loc] + lds_red[w + 3u][l][n_loc]);
        }
        const uint32_t slice_idx = r * 4u + sk;
        parcial_down[(uint64_t(slice_idx) * L + l) * 256u + (n_blk * 16u + n_loc)] = tot;
    }
}

// 1.0c-n32. Macro-Kernel 1 HC FUSED CDNA4 (`N_BLK = 16`, `Grid = (16, 4, 4) = 256 CTAs` = `100%` das 256 CUs da MI350X,
//           `Block = 1024` = 16 waves/CTA = 4 waves/SIMD) para `17 <= L <= 32` (`B = 8`!):
//           - Colocaliza os 16 `n_blk = 0..15` de cada `(r, sk)` no MESMO XCD via `swizzle_xcd8_linear(wg_lin, 256u)`
//             (`x` por ramo = `128 KiB` 100% residente na L2 local de `4 MiB/XCD`) e ativa `100%` das 256 CUs em 1 onda;
//           - `16 waves/CTA (4 waves/SIMD, 2 tokens desenrolados/wave, ZERO loop)` e apenas `1` load HBM3 NT `reg_w`
//             por thread emitido APÓS todos os loads L2 (`w_norm` + `px0[0..3]` + `px1[0..3]`, `asm memory`);
//           - CDNA4 (`160 KiB` LDS): `lds_norm[32][64]` (`32 KiB`) + `lds_w[16][64]` (`16 KiB`) + `lds_red[8][32][16]`
//             (`16 KiB` FORA da union) = `64 KiB <= 160 KiB` (apenas 2 `__syncthreads()` totais, `0-ULP` bit-exato!);
//             MFMA CDNA4 `16x16x32_bf16` (`Split-M=2 × Split-K=8`, apenas 2 MFMAs/wave, mesma árvore de soma `0..7`).
// @llmdoc CDNA4 (`gfx950`) HC K1 `17<=L<=32` (`B=8`): `N_BLK=16`, `Grid=(16,4,4)=256` CTAs (`100%` das 256 CUs),
//         `Block=1024` (4 waves/SIMD), `lds_red` separado da union (`64 KiB <= 160 KiB` LDS, 2 barreiras totais,
//         `0-ULP` bit-exato), `carregar_u4_nt` preservado, `<= 128` VGPRs, `0` AGPR e `0` spill.
__global__ __launch_bounds__(1024, 1) void kernel_q4_hc_norm_down_mfma_w16_n32_l32_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    float* __restrict__ parcial_down,
    uint32_t L
) {
    if (blockIdx.x >= 16u || blockIdx.y >= 4u || blockIdx.z >= 4u) return;
    const uint32_t wg_lin = (blockIdx.z * 4u + blockIdx.y) * 16u + blockIdx.x;
    const uint32_t swz_lin = swizzle_xcd8_linear(wg_lin, 256u);
    const uint32_t n_blk = swz_lin & 15u;          // 0..15 -> 16 linhas de w_down [256, 8192]
    const uint32_t r     = (swz_lin >> 4) & 3u;    // 0..3  -> ramo HC
    const uint32_t sk    = swz_lin >> 6;           // 0..3  -> fatia K de 512 elementos

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;    // 0..63 -> 512 BF16 contíguos
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    alignas(16) __shared__ uint4 lds_norm[32][64];  // 32.768 B (`ds_write_b128` XOR `lane ^ wave_s`, 0 conflito 1-way!)
    alignas(16) __shared__ uint4 lds_w[16][64];     // 16.384 B (`ds_write_b128` XOR `lane ^ wave_s`, 0 conflito 1-way!)
    __shared__ float lds_red[8][32][16];            // 16.384 B (FORA da union -> 64 KiB <= 160 KiB, 2 barreiras!)

    const uint32_t k_sk_base = sk * 512u;
    const uint16_t* w_down_base = w_down + uint64_t(r) * 2048u + k_sk_base;
    const uint32_t w_row = n_blk * 16u + wave_s;
    const uint32_t l0 = wave_s;
    const uint32_t l1 = wave_s + 16u;

    // Emite TODOS os loads L2 (`w_norm`, `x(l0)` e `x(l1)`) ANTES do load HBM3 NT `reg_w`!
    const uint4 pw = reinterpret_cast<const uint4*>(w_norm + uint64_t(r) * 2048u + k_sk_base)[lane];
    uint4 px0[4];
    uint4 px1[4];
    if (l0 < L) {
        const uint4* x_u4_0 = reinterpret_cast<const uint4*>(x + (uint64_t(l0) * 4u + r) * 2048u);
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            px0[it] = x_u4_0[it * 64u + lane];
        }
    }
    if (l1 < L) {
        const uint4* x_u4_1 = reinterpret_cast<const uint4*>(x + (uint64_t(l1) * 4u + r) * 2048u);
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            px1[it] = x_u4_1[it * 64u + lane];
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" ::: "memory");

    const uint4 reg_w = carregar_u4_nt(
        reinterpret_cast<const uint4*>(w_down_base + uint64_t(w_row) * 8192u) + lane
    );
    __builtin_amdgcn_sched_barrier(0);

    const uint32_t aw[4] = {pw.x, pw.y, pw.z, pw.w};
    float wn[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wn[2 * j + 0] = 1.0f + bf16_para_f32(uint16_t(aw[j]));
        wn[2 * j + 1] = 1.0f + bf16_para_f32(uint16_t(aw[j] >> 16));
    }

    const uint32_t lane_sw = lane ^ wave_s;

    auto normalizar_px = [&](uint32_t l, uint64_t row_base, const uint4 (&px)[4]) {
        float sq0 = 0.0f;
        float sq1 = 0.0f;
        uint4 px_sk = px[0];
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            if (it == sk) px_sk = px[it];
            const uint32_t ax[4] = {px[it].x, px[it].y, px[it].z, px[it].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq0 = fmaf(v0, v0, sq0);
                sq1 = fmaf(v1, v1, sq1);
            }
        }
        const float sq = reduzir_soma_wave64(sq0 + sq1);
        const float ir = rsqrtf(sq * (1.0f / 2048.0f) + 1e-6f);

        const uint32_t ax[4] = {px_sk.x, px_sk.y, px_sk.z, px_sk.w};
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_para_f32(uint16_t(ax[j]));
            const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            ao[j] = uint32_t(f32_para_bf16_rne(x0 * ir * wn[2 * j + 0])) |
                    (uint32_t(f32_para_bf16_rne(x1 * ir * wn[2 * j + 1])) << 16);
        }
        const uint4 out_u4 = make_uint4(ao[0], ao[1], ao[2], ao[3]);
        if (n_blk == 0u) {
            reinterpret_cast<uint4*>(normed_out + row_base + k_sk_base)[lane] = out_u4;
        }
        lds_norm[l][lane_sw] = out_u4;
    };

    if (l0 < L) {
        normalizar_px(l0, (uint64_t(l0) * 4u + r) * 2048u, px0);
    } else {
        lds_norm[l0][lane_sw] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (l1 < L) {
        normalizar_px(l1, (uint64_t(l1) * 4u + r) * 2048u, px1);
    } else {
        lds_norm[l1][lane_sw] = make_uint4(0u, 0u, 0u, 0u);
    }

    lds_w[wave_s][lane_sw] = reg_w;
    __syncthreads();  // Barreira #1: `lds_norm` e `lds_w` prontos!

    const uint32_t w_m = wave_s >> 3;        // 0..1 -> 2 tiles M de 16 tokens (32 tokens/CTA)
    const uint32_t w_k = wave_s & 7u;        // 0..7 -> Split-K=8 (64 BF16 = 2 MFMAs k32/wave, 0-ULP!)
    const uint32_t wk_u4_base = w_k * 8u;
    const uint32_t linha_m_base = w_m * 16u;

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t mk = 0u; mk < 2u; ++mk) {
        const uint32_t col_u4 = (wk_u4_base + (mk << 2) + grupo) ^ off16;
        const uint4 b_w = lds_w[off16][col_u4];
        const uint4 a_x = lds_norm[linha_m_base + off16][col_u4];
        acc = mfma_f32_16x16x32_bf16_cdna4(a_x, b_w, acc);
    }

    // `lds_red` está FORA da union com `lds_norm`/`lds_w`: ZERO barreira intermediária!
    const uint32_t l_base = linha_m_base + (grupo << 2);
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        lds_red[w_k][l_base + reg][off16] = acc[reg];
    }
    __syncthreads();  // Barreira #2 (última!): árvore de redução idêntica das 8 fatias K (`0-ULP`)!

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        const float s0 = (lds_red[0][l][n_loc] + lds_red[1][l][n_loc]) +
                         (lds_red[2][l][n_loc] + lds_red[3][l][n_loc]);
        const float s1 = (lds_red[4][l][n_loc] + lds_red[5][l][n_loc]) +
                         (lds_red[6][l][n_loc] + lds_red[7][l][n_loc]);
        const uint32_t slice_idx = r * 4u + sk;
        parcial_down[(uint64_t(slice_idx) * L + l) * 256u + (n_blk * 16u + n_loc)] = s0 + s1;
    }
}

// 1.0c-l4. Macro-Kernel 1 HC FUSED Onda 3 (`Block = 1024`, 16 waves/CTA = 4 waves/SIMD, `ds_write_b128` XOR!)
//          para `2 <= L <= 4` (`B = 1` prosa real `T=4`, substituindo `splitk4_l4` `Block=256` 1 wave/SIMD!):
//          Grid = (16, 4, 4) = 256 CTAs (`100%` das 256 CUs da MI350X em 1 onda) com `swizzle_xcd8_linear(wg_lin, 256u)`.
//          - Apenas `waves 0..L-1` (exatamente 1 wave/SIMD em `L=4`!) normalizam 1 token cada (ZERO loop!) emitindo
//            todos os loads L2 (`x[0..3]` + `w_norm`) ANTES do único `uint4` HBM3 NT `reg_w` (`asm memory`), enquanto
//            `waves L..15` (`75%` das waves!) disparam `reg_w` NT no ciclo 0;
//          - Escrita LDS 100% `ds_write_b128` XOR (`lds_norm.u4` 4 KiB + `lds_w.u4` 16 KiB, CDNA4 `16x16x32_bf16` sem swap `>=8`)
//            + `lds_red[16][4][16]` (4 KiB FORA da union) = `24 KiB` totais, apenas 2 `__syncthreads()` e 2 MFMAs/wave!
// @llmdoc Campanha 2 Onda 3 (Frente B) HC K1 `2<=L<=4` (`B=1` prosa): `Block=1024` (4 waves/SIMD), `ds_write_b128` XOR
//         em `lds_norm`/`lds_w`, `24 KiB` LDS, 2 barreiras totais, 2 MFMAs/wave, `<= 40` VGPRs, 0 `flat_*` e 0 spill.
__global__ __launch_bounds__(1024, 1) void kernel_q4_hc_norm_down_mfma_w16_l4_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_norm,
    const uint16_t* __restrict__ w_down,
    uint16_t* __restrict__ normed_out,
    float* __restrict__ parcial_down,
    uint32_t L
) {
    if (blockIdx.x >= 16u || blockIdx.y >= 4u || blockIdx.z >= 4u) return;
    const uint32_t wg_lin = (blockIdx.z * 4u + blockIdx.y) * 16u + blockIdx.x;
    const uint32_t swz_lin = swizzle_xcd8_linear(wg_lin, 256u);
    const uint32_t n_blk = swz_lin & 15u;          // 0..15 -> 16 linhas de w_down [256, 8192]
    const uint32_t r     = (swz_lin >> 4) & 3u;    // 0..3  -> ramo HC
    const uint32_t sk    = swz_lin >> 6;           // 0..3  -> fatia K de 512 elementos

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;    // 0..63 -> 512 BF16 contíguos
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    __shared__ union {
        uint4 u4[4][64];
        uint64_t u64[4][128];
    } lds_norm;                              //  4.096 B (`ds_write_b128` XOR, 0 conflito + broadcast)
    __shared__ union {
        uint4 u4[16][64];
        uint64_t u64[16][128];
    } lds_w;                                 // 16.384 B (`ds_write_b128` XOR sem swap `>=8`, 0 conflito 1-way!)
    __shared__ float lds_red[16][4][16];     //  4.096 B -> total 24.576 B (`24 KiB`, 2 barreiras!)

    const uint32_t k_sk_base = sk * 512u;
    const uint16_t* w_down_base = w_down + uint64_t(r) * 2048u + k_sk_base;
    const uint32_t w_row = n_blk * 16u + wave_s;

    // Waves `0..L-1` (1 wave/SIMD em `L=4`) emitem loads L2 (`x`, `w_norm`) ANTES de `reg_w` NT;
    // waves `L..15` (`75%` do CTA) emitem `reg_w` NT imediatamente no ciclo 0!
    uint4 px[4];
    uint4 pw = make_uint4(0u, 0u, 0u, 0u);
    if (wave_s < L) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + (uint64_t(wave_s) * 4u + r) * 2048u);
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            px[it] = x_u4[it * 64u + lane];
        }
        pw = reinterpret_cast<const uint4*>(w_norm + uint64_t(r) * 2048u + k_sk_base)[lane];
    }
    asm volatile("" ::: "memory");

    const uint4 reg_w = carregar_u4_nt(
        reinterpret_cast<const uint4*>(w_down_base + uint64_t(w_row) * 8192u) + lane
    );

    if (wave_s < L) {
        float sq0 = 0.0f;
        float sq1 = 0.0f;
        uint4 px_sk = px[0];
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            if (it == sk) px_sk = px[it];
            const uint32_t ax[4] = {px[it].x, px[it].y, px[it].z, px[it].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq0 = fmaf(v0, v0, sq0);
                sq1 = fmaf(v1, v1, sq1);
            }
        }
        const float sq = reduzir_soma_wave64(sq0 + sq1);
        const float ir = rsqrtf(sq * (1.0f / 2048.0f) + 1e-6f);

        const uint32_t ax[4] = {px_sk.x, px_sk.y, px_sk.z, px_sk.w};
        const uint32_t aw[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_para_f32(uint16_t(ax[j]));
            const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            const float w0 = 1.0f + bf16_para_f32(uint16_t(aw[j]));
            const float w1 = 1.0f + bf16_para_f32(uint16_t(aw[j] >> 16));
            ao[j] = uint32_t(f32_para_bf16_rne(x0 * ir * w0)) |
                    (uint32_t(f32_para_bf16_rne(x1 * ir * w1)) << 16);
        }
        const uint4 out_u4 = make_uint4(ao[0], ao[1], ao[2], ao[3]);
        if (n_blk == 0u) {
            const uint64_t off_xl = (uint64_t(wave_s) * 4u + r) * 2048u + k_sk_base;
            reinterpret_cast<uint4*>(normed_out + off_xl)[lane] = out_u4;
        }
        lds_norm.u4[wave_s][lane ^ wave_s] = out_u4;
    } else if (wave_s < 4u) {
        lds_norm.u4[wave_s][lane ^ wave_s] = make_uint4(0u, 0u, 0u, 0u);
    }

    const uint4 rw_lds = (wave_s >= 8u) ? make_uint4(reg_w.z, reg_w.w, reg_w.x, reg_w.y) : reg_w;
    lds_w.u4[wave_s][lane ^ wave_s] = rw_lds;
    __syncthreads();  // Barreira #1: `lds_norm` e `lds_w` prontos!

    const uint32_t wave_u64_base = wave_s * 8u;  // 16 waves × 8 u64 = 128 u64 (512 BF16 = 1 MFMA 16x16x32/wave!)
    const uint32_t a_row = off16 & 3u;
    const uint32_t off16_hi = off16 >> 3;
    BF16x4 a_x[2];
    BF16x4 b_w[2];
    #pragma unroll
    for (uint32_t mk = 0u; mk < 2u; ++mk) {
        const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
        const uint32_t col_u4 = col_u64 >> 1;
        const uint32_t col_b0 = col_u64 & 1u;
        const uint32_t sw_w = ((col_u4 ^ off16) << 1) | (col_b0 ^ off16_hi);
        const uint32_t sw_n = ((col_u4 ^ a_row) << 1) | col_b0;
        b_w[mk] = __builtin_bit_cast(BF16x4, lds_w.u64[off16][sw_w]);
        a_x[mk] = __builtin_bit_cast(BF16x4, lds_norm.u64[a_row][sw_n]);
    }
    const F32x4 acc = mfma_par_bf16x4_16x16x32_cdna4(
        a_x[0], a_x[1], b_w[0], b_w[1], F32x4{0.0f, 0.0f, 0.0f, 0.0f}
    );

    if (grupo == 0u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            lds_red[wave_s][reg][off16] = acc[reg];
        }
    }
    __syncthreads();  // Barreira #2 (última!): redução determinística em árvore das 16 waves.

    if (tid < L * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            tot += (lds_red[w + 0u][l][n_loc] + lds_red[w + 1u][l][n_loc]) +
                   (lds_red[w + 2u][l][n_loc] + lds_red[w + 3u][l][n_loc]);
        }
        const uint32_t slice_idx = r * 4u + sk;
        parcial_down[(uint64_t(slice_idx) * L + l) * 256u + (n_blk * 16u + n_loc)] = tot;
    }
}

// 1.0c-red. Redutor L2-tiny ULTRA-VETORIZADO Onda 3: `parcial_down [16, L, 256]` FP32 -> `down_out [L, 256]` BF16
//           (`silu(bf16(bf16(soma) * 0.25))`) para `17 <= L <= 32` (`B = 8`), pareado com `w16_n32_l32` (`6,9 us`):
//           - `Grid = (L, 4)` (`128` CTAs em `L=32`, 16 CTAs/XCD), `Block = 64` (1 wave64 completa);
//           - Cada grupo de 16 threads (`r_p = tid >> 4`, `c4 = tid & 15u`) carrega 4× `float4` (`uint4`, 128-bit)
//             dos 4 `sk = 0..3` EM PARALELO (`4 × global_load_dwordx4` coalescidos = `256 B` = 2 cachelines/fatia,
//             1 único `vmcnt(0)` -> substitui os `16 × global_load_dword` escalares da Onda 1!);
//           - Transpõe os 4 ramos em `lds` (`1 KiB`, `ds_write_b128` + `lgkmcnt(0)` + `wave_barrier`, ZERO `s_barrier`!),
//             todas as 64 threads somam na ordem bit-exata `((r0+r1)+r2)+r3`, executam apenas 1 `expf` cada e gravam
//             1 cacheline cheia de `128 B` em `down_out`.
// @llmdoc Campanha 2 Onda 3 (Frente B) redutor `parcial_down_silu`: `Grid=(L,4)`, `Block=64`, `4 × float4` em voo
//         paralelo (`1 vmcnt(0)`), `ds_write_b128` em `1 KiB` LDS (`0 s_barrier`), 1 `expf`/thread, 128 B coalescidos.
__global__ __launch_bounds__(64, 8) void kernel_q4_hc_parcial_down_silu_bf16(
    const float* __restrict__ parcial_down,
    uint16_t* __restrict__ down_out,
    uint32_t L
) {
    const uint32_t l = blockIdx.x;
    const uint32_t g = blockIdx.y;  // 0..3 -> 64 colunas (16 float4 = 256 B por fatia, 128 B de saída)
    if (l >= L || g >= 4u) return;

    const uint32_t tid = threadIdx.x;  // 0..63 (1 wave64 completa)
    const uint32_t r_p = tid >> 4;     // 0..3  -> ramo HC
    const uint32_t c4 = tid & 15u;     // 0..15 -> 16 float4 contíguos (2 cachelines de 128 B!)

    __shared__ union {
        float4 f4[4][16];              // 1.024 B (`ds_write_b128`)
        float f[4][64];                // 1.024 B (`ds_read_b32`, 0 conflito 1-way!)
    } lds;

    const float4* pf = reinterpret_cast<const float4*>(parcial_down);
    const uint64_t base_r = uint64_t(r_p * 4u) * L + l;
    const uint32_t off_f4 = g * 16u + c4;
    const float4 p0 = pf[(base_r + uint64_t(0u) * L) * 64u + off_f4];
    const float4 p1 = pf[(base_r + uint64_t(1u) * L) * 64u + off_f4];
    const float4 p2 = pf[(base_r + uint64_t(2u) * L) * 64u + off_f4];
    const float4 p3 = pf[(base_r + uint64_t(3u) * L) * 64u + off_f4];

    lds.f4[r_p][c4] = make_float4(
        ((p0.x + p1.x) + p2.x) + p3.x,
        ((p0.y + p1.y) + p2.y) + p3.y,
        ((p0.z + p1.z) + p2.z) + p3.z,
        ((p0.w + p1.w) + p2.w) + p3.w
    );
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    // Inicia acumulador em `+0.0f` para normalizar `-0.0f -> +0.0f` bit-exato com o redutor escalar.
    const float s = (((0.0f + lds.f[0][tid]) + lds.f[1][tid]) + lds.f[2][tid]) + lds.f[3][tid];
    const float v = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s)) * 0.25f));
    down_out[uint64_t(l) * 256u + g * 64u + tid] = f32_para_bf16_rne(v * (1.0f / (1.0f + expf(-v))));
}

// 1.0d-w16. Kernel 2 HC MFMA CDNA4 `16×16×32` BF16 (`Block = 512`, `__launch_bounds__(512, 2)`, Split-K=4, 0 K-loop,
//           0 `wave_barrier`, cachelines cheias de `128 B` em `w_up`, `ds_write_b128` XOR em `lds_w`, `swizzle_xcd8_linear`
//           e `raw_inject` em paralelo nos CTAs `256..256+L-1` na 2ª vaga `Occ=2` das CUs!) para `2 <= L <= 32` (`L_CAP = 4, 16, 32`):
//           - `Grid = 256 + L` (com `w_inject`, `<= 288 <= 512` vagas simultâneas `Occ=2` = 1 onda única!) ou `256` (mixer final).
//           - Cada CTA `bid < 256` processa `8` colunas `d` × `4` ramos HC agrupando `2` ramos por wave (`rp = wave_s >> 2`,
//             `r_a = 2*rp`, `r_b = 2*rp + 1`) nas 16 colunas da MFMA `16×16×32` (100% de utilização MFMA, metade dos bytes
//             de `w_up` por CTA = `16 KiB` LDS!) e mantendo a MESMA soma `Split-K=4` (`0-ULP` bit-a-bit idêntico!).
//           - Os CTAs `256 .. 256 + L - 1` (mutuamente exclusivos) usam `lds.inj[4][16]` em paralelo para calcular
//             `raw_inject_out[bid - 256, 0..3]` oculto sob o streaming NT de `w_up` (`0-ULP` bit-exato!).
// @llmdoc CDNA4 (`gfx950`) HC K2 `2<=L<=32`: `Block=512, Occ=2, Grid=256+L` ou `256` (cabe em 1 onda `Occ=2 <= 512` slots!),
//         Split-K=4, `128 B` coalescidos em `w_up` (`carregar_u4_nt`) + `ds_write_b128` XOR,
//         `swizzle_xcd8_linear(bid, 256u)`, `20/32/48 KiB` LDS, `0-ULP` bit-exato em `mixed_out` e
//         `raw_inject_out`, `<= 84` VGPRs, `0` AGPR, `0` spill.
template <uint32_t L_CAP, bool USA_PARCIAL>
__global__ __launch_bounds__(512, 2) void kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16(
    const uint16_t* __restrict__ normed,
    const uint16_t* __restrict__ down,
    const float* __restrict__ parcial_down,
    const uint16_t* __restrict__ w_up,
    const uint16_t* __restrict__ w_inject,
    uint16_t* __restrict__ mixed_out,
    uint16_t* __restrict__ raw_inject_out,
    uint32_t L
) {
    static_assert(L_CAP == 4u || L_CAP == 16u || L_CAP == 32u, "L_CAP must be 4, 16 or 32");
    constexpr uint32_t M_TILES = (L_CAP == 32u) ? 2u : 1u;

    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 (SGPR!)
    const uint32_t lane = tid & 63u;

    alignas(16) __shared__ union {
        struct {
            union {
                uint4 u4[L_CAP][32];
                uint64_t u64[L_CAP][64];
            } down;                       // L_CAP=4: 2 KiB; L_CAP=16: 8 KiB; L_CAP=32: 16 KiB (`ds_write_b128` XOR!)
            union {
                uint4 u4[8][16][8];       // 16 KiB (`ds_write_b128` XOR `w_c_u4 ^ (row & 7u)`, 2 ramos × 8 cols/wave)
                uint64_t u64[8][16][16];
            } w;
            float up[4][2][L_CAP][16];    // FORA da union: L=4: 2 KiB; L=16: 8 KiB; L=32: 16 KiB!
        } up_mix;                         // Total: L=4: 20 KiB; L=16: 32 KiB; L=32: 48 KiB (2×48=96 <= 160 KiB -> Occ=2!)
        float inj[4][16];                 // 256 B (CTAs `bid >= 256` mutuamente exclusivos)
    } lds;

    if (bid < 256u) {
        const uint32_t d_base = swizzle_xcd8_linear(bid, 256u) * 8u;
        const uint32_t rp = wave_s >> 2;     // 0..1 -> par de ramos HC (`0`={0,1}, `1`={2,3})
        const uint32_t sk = wave_s & 3u;     // 0..3 -> Split-K=4 (`K_SLICE = 64` BF16 = `128 B`!)
        const uint32_t r_a = rp * 2u;        // ramo par (colunas MFMA `0..7`)
        const uint32_t r_b = r_a + 1u;       // ramo ímpar (colunas MFMA `8..15`)
        const uint32_t w_r_sub = lane >> 3;  // 0..7 -> 8 colunas `d` em paralelo
        const uint32_t w_c_u4 = lane & 7u;   // 0..7 -> 8 uint4 = 128 B contíguos (1 cacheline cheia!)
        const uint32_t r0 = w_r_sub;
        const uint32_t r1 = w_r_sub + 8u;
        const uint16_t* wu_base0 =
            w_up + uint64_t(r_a * 2048u + d_base + w_r_sub) * 256u + uint64_t(sk) * 64u;
        const uint16_t* wu_base1 =
            w_up + uint64_t(r_b * 2048u + d_base + w_r_sub) * 256u + uint64_t(sk) * 64u;

        uint4 rw0;
        uint4 rw1;

        if constexpr (!USA_PARCIAL) {
            (void)parcial_down;
            // Caminho rápido (`down` BF16 `[L, 256]` <= `16 KiB` L2): até 2 `uint4`/thread (512 threads -> 32 linhas) + L2-before-NT!
            const uint32_t dl0 = tid >> 5;       // 0..15
            const uint32_t dl1 = dl0 + 16u;      // 16..31
            const uint32_t dc_u4 = tid & 31u;    // 0..31 -> 256 BF16 contíguos
            const uint32_t dl0_safe = (dl0 < L) ? dl0 : 0u;
            const uint4 rd0_raw = reinterpret_cast<const uint4*>(down + uint64_t(dl0_safe) * 256u)[dc_u4];
            uint4 rd1_raw = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (L_CAP == 32u) {
                const uint32_t dl1_safe = (dl1 < L) ? dl1 : 0u;
                rd1_raw = reinterpret_cast<const uint4*>(down + uint64_t(dl1_safe) * 256u)[dc_u4];
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("" ::: "memory");
            rw0 = carregar_u4_nt(reinterpret_cast<const uint4*>(wu_base0) + w_c_u4);
            rw1 = carregar_u4_nt(reinterpret_cast<const uint4*>(wu_base1) + w_c_u4);
            __builtin_amdgcn_sched_barrier(0);
            if (dl0 < L_CAP) {
                const uint4 rd0 = (dl0 < L) ? rd0_raw : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t dl0_swz = (L_CAP == 4u) ? (dl0 & 3u) : (dl0 & 15u);
                lds.up_mix.down.u4[dl0][dc_u4 ^ dl0_swz] = rd0;
            }
            if constexpr (L_CAP == 32u) {
                const uint4 rd1 = (dl1 < L) ? rd1_raw : make_uint4(0u, 0u, 0u, 0u);
                lds.up_mix.down.u4[dl1][dc_u4 ^ (dl1 & 15u)] = rd1;
            }
        } else {
            (void)down;
            const float4* pf_base = reinterpret_cast<const float4*>(parcial_down);
            const uint32_t stride_l_f4 = L * 64u;
            auto finalizar_silu_down = [&](uint32_t l_dst, float s0, float s1, float s2, float s3) {
                const float v0 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s0)) * 0.25f));
                const float v1 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s1)) * 0.25f));
                const float v2 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s2)) * 0.25f));
                const float v3 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(s3)) * 0.25f));
                const uint16_t b0 = f32_para_bf16_rne(v0 * (1.0f / (1.0f + expf(-v0))));
                const uint16_t b1 = f32_para_bf16_rne(v1 * (1.0f / (1.0f + expf(-v1))));
                const uint16_t b2 = f32_para_bf16_rne(v2 * (1.0f / (1.0f + expf(-v2))));
                const uint16_t b3 = f32_para_bf16_rne(v3 * (1.0f / (1.0f + expf(-v3))));
                const uint32_t swz_l = (L_CAP == 4u) ? (l_dst & 3u) : (l_dst & 15u);
                const uint32_t col_sw = (((lane >> 1) ^ swz_l) << 1) | (lane & 1u);
                lds.up_mix.down.u64[l_dst][col_sw] =
                    uint64_t(b0) | (uint64_t(b1) << 16) | (uint64_t(b2) << 32) | (uint64_t(b3) << 48);
            };
            auto reduzir_parcial_tok = [&](uint32_t l_tok) {
                if (l_tok < L) {
                    const float4* pf = pf_base + l_tok * 64u + lane;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (uint32_t r_p = 0u; r_p < 4u; ++r_p) {
                        const float4 p0 = pf[0];
                        const float4 p1 = pf[stride_l_f4];
                        const float4 p2 = pf[2u * stride_l_f4];
                        const float4 p3 = pf[3u * stride_l_f4];
                        pf += 4u * stride_l_f4;
                        s0 += ((p0.x + p1.x) + p2.x) + p3.x;
                        s1 += ((p0.y + p1.y) + p2.y) + p3.y;
                        s2 += ((p0.z + p1.z) + p2.z) + p3.z;
                        s3 += ((p0.w + p1.w) + p2.w) + p3.w;
                    }
                    finalizar_silu_down(l_tok, s0, s1, s2, s3);
                } else if (l_tok < L_CAP) {
                    const uint32_t swz_w = (L_CAP == 4u) ? (l_tok & 3u) : (l_tok & 15u);
                    const uint32_t col_sw = (((lane >> 1) ^ swz_w) << 1) | (lane & 1u);
                    lds.up_mix.down.u64[l_tok][col_sw] = 0ULL;
                }
            };
            if (wave_s < L) {
                const float4* pf = pf_base + wave_s * 64u + lane;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                #pragma unroll
                for (uint32_t r_p = 0u; r_p < 4u; ++r_p) {
                    const float4 p0 = pf[0];
                    const float4 p1 = pf[stride_l_f4];
                    const float4 p2 = pf[2u * stride_l_f4];
                    const float4 p3 = pf[3u * stride_l_f4];
                    pf += 4u * stride_l_f4;
                    s0 += ((p0.x + p1.x) + p2.x) + p3.x;
                    s1 += ((p0.y + p1.y) + p2.y) + p3.y;
                    s2 += ((p0.z + p1.z) + p2.z) + p3.z;
                    s3 += ((p0.w + p1.w) + p2.w) + p3.w;
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("" ::: "memory");
                rw0 = carregar_u4_nt(reinterpret_cast<const uint4*>(wu_base0) + w_c_u4);
                rw1 = carregar_u4_nt(reinterpret_cast<const uint4*>(wu_base1) + w_c_u4);
                __builtin_amdgcn_sched_barrier(0);
                finalizar_silu_down(wave_s, s0, s1, s2, s3);
            } else {
                rw0 = carregar_u4_nt(reinterpret_cast<const uint4*>(wu_base0) + w_c_u4);
                rw1 = carregar_u4_nt(reinterpret_cast<const uint4*>(wu_base1) + w_c_u4);
                if (wave_s < L_CAP) {
                    const uint32_t swz_w = (L_CAP == 4u) ? (wave_s & 3u) : (wave_s & 15u);
                    const uint32_t col_sw = (((lane >> 1) ^ swz_w) << 1) | (lane & 1u);
                    lds.up_mix.down.u64[wave_s][col_sw] = 0ULL;
                }
            }
            if constexpr (L_CAP >= 16u) {
                reduzir_parcial_tok(wave_s + 8u);
            }
            if constexpr (L_CAP == 32u) {
                reduzir_parcial_tok(wave_s + 16u);
                reduzir_parcial_tok(wave_s + 24u);
            }
        }

        // Grava todo `K = 64` da wave via `2 × ds_write_b128` XOR (CDNA4 `16x16x32_bf16`, `r0`=`r_a`, `r1`=`r_b`).
        lds.up_mix.w.u4[wave_s][r0][w_c_u4 ^ w_r_sub] = rw0;
        lds.up_mix.w.u4[wave_s][r1][w_c_u4 ^ w_r_sub] = rw1;
        __syncthreads();  // Barreira #1: `down` e `w` prontos!

        const uint32_t grupo = lane >> 4;
        const uint32_t off16 = lane & 15u;
        const uint32_t off16_lo = off16 & 7u;
        const uint32_t a_row_base = (L_CAP == 4u) ? (off16 & 3u) : off16;
        const uint32_t sk_u4_base = sk * 8u;

        F32x4 acc[M_TILES];
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }

        // 2 MFMAs CDNA4 `16x16x32_bf16` × `M_TILES` back-to-back (`off16=0..7` -> ramo `r_a`, `off16=8..15` -> ramo `r_b`).
        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u4 = (mk << 2) + grupo;
            const uint32_t d_col_u4 = sk_u4_base + col_u4;
            const uint4 b_w = lds.up_mix.w.u4[wave_s][off16][col_u4 ^ off16_lo];
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                const uint32_t a_row = (L_CAP == 4u) ? a_row_base : ((mt << 4) + off16);
                const uint4 a_d = lds.up_mix.down.u4[a_row][d_col_u4 ^ a_row_base];
                acc[mt] = mfma_f32_16x16x32_bf16_cdna4(a_d, b_w, acc[mt]);
            }
        }

        // `lds.up_mix.up` está FORA da union com `down`/`w` em todos os `L_CAP`: ZERO barreira intermediária!
        if constexpr (L_CAP == 4u) {
            if (grupo == 0u) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds.up_mix.up[sk][rp][reg][off16] = acc[0][reg];
                }
            }
        } else {
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                    lds.up_mix.up[sk][rp][l][off16] = acc[mt][reg];
                }
            }
        }
        __syncthreads();  // Barreira #2 (última!): redução Split-K=4 + `sigmoid(bf16(up)) * normed`.

        if (tid < L * 8u) {
            const uint32_t l = tid >> 3;
            const uint32_t d_loc = tid & 7u;
            const uint32_t d_glob = d_base + d_loc;
            const PtrGlobalConst<uint8_t> norm_s = ptr_para_sgpr_u8(reinterpret_cast<const uint8_t*>(normed));
            const uint32_t off_n_bytes = (l * 8192u + d_glob) * 2u;
            uint16_t n_bf[4];
            n_bf[0] = *reinterpret_cast<PtrGlobalConst<uint16_t>>(norm_s + off_n_bytes + 0u);
            n_bf[1] = *reinterpret_cast<PtrGlobalConst<uint16_t>>(norm_s + off_n_bytes + 4096u);
            n_bf[2] = *reinterpret_cast<PtrGlobalConst<uint16_t>>(norm_s + off_n_bytes + 8192u);
            n_bf[3] = *reinterpret_cast<PtrGlobalConst<uint16_t>>(norm_s + off_n_bytes + 12288u);
            __builtin_amdgcn_sched_barrier(0);
            float soma = 0.0f;
            #pragma unroll
            for (uint32_t rb = 0u; rb < 4u; ++rb) {
                const uint32_t rp_rb = rb >> 1;
                const uint32_t col_rb = ((rb & 1u) << 3) + d_loc;
                const float up_f = (lds.up_mix.up[0][rp_rb][l][col_rb] + lds.up_mix.up[1][rp_rb][l][col_rb]) +
                                   (lds.up_mix.up[2][rp_rb][l][col_rb] + lds.up_mix.up[3][rp_rb][l][col_rb]);
                const float up_v = bf16_para_f32(f32_para_bf16_rne(up_f));
                const float g = 1.0f / (1.0f + expf(-up_v));
                soma += bf16_para_f32(n_bf[rb]) * g;
            }
            mixed_out[uint64_t(l) * 2048u + d_glob] = f32_para_bf16_rne(soma * 0.25f);
        }
        return;
    }

    // CTAs `256 .. 256 + L - 1`: projeção `raw_inject_out[l, 0..3]` com `Block = 512` (8 waves processando os
    // pares `2*wave_s` e `2*wave_s + 1` na MESMA árvore de 16 parciais -> `0-ULP` bit-a-bit idêntico!).
    const uint32_t l = bid - 256u;
    if (l >= L || w_inject == nullptr || raw_inject_out == nullptr) return;

    const uint32_t w_orig0 = wave_s * 2u;
    const uint32_t w_orig1 = w_orig0 + 1u;
    const uint32_t off0_bytes = (w_orig0 * 64u + lane) * 16u;
    const uint32_t off1_bytes = off0_bytes + 1024u;
    const PtrGlobalConst<uint8_t> norm_l_s = ptr_para_sgpr_u8(reinterpret_cast<const uint8_t*>(normed + uint64_t(l) * 8192u));
    const PtrGlobalConst<uint8_t> winj_s = ptr_para_sgpr_u8(reinterpret_cast<const uint8_t*>(w_inject));

    const uint4 nv_e = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(norm_l_s + off0_bytes));
    const uint4 nv_o = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(norm_l_s + off1_bytes));
    const uint4 w0_e = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(winj_s + off0_bytes + 0u));
    const uint4 w0_o = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(winj_s + off1_bytes + 0u));
    const uint4 w1_e = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(winj_s + off0_bytes + 16384u));
    const uint4 w1_o = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(winj_s + off1_bytes + 16384u));
    const uint4 w2_e = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(winj_s + off0_bytes + 32768u));
    const uint4 w2_o = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(winj_s + off1_bytes + 32768u));
    const uint4 w3_e = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(winj_s + off0_bytes + 49152u));
    const uint4 w3_o = carregar_u4_global(reinterpret_cast<PtrGlobalConst<U32x4>>(winj_s + off1_bytes + 49152u));

    const float a0_e = reduzir_soma_wave64(dot_u4_bf16_acc(nv_e, w0_e, 0.0f));
    const float a0_o = reduzir_soma_wave64(dot_u4_bf16_acc(nv_o, w0_o, 0.0f));
    const float a1_e = reduzir_soma_wave64(dot_u4_bf16_acc(nv_e, w1_e, 0.0f));
    const float a1_o = reduzir_soma_wave64(dot_u4_bf16_acc(nv_o, w1_o, 0.0f));
    const float a2_e = reduzir_soma_wave64(dot_u4_bf16_acc(nv_e, w2_e, 0.0f));
    const float a2_o = reduzir_soma_wave64(dot_u4_bf16_acc(nv_o, w2_o, 0.0f));
    const float a3_e = reduzir_soma_wave64(dot_u4_bf16_acc(nv_e, w3_e, 0.0f));
    const float a3_o = reduzir_soma_wave64(dot_u4_bf16_acc(nv_o, w3_o, 0.0f));
    if (lane == 0u) {
        lds.inj[0][w_orig0] = a0_e; lds.inj[0][w_orig1] = a0_o;
        lds.inj[1][w_orig0] = a1_e; lds.inj[1][w_orig1] = a1_o;
        lds.inj[2][w_orig0] = a2_e; lds.inj[2][w_orig1] = a2_o;
        lds.inj[3][w_orig0] = a3_e; lds.inj[3][w_orig1] = a3_o;
    }
    __syncthreads();

    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            tot += (lds.inj[tid][w + 0u] + lds.inj[tid][w + 1u]) +
                   (lds.inj[tid][w + 2u] + lds.inj[tid][w + 3u]);
        }
        raw_inject_out[uint64_t(l) * 4u + tid] = f32_para_bf16_rne(tot);
    }
}

// 1d. Soma broadcast do prólogo draft MTP: `x_d[t, r, d] = bf16(h_fc[t, r, d] + e_fc[t, d])`.
__global__ __launch_bounds__(256, 4) void kernel_q4_draft_somar_h_e_bf16(
    const uint16_t* __restrict__ h_fc,
    const uint16_t* __restrict__ e_fc,
    uint16_t* __restrict__ x_d_out,
    uint32_t L
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t PARES = 1024u;
    constexpr uint32_t HC_LARG = 8192u;

    const uint32_t* h_u32 = reinterpret_cast<const uint32_t*>(h_fc + uint64_t(tok) * HC_LARG);
    const uint32_t* e_u32 = reinterpret_cast<const uint32_t*>(e_fc + uint64_t(tok) * 2048u);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(x_d_out + uint64_t(tok) * HC_LARG);

    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t c = tid + i * 256u;
        const uint32_t pe = e_u32[c];
        const float e0 = bf16_para_f32(uint16_t(pe));
        const float e1 = bf16_para_f32(uint16_t(pe >> 16));
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            const uint32_t off = r * PARES + c;
            const uint32_t ph = h_u32[off];
            const float v0 = bf16_para_f32(uint16_t(ph)) + e0;
            const float v1 = bf16_para_f32(uint16_t(ph >> 16)) + e1;
            o_u32[off] = uint32_t(f32_para_bf16_rne(v0)) | (uint32_t(f32_para_bf16_rne(v1)) << 16);
        }
    }
}

// =================================================================================================
// 2. CAMADA 1 PLE ENGRAM FUNDIDA PARA DECODE (`H=2048, HC=8192`)
// =================================================================================================

// =================================================================================================
// 3. QSA PRÉ-ATENÇÃO + POOLING + INDEXER + ATENÇÃO SPLIT-KV INVARIANTES A `pos_ptr` (CUDAGRAPH-SAFE!)
// =================================================================================================

// 3b-bis. Fusão `norm_rope_scatter + pool_comp` em 1 único lançamento (0 data race cross-CTA!).
//         Invariante de sincronização: para todo grupo `g` completado neste passo (`g_ini <= g < g_fim`),
//         cada posição `p_m = g*4 + m` (`m=0..3`) satisfaz `p_m < pos_ini + L`:
//         - se `p_m < pos_ini`: o token foi gravado em passo anterior (`pos_ini - 3 .. pos_ini - 1`) -> leitura
//           somente-leitura segura de `raw_key_cache` (no anel circular `kCapCaudaRaw = 64`, `L <= 60` garante
//           disjunção estrita `(pos_ini + t) & 63 != p_m & 63` para todo `t in [0, L)`);
//         - se `p_m >= pos_ini`: o token pertence a este passo (`t_m = p_m - pos_ini`) -> leitura direta do buffer
//           somente-leitura `idx_qk[t_m, 512..639]` sem depender de nenhum outro CTA ter gravado `raw_key_cache`!
//         Como `max_grps = (L + 3) / 4 <= L` para todo `L >= 1`, `Grid = (L, 23)`, `Block = 256` cobre 100% dos jobs.
__global__ __launch_bounds__(256, 4) void kernel_q4_qsa_norm_rope_scatter_pool_bf16(
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ idx_qk,
    const uint16_t* __restrict__ w_q_norm,
    const uint16_t* __restrict__ w_k_norm,
    const uint16_t* __restrict__ w_iq_norm,
    const uint16_t* __restrict__ w_k_ln,
    const uint16_t* __restrict__ cos_cache,
    const uint16_t* __restrict__ sin_cache,
    const int64_t* __restrict__ paginas_slot,
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ rope_delta_ptr,
    uint16_t* __restrict__ q_rope_out,
    uint16_t* __restrict__ iq_rope_out,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ raw_key_cache,
    uint16_t* __restrict__ comp_key_cache,
    int32_t rope_desl,
    uint32_t max_rope_pos,
    uint32_t L,
    const int32_t* __restrict__ slot_id_ptr = nullptr,
    uint32_t n_slots_fis = 0u
) {
    const uint32_t t = blockIdx.x;
    const uint32_t job = blockIdx.y;
    if (t >= L || job >= 23u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t pos_ini = uint32_t(*pos_ptr);
    const int32_t desl_efetivo = rope_desl + (rope_delta_ptr != nullptr ? *rope_delta_ptr : 0);
    int32_t s_id_cauda = 0;
    s_id_cauda = (slot_id_ptr != nullptr) ? (*slot_id_ptr) : -2;
    if (s_id_cauda < -1 || (s_id_cauda >= 0 && uint32_t(s_id_cauda) >= n_slots_fis)) {
        if (job < 16u) {
            q_rope_out[(uint64_t(t) * 16u + job) * 256u + tid] = 0x7fc0u;
        } else if (job >= 18u && job < 22u && tid < 128u) {
            iq_rope_out[(uint64_t(t) * 4u + (job - 18u)) * 128u + tid] = 0x7fc0u;
        }
        return;
    }

    __shared__ float lds_s[4];
    __shared__ float lds_n[256];

    if (job == 22u) {
        // Pooling de chaves comprimidas QSA para o grupo `g = (pos_ini >> 2) + t`.
        const uint32_t g_ini = pos_ini >> 2;
        const uint32_t g_fim = (pos_ini + L) >> 2;
        const uint32_t g = g_ini + t;
        if (g >= g_fim) return;

        const uint64_t p_fis = uint64_t(paginas_slot[g >> 2]);
        const uint32_t g_in_pag = g & 3u;

        float pooled = 0.0f;
        if (tid < 128u) {
            float soma = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t p_m = (g << 2) + m;
                uint16_t rk;
                if (p_m < pos_ini) {
                    rk = (s_id_cauda >= 0)
                        ? raw_key_cache[((uint64_t(uint32_t(s_id_cauda)) << 6) + (p_m & 63u)) * 128u + tid]
                        : 0u;
                } else {
                    const uint32_t t_m = p_m - pos_ini;
                    rk = idx_qk[uint64_t(t_m) * 640u + 512u + tid];
                }
                soma += bf16_para_f32(rk);
            }
            pooled = bf16_para_f32(f32_para_bf16_rne(soma * 0.25f));
        }
        const float sq = reduzir_soma_wave64(pooled * pooled);
        if (lane == 0u) lds_s[wave] = sq;
        __syncthreads();

        uint16_t nb = 0u;
        if (tid < 128u) {
            const float inv = rsqrtf((lds_s[0] + lds_s[1]) * (1.0f / 128.0f) + 1e-6f);
            nb = f32_para_bf16_rne(pooled * inv * (1.0f + bf16_para_f32(w_k_ln[tid])));
            lds_n[tid] = bf16_para_f32(nb);
        }
        __syncthreads();

        if (tid < 128u) {
            int32_t pos_comp_s = int32_t(g * 4u) + desl_efetivo;
            if (pos_comp_s < 0) pos_comp_s = 0;
            if (uint32_t(pos_comp_s) >= max_rope_pos) pos_comp_s = int32_t(max_rope_pos - 1u);
            const uint32_t pos_comp = uint32_t(pos_comp_s);
            const uint16_t* cos_row = cos_cache + uint64_t(pos_comp) * 32u;
            const uint16_t* sin_row = sin_cache + uint64_t(pos_comp) * 32u;

            uint16_t out_bf = nb;
            if (tid < 32u) {
                const float c = bf16_para_f32(cos_row[tid]);
                const float s = bf16_para_f32(sin_row[tid]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c - lds_n[tid + 32u] * s);
            } else if (tid < 64u) {
                const uint32_t j = tid - 32u;
                const float c = bf16_para_f32(cos_row[j]);
                const float s = bf16_para_f32(sin_row[j]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c + lds_n[j] * s);
            }
            comp_key_cache[((p_fis << 2) + g_in_pag) * 128u + tid] = out_bf;
        }
        return;
    }

    const uint32_t pos = pos_ini + t;
    int32_t pos_rope_s = int32_t(pos) + desl_efetivo;
    if (pos_rope_s < 0) pos_rope_s = 0;
    if (uint32_t(pos_rope_s) >= max_rope_pos) pos_rope_s = int32_t(max_rope_pos - 1u);
    const uint32_t pos_rope = uint32_t(pos_rope_s);
    const uint64_t p_fis = uint64_t(paginas_slot[pos >> 4]);
    const uint64_t slot_fis = (p_fis << 4) + (pos & 15u);

    const uint16_t* cos_row = cos_cache + uint64_t(pos_rope) * 32u;
    const uint16_t* sin_row = sin_cache + uint64_t(pos_rope) * 32u;

    if (job < 18u) {
        const bool eh_q = (job < 16u);
        const uint32_t h = eh_q ? job : (job - 16u);
        const uint16_t* src = eh_q
            ? (qkv + uint64_t(t) * 9216u + 4096u + uint64_t(h) * 256u)
            : (qkv + uint64_t(t) * 9216u + 8192u + uint64_t(h) * 256u);
        const uint16_t* w_n = eh_q ? w_q_norm : w_k_norm;

        const float xv = bf16_para_f32(src[tid]);
        const float sq = reduzir_soma_wave64(xv * xv);
        if (lane == 0u) lds_s[wave] = sq;
        __syncthreads();
        const float inv = rsqrtf((lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]) * (1.0f / 256.0f) + 1e-6f);
        const uint16_t nb = f32_para_bf16_rne(xv * inv * (1.0f + bf16_para_f32(w_n[tid])));
        lds_n[tid] = bf16_para_f32(nb);
        __syncthreads();

        uint16_t out_bf = nb;
        if (tid < 32u) {
            const float c = bf16_para_f32(cos_row[tid]);
            const float s = bf16_para_f32(sin_row[tid]);
            out_bf = f32_para_bf16_rne(lds_n[tid] * c - lds_n[tid + 32u] * s);
        } else if (tid < 64u) {
            const uint32_t j = tid - 32u;
            const float c = bf16_para_f32(cos_row[j]);
            const float s = bf16_para_f32(sin_row[j]);
            out_bf = f32_para_bf16_rne(lds_n[tid] * c + lds_n[j] * s);
        }

        if (eh_q) {
            q_rope_out[(uint64_t(t) * 16u + h) * 256u + tid] = out_bf;
        } else {
            k_cache[(slot_fis * 2u + h) * 256u + tid] = out_bf;
            const uint16_t* v_src = qkv + uint64_t(t) * 9216u + 8704u + uint64_t(h) * 256u;
            v_cache[(slot_fis * 2u + h) * 256u + tid] = v_src[tid];
        }
    } else {
        const uint32_t h = job - 18u;
        float xv = 0.0f;
        if (tid < 128u) {
            const uint16_t* src = idx_qk + uint64_t(t) * 640u + uint64_t(h) * 128u;
            xv = bf16_para_f32(src[tid]);
        }
        const float sq = reduzir_soma_wave64(xv * xv);
        if (lane == 0u) lds_s[wave] = sq;
        __syncthreads();

        uint16_t nb = 0u;
        if (tid < 128u) {
            const float inv = rsqrtf((lds_s[0] + lds_s[1]) * (1.0f / 128.0f) + 1e-6f);
            nb = f32_para_bf16_rne(xv * inv * (1.0f + bf16_para_f32(w_iq_norm[tid])));
            lds_n[tid] = bf16_para_f32(nb);
        }
        __syncthreads();

        if (tid < 128u) {
            uint16_t out_bf = nb;
            if (tid < 32u) {
                const float c = bf16_para_f32(cos_row[tid]);
                const float s = bf16_para_f32(sin_row[tid]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c - lds_n[tid + 32u] * s);
            } else if (tid < 64u) {
                const uint32_t j = tid - 32u;
                const float c = bf16_para_f32(cos_row[j]);
                const float s = bf16_para_f32(sin_row[j]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c + lds_n[j] * s);
            }
            iq_rope_out[(uint64_t(t) * 4u + h) * 128u + tid] = out_bf;

            if (h == 0u) {
                if (s_id_cauda >= 0) {
                    raw_key_cache[((uint64_t(uint32_t(s_id_cauda)) << 6) + (pos & 63u)) * 128u + tid] =
                        idx_qk[uint64_t(t) * 640u + 512u + tid];
                }
            }
        }
    }
}

#include "qsa_escore.cuh"

// 3c. Escore dos grupos QSA em `B = 1` (`T_CAP in {1, 4, 8}`, `Grid = 1216 ou 608`, `Block = 256`, `0 LDS`): cada CTA fica com uma
//     faixa contígua de páginas (`swizzle_xcd8_linear`) e cada wave pontua 4 páginas vizinhas por vez.
// @llmdoc `relu` em cada cabeça antes da soma, como o indexador oficial. Cada chave comprimida é lida uma vez para os `L` tokens
//         e as consultas ficam em registrador.
template <uint32_t T_CAP>
__global__ __launch_bounds__(256, 4) void kernel_q4_qsa_indexer_scores_paginado(
    const uint16_t* __restrict__ iq_rope,
    const uint16_t* __restrict__ comp_cache,
    const int64_t* __restrict__ paginas_slot,
    const int32_t* __restrict__ pos_ptr,
    float* __restrict__ scores_out,
    uint32_t L,
    uint32_t g_stride
) {
    static_assert(T_CAP == 1u || T_CAP == 4u || T_CAP == 8u, "T_CAP must be 1, 4 or 8");
    const uint32_t n_ctas = gridDim.x;
    if (blockIdx.x >= n_ctas || L == 0u || L > T_CAP) return;
    const uint32_t cta = swizzle_xcd8_linear(blockIdx.x, n_ctas);

    const uint32_t pos_ini = uint32_t(*pos_ptr);
    const uint32_t G_bruto = (pos_ini + L) >> 2;
    const uint32_t G = (G_bruto < g_stride) ? G_bruto : g_stride;
    const uint32_t n_pags = (G + 3u) >> 2;

    // Partição contígua equilibrada de páginas por CTA.
    const uint32_t base_p = n_pags / n_ctas;
    const uint32_t rem_p = n_pags - base_p * n_ctas;
    const uint32_t p_cta_ini = cta * base_p + ((cta < rem_p) ? cta : rem_p);
    const uint32_t p_cta_fim = p_cta_ini + base_p + ((cta < rem_p) ? 1u : 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t p_ini = p_cta_ini + wave * kQsaEscorePassoOnda;
    if (p_ini >= p_cta_fim) return;

    qsa_pontuar_faixa<T_CAP, true>(
        iq_rope, comp_cache, paginas_slot, scores_out, g_stride, L, pos_ini, G, p_ini, p_cta_fim, tid & 63u
    );
}

// 3d. Radix Top-512 longo lendo `pos_ptr` na GPU (`Grid = (L)`, `Block = 1024`, ~40 KiB LDS, `0 ds_bpermute`):
//     Ciclo 8A: para `G_efetivo <= 65.536` (`<= 262.144` tokens), faz 1 ÚNICA passagem HBM3/L2 em burst paralelo de até
//     `16× float4` (64 VGPRs, `0 spill`, `0 private_seg`) sobreposto ao zeramento de LDS; Passes 2, 3 e Emissão rodam
//     100% em VGPRs (eliminando 100% do fallback 4-pass HBM3 mesmo em camadas concentradas!), com `acumular_hist4_wave`,
//     `acumular_hist1_wave`, `somar_prefixo_16_dpp` e `emitir_todos_ge` após Passe 3.
// @llmdoc Ciclo 8A + Frente F5 (QSA longo `64k–256k`): 1 passada HBM3 residente em VGPRs (`<=128` VGPRs, `0` spill,
//         `0 private_seg`, `0 ds_bpermute`) com paridade 100% bit-a-bit em ordem crescente de `g`.
__global__ __launch_bounds__(1024, 1) void kernel_q4_qsa_radix_top512_ptr(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ pos_ptr,
    int64_t* __restrict__ top_g_out,
    uint32_t L,
    uint32_t g_stride,
    uint32_t k_top
) {
    const uint32_t q = blockIdx.x;
    if (q >= L || k_top == 0u) return;

    const uint32_t pos_ini = uint32_t(*pos_ptr);
    const uint32_t G_bruto = (pos_ini + L) >> 2;
    const uint32_t G = (G_bruto < g_stride) ? G_bruto : g_stride;
    const uint32_t max_g_valido = (pos_ini + q + 1u) >> 2;
    const uint32_t G_efetivo = (max_g_valido < G) ? max_g_valido : G;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;

    int64_t* row_top = top_g_out + uint64_t(q) * k_top;
    if (G_efetivo <= k_top) {
        for (uint32_t i = tid; i < k_top; i += 1024u) {
            row_top[i] = (i < G_efetivo) ? int64_t(i) : int64_t(-1);
        }
        return;
    }

    const float* row_scores = scores_in + uint64_t(q) * g_stride;
    const uint32_t g_vec_lim = G_efetivo & ~3u;

    constexpr uint32_t kCandCap = 4096u;
    constexpr uint32_t kRegChunks = 16u;       // 16 * 4096 = 65.536 grupos (~262.144 tokens) em 1 passada HBM3!
    constexpr uint32_t kHistP1Stride = 2056u;  // +8 uint32 (+32 B = 8 bancos): 4 cópias em bancos disjuntos {0,8,16,24}
    __shared__ uint32_t hist[2048];
    __shared__ union {
        uint32_t p1_hist[4][kHistP1Stride];
        struct {
            uint32_t g[kCandCap];
            uint32_t k[kCandCap];
        } cand;
    } lds_u;
    uint32_t* const s_cand_g = lds_u.cand.g;
    uint32_t* const s_cand_k = lds_u.cand.k;
    uint32_t* const lds_hist = lds_u.p1_hist[wave_s & 3u];
    __shared__ uint32_t s_wave_tot[2][16];
    __shared__ uint32_t s_wave_eq[2][16];
    __shared__ uint32_t s_alvo_bucket;
    __shared__ uint32_t s_alvo_antes;
    __shared__ uint32_t s_alvo_cnt;

    auto localizar_bucket_decrescente = [&](uint32_t k_alvo) {
        const uint32_t b_lo = (1023u - tid) << 1;
        const uint32_t c0 = hist[b_lo + 0u];
        const uint32_t c1 = hist[b_lo + 1u];
        const uint32_t soma2 = c0 + c1;

        const uint32_t scan_w = varredura_inclusiva_wave64_u32(soma2, lane);
        if (lane == 63u) s_wave_tot[0][wave_s] = scan_w;
        __syncthreads();

        uint32_t off_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot[0], lane, wave_s, off_w, dummy_tot);
        const uint32_t inc = scan_w + off_w;
        const uint32_t exc = inc - soma2;

        if (exc < k_alvo && inc >= k_alvo) {
            if (exc + c1 >= k_alvo) {
                s_alvo_bucket = b_lo + 1u;
                s_alvo_antes = exc;
                s_alvo_cnt = c1;
            } else {
                s_alvo_bucket = b_lo;
                s_alvo_antes = exc + c1;
                s_alvo_cnt = c0;
            }
        }
        __syncthreads();
    };

    // Frente P2 QSA longo: 1-pass VGPR sem mux `selecionar_rk`, `conv4_chave` fundido no Passe 1,
    // 4 cópias LDS nos Passes 2 e 3 (`p1_hist[4][2056]`) e Emissão compacta (2/4 barreiras).
    if (G_efetivo <= kRegChunks * 4096u) {
        const uint32_t n_full = G_efetivo >> 12;
        const uint32_t n_chunks = (G_efetivo + 4095u) >> 12;
        const bool tem_tail = (n_chunks > n_full);

        uint4 rk0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk3 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk5 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk6 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk7 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk8 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk9 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk10 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk11 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk12 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk13 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk14 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk15 = make_uint4(0u, 0u, 0u, 0u);

        auto conv4_chave = [](uint4 raw) -> uint4 {
            return make_uint4(
                uint_float_para_chave_radix_ord(raw.x),
                uint_float_para_chave_radix_ord(raw.y),
                uint_float_para_chave_radix_ord(raw.z),
                uint_float_para_chave_radix_ord(raw.w)
            );
        };

        auto aplicar_todos_full = [&](auto&& fn) {
            if (n_full > 0u) {
                fn(0u, rk0);
                if (1u < n_full) fn(1u, rk1);
                if (2u < n_full) fn(2u, rk2);
                if (3u < n_full) fn(3u, rk3);
                if (n_full > 4u) {
                    fn(4u, rk4);
                    if (5u < n_full) fn(5u, rk5);
                    if (6u < n_full) fn(6u, rk6);
                    if (7u < n_full) fn(7u, rk7);
                    if (n_full > 8u) {
                        fn(8u, rk8);
                        if (9u < n_full) fn(9u, rk9);
                        if (10u < n_full) fn(10u, rk10);
                        if (11u < n_full) fn(11u, rk11);
                        if (n_full > 12u) {
                            fn(12u, rk12);
                            if (13u < n_full) fn(13u, rk13);
                            if (14u < n_full) fn(14u, rk14);
                            if (15u < n_full) fn(15u, rk15);
                        }
                    }
                }
            }
        };

        const float* base_t = row_scores + tid * 4u;
        aplicar_todos_full([&](uint32_t c_idx, uint4& rk) {
            rk = *reinterpret_cast<const uint4*>(base_t + c_idx * 4096u);
        });

        uint4 rk_tail = make_uint4(0u, 0u, 0u, 0u);
        if (tem_tail) {
            const uint32_t g0 = (n_full << 12) + tid * 4u;
            if (g0 + 3u < G_efetivo) {
                rk_tail = *reinterpret_cast<const uint4*>(row_scores + g0);
            } else {
                const uint32_t t0 = (g0 + 0u < G_efetivo) ? __float_as_uint(row_scores[g0 + 0u]) : 0u;
                const uint32_t t1 = (g0 + 1u < G_efetivo) ? __float_as_uint(row_scores[g0 + 1u]) : 0u;
                const uint32_t t2 = (g0 + 2u < G_efetivo) ? __float_as_uint(row_scores[g0 + 2u]) : 0u;
                rk_tail = make_uint4(t0, t1, t2, 0u);
            }
        }

        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            lds_u.p1_hist[c][tid] = 0u;
            lds_u.p1_hist[c][tid + 1024u] = 0u;
        }
        __syncthreads();

        aplicar_todos_full([&](uint32_t, uint4& rk) {
            rk = conv4_chave(rk);
            acumular_hist4_wave(lds_hist, lane, rk.x >> 21, rk.y >> 21, rk.z >> 21, rk.w >> 21);
        });
        if (tem_tail) {
            const uint32_t g0 = (n_full << 12) + tid * 4u;
            const uint32_t k0 = (g0 + 0u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.x) : 0u;
            const uint32_t k1 = (g0 + 1u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.y) : 0u;
            const uint32_t k2 = (g0 + 2u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.z) : 0u;
            const uint32_t k3 = (g0 + 3u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.w) : 0u;
            rk_tail = make_uint4(k0, k1, k2, k3);
            acumular_hist1_wave(lds_hist, lane, k0 != 0u, k0 >> 21);
            acumular_hist1_wave(lds_hist, lane, k1 != 0u, k1 >> 21);
            acumular_hist1_wave(lds_hist, lane, k2 != 0u, k2 >> 21);
            acumular_hist1_wave(lds_hist, lane, k3 != 0u, k3 >> 21);
        }
        __syncthreads();
        hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                    lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
        hist[tid + 1024u] = lds_u.p1_hist[0][tid + 1024u] + lds_u.p1_hist[1][tid + 1024u] +
                            lds_u.p1_hist[2][tid + 1024u] + lds_u.p1_hist[3][tid + 1024u];
        __syncthreads();

        uint32_t prefixo = 0u;
        uint32_t k_restante = k_top;
        bool emitir_todos_ge = false;

        localizar_bucket_decrescente(k_restante);
        const uint32_t b1 = s_alvo_bucket;
        prefixo |= (b1 << 21);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

        if (!emitir_todos_ge) {
            const bool p2_1copia = (s_alvo_cnt <= 2048u);
            if (p2_1copia) {
                hist[tid] = 0u;
                hist[tid + 1024u] = 0u;
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    lds_u.p1_hist[c][tid] = 0u;
                    lds_u.p1_hist[c][tid + 1024u] = 0u;
                }
            }
            uint32_t* const p2_dst = p2_1copia ? hist : lds_hist;
            __syncthreads();
            auto p2_chunk = [&](uint32_t, const uint4& kv) {
                const bool m0 = ((kv.x >> 21) == b1);
                const bool m1 = ((kv.y >> 21) == b1);
                const bool m2 = ((kv.z >> 21) == b1);
                const bool m3 = ((kv.w >> 21) == b1);
                if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                    acumular_hist1_wave(p2_dst, lane, m0, (kv.x >> 10) & 0x7ffu);
                    acumular_hist1_wave(p2_dst, lane, m1, (kv.y >> 10) & 0x7ffu);
                    acumular_hist1_wave(p2_dst, lane, m2, (kv.z >> 10) & 0x7ffu);
                    acumular_hist1_wave(p2_dst, lane, m3, (kv.w >> 10) & 0x7ffu);
                }
            };
            aplicar_todos_full(p2_chunk);
            if (tem_tail) p2_chunk(n_full, rk_tail);
            __syncthreads();
            if (!p2_1copia) {
                hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                            lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
                hist[tid + 1024u] = lds_u.p1_hist[0][tid + 1024u] + lds_u.p1_hist[1][tid + 1024u] +
                                    lds_u.p1_hist[2][tid + 1024u] + lds_u.p1_hist[3][tid + 1024u];
                __syncthreads();
            }
            localizar_bucket_decrescente(k_restante);
            prefixo |= (s_alvo_bucket << 10);
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        if (!emitir_todos_ge) {
            const bool p3_1copia = (s_alvo_cnt <= 2048u);
            if (p3_1copia) {
                hist[tid] = 0u;
                hist[tid + 1024u] = 0u;
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    lds_u.p1_hist[c][tid] = 0u;
                }
                hist[tid + 1024u] = 0u;
            }
            uint32_t* const p3_dst = p3_1copia ? hist : lds_hist;
            __syncthreads();
            auto p3_chunk = [&](uint32_t, const uint4& kv) {
                const bool m0 = ((kv.x & 0xfffffc00u) == prefixo);
                const bool m1 = ((kv.y & 0xfffffc00u) == prefixo);
                const bool m2 = ((kv.z & 0xfffffc00u) == prefixo);
                const bool m3 = ((kv.w & 0xfffffc00u) == prefixo);
                if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                    acumular_hist1_wave(p3_dst, lane, m0, kv.x & 0x3ffu);
                    acumular_hist1_wave(p3_dst, lane, m1, kv.y & 0x3ffu);
                    acumular_hist1_wave(p3_dst, lane, m2, kv.z & 0x3ffu);
                    acumular_hist1_wave(p3_dst, lane, m3, kv.w & 0x3ffu);
                }
            };
            aplicar_todos_full(p3_chunk);
            if (tem_tail) p3_chunk(n_full, rk_tail);
            __syncthreads();
            if (!p3_1copia) {
                hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                            lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
                __syncthreads();
            }
            localizar_bucket_decrescente(k_restante);
            prefixo |= s_alvo_bucket;
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        const uint32_t limiar = prefixo;
        const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
        uint32_t* const s_blk_cnt_en = &lds_u.p1_hist[0][0];
        uint32_t* const s_blk_cnt_eq = &lds_u.p1_hist[0][256];
        uint32_t* const s_scan4_en = &lds_u.p1_hist[0][512];
        uint32_t* const s_scan4_eq = &lds_u.p1_hist[0][528];

        auto ler_s4_pref = [](uint32_t blk64, uint32_t p1, uint32_t p2, uint32_t p3) -> uint32_t {
            const uint32_t lo = (blk64 == 1u) ? p1 : 0u;
            const uint32_t hi = (blk64 == 2u) ? p2 : p3;
            return (blk64 >= 2u) ? hi : lo;
        };

        auto escanear_256_exc = [&](uint32_t* arr, uint32_t* s4, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
            __syncthreads();
            const uint32_t n_slots = n_chunks << 4;
            if (tid < 256u) {
                const uint32_t v = (tid < n_slots) ? arr[tid] : 0u;
                const uint32_t sc = varredura_inclusiva_wave64_u32(v, lane);
                arr[tid] = sc - v;
                if (lane == 63u) s4[wave_s] = sc;
            }
            __syncthreads();
            const uint32_t a0 = s4[0];
            const uint32_t a1 = s4[1];
            const uint32_t a2 = s4[2];
            p1 = a0;
            p2 = a0 + a1;
            p3 = a0 + a1 + a2;
        };

        uint64_t gt_bits = 0ull;
        uint64_t eq_bits = 0ull;
        auto marcar_chunk_em = [&](uint32_t c_idx, const uint4& kv) {
            uint32_t m_gt = 0u;
            uint32_t m_eq = 0u;
            if (emitir_todos_ge) {
                if (kv.x >= limiar) m_gt |= 1u;
                if (kv.y >= limiar) m_gt |= 2u;
                if (kv.z >= limiar) m_gt |= 4u;
                if (kv.w >= limiar) m_gt |= 8u;
                gt_bits |= (uint64_t(m_gt) << (c_idx << 2));
                const uint32_t c_en = uint32_t(__popc(m_gt));
                const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
                if (lane == 63u) s_blk_cnt_en[(c_idx << 4) + wave_s] = w_en;
            } else {
                if (kv.x > limiar) m_gt |= 1u; else if (kv.x == limiar) m_eq |= 1u;
                if (kv.y > limiar) m_gt |= 2u; else if (kv.y == limiar) m_eq |= 2u;
                if (kv.z > limiar) m_gt |= 4u; else if (kv.z == limiar) m_eq |= 4u;
                if (kv.w > limiar) m_gt |= 8u; else if (kv.w == limiar) m_eq |= 8u;
                gt_bits |= (uint64_t(m_gt) << (c_idx << 2));
                eq_bits |= (uint64_t(m_eq) << (c_idx << 2));
                const uint32_t c_eq = uint32_t(__popc(m_eq));
                const uint32_t w_eq = (__ballot(c_eq > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_eq, lane) : 0u;
                if (lane == 63u) s_blk_cnt_eq[(c_idx << 4) + wave_s] = w_eq;
            }
        };
        aplicar_todos_full(marcar_chunk_em);
        if (tem_tail) marcar_chunk_em(n_full, rk_tail);

        if (!emitir_todos_ge) {
            uint32_t eq_p1 = 0u, eq_p2 = 0u, eq_p3 = 0u;
            escanear_256_exc(s_blk_cnt_eq, s_scan4_eq, eq_p1, eq_p2, eq_p3);
            #pragma unroll 1
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                uint32_t m_en = uint32_t((gt_bits >> (c << 2)) & 0xfu);
                const uint32_t m_eq = uint32_t((eq_bits >> (c << 2)) & 0xfu);
                const uint32_t idx = (c << 4) + wave_s;
                const uint32_t off_eq_w = s_blk_cnt_eq[idx] + ler_s4_pref(idx >> 6, eq_p1, eq_p2, eq_p3);
                if (off_eq_w < cota_empate && __ballot(m_eq != 0u) != 0ull) {
                    const uint32_t c_eq = uint32_t(__popc(m_eq));
                    const uint32_t scan_eq = varredura_inclusiva_wave64_u32(c_eq, lane);
                    uint32_t r_eq = off_eq_w + (scan_eq - c_eq);
                    #pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        if ((m_eq >> e) & 1u) {
                            if (r_eq < cota_empate) m_en |= (1u << e);
                            ++r_eq;
                        }
                    }
                    gt_bits |= (uint64_t(m_en) << (c << 2));
                }
                const uint32_t c_en = uint32_t(__popc(m_en));
                const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
                if (lane == 63u) s_blk_cnt_en[idx] = w_en;
            }
        }

        uint32_t en_p1 = 0u, en_p2 = 0u, en_p3 = 0u;
        escanear_256_exc(s_blk_cnt_en, s_scan4_en, en_p1, en_p2, en_p3);
        if (__ballot(gt_bits != 0ull) != 0ull) {
            #pragma unroll 1
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t m_en = uint32_t((gt_bits >> (c << 2)) & 0xfu);
                if (__ballot(m_en != 0u) == 0ull) continue;
                const uint32_t c_en = uint32_t(__popc(m_en));
                const uint32_t scan_en = varredura_inclusiva_wave64_u32(c_en, lane);
                const uint32_t idx = (c << 4) + wave_s;
                const uint32_t off_en = s_blk_cnt_en[idx] + ler_s4_pref(idx >> 6, en_p1, en_p2, en_p3);
                if (m_en != 0u) {
                    const uint32_t g0 = (c << 12) + tid * 4u;
                    uint32_t pos = off_en + (scan_en - c_en);
                    #pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        if (((m_en >> e) & 1u) && pos < k_top) {
                            row_top[pos] = int64_t(g0 + e);
                            ++pos;
                        }
                    }
                }
            }
        }
        return;
    }

    uint32_t prefixo = 0u;
    uint32_t k_restante = k_top;
    bool emitir_todos_ge = false;

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        lds_u.p1_hist[c][tid] = 0u;
        lds_u.p1_hist[c][tid + 1024u] = 0u;
    }
    __syncthreads();
    #pragma unroll 1
    for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 4096u) {
        const float4 v = *reinterpret_cast<const float4*>(row_scores + g4);
        acumular_hist4_wave(
            lds_hist, lane,
            float_para_chave_radix_ord(v.x) >> 21,
            float_para_chave_radix_ord(v.y) >> 21,
            float_para_chave_radix_ord(v.z) >> 21,
            float_para_chave_radix_ord(v.w) >> 21
        );
    }
    for (uint32_t g = g_vec_lim + tid; g < G_efetivo; g += 1024u) {
        const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
        atomicAdd(&lds_hist[k >> 21], 1u);
    }
    __syncthreads();
    hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
    hist[tid + 1024u] = lds_u.p1_hist[0][tid + 1024u] + lds_u.p1_hist[1][tid + 1024u] +
                        lds_u.p1_hist[2][tid + 1024u] + lds_u.p1_hist[3][tid + 1024u];
    __syncthreads();
    localizar_bucket_decrescente(k_restante);
    const uint32_t b1 = s_alvo_bucket;
    const uint32_t antes1 = s_alvo_antes;
    const uint32_t cnt1 = s_alvo_cnt;
    prefixo |= (b1 << 21);
    k_restante -= antes1;
    if (cnt1 == k_restante) emitir_todos_ge = true;

    const uint64_t mask_lt = (lane == 0u) ? 0ull : ((1ull << lane) - 1ull);

    if (!emitir_todos_ge && (antes1 + cnt1 <= kCandCap)) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();

        uint32_t n_cand = 0u;
        uint32_t par_p2 = 0u;
        #pragma unroll 1
        for (uint32_t g_base = 0u; g_base < G_efetivo; g_base += 4096u) {
            const uint32_t g0 = g_base + tid * 4u;
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            bool ok[4] = {false, false, false, false};

            if (g0 + 3u < G_efetivo) {
                const float4 v = *reinterpret_cast<const float4*>(row_scores + g0);
                ks[0] = float_para_chave_radix_ord(v.x);
                ks[1] = float_para_chave_radix_ord(v.y);
                ks[2] = float_para_chave_radix_ord(v.z);
                ks[3] = float_para_chave_radix_ord(v.w);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t top11 = ks[e] >> 21;
                    if (top11 >= b1) {
                        ok[e] = true;
                        if (top11 == b1) atomicAdd(&hist[(ks[e] >> 10) & 0x7ffu], 1u);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t g_e = g0 + e;
                    if (g_e < G_efetivo) {
                        ks[e] = float_para_chave_radix_ord(row_scores[g_e]);
                        const uint32_t top11 = ks[e] >> 21;
                        if (top11 >= b1) {
                            ok[e] = true;
                            if (top11 == b1) atomicAdd(&hist[(ks[e] >> 10) & 0x7ffu], 1u);
                        }
                    }
                }
            }

            const uint32_t c_thr = uint32_t(ok[0]) + uint32_t(ok[1]) + uint32_t(ok[2]) + uint32_t(ok[3]);
            const uint32_t scan_w = (__ballot(c_thr > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_thr, lane) : 0u;
            if (lane == 63u) s_wave_tot[par_p2][wave_s] = scan_w;
            __syncthreads();

            uint32_t off_w = 0u, blk_tot = 0u;
            somar_prefixo_16_dpp(s_wave_tot[par_p2], lane, wave_s, off_w, blk_tot);
            if (c_thr > 0u) {
                uint32_t pos = n_cand + off_w + (scan_w - c_thr);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if (ok[e] && pos < kCandCap) {
                        s_cand_g[pos] = g0 + e;
                        s_cand_k[pos] = ks[e];
                        ++pos;
                    }
                }
            }
            n_cand += blk_tot;
            par_p2 ^= 1u;
        }
        __syncthreads();

        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

        if (!emitir_todos_ge) {
            hist[tid] = 0u;
            hist[tid + 1024u] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < n_cand; i += 1024u) {
                const uint32_t k = s_cand_k[i];
                if ((k & 0xfffffc00u) == prefixo) atomicAdd(&hist[k & 0x3ffu], 1u);
            }
            __syncthreads();
            localizar_bucket_decrescente(k_restante);
            prefixo |= s_alvo_bucket;
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        const uint32_t limiar = prefixo;
        const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
        uint32_t out_so_far = 0u;
        uint32_t eq_so_far = 0u;
        uint32_t par_em = 0u;

        for (uint32_t base = 0u; base < n_cand && out_so_far < k_top; base += 1024u) {
            const uint32_t i = base + tid;
            bool is_gt = false, is_eq = false;
            if (i < n_cand) {
                const uint32_t k = s_cand_k[i];
                if (emitir_todos_ge) {
                    is_gt = (k >= limiar);
                } else {
                    is_gt = (k > limiar);
                    is_eq = (k == limiar);
                }
            }
            uint32_t rank_eq = 0u, blk_eq_tot = 0u;
            if (!emitir_todos_ge && eq_so_far < cota_empate) {
                const uint64_t b_eq = __ballot(is_eq);
                const uint32_t w_eq_exc = uint32_t(__popcll(b_eq & mask_lt));
                const uint32_t w_eq_tot = uint32_t(__popcll(b_eq));
                if (lane == 0u) s_wave_eq[par_em][wave_s] = w_eq_tot;
                __syncthreads();
                uint32_t off_eq = 0u;
                somar_prefixo_16_dpp(s_wave_eq[par_em], lane, wave_s, off_eq, blk_eq_tot);
                rank_eq = eq_so_far + off_eq + w_eq_exc;
            }
            const bool entra = is_gt || (is_eq && (eq_so_far < cota_empate) && (rank_eq < cota_empate));
            const uint64_t b_en = __ballot(entra);
            const uint32_t w_en_exc = uint32_t(__popcll(b_en & mask_lt));
            const uint32_t w_en_tot = uint32_t(__popcll(b_en));
            if (lane == 0u) s_wave_tot[par_em][wave_s] = w_en_tot;
            __syncthreads();
            uint32_t off_en = 0u, blk_en_tot = 0u;
            somar_prefixo_16_dpp(s_wave_tot[par_em], lane, wave_s, off_en, blk_en_tot);
            if (entra) {
                const uint32_t pos = out_so_far + off_en + w_en_exc;
                if (pos < k_top) row_top[pos] = int64_t(s_cand_g[i]);
            }
            out_so_far += blk_en_tot;
            eq_so_far += blk_eq_tot;
            par_em ^= 1u;
        }
        return;
    }

    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 4096u) {
            const float4 v = *reinterpret_cast<const float4*>(row_scores + g4);
            const uint32_t k0 = float_para_chave_radix_ord(v.x);
            const uint32_t k1 = float_para_chave_radix_ord(v.y);
            const uint32_t k2 = float_para_chave_radix_ord(v.z);
            const uint32_t k3 = float_para_chave_radix_ord(v.w);
            acumular_hist1_wave(hist, lane, (k0 & 0xffe00000u) == prefixo, (k0 >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, (k1 & 0xffe00000u) == prefixo, (k1 >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, (k2 & 0xffe00000u) == prefixo, (k2 >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, (k3 & 0xffe00000u) == prefixo, (k3 >> 10) & 0x7ffu);
        }
        for (uint32_t g = g_vec_lim + tid; g < G_efetivo; g += 1024u) {
            const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
            if ((k & 0xffe00000u) == prefixo) atomicAdd(&hist[(k >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 4096u) {
            const float4 v = *reinterpret_cast<const float4*>(row_scores + g4);
            const uint32_t k0 = float_para_chave_radix_ord(v.x);
            const uint32_t k1 = float_para_chave_radix_ord(v.y);
            const uint32_t k2 = float_para_chave_radix_ord(v.z);
            const uint32_t k3 = float_para_chave_radix_ord(v.w);
            acumular_hist1_wave(hist, lane, (k0 & 0xfffffc00u) == prefixo, k0 & 0x3ffu);
            acumular_hist1_wave(hist, lane, (k1 & 0xfffffc00u) == prefixo, k1 & 0x3ffu);
            acumular_hist1_wave(hist, lane, (k2 & 0xfffffc00u) == prefixo, k2 & 0x3ffu);
            acumular_hist1_wave(hist, lane, (k3 & 0xfffffc00u) == prefixo, k3 & 0x3ffu);
        }
        for (uint32_t g = g_vec_lim + tid; g < G_efetivo; g += 1024u) {
            const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
            if ((k & 0xfffffc00u) == prefixo) atomicAdd(&hist[k & 0x3ffu], 1u);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= s_alvo_bucket;
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    const uint32_t limiar = prefixo;
    const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
    uint32_t out_so_far = 0u;
    uint32_t eq_so_far = 0u;
    uint32_t par_fb = 0u;

    for (uint32_t g_base = 0u; g_base < G_efetivo && out_so_far < k_top; g_base += 1024u) {
        const uint32_t g = g_base + tid;
        bool is_gt = false, is_eq = false;
        if (g < G_efetivo) {
            const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
            if (emitir_todos_ge) {
                is_gt = (k >= limiar);
            } else {
                is_gt = (k > limiar);
                is_eq = (k == limiar);
            }
        }
        uint32_t rank_eq = 0u, blk_eq_tot = 0u;
        if (!emitir_todos_ge && eq_so_far < cota_empate) {
            const uint64_t b_eq = __ballot(is_eq);
            const uint32_t w_eq_exc = uint32_t(__popcll(b_eq & mask_lt));
            const uint32_t w_eq_tot = uint32_t(__popcll(b_eq));
            if (lane == 0u) s_wave_eq[par_fb][wave_s] = w_eq_tot;
            __syncthreads();
            uint32_t off_eq = 0u;
            somar_prefixo_16_dpp(s_wave_eq[par_fb], lane, wave_s, off_eq, blk_eq_tot);
            rank_eq = eq_so_far + off_eq + w_eq_exc;
        }
        const bool entra = is_gt || (is_eq && (eq_so_far < cota_empate) && (rank_eq < cota_empate));
        const uint64_t b_en = __ballot(entra);
        const uint32_t w_en_exc = uint32_t(__popcll(b_en & mask_lt));
        const uint32_t w_en_tot = uint32_t(__popcll(b_en));
        if (lane == 0u) s_wave_tot[par_fb][wave_s] = w_en_tot;
        __syncthreads();
        uint32_t off_en = 0u, blk_en_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot[par_fb], lane, wave_s, off_en, blk_en_tot);
        if (entra) {
            const uint32_t pos = out_so_far + off_en + w_en_exc;
            if (pos < k_top) row_top[pos] = int64_t(g);
        }
        out_so_far += blk_en_tot;
        eq_so_far += blk_eq_tot;
        par_fb ^= 1u;
    }
}

// 3e. Atenção QSA Split-KV (`NSPLIT = 16`, 4 waves64 = 8 sub-waves32 × 1 cabeça GQA em paralelo!).
//     Suporta modo denso (`eh_esparsa == 0`, split fino 100% CUDAGraph-safe com saída antecipada em splits vazios)
//     e esparso (`eh_esparsa == 1`, `top_g[L, 512]` + cauda).
//     Grid = (16, 2, L), Block = 256 (`__launch_bounds__(256, 4)`, ~40 VGPRs, 0 LDS, 1 `exp2f`/token, 0 spill!).
constexpr uint32_t kQsaNSplit = 16u;
constexpr float kQsaEscalaLog2e = 0.0625f * 1.4426950408889634f;  // (1 / sqrt(256)) * log2(e)

// 3f. Fase 2 Split-KV: 1 única wave64 (`Grid = (16, L)`, `Block = 64`, `0 LDS`, `0 barreira`, `float4` em `tmp_o`,
//     `uint2` em `qkv`/`gated_out`, reduções paralelas DPP wave16/32/64 e D-R32-1 100% preservado, `NSPLIT in {16, 32, 64}`).
// @llmdoc Frente P2 QSA longo + Ciclo 8A (Qwen4): suporta `NSPLIT=64` (`L<=8`), `NSPLIT=32` (`9<=L<=16`) e `NSPLIT=16`
//         (`L>16`/denso) sem LDS/barreiras (`0 ds_bpermute`), preservando em `NSPLIT=16` a ordem serial 0-ULP de `l_tot`.
template <uint32_t NSPLIT = kQsaNSplit>
__global__ __attribute__((amdgpu_waves_per_eu(7))) __launch_bounds__(64) void kernel_q4_qsa_splitkv_combinar_gate_bf16(
    const float* __restrict__ tmp_o,
    const float* __restrict__ tmp_ml,
    const uint16_t* __restrict__ qkv,  // gate está em `qkv[q, 0:4096]`!
    uint16_t* __restrict__ gated_out,  // [L, 4096] BF16
    uint32_t L
) {
    static_assert(NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u, "NSPLIT must be 16, 32 or 64");
    const uint32_t head = blockIdx.x;
    const uint32_t q = blockIdx.y;
    if (head >= 16u || q >= L) return;
    const uint32_t lane = threadIdx.x;  // 0..63
    const uint32_t d0 = lane << 2;      // 0, 4, ..., 252

    const uint64_t base_hs = (uint64_t(q) * 16u + head) * NSPLIT;
    const uint2 gate_u2 = *reinterpret_cast<const uint2*>(
        qkv + uint64_t(q) * 9216u + uint64_t(head) * 256u + d0
    );

    constexpr uint64_t kMaskNSplit = (NSPLIT == 64u) ? ~0ULL : ((1ULL << NSPLIT) - 1ULL);
    const bool eh_s = (NSPLIT == 64u) ? true : (lane < NSPLIT);
    float ms = -INFINITY;
    float ls = 0.0f;
    if (eh_s) {
        const float2 ml = *reinterpret_cast<const float2*>(tmp_ml + (base_hs + lane) * 2u);
        ms = ml.x;
        ls = ml.y;
    }
    const bool split_nan = eh_s && (isnan(ms) || isnan(ls));
    const bool ativo = (eh_s && ls > 0.0f);
    const bool algum_nan = (__ballot(split_nan) & kMaskNSplit) != 0ULL;

    float m_glob = -INFINITY;
    if constexpr (NSPLIT == 16u) {
        const float m_sw16 = reduzir_max_subwave16_prop_nan(ativo ? ms : -INFINITY);
        m_glob = ler_lane_f32(m_sw16, 0);
    } else if constexpr (NSPLIT == 32u) {
        const float m_sw16 = reduzir_max_subwave16_prop_nan(ativo ? ms : -INFINITY);
        m_glob = fmax_propagar_nan_f32(ler_lane_f32(m_sw16, 0), ler_lane_f32(m_sw16, 16));
    } else {
        m_glob = reduzir_max_wave64_prop_nan(ativo ? ms : -INFINITY);
    }

    const float w = ativo ? exp2f(ms - m_glob) : 0.0f;
    const bool algum_w_nan = (__ballot(ativo && isnan(w)) & kMaskNSplit) != 0ULL;
    const uint64_t mask_at = __ballot(ativo) & kMaskNSplit;

    float l_tot = 0.0f;
    if constexpr (NSPLIT == 16u) {
        // Ordem serial crescente `fmaf(w_s, ls_s, l_tot)` via `readlane` (`20f21cb1` #1): 100% 0-ULP bit-exato com o legado.
        #pragma unroll
        for (uint32_t s = 0u; s < kQsaNSplit; ++s) {
            if ((mask_at >> s) & 1ULL) {
                l_tot = fmaf(ler_lane_f32(w, int(s)), ler_lane_f32(ls, int(s)), l_tot);
            }
        }
    } else if constexpr (NSPLIT == 32u) {
        const float l_sw16 = reduzir_soma_subwave16(ativo ? (w * ls) : 0.0f);
        l_tot = ler_lane_f32(l_sw16, 0) + ler_lane_f32(l_sw16, 16);
    } else {
        l_tot = reduzir_soma_wave64(ativo ? (w * ls) : 0.0f);
    }

    const bool tem_nan = algum_nan || algum_w_nan || isnan(m_glob) || isnan(l_tot) || (l_tot == 0.0f);
    const float inv_l = tem_nan ? NAN : (1.0f / l_tot);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (!tem_nan) {
        const float* base_o = tmp_o + base_hs * 256u + d0;
        const bool todos_ativos =
            (NSPLIT == 16u) ? (mask_at == 0xffffULL) : ((NSPLIT == 32u) ? (mask_at == 0xffffffffULL) : (mask_at == ~0ULL));
        if (todos_ativos) {
            #pragma unroll 4
            for (uint32_t s = 0u; s < NSPLIT; s += 4u) {
                const float4 v0 = *reinterpret_cast<const float4*>(base_o + uint64_t(s + 0u) * 256u);
                const float4 v1 = *reinterpret_cast<const float4*>(base_o + uint64_t(s + 1u) * 256u);
                const float4 v2 = *reinterpret_cast<const float4*>(base_o + uint64_t(s + 2u) * 256u);
                const float4 v3 = *reinterpret_cast<const float4*>(base_o + uint64_t(s + 3u) * 256u);
                const float w0 = ler_lane_f32(w, int(s + 0u));
                const float w1 = ler_lane_f32(w, int(s + 1u));
                const float w2 = ler_lane_f32(w, int(s + 2u));
                const float w3 = ler_lane_f32(w, int(s + 3u));
                o0 = fmaf(w0, v0.x, o0); o1 = fmaf(w0, v0.y, o1); o2 = fmaf(w0, v0.z, o2); o3 = fmaf(w0, v0.w, o3);
                o0 = fmaf(w1, v1.x, o0); o1 = fmaf(w1, v1.y, o1); o2 = fmaf(w1, v1.z, o2); o3 = fmaf(w1, v1.w, o3);
                o0 = fmaf(w2, v2.x, o0); o1 = fmaf(w2, v2.y, o1); o2 = fmaf(w2, v2.z, o2); o3 = fmaf(w2, v2.w, o3);
                o0 = fmaf(w3, v3.x, o0); o1 = fmaf(w3, v3.y, o1); o2 = fmaf(w3, v3.z, o2); o3 = fmaf(w3, v3.w, o3);
            }
        } else {
            uint64_t bits = mask_at;
            while (bits != 0ULL) {
                const uint32_t s = uint32_t(__builtin_ctzll(bits));
                bits &= (bits - 1ULL);
                const float ws = ler_lane_f32(w, int(s));
                const float4 vs = *reinterpret_cast<const float4*>(base_o + uint64_t(s) * 256u);
                o0 = fmaf(ws, vs.x, o0);
                o1 = fmaf(ws, vs.y, o1);
                o2 = fmaf(ws, vs.z, o2);
                o3 = fmaf(ws, vs.w, o3);
            }
        }
    }

    auto aplicar_gate = [&](float o_val, uint16_t g_bf) -> uint16_t {
        const float a_bf = bf16_para_f32(f32_para_bf16_rne(o_val * inv_l));
        const float g_raw = bf16_para_f32(g_bf);
        const float sig = 1.0f / (1.0f + expf(-g_raw));
        return f32_para_bf16_rne(a_bf * sig);
    };
    const uint16_t r0 = aplicar_gate(o0, uint16_t(gate_u2.x));
    const uint16_t r1 = aplicar_gate(o1, uint16_t(gate_u2.x >> 16));
    const uint16_t r2 = aplicar_gate(o2, uint16_t(gate_u2.y));
    const uint16_t r3 = aplicar_gate(o3, uint16_t(gate_u2.y >> 16));
    *reinterpret_cast<uint2*>(gated_out + (uint64_t(q) * 16u + head) * 256u + d0) =
        make_uint2(uint32_t(r0) | (uint32_t(r1) << 16), uint32_t(r2) | (uint32_t(r3) << 16));
}

// =================================================================================================
// 4. MoE DECODE 100% GPU SEM `torch.bincount` + SPLIT-K×4 MFMA FP8 (`E=256, topk=8, H=2048, I=512`)
// =================================================================================================

// 4a. Roteamento Top-8 + Softmax + Agrupamento por expert + Construção de tarefas 100% PARALELO em 1 CTA!
//     Especializa a Fase 1 em função de `L` (`<TPG, BLOCK_DIM>` via `moe_rotear_fase1_tpg<TPG>`):
//     - `L <= 4`:  `TPG = 64, BLOCK_DIM = 256`  (4 waves, 1 wave64 inteira/token, `chaves[4]`, árvore DPP);
//     - `5..8`:    `TPG = 32, BLOCK_DIM = 256`  (4 waves, meia wave/token, `chaves[8]`, árvore DPP);
//     - `9..16`:   `TPG = 64, BLOCK_DIM = 1024` (16 waves, 64 threads/token, `chaves[4]` — 4× menos trabalho!);
//     - `17..32`:  `TPG = 32, BLOCK_DIM = 1024` (16 waves, 32 threads/token, `chaves[8]` — 4× menos trabalho!).
//     Na Fase 2, os `256` primeiros threads (`tid < 256`) executam exatamente o mesmo prefix-scan de 4 waves
//     com `__popc`/`__builtin_ctz`, mantendo todas as barreiras `__syncthreads()` fora de `if (tid < 256u)`.
//     Preserva desempate determinístico (menor índice vence, NaN vence finito), softmax FP32 em árvore DPP
//     (`xor1`, `xor2`, `half_mirror` — ordem de associação distinta da soma sequencial), `atomicOr(&lds_tok_mask[e], 1u << sg)`
//     (0 `atomicAdd`) e 0 spill de VGPR/SGPR.
//     Grid = (1), Block = 256 (`L <= 8`) ou 1024 (`9 <= L <= 32`).
// @llmdoc Fase 1 do roteador MoE Top-8 + Softmax FP32 100% DPP (`0 ds_bpermute`, `0 s_waitcnt`):
//         empacota `(chave_bf16_ord << 8) | (255 - idx)` em `uint32_t` bit-exato para `eh_melhor_topk_f32`,
//         reduz cada um dos 8 máximos em ~10 ciclos via `reduzir_max_u32_dpp<TPG>` e computa softmax 8× paralelo
//         via soma em árvore DPP (`xor1`, `xor2`, `half_mirror` — ordem de associação distinta da soma sequencial).
template <uint32_t TPG, bool GRAVAR_MASK = true, uint32_t L_CAP_LDS = kMaxLDec>
__device__ __forceinline__ void moe_rotear_fase1_tpg(
    const uint16_t* __restrict__ proj_gate,
    uint32_t* __restrict__ lds_tok_mask,
    int32_t (&lds_top_e)[L_CAP_LDS][8],
    float (&lds_top_w)[L_CAP_LDS][8],
    uint32_t tid,
    uint32_t L,
    uint32_t stride_proj
) {
    static_assert(TPG == 64u || TPG == 32u, "TPG must be 64 or 32");
    constexpr uint32_t ELEMS = 256u / TPG;
    constexpr uint32_t SHIFT = (TPG == 64u) ? 6u : 5u;
    constexpr uint32_t MASK_L = TPG - 1u;

    const uint32_t sg = tid >> SHIFT;   // índice do token na Fase 1
    const uint32_t lg = tid & MASK_L;   // lane dentro do sub-grupo de TPG threads
    if (sg >= L) return;

    const uint16_t* row = proj_gate + uint64_t(sg) * stride_proj;
    // Pré-carrega todos os `ELEMS` (`4` ou `8`) `uint16_t` em paralelo antes da conversão branchless (1 latência vs 8 em série!).
    uint16_t brutos[ELEMS];
    #pragma unroll
    for (uint32_t j = 0u; j < ELEMS; ++j) {
        const uint32_t idx = (j << SHIFT) | lg;
        brutos[j] = row[idx];
    }
    uint32_t chaves[ELEMS];
    #pragma unroll
    for (uint32_t j = 0u; j < ELEMS; ++j) {
        const uint32_t idx = (j << SHIFT) | lg;
        chaves[j] = bf16_para_chave_topk_u32(brutos[j], idx);
    }

    uint32_t minha_chave_top = 0u;
    uint32_t chave_top0 = 0u;

    if constexpr (GRAVAR_MASK) {
        // Onda 5B (0-ULP bit-exato): mantém (t1, t2) locais por lane e só re-varre `ELEMS` quando a
        // lane vencedora esgota `t2`; loop Top-8 100% ALU+DPP (0 LDS, 0 atomics no loop).
        uint32_t t1 = 0u, t2 = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < ELEMS; ++j) {
            const uint32_t c = chaves[j];
            const bool g1 = (c > t1);
            t2 = g1 ? t1 : ((c > t2) ? c : t2);
            t1 = g1 ? c : t1;
        }
        #pragma unroll 1
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t melhor = reduzir_max_u32_dpp<TPG>(t1);
            if (k == 0u) {
                chave_top0 = melhor;
            }
            if (lg == k) {
                minha_chave_top = melhor;
            }
            if (k + 1u < 8u) {
                const bool ganhei = (t1 == melhor);
                if (ganhei) {
                    t1 = t2;
                    t2 = 0u;
                }
                const bool precisa = ganhei && (t1 == 0u);
                if (__any(precisa)) {
                    if (precisa) {
                        uint32_t n1 = 0u, n2 = 0u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < ELEMS; ++j) {
                            const uint32_t c = (chaves[j] < melhor) ? chaves[j] : 0u;
                            const bool g1 = (c > n1);
                            n2 = g1 ? n1 : ((c > n2) ? c : n2);
                            n1 = g1 ? c : n1;
                        }
                        t1 = n1;
                        t2 = n2;
                    }
                }
            }
        }

        if (lg < 8u) {
            const uint32_t meu_e = 255u - (minha_chave_top & 0xffu);
            lds_top_e[sg][lg] = int32_t(meu_e);
            atomicOr(&lds_tok_mask[meu_e], 1u << sg);
        }
    } else {
        // Caminho desenrolado preservado intacto para `BLOCK_DIM == 256u` (sem regressão em `<32/64, 256u>`!).
        (void)lds_tok_mask;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint32_t melhor_loc = chaves[0];
            #pragma unroll
            for (uint32_t j = 1u; j < ELEMS; ++j) {
                melhor_loc = (chaves[j] > melhor_loc) ? chaves[j] : melhor_loc;
            }

            const uint32_t melhor = reduzir_max_u32_dpp<TPG>(melhor_loc);
            const uint32_t bi = 255u - (melhor & 0xffu);

            #pragma unroll
            for (uint32_t j = 0u; j < ELEMS; ++j) {
                chaves[j] = (chaves[j] == melhor) ? 0u : chaves[j];
            }
            if (k == 0u) {
                chave_top0 = melhor;
            }
            if (lg == k) {
                minha_chave_top = melhor;
                lds_top_e[sg][k] = int32_t(bi);
            }
        }
    }

    // Decodifica `max_top0` e `meu_top_v` 1 única vez fora do laço Top-8 (branchless!).
    const float max_top0 = chave_topk_u32_para_f32(chave_top0);
    const float meu_top_v = chave_topk_u32_para_f32(minha_chave_top);

    // Softmax FP32 8× paralelo nas lanes `0..7` via soma em árvore DPP (`xor1`, `xor2`, `half_mirror`, 0 `ds_bpermute`):
    // ordem de associação distinta da soma sequencial.
    const float ex = (lg < 8u) ? expf(meu_top_v - max_top0) : 0.0f;
    float soma = ex;
    soma += dpp_mover_f32<kDppXor1>(soma);
    soma += dpp_mover_f32<kDppXor2>(soma);
    soma += dpp_mover_f32<kDppMeioEspelho>(soma);
    if (lg < 8u) {
        lds_top_w[sg][lg] = ex * (1.0f / soma);
    }
}

// @llmdoc Localiza de forma vetorizada (`int4`) e 100% branchless o peso `lds_top_w[t][k]` associado a `meu_e`
//         (substituindo o laço com `break` divergente que emitia 8 `s_and_saveexec_b64` por iteração).
__device__ __forceinline__ float buscar_peso_expert_top8_lds(
    const int32_t* top_e_row,
    const float* top_w_row,
    int32_t meu_e
) {
    const int4 e0 = reinterpret_cast<const int4*>(top_e_row)[0];
    const int4 e1 = reinterpret_cast<const int4*>(top_e_row)[1];
    const uint32_t k_hit =
        ((e0.y == meu_e) ? 1u : 0u) |
        ((e0.z == meu_e) ? 2u : 0u) |
        ((e0.w == meu_e) ? 3u : 0u) |
        ((e1.x == meu_e) ? 4u : 0u) |
        ((e1.y == meu_e) ? 5u : 0u) |
        ((e1.z == meu_e) ? 6u : 0u) |
        ((e1.w == meu_e) ? 7u : 0u);
    return top_w_row[k_hit];
}

// 4b-ter. Macro-Kernel MoE FUSED heterogêneo (`rotear_agrupar` no CTA 0 || `shared_silu_mul + quant_a FP8` nos
//         CTAs `1..5*L` em paralelo nas outras 255 CUs da MI350X!).
//         Em `L <= 8` (`BLOCK_DIM == 256u`, Occupancy=4): CTA 0 usa apenas 2 `__syncthreads()`, 0 `atomicOr` em LDS,
//         softmax 8× paralelo, broadcast LDS `int4` de `lds_top_e` e fast-path `c == 1` sem re-varredura!
//         Em `9 <= L <= 32` (`BLOCK_DIM == 1024u`): usa `lds_tok_mask[256]` + `atomicOr` e 3 `__syncthreads()` raiz.
//         Elimina 44 lançamentos/passo de `shared_silu_e_quant_a` e corta o roteador de ~11,8 us para ~5-6 us!
// @llmdoc Macro-kernel MoE heterogêneo 1-launch: CTA 0 executa roteamento Top-8 (`moe_rotear_fase1_tpg<TPG>`) e
//         agrupamento de tarefas em blocos `<= 16`, enquanto os CTAs `1..5*L` executam em paralelo `shared_silu_mul`
//         e quantização `mixed_bf16 -> a_fp8` 1×128 OCP FP8 E4M3FN via `quantizar_par_fp8_1x128`. Em `L <= 8`
//         (`BLOCK_DIM=256`, Occupancy=4) usa 2 barreiras e zero `atomicOr` em LDS; em `9 <= L <= 32` (`BLOCK_DIM=1024`)
//         usa `lds_tok_mask[256]` + `atomicOr` com 3 barreiras no nível raiz do CTA 0.
template <uint32_t TPG, uint32_t BLOCK_DIM>
__global__ __launch_bounds__(BLOCK_DIM, (BLOCK_DIM == 256u) ? 4 : 1) void kernel_q4_moe_rotear_silu_quant_a(
    const uint16_t* __restrict__ proj_gate,
    int64_t* __restrict__ tok_ord_out,
    float* __restrict__ w_ord_out,
    int32_t* __restrict__ tarefas_e_out,
    int32_t* __restrict__ tarefas_m0_out,
    int32_t* __restrict__ tarefas_cnt_out,
    int32_t* __restrict__ n_tarefas_out,
    const uint16_t* __restrict__ sh_gu,
    uint16_t* __restrict__ sh_act_out,
    const uint16_t* __restrict__ mixed_bf16,
    uint8_t* __restrict__ a_fp8_out,
    float* __restrict__ sa_out,
    uint32_t L,
    uint32_t stride_proj,
    uint32_t stride_shgu
) {
    static_assert(BLOCK_DIM == 256u || BLOCK_DIM == 1024u, "BLOCK_DIM must be 256 or 1024");
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));

    if (blockIdx.x == 0u) {
        const uint32_t lane = tid & 63u;
        constexpr bool USAR_MASK = (BLOCK_DIM == 1024u);
        constexpr uint32_t L_CAP_LDS = USAR_MASK ? kMaxLDec : 8u;

        __shared__ uint32_t lds_tok_mask[USAR_MASK ? 256u : 1u];
        __shared__ int32_t lds_m0[USAR_MASK ? 256u : 1u];
        __shared__ alignas(16) int32_t lds_top_e[L_CAP_LDS][8];
        __shared__ float lds_top_w[L_CAP_LDS][8];
        __shared__ int32_t lds_wave_c[4];
        __shared__ int32_t lds_wave_t[4];

        if constexpr (USAR_MASK) {
            if (wave_s < 4u) {
                lds_tok_mask[tid] = 0u;
            }
            __syncthreads();
        }

        moe_rotear_fase1_tpg<TPG, USAR_MASK, L_CAP_LDS>(
            proj_gate, lds_tok_mask, lds_top_e, lds_top_w, tid, L, stride_proj
        );
        __syncthreads();

        uint32_t mask = 0u;
        uint32_t t_first = 0u;
        float w_first = 0.0f;
        int32_t c = 0;
        int32_t n_blks = 0;
        int32_t sc = 0;
        int32_t st = 0;

        if (wave_s < 4u) {
            if constexpr (USAR_MASK) {
                mask = lds_tok_mask[tid];
            } else {
                const int32_t meu_e = int32_t(tid);
                for (uint32_t t = 0u; t < L; ++t) {
                    const int4 e0 = reinterpret_cast<const int4*>(lds_top_e[t])[0];
                    const int4 e1 = reinterpret_cast<const int4*>(lds_top_e[t])[1];
                    const bool hit =
                        (e0.x == meu_e) || (e0.y == meu_e) || (e0.z == meu_e) || (e0.w == meu_e) ||
                        (e1.x == meu_e) || (e1.y == meu_e) || (e1.z == meu_e) || (e1.w == meu_e);
                    if (hit) {
                        const uint32_t k_hit =
                            ((e0.y == meu_e) ? 1u : 0u) |
                            ((e0.z == meu_e) ? 2u : 0u) |
                            ((e0.w == meu_e) ? 3u : 0u) |
                            ((e1.x == meu_e) ? 4u : 0u) |
                            ((e1.y == meu_e) ? 5u : 0u) |
                            ((e1.z == meu_e) ? 6u : 0u) |
                            ((e1.w == meu_e) ? 7u : 0u);
                        mask |= (1u << t);
                        t_first = t;
                        w_first = lds_top_w[t][k_hit];
                    }
                }
            }
            c = int32_t(__popc(mask));
            n_blks = (c + 15) >> 4;

            sc = varredura_inclusiva_wave64_i32(c, lane);
            st = varredura_inclusiva_wave64_i32(n_blks, lane);
            if (lane == 63u) {
                lds_wave_c[wave_s] = sc;
                lds_wave_t[wave_s] = st;
            }
        }
        __syncthreads();

        if (wave_s < 4u) {
            int32_t off_c = 0, off_t = 0;
            if (wave_s >= 1u) { off_c += lds_wave_c[0]; off_t += lds_wave_t[0]; }
            if (wave_s >= 2u) { off_c += lds_wave_c[1]; off_t += lds_wave_t[1]; }
            if (wave_s >= 3u) { off_c += lds_wave_c[2]; off_t += lds_wave_t[2]; }

            const int32_t m0 = (sc + off_c) - c;
            const int32_t tidx = (st + off_t) - n_blks;
            if constexpr (USAR_MASK) {
                lds_m0[tid] = m0;
            } else {
                (void)lds_m0;
            }

            if (wave_s == 3u && lane == 63u) {
                *n_tarefas_out = tidx + n_blks;
            }

            if (c > 0) {
                const int32_t meu_e = int32_t(tid);
                if constexpr (!USAR_MASK) {
                    tarefas_e_out[tidx] = meu_e;
                    tarefas_m0_out[tidx] = m0;
                    tarefas_cnt_out[tidx] = c;
                    if (c == 1) {
                        tok_ord_out[m0] = int64_t(t_first);
                        w_ord_out[m0] = w_first;
                    } else {
                        int32_t pos = m0;
                        while (mask != 0u) {
                            const uint32_t t = uint32_t(__builtin_ctz(mask));
                            mask &= (mask - 1u);
                            tok_ord_out[pos] = int64_t(t);
                            w_ord_out[pos] = buscar_peso_expert_top8_lds(lds_top_e[t], lds_top_w[t], meu_e);
                            ++pos;
                        }
                    }
                } else {
                    const int32_t cnt0 = (c < 16) ? c : 16;
                    tarefas_e_out[tidx] = meu_e;
                    tarefas_m0_out[tidx] = m0;
                    tarefas_cnt_out[tidx] = cnt0;
                    if (c > 16) {
                        tarefas_e_out[tidx + 1] = meu_e;
                        tarefas_m0_out[tidx + 1] = m0 + 16;
                        tarefas_cnt_out[tidx + 1] = c - 16;
                    }
                }
            }
        }
        if constexpr (USAR_MASK) {
            __syncthreads();
            // Ciclo 6B (vencedor puro em `BLOCK_DIM == 1024u`): scatter O(1) 100% paralelo nas `L * 8 <= 256` threads!
            const uint32_t total_rotas = L << 3;
            if (tid < total_rotas) {
                const uint32_t t = tid >> 3;
                const uint32_t k = tid & 7u;
                const uint32_t eid = uint32_t(lds_top_e[t][k]);
                const uint32_t mask_e = lds_tok_mask[eid];
                const uint32_t rank = uint32_t(__popc(mask_e & ((1u << t) - 1u)));
                const int32_t pos = lds_m0[eid] + int32_t(rank);
                tok_ord_out[pos] = int64_t(t);
                w_ord_out[pos] = lds_top_w[t][k];
            }
        }
        return;
    }

    // CTAs `1..5*L`: executam `shared_silu_mul` + `quant_a 1×128 FP8` em paralelo nas outras CUs!
    if (wave_s >= 4u) return;
    const uint32_t bid = blockIdx.x - 1u;
    if (bid < L) {
        const uint16_t* row = sh_gu + uint64_t(bid) * stride_shgu;
        uint16_t* dst = sh_act_out + uint64_t(bid) * 512u;
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t d = tid + j * 256u;
            const float g = bf16_para_f32(row[d]);
            const float u = bf16_para_f32(row[512u + d]);
            const float s = g * (1.0f / (1.0f + expf(-g)));
            dst[d] = f32_para_bf16_rne(s * u);
        }
        return;
    }

    const uint32_t idx = bid - L;
    const uint32_t tok = idx >> 2;
    if (tok >= L) return;
    const uint32_t grp4 = idx & 3u;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t kb = grp4 * 4u + wave;

    const uint16_t* src = mixed_bf16 + uint64_t(tok) * 2048u + uint64_t(kb) * 128u;
    const float x0 = bf16_para_f32(src[lane]);
    const float x1 = bf16_para_f32(src[lane + 64u]);

    uint8_t* dst = a_fp8_out + uint64_t(tok) * 2048u + uint64_t(kb) * 128u;
    quantizar_par_fp8_1x128(
        x0, x1, lane, &sa_out[uint64_t(tok) * 16u + kb], &dst[lane], &dst[lane + 64u]
    );
}

// 4c. Shared expert `saida_acc = sh_down * sigmoid(shared_logit)` em FP32 (`stride_proj` = 257 ou 1281). Grid = (L), Block = 256.
__global__ __launch_bounds__(256, 4) void kernel_q4_moe_shared_sigmoid_mul_f32(
    const uint16_t* __restrict__ sh_down,
    const uint16_t* __restrict__ proj_gate,
    float* __restrict__ saida_acc_out,
    uint32_t L,
    uint32_t stride_proj
) {
    const uint32_t t = blockIdx.x;
    if (t >= L) return;
    const uint32_t tid = threadIdx.x;
    const float sg = 1.0f / (1.0f + expf(-bf16_para_f32(proj_gate[uint64_t(t) * stride_proj + 256u])));
    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(sh_down + uint64_t(t) * 2048u);
    float* dst = saida_acc_out + uint64_t(t) * 2048u;

    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t c = tid + i * 256u;
        const uint32_t ps = s_u32[c];
        dst[c * 2u + 0u] = bf16_para_f32(uint16_t(ps)) * sg;
        dst[c * 2u + 1u] = bf16_para_f32(uint16_t(ps >> 16)) * sg;
    }
}

// 4d-sk4. MoE Decode Gate+Up+SiLU+Quant FP8 Split-K=4 v22 (`Block = 512`, `32 < max_blocos <= 256` -> `L = 5..32`, `B = 2..8`!).
//         2×Split-N × 4×Split-K (8 waves/CTA, 2 CTAs/CU = 16 waves/CU):
//         - Swizzle bijetivo de grade `swizzle_xcd8_linear` sobre `total_ativos = n_tar * 4` agrupando os 4 `g_i = 0..3`
//           de cada tarefa e blocos consecutivos do mesmo expert na mesma L2/XCD (4 MiB/XCD);
//         - `wave_s = readfirstlane(tid >> 6)` -> `w_n`, `w_k`, ponteiros base de `w13` e `sw_g`/`sw_u` em SGPR/SMEM
//           (`s_load_dwordx4` fora do laço K, eliminando ~24 VGPRs de endereçamento e ~384 insts VALU);
//         - Prólogo único: 1 load `tok_ord` (`ra_tok`) + 1 `float4` `sa_in` fora do laço K + broadcast `__shfl` (elimina
//           4/5 dos loads de `tok_ord` e 15/16 dos loads de `sa_in`!);
//         - Pipeline de acumuladores atrasado (`acc_g[tn]` após MFMAs de `pu`, `acc_u[tn-1]` após MFMAs de `pg`),
//           eliminando `s_nop 6` entre MFMA e `v_fmac_f32`; `16.384 B` LDS, `<= 128 VGPRs`, 0 spill.
// @llmdoc Wave 7B (v22) MoE Gate+Up `B=8`: `swizzle_xcd8_linear`, `wave_s` SGPR (`readfirstlane`), `sa_in`/`sw` em
//         `float4` fora do laço K + `__shfl`, pipeline MFMA/FMA sem `s_nop 6`, preservando `16.384 B` LDS, 0 spill e paridade exata.
//         Usa mapeamento contíguo `kb_idx = (w_k << 2) + it` — ordens de associação FP32 distintas conforme `max_blocos`
//         (`sk16`/`sk4`/`4d`), sem equivalência bit a bit entre lotes.
// @llmdoc CDNA4 (`gfx950`) Qwen4 MoE `B=8` `gate_up_sk4_fp8`: MFMA nativa `mfma_f32_16x16x128_fp8_cdna4` (`4x` throughput,
//         `0 ds_swizzle`) + `2 × carregar_u4_nt` 128-bit em `off_w13_lane + {0, 256}` (1024 B/wave coalescidos),
//         `float4 sa_v[4]` no prólogo (0 `ds_bpermute` e 0 loads `sa_in` no laço K), `fa` como `2 × uint4` com `L2-before-NT`,
//         pipeline VMEM entre `tn = 0..3` e epílogo LDS `float2` 0-conflito + `global_store_short` (`<= 128 VGPRs`, `Occ=2`, 0 spill).
__global__ __launch_bounds__(512, 2) void kernel_q4_moe_decode_gate_up_sk4_fp8(
    const uint8_t* __restrict__ a_in_fp8,
    const float* __restrict__ sa_in,
    const int64_t* __restrict__ tok_ord,
    const uint8_t* __restrict__ w13_banco,
    const float* __restrict__ s13_banco,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    uint8_t* __restrict__ inter_fp8,
    float* __restrict__ s_inter
) {
    constexpr uint32_t K = 2048u;
    constexpr uint32_t I_MOE = 512u;
    constexpr uint32_t N_W13 = 1024u;
    constexpr uint32_t NK = 16u;
    constexpr uint32_t NI = 4u;
    constexpr uint32_t K_BLKS = 64u;
    constexpr uint64_t kStrideNbW13 = uint64_t(K_BLKS) * 512u;

    const int32_t n_tar = *n_tarefas_ptr;
    if (n_tar <= 0) return;
    const uint32_t n_lim = (uint32_t(n_tar) < gridDim.y) ? uint32_t(n_tar) : gridDim.y;
    const uint32_t total_ativos = n_lim * NI;
    const uint32_t wg_id = blockIdx.y * NI + blockIdx.x;
    if (wg_id >= total_ativos) return;

    const uint32_t linear_swz = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = linear_swz >> 2;
    const uint32_t g_i = linear_swz & 3u;  // 0..3

    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);  // 1..16
    if (cnt_blk == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 -> SGPR!
    const uint32_t w_n = wave_s >> 2;     // 0..1 -> 64 colunas (4 tiles N de 16)
    const uint32_t w_k = wave_s & 3u;     // 0..3 -> Split-K=4 (4 blocos K contíguos de 128 cada)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;     // 0..3
    const uint32_t off16 = lane & 15u;    // 0..15

    const uint32_t kb0_idx = w_k << 2;
    const uint32_t nb_g_base = g_i * 8u + w_n * 4u;
    const uint8_t* w13_e = w13_banco + uint64_t(eid) * (uint64_t(N_W13) * K);
    const uint8_t* w13_g_base = w13_e + uint64_t(nb_g_base) * kStrideNbW13 + uint64_t(kb0_idx) * 2048u;
    const uint8_t* w13_u_base = w13_g_base + uint64_t(32u) * kStrideNbW13;
    const uint32_t off_w13_lane = grupo * 512u + off16 * 16u;

    auto carregar_bloco_w13_u4_nt = [&](const uint8_t* tile_base, uint4 (&dst)[2]) {
        const PtrGlobalConst<uint8_t> base_s = ptr_para_sgpr_u8(tile_base);
        dst[0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 0u));
        dst[1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 256u));
    };

    const float* s13_e = s13_banco + uint64_t(eid) * (uint64_t(2u * NI) * NK);
    const float* sw_g_ptr = s13_e + uint64_t(g_i) * NK + kb0_idx;
    const float* sw_u_ptr = s13_e + uint64_t(NI + g_i) * NK + kb0_idx;

    // Prólogo 100% branchless: dispara `tok_ord`, `sa_in` (`float4`) e `fa` (`it = 0`, 2× `uint4`) em 1 rajada L2 paralela ANTES de `w13` NT!
    const bool ra_ok = (off16 < cnt_blk);
    const uint32_t ra_loc = ra_ok ? off16 : 0u;
    uint32_t ra_tok = 0u;
    ra_tok = uint32_t(tok_ord[m0_blk + ra_loc]);

    const uint32_t row_base = 4u * grupo;
    uint32_t sa_tok[4];
    uint32_t row_ok_mask = 0u;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t rl = row_base + reg;
        const bool ok = (rl < cnt_blk);
        if (ok) row_ok_mask |= (1u << reg);
        const uint32_t r_safe = ok ? rl : 0u;
        sa_tok[reg] = uint32_t(tok_ord[m0_blk + r_safe]);
    }

    const float* sa_w = sa_in + kb0_idx;
    float4 sa_raw[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        sa_raw[reg] = *reinterpret_cast<const float4*>(sa_w + uint64_t(sa_tok[reg]) * NK);
    }

    const uint8_t* a_tok_base = a_in_fp8 + uint64_t(ra_tok) * K + uint64_t(kb0_idx) * 128u + uint64_t(grupo) * 32u;
    const uint4 fa0_r = *reinterpret_cast<const uint4*>(a_tok_base + 0u);
    const uint4 fa1_r = *reinterpret_cast<const uint4*>(a_tok_base + 16u);
    asm volatile("" ::: "memory");

    uint4 fg[2];
    uint4 fu[2];
    carregar_bloco_w13_u4_nt(w13_g_base, fg);

    float4 sa_v[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const bool ok = (row_ok_mask & (1u << reg)) != 0u;
        sa_v[reg] = ok ? sa_raw[reg] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 fa[2] = {
        ra_ok ? fa0_r : zero_u4,
        ra_ok ? fa1_r : zero_u4,
    };

    F32x4 acc_g[4];
    F32x4 acc_u[4];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
        acc_g[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint8_t* w13_g_it = w13_g_base;
    const uint8_t* w13_u_it = w13_u_base;

    #pragma unroll 1
    for (uint32_t it = 0u; it < 4u; ++it) {
        const float sw_g = sw_g_ptr[it];
        const float sw_u = sw_u_ptr[it];
        float sg[4];
        float su[4];
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const float sa_it = sa_v[reg].x;
            sa_v[reg] = make_float4(sa_v[reg].y, sa_v[reg].z, sa_v[reg].w, 0.0f);
            sg[reg] = sa_it * sw_g;
            su[reg] = sa_it * sw_u;
        }

        uint4 fa_nxt_raw[2] = {zero_u4, zero_u4};

        // CDNA4 (`gfx950`): 1× `mfma_f32_16x16x128_fp8_cdna4` por tile (`4x` throughput, `0 ds_swizzle`) com prefetch VMEM `fu`/`fg`.
        #pragma unroll
        for (uint32_t tn = 0u; tn < 4u; ++tn) {
            carregar_bloco_w13_u4_nt(w13_u_it + uint64_t(tn) * kStrideNbW13, fu);

            const F32x4 pg = mfma_f32_16x16x128_fp8_cdna4(
                fa[0], fa[1], fg[0], fg[1], F32x4{0.0f, 0.0f, 0.0f, 0.0f}
            );
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_g[tn][reg] = fmaf(pg[reg], sg[reg], acc_g[tn][reg]);
            }

            if (tn + 1u < 4u) {
                carregar_bloco_w13_u4_nt(w13_g_it + uint64_t(tn + 1u) * kStrideNbW13, fg);
            } else if (it + 1u < 4u) {
                const uint8_t* a_ptr = a_tok_base + uint64_t(it + 1u) * 128u;
                fa_nxt_raw[0] = *reinterpret_cast<const uint4*>(a_ptr + 0u);
                fa_nxt_raw[1] = *reinterpret_cast<const uint4*>(a_ptr + 16u);
                asm volatile("" ::: "memory");
                carregar_bloco_w13_u4_nt(w13_g_it + 2048u, fg);
            }

            const F32x4 pu = mfma_f32_16x16x128_fp8_cdna4(
                fa[0], fa[1], fu[0], fu[1], F32x4{0.0f, 0.0f, 0.0f, 0.0f}
            );
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_u[tn][reg] = fmaf(pu[reg], su[reg], acc_u[tn][reg]);
            }
            asm volatile("" ::: "memory");
        }
        if (it + 1u < 4u) {
            fa[0] = ra_ok ? fa_nxt_raw[0] : zero_u4;
            fa[1] = ra_ok ? fa_nxt_raw[1] : zero_u4;
        }
        w13_g_it += 2048u;
        w13_u_it += 2048u;
    }

    // Redução Split-K=4 em exatamente 16.384 B LDS (`4 × 4 × 128 × 2`) + leitura `float2` 0-conflito + helper única FP8!
    __shared__ float lds_g[4][4][128];
    __shared__ float lds_u[4][4][128];

    const uint32_t n_grupos_r = (cnt_blk + 3u) >> 2;
    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (cnt_blk - r_base < 4u) ? (cnt_blk - r_base) : 4u;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 4u; ++tn) {
                const uint32_t col_loc = w_n * 64u + tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds_g[w_k][reg][col_loc] = acc_g[tn][reg];
                    lds_u[w_k][reg][col_loc] = acc_u[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave_s < n_linhas) {
            const uint32_t r_loc = wave_s;
            const float2 g_s0 = reinterpret_cast<const float2*>(lds_g[0][r_loc])[lane];
            const float2 g_s1 = reinterpret_cast<const float2*>(lds_g[1][r_loc])[lane];
            const float2 g_s2 = reinterpret_cast<const float2*>(lds_g[2][r_loc])[lane];
            const float2 g_s3 = reinterpret_cast<const float2*>(lds_g[3][r_loc])[lane];
            const float2 u_s0 = reinterpret_cast<const float2*>(lds_u[0][r_loc])[lane];
            const float2 u_s1 = reinterpret_cast<const float2*>(lds_u[1][r_loc])[lane];
            const float2 u_s2 = reinterpret_cast<const float2*>(lds_u[2][r_loc])[lane];
            const float2 u_s3 = reinterpret_cast<const float2*>(lds_u[3][r_loc])[lane];

            const float g0 = (g_s0.x + g_s1.x) + (g_s2.x + g_s3.x);
            const float g1 = (g_s0.y + g_s1.y) + (g_s2.y + g_s3.y);
            const float u0 = (u_s0.x + u_s1.x) + (u_s2.x + u_s3.x);
            const float u1 = (u_s0.y + u_s1.y) + (u_s2.y + u_s3.y);
            const float x0 = (g0 * (1.0f / (1.0f + expf(-g0)))) * u0;
            const float x1 = (g1 * (1.0f / (1.0f + expf(-g1)))) * u1;

            const uint32_t row_glob = m0_blk + r_base + r_loc;
            uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(
                inter_fp8 + uint64_t(row_glob) * I_MOE + uint64_t(g_i) * 128u
            );
            quantizar_par_fp8_1x128_u16(
                x0, x1, lane, &s_inter[uint64_t(row_glob) * NI + g_i], &dst_u16[lane]
            );
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 4d-bis2. MoE Decode Gate+Up+SiLU FP8 Split-N=16 × Split-K=8 para `L <= 8` (`B=1` MTP/Lookup T=8 e `B=2`, `max_blocos <= 64`):
//          `Grid = (16, max_blocos)` (`16` tiles de `N=32` colunas cobrindo `I_MOE=512` -> ~368 CTAs ativos em `B=1`
//          e até `1024` CTAs em `L=8` = 100% das 256 CUs!), `Block = 512` (`8` waves = `Split-K=8`, cada wave processa
//          `2` blocos `K=128` × `2` tiles `tn=0,1` 100% desenrolados com `carregar_ll_nt` ping-pong `fg`/`fu`, `tok_ord`
//          carregado 1× e loads `fa`/`sa` 100% branchless).
//          LDS = exatamente `8.192 B` (`lds_g[8][4][32]` + `lds_u[8][4][32]` -> `__launch_bounds__(512, 3)`, `Occ=3`, `<= 80 VGPRs`, 0 spill;
//          `n_grupos_r == 1` com 1 barreira `__syncthreads()` em `cnt_blk <= 4`, e `n_grupos_r <= 2` barreiras quando
//          `cnt_blk > 4` em `L <= 8`), redução determinística em árvore binária das 8 parciais K + IEEE
//          `SiLU(gate) * up`, gravando `inter_f32 [R, 512]` (`128 KiB` residente em L2 p/ `R <= 64`) para consumo
//          direto fundido ou epílogo 1×128 abaixo.
// @llmdoc Salto v17/v18/v21 MoE Decode Gate+Up FP8 `sn16_sk8` (`L <= 8`, `max_blocos <= 64`, padrão ON via
//         `QWEN4_MOE_SN16_SK8`): despachado por `mk_q4_moe_decode_gate_up_splitn8_indireto_fp8` em `L <= 8`
//         (`max_blocos <= 64`, cobrindo `B=1` MTP `L=4`, `B=1` Lookup `T=8` e `B=2` `L=8`), elevando ocupação de
//         CUs para 100% das 256 CUs com 8 KiB LDS, `<= 128 VGPRs`, 0 spill, `inter_f32` `128 KiB` em L2,
//         `n_grupos_r <= 2` barreiras quando `cnt_blk > 4` e redução FP32 determinística em árvore de 8 parciais K
//         (ordem distinta de `sk16`/`sk4`/`4d`).
__global__ __launch_bounds__(512, 3) void kernel_q4_moe_decode_gate_up_sn16_sk8_fp8(
    const uint8_t* __restrict__ a_in_fp8,
    const float* __restrict__ sa_in,
    const int64_t* __restrict__ tok_ord,
    const uint8_t* __restrict__ w13_banco,
    const float* __restrict__ s13_banco,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ inter_f32
) {
    constexpr uint32_t K = 2048u;
    constexpr uint32_t I_MOE = 512u;
    constexpr uint32_t N_W13 = 1024u;
    constexpr uint32_t NK = 16u;
    constexpr uint32_t NI = 4u;
    constexpr uint32_t K_BLKS = 64u;

    const int32_t tid_bloco = int32_t(blockIdx.y);
    if (tid_bloco >= *n_tarefas_ptr) return;

    const uint32_t sub_n = blockIdx.x;  // 0..15 -> 32 colunas N por CTA (2 tiles tn=0,1; ordem v24-BoB sem swizzle!)
    const uint32_t g_i = sub_n >> 2;    // 0..3 -> bloco de escala 128
    const uint32_t col_glob_base = sub_n * 32u;
    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);  // 1..16 (1..8 em L <= 8)
    if (cnt_blk == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 -> Split-K=8 (SGPR!)
    const uint32_t wave_s = wave;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3 -> sub-bloco K=32 em K=128
    const uint32_t off16 = lane & 15u;  // 0..15

    const uint32_t kb0 = wave * 2u;     // 0, 2, ..., 14 (SGPR!)
    const uint32_t kb1 = kb0 + 1u;      // 1, 3, ..., 15 (SGPR!)
    const uint32_t k_blk0 = kb0 * 4u;
    const uint32_t k_blk1 = kb1 * 4u;
    const uint8_t* w13_e = w13_banco + uint64_t(eid) * (uint64_t(N_W13) * K);
    const float* s13_e = s13_banco + uint64_t(eid) * (uint64_t(2u * NI) * NK);
    const uint32_t nb_g_base = sub_n * 2u;   // 0, 2, ..., 30
    const uint32_t nb_u_base = 32u + nb_g_base;
    const uint32_t off_w13_lane = grupo * 512u + off16 * 16u;

    auto carregar_bloco_w13_u4_nt = [&](uint32_t nb, uint32_t k_blk, uint4 (&dst)[2]) {
        const PtrGlobalConst<uint8_t> base_s = ptr_para_sgpr_u8(w13_e + (uint64_t(nb) * K_BLKS + k_blk) * 512u);
        dst[0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane));
        dst[1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(base_s + off_w13_lane + 256u));
    };

    // 1) Prólogo 100% branchless (Ciclo 6B vencedor puro: `Occ=2 -> Occ=3` <= 80 VGPRs, ZERO `saveexec` e ZERO `vmcnt(0)` entre `kb0`/`kb1`!).
    const bool ra_ok = (off16 < cnt_blk);
    const uint32_t ra_loc = ra_ok ? off16 : 0u;
    uint32_t ra_tok = 0u;
    ra_tok = uint32_t(tok_ord[m0_blk + ra_loc]);
    const uint32_t row_base = 4u * grupo;
    uint32_t sa_tok[4];
    uint32_t row_ok_mask = 0u;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t rl = row_base + reg;
        const bool ok = (rl < cnt_blk);
        if (ok) row_ok_mask |= (1u << reg);
        const uint32_t r_safe = ok ? rl : 0u;
        sa_tok[reg] = uint32_t(tok_ord[m0_blk + r_safe]);
    }

    // Os 8 tiles de peso não dependem de `tok_ord`: saem todos já, e a latência das cargas dependentes fica escondida.
    uint4 fw[8][2];  // [kb * 4 + tn * 2 + (0 = gate, 1 = up)]
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
        const uint32_t nb = ((t & 1u) ? nb_u_base : nb_g_base) + ((t >> 1) & 1u);
        carregar_bloco_w13_u4_nt(nb, (t & 4u) ? k_blk1 : k_blk0, fw[t]);
    }
    __builtin_amdgcn_sched_barrier(0);

    const float2 sw_g_p = *reinterpret_cast<const float2*>(s13_e + uint64_t(g_i) * NK + kb0);
    const float2 sw_u_p = *reinterpret_cast<const float2*>(s13_e + uint64_t(NI + g_i) * NK + kb0);

    const float* sa_w = sa_in + kb0;
    float2 sa_p[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        sa_p[reg] = *reinterpret_cast<const float2*>(sa_w + uint64_t(sa_tok[reg]) * NK);
    }

    const uint8_t* a_row_ptr0 = a_in_fp8 + uint64_t(ra_tok) * K + kb0 * 128u + grupo * 32u;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 fa_r[4];
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        fa_r[t] = *reinterpret_cast<const uint4*>(a_row_ptr0 + (t >> 1) * 128u + (t & 1u) * 16u);
    }
    uint4 fa[4];
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) fa[t] = ra_ok ? fa_r[t] : zero_u4;

    F32x4 acc_g[2];
    F32x4 acc_u[2];
    #pragma unroll
    for (uint32_t kb = 0u; kb < 2u; ++kb) {
        float sc_g[4];
        float sc_u[4];
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const bool ok = (row_ok_mask & (1u << reg)) != 0u;
            const float sa_kb = kb ? sa_p[reg].y : sa_p[reg].x;
            sc_g[reg] = ok ? (sa_kb * (kb ? sw_g_p.y : sw_g_p.x)) : 0.0f;
            sc_u[reg] = ok ? (sa_kb * (kb ? sw_u_p.y : sw_u_p.x)) : 0.0f;
        }
        #pragma unroll
        for (uint32_t tn = 0u; tn < 2u; ++tn) {
            const uint32_t t = kb * 4u + tn * 2u;
            const F32x4 pg = mfma_f32_16x16x128_fp8_cdna4(fa[kb * 2u], fa[kb * 2u + 1u], fw[t][0], fw[t][1], F32x4{0.0f, 0.0f, 0.0f, 0.0f});
            const F32x4 pu = mfma_f32_16x16x128_fp8_cdna4(fa[kb * 2u], fa[kb * 2u + 1u], fw[t + 1u][0], fw[t + 1u][1], F32x4{0.0f, 0.0f, 0.0f, 0.0f});
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                acc_g[tn][reg] = kb ? fmaf(pg[reg], sc_g[reg], acc_g[tn][reg]) : pg[reg] * sc_g[reg];
                acc_u[tn][reg] = kb ? fmaf(pu[reg], sc_u[reg], acc_u[tn][reg]) : pu[reg] * sc_u[reg];
            }
        }
    }

    // 7) Redução Split-K=8 em 8.192 B LDS (`8 × 4 × 32 × 2 × 4 B`, `__launch_bounds__(512, 3)`, `Occ=3`, 0 spill).
    __shared__ float lds_g[8][4][32];
    __shared__ float lds_u[8][4][32];

    const uint32_t n_grupos_r = (cnt_blk + 3u) >> 2;
    #pragma unroll 1
    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (cnt_blk - r_base < 4u) ? (cnt_blk - r_base) : 4u;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 2u; ++tn) {
                const uint32_t col_loc = tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds_g[wave_s][reg][col_loc] = acc_g[tn][reg];
                    lds_u[wave_s][reg][col_loc] = acc_u[tn][reg];
                }
            }
        }
        __syncthreads();

        if (tid < n_linhas * 32u) {
            const uint32_t r_loc = tid >> 5;
            const uint32_t c_loc = tid & 31u;
            const float gv =
                ((lds_g[0][r_loc][c_loc] + lds_g[1][r_loc][c_loc]) +
                 (lds_g[2][r_loc][c_loc] + lds_g[3][r_loc][c_loc])) +
                ((lds_g[4][r_loc][c_loc] + lds_g[5][r_loc][c_loc]) +
                 (lds_g[6][r_loc][c_loc] + lds_g[7][r_loc][c_loc]));
            const float uv =
                ((lds_u[0][r_loc][c_loc] + lds_u[1][r_loc][c_loc]) +
                 (lds_u[2][r_loc][c_loc] + lds_u[3][r_loc][c_loc])) +
                ((lds_u[4][r_loc][c_loc] + lds_u[5][r_loc][c_loc]) +
                 (lds_u[6][r_loc][c_loc] + lds_u[7][r_loc][c_loc]));
            const float xv = (gv * (1.0f / (1.0f + expf(-gv)))) * uv;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            inter_f32[uint64_t(row_glob) * I_MOE + col_glob_base + c_loc] = xv;
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 4d-ter. Epílogo de quantização 1×128 OCP FP8 E4M3FN (`±448`, `NaN -> 0x7Fu`) sobre `inter_f32 [R, 512]` residente em L2 (0 LDS, 0 spill).
//         Grid = (R), Block = 256 (4 waves64 = 4 blocos `g_i = 0..3` de 128 colunas; paridade bit-a-bit com 4d!).
__global__ __launch_bounds__(256, 4) void kernel_q4_moe_quant_inter_f32_para_fp8(
    const float* __restrict__ inter_f32,
    uint8_t* __restrict__ inter_fp8,
    float* __restrict__ s_inter,
    uint32_t R
) {
    const uint32_t row_glob = blockIdx.x;
    if (row_glob >= R) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t g_i = tid >> 6;     // 0..3
    const uint32_t lane = tid & 63u;   // 0..63

    const float* src = inter_f32 + uint64_t(row_glob) * 512u + uint64_t(g_i) * 128u;
    const float x0 = src[lane];
    const float x1 = src[lane + 64u];

    uint8_t* dst = inter_fp8 + uint64_t(row_glob) * 512u + uint64_t(g_i) * 128u;
    quantizar_par_fp8_1x128(
        x0, x1, lane,
        s_inter + uint64_t(row_glob) * 4u + g_i,
        dst + lane, dst + lane + 64u
    );
}

// 4e. MoE Decode Down FP8 Split-K×4 v22 determinístico (`cnt_blk <= 16`, ZERO K-loop e ZERO `atomicAdd`!).
// Grid = (16, max_blocos), Block = 256.
// - Swizzle bijetivo `swizzle_xcd8_linear` sobre `total_ativos = n_tar * 16` agrupando colunas `g_h = 0..15` da mesma
//   tarefa e blocos consecutivos do mesmo expert na L2/XCD (4 MiB/XCD -> alto reuso L2 de `inter_fp8`/`s_inter`/`w_ord`);
// - `wave_s = readfirstlane(tid >> 6)` -> `kb_idx`, `sw` SMEM, base `w2` SGPR e `w_tok` SMEM (sem `saveexec`!);
// - 1 único load `s_inter` (`s_ra`) junto com `fa[0..3]` + `__shfl` (elimina 3/4 dos loads de `s_inter`!);
// - Epílogo `reg`-externo / `tn`-interno (elimina 32 branches / ~137 instruções do v21!), `8.192 B` LDS (`Occ=4`), 0 spill.
// @llmdoc Frente F5 (Qwen4 MoE `B=8` `down_scatter_fp8`): upgrade de `carregar_ll_nt` 64-bit -> `carregar_u4_nt` 128-bit
//         + `desempacotar_par_w_fp8_swiz` (metade dos VMEM loads HBM3: `32 -> 16`), 0 `ds_bpermute` (leitura direta de `s_inter`
//         oculta em `tn = 7`), `if (ra_ok)` + `L2-before-NT`, epílogo LDS `float2` 0-conflito + `global_store_dwordx2` coalescido,
//         preservando `<= 64 VGPRs` (4 CTAs/CU = 16 waves/CU), `8.192 B` LDS `Occ=4`, 0 spill e paridade bit-exata.
__global__ __launch_bounds__(256, 4) void kernel_q4_moe_decode_down_scatter_fp8(
    const uint8_t* __restrict__ inter_fp8,
    const float* __restrict__ s_inter,
    const uint8_t* __restrict__ w2_banco,
    const float* __restrict__ s2_banco,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ parcial_rotas
) {
    constexpr uint32_t K = 512u;
    constexpr uint32_t N_W2 = 2048u;
    constexpr uint32_t NK = 4u;
    constexpr uint32_t NH = 16u;
    constexpr uint32_t K_BLKS = 16u;

    const int32_t n_tar = *n_tarefas_ptr;
    if (n_tar <= 0) return;
    const uint32_t n_lim = (uint32_t(n_tar) < gridDim.y) ? uint32_t(n_tar) : gridDim.y;
    const uint32_t total_ativos = n_lim * NH;
    const uint32_t wg_id = blockIdx.y * NH + blockIdx.x;
    if (wg_id >= total_ativos) return;

    const uint32_t linear_swz = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = linear_swz >> 4;
    const uint32_t g_h = linear_swz & 15u;  // 0..15

    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);  // 1..16
    if (cnt_blk == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3 == kb_idx (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    const uint32_t kb_idx = wave_s;
    const uint8_t* w2_e = w2_banco + uint64_t(eid) * (uint64_t(N_W2) * K);
    const float* s2_e = s2_banco + uint64_t(eid) * (uint64_t(NH) * NK);
    const uint32_t nb_base = g_h * 8u;
    constexpr uint64_t kStrideNbW2 = uint64_t(K_BLKS) * 512u;
    const uint8_t* w2_base0 = w2_e + uint64_t(nb_base) * kStrideNbW2 + uint64_t(kb_idx) * 2048u;
    const uint32_t off_w2_lane = grupo * 512u + off16 * 16u;

    // CDNA4 (`gfx950`): Prólogo branchless `fa` (2× `uint4`) + `sa_r` (L2-before-NT) + `mfma_f32_16x16x128_fp8_cdna4` (0 `ds_swizzle`).
    const bool ra_ok = (off16 < cnt_blk);
    const uint32_t ra_loc = ra_ok ? off16 : 0u;
    const uint8_t* inter_k = inter_fp8 + uint64_t(m0_blk) * K + uint64_t(kb_idx) * 128u;
    const uint8_t* a_ptr = inter_k + (ra_loc * K + grupo * 32u);
    const uint4 fa0_r = *reinterpret_cast<const uint4*>(a_ptr + 0u);
    const uint4 fa1_r = *reinterpret_cast<const uint4*>(a_ptr + 16u);

    const float sw = s2_e[uint64_t(g_h) * NK + kb_idx];
    const float* s_inter_k = s_inter + uint64_t(m0_blk) * NK + kb_idx;
    const uint32_t row_base = 4u * grupo;
    float sa_raw[4];
    uint32_t row_ok_mask = 0u;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t rl = row_base + reg;
        const bool ok = (rl < cnt_blk);
        if (ok) row_ok_mask |= (1u << reg);
        sa_raw[reg] = s_inter_k[(ok ? rl : 0u) * NK];
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" ::: "memory");

    // Os 8 tiles de peso saem juntos. A barreira de agendamento impede o compilador de afundar a carga até o uso.
    uint4 fw[8][2];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 8u; ++tn) {
        const PtrGlobalConst<uint8_t> b_s = ptr_para_sgpr_u8(w2_base0 + uint64_t(tn) * kStrideNbW2);
        fw[tn][0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(b_s + off_w2_lane + 0u));
        fw[tn][1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(b_s + off_w2_lane + 256u));
    }
    __builtin_amdgcn_sched_barrier(0);

    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4 fa[2] = {
        ra_ok ? fa0_r : zero_u4,
        ra_ok ? fa1_r : zero_u4,
    };
    float sa_sw[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        sa_sw[reg] = (((row_ok_mask & (1u << reg)) != 0u) ? sa_raw[reg] : 0.0f) * sw;
    }

    F32x4 acc[8];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 8u; ++tn) {
        acc[tn] = mfma_f32_16x16x128_fp8_cdna4(fa[0], fa[1], fw[tn][0], fw[tn][1], F32x4{0.0f, 0.0f, 0.0f, 0.0f});
        __builtin_amdgcn_sched_barrier(0);
    }

    #pragma unroll
    for (uint32_t tn = 0u; tn < 8u; ++tn) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            acc[tn][reg] *= sa_sw[reg];
        }
    }

    __shared__ alignas(16) float lds_out[4][4][128];
    const uint32_t n0 = g_h * 128u;
    const uint32_t n_grupos_r = (cnt_blk + 3u) >> 2;

    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (cnt_blk - r_base < 4u) ? (cnt_blk - r_base) : 4u;
        const float w_tok = (wave_s < n_linhas) ? w_ord[m0_blk + r_base + wave_s] : 0.0f;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 8u; ++tn) {
                const uint32_t col_loc = tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds_out[wave_s][reg][col_loc] = acc[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave_s < n_linhas) {
            const uint32_t r_loc = wave_s;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            const float2 s0 = reinterpret_cast<const float2*>(lds_out[0][r_loc])[lane];
            const float2 s1 = reinterpret_cast<const float2*>(lds_out[1][r_loc])[lane];
            const float2 s2 = reinterpret_cast<const float2*>(lds_out[2][r_loc])[lane];
            const float2 s3 = reinterpret_cast<const float2*>(lds_out[3][r_loc])[lane];
            const float v0 = (s0.x + s1.x) + (s2.x + s3.x);
            const float v1 = (s0.y + s1.y) + (s2.y + s3.y);
            float2* dst_f2 = reinterpret_cast<float2*>(parcial_rotas + uint64_t(row_glob) * N_W2 + n0);
            dst_f2[lane] = make_float2(v0 * w_tok, v1 * w_tok);
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 4e-b. MoE Decode Down FP8 Split-K×4 `N_BLK = 64` CDNA4 (`gfx950`): `2 × carregar_u4_nt` 128-bit + `mfma_f32_16x16x128_fp8_cdna4`
//       (`4x` throughput, `0 ds_swizzle`), 0 `ds_bpermute`, `swizzle_xcd8_linear`, `wave_s` SGPR, double-buffer `fw_buf[2][2]`,
//       `<= 64 VGPRs`, `4 KiB` LDS `Occ=4`, 0 spill.
__global__ __launch_bounds__(256, 4) void kernel_q4_moe_decode_down_scatter_n64_fp8(
    const uint8_t* __restrict__ inter_fp8,
    const float* __restrict__ s_inter,
    const uint8_t* __restrict__ w2_banco,
    const float* __restrict__ s2_banco,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ parcial_rotas
) {
    constexpr uint32_t K = 512u;
    constexpr uint32_t N_W2 = 2048u;
    constexpr uint32_t NK = 4u;
    constexpr uint32_t NH = 16u;
    constexpr uint32_t NH64 = 32u;
    constexpr uint32_t K_BLKS = 16u;

    const int32_t n_tar = *n_tarefas_ptr;
    if (n_tar <= 0) return;
    const uint32_t n_lim = (uint32_t(n_tar) < gridDim.y) ? uint32_t(n_tar) : gridDim.y;
    const uint32_t total_ativos = n_lim * NH64;
    const uint32_t wg_id = blockIdx.y * NH64 + blockIdx.x;
    if (wg_id >= total_ativos) return;

    const uint32_t linear_swz = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = linear_swz >> 5;
    const uint32_t g_h = linear_swz & 31u;  // 0..31 -> 32 × 64 = 2048

    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);
    if (cnt_blk == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3 == kb_idx (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    const uint32_t kb_idx = wave_s;
    const uint8_t* w2_e = w2_banco + uint64_t(eid) * (uint64_t(N_W2) * K);
    const float* s2_e = s2_banco + uint64_t(eid) * (uint64_t(NH) * NK);
    const uint32_t nb_base = g_h * 4u;
    constexpr uint64_t kStrideNbW2 = uint64_t(K_BLKS) * 512u;
    const uint8_t* w2_base0 = w2_e + uint64_t(nb_base) * kStrideNbW2 + uint64_t(kb_idx) * 2048u;
    const uint32_t off_w2_lane = grupo * 512u + off16 * 16u;

    // Ordem HBM3-first preservada (`fw_buf[0]` 128-bit NT antes de `fa[2]`), 0 `ds_bpermute` e 0 `ds_swizzle`!
    uint4 fw_buf[2][2];
    {
        const PtrGlobalConst<uint8_t> b0_s = ptr_para_sgpr_u8(w2_base0);
        fw_buf[0][0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(b0_s + off_w2_lane + 0u));
        fw_buf[0][1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(b0_s + off_w2_lane + 256u));
    }

    const bool ra_ok = (off16 < cnt_blk);
    const uint8_t* inter_k = inter_fp8 + uint64_t(m0_blk) * K + uint64_t(kb_idx) * 128u;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 fa[2] = {zero_u4, zero_u4};
    if (ra_ok) {
        const uint8_t* a_ptr = inter_k + (off16 * K + grupo * 32u);
        fa[0] = *reinterpret_cast<const uint4*>(a_ptr + 0u);
        fa[1] = *reinterpret_cast<const uint4*>(a_ptr + 16u);
    }
    const float sw = s2_e[uint64_t(g_h >> 1) * NK + kb_idx];
    const float* s_inter_k = s_inter + uint64_t(m0_blk) * NK + kb_idx;
    const uint32_t row_base = 4u * grupo;
    float sa_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (row_base + 3u < cnt_blk) {
        sa_r[0] = s_inter_k[(row_base + 0u) * NK];
        sa_r[1] = s_inter_k[(row_base + 1u) * NK];
        sa_r[2] = s_inter_k[(row_base + 2u) * NK];
        sa_r[3] = s_inter_k[(row_base + 3u) * NK];
    } else if (row_base < cnt_blk) {
        sa_r[0] = s_inter_k[(row_base + 0u) * NK];
        if (row_base + 1u < cnt_blk) sa_r[1] = s_inter_k[(row_base + 1u) * NK];
        if (row_base + 2u < cnt_blk) sa_r[2] = s_inter_k[(row_base + 2u) * NK];
    }

    float sa_sw[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        sa_sw[reg] = sa_r[reg] * sw;
    }

    F32x4 acc[4];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
        const uint32_t cur = tn & 1u;
        const uint32_t nxt = cur ^ 1u;
        if (tn + 1u < 4u) {
            const PtrGlobalConst<uint8_t> bn_s = ptr_para_sgpr_u8(w2_base0 + uint64_t(tn + 1u) * kStrideNbW2);
            fw_buf[nxt][0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(bn_s + off_w2_lane + 0u));
            fw_buf[nxt][1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(bn_s + off_w2_lane + 256u));
        }
        const F32x4 p0 = mfma_f32_16x16x128_fp8_cdna4(
            fa[0], fa[1], fw_buf[cur][0], fw_buf[cur][1], F32x4{0.0f, 0.0f, 0.0f, 0.0f}
        );
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            acc[tn][reg] = p0[reg] * sa_sw[reg];
        }
    }

    __shared__ float lds_out[4][4][64];
    const uint32_t n0 = g_h * 64u;
    const uint32_t n_grupos_r = (cnt_blk + 3u) >> 2;

    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (cnt_blk - r_base < 4u) ? (cnt_blk - r_base) : 4u;
        const float w_tok = (wave_s < n_linhas) ? w_ord[m0_blk + r_base + wave_s] : 0.0f;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 4u; ++tn) {
                const uint32_t col_loc = tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds_out[wave_s][reg][col_loc] = acc[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave_s < n_linhas) {
            const uint32_t r_loc = wave_s;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            const float v0 = (lds_out[0][r_loc][lane] + lds_out[1][r_loc][lane]) +
                             (lds_out[2][r_loc][lane] + lds_out[3][r_loc][lane]);
            parcial_rotas[uint64_t(row_glob) * N_W2 + n0 + lane] = v0 * w_tok;
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 4e-c. MoE Decode Down FP8 Split-K×4 de `16 * NT` colunas por CTA com quantização 1×128 FP8 fundida no prólogo sobre `inter_f32`
//       residente em L2 (Frente F5): upgrade para `carregar_u4_nt` 128-bit + `desempacotar_par_w_fp8_swiz`,
//       `wave_s` SGPR e escrita LDS linear sem branches por `reg` (`Occ=4`, 0 spill).
// `NT = 4` até 64 tarefas; `NT = 8` acima disso, com metade dos CTAs. As somas são as mesmas nas duas larguras.
template <uint32_t NT>
__global__ __launch_bounds__(256, 4) void kernel_q4_moe_decode_down_scatter_f32_fp8(
    const float* __restrict__ inter_f32,
    const uint8_t* __restrict__ w2_banco,
    const float* __restrict__ s2_banco,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ parcial_rotas
) {
    constexpr uint32_t K = 512u;
    constexpr uint32_t N_W2 = 2048u;
    constexpr uint32_t NK = 4u;
    constexpr uint32_t NH = 16u;
    constexpr uint32_t K_BLKS = 16u;
    constexpr uint32_t COLUNAS = 16u * NT;

    const int32_t tid_bloco = int32_t(blockIdx.y);
    if (tid_bloco >= *n_tarefas_ptr) return;

    const uint32_t g_h = blockIdx.x;  // fatia de `COLUNAS` colunas
    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);
    if (cnt_blk == 0u) return;
    const uint32_t r_lim = (cnt_blk <= 16u) ? cnt_blk : 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3 == kb_idx (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    const uint32_t kb_idx = wave_s;
    const uint8_t* w2_e = w2_banco + uint64_t(eid) * (uint64_t(N_W2) * K);
    const float* s2_e = s2_banco + uint64_t(eid) * (uint64_t(NH) * NK);
    const uint32_t nb_base = g_h * NT;
    constexpr uint64_t kStrideNbW2 = uint64_t(K_BLKS) * 512u;
    const uint8_t* w2_base0 = w2_e + uint64_t(nb_base) * kStrideNbW2 + uint64_t(kb_idx) * 2048u;
    const uint32_t off_w2_lane = grupo * 512u + off16 * 16u;

    struct alignas(16) WaveLdsDownF32 {
        union {
            struct {
                alignas(16) uint8_t a[16][144];  // 144 B/linha = 16 B alinhado para `uint4` (`ds_read_b128`) e 0 conflito!
                float sa[16];
            } q;
            float out[4][COLUNAS];
        };
    };
    __shared__ WaveLdsDownF32 lds[4];

    // 1) CDNA4 (`gfx950`) L2-before-NT + `mfma_f32_16x16x128_fp8_cdna4` (0 `ds_swizzle`).
    uint4 fw_buf[2][2];
    const uint32_t kb = kb_idx * 128u;
    const float* src0 = inter_f32 + uint64_t(m0_blk) * K + kb;
    float x0 = src0[lane];
    float x1 = src0[lane + 64u];
    const float sw = s2_e[uint64_t(g_h / (8u / NT)) * NK + kb_idx];
    #pragma unroll 1
    for (uint32_t r = 0u; r < r_lim; ++r) {
        float nx0 = 0.0f;
        float nx1 = 0.0f;
        if (r + 1u < r_lim) {
            const float* src_n = src0 + uint64_t(r + 1u) * K;
            nx0 = src_n[lane];
            nx1 = src_n[lane + 64u];
        } else {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("" ::: "memory");
            const PtrGlobalConst<uint8_t> b0_s = ptr_para_sgpr_u8(w2_base0);
            fw_buf[0][0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(b0_s + off_w2_lane + 0u));
            fw_buf[0][1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(b0_s + off_w2_lane + 256u));
            __builtin_amdgcn_sched_barrier(0);
        }
        quantizar_par_fp8_1x128(
            x0, x1, lane,
            &lds[wave_s].q.sa[r],
            &lds[wave_s].q.a[r][lane],
            &lds[wave_s].q.a[r][lane + 64u]
        );
        x0 = nx0;
        x1 = nx1;
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    const bool ra_ok = (off16 < r_lim);
    const uint32_t ra_loc = ra_ok ? off16 : 0u;
    const uint8_t* a_lds_ptr = &lds[wave_s].q.a[ra_loc][grupo * 32u];
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4 fa[2] = {
        ra_ok ? *reinterpret_cast<const uint4*>(a_lds_ptr + 0u) : zero_u4,
        ra_ok ? *reinterpret_cast<const uint4*>(a_lds_ptr + 16u) : zero_u4,
    };
    float sw_sa[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t row_loc = 4u * grupo + reg;
        const bool row_ok = (row_loc < r_lim);
        const uint32_t s_loc = row_ok ? row_loc : 0u;
        const float raw_sa = lds[wave_s].q.sa[s_loc];
        sw_sa[reg] = (row_ok ? raw_sa : 0.0f) * sw;
    }

    // 3) Núcleo CDNA4 MFMA FP8 16×16×128 (4x throughput, 0 `ds_swizzle`).
    F32x4 acc[NT];
    #pragma unroll
    for (uint32_t tn = 0u; tn < NT; ++tn) {
        const uint32_t cur = tn & 1u;
        const uint32_t nxt = cur ^ 1u;
        if (tn + 1u < NT) {
            const PtrGlobalConst<uint8_t> bn_s = ptr_para_sgpr_u8(w2_base0 + uint64_t(tn + 1u) * kStrideNbW2);
            fw_buf[nxt][0] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(bn_s + off_w2_lane + 0u));
            fw_buf[nxt][1] = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(bn_s + off_w2_lane + 256u));
        }
        const F32x4 p0 = mfma_f32_16x16x128_fp8_cdna4(fa[0], fa[1], fw_buf[cur][0], fw_buf[cur][1], F32x4{0.0f, 0.0f, 0.0f, 0.0f});
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            acc[tn][reg] = p0[reg] * sw_sa[reg];
        }
    }

    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    const uint32_t n0 = g_h * COLUNAS;
    const uint32_t n_grupos_r = (r_lim + 3u) >> 2;

    for (uint32_t gr = 0u; gr < n_grupos_r; ++gr) {
        const uint32_t r_base = gr * 4u;
        const uint32_t n_linhas = (r_lim - r_base < 4u) ? (r_lim - r_base) : 4u;
        const float w_tok = (wave_s < n_linhas) ? w_ord[m0_blk + r_base + wave_s] : 0.0f;
        if (grupo == gr) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < NT; ++tn) {
                const uint32_t col_loc = tn * 16u + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds[wave_s].out[reg][col_loc] = acc[tn][reg];
                }
            }
        }
        __syncthreads();

        if (wave_s < n_linhas) {
            const uint32_t r_loc = wave_s;
            const uint32_t row_glob = m0_blk + r_base + r_loc;
            #pragma unroll
            for (uint32_t c = lane; c < COLUNAS; c += 64u) {
                const float v0 = (lds[0].out[r_loc][c] + lds[1].out[r_loc][c]) +
                                 (lds[2].out[r_loc][c] + lds[3].out[r_loc][c]);
                parcial_rotas[uint64_t(row_glob) * N_W2 + n0 + c] = v0 * w_tok;
            }
        }
        if (gr + 1u < n_grupos_r) __syncthreads();
    }
}

// 4f. Redução determinística FP32 das rotas ordenadas por expert em `saida_acc[tok, n]` (`0 atomicAdd`, 0 spill).
// Grid = (8, L), Block = 256 -> cada thread soma as rotas do token em ordem estritamente crescente de `row_glob` (expert).
__global__ __launch_bounds__(256, 4) void kernel_q4_moe_decode_down_reduce_fp32(
    const int64_t* __restrict__ tok_ord,
    const float* __restrict__ parcial_rotas,
    float* __restrict__ saida_acc,
    uint32_t R,
    uint32_t L
) {
    const uint32_t tok = blockIdx.y;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t c = blockIdx.x * 256u + tid;

    constexpr uint32_t N_W2 = 2048u;
    __shared__ int32_t lds_tok[kMaxRDec];
    __shared__ uint32_t lds_rows[8];
    __shared__ uint32_t lds_n_rotas;

    if (tid < R) {
        lds_tok[tid] = int32_t(tok_ord[tid]);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t cnt = 0u;
        for (uint32_t r = 0u; r < R; ++r) {
            if (lds_tok[r] == int32_t(tok) && cnt < 8u) {
                lds_rows[cnt++] = r;
            }
        }
        lds_n_rotas = cnt;
    }
    __syncthreads();

    const uint32_t n_rotas = lds_n_rotas;
    float acc = saida_acc[uint64_t(tok) * N_W2 + c];
    for (uint32_t k = 0u; k < n_rotas; ++k) {
        acc += parcial_rotas[uint64_t(lds_rows[k]) * N_W2 + c];
    }
    saida_acc[uint64_t(tok) * N_W2 + c] = acc;
}

// 4g-a. Epílogo MoE 4-em-1 MFMA CDNA4 `16x16x32_bf16` Split-K=4 sem K-loop para `1 <= L <= 16` (`L_MAX = 8` ou `16`):
//       Grid = 256 (`N_BLK = 8`, `100%` das 256 CUs), Block = 256 (4 waves = 4 fatias exatas de `K = 512`, 0 K-loop!).
//       Busca paralela `__ballot` (16 threads/token -> 2..8 iterações), `ds_write_b128`/`ds_read_b128` XOR 0-conflito
//       (4 MFMAs CDNA4 `16x16x32` em vez de 8 `16x16x16`, branchless em `a_row`/`w_row`), 3 barreiras totais, prefetch
//       unrolled 8× em `parcial_rotas` e 4× em `x_hc`, `16,5 KiB` LDS (`<8u>`) / `24,8 KiB` LDS (`<16u>`), `Occ=2`,
//       redução fixa `0+1+2+3`, 0 `atomicAdd`, `<= 128` VGPRs, `0` AGPR, `0` spill.
// @llmdoc CDNA4 (`gfx950`) MoE epílogo `1<=L<=16`: 256 CTAs sem K-loop, MFMA `16x16x32_bf16_cdna4` (4 MFMAs/wave com
//         `ds_write_b128`/`ds_read_b128` XOR 0-conflito, `<= 1 ULP`), busca `__ballot`, prefetch 8×/4× e `0` spill.
template <uint32_t L_MAX>
__global__ __launch_bounds__(256, 2) void kernel_q4_moe_shared_down_reduce_hc_injetar_bf16(
    const uint16_t* __restrict__ sh_act,
    const uint16_t* __restrict__ w_sh_dn,
    const uint16_t* __restrict__ proj_gate,
    const int64_t* __restrict__ tok_ord,
    const float* __restrict__ parcial_rotas,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t stride_proj,
    uint32_t R,
    uint32_t L
) {
    static_assert(L_MAX == 8u || L_MAX == 16u, "L_MAX must be 8 or 16");

    const uint32_t c0 = blockIdx.x * 8u;
    if (c0 >= 2048u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3 == fatia K=128 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint8_t lds_tok[L_MAX * 8u];
    __shared__ uint16_t lds_rows[L_MAX][8];
    __shared__ uint8_t lds_n_rotas[L_MAX];
    __shared__ float lds_sg[L_MAX];
    __shared__ float lds_alpha[L_MAX][4];
    alignas(16) __shared__ union {
        struct {
            uint4 act[4][L_MAX][16];  // <8u>: 8 KiB; <16u>: 16 KiB (`ds_write_b128` XOR 0-conflito!)
            uint4 w[4][8][16];        // 8 KiB (`ds_write_b128` XOR 0-conflito!)
        } tiles;
        float red[4][L_MAX][8];
    } lds;

    // Salto v24 (Wave 9A): dispara loads L2 (`tok_ord`, `proj_gate`, `raw_inject`, `sh_act`) primeiro e
    // `w_sh_dn` via `carregar_u4_nt` (2 MiB, sem reuso entre CTAs) ANTES dos 5 `expf()` na wave 0!
    if (tid < R) {
        lds_tok[tid] = uint8_t(tok_ord[tid]);
    }
    uint16_t sg_raw_bf = 0u;
    uint16_t raw_inj_bf[4] = {0u, 0u, 0u, 0u};
    const bool fazer_exp = (wave_s == 0u && lane < L);
    if (fazer_exp) {
        sg_raw_bf = proj_gate[uint64_t(lane) * stride_proj + 256u];
        const uint16_t* raw_l = raw_inject + uint64_t(lane) * 4u;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) raw_inj_bf[r] = raw_l[r];
    }

    const uint32_t k_base = wave_s * 128u;
    const uint32_t row_sub = lane >> 4;  // 0..3
    const uint32_t col_u4 = lane & 15u;  // 0..15 (16 * 8 = 128 BF16)

    uint4 ra_buf[L_MAX >> 2];
    #pragma unroll
    for (uint32_t li = 0u; li < (L_MAX >> 2); ++li) {
        const uint32_t l = li * 4u + row_sub;
        if (l < L) {
            ra_buf[li] = reinterpret_cast<const uint4*>(
                sh_act + uint64_t(l) * 512u + k_base
            )[col_u4];
        } else {
            ra_buf[li] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    asm volatile("" ::: "memory");

    uint4 rw_buf[2];
    #pragma unroll
    for (uint32_t ri = 0u; ri < 2u; ++ri) {
        const uint32_t r_loc = ri * 4u + row_sub;
        rw_buf[ri] = carregar_u4_nt(
            reinterpret_cast<const uint4*>(w_sh_dn + uint64_t(c0 + r_loc) * 512u + k_base) + col_u4
        );
    }

    if (fazer_exp) {
        const float sg_raw = bf16_para_f32(sg_raw_bf);
        lds_sg[lane] = 1.0f / (1.0f + expf(-sg_raw));
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float rv = bf16_para_f32(
                f32_para_bf16_rne(bf16_para_f32(raw_inj_bf[r]) * 0.25f)
            );
            lds_alpha[lane][r] = 2.0f / (1.0f + expf(-rv));
        }
    }

    #pragma unroll
    for (uint32_t li = 0u; li < (L_MAX >> 2); ++li) {
        const uint32_t l = li * 4u + row_sub;
        lds.tiles.act[wave_s][l][col_u4 ^ (l & 7u)] = ra_buf[li];
    }
    #pragma unroll
    for (uint32_t ri = 0u; ri < 2u; ++ri) {
        const uint32_t r_loc = ri * 4u + row_sub;
        lds.tiles.w[wave_s][r_loc][col_u4 ^ r_loc] = rw_buf[ri];
    }
    __syncthreads();

    // 2. Busca paralela `__ballot` das 8 rotas em ordem estritamente crescente (16 threads/token -> 2..8 iters!).
    if (tid < L_MAX * 16u) {
        const uint32_t tok_loc = tid >> 4;
        const uint32_t sub = tid & 15u;
        const uint32_t sub_shift = lane & 48u;
        const bool tok_ativo = (tok_loc < L);
        uint32_t cnt = 0u;
        for (uint32_t base = 0u; base < R; base += 16u) {
            const uint32_t r_idx = base + sub;
            const bool hit = tok_ativo && (r_idx < R) && (uint32_t(lds_tok[r_idx]) == tok_loc);
            const uint32_t b = uint32_t((__ballot(hit) >> sub_shift) & 0xffffULL);
            if (hit) {
                const uint32_t pos = cnt + uint32_t(__popc(b & ((1u << sub) - 1u)));
                if (pos < 8u) lds_rows[tok_loc][pos] = uint16_t(r_idx);
            }
            cnt += uint32_t(__popc(b));
        }
        if (tok_ativo && sub == 0u) {
            lds_n_rotas[tok_loc] = uint8_t((cnt < 8u) ? cnt : 8u);
        }
    }

    // 3. CDNA4 (`gfx950`): 4 MFMAs `16x16x32_bf16_cdna4` sobre a fatia `K_TILE = 128` da wave (0 K-loop, 0 conflito XOR!).
    const uint32_t w_row = off16 & 7u;
    const uint32_t a_row = (L_MAX == 8u) ? w_row : off16;
    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t mk = 0u; mk < 4u; ++mk) {
        const uint32_t col_u4_m = (mk << 2) + grupo;
        const uint32_t u4_sw = col_u4_m ^ w_row;
        const uint4 b_w = lds.tiles.w[wave_s][w_row][u4_sw];
        const uint4 a_x = lds.tiles.act[wave_s][a_row][u4_sw];
        acc = mfma_f32_16x16x32_bf16_cdna4(a_x, b_w, acc);
    }
    __syncthreads();

    if (off16 < 8u && grupo < (L_MAX >> 2)) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (grupo << 2) + reg;
            lds.red[wave_s][l][off16] = acc[reg];
        }
    }
    __syncthreads();

    // 4. Redução Split-K=4 fixa `0+1+2+3` + prefetch 8× `parcial_rotas` + prefetch 4× `x_hc` + injeção HC in-place.
    if (tid < L * 8u) {
        const uint32_t l = tid >> 3;
        const uint32_t c_loc = tid & 7u;
        const uint32_t c = c0 + c_loc;

        const float sh_tot =
            lds.red[0][l][c_loc] + lds.red[1][l][c_loc] + lds.red[2][l][c_loc] + lds.red[3][l][c_loc];
        const float sh_bf = bf16_para_f32(f32_para_bf16_rne(sh_tot));
        float tot = sh_bf * lds_sg[l];

        const uint32_t n_rotas = uint32_t(lds_n_rotas[l]);
        if (n_rotas == 8u) {
            float pr[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                pr[k] = parcial_rotas[uint64_t(lds_rows[l][k]) * 2048u + c];
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                tot += pr[k];
            }
        } else {
            for (uint32_t k = 0u; k < n_rotas; ++k) {
                tot += parcial_rotas[uint64_t(lds_rows[l][k]) * 2048u + c];
            }
        }

        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        uint16_t* x_tok = x_hc + uint64_t(l) * 8192u + c;
        uint16_t x_raw[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_raw[r] = x_tok[uint64_t(r) * 2048u];
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_tok[uint64_t(r) * 2048u] = f32_para_bf16_rne(
                fmaf(out_bf, lds_alpha[l][r], bf16_para_f32(x_raw[r]))
            );
        }
    }
}

// 4g-b. Epílogo MoE 4-em-1 MFMA CDNA4 `16x16x32_bf16` Split-L (`dim3(128, 2)` = 256 CTAs -> `100%` das 256 CUs,
//       `Block = 1024` = 16 waves/CTA = 4 waves/SIMD!) para `17 <= L <= 32` (`B=8`):
//       - ZERO K-loop (`K=512` inteiro em `32 KiB` LDS + `ds_write_b128`/`ds_read_b128` XOR 0-conflito sem swap `>=8`)
//         e `lds_red` (`16 KiB`) fora da union (`48,8 KiB <= 160 KiB` -> apenas 2 `__syncthreads()` totais!);
//       - Apenas **1 única** `mfma_f32_16x16x32_bf16_cdna4` por wave (cortando MFMAs e `ds_read` pela metade!);
//       - `swizzle_xcd8_linear(wg_lin, 256u)` agrupa os 2 `l_ini` de cada `c0` no MESMO XCD (`w_sh_dn` 256 KiB/XCD L2);
//       - `lds_sg`/`lds_alpha` paralelos (1 `expf`/thread), busca `__ballot` full-wave64 (4 iters), redução fixa em
//         árvore de 16 waves, prefetch 8× `parcial_rotas` + 4× `x_hc`, 0 `atomicAdd`, `<= 128` VGPRs, `0` AGPR, `0` spill.
// @llmdoc CDNA4 (`gfx950`) MoE epílogo `17<=L<=32` (`B=8`): `Block=1024` (4 waves/SIMD), ZERO K-loop (`K=512`), 1 MFMA
//         `16x16x32_bf16_cdna4`/wave (`<= 1 ULP`), `lds_red` separado (`48,8 KiB` LDS, 2 barreiras totais), `0` spill.
__global__ __launch_bounds__(1024, 1) void kernel_q4_moe_shared_down_reduce_hc_injetar_splitl_bf16(
    const uint16_t* __restrict__ sh_act,
    const uint16_t* __restrict__ w_sh_dn,
    const uint16_t* __restrict__ proj_gate,
    const int64_t* __restrict__ tok_ord,
    const float* __restrict__ parcial_rotas,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t stride_proj,
    uint32_t R,
    uint32_t L
) {
    if (blockIdx.x >= 128u || blockIdx.y >= 2u) return;
    // Ordem linear real de despacho do hardware CDNA4 (X-fastest): `wg_lin = blockIdx.x + gridDim.x * blockIdx.y`,
    // garantindo `XCD = wg_lin & 7 == blockIdx.x & 7` e colocalizando os 2 `l_ini` de cada `c0` no mesmo XCD.
    const uint32_t wg_lin = blockIdx.x + gridDim.x * blockIdx.y;
    const uint32_t swz_lin = swizzle_xcd8_linear(wg_lin, 256u);
    const uint32_t c0 = (swz_lin >> 1) * 16u;
    const uint32_t l_ini = (swz_lin & 1u) * 16u;
    if (c0 >= 2048u || l_ini >= L) return;
    const uint32_t l_cnt = (L - l_ini < 16u) ? (L - l_ini) : 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint8_t lds_tok[kMaxRDec];
    __shared__ uint16_t lds_rows[16][8];
    __shared__ uint8_t lds_n_rotas[16];
    __shared__ float lds_sg[16];
    __shared__ float lds_alpha[16][4];
    alignas(16) __shared__ uint4 lds_act[16][64];     // 16 KiB (`K = 512` inteiro, `ds_write_b128` XOR 0-conflito!)
    alignas(16) __shared__ uint4 lds_w[16][64];       // 16 KiB (`K = 512` inteiro, `ds_write_b128` XOR 0-conflito!)
    __shared__ float lds_red[16][16][16];             // 16 KiB (FORA da union -> 48,8 KiB <= 160 KiB, 2 barreiras!)

    // 1. Loads L2 100% paralelos (`tok_ord`, `proj_gate`, `raw_inject`, `sh_act`) ANTES de `w_sh_dn`,
    //    eliminando os 3 `s_waitcnt vmcnt(0)` sequenciais do prólogo (`l_ini < L`, logo índice clamped é sempre in-bounds!).
    const uint32_t tok_safe = (tid < R) ? tid : 0u;
    const int64_t tok_raw = tok_ord[tok_safe];
    const bool calc_sg = (tid < l_cnt);
    const bool calc_alpha = (tid >= 16u && tid < 16u + l_cnt * 4u);
    const uint32_t sg_l = calc_sg ? (l_ini + tid) : l_ini;
    const uint16_t sg_bf = proj_gate[uint64_t(sg_l) * stride_proj + 256u];
    const uint32_t alpha_idx = calc_alpha ? (tid - 16u) : 0u;
    const uint16_t raw_bf = raw_inject[uint64_t(l_ini + (alpha_idx >> 2)) * 4u + (alpha_idx & 3u)];

    const uint32_t row_sub = wave_s;   // 0..15 (SGPR uniforme!)
    const uint32_t col_u4 = lane;      // 0..63 -> 512 BF16 = 1024 B coalescidos/wave!
    const uint32_t col_u4_sw = col_u4 ^ row_sub;

    const uint32_t a_l_safe = (row_sub < l_cnt) ? (l_ini + row_sub) : l_ini;
    const uint4 reg_a_raw = reinterpret_cast<const uint4*>(sh_act + uint64_t(a_l_safe) * 512u)[col_u4];
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" ::: "memory");

    const uint4 reg_w = reinterpret_cast<const uint4*>(w_sh_dn + uint64_t(c0 + row_sub) * 512u)[col_u4];
    __builtin_amdgcn_sched_barrier(0);

    if (tid < R) {
        lds_tok[tid] = uint8_t(tok_raw);
    }
    const uint4 reg_a = (row_sub < l_cnt) ? reg_a_raw : make_uint4(0u, 0u, 0u, 0u);

    // `expf()` 100% paralelo (1 único `expf`/thread em `tid < 80`, oculto atrás de `reg_w`!).
    if (calc_sg) {
        lds_sg[tid] = 1.0f / (1.0f + expf(-bf16_para_f32(sg_bf)));
    }
    if (calc_alpha) {
        const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_bf) * 0.25f));
        lds_alpha[alpha_idx >> 2][alpha_idx & 3u] = 2.0f / (1.0f + expf(-rv));
    }

    lds_act[row_sub][col_u4_sw] = reg_a;
    lds_w[row_sub][col_u4_sw] = reg_w;
    __syncthreads();  // Barreira #1: `lds_tok`, `lds_sg`, `lds_alpha`, `lds_act` e `lds_w` prontos!

    // 2. Busca paralela `__ballot` full-wave64 (1 wave64/token -> apenas 4 iterações desenroladas para `R <= 256`!).
    if (wave_s < l_cnt) {
        const uint32_t alvo = l_ini + wave_s;
        uint32_t cnt = 0u;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r_idx = it * 64u + lane;
            const bool hit = (r_idx < R) && (uint32_t(lds_tok[r_idx]) == alvo);
            const uint64_t b = __ballot(hit);
            if (hit) {
                const uint32_t pos = cnt + uint32_t(__popcll(b & ((1ULL << lane) - 1ULL)));
                if (pos < 8u) lds_rows[wave_s][pos] = uint16_t(r_idx);
            }
            cnt += uint32_t(__popcll(b));
        }
        if (lane == 0u) {
            lds_n_rotas[wave_s] = uint8_t((cnt < 8u) ? cnt : 8u);
        }
    }

    // 3. CDNA4 (`gfx950`): 1 única `mfma_f32_16x16x32_bf16_cdna4` sobre `K = 512` inteiro (Split-K = 16, 0 conflito XOR!).
    const uint32_t u4_sw = (wave_s * 4u + grupo) ^ off16;
    const uint4 b_w = lds_w[off16][u4_sw];
    const uint4 a_x = lds_act[off16][u4_sw];
    const F32x4 acc = mfma_f32_16x16x32_bf16_cdna4(a_x, b_w, F32x4{0.0f, 0.0f, 0.0f, 0.0f});

    // `lds_red` está FORA da union com `lds_act`/`lds_w`: ZERO barreira intermediária!
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l_loc = (grupo << 2) + reg;
        lds_red[wave_s][l_loc][off16] = acc[reg];
    }
    __syncthreads();  // Barreira #2 (última!): redução determinística 16 waves + `parcial_rotas` + injeção HC!

    if (tid < l_cnt * 16u) {
        const uint32_t l_loc = tid >> 4;
        const uint32_t c_loc = tid & 15u;
        const uint32_t c = c0 + c_loc;
        const uint32_t l_glob = l_ini + l_loc;

        float sh_tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            sh_tot += (lds_red[w + 0u][l_loc][c_loc] + lds_red[w + 1u][l_loc][c_loc]) +
                      (lds_red[w + 2u][l_loc][c_loc] + lds_red[w + 3u][l_loc][c_loc]);
        }
        const float sh_bf = bf16_para_f32(f32_para_bf16_rne(sh_tot));
        float tot = sh_bf * lds_sg[l_loc];

        const uint32_t n_rotas = uint32_t(lds_n_rotas[l_loc]);
        if (n_rotas == 8u) {
            float pr[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                pr[k] = parcial_rotas[uint64_t(lds_rows[l_loc][k]) * 2048u + c];
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                tot += pr[k];
            }
        } else {
            for (uint32_t k = 0u; k < n_rotas; ++k) {
                tot += parcial_rotas[uint64_t(lds_rows[l_loc][k]) * 2048u + c];
            }
        }

        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        uint16_t* x_tok = x_hc + uint64_t(l_glob) * 8192u + c;
        uint16_t x_raw[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_raw[r] = x_tok[uint64_t(r) * 2048u];
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_tok[uint64_t(r) * 2048u] = f32_para_bf16_rne(
                fmaf(out_bf, lds_alpha[l_loc][r], bf16_para_f32(x_raw[r]))
            );
        }
    }
}

// =================================================================================================
// 5. COMMIT E ROLLBACK EM LOTE DOS ESTADOS GDN (30 CAMADAS) + PLE (1 ÚNICO LANÇAMENTO!)
// =================================================================================================

// =================================================================================================
// 6. PROJEÇÃO DE SAÍDA + INJEÇÃO HC FUNDIDAS (`[2048, 4096]` + `hc_injetar`, 41 CAMADAS/PASSO!)
// =================================================================================================

// 6a. Caminho vetorizado `L = 1` (`Grid = 512`, `Block = 256` -> 1 wave64 por linha de saída `c = 0..2047`).
//     Zero LDS, zero `__syncthreads()`, leitura `carregar_u4_nt` 100% coalescida de `w_out` e injeção nos 4 ramos de `x_hc`.
__global__ __launch_bounds__(256, 4) void kernel_q4_out_proj_hc_injetar_l1_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_out,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t c = blockIdx.x * 4u + wave;
    if (c >= 2048u) return;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_in);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_out + uint64_t(c) * 4096u);

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t k_u4 = it * 64u + lane;
        acc = dot_u4_bf16_acc(x_u4[k_u4], carregar_u4_nt(w_u4 + k_u4), acc);
    }
    acc = reduzir_soma_wave64(acc);

    if (lane < 4u) {
        const float out_bf = bf16_para_f32(f32_para_bf16_rne(acc));
        const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_inject[lane]) * 0.25f));
        const float alpha = 2.0f / (1.0f + expf(-rv));
        const uint64_t off_r = uint64_t(lane) * 2048u + c;
        const float xv = bf16_para_f32(x_hc[off_r]);
        x_hc[off_r] = f32_para_bf16_rne(fmaf(out_bf, alpha, xv));
    }
}

// 6b-1. CDNA4 (`gfx950`) — `out_proj + hc_injetar` MFMA `16x16x32_bf16` Split-K=16 para `2 <= L <= 16` (`L_CAP = 4, 8, 16`):
//       `N_BLK = 8` -> `Grid = 256` (`100%` das 256 CUs inclusive em `B=1` `L=2..8`, eliminando o vale de `128` CTAs = `50%` CU!),
//       `Block = 1024` (16 waves = 4 waves/SIMD), `K_TILE = 1024` (4 tiles K com double-buffer `lds_x[2][L_CAP][128]`
//       + `lds_w[2][8][128]` + `lds_red[16][L_CAP][8]` fora da union -> **`50,06 / 68,13 / 104,25 KiB <= 160 KiB`**,
//       apenas **5 `__syncthreads()` totais** vs 9!), 100% de `w_out` (`w0..w3`) em voo NT no prólogo (0 load global de
//       `w_out` no K-loop!), 2 MFMAs CDNA4/tile, `swizzle_xcd8_linear(blockIdx.x, 256u)`, `0-ULP` bit-a-bit idêntico,
//       `<= 64` VGPRs, `0` AGPR e `0` spill!
// @llmdoc CDNA4 (`gfx950`) `out_proj + hc_injetar` `2<=L<=16`: `N_BLK=8` (`Grid=256` = 100% das 256 CUs), `K_TILE=1024`
//         double-buffer (`50,1/68,1/104,3 KiB <= 160 KiB`, 5 barreiras totais), `w0..w3` NT 100% no prólogo,
//         `mfma_f32_16x16x32_bf16_cdna4`, `0-ULP` bit-idêntico, `<= 64` VGPRs, `0` AGPR e `0` spill.
template <uint32_t L_CAP>
__global__ __launch_bounds__(1024, 1) void kernel_q4_out_proj_hc_injetar_mfma_sk16_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_out,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t L
) {
    static_assert(L_CAP == 4u || L_CAP == 8u || L_CAP == 16u, "L_CAP must be 4, 8 or 16");

    const uint32_t c_blk = swizzle_xcd8_linear(blockIdx.x, 256u);
    const uint32_t c0 = c_blk * 8u;
    if (c0 >= 2048u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ float lds_alpha[L_CAP][4];             //  64 / 128 / 256 B
    alignas(16) __shared__ uint4 lds_x[2][L_CAP][128];// 16 / 32 / 64 KiB (double-buffer K_TILE=1024, `ds_write_b128` XOR)
    alignas(16) __shared__ uint4 lds_w[2][8][128];    // 32 KiB (double-buffer K_TILE=1024, `ds_write_b128` XOR)
    __shared__ float lds_red[16][L_CAP][8];           //  2 /  4 /  8 KiB (FORA da union -> 5 barreiras totais!)

    const uint32_t col_x0_sw = lane ^ wave_s;
    const uint32_t col_x1_sw = (lane + 64u) ^ wave_s;
    const uint32_t w_row_wr = wave_s >> 1;            // 0..7 (SGPR!)
    const uint32_t w_half_wr = (wave_s & 1u) << 6;    // 0 ou 64 (SGPR!)
    const uint32_t w_col_wr_sw = (w_half_wr + lane) ^ w_row_wr;
    const uint32_t wave_u4_base = wave_s * 8u;
    const uint32_t w_row_rd = off16 & 7u;
    const uint32_t a_row_rd = (L_CAP == 4u) ? (off16 & 3u) : ((L_CAP == 8u) ? (off16 & 7u) : off16);

    const uint32_t l_lim = (L < L_CAP) ? L : L_CAP;
    const uint32_t l_safe = (wave_s < l_lim) ? wave_s : 0u;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(x_in + uint64_t(l_safe) * 4096u) + lane;
    const uint4* w_row_base = reinterpret_cast<const uint4*>(w_out + uint64_t(c0 + w_row_wr) * 4096u) + w_half_wr;
    const uint32_t lane_bytes = lane * 16u;

    // Prólogo L2-before-NT: `raw_inject` + tile 0 de `x_in` ANTES de disparar 100% de `w_out` (`w0..w3`) NT!
    const bool fazer_alpha = (tid < l_lim * 4u);
    const PtrGlobalConst<uint16_t> raw_s = reinterpret_cast<PtrGlobalConst<uint16_t>>(
        ptr_para_sgpr_u8(reinterpret_cast<const uint8_t*>(raw_inject))
    );
    const uint16_t raw_val = raw_s[fazer_alpha ? tid : 0u];
    uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rx1 = make_uint4(0u, 0u, 0u, 0u);
    if (wave_s < L_CAP) {
        rx0 = x_ptr[0u];
        rx1 = x_ptr[64u];
    }
    asm volatile("" ::: "memory");
    const PtrGlobalConst<uint8_t> w0_s = ptr_para_sgpr_u8(reinterpret_cast<const uint8_t*>(w_row_base));
    const uint4 w0 = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(w0_s + lane_bytes + 0u));
    const uint4 w1 = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(w0_s + lane_bytes + 2048u));
    const uint4 w2 = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(w0_s + lane_bytes + 4096u));
    const uint4 w3 = carregar_u4_nt(reinterpret_cast<PtrGlobalConst<uint4>>(w0_s + lane_bytes + 6144u));

    if (fazer_alpha) {
        const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_val) * 0.25f));
        lds_alpha[tid >> 2][tid & 3u] = 2.0f / (1.0f + expf(-rv));
    }

    if (wave_s < L_CAP) {
        lds_x[0][wave_s][col_x0_sw] = rx0;
        lds_x[0][wave_s][col_x1_sw] = rx1;
    }
    lds_w[0][w_row_wr][w_col_wr_sw] = w0;
    __syncthreads();  // Barreira #1: `lds_alpha` e buffer 0 prontos!

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    auto mfma_buf = [&](uint32_t buf) {
        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u4_m = wave_u4_base + (mk << 2) + grupo;
            const uint4 a_x = lds_x[buf][a_row_rd][col_u4_m ^ a_row_rd];
            const uint4 b_w = lds_w[buf][w_row_rd][col_u4_m ^ w_row_rd];
            acc = mfma_f32_16x16x32_bf16_cdna4(a_x, b_w, acc);
        }
    };

    auto passo_db = [&](uint32_t cur_buf, uint32_t nxt_buf, uint32_t x_u4_off, const uint4& w_nxt) {
        if (wave_s < L_CAP) {
            rx0 = x_ptr[x_u4_off + 0u];
            rx1 = x_ptr[x_u4_off + 64u];
        }
        mfma_buf(cur_buf);
        if (wave_s < L_CAP) {
            lds_x[nxt_buf][wave_s][col_x0_sw] = rx0;
            lds_x[nxt_buf][wave_s][col_x1_sw] = rx1;
        }
        lds_w[nxt_buf][w_row_wr][w_col_wr_sw] = w_nxt;
        __syncthreads();
    };

    passo_db(0u, 1u, 128u, w1);  // Barreira #2
    passo_db(1u, 0u, 256u, w2);  // Barreira #3
    passo_db(0u, 1u, 384u, w3);  // Barreira #4
    mfma_buf(1u);

    // `lds_red` está FORA da union com `lds_x`/`lds_w`: ZERO barreira intermediária!
    if (off16 < 8u && grupo < (L_CAP >> 2)) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l_loc = (grupo << 2) + reg;
            lds_red[wave_s][l_loc][off16] = acc[reg];
        }
    }
    __syncthreads();  // Barreira #5 (última!)

    if (tid < l_lim * 8u) {
        const uint32_t l_loc = tid >> 3;
        const uint32_t c_loc = tid & 7u;
        const uint32_t c = c0 + c_loc;
        const PtrGlobal<uint8_t> xhc_s = reinterpret_cast<PtrGlobal<uint8_t>>(
            reinterpret_cast<uintptr_t>(ptr_para_sgpr_u8(reinterpret_cast<const uint8_t*>(x_hc)))
        );
        const uint32_t off_x_bytes = (l_loc * 8192u + c) * 2u;
        uint16_t xv_bf[4];
        xv_bf[0] = *reinterpret_cast<PtrGlobal<uint16_t>>(xhc_s + off_x_bytes + 0u);
        xv_bf[1] = *reinterpret_cast<PtrGlobal<uint16_t>>(xhc_s + off_x_bytes + 4096u);
        xv_bf[2] = *reinterpret_cast<PtrGlobal<uint16_t>>(xhc_s + off_x_bytes + 8192u);
        xv_bf[3] = *reinterpret_cast<PtrGlobal<uint16_t>>(xhc_s + off_x_bytes + 12288u);
        __builtin_amdgcn_sched_barrier(0);
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            tot += (lds_red[w + 0u][l_loc][c_loc] + lds_red[w + 1u][l_loc][c_loc]) +
                   (lds_red[w + 2u][l_loc][c_loc] + lds_red[w + 3u][l_loc][c_loc]);
        }
        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        *reinterpret_cast<PtrGlobal<uint16_t>>(xhc_s + off_x_bytes + 0u) =
            f32_para_bf16_rne(fmaf(out_bf, lds_alpha[l_loc][0], bf16_para_f32(xv_bf[0])));
        *reinterpret_cast<PtrGlobal<uint16_t>>(xhc_s + off_x_bytes + 4096u) =
            f32_para_bf16_rne(fmaf(out_bf, lds_alpha[l_loc][1], bf16_para_f32(xv_bf[1])));
        *reinterpret_cast<PtrGlobal<uint16_t>>(xhc_s + off_x_bytes + 8192u) =
            f32_para_bf16_rne(fmaf(out_bf, lds_alpha[l_loc][2], bf16_para_f32(xv_bf[2])));
        *reinterpret_cast<PtrGlobal<uint16_t>>(xhc_s + off_x_bytes + 12288u) =
            f32_para_bf16_rne(fmaf(out_bf, lds_alpha[l_loc][3], bf16_para_f32(xv_bf[3])));
    }
}

// 6b-4. Onda 3A — `out_proj` + `hc_injetar` 1-Pass Fused MFMA Qwen4 (`17 <= L <= 32`, `B = 5..8`):
//       `Grid = 256` (`128` blocos N × `2` metades M `l_half = 0..1` mapeadas no MESMO XCD via
//       `swizzle_xcd8_linear(blockIdx.x, 256u)` -> 100% L2 hit em `w_out`, `2.0 MiB/XCD <= 4 MiB` L2!),
//       `Block = 1024` (16 waves, `K_TILE = 512`, `8` tiles para `K = 4096`, `32 KiB` LDS), prefetch depth-4
//       em `w_out` cacheado L2 + fusão direta de `hc_injetar` no epílogo (0 Split-K, 0 `parcial_out_proj`,
//       0 lançamento de epílogo — elimina 41 lançamentos/passo no Mega-Grafo `B=8`!).
// @llmdoc Onda 3A Qwen4 `out_proj` + `hc_injetar` 1-Pass (`17<=L<=32`): `Grid=256`, `Block=1024`, `32 KiB` LDS,
//         `<= 64` VGPRs, `0` spill, `0 ds_bpermute`, `<= 1 ULP` vs Split-K=2 e 100% capturável em HIP Graph.
__global__ __launch_bounds__(1024, 1) void kernel_q4_out_proj_hc_injetar_mfma_1pass_l32_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_out,
    const uint16_t* __restrict__ raw_inject,
    uint16_t* __restrict__ x_hc,
    uint32_t L
) {
    const uint32_t swz = swizzle_xcd8_linear(blockIdx.x, 256u);
    const uint32_t n_blk = swz >> 1;      // 0..127
    const uint32_t l_half = swz & 1u;     // 0..1 (mesmo XCD -> 100% L2 hit em `w_out`)
    const uint32_t l_base = l_half * 16u;
    const uint32_t c0 = n_blk * 16u;
    if (c0 >= 2048u || l_base >= L) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[16][64];
                uint64_t u64[16][128];
            } x;  // 16.384 B
            union {
                uint4 u4[16][64];
                uint64_t u64[16][128];
            } w;  // 16.384 B -> 32.768 B
        } tiles;
        struct {
            float red[16][16][16];  // 16.384 B
            float alpha[16][4];     // 256 B
        } epi;
    } lds;

    const uint32_t row_sub = wave_s;  // 0..15
    const uint32_t col_u4 = lane;     // 0..63 (512 BF16 = 1.024 B coalescidos!)
    const uint32_t col_u4_sw = col_u4 ^ row_sub;
    const uint32_t wave_u4_base = wave_s * 4u;

    const uint4* w_row_base = reinterpret_cast<const uint4*>(w_out + uint64_t(c0 + row_sub) * 4096u) + col_u4;
    const uint32_t l_r = l_base + row_sub;
    const uint4* x_row_base = reinterpret_cast<const uint4*>(x_in + uint64_t(l_r < L ? l_r : 0u) * 4096u) + col_u4;

    uint4 reg_x = x_row_base[0];
    uint4 w0 = w_row_base[0u * 64u];
    uint4 w1 = w_row_base[1u * 64u];
    uint4 w2 = w_row_base[2u * 64u];
    uint4 w3 = w_row_base[3u * 64u];

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    auto executar_tile = [&](const uint4& w_cur, uint32_t kt_x, bool tem_x,
                             uint4& w_pref, uint32_t kt_w, bool tem_w) {
        lds.tiles.x.u4[row_sub][col_u4_sw] = reg_x;
        lds.tiles.w.u4[row_sub][col_u4_sw] = w_cur;
        __syncthreads();

        if (tem_x) reg_x = x_row_base[kt_x * 64u];
        if (tem_w) w_pref = w_row_base[kt_w * 64u];

        const uint32_t u4_sw = (wave_u4_base + grupo) ^ off16;
        acc = mfma_f32_16x16x32_bf16_cdna4(lds.tiles.x.u4[off16][u4_sw], lds.tiles.w.u4[off16][u4_sw], acc);
        __syncthreads();
    };

    executar_tile(w0, 1u, true,  w0, 4u, true);
    executar_tile(w1, 2u, true,  w1, 5u, true);
    executar_tile(w2, 3u, true,  w2, 6u, true);
    executar_tile(w3, 4u, true,  w3, 7u, true);
    executar_tile(w0, 5u, true,  w0, 0u, false);
    executar_tile(w1, 6u, true,  w1, 0u, false);
    executar_tile(w2, 7u, true,  w2, 0u, false);
    executar_tile(w3, 0u, false, w3, 0u, false);

    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        lds.epi.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
    }
    const uint32_t l_ativos = ((L - l_base) < 16u) ? (L - l_base) : 16u;
    if (tid < l_ativos * 4u) {
        const uint32_t l_a = tid >> 2;
        const uint32_t r_a = tid & 3u;
        const float rv = bf16_para_f32(
            f32_para_bf16_rne(bf16_para_f32(raw_inject[uint64_t(l_base + l_a) * 4u + r_a]) * 0.25f)
        );
        lds.epi.alpha[l_a][r_a] = 2.0f / (1.0f + expf(-rv));
    }
    __syncthreads();

    if (tid < l_ativos * 16u) {
        const uint32_t l_loc = tid >> 4;
        const uint32_t c_loc = tid & 15u;
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; w += 4u) {
            tot += (lds.epi.red[w][l_loc][c_loc] + lds.epi.red[w + 1u][l_loc][c_loc]) +
                   (lds.epi.red[w + 2u][l_loc][c_loc] + lds.epi.red[w + 3u][l_loc][c_loc]);
        }
        const float out_bf = bf16_para_f32(f32_para_bf16_rne(tot));
        uint16_t* x_tok = x_hc + uint64_t(l_base + l_loc) * 8192u + (c0 + c_loc);
        uint16_t xv_bf[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            xv_bf[r] = x_tok[uint64_t(r) * 2048u];
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            x_tok[uint64_t(r) * 2048u] = f32_para_bf16_rne(
                fmaf(out_bf, lds.epi.alpha[l_loc][r], bf16_para_f32(xv_bf[r]))
            );
        }
    }
}

// =================================================================================================
// 6c. GEMM SKINNY BF16 MFMA (`C [L, N] = A [L, K] @ W [N, K]^T`, `1 <= L <= 32`, `K % 64 == 0`, QUALQUER `N`)
// =================================================================================================

// 6c-1. Caminho vetorizado `L = 1` (`Grid = ceil(N / 4)`, `Block = 256` -> 1 wave64 por coluna `n = 0..N-1`).
//       Zero LDS, zero `__syncthreads()`, leitura `uint4` 100% alinhada (`carregar_u4_nt` somente quando `N > 3072`).
// @llmdoc GEMM skinny BF16 vetorizado para `L == 1` (`Grid = ceil(N / 4)`, `Block = 256`, 1 wave64/coluna, Occupancy=4,
//         0 LDS, 0 barreiras): acumula produto escalar `A [1, K] @ W [N, K]^T` via `dot_u4_bf16_acc` e redução
//         `reduzir_soma_wave64`, selecionando `carregar_u4_nt` somente quando `NT_W == true` (`N > 3072`) e convertendo
//         com `f32_para_bf16_rne`.
template <bool NT_W>
__global__ __launch_bounds__(256, 4) void kernel_q4_gemm_skinny_l1_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t N,
    uint32_t K
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t n = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint4* a_u4 = reinterpret_cast<const uint4*>(A);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + uint64_t(n) * K);
    const uint32_t k_u4_total = K >> 3;  // K múltiplo de 64 -> k_u4_total múltiplo de 8

    float acc = 0.0f;
    for (uint32_t k_u4 = lane; k_u4 < k_u4_total; k_u4 += 64u) {
        const uint4 wv = NT_W ? carregar_u4_nt(w_u4 + k_u4) : w_u4[k_u4];
        acc = dot_u4_bf16_acc(a_u4[k_u4], wv, acc);
    }
    acc = reduzir_soma_wave64(acc);

    if (lane == 0u) {
        C[n] = f32_para_bf16_rne(acc);
    }
}

// 6c-1b2. CDNA4 (`gfx950`) — GEMM skinny `N <= 2048, K % 512 == 0, 2 <= L <= 32` (`MoE rt_shgu N = 1281`, 41×/passo!):
//         `N_BLK = 4` para `N <= 1536` (`Grid = ceil(N / 4)` -> `321 CTAs <= 512` slots simultâneos em `N=1281`, ativando
//         100% das 256 CUs em 1 onda em vez de `161` CTAs = `62,9%` CU!) e `N_BLK = 8` para `1536 < N <= 2048` (`256 CTAs`
//         em `N=2048`), `Block = 512` (8 waves, `Split-K = 8`, `K_TILE = 512`), `LDS <= 40 KiB` com `Occ = 2` inclusive em
//         `L = 32` (`2 × 40 KiB = 80 KiB <= 160 KiB` na CDNA4!), MFMA `16x16x32_bf16_cdna4` (`0-ULP` bit-idêntico entre
//         `N_BLK=4` e `N_BLK=8`), `swizzle_xcd8_linear`, fast-path `K = 2048` com 100% de `A` e `W` em voo no prólogo!
// @llmdoc CDNA4 (`gfx950`) Qwen4 GEMM skinny `N<=2048, K%512==0`: `N_BLK=4` (`N<=1536`, `321` CTAs = 100% das 256 CUs) ou
//         `N_BLK=8` (`N=2048`, `256` CTAs), `Block=512`, `__launch_bounds__(512, 2)`, `mfma_f32_16x16x32_bf16_cdna4`
//         (`0-ULP` bit-idêntico), `ds_write_b128`/`ds_read_b128` XOR, `<= 128` VGPRs, `0` AGPR e `0` spill.
template <uint32_t L_CAP, uint32_t N_BLK = 8u>
__global__ __launch_bounds__(512, 2)
void kernel_q4_gemm_skinny_mfma_sk8_n8_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t L,
    uint32_t N,
    uint32_t K
) {
    static_assert(L_CAP == 8u || L_CAP == 16u || L_CAP == 32u, "L_CAP must be 8, 16 or 32");
    static_assert(N_BLK == 4u || N_BLK == 8u, "N_BLK must be 4 or 8");
    constexpr uint32_t K_TILE = 512u;

    const uint32_t n_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * N_BLK;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    alignas(16) __shared__ union {
        struct {
            uint4 a[L_CAP][64];
            uint4 w[N_BLK][64];
        } tiles;  // <= 40 KiB (`Occ = 2` inclusive em `L=32`: `<= 80 KiB <= 160 KiB`!)
        float red[8][L_CAP][N_BLK];
    } lds;

    const uint32_t col_u4 = lane;
    const uint32_t col_u4_sw = col_u4 ^ wave_s;
    const uint32_t wave_u4_base = wave_s * 8u;
    const uint32_t n_ktiles = K >> 9;

    const bool wave_tem_w = (wave_s < N_BLK);
    const uint32_t n_glob_w = n_base + wave_s;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(
        W + uint64_t((wave_tem_w && n_glob_w < N) ? n_glob_w : 0u) * K
    ) + col_u4;

    // Ponteiros e acumuladores 100% escalares (zero array local -> 0 B de `private_segment`!).
    const uint4* a_ptr0 = reinterpret_cast<const uint4*>(A + uint64_t(wave_s < L ? wave_s : 0u) * K) + col_u4;
    const uint4* a_ptr1 = reinterpret_cast<const uint4*>(A + uint64_t((8u + wave_s) < L ? (8u + wave_s) : 0u) * K) + col_u4;
    const uint4* a_ptr2 = reinterpret_cast<const uint4*>(A + uint64_t((16u + wave_s) < L ? (16u + wave_s) : 0u) * K) + col_u4;
    const uint4* a_ptr3 = reinterpret_cast<const uint4*>(A + uint64_t((24u + wave_s) < L ? (24u + wave_s) : 0u) * K) + col_u4;
    (void)a_ptr1;
    (void)a_ptr2;
    (void)a_ptr3;

    const uint32_t w_row = off16 & (N_BLK - 1u);
    const uint32_t a_sw_mask = off16 & 7u;
    const uint32_t a_row_base = (L_CAP == 8u) ? a_sw_mask : off16;

    F32x4 acc0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    (void)acc1;

    struct RegsA {
        uint4 v0;
        uint4 v1;
        uint4 v2;
        uint4 v3;
    };

    auto carregar_a = [&](uint32_t u4_off) -> RegsA {
        RegsA r = {
            make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u),
            make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)
        };
        r.v0 = a_ptr0[u4_off];
        if constexpr (L_CAP >= 16u) {
            r.v1 = a_ptr1[u4_off];
        }
        if constexpr (L_CAP == 32u) {
            r.v2 = a_ptr2[u4_off];
            r.v3 = a_ptr3[u4_off];
        }
        return r;
    };

    auto gravar_a_tile = [&](RegsA r) {
        lds.tiles.a[wave_s][col_u4_sw] = r.v0;
        if constexpr (L_CAP >= 16u) {
            lds.tiles.a[8u + wave_s][col_u4_sw] = r.v1;
        }
        if constexpr (L_CAP == 32u) {
            lds.tiles.a[16u + wave_s][col_u4_sw] = r.v2;
            lds.tiles.a[24u + wave_s][col_u4_sw] = r.v3;
        }
    };

    auto carregar_w_cond = [&](uint32_t u4_off) -> uint4 {
        return wave_tem_w ? carregar_u4_nt(w_ptr + u4_off) : make_uint4(0u, 0u, 0u, 0u);
    };

    auto gravar_w_cond = [&](uint4 wv) {
        if (wave_tem_w) {
            lds.tiles.w[wave_s][col_u4_sw] = wv;
        }
    };

    // CDNA4 (`gfx950`): 2× `mfma_f32_16x16x32_bf16_cdna4` (metade das MFMAs e `ds_read_b128`, 0 conflito XOR!).
    auto computar_tile = [&]() {
        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u4_m = wave_u4_base + (mk << 2) + grupo;
            const uint4 b_w = lds.tiles.w[w_row][col_u4_m ^ w_row];
            const uint4 a_x0 = lds.tiles.a[a_row_base][col_u4_m ^ a_sw_mask];
            acc0 = mfma_f32_16x16x32_bf16_cdna4(a_x0, b_w, acc0);
            if constexpr (L_CAP == 32u) {
                const uint4 a_x1 = lds.tiles.a[16u + a_row_base][col_u4_m ^ a_sw_mask];
                acc1 = mfma_f32_16x16x32_bf16_cdna4(a_x1, b_w, acc1);
            }
        }
    };

    if (n_ktiles == 4u) {
        if constexpr (L_CAP <= 16u) {
            const RegsA ra0 = carregar_a(0u);
            const RegsA ra1 = carregar_a(64u);
            const RegsA ra2 = carregar_a(128u);
            const RegsA ra3 = carregar_a(192u);
            asm volatile("" ::: "memory");
            const uint4 w0 = carregar_w_cond(0u);
            const uint4 w1 = carregar_w_cond(64u);
            const uint4 w2 = carregar_w_cond(128u);
            const uint4 w3 = carregar_w_cond(192u);

            gravar_a_tile(ra0); gravar_w_cond(w0); __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra1); gravar_w_cond(w1); __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra2); gravar_w_cond(w2); __syncthreads(); computar_tile(); __syncthreads();
            gravar_a_tile(ra3); gravar_w_cond(w3); __syncthreads(); computar_tile(); __syncthreads();
        } else {
            RegsA reg_a = carregar_a(0u);
            asm volatile("" ::: "memory");
            uint4 w_a = carregar_w_cond(0u);
            uint4 w_b = carregar_w_cond(64u);

            auto passo_l32 = [&](uint4 w_cur, uint32_t u4_a_next, bool tem_a,
                                 uint32_t u4_w_pref, bool tem_w) -> uint4 {
                gravar_a_tile(reg_a);
                gravar_w_cond(w_cur);
                __syncthreads();
                if (tem_a) {
                    reg_a = carregar_a(u4_a_next);
                }
                asm volatile("" ::: "memory");
                uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
                if (tem_w) {
                    w_pref = carregar_w_cond(u4_w_pref);
                }
                computar_tile();
                __syncthreads();
                return w_pref;
            };
            w_a = passo_l32(w_a,  64u, true,  128u, true);
            w_b = passo_l32(w_b, 128u, true,  192u, true);
            w_a = passo_l32(w_a, 192u, true,    0u, false);
            (void)passo_l32(w_b,   0u, false,   0u, false);
        }
    } else {
        RegsA reg_a = carregar_a(0u);
        asm volatile("" ::: "memory");
        uint4 w_a = carregar_w_cond(0u);
        uint4 w_b = (n_ktiles > 1u) ? carregar_w_cond(64u) : make_uint4(0u, 0u, 0u, 0u);

        auto passo_gen = [&](uint4 w_cur, uint32_t kt_a, bool tem_a,
                             uint32_t kt_w, bool tem_w) -> uint4 {
            gravar_a_tile(reg_a);
            gravar_w_cond(w_cur);
            __syncthreads();
            if (tem_a) {
                reg_a = carregar_a((kt_a * K_TILE) >> 3);
            }
            asm volatile("" ::: "memory");
            uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
            if (tem_w) {
                w_pref = carregar_w_cond((kt_w * K_TILE) >> 3);
            }
            computar_tile();
            __syncthreads();
            return w_pref;
        };

        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            w_a = passo_gen(w_a, kt + 1u, true, kt + 2u, (kt + 2u < n_ktiles));
            w_b = passo_gen(w_b, kt + 2u, (kt + 2u < n_ktiles), kt + 3u, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            (void)passo_gen(w_a, 0u, false, 0u, false);
        }
    }

    if (off16 < N_BLK) {
        if constexpr (L_CAP == 8u) {
            if (grupo < 2u) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds.red[wave_s][(grupo << 2) + reg][off16] = acc0[reg];
                }
            }
        } else {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][(grupo << 2) + reg][off16] = acc0[reg];
                if constexpr (L_CAP == 32u) {
                    lds.red[wave_s][16u + (grupo << 2) + reg][off16] = acc1[reg];
                }
            }
        }
    }
    __syncthreads();

    if (tid < L * N_BLK) {
        const uint32_t l_loc = (N_BLK == 4u) ? (tid >> 2) : (tid >> 3);
        const uint32_t n_loc = tid & (N_BLK - 1u);
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float s0 = (lds.red[0][l_loc][n_loc] + lds.red[1][l_loc][n_loc]) +
                             (lds.red[2][l_loc][n_loc] + lds.red[3][l_loc][n_loc]);
            const float s1 = (lds.red[4][l_loc][n_loc] + lds.red[5][l_loc][n_loc]) +
                             (lds.red[6][l_loc][n_loc] + lds.red[7][l_loc][n_loc]);
            C[uint64_t(l_loc) * N + n_glob] = f32_para_bf16_rne(s0 + s1);
        }
    }
}

// Scratch `.bss` singleton por dispositivo no MALL para `mk_q4_moe_gemm_rotear_silu_quant_1launch_bf16` (não-reentrante entre streams concorrentes na mesma GPU):
// `[0..31]` contador `tile_cnt_u32` fallback; `g_q4_moe_rt_mall_u32 [32 * 128]` (`16 KiB`) publicado e lido via `sc1` diretamente no MALL coerente sem `buffer_wbl2`.
__device__ uint32_t g_q4_moe_rt_cnt[32];
__device__ uint32_t g_q4_moe_rt_mall_u32[kMaxLDec * 128u];

__device__ __forceinline__ uint16_t carregar_logit_rt_mall_bf16(const uint32_t* row_u32, uint32_t idx) {
    const uint32_t par = __hip_atomic_load(&row_u32[idx >> 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return uint16_t((idx & 1u) ? (par >> 16) : par);
}

// @llmdoc Ordena 4 chaves `uint32_t` em ordem decrescente (`c0 >= c1 >= c2 >= c3`) em 5 comparadores branchless (`v_max_u32`/`v_min_u32`).
__device__ __forceinline__ void ordenar_4_chaves_desc_u32(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3) {
    auto trocar_desc = [](uint32_t& a, uint32_t& b) {
        const uint32_t hi = (a > b) ? a : b;
        const uint32_t lo = (a > b) ? b : a;
        a = hi;
        b = lo;
    };
    trocar_desc(c0, c1);
    trocar_desc(c2, c3);
    trocar_desc(c0, c2);
    trocar_desc(c1, c3);
    trocar_desc(c1, c2);
}

// @llmdoc Fase 1 do roteador MoE Top-8 + Softmax FP32 100% DPP lendo direto do MALL coerente (`sc1`, `0 buffer_inv`)
//         com pré-ordenação branchless em rede de 5 comparadores (0 re-varredura no laço Top-8, `0-ULP` bit-exato).
template <uint32_t TPG, bool GRAVAR_MASK = true, uint32_t L_CAP_LDS = kMaxLDec>
__device__ __forceinline__ void moe_rotear_fase1_sub_tpg(
    const uint32_t* __restrict__ rt_mall_u32,
    uint32_t* __restrict__ lds_tok_mask,
    int32_t (&lds_top_e)[L_CAP_LDS][8],
    float (&lds_top_w)[L_CAP_LDS][8],
    uint32_t tid,
    uint32_t tok_off,
    uint32_t L
) {
    static_assert(TPG == 64u || TPG == 32u, "TPG must be 64 or 32");
    constexpr uint32_t ELEMS = 256u / TPG;
    constexpr uint32_t SHIFT = (TPG == 64u) ? 6u : 5u;
    constexpr uint32_t MASK_L = TPG - 1u;

    const uint32_t sg = tok_off + (tid >> SHIFT);
    const uint32_t lg = tid & MASK_L;
    if (sg >= L) {
        if constexpr (!GRAVAR_MASK) {
            if (sg < L_CAP_LDS && lg < 8u) {
                lds_top_e[sg][lg] = -1;
            }
        }
        return;
    }

    const uint32_t* row_u32 = rt_mall_u32 + uint64_t(sg) * 128u;
    uint16_t brutos[ELEMS];
    #pragma unroll
    for (uint32_t j = 0u; j < ELEMS; ++j) {
        const uint32_t idx = (j << SHIFT) | lg;
        brutos[j] = carregar_logit_rt_mall_bf16(row_u32, idx);
    }

    uint32_t minha_chave_top = 0u;
    uint32_t chave_top0 = 0u;
    if constexpr (TPG == 64u) {
        uint32_t c0 = bf16_para_chave_topk_u32(brutos[0], lg);
        uint32_t c1 = bf16_para_chave_topk_u32(brutos[1], 64u + lg);
        uint32_t c2 = bf16_para_chave_topk_u32(brutos[2], 128u + lg);
        uint32_t c3 = bf16_para_chave_topk_u32(brutos[3], 192u + lg);
        ordenar_4_chaves_desc_u32(c0, c1, c2, c3);
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t melhor = reduzir_max_u32_dpp<64u>(c0);
            if (k == 0u) chave_top0 = melhor;
            if (lg == k) minha_chave_top = melhor;
            if (k + 1u < 8u && c0 == melhor) {
                c0 = c1;
                c1 = c2;
                c2 = c3;
                c3 = 0u;
            }
        }
    } else {
        uint32_t a0 = bf16_para_chave_topk_u32(brutos[0], lg);
        uint32_t a1 = bf16_para_chave_topk_u32(brutos[1], 32u + lg);
        uint32_t a2 = bf16_para_chave_topk_u32(brutos[2], 64u + lg);
        uint32_t a3 = bf16_para_chave_topk_u32(brutos[3], 96u + lg);
        uint32_t b0 = bf16_para_chave_topk_u32(brutos[4], 128u + lg);
        uint32_t b1 = bf16_para_chave_topk_u32(brutos[5], 160u + lg);
        uint32_t b2 = bf16_para_chave_topk_u32(brutos[6], 192u + lg);
        uint32_t b3 = bf16_para_chave_topk_u32(brutos[7], 224u + lg);
        ordenar_4_chaves_desc_u32(a0, a1, a2, a3);
        ordenar_4_chaves_desc_u32(b0, b1, b2, b3);
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t m_loc = (a0 > b0) ? a0 : b0;
            const uint32_t melhor = reduzir_max_u32_dpp<32u>(m_loc);
            if (k == 0u) chave_top0 = melhor;
            if (lg == k) minha_chave_top = melhor;
            if (k + 1u < 8u) {
                if (a0 == melhor) { a0 = a1; a1 = a2; a2 = a3; a3 = 0u; }
                if (b0 == melhor) { b0 = b1; b1 = b2; b2 = b3; b3 = 0u; }
            }
        }
    }

    if (lg < 8u) {
        const uint32_t meu_e = 255u - (minha_chave_top & 0xffu);
        lds_top_e[sg][lg] = int32_t(meu_e);
        if constexpr (GRAVAR_MASK) {
            atomicOr(&lds_tok_mask[meu_e], 1u << sg);
        } else {
            (void)lds_tok_mask;
        }
    }

    const float max_top0 = chave_topk_u32_para_f32(chave_top0);
    const float meu_top_v = chave_topk_u32_para_f32(minha_chave_top);
    const float ex = (lg < 8u) ? expf(meu_top_v - max_top0) : 0.0f;
    float soma = ex;
    soma += dpp_mover_f32<kDppXor1>(soma);
    soma += dpp_mover_f32<kDppXor2>(soma);
    soma += dpp_mover_f32<kDppMeioEspelho>(soma);
    if (lg < 8u) {
        lds_top_w[sg][lg] = ex * (1.0f / soma);
    }
}

// @llmdoc Macro-Kernel MoE 1-Launch CDNA4 (`gfx950`) para `2 <= L <= 8` (`Block = 512`, `__launch_bounds__(512, 2)`):
//         `Grid = 321 + 2 * L <= 337 <= 512` slots simultâneos `Occ = 2` (1 única onda nas 256 CUs):
//         - `bid in 0..63` (primeiros 64 CTAs despachados, 8/XCD): Router `cols 0..255` publicado via `global_store_dword ... sc1`
//           direto no MALL coerente (contornando as L2 privadas dos 8 XCDs) + `s_waitcnt vmcnt(0)` (confirmação de escrita no MALL)
//           + `__syncthreads()` antes de `global_atomic_add ... sc0` em `tile_cnt_u32`, e leitura `global_load_dword ... sc1`
//           direta do MALL no 64º CTA (invariante de hardware CDNA3/CDNA4 sem linhas privadas em L2 e sem `buffer_wbl2`, `0-ULP`);
//         - `bid in 64..320` (`swizzle_xcd8_linear`): `col 256` (`shared_logit`) + `256` CTAs `sh_gu` pareando 2 linhas
//           `gate` e 2 linhas `up` no mesmo CTA (`N_BLK = 4`) para fundir `shared_silu_mul` em registradores (`0-ULP`);
//         - `bid in 321..321+2*L-1`: `quantizar_par_fp8_1x128` (`mixed_bf16 -> a_fp8_out, sa_out`) oculto nas vagas `Occ=2`.
template <uint32_t L_CAP>
__global__ __launch_bounds__(512, 2)
void kernel_q4_moe_rt_shgu_rotear_silu_quant_1launch_bf16(
    const uint16_t* __restrict__ mixed_bf16,
    const uint16_t* __restrict__ w_rt_shgu,
    uint16_t* __restrict__ rt_shgu_out,
    int64_t* __restrict__ tok_ord_out,
    float* __restrict__ w_ord_out,
    int32_t* __restrict__ tarefas_e_out,
    int32_t* __restrict__ tarefas_m0_out,
    int32_t* __restrict__ tarefas_cnt_out,
    int32_t* __restrict__ n_tarefas_out,
    uint16_t* __restrict__ sh_act_out,
    uint8_t* __restrict__ a_fp8_out,
    float* __restrict__ sa_out,
    uint32_t* __restrict__ tile_cnt_u32,
    uint32_t L
) {
    static_assert(L_CAP == 8u, "L_CAP must be 8");
    constexpr uint32_t N_BLK = 4u;
    constexpr uint32_t N_TOT = 1281u;
    constexpr uint32_t K_TOT = 2048u;

    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7
    const uint32_t lane = tid & 63u;

    alignas(16) __shared__ union {
        struct {
            uint4 a[L_CAP][64];
            uint4 w[N_BLK][64];
        } tiles;
        float red[8][L_CAP][N_BLK];
        struct {
            uint32_t prev_cnt;
            uint32_t tok_mask[1];
            alignas(16) int32_t top_e_8[8][8];
            float top_w_8[8][8];
            int32_t wave_c[4];
            int32_t wave_t[4];
        } rt;
    } lds;

    if (bid >= 321u) {
        const uint32_t q_idx = bid - 321u;
        const uint32_t tok_q = q_idx >> 1;
        if (tok_q >= L) return;
        const uint32_t kb = (q_idx & 1u) * 8u + wave_s;
        const uint16_t* src = mixed_bf16 + uint64_t(tok_q) * K_TOT + uint64_t(kb) * 128u;
        const float x0 = bf16_para_f32(src[lane]);
        const float x1 = bf16_para_f32(src[lane + 64u]);
        uint8_t* dst = a_fp8_out + uint64_t(tok_q) * K_TOT + uint64_t(kb) * 128u;
        quantizar_par_fp8_1x128(
            x0, x1, lane, &sa_out[uint64_t(tok_q) * 16u + kb], &dst[lane], &dst[lane + 64u]
        );
        return;
    }

    const uint32_t tile_id = (bid < 64u) ? bid : (64u + swizzle_xcd8_linear(bid - 64u, 257u));
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t col_u4 = lane;
    const uint32_t col_u4_sw = col_u4 ^ wave_s;
    const uint32_t wave_u4_base = wave_s * 8u;

    bool wave_tem_w = (wave_s < N_BLK);
    uint32_t w_row_glob = 0u;
    if (tile_id < 64u) {
        w_row_glob = tile_id * 4u + wave_s;
    } else if (tile_id == 64u) {
        w_row_glob = 256u;
        wave_tem_w = (wave_s == 0u);
    } else {
        const uint32_t d_base = (tile_id - 65u) * 2u;
        w_row_glob = ((wave_s < 2u) ? 257u : 769u) + d_base + (wave_s & 1u);
    }

    const uint4* w_ptr = reinterpret_cast<const uint4*>(
        w_rt_shgu + uint64_t(wave_tem_w ? w_row_glob : 0u) * K_TOT
    ) + col_u4;

    const uint4* a_ptr0 = reinterpret_cast<const uint4*>(mixed_bf16 + uint64_t(wave_s < L ? wave_s : 0u) * K_TOT) + col_u4;
    const uint4* a_ptr1 = reinterpret_cast<const uint4*>(mixed_bf16 + uint64_t((8u + wave_s) < L ? (8u + wave_s) : 0u) * K_TOT) + col_u4;
    const uint4* a_ptr2 = reinterpret_cast<const uint4*>(mixed_bf16 + uint64_t((16u + wave_s) < L ? (16u + wave_s) : 0u) * K_TOT) + col_u4;
    const uint4* a_ptr3 = reinterpret_cast<const uint4*>(mixed_bf16 + uint64_t((24u + wave_s) < L ? (24u + wave_s) : 0u) * K_TOT) + col_u4;
    (void)a_ptr1;
    (void)a_ptr2;
    (void)a_ptr3;

    const uint32_t w_row = off16 & 3u;
    const uint32_t a_sw_mask = off16 & 7u;
    const uint32_t a_row_idx = (L_CAP == 8u) ? a_sw_mask : off16;

    F32x4 acc0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    (void)acc1;

    struct RegsAMoe {
        uint4 v0;
        uint4 v1;
        uint4 v2;
        uint4 v3;
    };

    auto carregar_a = [&](uint32_t u4_off) -> RegsAMoe {
        RegsAMoe r = {
            make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u),
            make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)
        };
        r.v0 = a_ptr0[u4_off];
        if constexpr (L_CAP >= 16u) {
            r.v1 = a_ptr1[u4_off];
        }
        if constexpr (L_CAP == 32u) {
            r.v2 = a_ptr2[u4_off];
            r.v3 = a_ptr3[u4_off];
        }
        return r;
    };

    auto gravar_a_tile = [&](RegsAMoe r) {
        lds.tiles.a[wave_s][col_u4_sw] = r.v0;
        if constexpr (L_CAP >= 16u) {
            lds.tiles.a[8u + wave_s][col_u4_sw] = r.v1;
        }
        if constexpr (L_CAP == 32u) {
            lds.tiles.a[16u + wave_s][col_u4_sw] = r.v2;
            lds.tiles.a[24u + wave_s][col_u4_sw] = r.v3;
        }
    };

    auto carregar_w_cond = [&](uint32_t u4_off) -> uint4 {
        return wave_tem_w ? carregar_u4_nt(w_ptr + u4_off) : make_uint4(0u, 0u, 0u, 0u);
    };

    auto gravar_w_cond = [&](uint4 wv) {
        if (wave_tem_w) {
            lds.tiles.w[wave_s][col_u4_sw] = wv;
        }
    };

    auto computar_tile = [&]() {
        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u4_m = wave_u4_base + (mk << 2) + grupo;
            const uint4 b_w = lds.tiles.w[w_row][col_u4_m ^ w_row];
            const uint4 a_x0 = lds.tiles.a[a_row_idx][col_u4_m ^ a_sw_mask];
            acc0 = mfma_f32_16x16x32_bf16_cdna4(a_x0, b_w, acc0);
            if constexpr (L_CAP == 32u) {
                const uint4 a_x1 = lds.tiles.a[16u + a_row_idx][col_u4_m ^ a_sw_mask];
                acc1 = mfma_f32_16x16x32_bf16_cdna4(a_x1, b_w, acc1);
            }
        }
    };

    if constexpr (L_CAP <= 16u) {
        const RegsAMoe ra0 = carregar_a(0u);
        const RegsAMoe ra1 = carregar_a(64u);
        const RegsAMoe ra2 = carregar_a(128u);
        const RegsAMoe ra3 = carregar_a(192u);
        asm volatile("" ::: "memory");
        const uint4 w0 = carregar_w_cond(0u);
        const uint4 w1 = carregar_w_cond(64u);
        const uint4 w2 = carregar_w_cond(128u);
        const uint4 w3 = carregar_w_cond(192u);

        gravar_a_tile(ra0); gravar_w_cond(w0); __syncthreads(); computar_tile(); __syncthreads();
        gravar_a_tile(ra1); gravar_w_cond(w1); __syncthreads(); computar_tile(); __syncthreads();
        gravar_a_tile(ra2); gravar_w_cond(w2); __syncthreads(); computar_tile(); __syncthreads();
        gravar_a_tile(ra3); gravar_w_cond(w3); __syncthreads(); computar_tile(); __syncthreads();
    } else {
        RegsAMoe reg_a = carregar_a(0u);
        asm volatile("" ::: "memory");
        uint4 w_a = carregar_w_cond(0u);
        uint4 w_b = carregar_w_cond(64u);

        auto passo_l32 = [&](uint4 w_cur, uint32_t u4_a_next, bool tem_a,
                             uint32_t u4_w_pref, bool tem_w) -> uint4 {
            gravar_a_tile(reg_a);
            gravar_w_cond(w_cur);
            __syncthreads();
            if (tem_a) {
                reg_a = carregar_a(u4_a_next);
            }
            asm volatile("" ::: "memory");
            uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
            if (tem_w) {
                w_pref = carregar_w_cond(u4_w_pref);
            }
            computar_tile();
            __syncthreads();
            return w_pref;
        };
        w_a = passo_l32(w_a,  64u, true,  128u, true);
        w_b = passo_l32(w_b, 128u, true,  192u, true);
        w_a = passo_l32(w_a, 192u, true,    0u, false);
        (void)passo_l32(w_b,   0u, false,   0u, false);
    }

    if (off16 < N_BLK) {
        if constexpr (L_CAP == 8u) {
            if (grupo < 2u) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    lds.red[wave_s][(grupo << 2) + reg][off16] = acc0[reg];
                }
            }
        } else {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][(grupo << 2) + reg][off16] = acc0[reg];
                if constexpr (L_CAP == 32u) {
                    lds.red[wave_s][16u + (grupo << 2) + reg][off16] = acc1[reg];
                }
            }
        }
    }
    __syncthreads();

    auto reduzir_col_f32 = [&](uint32_t l_loc, uint32_t n_loc) -> uint16_t {
        const float s0 = (lds.red[0][l_loc][n_loc] + lds.red[1][l_loc][n_loc]) +
                         (lds.red[2][l_loc][n_loc] + lds.red[3][l_loc][n_loc]);
        const float s1 = (lds.red[4][l_loc][n_loc] + lds.red[5][l_loc][n_loc]) +
                         (lds.red[6][l_loc][n_loc] + lds.red[7][l_loc][n_loc]);
        return f32_para_bf16_rne(s0 + s1);
    };

    if (tile_id >= 65u) {
        if (tid < L * 2u) {
            const uint32_t l_loc = tid >> 1;
            const uint32_t p_loc = tid & 1u;
            const uint32_t d_col = (tile_id - 65u) * 2u + p_loc;
            const uint16_t g_bf = reduzir_col_f32(l_loc, p_loc);
            const uint16_t u_bf = reduzir_col_f32(l_loc, 2u + p_loc);
            rt_shgu_out[uint64_t(l_loc) * N_TOT + 257u + d_col] = g_bf;
            rt_shgu_out[uint64_t(l_loc) * N_TOT + 769u + d_col] = u_bf;
            const float g = bf16_para_f32(g_bf);
            const float u = bf16_para_f32(u_bf);
            const float s = g * (1.0f / (1.0f + expf(-g)));
            sh_act_out[uint64_t(l_loc) * 512u + d_col] = f32_para_bf16_rne(s * u);
        }
        return;
    }

    if (tile_id == 64u) {
        if (tid < L) {
            rt_shgu_out[uint64_t(tid) * N_TOT + 256u] = reduzir_col_f32(tid, 0u);
        }
        return;
    }

    // `tile_id < 64u`: publica as 4 colunas do Router direto no MALL coerente (`sc1`, `0 buffer_wbl2`) e aguarda confirmação do MALL (`vmcnt(0)`) antes de incrementar o contador no 64º CTA.
    if (tid < L * 2u) {
        const uint32_t l_loc = tid >> 1;
        const uint32_t p2 = tid & 1u;
        const uint16_t v0 = reduzir_col_f32(l_loc, p2 * 2u);
        const uint16_t v1 = reduzir_col_f32(l_loc, p2 * 2u + 1u);
        rt_shgu_out[uint64_t(l_loc) * N_TOT + tile_id * 4u + p2 * 2u] = v0;
        rt_shgu_out[uint64_t(l_loc) * N_TOT + tile_id * 4u + p2 * 2u + 1u] = v1;
        __hip_atomic_store(
            &g_q4_moe_rt_mall_u32[l_loc * 128u + tile_id * 2u + p2],
            uint32_t(v0) | (uint32_t(v1) << 16),
            __ATOMIC_RELAXED,
            __HIP_MEMORY_SCOPE_AGENT
        );
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    uint32_t* const cnt_ptr = (tile_cnt_u32 != nullptr) ? tile_cnt_u32 : &g_q4_moe_rt_cnt[0];
    if (tid == 0u) {
        lds.rt.prev_cnt = __hip_atomic_fetch_add(cnt_ptr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (lds.rt.prev_cnt != 63u) return;

    if (tid == 0u) {
        __hip_atomic_store(cnt_ptr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    if (wave_s < 4u) {
        if (L <= 4u) {
            moe_rotear_fase1_sub_tpg<64u, false, 8u>(
                g_q4_moe_rt_mall_u32, lds.rt.tok_mask, lds.rt.top_e_8, lds.rt.top_w_8, tid, 0u, L
            );
        } else {
            moe_rotear_fase1_sub_tpg<32u, false, 8u>(
                g_q4_moe_rt_mall_u32, lds.rt.tok_mask, lds.rt.top_e_8, lds.rt.top_w_8, tid, 0u, L
            );
        }
    }
    __syncthreads();

    uint32_t mask = 0u;
    uint32_t t_first = 0u;
    float w_first = 0.0f;
    int32_t c = 0;
    int32_t n_blks = 0;
    int32_t sc = 0;
    int32_t st = 0;

    if (wave_s < 4u) {
        const int32_t meu_e = int32_t(tid);
        auto acumular_t = [&](uint32_t t) {
            const int4 e0 = reinterpret_cast<const int4*>(lds.rt.top_e_8[t])[0];
            const int4 e1 = reinterpret_cast<const int4*>(lds.rt.top_e_8[t])[1];
            const bool hit =
                (e0.x == meu_e) || (e0.y == meu_e) || (e0.z == meu_e) || (e0.w == meu_e) ||
                (e1.x == meu_e) || (e1.y == meu_e) || (e1.z == meu_e) || (e1.w == meu_e);
            if (hit) {
                const uint32_t k_hit =
                    ((e0.y == meu_e) ? 1u : 0u) |
                    ((e0.z == meu_e) ? 2u : 0u) |
                    ((e0.w == meu_e) ? 3u : 0u) |
                    ((e1.x == meu_e) ? 4u : 0u) |
                    ((e1.y == meu_e) ? 5u : 0u) |
                    ((e1.z == meu_e) ? 6u : 0u) |
                    ((e1.w == meu_e) ? 7u : 0u);
                mask |= (1u << t);
                t_first = t;
                w_first = lds.rt.top_w_8[t][k_hit];
            }
        };
        if (L <= 4u) {
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) acumular_t(t);
        } else {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) acumular_t(t);
        }
        c = int32_t(__popc(mask));
        n_blks = (c + 15) >> 4;
        sc = varredura_inclusiva_wave64_i32(c, lane);
        st = varredura_inclusiva_wave64_i32(n_blks, lane);
        if (lane == 63u) {
            lds.rt.wave_c[wave_s] = sc;
            lds.rt.wave_t[wave_s] = st;
        }
    }
    __syncthreads();

    if (wave_s < 4u) {
        int32_t off_c = 0, off_t = 0;
        if (wave_s >= 1u) { off_c += lds.rt.wave_c[0]; off_t += lds.rt.wave_t[0]; }
        if (wave_s >= 2u) { off_c += lds.rt.wave_c[1]; off_t += lds.rt.wave_t[1]; }
        if (wave_s >= 3u) { off_c += lds.rt.wave_c[2]; off_t += lds.rt.wave_t[2]; }

        const int32_t m0 = (sc + off_c) - c;
        const int32_t tidx = (st + off_t) - n_blks;
        if (wave_s == 3u && lane == 63u) {
            *n_tarefas_out = tidx + n_blks;
        }
        if (c > 0) {
            const int32_t meu_e = int32_t(tid);
            tarefas_e_out[tidx] = meu_e;
            tarefas_m0_out[tidx] = m0;
            tarefas_cnt_out[tidx] = c;
            if (c == 1) {
                tok_ord_out[m0] = int64_t(t_first);
                w_ord_out[m0] = w_first;
            } else {
                int32_t pos = m0;
                while (mask != 0u) {
                    const uint32_t t = uint32_t(__builtin_ctz(mask));
                    mask &= (mask - 1u);
                    tok_ord_out[pos] = int64_t(t);
                    w_ord_out[pos] = buscar_peso_expert_top8_lds(lds.rt.top_e_8[t], lds.rt.top_w_8[t], meu_e);
                    ++pos;
                }
            }
        }
    }
}

// 6c-1c. Caminho MFMA 16×16×16 BF16 Split-K=8 intra-CTA com `K_TILE = 512`, swizzle XOR, `carregar_u4_nt` streaming
//        e depth-2 ping-pong `w_a[2]`/`w_b[2]` para `N > 3072`, `K % 512 == 0` e `2 <= L <= 16`:
//        - `L_CAP = 4` (`L <= 4`, `B=1`!): `LDS = 20.480 B` (`20 KiB`), `__launch_bounds__(512, 3)` -> 3 CTAs/CU
//          = 24 waves/CU = 768 slots (`N=12352` lança 772 CTAs), metade dos
//          loads de `A` (`wave < 4`), 4 `uint4` NT em voo/thread (64 B/thread = 4 KiB/wave = 32 KiB/CTA)!
//        - `L_CAP = 8` (`5 <= L <= 8`): `LDS = 24.576 B` (`24 KiB`, 2 CTAs/CU = 16 waves/CU).
//        - `L_CAP = 16` (`9 <= L <= 16`): `LDS = 32.768 B` (`32 KiB`, 2 CTAs/CU = 16 waves/CU).
// @llmdoc Salto v14 GEMM skinny `N>3072`: `L_CAP=4` (3 CTAs/CU) + `carregar_u4_nt` depth-2.
template <uint32_t L_CAP>
__global__ __launch_bounds__(512, (L_CAP == 4u) ? 3 : 2) void kernel_q4_gemm_skinny_mfma_sk8_k512_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t L,
    uint32_t N,
    uint32_t K
) {
    static_assert(L_CAP == 4u || L_CAP == 8u || L_CAP == 16u, "L_CAP must be 4, 8 or 16");
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t U64_STRIDE = 128u;
    constexpr uint32_t A_LOADS = (L_CAP == 16u) ? 2u : 1u;

    const uint32_t n_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 16u;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..7
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_CAP][64];
                uint64_t u64[L_CAP][U64_STRIDE];
            } a;
            union {
                uint4 u4[16][64];
                uint64_t u64[16][U64_STRIDE];
            } w;
        } tiles;
        float red[8][L_CAP][16];
    } lds;

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t col_u4 = lane;  // 0..63 -> 512 BF16 = 1024 B contíguos/wave!
    const uint32_t col_u4_sw = col_u4 ^ wave_s;
    const uint32_t wave_u4_base = wave_s * 8u;
    const uint32_t n_ktiles = K >> 9;

    const uint32_t n_glob0 = n_base + wave_s;
    const uint32_t n_glob1 = n_base + wave_s + 8u;
    const uint32_t w_row0 = wave_s;
    const uint32_t w_row1 = wave_s + 8u;
    const bool ok_w0 = (n_glob0 < N);
    const bool ok_w1 = (n_glob1 < N);
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(ok_w0 ? n_glob0 : 0u) * K);
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(ok_w1 ? n_glob1 : 0u) * K);

    // Ponteiros clamped branchless para `A` (linhas `>= L` são descartadas no epílogo): 0 `saveexec` e `vmcnt(2)` real!
    const uint32_t a_safe0 = (wave_s < L) ? wave_s : 0u;
    const uint4* a_ptr0 = reinterpret_cast<const uint4*>(A + uint64_t(a_safe0) * K) + col_u4;
    const uint32_t a_safe1 = (wave_s + 8u < L) ? (wave_s + 8u) : 0u;
    const uint4* a_ptr1 = reinterpret_cast<const uint4*>(A + uint64_t(a_safe1) * K) + col_u4;

    auto gravar_a_tiles = [&](const uint4& ra_v0, const uint4& ra_v1) {
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) {
                lds.tiles.a.u4[wave_s][col_u4_sw] = ra_v0;
            }
        } else {
            lds.tiles.a.u4[wave_s][col_u4_sw] = ra_v0;
            if constexpr (A_LOADS == 2u) {
                lds.tiles.a.u4[wave_s + 8u][col_u4_sw] = ra_v1;
            }
        }
    };

    auto carregar_a_par = [&](uint32_t k_off, uint4& d0, uint4& d1) {
        const uint32_t u4_off = k_off >> 3;
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) {
                d0 = a_ptr0[u4_off];
            }
        } else if constexpr (A_LOADS == 1u) {
            d0 = a_ptr0[u4_off];
        } else {
            d0 = a_ptr0[u4_off];
            d1 = a_ptr1[u4_off];
        }
    };

    auto carregar_w_par_nt = [&](uint32_t k_off, uint4& d0, uint4& d1) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        d0 = carregar_u4_nt(w_ptr0 + u4_off);
        d1 = carregar_u4_nt(w_ptr1 + u4_off);
    };

    uint4 reg_a0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 reg_a1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wa0, wa1, wb0, wb1;

    const uint32_t a_row = (L_CAP == 4u) ? (off16 & 3u) : ((L_CAP == 8u) ? (off16 & 7u) : off16);
    const uint32_t a_row_sw7 = a_row & 7u;
    const uint32_t off16_sw7 = off16 & 7u;

    auto executar_passo = [&](const uint4& wc0, const uint4& wc1, uint32_t k_a_next, bool tem_a_next,
                              uint4& wp0, uint4& wp1, uint32_t k_w_pref, bool tem_w_pref) {
        lds.tiles.w.u4[w_row0][col_u4_sw] = wc0;
        lds.tiles.w.u4[w_row1][col_u4_sw] = wc1;
        gravar_a_tiles(reg_a0, reg_a1);
        __syncthreads();

        if (tem_a_next) {
            carregar_a_par(k_a_next, reg_a0, reg_a1);
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            carregar_w_par_nt(k_w_pref, wp0, wp1);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u4_m = wave_u4_base + (mk << 2) + grupo;
            const uint4 b_w = lds.tiles.w.u4[off16][col_u4_m ^ off16_sw7];
            const uint4 a_x = lds.tiles.a.u4[a_row][col_u4_m ^ a_row_sw7];
            acc = mfma_f32_16x16x32_bf16_cdna4(a_x, b_w, acc);
        }
        __syncthreads();
    };

    if (n_ktiles == 4u) {
        if constexpr (L_CAP == 4u) {
            carregar_a_par(0u, reg_a0, reg_a1);
            asm volatile("" ::: "memory");
            carregar_w_par_nt(0u, wa0, wa1);
            carregar_w_par_nt(1u * K_TILE, wb0, wb1);
            executar_passo(wa0, wa1, 1u * K_TILE, true,  wa0, wa1, 2u * K_TILE, true);
            executar_passo(wb0, wb1, 2u * K_TILE, true,  wb0, wb1, 3u * K_TILE, true);
            executar_passo(wa0, wa1, 3u * K_TILE, true,  wa0, wa1, 0u,          false);
            executar_passo(wb0, wb1, 0u,          false, wb0, wb1, 0u,          false);
        } else {
            auto computar_mfma = [&]() {
                #pragma unroll
                for (uint32_t mk = 0u; mk < 2u; ++mk) {
                    const uint32_t col_u4_m = wave_u4_base + (mk << 2) + grupo;
                    const uint4 b_w = lds.tiles.w.u4[off16][col_u4_m ^ off16_sw7];
                    const uint4 a_x = lds.tiles.a.u4[a_row][col_u4_m ^ a_row_sw7];
                    acc = mfma_f32_16x16x32_bf16_cdna4(a_x, b_w, acc);
                }
            };

            uint4 ra0_0 = {}, ra0_1 = {}, ra1_0 = {}, ra1_1 = {}, ra2_0 = {}, ra2_1 = {}, ra3_0 = {}, ra3_1 = {};
            carregar_a_par(0u * K_TILE, ra0_0, ra0_1);
            carregar_a_par(1u * K_TILE, ra1_0, ra1_1);
            carregar_a_par(2u * K_TILE, ra2_0, ra2_1);
            carregar_a_par(3u * K_TILE, ra3_0, ra3_1);
            asm volatile("" ::: "memory");
            uint4 w0_0, w0_1, w1_0, w1_1, w2_0, w2_1, w3_0, w3_1;
            carregar_w_par_nt(0u * K_TILE, w0_0, w0_1);
            carregar_w_par_nt(1u * K_TILE, w1_0, w1_1);
            carregar_w_par_nt(2u * K_TILE, w2_0, w2_1);
            carregar_w_par_nt(3u * K_TILE, w3_0, w3_1);

            auto passo_l8_16 = [&](const uint4& wc0, const uint4& wc1, const uint4& rv0, const uint4& rv1) {
                lds.tiles.w.u4[w_row0][col_u4_sw] = wc0;
                lds.tiles.w.u4[w_row1][col_u4_sw] = wc1;
                gravar_a_tiles(rv0, rv1);
                __syncthreads();
                computar_mfma();
                __syncthreads();
            };
            passo_l8_16(w0_0, w0_1, ra0_0, ra0_1);
            passo_l8_16(w1_0, w1_1, ra1_0, ra1_1);
            passo_l8_16(w2_0, w2_1, ra2_0, ra2_1);
            passo_l8_16(w3_0, w3_1, ra3_0, ra3_1);
        }
    } else {
        carregar_a_par(0u, reg_a0, reg_a1);
        asm volatile("" ::: "memory");
        carregar_w_par_nt(0u, wa0, wa1);
        if (n_ktiles > 1u) {
            carregar_w_par_nt(K_TILE, wb0, wb1);
        }
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_passo(wa0, wa1, (kt + 1u) * K_TILE, true,
                           wa0, wa1, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles));
            executar_passo(wb0, wb1, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles),
                           wb0, wb1, (kt + 3u) * K_TILE, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_passo(wa0, wa1, 0u, false, wa0, wa1, 0u, false);
        }
    }

    if constexpr (L_CAP == 4u) {
        if (grupo == 0u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][reg][off16] = acc[reg];
            }
        }
    } else if constexpr (L_CAP == 8u) {
        if (grupo < 2u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
            }
        }
    } else {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l_loc = (grupo << 2) + reg;
            lds.red[wave_s][l_loc][off16] = acc[reg];
        }
    }
    __syncthreads();

    if (tid < L * 16u) {
        const uint32_t l_loc = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float s0 = (lds.red[0][l_loc][n_loc] + lds.red[1][l_loc][n_loc]) +
                             (lds.red[2][l_loc][n_loc] + lds.red[3][l_loc][n_loc]);
            const float s1 = (lds.red[4][l_loc][n_loc] + lds.red[5][l_loc][n_loc]) +
                             (lds.red[6][l_loc][n_loc] + lds.red[7][l_loc][n_loc]);
            C[uint64_t(l_loc) * N + n_glob] = f32_para_bf16_rne(s0 + s1);
        }
    }
}

// 6c-1d. CDNA4 (`gfx950`) GEMM skinny `17 <= L <= 32, N > 3072, K % 256 == 0` (`B = 8`, `in_proj` `N = 12352`):
//        `N_COLS = 32` (`SK4 × SN2`, `Block = 512` = 8 waves, `__launch_bounds__(512, 2)`, `lds_a[2]` 32 KiB +
//        `lds.w[8]` 16 KiB = `48 KiB` LDS -> `2 × 48 = 96 KiB <= 160 KiB`, `Occ = 2` = `512` slots simultâneos nas
//        `256` CUs da MI350X!): acomoda todos os `ceil(12352 / 32) = 386` CTAs em **1 única onda de hardware**
//        (eliminando a 2ª onda residual de `2` CTAs nas 30 camadas GDN!), 1 `__syncthreads()` por tile, pipeline
//        depth-4 NT (`w0..w3`) em `K = 2048` + laço genérico depth-2, `0-ULP` bit-exato, `<= 128 VGPRs` e 0 spill.
// @llmdoc CDNA4 (`gfx950`) GEMM skinny `B=8` (`17<=L<=32, N>3072`): `N_COLS=32` (`SK4×SN2`, `Block=512`, `Occ=2`,
//         `48 KiB` LDS -> `96 KiB <= 160 KiB`, `386 <= 512` slots = 1 onda única nas 256 CUs, depth-4 NT, `0-ULP`).
__global__ __launch_bounds__(512, 2) void kernel_q4_gemm_skinny_mfma_sk4n3_k256_l32_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t L,
    uint32_t N,
    uint32_t K
) {
    constexpr uint32_t K_TILE = 256u;

    const uint32_t n_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 32u;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7
    const uint32_t w_n = wave_s >> 2;   // 0..1 -> 2 tiles N de 16 (32 colunas/CTA)
    const uint32_t w_k = wave_s & 3u;   // 0..3 -> Split-K=4 (64 BF16 = 2 MFMAs 16x16x32/wave)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        uint4 u4[32][32];
        uint64_t u64[32][64];
    } lds_a[2];  // 32 KiB
    __shared__ union {
        union {
            uint4 u4[8][16][8];
            uint64_t u64[8][16][16];
        } w;     // 16 KiB -> total 48 KiB (2 × 48 = 96 KiB <= 160 KiB -> Occ=2!)
        float red[4][32][32];  // 16 KiB
    } lds;

    const uint32_t n_ktiles = K >> 8;

    const uint32_t a_row0 = tid >> 5;       // 0..15
    const uint32_t a_row1 = a_row0 + 16u;   // 16..31
    const uint32_t a_col_u4 = tid & 31u;    // 0..31
    const uint32_t a_u4_sw = a_col_u4 ^ a_row0;
    const uint4* a_ptr0 = reinterpret_cast<const uint4*>(A + uint64_t(a_row0 < L ? a_row0 : 0u) * K) + a_col_u4;
    const uint4* a_ptr1 = reinterpret_cast<const uint4*>(A + uint64_t(a_row1 < L ? a_row1 : 0u) * K) + a_col_u4;

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_u4_sw = w_c_u4 ^ w_r_sub;
    const uint32_t wn_row_base = w_n * 16u;
    const uint32_t wk_u4_base = w_k * 8u;

    const uint32_t n_glob0 = n_base + wn_row_base + r0;
    const uint32_t n_glob1 = n_base + wn_row_base + r1;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;

    auto gravar_a = [&](uint32_t buf, uint4 r0v, uint4 r1v) {
        lds_a[buf].u4[a_row0][a_u4_sw] = r0v;
        lds_a[buf].u4[a_row1][a_u4_sw] = r1v;
    };

    F32x4 acc0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t off16_7 = off16 & 7u;

    auto computar_mfma = [&](uint32_t cur_buf) {
        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_w_u4 = (mk << 2) + grupo;
            const uint4 b_w = lds.w.u4[wave_s][off16][col_w_u4 ^ off16_7];
            const uint32_t col_a_u4 = wk_u4_base + col_w_u4;
            const uint32_t a_sw = col_a_u4 ^ off16;
            const uint4 ax0 = lds_a[cur_buf].u4[off16][a_sw];
            const uint4 ax1 = lds_a[cur_buf].u4[16u + off16][a_sw];
            acc0 = mfma_f32_16x16x32_bf16_cdna4(ax0, b_w, acc0);
            acc1 = mfma_f32_16x16x32_bf16_cdna4(ax1, b_w, acc1);
        }
    };

    if (n_ktiles == 8u) {
        const uint4 ra0 = a_ptr0[0];
        const uint4 ra1 = a_ptr1[0];
        asm volatile("" ::: "memory");
        uint4 w0_0 = carregar_u4_nt(w_ptr0 + ((0u * K_TILE) >> 3));
        uint4 w0_1 = carregar_u4_nt(w_ptr1 + ((0u * K_TILE) >> 3));
        uint4 w1_0 = carregar_u4_nt(w_ptr0 + ((1u * K_TILE) >> 3));
        uint4 w1_1 = carregar_u4_nt(w_ptr1 + ((1u * K_TILE) >> 3));
        uint4 w2_0 = carregar_u4_nt(w_ptr0 + ((2u * K_TILE) >> 3));
        uint4 w2_1 = carregar_u4_nt(w_ptr1 + ((2u * K_TILE) >> 3));
        uint4 w3_0 = carregar_u4_nt(w_ptr0 + ((3u * K_TILE) >> 3));
        uint4 w3_1 = carregar_u4_nt(w_ptr1 + ((3u * K_TILE) >> 3));
        asm volatile("" ::: "memory");
        gravar_a(0u, ra0, ra1);
        uint4 rap0 = a_ptr0[(1u * K_TILE) >> 3];
        uint4 rap1 = a_ptr1[(1u * K_TILE) >> 3];
        __syncthreads();

        #define PASSO_D4_SK4N3(WC0, WC1, CUR_BUF, TEM_A_PEND, KT_A_NEXT, TEM_A_NEXT, KT_W_PREF, TEM_W_PREF, WP0, WP1) \
            do { \
                lds.w.u4[wave_s][r0][w_u4_sw] = (WC0); \
                lds.w.u4[wave_s][r1][w_u4_sw] = (WC1); \
                if (TEM_A_PEND) gravar_a((CUR_BUF) ^ 1u, rap0, rap1); \
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); \
                __builtin_amdgcn_wave_barrier(); \
                if (TEM_A_NEXT) { \
                    const uint32_t _off_a = ((KT_A_NEXT) * K_TILE) >> 3; \
                    rap0 = a_ptr0[_off_a]; \
                    rap1 = a_ptr1[_off_a]; \
                    __builtin_amdgcn_sched_barrier(0); \
                    asm volatile("" ::: "memory"); \
                } \
                if (TEM_W_PREF) { \
                    const uint32_t _off_w = ((KT_W_PREF) * K_TILE) >> 3; \
                    (WP0) = carregar_u4_nt(w_ptr0 + _off_w); \
                    (WP1) = carregar_u4_nt(w_ptr1 + _off_w); \
                    __builtin_amdgcn_sched_barrier(0); \
                } \
                computar_mfma(CUR_BUF); \
                __syncthreads(); \
            } while (0)

        PASSO_D4_SK4N3(w0_0, w0_1, 0u, true,  2u, true,  4u, true,  w0_0, w0_1);
        PASSO_D4_SK4N3(w1_0, w1_1, 1u, true,  3u, true,  5u, true,  w1_0, w1_1);
        PASSO_D4_SK4N3(w2_0, w2_1, 0u, true,  4u, true,  6u, true,  w2_0, w2_1);
        PASSO_D4_SK4N3(w3_0, w3_1, 1u, true,  5u, true,  7u, true,  w3_0, w3_1);
        PASSO_D4_SK4N3(w0_0, w0_1, 0u, true,  6u, true,  0u, false, w0_0, w0_1);
        PASSO_D4_SK4N3(w1_0, w1_1, 1u, true,  7u, true,  0u, false, w1_0, w1_1);
        PASSO_D4_SK4N3(w2_0, w2_1, 0u, true,  0u, false, 0u, false, w2_0, w2_1);
        PASSO_D4_SK4N3(w3_0, w3_1, 1u, false, 0u, false, 0u, false, w3_0, w3_1);
        #undef PASSO_D4_SK4N3
    } else {
        const uint4 ra0 = a_ptr0[0];
        const uint4 ra1 = a_ptr1[0];
        asm volatile("" ::: "memory");
        uint4 wa0 = carregar_u4_nt(w_ptr0);
        uint4 wa1 = carregar_u4_nt(w_ptr1);
        uint4 wb0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wb1 = make_uint4(0u, 0u, 0u, 0u);
        if (n_ktiles > 1u) {
            wb0 = carregar_u4_nt(w_ptr0 + (K_TILE >> 3));
            wb1 = carregar_u4_nt(w_ptr1 + (K_TILE >> 3));
        }
        asm volatile("" ::: "memory");
        gravar_a(0u, ra0, ra1);
        uint4 rap0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rap1 = make_uint4(0u, 0u, 0u, 0u);
        if (n_ktiles > 1u) {
            rap0 = a_ptr0[K_TILE >> 3];
            rap1 = a_ptr1[K_TILE >> 3];
        }
        __syncthreads();

        #define PASSO_D2_SK4N3(WC0, WC1, CUR_BUF, TEM_A_PEND, KT_PREF, TEM_PREF, WP0, WP1) \
            do { \
                lds.w.u4[wave_s][r0][w_u4_sw] = (WC0); \
                lds.w.u4[wave_s][r1][w_u4_sw] = (WC1); \
                if (TEM_A_PEND) gravar_a((CUR_BUF) ^ 1u, rap0, rap1); \
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); \
                __builtin_amdgcn_wave_barrier(); \
                if (TEM_PREF) { \
                    const uint32_t _off_p = ((KT_PREF) * K_TILE) >> 3; \
                    rap0 = a_ptr0[_off_p]; \
                    rap1 = a_ptr1[_off_p]; \
                    __builtin_amdgcn_sched_barrier(0); \
                    asm volatile("" ::: "memory"); \
                    (WP0) = carregar_u4_nt(w_ptr0 + _off_p); \
                    (WP1) = carregar_u4_nt(w_ptr1 + _off_p); \
                    __builtin_amdgcn_sched_barrier(0); \
                } \
                computar_mfma(CUR_BUF); \
                __syncthreads(); \
            } while (0)

        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            PASSO_D2_SK4N3(wa0, wa1, 0u, true, kt + 2u, (kt + 2u < n_ktiles), wa0, wa1);
            PASSO_D2_SK4N3(wb0, wb1, 1u, (kt + 2u < n_ktiles), kt + 3u, (kt + 3u < n_ktiles), wb0, wb1);
        }
        if ((n_ktiles & 1u) != 0u) {
            PASSO_D2_SK4N3(wa0, wa1, 0u, false, 0u, false, wa0, wa1);
        }
        #undef PASSO_D2_SK4N3
    }

    const uint32_t col_out = wn_row_base + off16;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l_loc = (grupo << 2) + reg;
        lds.red[w_k][l_loc][col_out] = acc0[reg];
        lds.red[w_k][16u + l_loc][col_out] = acc1[reg];
    }
    __syncthreads();

    const uint32_t l0 = tid >> 5;
    const uint32_t l1 = l0 + 16u;
    const uint32_t c0 = tid & 31u;
    const uint32_t n_glob = n_base + c0;
    if (n_glob < N) {
        if (l0 < L) {
            const float s = (lds.red[0][l0][c0] + lds.red[1][l0][c0]) +
                            (lds.red[2][l0][c0] + lds.red[3][l0][c0]);
            C[uint64_t(l0) * N + n_glob] = f32_para_bf16_rne(s);
        }
        if (l1 < L) {
            const float s = (lds.red[0][l1][c0] + lds.red[1][l1][c0]) +
                            (lds.red[2][l1][c0] + lds.red[3][l1][c0]);
            C[uint64_t(l1) * N + n_glob] = f32_para_bf16_rne(s);
        }
    }
}

// =================================================================================================
// 7. LM_HEAD + ARGMAX GREEDY FUNDIDO (`[V=248320, K=2048]`, 0 ESCRITA DE LOGITS NA HBM3!)
// =================================================================================================

// 7d. CABECA-PODA (`poda2 INT8 exata` para `lm_head_argmax`, `K = 2048`):
//     Lê `w_q8 [V, 2048]` (`int8`, 2× menos bytes na HBM3 que BF16!), aplica cota rigorosa
//     `B_v = (cota_v * N_l + 2^-20 * |Â_v| + 2^-100) * (1 + 2^-16)` por linha, filtra tiles de 16 linhas
//     via `__ballot`/`__popcll` (0 `atomicAdd`) e refina os poucos tiles sobreviventes em BF16 exato.
constexpr float kPoda2EscalaNorma = 1.0009765625f;          // 1 + 2^-10
constexpr float kPoda2LimiteNorma = 1.152921504606847e18f; // 2^60
constexpr float kPoda2EpsAbs = 9.5367431640625e-7f;        // 2^-20
constexpr float kPoda2Piso = 7.888609052210118e-31f;       // 2^-100
constexpr float kPoda2Folga = 1.0000152587890625f;         // 1 + 2^-16

// 7d. CABECA-PODA v2 (`poda2 INT8 exata` para `lm_head_argmax`, `K = 2048`):
//     Fase 1 `L == 1`: clona `l1_fase1_bf16` — `Grid = n_blks <= 256` (1 CTA/CU na MI350X, 0 cauda!), `Block = 512` (8 waves/CTA),
//     `x_f32[32]` em VGPRs (0 leitura de `lds_x`, 0 `__syncthreads()` inicial, norma L2 via DPP), `carregar_u4_nt`
//     ping-pong de 2 linhas `w_a[2]`/`w_b[2]` (metade dos loads de BF16!), load coalescido de `w_escala`/`w_cota`
//     por tile de 16 linhas e apenas 1 `__syncthreads()` total!
// @llmdoc Salto v16 CABECA-PODA v2 Fase 1 `L=1`: `Grid<=256`, `Block=512`, `x_f32[32]` VGPR, `carregar_u4_nt` ping-pong 2 linhas.
__global__ __launch_bounds__(512, 2) void kernel_q4_lm_head_poda2_l1_fase1_i8(
    const uint16_t* __restrict__ mixed,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_lmax,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks,
    float* __restrict__ wave_lmax_out = nullptr
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..7
    const uint32_t lane = tid & 63u;

    __shared__ float lds_lmax[8];

    // Carrega todo `mixed[2048]` direto em `x_f32[32]` VGPRs alinhados a `w_q8` (`2 uint4`/lane = 32 int8) + norma L2 via DPP!
    const uint4* mx_u4 = reinterpret_cast<const uint4*>(mixed);
    float x_f32[32];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t q_idx = it * 64u + lane;
        const uint4 px0 = mx_u4[q_idx * 2u + 0u];
        const uint4 px1 = mx_u4[q_idx * 2u + 1u];
        const uint32_t ax[8] = {px0.x, px0.y, px0.z, px0.w, px1.x, px1.y, px1.z, px1.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float v0 = bf16_para_f32(uint16_t(ax[j]));
            const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            x_f32[it * 16u + j * 2u + 0u] = v0;
            x_f32[it * 16u + j * 2u + 1u] = v1;
            sq = fmaf(v0, v0, sq);
            sq = fmaf(v1, v1, sq);
        }
    }
    sq = reduzir_soma_wave64(sq);
    float n_norm = sqrtf(sq + kPoda2Piso) * kPoda2EscalaNorma;
    if (!isfinite(n_norm) || n_norm > kPoda2LimiteNorma) n_norm = INFINITY;

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);

    float best_lmax = -INFINITY;

    auto carregar_linha_q8 = [&](uint32_t v_row, uint4 (&dst)[2]) {
        const uint4* wq_u4 = reinterpret_cast<const uint4*>(w_q8 + uint64_t(v_row) * 2048u);
        dst[0] = carregar_u4_nt(wq_u4 + lane);
        dst[1] = carregar_u4_nt(wq_u4 + 64u + lane);
    };

    #pragma unroll 1
    for (uint32_t t_id = cta_tile_ini + wave; t_id < cta_tile_fim; t_id += 8u) {
        const uint32_t v_ini = t_id << 4;
        const uint32_t v_fim = (v_ini + 16u < V) ? (v_ini + 16u) : V;
        const uint32_t n_rows = v_fim - v_ini;

        // Load 100% coalescido (64 B) de `w_escala` e `w_cota` nos lanes `0..15`!
        const float esc_lane = (lane < n_rows) ? w_escala[v_ini + lane] : 0.0f;
        const float cota_lane = (lane < n_rows) ? w_cota[v_ini + lane] : 0.0f;

        float sup_tile = -INFINITY;

        auto avaliar_linha = [&](const uint4 (&w)[2], uint32_t row_loc) {
            float acc = 0.0f;
            acc = dot_f32x16_i8_acc(&x_f32[0], w[0], acc);
            acc = dot_f32x16_i8_acc(&x_f32[16], w[1], acc);
            acc = reduzir_soma_wave64(acc);
            const float esc_v = ler_lane_f32(esc_lane, int(row_loc));
            const float cota_v = ler_lane_f32(cota_lane, int(row_loc));
            if (lane == 0u) {
                const float a_est = acc * esc_v;
                const float b_err = (cota_v * n_norm + kPoda2EpsAbs * fabsf(a_est) + kPoda2Piso) * kPoda2Folga;
                const float inf_v = a_est - b_err;
                const float sup_v = a_est + b_err;
                if (!isnan(inf_v)) best_lmax = fmaxf(best_lmax, inf_v);
                const float sup_safe =
                    (isnan(sup_v) || isnan(a_est) || isnan(b_err) || !isfinite(n_norm)) ? NAN : sup_v;
                sup_tile = fmaxf_prop_nan(sup_tile, sup_safe);
            }
        };

        if (n_rows == 16u) {
            uint4 w_a[2];
            uint4 w_b[2];
            carregar_linha_q8(v_ini, w_a);
            #pragma unroll
            for (uint32_t r = 0u; r < 14u; r += 2u) {
                carregar_linha_q8(v_ini + r + 1u, w_b);
                avaliar_linha(w_a, r);
                carregar_linha_q8(v_ini + r + 2u, w_a);
                avaliar_linha(w_b, r + 1u);
            }
            carregar_linha_q8(v_ini + 15u, w_b);
            avaliar_linha(w_a, 14u);
            avaliar_linha(w_b, 15u);
        } else if (n_rows > 0u) {
            uint4 w_a[2];
            uint4 w_b[2];
            carregar_linha_q8(v_ini, w_a);
            for (uint32_t r = 0u; r < n_rows; ++r) {
                if (r + 1u < n_rows) {
                    carregar_linha_q8(v_ini + r + 1u, w_b);
                }
                avaliar_linha(w_a, r);
                if (r + 1u < n_rows) {
                    w_a[0] = w_b[0];
                    w_a[1] = w_b[1];
                }
            }
        }
        if (lane == 0u) {
            tile_sup[t_id] = sup_tile;
        }
    }

    if (lane == 0u) lds_lmax[wave] = best_lmax;
    __syncthreads();  // ÚNICA barreira `__syncthreads()` do kernel!

    if (blk_lmax != nullptr && tid == 0u) {
        float lm = lds_lmax[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            lm = fmaxf(lm, lds_lmax[w]);
        }
        blk_lmax[bid] = lm;
    }
    if (wave_lmax_out != nullptr && tid < 16u) {
        wave_lmax_out[uint64_t(bid) * 16u + tid] = (tid < 8u) ? lds_lmax[tid] : -INFINITY;
    }
}

// 7e-l4. Fase 1 `poda2 v2` para `2 <= L <= 4` (`B = 1`!): clona `mfma_l4_fase1_bf16` — `Grid = n_blks <= 256`,
//        `Block = 1024` (16 waves/CTA), `lds_x[4][512]` carregado 1× + norma `N_l` fundida na mesma carga (**apenas
//        2 `__syncthreads()` totais** vs 72!), `carregar_u4_nt` ping-pong de `2 uint4`/wave por `K=128`, desempacotando
//        INT8 -> BF16 em `lds_w[16][16][16]` wave-privado (0 barreira cross-wave!), <= 128 VGPRs, 0 spill.
// @llmdoc Salto v16 CABECA-PODA v2 Fase 1 `2<=L<=4`: `Block=1024`, `lds_x` + norma fundidos (2 barreiras totais),
//         `carregar_u4_nt` ping-pong `2 uint4`/wave e `lds_w[16][16][16]` wave-privado.
__global__ __launch_bounds__(1024, 1) void kernel_q4_lm_head_poda2_mfma_l4_fase1_i8(
    const uint16_t* __restrict__ mixed,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_lmax,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks,
    float* __restrict__ wave_lmax_out = nullptr
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;     // 0..15
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;    // 0..63
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    alignas(16) __shared__ uint4 lds_x[4][256];       // 16.384 B (swizzle XOR, carregado 1 única vez!)
    alignas(16) __shared__ uint2 lds_w[16][16][16];   // 32.768 B (2 KiB INT8 privado/wave -> todo K=128 de 1×!)
    __shared__ float lds_sq[4][4];                    //     64 B (4 waves/token)
    __shared__ float lds_lmax[16][4];                 //    256 B -> total 49.472 B <= 64 KiB!

    // Carga única de `x[4][2048]` + soma dos quadrados para norma `N_l` fundida na mesma carga!
    {
        const uint32_t l = tid >> 8;        // 0..3
        const uint32_t x_u4 = tid & 255u;   // 0..255 -> 2048 BF16
        const uint32_t w_in_l = (tid >> 6) & 3u;
        const uint4 rx = (l < L)
            ? reinterpret_cast<const uint4*>(mixed + uint64_t(l) * 2048u)[x_u4]
            : make_uint4(0u, 0u, 0u, 0u);
        lds_x[l][x_u4 ^ l] = rx;

        const uint32_t ax[4] = {rx.x, rx.y, rx.z, rx.w};
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v0 = bf16_para_f32(uint16_t(ax[j]));
            const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            sq = fmaf(v0, v0, sq);
            sq = fmaf(v1, v1, sq);
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) lds_sq[l][w_in_l] = sq;
    }
    __syncthreads();  // Barreira #1: `lds_x` e `lds_sq` prontos (única antes do laço V inteiro!).

    // Salto v24 (Wave 9A): 1 único `sqrtf` paralelo nas lanes `0..L-1` + `ler_lane_f32` (elimina 3 `sqrtf` seriais!).
    float n_norm_lane = 0.0f;
    if (lane < L) {
        const float soma_sq = (lds_sq[lane][0] + lds_sq[lane][1]) + (lds_sq[lane][2] + lds_sq[lane][3]);
        float nv = sqrtf(soma_sq + kPoda2Piso) * kPoda2EscalaNorma;
        if (!isfinite(nv) || nv > kPoda2LimiteNorma) nv = INFINITY;
        n_norm_lane = nv;
    }
    float n_norm[4];
    #pragma unroll
    for (uint32_t l = 0u; l < 4u; ++l) {
        n_norm[l] = ler_lane_f32(n_norm_lane, int(l));
    }

    float best_lmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / 16u;

    const uint32_t w_r_sub = lane >> 3;   // 0..7 -> 8 linhas em paralelo
    const uint32_t w_c_u4 = lane & 7u;    // 0..7 -> 128 B contíguos (1 cacheline cheia de `w_q8`!)
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_c_swz = (w_c_u4 ^ r0) * 2u;
    const uint32_t off16_lo = off16 & 7u;
    const uint32_t half_sw = (grupo & 1u) ^ (off16 >> 3);
    const uint32_t grp_hi = grupo >> 1;
    const uint32_t a_row = off16 & 3u;

    auto carregar_k128 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[2]) {
        const uint32_t v_row0 = tile_id * 16u + r0;
        const uint32_t v_row1 = tile_id * 16u + r1;
        const uint32_t safe_v0 = (v_row0 < V) ? v_row0 : 0u;
        const uint32_t safe_v1 = (v_row1 < V) ? v_row1 : 0u;
        const uint32_t u4_off = (k_base >> 4) + w_c_u4;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v0) * 2048u) + u4_off);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v1) * 2048u) + u4_off);
    };

    // CDNA4 (`gfx950`): 4× `mfma_f32_16x16x32_bf16_u64_cdna4` (2× menos MFMAs e `ds_read_b64`+`ds_read_b128` 0-conflito!).
    auto executar_k128 = [&](const uint4& q0, const uint4& q1, uint32_t k_u4_base, F32x4& acc) {
        *reinterpret_cast<uint4*>(&lds_w[wave_s][r0][w_c_swz]) = q0;
        *reinterpret_cast<uint4*>(&lds_w[wave_s][r1][w_c_swz]) = make_uint4(q1.z, q1.w, q1.x, q1.y);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        uint2 qw[4];
        uint4 ax[4];
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t c_u4 = (mk << 1) | grp_hi;
            const uint32_t col_x = k_u4_base + (mk << 2) + grupo;
            qw[mk] = lds_w[wave_s][off16][((c_u4 ^ off16_lo) << 1) | half_sw];
            ax[mk] = lds_x[a_row][col_x ^ a_row];
        }
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            acc = mfma_f32_16x16x32_bf16_u64_cdna4(
                ax[mk], i8x4_para_bf16x4_u64(qw[mk].x), i8x4_para_bf16x4_u64(qw[mk].y), acc
            );
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    if (w_tile_ini < w_tile_fim) {
        uint4 w_a[2];
        uint4 w_b[2];
        carregar_k128(w_tile_ini, 0u, w_a);

        #pragma unroll 1
        for (uint32_t tile_id = w_tile_ini; tile_id < w_tile_fim; ++tile_id) {
            F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (uint32_t kt = 0u; kt < 14u; kt += 2u) {
                carregar_k128(tile_id, (kt + 1u) * 128u, w_b);
                executar_k128(w_a[0], w_a[1], kt * 16u, acc);
                carregar_k128(tile_id, (kt + 2u) * 128u, w_a);
                executar_k128(w_b[0], w_b[1], (kt + 1u) * 16u, acc);
            }

            carregar_k128(tile_id, 15u * 128u, w_b);
            executar_k128(w_a[0], w_a[1], 14u * 16u, acc);
            if (tile_id + 1u < w_tile_fim) {
                carregar_k128(tile_id + 1u, 0u, w_a);
            }
            executar_k128(w_b[0], w_b[1], 15u * 16u, acc);

            if (grupo == 0u) {
                const uint32_t v_id = tile_id * 16u + off16;
                const float esc_v = (v_id < V) ? w_escala[v_id] : 0.0f;
                const float cota_v = (v_id < V) ? w_cota[v_id] : 0.0f;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    if (reg < L) {
                        const float nl = n_norm[reg];
                        float sup_v = -INFINITY;
                        if (v_id < V) {
                            const float a_est = acc[reg] * esc_v;
                            const float b_err =
                                (cota_v * nl + kPoda2EpsAbs * fabsf(a_est) + kPoda2Piso) * kPoda2Folga;
                            const float inf_v = a_est - b_err;
                            const float s_raw = a_est + b_err;
                            if (!isnan(inf_v)) best_lmax[reg] = fmaxf(best_lmax[reg], inf_v);
                            sup_v = (isnan(s_raw) || isnan(a_est) || isnan(b_err) || !isfinite(nl)) ? NAN : s_raw;
                        }
                        const float sup_t = reduzir_max_subwave16_prop_nan(sup_v);
                        if (off16 == 0u && tile_id < n_tiles) {
                            tile_sup[uint64_t(reg) * n_tiles + tile_id] = sup_t;
                        }
                    }
                }
            }
        }
    }

    if (grupo == 0u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            if (reg < L) {
                float lm = best_lmax[reg];
                lm = fmaxf(lm, dpp_mover_f32<kDppXor1>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppXor2>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppMeioEspelho>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppEspelho>(lm));
                if (off16 == 0u) lds_lmax[wave_s][reg] = lm;
            }
        }
    }
    __syncthreads();  // Barreira #2 (última!): reduz 16 waves em ordem fixa `0..15`.

    if (blk_lmax != nullptr && tid < L) {
        float lm = lds_lmax[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            lm = fmaxf(lm, lds_lmax[w][tid]);
        }
        blk_lmax[uint64_t(tid) * n_blks + bid] = lm;
    }
    if (wave_lmax_out != nullptr && tid < 64u) {
        const uint32_t l_out = tid >> 4;
        const uint32_t w_out = tid & 15u;
        if (l_out < L) {
            wave_lmax_out[(uint64_t(l_out) * n_blks + bid) * 16u + w_out] = lds_lmax[w_out][l_out];
        }
    }
}

// 7e-l8. Fase 1 `poda2 v2` dedicada para `5 <= L <= 8` (`B=8` draft `L=8` e `B=1` Lookup `T=8`!):
//        `Grid = n_blks <= 256`, `Block = 1024` (16 waves/CU = 2× ocupação de `<1u>`!), `lds_x[8][512]` (`32 KiB`,
//        inteiro carregado 1 única vez com norma `N_l` fundida = **apenas 2 `__syncthreads()` totais** vs 34 em `<1u>`!),
//        `lds_w[16][16][16]` em `uint32_t` INT8 (`16 KiB`, metade da largura de banda LDS + conversão `i8->bf16` oculta
//        atrás da latência MFMA!), 1 único `F32x4 acc` por tile (`grupo < 2u` cobre `l = 0..7`).
// @llmdoc Salto v19 CABECA-PODA v2 Fase 1 `5<=L<=8`: `Block=1024` (16 waves/CU), `lds_x[8][512]` residente (`32 KiB`)
//         + `lds_w[16][16][16]` INT8 (`16 KiB`) = `48,6 KiB` LDS, 2 barreiras totais, <= 128 VGPRs, 0 spill.
//         Paridade exata D-R32-1 vale para o argmax final (com margem de folga `1 + 2^-10`), enquanto os valores
//         intermediários `n_norm`, `tile_sup` e `blk_lmax` podem diferir de `<1u>` na última ULP pela ordem de soma em 2 waves.
__global__ __launch_bounds__(1024, 1) void kernel_q4_lm_head_poda2_mfma_l8_fase1_i8(
    const uint16_t* __restrict__ mixed,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_lmax,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks,
    float* __restrict__ wave_lmax_out = nullptr
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;     // 0..15
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;    // 0..63
    const uint32_t grupo = lane >> 4;   // 0..3 (`grupo=0` -> l=0..3, `grupo=1` -> l=4..7)
    const uint32_t off16 = lane & 15u;  // 0..15

    // Salto v24 (Wave 9A): `lds_u` em union (`32.768 B` + `lds_x` `32.768 B` = `65.536 B` exatos!) permite
    // `w[16][16][32]` inteiro por wave -> 2 `ds_write_b128` sem `if (w_c_u4 < 4u)`, metade das barreiras `lgkmcnt(0)`
    // no hot loop e 0 conflito de banco 1-way na leitura, mais 1 único `sqrtf` paralelo no prólogo!
    alignas(16) __shared__ uint4 lds_x[8][256];  // 32.768 B (swizzle XOR, carregado 1 única vez!)
    alignas(16) __shared__ union {
        uint2 w[16][16][16];                     // 32.768 B (2 KiB INT8 privado/wave -> todo K=128 de 1×!)
        float sq[8][2];                          //     64 B (2 waves/token)
        float lmax[16][8];                       //    512 B -> total 65.536 B (`64,0 KiB`!)
    } lds_u;

    // Carga única de `x[8][2048]` (2 `uint4` coalescidos/thread) + norma `N_l` fundida na mesma carga!
    {
        const uint32_t l = tid >> 7;         // 0..7 (2 waves = 128 threads/token)
        const uint32_t sub_w = (tid >> 6) & 1u;
        const uint32_t x_u4_0 = tid & 127u;  // 0..127
        const uint32_t x_u4_1 = x_u4_0 + 128u;
        uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rx1 = make_uint4(0u, 0u, 0u, 0u);
        if (l < L) {
            const uint4* mx_row = reinterpret_cast<const uint4*>(mixed + uint64_t(l) * 2048u);
            rx0 = mx_row[x_u4_0];
            rx1 = mx_row[x_u4_1];
        }
        lds_x[l][x_u4_0 ^ l] = rx0;
        lds_x[l][x_u4_1 ^ l] = rx1;

        const uint32_t ax[8] = {rx0.x, rx0.y, rx0.z, rx0.w, rx1.x, rx1.y, rx1.z, rx1.w};
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v0 = bf16_para_f32(uint16_t(ax[j]));
            const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            sq = fmaf(v0, v0, sq);
            sq = fmaf(v1, v1, sq);
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) lds_u.sq[l][sub_w] = sq;
    }
    __syncthreads();  // Barreira #1: `lds_x` e `lds_u.sq` prontos!

    // 1 único `sqrtf` paralelo nas lanes `0..L-1` + broadcast via `ler_lane_f32` (elimina 3 `sqrtf` seriais!).
    float n_norm_lane = 0.0f;
    if (lane < L) {
        const float soma_sq = lds_u.sq[lane][0] + lds_u.sq[lane][1];
        float nv = sqrtf(soma_sq + kPoda2Piso) * kPoda2EscalaNorma;
        if (!isfinite(nv) || nv > kPoda2LimiteNorma) nv = INFINITY;
        n_norm_lane = nv;
    }
    float n_norm[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const float n0 = ler_lane_f32(n_norm_lane, int(reg));
        const float n1 = ler_lane_f32(n_norm_lane, int(4u + reg));
        n_norm[reg] = (grupo == 0u) ? n0 : ((grupo == 1u) ? n1 : 0.0f);
    }
    __syncthreads();  // Garante leitura completa de `lds_u.sq` antes do reuso da union como `lds_u.w`!

    float best_lmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / 16u;

    const uint32_t w_r_sub = lane >> 3;   // 0..7 -> 8 linhas em paralelo
    const uint32_t w_c_u4 = lane & 7u;    // 0..7 -> 128 B contíguos (1 cacheline cheia de `w_q8`!)
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_c_swz = (w_c_u4 ^ r0) * 2u;
    const uint32_t off16_lo = off16 & 7u;
    const uint32_t half_sw = (grupo & 1u) ^ (off16 >> 3);
    const uint32_t grp_hi = grupo >> 1;
    const uint32_t a_row = off16 & 7u;

    auto carregar_k128 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[2]) {
        const uint32_t v_row0 = tile_id * 16u + r0;
        const uint32_t v_row1 = tile_id * 16u + r1;
        const uint32_t safe_v0 = (v_row0 < V) ? v_row0 : 0u;
        const uint32_t safe_v1 = (v_row1 < V) ? v_row1 : 0u;
        const uint32_t u4_off = (k_base >> 4) + w_c_u4;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v0) * 2048u) + u4_off);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v1) * 2048u) + u4_off);
    };

    // CDNA4 (`gfx950`): 4× `mfma_f32_16x16x32_bf16_u64_cdna4` (mantém <= 120 VGPRs, 0 spill, 0 priv!).
    auto executar_k128 = [&](uint4 q0, uint4 q1, uint32_t k_u4_base, F32x4& acc) {
        *reinterpret_cast<uint4*>(&lds_u.w[wave_s][r0][w_c_swz]) = q0;
        *reinterpret_cast<uint4*>(&lds_u.w[wave_s][r1][w_c_swz]) = make_uint4(q1.z, q1.w, q1.x, q1.y);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll 1
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t c_u4 = (mk << 1) | grp_hi;
            const uint2 qw = lds_u.w[wave_s][off16][((c_u4 ^ off16_lo) << 1) | half_sw];
            const uint4 ax = lds_x[a_row][(k_u4_base + (mk << 2) + grupo) ^ a_row];
            acc = mfma_f32_16x16x32_bf16_u64_cdna4(
                ax, i8x4_para_bf16x4_u64(qw.x), i8x4_para_bf16x4_u64(qw.y), acc
            );
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    if (w_tile_ini < w_tile_fim) {
        uint4 w_a[2];
        uint4 w_b[2];
        carregar_k128(w_tile_ini, 0u, w_a);

        #pragma unroll 1
        for (uint32_t tile_id = w_tile_ini; tile_id < w_tile_fim; ++tile_id) {
            F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (uint32_t kt = 0u; kt < 14u; kt += 2u) {
                carregar_k128(tile_id, (kt + 1u) * 128u, w_b);
                executar_k128(w_a[0], w_a[1], kt * 16u, acc);
                carregar_k128(tile_id, (kt + 2u) * 128u, w_a);
                executar_k128(w_b[0], w_b[1], (kt + 1u) * 16u, acc);
            }

            carregar_k128(tile_id, 15u * 128u, w_b);
            executar_k128(w_a[0], w_a[1], 14u * 16u, acc);
            if (tile_id + 1u < w_tile_fim) {
                carregar_k128(tile_id + 1u, 0u, w_a);
            }
            executar_k128(w_b[0], w_b[1], 15u * 16u, acc);

            if (grupo < 2u) {
                const uint32_t v_id = tile_id * 16u + off16;
                const float esc_v = (v_id < V) ? w_escala[v_id] : 0.0f;
                const float cota_v = (v_id < V) ? w_cota[v_id] : 0.0f;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (grupo << 2) + reg;
                    if (l < L) {
                        const float nl = n_norm[reg];
                        float sup_v = -INFINITY;
                        if (v_id < V) {
                            const float a_est = acc[reg] * esc_v;
                            const float b_err =
                                (cota_v * nl + kPoda2EpsAbs * fabsf(a_est) + kPoda2Piso) * kPoda2Folga;
                            const float inf_v = a_est - b_err;
                            const float s_raw = a_est + b_err;
                            if (!isnan(inf_v)) best_lmax[reg] = fmaxf(best_lmax[reg], inf_v);
                            sup_v = (isnan(s_raw) || isnan(a_est) || isnan(b_err) || !isfinite(nl)) ? NAN : s_raw;
                        }
                        const float sup_t = reduzir_max_subwave16_prop_nan(sup_v);
                        if (off16 == 0u && tile_id < n_tiles) {
                            tile_sup[uint64_t(l) * n_tiles + tile_id] = sup_t;
                        }
                    }
                }
            }
        }
    }

    // Garante que todas as waves concluíram o uso de `lds_u.w` antes do reuso da union como `lds_u.lmax`.
    __syncthreads();

    if (grupo < 2u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (grupo << 2) + reg;
            if (l < L) {
                float lm = best_lmax[reg];
                lm = fmaxf(lm, dpp_mover_f32<kDppXor1>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppXor2>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppMeioEspelho>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppEspelho>(lm));
                if (off16 == 0u) lds_u.lmax[wave_s][l] = lm;
            }
        }
    }
    __syncthreads();  // Reduz 16 waves em ordem fixa `0..15`.

    if (blk_lmax != nullptr && tid < L) {
        float lm = lds_u.lmax[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            lm = fmaxf(lm, lds_u.lmax[w][tid]);
        }
        blk_lmax[uint64_t(tid) * n_blks + bid] = lm;
    }
    if (wave_lmax_out != nullptr && tid < 128u) {
        const uint32_t l_out = tid >> 4;
        const uint32_t w_out = tid & 15u;
        if (l_out < L) {
            wave_lmax_out[(uint64_t(l_out) * n_blks + bid) * 16u + w_out] = lds_u.lmax[w_out][l_out];
        }
    }
}

// 7e. Fase 1 `poda2 v2` CDNA4 (`gfx950`) para `9 <= L <= 16` (`M_TILES = 1`, `Block = 1024`) e `17 <= L <= 32`
//     (`M_TILES = 2`, `Block = 1024`): `Grid = n_blks <= 256`, `16` waves/CU, `lds_x[L_MAX][256]` (`uint4`: `64 KiB`
//     em `M=1` / `128 KiB` em `M=2`) **100% residente em LDS** carregado 1 única vez fundido à norma `N_l` (1 única
//     barreira antes do laço `V`, **0 barreiras dentro do laço `V`** e **0 releituras de `mixed`**!), `lds.w[16][16][8]`
//     INT8 privado/wave (`16 KiB`, total `80,1 KiB` em `M=1` e `144,1 KiB` em `M=2`, ambos `<= 160 KiB`!), MFMA nativa
//     CDNA4 `mfma_f32_16x16x32_bf16_u64_cdna4` e ping-pong `carregar_u4_nt` `w_a[2]`/`w_b[2]`, `<= 128` VGPRs, `0` AGPR, `0` spill.
// @llmdoc CDNA4 (`gfx950`) CABECA-PODA v2 Fase 1 `9<=L<=16` (`<1u>`): `lds_x` 100% residente (`64 KiB` + `16 KiB` `lds.w`
//         = `80,1 KiB <= 160 KiB`), `0` barreiras no laço `V`, `0` releituras de `mixed`, `mfma_f32_16x16x32_bf16_u64_cdna4`,
//         `<= 128` VGPRs, `0` AGPR, `0` spill e paridade exata `0-ULP` / D-R32-1 no argmax/Top-K final via Fase 3 BF16.
template <uint32_t M_TILES>
__global__ __launch_bounds__(1024, 1) void kernel_q4_lm_head_poda2_mfma_fase1_i8(
    const uint16_t* __restrict__ mixed,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_lmax,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks,
    float* __restrict__ wave_lmax_out = nullptr
) {
    static_assert(M_TILES == 1u || M_TILES == 2u, "M_TILES must be 1 or 2");
    constexpr uint32_t L_MAX = M_TILES * 16u;
    constexpr uint32_t NW = 16u;

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ float lds_norm[L_MAX];
    alignas(16) __shared__ uint4 lds_x[L_MAX][256];  // M=1: 64 KiB; M=2: 128 KiB (100% residente, swizzle XOR!)
    alignas(16) __shared__ union {
        uint2 w[NW][16][8];                          // 16.384 B (1 KiB INT8 privado/wave, swizzle XOR 0-conflito)
        float lmax[NW][L_MAX];
    } lds;                                           // Total M=1: 80,1 KiB; M=2: 144,1 KiB <= 160 KiB!

    // 1. Carga única de `mixed[0..L_MAX-1][2048]` em `lds_x` (swizzle XOR) fundida à norma L2 `N_l` (1 única barreira!).
    for (uint32_t l = wave_s; l < L_MAX; l += NW) {
        const uint32_t l_sw = l & 15u;
        if (l < L) {
            const uint4* mx_u4 = reinterpret_cast<const uint4*>(mixed + uint64_t(l) * 2048u);
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t u4_col = it * 64u + lane;
                const uint4 px = mx_u4[u4_col];
                lds_x[l][u4_col ^ l_sw] = px;
                const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v0 = bf16_para_f32(uint16_t(ax[j]));
                    const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                    sq = fmaf(v0, v0, sq);
                    sq = fmaf(v1, v1, sq);
                }
            }
            sq = reduzir_soma_wave64(sq);
            if (lane == 0u) {
                float nv = sqrtf(sq + kPoda2Piso) * kPoda2EscalaNorma;
                if (!isfinite(nv) || nv > kPoda2LimiteNorma) nv = INFINITY;
                lds_norm[l] = nv;
            }
        } else {
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t u4_col = it * 64u + lane;
                lds_x[l][u4_col ^ l_sw] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (lane == 0u) lds_norm[l] = 0.0f;
        }
    }
    __syncthreads();  // Barreira #1: `lds_x` e `lds_norm` prontos (0 barreiras dentro do laço `V`!).

    float best_lmax[M_TILES][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            best_lmax[mt][reg] = -INFINITY;
        }
    }

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / NW;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / NW;

    const uint32_t w_r_sub = lane >> 3;        // 0..7
    const uint32_t w_c_u4 = lane & 7u;         // 0..7 -> 128 B contíguos (1 cacheline cheia de `w_q8`!)
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t c_half_u2 = (w_c_u4 & 3u) * 2u;
    const uint32_t off16_lo = off16 & 7u;

    auto carregar_k128 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[2]) {
        const uint32_t v_row0 = tile_id * 16u + r0;
        const uint32_t v_row1 = tile_id * 16u + r1;
        const uint32_t safe_v0 = (v_row0 < V) ? v_row0 : 0u;
        const uint32_t safe_v1 = (v_row1 < V) ? v_row1 : 0u;
        const uint32_t u4_off = (k_base >> 4) + w_c_u4;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v0) * 2048u) + u4_off);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v1) * 2048u) + u4_off);
    };

    // CDNA4 (`gfx950`): 2×2 `mfma_f32_16x16x32_bf16_u64_cdna4` direto sobre `lds_x` residente!
    auto executar_k128 = [&](const uint4& q0, const uint4& q1, uint32_t k_u4_base, F32x4 (&acc_nt)[M_TILES]) {
        if (w_c_u4 < 4u) {
            lds.w[wave_s][r0][(c_half_u2 + 0u) ^ r0] = make_uint2(q0.x, q0.y);
            lds.w[wave_s][r0][(c_half_u2 + 1u) ^ r0] = make_uint2(q0.z, q0.w);
            lds.w[wave_s][r1][(c_half_u2 + 0u) ^ r0] = make_uint2(q1.x, q1.y);
            lds.w[wave_s][r1][(c_half_u2 + 1u) ^ r0] = make_uint2(q1.z, q1.w);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const uint32_t col_x = k_u4_base + col_w;
            const uint2 qw = lds.w[wave_s][off16][col_w ^ off16_lo];
            const uint64_t bw_lo = i8x4_para_bf16x4_u64(qw.x);
            const uint64_t bw_hi = i8x4_para_bf16x4_u64(qw.y);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                const uint4 a_x = lds_x[(mt << 4) + off16][col_x ^ off16];
                acc_nt[mt] = mfma_f32_16x16x32_bf16_u64_cdna4(a_x, bw_lo, bw_hi, acc_nt[mt]);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        if (w_c_u4 >= 4u) {
            lds.w[wave_s][r0][(c_half_u2 + 0u) ^ r0] = make_uint2(q0.x, q0.y);
            lds.w[wave_s][r0][(c_half_u2 + 1u) ^ r0] = make_uint2(q0.z, q0.w);
            lds.w[wave_s][r1][(c_half_u2 + 0u) ^ r0] = make_uint2(q1.x, q1.y);
            lds.w[wave_s][r1][(c_half_u2 + 1u) ^ r0] = make_uint2(q1.z, q1.w);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const uint32_t col_x = k_u4_base + 8u + col_w;
            const uint2 qw = lds.w[wave_s][off16][col_w ^ off16_lo];
            const uint64_t bw_lo = i8x4_para_bf16x4_u64(qw.x);
            const uint64_t bw_hi = i8x4_para_bf16x4_u64(qw.y);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                const uint4 a_x = lds_x[(mt << 4) + off16][col_x ^ off16];
                acc_nt[mt] = mfma_f32_16x16x32_bf16_u64_cdna4(a_x, bw_lo, bw_hi, acc_nt[mt]);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    if (w_tile_ini < w_tile_fim) {
        uint4 w_a[2];
        uint4 w_b[2];
        carregar_k128(w_tile_ini, 0u, w_a);

        #pragma unroll 1
        for (uint32_t tile_id = w_tile_ini; tile_id < w_tile_fim; ++tile_id) {
            F32x4 acc[M_TILES];
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            }

            #pragma unroll 1
            for (uint32_t kt = 0u; kt < 14u; kt += 2u) {
                carregar_k128(tile_id, (kt + 1u) * 128u, w_b);
                executar_k128(w_a[0], w_a[1], kt * 16u, acc);
                carregar_k128(tile_id, (kt + 2u) * 128u, w_a);
                executar_k128(w_b[0], w_b[1], (kt + 1u) * 16u, acc);
            }

            carregar_k128(tile_id, 15u * 128u, w_b);
            executar_k128(w_a[0], w_a[1], 14u * 16u, acc);
            if (tile_id + 1u < w_tile_fim) {
                carregar_k128(tile_id + 1u, 0u, w_a);
            }
            executar_k128(w_b[0], w_b[1], 15u * 16u, acc);

            if (tile_id < n_tiles) {
                const uint32_t v_id = tile_id * 16u + off16;
                const float esc_v = (v_id < V) ? w_escala[v_id] : 0.0f;
                const float cota_v = (v_id < V) ? w_cota[v_id] : 0.0f;
                #pragma unroll
                for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                        if (l < L) {
                            const float n_l = lds_norm[l];
                            float sup_v = -INFINITY;
                            if (v_id < V) {
                                const float a_est = acc[mt][reg] * esc_v;
                                const float b_err =
                                    (cota_v * n_l + kPoda2EpsAbs * fabsf(a_est) + kPoda2Piso) * kPoda2Folga;
                                const float inf_v = a_est - b_err;
                                const float s_raw = a_est + b_err;
                                if (!isnan(inf_v)) best_lmax[mt][reg] = fmaxf(best_lmax[mt][reg], inf_v);
                                sup_v = (isnan(s_raw) || isnan(a_est) || isnan(b_err) || !isfinite(n_l)) ? NAN : s_raw;
                            }
                            const float sup_t = reduzir_max_subwave16_prop_nan(sup_v);
                            if (off16 == 0u) {
                                tile_sup[uint64_t(l) * n_tiles + tile_id] = sup_t;
                            }
                        }
                    }
                }
            }
        }
    }

    __syncthreads();  // Barreira #2: encerra leitura de `lds.w` antes do reuso da union como `lds.lmax`.

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            if (l < L) {
                float lm = best_lmax[mt][reg];
                lm = fmaxf(lm, dpp_mover_f32<kDppXor1>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppXor2>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppMeioEspelho>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppEspelho>(lm));
                if (off16 == 0u) {
                    lds.lmax[wave_s][l] = lm;
                }
            }
        }
    }
    __syncthreads();  // Barreira #3 (última!)

    if (blk_lmax != nullptr && tid < L) {
        float lm = lds.lmax[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < NW; ++w) {
            lm = fmaxf(lm, lds.lmax[w][tid]);
        }
        blk_lmax[uint64_t(tid) * n_blks + bid] = lm;
    }
    if (wave_lmax_out != nullptr && tid < L_MAX * 16u) {
        const uint32_t l_out = tid >> 4;
        const uint32_t w_out = tid & 15u;
        if (l_out < L) {
            wave_lmax_out[(uint64_t(l_out) * n_blks + bid) * 16u + w_out] =
                (w_out < NW) ? lds.lmax[w_out][l_out] : -INFINITY;
        }
    }
}

// 7e-l32. Fase 1 `poda2 v2` dedicada para `17 <= L <= 32` (`B = 8` target `L = 32`!):
//         `Grid = n_blks <= 256`, `Block = 1024` (16 waves/CU), `K_TILE = 256` (apenas 8 iterações em K!),
//         `lds_x[2][32][64]` double-buffer (`32 KiB`, swizzle XOR 0-conflito, 100% das 1024 threads ativas = 1 `uint4`/thread),
//         `lds.w[16][16][16]` em `uint32_t` INT8 (`16 KiB`, 2× menos tráfego LDS e conversão `i8->bf16` reutilizada 2×
//         em `mt = 0, 1` oculta atrás da latência MFMA!), `GRP_NT = 2` (16 `__syncthreads()` no K-loop vs 32 em
//         `l32_fase1_bf16`, `<= 128` VGPRs e 0 spill!) e norma `N_l` paralela em 1 única barreira.
// @llmdoc Salto v21 CABECA-PODA v2 Fase 1 `17<=L<=32`: `Block=1024`, `K_TILE=256` double-buffer `lds_x[2][32][64]`
//         (`32 KiB`) + `lds.w[16][16][16]` INT8 (`16 KiB`) + `lds_norm[32]` = `48,1 KiB` LDS, `GRP_NT=2`,
//         `<= 128 VGPRs`, 0 spill. Paridade exata D-R32-1 no argmax final via Fase 3 BF16.
__global__ __launch_bounds__(1024, 1) void kernel_q4_lm_head_poda2_mfma_l32_fase1_i8(
    const uint16_t* __restrict__ mixed,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_lmax,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks,
    float* __restrict__ wave_lmax_out = nullptr
) {
    constexpr uint32_t NW = 16u;
    constexpr uint32_t GRP_NT = 2u;

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;     // 0..15
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;    // 0..63
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    __shared__ float lds_norm[32];             //    128 B
    alignas(16) __shared__ uint4 lds_x[2][32][32];  // 32.768 B (double-buffer K_TILE=256 BF16, swizzle XOR)
    alignas(16) __shared__ union {
        uint2 w[16][16][8];                    // 16.384 B (1 KiB INT8 privado/wave, swizzle XOR 0-conflito)
        float lmax[16][32];                    //  2.048 B
    } lds;                                     // Total = 49.280 B (`48,1 KiB <= 64 KiB`!)

    // 1. Norma L2 conservadora `N_l` em paralelo por wave64 (16 waves × 2 linhas = 32 linhas, 1 única barreira).
    for (uint32_t l = wave_s; l < L; l += NW) {
        const uint4* mx_u4 = reinterpret_cast<const uint4*>(mixed + uint64_t(l) * 2048u);
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint4 px = mx_u4[it * 64u + lane];
            const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf16_para_f32(uint16_t(ax[j]));
                const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
                sq = fmaf(v0, v0, sq);
                sq = fmaf(v1, v1, sq);
            }
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) {
            float nv = sqrtf(sq + kPoda2Piso) * kPoda2EscalaNorma;
            if (!isfinite(nv) || nv > kPoda2LimiteNorma) nv = INFINITY;
            lds_norm[l] = nv;
        }
    }
    __syncthreads();

    float best_lmax[2][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            best_lmax[mt][reg] = -INFINITY;
        }
    }

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t max_wave_tiles = (cta_n_tiles + NW - 1u) / NW;
    const uint32_t n_grps = (max_wave_tiles + GRP_NT - 1u) / GRP_NT;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / NW;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / NW;

    // 1024 threads = 32 linhas × 32 uint4 (256 BF16/linha): 100% das threads ativas, 1 único `uint4`/thread!
    const uint32_t x_l = tid >> 5;             // 0..31
    const uint32_t x_u4 = tid & 31u;           // 0..31
    const uint32_t x_safe_l = (x_l < L) ? x_l : 0u;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(mixed + uint64_t(x_safe_l) * 2048u) + x_u4;
    const uint32_t x_u4_sw = x_u4 ^ (x_l & 15u);

    const uint32_t w_r_sub = lane >> 3;        // 0..7
    const uint32_t w_c_u4 = lane & 7u;         // 0..7 -> 128 B contíguos (1 cacheline cheia de `w_q8`!)
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t c_half_u2 = (w_c_u4 & 3u) * 2u;
    const uint32_t off16_lo = off16 & 7u;

    auto gravar_x_lds = [&](uint32_t buf_x, const uint4& rx) {
        lds_x[buf_x][x_l][x_u4_sw] = rx;
    };

    auto carregar_k128 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[2]) {
        const bool tile_ok = (tile_id < w_tile_fim);
        const uint32_t v_row0 = tile_id * 16u + r0;
        const uint32_t v_row1 = tile_id * 16u + r1;
        const uint32_t safe_v0 = (tile_ok && v_row0 < V) ? v_row0 : 0u;
        const uint32_t safe_v1 = (tile_ok && v_row1 < V) ? v_row1 : 0u;
        const uint32_t u4_off = (k_base >> 4) + w_c_u4;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v0) * 2048u) + u4_off);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v1) * 2048u) + u4_off);
    };

    // CDNA4 (`gfx950`): 2×2 `mfma_f32_16x16x32_bf16_u64_cdna4` (metade das MFMAs e `ds_read_b128` em `lds_x`!).
    auto executar_k128 = [&](const uint4& q0, const uint4& q1, uint32_t buf_x, uint32_t k_u4_base,
                             F32x4& acc0, F32x4& acc1) {
        if (w_c_u4 < 4u) {
            lds.w[wave_s][r0][(c_half_u2 + 0u) ^ r0] = make_uint2(q0.x, q0.y);
            lds.w[wave_s][r0][(c_half_u2 + 1u) ^ r0] = make_uint2(q0.z, q0.w);
            lds.w[wave_s][r1][(c_half_u2 + 0u) ^ r0] = make_uint2(q1.x, q1.y);
            lds.w[wave_s][r1][(c_half_u2 + 1u) ^ r0] = make_uint2(q1.z, q1.w);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const uint32_t col_x = k_u4_base + col_w;
            const uint2 qw = lds.w[wave_s][off16][col_w ^ off16_lo];
            const uint64_t bw_lo = i8x4_para_bf16x4_u64(qw.x);
            const uint64_t bw_hi = i8x4_para_bf16x4_u64(qw.y);
            const uint4 a_x0 = lds_x[buf_x][off16][col_x ^ off16];
            const uint4 a_x1 = lds_x[buf_x][16u + off16][col_x ^ off16];
            acc0 = mfma_f32_16x16x32_bf16_u64_cdna4(a_x0, bw_lo, bw_hi, acc0);
            acc1 = mfma_f32_16x16x32_bf16_u64_cdna4(a_x1, bw_lo, bw_hi, acc1);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        if (w_c_u4 >= 4u) {
            lds.w[wave_s][r0][(c_half_u2 + 0u) ^ r0] = make_uint2(q0.x, q0.y);
            lds.w[wave_s][r0][(c_half_u2 + 1u) ^ r0] = make_uint2(q0.z, q0.w);
            lds.w[wave_s][r1][(c_half_u2 + 0u) ^ r0] = make_uint2(q1.x, q1.y);
            lds.w[wave_s][r1][(c_half_u2 + 1u) ^ r0] = make_uint2(q1.z, q1.w);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const uint32_t col_x = k_u4_base + 8u + col_w;
            const uint2 qw = lds.w[wave_s][off16][col_w ^ off16_lo];
            const uint64_t bw_lo = i8x4_para_bf16x4_u64(qw.x);
            const uint64_t bw_hi = i8x4_para_bf16x4_u64(qw.y);
            const uint4 a_x0 = lds_x[buf_x][off16][col_x ^ off16];
            const uint4 a_x1 = lds_x[buf_x][16u + off16][col_x ^ off16];
            acc0 = mfma_f32_16x16x32_bf16_u64_cdna4(a_x0, bw_lo, bw_hi, acc0);
            acc1 = mfma_f32_16x16x32_bf16_u64_cdna4(a_x1, bw_lo, bw_hi, acc1);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    #pragma unroll 1
    for (uint32_t grp_idx = 0u; grp_idx < n_grps; ++grp_idx) {
        if (grp_idx > 0u) __syncthreads();

        F32x4 acc[GRP_NT][2];
        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            acc[nt][0] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            acc[nt][1] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }

        const uint32_t tile_grp_base = w_tile_ini + grp_idx * GRP_NT;
        gravar_x_lds(0u, x_ptr[0]);

        uint4 w_a[2];
        uint4 w_b[2];
        carregar_k128(tile_grp_base, 0u, w_a);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            const uint32_t cur_buf = kt & 1u;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const uint32_t k_base = kt * 256u;
            const uint32_t kt_nxt = (kt + 1u < 8u) ? (kt + 1u) : 0u;

            #pragma unroll 1
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                const uint32_t k_cur = k_base + kh * 128u;
                const uint32_t k_u4 = kh * 16u;
                const uint32_t k_next = (kh == 0u) ? (k_base + 128u) : (kt_nxt * 256u);

                carregar_k128(tile_grp_base + 1u, k_cur, w_b);
                executar_k128(w_a[0], w_a[1], cur_buf, k_u4, acc[0][0], acc[0][1]);
                if (kh == 0u) {
                    gravar_x_lds(nxt_buf, x_ptr[kt_nxt * 32u]);
                }

                carregar_k128(tile_grp_base + 0u, k_next, w_a);
                executar_k128(w_b[0], w_b[1], cur_buf, k_u4, acc[1][0], acc[1][1]);
            }

            if (kt + 1u < 8u) {
                __syncthreads();
            }
        }

        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            const uint32_t t_id = tile_grp_base + nt;
            if (t_id >= w_tile_fim || t_id >= n_tiles) continue;
            const uint32_t v_id = t_id * 16u + off16;
            const float esc_v = (v_id < V) ? w_escala[v_id] : 0.0f;
            const float cota_v = (v_id < V) ? w_cota[v_id] : 0.0f;
            #pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                    if (l < L) {
                        const float n_l = lds_norm[l];
                        float sup_v = -INFINITY;
                        if (v_id < V) {
                            const float a_est = acc[nt][mt][reg] * esc_v;
                            const float b_err =
                                (cota_v * n_l + kPoda2EpsAbs * fabsf(a_est) + kPoda2Piso) * kPoda2Folga;
                            const float inf_v = a_est - b_err;
                            const float s_raw = a_est + b_err;
                            if (!isnan(inf_v)) best_lmax[mt][reg] = fmaxf(best_lmax[mt][reg], inf_v);
                            sup_v = (isnan(s_raw) || isnan(a_est) || isnan(b_err) || !isfinite(n_l)) ? NAN : s_raw;
                        }
                        const float sup_t = reduzir_max_subwave16_prop_nan(sup_v);
                        if (off16 == 0u) {
                            tile_sup[uint64_t(l) * n_tiles + t_id] = sup_t;
                        }
                    }
                }
            }
        }
    }

    __syncthreads();

    #pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            if (l < L) {
                float lm = best_lmax[mt][reg];
                lm = fmaxf(lm, dpp_mover_f32<kDppXor1>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppXor2>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppMeioEspelho>(lm));
                lm = fmaxf(lm, dpp_mover_f32<kDppEspelho>(lm));
                if (off16 == 0u) {
                    lds.lmax[wave_s][l] = lm;
                }
            }
        }
    }
    __syncthreads();

    if (blk_lmax != nullptr && tid < L) {
        float lm = lds.lmax[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < NW; ++w) {
            lm = fmaxf(lm, lds.lmax[w][tid]);
        }
        blk_lmax[uint64_t(tid) * n_blks + bid] = lm;
    }
    if (wave_lmax_out != nullptr && tid < 512u) {
        const uint32_t l_out = tid >> 4;
        const uint32_t w_out = tid & 15u;
        if (l_out < L) {
            wave_lmax_out[(uint64_t(l_out) * n_blks + bid) * 16u + w_out] = lds.lmax[w_out][l_out];
        }
    }
}

// 7f. Fase 2 `poda2 v2`: reduz `blk_lmax` -> `lmax_bf` e compacta os tiles candidatos lendo `tile_sup` em `float4`!
//     `Grid = L`, `Block = 1024` (16 waves × 4 tiles/thread = `4096` tiles/iter -> **apenas 4 iterações = 8 barreiras**
//     em `n_tiles = 15.520` vs 122 na v10!), varredura inclusiva DPP (`0` `atomicAdd`, ordem crescente exata).
// @llmdoc Salto v16 CABECA-PODA v2 Fase 2: `Block=1024` com carga `float4` (`4096` tiles/iter = 8 barreiras) + varredura DPP.
__global__ __launch_bounds__(1024, 1) void kernel_q4_lm_head_poda2_fase2_filtrar(
    const float* __restrict__ tile_sup,
    const float* __restrict__ blk_lmax,
    int32_t* __restrict__ cand_tiles,
    int32_t* __restrict__ cand_cnt,
    uint32_t L,
    uint32_t n_tiles,
    uint32_t n_blks
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..15
    const uint32_t lane = tid & 63u;

    const float* row_lmax = blk_lmax + uint64_t(tok) * n_blks;
    const float* row_sup = tile_sup + uint64_t(tok) * n_tiles;
    int32_t* row_cand = cand_tiles + uint64_t(tok) * n_tiles;

    float lm = -INFINITY;
    for (uint32_t b = tid; b < n_blks; b += 1024u) {
        const float v = row_lmax[b];
        if (!isnan(v)) lm = fmaxf(lm, v);
    }
    lm = reduzir_max_wave64(lm);

    __shared__ float lds_lm[16];
    __shared__ float lds_lmax_glob;
    __shared__ float lds_lmax_bf;
    __shared__ uint32_t lds_wcnt[16];
    if (lane == 0u) lds_lm[wave] = lm;
    __syncthreads();

    if (tid == 0u) {
        float g_lm = lds_lm[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) g_lm = fmaxf(g_lm, lds_lm[w]);
        lds_lmax_glob = g_lm;
        lds_lmax_bf = bf16_para_f32(f32_para_bf16_rne(g_lm));
    }
    __syncthreads();

    const float lmax_glob = lds_lmax_glob;
    const float lmax_bf = lds_lmax_bf;
    const bool lmax_nan = isnan(lmax_glob);
    uint32_t out_so_far = 0u;

    for (uint32_t t_base = 0u; t_base < n_tiles; t_base += 4096u) {
        const uint32_t t0 = t_base + (tid << 2);
        bool en[4] = {false, false, false, false};
        if ((t0 + 3u < n_tiles)) {
            const float4 sv = *reinterpret_cast<const float4*>(row_sup + t0);
            const float s[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float sup_bf = bf16_para_f32(f32_para_bf16_rne(s[j]));
                en[j] = isnan(s[j]) || lmax_nan || (sup_bf >= lmax_bf);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t tj = t0 + j;
                if (tj < n_tiles) {
                    const float sup = row_sup[tj];
                    const float sup_bf = bf16_para_f32(f32_para_bf16_rne(sup));
                    en[j] = isnan(sup) || lmax_nan || (sup_bf >= lmax_bf);
                }
            }
        }

        const int32_t cnt_t = int32_t(en[0]) + int32_t(en[1]) + int32_t(en[2]) + int32_t(en[3]);
        const int32_t scan_inc = varredura_inclusiva_wave64_i32(cnt_t, lane);
        const uint32_t w_exc = uint32_t(scan_inc - cnt_t);
        if (lane == 63u) lds_wcnt[wave] = uint32_t(scan_inc);
        __syncthreads();

        uint32_t off_w = 0u;
        uint32_t blk_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const uint32_t cw = lds_wcnt[w];
            if (w < wave) off_w += cw;
            blk_tot += cw;
        }
        uint32_t pos_dst = out_so_far + off_w + w_exc;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (en[j]) {
                row_cand[pos_dst++] = int32_t(t0 + j);
            }
        }
        out_so_far += blk_tot;
        __syncthreads();
    }

    if (tid == 0u) {
        cand_cnt[tok] = int32_t(out_so_far);
    }
}

// 7g. Fase 3 `poda2 v2`: avalia BF16 exato em paralelo com `Grid = (n_split, L)` (`(16, L)` em produção!), `Block = 256`
//     (64 waves/token), `x_reg[4]` em VGPRs (0 `lds_x`, 0 barreira inicial), `carregar_u4_nt`, propagação de NaN e
//     desempate pelo menor índice (regra D-R32-1). Grava `n_split` parciais em `parcial_vals`/`parcial_ids` (ou direto
//     em `alvos_out` quando `n_split == 1`).
// @llmdoc Salto v16 CABECA-PODA v2 Fase 3: `Grid=(16, L)`, `Block=256`, `x_reg[4]` VGPR, `carregar_u4_nt`, D-R32-1 exato.
__global__ __launch_bounds__(256, 4) void kernel_q4_lm_head_poda2_fase3_refinar_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    const int32_t* __restrict__ cand_tiles,
    const int32_t* __restrict__ cand_cnt,
    float* __restrict__ parcial_vals,
    int32_t* __restrict__ parcial_ids,
    int32_t* __restrict__ alvos_out,
    int32_t* __restrict__ linhas_invalidas_out,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_split
) {
    const uint32_t split = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (split >= n_split || tok >= L) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..3
    const uint32_t lane = tid & 63u;

    __shared__ float lds_mv[4];
    __shared__ int32_t lds_mi[4];

    const uint4* mx_u4 = reinterpret_cast<const uint4*>(mixed + uint64_t(tok) * 2048u);
    uint4 x_reg[4];
    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        x_reg[it] = mx_u4[it * 64u + lane];
    }

    const uint32_t n_cand = uint32_t(cand_cnt[tok]);
    const int32_t* row_cand = cand_tiles + uint64_t(tok) * n_tiles;
    const uint32_t total_linhas = n_cand << 4;
    const uint32_t stride_linhas = n_split << 2;

    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;

    for (uint32_t idx = (split << 2) + wave; idx < total_linhas; idx += stride_linhas) {
        const uint32_t t_id = uint32_t(row_cand[idx >> 4]);
        const uint32_t v = (t_id << 4) | (idx & 15u);
        if (v >= V) continue;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_lm + uint64_t(v) * 2048u);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t k_u4 = it * 64u + lane;
            acc = dot_u4_bf16_acc(x_reg[it], carregar_u4_nt(w_u4 + k_u4), acc);
        }
        acc = reduzir_soma_wave64(acc);
        if (lane == 0u) {
            const float val = bf16_para_f32(f32_para_bf16_rne(acc));
            if (eh_melhor_topk_f32(val, int32_t(v), best_v, best_i)) {
                best_v = val;
                best_i = int32_t(v);
            }
        }
    }

    if (lane == 0u) {
        lds_mv[wave] = best_v;
        lds_mi[wave] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float mv = lds_mv[0];
        int32_t mi = lds_mi[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (eh_melhor_topk_f32(lds_mv[w], lds_mi[w], mv, mi)) {
                mv = lds_mv[w];
                mi = lds_mi[w];
            }
        }
        if (n_split == 1u) {
            alvos_out[tok] = (mi == 0x7fffffff) ? 0 : mi;
            if (linhas_invalidas_out != nullptr) {
                linhas_invalidas_out[tok] = ((__float_as_uint(mv) & 0x7f800000u) == 0x7f800000u) ? 1 : 0;
            }
        } else {
            parcial_vals[uint64_t(tok) * n_split + split] = mv;
            parcial_ids[uint64_t(tok) * n_split + split] = mi;
        }
    }
}

// 7h. Micro-kernel de redução dos `n_split = 16` parciais da Fase 3 `poda2 v2` (`Grid = L`, `Block = 64`, 0 LDS, DPP!).
// @llmdoc Reduz os 16 parciais `(val, id)` por token com propagação de NaN e desempate pelo menor índice (D-R32-1).
//         `linhas_invalidas_out[tok]` vale 1 quando o vencedor não é finito: um NaN na linha vence a redução.
__global__ __launch_bounds__(64, 4) void kernel_q4_lm_head_poda2_fase3_reduzir(
    const float* __restrict__ parcial_vals,
    const int32_t* __restrict__ parcial_ids,
    int32_t* __restrict__ alvos_out,
    int32_t* __restrict__ linhas_invalidas_out,
    uint32_t L,
    uint32_t n_split
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t lane = threadIdx.x;
    float bv = (lane < n_split) ? parcial_vals[uint64_t(tok) * n_split + lane] : -INFINITY;
    int32_t bi = (lane < n_split) ? parcial_ids[uint64_t(tok) * n_split + lane] : 0x7fffffff;

    auto combinar = [&](float ov, int32_t oi) {
        if (eh_melhor_topk_f32(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    };
    combinar(dpp_mover_f32<kDppXor1>(bv), int32_t(dpp_mover_u32<kDppXor1>(uint32_t(bi))));
    combinar(dpp_mover_f32<kDppXor2>(bv), int32_t(dpp_mover_u32<kDppXor2>(uint32_t(bi))));
    combinar(dpp_mover_f32<kDppMeioEspelho>(bv), int32_t(dpp_mover_u32<kDppMeioEspelho>(uint32_t(bi))));
    combinar(dpp_mover_f32<kDppEspelho>(bv), int32_t(dpp_mover_u32<kDppEspelho>(uint32_t(bi))));

    if (lane == 0u) {
        alvos_out[tok] = (bi == 0x7fffffff) ? 0 : bi;
        if (linhas_invalidas_out != nullptr) {
            linhas_invalidas_out[tok] = ((__float_as_uint(bv) & 0x7f800000u) == 0x7f800000u) ? 1 : 0;
        }
    }
}

#include "poda2_fp4_g32.cuh"

/**
 * @brief Estágio 1 Fast Argmax INT8 dos rascunhos especulativos MTP3 (`L == 1`, `Grid = n_blks <= 256`, `Block = 512`):
 *        reutiliza a sombra residente `w_q8 [V, 2048]` (`0 MiB` extras de HBM3E!), mantendo `x_f32[32]` em VGPRs,
 *        omitindo `w_cota`, `b_err` e a escrita global de `tile_sup`, e gravando apenas `1` campeão `(tmp_val, tmp_id)`
 *        por CTA em `cand_tiles_tmp` (`2 KiB`).
 *
 * @param mixed Ativação `[1, 2048]` BF16.
 * @param w_q8 Sombra residente `int8_t [V, 2048]` lida via `carregar_u4_nt`.
 * @param w_escala Escalas por linha `float [V]`.
 * @param cand_tiles_tmp Scratch `[1, n_tiles]` `int32_t` recebendo `(tmp_vals, tmp_ids)` nos primeiros `2 * n_blks` slots.
 * @param V Tamanho do vocabulário.
 * @param n_tiles `ceil(V / 16)`.
 * @param n_blks `min(256, ceil(V / 512))`.
 * @llmdoc `96 B` LDS (`1` única barreira `__syncthreads()`), `<= 96` VGPRs, `0` spill, `0` `ds_bpermute`, conformidade `D-R32-1`.
 */
__global__ __launch_bounds__(512, 2) void kernel_q4_lm_head_poda2_draft_l1_f1_i8(
    const uint16_t* __restrict__ mixed,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    int32_t* __restrict__ cand_tiles_tmp,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..7
    const uint32_t lane = tid & 63u;

    __shared__ float lds_bv[8];
    __shared__ int32_t lds_bi[8];
    __shared__ int32_t lds_bb[8];

    const uint4* mx_u4 = reinterpret_cast<const uint4*>(mixed);
    float x_f32[32];
    int bad_x = 0;
    #pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t q_idx = it * 64u + lane;
        const uint4 px0 = mx_u4[q_idx * 2u + 0u];
        const uint4 px1 = mx_u4[q_idx * 2u + 1u];
        bad_x |= poda2_bf16_u4_invalido(px0) | poda2_bf16_u4_invalido(px1);
        const uint32_t ax[8] = {px0.x, px0.y, px0.z, px0.w, px1.x, px1.y, px1.z, px1.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            x_f32[it * 16u + j * 2u + 0u] = bf16_para_f32(uint16_t(ax[j]));
            x_f32[it * 16u + j * 2u + 1u] = bf16_para_f32(uint16_t(ax[j] >> 16));
        }
    }
    const int x_err = (__ballot(bad_x != 0) != 0ULL) ? 1 : 0;

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);

    float best_v = -INFINITY;
    int32_t best_i = -1;
    int best_b = x_err;

    auto carregar_linha_q8 = [&](uint32_t v_row, uint4 (&dst)[2]) {
        const uint4* wq_u4 = reinterpret_cast<const uint4*>(w_q8 + uint64_t(v_row) * 2048u);
        dst[0] = carregar_u4_nt(wq_u4 + lane);
        dst[1] = carregar_u4_nt(wq_u4 + 64u + lane);
    };

    #pragma unroll 1
    for (uint32_t t_id = cta_tile_ini + wave; t_id < cta_tile_fim; t_id += 8u) {
        const uint32_t v_ini = t_id << 4;
        const uint32_t v_fim = (v_ini + 16u < V) ? (v_ini + 16u) : V;
        const uint32_t n_rows = v_fim - v_ini;
        const float esc_lane = (lane < n_rows) ? w_escala[v_ini + lane] : 0.0f;

        auto avaliar_linha = [&](const uint4 (&w)[2], uint32_t row_loc) {
            float acc = 0.0f;
            acc = dot_f32x16_i8_acc(&x_f32[0], w[0], acc);
            acc = dot_f32x16_i8_acc(&x_f32[16], w[1], acc);
            acc = reduzir_soma_wave64(acc);
            const float esc_v = ler_lane_f32(esc_lane, int(row_loc));
            if (lane == 0u) {
                const uint32_t v_row = v_ini + row_loc;
                const float a_est = acc * esc_v;
                if (x_err == 0 && isfinite(a_est)) {
                    if (best_i < 0 || a_est > best_v || (a_est == best_v && int32_t(v_row) < best_i)) {
                        best_v = a_est;
                        best_i = int32_t(v_row);
                    }
                } else {
                    best_b = 1;
                }
            }
        };

        if (n_rows == 16u) {
            uint4 w_a[2];
            uint4 w_b[2];
            carregar_linha_q8(v_ini, w_a);
            #pragma unroll
            for (uint32_t r = 0u; r < 14u; r += 2u) {
                carregar_linha_q8(v_ini + r + 1u, w_b);
                avaliar_linha(w_a, r);
                carregar_linha_q8(v_ini + r + 2u, w_a);
                avaliar_linha(w_b, r + 1u);
            }
            carregar_linha_q8(v_ini + 15u, w_b);
            avaliar_linha(w_a, 14u);
            avaliar_linha(w_b, 15u);
        } else if (n_rows > 0u) {
            uint4 w_a[2];
            uint4 w_b[2];
            carregar_linha_q8(v_ini, w_a);
            for (uint32_t r = 0u; r < n_rows; ++r) {
                if (r + 1u < n_rows) {
                    carregar_linha_q8(v_ini + r + 1u, w_b);
                }
                avaliar_linha(w_a, r);
                if (r + 1u < n_rows) {
                    w_a[0] = w_b[0];
                    w_a[1] = w_b[1];
                }
            }
        }
    }

    if (lane == 0u) {
        lds_bv[wave] = best_v;
        lds_bi[wave] = best_i;
        lds_bb[wave] = best_b;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = lds_bv[0];
        int32_t fi = lds_bi[0];
        int fb = lds_bb[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            poda2_comb_argmax_d32(fv, fi, fb, lds_bv[w], lds_bi[w], lds_bb[w], fv, fi, fb);
        }
        float* tmp_vals = reinterpret_cast<float*>(cand_tiles_tmp);
        int32_t* tmp_ids = cand_tiles_tmp + n_blks;
        tmp_vals[bid] = (fb != 0) ? NAN : fv;
        tmp_ids[bid] = (fb != 0) ? -1 : fi;
    }
}

/**
 * @brief Estágio 1 Fast Argmax INT8 dos rascunhos especulativos MTP3 via CDNA4 `MFMA 16x16x32_bf16` (`2 <= L <= 4`,
 *        `Grid = n_blks <= 256`, `Block = 1024`): carrega `lds_x[4][256]` uma única vez, omite `w_cota`, `b_err`,
 *        reduções DPP por tile e escritas globais de `tile_sup`, e grava `1` campeão por CTA e token em `cand_tiles_tmp`.
 *
 * @param mixed Ativação `[L, 2048]` BF16.
 * @param w_q8 Sombra residente `int8_t [V, 2048]` lida via `carregar_u4_nt`.
 * @param w_escala Escalas por linha `float [V]`.
 * @param cand_tiles_tmp Scratch `[L, n_tiles]` `int32_t` recebendo `(tmp_vals, tmp_ids)` por token.
 * @param L Quantidade de tokens nesta fatia (`2 <= L <= 4`).
 * @param V Tamanho do vocabulário.
 * @param n_tiles `ceil(V / 16)`.
 * @param n_blks `min(256, ceil(V / 512))`.
 * @llmdoc `49,984 B` LDS (`2` barreiras totais, `0` barreiras cross-wave no laço), `<= 120` VGPRs, `0` spill, `0` `ds_bpermute`.
 */
__global__ __launch_bounds__(1024, 1) void kernel_q4_lm_head_poda2_draft_mfma_l4_f1_i8(
    const uint16_t* __restrict__ mixed,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    int32_t* __restrict__ cand_tiles_tmp,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    alignas(16) __shared__ uint4 lds_x[4][256];
    alignas(16) __shared__ uint2 lds_w[16][16][16];
    __shared__ int32_t lds_xbad[4][4];
    __shared__ float lds_wv[16][4];
    __shared__ int32_t lds_wi[16][4];
    __shared__ int32_t lds_wb[16][4];

    {
        const uint32_t l = tid >> 8;
        const uint32_t x_u4 = tid & 255u;
        const uint32_t w_in_l = (tid >> 6) & 3u;
        const uint4 rx = (l < L)
            ? reinterpret_cast<const uint4*>(mixed + uint64_t(l) * 2048u)[x_u4]
            : make_uint4(0u, 0u, 0u, 0u);
        lds_x[l][x_u4 ^ l] = rx;
        const int bad_x = (l < L) ? poda2_bf16_u4_invalido(rx) : 0;
        const int w_bad = (__ballot(bad_x != 0) != 0ULL) ? 1 : 0;
        if (lane == 0u) lds_xbad[l][w_in_l] = w_bad;
    }
    __syncthreads();

    int x_err[4];
    #pragma unroll
    for (uint32_t l = 0u; l < 4u; ++l) {
        x_err[l] = (l < L && ((lds_xbad[l][0] | lds_xbad[l][1] | lds_xbad[l][2] | lds_xbad[l][3]) != 0)) ? 1 : 0;
    }

    float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t best_i[4] = {-1, -1, -1, -1};
    int best_b[4] = {x_err[0], x_err[1], x_err[2], x_err[3]};

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / 16u;

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_c_swz = (w_c_u4 ^ r0) * 2u;
    const uint32_t off16_lo = off16 & 7u;
    const uint32_t half_sw = (grupo & 1u) ^ (off16 >> 3);
    const uint32_t grp_hi = grupo >> 1;
    const uint32_t a_row = off16 & 3u;

    auto carregar_k128 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[2]) {
        const uint32_t v_row0 = tile_id * 16u + r0;
        const uint32_t v_row1 = tile_id * 16u + r1;
        const uint32_t safe_v0 = (v_row0 < V) ? v_row0 : 0u;
        const uint32_t safe_v1 = (v_row1 < V) ? v_row1 : 0u;
        const uint32_t u4_off = (k_base >> 4) + w_c_u4;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v0) * 2048u) + u4_off);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v1) * 2048u) + u4_off);
    };

    auto executar_k128 = [&](const uint4& q0, const uint4& q1, uint32_t k_u4_base, F32x4& acc) {
        *reinterpret_cast<uint4*>(&lds_w[wave_s][r0][w_c_swz]) = q0;
        *reinterpret_cast<uint4*>(&lds_w[wave_s][r1][w_c_swz]) = make_uint4(q1.z, q1.w, q1.x, q1.y);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        uint2 qw[4];
        uint4 ax[4];
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t c_u4 = (mk << 1) | grp_hi;
            const uint32_t col_x = k_u4_base + (mk << 2) + grupo;
            qw[mk] = lds_w[wave_s][off16][((c_u4 ^ off16_lo) << 1) | half_sw];
            ax[mk] = lds_x[a_row][col_x ^ a_row];
        }
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            acc = mfma_f32_16x16x32_bf16_u64_cdna4(
                ax[mk], i8x4_para_bf16x4_u64(qw[mk].x), i8x4_para_bf16x4_u64(qw[mk].y), acc
            );
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    if (w_tile_ini < w_tile_fim) {
        uint4 w_a[2];
        uint4 w_b[2];
        carregar_k128(w_tile_ini, 0u, w_a);

        #pragma unroll 1
        for (uint32_t tile_id = w_tile_ini; tile_id < w_tile_fim; ++tile_id) {
            F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (uint32_t kt = 0u; kt < 14u; kt += 2u) {
                carregar_k128(tile_id, (kt + 1u) * 128u, w_b);
                executar_k128(w_a[0], w_a[1], kt * 16u, acc);
                carregar_k128(tile_id, (kt + 2u) * 128u, w_a);
                executar_k128(w_b[0], w_b[1], (kt + 1u) * 16u, acc);
            }

            carregar_k128(tile_id, 15u * 128u, w_b);
            executar_k128(w_a[0], w_a[1], 14u * 16u, acc);
            if (tile_id + 1u < w_tile_fim) {
                carregar_k128(tile_id + 1u, 0u, w_a);
            }
            executar_k128(w_b[0], w_b[1], 15u * 16u, acc);

            if (grupo == 0u) {
                const uint32_t v_id = tile_id * 16u + off16;
                if (v_id < V) {
                    const float esc_v = w_escala[v_id];
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        if (reg < L) {
                            const float a_est = acc[reg] * esc_v;
                            if (x_err[reg] == 0 && isfinite(a_est)) {
                                if (best_i[reg] < 0 || a_est > best_v[reg]) {
                                    best_v[reg] = a_est;
                                    best_i[reg] = int32_t(v_id);
                                }
                            } else {
                                best_b[reg] = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    if (grupo == 0u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            if (reg < L) {
                poda2_reduzir_argmax_dpp16(best_v[reg], best_i[reg], best_b[reg]);
                if (off16 == 15u) {
                    lds_wv[wave_s][reg] = best_v[reg];
                    lds_wi[wave_s][reg] = best_i[reg];
                    lds_wb[wave_s][reg] = best_b[reg];
                }
            }
        }
    }
    __syncthreads();

    if (tid < L) {
        float fv = lds_wv[0][tid];
        int32_t fi = lds_wi[0][tid];
        int fb = lds_wb[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            poda2_comb_argmax_d32(fv, fi, fb, lds_wv[w][tid], lds_wi[w][tid], lds_wb[w][tid], fv, fi, fb);
        }
        int32_t* row_tmp = cand_tiles_tmp + uint64_t(tid) * n_tiles;
        float* tmp_vals = reinterpret_cast<float*>(row_tmp);
        int32_t* tmp_ids = row_tmp + n_blks;
        tmp_vals[bid] = (fb != 0) ? NAN : fv;
        tmp_ids[bid] = (fb != 0) ? -1 : fi;
    }
}

/**
 * @brief Estágio 1 Fast Argmax INT8 dos rascunhos especulativos MTP3 via CDNA4 `MFMA 16x16x32_bf16` (`5 <= L <= 8`,
 *        `Grid = n_blks <= 256`, `Block = 1024`): mantém `lds_x[8][256]` residente (`32 KiB` + union `32 KiB` = `64 KiB`),
 *        omite `w_cota`, `b_err`, reduções DPP por tile e escritas globais de `tile_sup`, e grava `1` campeão por CTA e token.
 *
 * @param mixed Ativação `[L, 2048]` BF16.
 * @param w_q8 Sombra residente `int8_t [V, 2048]` lida via `carregar_u4_nt`.
 * @param w_escala Escalas por linha `float [V]`.
 * @param cand_tiles_tmp Scratch `[L, n_tiles]` `int32_t` recebendo `(tmp_vals, tmp_ids)` por token.
 * @param L Quantidade de tokens nesta fatia (`5 <= L <= 8`).
 * @param V Tamanho do vocabulário.
 * @param n_tiles `ceil(V / 16)`.
 * @param n_blks `min(256, ceil(V / 512))`.
 * @llmdoc `65,536 B` (`64,0 KiB`) LDS, `<= 120` VGPRs, `0` spill, `0` `ds_bpermute`, conformidade `D-R32-1`.
 */
__global__ __launch_bounds__(1024, 1) void kernel_q4_lm_head_poda2_draft_mfma_l8_f1_i8(
    const uint16_t* __restrict__ mixed,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    int32_t* __restrict__ cand_tiles_tmp,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    alignas(16) __shared__ uint4 lds_x[8][256];
    alignas(16) __shared__ union {
        uint2 w[16][16][16];
        int32_t xbad[8][2];
        struct {
            float wv[16][8];
            int32_t wi[16][8];
            int32_t wb[16][8];
        } cand;
    } lds_u;

    {
        const uint32_t l = tid >> 7;
        const uint32_t sub_w = (tid >> 6) & 1u;
        const uint32_t x_u4_0 = tid & 127u;
        const uint32_t x_u4_1 = x_u4_0 + 128u;
        uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rx1 = make_uint4(0u, 0u, 0u, 0u);
        int bad_x = 0;
        if (l < L) {
            const uint4* mx_row = reinterpret_cast<const uint4*>(mixed + uint64_t(l) * 2048u);
            rx0 = mx_row[x_u4_0];
            rx1 = mx_row[x_u4_1];
            bad_x = poda2_bf16_u4_invalido(rx0) | poda2_bf16_u4_invalido(rx1);
        }
        lds_x[l][x_u4_0 ^ l] = rx0;
        lds_x[l][x_u4_1 ^ l] = rx1;
        const int w_bad = (__ballot(bad_x != 0) != 0ULL) ? 1 : 0;
        if (lane == 0u) lds_u.xbad[l][sub_w] = w_bad;
    }
    __syncthreads();

    int x_err[4];
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l0 = reg;
        const uint32_t l1 = 4u + reg;
        const int e0 = (l0 < L && ((lds_u.xbad[l0][0] | lds_u.xbad[l0][1]) != 0)) ? 1 : 0;
        const int e1 = (l1 < L && ((lds_u.xbad[l1][0] | lds_u.xbad[l1][1]) != 0)) ? 1 : 0;
        x_err[reg] = (grupo == 0u) ? e0 : ((grupo == 1u) ? e1 : 0);
    }
    __syncthreads();

    float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t best_i[4] = {-1, -1, -1, -1};
    int best_b[4] = {x_err[0], x_err[1], x_err[2], x_err[3]};

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / 16u;

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_c_swz = (w_c_u4 ^ r0) * 2u;
    const uint32_t off16_lo = off16 & 7u;
    const uint32_t half_sw = (grupo & 1u) ^ (off16 >> 3);
    const uint32_t grp_hi = grupo >> 1;
    const uint32_t a_row = off16 & 7u;

    auto carregar_k128 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[2]) {
        const uint32_t v_row0 = tile_id * 16u + r0;
        const uint32_t v_row1 = tile_id * 16u + r1;
        const uint32_t safe_v0 = (v_row0 < V) ? v_row0 : 0u;
        const uint32_t safe_v1 = (v_row1 < V) ? v_row1 : 0u;
        const uint32_t u4_off = (k_base >> 4) + w_c_u4;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v0) * 2048u) + u4_off);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v1) * 2048u) + u4_off);
    };

    auto executar_k128 = [&](uint4 q0, uint4 q1, uint32_t k_u4_base, F32x4& acc) {
        *reinterpret_cast<uint4*>(&lds_u.w[wave_s][r0][w_c_swz]) = q0;
        *reinterpret_cast<uint4*>(&lds_u.w[wave_s][r1][w_c_swz]) = make_uint4(q1.z, q1.w, q1.x, q1.y);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll 1
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t c_u4 = (mk << 1) | grp_hi;
            const uint2 qw = lds_u.w[wave_s][off16][((c_u4 ^ off16_lo) << 1) | half_sw];
            const uint4 ax = lds_x[a_row][(k_u4_base + (mk << 2) + grupo) ^ a_row];
            acc = mfma_f32_16x16x32_bf16_u64_cdna4(
                ax, i8x4_para_bf16x4_u64(qw.x), i8x4_para_bf16x4_u64(qw.y), acc
            );
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    if (w_tile_ini < w_tile_fim) {
        uint4 w_a[2];
        uint4 w_b[2];
        carregar_k128(w_tile_ini, 0u, w_a);

        #pragma unroll 1
        for (uint32_t tile_id = w_tile_ini; tile_id < w_tile_fim; ++tile_id) {
            F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (uint32_t kt = 0u; kt < 14u; kt += 2u) {
                carregar_k128(tile_id, (kt + 1u) * 128u, w_b);
                executar_k128(w_a[0], w_a[1], kt * 16u, acc);
                carregar_k128(tile_id, (kt + 2u) * 128u, w_a);
                executar_k128(w_b[0], w_b[1], (kt + 1u) * 16u, acc);
            }

            carregar_k128(tile_id, 15u * 128u, w_b);
            executar_k128(w_a[0], w_a[1], 14u * 16u, acc);
            if (tile_id + 1u < w_tile_fim) {
                carregar_k128(tile_id + 1u, 0u, w_a);
            }
            executar_k128(w_b[0], w_b[1], 15u * 16u, acc);

            if (grupo < 2u) {
                const uint32_t v_id = tile_id * 16u + off16;
                if (v_id < V) {
                    const float esc_v = w_escala[v_id];
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        const uint32_t l = (grupo << 2) + reg;
                        if (l < L) {
                            const float a_est = acc[reg] * esc_v;
                            if (x_err[reg] == 0 && isfinite(a_est)) {
                                if (best_i[reg] < 0 || a_est > best_v[reg]) {
                                    best_v[reg] = a_est;
                                    best_i[reg] = int32_t(v_id);
                                }
                            } else {
                                best_b[reg] = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    __syncthreads();

    if (grupo < 2u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (grupo << 2) + reg;
            if (l < L) {
                poda2_reduzir_argmax_dpp16(best_v[reg], best_i[reg], best_b[reg]);
                if (off16 == 15u) {
                    lds_u.cand.wv[wave_s][l] = best_v[reg];
                    lds_u.cand.wi[wave_s][l] = best_i[reg];
                    lds_u.cand.wb[wave_s][l] = best_b[reg];
                }
            }
        }
    }
    __syncthreads();

    if (tid < L) {
        float fv = lds_u.cand.wv[0][tid];
        int32_t fi = lds_u.cand.wi[0][tid];
        int fb = lds_u.cand.wb[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            poda2_comb_argmax_d32(
                fv, fi, fb, lds_u.cand.wv[w][tid], lds_u.cand.wi[w][tid], lds_u.cand.wb[w][tid], fv, fi, fb
            );
        }
        int32_t* row_tmp = cand_tiles_tmp + uint64_t(tid) * n_tiles;
        float* tmp_vals = reinterpret_cast<float*>(row_tmp);
        int32_t* tmp_ids = row_tmp + n_blks;
        tmp_vals[bid] = (fb != 0) ? NAN : fv;
        tmp_ids[bid] = (fb != 0) ? -1 : fi;
    }
}

// 7i. CABECA-PODA Top-K Exata `0-ULP` (`1 <= top_k <= 64` + `greedy` + `presence_penalty` fundida, `T >= 0`):
//     Gera `logits_bf16 [L, V]` esparsos (com `-INFINITY = 0xFF80u` nos tiles descartados e logits BF16 RNE exatos
//     já penalizados nos tiles sobreviventes) + `max_vals_blks [L, n_blks_lev]` residentes em L2/MALL, alimentando
//     diretamente `mk_q4_amostrar_leviathan_preparar_draft_lote` e `mk_dflash2_verificar_bloco_dev` sem ler `w_lm` BF16
//     no vocabulário inteiro e sem lançar `mk_q4_aplicar_presence_penalty_lote_bf16` separado.
constexpr uint32_t kPoda2TopkMaxQ4 = 64u;
constexpr uint32_t kPoda2MaxWavesQ4 = 256u * 16u;  // 4.096 partições disjuntas = 16,0 KiB em LDS (MI350X 256 CUs)

// @llmdoc Bijeção monotônica `float` finito -> `uint32_t` em `[0x00800000, 0xFF7FFFFF]` (`-0.0f == +0.0f -> 0x80000000`).
__device__ __forceinline__ uint32_t float_finito_para_ord_u32_q4(float x) {
    if (x == 0.0f) x = 0.0f;
    const uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? (~b) : (b | 0x80000000u);
}

// @llmdoc Inversa exata bit-a-bit de `float_finito_para_ord_u32_q4` para `ord >= 0x00800000u`.
__device__ __forceinline__ float ord_u32_para_float_finito_q4(uint32_t ord) {
    const uint32_t b = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : (~ord);
    return __uint_as_float(b);
}

// @llmdoc Chave ordinal BF16 RNE monotônica (`-Inf=0x007f < -fin < +-0.0=0x8000 < +fin < +Inf=0xff80 < NaN=0xffffffff`).
__device__ __forceinline__ uint32_t rne_chave_bf16_poda2_q4(float x) {
    const uint32_t u = uint32_t(f32_para_bf16_rne(x));
    if ((u & 0x7fffu) > 0x7f80u) return 0xffffffffu;
    if (u == 0x8000u) return 0x8000u;
    return (u & 0x8000u) ? ((~u) & 0xffffu) : (u | 0x8000u);
}

// @llmdoc Inicializa `logits_bf16 [L, V]` em L2/MALL com `-INFINITY` BF16 (`0xFF80u`, via stores `uint4` de `0xFF80FF80u`)
//         e `max_vals_blks [L, n_blks_lev]` com `-INFINITY` FP32 (`Block = 256`, `Occ = 4`, `0` LDS, `0` spill).
__global__ __launch_bounds__(256, 4) void kernel_q4_inicializar_logits_esparsos_neg_inf(
    uint16_t* __restrict__ logits_bf16,
    float* __restrict__ max_vals_blks,
    uint64_t total_u16,
    uint32_t total_mv
) {
    const uint64_t gtid = uint64_t(blockIdx.x) * 256ULL + uint64_t(threadIdx.x);
    const uint64_t stride = uint64_t(gridDim.x) * 256ULL;

    {
        const uint64_t n_u4 = total_u16 >> 3;
        uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(logits_bf16);
        const uint4 neg_inf4 = make_uint4(0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u);
        for (uint64_t i = gtid; i < n_u4; i += stride) {
            dst_u4[i] = neg_inf4;
        }
        const uint64_t tail_idx = (n_u4 << 3) + gtid;
        if (tail_idx < total_u16) {
            logits_bf16[tail_idx] = 0xFF80u;
        }
    }

    if (max_vals_blks != nullptr) {
        for (uint64_t j = gtid; j < uint64_t(total_mv); j += stride) {
            max_vals_blks[j] = -INFINITY;
        }
    }
}

// @llmdoc Fase 2 Top-K + `min_p` Exata `0-ULP` / `δ = 0` (`Grid = L`, `Block = 1024`, `19,1 KiB` LDS `<= 64 KiB`, `0` spill,
//         `0 ds_bpermute`):
//         - Quando `1 <= top_k <= 64` (ou `greedy`, `K = 1`), encontra bit-a-bit o `K`-ésimo maior valor finito `inf_K`
//           dentre as `n_blks_poda * 16` partições disjuntas `wave_lmax` via busca binária cooperativa de 32 passos em LDS.
//         - Quando `min_p > 0` (`usar_temp` ativo em `params_lote_u32`), reduz em 1 única barreira o máximo exato
//           `max_wmax` dos `wave_lmax` finitos (cota inferior `0-ULP` garantida do máximo global sem penalidade) e deriva
//           o corte conservador `lcut_minp = m_pp_lb + logf(min_p) / inv_temp - folga_fp` (`0` falsos negativos = `δ = 0`
//           frente a `passa_min_p_f64_q4` do Leviathan), eliminando o colapso de `manter_tudo` quando `top_k == 0` e
//           apertando o corte quando ambos `top_k` e `min_p` estão ativos.
//         - Incorpora a folga exata de `presence_penalty` (`delta_min = max(pp, 0)`, `delta_max = max(-pp, 0)`) e compacta
//           `cand_tiles` via varredura inclusiva DPP64.
__global__ __launch_bounds__(1024, 1) void kernel_q4_lm_head_poda2_topk_fase2_filtrar(
    const float* __restrict__ tile_sup,
    const float* __restrict__ wave_lmax,
    int32_t* __restrict__ cand_tiles,
    int32_t* __restrict__ cand_cnt,
    const int32_t* __restrict__ slot_ids_i32,
    const uint32_t* __restrict__ params_lote_u32,
    const int32_t* __restrict__ top_k_por_req_i32,
    const int32_t* __restrict__ greedy_mask_i32,
    const float* __restrict__ pp_lote_f32,
    uint32_t B,
    uint32_t T_passo,
    int32_t n_slots,
    uint32_t L,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t n_blks_poda
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t b = tok / T_passo;
    const uint32_t l_local = tok % T_passo;
    if (b >= B) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..15
    const uint32_t lane = tid & 63u;

    __shared__ uint32_t s_wmax[kPoda2MaxWavesQ4];  // 16.384 B
    __shared__ uint32_t s_wcnt[2][16];             //    128 B
    __shared__ uint32_t s_ctrl[6];                 //     24 B ([0]=ativa, [1]=manter_tudo, [2]=K_req, [3]=pp, [4]=inv_temp, [5]=min_p)

    if (tid == 0u) {
        const int32_t slot = (slot_ids_i32 != nullptr) ? slot_ids_i32[b] : int32_t(b);
        bool ativa = (slot >= 0 && slot < n_slots);
        bool manter_tudo = false;
        uint32_t k_req = 0u;
        float inv_temp_ef = 0.0f;
        float min_p_ef = 0.0f;

        if (ativa) {
            if (params_lote_u32 != nullptr) {
                const uint32_t* p_req = params_lote_u32 + uint64_t(b) * 8u;
                const uint32_t modo_flags = p_req[0];
                const bool usar_temp = (modo_flags & 1u) != 0u;
                const bool usar_spec = (modo_flags & 2u) != 0u;
                if (!usar_spec && l_local > 0u) {
                    ativa = false;
                } else if (!usar_temp) {
                    k_req = 1u;
                } else {
                    const uint32_t tk_raw = p_req[4];
                    const uint32_t tk = (tk_raw >= V) ? 0u : tk_raw;
                    const float inv_t = __uint_as_float(p_req[1]);
                    const float mp = __uint_as_float(p_req[3]);
                    const bool tem_topk = (tk >= 1u && tk <= kPoda2TopkMaxQ4);
                    const bool tem_minp = isfinite(inv_t) && (inv_t > 0.0f) &&
                                          isfinite(mp) && (mp > 0.0f) && (mp <= 1.0f);
                    if (tem_topk) {
                        k_req = tk;
                    }
                    if (tem_minp) {
                        inv_temp_ef = inv_t;
                        min_p_ef = mp;
                    }
                    if (!tem_topk && !tem_minp) {
                        manter_tudo = true;
                    }
                }
            } else {
                const bool eh_greedy = (greedy_mask_i32 != nullptr) && (greedy_mask_i32[b] != 0);
                if (eh_greedy) {
                    k_req = 1u;
                } else if (top_k_por_req_i32 != nullptr) {
                    const int32_t tk_i = top_k_por_req_i32[b];
                    const uint32_t tk = (tk_i <= 0 || uint32_t(tk_i) >= V) ? 0u : uint32_t(tk_i);
                    if (tk >= 1u && tk <= kPoda2TopkMaxQ4) {
                        k_req = tk;
                    } else {
                        manter_tudo = true;
                    }
                } else {
                    manter_tudo = true;
                }
            }
        }

        const float pp_val = (pp_lote_f32 != nullptr) ? pp_lote_f32[b] : 0.0f;
        if (!isfinite(pp_val)) {
            manter_tudo = true;
        }
        s_ctrl[0] = ativa ? 1u : 0u;
        s_ctrl[1] = manter_tudo ? 1u : 0u;
        s_ctrl[2] = k_req;
        s_ctrl[3] = __float_as_uint(pp_val);
        s_ctrl[4] = __float_as_uint(inv_temp_ef);
        s_ctrl[5] = __float_as_uint(min_p_ef);
    }
    __syncthreads();

    if (s_ctrl[0] == 0u) {
        if (tid == 0u) {
            cand_cnt[tok] = 0;
        }
        return;
    }

    bool manter_tudo = (s_ctrl[1] != 0u);
    const uint32_t k_req = s_ctrl[2];
    const float pp = __uint_as_float(s_ctrl[3]);
    const float inv_temp_ef = __uint_as_float(s_ctrl[4]);
    const float min_p_ef = __uint_as_float(s_ctrl[5]);

    const uint32_t n_waves_raw = n_blks_poda * 16u;
    const uint32_t n_waves_tot = (n_waves_raw <= kPoda2MaxWavesQ4) ? n_waves_raw : kPoda2MaxWavesQ4;
    const float* __restrict__ row_wmax = wave_lmax + uint64_t(tok) * uint64_t(n_waves_raw);

    uint32_t res_ord = 0u;
    uint32_t max_ord = 0u;
    if (!manter_tudo) {
        uint32_t fin_loc = 0u;
        uint32_t max_ord_loc = 0u;
        for (uint32_t i = tid; i < n_waves_tot; i += 1024u) {
            const float wv = row_wmax[i];
            if (isfinite(wv)) {
                const uint32_t ord = float_finito_para_ord_u32_q4(wv);
                if (k_req > 0u) {
                    s_wmax[i] = ord;
                }
                if (ord > max_ord_loc) {
                    max_ord_loc = ord;
                }
                ++fin_loc;
            } else if (k_req > 0u) {
                s_wmax[i] = 0u;
            }
        }
        const uint32_t fin_w = varredura_inclusiva_wave64_u32(fin_loc, lane);
        const uint32_t max_w = reduzir_max_wave64_u32(max_ord_loc);
        if (lane == 63u) {
            s_wcnt[0][wave] = fin_w;
            s_wcnt[1][wave] = max_w;
        }
        __syncthreads();

        uint32_t n_finitos = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            n_finitos += s_wcnt[0][w];
            const uint32_t mw = s_wcnt[1][w];
            if (mw > max_ord) max_ord = mw;
        }
        __syncthreads();

        if (n_finitos == 0u || max_ord < 0x00800000u) {
            manter_tudo = true;
        } else if (k_req > 0u) {
            if (n_finitos < k_req) {
                manter_tudo = true;
            } else {
                for (int bit = 31; bit >= 0; --bit) {
                    const uint32_t cand_ord = res_ord | (1u << uint32_t(bit));
                    uint32_t ge_loc = 0u;
                    for (uint32_t i = tid; i < n_waves_tot; i += 1024u) {
                        ge_loc += uint32_t(s_wmax[i] >= cand_ord);
                    }
                    const uint32_t ge_w = varredura_inclusiva_wave64_u32(ge_loc, lane);
                    const uint32_t buf_b = uint32_t(bit) & 1u;
                    if (lane == 63u) s_wcnt[buf_b][wave] = ge_w;
                    __syncthreads();

                    uint32_t tot_ge = 0u;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 16u; ++w) {
                        tot_ge += s_wcnt[buf_b][w];
                    }
                    if (tot_ge >= k_req) {
                        res_ord = cand_ord;
                    }
                }
            }
        }
    }

    const float delta_min = (!manter_tudo) ? fmaxf(pp, 0.0f) : 0.0f;
    const float delta_max = (!manter_tudo) ? fmaxf(-pp, 0.0f) : 0.0f;

    bool usar_corte_topk = false;
    uint32_t chave_lcut = 0u;
    if (!manter_tudo && k_req > 0u) {
        const float inf_k = (res_ord >= 0x00800000u) ? ord_u32_para_float_finito_q4(res_ord) : -INFINITY;
        if (isfinite(inf_k)) {
            const float inf_k_bf = bf16_para_f32(f32_para_bf16_rne(inf_k));
            const float lcut_bf = bf16_para_f32(f32_para_bf16_rne(inf_k_bf - delta_min));
            chave_lcut = rne_chave_bf16_poda2_q4(lcut_bf);
            usar_corte_topk = true;
        } else {
            manter_tudo = true;
        }
    }

    bool usar_corte_minp = false;
    float lcut_minp = -INFINITY;
    if (!manter_tudo && min_p_ef > 0.0f) {
        const float max_wmax = (max_ord >= 0x00800000u) ? ord_u32_para_float_finito_q4(max_ord) : -INFINITY;
        if (isfinite(max_wmax)) {
            const float m_unpen_lb = bf16_para_f32(f32_para_bf16_rne(max_wmax));
            const float m_pp_lb = bf16_para_f32(f32_para_bf16_rne(m_unpen_lb - delta_min));
            const float desloc_minp = logf(min_p_ef) / inv_temp_ef;
            if (isfinite(m_pp_lb) && isfinite(desloc_minp)) {
                const float mag_ref = fmaxf(fabsf(m_pp_lb), fabsf(m_pp_lb + desloc_minp));
                const float folga_fp = 1e-3f + 4.0f * mag_ref * 0.00390625f + 1e-5f * fabsf(desloc_minp);
                const float cand_minp = m_pp_lb + desloc_minp - folga_fp;
                if (isfinite(cand_minp)) {
                    lcut_minp = cand_minp;
                    usar_corte_minp = true;
                }
            }
        }
    }

    if (!usar_corte_topk && !usar_corte_minp) {
        manter_tudo = true;
    }
    __syncthreads();

    const float* __restrict__ row_sup = tile_sup + uint64_t(tok) * uint64_t(n_tiles);
    int32_t* __restrict__ row_cand = cand_tiles + uint64_t(tok) * uint64_t(n_tiles);
    uint32_t out_so_far = 0u;

    auto testar_sup = [&](float sup) -> bool {
        if (manter_tudo || isnan(sup)) return true;
        const float sup_bf = bf16_para_f32(f32_para_bf16_rne(sup));
        const float sup_pen_bf = bf16_para_f32(f32_para_bf16_rne(sup_bf + delta_max));
        if (usar_corte_topk && (rne_chave_bf16_poda2_q4(sup_pen_bf) < chave_lcut)) return false;
        if (usar_corte_minp && (sup_pen_bf < lcut_minp)) return false;
        return true;
    };

    for (uint32_t t_base = 0u; t_base < n_tiles; t_base += 4096u) {
        const uint32_t t0 = t_base + (tid << 2);
        bool e0 = false;
        bool e1 = false;
        bool e2 = false;
        bool e3 = false;
        if ((t0 + 3u < n_tiles)) {
            const float4 sv = *reinterpret_cast<const float4*>(row_sup + t0);
            e0 = testar_sup(sv.x);
            e1 = testar_sup(sv.y);
            e2 = testar_sup(sv.z);
            e3 = testar_sup(sv.w);
        } else if (t0 < n_tiles) {
            e0 = testar_sup(row_sup[t0]);
            if (t0 + 1u < n_tiles) e1 = testar_sup(row_sup[t0 + 1u]);
            if (t0 + 2u < n_tiles) e2 = testar_sup(row_sup[t0 + 2u]);
            if (t0 + 3u < n_tiles) e3 = testar_sup(row_sup[t0 + 3u]);
        }

        const uint32_t cnt_t = uint32_t(e0) + uint32_t(e1) + uint32_t(e2) + uint32_t(e3);
        const uint32_t scan_inc = varredura_inclusiva_wave64_u32(cnt_t, lane);
        const uint32_t w_exc = scan_inc - cnt_t;
        if (lane == 63u) s_wcnt[0][wave] = scan_inc;
        __syncthreads();

        uint32_t off_w = 0u;
        uint32_t blk_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const uint32_t cw = s_wcnt[0][w];
            if (w < wave) off_w += cw;
            blk_tot += cw;
        }
        if (blk_tot != 0u && cnt_t != 0u) {
            uint32_t pos_dst = out_so_far + off_w + w_exc;
            if (e0) row_cand[pos_dst++] = int32_t(t0 + 0u);
            if (e1) row_cand[pos_dst++] = int32_t(t0 + 1u);
            if (e2) row_cand[pos_dst++] = int32_t(t0 + 2u);
            if (e3) row_cand[pos_dst++] = int32_t(t0 + 3u);
        }
        out_so_far += blk_tot;
        if (t_base + 4096u < n_tiles) __syncthreads();
    }

    if (tid == 0u) {
        cand_cnt[tok] = int32_t(out_so_far);
    }
}

// @llmdoc Fase 3 Top-K + Presence Penalty Fundida (`Grid = (n_split, L)`, `Block = 256`, `Occ = 4`, `< 128 B` LDS,
//         `0` spill, `0 B` private_seg, `0 ds_bpermute`): avalia `w_lm` BF16 (`carregar_u4_nt`) apenas nos tiles
//         sobreviventes, aplica `presence_penalty` dedup 1x (`presenca_bits_u32` U `ids_spec`) com fail-loud `D-R32-1`
//         em `!isfinite(pp)` e grava `logits_out_bf16` + `max_vals_out` prontos em L2/MALL.
__global__ __launch_bounds__(256, 4) void kernel_q4_lm_head_poda2_topk_fase3_refinar_pp_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    const int32_t* __restrict__ cand_tiles,
    const int32_t* __restrict__ cand_cnt,
    uint16_t* __restrict__ logits_out_bf16,
    float* __restrict__ max_vals_out,
    const uint32_t* __restrict__ presenca_bits_u32,
    const void* __restrict__ ids_spec_ptr,
    uint32_t ids_spec_eh_i64,
    uint32_t stride_spec,
    uint32_t usar_ancora_zero,
    const int32_t* __restrict__ slot_ids_i32,
    const float* __restrict__ pp_lote_f32,
    uint32_t B,
    uint32_t T_passo,
    int32_t n_slots,
    uint32_t L,
    uint32_t V,
    uint32_t v_words,
    uint32_t n_tiles,
    uint32_t n_split,
    uint32_t n_blks_lev
) {
    const uint32_t split = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (split >= n_split || tok >= L) return;
    const uint32_t b = tok / T_passo;
    const uint32_t l_local = tok % T_passo;
    if (b >= B) return;

    const int32_t slot = (slot_ids_i32 != nullptr) ? slot_ids_i32[b] : int32_t(b);
    if (slot < 0 || slot >= n_slots) return;

    const uint32_t tid = threadIdx.x;
    const float pp = (pp_lote_f32 != nullptr) ? pp_lote_f32[b] : 0.0f;
    if (!isfinite(pp)) {
        if (split == 0u && tid == 0u) {
            logits_out_bf16[uint64_t(tok) * uint64_t(V)] = 0x7FC0u;
            if (max_vals_out != nullptr && n_blks_lev > 0u) {
                max_vals_out[uint64_t(tok) * uint64_t(n_blks_lev)] = NAN;
            }
        }
        return;
    }

    const int32_t n_cand_i = cand_cnt[tok];
    if (n_cand_i <= 0) return;

    const uint32_t wave = tid >> 6;  // 0..3
    const uint32_t lane = tid & 63u;

    __shared__ uint32_t s_spec[16];
    __shared__ uint32_t s_n_spec;
    __shared__ float lds_mv[4];

    const bool aplicar_pp = (pp != 0.0f);
    const uint32_t* __restrict__ bits_slot = (aplicar_pp && presenca_bits_u32 != nullptr)
        ? (presenca_bits_u32 + uint64_t(uint32_t(slot)) * uint64_t(v_words))
        : nullptr;

    if (tid == 0u) {
        uint32_t n_sp = 0u;
        if (aplicar_pp && ids_spec_ptr != nullptr && l_local > 0u) {
            const uint32_t l_lim = (l_local <= 16u) ? l_local : 16u;
            const uint32_t off_anc = (usar_ancora_zero != 0u) ? 1u : 0u;
            const int64_t* ids64 = reinterpret_cast<const int64_t*>(ids_spec_ptr);
            const int32_t* ids32 = reinterpret_cast<const int32_t*>(ids_spec_ptr);
            for (uint32_t j = 0u; j < l_lim; ++j) {
                const uint32_t col_sp = j + off_anc;
                if (col_sp >= stride_spec) break;
                const uint64_t idx_d = uint64_t(b) * uint64_t(stride_spec) + uint64_t(col_sp);
                const int64_t dj64 = (ids_spec_eh_i64 != 0u) ? ids64[idx_d] : int64_t(ids32[idx_d]);
                if (dj64 >= 0LL && dj64 < int64_t(V)) {
                    s_spec[n_sp++] = uint32_t(dj64);
                }
            }
        }
        s_n_spec = n_sp;
    }
    __syncthreads();

    const uint32_t n_spec = s_n_spec;
    const uint4* mx_u4 = reinterpret_cast<const uint4*>(mixed + uint64_t(tok) * 2048u);
    uint4 x_reg[4];
    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        x_reg[it] = mx_u4[it * 64u + lane];
    }

    const uint32_t n_cand = uint32_t(n_cand_i);
    const int32_t* __restrict__ row_cand = cand_tiles + uint64_t(tok) * uint64_t(n_tiles);
    const uint32_t total_linhas = n_cand << 4;
    const uint32_t stride_linhas = n_split << 2;
    uint16_t* __restrict__ row_logits = logits_out_bf16 + uint64_t(tok) * uint64_t(V);

    float best_v = -INFINITY;

    for (uint32_t idx = (split << 2) + wave; idx < total_linhas; idx += stride_linhas) {
        const uint32_t t_id = uint32_t(row_cand[idx >> 4]);
        const uint32_t v = (t_id << 4) | (idx & 15u);
        if (v >= V) continue;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_lm + uint64_t(v) * 2048u);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t k_u4 = it * 64u + lane;
            acc = dot_u4_bf16_acc(x_reg[it], carregar_u4_nt(w_u4 + k_u4), acc);
        }
        acc = reduzir_soma_wave64(acc);
        if (lane == 0u) {
            uint16_t val_bf16 = f32_para_bf16_rne(acc);
            if (val_bf16 == 0x8000u) val_bf16 = 0x0000u;
            float val_f32 = bf16_para_f32(val_bf16);
            if (aplicar_pp && isfinite(val_f32)) {
                bool visto = (bits_slot != nullptr) && ((bits_slot[v >> 5] & (1u << (v & 31u))) != 0u);
                if (!visto) {
                    for (uint32_t sp_i = 0u; sp_i < n_spec; ++sp_i) {
                        if (s_spec[sp_i] == v) {
                            visto = true;
                            break;
                        }
                    }
                }
                if (visto) {
                    val_bf16 = f32_para_bf16_rne(val_f32 - pp);
                    val_f32 = bf16_para_f32(val_bf16);
                }
            }
            row_logits[v] = val_bf16;
            best_v = fmax_propagar_nan_f32(best_v, val_f32);
        }
    }

    if (lane == 0u) {
        lds_mv[wave] = best_v;
    }
    __syncthreads();

    if (tid == 0u && max_vals_out != nullptr && split < n_blks_lev) {
        const float mv = fmax_propagar_nan_f32(
            fmax_propagar_nan_f32(lds_mv[0], lds_mv[1]),
            fmax_propagar_nan_f32(lds_mv[2], lds_mv[3])
        );
        max_vals_out[uint64_t(tok) * uint64_t(n_blks_lev) + uint64_t(split)] = mv;
    }
}

// =================================================================================================
// 8. KERNELS BATCHED MULTI-SLOT (`B = 1..8`, `T = 1..4`, `L = B * T <= 32`) 100% CUDAGRAPH-SAFE
// =================================================================================================

// 8a. PLE hash + gather + dequantização LUT BF16 batched para `B` requisições × `T` tokens (`ids_ple_ext [B, T+2]`).
//     Grid = (B * T * 16 + 3) / 4, Block = 256 (1 wave64 por `(tok_glob, head 0..15)`, 32 lanes ativas = 128 B/head).
__global__ __launch_bounds__(256, 4) void kernel_q4_ple_hash_gather_batched_bf16(
    const int64_t* __restrict__ ids_ple_ext,
    const uint8_t* __restrict__ tabela_ple_dev,
    const uint16_t* __restrict__ lut_bf16,
    const int64_t* __restrict__ mult_i64,
    const int64_t* __restrict__ sizes_i64,
    const int64_t* __restrict__ offs_i64,
    uint16_t* __restrict__ emb_out_bf16,
    uint32_t B,
    uint32_t T
) {
    const uint32_t L = B * T;
    const uint64_t total_wh = uint64_t(L) * 16u;
    const uint64_t wid = uint64_t(blockIdx.x) * 4u + (threadIdx.x >> 6);
    if (wid >= total_wh) return;
    const uint32_t lane = threadIdx.x & 63u;
    if (lane >= 32u) return;

    const uint32_t tok_glob = uint32_t(wid >> 4);
    const uint32_t h = uint32_t(wid & 15u);
    const uint32_t req = tok_glob / T;
    const uint32_t j = tok_glob - req * T;

    constexpr int64_t kEosPle = 248044LL;
    const int64_t* ids_req = ids_ple_ext + uint64_t(req) * (T + 2u);
    const int64_t t0 = ids_req[j + 2u];
    const int64_t t1 = ids_req[j + 1u];
    const uint64_t m0 = uint64_t(mult_i64[0]);
    const uint64_t m1 = uint64_t(mult_i64[1]);
    const bool live1 = (t1 != kEosPle);
    uint64_t mixed = (uint64_t(t0) * m0) ^ (uint64_t(live1 ? t1 : kEosPle) * m1);
    if (h >= 8u) {
        const int64_t t2 = ids_req[j + 0u];
        const bool live2 = live1 && (t2 != kEosPle);
        const uint64_t m2 = uint64_t(mult_i64[2]);
        mixed ^= uint64_t(live2 ? t2 : kEosPle) * m2;
    }
    const int64_t signed_v = static_cast<int64_t>(mixed);
    const int64_t sz = sizes_i64[h];
    int64_t rem = signed_v % sz;
    if (rem < 0) rem += sz;
    const uint64_t row_idx = uint64_t(rem + offs_i64[h]);

    const uint32_t pack4 = reinterpret_cast<const uint32_t*>(tabela_ple_dev + row_idx * 128u)[lane];
    const uint64_t out4 =
        uint64_t(lut_bf16[pack4 & 255u]) |
        (uint64_t(lut_bf16[(pack4 >> 8) & 255u]) << 16) |
        (uint64_t(lut_bf16[(pack4 >> 16) & 255u]) << 32) |
        (uint64_t(lut_bf16[(pack4 >> 24) & 255u]) << 48);
    reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * 128u)[lane] = out4;
}

// 8b. PLE gate + Gemma RMSNorm + janela `ent_conv [B, 8192, 9 + T]` lendo `conv_slot_ptrs[req]`.
//     Grid = (B * T * 4), Block = 256.
__global__ __launch_bounds__(256, 4) void kernel_q4_ple_gate_norm_batched_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ key_in,
    const uint16_t* __restrict__ val_in,
    const uint16_t* __restrict__ w_norm_key,
    const uint16_t* __restrict__ w_norm_query,
    const uint16_t* __restrict__ w_norm_conv,
    const uint64_t* __restrict__ conv_slot_ptrs,
    uint16_t* __restrict__ gated_out,
    uint16_t* __restrict__ ent_conv_out,
    uint32_t B,
    uint32_t T
) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tok_glob = bid >> 2;
    const uint32_t ramo = bid & 3u;
    const uint32_t L = B * T;
    if (tok_glob >= L) return;

    const uint32_t req = tok_glob / T;
    const uint32_t j = tok_glob - req * T;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    constexpr uint32_t ITERS = 4u;
    const uint64_t off_tok = (uint64_t(tok_glob) * 4u + ramo) * 2048u;
    const uint32_t off_w = ramo * 2048u;

    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_in + off_tok);
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(key_in + off_tok);
    const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(val_in + uint64_t(tok_glob) * 2048u);
    const uint32_t* wk_u32 = reinterpret_cast<const uint32_t*>(w_norm_key + off_w);
    const uint32_t* wq_u32 = reinterpret_cast<const uint32_t*>(w_norm_query + off_w);
    const uint32_t* wc_u32 = reinterpret_cast<const uint32_t*>(w_norm_conv + off_w);
    uint32_t* g_u32 = reinterpret_cast<uint32_t*>(gated_out + off_tok);

    float kx[8], qx[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t pk = k_u32[idx];
        const uint32_t pq = x_u32[idx];
        const float k0 = bf16_para_f32(uint16_t(pk));
        const float k1 = bf16_para_f32(uint16_t(pk >> 16));
        const float q0 = bf16_para_f32(uint16_t(pq));
        const float q1 = bf16_para_f32(uint16_t(pq >> 16));
        kx[2u * i] = k0;
        kx[2u * i + 1u] = k1;
        qx[2u * i] = q0;
        qx[2u * i + 1u] = q1;
        sq_k = fmaf(k0, k0, fmaf(k1, k1, sq_k));
        sq_q = fmaf(q0, q0, fmaf(q1, q1, sq_q));
    }

    sq_k = reduzir_soma_wave64(sq_k);
    sq_q = reduzir_soma_wave64(sq_q);
    __shared__ float lds_sk[4], lds_sq[4], lds_dot[4];
    if (lane == 0u) {
        lds_sk[wave] = sq_k;
        lds_sq[wave] = sq_q;
    }
    __syncthreads();
    const float inv_k = rsqrtf((lds_sk[0] + lds_sk[1] + lds_sk[2] + lds_sk[3]) * (1.0f / 2048.0f) + 1e-6f);
    const float inv_q = rsqrtf((lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3]) * (1.0f / 2048.0f) + 1e-6f);

    float dot = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t pwk = wk_u32[idx];
        const uint32_t pwq = wq_u32[idx];
        const float kn0 = bf16_para_f32(f32_para_bf16_rne(kx[2u * i] * inv_k * (1.0f + bf16_para_f32(uint16_t(pwk)))));
        const float kn1 = bf16_para_f32(f32_para_bf16_rne(kx[2u * i + 1u] * inv_k * (1.0f + bf16_para_f32(uint16_t(pwk >> 16)))));
        const float qn0 = bf16_para_f32(f32_para_bf16_rne(qx[2u * i] * inv_q * (1.0f + bf16_para_f32(uint16_t(pwq)))));
        const float qn1 = bf16_para_f32(f32_para_bf16_rne(qx[2u * i + 1u] * inv_q * (1.0f + bf16_para_f32(uint16_t(pwq >> 16)))));
        dot = fmaf(kn0, qn0, fmaf(kn1, qn1, dot));
    }

    dot = reduzir_soma_wave64(dot);
    if (lane == 0u) lds_dot[wave] = dot;
    __syncthreads();
    const float score = (lds_dot[0] + lds_dot[1] + lds_dot[2] + lds_dot[3]) * 0.02209708691207961f;
    const float sinal = (score > 0.0f) ? 1.0f : ((score < 0.0f) ? -1.0f : 0.0f);
    const float mag = fmaxf(fabsf(score), 1e-6f);
    const float gate_f = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-(sinal * sqrtf(mag))))));

    float gv[8];
    float sq_g = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t pv = v_u32[idx];
        const uint16_t gb0 = f32_para_bf16_rne(gate_f * bf16_para_f32(uint16_t(pv)));
        const uint16_t gb1 = f32_para_bf16_rne(gate_f * bf16_para_f32(uint16_t(pv >> 16)));
        g_u32[idx] = uint32_t(gb0) | (uint32_t(gb1) << 16);
        const float gf0 = bf16_para_f32(gb0);
        const float gf1 = bf16_para_f32(gb1);
        gv[2u * i] = gf0;
        gv[2u * i + 1u] = gf1;
        sq_g = fmaf(gf0, gf0, fmaf(gf1, gf1, sq_g));
    }

    sq_g = reduzir_soma_wave64(sq_g);
    if (lane == 0u) lds_sk[wave] = sq_g;
    __syncthreads();
    const float inv_g = rsqrtf((lds_sk[0] + lds_sk[1] + lds_sk[2] + lds_sk[3]) * (1.0f / 2048.0f) + 1e-6f);

    const uint32_t cols_ent = 9u + T;
    const uint16_t* hist_conv = reinterpret_cast<const uint16_t*>(conv_slot_ptrs[req]);
    uint16_t* ent_req = ent_conv_out + uint64_t(req) * 8192u * cols_ent;

    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t pwc = wc_u32[idx];
        const uint16_t n0 = f32_para_bf16_rne(gv[2u * i] * inv_g * (1.0f + bf16_para_f32(uint16_t(pwc))));
        const uint16_t n1 = f32_para_bf16_rne(gv[2u * i + 1u] * inv_g * (1.0f + bf16_para_f32(uint16_t(pwc >> 16))));
        const uint32_t c0 = off_w + idx * 2u;
        const uint32_t c1 = c0 + 1u;
        ent_req[uint64_t(c0) * cols_ent + 9u + j] = n0;
        ent_req[uint64_t(c1) * cols_ent + 9u + j] = n1;

        if (j == 0u) {
            const uint16_t* h0 = hist_conv + uint64_t(c0) * 9u;
            const uint16_t* h1 = hist_conv + uint64_t(c1) * 9u;
            uint16_t* e0 = ent_req + uint64_t(c0) * cols_ent;
            uint16_t* e1 = ent_req + uint64_t(c1) * cols_ent;
            #pragma unroll
            for (uint32_t k = 0u; k < 9u; ++k) {
                e0[k] = h0[k];
                e1[k] = h1[k];
            }
        }
    }
}

// 8c. PLE conv1d dilatada 3 + IEEE SiLU + soma residual in-place batched (`Grid = (32, B * T)`, `Block = 256`).
__global__ __launch_bounds__(256, 4) void kernel_q4_ple_conv_silu_res_batched_bf16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ gated_in,
    const uint16_t* __restrict__ ent_conv,
    const uint16_t* __restrict__ w_conv,
    uint16_t* __restrict__ x_out,
    uint32_t B,
    uint32_t T
) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t tok_glob = blockIdx.y;
    const uint32_t L = B * T;
    if (c >= 8192u || tok_glob >= L) return;

    const uint32_t req = tok_glob / T;
    const uint32_t j = tok_glob - req * T;
    const uint32_t cols_ent = 9u + T;
    const uint16_t* ec = ent_conv + (uint64_t(req) * 8192u + c) * cols_ent;
    const uint16_t* wc = w_conv + uint64_t(c) * 4u;

    float acc = bf16_para_f32(ec[j + 0u]) * bf16_para_f32(wc[0]);
    acc = fmaf(bf16_para_f32(ec[j + 3u]), bf16_para_f32(wc[1]), acc);
    acc = fmaf(bf16_para_f32(ec[j + 6u]), bf16_para_f32(wc[2]), acc);
    acc = fmaf(bf16_para_f32(ec[j + 9u]), bf16_para_f32(wc[3]), acc);

    const float cb = bf16_para_f32(f32_para_bf16_rne(acc));
    const float cy = bf16_para_f32(f32_para_bf16_rne(cb * (1.0f / (1.0f + expf(-cb)))));
    const uint64_t idx = uint64_t(tok_glob) * 8192u + c;
    const float g = bf16_para_f32(gated_in[idx]);
    const float x = bf16_para_f32(x_in[idx]);
    x_out[idx] = f32_para_bf16_rne(x + (g + cy));
}

// 8d. Helper inline da convolução causal 1D (largura 4) + SiLU + arredondamento BF16 RNE por canal GDN.
// @llmdoc Calcula `bf16(silu(conv1d_k4(hist[c, 0..2], qkvzba_req[0..j, c], w_conv[c, 0..3])))` inline em FP32 para o
//         canal `c` e token `j` usando `PtrGlobalConst<uint16_t>` (0 `flat_*`) e carga vetorizada `uint64_t` de `w_conv`.
__device__ __forceinline__ float gdn_conv1d_silu_canal_inline_q4(
    PtrGlobalConst<uint16_t> conv_slot,
    const uint16_t* __restrict__ qkvzba_req,
    const uint16_t* __restrict__ w_conv,
    uint32_t c,
    uint32_t j
) {
    // Ciclo 2: aritmética estritamente 32-bit (`c <= 8191`, `j < 32`, `j * 12352 <= 382912 < 2^32`) eliminando
    // até 24× `v_mad_u64_u32` por kernel GDN em todos os 4 kernels (`splitdv`/`norm_gate_lote`/`replay_*`)!
    const uint32_t hist_off = c * 3u;
    const uint16_t* q_col = qkvzba_req + c;

    const float x0 = bf16_para_f32((j < 3u) ? conv_slot[hist_off + j] : q_col[(j - 3u) * 12352u]);
    const float x1 = bf16_para_f32((j + 1u < 3u) ? conv_slot[hist_off + j + 1u] : q_col[(j - 2u) * 12352u]);
    const float x2 = bf16_para_f32((j + 2u < 3u) ? conv_slot[hist_off + j + 2u] : q_col[(j - 1u) * 12352u]);
    const float x3 = bf16_para_f32(q_col[j * 12352u]);

    const uint64_t w_pack = reinterpret_cast<const uint64_t*>(w_conv)[c];
    const float w0 = bf16_para_f32(uint16_t(w_pack));
    const float w1 = bf16_para_f32(uint16_t(w_pack >> 16));
    const float w2 = bf16_para_f32(uint16_t(w_pack >> 32));
    const float w3 = bf16_para_f32(uint16_t(w_pack >> 48));

    const float y = fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)));
    const float silu = y * (1.0f / (1.0f + expf(-y)));
    return bf16_para_f32(f32_para_bf16_rne(silu));
}

// 8e-c. Epílogo in-place GDN `RMSNorm(core_bf16) * w_norm * sigmoid(z)` residente em L2 sobre `gated_out`:
//       Grid = (32, B * T), Block = 64 (1 wave64 por cabeça/token, 0 LDS, 0 `__syncthreads()`, 100% DPP!).
// @llmdoc Completa `kernel_q4_gdn_passo_fundido_replay_splitdv_bf16` reproduzindo RMSNorm+gate sobre `c_bf` sem scratch extra
//         (redução wave64 com 2 elementos/lane; ordem de associação FP32 distinta da versão anterior de 2 waves, sem paridade bit a bit).
__global__ __launch_bounds__(64, 8) void kernel_q4_gdn_rmsnorm_gate_inplace_bf16(
    const uint16_t* __restrict__ qkvzba,
    const uint16_t* __restrict__ w_norm_bf16,
    uint16_t* __restrict__ gated_out_bf16,
    uint32_t L
) {
    const uint32_t h = blockIdx.x;    // 0..31
    const uint32_t tok = blockIdx.y;  // 0..B*T-1
    if (h >= 32u || tok >= L) return;

    const uint32_t lane = threadIdx.x;  // 0..63
    uint16_t* g_dst = gated_out_bf16 + (uint64_t(tok) * 32u + h) * 128u;
    const float c_bf0 = bf16_para_f32(g_dst[lane]);
    const float c_bf1 = bf16_para_f32(g_dst[lane + 64u]);

    const float c_sq = reduzir_soma_wave64(fmaf(c_bf0, c_bf0, c_bf1 * c_bf1));
    const float inv_rms = rsqrtf(c_sq * (1.0f / 128.0f) + 1e-6f);

    const float w_n0 = bf16_para_f32(w_norm_bf16[lane]);
    const float w_n1 = bf16_para_f32(w_norm_bf16[lane + 64u]);
    const float n0 = bf16_para_f32(f32_para_bf16_rne(c_bf0 * inv_rms)) * w_n0;
    const float n1 = bf16_para_f32(f32_para_bf16_rne(c_bf1 * inv_rms)) * w_n1;

    const uint16_t* row_qkvzba = qkvzba + uint64_t(tok) * 12352u;
    const uint64_t z_base = 8192u + uint64_t(h) * 128u;
    const float z0 = bf16_para_f32(row_qkvzba[z_base + lane]);
    const float z1 = bf16_para_f32(row_qkvzba[z_base + lane + 64u]);
    const float g0 = bf16_para_f32(f32_para_bf16_rne(n0)) * (1.0f / (1.0f + expf(-z0)));
    const float g1 = bf16_para_f32(f32_para_bf16_rne(n1)) * (1.0f / (1.0f + expf(-z1)));
    g_dst[lane] = f32_para_bf16_rne(g0);
    g_dst[lane + 64u] = f32_para_bf16_rne(g1);
}

// 8f. Fusão QSA `norm_rope_scatter + pool_comp` batched multi-slot (`Grid = (B * T, 23)`, `Block = 256`).
//     Invariante 100% livre de data race cross-CTA: para `job == 22` (grupo `g = (pos_ini >> 2) + j_tok`
//     com `g < (pos_ini + T) >> 2`), cada `p_m = g*4 + m` satisfaz `p_m < pos_ini + T`: lê `raw_key_cache`
//     para `p_m < pos_ini` (anel de 64 entradas por slot com `T <= kMaxLDec = 32 <= 60`, logo `(pos_ini + j_tok) & 63`
//     nunca colide com `(pos_ini - 3 .. pos_ini - 1) & 63`) e lê direto de `idx_qk` somente-leitura para `p_m >= pos_ini`.
__global__ __launch_bounds__(256, 4) void kernel_q4_qsa_norm_rope_scatter_pool_lote_bf16(
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ idx_qk,
    const uint16_t* __restrict__ w_q_norm,
    const uint16_t* __restrict__ w_k_norm,
    const uint16_t* __restrict__ w_iq_norm,
    const uint16_t* __restrict__ w_k_ln,
    const uint16_t* __restrict__ cos_cache,
    const uint16_t* __restrict__ sin_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int32_t* __restrict__ pos_por_req,
    const int32_t* __restrict__ mrope_delta_por_req,
    uint16_t* __restrict__ q_rope_out,
    uint16_t* __restrict__ iq_rope_out,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ raw_key_cache,
    uint16_t* __restrict__ comp_key_cache,
    int32_t rope_desl,
    uint32_t max_rope_pos,
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    const int32_t* __restrict__ slot_ids_por_req = nullptr,
    uint32_t n_slots_fis = 0u
) {
    const uint32_t t_glob = blockIdx.x;
    const uint32_t job = blockIdx.y;
    const uint32_t L = B * T;
    if (t_glob >= L || job >= 23u) return;

    const uint32_t req = t_glob / T;
    const uint32_t j_tok = t_glob - req * T;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    int32_t s_id_cauda = 0;
    s_id_cauda = (slot_ids_por_req != nullptr) ? slot_ids_por_req[req] : -2;
    if (s_id_cauda < -1 || (s_id_cauda >= 0 && uint32_t(s_id_cauda) >= n_slots_fis)) {
        if (job < 16u) {
            q_rope_out[(uint64_t(t_glob) * 16u + job) * 256u + tid] = 0x7fc0u;
        } else if (job >= 18u && job < 22u && tid < 128u) {
            iq_rope_out[(uint64_t(t_glob) * 4u + (job - 18u)) * 128u + tid] = 0x7fc0u;
        }
        return;
    }

    const uint32_t pos_ini = uint32_t(pos_por_req[req]);
    const int32_t desl_efetivo = rope_desl + (mrope_delta_por_req != nullptr ? mrope_delta_por_req[req] : 0);
    const int64_t* pags_req = paginas_por_req + uint64_t(req) * pag_stride;

    __shared__ float lds_s[4];
    __shared__ float lds_n[256];

    if (job == 22u) {
        const uint32_t g_ini = pos_ini >> 2;
        const uint32_t g_fim = (pos_ini + T) >> 2;
        const uint32_t g = g_ini + j_tok;
        if (g >= g_fim) return;

        const uint32_t p_log_g = g >> 2;
        if (p_log_g >= pag_stride) return;
        const uint64_t p_fis = uint64_t(pags_req[p_log_g]);
        const uint32_t g_in_pag = g & 3u;

        float pooled = 0.0f;
        if (tid < 128u) {
            float soma = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t p_m = (g << 2) + m;
                uint16_t rk;
                if (p_m < pos_ini) {
                    rk = (s_id_cauda >= 0)
                        ? raw_key_cache[((uint64_t(uint32_t(s_id_cauda)) << 6) + (p_m & 63u)) * 128u + tid]
                        : 0u;
                } else {
                    const uint32_t tok_m = req * T + (p_m - pos_ini);
                    rk = idx_qk[uint64_t(tok_m) * 640u + 512u + tid];
                }
                soma += bf16_para_f32(rk);
            }
            pooled = bf16_para_f32(f32_para_bf16_rne(soma * 0.25f));
        }
        const float sq = reduzir_soma_wave64(pooled * pooled);
        if (lane == 0u) lds_s[wave] = sq;
        __syncthreads();

        uint16_t nb = 0u;
        if (tid < 128u) {
            const float inv = rsqrtf((lds_s[0] + lds_s[1]) * (1.0f / 128.0f) + 1e-6f);
            nb = f32_para_bf16_rne(pooled * inv * (1.0f + bf16_para_f32(w_k_ln[tid])));
            lds_n[tid] = bf16_para_f32(nb);
        }
        __syncthreads();

        if (tid < 128u) {
            int32_t pos_comp_s = int32_t(g * 4u) + desl_efetivo;
            if (pos_comp_s < 0) pos_comp_s = 0;
            if (uint32_t(pos_comp_s) >= max_rope_pos) pos_comp_s = int32_t(max_rope_pos - 1u);
            const uint32_t pos_comp = uint32_t(pos_comp_s);
            const uint16_t* cos_row = cos_cache + uint64_t(pos_comp) * 32u;
            const uint16_t* sin_row = sin_cache + uint64_t(pos_comp) * 32u;

            uint16_t out_bf = nb;
            if (tid < 32u) {
                const float c = bf16_para_f32(cos_row[tid]);
                const float s = bf16_para_f32(sin_row[tid]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c - lds_n[tid + 32u] * s);
            } else if (tid < 64u) {
                const uint32_t j = tid - 32u;
                const float c = bf16_para_f32(cos_row[j]);
                const float s = bf16_para_f32(sin_row[j]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c + lds_n[j] * s);
            }
            comp_key_cache[((p_fis << 2) + g_in_pag) * 128u + tid] = out_bf;
        }
        return;
    }

    const uint32_t pos = pos_ini + j_tok;
    int32_t pos_rope_s = int32_t(pos) + desl_efetivo;
    if (pos_rope_s < 0) pos_rope_s = 0;
    if (uint32_t(pos_rope_s) >= max_rope_pos) pos_rope_s = int32_t(max_rope_pos - 1u);
    const uint32_t pos_rope = uint32_t(pos_rope_s);

    const uint32_t p_log = pos >> 4;
    // Achado `53c06522` #1 (fail-loud D-R32-1): o guard `p_log >= pag_stride` protege SOMENTE os acessos a página
    // (`pags_req`/`k_cache`/`v_cache`/`raw_key_cache`), sem silenciar `q_rope_out` (`job < 16`) nem `iq_rope_out`
    // (`job 18..21`), envenenando `q_rope_out`/`iq_rope_out` com `qNaN` (`0x7fc0u`) quando fora do limite!
    const bool pag_valida = (p_log < pag_stride);
    const uint64_t p_fis = pag_valida ? uint64_t(pags_req[p_log]) : 0ULL;
    const uint64_t slot_fis = (p_fis << 4) + (pos & 15u);

    const uint16_t* cos_row = cos_cache + uint64_t(pos_rope) * 32u;
    const uint16_t* sin_row = sin_cache + uint64_t(pos_rope) * 32u;

    if (job < 18u) {
        const bool eh_q = (job < 16u);
        const uint32_t h = eh_q ? job : (job - 16u);
        if (!pag_valida) {
            if (eh_q) {
                q_rope_out[(uint64_t(t_glob) * 16u + h) * 256u + tid] = 0x7fc0u;
            }
            return;
        }
        const uint16_t* src = eh_q
            ? (qkv + uint64_t(t_glob) * 9216u + 4096u + uint64_t(h) * 256u)
            : (qkv + uint64_t(t_glob) * 9216u + 8192u + uint64_t(h) * 256u);
        const uint16_t* w_n = eh_q ? w_q_norm : w_k_norm;

        const float xv = bf16_para_f32(src[tid]);
        const float sq = reduzir_soma_wave64(xv * xv);
        if (lane == 0u) lds_s[wave] = sq;
        __syncthreads();
        const float inv = rsqrtf((lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]) * (1.0f / 256.0f) + 1e-6f);
        const uint16_t nb = f32_para_bf16_rne(xv * inv * (1.0f + bf16_para_f32(w_n[tid])));
        lds_n[tid] = bf16_para_f32(nb);
        __syncthreads();

        uint16_t out_bf = nb;
        if (tid < 32u) {
            const float c = bf16_para_f32(cos_row[tid]);
            const float s = bf16_para_f32(sin_row[tid]);
            out_bf = f32_para_bf16_rne(lds_n[tid] * c - lds_n[tid + 32u] * s);
        } else if (tid < 64u) {
            const uint32_t j = tid - 32u;
            const float c = bf16_para_f32(cos_row[j]);
            const float s = bf16_para_f32(sin_row[j]);
            out_bf = f32_para_bf16_rne(lds_n[tid] * c + lds_n[j] * s);
        }

        if (eh_q) {
            q_rope_out[(uint64_t(t_glob) * 16u + h) * 256u + tid] = out_bf;
        } else {
            k_cache[(slot_fis * 2u + h) * 256u + tid] = out_bf;
            const uint16_t* v_src = qkv + uint64_t(t_glob) * 9216u + 8704u + uint64_t(h) * 256u;
            v_cache[(slot_fis * 2u + h) * 256u + tid] = v_src[tid];
        }
    } else {
        const uint32_t h = job - 18u;
        if (!pag_valida) {
            if (tid < 128u) {
                iq_rope_out[(uint64_t(t_glob) * 4u + h) * 128u + tid] = 0x7fc0u;
            }
            return;
        }
        float xv = 0.0f;
        if (tid < 128u) {
            const uint16_t* src = idx_qk + uint64_t(t_glob) * 640u + uint64_t(h) * 128u;
            xv = bf16_para_f32(src[tid]);
        }
        const float sq = reduzir_soma_wave64(xv * xv);
        if (lane == 0u) lds_s[wave] = sq;
        __syncthreads();

        uint16_t nb = 0u;
        if (tid < 128u) {
            const float inv = rsqrtf((lds_s[0] + lds_s[1]) * (1.0f / 128.0f) + 1e-6f);
            nb = f32_para_bf16_rne(xv * inv * (1.0f + bf16_para_f32(w_iq_norm[tid])));
            lds_n[tid] = bf16_para_f32(nb);
        }
        __syncthreads();

        if (tid < 128u) {
            uint16_t out_bf = nb;
            if (tid < 32u) {
                const float c = bf16_para_f32(cos_row[tid]);
                const float s = bf16_para_f32(sin_row[tid]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c - lds_n[tid + 32u] * s);
            } else if (tid < 64u) {
                const uint32_t j = tid - 32u;
                const float c = bf16_para_f32(cos_row[j]);
                const float s = bf16_para_f32(sin_row[j]);
                out_bf = f32_para_bf16_rne(lds_n[tid] * c + lds_n[j] * s);
            }
            iq_rope_out[(uint64_t(t_glob) * 4u + h) * 128u + tid] = out_bf;

            if (h == 0u) {
                if (s_id_cauda >= 0) {
                    raw_key_cache[((uint64_t(uint32_t(s_id_cauda)) << 6) + (pos & 63u)) * 128u + tid] =
                        idx_qk[uint64_t(t_glob) * 640u + 512u + tid];
                }
            }
        }
    }
}

// 8h. Escore dos grupos QSA em lote com `T > 4` (`Grid = (gx, B)`, `Block = 256`, `0 LDS`): cada CTA atende uma requisição, com
//     faixa contígua de páginas, e lê a chave comprimida uma vez para até `T_CAP` tokens.
// @llmdoc `relu` em cada cabeça antes da soma, pela mesma `qsa_pontuar_faixa` de `B = 1`: escore idêntico bit a bit.
template <uint32_t T_CAP>
__global__ __launch_bounds__(256, 4) void kernel_q4_qsa_indexer_scores_batched(
    const uint16_t* __restrict__ iq_rope,
    const uint16_t* __restrict__ comp_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int32_t* __restrict__ pos_por_req,
    float* __restrict__ scores_out,
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t g_stride
) {
    static_assert(T_CAP == 1u || T_CAP == 4u || T_CAP == 8u, "T_CAP must be 1, 4 or 8");
    const uint32_t n_ctas_x = gridDim.x;
    const uint32_t wg_lin = blockIdx.y * n_ctas_x + blockIdx.x;
    const uint32_t total_ctas = n_ctas_x * B;
    if (wg_lin >= total_ctas) return;
    const uint32_t swz = swizzle_xcd8_linear(wg_lin, total_ctas);
    const uint32_t req = swz / n_ctas_x;
    const uint32_t cta_x = swz - req * n_ctas_x;
    if (req >= B) return;

    const int32_t pos_ini_s = pos_por_req[req];
    if (pos_ini_s < 0) return;
    const uint32_t pos_ini = uint32_t(pos_ini_s);
    const uint32_t g_lim_pag = pag_stride << 2;
    const uint32_t g_teto = (g_stride < g_lim_pag) ? g_stride : g_lim_pag;
    const uint32_t G_bruto = (pos_ini + T) >> 2;
    const uint32_t G = (G_bruto < g_teto) ? G_bruto : g_teto;
    const uint32_t n_pags = (G + 3u) >> 2;

    // Partição contígua equilibrada de páginas por CTA.
    const uint32_t base_p = n_pags / n_ctas_x;
    const uint32_t rem_p = n_pags - base_p * n_ctas_x;
    const uint32_t p_cta_ini = cta_x * base_p + ((cta_x < rem_p) ? cta_x : rem_p);
    const uint32_t p_cta_fim = p_cta_ini + base_p + ((cta_x < rem_p) ? 1u : 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t p_ini = p_cta_ini + wave * kQsaEscorePassoOnda;
    if (p_ini >= p_cta_fim) return;

    const int64_t* pags_req = paginas_por_req + uint64_t(req) * pag_stride;
    #pragma unroll 1
    for (uint32_t t_ini = 0u; t_ini < T; t_ini += T_CAP) {
        const uint32_t t_cnt = (T - t_ini < T_CAP) ? (T - t_ini) : T_CAP;
        const uint64_t q0 = uint64_t(req) * T + t_ini;
        qsa_pontuar_faixa<T_CAP, false>(
            iq_rope + q0 * 512u, comp_cache, pags_req, scores_out + q0 * g_stride, g_stride,
            t_cnt, pos_ini + t_ini, G, p_ini, p_cta_fim, tid & 63u
        );
    }
}

// 8h-b. Escore dos grupos QSA em lote com `T <= 4` e páginas compartilhadas (`B * T <= 32`, `Grid = 1024`, `Block = 256`):
//       consultas das `B` requisições em LDS (32 KiB) e uma leitura da chave comprimida por página física, reaproveitada pelas
//       requisições seguintes que têm a mesma página (caso das cópias que dividem o prefixo).
// @llmdoc `relu` em cada cabeça antes da soma, pela mesma `qsa_escore_bloco` de `B = 1`: escore idêntico bit a bit.
__global__ __launch_bounds__(256, 4) void kernel_q4_qsa_indexer_scores_cow_lote_bf16(
    const uint16_t* __restrict__ iq_rope,
    const uint16_t* __restrict__ comp_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int32_t* __restrict__ pos_por_req,
    float* __restrict__ scores_out,
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t g_stride
) {
    if (B == 0u || B > kQsaEscoreMaxB || T == 0u || T > 4u) return;
    __shared__ QsaLdsLote lds;
    qsa_pontuar_lote_compartilhado(
        lds, iq_rope, comp_cache, paginas_por_req, pos_por_req, scores_out, pag_stride, B, T, g_stride,
        swizzle_xcd8_linear(blockIdx.x, gridDim.x), gridDim.x, threadIdx.x
    );
}

// 8i. QSA Radix Top-512 batched multi-slot longo (`Grid = (B * T)`, `Block = 1024`, ~40 KiB LDS, `0 ds_bpermute`):
//     Ciclo 8A: para `G_efetivo <= 65.536` (`<= 262.144` tokens), faz 1 ÚNICA passagem HBM3/L2 em burst paralelo de até
//     `16× float4` (64 VGPRs, `0 spill`, `0 private_seg`) sobreposto ao zeramento de LDS; Passes 2, 3 e Emissão rodam
//     100% em VGPRs (eliminando 100% do fallback 4-pass HBM3 mesmo em camadas concentradas!), com `acumular_hist4_wave`,
//     `acumular_hist1_wave`, `somar_prefixo_16_dpp` e `emitir_todos_ge` após Passe 3.
// @llmdoc Ciclo 8A + Frente F5 (QSA longo `64k–256k`): trata curto+longo mistos exatamente, 100% bit-a-bit idêntico em ordem crescente de `g`.
__global__ __launch_bounds__(1024, 1) void kernel_q4_qsa_radix_top512_batched(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ pos_por_req,
    int64_t* __restrict__ top_g_out,
    uint32_t B,
    uint32_t T,
    uint32_t g_stride,
    uint32_t k_top
) {
    const uint32_t q = blockIdx.x;
    const uint32_t L = B * T;
    if (q >= L || k_top == 0u) return;

    const uint32_t req = q / T;
    const uint32_t j_tok = q - req * T;
    const int32_t pos_ini_s = pos_por_req[req];
    const uint32_t pos_ini = (pos_ini_s > 0) ? uint32_t(pos_ini_s) : 0u;
    const uint32_t G_bruto = (pos_ini_s < 0) ? 0u : ((pos_ini + T) >> 2);
    const uint32_t G = (G_bruto < g_stride) ? G_bruto : g_stride;
    const uint32_t max_g_valido = (pos_ini_s < 0) ? 0u : ((pos_ini + j_tok + 1u) >> 2);
    const uint32_t G_efetivo = (max_g_valido < G) ? max_g_valido : G;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;

    int64_t* row_top = top_g_out + uint64_t(q) * k_top;
    if (G_efetivo <= k_top) {
        for (uint32_t i = tid; i < k_top; i += 1024u) {
            row_top[i] = (i < G_efetivo) ? int64_t(i) : int64_t(-1);
        }
        return;
    }

    const float* row_scores = scores_in + uint64_t(q) * g_stride;
    const uint32_t g_vec_lim = G_efetivo & ~3u;

    constexpr uint32_t kCandCap = 4096u;
    constexpr uint32_t kRegChunks = 16u;       // 16 * 4096 = 65.536 grupos (~262.144 tokens) em 1 passada HBM3!
    constexpr uint32_t kHistP1Stride = 2056u;  // +8 uint32 (+32 B = 8 bancos): 4 cópias em bancos disjuntos {0,8,16,24}
    __shared__ uint32_t hist[2048];
    __shared__ union {
        uint32_t p1_hist[4][kHistP1Stride];
        struct {
            uint32_t g[kCandCap];
            uint32_t k[kCandCap];
        } cand;
    } lds_u;
    uint32_t* const s_cand_g = lds_u.cand.g;
    uint32_t* const s_cand_k = lds_u.cand.k;
    uint32_t* const lds_hist = lds_u.p1_hist[wave_s & 3u];
    __shared__ uint32_t s_wave_tot[2][16];
    __shared__ uint32_t s_wave_eq[2][16];
    __shared__ uint32_t s_alvo_bucket;
    __shared__ uint32_t s_alvo_antes;
    __shared__ uint32_t s_alvo_cnt;

    auto localizar_bucket_decrescente = [&](uint32_t k_alvo) {
        const uint32_t b_lo = (1023u - tid) << 1;
        const uint32_t c0 = hist[b_lo + 0u];
        const uint32_t c1 = hist[b_lo + 1u];
        const uint32_t soma2 = c0 + c1;

        const uint32_t scan_w = varredura_inclusiva_wave64_u32(soma2, lane);
        if (lane == 63u) s_wave_tot[0][wave_s] = scan_w;
        __syncthreads();

        uint32_t off_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot[0], lane, wave_s, off_w, dummy_tot);
        const uint32_t inc = scan_w + off_w;
        const uint32_t exc = inc - soma2;

        if (exc < k_alvo && inc >= k_alvo) {
            if (exc + c1 >= k_alvo) {
                s_alvo_bucket = b_lo + 1u;
                s_alvo_antes = exc;
                s_alvo_cnt = c1;
            } else {
                s_alvo_bucket = b_lo;
                s_alvo_antes = exc + c1;
                s_alvo_cnt = c0;
            }
        }
        __syncthreads();
    };

    // Frente P2 QSA longo: 1-pass VGPR sem mux `selecionar_rk`, `conv4_chave` fundido no Passe 1,
    // 4 cópias LDS nos Passes 2 e 3 (`p1_hist[4][2056]`) e Emissão compacta (2/4 barreiras).
    if (G_efetivo <= kRegChunks * 4096u) {
        const uint32_t n_full = G_efetivo >> 12;
        const uint32_t n_chunks = (G_efetivo + 4095u) >> 12;
        const bool tem_tail = (n_chunks > n_full);

        uint4 rk0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk3 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk5 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk6 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk7 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk8 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk9 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk10 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk11 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk12 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk13 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk14 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rk15 = make_uint4(0u, 0u, 0u, 0u);

        auto conv4_chave = [](uint4 raw) -> uint4 {
            return make_uint4(
                uint_float_para_chave_radix_ord(raw.x),
                uint_float_para_chave_radix_ord(raw.y),
                uint_float_para_chave_radix_ord(raw.z),
                uint_float_para_chave_radix_ord(raw.w)
            );
        };

        auto aplicar_todos_full = [&](auto&& fn) {
            if (n_full > 0u) {
                fn(0u, rk0);
                if (1u < n_full) fn(1u, rk1);
                if (2u < n_full) fn(2u, rk2);
                if (3u < n_full) fn(3u, rk3);
                if (n_full > 4u) {
                    fn(4u, rk4);
                    if (5u < n_full) fn(5u, rk5);
                    if (6u < n_full) fn(6u, rk6);
                    if (7u < n_full) fn(7u, rk7);
                    if (n_full > 8u) {
                        fn(8u, rk8);
                        if (9u < n_full) fn(9u, rk9);
                        if (10u < n_full) fn(10u, rk10);
                        if (11u < n_full) fn(11u, rk11);
                        if (n_full > 12u) {
                            fn(12u, rk12);
                            if (13u < n_full) fn(13u, rk13);
                            if (14u < n_full) fn(14u, rk14);
                            if (15u < n_full) fn(15u, rk15);
                        }
                    }
                }
            }
        };

        const float* base_t = row_scores + tid * 4u;
        aplicar_todos_full([&](uint32_t c_idx, uint4& rk) {
            rk = *reinterpret_cast<const uint4*>(base_t + c_idx * 4096u);
        });

        uint4 rk_tail = make_uint4(0u, 0u, 0u, 0u);
        if (tem_tail) {
            const uint32_t g0 = (n_full << 12) + tid * 4u;
            if (g0 + 3u < G_efetivo) {
                rk_tail = *reinterpret_cast<const uint4*>(row_scores + g0);
            } else {
                const uint32_t t0 = (g0 + 0u < G_efetivo) ? __float_as_uint(row_scores[g0 + 0u]) : 0u;
                const uint32_t t1 = (g0 + 1u < G_efetivo) ? __float_as_uint(row_scores[g0 + 1u]) : 0u;
                const uint32_t t2 = (g0 + 2u < G_efetivo) ? __float_as_uint(row_scores[g0 + 2u]) : 0u;
                rk_tail = make_uint4(t0, t1, t2, 0u);
            }
        }

        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            lds_u.p1_hist[c][tid] = 0u;
            lds_u.p1_hist[c][tid + 1024u] = 0u;
        }
        __syncthreads();

        aplicar_todos_full([&](uint32_t, uint4& rk) {
            rk = conv4_chave(rk);
            acumular_hist4_wave(lds_hist, lane, rk.x >> 21, rk.y >> 21, rk.z >> 21, rk.w >> 21);
        });
        if (tem_tail) {
            const uint32_t g0 = (n_full << 12) + tid * 4u;
            const uint32_t k0 = (g0 + 0u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.x) : 0u;
            const uint32_t k1 = (g0 + 1u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.y) : 0u;
            const uint32_t k2 = (g0 + 2u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.z) : 0u;
            const uint32_t k3 = (g0 + 3u < G_efetivo) ? uint_float_para_chave_radix_ord(rk_tail.w) : 0u;
            rk_tail = make_uint4(k0, k1, k2, k3);
            acumular_hist1_wave(lds_hist, lane, k0 != 0u, k0 >> 21);
            acumular_hist1_wave(lds_hist, lane, k1 != 0u, k1 >> 21);
            acumular_hist1_wave(lds_hist, lane, k2 != 0u, k2 >> 21);
            acumular_hist1_wave(lds_hist, lane, k3 != 0u, k3 >> 21);
        }
        __syncthreads();
        hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                    lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
        hist[tid + 1024u] = lds_u.p1_hist[0][tid + 1024u] + lds_u.p1_hist[1][tid + 1024u] +
                            lds_u.p1_hist[2][tid + 1024u] + lds_u.p1_hist[3][tid + 1024u];
        __syncthreads();

        uint32_t prefixo = 0u;
        uint32_t k_restante = k_top;
        bool emitir_todos_ge = false;

        localizar_bucket_decrescente(k_restante);
        const uint32_t b1 = s_alvo_bucket;
        prefixo |= (b1 << 21);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

        if (!emitir_todos_ge) {
            const bool p2_1copia = (s_alvo_cnt <= 2048u);
            if (p2_1copia) {
                hist[tid] = 0u;
                hist[tid + 1024u] = 0u;
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    lds_u.p1_hist[c][tid] = 0u;
                    lds_u.p1_hist[c][tid + 1024u] = 0u;
                }
            }
            uint32_t* const p2_dst = p2_1copia ? hist : lds_hist;
            __syncthreads();
            auto p2_chunk = [&](uint32_t, const uint4& kv) {
                const bool m0 = ((kv.x >> 21) == b1);
                const bool m1 = ((kv.y >> 21) == b1);
                const bool m2 = ((kv.z >> 21) == b1);
                const bool m3 = ((kv.w >> 21) == b1);
                if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                    acumular_hist1_wave(p2_dst, lane, m0, (kv.x >> 10) & 0x7ffu);
                    acumular_hist1_wave(p2_dst, lane, m1, (kv.y >> 10) & 0x7ffu);
                    acumular_hist1_wave(p2_dst, lane, m2, (kv.z >> 10) & 0x7ffu);
                    acumular_hist1_wave(p2_dst, lane, m3, (kv.w >> 10) & 0x7ffu);
                }
            };
            aplicar_todos_full(p2_chunk);
            if (tem_tail) p2_chunk(n_full, rk_tail);
            __syncthreads();
            if (!p2_1copia) {
                hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                            lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
                hist[tid + 1024u] = lds_u.p1_hist[0][tid + 1024u] + lds_u.p1_hist[1][tid + 1024u] +
                                    lds_u.p1_hist[2][tid + 1024u] + lds_u.p1_hist[3][tid + 1024u];
                __syncthreads();
            }
            localizar_bucket_decrescente(k_restante);
            prefixo |= (s_alvo_bucket << 10);
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        if (!emitir_todos_ge) {
            const bool p3_1copia = (s_alvo_cnt <= 2048u);
            if (p3_1copia) {
                hist[tid] = 0u;
                hist[tid + 1024u] = 0u;
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    lds_u.p1_hist[c][tid] = 0u;
                }
                hist[tid + 1024u] = 0u;
            }
            uint32_t* const p3_dst = p3_1copia ? hist : lds_hist;
            __syncthreads();
            auto p3_chunk = [&](uint32_t, const uint4& kv) {
                const bool m0 = ((kv.x & 0xfffffc00u) == prefixo);
                const bool m1 = ((kv.y & 0xfffffc00u) == prefixo);
                const bool m2 = ((kv.z & 0xfffffc00u) == prefixo);
                const bool m3 = ((kv.w & 0xfffffc00u) == prefixo);
                if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                    acumular_hist1_wave(p3_dst, lane, m0, kv.x & 0x3ffu);
                    acumular_hist1_wave(p3_dst, lane, m1, kv.y & 0x3ffu);
                    acumular_hist1_wave(p3_dst, lane, m2, kv.z & 0x3ffu);
                    acumular_hist1_wave(p3_dst, lane, m3, kv.w & 0x3ffu);
                }
            };
            aplicar_todos_full(p3_chunk);
            if (tem_tail) p3_chunk(n_full, rk_tail);
            __syncthreads();
            if (!p3_1copia) {
                hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                            lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
                __syncthreads();
            }
            localizar_bucket_decrescente(k_restante);
            prefixo |= s_alvo_bucket;
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        const uint32_t limiar = prefixo;
        const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
        uint32_t* const s_blk_cnt_en = &lds_u.p1_hist[0][0];
        uint32_t* const s_blk_cnt_eq = &lds_u.p1_hist[0][256];
        uint32_t* const s_scan4_en = &lds_u.p1_hist[0][512];
        uint32_t* const s_scan4_eq = &lds_u.p1_hist[0][528];

        auto ler_s4_pref = [](uint32_t blk64, uint32_t p1, uint32_t p2, uint32_t p3) -> uint32_t {
            const uint32_t lo = (blk64 == 1u) ? p1 : 0u;
            const uint32_t hi = (blk64 == 2u) ? p2 : p3;
            return (blk64 >= 2u) ? hi : lo;
        };

        auto escanear_256_exc = [&](uint32_t* arr, uint32_t* s4, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
            __syncthreads();
            const uint32_t n_slots = n_chunks << 4;
            if (tid < 256u) {
                const uint32_t v = (tid < n_slots) ? arr[tid] : 0u;
                const uint32_t sc = varredura_inclusiva_wave64_u32(v, lane);
                arr[tid] = sc - v;
                if (lane == 63u) s4[wave_s] = sc;
            }
            __syncthreads();
            const uint32_t a0 = s4[0];
            const uint32_t a1 = s4[1];
            const uint32_t a2 = s4[2];
            p1 = a0;
            p2 = a0 + a1;
            p3 = a0 + a1 + a2;
        };

        uint64_t gt_bits = 0ull;
        uint64_t eq_bits = 0ull;
        auto marcar_chunk_em = [&](uint32_t c_idx, const uint4& kv) {
            uint32_t m_gt = 0u;
            uint32_t m_eq = 0u;
            if (emitir_todos_ge) {
                if (kv.x >= limiar) m_gt |= 1u;
                if (kv.y >= limiar) m_gt |= 2u;
                if (kv.z >= limiar) m_gt |= 4u;
                if (kv.w >= limiar) m_gt |= 8u;
                gt_bits |= (uint64_t(m_gt) << (c_idx << 2));
                const uint32_t c_en = uint32_t(__popc(m_gt));
                const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
                if (lane == 63u) s_blk_cnt_en[(c_idx << 4) + wave_s] = w_en;
            } else {
                if (kv.x > limiar) m_gt |= 1u; else if (kv.x == limiar) m_eq |= 1u;
                if (kv.y > limiar) m_gt |= 2u; else if (kv.y == limiar) m_eq |= 2u;
                if (kv.z > limiar) m_gt |= 4u; else if (kv.z == limiar) m_eq |= 4u;
                if (kv.w > limiar) m_gt |= 8u; else if (kv.w == limiar) m_eq |= 8u;
                gt_bits |= (uint64_t(m_gt) << (c_idx << 2));
                eq_bits |= (uint64_t(m_eq) << (c_idx << 2));
                const uint32_t c_eq = uint32_t(__popc(m_eq));
                const uint32_t w_eq = (__ballot(c_eq > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_eq, lane) : 0u;
                if (lane == 63u) s_blk_cnt_eq[(c_idx << 4) + wave_s] = w_eq;
            }
        };
        aplicar_todos_full(marcar_chunk_em);
        if (tem_tail) marcar_chunk_em(n_full, rk_tail);

        if (!emitir_todos_ge) {
            uint32_t eq_p1 = 0u, eq_p2 = 0u, eq_p3 = 0u;
            escanear_256_exc(s_blk_cnt_eq, s_scan4_eq, eq_p1, eq_p2, eq_p3);
            #pragma unroll 1
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                uint32_t m_en = uint32_t((gt_bits >> (c << 2)) & 0xfu);
                const uint32_t m_eq = uint32_t((eq_bits >> (c << 2)) & 0xfu);
                const uint32_t idx = (c << 4) + wave_s;
                const uint32_t off_eq_w = s_blk_cnt_eq[idx] + ler_s4_pref(idx >> 6, eq_p1, eq_p2, eq_p3);
                if (off_eq_w < cota_empate && __ballot(m_eq != 0u) != 0ull) {
                    const uint32_t c_eq = uint32_t(__popc(m_eq));
                    const uint32_t scan_eq = varredura_inclusiva_wave64_u32(c_eq, lane);
                    uint32_t r_eq = off_eq_w + (scan_eq - c_eq);
                    #pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        if ((m_eq >> e) & 1u) {
                            if (r_eq < cota_empate) m_en |= (1u << e);
                            ++r_eq;
                        }
                    }
                    gt_bits |= (uint64_t(m_en) << (c << 2));
                }
                const uint32_t c_en = uint32_t(__popc(m_en));
                const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
                if (lane == 63u) s_blk_cnt_en[idx] = w_en;
            }
        }

        uint32_t en_p1 = 0u, en_p2 = 0u, en_p3 = 0u;
        escanear_256_exc(s_blk_cnt_en, s_scan4_en, en_p1, en_p2, en_p3);
        if (__ballot(gt_bits != 0ull) != 0ull) {
            #pragma unroll 1
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t m_en = uint32_t((gt_bits >> (c << 2)) & 0xfu);
                if (__ballot(m_en != 0u) == 0ull) continue;
                const uint32_t c_en = uint32_t(__popc(m_en));
                const uint32_t scan_en = varredura_inclusiva_wave64_u32(c_en, lane);
                const uint32_t idx = (c << 4) + wave_s;
                const uint32_t off_en = s_blk_cnt_en[idx] + ler_s4_pref(idx >> 6, en_p1, en_p2, en_p3);
                if (m_en != 0u) {
                    const uint32_t g0 = (c << 12) + tid * 4u;
                    uint32_t pos = off_en + (scan_en - c_en);
                    #pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        if (((m_en >> e) & 1u) && pos < k_top) {
                            row_top[pos] = int64_t(g0 + e);
                            ++pos;
                        }
                    }
                }
            }
        }
        return;
    }

    uint32_t prefixo = 0u;
    uint32_t k_restante = k_top;
    bool emitir_todos_ge = false;

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        lds_u.p1_hist[c][tid] = 0u;
        lds_u.p1_hist[c][tid + 1024u] = 0u;
    }
    __syncthreads();
    #pragma unroll 1
    for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 4096u) {
        const float4 v = *reinterpret_cast<const float4*>(row_scores + g4);
        acumular_hist4_wave(
            lds_hist, lane,
            float_para_chave_radix_ord(v.x) >> 21,
            float_para_chave_radix_ord(v.y) >> 21,
            float_para_chave_radix_ord(v.z) >> 21,
            float_para_chave_radix_ord(v.w) >> 21
        );
    }
    for (uint32_t g = g_vec_lim + tid; g < G_efetivo; g += 1024u) {
        const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
        atomicAdd(&lds_hist[k >> 21], 1u);
    }
    __syncthreads();
    hist[tid] = lds_u.p1_hist[0][tid] + lds_u.p1_hist[1][tid] +
                lds_u.p1_hist[2][tid] + lds_u.p1_hist[3][tid];
    hist[tid + 1024u] = lds_u.p1_hist[0][tid + 1024u] + lds_u.p1_hist[1][tid + 1024u] +
                        lds_u.p1_hist[2][tid + 1024u] + lds_u.p1_hist[3][tid + 1024u];
    __syncthreads();
    localizar_bucket_decrescente(k_restante);
    const uint32_t b1 = s_alvo_bucket;
    const uint32_t antes1 = s_alvo_antes;
    const uint32_t cnt1 = s_alvo_cnt;
    prefixo |= (b1 << 21);
    k_restante -= antes1;
    if (cnt1 == k_restante) emitir_todos_ge = true;

    const uint64_t mask_lt = (lane == 0u) ? 0ull : ((1ull << lane) - 1ull);

    if (!emitir_todos_ge && (antes1 + cnt1 <= kCandCap)) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();

        uint32_t n_cand = 0u;
        uint32_t par_p2 = 0u;
        #pragma unroll 1
        for (uint32_t g_base = 0u; g_base < G_efetivo; g_base += 4096u) {
            const uint32_t g0 = g_base + tid * 4u;
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            bool ok[4] = {false, false, false, false};

            if (g0 + 3u < G_efetivo) {
                const float4 v = *reinterpret_cast<const float4*>(row_scores + g0);
                ks[0] = float_para_chave_radix_ord(v.x);
                ks[1] = float_para_chave_radix_ord(v.y);
                ks[2] = float_para_chave_radix_ord(v.z);
                ks[3] = float_para_chave_radix_ord(v.w);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t top11 = ks[e] >> 21;
                    if (top11 >= b1) {
                        ok[e] = true;
                        if (top11 == b1) atomicAdd(&hist[(ks[e] >> 10) & 0x7ffu], 1u);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t g_e = g0 + e;
                    if (g_e < G_efetivo) {
                        ks[e] = float_para_chave_radix_ord(row_scores[g_e]);
                        const uint32_t top11 = ks[e] >> 21;
                        if (top11 >= b1) {
                            ok[e] = true;
                            if (top11 == b1) atomicAdd(&hist[(ks[e] >> 10) & 0x7ffu], 1u);
                        }
                    }
                }
            }

            const uint32_t c_thr = uint32_t(ok[0]) + uint32_t(ok[1]) + uint32_t(ok[2]) + uint32_t(ok[3]);
            const uint32_t scan_w = (__ballot(c_thr > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_thr, lane) : 0u;
            if (lane == 63u) s_wave_tot[par_p2][wave_s] = scan_w;
            __syncthreads();

            uint32_t off_w = 0u, blk_tot = 0u;
            somar_prefixo_16_dpp(s_wave_tot[par_p2], lane, wave_s, off_w, blk_tot);
            if (c_thr > 0u) {
                uint32_t pos = n_cand + off_w + (scan_w - c_thr);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if (ok[e] && pos < kCandCap) {
                        s_cand_g[pos] = g0 + e;
                        s_cand_k[pos] = ks[e];
                        ++pos;
                    }
                }
            }
            n_cand += blk_tot;
            par_p2 ^= 1u;
        }
        __syncthreads();

        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

        if (!emitir_todos_ge) {
            hist[tid] = 0u;
            hist[tid + 1024u] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < n_cand; i += 1024u) {
                const uint32_t k = s_cand_k[i];
                if ((k & 0xfffffc00u) == prefixo) atomicAdd(&hist[k & 0x3ffu], 1u);
            }
            __syncthreads();
            localizar_bucket_decrescente(k_restante);
            prefixo |= s_alvo_bucket;
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        const uint32_t limiar = prefixo;
        const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
        uint32_t out_so_far = 0u;
        uint32_t eq_so_far = 0u;
        uint32_t par_em = 0u;

        for (uint32_t base = 0u; base < n_cand && out_so_far < k_top; base += 1024u) {
            const uint32_t i = base + tid;
            bool is_gt = false, is_eq = false;
            if (i < n_cand) {
                const uint32_t k = s_cand_k[i];
                if (emitir_todos_ge) {
                    is_gt = (k >= limiar);
                } else {
                    is_gt = (k > limiar);
                    is_eq = (k == limiar);
                }
            }
            uint32_t rank_eq = 0u, blk_eq_tot = 0u;
            if (!emitir_todos_ge && eq_so_far < cota_empate) {
                const uint64_t b_eq = __ballot(is_eq);
                const uint32_t w_eq_exc = uint32_t(__popcll(b_eq & mask_lt));
                const uint32_t w_eq_tot = uint32_t(__popcll(b_eq));
                if (lane == 0u) s_wave_eq[par_em][wave_s] = w_eq_tot;
                __syncthreads();
                uint32_t off_eq = 0u;
                somar_prefixo_16_dpp(s_wave_eq[par_em], lane, wave_s, off_eq, blk_eq_tot);
                rank_eq = eq_so_far + off_eq + w_eq_exc;
            }
            const bool entra = is_gt || (is_eq && (eq_so_far < cota_empate) && (rank_eq < cota_empate));
            const uint64_t b_en = __ballot(entra);
            const uint32_t w_en_exc = uint32_t(__popcll(b_en & mask_lt));
            const uint32_t w_en_tot = uint32_t(__popcll(b_en));
            if (lane == 0u) s_wave_tot[par_em][wave_s] = w_en_tot;
            __syncthreads();
            uint32_t off_en = 0u, blk_en_tot = 0u;
            somar_prefixo_16_dpp(s_wave_tot[par_em], lane, wave_s, off_en, blk_en_tot);
            if (entra) {
                const uint32_t pos = out_so_far + off_en + w_en_exc;
                if (pos < k_top) row_top[pos] = int64_t(s_cand_g[i]);
            }
            out_so_far += blk_en_tot;
            eq_so_far += blk_eq_tot;
            par_em ^= 1u;
        }
        return;
    }

    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 4096u) {
            const float4 v = *reinterpret_cast<const float4*>(row_scores + g4);
            const uint32_t k0 = float_para_chave_radix_ord(v.x);
            const uint32_t k1 = float_para_chave_radix_ord(v.y);
            const uint32_t k2 = float_para_chave_radix_ord(v.z);
            const uint32_t k3 = float_para_chave_radix_ord(v.w);
            acumular_hist1_wave(hist, lane, (k0 & 0xffe00000u) == prefixo, (k0 >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, (k1 & 0xffe00000u) == prefixo, (k1 >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, (k2 & 0xffe00000u) == prefixo, (k2 >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, (k3 & 0xffe00000u) == prefixo, (k3 >> 10) & 0x7ffu);
        }
        for (uint32_t g = g_vec_lim + tid; g < G_efetivo; g += 1024u) {
            const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
            if ((k & 0xffe00000u) == prefixo) atomicAdd(&hist[(k >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 4096u) {
            const float4 v = *reinterpret_cast<const float4*>(row_scores + g4);
            const uint32_t k0 = float_para_chave_radix_ord(v.x);
            const uint32_t k1 = float_para_chave_radix_ord(v.y);
            const uint32_t k2 = float_para_chave_radix_ord(v.z);
            const uint32_t k3 = float_para_chave_radix_ord(v.w);
            acumular_hist1_wave(hist, lane, (k0 & 0xfffffc00u) == prefixo, k0 & 0x3ffu);
            acumular_hist1_wave(hist, lane, (k1 & 0xfffffc00u) == prefixo, k1 & 0x3ffu);
            acumular_hist1_wave(hist, lane, (k2 & 0xfffffc00u) == prefixo, k2 & 0x3ffu);
            acumular_hist1_wave(hist, lane, (k3 & 0xfffffc00u) == prefixo, k3 & 0x3ffu);
        }
        for (uint32_t g = g_vec_lim + tid; g < G_efetivo; g += 1024u) {
            const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
            if ((k & 0xfffffc00u) == prefixo) atomicAdd(&hist[k & 0x3ffu], 1u);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= s_alvo_bucket;
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    const uint32_t limiar = prefixo;
    const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
    uint32_t out_so_far = 0u;
    uint32_t eq_so_far = 0u;
    uint32_t par_fb = 0u;

    for (uint32_t g_base = 0u; g_base < G_efetivo && out_so_far < k_top; g_base += 1024u) {
        const uint32_t g = g_base + tid;
        bool is_gt = false, is_eq = false;
        if (g < G_efetivo) {
            const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
            if (emitir_todos_ge) {
                is_gt = (k >= limiar);
            } else {
                is_gt = (k > limiar);
                is_eq = (k == limiar);
            }
        }
        uint32_t rank_eq = 0u, blk_eq_tot = 0u;
        if (!emitir_todos_ge && eq_so_far < cota_empate) {
            const uint64_t b_eq = __ballot(is_eq);
            const uint32_t w_eq_exc = uint32_t(__popcll(b_eq & mask_lt));
            const uint32_t w_eq_tot = uint32_t(__popcll(b_eq));
            if (lane == 0u) s_wave_eq[par_fb][wave_s] = w_eq_tot;
            __syncthreads();
            uint32_t off_eq = 0u;
            somar_prefixo_16_dpp(s_wave_eq[par_fb], lane, wave_s, off_eq, blk_eq_tot);
            rank_eq = eq_so_far + off_eq + w_eq_exc;
        }
        const bool entra = is_gt || (is_eq && (eq_so_far < cota_empate) && (rank_eq < cota_empate));
        const uint64_t b_en = __ballot(entra);
        const uint32_t w_en_exc = uint32_t(__popcll(b_en & mask_lt));
        const uint32_t w_en_tot = uint32_t(__popcll(b_en));
        if (lane == 0u) s_wave_tot[par_fb][wave_s] = w_en_tot;
        __syncthreads();
        uint32_t off_en = 0u, blk_en_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot[par_fb], lane, wave_s, off_en, blk_en_tot);
        if (entra) {
            const uint32_t pos = out_so_far + off_en + w_en_exc;
            if (pos < k_top) row_top[pos] = int64_t(g);
        }
        out_so_far += blk_en_tot;
        eq_so_far += blk_eq_tot;
        par_fb ^= 1u;
    }
}

    // 8i-b. QSA Radix Top-512 Sharded 2-Estágios zero-VRAM (reusa `tmp_o_scratch` antes do Split-KV):
    //       Fase 1: `Grid = (8, L)` (`256` CTAs em `L=32` = 100% das 256 CUs da MI350X!), `Block = 1024`.
    //       Cada shard processa `1/8` de `G_efetivo` (`<= 4.096` grupos em 128k = 1 chunk em 4 VGPRs; `<= 8.192` em 262k
    //       = 2 chunks em 8 VGPRs) e grava seus Top-`k_top` `(key, g)` em ordem crescente de `g` no scratch L2-residente.
    //       Fase 2: `Grid = (L)`, `Block = 1024`. Reduz os `<= 8 * 512 = 4.096` candidatos (sempre 1 único chunk L2!)
    //       para o Top-`k_top` global 100% bit-a-bit idêntico a `kernel_q4_qsa_radix_top512_batched` em ordem crescente de `g`.
    // @llmdoc Onda 2B (`B=4..8` longo `64k–262k`): `0 B` VRAM extra, `<= 80` VGPRs, `0` spill, `0 ds_bpermute`,
    //         100% bit-exato para qualquer distribuição (incluindo empates e NaNs) e 100% capturável em HIP Graph.
    constexpr uint32_t kQsaRadixShards = 8u;
    constexpr uint32_t kQsaRadixScratchStrideU32 = 8200u;  // 4096 keys + 4096 g + 8 cnt por query `q` (`<= 65536` em `tmp_o`)

// @llmdoc Caminho streaming isolado (`__noinline__`) da Fase 1 do Radix Top-512 Sharded acima de `512k` tokens ativos
//         (`G_efetivo > 131.072`, `n_chunks > 8` até `1M` tokens), separado da função inline em registradores para não
//         inflar a pressão de registradores nem o unroll do caminho rápido `<= 512k`, preservando paridade `0-ULP` bit-exata.
__device__ __noinline__ void qsa_radix_top512_sharded_fase1_streaming(
    const float* __restrict__ row_scores,
    uint32_t* __restrict__ out_k,
    uint32_t* __restrict__ out_g,
    uint32_t* __restrict__ out_cnt,
    uint32_t* __restrict__ hist,
    uint32_t (&p1_hist)[4][2056],
    uint32_t (&s_wave_tot)[16],
    uint32_t& s_alvo_bucket,
    uint32_t& s_alvo_antes,
    uint32_t& s_alvo_cnt,
    uint32_t s_id,
    uint32_t g_ini,
    uint32_t n_loc,
    uint32_t k_top
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    uint32_t* const lds_hist = p1_hist[wave_s & 3u];

    auto localizar_bucket_decrescente = [&](uint32_t k_alvo) {
        const uint32_t b0 = (511u - tid) << 2;
        const uint32_t c0 = hist[b0 + 0u];
        const uint32_t c1 = hist[b0 + 1u];
        const uint32_t c2 = hist[b0 + 2u];
        const uint32_t c3 = hist[b0 + 3u];
        const uint32_t soma4 = (c0 + c1) + (c2 + c3);
        const uint32_t scan_w = varredura_inclusiva_wave64_u32(soma4, lane);
        if (lane == 63u) s_wave_tot[wave_s] = scan_w;
        if (tid < 8u) s_wave_tot[8u + tid] = 0u;
        __syncthreads();
        uint32_t off_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_w, dummy_tot);
        const uint32_t inc = scan_w + off_w;
        const uint32_t exc = inc - soma4;
        if (exc < k_alvo && inc >= k_alvo) {
            if (exc + c3 >= k_alvo) {
                s_alvo_bucket = b0 + 3u;
                s_alvo_antes = exc;
                s_alvo_cnt = c3;
            } else if (exc + c3 + c2 >= k_alvo) {
                s_alvo_bucket = b0 + 2u;
                s_alvo_antes = exc + c3;
                s_alvo_cnt = c2;
            } else if (exc + c3 + c2 + c1 >= k_alvo) {
                s_alvo_bucket = b0 + 1u;
                s_alvo_antes = exc + c3 + c2;
                s_alvo_cnt = c1;
            } else {
                s_alvo_bucket = b0;
                s_alvo_antes = exc + c3 + c2 + c1;
                s_alvo_cnt = c0;
            }
        }
        __syncthreads();
    };

    const uint32_t g_vec_lim = n_loc & ~3u;
    auto conv4_chave_s = [](uint4 raw) -> uint4 {
        return make_uint4(
            uint_float_para_chave_radix_ord(raw.x),
            uint_float_para_chave_radix_ord(raw.y),
            uint_float_para_chave_radix_ord(raw.z),
            uint_float_para_chave_radix_ord(raw.w)
        );
    };
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        p1_hist[c][tid] = 0u;
        p1_hist[c][tid + 512u] = 0u;
        p1_hist[c][tid + 1024u] = 0u;
        p1_hist[c][tid + 1536u] = 0u;
    }
    __syncthreads();
    #pragma unroll 1
    for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 2048u) {
        const uint4 kv = conv4_chave_s(*reinterpret_cast<const uint4*>(row_scores + g4));
        acumular_hist4_wave(lds_hist, lane, kv.x >> 21, kv.y >> 21, kv.z >> 21, kv.w >> 21);
    }
    for (uint32_t g = g_vec_lim + tid; g < n_loc; g += 512u) {
        const uint32_t k = uint_float_para_chave_radix_ord(__float_as_uint(row_scores[g]));
        atomicAdd(&lds_hist[k >> 21], 1u);
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t o = 0u; o < 2048u; o += 512u) {
        hist[tid + o] = p1_hist[0][tid + o] + p1_hist[1][tid + o] + p1_hist[2][tid + o] + p1_hist[3][tid + o];
    }
    __syncthreads();

    uint32_t prefixo_s = 0u;
    uint32_t k_rest_s = k_top;
    bool emitir_ge_s = false;
    localizar_bucket_decrescente(k_rest_s);
    const uint32_t b1_s = s_alvo_bucket;
    prefixo_s |= (b1_s << 21);
    k_rest_s -= s_alvo_antes;
    if (s_alvo_cnt == k_rest_s) emitir_ge_s = true;

    if (!emitir_ge_s) {
        hist[tid] = 0u; hist[tid + 512u] = 0u; hist[tid + 1024u] = 0u; hist[tid + 1536u] = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 2048u) {
            const uint4 kv = conv4_chave_s(*reinterpret_cast<const uint4*>(row_scores + g4));
            const bool m0 = ((kv.x >> 21) == b1_s), m1 = ((kv.y >> 21) == b1_s);
            const bool m2 = ((kv.z >> 21) == b1_s), m3 = ((kv.w >> 21) == b1_s);
            if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                acumular_hist1_wave(hist, lane, m0, (kv.x >> 10) & 0x7ffu);
                acumular_hist1_wave(hist, lane, m1, (kv.y >> 10) & 0x7ffu);
                acumular_hist1_wave(hist, lane, m2, (kv.z >> 10) & 0x7ffu);
                acumular_hist1_wave(hist, lane, m3, (kv.w >> 10) & 0x7ffu);
            }
        }
        for (uint32_t g = g_vec_lim + tid; g < n_loc; g += 512u) {
            const uint32_t k = uint_float_para_chave_radix_ord(__float_as_uint(row_scores[g]));
            if ((k >> 21) == b1_s) atomicAdd(&hist[(k >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_rest_s);
        prefixo_s |= (s_alvo_bucket << 10);
        k_rest_s -= s_alvo_antes;
        if (s_alvo_cnt == k_rest_s) emitir_ge_s = true;
    }

    if (!emitir_ge_s) {
        hist[tid] = 0u; hist[tid + 512u] = 0u; hist[tid + 1024u] = 0u; hist[tid + 1536u] = 0u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t g4 = tid * 4u; g4 < g_vec_lim; g4 += 2048u) {
            const uint4 kv = conv4_chave_s(*reinterpret_cast<const uint4*>(row_scores + g4));
            const bool m0 = ((kv.x & 0xfffffc00u) == prefixo_s), m1 = ((kv.y & 0xfffffc00u) == prefixo_s);
            const bool m2 = ((kv.z & 0xfffffc00u) == prefixo_s), m3 = ((kv.w & 0xfffffc00u) == prefixo_s);
            if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                acumular_hist1_wave(hist, lane, m0, kv.x & 0x3ffu);
                acumular_hist1_wave(hist, lane, m1, kv.y & 0x3ffu);
                acumular_hist1_wave(hist, lane, m2, kv.z & 0x3ffu);
                acumular_hist1_wave(hist, lane, m3, kv.w & 0x3ffu);
            }
        }
        for (uint32_t g = g_vec_lim + tid; g < n_loc; g += 512u) {
            const uint32_t k = uint_float_para_chave_radix_ord(__float_as_uint(row_scores[g]));
            if ((k & 0xfffffc00u) == prefixo_s) atomicAdd(&hist[k & 0x3ffu], 1u);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_rest_s);
        prefixo_s |= s_alvo_bucket;
        k_rest_s -= s_alvo_antes;
        if (s_alvo_cnt == k_rest_s) emitir_ge_s = true;
    }

    if (tid < 64u) p1_hist[0][tid] = 0u;
    __syncthreads();
    const uint32_t limiar_s = prefixo_s;
    const uint32_t cota_eq_s = emitir_ge_s ? 0u : k_rest_s;
    const uint64_t mask_lt_s = (lane == 0u) ? 0ull : ((1ull << lane) - 1ull);
    uint32_t out_so_far = 0u;
    uint32_t eq_so_far = 0u;
    uint32_t par_fb = 0u;

    for (uint32_t g_base = 0u; g_base < n_loc && out_so_far < k_top; g_base += 512u) {
        const uint32_t g = g_base + tid;
        uint32_t k = 0u;
        bool is_gt = false, is_eq = false;
        if (g < n_loc) {
            k = uint_float_para_chave_radix_ord(__float_as_uint(row_scores[g]));
            if (emitir_ge_s) {
                is_gt = (k >= limiar_s);
            } else {
                is_gt = (k > limiar_s);
                is_eq = (k == limiar_s);
            }
        }
        uint32_t (&s_w_eq)[16] = *reinterpret_cast<uint32_t (*)[16]>(&p1_hist[0][par_fb * 16u]);
        uint32_t (&s_w_en)[16] = *reinterpret_cast<uint32_t (*)[16]>(&p1_hist[0][32u + par_fb * 16u]);
        uint32_t rank_eq = 0u, blk_eq_tot = 0u;
        if (!emitir_ge_s && eq_so_far < cota_eq_s) {
            const uint64_t b_eq = __ballot(is_eq);
            const uint32_t w_eq_exc = uint32_t(__popcll(b_eq & mask_lt_s));
            const uint32_t w_eq_tot = uint32_t(__popcll(b_eq));
            if (lane == 0u) s_w_eq[wave_s] = w_eq_tot;
            __syncthreads();
            uint32_t off_eq = 0u;
            somar_prefixo_16_dpp(s_w_eq, lane, wave_s, off_eq, blk_eq_tot);
            rank_eq = eq_so_far + off_eq + w_eq_exc;
        }
        const bool entra = is_gt || (is_eq && (eq_so_far < cota_eq_s) && (rank_eq < cota_eq_s));
        const uint64_t b_en = __ballot(entra);
        const uint32_t w_en_exc = uint32_t(__popcll(b_en & mask_lt_s));
        const uint32_t w_en_tot = uint32_t(__popcll(b_en));
        if (lane == 0u) s_w_en[wave_s] = w_en_tot;
        __syncthreads();
        uint32_t off_en = 0u, blk_en_tot = 0u;
        somar_prefixo_16_dpp(s_w_en, lane, wave_s, off_en, blk_en_tot);
        if (entra) {
            const uint32_t pos = out_so_far + off_en + w_en_exc;
            if (pos < k_top) {
                out_k[pos] = k;
                out_g[pos] = g_ini + g;
            }
        }
        out_so_far += blk_en_tot;
        eq_so_far += blk_eq_tot;
        par_fb ^= 1u;
    }
    if (tid == 0u) out_cnt[s_id] = k_top;
}

// @llmdoc Caminho em registradores parametrizado (`K_REG = 2` até `131.072` tokens ativos / `64k–128k`, `K_REG = 8` até `512k`
//         tokens ativos) da Fase 1 do Radix Top-512 Sharded (`8` shards × `512` threads/CTA), `0-ULP` bit-exato.
template <uint32_t K_REG>
__device__ __forceinline__ void qsa_radix_top512_sharded_fase1_reg(
    const float* __restrict__ row_scores,
    uint32_t* __restrict__ out_k,
    uint32_t* __restrict__ out_g,
    uint32_t* __restrict__ out_cnt,
    uint32_t* __restrict__ hist,
    uint32_t (&p1_hist)[4][2056],
    uint32_t (&s_wave_tot)[16],
    uint32_t& s_alvo_bucket,
    uint32_t& s_alvo_antes,
    uint32_t& s_alvo_cnt,
    uint32_t s_id,
    uint32_t g_ini,
    uint32_t n_loc,
    uint32_t n_full,
    uint32_t n_chunks,
    bool tem_tail,
    uint32_t k_top
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    uint32_t* const lds_hist = p1_hist[wave_s & 3u];

    auto localizar_bucket_decrescente = [&](uint32_t k_alvo) {
        const uint32_t b0 = (511u - tid) << 2;
        const uint32_t c0 = hist[b0 + 0u];
        const uint32_t c1 = hist[b0 + 1u];
        const uint32_t c2 = hist[b0 + 2u];
        const uint32_t c3 = hist[b0 + 3u];
        const uint32_t soma4 = (c0 + c1) + (c2 + c3);
        const uint32_t scan_w = varredura_inclusiva_wave64_u32(soma4, lane);
        if (lane == 63u) s_wave_tot[wave_s] = scan_w;
        if (tid < 8u) s_wave_tot[8u + tid] = 0u;
        __syncthreads();
        uint32_t off_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_w, dummy_tot);
        const uint32_t inc = scan_w + off_w;
        const uint32_t exc = inc - soma4;
        if (exc < k_alvo && inc >= k_alvo) {
            if (exc + c3 >= k_alvo) {
                s_alvo_bucket = b0 + 3u;
                s_alvo_antes = exc;
                s_alvo_cnt = c3;
            } else if (exc + c3 + c2 >= k_alvo) {
                s_alvo_bucket = b0 + 2u;
                s_alvo_antes = exc + c3;
                s_alvo_cnt = c2;
            } else if (exc + c3 + c2 + c1 >= k_alvo) {
                s_alvo_bucket = b0 + 1u;
                s_alvo_antes = exc + c3 + c2;
                s_alvo_cnt = c1;
            } else {
                s_alvo_bucket = b0;
                s_alvo_antes = exc + c3 + c2 + c1;
                s_alvo_cnt = c0;
            }
        }
        __syncthreads();
    };

    uint4 rk[K_REG];
    #pragma unroll
    for (uint32_t c = 0u; c < K_REG; ++c) rk[c] = make_uint4(0u, 0u, 0u, 0u);

    const float* base_t = row_scores + tid * 4u;
    #pragma unroll
    for (uint32_t c = 0u; c < K_REG; ++c) {
        if (c < n_full) {
            rk[c] = *reinterpret_cast<const uint4*>(base_t + c * 2048u);
        }
    }
    uint4 rk_tail = make_uint4(0u, 0u, 0u, 0u);
    if (tem_tail) {
        const uint32_t g0 = (n_full << 11) + tid * 4u;
        if (g0 + 3u < n_loc) {
            rk_tail = *reinterpret_cast<const uint4*>(row_scores + g0);
        } else {
            const uint32_t t0 = (g0 + 0u < n_loc) ? __float_as_uint(row_scores[g0 + 0u]) : 0u;
            const uint32_t t1 = (g0 + 1u < n_loc) ? __float_as_uint(row_scores[g0 + 1u]) : 0u;
            const uint32_t t2 = (g0 + 2u < n_loc) ? __float_as_uint(row_scores[g0 + 2u]) : 0u;
            rk_tail = make_uint4(t0, t1, t2, 0u);
        }
    }

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        p1_hist[c][tid] = 0u;
        p1_hist[c][tid + 512u] = 0u;
        p1_hist[c][tid + 1024u] = 0u;
        p1_hist[c][tid + 1536u] = 0u;
    }
    __syncthreads();

    auto conv4_chave = [](uint4 raw) -> uint4 {
        return make_uint4(
            uint_float_para_chave_radix_ord(raw.x),
            uint_float_para_chave_radix_ord(raw.y),
            uint_float_para_chave_radix_ord(raw.z),
            uint_float_para_chave_radix_ord(raw.w)
        );
    };

    #pragma unroll
    for (uint32_t c = 0u; c < K_REG; ++c) {
        if (c < n_full) {
            rk[c] = conv4_chave(rk[c]);
            acumular_hist4_wave(lds_hist, lane, rk[c].x >> 21, rk[c].y >> 21, rk[c].z >> 21, rk[c].w >> 21);
        }
    }
    if (tem_tail) {
        const uint32_t g0 = (n_full << 11) + tid * 4u;
        const uint32_t k0 = (g0 + 0u < n_loc) ? uint_float_para_chave_radix_ord(rk_tail.x) : 0u;
        const uint32_t k1 = (g0 + 1u < n_loc) ? uint_float_para_chave_radix_ord(rk_tail.y) : 0u;
        const uint32_t k2 = (g0 + 2u < n_loc) ? uint_float_para_chave_radix_ord(rk_tail.z) : 0u;
        const uint32_t k3 = (g0 + 3u < n_loc) ? uint_float_para_chave_radix_ord(rk_tail.w) : 0u;
        rk_tail = make_uint4(k0, k1, k2, k3);
        acumular_hist1_wave(lds_hist, lane, k0 != 0u, k0 >> 21);
        acumular_hist1_wave(lds_hist, lane, k1 != 0u, k1 >> 21);
        acumular_hist1_wave(lds_hist, lane, k2 != 0u, k2 >> 21);
        acumular_hist1_wave(lds_hist, lane, k3 != 0u, k3 >> 21);
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t o = 0u; o < 2048u; o += 512u) {
        hist[tid + o] = p1_hist[0][tid + o] + p1_hist[1][tid + o] + p1_hist[2][tid + o] + p1_hist[3][tid + o];
    }
    __syncthreads();

    uint32_t prefixo = 0u;
    uint32_t k_restante = k_top;
    bool emitir_todos_ge = false;

    localizar_bucket_decrescente(k_restante);
    const uint32_t b1 = s_alvo_bucket;
    prefixo |= (b1 << 21);
    k_restante -= s_alvo_antes;
    if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

    if (!emitir_todos_ge) {
        const bool p2_1copia = (s_alvo_cnt <= 2048u);
        if (p2_1copia) {
            hist[tid] = 0u; hist[tid + 512u] = 0u; hist[tid + 1024u] = 0u; hist[tid + 1536u] = 0u;
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                p1_hist[c][tid] = 0u; p1_hist[c][tid + 512u] = 0u;
                p1_hist[c][tid + 1024u] = 0u; p1_hist[c][tid + 1536u] = 0u;
            }
        }
        uint32_t* const p2_dst = p2_1copia ? hist : lds_hist;
        __syncthreads();
        auto p2_chunk = [&](const uint4& kv) {
            const bool m0 = ((kv.x >> 21) == b1);
            const bool m1 = ((kv.y >> 21) == b1);
            const bool m2 = ((kv.z >> 21) == b1);
            const bool m3 = ((kv.w >> 21) == b1);
            if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                acumular_hist1_wave(p2_dst, lane, m0, (kv.x >> 10) & 0x7ffu);
                acumular_hist1_wave(p2_dst, lane, m1, (kv.y >> 10) & 0x7ffu);
                acumular_hist1_wave(p2_dst, lane, m2, (kv.z >> 10) & 0x7ffu);
                acumular_hist1_wave(p2_dst, lane, m3, (kv.w >> 10) & 0x7ffu);
            }
        };
        #pragma unroll
        for (uint32_t c = 0u; c < K_REG; ++c) {
            if (c < n_full) p2_chunk(rk[c]);
        }
        if (tem_tail) p2_chunk(rk_tail);
        __syncthreads();
        if (!p2_1copia) {
            #pragma unroll
            for (uint32_t o = 0u; o < 2048u; o += 512u) {
                hist[tid + o] = p1_hist[0][tid + o] + p1_hist[1][tid + o] + p1_hist[2][tid + o] + p1_hist[3][tid + o];
            }
            __syncthreads();
        }
        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    if (!emitir_todos_ge) {
        const bool p3_1copia = (s_alvo_cnt <= 2048u);
        if (p3_1copia) {
            hist[tid] = 0u; hist[tid + 512u] = 0u; hist[tid + 1024u] = 0u; hist[tid + 1536u] = 0u;
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                p1_hist[c][tid] = 0u; p1_hist[c][tid + 512u] = 0u;
            }
            hist[tid + 1024u] = 0u; hist[tid + 1536u] = 0u;
        }
        uint32_t* const p3_dst = p3_1copia ? hist : lds_hist;
        __syncthreads();
        auto p3_chunk = [&](const uint4& kv) {
            const bool m0 = ((kv.x & 0xfffffc00u) == prefixo);
            const bool m1 = ((kv.y & 0xfffffc00u) == prefixo);
            const bool m2 = ((kv.z & 0xfffffc00u) == prefixo);
            const bool m3 = ((kv.w & 0xfffffc00u) == prefixo);
            if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
                acumular_hist1_wave(p3_dst, lane, m0, kv.x & 0x3ffu);
                acumular_hist1_wave(p3_dst, lane, m1, kv.y & 0x3ffu);
                acumular_hist1_wave(p3_dst, lane, m2, kv.z & 0x3ffu);
                acumular_hist1_wave(p3_dst, lane, m3, kv.w & 0x3ffu);
            }
        };
        #pragma unroll
        for (uint32_t c = 0u; c < K_REG; ++c) {
            if (c < n_full) p3_chunk(rk[c]);
        }
        if (tem_tail) p3_chunk(rk_tail);
        __syncthreads();
        if (!p3_1copia) {
            hist[tid] = p1_hist[0][tid] + p1_hist[1][tid] + p1_hist[2][tid] + p1_hist[3][tid];
            hist[tid + 512u] = p1_hist[0][tid + 512u] + p1_hist[1][tid + 512u] +
                               p1_hist[2][tid + 512u] + p1_hist[3][tid + 512u];
            __syncthreads();
        }
        localizar_bucket_decrescente(k_restante);
        prefixo |= s_alvo_bucket;
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    const uint32_t limiar = prefixo;
    const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
    uint32_t* const s_blk_cnt_en = &p1_hist[0][0];
    uint32_t* const s_blk_cnt_eq = &p1_hist[0][64];

    auto escanear_64_exc = [&](uint32_t* arr) {
        __syncthreads();
        const uint32_t n_slots = n_chunks << 3;
        if (tid < 64u) {
            const uint32_t v = (tid < n_slots) ? arr[tid] : 0u;
            const uint32_t sc = varredura_inclusiva_wave64_u32(v, lane);
            arr[tid] = sc - v;
        }
        __syncthreads();
    };

    uint32_t gt_bits = 0u;
    uint32_t eq_bits = 0u;
    auto marcar_chunk_s = [&](uint32_t c_idx, const uint4& kv) {
        uint32_t m_gt = 0u;
        uint32_t m_eq = 0u;
        if (emitir_todos_ge) {
            if (kv.x >= limiar) m_gt |= 1u;
            if (kv.y >= limiar) m_gt |= 2u;
            if (kv.z >= limiar) m_gt |= 4u;
            if (kv.w >= limiar) m_gt |= 8u;
            gt_bits |= (m_gt << (c_idx << 2));
            const uint32_t c_en = uint32_t(__popc(m_gt));
            const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
            if (lane == 63u) s_blk_cnt_en[(c_idx << 3) + wave_s] = w_en;
        } else {
            if (kv.x > limiar) m_gt |= 1u; else if (kv.x == limiar) m_eq |= 1u;
            if (kv.y > limiar) m_gt |= 2u; else if (kv.y == limiar) m_eq |= 2u;
            if (kv.z > limiar) m_gt |= 4u; else if (kv.z == limiar) m_eq |= 4u;
            if (kv.w > limiar) m_gt |= 8u; else if (kv.w == limiar) m_eq |= 8u;
            gt_bits |= (m_gt << (c_idx << 2));
            eq_bits |= (m_eq << (c_idx << 2));
            const uint32_t c_eq = uint32_t(__popc(m_eq));
            const uint32_t w_eq = (__ballot(c_eq > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_eq, lane) : 0u;
            if (lane == 63u) s_blk_cnt_eq[(c_idx << 3) + wave_s] = w_eq;
        }
    };
    #pragma unroll
    for (uint32_t c = 0u; c < K_REG; ++c) {
        if (c < n_full) marcar_chunk_s(c, rk[c]);
    }
    if (tem_tail) marcar_chunk_s(n_full, rk_tail);

    if (!emitir_todos_ge) {
        escanear_64_exc(s_blk_cnt_eq);
        #pragma unroll 1
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t m_en = (gt_bits >> (c << 2)) & 0xfu;
            const uint32_t m_eq = (eq_bits >> (c << 2)) & 0xfu;
            const uint32_t idx = (c << 3) + wave_s;
            const uint32_t off_eq_w = s_blk_cnt_eq[idx];
            if (off_eq_w < cota_empate && __ballot(m_eq != 0u) != 0ull) {
                const uint32_t c_eq = uint32_t(__popc(m_eq));
                const uint32_t scan_eq = varredura_inclusiva_wave64_u32(c_eq, lane);
                uint32_t r_eq = off_eq_w + (scan_eq - c_eq);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if ((m_eq >> e) & 1u) {
                        if (r_eq < cota_empate) m_en |= (1u << e);
                        ++r_eq;
                    }
                }
                gt_bits |= (m_en << (c << 2));
            }
            const uint32_t c_en = uint32_t(__popc(m_en));
            const uint32_t w_en = (__ballot(c_en > 0u) != 0ull) ? varredura_inclusiva_wave64_u32(c_en, lane) : 0u;
            if (lane == 63u) s_blk_cnt_en[idx] = w_en;
        }
    }

    escanear_64_exc(s_blk_cnt_en);
    if (__ballot(gt_bits != 0u) != 0ull) {
        auto emitir_c = [&](uint32_t c, const uint4& kv) {
            const uint32_t m_en = (gt_bits >> (c << 2)) & 0xfu;
            if (__ballot(m_en != 0u) == 0ull) return;
            const uint32_t c_en = uint32_t(__popc(m_en));
            const uint32_t scan_en = varredura_inclusiva_wave64_u32(c_en, lane);
            const uint32_t idx = (c << 3) + wave_s;
            const uint32_t off_en = s_blk_cnt_en[idx];
            if (m_en != 0u) {
                const uint32_t g0 = g_ini + (c << 11) + tid * 4u;
                const uint32_t karr[4] = {kv.x, kv.y, kv.z, kv.w};
                uint32_t pos = off_en + (scan_en - c_en);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if (((m_en >> e) & 1u) && pos < k_top) {
                        out_k[pos] = karr[e];
                        out_g[pos] = g0 + e;
                        ++pos;
                    }
                }
            }
        };
        #pragma unroll
        for (uint32_t c = 0u; c < K_REG; ++c) {
            if (c < n_full) emitir_c(c, rk[c]);
        }
        if (tem_tail) emitir_c(n_full, rk_tail);
    }
    if (tid == 0u) out_cnt[s_id] = k_top;
}

// @llmdoc Núcleo compartilhado da Fase 1 do Radix Top-512 Sharded (`8` shards × `512` threads/CTA) para `B >= 2` e `B == 1` (`pos_ptr`),
//         com fast-path `K_REG=2` até `131.072` tokens ativos (`64k/128k`), `K_REG=8` até `512k` tokens ativos (`G_efetivo <= 131.072`,
//         inclusive `g_stride = 262.144` nos perfis `1M`) e despacho `__noinline__` para `qsa_radix_top512_sharded_fase1_streaming`
//         acima de `512k` tokens (`G_efetivo > 131.072`), mantendo `<= 80` VGPRs e paridade `0-ULP` bit-exata.
__device__ __forceinline__ void qsa_radix_top512_sharded_fase1_comum(
    const float* __restrict__ scores_in,
    uint32_t* __restrict__ scratch_u32,
    int64_t* __restrict__ top_g_out,
    uint32_t s_id,
    uint32_t q,
    uint32_t G_efetivo,
    uint32_t g_stride,
    uint32_t k_top
) {
    const uint32_t tid = threadIdx.x;
    uint32_t* const q_buf = scratch_u32 + uint64_t(q) * kQsaRadixScratchStrideU32;
    uint32_t* const out_k = q_buf + uint64_t(s_id) * 512u;
    uint32_t* const out_g = q_buf + 4096u + uint64_t(s_id) * 512u;
    uint32_t* const out_cnt = q_buf + 8192u;

    if (G_efetivo <= k_top) {
        if (s_id == 0u) {
            int64_t* row_top = top_g_out + uint64_t(q) * k_top;
            if (tid < k_top) {
                row_top[tid] = (tid < G_efetivo) ? int64_t(tid) : int64_t(-1);
            }
            if (tid == 0u) out_cnt[0] = 0xffffffffu;
        } else if (tid == 0u) {
            out_cnt[s_id] = 0u;
        }
        return;
    }

    const uint32_t shard_len = ((G_efetivo + 31u) >> 5) << 2;
    const uint32_t g_ini = s_id * shard_len;
    const uint32_t g_fim = (g_ini < G_efetivo) ? ((g_ini + shard_len < G_efetivo) ? (g_ini + shard_len) : G_efetivo) : g_ini;
    const uint32_t n_loc = g_fim - g_ini;
    if (n_loc == 0u) {
        if (tid == 0u) out_cnt[s_id] = 0u;
        return;
    }

    const float* const row_scores = scores_in + uint64_t(q) * g_stride + g_ini;
    if (n_loc <= k_top) {
        if (tid < n_loc) {
            out_k[tid] = uint_float_para_chave_radix_ord(__float_as_uint(row_scores[tid]));
            out_g[tid] = g_ini + tid;
        }
        if (tid == 0u) out_cnt[s_id] = n_loc;
        return;
    }

    constexpr uint32_t kRegChunksS = 8u;
    constexpr uint32_t kHistP1Stride = 2056u;
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t p1_hist[4][kHistP1Stride];
    __shared__ uint32_t s_wave_tot[16];
    __shared__ uint32_t s_alvo_bucket;
    __shared__ uint32_t s_alvo_antes;
    __shared__ uint32_t s_alvo_cnt;

    const uint32_t n_full = n_loc >> 11;
    const uint32_t n_chunks = (n_loc + 2047u) >> 11;
    const bool tem_tail = (n_chunks > n_full);
    if (n_chunks <= 2u) {
        qsa_radix_top512_sharded_fase1_reg<2u>(
            row_scores, out_k, out_g, out_cnt, hist, p1_hist, s_wave_tot,
            s_alvo_bucket, s_alvo_antes, s_alvo_cnt,
            s_id, g_ini, n_loc, n_full, n_chunks, tem_tail, k_top
        );
        return;
    }
    if (n_chunks <= kRegChunksS) {
        qsa_radix_top512_sharded_fase1_reg<kRegChunksS>(
            row_scores, out_k, out_g, out_cnt, hist, p1_hist, s_wave_tot,
            s_alvo_bucket, s_alvo_antes, s_alvo_cnt,
            s_id, g_ini, n_loc, n_full, n_chunks, tem_tail, k_top
        );
        return;
    }
    qsa_radix_top512_sharded_fase1_streaming(
        row_scores, out_k, out_g, out_cnt, hist, p1_hist, s_wave_tot,
        s_alvo_bucket, s_alvo_antes, s_alvo_cnt,
        s_id, g_ini, n_loc, k_top
    );
}

__global__ __launch_bounds__(512, 1) void kernel_q4_qsa_radix_top512_sharded_fase1(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ pos_por_req,
    uint32_t* __restrict__ scratch_u32,
    int64_t* __restrict__ top_g_out,
    uint32_t B,
    uint32_t T,
    uint32_t g_stride,
    uint32_t k_top
) {
    const uint32_t s_id = blockIdx.x;
    const uint32_t q = blockIdx.y;
    const uint32_t L = B * T;
    if (s_id >= kQsaRadixShards || q >= L || k_top == 0u || k_top > 512u) return;

    const uint32_t req = q / T;
    const uint32_t j_tok = q - req * T;
    const int32_t pos_ini_s = pos_por_req[req];
    const uint32_t pos_ini = (pos_ini_s > 0) ? uint32_t(pos_ini_s) : 0u;
    const uint32_t G_bruto = (pos_ini_s < 0) ? 0u : ((pos_ini + T) >> 2);
    const uint32_t G = (G_bruto < g_stride) ? G_bruto : g_stride;
    const uint32_t max_g_valido = (pos_ini_s < 0) ? 0u : ((pos_ini + j_tok + 1u) >> 2);
    const uint32_t G_efetivo = (max_g_valido < G) ? max_g_valido : G;

    qsa_radix_top512_sharded_fase1_comum(scores_in, scratch_u32, top_g_out, s_id, q, G_efetivo, g_stride, k_top);
}

// @llmdoc Fase 1 Sharded `B=1` (`Grid = (8, L)`, `Block = 512`): lê `*pos_ptr` escalar com a mesma fórmula de
//         `G_efetivo` de `kernel_q4_qsa_radix_top512_ptr`, garantindo paridade `0-ULP` bit-a-bit com `8×` mais CTAs.
__global__ __launch_bounds__(512, 1) void kernel_q4_qsa_radix_top512_sharded_ptr_fase1(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ pos_ptr,
    uint32_t* __restrict__ scratch_u32,
    int64_t* __restrict__ top_g_out,
    uint32_t L,
    uint32_t g_stride,
    uint32_t k_top
) {
    const uint32_t s_id = blockIdx.x;
    const uint32_t q = blockIdx.y;
    if (s_id >= kQsaRadixShards || q >= L || k_top == 0u || k_top > 512u) return;

    const uint32_t pos_ini = uint32_t(*pos_ptr);
    const uint32_t G_bruto = (pos_ini + L) >> 2;
    const uint32_t G = (G_bruto < g_stride) ? G_bruto : g_stride;
    const uint32_t max_g_valido = (pos_ini + q + 1u) >> 2;
    const uint32_t G_efetivo = (max_g_valido < G) ? max_g_valido : G;

    qsa_radix_top512_sharded_fase1_comum(scores_in, scratch_u32, top_g_out, s_id, q, G_efetivo, g_stride, k_top);
}

__global__ __launch_bounds__(1024, 1) void kernel_q4_qsa_radix_top512_sharded_fase2(
    const uint32_t* __restrict__ scratch_u32,
    int64_t* __restrict__ top_g_out,
    uint32_t L,
    uint32_t k_top
) {
    const uint32_t q = blockIdx.x;
    if (q >= L || k_top == 0u || k_top > 512u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;

    const uint32_t* const q_buf = scratch_u32 + uint64_t(q) * kQsaRadixScratchStrideU32;
    const uint32_t* const in_k_base = q_buf;
    const uint32_t* const in_g_base = q_buf + 4096u;
    const uint32_t* const in_cnt = q_buf + 8192u;

    __shared__ uint32_t s_cnt[8];
    __shared__ uint32_t s_off[8];
    if (tid < 8u) {
        s_cnt[tid] = in_cnt[tid];
    }
    __syncthreads();
    if (s_cnt[0] == 0xffffffffu) return;  // Já emitido diretamente na Fase 1 (`G_efetivo <= k_top`).

    int64_t* const row_top = top_g_out + uint64_t(q) * k_top;
    bool erro_shard = false;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s_cnt[s] > 512u) erro_shard = true;  // Sentinela `0xfffffffe` de capacidade/alinhamento ou contagem > 512.
    }
    if (erro_shard) {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t idx_c = tid * 4u + e;
            if (idx_c < k_top) row_top[idx_c] = (idx_c == 0u) ? int64_t(-2) : int64_t(-1);
        }
        return;
    }

    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < 8u; ++s) {
            s_off[s] = acc;
            acc += s_cnt[s];
        }
    }
    __syncthreads();
    const uint32_t total = s_off[7] + s_cnt[7];

    // Compacta em registros os 4 elementos por thread (`<= 4096` total, mantendo ordem crescente de `g`!).
    // Quando `total == 4096` (8 shards × 512 cheios), carrega 2× `uint4` de 128 bits sem branches nem loop!
    uint32_t kv[4] = {0u, 0u, 0u, 0u};
    uint32_t gv[4] = {0u, 0u, 0u, 0u};
    if (total == 4096u && (reinterpret_cast<uintptr_t>(in_k_base) & 15u) == 0u) {
        const uint4 ku4 = reinterpret_cast<const uint4*>(in_k_base)[tid];
        const uint4 gu4 = reinterpret_cast<const uint4*>(in_g_base)[tid];
        kv[0] = ku4.x; kv[1] = ku4.y; kv[2] = ku4.z; kv[3] = ku4.w;
        gv[0] = gu4.x; gv[1] = gu4.y; gv[2] = gu4.z; gv[3] = gu4.w;
    } else {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t idx_c = tid * 4u + e;
            if (idx_c < total) {
                uint32_t s_hit = 0u;
                #pragma unroll
                for (uint32_t s = 1u; s < 8u; ++s) {
                    if (idx_c >= s_off[s]) s_hit = s;
                }
                const uint32_t loc = idx_c - s_off[s_hit];
                kv[e] = in_k_base[s_hit * 512u + loc];
                gv[e] = in_g_base[s_hit * 512u + loc];
            }
        }
    }

    if (total <= k_top) {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t idx_c = tid * 4u + e;
            if (idx_c < k_top) {
                row_top[idx_c] = (idx_c < total) ? int64_t(gv[e]) : int64_t(-1);
            }
        }
        return;
    }

    constexpr uint32_t kHistP1Stride = 2056u;
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t p1_hist[4][kHistP1Stride];
    uint32_t* const lds_hist = p1_hist[wave_s & 3u];
    __shared__ uint32_t s_wave_tot[16];
    __shared__ uint32_t s_alvo_bucket;
    __shared__ uint32_t s_alvo_antes;
    __shared__ uint32_t s_alvo_cnt;

    auto localizar_bucket_decrescente = [&](uint32_t k_alvo) {
        const uint32_t b_lo = (1023u - tid) << 1;
        const uint32_t c0 = hist[b_lo + 0u];
        const uint32_t c1 = hist[b_lo + 1u];
        const uint32_t soma2 = c0 + c1;
        const uint32_t scan_w = varredura_inclusiva_wave64_u32(soma2, lane);
        if (lane == 63u) s_wave_tot[wave_s] = scan_w;
        __syncthreads();
        uint32_t off_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_w, dummy_tot);
        const uint32_t inc = scan_w + off_w;
        const uint32_t exc = inc - soma2;
        if (exc < k_alvo && inc >= k_alvo) {
            if (exc + c1 >= k_alvo) {
                s_alvo_bucket = b_lo + 1u;
                s_alvo_antes = exc;
                s_alvo_cnt = c1;
            } else {
                s_alvo_bucket = b_lo;
                s_alvo_antes = exc + c1;
                s_alvo_cnt = c0;
            }
        }
        __syncthreads();
    };

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        p1_hist[c][tid] = 0u;
        p1_hist[c][tid + 1024u] = 0u;
    }
    __syncthreads();

    if (tid * 4u + 3u < total) {
        acumular_hist4_wave(lds_hist, lane, kv[0] >> 21, kv[1] >> 21, kv[2] >> 21, kv[3] >> 21);
    } else {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            acumular_hist1_wave(lds_hist, lane, (tid * 4u + e) < total, kv[e] >> 21);
        }
    }
    __syncthreads();
    hist[tid] = p1_hist[0][tid] + p1_hist[1][tid] + p1_hist[2][tid] + p1_hist[3][tid];
    hist[tid + 1024u] = p1_hist[0][tid + 1024u] + p1_hist[1][tid + 1024u] +
                        p1_hist[2][tid + 1024u] + p1_hist[3][tid + 1024u];
    __syncthreads();

    uint32_t prefixo = 0u;
    uint32_t k_restante = k_top;
    bool emitir_todos_ge = false;

    localizar_bucket_decrescente(k_restante);
    const uint32_t b1 = s_alvo_bucket;
    prefixo |= (b1 << 21);
    k_restante -= s_alvo_antes;
    if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        const bool m0 = (tid * 4u + 0u < total) && ((kv[0] >> 21) == b1);
        const bool m1 = (tid * 4u + 1u < total) && ((kv[1] >> 21) == b1);
        const bool m2 = (tid * 4u + 2u < total) && ((kv[2] >> 21) == b1);
        const bool m3 = (tid * 4u + 3u < total) && ((kv[3] >> 21) == b1);
        if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
            acumular_hist1_wave(hist, lane, m0, (kv[0] >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, m1, (kv[1] >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, m2, (kv[2] >> 10) & 0x7ffu);
            acumular_hist1_wave(hist, lane, m3, (kv[3] >> 10) & 0x7ffu);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    if (!emitir_todos_ge) {
        hist[tid] = 0u;
        hist[tid + 1024u] = 0u;
        __syncthreads();
        const bool m0 = (tid * 4u + 0u < total) && ((kv[0] & 0xfffffc00u) == prefixo);
        const bool m1 = (tid * 4u + 1u < total) && ((kv[1] & 0xfffffc00u) == prefixo);
        const bool m2 = (tid * 4u + 2u < total) && ((kv[2] & 0xfffffc00u) == prefixo);
        const bool m3 = (tid * 4u + 3u < total) && ((kv[3] & 0xfffffc00u) == prefixo);
        if (__ballot(m0 || m1 || m2 || m3) != 0ull) {
            acumular_hist1_wave(hist, lane, m0, kv[0] & 0x3ffu);
            acumular_hist1_wave(hist, lane, m1, kv[1] & 0x3ffu);
            acumular_hist1_wave(hist, lane, m2, kv[2] & 0x3ffu);
            acumular_hist1_wave(hist, lane, m3, kv[3] & 0x3ffu);
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= s_alvo_bucket;
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
    }

    const uint32_t limiar = prefixo;
    const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
    uint32_t m_en = 0u;
    uint32_t m_eq = 0u;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        if (tid * 4u + e < total) {
            if (emitir_todos_ge) {
                if (kv[e] >= limiar) m_en |= (1u << e);
            } else {
                if (kv[e] > limiar) m_en |= (1u << e);
                else if (kv[e] == limiar) m_eq |= (1u << e);
            }
        }
    }

    if (!emitir_todos_ge) {
        const uint32_t c_eq = uint32_t(__popc(m_eq));
        const uint32_t scan_eq = varredura_inclusiva_wave64_u32(c_eq, lane);
        if (lane == 63u) s_wave_tot[wave_s] = scan_eq;
        __syncthreads();
        uint32_t off_eq_w = 0u, dummy_tot = 0u;
        somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_eq_w, dummy_tot);
        __syncthreads();  // Evita corrida WAR em `s_wave_tot` antes da escrita `s_wave_tot[wave_s] = scan_en`.
        uint32_t r_eq = off_eq_w + (scan_eq - c_eq);
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            if ((m_eq >> e) & 1u) {
                if (r_eq < cota_empate) m_en |= (1u << e);
                ++r_eq;
            }
        }
    }

    const uint32_t c_en = uint32_t(__popc(m_en));
    const uint32_t scan_en = varredura_inclusiva_wave64_u32(c_en, lane);
    if (lane == 63u) s_wave_tot[wave_s] = scan_en;
    __syncthreads();
    uint32_t off_en_w = 0u, dummy_tot2 = 0u;
    somar_prefixo_16_dpp(s_wave_tot, lane, wave_s, off_en_w, dummy_tot2);
    if (m_en != 0u) {
        uint32_t pos = off_en_w + (scan_en - c_en);
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            if (((m_en >> e) & 1u) && pos < k_top) {
                row_top[pos] = int64_t(gv[e]);
                ++pos;
            }
        }
    }
}

// @llmdoc Bijeção XCD-8 parametrizada para QSA Split-KV Qwen4 (`NSPLIT in {16, 32, 64}, HKV=2`): agrupa
//         `(hkv, split)` na dimensão externa e `(req, j_tok)` na interna no mesmo XCD (8 XCDs, 4 MiB de L2 cada),
//         compartilhando páginas KV CoW entre requisições do lote sem perder localidade intra-`T`.
template <uint32_t NSPLIT>
__device__ __forceinline__ void decodificar_swizzle_xcd8_qsa_q4_nsplit(
    uint32_t bx,
    uint32_t by,
    uint32_t bz,
    uint32_t B,
    uint32_t T,
    uint32_t& req_out,
    uint32_t& j_tok_out,
    uint32_t& q_out,
    uint32_t& hkv_out,
    uint32_t& split_out
) {
    static_assert(NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u, "NSPLIT must be 16, 32 or 64");
    constexpr uint32_t kShiftSplit = (NSPLIT == 64u) ? 6u : ((NSPLIT == 32u) ? 5u : 4u);
    const uint32_t L = B * T;
    const uint32_t total_wg = L * (2u * NSPLIT);
    const uint32_t wg_id = ((bz << 1) + by) * NSPLIT + bx;
    const uint32_t lin = swizzle_xcd8_linear(wg_id, total_wg);
    const uint32_t hs = lin / L;
    const uint32_t q = lin - hs * L;
    const uint32_t req = q / T;
    const uint32_t j_tok = q - req * T;
    const uint32_t split = hs & (NSPLIT - 1u);
    const uint32_t hkv = hs >> kShiftSplit;
    req_out = req;
    j_tok_out = j_tok;
    q_out = q;
    hkv_out = hkv;
    split_out = split;
}

// 8j-b. Núcleo compartilhado FlashDecoding-MFMA `16×16×16` BF16 para QSA Split-KV Fase 1 (Esparsa e Densa Curta)
//       (`HQ=16, HKV=2, GQA=8:1, D=256`): usado por `kernel_q4_qsa_splitkv_fase1_{esparso,denso}_mfma_{batched,b1}<NSPLIT>`.
//       Grid = (NSPLIT, 2, B * T) adaptativo zero-VRAM (`NSPLIT=64` p/ `L<=8`, `32` p/ `9<=L<=16`, `16` p/ `L>16`,
//       sempre `L * NSPLIT <= 512 = MAX_L * 16`) + saída antecipada para splits vazios + software pipelining K/V 2-estágios.
// @llmdoc Frente P2 QSA longo + Campanha K1 (QSA curto denso MFMA Qwen4): compatibilidade 100% C ABI v17, preservação
//         estrita do contrato D-R32-1, `~2,8 KiB` LDS (`0` conflito), `0 ds_bpermute`, `<= 128` VGPRs, `0` spill e `Occ >= 4`.
template <bool kUsarPagStride, uint32_t NSPLIT = kQsaNSplit, bool kDenso = false>
__device__ __forceinline__ void q4_qsa_splitkv_fase1_esparso_mfma_impl(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int64_t* __restrict__ top_g,
    const int32_t* __restrict__ pos_por_req,
    float* __restrict__ tmp_o,   // [L, 16, NSPLIT, 256] FP32 (sempre L * NSPLIT <= 512)
    float* __restrict__ tmp_ml,  // [L, 16, NSPLIT, 2] FP32 (m em base 2)
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t k_top
) {
    static_assert(NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u, "NSPLIT must be 16, 32 or 64");
    constexpr uint32_t kGqa = 8u;
    constexpr uint32_t kHq = 16u;
    const uint32_t L = B * T;
    if (blockIdx.x >= NSPLIT || blockIdx.y >= 2u || blockIdx.z >= L) return;

    uint32_t req = 0u, j_tok = 0u, q = 0u, hkv = 0u, split = 0u;
    decodificar_swizzle_xcd8_qsa_q4_nsplit<NSPLIT>(blockIdx.x, blockIdx.y, blockIdx.z, B, T, req, j_tok, q, hkv, split);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3 (SGPR!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15
    const uint32_t d_wave = wave << 6;  // 0, 64, 128, 192

    auto gravar_split_vazio = [&]() {
        if (wave == 0u && off16 == 0u && grupo < 2u) {
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t g_head = 4u * grupo + r;
                const uint32_t head = hkv * kGqa + g_head;
                const uint64_t idx_hs = (uint64_t(q) * kHq + head) * NSPLIT + split;
                tmp_ml[idx_hs * 2u + 0u] = -INFINITY;
                tmp_ml[idx_hs * 2u + 1u] = 0.0f;
            }
        }
    };

    const int32_t pos_ini_s = kUsarPagStride ? pos_por_req[req] : pos_por_req[0];
    if (pos_ini_s < 0) {
        gravar_split_vazio();
        return;
    }

    if constexpr (kDenso) {
        const uint32_t pos_q_chk = uint32_t(pos_ini_s) + j_tok;
        const uint32_t g_pos_chk = (pos_q_chk + 1u) >> 2;
        uint32_t max_g_chk = g_pos_chk;
        uint32_t pos_lim_chk = pos_q_chk + 1u;
        if constexpr (kUsarPagStride) {
            const uint32_t g_lim_chk = pag_stride << 2;
            max_g_chk = (g_pos_chk < g_lim_chk) ? g_pos_chk : g_lim_chk;
            const uint32_t tok_lim_chk = pag_stride << 4;
            pos_lim_chk = ((pos_q_chk + 1u) < tok_lim_chk) ? (pos_q_chk + 1u) : tok_lim_chk;
        }
        const uint32_t it_ini_chk = (max_g_chk * split) / NSPLIT;
        const uint32_t it_fim_chk = (max_g_chk * (split + 1u)) / NSPLIT;
        const bool tem_cauda_chk =
            (split == NSPLIT - 1u) && (pos_lim_chk > (max_g_chk << 2)) &&
            (!kUsarPagStride || ((max_g_chk >> 2) < pag_stride));
        if (it_fim_chk <= it_ini_chk && !tem_cauda_chk) {
            gravar_split_vazio();
            return;
        }
    }

    auto u32x2_para_bf16x4 = [](uint32_t lo, uint32_t hi) -> BF16x4 {
        return __builtin_bit_cast(BF16x4, uint64_t(lo) | (uint64_t(hi) << 32));
    };

    // 1. Carrega Q[q, hkv*8 + off16, d_wave : d_wave + 64] 100% em VGPRs (8 VGPRs/lane, 0 LDS).
    BF16x4 q_frag[4];
    if (off16 < kGqa) {
        const uint16_t* q_row =
            q_rope + (uint64_t(q) * kHq + uint64_t(hkv) * kGqa + off16) * 256u + d_wave + uint64_t(grupo) * 8u;
        const uint4 rq0 = *reinterpret_cast<const uint4*>(q_row + 0u);
        const uint4 rq1 = *reinterpret_cast<const uint4*>(q_row + 32u);
        q_frag[0] = u32x2_para_bf16x4(rq0.x, rq0.y);
        q_frag[1] = u32x2_para_bf16x4(rq0.z, rq0.w);
        q_frag[2] = u32x2_para_bf16x4(rq1.x, rq1.y);
        q_frag[3] = u32x2_para_bf16x4(rq1.z, rq1.w);
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) q_frag[i] = BF16x4{0, 0, 0, 0};
    }

    F32x4 o_acc[4];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 4u; ++dt) o_acc[dt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    // LDS cooperativa total: 2.048 + 576 + 64 + 32 + 32 = 2.752 B (< 3 KiB, 0 conflito de banco!).
    __shared__ float lds_s[4][8][16];
    __shared__ uint64_t lds_p64[4][18];
    alignas(16) __shared__ float lds_rs[16];
    __shared__ float lds_m_fin[8];
    __shared__ float lds_l_fin[8];

    const uint32_t h_soft = wave * 4u + grupo;  // 0..15 -> waves 0..1 cuidam das 8 cabeças GQA!
    float m_head = -INFINITY;
    float l_head = 0.0f;

    const uint32_t pos_q = uint32_t(pos_ini_s) + j_tok;
    const uint32_t g_pos = (pos_q + 1u) >> 2;
    uint32_t max_g_valido = g_pos;
    uint32_t pos_lim = pos_q + 1u;
    if constexpr (kUsarPagStride) {
        const uint32_t g_lim_pag = pag_stride << 2;
        max_g_valido = (g_pos < g_lim_pag) ? g_pos : g_lim_pag;
        const uint32_t tok_lim_pag = pag_stride << 4;
        pos_lim = ((pos_q + 1u) < tok_lim_pag) ? (pos_q + 1u) : tok_lim_pag;
    } else {
        (void)pag_stride;
    }
    const uint32_t cauda_ini = max_g_valido << 2;
    const uint32_t cauda_len = (pos_lim > cauda_ini) ? (pos_lim - cauda_ini) : 0u;  // 0..3
    const uint32_t p_log_cauda = max_g_valido >> 2;
    const uint32_t cauda_info = (((1u << cauda_len) - 1u) << 2) | (max_g_valido & 3u);
    const bool tem_cauda =
        (split == NSPLIT - 1u) && (cauda_len > 0u) && (!kUsarPagStride || (p_log_cauda < pag_stride));

    uint32_t n_total_grupos = 0u;
    if constexpr (kDenso) {
        (void)k_top;
        (void)top_g;
        n_total_grupos = max_g_valido;
    } else {
        n_total_grupos = k_top;
    }
    const uint32_t it_ini = (n_total_grupos * split) / NSPLIT;
    const uint32_t it_fim = (n_total_grupos * (split + 1u)) / NSPLIT;
    const uint32_t n_itens = (it_fim > it_ini) ? (it_fim - it_ini) : 0u;
    const uint32_t n_blocos_top = (n_itens + 3u) >> 2;
    const uint32_t n_blocos_total = n_blocos_top + (tem_cauda ? 1u : 0u);

    const int64_t* const pags_req = kUsarPagStride ? (paginas_por_req + uint64_t(req) * pag_stride) : paginas_por_req;
    const int64_t* const top_q_ini = (!kDenso && k_top > 0u) ? (top_g + uint64_t(q) * k_top + it_ini) : nullptr;
    const uint16_t* const k_cache_hkv = k_cache + uint64_t(hkv) * 256u;
    const uint16_t* const v_cache_hkv = v_cache + uint64_t(hkv) * 256u;
    const uint32_t grp_k = off16 >> 2;
    const uint32_t tk_k = off16 & 3u;

    auto selecionar_slot4 = [](uint32_t idx, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) -> uint64_t {
        const uint64_t s01 = (idx & 1u) ? a1 : a0;
        const uint64_t s23 = (idx & 1u) ? a3 : a2;
        return (idx & 2u) ? s23 : s01;
    };

    auto carregar_k_tile = [&](uint32_t valid_mask,
                               uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
                               uint4& ka_out, uint4& kb_out) {
        ka_out = make_uint4(0u, 0u, 0u, 0u);
        kb_out = make_uint4(0u, 0u, 0u, 0u);
        if (valid_mask != 0u) {
            const bool k_val = ((valid_mask >> off16) & 1u) != 0u;
            if (valid_mask == 0xffffu || k_val) {
                const uint64_t slot_k = selecionar_slot4(grp_k, s0, s1, s2, s3) + tk_k;
                const uint16_t* k_ptr = k_cache_hkv + (slot_k << 9) + d_wave + uint64_t(grupo) * 8u;
                ka_out = *reinterpret_cast<const uint4*>(k_ptr + 0u);
                kb_out = *reinterpret_cast<const uint4*>(k_ptr + 32u);
            }
        }
    };

    auto sanitizar_gid = [&](int64_t g_raw) -> int32_t {
        if constexpr (kUsarPagStride) {
            return (g_raw >= 0 && uint64_t(g_raw) < uint64_t(max_g_valido) && (uint64_t(g_raw) >> 2) < uint64_t(pag_stride))
                       ? int32_t(g_raw)
                       : -1;
        } else {
            return (g_raw >= 0 && uint64_t(g_raw) < uint64_t(max_g_valido)) ? int32_t(g_raw) : -1;
        }
    };

    auto carregar_gids_blk = [&](uint32_t b_idx, int32_t& gid0, int32_t& gid1, int32_t& gid2, int32_t& gid3) {
        if (b_idx < n_blocos_top) {
            const uint32_t it0 = b_idx << 2;
            if constexpr (kDenso) {
                gid0 = (it0 + 0u < n_itens) ? int32_t(it_ini + it0 + 0u) : -1;
                gid1 = (it0 + 1u < n_itens) ? int32_t(it_ini + it0 + 1u) : -1;
                gid2 = (it0 + 2u < n_itens) ? int32_t(it_ini + it0 + 2u) : -1;
                gid3 = (it0 + 3u < n_itens) ? int32_t(it_ini + it0 + 3u) : -1;
            } else {
                if (it0 + 3u < n_itens) {
                    gid0 = sanitizar_gid(top_q_ini[it0 + 0u]);
                    gid1 = sanitizar_gid(top_q_ini[it0 + 1u]);
                    gid2 = sanitizar_gid(top_q_ini[it0 + 2u]);
                    gid3 = sanitizar_gid(top_q_ini[it0 + 3u]);
                } else {
                    gid0 = (it0 + 0u < n_itens) ? sanitizar_gid(top_q_ini[it0 + 0u]) : -1;
                    gid1 = (it0 + 1u < n_itens) ? sanitizar_gid(top_q_ini[it0 + 1u]) : -1;
                    gid2 = (it0 + 2u < n_itens) ? sanitizar_gid(top_q_ini[it0 + 2u]) : -1;
                    gid3 = -1;
                }
            }
        } else {
            gid0 = -1;
            gid1 = -1;
            gid2 = -1;
            gid3 = -1;
        }
    };

    auto iniciar_paginas_blk = [&](uint32_t b_idx,
                                   int32_t gid0, int32_t gid1, int32_t gid2, int32_t gid3,
                                   uint64_t& pf0, uint64_t& pf1, uint64_t& pf2, uint64_t& pf3,
                                   uint32_t& nxt_offs, uint32_t& nxt_valid) {
        if (b_idx < n_blocos_top) {
            const bool v0 = (gid0 >= 0);
            const bool v1 = (gid1 >= 0);
            const bool v2 = (gid2 >= 0);
            const bool v3 = (gid3 >= 0);
            pf0 = v0 ? uint64_t(pags_req[uint32_t(gid0) >> 2]) : 0ull;
            pf1 = v1 ? uint64_t(pags_req[uint32_t(gid1) >> 2]) : 0ull;
            pf2 = v2 ? uint64_t(pags_req[uint32_t(gid2) >> 2]) : 0ull;
            pf3 = v3 ? uint64_t(pags_req[uint32_t(gid3) >> 2]) : 0ull;
            nxt_offs = (uint32_t(gid0) & 3u) |
                       ((uint32_t(gid1) & 3u) << 2) |
                       ((uint32_t(gid2) & 3u) << 4) |
                       ((uint32_t(gid3) & 3u) << 6);
            nxt_valid = (v0 ? 0x000fu : 0u) | (v1 ? 0x00f0u : 0u) | (v2 ? 0x0f00u : 0u) | (v3 ? 0xf000u : 0u);
        } else {
            pf0 = uint64_t(pags_req[p_log_cauda]);
            pf1 = 0ull;
            pf2 = 0ull;
            pf3 = 0ull;
            nxt_offs = cauda_info & 3u;
            nxt_valid = cauda_info >> 2;
        }
    };

    auto finalizar_slots_blk = [](uint64_t pf0, uint64_t pf1, uint64_t pf2, uint64_t pf3,
                                  uint32_t offs, uint32_t valid,
                                  uint64_t& gs0, uint64_t& gs1, uint64_t& gs2, uint64_t& gs3) {
        gs0 = (valid & 0x000fu) ? ((pf0 << 4) + ((uint64_t(offs) & 3u) << 2)) : 0ull;
        gs1 = (valid & 0x00f0u) ? ((pf1 << 4) + ((uint64_t(offs >> 2) & 3u) << 2)) : 0ull;
        gs2 = (valid & 0x0f00u) ? ((pf2 << 4) + ((uint64_t(offs >> 4) & 3u) << 2)) : 0ull;
        gs3 = (valid & 0xf000u) ? ((pf3 << 4) + ((uint64_t(offs >> 6) & 3u) << 2)) : 0ull;
    };

    int32_t gid0 = -1, gid1 = -1, gid2 = -1, gid3 = -1;
    uint64_t g_slot0 = 0ull, g_slot1 = 0ull, g_slot2 = 0ull, g_slot3 = 0ull;
    uint32_t grp_valid = 0u;
    uint4 ka_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 kb_cur = make_uint4(0u, 0u, 0u, 0u);
    if (n_blocos_total > 0u) {
        carregar_gids_blk(0u, gid0, gid1, gid2, gid3);
        uint32_t nxt_offs = 0u;
        iniciar_paginas_blk(0u, gid0, gid1, gid2, gid3, g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, grp_valid);
        if (n_blocos_total > 1u) {
            carregar_gids_blk(1u, gid0, gid1, gid2, gid3);
        }
        finalizar_slots_blk(g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, grp_valid, g_slot0, g_slot1, g_slot2, g_slot3);
        carregar_k_tile(grp_valid, g_slot0, g_slot1, g_slot2, g_slot3, ka_cur, kb_cur);
    }

    #pragma unroll 1
    for (uint32_t blk = 0u; blk < n_blocos_total; ++blk) {
        const uint32_t grp_valid_cur = grp_valid;
        const bool tem_prox_blk = (blk + 1u) < n_blocos_total;

        uint32_t nxt_offs = 0u, nxt_valid = 0u;

        if (grp_valid_cur != 0u) {
            // Fase A: Q @ K^T (2 MFMAs CDNA4 16x16x32 BF16 sobre `ka_cur`/`kb_cur` pré-carregados, `0-ULP`).
            const bool k_valido = ((grp_valid_cur >> off16) & 1u) != 0u;
            F32x4 s_acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            s_acc = mfma_par_bf16x4_16x16x32_cdna4(
                q_frag[0], q_frag[1],
                u32x2_para_bf16x4(ka_cur.x, ka_cur.y), u32x2_para_bf16x4(ka_cur.z, ka_cur.w),
                s_acc
            );
            s_acc = mfma_par_bf16x4_16x16x32_cdna4(
                q_frag[2], q_frag[3],
                u32x2_para_bf16x4(kb_cur.x, kb_cur.y), u32x2_para_bf16x4(kb_cur.z, kb_cur.w),
                s_acc
            );

            // Pipeline Estágio V: dispara loads de `v0..v3` logo após Q@K^T (antes de `lds_s` e barreira #1)
            // para esconder 100% da latência HBM3 de `v_cache` atrás do Softmax + 2 barreiras!
            const uint64_t slot_v = selecionar_slot4(grupo, g_slot0, g_slot1, g_slot2, g_slot3);
            const uint16_t* vp0 = v_cache_hkv + (slot_v << 9) + d_wave + uint64_t(off16) * 4u;
            uint2 v0, v1, v2, v3;
            if (grp_valid_cur == 0xffffu) {
                v0 = *reinterpret_cast<const uint2*>(vp0 + 0u);
                v1 = *reinterpret_cast<const uint2*>(vp0 + 512u);
                v2 = *reinterpret_cast<const uint2*>(vp0 + 1024u);
                v3 = *reinterpret_cast<const uint2*>(vp0 + 1536u);
            } else {
                const uint32_t vm = (grp_valid_cur >> (grupo << 2)) & 0xfu;
                v0 = (vm & 1u) ? *reinterpret_cast<const uint2*>(vp0 + 0u) : make_uint2(0u, 0u);
                v1 = (vm & 2u) ? *reinterpret_cast<const uint2*>(vp0 + 512u) : make_uint2(0u, 0u);
                v2 = (vm & 4u) ? *reinterpret_cast<const uint2*>(vp0 + 1024u) : make_uint2(0u, 0u);
                v3 = (vm & 8u) ? *reinterpret_cast<const uint2*>(vp0 + 1536u) : make_uint2(0u, 0u);
            }
            // `g_slot0..g_slot3` do bloco atual já foram consumidos: reutiliza os mesmos 8 SGPRs para prefetch `blk+1`!
            if (tem_prox_blk) {
                iniciar_paginas_blk(blk + 1u, gid0, gid1, gid2, gid3, g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, nxt_valid);
            }

            if (grupo < 2u) {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    lds_s[wave][4u * grupo + r][off16] = s_acc[r];
                }
            }
            __syncthreads();

            // Fase B: Softmax online 16-tokens D-R32-1 em waves 0..1 (`h_soft < 8`, 100% uniforme por wave!).
            if (wave < 2u) {
                const float s_tot =
                    (lds_s[0][h_soft][off16] + lds_s[1][h_soft][off16]) +
                    (lds_s[2][h_soft][off16] + lds_s[3][h_soft][off16]);
                const float dot = k_valido ? (s_tot * kQsaEscalaLog2e) : -INFINITY;
                const float m_blk = reduzir_max_subwave16_prop_nan(dot);
                const float m_prev = m_head;
                const float m_raw = fmax_propagar_nan_f32(m_prev, m_blk);
                const bool eh_invalido = isnan(m_raw) || (isinf(m_blk) && m_blk > 0.0f);
                const float m_new = eh_invalido ? NAN : m_raw;
                const float r_sc = eh_invalido ? NAN : ((m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - m_new));
                const float p = eh_invalido ? NAN : ((k_valido && dot > -INFINITY) ? exp2f(dot - m_new) : 0.0f);
                const float l_blk = reduzir_soma_subwave16(p);
                m_head = m_new;
                l_head = eh_invalido ? NAN : fmaf(l_head, r_sc, l_blk);

                const uint32_t p0 = uint32_t(f32_para_bf16_rne(p));
                const uint32_t p1 = dpp_mover_u32<kDppXor1>(p0);
                const uint32_t par = p0 | (p1 << 16);
                const uint32_t par_hi = dpp_mover_u32<kDppXor2>(par);
                if ((off16 & 3u) == 0u) {
                    lds_p64[off16 >> 2][h_soft] = uint64_t(par) | (uint64_t(par_hi) << 32);
                }
                if (off16 == 0u) {
                    lds_rs[h_soft] = r_sc;
                }
            } else {
                if ((off16 & 3u) == 0u) {
                    lds_p64[off16 >> 2][h_soft] = 0ull;
                }
                if (off16 == 0u) {
                    lds_rs[h_soft] = 1.0f;
                }
            }
            __syncthreads();

            // Fase C: Rescale condicional de O + Prefetch K(`blk+1`) + P @ V (4 MFMAs 16x16x16 BF16).
            const BF16x4 a_p = __builtin_bit_cast(BF16x4, lds_p64[grupo][off16]);
            const float4 rs4 = *reinterpret_cast<const float4*>(&lds_rs[4u * grupo]);
            const bool prec_lane =
                (grupo < 2u) &&
                ((rs4.x != 1.0f) || (rs4.y != 1.0f) || (rs4.z != 1.0f) || (rs4.w != 1.0f));
            if (__ballot(prec_lane) != 0ull) {
                #pragma unroll
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    o_acc[dt][0] *= rs4.x;
                    o_acc[dt][1] *= rs4.y;
                    o_acc[dt][2] *= rs4.z;
                    o_acc[dt][3] *= rs4.w;
                }
            }

            // Pipeline Estágio K(`blk+1`): finaliza slots e dispara `ka_nxt`/`kb_nxt` imediatamente antes de P@V!
            uint4 ka_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 kb_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (tem_prox_blk) {
                finalizar_slots_blk(g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, nxt_valid, g_slot0, g_slot1, g_slot2, g_slot3);
                grp_valid = nxt_valid;
                if (blk + 2u < n_blocos_total) {
                    carregar_gids_blk(blk + 2u, gid0, gid1, gid2, gid3);
                }
                carregar_k_tile(nxt_valid, g_slot0, g_slot1, g_slot2, g_slot3, ka_nxt, kb_nxt);
            }

            auto mfma_v_dw = [&](uint32_t dt_base, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
                const uint32_t p01_0 = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
                const uint32_t p23_0 = __builtin_amdgcn_perm(w3, w2, 0x05040100u);
                const BF16x4 bv0 = u32x2_para_bf16x4(p01_0, p23_0);
                o_acc[dt_base + 0u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv0, o_acc[dt_base + 0u], 0, 0, 0);

                const uint32_t p01_1 = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
                const uint32_t p23_1 = __builtin_amdgcn_perm(w3, w2, 0x07060302u);
                const BF16x4 bv1 = u32x2_para_bf16x4(p01_1, p23_1);
                o_acc[dt_base + 1u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv1, o_acc[dt_base + 1u], 0, 0, 0);
            };

            mfma_v_dw(0u, v0.x, v1.x, v2.x, v3.x);
            mfma_v_dw(2u, v0.y, v1.y, v2.y, v3.y);

            ka_cur = ka_nxt;
            kb_cur = kb_nxt;
        } else if (tem_prox_blk) {
            iniciar_paginas_blk(blk + 1u, gid0, gid1, gid2, gid3, g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, nxt_valid);
            finalizar_slots_blk(g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, nxt_valid, g_slot0, g_slot1, g_slot2, g_slot3);
            grp_valid = nxt_valid;
            if (blk + 2u < n_blocos_total) {
                carregar_gids_blk(blk + 2u, gid0, gid1, gid2, gid3);
            }
            carregar_k_tile(nxt_valid, g_slot0, g_slot1, g_slot2, g_slot3, ka_cur, kb_cur);
        }
    }

    if (wave < 2u && off16 == 0u) {
        lds_m_fin[h_soft] = m_head;
        lds_l_fin[h_soft] = l_head;
    }
    __syncthreads();

    if (grupo < 2u) {
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t g_head = 4u * grupo + r;
            const uint32_t head = hkv * kGqa + g_head;
            const uint64_t idx_hs = (uint64_t(q) * kHq + head) * NSPLIT + split;
            const float l_fin = lds_l_fin[g_head];
            if (isnan(l_fin) || l_fin > 0.0f) {
                *reinterpret_cast<float4*>(tmp_o + idx_hs * 256u + d_wave + uint64_t(off16) * 4u) =
                    make_float4(o_acc[0][r], o_acc[1][r], o_acc[2][r], o_acc[3][r]);
            }
            if (wave == 0u && off16 == 0u) {
                tmp_ml[idx_hs * 2u + 0u] = lds_m_fin[g_head];
                tmp_ml[idx_hs * 2u + 1u] = l_fin;
            }
        }
    }
}

// @llmdoc Frente P2 QSA longo + Ciclo 5C (FlashDecoding-MFMA Qwen4 batched): parametriza `NSPLIT in {16, 32, 64}`
//         com 2-stage K/V pipelining e 100% de compatibilidade C ABI v16.
template <uint32_t NSPLIT = kQsaNSplit>
__global__ __launch_bounds__(256, 4) void kernel_q4_qsa_splitkv_fase1_esparso_mfma_batched(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int64_t* __restrict__ top_g,
    const int32_t* __restrict__ pos_por_req,
    float* __restrict__ tmp_o,   // [L, 16, NSPLIT, 256] FP32
    float* __restrict__ tmp_ml,  // [L, 16, NSPLIT, 2] FP32 (m em base 2)
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T,
    uint32_t k_top
) {
    q4_qsa_splitkv_fase1_esparso_mfma_impl<true, NSPLIT>(
        q_rope, k_cache, v_cache, paginas_por_req, top_g, pos_por_req,
        tmp_o, tmp_ml, pag_stride, B, T, k_top
    );
}

// @llmdoc Frente P2 QSA longo + Ciclo 5C (FlashDecoding-MFMA Qwen4 B=1): parametriza `NSPLIT in {16, 32, 64}`
//         com 2-stage K/V pipelining e 100% de compatibilidade C ABI v16.
template <uint32_t NSPLIT = kQsaNSplit>
__global__ __launch_bounds__(256, 4) void kernel_q4_qsa_splitkv_fase1_esparso_mfma_b1(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_slot,
    const int64_t* __restrict__ top_g,
    const int32_t* __restrict__ pos_ptr,
    float* __restrict__ tmp_o,   // [L, 16, NSPLIT, 256] FP32
    float* __restrict__ tmp_ml,  // [L, 16, NSPLIT, 2] FP32 (m em base 2)
    uint32_t L,
    uint32_t k_top
) {
    q4_qsa_splitkv_fase1_esparso_mfma_impl<false, NSPLIT, false>(
        q_rope, k_cache, v_cache, paginas_slot, top_g, pos_ptr,
        tmp_o, tmp_ml, 0u, 1u, L, k_top
    );
}

// @llmdoc Campanha K1 (FlashDecoding-MFMA Denso Curto Qwen4 batched): reutiliza `q4_qsa_splitkv_fase1_esparso_mfma_impl`
//         com `kDenso=true` (sintetizando `gid` em registradores sem leitura `top_g`, `NSPLIT in {16, 32, 64}`),
//         eliminando leitura redundante de K/V do kernel escalar em `eh_longo == 0` com paridade D-R32-1.
template <uint32_t NSPLIT = kQsaNSplit>
__global__ __launch_bounds__(256, 4) void kernel_q4_qsa_splitkv_fase1_denso_mfma_batched(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_por_req,
    const int32_t* __restrict__ pos_por_req,
    float* __restrict__ tmp_o,   // [L, 16, NSPLIT, 256] FP32
    float* __restrict__ tmp_ml,  // [L, 16, NSPLIT, 2] FP32 (m em base 2)
    uint32_t pag_stride,
    uint32_t B,
    uint32_t T
) {
    q4_qsa_splitkv_fase1_esparso_mfma_impl<true, NSPLIT, true>(
        q_rope, k_cache, v_cache, paginas_por_req, nullptr, pos_por_req,
        tmp_o, tmp_ml, pag_stride, B, T, 0u
    );
}

// @llmdoc Campanha K1 (FlashDecoding-MFMA Denso Curto Qwen4 B=1): reutiliza `q4_qsa_splitkv_fase1_esparso_mfma_impl`
//         com `kDenso=true` e `kUsarPagStride=false` (`NSPLIT in {16, 32, 64}`), 0 spill, <=128 VGPR, Occ>=4.
template <uint32_t NSPLIT = kQsaNSplit>
__global__ __launch_bounds__(256, 4) void kernel_q4_qsa_splitkv_fase1_denso_mfma_b1(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_slot,
    const int32_t* __restrict__ pos_ptr,
    float* __restrict__ tmp_o,   // [L, 16, NSPLIT, 256] FP32
    float* __restrict__ tmp_ml,  // [L, 16, NSPLIT, 2] FP32 (m em base 2)
    uint32_t L
) {
    q4_qsa_splitkv_fase1_esparso_mfma_impl<false, NSPLIT, true>(
        q_rope, k_cache, v_cache, paginas_slot, nullptr, pos_ptr,
        tmp_o, tmp_ml, 0u, 1u, L, 0u
    );
}

// 8k. Commit batched de `conv_state` (30 GDN + PLE) para `B` slots em 1 launch (`Grid = (32, 31, B)`).
// @llmdoc Contrato obrigatório do host: `aceitos_por_req[req]` deve estar em `1..T` (slots de padding usam `1`, nunca `0`);
//         `clampear_aceitos_req_q4` satura para `[1, T]` apenas como guarda contra acesso fora dos limites.
__global__ __launch_bounds__(256, 4) void kernel_q4_commit_conv_ple_gdn_batched(
    const uint64_t* __restrict__ ple_conv_ptrs,
    const uint16_t* __restrict__ ent_ple_conv,
    const uint64_t* __restrict__ gdn_conv_ptrs,
    const uint16_t* __restrict__ qkvzba_gdn_all,
    const int32_t* __restrict__ aceitos_por_req,
    uint32_t B_stride_ptrs,
    uint32_t L_cap,
    uint32_t stride_qkv,
    uint32_t B,
    uint32_t T
) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t layer = blockIdx.y;
    const uint32_t req = blockIdx.z;
    if (c >= 8192u || req >= B) return;

    // Falha fail-loud do verificador (ex.: NaN/+Inf grava `num_aceitos == 0`): não avançar `conv_state` (achado 7644a689 #5).
    const int32_t ac_raw = aceitos_por_req[req];
    if (ac_raw <= 0) return;
    const uint32_t aceitos = clampear_aceitos_req_q4(ac_raw, T);

    if (layer == 30u) {
        if (!ple_conv_ptrs || !ent_ple_conv) return;
        const uint32_t cols_ent = 9u + T;
        const uint16_t* src = ent_ple_conv + (uint64_t(req) * 8192u + c) * cols_ent + aceitos;
        // Salto v24 (Wave 9A): `PtrGlobal<uint16_t>` (`address_space(1)`) elimina `flat_*` no commit batched!
        PtrGlobal<uint16_t> dst = reinterpret_cast<PtrGlobal<uint16_t>>(ple_conv_ptrs[req]) + uint64_t(c) * 9u;
        #pragma unroll
        for (uint32_t j = 0u; j < 9u; ++j) {
            dst[j] = src[j];
        }
        return;
    }

    PtrGlobal<uint16_t> h_slot = reinterpret_cast<PtrGlobal<uint16_t>>(
        gdn_conv_ptrs[uint64_t(layer) * B_stride_ptrs + req]
    ) + uint64_t(c) * 3u;
    const uint16_t old1 = h_slot[1];
    const uint16_t old2 = h_slot[2];
    const uint16_t* q_base = qkvzba_gdn_all + (uint64_t(layer) * L_cap + uint64_t(req) * T) * stride_qkv + c;

    if (aceitos >= 3u) {
        h_slot[0] = q_base[uint64_t(aceitos - 3u) * stride_qkv];
        h_slot[1] = q_base[uint64_t(aceitos - 2u) * stride_qkv];
        h_slot[2] = q_base[uint64_t(aceitos - 1u) * stride_qkv];
    } else if (aceitos == 2u) {
        h_slot[0] = old2;
        h_slot[1] = q_base[0];
        h_slot[2] = q_base[uint64_t(stride_qkv)];
    } else {
        h_slot[0] = old1;
        h_slot[1] = old2;
        h_slot[2] = q_base[0];
    }
}

// 8m. Seleciona a raiz `x_d_raiz[r]` (`[B, 8192]`) e `mixed_d1[r]` (`[B, 2048]`) em `r * T + (aceitos[r] - 1)`
//     em 1 único launch (`Grid = (32, B)`, `Block = 256`, `< 2 µs`, 100% CUDAGraph-safe!).
// @llmdoc Contrato obrigatório do host: `aceitos_por_req[req]` deve estar em `1..T` (slots de padding usam `1`, nunca `0`);
//         `clampear_aceitos_req_q4` garante `j_sel = aceitos - 1` dentro de `0..T-1`.
__global__ __launch_bounds__(256, 4) void kernel_q4_selecionar_raiz_draft_batched(
    const uint16_t* __restrict__ x_d_sync,
    const uint16_t* __restrict__ mixed_sync,
    const int32_t* __restrict__ aceitos_por_req,
    uint16_t* __restrict__ x_d_raiz_out,
    uint16_t* __restrict__ mixed_d1_out,
    uint32_t B,
    uint32_t T
) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t req = blockIdx.y;
    if (c >= 8192u || req >= B) return;

    const uint32_t aceitos = clampear_aceitos_req_q4(aceitos_por_req[req], T);
    const uint32_t j_sel = aceitos - 1u;
    const uint32_t src_tok = req * T + j_sel;

    x_d_raiz_out[uint64_t(req) * 8192u + c] = x_d_sync[uint64_t(src_tok) * 8192u + c];
    if (mixed_sync != nullptr && mixed_d1_out != nullptr && c < 2048u) {
        mixed_d1_out[uint64_t(req) * 2048u + c] = mixed_sync[uint64_t(src_tok) * 2048u + c];
    }
}

// =================================================================================================
// 9. PRÓLOGOS EMBEDDING (ZERO `at::native::`) E CONTROLE GPU DO MEGA-GRAFO ÚNICO `B=1` (ABI v11)
// =================================================================================================

// 9a. Embedding + broadcast nos 4 ramos HC `[L, 8192]` via `uint4` (`Grid = L, Block = 256`, 0 LDS, 0 barreiras).
//     Substitui `F.embedding` + `.unsqueeze(1).expand(-1, 4, -1).reshape` + `copy_` no target (`B=1` e `B=2/4/8`).
// @llmdoc Salto v16 ABI v11: elimina `at::native::` e `copyBuffer` no prólogo target com guarda fail-loud
//         `__builtin_trap()` quando `raw_id < 0 || raw_id >= vocab` (imitando o device assert de `F.embedding`).
__global__ __launch_bounds__(256, 4) void kernel_q4_embed_broadcast_hc_bf16(
    const int64_t* __restrict__ ids_i64,
    const uint16_t* __restrict__ embed_bf16,
    uint16_t* __restrict__ x_hc_out_bf16,
    uint32_t L,
    uint32_t vocab
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;
    const uint32_t tid = threadIdx.x;  // 0..255 -> 256 * 8 BF16 = 2048 BF16 exatos!
    const int64_t raw_id = ids_i64[tok];
    if (raw_id < 0 || raw_id >= int64_t(vocab)) {
        __builtin_trap();
    }
    const uint64_t id = uint64_t(raw_id);

    const uint4 v = reinterpret_cast<const uint4*>(embed_bf16 + id * 2048u)[tid];
    uint4* dst_base = reinterpret_cast<uint4*>(x_hc_out_bf16 + uint64_t(tok) * 8192u);
    dst_base[0u * 256u + tid] = v;
    dst_base[1u * 256u + tid] = v;
    dst_base[2u * 256u + tid] = v;
    dst_base[3u * 256u + tid] = v;
}

// 9c. Verificação greedy `T=4` + preparação 100% GPU de `aceitos`, `ids_draft_sync` e `pos_draft_s1/s2` (`B=1`).
//     `Grid = 1, Block = 64` (1 wave, `< 2 µs`, 100% CUDAGraph-safe).
// @llmdoc Salto v16 ABI v11: permite fundir target + commit/rollback + draft_sync + draft_cadeia num Mega-Grafo único `B=1`.
__global__ __launch_bounds__(64, 4) void kernel_q4_verificar_greedy_preparar_draft_b1(
    const int32_t* __restrict__ alvos_i32,
    const int64_t* __restrict__ ids_target_i64,
    const int32_t* __restrict__ pos_atual_i32,
    int32_t* __restrict__ aceitos_out_i32,
    int64_t* __restrict__ ids_draft_sync_i64,
    int32_t* __restrict__ pos_draft_s1_i32,
    int32_t* __restrict__ pos_draft_s2_i32
) {
    if (threadIdx.x != 0u) return;
    const int32_t a0 = alvos_i32[0];
    const int32_t a1 = alvos_i32[1];
    const int32_t a2 = alvos_i32[2];
    const int32_t a3 = alvos_i32[3];

    int32_t nb = 0;
    if (int64_t(a0) == ids_target_i64[1]) {
        nb = 1;
        if (int64_t(a1) == ids_target_i64[2]) {
            nb = 2;
            if (int64_t(a2) == ids_target_i64[3]) {
                nb = 3;
            }
        }
    }
    const int32_t aceitos = nb + 1;
    aceitos_out_i32[0] = aceitos;

    ids_draft_sync_i64[0] = int64_t(a0);
    ids_draft_sync_i64[1] = int64_t(a1);
    ids_draft_sync_i64[2] = int64_t(a2);
    ids_draft_sync_i64[3] = int64_t(a3);

    const int32_t pos = pos_atual_i32[0];
    pos_draft_s1_i32[0] = pos + aceitos;
    pos_draft_s2_i32[0] = pos + aceitos + 1;
}

// 9d. Empacota `[alvos[0..3], aceitos[0], drafts[0..2]]` num vetor contíguo `[8] int32` (32 B -> 1 único D2H!).
//     `Grid = 1, Block = 64` (1 wave, `< 1 µs`, 100% CUDAGraph-safe).
// @llmdoc Salto v16 ABI v11: reduz 2 D2H syncs para 1 único D2H de 32 B ao final do Mega-Grafo único `B=1`.
//         Nota de layout: `B=1` usa `[alvos0..3, aceitos, drafts0..2]`, diferente do layout batched
//         `[aceitos, tok0..3, draft0..2]` por faixa em `kernel_q4_empacotar_saida_megagrafo_batched`.
__device__ __forceinline__ int32_t vaga_invalida_t4(const int32_t* linhas_invalidas, int32_t aceitos) {
    // Só as linhas aceitas contam: o estado das outras é desfeito pelo rollback.
    int32_t inv = 0;
    if (linhas_invalidas != nullptr) {
        #pragma unroll
        for (int32_t t = 0; t < 4; ++t) inv |= (t < aceitos) ? linhas_invalidas[t] : 0;
    }
    return inv;
}

__global__ __launch_bounds__(64, 4) void kernel_q4_empacotar_saida_megagrafo_b1(
    const int32_t* __restrict__ alvos_i32,
    const int32_t* __restrict__ aceitos_i32,
    const int32_t* __restrict__ drafts_i32,
    const int32_t* __restrict__ linhas_invalidas,
    int32_t* __restrict__ saida8_i32,
    int32_t* __restrict__ vaga_invalida_out
) {
    const uint32_t tid = threadIdx.x;
    if (tid == 8u) {
        vaga_invalida_out[0] = vaga_invalida_t4(linhas_invalidas, aceitos_i32[0]);
    }
    if (tid < 4u) {
        saida8_i32[tid] = alvos_i32[tid];
    } else if (tid == 4u) {
        saida8_i32[4] = aceitos_i32[0];
    } else if (tid < 8u) {
        saida8_i32[tid] = drafts_i32[tid - 5u];
    }
}

// 9e. Espalha `h_alvo_ultimo`, `x_d_raiz` e `mixed_d1` dos buffers do lote `B` para os buffers estáticos por slot
//     em 1 único launch `uint4` coalescido (`Grid = (4, B)`, `Block = 256`, 0 LDS, 0 barreiras, `< 20` VGPRs!).
//     Slots de padding marcados com `slot_ids[req] < 0` ou `>= n_slots` são ignorados com segurança (zero escrita OOB).
// @llmdoc Salto v19 ABI v13: substitui até 24 chamadas D2D `__amd_rocclr_copyBuffer` (`8 dst_h + 8 dst_xd + 8 dst_md1`)
//         em `B=8` por 1 único micro-kernel capturável no final do HIP Graph `draft_lote` (0 spill, bit a bit exato).
//         Contrato obrigatório do host: os `slot_ids` ativos (`0 <= s < n_slots`) devem ser distintos entre si no lote
//         (padding usa `-1` como no-op seguro; duplicatas causariam escrita concorrente indefinida).
__global__ __launch_bounds__(256, 4) void kernel_q4_espalhar_estados_lote_bf16(
    const uint16_t* __restrict__ x_target_lote,
    const uint16_t* __restrict__ x_d_raiz_lote,
    const uint16_t* __restrict__ mixed_d1_lote,
    const int32_t* __restrict__ aceitos_por_req,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ h_alvo_por_slot,
    uint16_t* __restrict__ x_d_raiz_por_slot,
    uint16_t* __restrict__ mixed_d1_por_slot,
    uint32_t n_slots,
    uint32_t B,
    uint32_t T
) {
    const uint32_t idx_u4 = blockIdx.x * 256u + threadIdx.x;  // 0..1023 -> 8192 BF16 exatos!
    const uint32_t req = blockIdx.y;                          // 0..B-1
    if (idx_u4 >= 1024u || req >= B) return;

    const int32_t slot_raw = slot_ids[req];
    if (slot_raw < 0 || uint32_t(slot_raw) >= n_slots) return;
    const uint64_t slot_u64 = uint64_t(uint32_t(slot_raw));

    if (x_target_lote != nullptr && h_alvo_por_slot != nullptr) {
        const uint32_t aceitos = clampear_aceitos_req_q4(aceitos_por_req[req], T);
        const uint64_t src_tok = uint64_t(req) * T + (aceitos - 1u);
        const uint4* src_h = reinterpret_cast<const uint4*>(x_target_lote + src_tok * 8192u);
        uint4* dst_h = reinterpret_cast<uint4*>(h_alvo_por_slot + slot_u64 * 8192u);
        dst_h[idx_u4] = src_h[idx_u4];
    }

    if (x_d_raiz_lote != nullptr && x_d_raiz_por_slot != nullptr) {
        const uint4* src_xd = reinterpret_cast<const uint4*>(x_d_raiz_lote + uint64_t(req) * 8192u);
        uint4* dst_xd = reinterpret_cast<uint4*>(x_d_raiz_por_slot + slot_u64 * 8192u);
        dst_xd[idx_u4] = src_xd[idx_u4];
    }

    if (idx_u4 < 256u && mixed_d1_lote != nullptr && mixed_d1_por_slot != nullptr) {
        const uint4* src_md = reinterpret_cast<const uint4*>(mixed_d1_lote + uint64_t(req) * 2048u);
        uint4* dst_md = reinterpret_cast<uint4*>(mixed_d1_por_slot + slot_u64 * 2048u);
        dst_md[idx_u4] = src_md[idx_u4];
    }
}

// @llmdoc Verifica sobreposição de intervalos de bytes `[a, a+tam_a)` e `[b, b+tam_b)` em `uint64_t` sem overflow.
inline bool intervalos_sobrepoem_u64(const void* a, uint64_t tam_a, const void* b, uint64_t tam_b) {
    if (!a || !b || tam_a == 0u || tam_b == 0u) return false;
    const uint64_t ia = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(a));
    const uint64_t ib = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b));
    if (ia > UINT64_MAX - tam_a || ib > UINT64_MAX - tam_b) return true;
    return (ia < ib + tam_b) && (ib < ia + tam_a);
}

// 9f. Verificação greedy batched `T=4` + preparação 100% GPU de `aceitos`, `ids_draft_sync` e
//     `pos_draft_sync/s1/s2` para `1 <= B <= 8` (`Grid = 1, Block = 64`, 1 thread por requisição `r < B`).
// @llmdoc Salto v20 ABI v14: aceita `1 <= B <= 8` e é exercitado pelo host no Mega-Grafo em lote `B=2/4/8`,
//         fundindo `target_lote` + `commit_rollback` + `draft_sync` + `draft_cadeia` + `espalhar_estados`
//         (0 LDS, 0 spill, 100% CUDAGraph-safe).
//         Critério de padding unificado com `kernel_q4_espalhar_estados_lote_bf16`: `ativo = (slot >= 0 && slot < n_slots)`.
//         Faixas de padding recebem `aceitos = 1`, `ids_draft_sync = 0`, `pos_ds = 0`, `pos_s1 = 1`, `pos_s2 = 2`
//         (idêntico ao host). Faixas ativas gravam `pos_ds = pos_ant`, `pos_s1 = pos_ant + aceitos`,
//         `pos_s2 = pos_s1 + 1` sem clamp, confiando na coluna sentinela `_pagina_pad` idêntico ao host.
__global__ __launch_bounds__(64, 4) void kernel_q4_verificar_greedy_preparar_draft_batched(
    const int32_t* __restrict__ alvos_i32,
    const int64_t* __restrict__ ids_target_i64,
    const int32_t* __restrict__ pos_atual_i32,
    const int32_t* __restrict__ slot_ids_i32,
    int32_t* __restrict__ aceitos_out_i32,
    int64_t* __restrict__ ids_draft_sync_i64,
    int32_t* __restrict__ pos_draft_sync_i32,
    int32_t* __restrict__ pos_draft_s1_i32,
    int32_t* __restrict__ pos_draft_s2_i32,
    uint32_t B,
    int32_t n_slots
) {
    const uint32_t r = threadIdx.x;
    if (r >= B) return;

    const uint32_t base = r * 4u;
    const int32_t slot = slot_ids_i32[r];
    const bool ativo = (slot >= 0 && slot < n_slots);

    if (!ativo) {
        aceitos_out_i32[r] = 1;
        ids_draft_sync_i64[base + 0u] = 0LL;
        ids_draft_sync_i64[base + 1u] = 0LL;
        ids_draft_sync_i64[base + 2u] = 0LL;
        ids_draft_sync_i64[base + 3u] = 0LL;
        pos_draft_sync_i32[r] = 0;
        pos_draft_s1_i32[r] = 1;
        pos_draft_s2_i32[r] = 2;
        return;
    }

    const int32_t a0 = alvos_i32[base + 0u];
    const int32_t a1 = alvos_i32[base + 1u];
    const int32_t a2 = alvos_i32[base + 2u];
    const int32_t a3 = alvos_i32[base + 3u];

    int32_t nb = 0;
    if (int64_t(a0) == ids_target_i64[base + 1u]) {
        nb = 1;
        if (int64_t(a1) == ids_target_i64[base + 2u]) {
            nb = 2;
            if (int64_t(a2) == ids_target_i64[base + 3u]) {
                nb = 3;
            }
        }
    }
    const int32_t aceitos = nb + 1;
    aceitos_out_i32[r] = aceitos;

    // Layout idêntico ao host (`_executar_passo_lote_batched`): tokens aceitos em `[0..aceitos-1]` e `0` no restante.
    ids_draft_sync_i64[base + 0u] = int64_t(a0);
    ids_draft_sync_i64[base + 1u] = (aceitos > 1) ? int64_t(a1) : 0LL;
    ids_draft_sync_i64[base + 2u] = (aceitos > 2) ? int64_t(a2) : 0LL;
    ids_draft_sync_i64[base + 3u] = (aceitos > 3) ? int64_t(a3) : 0LL;

    const int32_t pos = pos_atual_i32[r];
    const int32_t p_s1 = pos + aceitos;
    const int32_t p_s2 = p_s1 + 1;

    pos_draft_sync_i32[r] = pos;
    pos_draft_s1_i32[r] = p_s1;
    pos_draft_s2_i32[r] = p_s2;
}

// 9g. Empacota `[aceitos, tok0..3, draft0..2]` para cada faixa `r < B` (`1 <= B <= 8`) num buffer contíguo
//     `[B, 8]` `int32` (`32..256 B` -> 1 único D2H sync por passo no Mega-Grafo em lote `B=2/4/8`).
//     `Grid = 1, Block = 64` (`B * 8 <= 64`, 0 LDS, 0 spill, 100% CUDAGraph-safe).
// @llmdoc Salto v20 ABI v14: aceita `1 <= B <= 8` e é exercitado pelo host no Mega-Grafo em lote `B=2/4/8`,
//         reduzindo 2 D2H syncs para 1 único D2H.
//         Nota de layout: o batched usa `[aceitos, tok0..3, draft0..2]` por faixa, diferente do layout `B=1`
//         `[alvos0..3, aceitos, drafts0..2]` em `kernel_q4_empacotar_saida_megagrafo_b1`.
__global__ __launch_bounds__(64, 4) void kernel_q4_empacotar_saida_megagrafo_batched(
    const int32_t* __restrict__ alvos_i32,
    const int32_t* __restrict__ aceitos_i32,
    const int32_t* __restrict__ drafts_i32,
    const int32_t* __restrict__ linhas_invalidas,
    int32_t* __restrict__ saida_b8_i32,
    int32_t* __restrict__ vagas_invalidas_out,
    uint32_t B,
    uint32_t stride_draft
) {
    const uint32_t tid = threadIdx.x;
    if (tid < B) {
        const int32_t* linhas = (linhas_invalidas != nullptr) ? linhas_invalidas + tid * 4u : nullptr;
        vagas_invalidas_out[tid] = vaga_invalida_t4(linhas, aceitos_i32[tid]);
    }
    if (tid >= B * 8u) return;
    const uint32_t r = tid >> 3;
    const uint32_t k = tid & 7u;
    int32_t val;
    if (k == 0u) {
        val = aceitos_i32[r];
    } else if (k < 5u) {
        val = alvos_i32[r * 4u + (k - 1u)];
    } else {
        val = drafts_i32[uint64_t(k - 5u) * uint64_t(stride_draft) + uint64_t(r)];
    }
    saida_b8_i32[tid] = val;
}

// =================================================================================================
// 10. MEGA-GRAFO `B = 1..8` EM `temperatura > 0` (LEVIATHAN `δ = 0` + LOTE MISTO, ABI v15)
// =================================================================================================

constexpr uint32_t kOrdBf16Nan = 0xFFFFFFFFu;
constexpr uint32_t kOrdBf16PosInf = 0xFF80u;  // +Inf BF16 (`0x7F80`) mapeado via `bits ^ 0x8000` -> `0xFF80`
constexpr uint32_t kOrdBf16NegInf = 0x007Fu;  // -Inf BF16 (`0xFF80`) mapeado via `uint16_t(~bits)` -> `0x007F`

// Janelas quentes de histograma 16-bit BF16 em LDS (`5.120` bins = `20 KiB`, 0 contenção de atômicas L2):
// - Positiva: `0xBA00..0xC3FF` (`+2^-11` até `+510.0`, cobre integralmente `[+2^-11, +256.0]`) -> `lds_hist[0..2559]`
// - Negativa: `0x3C00..0x45FF` (`-510.0` até `-2^-11`, cobre integralmente `[-256.0, -2^-11]`) -> `lds_hist[2560..5119]`
// - Fora das duas janelas (`< 0,01%` dos logits): `atomicAdd` direto em `hist[]` global (100% bit-exato).
constexpr uint32_t kOrdPosIni = 0xBA00u;
constexpr uint32_t kOrdPosFim = 0xC3FFu;
constexpr uint32_t kOrdNegIni = 0x3C00u;
constexpr uint32_t kOrdNegFim = 0x45FFu;
constexpr uint32_t kTamJanelaLds = 2560u;
constexpr uint32_t kOrdNegIniU4 = kOrdNegIni >> 2;  // 3840
constexpr uint32_t kOrdPosIniU4 = kOrdPosIni >> 2;  // 11904
constexpr uint32_t kTamJanelaU4 = kTamJanelaLds >> 2;  // 640
static_assert(kOrdPosFim - kOrdPosIni + 1u == kTamJanelaLds, "Positive LDS window must have 2560 bins");
static_assert(kOrdNegFim - kOrdNegIni + 1u == kTamJanelaLds, "Negative LDS window must have 2560 bins");
static_assert((kOrdPosIni & 3u) == 0u && (kOrdNegIni & 3u) == 0u && (kTamJanelaLds & 3u) == 0u,
              "LDS windows must be aligned to uint4 (16 bytes)");

// @llmdoc Lê `uint32_t` de uma lane fixa da wave64 via `v_readlane_b32` (0 `ds_bpermute`, 0 `s_waitcnt`).
__device__ __forceinline__ uint32_t ler_lane_u32(uint32_t v, int lane_src) {
    return static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int32_t>(v), lane_src));
}

// @llmdoc Bijeção monotônica estrita BF16 -> `uint32_t` em `[0, 65535]` (`-0.0 -> +0.0`, `NaN -> kOrdBf16Nan`, `+Inf -> kOrdBf16PosInf`).
__device__ __forceinline__ uint32_t bf16_para_ord_seguro_q4(uint16_t bits) {
    if ((bits & 0x7FFFu) > 0x7F80u) return kOrdBf16Nan;
    if (bits == 0x8000u) bits = 0x0000u;
    return (bits & 0x8000u) ? uint32_t(uint16_t(~bits)) : uint32_t(bits ^ 0x8000u);
}

// @llmdoc Acumula um código `ord` no histograma duplo em LDS (janelas positiva/negativa unificadas num único
//         `ds_add_u32`, eliminando divergência intra-wave entre logits positivos e negativos) ou na L2 global (raro),
//         sinalizando `nao_finito_loc = 1u` para qualquer `NaN` ou `+Inf` (`ord == kOrdBf16Nan || ord >= kOrdBf16PosInf`).
__device__ __forceinline__ void acumular_ord_hist_lds_ou_l2_q4(
    uint32_t ord,
    uint32_t* __restrict__ lds_hist,
    uint32_t* __restrict__ hist,
    uint32_t& nao_finito_loc
) {
    const uint32_t off_pos = ord - kOrdPosIni;
    const uint32_t off_neg = ord - kOrdNegIni;
    const bool em_pos = (off_pos < kTamJanelaLds);
    const bool em_neg = (off_neg < kTamJanelaLds);
    if (ord == kOrdBf16Nan || ord >= kOrdBf16PosInf) {
        nao_finito_loc = 1u;
    } else if (em_pos || em_neg) {
        const uint32_t idx_lds = em_pos ? off_pos : (kTamJanelaLds + off_neg);
        atomicAdd(&lds_hist[idx_lds], 1u);
    } else {
        atomicAdd(&hist[ord], 1u);
    }
}

// @llmdoc Desempacota 8 logits BF16 de um load `uint4` (128-bit) e acumula no histograma duplo em LDS / L2.
//         Laço compacto de 4 palavras (2 BF16/iter) preserva `sgpr_spill = 0` e `vgpr <= 64` (`Occ=2`).
__device__ __forceinline__ void processar_u4_hist_lds_q4(
    uint4 pack,
    uint32_t* __restrict__ lds_hist,
    uint32_t* __restrict__ hist,
    uint32_t& nao_finito_loc
) {
    #pragma unroll 1
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t w = (p == 0u) ? pack.x : ((p == 1u) ? pack.y : ((p == 2u) ? pack.z : pack.w));
        acumular_ord_hist_lds_ou_l2_q4(bf16_para_ord_seguro_q4(uint16_t(w & 0xFFFFu)), lds_hist, hist, nao_finito_loc);
        acumular_ord_hist_lds_ou_l2_q4(bf16_para_ord_seguro_q4(uint16_t(w >> 16)),      lds_hist, hist, nao_finito_loc);
    }
}

// @llmdoc Máscara de 8 bits (100% branchless) indicando quais dos 8 BF16 em `pack` casam exatamente com `ord_win`
//         (e `v != dk_excluir`), em ordem estritamente crescente `j = 0..7` (bit `j` corresponde ao índice `v_base + j`).
__device__ __forceinline__ uint32_t mascara_match_u4_ord_win_q4(
    uint4 pack,
    uint32_t v_base,
    int32_t dk_excluir,
    uint16_t bits_win,
    uint16_t mask_zero
) {
    const uint32_t bw = uint32_t(bits_win);
    const uint32_t mz = uint32_t(mask_zero);
    const uint32_t m0 = uint32_t(int32_t(v_base + 0u) != dk_excluir && ((pack.x & 0xFFFFu) & mz) == bw);
    const uint32_t m1 = uint32_t(int32_t(v_base + 1u) != dk_excluir && ((pack.x >> 16)     & mz) == bw);
    const uint32_t m2 = uint32_t(int32_t(v_base + 2u) != dk_excluir && ((pack.y & 0xFFFFu) & mz) == bw);
    const uint32_t m3 = uint32_t(int32_t(v_base + 3u) != dk_excluir && ((pack.y >> 16)     & mz) == bw);
    const uint32_t m4 = uint32_t(int32_t(v_base + 4u) != dk_excluir && ((pack.z & 0xFFFFu) & mz) == bw);
    const uint32_t m5 = uint32_t(int32_t(v_base + 5u) != dk_excluir && ((pack.z >> 16)     & mz) == bw);
    const uint32_t m6 = uint32_t(int32_t(v_base + 6u) != dk_excluir && ((pack.w & 0xFFFFu) & mz) == bw);
    const uint32_t m7 = uint32_t(int32_t(v_base + 7u) != dk_excluir && ((pack.w >> 16)     & mz) == bw);
    return m0 | (m1 << 1) | (m2 << 2) | (m3 << 3) | (m4 << 4) | (m5 << 5) | (m6 << 6) | (m7 << 7);
}

// @llmdoc Retorna o índice `j in [0, 7]` do `alvo_local`-ésimo bit ligado (0-indexed, ordem crescente) em `mask8`.
__device__ __forceinline__ uint32_t selecionar_indice_bit_mask8_q4(uint32_t mask8, uint32_t alvo_local) {
    uint32_t m = mask8;
    while (alvo_local > 0u) {
        m &= (m - 1u);
        --alvo_local;
    }
    return uint32_t(__ffs(int(m)) - 1);
}

// @llmdoc Inversa exata de `bf16_para_ord_seguro_q4`: reconstrói o `float` exato representado pelo código `ord`.
__device__ __forceinline__ float ord_para_f32_q4(uint32_t ord) {
    const uint16_t bits = (ord & 0x8000u) ? uint16_t(ord ^ 0x8000u) : uint16_t(~ord);
    return bf16_para_f32(bits);
}

// @llmdoc Misturador SplitMix64 (stateless, 100% CUDAGraph-safe) para gerar uniformes independentes de 53 bits.
__device__ __forceinline__ uint64_t splitmix64_amostra_q4(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// @llmdoc Converte `uint64_t` uniforme em `double` uniforme de 53 bits estritamente em `[0.0, 1.0)`.
__device__ __forceinline__ double u64_para_uniform01_f64_q4(uint64_t r) {
    return double(r >> 11) * (1.0 / 9007199254740992.0);
}

// @llmdoc Peso exponencial não-normalizado `exp((z - max_z) * inv_temp)` em FP64 para logits finitos (`-Inf` -> `0.0`).
__device__ __forceinline__ double calcular_peso_softmax_f64_q4(float z, float max_z, float inv_temp) {
    if (!isfinite(z) || !isfinite(max_z)) {
        return 0.0;
    }
    const double arg = double(z - max_z) * double(inv_temp);
    if (arg >= 0.0) return 1.0;
    if (arg < -700.0) return 0.0;
    return exp(arg);
}

// @llmdoc Testa filtro `min_p` preservando sempre o máximo finito global (`z >= max_z`).
__device__ __forceinline__ bool passa_min_p_f64_q4(double w, float z, float max_z, float min_p) {
    if (min_p <= 0.0f) return true;
    if (z >= max_z) return true;
    return w >= double(min_p);
}

// 10c. `lm_head` BF16 MFMA CDNA4 `16×16×32` para `1 <= L <= 32` (`M_TILES in {1, 2}`, `Grid = n_blks <= 256`,
//      `Block = 1024`, `Occ=1`, `40/48 KiB <= 160 KiB` LDS XOR-swizzled `0` conflito, 0 spill): lê `w_lm` BF16
//      1 única vez com `carregar_u4_nt`, grava `logits_out_bf16[l, v]` coalescido em L2/MALL e propaga estritamente
//      `NaN` em `max_vals_out[l, bid]` (D-R32-1).
// @llmdoc `lm_head` denso CDNA4 `16×16×32_bf16` (`2x` throughput sobre `16×16×16`): `<1u>` para `1 <= L <= 16`
//         (`B=1..4` MTP3 e DFlash2 `B=1..2 T=8`) e `<2u>` para `17 <= L <= 32` (`B=5..8`), `carregar_u4_nt` em `w_lm`,
//         `<= 128` VGPRs, `0` AGPR, `0` spill e `0 ds_bpermute`.
template <uint32_t M_TILES>
__global__ __launch_bounds__(1024, 1) void kernel_q4_lm_head_logits_mfma_bf16(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ w_lm,
    uint16_t* __restrict__ logits_out_bf16,
    float* __restrict__ max_vals_out,
    uint32_t L,
    uint32_t V,
    uint32_t n_blks
) {
    static_assert(M_TILES == 1u || M_TILES == 2u, "M_TILES must be 1 (L<=16) or 2 (L<=32)");
    constexpr uint32_t L_MAX = M_TILES * 16u;
    constexpr uint32_t GRP_NT = (M_TILES == 1u) ? 4u : 2u;

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR)
    const uint32_t lane = tid & 63u;    // 0..63
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15
    const uint32_t off16_7 = off16 & 7u;

    alignas(16) __shared__ uint4 lds_x[2][L_MAX][16];
    alignas(16) __shared__ union {
        uint4 w[16][16][8];
        float red_v[16][L_MAX];
    } lds;

    float best_v[M_TILES][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            best_v[mt][reg] = -INFINITY;
        }
    }

    const uint32_t n_tiles_tot = (V + 15u) >> 4;
    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles_tot) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles_tot) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t max_wave_tiles = (cta_n_tiles + 15u) >> 4;
    const uint32_t n_grps = (max_wave_tiles + GRP_NT - 1u) / GRP_NT;

    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave + 1u)) / 16u;

    const uint32_t w_r_sub = lane >> 3;  // 0..7
    const uint32_t w_c_u4 = lane & 7u;   // 0..7
    const uint32_t w_c_sw = w_c_u4 ^ w_r_sub;

    auto carregar_tile_w64 = [&](uint32_t tile_id, uint32_t k_off, uint4 (&dst)[2]) {
        const uint32_t v_tile_base = tile_id * 16u;
        #pragma unroll
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            const uint32_t v_row = v_tile_base + ri * 8u + w_r_sub;
            dst[ri] = (tile_id < w_tile_fim && v_row < V)
                ? carregar_u4_nt(reinterpret_cast<const uint4*>(w_lm + uint64_t(v_row) * 2048u + k_off) + w_c_u4)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto carregar_lds_x = [&](uint32_t buf_idx, uint32_t k_base) {
        if (tid < L_MAX * 16u) {
            const uint32_t l = tid >> 4;
            const uint32_t x_col_u4 = tid & 15u;
            lds_x[buf_idx][l][x_col_u4 ^ (l & 7u)] = (l < L)
                ? reinterpret_cast<const uint4*>(mixed + uint64_t(l) * 2048u + k_base)[x_col_u4]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    #pragma unroll 1
    for (uint32_t grp_idx = 0u; grp_idx < n_grps; ++grp_idx) {
        if (grp_idx > 0u) __syncthreads();

        F32x4 acc[GRP_NT][M_TILES];
        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                acc[nt][mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        const uint32_t tile_grp_base = w_tile_ini + grp_idx * GRP_NT;

        uint4 reg_w[2];
        carregar_lds_x(0u, 0u);
        carregar_tile_w64(tile_grp_base, 0u, reg_w);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < 16u; ++kt) {
            const uint32_t cur_x = kt & 1u;
            const uint32_t nxt_x = cur_x ^ 1u;
            const uint32_t k_base = kt * 128u;
            if (kt + 1u < 16u) {
                carregar_lds_x(nxt_x, k_base + 128u);
            }

            #pragma unroll
            for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
                #pragma unroll
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    #pragma unroll
                    for (uint32_t ri = 0u; ri < 2u; ++ri) {
                        lds.w[wave][ri * 8u + w_r_sub][w_c_sw] = reg_w[ri];
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    __builtin_amdgcn_wave_barrier();

                    if (kh == 0u) {
                        carregar_tile_w64(tile_grp_base + nt, k_base + 64u, reg_w);
                    } else if (nt + 1u < GRP_NT) {
                        carregar_tile_w64(tile_grp_base + nt + 1u, k_base, reg_w);
                    } else if (kt + 1u < 16u) {
                        carregar_tile_w64(tile_grp_base, k_base + 128u, reg_w);
                    }

                    #pragma unroll
                    for (uint32_t mk = 0u; mk < 2u; ++mk) {
                        const uint32_t w_col = (mk << 2) + grupo;
                        const uint32_t x_col = (kh << 3) + w_col;
                        const uint4 b_w = lds.w[wave][off16][w_col ^ off16_7];
                        #pragma unroll
                        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                            const uint4 a_x = lds_x[cur_x][(mt << 4) + off16][x_col ^ off16_7];
                            acc[nt][mt] = mfma_f32_16x16x32_bf16_cdna4(a_x, b_w, acc[nt][mt]);
                        }
                    }
                    if (!(nt + 1u == GRP_NT && kh == 1u)) {
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        __builtin_amdgcn_wave_barrier();
                    }
                }
            }
            if (kt + 1u < 16u) __syncthreads();
        }

        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            const uint32_t tile_id = tile_grp_base + nt;
            const uint32_t v_id = tile_id * 16u + off16;
            if (tile_id < w_tile_fim && v_id < V) {
                #pragma unroll
                for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                        if (l < L) {
                            uint16_t bits = f32_para_bf16_rne(acc[nt][mt][reg]);
                            if (bits == 0x8000u) bits = 0x0000u;
                            logits_out_bf16[uint64_t(l) * uint64_t(V) + uint64_t(v_id)] = bits;
                            const float val = bf16_para_f32(bits);
                            best_v[mt][reg] = fmax_propagar_nan_f32(best_v[mt][reg], val);
                        }
                    }
                }
            }
        }
    }

    __syncthreads();

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (mt << 4) + (grupo << 2) + reg;
            if (l < L) {
                const float bv = reduzir_max_subwave16_prop_nan(best_v[mt][reg]);
                if (off16 == 0u) {
                    lds.red_v[wave][l] = bv;
                }
            }
        }
    }
    __syncthreads();

    if (tid < L) {
        float mv = lds.red_v[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            mv = fmax_propagar_nan_f32(mv, lds.red_v[w][tid]);
        }
        max_vals_out[uint64_t(tid) * n_blks + bid] = mv;
    }
}

// 10d. Amostragem + Verificação Especulativa Exata Leviathan (`δ = 0`) por linha para Lote `B = 1..8`
//      (`Grid = 4 * B`, `Block = 1024`, ~20,6 KiB LDS `<= 32 KiB`, 0 spill, `0 ds_bpermute`, 100% CUDAGraph-safe).
//      Suporta lotes mistos (vagas greedy + `temp > 0` + vagas dummy), `top_k -> min_p -> top_p` exatos via
//      histograma duplo 16-bit BF16 em LDS (`5.120` bins) + cargas `uint4` (8 BF16/load) + prefix-max FP64
//      estritamente monotônico com partição contígua `[s_pref, next_pref)`, sem corrida ULP, sem cancelamento
//      catastrófico residual, desempate por menor índice `v` na fronteira e fail-loud estrito D-R32-1 (`-1`).
// @llmdoc Prefix-max inclusivo exato em FP64 sobre 1024 threads (`0 ds_bpermute`): garante monotonicidade
//         bit-exata IEEE-754 `lds_w[0] <= lds_w[1] <= ... <= lds_w[1023]` sem inversões de ULP.
__device__ __forceinline__ void prefix_max_inclusivo_cta1024_f64_q4(
    double* lds_w,
    double* lds_wave_w,
    double val,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane
) {
    __syncthreads();
    lds_w[tid] = val;
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (uint32_t d = 1u; d < 64u; d <<= 1) {
        const double v = (lane >= d) ? fmax(lds_w[tid], lds_w[tid - d]) : lds_w[tid];
        __builtin_amdgcn_wave_barrier();
        lds_w[tid] = v;
        __builtin_amdgcn_wave_barrier();
    }
    if (lane == 63u) lds_wave_w[wave] = lds_w[tid];
    __syncthreads();

    if (tid == 0u) {
        double mx = 0.0;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const double mw = lds_wave_w[w];
            lds_wave_w[w] = mx;
            mx = fmax(mx, mw);
        }
    }
    __syncthreads();

    lds_w[tid] = fmax(lds_w[tid], lds_wave_w[wave]);
    __syncthreads();
}

// @llmdoc Converte limiar `z_val` FP32 para código ordinal BF16 seguro (nunca `NaN`/`+Inf`), para o fast-path `top_k`.
__device__ __forceinline__ uint32_t z_cut_para_ord_q4(float z_val) {
    if (!isfinite(z_val)) {
        return (z_val < 0.0f) ? 0u : (kOrdBf16PosInf - 1u);
    }
    const uint32_t ord = bf16_para_ord_seguro_q4(f32_para_bf16_rne(z_val));
    return (ord >= kOrdBf16PosInf) ? (kOrdBf16PosInf - 1u) : ord;
}

// @llmdoc Ordenação bitônica paralela descendente em 1 wave (`tid < 64`, 0 `__syncthreads()`, 0 `ds_bpermute`, `P in {64,128}`).
__device__ __forceinline__ void ordenar_cand_bitonico_desc_wave64_q4(
    uint64_t* __restrict__ cand,
    uint32_t n_cand,
    uint32_t lane
) {
    const uint32_t P = (n_cand <= 64u) ? 64u : 128u;
    if (lane < P && lane >= n_cand) cand[lane] = 0ULL;
    if ((lane + 64u) < P && (lane + 64u) >= n_cand) cand[lane + 64u] = 0ULL;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    const uint32_t half_P = P >> 1;
    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (lane < half_P) {
                const uint32_t low_mask = j - 1u;
                const uint32_t ix = ((lane & ~low_mask) << 1) | (lane & low_mask);
                const uint32_t iy = ix | j;
                const uint64_t a = cand[ix];
                const uint64_t b = cand[iy];
                const bool desc = ((ix & k) == 0u);
                if (desc ? (a < b) : (a > b)) {
                    cand[ix] = b;
                    cand[iy] = a;
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
        }
    }
}

// @llmdoc Ordenação bitônica paralela descendente in-place em LDS (`0 ds_bpermute`, `P in {128..2048}`) por `(ord DESC, v ASC)`.
__device__ __forceinline__ void ordenar_cand_bitonico_desc_cta1024_q4(
    uint64_t* __restrict__ cand,
    uint32_t n_cand,
    uint32_t tid
) {
    uint32_t P = 64u;
    while (P < n_cand && P < 2048u) P <<= 1;
    if (tid < P && tid >= n_cand) cand[tid] = 0ULL;
    if ((tid + 1024u) < P && (tid + 1024u) >= n_cand) cand[tid + 1024u] = 0ULL;
    __syncthreads();

    const uint32_t half_P = P >> 1;
    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < half_P) {
                const uint32_t low_mask = j - 1u;
                const uint32_t ix = ((tid & ~low_mask) << 1) | (tid & low_mask);
                const uint32_t iy = ix | j;
                const uint64_t a = cand[ix];
                const uint64_t b = cand[iy];
                const bool desc = ((ix & k) == 0u);
                if (desc ? (a < b) : (a > b)) {
                    cand[ix] = b;
                    cand[iy] = a;
                }
            }
            __syncthreads();
        }
    }
}

// @llmdoc Onda 3C-2 (Pré-filtro K3 Sharded 8× para Leviathan em lote `B >= 2`): `Grid = (8, 4*B)` (`256` CTAs em `B=8`,
//         1 por CU), `Block = 512`, `0 B` VRAM extra (reutiliza os primeiros `32,5 KiB` de `hist_bf16_scratch[g]`),
//         coleta candidatos `ord >= ord_cut` (até `512/shard` = `4.096` totais), detecta D-R32-1 (`NaN`/`+Inf`) e
//         simultaneamente conta as 7 bandas relativas `{1.0..26.0}` em 1 única varredura HBM3 (`<= 64 VGPRs`, `0` spill,
//         `0 ds_bpermute`, `0-ULP` bit-exato frente ao caminho 1-CTA).
constexpr uint32_t kQ4LevShards = 8u;
constexpr uint32_t kQ4LevShardCap = 512u;

__global__ __launch_bounds__(512, 2) void kernel_q4_leviathan_k3_prefiltro_sharded(
    const uint16_t* __restrict__ logits_bf16,
    const float* __restrict__ max_vals_blks,
    uint32_t* __restrict__ hist_bf16_scratch,
    const int32_t* __restrict__ slot_ids_i32,
    const uint32_t* __restrict__ params_lote_u32,
    uint32_t B,
    int32_t n_slots,
    uint32_t V,
    uint32_t n_blks
) {
    const uint32_t s_id = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (s_id >= kQ4LevShards || g >= B * 4u) return;

    const uint32_t b = g >> 2;
    const uint32_t l = g & 3u;
    const int32_t slot = slot_ids_i32[b];
    if (slot < 0 || slot >= n_slots) return;

    const uint32_t* params = params_lote_u32 + uint64_t(b) * 8u;
    const uint32_t modo_flags = params[0];
    const bool usar_temp = (modo_flags & 1u) != 0u;
    const bool usar_spec = (modo_flags & 2u) != 0u;
    if (!usar_temp || (!usar_spec && l > 0u)) return;

    const float inv_temp = __uint_as_float(params[1]);
    const float top_p = __uint_as_float(params[2]);
    const float min_p = __uint_as_float(params[3]);
    const uint32_t top_k_raw = params[4];
    const uint32_t top_k = (top_k_raw >= V) ? 0u : top_k_raw;
    if (top_k == 0u || top_k > 256u) return;
    if (!isfinite(inv_temp) || !(inv_temp > 0.0f) ||
        !isfinite(top_p) || !(top_p > 0.0f) || top_p > 1.0f ||
        !isfinite(min_p) || min_p < 0.0f || min_p >= 1.0f) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..7
    const uint32_t lane = tid & 63u;

    __shared__ float s_max_w[8];
    __shared__ uint64_t s_cand[kQ4LevShardCap];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_wave_b[9][8];  // 0..6 bandas, 7 nf, 8 ov

    float mv_loc = -INFINITY;
    const float* row_m = max_vals_blks + uint64_t(g) * n_blks;
    for (uint32_t k_b = tid; k_b < n_blks; k_b += 512u) {
        mv_loc = fmax_propagar_nan_f32(mv_loc, row_m[k_b]);
    }
    mv_loc = reduzir_max_wave64_prop_nan(mv_loc);
    if (lane == 0u) s_max_w[wave] = mv_loc;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    float max_z = s_max_w[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) {
        max_z = fmax_propagar_nan_f32(max_z, s_max_w[w]);
    }

    uint32_t* const q_scr = hist_bf16_scratch + uint64_t(g) * 65536u;
    if (!isfinite(max_z)) {
        if (tid == 0u) {
            q_scr[s_id] = 0u;
            q_scr[8u + s_id] = 1u;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 7u; ++bi) q_scr[16u + s_id * 7u + bi] = 0u;
        }
        return;
    }

    const float z_rel = max_z - 9.5f;
    const float z_cap = (max_z > 19.0f) ? fmaxf(max_z - 24.0f, 9.5f) : z_rel;
    const uint32_t ord_cut = z_cut_para_ord_q4(fminf(z_rel, z_cap));
    const uint32_t ord_b0 = z_cut_para_ord_q4(max_z - 1.0f);
    const uint32_t ord_b1 = z_cut_para_ord_q4(max_z - 2.5f);
    const uint32_t ord_b2 = z_cut_para_ord_q4(max_z - 4.5f);
    const uint32_t ord_b3 = z_cut_para_ord_q4(max_z - 7.0f);
    const uint32_t ord_b4 = z_cut_para_ord_q4(max_z - 11.0f);
    const uint32_t ord_b5 = z_cut_para_ord_q4(max_z - 17.0f);
    const uint32_t ord_b6 = z_cut_para_ord_q4(max_z - 26.0f);

    const uint32_t v_chunk = ((V + 63u) >> 6) << 3;  // múltiplo de 8 -> 16 B alinhado!
    const uint32_t v_ini = s_id * v_chunk;
    const uint32_t v_fim = (v_ini < V) ? ((v_ini + v_chunk < V) ? (v_ini + v_chunk) : V) : v_ini;
    const uint32_t v_len = v_fim - v_ini;

    uint32_t nf_loc = 0u;
    uint32_t ov_loc = 0u;
    uint32_t my_hits = 0u;
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u;

    auto inspecionar_s = [&](uint16_t bits, uint32_t v) {
        const uint32_t ord = bf16_para_ord_seguro_q4(bits);
        c0 += uint32_t(ord >= ord_b0);
        c1 += uint32_t(ord >= ord_b1);
        c2 += uint32_t(ord >= ord_b2);
        c3 += uint32_t(ord >= ord_b3);
        c4 += uint32_t(ord >= ord_b4);
        c5 += uint32_t(ord >= ord_b5);
        c6 += uint32_t(ord >= ord_b6);
        if (ord >= ord_cut) {
            if (ord >= kOrdBf16PosInf) {
                nf_loc = 1u;
            } else if (my_hits < 64u) {
                ++my_hits;
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kQ4LevShardCap) {
                    s_cand[pos] = (uint64_t(ord) << 32) | uint64_t(0xFFFFFFFFu - v);
                }
            } else {
                ov_loc = 1u;
            }
        }
    };

    const uint16_t* row_logits = logits_bf16 + uint64_t(g) * uint64_t(V) + v_ini;
    const uint32_t n_u4 = v_len >> 3;
    const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
    for (uint32_t idx = tid; idx < n_u4; idx += 512u) {
        const uint4 p = row_u4[idx];
        const uint32_t v0 = v_ini + (idx << 3);
        inspecionar_s(uint16_t(p.x & 0xFFFFu), v0 + 0u);
        inspecionar_s(uint16_t(p.x >> 16),      v0 + 1u);
        inspecionar_s(uint16_t(p.y & 0xFFFFu), v0 + 2u);
        inspecionar_s(uint16_t(p.y >> 16),      v0 + 3u);
        inspecionar_s(uint16_t(p.z & 0xFFFFu), v0 + 4u);
        inspecionar_s(uint16_t(p.z >> 16),      v0 + 5u);
        inspecionar_s(uint16_t(p.w & 0xFFFFu), v0 + 6u);
        inspecionar_s(uint16_t(p.w >> 16),      v0 + 7u);
    }
    const uint32_t tail_off = (n_u4 << 3) + tid;
    if (tail_off < v_len) {
        inspecionar_s(row_logits[tail_off], v_ini + tail_off);
    }

    const uint32_t w0 = varredura_inclusiva_wave64_u32(c0, lane);
    const uint32_t w1 = varredura_inclusiva_wave64_u32(c1, lane);
    const uint32_t w2 = varredura_inclusiva_wave64_u32(c2, lane);
    const uint32_t w3 = varredura_inclusiva_wave64_u32(c3, lane);
    const uint32_t w4 = varredura_inclusiva_wave64_u32(c4, lane);
    const uint32_t w5 = varredura_inclusiva_wave64_u32(c5, lane);
    const uint32_t w6 = varredura_inclusiva_wave64_u32(c6, lane);
    const uint32_t wnf = varredura_inclusiva_wave64_u32(nf_loc, lane);
    const uint32_t wov = varredura_inclusiva_wave64_u32(ov_loc, lane);
    if (lane == 63u) {
        s_wave_b[0][wave] = w0;
        s_wave_b[1][wave] = w1;
        s_wave_b[2][wave] = w2;
        s_wave_b[3][wave] = w3;
        s_wave_b[4][wave] = w4;
        s_wave_b[5][wave] = w5;
        s_wave_b[6][wave] = w6;
        s_wave_b[7][wave] = wnf;
        s_wave_b[8][wave] = wov;
    }
    __syncthreads();

    uint32_t cnt = s_cnt;
    uint32_t nf_tot = 0u;
    uint32_t ov_tot = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        nf_tot += s_wave_b[7][w];
        ov_tot += s_wave_b[8][w];
    }
    const bool ok_cnt = (nf_tot == 0u && ov_tot == 0u && cnt <= kQ4LevShardCap);
    if (ok_cnt && tid < cnt) {
        uint64_t* const dst_cands = reinterpret_cast<uint64_t*>(q_scr + 128u) + uint64_t(s_id) * kQ4LevShardCap;
        dst_cands[tid] = s_cand[tid];
    }
    if (tid < 7u) {
        uint32_t acc = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) acc += s_wave_b[tid][w];
        q_scr[16u + s_id * 7u + tid] = acc;
    }
    if (tid == 0u) {
        q_scr[8u + s_id] = (nf_tot > 0u) ? 1u : 0u;
        q_scr[s_id] = ok_cnt ? cnt : 0xFFFFFFFFu;
    }
}

// @llmdoc Salto v26 ABI v15 + K3 fast-path `top_k` + Onda 3C-2 (`USA_PREFILTRO`): núcleo GPU de amostragem Leviathan
//         `δ = 0` e greedy misto para Mega-Grafo `B = 1..8`. Com `USA_PREFILTRO=true`, consome diretamente os candidatos
//         e bandas pré-filtrados em L2 pelos `8` shards de `kernel_q4_leviathan_k3_prefiltro_sharded` (0 varredura HBM3
//         no caminho quente e 0 varredura de 7 bandas em miss), preservando 100% de paridade bit-exata e D-R32-1.
template <bool USA_PREFILTRO = false>
__global__ __launch_bounds__(1024, 1) void kernel_q4_amostrar_leviathan_lote_linhas(
    const uint16_t* __restrict__ logits_bf16,
    const float* __restrict__ max_vals_blks,
    uint32_t* __restrict__ hist_bf16_scratch,
    const int64_t* __restrict__ ids_target_i64,
    const int32_t* __restrict__ slot_ids_i32,
    const uint32_t* __restrict__ params_lote_u32,
    int32_t* __restrict__ scratch_linhas_i32,
    uint32_t B,
    int32_t n_slots,
    uint32_t V,
    uint32_t n_blks
) {
    const uint32_t g = blockIdx.x;  // 0 .. 4*B - 1
    if (g >= B * 4u) return;
    const uint32_t b = g >> 2;
    const uint32_t l = g & 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..15
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;

    const int32_t slot = slot_ids_i32[b];
    if (slot < 0 || slot >= n_slots) {
        return;  // Vaga dummy/padding: consolidador preenche valores seguros sem tocar histograma.
    }

    const uint32_t* params = params_lote_u32 + uint64_t(b) * 8u;
    const uint32_t modo_flags = params[0];
    const bool usar_temp = (modo_flags & 1u) != 0u;
    const bool usar_spec = (modo_flags & 2u) != 0u;
    if (!usar_spec && l > 0u) {
        if (tid == 0u) {
            scratch_linhas_i32[b * 8u + l] = 0;
            scratch_linhas_i32[b * 8u + 4u + l] = 0;
        }
        return;
    }

    // Inicializa sentinela fail-loud antes de qualquer ramo (garante `-1` em replay de HIP Graph se 4b não casar).
    if (tid == 0u) {
        scratch_linhas_i32[b * 8u + l] = -1;
        scratch_linhas_i32[b * 8u + 4u + l] = -1;
    }

    const uint16_t* row_logits = logits_bf16 + uint64_t(g) * uint64_t(V);
    const bool pode_especular = usar_spec && (l < 3u);
    const int64_t dk64 = pode_especular ? ids_target_i64[b * 4u + l + 1u] : -1LL;
    const int32_t dk = (dk64 >= 0LL && dk64 < int64_t(V)) ? int32_t(dk64) : -1;

    alignas(16) __shared__ union {
        uint32_t hist[5120];
        double w[1024];
        struct {
            uint64_t cand[2048];
            double w_topk[256];
        } k3;
    } lds;
    __shared__ double lds_wave_w[16];
    __shared__ uint32_t lds_wave_c[2][16];
    __shared__ float lds_max_w[16];
    __shared__ uint32_t lds_g_ord[16];
    __shared__ int32_t lds_g_id[16];
    __shared__ struct {
        float max_z;
        uint32_t nao_finito_cnt;
        uint32_t cand_cnt;
        uint32_t c_tot;
        double w_tot;
        uint32_t ord_lim_km;
        uint32_t qtd_lim_km;
        double w_pos_km;
        uint32_t ord_corte;
        uint32_t qtd_corte;
        double w_final;
        uint32_t cnt_antes_dk;
        uint32_t precisa_amostrar;
        double u_samp;
        double u_tie;
        int32_t dk_excluir;
        uint32_t ord_dk_excluir;
        double w_res_tot;
        uint32_t ord_win;
        uint32_t rank_win;
    } st;

    // Caminho rápido para vaga greedy dentro de lote misto (cargas `uint4`, 0 histograma, 0 `ds_bpermute`,
    // paridade exata com `eh_melhor_topk_f32` / `torch.argmax`: `NaN=0xFFFFFFFF > +Inf=0xFF80 > finitos > -Inf`, menor `v`).
    if (!usar_temp) {
        uint32_t best_ord = 0u;
        int32_t best_id = -1;
        auto testar_greedy = [&](uint16_t bits, uint32_t v) {
            const uint32_t ord = bf16_para_ord_seguro_q4(bits);
            if (best_id < 0 || ord > best_ord || (ord == best_ord && int32_t(v) < best_id)) {
                best_ord = ord;
                best_id = int32_t(v);
            }
        };
        {
            const uint32_t n_u4 = V >> 3;
            const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
            for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
                const uint4 p = row_u4[idx];
                const uint32_t v0 = idx << 3;
                testar_greedy(uint16_t(p.x & 0xFFFFu), v0 + 0u);
                testar_greedy(uint16_t(p.x >> 16),      v0 + 1u);
                testar_greedy(uint16_t(p.y & 0xFFFFu), v0 + 2u);
                testar_greedy(uint16_t(p.y >> 16),      v0 + 3u);
                testar_greedy(uint16_t(p.z & 0xFFFFu), v0 + 4u);
                testar_greedy(uint16_t(p.z >> 16),      v0 + 5u);
                testar_greedy(uint16_t(p.w & 0xFFFFu), v0 + 6u);
                testar_greedy(uint16_t(p.w >> 16),      v0 + 7u);
            }
            const uint32_t tail_v = (n_u4 << 3) + tid;
            if (tail_v < V) {
                testar_greedy(row_logits[tail_v], tail_v);
            }
        }
        auto combinar_ord = [](uint32_t o2, int32_t i2, uint32_t& o1, int32_t& i1) {
            if (i2 >= 0 && (i1 < 0 || o2 > o1 || (o2 == o1 && i2 < i1))) {
                o1 = o2;
                i1 = i2;
            }
        };
        combinar_ord(dpp_mover_u32<kDppXor1>(best_ord), int32_t(dpp_mover_u32<kDppXor1>(uint32_t(best_id))), best_ord, best_id);
        combinar_ord(dpp_mover_u32<kDppXor2>(best_ord), int32_t(dpp_mover_u32<kDppXor2>(uint32_t(best_id))), best_ord, best_id);
        combinar_ord(dpp_mover_u32<kDppMeioEspelho>(best_ord), int32_t(dpp_mover_u32<kDppMeioEspelho>(uint32_t(best_id))), best_ord, best_id);
        combinar_ord(dpp_mover_u32<kDppEspelho>(best_ord), int32_t(dpp_mover_u32<kDppEspelho>(uint32_t(best_id))), best_ord, best_id);

        const uint32_t o_q0 = ler_lane_u32(best_ord, 0);
        const int32_t i_q0 = int32_t(ler_lane_u32(uint32_t(best_id), 0));
        const uint32_t o_q1 = ler_lane_u32(best_ord, 16);
        const int32_t i_q1 = int32_t(ler_lane_u32(uint32_t(best_id), 16));
        const uint32_t o_q2 = ler_lane_u32(best_ord, 32);
        const int32_t i_q2 = int32_t(ler_lane_u32(uint32_t(best_id), 32));
        const uint32_t o_q3 = ler_lane_u32(best_ord, 48);
        const int32_t i_q3 = int32_t(ler_lane_u32(uint32_t(best_id), 48));
        if (lane == 0u) {
            uint32_t ow = o_q0;
            int32_t iw = i_q0;
            combinar_ord(o_q1, i_q1, ow, iw);
            combinar_ord(o_q2, i_q2, ow, iw);
            combinar_ord(o_q3, i_q3, ow, iw);
            lds_g_ord[wave] = ow;
            lds_g_id[wave] = iw;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t ow = lds_g_ord[0];
            int32_t iw = lds_g_id[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 16u; ++w) {
                combinar_ord(lds_g_ord[w], lds_g_id[w], ow, iw);
            }
            if (iw < 0 || uint32_t(iw) >= V || ow >= kOrdBf16PosInf || ow <= kOrdBf16NegInf) {
                scratch_linhas_i32[b * 8u + l] = -1;
                scratch_linhas_i32[b * 8u + 4u + l] = -1;
            } else {
                scratch_linhas_i32[b * 8u + l] = iw;
                scratch_linhas_i32[b * 8u + 4u + l] = (pode_especular && dk == iw) ? 1 : 0;
            }
        }
        return;
    }

    // Validação estrita D-R32-1 dos parâmetros de amostragem (`inv_temp`, `top_p`, `min_p`), alinhada ao Flash (A2).
    const float inv_temp = __uint_as_float(params[1]);
    const float top_p = __uint_as_float(params[2]);
    const float min_p = __uint_as_float(params[3]);
    const uint32_t top_k_raw = params[4];
    const uint32_t top_k = (top_k_raw >= V) ? 0u : top_k_raw;

    if (!isfinite(inv_temp) || !(inv_temp > 0.0f) ||
        !isfinite(top_p) || !(top_p > 0.0f) || top_p > 1.0f ||
        !isfinite(min_p) || min_p < 0.0f || min_p >= 1.0f) {
        if (tid == 0u) {
            scratch_linhas_i32[b * 8u + l] = -1;
            scratch_linhas_i32[b * 8u + 4u + l] = -1;
        }
        return;
    }

    // 0a. Reduz `max_z` propagando NaN antes de decidir entre fast-path `top_k` em LDS e histograma completo.
    float mv_loc = -INFINITY;
    const float* row_m = max_vals_blks + uint64_t(g) * n_blks;
    for (uint32_t k_b = tid; k_b < n_blks; k_b += 1024u) {
        mv_loc = fmax_propagar_nan_f32(mv_loc, row_m[k_b]);
    }
    mv_loc = reduzir_max_wave64_prop_nan(mv_loc);
    if (lane == 0u) lds_max_w[wave] = mv_loc;
    __syncthreads();

    if (tid == 0u) {
        float mz = lds_max_w[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 16u; ++w) {
            mz = fmax_propagar_nan_f32(mz, lds_max_w[w]);
        }
        st.max_z = mz;
        st.nao_finito_cnt = 0u;
        st.cand_cnt = 0u;
    }
    __syncthreads();

    const float max_z = st.max_z;
    if (!isfinite(max_z)) {
        if (tid == 0u) {
            scratch_linhas_i32[b * 8u + l] = -1;
            scratch_linhas_i32[b * 8u + 4u + l] = -1;
        }
        return;
    }

    // 0b. K3-v4 Fast-path `top_k` exato (`0 < top_k <= 256`, δ = 0, 0 escrita/leitura em `hist[]` global, 0 Passada 4b):
    //     Passada 1 ultra-enxuta (0 contadores extras, ~44 µs): usa corte adaptativo calibrado nas linhas reais do Qwen4
    //     (`max_z in [14.38..33.75]`, `z_20 ~ [9.8..13.7]`; `z_cap = 9.5f` quando `max_z > 19.0f`) aproveitando `cand[2048]`
    //     em LDS e mantendo validação D-R32-1 completa em todos os `V` logits. Apenas no caso raro de erro
    //     (`n_cand < top_k || n_cand > 2048`), executa 1 varredura L2 com 7 bandas relativas `{1.0..26.0}` + bisseção
    //     antes de cair no histograma completo.
    if (top_k > 0u && top_k <= 256u) {
        const float z_rel = max_z - 9.5f;
        const float z_cap = (max_z > 19.0f) ? fmaxf(max_z - 24.0f, 9.5f) : z_rel;
        const uint32_t ord_cut = z_cut_para_ord_q4(fminf(z_rel, z_cap));

        uint32_t n_cand = 0u;
        bool tem_bandas_pref = false;
        uint32_t tb_pref[7] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};

        if constexpr (USA_PREFILTRO) {
            const uint32_t* const q_scr = hist_bf16_scratch + uint64_t(g) * 65536u;
            const uint64_t* const q_cands = reinterpret_cast<const uint64_t*>(q_scr + 128u);
            __shared__ uint32_t s_pf_cnt[8];
            __shared__ uint32_t s_pf_off[8];
            __shared__ uint32_t s_pf_tb[7];
            __shared__ uint32_t s_pf_meta[3];  // [0]=nf_tot, [1]=ov_flag, [2]=total
            if (tid < 8u) s_pf_cnt[tid] = q_scr[tid];
            if (tid == 0u) {
                uint32_t nf_tot = 0u;
                uint32_t ov_flag = 0u;
                uint32_t acc = 0u;
                #pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) {
                    nf_tot += q_scr[8u + s];
                    const uint32_t c_s = q_scr[s];
                    s_pf_off[s] = acc;
                    if (c_s == 0xFFFFFFFFu) {
                        ov_flag = 1u;
                    } else {
                        acc += c_s;
                    }
                }
                #pragma unroll
                for (uint32_t bi = 0u; bi < 7u; ++bi) {
                    uint32_t b_sum = 0u;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 8u; ++s) b_sum += q_scr[16u + s * 7u + bi];
                    s_pf_tb[bi] = b_sum;
                }
                s_pf_meta[0] = nf_tot;
                s_pf_meta[1] = ov_flag;
                s_pf_meta[2] = acc;
                st.cand_cnt = 0u;
            }
            __syncthreads();

            if (s_pf_meta[0] > 0u) {
                if (tid == 0u) {
                    scratch_linhas_i32[b * 8u + l] = -1;
                    scratch_linhas_i32[b * 8u + 4u + l] = -1;
                }
                return;
            }
            tem_bandas_pref = true;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 7u; ++bi) tb_pref[bi] = s_pf_tb[bi];

            const uint32_t ov_pf = s_pf_meta[1];
            const uint32_t tot_pf = s_pf_meta[2];
            if (ov_pf == 0u && tot_pf >= top_k && tot_pf <= 2048u) {
                // Fast-path 100% L2: copia `tot_pf` pares já filtrados pelos 8 shards (0 leitura HBM3!).
                for (uint32_t idx_c = tid; idx_c < tot_pf; idx_c += 1024u) {
                    uint32_t s_hit = 0u;
                    #pragma unroll
                    for (uint32_t s = 1u; s < 8u; ++s) {
                        if (idx_c >= s_pf_off[s]) s_hit = s;
                    }
                    const uint32_t loc = idx_c - s_pf_off[s_hit];
                    lds.k3.cand[idx_c] = q_cands[uint64_t(s_hit) * kQ4LevShardCap + loc];
                }
                __syncthreads();
                n_cand = tot_pf;
            } else if (ov_pf == 0u && tot_pf > 2048u) {
                // Ainda 100% L2: `2049..4096` candidatos já estão em `q_cands`, refina o corte por `tb_pref` sem reler HBM3!
                const uint32_t ob_p[7] = {
                    z_cut_para_ord_q4(max_z - 1.0f), z_cut_para_ord_q4(max_z - 2.5f),
                    z_cut_para_ord_q4(max_z - 4.5f), z_cut_para_ord_q4(max_z - 7.0f),
                    z_cut_para_ord_q4(max_z - 11.0f), z_cut_para_ord_q4(max_z - 17.0f),
                    z_cut_para_ord_q4(max_z - 26.0f),
                };
                uint32_t ord_ref = kOrdBf16Nan;
                #pragma unroll
                for (uint32_t bi = 0u; bi < 7u; ++bi) {
                    if (tb_pref[bi] >= top_k && tb_pref[bi] <= 2048u && ob_p[bi] >= ord_cut) {
                        ord_ref = ob_p[bi];
                        break;
                    }
                }
                if (ord_ref != kOrdBf16Nan) {
                    for (uint32_t idx_c = tid; idx_c < tot_pf; idx_c += 1024u) {
                        uint32_t s_hit = 0u;
                        #pragma unroll
                        for (uint32_t s = 1u; s < 8u; ++s) {
                            if (idx_c >= s_pf_off[s]) s_hit = s;
                        }
                        const uint32_t loc = idx_c - s_pf_off[s_hit];
                        const uint64_t pair = q_cands[uint64_t(s_hit) * kQ4LevShardCap + loc];
                        if (uint32_t(pair >> 32) >= ord_ref) {
                            const uint32_t pos = atomicAdd(&st.cand_cnt, 1u);
                            if (pos < 2048u) lds.k3.cand[pos] = pair;
                        }
                    }
                    __syncthreads();
                    n_cand = st.cand_cnt;
                } else {
                    n_cand = 2049u;
                }
            } else {
                n_cand = (ov_pf != 0u) ? 2049u : tot_pf;
            }
        } else {
            uint32_t nao_finito_k3 = 0u;
            uint32_t overflow_k3 = 0u;
            uint32_t my_hits = 0u;

            auto inspecionar_k3 = [&](uint16_t bits, uint32_t v) {
                const uint32_t ord = bf16_para_ord_seguro_q4(bits);
                if (ord >= ord_cut) {
                    if (ord >= kOrdBf16PosInf) {
                        nao_finito_k3 = 1u;
                    } else if (my_hits < 64u) {
                        ++my_hits;
                        const uint32_t pos = atomicAdd(&st.cand_cnt, 1u);
                        if (pos < 2048u) {
                            lds.k3.cand[pos] = (uint64_t(ord) << 32) | uint64_t(0xFFFFFFFFu - v);
                        }
                    } else {
                        overflow_k3 = 1u;
                    }
                }
            };

            {
                const uint32_t n_u4 = V >> 3;
                const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
                for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
                    const uint4 p = row_u4[idx];
                    const uint32_t v0 = idx << 3;
                    inspecionar_k3(uint16_t(p.x & 0xFFFFu), v0 + 0u);
                    inspecionar_k3(uint16_t(p.x >> 16),      v0 + 1u);
                    inspecionar_k3(uint16_t(p.y & 0xFFFFu), v0 + 2u);
                    inspecionar_k3(uint16_t(p.y >> 16),      v0 + 3u);
                    inspecionar_k3(uint16_t(p.z & 0xFFFFu), v0 + 4u);
                    inspecionar_k3(uint16_t(p.z >> 16),      v0 + 5u);
                    inspecionar_k3(uint16_t(p.w & 0xFFFFu), v0 + 6u);
                    inspecionar_k3(uint16_t(p.w >> 16),      v0 + 7u);
                }
                const uint32_t tail_v = (n_u4 << 3) + tid;
                if (tail_v < V) {
                    inspecionar_k3(row_logits[tail_v], tail_v);
                }
            }

            const uint32_t nf_w_k3 = varredura_inclusiva_wave64_u32(nao_finito_k3, lane);
            const uint32_t ov_w_k3 = varredura_inclusiva_wave64_u32(overflow_k3, lane);
            if (lane == 63u) {
                lds_wave_c[0][wave] = nf_w_k3;
                lds_wave_c[1][wave] = ov_w_k3;
            }
            __syncthreads();

            if (tid == 0u) {
                uint32_t nf_tot = 0u;
                uint32_t ov_tot = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    nf_tot += lds_wave_c[0][w];
                    ov_tot += lds_wave_c[1][w];
                }
                st.nao_finito_cnt = nf_tot;
                if (ov_tot > 0u) st.cand_cnt = 2049u;
            }
            __syncthreads();

            if (st.nao_finito_cnt > 0u) {
                if (tid == 0u) {
                    scratch_linhas_i32[b * 8u + l] = -1;
                    scratch_linhas_i32[b * 8u + 4u + l] = -1;
                }
                return;
            }
            n_cand = st.cand_cnt;
        }

        if (n_cand < top_k || n_cand > 2048u) {
            const uint32_t ord_b0 = z_cut_para_ord_q4(max_z - 1.0f);
            const uint32_t ord_b1 = z_cut_para_ord_q4(max_z - 2.5f);
            const uint32_t ord_b2 = z_cut_para_ord_q4(max_z - 4.5f);
            const uint32_t ord_b3 = z_cut_para_ord_q4(max_z - 7.0f);
            const uint32_t ord_b4 = z_cut_para_ord_q4(max_z - 11.0f);
            const uint32_t ord_b5 = z_cut_para_ord_q4(max_z - 17.0f);
            const uint32_t ord_b6 = z_cut_para_ord_q4(max_z - 26.0f);
            if (!tem_bandas_pref) {
                uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u;
                auto contar_bandas = [&](uint16_t bits) {
                    const uint32_t ord = bf16_para_ord_seguro_q4(bits);
                    c0 += uint32_t(ord >= ord_b0);
                    c1 += uint32_t(ord >= ord_b1);
                    c2 += uint32_t(ord >= ord_b2);
                    c3 += uint32_t(ord >= ord_b3);
                    c4 += uint32_t(ord >= ord_b4);
                    c5 += uint32_t(ord >= ord_b5);
                    c6 += uint32_t(ord >= ord_b6);
                };
                {
                    const uint32_t n_u4 = V >> 3;
                    const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
                    for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
                        const uint4 p = row_u4[idx];
                        contar_bandas(uint16_t(p.x & 0xFFFFu));
                        contar_bandas(uint16_t(p.x >> 16));
                        contar_bandas(uint16_t(p.y & 0xFFFFu));
                        contar_bandas(uint16_t(p.y >> 16));
                        contar_bandas(uint16_t(p.z & 0xFFFFu));
                        contar_bandas(uint16_t(p.z >> 16));
                        contar_bandas(uint16_t(p.w & 0xFFFFu));
                        contar_bandas(uint16_t(p.w >> 16));
                    }
                    const uint32_t tail_v = (n_u4 << 3) + tid;
                    if (tail_v < V) contar_bandas(row_logits[tail_v]);
                }
                const uint32_t w0 = varredura_inclusiva_wave64_u32(c0, lane);
                const uint32_t w1 = varredura_inclusiva_wave64_u32(c1, lane);
                const uint32_t w2 = varredura_inclusiva_wave64_u32(c2, lane);
                const uint32_t w3 = varredura_inclusiva_wave64_u32(c3, lane);
                const uint32_t w4 = varredura_inclusiva_wave64_u32(c4, lane);
                const uint32_t w5 = varredura_inclusiva_wave64_u32(c5, lane);
                const uint32_t w6 = varredura_inclusiva_wave64_u32(c6, lane);
                if (lane == 63u) {
                    lds.hist[0u * 16u + wave] = w0;
                    lds.hist[1u * 16u + wave] = w1;
                    lds.hist[2u * 16u + wave] = w2;
                    lds.hist[3u * 16u + wave] = w3;
                    lds.hist[4u * 16u + wave] = w4;
                    lds.hist[5u * 16u + wave] = w5;
                    lds.hist[6u * 16u + wave] = w6;
                }
                __syncthreads();
            }

            if (tid == 0u) {
                uint32_t tb[7];
                if (tem_bandas_pref) {
                    #pragma unroll
                    for (uint32_t bi = 0u; bi < 7u; ++bi) tb[bi] = tb_pref[bi];
                } else {
                    #pragma unroll
                    for (uint32_t bi = 0u; bi < 7u; ++bi) {
                        uint32_t acc_b = 0u;
                        #pragma unroll
                        for (uint32_t w = 0u; w < 16u; ++w) acc_b += lds.hist[bi * 16u + w];
                        tb[bi] = acc_b;
                    }
                }
                const uint32_t ob[7] = {ord_b0, ord_b1, ord_b2, ord_b3, ord_b4, ord_b5, ord_b6};
                uint32_t escolha = kOrdBf16Nan;
                #pragma unroll
                for (uint32_t bi = 0u; bi < 7u; ++bi) {
                    if (tb[bi] >= top_k && tb[bi] <= 2048u) {
                        escolha = ob[bi];
                        break;
                    }
                }
                if (escolha == kOrdBf16Nan) {
                    if (tb[0] > 2048u) {
                        escolha = z_cut_para_ord_q4(max_z - 0.4f);
                    } else {
                        #pragma unroll
                        for (uint32_t bi = 0u; bi < 6u; ++bi) {
                            if (tb[bi] < top_k && tb[bi + 1u] > 2048u) {
                                escolha = (ob[bi] + ob[bi + 1u]) >> 1;
                                break;
                            }
                        }
                    }
                }
                lds_wave_c[0][0] = escolha;
                st.cand_cnt = 0u;
            }
            __syncthreads();

            const uint32_t ord_retry = lds_wave_c[0][0];
            if (ord_retry != kOrdBf16Nan) {
                uint32_t ov_r = 0u;
                uint32_t hits_r = 0u;
                auto coletar_retry = [&](uint16_t bits, uint32_t v) {
                    const uint32_t ord = bf16_para_ord_seguro_q4(bits);
                    if (ord >= ord_retry) {
                        if (hits_r < 64u) {
                            ++hits_r;
                            const uint32_t pos = atomicAdd(&st.cand_cnt, 1u);
                            if (pos < 2048u) {
                                lds.k3.cand[pos] = (uint64_t(ord) << 32) | uint64_t(0xFFFFFFFFu - v);
                            }
                        } else {
                            ov_r = 1u;
                        }
                    }
                };
                {
                    const uint32_t n_u4 = V >> 3;
                    const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
                    for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
                        const uint4 p = row_u4[idx];
                        const uint32_t v0 = idx << 3;
                        coletar_retry(uint16_t(p.x & 0xFFFFu), v0 + 0u);
                        coletar_retry(uint16_t(p.x >> 16),      v0 + 1u);
                        coletar_retry(uint16_t(p.y & 0xFFFFu), v0 + 2u);
                        coletar_retry(uint16_t(p.y >> 16),      v0 + 3u);
                        coletar_retry(uint16_t(p.z & 0xFFFFu), v0 + 4u);
                        coletar_retry(uint16_t(p.z >> 16),      v0 + 5u);
                        coletar_retry(uint16_t(p.w & 0xFFFFu), v0 + 6u);
                        coletar_retry(uint16_t(p.w >> 16),      v0 + 7u);
                    }
                    const uint32_t tail_v = (n_u4 << 3) + tid;
                    if (tail_v < V) coletar_retry(row_logits[tail_v], tail_v);
                }
                const uint32_t ov_rw = varredura_inclusiva_wave64_u32(ov_r, lane);
                if (lane == 63u) lds_wave_c[1][wave] = ov_rw;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t ov_rtot = 0u;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 16u; ++w) ov_rtot += lds_wave_c[1][w];
                    if (ov_rtot > 0u) st.cand_cnt = 2049u;
                }
                __syncthreads();
                n_cand = st.cand_cnt;
            }
        }

        if (n_cand >= top_k && n_cand <= 2048u) {
            if (n_cand <= 128u && top_k <= 64u) {
                if (wave > 0u) return;
                ordenar_cand_bitonico_desc_wave64_q4(lds.k3.cand, n_cand, lane);
                if (lane < top_k) {
                    const uint32_t ord_t = uint32_t(lds.k3.cand[lane] >> 32);
                    lds.k3.w_topk[lane] = calcular_peso_softmax_f64_q4(ord_para_f32_q4(ord_t), max_z, inv_temp);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();
            } else {
                ordenar_cand_bitonico_desc_cta1024_q4(lds.k3.cand, n_cand, tid);
                if (tid < top_k) {
                    const uint32_t ord_t = uint32_t(lds.k3.cand[tid] >> 32);
                    lds.k3.w_topk[tid] = calcular_peso_softmax_f64_q4(ord_para_f32_q4(ord_t), max_z, inv_temp);
                }
                __syncthreads();
            }

            if (tid == 0u) {
                uint32_t n_km = 0u;
                double w_pos_km = 0.0;
                {
                    uint32_t i = 0u;
                    while (i < top_k) {
                        const uint32_t ord = uint32_t(lds.k3.cand[i] >> 32);
                        uint32_t j = i + 1u;
                        while (j < top_k && uint32_t(lds.k3.cand[j] >> 32) == ord) ++j;
                        const uint32_t c = j - i;
                        const float z = ord_para_f32_q4(ord);
                        const double w = lds.k3.w_topk[i];
                        if (!passa_min_p_f64_q4(w, z, max_z, min_p)) break;
                        w_pos_km += double(c) * w;
                        n_km = j;
                        i = j;
                    }
                }
                if (n_km == 0u || !(w_pos_km > 0.0) || !isfinite(w_pos_km)) {
                    scratch_linhas_i32[b * 8u + l] = -1;
                    scratch_linhas_i32[b * 8u + 4u + l] = -1;
                } else {
                    uint32_t n_final = n_km;
                    double w_final = w_pos_km;
                    if (top_p > 0.0f && top_p < 1.0f) {
                        const double alvo_w = double(top_p) * w_pos_km;
                        if (alvo_w < w_pos_km) {
                            double acc_w = 0.0;
                            uint32_t ult_end = 0u;
                            double ult_w_fim = 0.0;
                            bool achou = false;
                            uint32_t i = 0u;
                            while (i < n_km) {
                                const uint32_t ord = uint32_t(lds.k3.cand[i] >> 32);
                                uint32_t j = i + 1u;
                                while (j < n_km && uint32_t(lds.k3.cand[j] >> 32) == ord) ++j;
                                const uint32_t c = j - i;
                                const double w = lds.k3.w_topk[i];
                                if (w > 0.0) {
                                    const double bw = double(c) * w;
                                    ult_end = j;
                                    ult_w_fim = acc_w + bw;
                                    if (ult_w_fim > alvo_w) {
                                        const double diff = alvo_w - acc_w;
                                        uint32_t m = (diff >= 0.0) ? (uint32_t(floor(diff / w)) + 1u) : 1u;
                                        if (m > c) m = c;
                                        while (m > 1u && acc_w + double(m - 1u) * w > alvo_w) --m;
                                        while (m < c && acc_w + double(m) * w <= alvo_w) ++m;
                                        n_final = i + m;
                                        w_final = acc_w + double(m) * w;
                                        achou = true;
                                        break;
                                    }
                                    acc_w = ult_w_fim;
                                }
                                i = j;
                            }
                            if (!achou && ult_end > 0u) {
                                n_final = ult_end;
                                w_final = ult_w_fim;
                            }
                        }
                    }

                    if (n_final == 0u || !(w_final > 0.0) || !isfinite(w_final)) {
                        scratch_linhas_i32[b * 8u + l] = -1;
                        scratch_linhas_i32[b * 8u + 4u + l] = -1;
                    } else {
                        bool dk_valido = false;
                        double w_dk = 0.0;
                        if (pode_especular && dk >= 0) {
                            for (uint32_t i = 0u; i < n_final; ++i) {
                                const uint32_t v_i = 0xFFFFFFFFu - uint32_t(lds.k3.cand[i] & 0xFFFFFFFFu);
                                if (int32_t(v_i) == dk) {
                                    const double w_i = lds.k3.w_topk[i];
                                    if (w_i > 0.0) {
                                        dk_valido = true;
                                        w_dk = w_i;
                                    }
                                    break;
                                }
                            }
                        }

                        const uint64_t seed64 = uint64_t(params[5]) | (uint64_t(params[6]) << 32);
                        const uint64_t r0 = splitmix64_amostra_q4(seed64 ^ (uint64_t(l + 1u) * 0x9e3779b97f4a7c15ULL));
                        const uint64_t r1 = splitmix64_amostra_q4(r0);
                        const uint64_t r2 = splitmix64_amostra_q4(r1);
                        const double u_acc = u64_para_uniform01_f64_q4(r0);
                        const double u_samp = u64_para_uniform01_f64_q4(r1);
                        const double u_tie = u64_para_uniform01_f64_q4(r2);

                        if (pode_especular && dk >= 0 && dk_valido && (u_acc * w_final < w_dk)) {
                            scratch_linhas_i32[b * 8u + l] = dk;
                            scratch_linhas_i32[b * 8u + 4u + l] = 1;
                        } else {
                            const int32_t dk_excluir = (pode_especular && dk_valido) ? dk : -1;
                            double w_res_tot = 0.0;
                            {
                                uint32_t i = 0u;
                                while (i < n_final) {
                                    const uint32_t ord = uint32_t(lds.k3.cand[i] >> 32);
                                    uint32_t j = i;
                                    uint32_t c_eff = 0u;
                                    while (j < n_final && uint32_t(lds.k3.cand[j] >> 32) == ord) {
                                        const uint32_t v_j = 0xFFFFFFFFu - uint32_t(lds.k3.cand[j] & 0xFFFFFFFFu);
                                        if (int32_t(v_j) != dk_excluir) ++c_eff;
                                        ++j;
                                    }
                                    if (c_eff > 0u) {
                                        const double w = lds.k3.w_topk[i];
                                        if (w > 0.0) w_res_tot += double(c_eff) * w;
                                    }
                                    i = j;
                                }
                            }
                            if (!(w_res_tot > 0.0) || !isfinite(w_res_tot)) {
                                if (pode_especular && dk_excluir >= 0) {
                                    scratch_linhas_i32[b * 8u + l] = dk_excluir;
                                    scratch_linhas_i32[b * 8u + 4u + l] = 1;
                                } else {
                                    scratch_linhas_i32[b * 8u + l] = -1;
                                    scratch_linhas_i32[b * 8u + 4u + l] = -1;
                                }
                            } else {
                                const double alvo_raw = u_samp * w_res_tot;
                                const double alvo_cap = w_res_tot * 0.99999999999999988898;
                                const double alvo_res = (alvo_raw < w_res_tot) ? alvo_raw : ((alvo_cap < w_res_tot) ? alvo_cap : 0.0);
                                double acc = 0.0;
                                uint32_t win_i = 0u, win_j = 0u, win_ceff = 0u;
                                uint32_t ult_i = 0u, ult_j = 0u, ult_ceff = 0u;
                                bool achou_w = false;
                                uint32_t i = 0u;
                                while (i < n_final) {
                                    const uint32_t ord = uint32_t(lds.k3.cand[i] >> 32);
                                    uint32_t j = i;
                                    uint32_t c_eff = 0u;
                                    while (j < n_final && uint32_t(lds.k3.cand[j] >> 32) == ord) {
                                        const uint32_t v_j = 0xFFFFFFFFu - uint32_t(lds.k3.cand[j] & 0xFFFFFFFFu);
                                        if (int32_t(v_j) != dk_excluir) ++c_eff;
                                        ++j;
                                    }
                                    if (c_eff > 0u) {
                                        const double w = lds.k3.w_topk[i];
                                        if (w > 0.0) {
                                            ult_i = i;
                                            ult_j = j;
                                            ult_ceff = c_eff;
                                            const double cw = double(c_eff) * w;
                                            if (acc + cw > alvo_res) {
                                                win_i = i;
                                                win_j = j;
                                                win_ceff = c_eff;
                                                achou_w = true;
                                                break;
                                            }
                                            acc += cw;
                                        }
                                    }
                                    i = j;
                                }
                                if (!achou_w) {
                                    win_i = ult_i;
                                    win_j = ult_j;
                                    win_ceff = ult_ceff;
                                }
                                if (win_ceff > 0u) {
                                    uint32_t rk = uint32_t(floor(u_tie * double(win_ceff)));
                                    if (rk >= win_ceff) rk = win_ceff - 1u;
                                    uint32_t seen = 0u;
                                    for (uint32_t p = win_i; p < win_j; ++p) {
                                        const uint32_t v_p = 0xFFFFFFFFu - uint32_t(lds.k3.cand[p] & 0xFFFFFFFFu);
                                        if (int32_t(v_p) == dk_excluir) continue;
                                        if (seen == rk) {
                                            scratch_linhas_i32[b * 8u + l] = int32_t(v_p);
                                            scratch_linhas_i32[b * 8u + 4u + l] = 0;
                                            break;
                                        }
                                        ++seen;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        __syncthreads();
    }

    uint32_t* hist = hist_bf16_scratch + uint64_t(g) * 65536u;

    // 0c. Fallback histograma completo (`top_k == 0`, `top_k > 256` ou >2.048 empates no topo):
    //     zera histograma duplo em LDS (`5.120` bins = 5 stores/thread) e `hist` global fora das duas janelas LDS.
    #pragma unroll
    for (uint32_t i = 0u; i < 5u; ++i) {
        lds.hist[i * 1024u + tid] = 0u;
    }
    uint4* hist_u4 = reinterpret_cast<uint4*>(hist);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t q = i * 1024u + tid;
        if (!(((q - kOrdNegIniU4) < kTamJanelaU4) || ((q - kOrdPosIniU4) < kTamJanelaU4))) {
            hist_u4[q] = zero4;
        }
    }
    __syncthreads();

    // 1. Constrói histograma exato 16-bit BF16 via cargas `uint4` (8 BF16/load) acumulando nas duas janelas LDS
    //    (0 contenção de atômicas L2) e detecta qualquer `NaN` ou `+Inf` (D-R32-1 fail-loud).
    uint32_t nao_finito_loc = 0u;
    {
        const uint32_t n_u4 = V >> 3;
        const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
        for (uint32_t idx = tid; idx < n_u4; idx += 1024u) {
            processar_u4_hist_lds_q4(row_u4[idx], lds.hist, hist, nao_finito_loc);
        }
        const uint32_t tail_v = (n_u4 << 3) + tid;
        if (tail_v < V) {
            acumular_ord_hist_lds_ou_l2_q4(bf16_para_ord_seguro_q4(row_logits[tail_v]), lds.hist, hist, nao_finito_loc);
        }
    }
    const uint32_t nf_w = varredura_inclusiva_wave64_u32(nao_finito_loc, lane);
    if (lane == 63u) lds_wave_c[0][wave] = nf_w;
    __syncthreads();

    // Flush direto `uint4` (sem atomic!) das duas janelas LDS -> `hist[]` global em paralelo com a redução de `nf_tot`.
    if (tid < kTamJanelaU4) {
        const uint4* lds_hist_u4 = reinterpret_cast<const uint4*>(lds.hist);
        hist_u4[kOrdPosIniU4 + tid] = lds_hist_u4[tid];
        hist_u4[kOrdNegIniU4 + tid] = lds_hist_u4[kTamJanelaU4 + tid];
    }
    if (tid == 0u) {
        uint32_t nf_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            nf_tot += lds_wave_c[0][w];
        }
        st.nao_finito_cnt = nf_tot;
    }
    __syncthreads();

    if (st.nao_finito_cnt > 0u || !isfinite(max_z) || !isfinite(inv_temp) || !(inv_temp > 0.0f)) {
        if (tid == 0u) {
            scratch_linhas_i32[b * 8u + l] = -1;
            scratch_linhas_i32[b * 8u + 4u + l] = -1;
        }
        return;
    }

    // 2. Varredura paralela decrescente (`ord = 65535 -> 0`, 64 valores/thread) com filtro `min_p`.
    const uint32_t ord_hi = 65535u - tid * 64u;
    const uint32_t ord_lo = ord_hi - 63u;
    uint32_t c_sub = 0u;
    double w_sub = 0.0;
    #pragma unroll 4
    for (uint32_t k = 0u; k < 64u; ++k) {
        const uint32_t ord = ord_hi - k;
        const uint32_t c = hist[ord];
        if (c != 0u) {
            const float z = ord_para_f32_q4(ord);
            const double w = calcular_peso_softmax_f64_q4(z, max_z, inv_temp);
            if (passa_min_p_f64_q4(w, z, max_z, min_p)) {
                c_sub += c;
                w_sub += double(c) * w;
            }
        }
    }

    // 2a. Prefix sum exclusivo `uint32_t` (DPP puro) e `double` (LDS intra-wave 6 passos + 16 waves, 0 `ds_bpermute`).
    const uint32_t c_incl = varredura_inclusiva_wave64_u32(c_sub, lane);
    if (lane == 63u) lds_wave_c[0][wave] = c_incl;

    lds.w[tid] = w_sub;
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (uint32_t d = 1u; d < 64u; d <<= 1) {
        const double val = (lane >= d) ? (lds.w[tid] + lds.w[tid - d]) : lds.w[tid];
        __builtin_amdgcn_wave_barrier();
        lds.w[tid] = val;
        __builtin_amdgcn_wave_barrier();
    }
    if (lane == 63u) lds_wave_w[wave] = lds.w[tid];
    __syncthreads();

    if (tid == 0u) {
        uint32_t ac_c = 0u;
        double ac_w = 0.0;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const uint32_t cw = lds_wave_c[0][w];
            const double ww = lds_wave_w[w];
            lds_wave_c[0][w] = ac_c;
            lds_wave_w[w] = ac_w;
            ac_c += cw;
            ac_w += ww;
        }
        st.c_tot = ac_c;
        st.w_tot = ac_w;
        st.ord_lim_km = 0u;
        st.qtd_lim_km = 0u;
        st.w_pos_km = 0.0;
    }
    __syncthreads();

    const uint32_t c_tot = st.c_tot;
    const double w_tot = st.w_tot;
    if (c_tot == 0u || !(w_tot > 0.0) || !isfinite(w_tot)) {
        if (tid == 0u) {
            scratch_linhas_i32[b * 8u + l] = -1;
            scratch_linhas_i32[b * 8u + 4u + l] = -1;
        }
        return;
    }

    const uint32_t pref_c = (c_incl - c_sub) + lds_wave_c[0][wave];
    const double pref_w = ((lane > 0u) ? lds.w[tid - 1u] : 0.0) + lds_wave_w[wave];
    const double incl_w = lds.w[tid] + lds_wave_w[wave];

    // 2b. Aplica `top_k` (ou identifica o menor `ord` válido sob `min_p` quando `top_k == 0 || top_k >= c_tot`).
    if (top_k > 0u && top_k < c_tot) {
        if (pref_c < top_k && pref_c + c_sub >= top_k) {
            uint32_t acc_c = pref_c;
            double acc_w = pref_w;
            for (uint32_t k = 0u; k < 64u; ++k) {
                const uint32_t ord = ord_hi - k;
                const uint32_t c = hist[ord];
                if (c == 0u) continue;
                const float z = ord_para_f32_q4(ord);
                const double w = calcular_peso_softmax_f64_q4(z, max_z, inv_temp);
                if (!passa_min_p_f64_q4(w, z, max_z, min_p)) continue;
                if (acc_c + c >= top_k) {
                    const uint32_t q = top_k - acc_c;
                    st.ord_lim_km = ord;
                    st.qtd_lim_km = q;
                    st.w_pos_km = acc_w + double(q) * w;
                    break;
                }
                acc_c += c;
                acc_w += double(c) * w;
            }
        }
    } else {
        if (c_sub > 0u && pref_c + c_sub == c_tot) {
            for (uint32_t k = 0u; k < 64u; ++k) {
                const uint32_t ord = ord_lo + k;
                const uint32_t c = hist[ord];
                if (c == 0u) continue;
                const float z = ord_para_f32_q4(ord);
                const double w = calcular_peso_softmax_f64_q4(z, max_z, inv_temp);
                if (!passa_min_p_f64_q4(w, z, max_z, min_p)) continue;
                st.ord_lim_km = ord;
                st.qtd_lim_km = c;
                st.w_pos_km = w_tot;
                break;
            }
        }
    }
    __syncthreads();

    const uint32_t ord_lim_km = st.ord_lim_km;
    const uint32_t qtd_lim_km = st.qtd_lim_km;
    const double w_pos_km = st.w_pos_km;
    if (!(w_pos_km > 0.0) || !isfinite(w_pos_km)) {
        if (tid == 0u) {
            scratch_linhas_i32[b * 8u + l] = -1;
            scratch_linhas_i32[b * 8u + 4u + l] = -1;
        }
        return;
    }

    const uint32_t tid_lim = (65535u - ord_lim_km) >> 6;
    if (tid == 0u) {
        st.ord_corte = ord_lim_km;
        st.qtd_corte = qtd_lim_km;
        st.w_final = w_pos_km;
    }
    // Garante monotonicidade bit-exata IEEE-754 via prefix-max inclusivo FP64 (`0 <= m[0] <= ... <= m[1023] == w_pos_km`)
    // com `b[t] = 0` quando `w_sub == 0` (`tid < tid_lim`), eliminando qualquer inversão ULP do Hillis-Steele.
    const double b_top_p = (tid < tid_lim)
        ? ((w_sub > 0.0) ? fmin(incl_w, w_pos_km) : 0.0)
        : w_pos_km;
    prefix_max_inclusivo_cta1024_f64_q4(lds.w, lds_wave_w, b_top_p, tid, wave, lane);

    // 2c. Aplica `top_p` (`0 < top_p < 1`) usando partição contígua estritamente monotônica `[s_pref, next_pref)` (0 corrida ULP).
    if (top_p > 0.0f && top_p < 1.0f) {
        const double alvo_w = double(top_p) * w_pos_km;
        if (alvo_w < w_pos_km && tid <= tid_lim) {
            const double s_pref = (tid == 0u) ? 0.0 : lds.w[tid - 1u];
            const double next_pref = lds.w[tid];
            if (s_pref < next_pref && s_pref <= alvo_w && alvo_w < next_pref) {
                double acc_w = s_pref;
                uint32_t ult_ord = kOrdBf16Nan;
                uint32_t ult_c = 0u;
                double ult_w_fim = s_pref;
                bool achou_corte = false;
                for (uint32_t k = 0u; k < 64u; ++k) {
                    const uint32_t ord = ord_hi - k;
                    if (ord < ord_lim_km) break;
                    uint32_t c = hist[ord];
                    if (c == 0u) continue;
                    if (ord == ord_lim_km && c > qtd_lim_km) c = qtd_lim_km;
                    if (c == 0u) continue;
                    const float z = ord_para_f32_q4(ord);
                    const double w = calcular_peso_softmax_f64_q4(z, max_z, inv_temp);
                    if (!(w > 0.0) || !passa_min_p_f64_q4(w, z, max_z, min_p)) continue;
                    const double bw = double(c) * w;
                    ult_ord = ord;
                    ult_c = c;
                    ult_w_fim = acc_w + bw;
                    if (ult_w_fim > alvo_w) {
                        const double diff = alvo_w - acc_w;
                        uint32_t m = (diff >= 0.0) ? (uint32_t(floor(diff / w)) + 1u) : 1u;
                        if (m > c) m = c;
                        while (m > 1u && acc_w + double(m - 1u) * w > alvo_w) --m;
                        while (m < c && acc_w + double(m) * w <= alvo_w) ++m;
                        st.ord_corte = ord;
                        st.qtd_corte = m;
                        st.w_final = acc_w + double(m) * w;
                        achou_corte = true;
                        break;
                    }
                    acc_w = ult_w_fim;
                }
                if (!achou_corte && ult_ord != kOrdBf16Nan) {
                    st.ord_corte = ult_ord;
                    st.qtd_corte = ult_c;
                    st.w_final = ult_w_fim;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t ord_corte = st.ord_corte;
    const uint32_t qtd_corte = st.qtd_corte;
    const double w_final = st.w_final;
    if (!(w_final > 0.0) || !isfinite(w_final)) {
        if (tid == 0u) {
            scratch_linhas_i32[b * 8u + l] = -1;
            scratch_linhas_i32[b * 8u + 4u + l] = -1;
        }
        return;
    }

    // 3. Verificação especulativa exata Leviathan (`δ = 0`) para `dk` (`l < 3 && usar_spec`), com desempate por menor `v`.
    const uint32_t ord_dk = (pode_especular && dk >= 0) ? bf16_para_ord_seguro_q4(row_logits[dk]) : kOrdBf16Nan;
    const bool precisa_contar_empate_dk =
        pode_especular && (ord_dk != kOrdBf16Nan) && (ord_dk == ord_corte) && (qtd_corte < hist[ord_corte]);

    if (precisa_contar_empate_dk) {
        const uint16_t bits_corte = (ord_corte & 0x8000u) ? uint16_t(ord_corte ^ 0x8000u) : uint16_t(~ord_corte);
        const uint16_t mask_zero_corte = (ord_corte == 0x8000u) ? 0x7FFFu : 0xFFFFu;
        uint32_t cnt_loc = 0u;
        const uint32_t lim_dk = uint32_t(dk);
        {
            const uint32_t n_u4_dk = lim_dk >> 3;
            const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
            for (uint32_t idx = tid; idx < n_u4_dk; idx += 1024u) {
                cnt_loc += __popc(mascara_match_u4_ord_win_q4(row_u4[idx], idx << 3, -1, bits_corte, mask_zero_corte));
            }
            const uint32_t tail_v = (n_u4_dk << 3) + tid;
            if (tail_v < lim_dk && uint16_t(row_logits[tail_v] & mask_zero_corte) == bits_corte) {
                ++cnt_loc;
            }
        }
        const uint32_t s_w = varredura_inclusiva_wave64_u32(cnt_loc, lane);
        if (lane == 63u) lds_wave_c[0][wave] = s_w;
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot_ant = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                tot_ant += lds_wave_c[0][w];
            }
            st.cnt_antes_dk = tot_ant;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        bool dk_valido = false;
        double w_dk = 0.0;
        if (pode_especular && ord_dk != kOrdBf16Nan && ord_dk < kOrdBf16PosInf && ord_dk >= ord_corte) {
            if (ord_dk > ord_corte || !precisa_contar_empate_dk || st.cnt_antes_dk < qtd_corte) {
                const float z_dk = ord_para_f32_q4(ord_dk);
                const double w_cand = calcular_peso_softmax_f64_q4(z_dk, max_z, inv_temp);
                if (w_cand > 0.0 && passa_min_p_f64_q4(w_cand, z_dk, max_z, min_p)) {
                    dk_valido = true;
                    w_dk = w_cand;
                }
            }
        }

        const uint64_t seed64 = uint64_t(params[5]) | (uint64_t(params[6]) << 32);
        const uint64_t r0 = splitmix64_amostra_q4(seed64 ^ (uint64_t(l + 1u) * 0x9e3779b97f4a7c15ULL));
        const uint64_t r1 = splitmix64_amostra_q4(r0);
        const uint64_t r2 = splitmix64_amostra_q4(r1);
        const double u_acc = u64_para_uniform01_f64_q4(r0);
        const double u_samp = u64_para_uniform01_f64_q4(r1);
        const double u_tie = u64_para_uniform01_f64_q4(r2);

        if (pode_especular && dk >= 0 && dk_valido && (u_acc * w_final < w_dk)) {
            scratch_linhas_i32[b * 8u + l] = dk;
            scratch_linhas_i32[b * 8u + 4u + l] = 1;
            st.precisa_amostrar = 0u;
        } else {
            st.precisa_amostrar = 1u;
            st.u_samp = u_samp;
            st.u_tie = u_tie;
            st.dk_excluir = (pode_especular && dk_valido) ? dk : -1;
            st.ord_dk_excluir = (pode_especular && dk_valido) ? ord_dk : kOrdBf16Nan;
            st.w_res_tot = 0.0;
            st.ord_win = kOrdBf16Nan;
            st.rank_win = 0u;
        }
    }
    __syncthreads();

    if (st.precisa_amostrar == 0u) return;

    // 4a. Recalcula massa residual exata `S_l \ {dk_excluir}` sem subtração catastrófica e usa prefix-max FP64 monotônico.
    const int32_t dk_excluir = st.dk_excluir;
    const uint32_t ord_dk_exc = st.ord_dk_excluir;
    double w_res_sub = 0.0;
    if (ord_hi >= ord_corte) {
        #pragma unroll 4
        for (uint32_t k = 0u; k < 64u; ++k) {
            const uint32_t ord = ord_hi - k;
            if (ord < ord_corte) break;
            uint32_t c = hist[ord];
            if (c == 0u) continue;
            if (ord == ord_corte && c > qtd_corte) c = qtd_corte;
            if (ord == ord_dk_exc && c > 0u) c -= 1u;
            if (c == 0u) continue;
            const float z = ord_para_f32_q4(ord);
            const double w = calcular_peso_softmax_f64_q4(z, max_z, inv_temp);
            if (w > 0.0 && passa_min_p_f64_q4(w, z, max_z, min_p)) {
                w_res_sub += double(c) * w;
            }
        }
    }

    lds.w[tid] = w_res_sub;
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (uint32_t d = 1u; d < 64u; d <<= 1) {
        const double val = (lane >= d) ? (lds.w[tid] + lds.w[tid - d]) : lds.w[tid];
        __builtin_amdgcn_wave_barrier();
        lds.w[tid] = val;
        __builtin_amdgcn_wave_barrier();
    }
    if (lane == 63u) lds_wave_w[wave] = lds.w[tid];
    __syncthreads();

    if (tid == 0u) {
        double ac_w = 0.0;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            const double ww = lds_wave_w[w];
            lds_wave_w[w] = ac_w;
            ac_w += ww;
        }
        st.w_res_tot = ac_w;
    }
    __syncthreads();

    const double w_res_tot = st.w_res_tot;
    if (!(w_res_tot > 0.0) || !isfinite(w_res_tot)) {
        if (tid == 0u) {
            if (pode_especular && dk_excluir >= 0) {
                // Caso limite onde `S_l == {dk}` (`p(dk) == 1.0` exato): aceita `dk` preservando δ = 0.
                scratch_linhas_i32[b * 8u + l] = dk_excluir;
                scratch_linhas_i32[b * 8u + 4u + l] = 1;
            } else {
                scratch_linhas_i32[b * 8u + l] = -1;
                scratch_linhas_i32[b * 8u + 4u + l] = -1;
            }
        }
        return;
    }

    const double incl_res = lds.w[tid] + lds_wave_w[wave];
    const double b_res = (w_res_sub > 0.0) ? fmin(incl_res, w_res_tot) : 0.0;
    prefix_max_inclusivo_cta1024_f64_q4(lds.w, lds_wave_w, b_res, tid, wave, lane);

    const double w_res_mon = lds.w[1023];
    const double alvo_raw = st.u_samp * w_res_mon;
    const double alvo_cap = w_res_mon * 0.99999999999999988898;  // 1.0 - 2^-53 exato em IEEE-754 FP64
    const double alvo_res = (alvo_raw < w_res_mon) ? alvo_raw : ((alvo_cap < w_res_mon) ? alvo_cap : 0.0);
    const double u_tie = st.u_tie;
    const double s_pref = (tid == 0u) ? 0.0 : lds.w[tid - 1u];
    const double next_pref = lds.w[tid];

    if (s_pref < next_pref && s_pref <= alvo_res && alvo_res < next_pref) {
        double acc = s_pref;
        uint32_t ult_ord = kOrdBf16Nan;
        uint32_t ult_c = 0u;
        for (uint32_t k = 0u; k < 64u; ++k) {
            const uint32_t ord = ord_hi - k;
            if (ord < ord_corte) break;
            uint32_t c = hist[ord];
            if (c == 0u) continue;
            if (ord == ord_corte && c > qtd_corte) c = qtd_corte;
            if (ord == ord_dk_exc && c > 0u) c -= 1u;
            if (c == 0u) continue;
            const float z = ord_para_f32_q4(ord);
            const double w = calcular_peso_softmax_f64_q4(z, max_z, inv_temp);
            if (!(w > 0.0) || !passa_min_p_f64_q4(w, z, max_z, min_p)) continue;
            ult_ord = ord;
            ult_c = c;
            const double cw = double(c) * w;
            if (acc + cw > alvo_res) {
                uint32_t rk = uint32_t(floor(u_tie * double(c)));
                if (rk >= c) rk = c - 1u;
                st.ord_win = ord;
                st.rank_win = rk;
                break;
            }
            acc += cw;
        }
        if (st.ord_win == kOrdBf16Nan && ult_ord != kOrdBf16Nan) {
            uint32_t rk = uint32_t(floor(u_tie * double(ult_c)));
            if (rk >= ult_c) rk = ult_c - 1u;
            st.ord_win = ult_ord;
            st.rank_win = rk;
        }
    }
    __syncthreads();

    const uint32_t ord_win = st.ord_win;
    const uint32_t rank_win = st.rank_win;
    if (ord_win == kOrdBf16Nan) {
        if (tid == 0u) {
            scratch_linhas_i32[b * 8u + l] = -1;
            scratch_linhas_i32[b * 8u + 4u + l] = -1;
        }
        return;
    }

    // 4b. Busca paralela coalescida `uint4` (8 BF16/load, chunks de 8.192 tokens com early-exit uniforme e ping-pong
    //     em `lds_wave_c[2][16]`) pelo `rank_win`-ésimo `v != dk_excluir` com `ord == ord_win` em ordem crescente `0..V-1`.
    const uint16_t bits_win = (ord_win & 0x8000u) ? uint16_t(ord_win ^ 0x8000u) : uint16_t(~ord_win);
    const uint16_t mask_zero = (ord_win == 0x8000u) ? 0x7FFFu : 0xFFFFu;
    {
        const uint32_t n_u4 = V >> 3;
        const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
        uint32_t acc_antes = 0u;
        bool achou_vencedor = false;
        uint32_t ping = 0u;
        for (uint32_t base_u4 = 0u; base_u4 < n_u4; base_u4 += 1024u) {
            const uint32_t idx_u4 = base_u4 + tid;
            uint32_t mask8 = 0u;
            if (idx_u4 < n_u4) {
                mask8 = mascara_match_u4_ord_win_q4(row_u4[idx_u4], idx_u4 << 3, dk_excluir, bits_win, mask_zero);
            }
            const uint32_t c_loc = __popc(mask8);
            const uint32_t m_incl = varredura_inclusiva_wave64_u32(c_loc, lane);
            if (lane == 63u) lds_wave_c[ping][wave] = m_incl;
            __syncthreads();

            uint32_t wave_pref = 0u;
            uint32_t chunk_tot = 0u;
            #pragma unroll 1
            for (uint32_t w = 0u; w < 16u; ++w) {
                const uint32_t cw = lds_wave_c[ping][w];
                if (w < wave_s) wave_pref += cw;
                chunk_tot += cw;
            }
            if (acc_antes + chunk_tot > rank_win) {
                const uint32_t pref_t = acc_antes + wave_pref + (m_incl - c_loc);
                if (c_loc > 0u && pref_t <= rank_win && pref_t + c_loc > rank_win) {
                    const uint32_t j_bit = selecionar_indice_bit_mask8_q4(mask8, rank_win - pref_t);
                    scratch_linhas_i32[b * 8u + l] = int32_t((idx_u4 << 3) + j_bit);
                    scratch_linhas_i32[b * 8u + 4u + l] = 0;
                }
                achou_vencedor = true;
                break;
            }
            acc_antes += chunk_tot;
            ping ^= 1u;
        }
        if (!achou_vencedor && tid == 0u) {
            uint32_t idx_local = acc_antes;
            for (uint32_t v = n_u4 << 3; v < V; ++v) {
                if (int32_t(v) != dk_excluir && uint16_t(row_logits[v] & mask_zero) == bits_win) {
                    if (idx_local == rank_win) {
                        scratch_linhas_i32[b * 8u + l] = int32_t(v);
                        scratch_linhas_i32[b * 8u + 4u + l] = 0;
                        break;
                    }
                    ++idx_local;
                }
            }
        }
    }
}

// 10e. Consolida cascata Leviathan/Greedy `T = 4` para todas as `B` requisições (`1 <= B <= 8`) e prepara
//      `alvos_out`, `aceitos_out`, `ids_draft_sync` e `pos_draft_sync/s1/s2` (`Grid = 1, Block = 64`, 0 LDS, 0 spill).
//      Propaga sentinela fail-loud D-R32-1 (`alvos_out = -1`, `aceitos_out[b] = 0`) em caso de erro não-finito
//      mantendo `ids_draft_sync = 0` e posições válidas para que o restante do HIP Graph não falhe OOB antes do host!
// @llmdoc Salto v26 ABI v15: consolidador paralelo `B = 1..8` de Leviathan `δ = 0` / lote misto com D-R32-1 fail-loud.
__global__ __launch_bounds__(64, 4) void kernel_q4_consolidar_leviathan_preparar_draft_lote(
    const int32_t* __restrict__ scratch_linhas_i32,
    const int32_t* __restrict__ pos_atual_i32,
    const int32_t* __restrict__ slot_ids_i32,
    const uint32_t* __restrict__ params_lote_u32,
    int32_t* __restrict__ alvos_out_i32,
    int32_t* __restrict__ aceitos_out_i32,
    int64_t* __restrict__ ids_draft_sync_i64,
    int32_t* __restrict__ pos_draft_sync_i32,
    int32_t* __restrict__ pos_draft_s1_i32,
    int32_t* __restrict__ pos_draft_s2_i32,
    uint32_t B,
    int32_t n_slots
) {
    const uint32_t b = threadIdx.x;
    if (b >= B) return;

    const uint32_t base4 = b * 4u;
    const int32_t slot = slot_ids_i32[b];
    if (slot < 0 || slot >= n_slots) {
        alvos_out_i32[base4 + 0u] = 0;
        alvos_out_i32[base4 + 1u] = 0;
        alvos_out_i32[base4 + 2u] = 0;
        alvos_out_i32[base4 + 3u] = 0;
        aceitos_out_i32[b] = 1;
        ids_draft_sync_i64[base4 + 0u] = 0LL;
        ids_draft_sync_i64[base4 + 1u] = 0LL;
        ids_draft_sync_i64[base4 + 2u] = 0LL;
        ids_draft_sync_i64[base4 + 3u] = 0LL;
        pos_draft_sync_i32[b] = 0;
        pos_draft_s1_i32[b] = 1;
        pos_draft_s2_i32[b] = 2;
        return;
    }

    const uint32_t base8 = b * 8u;
    const int32_t t0 = scratch_linhas_i32[base8 + 0u];
    const int32_t t1 = scratch_linhas_i32[base8 + 1u];
    const int32_t t2 = scratch_linhas_i32[base8 + 2u];
    const int32_t t3 = scratch_linhas_i32[base8 + 3u];
    const int32_t f0 = scratch_linhas_i32[base8 + 4u];
    const int32_t f1 = scratch_linhas_i32[base8 + 5u];
    const int32_t f2 = scratch_linhas_i32[base8 + 6u];
    const int32_t f3 = scratch_linhas_i32[base8 + 7u];

    const bool usar_spec = (params_lote_u32[base8] & 2u) != 0u;
    const uint32_t ctx_max_u32 = params_lote_u32[base8 + 7u];
    auto clampar_pos_ctx = [&](int32_t p) -> int32_t {
        if (ctx_max_u32 == 0u) return p;
        const int32_t max_pos = int32_t(ctx_max_u32) - 1;
        if (p < 0) return 0;
        return (p > max_pos) ? max_pos : p;
    };
    // Valida apenas as linhas `0 .. aceitos - 1` efetivamente consumidas antes do primeiro rascunho rejeitado
    // (o sufixo descartado pelo rollback não pode invalidar uma vaga com prefixo válido, alinhado ao caminho greedy).
    bool erro_dr32 = (t0 < 0 || f0 < 0);
    int32_t nb = 0;
    if (!erro_dr32 && usar_spec && f0 > 0) {
        if (t1 < 0 || f1 < 0) {
            erro_dr32 = true;
        } else {
            nb = 1;
            if (f1 > 0) {
                if (t2 < 0 || f2 < 0) {
                    erro_dr32 = true;
                } else {
                    nb = 2;
                    if (f2 > 0) {
                        if (t3 < 0 || f3 < 0) {
                            erro_dr32 = true;
                        } else {
                            nb = 3;
                        }
                    }
                }
            }
        }
    }

    const int32_t pos = pos_atual_i32[b];
    if (erro_dr32) {
        alvos_out_i32[base4 + 0u] = -1;
        alvos_out_i32[base4 + 1u] = (usar_spec && t1 < 0) ? -1 : t1;
        alvos_out_i32[base4 + 2u] = (usar_spec && t2 < 0) ? -1 : t2;
        alvos_out_i32[base4 + 3u] = (usar_spec && t3 < 0) ? -1 : t3;
        aceitos_out_i32[b] = 0;
        ids_draft_sync_i64[base4 + 0u] = 0LL;
        ids_draft_sync_i64[base4 + 1u] = 0LL;
        ids_draft_sync_i64[base4 + 2u] = 0LL;
        ids_draft_sync_i64[base4 + 3u] = 0LL;
        pos_draft_sync_i32[b] = clampar_pos_ctx(pos);
        pos_draft_s1_i32[b] = clampar_pos_ctx(pos + 1);
        pos_draft_s2_i32[b] = clampar_pos_ctx(pos + 2);
        return;
    }

    const int32_t aceitos = nb + 1;

    alvos_out_i32[base4 + 0u] = t0;
    alvos_out_i32[base4 + 1u] = (aceitos > 1) ? t1 : ((t1 >= 0) ? t1 : 0);
    alvos_out_i32[base4 + 2u] = (aceitos > 2) ? t2 : ((t2 >= 0) ? t2 : 0);
    alvos_out_i32[base4 + 3u] = (aceitos > 3) ? t3 : ((t3 >= 0) ? t3 : 0);
    aceitos_out_i32[b] = aceitos;

    ids_draft_sync_i64[base4 + 0u] = int64_t(t0);
    ids_draft_sync_i64[base4 + 1u] = (aceitos > 1) ? int64_t(t1) : 0LL;
    ids_draft_sync_i64[base4 + 2u] = (aceitos > 2) ? int64_t(t2) : 0LL;
    ids_draft_sync_i64[base4 + 3u] = (aceitos > 3) ? int64_t(t3) : 0LL;

    pos_draft_sync_i32[b] = clampar_pos_ctx(pos);
    pos_draft_s1_i32[b] = clampar_pos_ctx(pos + aceitos);
    pos_draft_s2_i32[b] = clampar_pos_ctx(pos + aceitos + 1);
}

// =================================================================================================
// 11. CICLO 5A — GDN DEFERRED REGISTER-REPLAY (ZERO-SNAPSHOT, 0-ULP BIT-EXATO, ABI v16)
// =================================================================================================

// Contador atômico `.bss` fallback para `FUNDIR_EPILOGO == true` quando `tile_cnt_u32 == nullptr` (`128 B` por cabeça/req).
__device__ uint32_t g_q4_gdn_splitdv_cnt[kMaxBLote * kGdnHvQ4 * 32u];

// 11a. Macro-Kernel GDN Split-DV com Deferred Register-Replay (`SPLIT_DV = 8/4/2`):
//      Elimina `s_snaps` e a escrita especulativa `S_T`, reduzindo tráfego HBM3 de `S` de `7×` para `2×` em `T=4`
//      (e `11× -> 2×` em `T=8`), usando ping-pong `gdn_replay_buf[2][n_vagas][T_cap][32][260]` residente em L2.
//      Quando `FUNDIR_EPILOGO == true`, o último dos `SPLIT_DV` CTAs de cada `(h, req)` executa `RMSNorm + SiLU gate`
//      in-place sobre `gated_out_bf16` com paridade `0-ULP` bit-exata e reset HIP-Graph-safe do contador.
// @llmdoc Ciclo 5A (ABI v16): `SPLIT_DV=8/4/2`, `0 ds_bpermute`, `<= 128 VGPRs`, `0` spill, `0` corrida cross-CTA
//         (ping-pong `b_cur = b_prev ^ 1`, gravação disjunta de `delta` por `sdv` e coerência direta `sc1` no MALL com `s_waitcnt vmcnt(0)` sem `buffer_wbl2`).
template <uint32_t SPLIT_DV, bool FUNDIR_EPILOGO = false>
__global__ __launch_bounds__((SPLIT_DV == 2u) ? 512 : 256, (SPLIT_DV == 2u) ? 2 : 4)
void kernel_q4_gdn_passo_fundido_replay_splitdv_bf16(
    const uint16_t* __restrict__ qkvzba,
    const uint64_t* __restrict__ conv_ptrs,
    const uint16_t* __restrict__ w_conv,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint64_t* __restrict__ s_ptrs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ dev_gdn_replay_n,
    const int32_t* __restrict__ dev_gdn_buf_idx,
    float* __restrict__ gdn_replay_buf_camada,
    uint16_t* __restrict__ gated_out_bf16,
    uint32_t n_vagas,
    uint32_t T_cap,
    uint32_t B,
    uint32_t T,
    const uint16_t* __restrict__ w_norm_bf16 = nullptr,
    uint32_t* __restrict__ tile_cnt_u32 = nullptr
) {
    static_assert(SPLIT_DV == 8u || SPLIT_DV == 4u || SPLIT_DV == 2u, "SPLIT_DV must be 8, 4 or 2");
    constexpr uint32_t DV_PER_CTA = 128u / SPLIT_DV;
    constexpr uint32_t DV_F4 = DV_PER_CTA / 4u;       // 4, 8 ou 16
    constexpr uint32_t BLOCK_DIM = (SPLIT_DV == 2u) ? 512u : 256u;
    constexpr uint32_t K_GRPS = BLOCK_DIM / DV_F4;    // 64, 32 ou 32
    constexpr uint32_t K_PER_TH = 128u / K_GRPS;      // 2, 4 ou 4
    constexpr uint32_t RED_ROWS = BLOCK_DIM / 16u;    // 16, 16 ou 32
    constexpr uint32_t RED_F4_STRIDE = DV_F4 + 1u;
    constexpr uint32_t RED_F_STRIDE = RED_F4_STRIDE * 4u;

    const uint32_t h = blockIdx.x;
    const uint32_t req = blockIdx.y;
    const uint32_t sdv = blockIdx.z;
    if (h >= kGdnHvQ4 || req >= B || sdv >= SPLIT_DV) return;

    const uint32_t hk = h >> 1;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;
    const uint32_t dv_f4 = tid & (DV_F4 - 1u);
    const uint32_t k_grp = tid / DV_F4;
    const uint32_t dk_base = k_grp * K_PER_TH;
    const uint32_t dv_base = sdv * DV_PER_CTA;
    const uint32_t dv_f4_base = sdv * DV_F4;
    const uint32_t row16 = tid >> 4;

    const int32_t slot_raw = __builtin_amdgcn_readfirstlane(slot_ids[req]);
    const uint32_t slot_valido = (slot_raw >= 0 && uint32_t(slot_raw) < n_vagas) ? 1u : 0u;
    const uint32_t slot = slot_valido ? uint32_t(slot_raw) : 0u;
    const int32_t n_rep_raw = slot_valido ? __builtin_amdgcn_readfirstlane(dev_gdn_replay_n[slot]) : 0;
    const uint32_t n_rep = (n_rep_raw > 0)
        ? ((uint32_t(n_rep_raw) <= T_cap) ? uint32_t(n_rep_raw) : T_cap)
        : 0u;
    const uint32_t b_prev = slot_valido ? (uint32_t(__builtin_amdgcn_readfirstlane(dev_gdn_buf_idx[slot])) & 1u) : 0u;
    const uint32_t b_cur = b_prev ^ 1u;

    const PtrGlobal<F32x4> s_row_f4 = reinterpret_cast<PtrGlobal<F32x4>>(
        reinterpret_cast<PtrGlobal<float>>(s_ptrs[req]) + uint64_t(h) * 16384u
    );
    const uint32_t s_lane_off = dk_base * 32u + dv_f4_base + dv_f4;

    float4 s_reg[K_PER_TH];
    #pragma unroll
    for (uint32_t i = 0u; i < K_PER_TH; ++i) {
        s_reg[i] = carregar_f4_global(s_row_f4 + s_lane_off + i * 32u);
    }

    // Fase de Deferred Register-Replay (0 barreiras, 0 LDS, 0-ULP bit-exato frente ao rollback!).
    if (n_rep > 0u) {
        const uint64_t base_prev_f4 =
            ((uint64_t(b_prev) * n_vagas + slot) * T_cap * kGdnHvQ4 + h) * kGdnReplayStrideF4Q4;
        const uint64_t passo_tok_f4 = uint64_t(kGdnHvQ4) * kGdnReplayStrideF4Q4;
        const float4* __restrict__ rep_all_f4 = reinterpret_cast<const float4*>(gdn_replay_buf_camada);
        #pragma unroll 1
        for (uint32_t jr = 0u; jr < n_rep; ++jr) {
            const float4* rec_f4 = rep_all_f4 + base_prev_f4 + uint64_t(jr) * passo_tok_f4;
            const float dec_r = __uint_as_float(
                __builtin_amdgcn_readfirstlane(__float_as_uint(reinterpret_cast<const float*>(rec_f4)[0]))
            );
            const float4 delta_r = rec_f4[33u + dv_f4_base + dv_f4];
            float kv_r[K_PER_TH];
            if constexpr (K_PER_TH == 4u) {
                const float4 kv4 = rec_f4[1u + k_grp];
                kv_r[0] = kv4.x; kv_r[1] = kv4.y; kv_r[2] = kv4.z; kv_r[3] = kv4.w;
            } else {
                const float2 kv2 = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(rec_f4) + 4u + dk_base);
                kv_r[0] = kv2.x; kv_r[1] = kv2.y;
            }
            #pragma unroll
            for (uint32_t i = 0u; i < K_PER_TH; ++i) {
                const float kv = kv_r[i];
                s_reg[i].x *= dec_r;
                s_reg[i].y *= dec_r;
                s_reg[i].z *= dec_r;
                s_reg[i].w *= dec_r;
                s_reg[i].x = fmaf(kv, delta_r.x, s_reg[i].x);
                s_reg[i].y = fmaf(kv, delta_r.y, s_reg[i].y);
                s_reg[i].z = fmaf(kv, delta_r.z, s_reg[i].z);
                s_reg[i].w = fmaf(kv, delta_r.w, s_reg[i].w);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < K_PER_TH; ++i) {
            armazenar_f4_global(s_row_f4 + s_lane_off + i * 32u, s_reg[i]);
        }
    }

    __shared__ alignas(16) float lds_q[128];
    __shared__ alignas(16) float lds_k[128];
    __shared__ float lds_v[DV_PER_CTA];
    __shared__ alignas(16) float lds_delta[DV_PER_CTA];
    __shared__ union {
        float f[RED_ROWS][RED_F_STRIDE];
        float4 f4[RED_ROWS][RED_F4_STRIDE];
    } lds_red;
    __shared__ float lds_decay;
    __shared__ float lds_beta;

    float neg_exp_alog = 0.0f;
    float dtb = 0.0f;
    if (wave_s == 3u && lane == 0u) {
        neg_exp_alog = -expf(bf16_para_f32(a_log_bf16[h]));
        dtb = bf16_para_f32(dt_bias_bf16[h]);
    }

    PtrGlobalConst<uint16_t> conv_slot = reinterpret_cast<PtrGlobalConst<uint16_t>>(conv_ptrs[req]);
    const uint16_t* qkvzba_req = qkvzba + uint64_t(req) * T * 12352u;
    uint16_t* gated_req = gated_out_bf16 + uint64_t(req) * T * 4096u;
    const uint64_t base_cur_f4 =
        ((uint64_t(b_cur) * n_vagas + slot) * T_cap * kGdnHvQ4 + h) * kGdnReplayStrideF4Q4;
    const uint64_t passo_tok_f4 = uint64_t(kGdnHvQ4) * kGdnReplayStrideF4Q4;

    auto gravar_parcial_dpp_lds = [&](float4 v) {
        if constexpr (DV_F4 == 4u) {
            v.x += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.x), 0x114, 0xF, 0xF, true));
            v.y += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.y), 0x114, 0xF, 0xF, true));
            v.z += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.z), 0x114, 0xF, 0xF, true));
            v.w += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.w), 0x114, 0xF, 0xF, true));
            v.x += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.x), 0x118, 0xF, 0xF, true));
            v.y += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.y), 0x118, 0xF, 0xF, true));
            v.z += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.z), 0x118, 0xF, 0xF, true));
            v.w += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.w), 0x118, 0xF, 0xF, true));
            if ((lane & 12u) == 12u) {
                lds_red.f4[row16][dv_f4] = v;
            }
        } else if constexpr (DV_F4 == 8u) {
            v.x += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.x), 0x118, 0xF, 0xF, true));
            v.y += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.y), 0x118, 0xF, 0xF, true));
            v.z += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.z), 0x118, 0xF, 0xF, true));
            v.w += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v.w), 0x118, 0xF, 0xF, true));
            if ((lane & 8u) != 0u) {
                lds_red.f4[row16][dv_f4] = v;
            }
        } else {
            lds_red.f4[row16][dv_f4] = v;
        }
    };

    auto reduzir_lds_col = [&](uint32_t col) -> float {
        float acc =
            ((lds_red.f[0][col] + lds_red.f[1][col]) + (lds_red.f[2][col] + lds_red.f[3][col])) +
            ((lds_red.f[4][col] + lds_red.f[5][col]) + (lds_red.f[6][col] + lds_red.f[7][col])) +
            ((lds_red.f[8][col] + lds_red.f[9][col]) + (lds_red.f[10][col] + lds_red.f[11][col])) +
            ((lds_red.f[12][col] + lds_red.f[13][col]) + (lds_red.f[14][col] + lds_red.f[15][col]));
        if constexpr (RED_ROWS == 32u) {
            acc +=
                ((lds_red.f[16][col] + lds_red.f[17][col]) + (lds_red.f[18][col] + lds_red.f[19][col])) +
                ((lds_red.f[20][col] + lds_red.f[21][col]) + (lds_red.f[22][col] + lds_red.f[23][col])) +
                ((lds_red.f[24][col] + lds_red.f[25][col]) + (lds_red.f[26][col] + lds_red.f[27][col])) +
                ((lds_red.f[28][col] + lds_red.f[29][col]) + (lds_red.f[30][col] + lds_red.f[31][col]));
        }
        return acc;
    };

    #pragma unroll 1
    for (uint32_t j = 0u; j < T; ++j) {
        const uint16_t* row_qkvzba = qkvzba_req + uint64_t(j) * 12352u;

        if (wave_s == 0u) {
            const float q0 = gdn_conv1d_silu_canal_inline_q4(conv_slot, qkvzba_req, w_conv, hk * 128u + lane, j);
            const float q1 = gdn_conv1d_silu_canal_inline_q4(conv_slot, qkvzba_req, w_conv, hk * 128u + lane + 64u, j);
            const float q_sq = reduzir_soma_wave64(fmaf(q0, q0, q1 * q1));
            const float q_inv = rsqrtf(q_sq + 1e-6f) * 0.08838834764831845f;
            lds_q[lane] = q0 * q_inv;
            lds_q[lane + 64u] = q1 * q_inv;
        } else if (wave_s == 1u) {
            const float k0 = gdn_conv1d_silu_canal_inline_q4(conv_slot, qkvzba_req, w_conv, 2048u + hk * 128u + lane, j);
            const float k1 = gdn_conv1d_silu_canal_inline_q4(conv_slot, qkvzba_req, w_conv, 2048u + hk * 128u + lane + 64u, j);
            const float k_sq = reduzir_soma_wave64(fmaf(k0, k0, k1 * k1));
            const float k_inv = rsqrtf(k_sq + 1e-6f);
            lds_k[lane] = k0 * k_inv;
            lds_k[lane + 64u] = k1 * k_inv;
        } else if (wave_s == 2u) {
            if (lane < DV_PER_CTA) {
                lds_v[lane] = gdn_conv1d_silu_canal_inline_q4(
                    conv_slot, qkvzba_req, w_conv, 4096u + h * 128u + dv_base + lane, j
                );
            }
        } else if (wave_s == 3u && lane == 0u) {
            const float b_raw = bf16_para_f32(row_qkvzba[12288u + h]);
            const float a_raw = bf16_para_f32(row_qkvzba[12320u + h]);
            const float x_sp = a_raw + dtb;
            const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            lds_decay = expf(neg_exp_alog * sp);
            lds_beta = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-b_raw))));
        }
        __syncthreads();  // Barreira A

        const float dec = lds_decay;
        const float beta = lds_beta;

        float kv_arr[K_PER_TH];
        if constexpr (K_PER_TH == 4u) {
            const float4 kv4 = *reinterpret_cast<const float4*>(lds_k + dk_base);
            kv_arr[0] = kv4.x; kv_arr[1] = kv4.y; kv_arr[2] = kv4.z; kv_arr[3] = kv4.w;
        } else {
            const float2 kv2 = *reinterpret_cast<const float2*>(lds_k + dk_base);
            kv_arr[0] = kv2.x; kv_arr[1] = kv2.y;
        }

        float4 pred_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t i = 0u; i < K_PER_TH; ++i) {
            const float kv = kv_arr[i];
            s_reg[i].x *= dec;
            s_reg[i].y *= dec;
            s_reg[i].z *= dec;
            s_reg[i].w *= dec;
            pred_part.x = fmaf(kv, s_reg[i].x, pred_part.x);
            pred_part.y = fmaf(kv, s_reg[i].y, pred_part.y);
            pred_part.z = fmaf(kv, s_reg[i].z, pred_part.z);
            pred_part.w = fmaf(kv, s_reg[i].w, pred_part.w);
        }
        gravar_parcial_dpp_lds(pred_part);
        __syncthreads();  // Barreira B

        if (wave_s == 0u && lane < DV_PER_CTA) {
            const float pred = reduzir_lds_col(lane);
            lds_delta[lane] = beta * (lds_v[lane] - pred);
        }
        __syncthreads();  // Barreira C: `lds_k`, `lds_delta` e `dec` prontos!

        if (slot_valido && j < T_cap) {
            float4* dst_f4 = reinterpret_cast<float4*>(gdn_replay_buf_camada) + base_cur_f4 + uint64_t(j) * passo_tok_f4;
            if (sdv == 0u) {
                if (wave_s == 1u && lane < 32u) {
                    dst_f4[1u + lane] = reinterpret_cast<const float4*>(lds_k)[lane];
                } else if (wave_s == 3u && lane == 0u) {
                    dst_f4[0] = make_float4(dec, 0.0f, 0.0f, 0.0f);
                }
            }
            if (wave_s == 2u && lane < DV_F4) {
                dst_f4[33u + dv_f4_base + lane] = reinterpret_cast<const float4*>(lds_delta)[lane];
            }
        }

        const float4 delta = reinterpret_cast<const float4*>(lds_delta)[dv_f4];
        float qv_arr[K_PER_TH];
        if constexpr (K_PER_TH == 4u) {
            const float4 qv4 = *reinterpret_cast<const float4*>(lds_q + dk_base);
            qv_arr[0] = qv4.x; qv_arr[1] = qv4.y; qv_arr[2] = qv4.z; qv_arr[3] = qv4.w;
        } else {
            const float2 qv2 = *reinterpret_cast<const float2*>(lds_q + dk_base);
            qv_arr[0] = qv2.x; qv_arr[1] = qv2.y;
        }
        float4 core_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t i = 0u; i < K_PER_TH; ++i) {
            const float kv = kv_arr[i];
            const float qv = qv_arr[i];
            s_reg[i].x = fmaf(kv, delta.x, s_reg[i].x);
            s_reg[i].y = fmaf(kv, delta.y, s_reg[i].y);
            s_reg[i].z = fmaf(kv, delta.z, s_reg[i].z);
            s_reg[i].w = fmaf(kv, delta.w, s_reg[i].w);
            core_part.x = fmaf(qv, s_reg[i].x, core_part.x);
            core_part.y = fmaf(qv, s_reg[i].y, core_part.y);
            core_part.z = fmaf(qv, s_reg[i].z, core_part.z);
            core_part.w = fmaf(qv, s_reg[i].w, core_part.w);
        }
        gravar_parcial_dpp_lds(core_part);
        __syncthreads();  // Barreira D

        if (wave_s == 0u && lane < DV_PER_CTA) {
            const float core = reduzir_lds_col(lane);
            if constexpr (FUNDIR_EPILOGO) {
                // Publicação direta no MALL coerente (`sc1`) contornando a L2 privada do XCD sem emitir `buffer_wbl2` em `gfx950`.
                const float core_par = dpp_mover_f32<kDppXor1>(core);
                if ((lane & 1u) == 0u) {
                    const uint32_t par_bf =
                        uint32_t(f32_para_bf16_rne(core)) | (uint32_t(f32_para_bf16_rne(core_par)) << 16);
                    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
                        gated_req + (uint64_t(j) * kGdnHvQ4 + h) * 128u + dv_base + lane
                    );
                    __hip_atomic_store(dst_u32, par_bf, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            } else {
                gated_req[(uint64_t(j) * kGdnHvQ4 + h) * 128u + dv_base + lane] = f32_para_bf16_rne(core);
            }
        }
    }
    // ZERO escrita final de `S_T`.

    if constexpr (FUNDIR_EPILOGO) {
        if (wave_s == 0u) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
        __syncthreads();
        __shared__ uint32_t lds_prev_cnt;
        uint32_t* const cnt_ptr = (tile_cnt_u32 != nullptr)
            ? &tile_cnt_u32[req * kGdnHvQ4 + h]
            : &g_q4_gdn_splitdv_cnt[(req * kGdnHvQ4 + h) * 32u];
        if (tid == 0u) {
            lds_prev_cnt = __hip_atomic_fetch_add(cnt_ptr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();

        if (lds_prev_cnt == SPLIT_DV - 1u) {
            if (tid == 0u) {
                __hip_atomic_store(cnt_ptr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            const float w_n0 = bf16_para_f32(w_norm_bf16[lane]);
            const float w_n1 = bf16_para_f32(w_norm_bf16[lane + 64u]);
            const uint64_t z_base = 8192u + uint64_t(h) * 128u;
            constexpr uint32_t N_WAVES_CTA = BLOCK_DIM >> 6;
            for (uint32_t j_tok = wave_s; j_tok < T; j_tok += N_WAVES_CTA) {
                const uint32_t tok = req * T + j_tok;
                uint32_t* g_dst_u32 = reinterpret_cast<uint32_t*>(
                    gated_out_bf16 + (uint64_t(tok) * kGdnHvQ4 + h) * 128u
                );
                const uint32_t u0 = __hip_atomic_load(
                    &g_dst_u32[lane >> 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
                );
                const uint32_t u1 = __hip_atomic_load(
                    &g_dst_u32[32u + (lane >> 1)], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
                );
                const float c_bf0 = bf16_para_f32(uint16_t((lane & 1u) ? (u0 >> 16) : u0));
                const float c_bf1 = bf16_para_f32(uint16_t((lane & 1u) ? (u1 >> 16) : u1));
                const float c_sq = reduzir_soma_wave64(fmaf(c_bf0, c_bf0, c_bf1 * c_bf1));
                const float inv_rms = rsqrtf(c_sq * (1.0f / 128.0f) + 1e-6f);
                const float n0 = bf16_para_f32(f32_para_bf16_rne(c_bf0 * inv_rms)) * w_n0;
                const float n1 = bf16_para_f32(f32_para_bf16_rne(c_bf1 * inv_rms)) * w_n1;
                const uint16_t* row_qkvzba_tok = qkvzba + uint64_t(tok) * 12352u;
                const float z0 = bf16_para_f32(row_qkvzba_tok[z_base + lane]);
                const float z1 = bf16_para_f32(row_qkvzba_tok[z_base + lane + 64u]);
                const float g0 = bf16_para_f32(f32_para_bf16_rne(n0)) * (1.0f / (1.0f + expf(-z0)));
                const float g1 = bf16_para_f32(f32_para_bf16_rne(n1)) * (1.0f / (1.0f + expf(-z1)));
                const float g0_par = dpp_mover_f32<kDppXor1>(g0);
                const float g1_par = dpp_mover_f32<kDppXor1>(g1);
                if ((lane & 1u) == 0u) {
                    const uint32_t out_u0 =
                        uint32_t(f32_para_bf16_rne(g0)) | (uint32_t(f32_para_bf16_rne(g0_par)) << 16);
                    const uint32_t out_u1 =
                        uint32_t(f32_para_bf16_rne(g1)) | (uint32_t(f32_para_bf16_rne(g1_par)) << 16);
                    __hip_atomic_store(&g_dst_u32[lane >> 1], out_u0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&g_dst_u32[32u + (lane >> 1)], out_u1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
    } else {
        (void)w_norm_bf16;
        (void)tile_cnt_u32;
    }
}

// 11b. Macro-Kernel GDN single-launch com RMSNorm+gate fundido + Deferred Register-Replay (`B=8` -> 256 CTAs):
//      1 único lançamento por camada GDN, 0 escritas em `s_snaps`, 0 escrita final de `S_T`, 0-ULP bit-exato!
// @llmdoc Ciclo 5A (ABI v16): `Block=512, Occ=2`, `<= 128 VGPRs`, `0` spill, `0 ds_bpermute`, `swizzle_xcd8_linear`.
__global__ __launch_bounds__(512, 2) void kernel_q4_gdn_passo_fundido_replay_lote_bf16(
    const uint16_t* __restrict__ qkvzba,
    const uint64_t* __restrict__ conv_ptrs,
    const uint16_t* __restrict__ w_conv,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ w_norm_bf16,
    const uint64_t* __restrict__ s_ptrs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ dev_gdn_replay_n,
    const int32_t* __restrict__ dev_gdn_buf_idx,
    float* __restrict__ gdn_replay_buf_camada,
    uint16_t* __restrict__ gated_out_bf16,
    uint32_t n_vagas,
    uint32_t T_cap,
    uint32_t B,
    uint32_t T
) {
    if (blockIdx.x >= kGdnHvQ4 || blockIdx.y >= B) return;
    const uint32_t wg_lin = blockIdx.y * kGdnHvQ4 + blockIdx.x;
    const uint32_t wg_swz = swizzle_xcd8_linear(wg_lin, kGdnHvQ4 * B);
    const uint32_t req = uint32_t(__builtin_amdgcn_readfirstlane(int(wg_swz >> 5)));
    const uint32_t h = uint32_t(__builtin_amdgcn_readfirstlane(int(wg_swz & 31u)));

    const uint32_t hk = h >> 1;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;
    const uint32_t dv_f4 = tid & 31u;
    const uint32_t k_grp = tid >> 5;
    const uint32_t dk_base = k_grp * 8u;

    const int32_t slot_raw = __builtin_amdgcn_readfirstlane(slot_ids[req]);
    const uint32_t slot_valido = (slot_raw >= 0 && uint32_t(slot_raw) < n_vagas) ? 1u : 0u;
    const uint32_t slot = slot_valido ? uint32_t(slot_raw) : 0u;
    const int32_t n_rep_raw = slot_valido ? __builtin_amdgcn_readfirstlane(dev_gdn_replay_n[slot]) : 0;
    const uint32_t n_rep = (n_rep_raw > 0)
        ? ((uint32_t(n_rep_raw) <= T_cap) ? uint32_t(n_rep_raw) : T_cap)
        : 0u;
    const uint32_t b_prev = slot_valido ? (uint32_t(__builtin_amdgcn_readfirstlane(dev_gdn_buf_idx[slot])) & 1u) : 0u;
    const uint32_t b_cur = b_prev ^ 1u;

    // L2-before-NT rigoroso: emite loads tiny L2 (`a_log`, `dt_bias`, `w_norm`) ANTES dos 8 loads NT de `S`!
    uint16_t alog_bf = 0u;
    float dtb = 0.0f;
    if (wave_s == 4u && lane == 0u) {
        alog_bf = a_log_bf16[h];
        dtb = bf16_para_f32(dt_bias_bf16[h]);
    }
    uint16_t wn0_bf = 0u;
    uint16_t wn1_bf = 0u;
    if (wave_s == 0u) {
        wn0_bf = w_norm_bf16[lane];
        wn1_bf = w_norm_bf16[lane + 64u];
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" ::: "memory");

    PtrGlobal<F32x4> s_row_f4 = reinterpret_cast<PtrGlobal<F32x4>>(
        reinterpret_cast<PtrGlobal<float>>(s_ptrs[req]) + uint64_t(h) * 16384u
    ) + uint64_t(dk_base) * 32u + dv_f4;

    float4 s_reg[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        s_reg[i] = carregar_f4_nt(s_row_f4 + i * 32u);
    }
    __builtin_amdgcn_sched_barrier(0);

    if (n_rep > 0u) {
        const uint64_t base_prev_f4 =
            ((uint64_t(b_prev) * n_vagas + slot) * T_cap * kGdnHvQ4 + h) * kGdnReplayStrideF4Q4;
        const uint64_t passo_tok_f4 = uint64_t(kGdnHvQ4) * kGdnReplayStrideF4Q4;
        const float4* __restrict__ rep_all_f4 = reinterpret_cast<const float4*>(gdn_replay_buf_camada);
        #pragma unroll 1
        for (uint32_t jr = 0u; jr < n_rep; ++jr) {
            const float4* rec_f4 = rep_all_f4 + base_prev_f4 + uint64_t(jr) * passo_tok_f4;
            const float dec_r = __uint_as_float(
                __builtin_amdgcn_readfirstlane(__float_as_uint(reinterpret_cast<const float*>(rec_f4)[0]))
            );
            const float4 delta_r = rec_f4[33u + dv_f4];
            const uint32_t k_f4_off = 1u + (k_grp << 1);
            const float4 kv0_r = rec_f4[k_f4_off];
            const float4 kv1_r = rec_f4[k_f4_off + 1u];
            const float kv_r[8] = {kv0_r.x, kv0_r.y, kv0_r.z, kv0_r.w, kv1_r.x, kv1_r.y, kv1_r.z, kv1_r.w};
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float kv = kv_r[i];
                s_reg[i].x *= dec_r;
                s_reg[i].y *= dec_r;
                s_reg[i].z *= dec_r;
                s_reg[i].w *= dec_r;
                s_reg[i].x = fmaf(kv, delta_r.x, s_reg[i].x);
                s_reg[i].y = fmaf(kv, delta_r.y, s_reg[i].y);
                s_reg[i].z = fmaf(kv, delta_r.z, s_reg[i].z);
                s_reg[i].w = fmaf(kv, delta_r.w, s_reg[i].w);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            armazenar_f4_nt(s_row_f4 + i * 32u, s_reg[i]);
        }
    }

    __shared__ alignas(16) float lds_q[128];
    __shared__ alignas(16) float lds_k[128];
    __shared__ float lds_v[128];
    __shared__ alignas(16) float lds_delta[128];
    __shared__ union {
        float f[16][132];
        float4 f4[16][33];
    } lds_red;
    __shared__ float lds_decay;
    __shared__ float lds_beta;

    const float neg_exp_alog = (wave_s == 4u && lane == 0u) ? -expf(bf16_para_f32(alog_bf)) : 0.0f;
    const float w_n0 = (wave_s == 0u) ? bf16_para_f32(wn0_bf) : 0.0f;
    const float w_n1 = (wave_s == 0u) ? bf16_para_f32(wn1_bf) : 0.0f;

    PtrGlobalConst<uint16_t> conv_slot = reinterpret_cast<PtrGlobalConst<uint16_t>>(conv_ptrs[req]);
    const uint16_t* qkvzba_req = qkvzba + uint64_t(req) * T * 12352u;
    uint16_t* gated_req = gated_out_bf16 + uint64_t(req) * T * 4096u;
    const uint64_t base_cur_f4 =
        ((uint64_t(b_cur) * n_vagas + slot) * T_cap * kGdnHvQ4 + h) * kGdnReplayStrideF4Q4;
    const uint64_t passo_tok_f4 = uint64_t(kGdnHvQ4) * kGdnReplayStrideF4Q4;

    #pragma unroll 1
    for (uint32_t j = 0u; j < T; ++j) {
        const uint16_t* row_qkvzba = qkvzba_req + uint32_t(j) * 12352u;

        if (wave_s == 0u) {
            const float q0 = gdn_conv1d_silu_canal_inline_q4(conv_slot, qkvzba_req, w_conv, hk * 128u + lane, j);
            const float q1 = gdn_conv1d_silu_canal_inline_q4(conv_slot, qkvzba_req, w_conv, hk * 128u + lane + 64u, j);
            const float q_sq = reduzir_soma_wave64(fmaf(q0, q0, q1 * q1));
            const float q_inv = rsqrtf(q_sq + 1e-6f) * 0.08838834764831845f;
            lds_q[lane] = q0 * q_inv;
            lds_q[lane + 64u] = q1 * q_inv;
        } else if (wave_s == 1u) {
            const float k0 = gdn_conv1d_silu_canal_inline_q4(conv_slot, qkvzba_req, w_conv, 2048u + hk * 128u + lane, j);
            const float k1 = gdn_conv1d_silu_canal_inline_q4(conv_slot, qkvzba_req, w_conv, 2048u + hk * 128u + lane + 64u, j);
            const float k_sq = reduzir_soma_wave64(fmaf(k0, k0, k1 * k1));
            const float k_inv = rsqrtf(k_sq + 1e-6f);
            lds_k[lane] = k0 * k_inv;
            lds_k[lane + 64u] = k1 * k_inv;
        } else if (wave_s == 2u) {
            lds_v[lane] = gdn_conv1d_silu_canal_inline_q4(conv_slot, qkvzba_req, w_conv, 4096u + h * 128u + lane, j);
        } else if (wave_s == 3u) {
            lds_v[lane + 64u] = gdn_conv1d_silu_canal_inline_q4(
                conv_slot, qkvzba_req, w_conv, 4096u + h * 128u + lane + 64u, j
            );
        } else if (wave_s == 4u && lane == 0u) {
            const float b_raw = bf16_para_f32(row_qkvzba[12288u + h]);
            const float a_raw = bf16_para_f32(row_qkvzba[12320u + h]);
            const float x_sp = a_raw + dtb;
            const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            lds_decay = expf(neg_exp_alog * sp);
            lds_beta = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-b_raw))));
        }
        __syncthreads();  // Barreira A (1/4)

        const float dec = lds_decay;
        const float beta = lds_beta;

        const float4 kv4_0 = *reinterpret_cast<const float4*>(lds_k + dk_base);
        const float4 kv4_1 = *reinterpret_cast<const float4*>(lds_k + dk_base + 4u);
        const float kv_arr[8] = {kv4_0.x, kv4_0.y, kv4_0.z, kv4_0.w, kv4_1.x, kv4_1.y, kv4_1.z, kv4_1.w};

        float4 pred_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float kv = kv_arr[i];
            s_reg[i].x *= dec;
            s_reg[i].y *= dec;
            s_reg[i].z *= dec;
            s_reg[i].w *= dec;
            pred_part.x = fmaf(kv, s_reg[i].x, pred_part.x);
            pred_part.y = fmaf(kv, s_reg[i].y, pred_part.y);
            pred_part.z = fmaf(kv, s_reg[i].z, pred_part.z);
            pred_part.w = fmaf(kv, s_reg[i].w, pred_part.w);
        }
        lds_red.f4[k_grp][dv_f4] = pred_part;
        __syncthreads();  // Barreira B (2/4)

        if (wave_s < 2u) {
            float pred = 0.0f;
            #pragma unroll 4
            for (uint32_t r = 0u; r < 16u; ++r) {
                pred += lds_red.f[r][tid];
            }
            lds_delta[tid] = beta * (lds_v[tid] - pred);
        }
        __syncthreads();  // Barreira C (3/4): `lds_k`, `lds_delta` e `dec` prontos!

        if (slot_valido && j < T_cap) {
            float4* dst_f4 = reinterpret_cast<float4*>(gdn_replay_buf_camada) + base_cur_f4 + uint64_t(j) * passo_tok_f4;
            if (wave_s == 6u) {
                if (lane < 32u) {
                    dst_f4[1u + lane] = reinterpret_cast<const float4*>(lds_k)[lane];
                } else {
                    const uint32_t l32 = lane - 32u;
                    dst_f4[33u + l32] = reinterpret_cast<const float4*>(lds_delta)[l32];
                }
            } else if (wave_s == 7u && lane == 0u) {
                dst_f4[0] = make_float4(dec, 0.0f, 0.0f, 0.0f);
            }
        }

        const float4 delta = reinterpret_cast<const float4*>(lds_delta)[dv_f4];
        const float4 qv4_0 = *reinterpret_cast<const float4*>(lds_q + dk_base);
        const float4 qv4_1 = *reinterpret_cast<const float4*>(lds_q + dk_base + 4u);
        const float qv_arr[8] = {qv4_0.x, qv4_0.y, qv4_0.z, qv4_0.w, qv4_1.x, qv4_1.y, qv4_1.z, qv4_1.w};
        float4 core_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float kv = kv_arr[i];
            const float qv = qv_arr[i];
            s_reg[i].x = fmaf(kv, delta.x, s_reg[i].x);
            s_reg[i].y = fmaf(kv, delta.y, s_reg[i].y);
            s_reg[i].z = fmaf(kv, delta.z, s_reg[i].z);
            s_reg[i].w = fmaf(kv, delta.w, s_reg[i].w);
            core_part.x = fmaf(qv, s_reg[i].x, core_part.x);
            core_part.y = fmaf(qv, s_reg[i].y, core_part.y);
            core_part.z = fmaf(qv, s_reg[i].z, core_part.z);
            core_part.w = fmaf(qv, s_reg[i].w, core_part.w);
        }
        lds_red.f4[k_grp][dv_f4] = core_part;
        __syncthreads();  // Barreira D (4/4)

        if (wave_s == 0u) {
            const uint32_t z_base = 8192u + h * 128u;
            const uint16_t z0_bf = row_qkvzba[z_base + lane];
            const uint16_t z1_bf = row_qkvzba[z_base + lane + 64u];
            __builtin_amdgcn_sched_barrier(0);
            float core0 = 0.0f;
            float core1 = 0.0f;
            #pragma unroll 4
            for (uint32_t r = 0u; r < 16u; ++r) {
                core0 += lds_red.f[r][lane];
                core1 += lds_red.f[r][lane + 64u];
            }
            const float c_bf0 = bf16_para_f32(f32_para_bf16_rne(core0));
            const float c_bf1 = bf16_para_f32(f32_para_bf16_rne(core1));
            const float c_sq = reduzir_soma_wave64(fmaf(c_bf0, c_bf0, c_bf1 * c_bf1));
            const float inv_rms = rsqrtf(c_sq * (1.0f / 128.0f) + 1e-6f);
            const float n0 = bf16_para_f32(f32_para_bf16_rne(c_bf0 * inv_rms)) * w_n0;
            const float n1 = bf16_para_f32(f32_para_bf16_rne(c_bf1 * inv_rms)) * w_n1;
            const float z0 = bf16_para_f32(z0_bf);
            const float z1 = bf16_para_f32(z1_bf);
            const float g0 = bf16_para_f32(f32_para_bf16_rne(n0)) * (1.0f / (1.0f + expf(-z0)));
            const float g1 = bf16_para_f32(f32_para_bf16_rne(n1)) * (1.0f / (1.0f + expf(-z1)));
            uint16_t* g_dst = gated_req + (j * kGdnHvQ4 + h) * 128u;
            g_dst[lane] = f32_para_bf16_rne(g0);
            g_dst[lane + 64u] = f32_para_bf16_rne(g1);
        }
    }
    // ZERO escrita final de `S_T`.
}

// 11c. Flush sob demanda do Deferred Register-Replay Qwen4 (`Grid = (32, n_camadas, n_slots)`, `Block = 512`):
//      Aplica os `n_rep` passos pendentes em `estado_S` com 0-ULP bit-exato para slots com `dev_gdn_replay_n[slot] > 0`.
// @llmdoc Ciclo 5A (ABI v16): garante consistência de `estado_S` em HBM3 antes de Tier-2 RAM, prefill incremental,
//         evicção, árvore M=16, caminho legado ou debug. No-op imediato para slots com `n_rep <= 0`.
__global__ __launch_bounds__(512, 2) void kernel_q4_gdn_commit_replay_aplicar(
    const uint64_t* __restrict__ gdn_s_base_ptrs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ dev_gdn_replay_n,
    const int32_t* __restrict__ dev_gdn_buf_idx,
    const float* __restrict__ gdn_replay_buf_all,
    uint32_t n_camadas_gdn,
    uint32_t n_vagas,
    uint32_t T_cap,
    uint32_t n_slots
) {
    const uint32_t h = blockIdx.x;
    const uint32_t camada = blockIdx.y;
    const uint32_t idx_s = blockIdx.z;
    if (h >= kGdnHvQ4 || camada >= n_camadas_gdn || idx_s >= n_slots) return;

    const int32_t slot_raw = __builtin_amdgcn_readfirstlane(slot_ids[idx_s]);
    if (slot_raw < 0 || uint32_t(slot_raw) >= n_vagas) return;
    const uint32_t slot = uint32_t(slot_raw);

    const int32_t n_rep_raw = __builtin_amdgcn_readfirstlane(dev_gdn_replay_n[slot]);
    if (n_rep_raw <= 0) return;
    const uint32_t n_rep = (uint32_t(n_rep_raw) <= T_cap) ? uint32_t(n_rep_raw) : T_cap;
    const uint32_t b_prev = uint32_t(__builtin_amdgcn_readfirstlane(dev_gdn_buf_idx[slot])) & 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t dv_f4 = tid & 31u;
    const uint32_t k_grp = tid >> 5;
    const uint32_t dk_base = k_grp * 8u;

    PtrGlobal<F32x4> s_row_f4 = reinterpret_cast<PtrGlobal<F32x4>>(
        reinterpret_cast<PtrGlobal<float>>(gdn_s_base_ptrs[uint64_t(camada) * n_vagas + slot]) + uint64_t(h) * 16384u
    ) + uint64_t(dk_base) * 32u + dv_f4;

    float4 s_reg[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        s_reg[i] = carregar_f4_nt(s_row_f4 + i * 32u);
    }

    const uint64_t camada_stride_f4 = 2ull * uint64_t(n_vagas) * T_cap * kGdnHvQ4 * kGdnReplayStrideF4Q4;
    const uint64_t base_prev_f4 =
        uint64_t(camada) * camada_stride_f4 +
        ((uint64_t(b_prev) * n_vagas + slot) * T_cap * kGdnHvQ4 + h) * kGdnReplayStrideF4Q4;
    const uint64_t passo_tok_f4 = uint64_t(kGdnHvQ4) * kGdnReplayStrideF4Q4;
    const float4* __restrict__ rep_all_f4 = reinterpret_cast<const float4*>(gdn_replay_buf_all);

    #pragma unroll 1
    for (uint32_t jr = 0u; jr < n_rep; ++jr) {
        const float4* rec_f4 = rep_all_f4 + base_prev_f4 + uint64_t(jr) * passo_tok_f4;
        const float dec_r = __uint_as_float(
            __builtin_amdgcn_readfirstlane(__float_as_uint(reinterpret_cast<const float*>(rec_f4)[0]))
        );
        const float4 delta_r = rec_f4[33u + dv_f4];
        const uint32_t k_f4_off = 1u + (k_grp << 1);
        const float4 kv0_r = rec_f4[k_f4_off];
        const float4 kv1_r = rec_f4[k_f4_off + 1u];
        const float kv_r[8] = {kv0_r.x, kv0_r.y, kv0_r.z, kv0_r.w, kv1_r.x, kv1_r.y, kv1_r.z, kv1_r.w};
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float kv = kv_r[i];
            s_reg[i].x *= dec_r;
            s_reg[i].y *= dec_r;
            s_reg[i].z *= dec_r;
            s_reg[i].w *= dec_r;
            s_reg[i].x = fmaf(kv, delta_r.x, s_reg[i].x);
            s_reg[i].y = fmaf(kv, delta_r.y, s_reg[i].y);
            s_reg[i].z = fmaf(kv, delta_r.z, s_reg[i].z);
            s_reg[i].w = fmaf(kv, delta_r.w, s_reg[i].w);
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        armazenar_f4_nt(s_row_f4 + i * 32u, s_reg[i]);
    }
}

// 11d. Zera `dev_gdn_replay_n[slot] = 0` após `kernel_q4_gdn_commit_replay_aplicar`.
// @llmdoc Ciclo 5A (ABI v16): `Grid = (1)`, `Block = 64`, ordem total cross-CTA garantida na stream.
__global__ __launch_bounds__(64, 4) void kernel_q4_gdn_zerar_replay_slots(
    const int32_t* __restrict__ slot_ids,
    int32_t* __restrict__ dev_gdn_replay_n,
    uint32_t n_vagas,
    uint32_t n_slots
) {
    for (uint32_t idx = threadIdx.x; idx < n_slots; idx += 64u) {
        const int32_t slot = slot_ids[idx];
        if (slot >= 0 && uint32_t(slot) < n_vagas) {
            dev_gdn_replay_n[slot] = 0;
        }
    }
}

// 11e. Atualiza metadados ping-pong de replay GDN Qwen4 em GPU (`0` host sync, `0` rollback de `estado_S`!).
// @llmdoc Ciclo 5A (ABI v16): `Grid = (1)`, `Block = 64` (`B <= 8`), imune a `slot < 0` (padding) e duplicatas.
__global__ __launch_bounds__(64, 4) void kernel_q4_marcar_gdn_replay_batched(
    const int32_t* __restrict__ aceitos_por_req,
    const int32_t* __restrict__ slot_ids,
    int32_t* __restrict__ dev_gdn_replay_n,
    int32_t* __restrict__ dev_gdn_buf_idx,
    uint32_t n_vagas,
    uint32_t B,
    uint32_t T
) {
    if (threadIdx.x != 0u) return;
    for (uint32_t req = 0u; req < B; ++req) {
        const int32_t slot = slot_ids[req];
        if (slot < 0 || uint32_t(slot) >= n_vagas) continue;
        bool duplicado = false;
        for (uint32_t prev = 0u; prev < req; ++prev) {
            if (slot_ids[prev] == slot) {
                duplicado = true;
                break;
            }
        }
        if (duplicado) continue;
        // Falha fail-loud do verificador (ex.: NaN/+Inf grava `num_aceitos == 0`): o replay anterior já foi consumido e gravado em `S` neste passo, portanto zera `dev_gdn_replay_n[slot]` sem promover o buffer novo.
        const int32_t ac_raw = aceitos_por_req[req];
        if (ac_raw <= 0) {
            dev_gdn_replay_n[slot] = 0;
            continue;
        }
        const uint32_t aceitos = clampear_aceitos_req_q4(ac_raw, T);
        dev_gdn_replay_n[slot] = int32_t(aceitos);
        dev_gdn_buf_idx[slot] = (dev_gdn_buf_idx[slot] ^ 1) & 1;
    }
}

// =================================================================================================
// 12. T5b QWEN4: `gemm_skinny_duplo` BF16 (QSA `qkv+idx`, PLE `key+val`, ZERO rocBLAS NO MEGA-GRAFO B=1)
// =================================================================================================

// 12a. T5b — GEMM Skinny Duplo BF16 (`C1 = A @ W1^T`, `C2 = A @ W2^T` em 1 único lançamento, zero cópia de peso HBM3!):
//      Funde QSA `qkv_proj [9216, 2048] + idx_proj [640, 2048]` (`-13` lançamentos/passo em B=1 MTP3!) e
//      PLE `key_proj [8192, 2048] + value_proj [2048, 2048]` (elimina 2 rocBLAS + 1 lançamento!).
// @llmdoc T5b-Qwen4 `L==1` GEMM skinny duplo BF16 (ABI v17): `Block=256, Occ=4`, 0 LDS, 0 barreiras, `carregar_u4_nt` se `NT_W`.
__global__ __launch_bounds__(256, 4) void kernel_q4_gemm_skinny_duplo_l1_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    const uint32_t bid = blockIdx.x;
    const bool eh_seg = (bid >= blks1);
    const uint32_t blk_loc = eh_seg ? (bid - blks1) : bid;
    const uint32_t N = eh_seg ? N2 : N1;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t n = blk_loc * 4u + wave;
    if (n >= N) return;

    const uint4* a_u4 = reinterpret_cast<const uint4*>(A);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + uint64_t(n) * K);
    const uint32_t k_u4_total = K >> 3;

    float acc = 0.0f;
    for (uint32_t k_u4 = lane; k_u4 < k_u4_total; k_u4 += 64u) {
        const uint4 wv = carregar_u4_nt(w_u4 + k_u4);
        acc = dot_u4_bf16_acc(a_u4[k_u4], wv, acc);
    }
    acc = reduzir_soma_wave64(acc);

    if (lane == 0u) {
        C[n] = f32_para_bf16_rne(acc);
    }
}

// @llmdoc T5b-Qwen4 GEMM skinny duplo quente `2<=L<=16` (QSA `9216+640 = 616 CTAs` e PLE `8192+2048 = 640 CTAs`, `K=2048`):
//         `Block=512`, `K_TILE=512`, `ds_write_b128` XOR 0-conflito, `Occ=3` em `L<=4` (768 slots >= 640 CTAs, 1 onda).
template <uint32_t L_CAP>
__global__ __launch_bounds__(512, (L_CAP == 4u) ? 3 : 2) void kernel_q4_gemm_skinny_duplo_mfma_sk8_k512_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t L,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    static_assert(L_CAP == 4u || L_CAP == 8u || L_CAP == 16u, "L_CAP must be 4, 8 or 16");
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t U64_STRIDE = 128u;
    constexpr uint32_t A_LOADS = (L_CAP == 16u) ? 2u : 1u;

    const uint32_t bid = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const bool eh_seg = (bid >= blks1);
    const uint32_t n_base = (eh_seg ? (bid - blks1) : bid) * 16u;
    const uint32_t N = eh_seg ? N2 : N1;
    if (n_base >= N) return;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_CAP][64];
                uint64_t u64[L_CAP][U64_STRIDE];
            } a;
            union {
                uint4 u4[16][64];
                uint64_t u64[16][U64_STRIDE];
            } w;
        } tiles;
        float red[8][L_CAP][16];
    } lds;

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t col_u4 = lane;
    const uint32_t col_u4_sw = col_u4 ^ wave_s;
    const uint32_t wave_u64_base = wave_s * 16u;
    const uint32_t n_ktiles = K >> 9;

    const uint32_t n_glob0 = n_base + wave_s;
    const uint32_t n_glob1 = n_base + wave_s + 8u;
    const uint32_t w_row0 = wave_s;
    const uint32_t w_row1 = wave_s + 8u;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K);
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K);

    const uint32_t a_safe0 = (wave_s < L) ? wave_s : 0u;
    const uint4* a_ptr0 = reinterpret_cast<const uint4*>(A + uint64_t(a_safe0) * K) + col_u4;
    const uint32_t a_safe1 = (wave_s + 8u < L) ? (wave_s + 8u) : 0u;
    const uint4* a_ptr1 = reinterpret_cast<const uint4*>(A + uint64_t(a_safe1) * K) + col_u4;

    auto carregar_a = [&](uint32_t k_off, uint4 (&dst)[A_LOADS]) {
        const uint32_t u4_off = k_off >> 3;
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) {
                dst[0] = a_ptr0[u4_off];
            }
        } else if constexpr (A_LOADS == 1u) {
            dst[0] = a_ptr0[u4_off];
        } else {
            dst[0] = a_ptr0[u4_off];
            dst[1] = a_ptr1[u4_off];
        }
    };

    auto carregar_w_nt = [&](uint32_t k_off, uint4 (&dst)[2]) {
        const uint32_t u4_off = (k_off >> 3) + col_u4;
        dst[0] = carregar_u4_nt(w_ptr0 + u4_off);
        dst[1] = carregar_u4_nt(w_ptr1 + u4_off);
    };

    uint4 reg_a[A_LOADS];
    uint4 w_a[2];
    uint4 w_b[2];

    const uint32_t a_row = (L_CAP == 4u) ? (off16 & 3u) : ((L_CAP == 8u) ? (off16 & 7u) : off16);
    const uint32_t a_row_sw7 = a_row & 7u;
    const uint32_t a_row_hi = a_row >> 3;
    const uint32_t off16_sw7 = off16 & 7u;
    const uint32_t off16_hi = off16 >> 3;

    auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t k_a_next, bool tem_a_next,
                              uint4 (&w_pref)[2], uint32_t k_w_pref, bool tem_w_pref) {
        lds.tiles.w.u4[w_row0][col_u4_sw] = w_cur[0];
        lds.tiles.w.u4[w_row1][col_u4_sw] = make_uint4(w_cur[1].z, w_cur[1].w, w_cur[1].x, w_cur[1].y);
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) {
                lds.tiles.a.u4[wave_s][col_u4_sw] = reg_a[0];
            }
        } else {
            lds.tiles.a.u4[wave_s][col_u4_sw] = reg_a[0];
            if constexpr (A_LOADS == 2u) {
                lds.tiles.a.u4[wave_s + 8u][col_u4_sw] =
                    make_uint4(reg_a[1].z, reg_a[1].w, reg_a[1].x, reg_a[1].y);
            }
        }
        __syncthreads();

        if (tem_a_next) {
            carregar_a(k_a_next, reg_a);
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            carregar_w_nt(k_w_pref, w_pref);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; mk += 2u) {
            const uint32_t col_u64_0 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t col_u64_1 = col_u64_0 + 4u;
            const uint32_t u64_w0 = (((col_u64_0 >> 1) ^ off16_sw7) << 1) | ((col_u64_0 & 1u) ^ off16_hi);
            const uint32_t u64_a0 = (((col_u64_0 >> 1) ^ a_row_sw7) << 1) | ((col_u64_0 & 1u) ^ a_row_hi);
            const uint32_t u64_w1 = (((col_u64_1 >> 1) ^ off16_sw7) << 1) | ((col_u64_1 & 1u) ^ off16_hi);
            const uint32_t u64_a1 = (((col_u64_1 >> 1) ^ a_row_sw7) << 1) | ((col_u64_1 & 1u) ^ a_row_hi);
            const BF16x4 b_w0 = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_w0]);
            const BF16x4 a_x0 = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[a_row][u64_a0]);
            const BF16x4 b_w1 = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_w1]);
            const BF16x4 a_x1 = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[a_row][u64_a1]);
            acc = mfma_par_bf16x4_16x16x32_cdna4(a_x0, a_x1, b_w0, b_w1, acc);
        }
        __syncthreads();
    };

    if (n_ktiles == 4u) {
        if constexpr (L_CAP == 4u) {
            carregar_a(0u, reg_a);
            asm volatile("" ::: "memory");
            carregar_w_nt(0u, w_a);
            carregar_w_nt(1u * K_TILE, w_b);
            executar_passo(w_a, 1u * K_TILE, true,  w_a, 2u * K_TILE, true);
            executar_passo(w_b, 2u * K_TILE, true,  w_b, 3u * K_TILE, true);
            executar_passo(w_a, 3u * K_TILE, true,  w_a, 0u,          false);
            executar_passo(w_b, 0u,          false, w_b, 0u,          false);
        } else {
            auto computar_mfma = [&]() {
                #pragma unroll
                for (uint32_t mk = 0u; mk < 4u; mk += 2u) {
                    const uint32_t col_u64_0 = wave_u64_base + (mk << 2) + grupo;
                    const uint32_t col_u64_1 = col_u64_0 + 4u;
                    const uint32_t u64_w0 = (((col_u64_0 >> 1) ^ off16_sw7) << 1) | ((col_u64_0 & 1u) ^ off16_hi);
                    const uint32_t u64_a0 = (((col_u64_0 >> 1) ^ a_row_sw7) << 1) | ((col_u64_0 & 1u) ^ a_row_hi);
                    const uint32_t u64_w1 = (((col_u64_1 >> 1) ^ off16_sw7) << 1) | ((col_u64_1 & 1u) ^ off16_hi);
                    const uint32_t u64_a1 = (((col_u64_1 >> 1) ^ a_row_sw7) << 1) | ((col_u64_1 & 1u) ^ a_row_hi);
                    const BF16x4 b_w0 = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_w0]);
                    const BF16x4 a_x0 = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[a_row][u64_a0]);
                    const BF16x4 b_w1 = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_w1]);
                    const BF16x4 a_x1 = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[a_row][u64_a1]);
                    acc = mfma_par_bf16x4_16x16x32_cdna4(a_x0, a_x1, b_w0, b_w1, acc);
                }
            };

            uint4 ra0[A_LOADS], ra1[A_LOADS], ra2[A_LOADS], ra3[A_LOADS];
            carregar_a(0u * K_TILE, ra0);
            carregar_a(1u * K_TILE, ra1);
            carregar_a(2u * K_TILE, ra2);
            carregar_a(3u * K_TILE, ra3);
            asm volatile("" ::: "memory");
            uint4 w0[2], w1[2], w2[2], w3[2];
            carregar_w_nt(0u * K_TILE, w0);
            carregar_w_nt(1u * K_TILE, w1);
            carregar_w_nt(2u * K_TILE, w2);
            carregar_w_nt(3u * K_TILE, w3);

            auto passo_l8_16 = [&](const uint4 (&wc)[2], const uint4 (&ra_v)[A_LOADS]) {
                lds.tiles.w.u4[w_row0][col_u4_sw] = wc[0];
                lds.tiles.w.u4[w_row1][col_u4_sw] = make_uint4(wc[1].z, wc[1].w, wc[1].x, wc[1].y);
                lds.tiles.a.u4[wave_s][col_u4_sw] = ra_v[0];
                if constexpr (A_LOADS == 2u) {
                    lds.tiles.a.u4[wave_s + 8u][col_u4_sw] =
                        make_uint4(ra_v[1].z, ra_v[1].w, ra_v[1].x, ra_v[1].y);
                }
                __syncthreads();
                computar_mfma();
                __syncthreads();
            };
            passo_l8_16(w0, ra0);
            passo_l8_16(w1, ra1);
            passo_l8_16(w2, ra2);
            passo_l8_16(w3, ra3);
        }
    } else {
        carregar_a(0u, reg_a);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        if (n_ktiles > 1u) {
            carregar_w_nt(K_TILE, w_b);
        }
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_passo(w_a, (kt + 1u) * K_TILE, true,
                           w_a, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles));
            executar_passo(w_b, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles),
                           w_b, (kt + 3u) * K_TILE, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_passo(w_a, 0u, false, w_a, 0u, false);
        }
    }

    if constexpr (L_CAP == 4u) {
        if (grupo == 0u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][reg][off16] = acc[reg];
            }
        }
    } else if constexpr (L_CAP == 8u) {
        if (grupo < 2u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
            }
        }
    } else {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l_loc = (grupo << 2) + reg;
            lds.red[wave_s][l_loc][off16] = acc[reg];
        }
    }
    __syncthreads();

    if (tid < L * 16u) {
        const uint32_t l_loc = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float s0 = (lds.red[0][l_loc][n_loc] + lds.red[1][l_loc][n_loc]) +
                             (lds.red[2][l_loc][n_loc] + lds.red[3][l_loc][n_loc]);
            const float s1 = (lds.red[4][l_loc][n_loc] + lds.red[5][l_loc][n_loc]) +
                             (lds.red[6][l_loc][n_loc] + lds.red[7][l_loc][n_loc]);
            C[uint64_t(l_loc) * N + n_glob] = f32_para_bf16_rne(s0 + s1);
        }
    }
}

// @llmdoc Onda 4A GEMM skinny duplo `17<=L<=32` (`B=5..8`): `N_COLS=48` (`SK4×SN3`, `Block=768`, `56 KiB` LDS,
//         `214 CTAs <= 256` em `qkv` 8192+2048 = 1 onda, `lds_a[2]`, `lds.w[12]`, depth-4 NT em `K=2048`, 0-ULP).
__global__ __launch_bounds__(768, 1) void kernel_q4_gemm_skinny_duplo_mfma_sk4n3_k256_l32_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t L,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    constexpr uint32_t K_TILE = 256u;

    const uint32_t bid = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const bool eh_seg = (bid >= blks1);
    const uint32_t n_base = (eh_seg ? (bid - blks1) : bid) * 48u;
    const uint32_t N = eh_seg ? N2 : N1;
    if (n_base >= N) return;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t w_n = wave_s >> 2;
    const uint32_t w_k = wave_s & 3u;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        uint4 u4[32][32];
        uint64_t u64[32][64];
    } lds_a[2];
    __shared__ union {
        union {
            uint4 u4[12][16][8];
            uint64_t u64[12][16][16];
        } w;
        float red[4][32][48];
    } lds;

    const uint32_t n_ktiles = K >> 8;

    const uint32_t a_row0 = tid >> 5;
    const uint32_t a_col_u4 = tid & 31u;
    const uint32_t a_u4_sw0 = a_col_u4 ^ (a_row0 & 15u);
    const bool a_trocar0_s = ((wave_s & 4u) != 0u);
    const uint4* a_ptr0 = reinterpret_cast<const uint4*>(A + uint64_t(a_row0 < L ? a_row0 : 0u) * K) + a_col_u4;

    const bool tem_a1_s = (wave_s < 4u);
    const uint32_t a_row1 = a_row0 + 24u;
    const uint32_t a_u4_sw1 = a_col_u4 ^ (a_row1 & 15u);
    const uint4* a_ptr1 = reinterpret_cast<const uint4*>(A + uint64_t(a_row1 < L ? a_row1 : 0u) * K) + a_col_u4;

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_u4_sw = w_c_u4 ^ w_r_sub;
    const uint32_t wn_row_base = w_n * 16u;
    const uint32_t wk_u64_base = w_k * 16u;

    const uint32_t n_glob0 = n_base + wn_row_base + r0;
    const uint32_t n_glob1 = n_base + wn_row_base + r1;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;

    auto carregar_a = [&](uint32_t kt, uint4& r0v, uint4& r1v) {
        const uint32_t off = (kt * K_TILE) >> 3;
        r0v = a_ptr0[off];
        if (tem_a1_s) r1v = a_ptr1[off];
    };
    auto gravar_a = [&](uint32_t buf, const uint4& r0v, const uint4& r1v) {
        lds_a[buf].u4[a_row0][a_u4_sw0] = a_trocar0_s ? make_uint4(r0v.z, r0v.w, r0v.x, r0v.y) : r0v;
        if (tem_a1_s) lds_a[buf].u4[a_row1][a_u4_sw1] = make_uint4(r1v.z, r1v.w, r1v.x, r1v.y);
    };
    auto carregar_w_nt = [&](uint32_t kt, uint4 (&dst)[2]) {
        const uint32_t off = (kt * K_TILE) >> 3;
        dst[0] = carregar_u4_nt(w_ptr0 + off);
        dst[1] = carregar_u4_nt(w_ptr1 + off);
    };

    F32x4 acc0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t off16_7 = off16 & 7u;
    const uint32_t off16_hi = off16 >> 3;

    auto computar_mfma = [&](uint32_t cur_buf) {
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; mk += 2u) {
            const uint32_t col_w0 = (mk << 2) + grupo;
            const uint32_t col_w1 = col_w0 + 4u;
            const uint32_t w_u64_sw0 = (((col_w0 >> 1) ^ off16_7) << 1) | ((col_w0 & 1u) ^ off16_hi);
            const uint32_t w_u64_sw1 = (((col_w1 >> 1) ^ off16_7) << 1) | ((col_w1 & 1u) ^ off16_hi);
            const BF16x4 b_w0 = __builtin_bit_cast(BF16x4, lds.w.u64[wave_s][off16][w_u64_sw0]);
            const BF16x4 b_w1 = __builtin_bit_cast(BF16x4, lds.w.u64[wave_s][off16][w_u64_sw1]);
            const uint32_t col_a0 = wk_u64_base + col_w0;
            const uint32_t col_a1 = wk_u64_base + col_w1;
            const uint32_t a_u64_sw0 = (((col_a0 >> 1) ^ off16) << 1) | ((col_a0 & 1u) ^ off16_hi);
            const uint32_t a_u64_sw1 = (((col_a1 >> 1) ^ off16) << 1) | ((col_a1 & 1u) ^ off16_hi);
            const BF16x4 ax0_0 = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[off16][a_u64_sw0]);
            const BF16x4 ax0_1 = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[off16][a_u64_sw1]);
            const BF16x4 ax1_0 = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[16u + off16][a_u64_sw0]);
            const BF16x4 ax1_1 = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[16u + off16][a_u64_sw1]);
            acc0 = mfma_par_bf16x4_16x16x32_cdna4(ax0_0, ax0_1, b_w0, b_w1, acc0);
            acc1 = mfma_par_bf16x4_16x16x32_cdna4(ax1_0, ax1_1, b_w0, b_w1, acc1);
        }
    };

    if (n_ktiles == 8u) {
        uint4 ra0 = {}, ra1 = {}, rap0 = {}, rap1 = {};
        uint4 w0[2], w1[2], w2[2], w3[2];
        carregar_a(0u, ra0, ra1);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w0);
        carregar_w_nt(1u, w1);
        carregar_w_nt(2u, w2);
        carregar_w_nt(3u, w3);
        asm volatile("" ::: "memory");
        gravar_a(0u, ra0, ra1);
        carregar_a(1u, rap0, rap1);
        __syncthreads();

        auto passo_d4 = [&](const uint4 (&wc)[2], uint32_t cur_buf,
                            bool tem_a_pend, uint32_t kt_a_next, bool tem_a_next,
                            uint32_t kt_w_pref, bool tem_w_pref, uint4 (&wp)[2]) {
            lds.w.u4[wave_s][r0][w_u4_sw] = wc[0];
            lds.w.u4[wave_s][r1][w_u4_sw] = make_uint4(wc[1].z, wc[1].w, wc[1].x, wc[1].y);
            if (tem_a_pend) gravar_a(cur_buf ^ 1u, rap0, rap1);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            if (tem_a_next) {
                carregar_a(kt_a_next, rap0, rap1);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("" ::: "memory");
            }
            if (tem_w_pref) {
                carregar_w_nt(kt_w_pref, wp);
                __builtin_amdgcn_sched_barrier(0);
            }
            computar_mfma(cur_buf);
            __syncthreads();
        };

        passo_d4(w0, 0u, true,  2u, true,  4u, true,  w0);
        passo_d4(w1, 1u, true,  3u, true,  5u, true,  w1);
        passo_d4(w2, 0u, true,  4u, true,  6u, true,  w2);
        passo_d4(w3, 1u, true,  5u, true,  7u, true,  w3);
        passo_d4(w0, 0u, true,  6u, true,  0u, false, w0);
        passo_d4(w1, 1u, true,  7u, true,  0u, false, w1);
        passo_d4(w2, 0u, true,  0u, false, 0u, false, w2);
        passo_d4(w3, 1u, false, 0u, false, 0u, false, w3);
    } else {
        uint4 ra0 = {}, ra1 = {}, rap0 = {}, rap1 = {};
        uint4 w_a[2], w_b[2];
        carregar_a(0u, ra0, ra1);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        if (n_ktiles > 1u) {
            carregar_w_nt(1u, w_b);
        }
        asm volatile("" ::: "memory");
        gravar_a(0u, ra0, ra1);
        if (n_ktiles > 1u) {
            carregar_a(1u, rap0, rap1);
        }
        __syncthreads();

        auto passo_d2 = [&](const uint4 (&wc)[2], uint32_t cur_buf,
                            bool tem_a_pend, uint32_t kt_pref, bool tem_pref,
                            uint4 (&wp)[2]) {
            lds.w.u4[wave_s][r0][w_u4_sw] = wc[0];
            lds.w.u4[wave_s][r1][w_u4_sw] = make_uint4(wc[1].z, wc[1].w, wc[1].x, wc[1].y);
            if (tem_a_pend) gravar_a(cur_buf ^ 1u, rap0, rap1);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            if (tem_pref) {
                carregar_a(kt_pref, rap0, rap1);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("" ::: "memory");
                carregar_w_nt(kt_pref, wp);
                __builtin_amdgcn_sched_barrier(0);
            }
            computar_mfma(cur_buf);
            __syncthreads();
        };

        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            passo_d2(w_a, 0u, true, kt + 2u, (kt + 2u < n_ktiles), w_a);
            passo_d2(w_b, 1u, (kt + 2u < n_ktiles), kt + 3u, (kt + 3u < n_ktiles), w_b);
        }
        if ((n_ktiles & 1u) != 0u) {
            passo_d2(w_a, 0u, false, 0u, false, w_a);
        }
    }

    const uint32_t col_out = wn_row_base + off16;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l_loc = (grupo << 2) + reg;
        lds.red[w_k][l_loc][col_out] = acc0[reg];
        lds.red[w_k][16u + l_loc][col_out] = acc1[reg];
    }
    __syncthreads();

    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 768u;
    const uint32_t l0 = idx0 / 48u;
    const uint32_t c0 = idx0 - l0 * 48u;
    const uint32_t l1 = idx1 / 48u;
    const uint32_t c1 = idx1 - l1 * 48u;
    if (l0 < L && (n_base + c0) < N) {
        const float s = (lds.red[0][l0][c0] + lds.red[1][l0][c0]) +
                        (lds.red[2][l0][c0] + lds.red[3][l0][c0]);
        C[uint64_t(l0) * N + (n_base + c0)] = f32_para_bf16_rne(s);
    }
    if (l1 < L && (n_base + c1) < N) {
        const float s = (lds.red[0][l1][c1] + lds.red[1][l1][c1]) +
                        (lds.red[2][l1][c1] + lds.red[3][l1][c1]);
        C[uint64_t(l1) * N + (n_base + c1)] = f32_para_bf16_rne(s);
    }
}

// @llmdoc Campanha Onda 3 GEMM skinny duplo `9<=L<=16, blks1+blks2>608` (`QSA qkv+idx` 9216+640 e `PLE key+val` 8192+2048):
//         `N_COLS=48` (`SK4×SN3`, `Block=768`, `40 KiB` LDS, `206..214 CTAs <= 256` = 1 onda sem cauda de 8/32 CTAs,
//         `1` M-tile `acc0`, depth-4 NT em `K=2048`, `0-ULP` idêntico às linhas `0..15` de `duplo_sk4n3_l32`, 0 spill).
__global__ __launch_bounds__(768, 1) void kernel_q4_gemm_skinny_duplo_mfma_sk4n3_k256_l16_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W1,
    const uint16_t* __restrict__ W2,
    uint16_t* __restrict__ C1,
    uint16_t* __restrict__ C2,
    uint32_t L,
    uint32_t N1,
    uint32_t N2,
    uint32_t blks1,
    uint32_t K
) {
    constexpr uint32_t K_TILE = 256u;

    const uint32_t bid = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const bool eh_seg = (bid >= blks1);
    const uint32_t n_base = (eh_seg ? (bid - blks1) : bid) * 48u;
    const uint32_t N = eh_seg ? N2 : N1;
    if (n_base >= N) return;
    const uint16_t* W = eh_seg ? W2 : W1;
    uint16_t* C = eh_seg ? C2 : C1;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t w_n = wave_s >> 2;
    const uint32_t w_k = wave_s & 3u;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        uint4 u4[16][32];
        uint64_t u64[16][64];
    } lds_a[2];
    __shared__ union {
        union {
            uint4 u4[12][16][8];
            uint64_t u64[12][16][16];
        } w;
        float red[4][16][48];
    } lds;

    const uint32_t n_ktiles = K >> 8;

    const bool tem_a0_s = (wave_s < 8u);
    const uint32_t a_row0 = tid >> 5;
    const uint32_t a_col_u4 = tid & 31u;
    const uint32_t a_u4_sw0 = a_col_u4 ^ (a_row0 & 15u);
    const bool a_trocar0_s = ((wave_s & 4u) != 0u);
    const uint4* a_ptr0 = tem_a0_s
        ? (reinterpret_cast<const uint4*>(A + uint64_t(a_row0 < L ? a_row0 : 0u) * K) + a_col_u4)
        : nullptr;

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_u4_sw = w_c_u4 ^ w_r_sub;
    const uint32_t wn_row_base = w_n * 16u;
    const uint32_t wk_u64_base = w_k * 16u;

    const uint32_t n_glob0 = n_base + wn_row_base + r0;
    const uint32_t n_glob1 = n_base + wn_row_base + r1;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K) +
                          ((w_k * 64u) >> 3) + w_c_u4;

    auto carregar_a = [&](uint32_t kt, uint4& r0v) {
        if (tem_a0_s) {
            r0v = a_ptr0[(kt * K_TILE) >> 3];
        }
    };
    auto gravar_a = [&](uint32_t buf, const uint4& r0v) {
        if (tem_a0_s) {
            lds_a[buf].u4[a_row0][a_u4_sw0] = a_trocar0_s ? make_uint4(r0v.z, r0v.w, r0v.x, r0v.y) : r0v;
        }
    };
    auto carregar_w_nt = [&](uint32_t kt, uint4 (&dst)[2]) {
        const uint32_t off = (kt * K_TILE) >> 3;
        dst[0] = carregar_u4_nt(w_ptr0 + off);
        dst[1] = carregar_u4_nt(w_ptr1 + off);
    };

    F32x4 acc0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t off16_7 = off16 & 7u;
    const uint32_t off16_hi = off16 >> 3;

    auto computar_mfma = [&](uint32_t cur_buf) {
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; mk += 2u) {
            const uint32_t col_w0 = (mk << 2) + grupo;
            const uint32_t col_w1 = col_w0 + 4u;
            const uint32_t w_u64_sw0 = (((col_w0 >> 1) ^ off16_7) << 1) | ((col_w0 & 1u) ^ off16_hi);
            const uint32_t w_u64_sw1 = (((col_w1 >> 1) ^ off16_7) << 1) | ((col_w1 & 1u) ^ off16_hi);
            const BF16x4 b_w0 = __builtin_bit_cast(BF16x4, lds.w.u64[wave_s][off16][w_u64_sw0]);
            const BF16x4 b_w1 = __builtin_bit_cast(BF16x4, lds.w.u64[wave_s][off16][w_u64_sw1]);
            const uint32_t col_a0 = wk_u64_base + col_w0;
            const uint32_t col_a1 = wk_u64_base + col_w1;
            const uint32_t a_u64_sw0 = (((col_a0 >> 1) ^ off16) << 1) | ((col_a0 & 1u) ^ off16_hi);
            const uint32_t a_u64_sw1 = (((col_a1 >> 1) ^ off16) << 1) | ((col_a1 & 1u) ^ off16_hi);
            const BF16x4 ax0_0 = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[off16][a_u64_sw0]);
            const BF16x4 ax0_1 = __builtin_bit_cast(BF16x4, lds_a[cur_buf].u64[off16][a_u64_sw1]);
            acc0 = mfma_par_bf16x4_16x16x32_cdna4(ax0_0, ax0_1, b_w0, b_w1, acc0);
        }
    };

    if (n_ktiles == 8u) {
        uint4 ra0 = {}, rap0 = {};
        uint4 w0[2], w1[2], w2[2], w3[2];
        carregar_a(0u, ra0);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w0);
        carregar_w_nt(1u, w1);
        carregar_w_nt(2u, w2);
        carregar_w_nt(3u, w3);
        asm volatile("" ::: "memory");
        gravar_a(0u, ra0);
        carregar_a(1u, rap0);
        __syncthreads();

        auto passo_d4 = [&](const uint4 (&wc)[2], uint32_t cur_buf,
                            bool tem_a_pend, uint32_t kt_a_next, bool tem_a_next,
                            uint32_t kt_w_pref, bool tem_w_pref, uint4 (&wp)[2]) {
            lds.w.u4[wave_s][r0][w_u4_sw] = wc[0];
            lds.w.u4[wave_s][r1][w_u4_sw] = make_uint4(wc[1].z, wc[1].w, wc[1].x, wc[1].y);
            if (tem_a_pend) gravar_a(cur_buf ^ 1u, rap0);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            if (tem_a_next) {
                carregar_a(kt_a_next, rap0);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("" ::: "memory");
            }
            if (tem_w_pref) {
                carregar_w_nt(kt_w_pref, wp);
                __builtin_amdgcn_sched_barrier(0);
            }
            computar_mfma(cur_buf);
            __syncthreads();
        };

        passo_d4(w0, 0u, true,  2u, true,  4u, true,  w0);
        passo_d4(w1, 1u, true,  3u, true,  5u, true,  w1);
        passo_d4(w2, 0u, true,  4u, true,  6u, true,  w2);
        passo_d4(w3, 1u, true,  5u, true,  7u, true,  w3);
        passo_d4(w0, 0u, true,  6u, true,  0u, false, w0);
        passo_d4(w1, 1u, true,  7u, true,  0u, false, w1);
        passo_d4(w2, 0u, true,  0u, false, 0u, false, w2);
        passo_d4(w3, 1u, false, 0u, false, 0u, false, w3);
    } else {
        uint4 ra0 = {}, rap0 = {};
        uint4 w_a[2], w_b[2];
        carregar_a(0u, ra0);
        asm volatile("" ::: "memory");
        carregar_w_nt(0u, w_a);
        if (n_ktiles > 1u) {
            carregar_w_nt(1u, w_b);
        }
        asm volatile("" ::: "memory");
        gravar_a(0u, ra0);
        if (n_ktiles > 1u) {
            carregar_a(1u, rap0);
        }
        __syncthreads();

        auto passo_d2 = [&](const uint4 (&wc)[2], uint32_t cur_buf,
                            bool tem_a_pend, uint32_t kt_pref, bool tem_pref,
                            uint4 (&wp)[2]) {
            lds.w.u4[wave_s][r0][w_u4_sw] = wc[0];
            lds.w.u4[wave_s][r1][w_u4_sw] = make_uint4(wc[1].z, wc[1].w, wc[1].x, wc[1].y);
            if (tem_a_pend) gravar_a(cur_buf ^ 1u, rap0);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            if (tem_pref) {
                carregar_a(kt_pref, rap0);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("" ::: "memory");
                carregar_w_nt(kt_pref, wp);
                __builtin_amdgcn_sched_barrier(0);
            }
            computar_mfma(cur_buf);
            __syncthreads();
        };

        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            passo_d2(w_a, 0u, true, kt + 2u, (kt + 2u < n_ktiles), w_a);
            passo_d2(w_b, 1u, (kt + 2u < n_ktiles), kt + 3u, (kt + 3u < n_ktiles), w_b);
        }
        if ((n_ktiles & 1u) != 0u) {
            passo_d2(w_a, 0u, false, 0u, false, w_a);
        }
    }

    const uint32_t col_out = wn_row_base + off16;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l_loc = (grupo << 2) + reg;
        lds.red[w_k][l_loc][col_out] = acc0[reg];
    }
    __syncthreads();

    const uint32_t l0 = tid / 48u;
    const uint32_t c0 = tid - l0 * 48u;
    if (l0 < L && (n_base + c0) < N) {
        const float s = (lds.red[0][l0][c0] + lds.red[1][l0][c0]) +
                        (lds.red[2][l0][c0] + lds.red[3][l0][c0]);
        C[uint64_t(l0) * N + (n_base + c0)] = f32_para_bf16_rne(s);
    }
}

// =================================================================================================
// 13. ONDA 2 VALES HBM3 (`T6-Qwen4`: QSA CURTO 1-PASS + PRÓLOGO MTP3 FUNDIDO)
// =================================================================================================

// 13b. `T6b-Qwen4`: Prólogo MTP3 fundido heterogêneo 0-ULP (`embed_gemma_rmsnorm` || `gemma_rmsnorm(D=8192)`):
//      `Grid = (2 * L)`, `Block = 256` (`Occ = 4`, `16 B` LDS, 0 `ds_bpermute`, 0 spill):
//      - CTAs `0 .. L-1`: embedding + `gemma_rmsnorm(D=2048)` (`__builtin_trap()` em ID inválido);
//      - CTAs `L .. 2*L-1`: `gemma_rmsnorm(D=8192)`.
//      Elimina 3 lançamentos de 1–4 CTAs por passo em B=1 MTP3 executando ambos os ramos em paralelo em CUs distintas!
// @llmdoc Onda 2 (`T6b-Qwen4`) prólogo MTP3 fundido heterogêneo (`Grid=2*L`, `Block=256`, `Occ=4`, 0-ULP bit-exato).
__global__ __launch_bounds__(256, 4) void kernel_q4_draft_prologo_norm_bf16(
    const void* __restrict__ ids_ptr,
    uint32_t eh_i32,
    const uint16_t* __restrict__ embed_bf16,
    const uint16_t* __restrict__ w_norm_emb_bf16,
    uint16_t* __restrict__ out_emb_bf16,
    const uint16_t* __restrict__ x_hidden_bf16,
    const uint16_t* __restrict__ w_norm_hid_bf16,
    uint16_t* __restrict__ out_hid_bf16,
    uint32_t L,
    uint32_t vocab
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= 2u * L) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    __shared__ float lds_sq[4];

    if (bid < L) {
        const uint32_t tok = bid;
        const int64_t raw_id = (eh_i32 != 0u)
            ? int64_t(reinterpret_cast<const int32_t*>(ids_ptr)[tok])
            : reinterpret_cast<const int64_t*>(ids_ptr)[tok];
        if (raw_id < 0 || raw_id >= int64_t(vocab)) {
            __builtin_trap();
        }
        const uint64_t id = uint64_t(raw_id);

        const uint4 px = reinterpret_cast<const uint4*>(embed_bf16 + id * 2048u)[tid];
        const uint4 pw = reinterpret_cast<const uint4*>(w_norm_emb_bf16)[tid];
        const uint32_t ax[4] = {px.x, px.y, px.z, px.w};
        const uint32_t aw[4] = {pw.x, pw.y, pw.z, pw.w};

        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v0 = bf16_para_f32(uint16_t(ax[j]));
            const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            sq = fmaf(v0, v0, sq);
            sq = fmaf(v1, v1, sq);
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) lds_sq[wave] = sq;
        __syncthreads();

        const float soma_sq = (lds_sq[0] + lds_sq[1]) + (lds_sq[2] + lds_sq[3]);
        const float inv_rms = rsqrtf(soma_sq * (1.0f / 2048.0f) + 1e-6f);

        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v0 = bf16_para_f32(uint16_t(ax[j]));
            const float v1 = bf16_para_f32(uint16_t(ax[j] >> 16));
            const float w0 = 1.0f + bf16_para_f32(uint16_t(aw[j]));
            const float w1 = 1.0f + bf16_para_f32(uint16_t(aw[j] >> 16));
            ao[j] = uint32_t(f32_para_bf16_rne(v0 * inv_rms * w0)) |
                    (uint32_t(f32_para_bf16_rne(v1 * inv_rms * w1)) << 16);
        }
        reinterpret_cast<uint4*>(out_emb_bf16 + uint64_t(tok) * 2048u)[tid] = make_uint4(ao[0], ao[1], ao[2], ao[3]);
        return;
    }

    // CTAs `L .. 2*L - 1`: `gemma_rmsnorm(D=8192)`.
    const uint32_t tok = bid - L;
    constexpr uint32_t D_HC = 8192u;
    constexpr uint32_t PARES_HC = D_HC >> 1;  // 4096
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_hidden_bf16 + uint64_t(tok) * D_HC);
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_norm_hid_bf16);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out_hid_bf16 + uint64_t(tok) * D_HC);

    float soma_sq = 0.0f;
    for (uint32_t idx = tid; idx < PARES_HC; idx += 256u) {
        const uint32_t px = x_u32[idx];
        const float v0 = bf16_para_f32(uint16_t(px));
        const float v1 = bf16_para_f32(uint16_t(px >> 16));
        soma_sq = fmaf(v0, v0, soma_sq);
        soma_sq = fmaf(v1, v1, soma_sq);
    }
    soma_sq = reduzir_soma_wave64(soma_sq);
    if (lane == 0u) lds_sq[wave] = soma_sq;
    __syncthreads();
    const float inv_rms = rsqrtf((lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3]) * (1.0f / float(D_HC)) + 1e-6f);

    for (uint32_t idx = tid; idx < PARES_HC; idx += 256u) {
        const uint32_t px = x_u32[idx];
        const uint32_t pw = w_u32[idx];
        const float v0 = bf16_para_f32(uint16_t(px));
        const float v1 = bf16_para_f32(uint16_t(px >> 16));
        const float w0 = 1.0f + bf16_para_f32(uint16_t(pw));
        const float w1 = 1.0f + bf16_para_f32(uint16_t(pw >> 16));
        o_u32[idx] = uint32_t(f32_para_bf16_rne(v0 * inv_rms * w0)) |
                     (uint32_t(f32_para_bf16_rne(v1 * inv_rms * w1)) << 16);
    }
}

}  // namespace

// =================================================================================================
// EXPORTS C (`extern "C"`) PARA `redline/engine/qwen4_engine.py`
// =================================================================================================

extern "C" uint32_t mk_q4_decode_abi_versao() {
    return kQwen4DecodeAbiVersao;
}

/**
 * Executa o Kernel 1 de Hyper-Connections Qwen4 (`Gemma RMSNorm por ramo H=2048` + `w_down [256, 8192]`)
 * sem rocBLAS:
 * - `L == 1`: caminho escalar rápido `Grid=256`, `Block=256` gravando `normed_out` e `down_out`;
 * - `2 <= L <= 4` com `parcial_down_opt != nullptr`: `kernel_q4_hc_norm_down_mfma_w16_l4_bf16`
 *   (`Grid=(16, 4, 4)` = 256 CTAs, `Block=1024` = 4 waves/SIMD, `24 KiB` LDS com `ds_write_b128` XOR,
 *   ZERO K-loop, 2 barreiras `__syncthreads()`, `carregar_u4_nt` em `w_down`, 2 MFMAs/wave);
 * - `5 <= L <= 16` com `parcial_down_opt != nullptr`: `kernel_q4_hc_norm_down_mfma_w16_l16_bf16`
 *   (`Grid=(16, 4, 4)` = 256 CTAs, `Block=1024`, `48 KiB` LDS com swizzle XOR, 2 barreiras, 1 token/wave sem laço);
 * - `17 <= L <= 32` com `parcial_down_opt != nullptr`: exige `down_out != nullptr` (fail-loud `-1` se nulo),
 *   despacha `kernel_q4_hc_norm_down_mfma_w16_n32_l32_bf16` (`Grid=(16, 4, 4)` = 256 CTAs = `100%` das 256 CUs,
 *   `Block=1024`, 2 barreiras, 0 K-loop, `0-ULP`) seguido pelo redutor vetorizado `kernel_q4_hc_parcial_down_silu_bf16`
 *   (`Grid=(L, 4)`, `Block=64`, `1 KiB` LDS, 0 `s_barrier`), gravando `down_out [L, 256]` BF16 para o K2 (`<32u, false>`);
 * - `parcial_down_opt == nullptr` com `L >= 2` devolve `-1`.
 *
 * @param x Ponteiro GPU BF16 `[L, 8192]` contíguo com o resíduo HC de entrada.
 * @param w_norm Ponteiro GPU BF16 `[8192]` com os pesos da Gemma RMSNorm (4 ramos de 2048).
 * @param w_down Ponteiro GPU BF16 `[256, 8192]` com a projeção low-rank de entrada.
 * @param normed_out Ponteiro GPU BF16 `[L, 8192]` de saída para o resíduo normalizado (consumido pelo Kernel 2).
 * @param down_out Ponteiro GPU BF16 `[L, 256]` (sempre obrigatório; gravado em `L == 1` e em `17 <= L <= 32`).
 * @param parcial_down_opt Buffer scratch GPU FP32 `[16, L, 256]` (`512 KiB` para `L <= 32`) para o caminho MFMA Split-K=4.
 * @param L Quantidade de tokens do passo (`L >= 1`; caminho MFMA nativo para `2 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa (compatível com captura de HIP Graph).
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Campanha 2 Onda 3 HC K1: `w16_l4` (`2<=L<=4`, `Block=1024`, 2 bar), `w16_l16` (`5<=L<=16`, `Block=1024`, 2 bar),
 *         `w16_n32_l32` + `parcial_down_silu` vetorizado (`17<=L<=32`, exige `down_out != nullptr` amarrando contrato
 *         com K2 `<32u, false>` sem custo em runtime).
 */
extern "C" int mk_q4_hc_norm_down_silu_bf16(
    const uint16_t* x,
    const uint16_t* w_norm,
    const uint16_t* w_down,
    uint16_t* normed_out,
    uint16_t* down_out,
    float* parcial_down_opt,
    int L,
    void* stream_ptr
) {
    if (!x || !w_norm || !w_down || !normed_out || L <= 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        if (!down_out) return -1;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_hc_norm_down_silu_bf16<1u>),
            dim3(256u), dim3(256), 0, stream,
            x, w_norm, w_down, normed_out, down_out, 1u
        );
        return int(hipGetLastError());
    }
    if (!parcial_down_opt || !down_out || L > int(kMaxLDec)) return -1;
    if (L <= 4) {
        hipLaunchKernelGGL(
            kernel_q4_hc_norm_down_mfma_w16_l4_bf16,
            dim3(16u, 4u, 4u), dim3(1024), 0, stream,
            x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            kernel_q4_hc_norm_down_mfma_w16_l16_bf16,
            dim3(16u, 4u, 4u), dim3(1024), 0, stream,
            x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
        );
    } else {
        // Contrato K1-K2 (`17 <= L <= 32`): `Grid=(16, 4, 4)` = 256 CTAs (100% das 256 CUs, `0-ULP`) + `parcial_down_silu`.
        hipLaunchKernelGGL(
            kernel_q4_hc_norm_down_mfma_w16_n32_l32_bf16,
            dim3(16u, 4u, 4u), dim3(1024), 0, stream,
            x, w_norm, w_down, normed_out, parcial_down_opt, uint32_t(L)
        );
        const hipError_t err_k1 = hipGetLastError();
        if (err_k1 != hipSuccess) return int(err_k1);
        hipLaunchKernelGGL(
            kernel_q4_hc_parcial_down_silu_bf16,
            dim3(uint32_t(L), 4u), dim3(64), 0, stream,
            parcial_down_opt, down_out, uint32_t(L)
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa o Kernel 2 fundido de Hyper-Connections Qwen4 (`w_up [8192, 256]` + `sigmoid` + `hc_mix` e,
 * opcionalmente, `raw_inject` em paralelo) em 1 único lançamento HIP sem rocBLAS:
 * - `L == 1`: caminho rápido `Grid=260` (com `w_inject`) ou `256` (sem `w_inject`), `Block=256, Occ=2` lendo `down` com redução sub-wave32 DPP;
 * - `2 <= L <= 32` com `parcial_down_opt != nullptr` e `down != nullptr`:
 *   `kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16<L_CAP, USA_PARCIAL>`
 *   (`Grid=256+L` ou `256` <= `512` vagas simultâneas `Occ=2` nas 256 CUs, `Block=512` = 8 waves/CTA, Split-K=4, 0 K-loop,
 *   `ds_write_b128` XOR em `w_up`, `raw_inject` paralelo em `bid >= 256`):
 *   * `2 <= L <= 4`: `<4u, true>` (`20 KiB` LDS, reduz `parcial_down_opt` inline);
 *   * `5 <= L <= 16`: `<16u, true>` (`32 KiB` LDS, reduz `parcial_down_opt` inline);
 *   * `17 <= L <= 32`: `<32u, false>` (`48 KiB` LDS; consome `down` já gravado por K1
 *     `parcial_down_silu` sem reler `parcial_down_opt`);
 *
 * @param normed Ponteiro GPU BF16 `[L, 8192]` produzido por `mk_q4_hc_norm_down_silu_bf16`.
 * @param down Ponteiro GPU BF16 `[L, 256]` (obrigatório em `1 <= L <= 32`; lido em `L == 1` e em `17 <= L <= 32`,
 *             onde K1 `parcial_down_silu` preenche `down` antes deste export).
 * @param parcial_down_opt Ponteiro GPU FP32 `[16, L, 256]` vindo de `mk_q4_hc_norm_down_silu_bf16` (obrigatório em `2 <= L <= 32`).
 * @param w_up Ponteiro GPU BF16 `[8192, 256]` com a projeção de saída do gate HC.
 * @param w_inject Ponteiro GPU BF16 `[4, 8192]` opcional (`nullptr` no mixer final).
 * @param mixed_out Ponteiro GPU BF16 `[L, 2048]` de saída misturada entre os 4 ramos.
 * @param raw_inject_out Ponteiro GPU BF16 `[L, 4]` de saída dos logits de injeção (`nullptr` se sem `w_inject`).
 * @param L Quantidade de tokens do passo (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa (compatível com captura de HIP Graph).
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc CDNA4 HC K2: `sk4_w16<4u/16u/32u>` (`Block=512, Occ=2`, `Grid=256+L` ou `256`, Split-K=4, `ds_write_b128` XOR,
 *         2 barreiras totais, 0 K-loop; `<32u, false>` pareado com K1 em `17 <= L <= 32`).
 */
extern "C" int mk_q4_hc_up_mix_inject_bf16(
    const uint16_t* normed,
    const uint16_t* down,
    const float* parcial_down_opt,
    const uint16_t* w_up,
    const uint16_t* w_inject,
    uint16_t* mixed_out,
    uint16_t* raw_inject_out,
    int L,
    void* stream_ptr
) {
    if (!normed || (!down && !parcial_down_opt) || !w_up || !mixed_out || L <= 0) return -1;
    if ((w_inject != nullptr) != (raw_inject_out != nullptr)) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        if (!down) return -1;
        const uint32_t grid_x = (w_inject != nullptr) ? 260u : 256u;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_hc_up_mix_inject_bf16<1u>),
            dim3(grid_x), dim3(256), 0, stream,
            normed, down, w_up, w_inject, mixed_out, raw_inject_out, 1u
        );
        return int(hipGetLastError());
    }
    if (!parcial_down_opt || !down || L > int(kMaxLDec)) return -1;
    const uint32_t grid_w16 = (w_inject != nullptr) ? (256u + uint32_t(L)) : 256u;
    if (L <= 4) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16<4u, true>),
            dim3(grid_w16), dim3(512), 0, stream,
            normed, down, parcial_down_opt, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16<16u, true>),
            dim3(grid_w16), dim3(512), 0, stream,
            normed, down, parcial_down_opt, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
        );
    } else {
        // `17 <= L <= 32`: `parcial_down_silu` já gravou `down`; `<32u, false>` não relê `parcial_down_opt`.
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16<32u, false>),
            dim3(grid_w16), dim3(512), 0, stream,
            normed, down, nullptr, w_up, w_inject, mixed_out, raw_inject_out, uint32_t(L)
        );
    }
    return int(hipGetLastError());
}

extern "C" int mk_q4_draft_somar_h_e_bf16(
    const uint16_t* h_fc,
    const uint16_t* e_fc,
    uint16_t* x_d_out,
    int L,
    void* stream_ptr
) {
    if (!h_fc || !e_fc || !x_d_out || L <= 0) return -1;
    hipLaunchKernelGGL(
        kernel_q4_draft_somar_h_e_bf16,
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        h_fc, e_fc, x_d_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

/**
 * Normaliza, aplica RoPE, grava K/V e atualiza a cauda circular por slot, em `B = 1`:
 * `raw_key_cache [n_slots_fis, 64, 128]` BF16 indexado por `(*slot_id_ptr, pos & 63)` (`1 <= L <= 60`).
 *
 * @param slot_id_ptr Ponteiro GPU `int32 [1]` com o índice do slot ativo (`-1` = dummy; fora de `[-1, n_slots_fis)` = `0x7FC0`).
 * @param n_slots_fis Número total de slots físicos em `raw_key_cache`.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos (`L > 60` incluso) ou código `hipError_t`.
 * @llmdoc Elimina `5,50 GiB` de HBM3 paginada no Qwen4 sem colisão de anel em `L <= 60` (`kMaxLDec = 32`).
 */
extern "C" int mk_q4_qsa_norm_rope_scatter_pool_cauda_bf16(
    const uint16_t* qkv,
    const uint16_t* idx_qk,
    const uint16_t* w_q_norm,
    const uint16_t* w_k_norm,
    const uint16_t* w_iq_norm,
    const uint16_t* w_k_ln,
    const uint16_t* cos_cache,
    const uint16_t* sin_cache,
    const int64_t* paginas_slot,
    const int32_t* pos_ptr,
    const int32_t* rope_delta_ptr,
    uint16_t* q_rope_out,
    uint16_t* iq_rope_out,
    uint16_t* k_cache,
    uint16_t* v_cache,
    uint16_t* raw_key_cache,
    uint16_t* comp_key_cache,
    int32_t rope_desl,
    int32_t max_rope_pos,
    int L,
    const int32_t* slot_id_ptr,
    int n_slots_fis,
    void* stream_ptr
) {
    if (!qkv || !idx_qk || !w_q_norm || !w_k_norm || !w_iq_norm || !w_k_ln ||
        !cos_cache || !sin_cache || !paginas_slot || !pos_ptr || !slot_id_ptr ||
        !q_rope_out || !iq_rope_out || !k_cache || !v_cache || !raw_key_cache || !comp_key_cache ||
        max_rope_pos <= 0 || L <= 0 || L > 60 || n_slots_fis <= 0) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_q4_qsa_norm_rope_scatter_pool_bf16,
        dim3(uint32_t(L), 23u), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        qkv, idx_qk, w_q_norm, w_k_norm, w_iq_norm, w_k_ln, cos_cache, sin_cache,
        paginas_slot, pos_ptr, rope_delta_ptr, q_rope_out, iq_rope_out,
        k_cache, v_cache, raw_key_cache, comp_key_cache,
        rope_desl, uint32_t(max_rope_pos), uint32_t(L), slot_id_ptr, uint32_t(n_slots_fis)
    );
    return int(hipGetLastError());
}

extern "C" int mk_q4_qsa_indexer_paginado_top512(
    const uint16_t* iq_rope,
    const uint16_t* comp_cache,
    const int64_t* paginas_slot,
    const int32_t* pos_ptr,
    float* scores_scratch,
    int64_t* top_g_out,
    int L,
    int g_stride,
    int k_top,
    void* stream_ptr
) {
    if (!iq_rope || !comp_cache || !paginas_slot || !pos_ptr || !scores_scratch || !top_g_out ||
        L <= 0 || L > 8 || g_stride <= 0 || k_top <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(scores_scratch) & 15u) != 0u || (g_stride & 3) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_qsa_indexer_scores_paginado<1u>),
            dim3(1024u, 1u), dim3(256), 0, stream,
            iq_rope, comp_cache, paginas_slot, pos_ptr, scores_scratch, uint32_t(L), uint32_t(g_stride)
        );
    } else if (L <= 4) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_qsa_indexer_scores_paginado<4u>),
            dim3(1024u, 1u), dim3(256), 0, stream,
            iq_rope, comp_cache, paginas_slot, pos_ptr, scores_scratch, uint32_t(L), uint32_t(g_stride)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_qsa_indexer_scores_paginado<8u>),
            dim3(512u, 1u), dim3(256), 0, stream,
            iq_rope, comp_cache, paginas_slot, pos_ptr, scores_scratch, uint32_t(L), uint32_t(g_stride)
        );
    }
    const hipError_t err_a = hipGetLastError();
    if (err_a != hipSuccess) return int(err_a);

    hipLaunchKernelGGL(
        kernel_q4_qsa_radix_top512_ptr,
        dim3(uint32_t(L)), dim3(1024), 0, stream,
        scores_scratch, pos_ptr, top_g_out, uint32_t(L), uint32_t(g_stride), uint32_t(k_top)
    );
    return int(hipGetLastError());
}

/**
 * Executa o indexer paginado QSA `B = 1` (`1 <= L <= 8`) seguido do Radix Top-512 Sharded 2-estágios (`8 × L` CTAs)
 * quando `g_stride >= 4096` (`>= 16k` tokens) e `radix_scratch != nullptr` (ex.: reaproveitando `tmp_o` de Split-KV),
 * com paridade `100% 0-ULP` bit-a-bit frente a `mk_q4_qsa_indexer_paginado_top512`.
 *
 * @param iq_rope Consultas RoPE do indexer BF16 `[L, 4, 128]`.
 * @param comp_cache Pool paginado de chaves comprimidas QSA BF16.
 * @param paginas_slot Tabela de páginas GPU `int64` da vaga ativa.
 * @param pos_ptr Posição lógica escalar GPU `int32 [1]`.
 * @param scores_scratch Buffer scratch FP32 `[L, g_stride]` alinhado a 16 B.
 * @param top_g_out Saída `int64 [L, k_top]` com os índices dos grupos vencedores em ordem crescente de `g`.
 * @param L Quantidade de tokens do passo (`1 <= L <= 8`).
 * @param g_stride Stride em grupos por linha em `scores_scratch` (múltiplo de 4).
 * @param k_top Quantidade de grupos Top-K (`1 <= k_top <= 512`).
 * @param radix_scratch Buffer scratch GPU `uint32 [>= L * 8200]` alinhado a 16 B (`tmp_o` de Split-KV; `nullptr` usa 1-CTA/token).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc G4-QSA `B=1` longo (`16k..1M`, `g_stride` até `262.144+`): expande o paralelismo do Radix Top-512 de `L` CTAs (`1..8`)
 *         para `8 * L` CTAs (`8..64` CTAs) em todos os perfis (incluindo `8x/4x/1x1048576` com `g_stride = 262.144`), usando `rk[8]`
 *         em registradores para `G_efetivo <= 131.072` (`<= 512k` tokens) e streaming 8-shard acima de `512k`, com `0 B` VRAM extra e `0-ULP`.
 */
extern "C" int mk_q4_qsa_indexer_top512_sharded_decode(
    const uint16_t* iq_rope,
    const uint16_t* comp_cache,
    const int64_t* paginas_slot,
    const int32_t* pos_ptr,
    float* scores_scratch,
    int64_t* top_g_out,
    int L,
    int g_stride,
    int k_top,
    uint32_t* radix_scratch,
    void* stream_ptr
) {
    if (!iq_rope || !comp_cache || !paginas_slot || !pos_ptr || !scores_scratch || !top_g_out ||
        L <= 0 || L > 8 || g_stride <= 0 || k_top <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(scores_scratch) & 15u) != 0u || (g_stride & 3) != 0) return -1;
    if (radix_scratch != nullptr && (reinterpret_cast<uintptr_t>(radix_scratch) & 15u) != 0u) return -1;

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_qsa_indexer_scores_paginado<1u>),
            dim3(1024u, 1u), dim3(256), 0, stream,
            iq_rope, comp_cache, paginas_slot, pos_ptr, scores_scratch, uint32_t(L), uint32_t(g_stride)
        );
    } else if (L <= 4) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_qsa_indexer_scores_paginado<4u>),
            dim3(1024u, 1u), dim3(256), 0, stream,
            iq_rope, comp_cache, paginas_slot, pos_ptr, scores_scratch, uint32_t(L), uint32_t(g_stride)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_qsa_indexer_scores_paginado<8u>),
            dim3(512u, 1u), dim3(256), 0, stream,
            iq_rope, comp_cache, paginas_slot, pos_ptr, scores_scratch, uint32_t(L), uint32_t(g_stride)
        );
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    if (radix_scratch != nullptr && uint32_t(g_stride) >= 4096u && k_top <= 512) {
        hipLaunchKernelGGL(
            kernel_q4_qsa_radix_top512_sharded_ptr_fase1,
            dim3(kQsaRadixShards, uint32_t(L)), dim3(512), 0, stream,
            scores_scratch, pos_ptr, radix_scratch, top_g_out,
            uint32_t(L), uint32_t(g_stride), uint32_t(k_top)
        );
        err = hipGetLastError();
        if (err != hipSuccess) return int(err);
        hipLaunchKernelGGL(
            kernel_q4_qsa_radix_top512_sharded_fase2,
            dim3(uint32_t(L)), dim3(1024), 0, stream,
            radix_scratch, top_g_out, uint32_t(L), uint32_t(k_top)
        );
        return int(hipGetLastError());
    }

    hipLaunchKernelGGL(
        kernel_q4_qsa_radix_top512_ptr,
        dim3(uint32_t(L)), dim3(1024), 0, stream,
        scores_scratch, pos_ptr, top_g_out, uint32_t(L), uint32_t(g_stride), uint32_t(k_top)
    );
    return int(hipGetLastError());
}

/**
 * Alias ABI de `mk_q4_qsa_indexer_top512_sharded_decode` seguindo a nomenclatura de `mk_q4_qsa_indexer_paginado_top512`.
 *
 * @param iq_rope Consultas RoPE do indexer BF16 `[L, 4, 128]`.
 * @param comp_cache Pool paginado de chaves comprimidas QSA BF16.
 * @param paginas_slot Tabela de páginas GPU `int64` da vaga ativa.
 * @param pos_ptr Posição lógica escalar GPU `int32 [1]`.
 * @param scores_scratch Buffer scratch FP32 `[L, g_stride]` alinhado a 16 B.
 * @param top_g_out Saída `int64 [L, k_top]`.
 * @param L Quantidade de tokens (`1 <= L <= 8`).
 * @param g_stride Stride em grupos por linha (múltiplo de 4).
 * @param k_top Quantidade de grupos Top-K (`1 <= k_top <= 512`).
 * @param radix_scratch Buffer scratch GPU `uint32 [>= L * 8200]` alinhado a 16 B.
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Encaminha integralmente para `mk_q4_qsa_indexer_top512_sharded_decode`.
 */
extern "C" int mk_q4_qsa_indexer_paginado_top512_sharded(
    const uint16_t* iq_rope,
    const uint16_t* comp_cache,
    const int64_t* paginas_slot,
    const int32_t* pos_ptr,
    float* scores_scratch,
    int64_t* top_g_out,
    int L,
    int g_stride,
    int k_top,
    uint32_t* radix_scratch,
    void* stream_ptr
) {
    return mk_q4_qsa_indexer_top512_sharded_decode(
        iq_rope, comp_cache, paginas_slot, pos_ptr, scores_scratch, top_g_out,
        L, g_stride, k_top, radix_scratch, stream_ptr
    );
}

/**
 * Executa atenção QSA Split-KV `B=1` (`HQ=16, HKV=2, D=256`) densa ou esparsa com epílogo `sigmoid(gate)`.
 *
 * @llmdoc `L <= 8` com `NSPLIT = 64` único: bit-idêntico entre greedy, MTP3, Lookup e DFlash2 em `B = 1`.
 */
extern "C" int mk_q4_qsa_atencao_decode_splitkv_bf16(
    const uint16_t* q_rope,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const int64_t* paginas_slot,
    const int64_t* top_g,
    const int32_t* pos_ptr,
    const uint16_t* qkv,
    float* tmp_o,
    float* tmp_ml,
    uint16_t* gated_out,
    int L,
    int k_top,
    int eh_esparsa,
    void* stream_ptr
) {
    if (!q_rope || !k_cache || !v_cache || !paginas_slot || !pos_ptr || !qkv ||
        !tmp_o || !tmp_ml || !gated_out || L <= 0 || L > 8 ||
        (eh_esparsa != 0 && (!top_g || k_top <= 0))) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (eh_esparsa != 0) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_fase1_esparso_mfma_b1<64u>),
            dim3(64u, 2u, uint32_t(L)), dim3(256), 0, stream,
            q_rope, k_cache, v_cache, paginas_slot, top_g, pos_ptr, tmp_o, tmp_ml,
            uint32_t(L), uint32_t(k_top)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_fase1_denso_mfma_b1<64u>),
            dim3(64u, 2u, uint32_t(L)), dim3(256), 0, stream,
            q_rope, k_cache, v_cache, paginas_slot, pos_ptr, tmp_o, tmp_ml,
            uint32_t(L)
        );
    }
    const hipError_t err_a = hipGetLastError();
    if (err_a != hipSuccess) return int(err_a);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_combinar_gate_bf16<64u>),
        dim3(16u, uint32_t(L)), dim3(64), 0, stream,
        tmp_o, tmp_ml, qkv, gated_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

/**
 * Macro-kernel MoE heterogêneo fundindo roteamento Top-8 (`E=256`, CTA 0) com `shared_silu_mul` + quantização
 * `1x128` OCP FP8 E4M3FN (CTAs `1..5*L` em paralelo nas outras CUs da MI350X) em 1 único lançamento HIP.
 *
 * @param proj_gate Ponteiro GPU BF16 `[L, >=257]` com logits do roteador nas primeiras 256 colunas.
 * @param tok_ord_out Saída `int64 [8 * L]` mapeando rota ordenada -> índice de token.
 * @param w_ord_out Saída FP32 `[8 * L]` com os pesos softmax ordenados por rota.
 * @param tarefas_e_out,tarefas_m0_out,tarefas_cnt_out,n_tarefas_out Descritores de tarefas MoE (blocos <= 16).
 * @param sh_gu Ponteiro GPU BF16 da fatia `shared_gu` (`[L, >=1024]`, passo `stride_shgu`).
 * @param sh_act_out Saída BF16 `[L, 512]` de `silu(gate) * up` do shared expert.
 * @param mixed_bf16 Entrada BF16 `[L, 2048]` misturada pelo HC.
 * @param a_fp8_out Saída `uint8_t [L, 2048]` OCP FP8 E4M3FN (`±448`) com propagação exata de NaN (`0x7Fu`).
 * @param sa_out Saída FP32 `[L, 16]` com escalas `1x128` por bloco K.
 * @param L Quantidade de tokens do passo (`1 <= L <= 32`).
 * @param stride_proj Passo entre linhas de `proj_gate` (`>= 257`, ex.: `1281`).
 * @param stride_shgu Passo entre linhas de `sh_gu` (`>= 1024`, ex.: `1281`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Esconde 100% da latência de `shared_silu + quant_a` durante o roteamento (eliminando 44 lançamentos/passo)
 *         e reduz o CTA 0 para 2 barreiras sem `atomicOr` e softmax 8× paralelo em `L <= 8` (0 spill, Occupancy=4).
 */
// @llmdoc Macro-kernel MoE rápido dedicado a `L == 1` (`Grid = 7`, `Block = 256`, `Occ = 4`):
//         CTA 0 executa Top-8 + Softmax DPP + ordenação dos 8 especialistas em **1 única wave64** (`0 __syncthreads()`,
//         `0` varredura de 256 especialistas, `0` prefix-sum multi-wave, `0-ULP` bit-exato), enquanto CTAs `1..2`
//         executam `shared_silu_mul` (1 elem/thread) e CTAs `3..6` executam `quant_a 1×128 FP8` sem waves ociosas.
__global__ __launch_bounds__(256, 4) void kernel_q4_moe_rotear_silu_quant_a_l1(
    const uint16_t* __restrict__ proj_gate,
    int64_t* __restrict__ tok_ord_out,
    float* __restrict__ w_ord_out,
    int32_t* __restrict__ tarefas_e_out,
    int32_t* __restrict__ tarefas_m0_out,
    int32_t* __restrict__ tarefas_cnt_out,
    int32_t* __restrict__ n_tarefas_out,
    const uint16_t* __restrict__ sh_gu,
    uint16_t* __restrict__ sh_act_out,
    const uint16_t* __restrict__ mixed_bf16,
    uint8_t* __restrict__ a_fp8_out,
    float* __restrict__ sa_out
) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (bid == 0u) {
        __shared__ int32_t lds_e[8];
        if (tid >= 64u) return;

        const uint16_t b0 = proj_gate[tid];
        const uint16_t b1 = proj_gate[64u + tid];
        const uint16_t b2 = proj_gate[128u + tid];
        const uint16_t b3 = proj_gate[192u + tid];
        uint32_t c0 = bf16_para_chave_topk_u32(b0, tid);
        uint32_t c1 = bf16_para_chave_topk_u32(b1, 64u + tid);
        uint32_t c2 = bf16_para_chave_topk_u32(b2, 128u + tid);
        uint32_t c3 = bf16_para_chave_topk_u32(b3, 192u + tid);
        ordenar_4_chaves_desc_u32(c0, c1, c2, c3);

        uint32_t minha_chave_top = 0u;
        uint32_t chave_top0 = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t melhor = reduzir_max_u32_dpp<64u>(c0);
            if (k == 0u) chave_top0 = melhor;
            if (tid == k) minha_chave_top = melhor;
            if (k + 1u < 8u && c0 == melhor) {
                c0 = c1;
                c1 = c2;
                c2 = c3;
                c3 = 0u;
            }
        }

        const float max_top0 = chave_topk_u32_para_f32(chave_top0);
        const float meu_top_v = chave_topk_u32_para_f32(minha_chave_top);
        const float ex = (tid < 8u) ? expf(meu_top_v - max_top0) : 0.0f;
        float soma = ex;
        soma += dpp_mover_f32<kDppXor1>(soma);
        soma += dpp_mover_f32<kDppXor2>(soma);
        soma += dpp_mover_f32<kDppMeioEspelho>(soma);

        const int32_t meu_e = int32_t(255u - (minha_chave_top & 0xffu));
        if (tid < 8u) {
            lds_e[tid] = meu_e;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        if (tid < 8u) {
            uint32_t rank = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                rank += uint32_t(lds_e[j] < meu_e);
            }
            tarefas_e_out[rank] = meu_e;
            tarefas_m0_out[rank] = int32_t(rank);
            tarefas_cnt_out[rank] = 1;
            tok_ord_out[rank] = 0LL;
            w_ord_out[rank] = ex * (1.0f / soma);
            if (tid == 0u) {
                *n_tarefas_out = 8;
            }
        }
        return;
    }

    if (bid <= 2u) {
        const uint32_t d = (bid - 1u) * 256u + tid;
        const float g = bf16_para_f32(sh_gu[d]);
        const float u = bf16_para_f32(sh_gu[512u + d]);
        const float s = g * (1.0f / (1.0f + expf(-g)));
        sh_act_out[d] = f32_para_bf16_rne(s * u);
        return;
    }

    const uint32_t grp4 = bid - 3u;
    if (grp4 >= 4u) return;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t kb = grp4 * 4u + wave_s;
    const uint16_t* src = mixed_bf16 + uint64_t(kb) * 128u;
    uint8_t* dst = a_fp8_out + uint64_t(kb) * 128u;
    quantizar_par_fp8_1x128(
        bf16_para_f32(src[lane]), bf16_para_f32(src[lane + 64u]),
        lane, &sa_out[kb], &dst[lane], &dst[lane + 64u]
    );
}

// @llmdoc Macro-kernel MoE rápido para `2 <= L <= 8` (`L_MAX in {4, 8}`, `Grid = 1 + 6 * L`, `Block = 256`, `Occ = 4`):
//         pré-ordena as chaves por lane em rede de 5 comparadores (0 re-varredura interna no laço Top-8 DPP),
//         desenrola integralmente `L_MAX` na Fase 2 com offsets LDS constantes e paraleliza `shared_silu_mul` com
//         1 elemento/thread (`2 * L` CTAs) + `quant_a` (`4 * L` CTAs), mantendo `0-ULP` bit-exato.
template <uint32_t L_MAX>
__global__ __launch_bounds__(256, 4) void kernel_q4_moe_rotear_silu_quant_a_l8(
    const uint16_t* __restrict__ proj_gate,
    int64_t* __restrict__ tok_ord_out,
    float* __restrict__ w_ord_out,
    int32_t* __restrict__ tarefas_e_out,
    int32_t* __restrict__ tarefas_m0_out,
    int32_t* __restrict__ tarefas_cnt_out,
    int32_t* __restrict__ n_tarefas_out,
    const uint16_t* __restrict__ sh_gu,
    uint16_t* __restrict__ sh_act_out,
    const uint16_t* __restrict__ mixed_bf16,
    uint8_t* __restrict__ a_fp8_out,
    float* __restrict__ sa_out,
    uint32_t L,
    uint32_t stride_proj,
    uint32_t stride_shgu
) {
    static_assert(L_MAX == 4u || L_MAX == 8u, "L_MAX must be 4 or 8");
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;

    if (bid == 0u) {
        __shared__ alignas(16) int32_t lds_top_e[L_MAX][8];
        __shared__ float lds_top_w[L_MAX][8];
        __shared__ int32_t lds_wave_c[4];
        __shared__ int32_t lds_wave_t[4];

        if constexpr (L_MAX == 4u) {
            const uint32_t sg = wave_s;
            const uint32_t lg = lane;
            if (sg < L) {
                const uint16_t* row = proj_gate + uint64_t(sg) * stride_proj;
                const uint16_t b0 = row[lg];
                const uint16_t b1 = row[64u + lg];
                const uint16_t b2 = row[128u + lg];
                const uint16_t b3 = row[192u + lg];
                uint32_t c0 = bf16_para_chave_topk_u32(b0, lg);
                uint32_t c1 = bf16_para_chave_topk_u32(b1, 64u + lg);
                uint32_t c2 = bf16_para_chave_topk_u32(b2, 128u + lg);
                uint32_t c3 = bf16_para_chave_topk_u32(b3, 192u + lg);
                ordenar_4_chaves_desc_u32(c0, c1, c2, c3);

                uint32_t minha_chave_top = 0u;
                uint32_t chave_top0 = 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t melhor = reduzir_max_u32_dpp<64u>(c0);
                    if (k == 0u) chave_top0 = melhor;
                    if (lg == k) {
                        minha_chave_top = melhor;
                        lds_top_e[sg][k] = int32_t(255u - (melhor & 0xffu));
                    }
                    if (k + 1u < 8u && c0 == melhor) {
                        c0 = c1;
                        c1 = c2;
                        c2 = c3;
                        c3 = 0u;
                    }
                }
                const float max_top0 = chave_topk_u32_para_f32(chave_top0);
                const float meu_top_v = chave_topk_u32_para_f32(minha_chave_top);
                const float ex = (lg < 8u) ? expf(meu_top_v - max_top0) : 0.0f;
                float soma = ex;
                soma += dpp_mover_f32<kDppXor1>(soma);
                soma += dpp_mover_f32<kDppXor2>(soma);
                soma += dpp_mover_f32<kDppMeioEspelho>(soma);
                if (lg < 8u) lds_top_w[sg][lg] = ex * (1.0f / soma);
            } else if (lg < 8u) {
                lds_top_e[sg][lg] = -1;
            }
        } else {
            const uint32_t sg = tid >> 5;
            const uint32_t lg = tid & 31u;
            if (sg < L) {
                const uint16_t* row = proj_gate + uint64_t(sg) * stride_proj;
                uint16_t br[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) br[j] = row[(j << 5) | lg];
                uint32_t a0 = bf16_para_chave_topk_u32(br[0], lg);
                uint32_t a1 = bf16_para_chave_topk_u32(br[1], 32u + lg);
                uint32_t a2 = bf16_para_chave_topk_u32(br[2], 64u + lg);
                uint32_t a3 = bf16_para_chave_topk_u32(br[3], 96u + lg);
                uint32_t b0 = bf16_para_chave_topk_u32(br[4], 128u + lg);
                uint32_t b1 = bf16_para_chave_topk_u32(br[5], 160u + lg);
                uint32_t b2 = bf16_para_chave_topk_u32(br[6], 192u + lg);
                uint32_t b3 = bf16_para_chave_topk_u32(br[7], 224u + lg);
                ordenar_4_chaves_desc_u32(a0, a1, a2, a3);
                ordenar_4_chaves_desc_u32(b0, b1, b2, b3);

                uint32_t minha_chave_top = 0u;
                uint32_t chave_top0 = 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t m_loc = (a0 > b0) ? a0 : b0;
                    const uint32_t melhor = reduzir_max_u32_dpp<32u>(m_loc);
                    if (k == 0u) chave_top0 = melhor;
                    if (lg == k) {
                        minha_chave_top = melhor;
                        lds_top_e[sg][k] = int32_t(255u - (melhor & 0xffu));
                    }
                    if (k + 1u < 8u) {
                        if (a0 == melhor) { a0 = a1; a1 = a2; a2 = a3; a3 = 0u; }
                        if (b0 == melhor) { b0 = b1; b1 = b2; b2 = b3; b3 = 0u; }
                    }
                }
                const float max_top0 = chave_topk_u32_para_f32(chave_top0);
                const float meu_top_v = chave_topk_u32_para_f32(minha_chave_top);
                const float ex = (lg < 8u) ? expf(meu_top_v - max_top0) : 0.0f;
                float soma = ex;
                soma += dpp_mover_f32<kDppXor1>(soma);
                soma += dpp_mover_f32<kDppXor2>(soma);
                soma += dpp_mover_f32<kDppMeioEspelho>(soma);
                if (lg < 8u) lds_top_w[sg][lg] = ex * (1.0f / soma);
            } else if (lg < 8u) {
                lds_top_e[sg][lg] = -1;
            }
        }
        __syncthreads();

        const int32_t meu_e = int32_t(tid);
        uint32_t mask = 0u;
        uint32_t t_first = 0u;
        float w_first = 0.0f;
        #pragma unroll
        for (uint32_t t = 0u; t < L_MAX; ++t) {
            const int4 e0 = reinterpret_cast<const int4*>(lds_top_e[t])[0];
            const int4 e1 = reinterpret_cast<const int4*>(lds_top_e[t])[1];
            const bool hit =
                (e0.x == meu_e) || (e0.y == meu_e) || (e0.z == meu_e) || (e0.w == meu_e) ||
                (e1.x == meu_e) || (e1.y == meu_e) || (e1.z == meu_e) || (e1.w == meu_e);
            if (hit) {
                const uint32_t k_hit =
                    ((e0.y == meu_e) ? 1u : 0u) |
                    ((e0.z == meu_e) ? 2u : 0u) |
                    ((e0.w == meu_e) ? 3u : 0u) |
                    ((e1.x == meu_e) ? 4u : 0u) |
                    ((e1.y == meu_e) ? 5u : 0u) |
                    ((e1.z == meu_e) ? 6u : 0u) |
                    ((e1.w == meu_e) ? 7u : 0u);
                mask |= (1u << t);
                t_first = t;
                w_first = lds_top_w[t][k_hit];
            }
        }
        const int32_t c = int32_t(__popc(mask));
        const int32_t n_blks = (c + 15) >> 4;
        const int32_t sc = varredura_inclusiva_wave64_i32(c, lane);
        const int32_t st = varredura_inclusiva_wave64_i32(n_blks, lane);
        if (lane == 63u) {
            lds_wave_c[wave_s] = sc;
            lds_wave_t[wave_s] = st;
        }
        __syncthreads();

        int32_t off_c = 0, off_t = 0;
        if (wave_s >= 1u) { off_c += lds_wave_c[0]; off_t += lds_wave_t[0]; }
        if (wave_s >= 2u) { off_c += lds_wave_c[1]; off_t += lds_wave_t[1]; }
        if (wave_s >= 3u) { off_c += lds_wave_c[2]; off_t += lds_wave_t[2]; }

        const int32_t m0 = (sc + off_c) - c;
        const int32_t tidx = (st + off_t) - n_blks;
        if (wave_s == 3u && lane == 63u) {
            *n_tarefas_out = tidx + n_blks;
        }
        if (c > 0) {
            tarefas_e_out[tidx] = meu_e;
            tarefas_m0_out[tidx] = m0;
            tarefas_cnt_out[tidx] = c;
            if (c == 1) {
                tok_ord_out[m0] = int64_t(t_first);
                w_ord_out[m0] = w_first;
            } else {
                int32_t pos = m0;
                while (mask != 0u) {
                    const uint32_t t = uint32_t(__builtin_ctz(mask));
                    mask &= (mask - 1u);
                    tok_ord_out[pos] = int64_t(t);
                    w_ord_out[pos] = buscar_peso_expert_top8_lds(lds_top_e[t], lds_top_w[t], meu_e);
                    ++pos;
                }
            }
        }
        return;
    }

    const uint32_t sh_ctas = 2u * L;
    if (bid <= sh_ctas) {
        const uint32_t s_idx = bid - 1u;
        const uint32_t tok = s_idx >> 1;
        const uint32_t d = (s_idx & 1u) * 256u + tid;
        const uint16_t* row = sh_gu + uint64_t(tok) * stride_shgu;
        const float g = bf16_para_f32(row[d]);
        const float u = bf16_para_f32(row[512u + d]);
        const float s = g * (1.0f / (1.0f + expf(-g)));
        sh_act_out[uint64_t(tok) * 512u + d] = f32_para_bf16_rne(s * u);
        return;
    }

    const uint32_t idx = bid - 1u - sh_ctas;
    const uint32_t tok = idx >> 2;
    if (tok >= L) return;
    const uint32_t kb = (idx & 3u) * 4u + wave_s;
    const uint16_t* src = mixed_bf16 + uint64_t(tok) * 2048u + uint64_t(kb) * 128u;
    uint8_t* dst = a_fp8_out + uint64_t(tok) * 2048u + uint64_t(kb) * 128u;
    quantizar_par_fp8_1x128(
        bf16_para_f32(src[lane]), bf16_para_f32(src[lane + 64u]),
        lane, &sa_out[uint64_t(tok) * 16u + kb], &dst[lane], &dst[lane + 64u]
    );
}

// @llmdoc Macro-kernel MoE rápido para `9 <= L <= 32` (`PASSOS_16 in {1, 2}`, `Grid = 1 + 3 * L`, `Block = 512`, `Occ = 2`):
//         elimina `Block = 1024` (`Occ = 1` com 75% de waves ociosas nos CTAs `1..5*L`), ativando 100% das 8 waves em
//         `shared_silu_mul` (`L` CTAs, 1 elem/thread) e `quant_a` (`2 * L` CTAs), enquanto o CTA 0 usa pré-ordenação
//         branchless de 2 metades (`TPG = 32`, 1 único passo em `L <= 16`) mantendo `0-ULP` bit-exato.
template <uint32_t PASSOS_16>
__global__ __launch_bounds__(512, 2) void kernel_q4_moe_rotear_silu_quant_a_l32(
    const uint16_t* __restrict__ proj_gate,
    int64_t* __restrict__ tok_ord_out,
    float* __restrict__ w_ord_out,
    int32_t* __restrict__ tarefas_e_out,
    int32_t* __restrict__ tarefas_m0_out,
    int32_t* __restrict__ tarefas_cnt_out,
    int32_t* __restrict__ n_tarefas_out,
    const uint16_t* __restrict__ sh_gu,
    uint16_t* __restrict__ sh_act_out,
    const uint16_t* __restrict__ mixed_bf16,
    uint8_t* __restrict__ a_fp8_out,
    float* __restrict__ sa_out,
    uint32_t L,
    uint32_t stride_proj,
    uint32_t stride_shgu
) {
    static_assert(PASSOS_16 == 1u || PASSOS_16 == 2u, "PASSOS_16 must be 1 or 2");
    constexpr uint32_t L_CAP_LDS = PASSOS_16 * 16u;
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..7
    const uint32_t lane = tid & 63u;

    if (bid == 0u) {
        __shared__ uint32_t lds_tok_mask[256];
        __shared__ int32_t lds_m0[256];
        __shared__ alignas(16) int32_t lds_top_e[L_CAP_LDS][8];
        __shared__ float lds_top_w[L_CAP_LDS][8];
        __shared__ int32_t lds_wave_c[4];
        __shared__ int32_t lds_wave_t[4];

        if (wave_s < 4u) {
            lds_tok_mask[tid] = 0u;
        }
        __syncthreads();

        const uint32_t sub_tok = tid >> 5;  // 0..15
        const uint32_t lg = tid & 31u;
        #pragma unroll
        for (uint32_t p = 0u; p < PASSOS_16; ++p) {
            const uint32_t sg = p * 16u + sub_tok;
            if (sg < L) {
                const uint16_t* row = proj_gate + uint64_t(sg) * stride_proj;
                uint16_t br[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) br[j] = row[(j << 5) | lg];
                uint32_t a0 = bf16_para_chave_topk_u32(br[0], lg);
                uint32_t a1 = bf16_para_chave_topk_u32(br[1], 32u + lg);
                uint32_t a2 = bf16_para_chave_topk_u32(br[2], 64u + lg);
                uint32_t a3 = bf16_para_chave_topk_u32(br[3], 96u + lg);
                uint32_t b0 = bf16_para_chave_topk_u32(br[4], 128u + lg);
                uint32_t b1 = bf16_para_chave_topk_u32(br[5], 160u + lg);
                uint32_t b2 = bf16_para_chave_topk_u32(br[6], 192u + lg);
                uint32_t b3 = bf16_para_chave_topk_u32(br[7], 224u + lg);
                ordenar_4_chaves_desc_u32(a0, a1, a2, a3);
                ordenar_4_chaves_desc_u32(b0, b1, b2, b3);

                uint32_t minha_chave_top = 0u;
                uint32_t chave_top0 = 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t m_loc = (a0 > b0) ? a0 : b0;
                    const uint32_t melhor = reduzir_max_u32_dpp<32u>(m_loc);
                    if (k == 0u) chave_top0 = melhor;
                    if (lg == k) minha_chave_top = melhor;
                    if (k + 1u < 8u) {
                        if (a0 == melhor) { a0 = a1; a1 = a2; a2 = a3; a3 = 0u; }
                        if (b0 == melhor) { b0 = b1; b1 = b2; b2 = b3; b3 = 0u; }
                    }
                }
                if (lg < 8u) {
                    const uint32_t meu_e = 255u - (minha_chave_top & 0xffu);
                    lds_top_e[sg][lg] = int32_t(meu_e);
                    atomicOr(&lds_tok_mask[meu_e], 1u << sg);
                }
                const float max_top0 = chave_topk_u32_para_f32(chave_top0);
                const float meu_top_v = chave_topk_u32_para_f32(minha_chave_top);
                const float ex = (lg < 8u) ? expf(meu_top_v - max_top0) : 0.0f;
                float soma = ex;
                soma += dpp_mover_f32<kDppXor1>(soma);
                soma += dpp_mover_f32<kDppXor2>(soma);
                soma += dpp_mover_f32<kDppMeioEspelho>(soma);
                if (lg < 8u) lds_top_w[sg][lg] = ex * (1.0f / soma);
            }
        }
        __syncthreads();

        int32_t c = 0;
        int32_t n_blks = 0;
        int32_t sc = 0;
        int32_t st = 0;
        if (wave_s < 4u) {
            const uint32_t mask = lds_tok_mask[tid];
            c = int32_t(__popc(mask));
            n_blks = (c + 15) >> 4;
            sc = varredura_inclusiva_wave64_i32(c, lane);
            st = varredura_inclusiva_wave64_i32(n_blks, lane);
            if (lane == 63u) {
                lds_wave_c[wave_s] = sc;
                lds_wave_t[wave_s] = st;
            }
        }
        __syncthreads();

        if (wave_s < 4u) {
            int32_t off_c = 0, off_t = 0;
            if (wave_s >= 1u) { off_c += lds_wave_c[0]; off_t += lds_wave_t[0]; }
            if (wave_s >= 2u) { off_c += lds_wave_c[1]; off_t += lds_wave_t[1]; }
            if (wave_s >= 3u) { off_c += lds_wave_c[2]; off_t += lds_wave_t[2]; }

            const int32_t m0 = (sc + off_c) - c;
            const int32_t tidx = (st + off_t) - n_blks;
            lds_m0[tid] = m0;
            if (wave_s == 3u && lane == 63u) {
                *n_tarefas_out = tidx + n_blks;
            }
            if (c > 0) {
                const int32_t meu_e = int32_t(tid);
                const int32_t cnt0 = (c < 16) ? c : 16;
                tarefas_e_out[tidx] = meu_e;
                tarefas_m0_out[tidx] = m0;
                tarefas_cnt_out[tidx] = cnt0;
                if (c > 16) {
                    tarefas_e_out[tidx + 1] = meu_e;
                    tarefas_m0_out[tidx + 1] = m0 + 16;
                    tarefas_cnt_out[tidx + 1] = c - 16;
                }
            }
        }
        __syncthreads();

        const uint32_t total_rotas = L << 3;
        if (tid < total_rotas) {
            const uint32_t t = tid >> 3;
            const uint32_t k = tid & 7u;
            const uint32_t eid = uint32_t(lds_top_e[t][k]);
            const uint32_t mask_e = lds_tok_mask[eid];
            const uint32_t rank = uint32_t(__popc(mask_e & ((1u << t) - 1u)));
            const int32_t pos = lds_m0[eid] + int32_t(rank);
            tok_ord_out[pos] = int64_t(t);
            w_ord_out[pos] = lds_top_w[t][k];
        }
        return;
    }

    if (bid <= L) {
        const uint32_t tok = bid - 1u;
        const uint16_t* row = sh_gu + uint64_t(tok) * stride_shgu;
        const float g = bf16_para_f32(row[tid]);
        const float u = bf16_para_f32(row[512u + tid]);
        const float s = g * (1.0f / (1.0f + expf(-g)));
        sh_act_out[uint64_t(tok) * 512u + tid] = f32_para_bf16_rne(s * u);
        return;
    }

    const uint32_t q_idx = bid - 1u - L;
    const uint32_t tok = q_idx >> 1;
    if (tok >= L) return;
    const uint32_t kb = (q_idx & 1u) * 8u + wave_s;
    const uint16_t* src = mixed_bf16 + uint64_t(tok) * 2048u + uint64_t(kb) * 128u;
    uint8_t* dst = a_fp8_out + uint64_t(tok) * 2048u + uint64_t(kb) * 128u;
    quantizar_par_fp8_1x128(
        bf16_para_f32(src[lane]), bf16_para_f32(src[lane + 64u]),
        lane, &sa_out[uint64_t(tok) * 16u + kb], &dst[lane], &dst[lane + 64u]
    );
}

extern "C" int mk_q4_moe_rotear_silu_quant_a(
    const uint16_t* proj_gate,
    int64_t* tok_ord_out,
    float* w_ord_out,
    int32_t* tarefas_e_out,
    int32_t* tarefas_m0_out,
    int32_t* tarefas_cnt_out,
    int32_t* n_tarefas_out,
    const uint16_t* sh_gu,
    uint16_t* sh_act_out,
    const uint16_t* mixed_bf16,
    uint8_t* a_fp8_out,
    float* sa_out,
    int32_t L,
    int32_t stride_proj,
    int32_t stride_shgu,
    void* stream_ptr
) {
    if (!proj_gate || !tok_ord_out || !w_ord_out || !tarefas_e_out || !tarefas_m0_out ||
        !tarefas_cnt_out || !n_tarefas_out || !sh_gu || !sh_act_out || !mixed_bf16 ||
        !a_fp8_out || !sa_out || L <= 0 || L > int32_t(kMaxLDec) || stride_proj < 257 || stride_shgu < 1024) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint32_t uL = uint32_t(L);
    if (uL == 1u) {
        hipLaunchKernelGGL(
            kernel_q4_moe_rotear_silu_quant_a_l1,
            dim3(7u), dim3(256), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out,
            n_tarefas_out, sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out
        );
    } else if (uL <= 4u) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_moe_rotear_silu_quant_a_l8<4u>),
            dim3(1u + 6u * uL), dim3(256), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out,
            n_tarefas_out, sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out,
            uL, uint32_t(stride_proj), uint32_t(stride_shgu)
        );
    } else if (uL <= 8u) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_moe_rotear_silu_quant_a_l8<8u>),
            dim3(1u + 6u * uL), dim3(256), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out,
            n_tarefas_out, sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out,
            uL, uint32_t(stride_proj), uint32_t(stride_shgu)
        );
    } else if (uL <= 16u) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_moe_rotear_silu_quant_a_l32<1u>),
            dim3(1u + 3u * uL), dim3(512), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out,
            n_tarefas_out, sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out,
            uL, uint32_t(stride_proj), uint32_t(stride_shgu)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_moe_rotear_silu_quant_a_l32<2u>),
            dim3(1u + 3u * uL), dim3(512), 0, stream,
            proj_gate, tok_ord_out, w_ord_out, tarefas_e_out, tarefas_m0_out, tarefas_cnt_out,
            n_tarefas_out, sh_gu, sh_act_out, mixed_bf16, a_fp8_out, sa_out,
            uL, uint32_t(stride_proj), uint32_t(stride_shgu)
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa `gemm_skinny` (`w_moe_rt_shgu [1281, 2048]`) + `shared_silu_mul` + `quant_a 1×128 FP8` + `moe_rotear_agrupar`
 * em **1 único lançamento HIP** para `2 <= L <= 8` (`Grid = 321 + 2 * L <= 337 <= 512` slots simultâneos `Occ=2`,
 * 1 única onda nas 256 CUs da MI350X), e em `2` lançamentos (`mk_q4_gemm_skinny_bf16` + `mk_q4_moe_rotear_silu_quant_a`)
 * para `L == 1` e `9 <= L <= 32`.
 *
 * @param mixed_bf16 Entrada BF16 `[L, 2048]` misturada pelo HC (alinhada a 16 B).
 * @param w_rt_shgu Peso fundido BF16 `[1281, 2048]` (`[0..255]` router, `[256]` shared_gate, `[257..1280]` shared_gu).
 * @param rt_shgu_out Buffer BF16 `[L, 1281]` recebendo os logits (inclusive `col 256` consumida pelo epílogo MoE).
 * @param tok_ord_out Saída `int64 [8 * L]` com os tokens ordenados por especialista.
 * @param w_ord_out Saída FP32 `[8 * L]` com os pesos softmax ordenados por rota.
 * @param tarefas_e_out,tarefas_m0_out,tarefas_cnt_out,n_tarefas_out Descritores de tarefas MoE (`blocos <= 16`).
 * @param sh_act_out Saída BF16 `[L, 512]` de `silu(gate) * up` do shared expert.
 * @param a_fp8_out Saída `uint8_t [L, 2048]` OCP FP8 E4M3FN (`±448`).
 * @param sa_out Saída FP32 `[L, 16]` com escalas `1x128` por bloco K.
 * @param tile_cnt_u32 Contador GPU zerado `uint32 [>= 1]` por instância (`nullptr` usa `.bss` interno; resetado a `0u` ao final).
 * @param L Quantidade de tokens do passo (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Em `2 <= L <= 8`, elimina `40` lançamentos separados por passo do modelo alvo via coerência `sc1` no MALL
 *         sobre `g_q4_moe_rt_mall_u32` (scratch `.bss` singleton por GPU: export **não-reentrante** entre streams concorrentes
 *         no mesmo device, exigindo serialização na mesma stream de decode). Mantém `0-ULP` bit-a-bit em todo `L = 1..32`,
 *         `<= 128` VGPRs, `0` spill, `0 ds_bpermute` e `100%` HIP-Graph-safe.
 */
extern "C" int mk_q4_gemm_skinny_bf16(
    const uint16_t* A,
    const uint16_t* W,
    uint16_t* C,
    int L,
    int N,
    int K,
    void* stream_ptr
);

extern "C" int mk_q4_moe_gemm_rotear_silu_quant_1launch_bf16(
    const uint16_t* mixed_bf16,
    const uint16_t* w_rt_shgu,
    uint16_t* rt_shgu_out,
    int64_t* tok_ord_out,
    float* w_ord_out,
    int32_t* tarefas_e_out,
    int32_t* tarefas_m0_out,
    int32_t* tarefas_cnt_out,
    int32_t* n_tarefas_out,
    uint16_t* sh_act_out,
    uint8_t* a_fp8_out,
    float* sa_out,
    uint32_t* tile_cnt_u32,
    int32_t L,
    void* stream_ptr
) {
    if (!mixed_bf16 || !w_rt_shgu || !rt_shgu_out || !tok_ord_out || !w_ord_out ||
        !tarefas_e_out || !tarefas_m0_out || !tarefas_cnt_out || !n_tarefas_out ||
        !sh_act_out || !a_fp8_out || !sa_out || L <= 0 || L > int32_t(kMaxLDec)) {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(mixed_bf16) | reinterpret_cast<uintptr_t>(w_rt_shgu)) & 15u) != 0u) {
        return -1;
    }
    if (tile_cnt_u32 != nullptr && (reinterpret_cast<uintptr_t>(tile_cnt_u32) & 3u) != 0u) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint32_t uL = uint32_t(L);
    if (uL >= 2u && uL <= 8u) {
        const uint32_t grid_x = 321u + 2u * uL;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_moe_rt_shgu_rotear_silu_quant_1launch_bf16<8u>),
            dim3(grid_x), dim3(512), 0, stream,
            mixed_bf16, w_rt_shgu, rt_shgu_out, tok_ord_out, w_ord_out,
            tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
            sh_act_out, a_fp8_out, sa_out, tile_cnt_u32, uL
        );
        return int(hipGetLastError());
    }
    const int rc_gemm = mk_q4_gemm_skinny_bf16(mixed_bf16, w_rt_shgu, rt_shgu_out, L, 1281, 2048, stream_ptr);
    if (rc_gemm != 0) return rc_gemm;
    return mk_q4_moe_rotear_silu_quant_a(
        rt_shgu_out, tok_ord_out, w_ord_out,
        tarefas_e_out, tarefas_m0_out, tarefas_cnt_out, n_tarefas_out,
        rt_shgu_out + 257u, sh_act_out, mixed_bf16, a_fp8_out, sa_out,
        L, 1281, 1281, stream_ptr
    );
}

extern "C" int mk_q4_moe_shared_sigmoid_mul_f32(
    const uint16_t* sh_down,
    const uint16_t* proj_gate,
    float* saida_acc_out,
    int L,
    int stride_proj,
    void* stream_ptr
) {
    if (!sh_down || !proj_gate || !saida_acc_out || L <= 0 || stride_proj < 257) return -1;
    hipLaunchKernelGGL(
        kernel_q4_moe_shared_sigmoid_mul_f32,
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        sh_down, proj_gate, saida_acc_out, uint32_t(L), uint32_t(stride_proj)
    );
    return int(hipGetLastError());
}

/**
 * Executa MoE Decode Gate+Up+SiLU+Quant FP8 (`2×Split-N × 4×Split-K`, `Block=512`) em `9 <= L <= 32`, lendo
 * `mixed_fp8 [L, 2048]` e `s_mixed [L, 16]` via indireção por `tok_ord`.
 *
 * @param mixed_fp8 Ativações quantizadas OCP FP8 E4M3FN `[L, 2048]` (8× menos escrita HBM3E que `a_ord_fp8`).
 * @param s_mixed Escalas FP32 `[L, 16]` produzidas por `mk_moe_quant_a_1x128_fp8`.
 * @param tok_ord Mapeamento rota -> token `int64 [R]` produzido por `mk_q4_moe_rotear_silu_quant_a`.
 * @param w13_banco,s13_banco Pesos W13 FP8 `[256, 1024, 2048]` (`shuffle16x16`) e escalas `[256, 8, 16]`.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas MoE.
 * @param inter_fp8,s_inter Ativações intermediárias quantizadas FP8 `[R, 512]` e escalas `[R, 4]`.
 * @param max_blocos Limite superior de blocos para a grade fixa CUDAGraph (`<= 256`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Salto v15/v18/v22: estende `sk4` (`16 KiB` LDS, `<= 128 VGPRs`, 0 spill) até `max_blocos <= 256` (`B=8 L=32`),
 *         com `swizzle_xcd8_linear`, escalas `sa`/`sw` carregadas 1× fora do K-loop e pipeline 2-vias `fg[2]`/`fu[2]`.
 *         Nota numérica: as variantes Gate+Up possuem ordens de associação FP32 distintas conforme regime e export
 *         (`sn16_sk8` em `max_blocos <= 32` via `mk_q4_moe_decode_gate_up_splitn8_indireto_fp8`, `sk16`/`sk4`/`4d`
 *         neste export e `splitn8` em `max_blocos > 32` no export splitn8), sem equivalência bit a bit entre regimes.
 */
extern "C" int mk_q4_moe_decode_gate_up_indireto_fp8(
    const uint8_t* mixed_fp8,
    const float* s_mixed,
    const int64_t* tok_ord,
    const uint8_t* w13_banco,
    const float* s13_banco,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    uint8_t* inter_fp8,
    float* s_inter,
    int max_blocos,
    void* stream_ptr
) {
    if (!mixed_fp8 || !s_mixed || !tok_ord || !w13_banco || !s13_banco || !tarefas_e || !tarefas_m0 ||
        !tarefas_cnt || !n_tarefas_ptr || !inter_fp8 || !s_inter || max_blocos <= 0) {
        return -1;
    }
    // Regime `9 <= L <= 32` (`max_blocos = 8 * L`): Split-K=4, `Block=512`, 16 KiB de LDS. Até `L = 8` a rota é
    // `mk_q4_moe_decode_gate_up_splitn8_indireto_fp8`.
    if (max_blocos > 256) return -1;
    hipLaunchKernelGGL(
        kernel_q4_moe_decode_gate_up_sk4_fp8,
        dim3(4u, uint32_t(max_blocos)), dim3(512), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco, tarefas_e, tarefas_m0, tarefas_cnt,
        n_tarefas_ptr, inter_fp8, s_inter
    );
    return int(hipGetLastError());
}

/**
 * Executa MoE Decode Gate+Up+SiLU FP8 indireto com Split-N/Split-K sobre `inter_f32_scratch [R, 512]`
 * residente em L2, com epílogo opcional `kernel_q4_moe_quant_inter_f32_para_fp8`:
 * - `max_blocos <= 256` (`L <= 32`, de `B=1` a `B=8`): `kernel_q4_moe_decode_gate_up_sn16_sk8_fp8`
 *   (`Grid=(16, max_blocos)`, `Block=512`, `Split-N=16 × Split-K=8`, `8 KiB` LDS -> 100% das 256 CUs!); quando
 *   `inter_fp8 == nullptr && s_inter == nullptr`, pula o 2º launch `quant_inter_f32_para_fp8` para consumo direto
 *   por `mk_q4_moe_decode_down_scatter_rotas_f32_fp8` (salto v18/v21: 0 launch `quant_inter` em `L <= 8`!).
 *
 * @param mixed_fp8 Ativações quantizadas OCP FP8 E4M3FN `[L, 2048]`.
 * @param s_mixed Escalas FP32 `[L, 16]`.
 * @param tok_ord Mapeamento rota -> token `int64 [R]`.
 * @param w13_banco,s13_banco Pesos W13 FP8 `[256, 1024, 2048]` (`shuffle16x16`) e escalas `[256, 8, 16]`.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas MoE.
 * @param inter_f32_scratch Buffer FP32 `[R, 512]` (dedicado, sem alias com `parcial_rotas`).
 * @param inter_fp8,s_inter Ativações intermediárias quantizadas FP8 `[R, 512]` e escalas `[R, 4]`, ou ambos `nullptr`
 *                          para pular `quant_inter_f32_para_fp8`.
 * @param max_blocos Limite superior de blocos para a grade fixa CUDAGraph (`<= 256`).
 * @param R Total de rotas ativas (`L * 8`, `1 <= R <= 256`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Despacha `sn16_sk8`, que grava `inter_f32_scratch`; quando `inter_fp8 == nullptr && s_inter == nullptr`, pula o
 *         2º launch `quant_inter_f32_para_fp8`. Com 16 CTAs por tarefa, a grade cobre as 256 CUs em qualquer lote. Nota
 *         numérica: `sn16_sk8` e `sk4` somam as parciais K em ordens distintas.
 */
extern "C" int mk_q4_moe_decode_gate_up_splitn8_indireto_fp8(
    const uint8_t* mixed_fp8,
    const float* s_mixed,
    const int64_t* tok_ord,
    const uint8_t* w13_banco,
    const float* s13_banco,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* inter_f32_scratch,
    uint8_t* inter_fp8,
    float* s_inter,
    int max_blocos,
    int R,
    void* stream_ptr
) {
    const bool modo_f32_fundido = (inter_fp8 == nullptr && s_inter == nullptr);
    if (!mixed_fp8 || !s_mixed || !tok_ord || !w13_banco || !s13_banco || !tarefas_e || !tarefas_m0 ||
        !tarefas_cnt || !n_tarefas_ptr || !inter_f32_scratch ||
        (!modo_f32_fundido && (!inter_fp8 || !s_inter)) ||
        max_blocos <= 0 || max_blocos > int(kMaxRDec) || R <= 0 || R > int(kMaxRDec)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        kernel_q4_moe_decode_gate_up_sn16_sk8_fp8,
        dim3(16u, uint32_t(max_blocos)), dim3(512), 0, stream,
        mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco, tarefas_e, tarefas_m0, tarefas_cnt,
        n_tarefas_ptr, inter_f32_scratch
    );
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess || modo_f32_fundido) return int(err1);

    hipLaunchKernelGGL(
        kernel_q4_moe_quant_inter_f32_para_fp8,
        dim3(uint32_t(R)), dim3(256), 0, stream,
        inter_f32_scratch, inter_fp8, s_inter, uint32_t(R)
    );
    return int(hipGetLastError());
}

extern "C" int mk_q4_moe_decode_down_scatter_fp8(
    const uint8_t* inter_fp8,
    const float* s_inter,
    const uint8_t* w2_banco,
    const float* s2_banco,
    const int64_t* tok_ord,
    const float* w_ord,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* parcial_rotas,
    float* saida_acc,
    int max_blocos,
    int L,
    void* stream_ptr
) {
    if (!inter_fp8 || !s_inter || !w2_banco || !s2_banco || !tok_ord || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr || !parcial_rotas || !saida_acc ||
        max_blocos <= 0 || L <= 0 || L > int(kMaxLDec)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (max_blocos <= 32) {
        hipLaunchKernelGGL(
            kernel_q4_moe_decode_down_scatter_n64_fp8,
            dim3(32u, uint32_t(max_blocos)), dim3(256), 0, stream,
            inter_fp8, s_inter, w2_banco, s2_banco, w_ord, tarefas_e, tarefas_m0, tarefas_cnt,
            n_tarefas_ptr, parcial_rotas
        );
    } else {
        hipLaunchKernelGGL(
            kernel_q4_moe_decode_down_scatter_fp8,
            dim3(16u, uint32_t(max_blocos)), dim3(256), 0, stream,
            inter_fp8, s_inter, w2_banco, s2_banco, w_ord, tarefas_e, tarefas_m0, tarefas_cnt,
            n_tarefas_ptr, parcial_rotas
        );
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) return int(err);
    const uint32_t R = uint32_t(L) * 8u;
    hipLaunchKernelGGL(
        kernel_q4_moe_decode_down_reduce_fp32,
        dim3(8u, uint32_t(L)), dim3(256), 0, stream,
        tok_ord, parcial_rotas, saida_acc, R, uint32_t(L)
    );
    return int(hipGetLastError());
}

/**
 * Executa somente a projeção MoE Down FP8 Split-K×4 gravando cada rota ponderada em `parcial_rotas[row_glob, n]`,
 * sem disparar o kernel de redução separado (consumido diretamente por `mk_q4_moe_shared_down_reduce_hc_injetar_bf16`).
 *
 * @param inter_fp8 Ativações intermediárias OCP FP8 E4M3FN `[R, 512]`.
 * @param s_inter Escalas FP32 `[R, 4]`.
 * @param w2_banco Pesos W2 FP8 `[256, 2048, 512]` em layout `shuffle16x16`.
 * @param s2_banco Escalas W2 FP32 `[256, 16, 4]`.
 * @param w_ord Pesos de roteamento softmax FP32 `[R]`.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas produzidos por `mk_q4_moe_rotear_silu_quant_a`.
 * @param parcial_rotas Buffer FP32 `[R, 2048]` (`R <= 256`) recebendo cada rota sem `atomicAdd`.
 * @param max_blocos Limite superior de tarefas para a grade fixa CUDAGraph (`<= 256`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc CDNA4 (`16x16x128_fp8`, `0 ds_swizzle`): despacha `N_BLK=64` (`Grid=(32, max_blocos)`, 4 KiB LDS, `Occ=4`)
 *         em `max_blocos <= 32` e `N_BLK=128` (`Grid=(16, max_blocos)`, 8 KiB LDS, 8 tiles N em voo) em `max_blocos > 32`,
 *         ambos com `swizzle_xcd8_linear` e `wave_s` SGPR.
 */
extern "C" int mk_q4_moe_decode_down_scatter_rotas_fp8(
    const uint8_t* inter_fp8,
    const float* s_inter,
    const uint8_t* w2_banco,
    const float* s2_banco,
    const float* w_ord,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* parcial_rotas,
    int max_blocos,
    void* stream_ptr
) {
    if (!inter_fp8 || !s_inter || !w2_banco || !s2_banco || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr || !parcial_rotas ||
        max_blocos <= 0) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (max_blocos <= 32) {
        hipLaunchKernelGGL(
            kernel_q4_moe_decode_down_scatter_n64_fp8,
            dim3(32u, uint32_t(max_blocos)), dim3(256), 0, stream,
            inter_fp8, s_inter, w2_banco, s2_banco, w_ord, tarefas_e, tarefas_m0, tarefas_cnt,
            n_tarefas_ptr, parcial_rotas
        );
    } else {
        hipLaunchKernelGGL(
            kernel_q4_moe_decode_down_scatter_fp8,
            dim3(16u, uint32_t(max_blocos)), dim3(256), 0, stream,
            inter_fp8, s_inter, w2_banco, s2_banco, w_ord, tarefas_e, tarefas_m0, tarefas_cnt,
            n_tarefas_ptr, parcial_rotas
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa a projeção MoE Down FP8 Split-K×4 `N_BLK = 64` com quantização 1×128 OCP FP8 E4M3FN fundida diretamente
 * sobre `inter_f32 [R, 512]` (residente em L2), gravando cada rota ponderada em `parcial_rotas[row_glob, n]`
 * sem launch separado de `quant_inter_f32_para_fp8`.
 *
 * @param inter_f32 Ativações intermediárias FP32 `[R, 512]` geradas por `sn16_sk8_fp8` (NÃO pode aliasar `parcial_rotas`).
 * @param w2_banco Pesos W2 FP8 `[256, 2048, 512]` em layout `shuffle16x16`.
 * @param s2_banco Escalas W2 FP32 `[256, 16, 4]`.
 * @param w_ord Pesos de roteamento softmax FP32 `[R]`.
 * @param tarefas_e,tarefas_m0,tarefas_cnt,n_tarefas_ptr Descritores de tarefas produzidos por `mk_q4_moe_rotear_silu_quant_a`.
 * @param parcial_rotas Buffer FP32 `[R, 2048]` (`R <= 256`) recebendo cada rota sem `atomicAdd`.
 * @param max_blocos Limite superior de tarefas/rotas para a grade fixa CUDAGraph (`1 <= max_blocos <= 256`; `<= 32` em `B=1, L <= 4`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou sobreposição de buffers (`inter_f32` vs `parcial_rotas`), ou código `hipError_t`.
 * @llmdoc Salto v18 (ABI v12): lança `kernel_q4_moe_decode_down_scatter_f32_fp8` (32 CTAs de 64 colunas por tarefa até
 *         64 tarefas, 16 de 128 colunas acima; `Block=256`, `<= 128 VGPRs`, 0 spill, 0 `__syncthreads()` extra) eliminando `quant_inter_f32_para_fp8`.
 *         Guarda fail-loud contra aliasing: retorna `-1` se os intervalos de bytes `[inter_f32, inter_f32 + R * 512)`
 *         e `[parcial_rotas, parcial_rotas + R * 2048)` (`R = max_blocos`) se sobrepuserem (`a0 < b1 && b0 < a1`).
 */
extern "C" int mk_q4_moe_decode_down_scatter_rotas_f32_fp8(
    const float* inter_f32,
    const uint8_t* w2_banco,
    const float* s2_banco,
    const float* w_ord,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* parcial_rotas,
    int max_blocos,
    void* stream_ptr
) {
    if (!inter_f32 || !w2_banco || !s2_banco || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr || !parcial_rotas ||
        max_blocos <= 0 || max_blocos > int(kMaxRDec)) {
        return -1;
    }
    // Guarda fail-loud de aliasing entre `inter_f32 [R, 512]` e `parcial_rotas [R, 2048]` (`R = max_blocos`).
    const uint64_t a0 = uint64_t(reinterpret_cast<uintptr_t>(inter_f32));
    const uint64_t b0 = uint64_t(reinterpret_cast<uintptr_t>(parcial_rotas));
    const uint64_t a1 = a0 + uint64_t(max_blocos) * 512ull * sizeof(float);
    const uint64_t b1 = b0 + uint64_t(max_blocos) * 2048ull * sizeof(float);
    if (a1 < a0 || b1 < b0 || (a0 < b1 && b0 < a1)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (max_blocos <= 64) {
        hipLaunchKernelGGL(
            kernel_q4_moe_decode_down_scatter_f32_fp8<4u>,
            dim3(32u, uint32_t(max_blocos)), dim3(256), 0, stream,
            inter_f32, w2_banco, s2_banco, w_ord, tarefas_e, tarefas_m0, tarefas_cnt,
            n_tarefas_ptr, parcial_rotas
        );
    } else {
        hipLaunchKernelGGL(
            kernel_q4_moe_decode_down_scatter_f32_fp8<8u>,
            dim3(16u, uint32_t(max_blocos)), dim3(256), 0, stream,
            inter_f32, w2_banco, s2_banco, w_ord, tarefas_e, tarefas_m0, tarefas_cnt,
            n_tarefas_ptr, parcial_rotas
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa o epílogo MoE 4-em-1 MFMA 16×16×16 BF16 (`shared_down + shared_sigmoid + moe_down_reduce + hc_injetar`)
 * em 1 único lançamento HIP sem `atomicAdd` (`L = 1..32`, `MAX_R_DEC = 256`).
 *
 * @param sh_act Ativação intermediária do shared expert BF16 `[L, 512]`.
 * @param w_sh_dn Peso `shared_expert.down_proj.weight` BF16 `[2048, 512]`.
 * @param proj_gate Saída do router/shared gate `[L, stride_proj]` BF16 (logit do shared gate na coluna `256`).
 * @param tok_ord Mapeamento rota -> token `int64 [R]` (`R = L * 8 <= 256`).
 * @param parcial_rotas Contribuições ponderadas das rotas FP32 `[R, 2048]`.
 * @param raw_inject Logits de injeção HC BF16 `[L, 4]`.
 * @param x_hc Resíduo HC BF16 `[L, 8192]` atualizado in-place nos 4 ramos.
 * @param stride_proj Passo entre linhas de `proj_gate` (`257` isolado ou `1281` em `w_moe_rt_shgu`).
 * @param L Quantidade de tokens do passo (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Salto v13 (`256` CTAs = `100%` das 256 CUs): Split-K=4 sem K-loop (`N_BLK=8`, `L<=16`) e Split-L
 *         `dim3(128, 2)` (`K_TILE=256` pipelined, `17 <= L <= 32`) com busca paralela `__ballot`, prefetch 8×/4×,
 *         redução fixa `0+1+2+3`, arredondamento BF16 intermediário exato e IEEE sigmoid.
 */
extern "C" int mk_q4_moe_shared_down_reduce_hc_injetar_bf16(
    const uint16_t* sh_act,
    const uint16_t* w_sh_dn,
    const uint16_t* proj_gate,
    const int64_t* tok_ord,
    const float* parcial_rotas,
    const uint16_t* raw_inject,
    uint16_t* x_hc,
    int stride_proj,
    int L,
    void* stream_ptr
) {
    if (!sh_act || !w_sh_dn || !proj_gate || !tok_ord || !parcial_rotas || !raw_inject || !x_hc ||
        stride_proj < 257 || L <= 0 || L > int(kMaxLDec)) {
        return -1;
    }
    const uint32_t R = uint32_t(L) * 8u;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L <= 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_moe_shared_down_reduce_hc_injetar_bf16<8u>),
            dim3(256u), dim3(256), 0, stream,
            sh_act, w_sh_dn, proj_gate, tok_ord, parcial_rotas, raw_inject, x_hc,
            uint32_t(stride_proj), R, uint32_t(L)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_moe_shared_down_reduce_hc_injetar_bf16<16u>),
            dim3(256u), dim3(256), 0, stream,
            sh_act, w_sh_dn, proj_gate, tok_ord, parcial_rotas, raw_inject, x_hc,
            uint32_t(stride_proj), R, uint32_t(L)
        );
    } else {
        hipLaunchKernelGGL(
            kernel_q4_moe_shared_down_reduce_hc_injetar_splitl_bf16,
            dim3(128u, 2u), dim3(1024), 0, stream,
            sh_act, w_sh_dn, proj_gate, tok_ord, parcial_rotas, raw_inject, x_hc,
            uint32_t(stride_proj), R, uint32_t(L)
        );
    }
    return int(hipGetLastError());
}

/**
 * Funde a projeção de saída `[2048, 4096]` (GDN `out_proj` ou QSA `o_proj`) com a injeção residual HC in-place
 * nos 4 ramos de `x_hc [L, 8192]` em 1 único lançamento HIP (`L = 1..32`, 41 camadas/passo):
 * - `L == 1`: produto escalar vetorizado `uint4` 100% coalescido (`Grid=512, Block=256`, 1 wave/linha, 0 LDS);
 * - `2 <= L <= 16`: MFMA CDNA4 `16×16×32` BF16 Split-K=16 `N_BLK=8, K_TILE=1024` double-buffer
 *   (`kernel_q4_out_proj_hc_injetar_mfma_sk16_bf16<4u|8u|16u>`, `Grid=256` = 100% das 256 CUs, `Block=1024`,
 *   `LDS = 50,1 / 68,1 / 104,3 KiB <= 160 KiB`, 5 barreiras totais, 0 `atomicAdd`, 0 spill);
 * - `17 <= L <= 32` (`B=5..8`): MFMA CDNA4 `16×16×32` BF16 1-pass (`kernel_q4_out_proj_hc_injetar_mfma_1pass_l32_bf16`,
 *   `Grid=256, Block=1024`, `32 KiB` LDS, 2 metades M no mesmo XCD com 100% L2 hit em `w_out`, 0 epílogo).
 *
 * @param x_in Ativação de entrada BF16 `[L, 4096]`.
 * @param w_out Peso de projeção BF16 `[2048, 4096]`.
 * @param raw_inject Logits de injeção HC BF16 `[L, 4]`.
 * @param x_hc Resíduo HC BF16 `[L, 8192]` atualizado in-place.
 * @param L Quantidade de tokens do passo (`1 <= L <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc CDNA4 `16×16×32` BF16 `Grid=256` em `2 <= L <= 32`: `mfma_sk16_bf16<4u|8u|16u>` double-buffer (5 barreiras,
 *         `w0..w3` NT no prólogo) em `2 <= L <= 16` e `mfma_1pass_l32_bf16` (1-pass `32 KiB` LDS, 0 Split-K) em `17 <= L <= 32`.
 */
extern "C" int mk_q4_out_proj_hc_injetar_bf16(
    const uint16_t* x_in,
    const uint16_t* w_out,
    const uint16_t* raw_inject,
    uint16_t* x_hc,
    int L,
    void* stream_ptr
) {
    if (!x_in || !w_out || !raw_inject || !x_hc || L <= 0 || L > int(kMaxLDec)) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L == 1) {
        hipLaunchKernelGGL(
            kernel_q4_out_proj_hc_injetar_l1_bf16,
            dim3(512u), dim3(256), 0, stream,
            x_in, w_out, raw_inject, x_hc
        );
        return int(hipGetLastError());
    }
    if (L <= 4) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_out_proj_hc_injetar_mfma_sk16_bf16<4u>),
            dim3(256u), dim3(1024), 0, stream,
            x_in, w_out, raw_inject, x_hc, uint32_t(L)
        );
    } else if (L <= 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_out_proj_hc_injetar_mfma_sk16_bf16<8u>),
            dim3(256u), dim3(1024), 0, stream,
            x_in, w_out, raw_inject, x_hc, uint32_t(L)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_out_proj_hc_injetar_mfma_sk16_bf16<16u>),
            dim3(256u), dim3(1024), 0, stream,
            x_in, w_out, raw_inject, x_hc, uint32_t(L)
        );
    } else {
        hipLaunchKernelGGL(
            kernel_q4_out_proj_hc_injetar_mfma_1pass_l32_bf16,
            dim3(256u), dim3(1024), 0, stream,
            x_in, w_out, raw_inject, x_hc, uint32_t(L)
        );
    }
    return int(hipGetLastError());
}

/**
 * Executa GEMM skinny BF16 (`C [L, N] = A [L, K] @ W [N, K]^T`) dedicado para decode (`1 <= L <= 32`,
 * `K % 64 == 0`, caso quente `K = 2048`) e qualquer `N >= 1` (incluindo `N = 1281` ímpar sem padding de peso).
 *
 * @param A Ativação de entrada BF16 `[L, K]` contígua (alinhada a 16 B).
 * @param W Matriz de pesos BF16 `[N, K]` row-major contígua (alinhada a 16 B).
 * @param C Matriz de saída BF16 `[L, N]` contígua.
 * @param L Quantidade de tokens do passo (`1 <= L <= 32`).
 * @param N Dimensão de saída (`N >= 1`, ex.: `640`, `1281`, `8256`, `9216`, `12352`).
 * @param K Dimensão interna (`K > 0`, múltiplo de `64`; caso quente `2048`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa (100% compatível com captura de HIP Graph).
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos/alinhamento inválidos ou código `hipError_t`.
 * @llmdoc Despacho real (gfx950 / CDNA4, 100% MFMA em `L >= 2`, zero `atomicAdd`, 0 spill):
 *         - `L == 1`: `kernel_q4_gemm_skinny_l1_bf16<N > 3072>` (`Block=256`, `carregar_u4_nt` somente em `N > 3072`);
 *         - `N <= 2048`, `2 <= L <= 32` e `K % 512 == 0`: `kernel_q4_gemm_skinny_mfma_sk8_n8_bf16<8u|16u|32u>`
 *           (`Grid=ceil(N/8)`, `Block=512`; ex.: `MoE rt_shgu` `N=1281`, `MTP fc_emb/fc_hid` `N=2048`);
 *         - `N > 3072`, `2 <= L <= 16` e `K % 512 == 0`: `kernel_q4_gemm_skinny_mfma_sk8_k512_bf16<4u|8u|16u>`
 *           (`Grid=ceil(N/16)`, `Block=512`; `<4u>` com depth-2 M2 `carregar_u4_nt` / `20 KiB` LDS; `<8u|16u>` para
 *           `5 <= L <= 16` com prólogo C7B);
 *         - `N > 3072`, `17 <= L <= 32` (`B=8`) e `K % 256 == 0`: `kernel_q4_gemm_skinny_mfma_sk4n3_k256_l32_bf16`
 *           (`N_COLS=32`, `Grid=ceil(N/32)`, `Block=512`, `Occ=2`, `48 KiB` LDS, `386 <= 512` slots = 1 onda única em
 *           `N=12352`, depth-4 NT, 0-ULP);
 *         - Outra forma devolve `-1`.
 */
extern "C" int mk_q4_gemm_skinny_bf16(
    const uint16_t* A,
    const uint16_t* W,
    uint16_t* C,
    int L,
    int N,
    int K,
    void* stream_ptr
) {
    if (!A || !W || !C || L <= 0 || L > int(kMaxLDec) || N <= 0 || K <= 0 || (K & 63) != 0) {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(W)) & 15u) != 0u) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint32_t uL = uint32_t(L);
    const uint32_t uN = uint32_t(N);
    const uint32_t uK = uint32_t(K);

    if (uL == 1u) {
        const uint32_t grid_n = (uN + 3u) >> 2;
        if (uN > 3072u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_gemm_skinny_l1_bf16<true>),
                dim3(grid_n), dim3(256), 0, stream,
                A, W, C, uN, uK
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_gemm_skinny_l1_bf16<false>),
                dim3(grid_n), dim3(256), 0, stream,
                A, W, C, uN, uK
            );
        }
        return int(hipGetLastError());
    }

    const uint32_t grid_n = (uN + 15u) >> 4;
    if (uN <= 2048u && (uK & 511u) == 0u) {
        // `uN <= 1536` e `uL <= 16` (`MoE rt_shgu`, `N=1281`): `N_BLK=4` (`321 CTAs <= 512` slots `Occ=2`, 100% das 256 CUs em 1 onda, 0-ULP!);
        // `uL > 16` ou `1536 < uN <= 2048` (`MTP fc_emb/fc_hid`, `N=2048`): `N_BLK=8` (`161..256 CTAs`, metade da leitura LDS de `A`, 0-ULP!).
        if (uN <= 1536u && uL <= 16u) {
            const uint32_t grid_n4 = (uN + 3u) >> 2;
            if (uL <= 8u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_q4_gemm_skinny_mfma_sk8_n8_bf16<8u, 4u>),
                    dim3(grid_n4), dim3(512), 0, stream,
                    A, W, C, uL, uN, uK
                );
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_q4_gemm_skinny_mfma_sk8_n8_bf16<16u, 4u>),
                    dim3(grid_n4), dim3(512), 0, stream,
                    A, W, C, uL, uN, uK
                );
            }
            return int(hipGetLastError());
        }
        const uint32_t grid_n8 = (uN + 7u) >> 3;
        if (uL <= 8u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_gemm_skinny_mfma_sk8_n8_bf16<8u, 8u>),
                dim3(grid_n8), dim3(512), 0, stream,
                A, W, C, uL, uN, uK
            );
        } else if (uL <= 16u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_gemm_skinny_mfma_sk8_n8_bf16<16u, 8u>),
                dim3(grid_n8), dim3(512), 0, stream,
                A, W, C, uL, uN, uK
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_gemm_skinny_mfma_sk8_n8_bf16<32u, 8u>),
                dim3(grid_n8), dim3(512), 0, stream,
                A, W, C, uL, uN, uK
            );
        }
        return int(hipGetLastError());
    }

    if (uN > 3072u) {
        if (uL <= 16u && (uK & 511u) == 0u) {
            // Ciclo 7B (podado): `sk8_k512<4u>` mantém depth-2 M2; `<8u/16u>` usa 100% prólogo C7B (`-4,2% / -3,2%`).
            if (uL <= 4u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_q4_gemm_skinny_mfma_sk8_k512_bf16<4u>),
                    dim3(grid_n), dim3(512), 0, stream,
                    A, W, C, uL, uN, uK
                );
            } else if (uL <= 8u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_q4_gemm_skinny_mfma_sk8_k512_bf16<8u>),
                    dim3(grid_n), dim3(512), 0, stream,
                    A, W, C, uL, uN, uK
                );
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_q4_gemm_skinny_mfma_sk8_k512_bf16<16u>),
                    dim3(grid_n), dim3(512), 0, stream,
                    A, W, C, uL, uN, uK
                );
            }
            return int(hipGetLastError());
        }
        if (uL > 16u && (uK & 255u) == 0u) {
            // CDNA4 (`gfx950`): `SN=2` (`N_COLS=32, Block=512, Occ=2, 386 <= 512` slots = 1 onda única em `N=12352`, depth-4 NT, 0-ULP).
            const uint32_t grade_n32 = (uN + 31u) / 32u;
            hipLaunchKernelGGL(
                kernel_q4_gemm_skinny_mfma_sk4n3_k256_l32_bf16,
                dim3(grade_n32), dim3(512), 0, stream,
                A, W, C, uL, uN, uK
            );
            return int(hipGetLastError());
        }
    }

    return -1;
}

/**
 * Executa `lm_head + argmax` greedy via CABECA-PODA (`poda2 INT8 exata`) para `L = 1..32` (`V = 248.320, K = 2048`):
 * lê `w_q8 [V, 2048]` (`int8`, 2× menos bytes da HBM3 que BF16), aplica cota matemática rigorosa por linha/tile,
 * filtra os tiles candidatos em L2 sem `atomicAdd` e refina os poucos sobreviventes contra `w_lm` BF16 exato.
 *
 * @param mixed Entrada misturada BF16 `[L, 2048]`.
 * @param w_lm Peso original `lm_head.weight` BF16 `[V, 2048]` (lido apenas nos tiles sobreviventes).
 * @param w_q8 Cópia quantizada `int8 [V, 2048]` contígua gerada no startup a partir de `w_lm`.
 * @param w_escala Escalas FP32 `[V]` por linha.
 * @param w_cota Cotas rigorosas FP32 `[V]` arredondadas para cima em float64.
 * @param tile_sup_scratch Buffer temporário FP32 `[L, ceil(V / 16)]`.
 * @param blk_lmax_scratch Buffer temporário FP32 `[L, ceil(V / 512)]`.
 * @param cand_tiles_scratch Buffer temporário `int32 [L, ceil(V / 16)]`.
 * @param cand_cnt_scratch Buffer temporário `int32 [L]`.
 * @param alvos_out Saída `int32 [L]` com o índice vencedor exato (menor ID no empate, NaN vence finito).
 * @param linhas_invalidas_out Saída `int32 [L]` com 1 na linha cujo vencedor não é finito (`nullptr` no rascunho).
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param V Tamanho do vocabulário (`V > 0`, `248320` no Qwen4).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc 100% CUDAGraph-safe, 0 `atomicAdd`, 0 VGPR spill e argmax matematicamente idêntico ao `w_lm` BF16 completo.
 */
extern "C" int mk_q4_lm_head_poda2_argmax_bf16(
    const uint16_t* mixed,
    const uint16_t* w_lm,
    const int8_t* w_q8,
    const float* w_escala,
    const float* w_cota,
    float* tile_sup_scratch,
    float* blk_lmax_scratch,
    int32_t* cand_tiles_scratch,
    int32_t* cand_cnt_scratch,
    int32_t* alvos_out,
    int32_t* linhas_invalidas_out,
    int L,
    int V,
    void* stream_ptr
) {
    if (!mixed || !w_lm || !w_q8 || !w_escala || !w_cota || !tile_sup_scratch || !blk_lmax_scratch ||
        !cand_tiles_scratch || !cand_cnt_scratch || !alvos_out ||
        L <= 0 || L > int(kMaxLDec) || V <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(tile_sup_scratch) & 15u) != 0u || (V & 63) != 0) return -1;
    const uint32_t n_tiles = (uint32_t(V) + 15u) >> 4;
    const uint32_t n_blks_cap = (uint32_t(V) + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 256u) ? 256u : n_blks_cap;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    if (L == 1) {
        hipLaunchKernelGGL(
            kernel_q4_lm_head_poda2_l1_fase1_i8,
            dim3(n_blks), dim3(512), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, blk_lmax_scratch,
            uint32_t(V), n_tiles, n_blks, static_cast<float*>(nullptr)
        );
    } else if (L <= 4) {
        hipLaunchKernelGGL(
            kernel_q4_lm_head_poda2_mfma_l4_fase1_i8,
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, blk_lmax_scratch,
            uint32_t(L), uint32_t(V), n_tiles, n_blks, static_cast<float*>(nullptr)
        );
    } else if (L <= 8) {
        hipLaunchKernelGGL(
            kernel_q4_lm_head_poda2_mfma_l8_fase1_i8,
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, blk_lmax_scratch,
            uint32_t(L), uint32_t(V), n_tiles, n_blks, static_cast<float*>(nullptr)
        );
    } else if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_lm_head_poda2_mfma_fase1_i8<1u>),
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, blk_lmax_scratch,
            uint32_t(L), uint32_t(V), n_tiles, n_blks, static_cast<float*>(nullptr)
        );
    } else {
        hipLaunchKernelGGL(
            kernel_q4_lm_head_poda2_mfma_l32_fase1_i8,
            dim3(n_blks), dim3(1024), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, blk_lmax_scratch,
            uint32_t(L), uint32_t(V), n_tiles, n_blks, static_cast<float*>(nullptr)
        );
    }
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_q4_lm_head_poda2_fase2_filtrar,
        dim3(uint32_t(L)), dim3(1024), 0, stream,
        tile_sup_scratch, blk_lmax_scratch, cand_tiles_scratch, cand_cnt_scratch,
        uint32_t(L), n_tiles, n_blks
    );
    const hipError_t err2 = hipGetLastError();
    if (err2 != hipSuccess) return int(err2);

    // Reaproveita `tile_sup_scratch` (já consumido pela Fase 2!) para os 16 parciais `(val, id)` por token
    // quando `n_tiles >= 32` (100% dos vocabulários reais `V >= 512`), preservando a assinatura ABI intacta!
    const uint32_t n_split = (n_tiles >= 32u) ? 16u : 1u;
    float* f3_vals = tile_sup_scratch;
    int32_t* f3_ids = reinterpret_cast<int32_t*>(tile_sup_scratch) + uint64_t(L) * n_split;

    hipLaunchKernelGGL(
        kernel_q4_lm_head_poda2_fase3_refinar_bf16,
        dim3(n_split, uint32_t(L)), dim3(256), 0, stream,
        mixed, w_lm, cand_tiles_scratch, cand_cnt_scratch,
        f3_vals, f3_ids, alvos_out, linhas_invalidas_out,
        uint32_t(L), uint32_t(V), n_tiles, n_split
    );
    const hipError_t err3 = hipGetLastError();
    if (err3 != hipSuccess) return int(err3);

    if (n_split > 1u) {
        hipLaunchKernelGGL(
            kernel_q4_lm_head_poda2_fase3_reduzir,
            dim3(uint32_t(L)), dim3(64), 0, stream,
            f3_vals, f3_ids, alvos_out, linhas_invalidas_out, uint32_t(L), n_split
        );
    }
    return int(hipGetLastError());
}

/**
 * Constrói na GPU a sombra `FP4 E2M1` (`G = 32`) de `w_lm [V, 2048]` com cota Cauchy-Schwarz L2 acumulada em FP64 e arredondada para cima (`nextafterf`).
 *
 * @param w_lm Matriz de pesos `lm_head.weight` BF16 `[V, 2048]` (lida via carga não-temporal).
 * @param w_q4_out Saída empacotada `uint8 [V, 1024]` (2 nibbles `FP4 E2M1` por byte).
 * @param w_escala_out Saída BF16 `uint16_t [V, 64]` (1 escala por sub-bloco de 32 colunas).
 * @param w_norm_out Saída FP32 `[V]` com `||W_bf16[v]||_2` (`nullptr` aceito).
 * @param w_cota_out Saída FP32 `[V]` com limite superior Cauchy-Schwarz `||W_bf16[v] - W_q4[v]||_2` acumulado em FP64 e arredondado para cima (`nextafterf(..., +INF)`).
 * @param V Tamanho do vocabulário (`V > 0`, ex.: `248320`).
 * @param H Dimensão oculta (`2048` no Qwen4).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Corta em ~44% o volume de HBM3E da varredura dos rascunhos MTP3 (`508 MB -> 286 MB`), enquanto a cabeça do modelo alvo garante verificação exata `0-ULP` / `δ = 0`.
 */
extern "C" int mk_q4_construir_sombra_poda2_i4_bf16(
    const uint16_t* w_lm,
    uint8_t* w_q4_out,
    uint16_t* w_escala_out,
    float* w_norm_out,
    float* w_cota_out,
    int V,
    int H,
    void* stream_ptr
) {
    if (!w_lm || !w_q4_out || !w_escala_out || !w_cota_out || V <= 0 || H != 2048) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(w_lm) & 15u) != 0u || (reinterpret_cast<uintptr_t>(w_q4_out) & 15u) != 0u) {
        return -1;
    }
    const uint32_t grid_v = (uint32_t(V) + 7u) >> 3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_poda2_construir_sombra_fp4_g32<2048u>),
        dim3(grid_v), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        w_lm, w_q4_out, w_escala_out, w_norm_out, w_cota_out, uint32_t(V)
    );
    return int(hipGetLastError());
}

/**
 * Executa `lm_head + argmax` greedy rápido dos rascunhos especulativos MTP3 via Sombra `FP4 E2M1` (`G = 32`) em 2
 * lançamentos (`kernel_poda2_fp4_f1_l1` / `kernel_poda2_fp4_f1_mfma_l16` em `970` CTAs + `kernel_poda2_fp4_top_refinar_bf16`
 * Single-Burst BF16 em `16` candidatos), cortando em `44%` o tráfego HBM3E e em `50%` os lançamentos frente à PODA2 INT8
 * de 4 fases (verificação `0-ULP` / `δ = 0` garantida pelo modelo principal).
 *
 * @param mixed Entrada misturada BF16 `[L, 2048]`.
 * @param w_lm Matriz original `lm_head.weight` BF16 `[V, 2048]` (refinamento exato BF16 dos `16` candidatos no Estágio 2).
 * @param w_q4 Sombra `FP4 E2M1` `uint8 [V, 1024]` gerada por `mk_q4_construir_sombra_poda2_i4_bf16`.
 * @param w_escala Escalas por sub-bloco BF16 `uint16_t [V, 64]`.
 * @param w_norm Norma L2 por linha FP32 `[V]` (`nullptr` aceito).
 * @param w_cota Cota residual por linha FP32 `[V]` (validada não-nula por contrato ABI).
 * @param tile_sup_scratch Buffer temporário FP32 `[L, ceil(V / 16)]` alinhado a 16 B (validado por contrato ABI).
 * @param blk_lmax_scratch Buffer temporário FP32 `[L, min(ceil(V / 512), 256)]` (validado por contrato ABI).
 * @param cand_tiles_scratch Buffer temporário `int32 [L, ceil(V / 16)]` usado para `(tmp_vals, tmp_ids)`.
 * @param cand_cnt_scratch Buffer temporário `int32 [L]` (validado por contrato ABI).
 * @param alvos_out Saída `int32 [L]` com o índice vencedor refinado em BF16 (menor ID no empate).
 * @param linhas_invalidas_out Saída `int32 [L]` com 1 na linha inválida `D-R32-1` (`nullptr` no rascunho).
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param V Tamanho do vocabulário (múltiplo de 64, `248320` no Qwen4).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc G5c Qwen4: 100% HIP-Graph-safe, `0` `atomicAdd`, `0` `ds_bpermute`, `<= 104` VGPRs, `0` spill e conformidade `D-R32-1`.
 */
extern "C" int mk_q4_lm_head_poda2_i4_argmax_bf16(
    const uint16_t* mixed,
    const uint16_t* w_lm,
    const uint8_t* w_q4,
    const uint16_t* w_escala,
    const float* w_norm,
    const float* w_cota,
    float* tile_sup_scratch,
    float* blk_lmax_scratch,
    int32_t* cand_tiles_scratch,
    int32_t* cand_cnt_scratch,
    int32_t* alvos_out,
    int32_t* linhas_invalidas_out,
    int L,
    int V,
    void* stream_ptr
) {
    (void)w_norm;
    if (!mixed || !w_lm || !w_q4 || !w_escala || !w_cota || !tile_sup_scratch || !blk_lmax_scratch ||
        !cand_tiles_scratch || !cand_cnt_scratch || !alvos_out ||
        L <= 0 || L > int(kMaxLDec) || V <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(tile_sup_scratch) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_q4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_escala) & 15u) != 0u || (V & 63) != 0) {
        return -1;
    }
    const uint32_t n_tiles = (uint32_t(V) + 15u) >> 4;
    const uint32_t n_blks_fp4 = (uint32_t(V) + 255u) >> 8;
    if (n_tiles < 2u * n_blks_fp4) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    if (L == 1) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_poda2_fp4_f1_l1<2048u>),
            dim3(n_blks_fp4), dim3(256), 0, stream,
            mixed, w_q4, w_escala, cand_tiles_scratch,
            uint32_t(V), n_tiles, n_blks_fp4
        );
        const hipError_t err_f1 = hipGetLastError();
        if (err_f1 != hipSuccess) return int(err_f1);
    } else {
        for (int m0 = 0; m0 < L; m0 += 16) {
            const uint32_t l_chunk = uint32_t((L - m0 < 16) ? (L - m0) : 16);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_poda2_fp4_f1_mfma_l16<2048u>),
                dim3(n_blks_fp4), dim3(256), 0, stream,
                mixed + uint64_t(m0) * 2048u,
                w_q4, w_escala,
                cand_tiles_scratch + uint64_t(m0) * n_tiles,
                l_chunk, uint32_t(V), n_tiles, n_blks_fp4
            );
            const hipError_t err_f1 = hipGetLastError();
            if (err_f1 != hipSuccess) return int(err_f1);
        }
    }

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_poda2_fp4_top_refinar_bf16<2048u>),
        dim3(uint32_t(L)), dim3(1024), 0, stream,
        mixed, w_lm, cand_tiles_scratch, alvos_out, linhas_invalidas_out,
        uint32_t(L), uint32_t(V), n_tiles, n_blks_fp4
    );
    return int(hipGetLastError());
}

/**
 * Executa `lm_head + argmax` rápido em 2 lançamentos para os rascunhos especulativos MTP3 (`1 <= L <= 32`),
 * reutilizando a sombra residente `w_q8` + `w_escala` (`0 MiB` extras de HBM3E, `0,45%` erro relativo) sem `w_cota`,
 * sem escritas de `tile_sup` e sem leitura de `w_lm` BF16, seguido de `kernel_poda2_draft_reduzir_256` (`Block = 256`,
 * `48 B` LDS, `~0,8 us`).
 *
 * @param mixed Entrada misturada BF16 `[L, 2048]`.
 * @param w_lm Matriz original `lm_head.weight` BF16 `[V, 2048]` (validada não-nula por contrato ABI).
 * @param w_q8 Sombra residente `int8_t [V, 2048]`.
 * @param w_escala Escalas por linha FP32 `[V]`.
 * @param cand_tiles_scratch Buffer temporário `int32 [L, ceil(V / 16)]` recebendo `(tmp_vals, tmp_ids)` dos `<= 256` CTAs.
 * @param alvos_out Saída `int32 [L]` com o índice vencedor da Fase-1 INT8 (menor ID no empate; `0` como proposta
 *                  neutra quando `linhas_invalidas_out == nullptr` em linha não-finita, `-1` quando `!= nullptr`).
 * @param linhas_invalidas_out Saída opcional `int32 [L]` com `1` na linha inválida `D-R32-1` (`nullptr` nos rascunhos
 *                             MTP3, onde propostas inválidas viram token `0` e são rejeitadas/verificadas pelo alvo).
 * @param L Quantidade de tokens (`1 <= L <= 32`; `1 <= L <= 8` nos rascunhos MTP3 `B=1..8` = `2` lançamentos totais).
 * @param V Tamanho do vocabulário (múltiplo de 64, `248320` no Qwen4).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc G5c Qwen4 INT8 Fast Draft Argmax: corta de `12` para `6` lançamentos por passo MTP3 sem perda de `tpp` e com `0 MiB` extras.
 */
extern "C" int mk_q4_lm_head_poda2_draft_argmax_i8_bf16(
    const uint16_t* mixed,
    const uint16_t* w_lm,
    const int8_t* w_q8,
    const float* w_escala,
    int32_t* cand_tiles_scratch,
    int32_t* alvos_out,
    int32_t* linhas_invalidas_out,
    int L,
    int V,
    void* stream_ptr
) {
    if (!mixed || !w_lm || !w_q8 || !w_escala || !cand_tiles_scratch || !alvos_out ||
        L <= 0 || L > int(kMaxLDec) || V <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(w_q8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(cand_tiles_scratch) & 15u) != 0u || (V & 63) != 0) {
        return -1;
    }
    const uint32_t n_tiles = (uint32_t(V) + 15u) >> 4;
    const uint32_t n_blks_cap = (uint32_t(V) + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 256u) ? 256u : n_blks_cap;
    if (n_tiles < 2u * n_blks) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    for (int m0 = 0; m0 < L; m0 += 8) {
        const uint32_t l_chunk = uint32_t((L - m0 < 8) ? (L - m0) : 8);
        const uint16_t* mixed_c = mixed + uint64_t(m0) * 2048u;
        int32_t* cand_c = cand_tiles_scratch + uint64_t(m0) * n_tiles;
        if (l_chunk == 1u) {
            hipLaunchKernelGGL(
                kernel_q4_lm_head_poda2_draft_l1_f1_i8,
                dim3(n_blks), dim3(512), 0, stream,
                mixed_c, w_q8, w_escala, cand_c,
                uint32_t(V), n_tiles, n_blks
            );
        } else if (l_chunk <= 4u) {
            hipLaunchKernelGGL(
                kernel_q4_lm_head_poda2_draft_mfma_l4_f1_i8,
                dim3(n_blks), dim3(1024), 0, stream,
                mixed_c, w_q8, w_escala, cand_c,
                l_chunk, uint32_t(V), n_tiles, n_blks
            );
        } else {
            hipLaunchKernelGGL(
                kernel_q4_lm_head_poda2_draft_mfma_l8_f1_i8,
                dim3(n_blks), dim3(1024), 0, stream,
                mixed_c, w_q8, w_escala, cand_c,
                l_chunk, uint32_t(V), n_tiles, n_blks
            );
        }
        const hipError_t err_f1 = hipGetLastError();
        if (err_f1 != hipSuccess) return int(err_f1);
    }

    hipLaunchKernelGGL(
        kernel_poda2_draft_reduzir_256,
        dim3(uint32_t(L)), dim3(256), 0, stream,
        cand_tiles_scratch, alvos_out, linhas_invalidas_out,
        uint32_t(L), uint32_t(V), n_tiles, n_blks
    );
    return int(hipGetLastError());
}

/**
 * Executa o pipeline de Logits Esparsos Podados com Penalidade Fundida (`CABECA-PODA Top-K Exata 0-ULP`,
 * `1 <= top_k <= 64` + `greedy` + `presence_penalty`) para `B = 1..8`, `T_passo = 1..16`, `L = B * T_passo <= 32`:
 * funciona como substituto drop-in `100% CUDAGraph-safe` e `0-ULP` de `mk_q4_lm_head_logits_lote_bf16` +
 * `mk_q4_aplicar_presence_penalty_lote_bf16`, alimentando diretamente `mk_q4_amostrar_leviathan_preparar_draft_lote`
 * e `mk_dflash2_verificar_bloco_dev`.
 *
 * @param mixed Entrada misturada BF16 `[B * T_passo, 2048]`.
 * @param w_lm Peso original `lm_head.weight` BF16 `[V, 2048]` (lido via `carregar_u4_nt` apenas nos tiles sobreviventes).
 * @param w_q8 Cópia quantizada `int8 [V, 2048]` contígua da CABECA-PODA.
 * @param w_escala Escalas FP32 `[V]` por linha.
 * @param w_cota Cotas rigorosas FP32 `[V]` arredondadas para cima em float64.
 * @param tile_sup_scratch Scratch GPU FP32 `[B * T_passo, ceil(V / 16)]`.
 * @param wave_lmax_scratch Scratch GPU FP32 `[B * T_passo, min(ceil(V / 512), 256) * 16]`.
 * @param cand_tiles_scratch Scratch GPU `int32 [B * T_passo, ceil(V / 16)]`.
 * @param cand_cnt_scratch Scratch GPU `int32 [B * T_passo]`.
 * @param logits_out_bf16 Saída BF16 `[B * T_passo, V]` (`0xFF80u = -Inf` fora dos candidatos, logits BF16 RNE penalizados nos candidatos).
 * @param max_vals_out Saída opcional FP32 `[B * T_passo, min(ceil(V / 512), 256)]` com máximos por split (`nullptr` permitido no DFlash2; stride = `n_blks <= 256` na MI350X).
 * @param slot_ids_i32 Índices físicos das vagas `int32 [B]` (`< 0` ou `>= n_slots` = vaga dummy ignorada; `nullptr` assume `0..B-1`).
 * @param params_lote_u32 Parâmetros empacotados `uint32 [B, 8]` do MTP3 Qwen4 (`nullptr` quando se usa `top_k_por_req_i32` + `greedy_mask_i32`).
 * @param top_k_por_req_i32 Vetor GPU opcional `int32 [B]` de `top_k` por vaga (usado no DFlash2 ou chamadas diretas quando `params_lote_u32 == nullptr`).
 * @param greedy_mask_i32 Vetor GPU opcional `int32 [B]` (`!= 0` = vaga greedy `K = 1`; usado quando `params_lote_u32 == nullptr`).
 * @param presenca_bits_u32 Bitmask persistente opcional `uint32 [n_slots, (V + 31) / 32]` de tokens já vistos por vaga.
 * @param ids_spec_ptr Rascunhos especulativos opcionais `[B, stride_spec]` (`int64` se `ids_spec_eh_i64 != 0`, `int32` se `0`).
 * @param ids_spec_eh_i64 Diferente de `0` quando `ids_spec_ptr` aponta para `int64_t`, `0` para `int32_t`.
 * @param stride_spec Stride por vaga em `ids_spec_ptr` (`<= 0` assume `T_passo`).
 * @param usar_ancora_zero Diferente de `0` quando `ids_spec_ptr[b, 0]` é a âncora (`j in [1, l_local]`); `0` quando `ids_spec_ptr[b, 0]` já é `d_0` (`j in [0, l_local - 1]`).
 * @param pp_lote_f32 Penalidades `presence_penalty` opcionais `float32 [B]` (`nullptr` equivale a `0.0f`; `NaN`/`Inf` aciona fail-loud D-R32-1).
 * @param B Tamanho do lote (`1 <= B <= 8`).
 * @param T_passo Linhas por vaga (`1 <= T_passo <= 16`, com `B * T_passo <= 32`).
 * @param n_slots Capacidade total de vagas em `presenca_bits_u32` (`n_slots > 0`).
 * @param V Tamanho do vocabulário (`V > 0`, `248320` no Qwen4).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Preserva ABI v17 intacta (export opcional adicional), `<= 128 VGPRs` (`Occ = 4` em init/Fase 3),
 *         `<= 64 KiB` LDS (`19,1 KiB` na Fase 2), `0` spill, `0 B` private_seg e `0 ds_bpermute`.
 */
extern "C" int mk_q4_lm_head_poda2_topk_logits_bf16(
    const uint16_t* mixed,
    const uint16_t* w_lm,
    const int8_t* w_q8,
    const float* w_escala,
    const float* w_cota,
    float* tile_sup_scratch,
    float* wave_lmax_scratch,
    int32_t* cand_tiles_scratch,
    int32_t* cand_cnt_scratch,
    uint16_t* logits_out_bf16,
    float* max_vals_out,
    const int32_t* slot_ids_i32,
    const uint32_t* params_lote_u32,
    const int32_t* top_k_por_req_i32,
    const int32_t* greedy_mask_i32,
    const uint32_t* presenca_bits_u32,
    const void* ids_spec_ptr,
    int ids_spec_eh_i64,
    int stride_spec,
    int usar_ancora_zero,
    const float* pp_lote_f32,
    int B,
    int T_passo,
    int n_slots,
    int V,
    void* stream_ptr
) {
    if (!mixed || !w_lm || !w_q8 || !w_escala || !w_cota ||
        !tile_sup_scratch || !wave_lmax_scratch || !cand_tiles_scratch || !cand_cnt_scratch || !logits_out_bf16 ||
        B <= 0 || B > int(kMaxBLote) || T_passo <= 0 || T_passo > 16 ||
        (B * T_passo) > int(kMaxLDec) || n_slots <= 0 || V <= 0 || stride_spec < 0) {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(tile_sup_scratch) | reinterpret_cast<uintptr_t>(logits_out_bf16)) & 15u) != 0u || (V & 63) != 0) return -1;
    if (tile_sup_scratch == wave_lmax_scratch ||
        (max_vals_out != nullptr && (max_vals_out == tile_sup_scratch || max_vals_out == wave_lmax_scratch))) {
        return -1;
    }

    const uint32_t uB = uint32_t(B);
    const uint32_t uT = uint32_t(T_passo);
    const uint32_t uL = uB * uT;
    const uint32_t uV = uint32_t(V);
    const uint32_t n_tiles = (uV + 15u) >> 4;
    const uint32_t n_blks_cap = (uV + 511u) >> 9;
    const uint32_t n_blks_poda = (n_blks_cap > 256u) ? 256u : ((n_blks_cap > 0u) ? n_blks_cap : 1u);
    const uint32_t n_blks_lev = n_blks_poda;
    const uint32_t v_words = (uV + 31u) >> 5;
    const uint32_t stride_spec_ef = (stride_spec > 0) ? uint32_t(stride_spec) : uT;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    if (uL == 1u) {
        hipLaunchKernelGGL(
            kernel_q4_lm_head_poda2_l1_fase1_i8,
            dim3(n_blks_poda), dim3(512u), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, static_cast<float*>(nullptr),
            uV, n_tiles, n_blks_poda, wave_lmax_scratch
        );
    } else if (uL <= 4u) {
        hipLaunchKernelGGL(
            kernel_q4_lm_head_poda2_mfma_l4_fase1_i8,
            dim3(n_blks_poda), dim3(1024u), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, static_cast<float*>(nullptr),
            uL, uV, n_tiles, n_blks_poda, wave_lmax_scratch
        );
    } else if (uL <= 8u) {
        hipLaunchKernelGGL(
            kernel_q4_lm_head_poda2_mfma_l8_fase1_i8,
            dim3(n_blks_poda), dim3(1024u), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, static_cast<float*>(nullptr),
            uL, uV, n_tiles, n_blks_poda, wave_lmax_scratch
        );
    } else if (uL <= 16u) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_lm_head_poda2_mfma_fase1_i8<1u>),
            dim3(n_blks_poda), dim3(1024u), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, static_cast<float*>(nullptr),
            uL, uV, n_tiles, n_blks_poda, wave_lmax_scratch
        );
    } else {
        hipLaunchKernelGGL(
            kernel_q4_lm_head_poda2_mfma_l32_fase1_i8,
            dim3(n_blks_poda), dim3(1024u), 0, stream,
            mixed, w_q8, w_escala, w_cota, tile_sup_scratch, static_cast<float*>(nullptr),
            uL, uV, n_tiles, n_blks_poda, wave_lmax_scratch
        );
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    const uint64_t total_u16 = uint64_t(uL) * uint64_t(uV);
    const uint32_t total_mv = (max_vals_out != nullptr) ? (uL * n_blks_lev) : 0u;
    const uint64_t n_u4_init = (total_u16 + 7ULL) >> 3;
    uint32_t grid_init = uint32_t((n_u4_init + 1023ULL) >> 10);
    if (grid_init == 0u) grid_init = 1u;
    if (grid_init > 512u) grid_init = 512u;

    hipLaunchKernelGGL(
        kernel_q4_inicializar_logits_esparsos_neg_inf,
        dim3(grid_init), dim3(256u), 0, stream,
        logits_out_bf16, max_vals_out, total_u16, total_mv
    );
    err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    hipLaunchKernelGGL(
        kernel_q4_lm_head_poda2_topk_fase2_filtrar,
        dim3(uL), dim3(1024u), 0, stream,
        tile_sup_scratch, wave_lmax_scratch, cand_tiles_scratch, cand_cnt_scratch,
        slot_ids_i32, params_lote_u32, top_k_por_req_i32, greedy_mask_i32, pp_lote_f32,
        uB, uT, int32_t(n_slots), uL, uV, n_tiles, n_blks_poda
    );
    err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    const uint32_t n_split_alvo = (uL <= 4u) ? 64u : ((uL <= 16u) ? 32u : 16u);
    uint32_t n_split = (n_blks_lev < n_split_alvo) ? n_blks_lev : n_split_alvo;
    if (n_split == 0u) n_split = 1u;

    hipLaunchKernelGGL(
        kernel_q4_lm_head_poda2_topk_fase3_refinar_pp_bf16,
        dim3(n_split, uL), dim3(256u), 0, stream,
        mixed, w_lm, cand_tiles_scratch, cand_cnt_scratch,
        logits_out_bf16, max_vals_out,
        presenca_bits_u32, ids_spec_ptr,
        uint32_t(ids_spec_eh_i64 != 0 ? 1u : 0u), stride_spec_ef, uint32_t(usar_ancora_zero != 0 ? 1u : 0u),
        slot_ids_i32, pp_lote_f32,
        uB, uT, int32_t(n_slots), uL, uV, v_words, n_tiles, n_split, n_blks_lev
    );
    return int(hipGetLastError());
}

/**
 * Executa hash + gather + dequantização LUT BF16 da tabela PLE em lote para `B` slots × `T` tokens (`B * T <= 32`).
 *
 * @param ids_ple_ext Tensor GPU `int64 [B, T + 2]` (2 tokens de contexto + `T` novos por requisição).
 * @param tabela_ple_dev Tabela PLE FP8 residente em HBM3 (`uint8 [N_rows, 128]`).
 * @param lut_bf16 LUT de dequantização BF16 `[256]`.
 * @param mult_i64,sizes_i64,offs_i64 Metadados de hash PLE da camada 1.
 * @param emb_out_bf16 Saída BF16 `[B * T, 2048]`.
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 4`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc 100% CUDAGraph-safe e sem loop em `B`.
 */
extern "C" int mk_q4_ple_hash_gather_batched_bf16(
    const int64_t* ids_ple_ext,
    const uint8_t* tabela_ple_dev,
    const uint16_t* lut_bf16,
    const int64_t* mult_i64,
    const int64_t* sizes_i64,
    const int64_t* offs_i64,
    uint16_t* emb_out_bf16,
    int B,
    int T,
    void* stream_ptr
) {
    if (!ids_ple_ext || !tabela_ple_dev || !lut_bf16 || !mult_i64 || !sizes_i64 || !offs_i64 ||
        !emb_out_bf16 || B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    const uint64_t total_wh = uint64_t(B * T) * 16u;
    const uint32_t gx = uint32_t((total_wh + 3u) >> 2);
    hipLaunchKernelGGL(
        kernel_q4_ple_hash_gather_batched_bf16,
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_ple_ext, tabela_ple_dev, lut_bf16, mult_i64, sizes_i64, offs_i64,
        emb_out_bf16, uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Executa PLE gate/norm + conv1d dilatada + SiLU + soma residual in-place em lote para `B` slots (`B * T <= 32`).
 *
 * @param x_hc Resíduo HC BF16 `[B * T, 8192]` atualizado in-place.
 * @param key_in,val_in Projeções `key_proj [B * T, 8192]` e `value_proj [B * T, 2048]`.
 * @param w_norm_key,w_norm_query,w_norm_conv,w_conv Pesos da camada 1 PLE.
 * @param conv_slot_ptrs Vetor GPU `uint64 [B]` com ponteiros para `ple_conv_state[slot_r]`.
 * @param gated_scratch Buffer temporário BF16 `[B * T, 8192]`.
 * @param ent_conv_out Saída BF16 `[B, 8192, 9 + T]` preservada para commit/rollback exato.
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 4`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Slots de padding apontam para o slot dummy `vagas` sem corromper nenhum slot ativo.
 */
extern "C" int mk_q4_ple_decode_batched_bf16(
    uint16_t* x_hc,
    const uint16_t* key_in,
    const uint16_t* val_in,
    const uint16_t* w_norm_key,
    const uint16_t* w_norm_query,
    const uint16_t* w_norm_conv,
    const uint16_t* w_conv,
    const uint64_t* conv_slot_ptrs,
    uint16_t* gated_scratch,
    uint16_t* ent_conv_out,
    int B,
    int T,
    void* stream_ptr
) {
    if (!x_hc || !key_in || !val_in || !w_norm_key || !w_norm_query || !w_norm_conv || !w_conv ||
        !conv_slot_ptrs || !gated_scratch || !ent_conv_out ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint32_t L = uint32_t(B * T);
    hipLaunchKernelGGL(
        kernel_q4_ple_gate_norm_batched_bf16,
        dim3(L * 4u), dim3(256), 0, stream,
        x_hc, key_in, val_in, w_norm_key, w_norm_query, w_norm_conv, conv_slot_ptrs,
        gated_scratch, ent_conv_out, uint32_t(B), uint32_t(T)
    );
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_q4_ple_conv_silu_res_batched_bf16,
        dim3(32u, L), dim3(256), 0, stream,
        x_hc, gated_scratch, ent_conv_out, w_conv, x_hc, uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Executa toda a atenção QSA multi-slot (`norm+rope+scatter+pool` fundido, `indexer+top512` opcional e
 * `splitkv + sigmoid(gate)`) em lote para `B` slots × `T` tokens (`B * T <= 32`, target ou draft).
 *
 * @param qkv,idx_qk Projeções BF16 `[B * T, 9216]` e `[B * T, 640]`.
 * @param w_q_norm,w_k_norm,w_iq_norm,w_k_ln Pesos de normalização da camada QSA.
 * @param cos_cache,sin_cache Tabelas RoPE BF16 `[max_rope_pos, 32]`.
 * @param paginas_por_req Tabela paginada GPU `int64 [B, pag_stride]`.
 * @param pos_por_req Posição inicial lógica GPU `int32 [B]`.
 * @param mrope_delta_por_req Deslocamento M-RoPE assinado GPU `int32 [B]` (opcional, pode ser `nullptr`).
 * @param q_rope_scratch,iq_rope_scratch Buffers intermediários BF16 `[B * T, 16, 256]` e `[B * T, 4, 128]`.
 * @param k_cache,v_cache,raw_key_cache,comp_key_cache Pools físicos paginados QSA.
 * @param scores_scratch,top_g_scratch Buffers de indexer (`[B * T, g_stride]` FP32 e `[B * T, k_top]` `int64`).
 * @param tmp_o_scratch,tmp_ml_scratch Buffers parciais Split-KV FP32.
 * @param gated_out Saída BF16 `[B * T, 4096]` pronta para `mk_q4_out_proj_hc_injetar_bf16`.
 * @param rope_desl Deslocamento base assinado (`0` target, `1` draft).
 * @param max_rope_pos Limite superior de `cos_cache`/`sin_cache`.
 * @param pag_stride Stride em páginas por requisição em `paginas_por_req`.
 * @param g_stride Stride em grupos por token em `scores_scratch`.
 * @param k_top Quantidade de grupos Top-K do indexer (`512` quando `eh_longo != 0`).
 * @param eh_longo `0` = Split-KV denso; `1` = Indexer paginado Radix Top-512 + Split-KV esparso (exato p/ curto+longo mistos).
 * @param B Quantidade de requisições no bucket (`2 <= B <= 8`; `B = 1` usa as entradas de slot único).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param slot_ids_por_req Vetor GPU `int32 [B]` com o slot físico de cada requisição (`-1` = dummy; fora da faixa = `0x7FC0`).
 * @param n_slots_fis Quantidade de slots físicos em `raw_key_cache [n_slots_fis, 64, 128]` (cauda circular por slot).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc 100% CUDAGraph-safe e reutiliza `kernel_q4_qsa_splitkv_combinar_gate_bf16` stateless na fase 2.
 *         Seleção adaptativa zero-VRAM de `NSPLIT` no caminho esparso (`eh_longo != 0`, buffer scratch com `512` slices)
 *         pelo total `L = B * T` (`L <= 8 -> 64`, `9 <= L <= 16 -> 32`, `L > 16 -> 16`, garantindo `L * NSPLIT <= 512`):
 *         logo qualquer bucket com `L <= 8` (`B=1 T=1..8`, `B=2 T=4`, `B=8 T=1`) executa `NSPLIT=64` (100% bit-idêntico
 *         entre todos os modos greedy/MTP3/Lookup/DFlash2 de `B=1`), enquanto buckets com `L > 8` (`B=2 T=8`,
 *         `B=4 T=4`, `B=8 T=4`) usam `NSPLIT=32/16` dentro do contrato associativo FP32 `D-R28-4` (equivalente aos
 *         demais kernels batched por `L`).
 */
extern "C" int mk_q4_qsa_batched_cauda_bf16(
    const uint16_t* qkv,
    const uint16_t* idx_qk,
    const uint16_t* w_q_norm,
    const uint16_t* w_k_norm,
    const uint16_t* w_iq_norm,
    const uint16_t* w_k_ln,
    const uint16_t* cos_cache,
    const uint16_t* sin_cache,
    const int64_t* paginas_por_req,
    const int32_t* pos_por_req,
    const int32_t* mrope_delta_por_req,
    uint16_t* q_rope_scratch,
    uint16_t* iq_rope_scratch,
    uint16_t* k_cache,
    uint16_t* v_cache,
    uint16_t* raw_key_cache,
    uint16_t* comp_key_cache,
    float* scores_scratch,
    int64_t* top_g_scratch,
    float* tmp_o_scratch,
    float* tmp_ml_scratch,
    uint16_t* gated_out,
    int32_t rope_desl,
    int32_t max_rope_pos,
    int pag_stride,
    int g_stride,
    int k_top,
    int eh_longo,
    int B,
    int T,
    const int32_t* slot_ids_por_req,
    int n_slots_fis,
    void* stream_ptr
) {
    if (!qkv || !idx_qk || !w_q_norm || !w_k_norm || !w_iq_norm || !w_k_ln ||
        !cos_cache || !sin_cache || !paginas_por_req || !pos_por_req ||
        !q_rope_scratch || !iq_rope_scratch || !k_cache || !v_cache || !raw_key_cache || !comp_key_cache ||
        !tmp_o_scratch || !tmp_ml_scratch || !gated_out ||
        max_rope_pos <= 0 || pag_stride <= 0 || B < 2 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if (eh_longo != 0 && ((reinterpret_cast<uintptr_t>(scores_scratch) & 15u) != 0u || (g_stride & 3) != 0)) return -1;
    if (!slot_ids_por_req || n_slots_fis <= 0) return -1;
    if (eh_longo != 0 && (!scores_scratch || !top_g_scratch || g_stride <= 0 || k_top <= 0)) {
        return -1;
    }

    const uint32_t L = uint32_t(B * T);
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    hipLaunchKernelGGL(
        kernel_q4_qsa_norm_rope_scatter_pool_lote_bf16,
        dim3(L, 23u), dim3(256), 0, stream,
        qkv, idx_qk, w_q_norm, w_k_norm, w_iq_norm, w_k_ln, cos_cache, sin_cache,
        paginas_por_req, pos_por_req, mrope_delta_por_req,
        q_rope_scratch, iq_rope_scratch, k_cache, v_cache, raw_key_cache, comp_key_cache,
        rope_desl, uint32_t(max_rope_pos), uint32_t(pag_stride), uint32_t(B), uint32_t(T),
        slot_ids_por_req, uint32_t(n_slots_fis)
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return int(err);

    if (eh_longo != 0) {
        if (T <= 4) {
            hipLaunchKernelGGL(
                kernel_q4_qsa_indexer_scores_cow_lote_bf16,
                dim3(1024u), dim3(256), 0, stream,
                iq_rope_scratch, comp_key_cache, paginas_por_req, pos_por_req, scores_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride)
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_indexer_scores_batched<8u>),
                dim3(512u / uint32_t(B), uint32_t(B)), dim3(256), 0, stream,
                iq_rope_scratch, comp_key_cache, paginas_por_req, pos_por_req, scores_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(g_stride)
            );
        }
        err = hipGetLastError();
        if (err != hipSuccess) return int(err);

        if (uint32_t(g_stride) >= 4096u && k_top <= 512) {
            uint32_t* const radix_scratch_u32 = reinterpret_cast<uint32_t*>(tmp_o_scratch);
            hipLaunchKernelGGL(
                kernel_q4_qsa_radix_top512_sharded_fase1,
                dim3(kQsaRadixShards, L), dim3(512), 0, stream,
                scores_scratch, pos_por_req, radix_scratch_u32, top_g_scratch,
                uint32_t(B), uint32_t(T), uint32_t(g_stride), uint32_t(k_top)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                kernel_q4_qsa_radix_top512_sharded_fase2,
                dim3(L), dim3(1024), 0, stream,
                radix_scratch_u32, top_g_scratch, L, uint32_t(k_top)
            );
        } else {
            hipLaunchKernelGGL(
                kernel_q4_qsa_radix_top512_batched,
                dim3(L), dim3(1024), 0, stream,
                scores_scratch, pos_por_req, top_g_scratch,
                uint32_t(B), uint32_t(T), uint32_t(g_stride), uint32_t(k_top)
            );
        }
        err = hipGetLastError();
        if (err != hipSuccess) return int(err);
    }

    if (eh_longo != 0) {
        if (L <= 8u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_fase1_esparso_mfma_batched<64u>),
                dim3(64u, 2u, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                top_g_scratch, pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(k_top)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_combinar_gate_bf16<64u>),
                dim3(16u, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        } else if (L <= 16u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_fase1_esparso_mfma_batched<32u>),
                dim3(32u, 2u, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                top_g_scratch, pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(k_top)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_combinar_gate_bf16<32u>),
                dim3(16u, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_fase1_esparso_mfma_batched<16u>),
                dim3(kQsaNSplit, 2u, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                top_g_scratch, pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T), uint32_t(k_top)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_combinar_gate_bf16<16u>),
                dim3(16u, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        }
    } else {
        if (L <= 8u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_fase1_denso_mfma_batched<64u>),
                dim3(64u, 2u, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_combinar_gate_bf16<64u>),
                dim3(16u, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        } else if (L <= 16u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_fase1_denso_mfma_batched<32u>),
                dim3(32u, 2u, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_combinar_gate_bf16<32u>),
                dim3(16u, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_fase1_denso_mfma_batched<16u>),
                dim3(kQsaNSplit, 2u, L), dim3(256), 0, stream,
                q_rope_scratch, k_cache, v_cache, paginas_por_req,
                pos_por_req, tmp_o_scratch, tmp_ml_scratch,
                uint32_t(pag_stride), uint32_t(B), uint32_t(T)
            );
            err = hipGetLastError();
            if (err != hipSuccess) return int(err);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_qsa_splitkv_combinar_gate_bf16<16u>),
                dim3(16u, L), dim3(64), 0, stream,
                tmp_o_scratch, tmp_ml_scratch, qkv, gated_out, L
            );
            return int(hipGetLastError());
        }
    }
}

/**
 * Seleciona `x_d_raiz[r]` (`[B, 8192]`) e `mixed_d1[r]` (`[B, 2048]`) a partir da saída `draft_sync` (`[B * T, ...]`)
 * usando o índice `r * T + (aceitos_por_req[r] - 1)` na GPU em 1 único launch (CUDAGraph-safe).
 *
 * @param x_d_sync Saída oculta do draft sync BF16 `[B * T, 8192]`.
 * @param mixed_sync Saída misturada opcional do draft sync BF16 `[B * T, 2048]` (pode ser `nullptr`).
 * @param aceitos_por_req Vetor GPU `int32 [B]` com `aceitos` por requisição (contrato obrigatório do host:
 *                        `1 <= aceitos <= T`; slots de padding devem gravar `1`, nunca `0`).
 * @param x_d_raiz_out Buffer de saída BF16 `[B, 8192]`.
 * @param mixed_d1_out Buffer de saída opcional BF16 `[B, 2048]` (pode ser `nullptr` se `mixed_sync == nullptr`).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição no draft sync (`4`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Permite capturar `commit_rollback + draft_sync (L=B*4) + selecionar_raiz + draft_cadeia (L=B)` em 1 único HIP Graph!
 */
extern "C" int mk_q4_selecionar_raiz_draft_batched(
    const uint16_t* x_d_sync,
    const uint16_t* mixed_sync,
    const int32_t* aceitos_por_req,
    uint16_t* x_d_raiz_out,
    uint16_t* mixed_d1_out,
    int B,
    int T,
    void* stream_ptr
) {
    if (!x_d_sync || !aceitos_por_req || !x_d_raiz_out ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if ((mixed_sync != nullptr) != (mixed_d1_out != nullptr)) return -1;
    hipLaunchKernelGGL(
        kernel_q4_selecionar_raiz_draft_batched,
        dim3(32u, uint32_t(B)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x_d_sync, mixed_sync, aceitos_por_req, x_d_raiz_out, mixed_d1_out,
        uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Executa lookup de embedding BF16 `[L, 2048]` e broadcast direto nos 4 ramos HC `[L, 8192]` via `uint4`,
 * substituindo `F.embedding` + `.expand(-1, 4, -1).reshape` + `copy_` sem invocar `at::native::`.
 *
 * @param ids_i64 Tensor GPU `int64 [L]` com os IDs de entrada.
 * @param embed_bf16 Tabela `model.embed_tokens.weight` BF16 `[vocab, 2048]` alinhada a 16 B.
 * @param x_hc_out_bf16 Saída BF16 `[L, 8192]` alinhada a 16 B.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param vocab Tamanho do vocabulário (`vocab > 0`; IDs fora de `[0, vocab)` disparam `__builtin_trap()` fail-loud).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos/alinhamento inválidos ou código `hipError_t`.
 * @llmdoc ABI v11 (salto v16): 0 LDS, 0 barreiras, 100% CUDAGraph-safe; IDs fora de `[0, vocab)` disparam
 *         `__builtin_trap()` fail-loud (imitando o device assert de `F.embedding`).
 */
extern "C" int mk_q4_embed_broadcast_hc_bf16(
    const int64_t* ids_i64,
    const uint16_t* embed_bf16,
    uint16_t* x_hc_out_bf16,
    int L,
    int vocab,
    void* stream_ptr
) {
    if (!ids_i64 || !embed_bf16 || !x_hc_out_bf16 || L <= 0 || L > int(kMaxLDec) || vocab <= 0) {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(embed_bf16) | reinterpret_cast<uintptr_t>(x_hc_out_bf16)) & 15u) != 0u) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_q4_embed_broadcast_hc_bf16,
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_i64, embed_bf16, x_hc_out_bf16, uint32_t(L), uint32_t(vocab)
    );
    return int(hipGetLastError());
}

/**
 * Verifica greedy `T = 4` inteiramente na GPU e prepara `aceitos` (`1..4`), `ids_draft_sync[0..3]` (`int64`)
 * e `pos_draft_s1/s2` (`pos + aceitos`, `pos + aceitos + 1`) para o Mega-Grafo único `B = 1` MTP3.
 *
 * @param alvos_i32 Saída argmax do target GPU `int32 [4]`.
 * @param ids_target_i64 Tokens de entrada do target GPU `int64 [4]` (`[tok_atual, d1, d2, d3]`).
 * @param pos_atual_i32 Posição lógica inicial GPU `int32 [1]`.
 * @param aceitos_out_i32 Saída GPU `int32 [1]` recebendo `aceitos` (`1..4`).
 * @param ids_draft_sync_i64 Saída GPU `int64 [4]` recebendo `(int64_t)alvos_i32[0..3]`.
 * @param pos_draft_s1_i32 Saída GPU `int32 [1]` recebendo `pos_atual + aceitos`.
 * @param pos_draft_s2_i32 Saída GPU `int32 [1]` recebendo `pos_atual + aceitos + 1`.
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em ponteiros nulos ou código `hipError_t`.
 * @llmdoc ABI v11 (salto v16): 1 wave (`< 2 µs`), 100% CUDAGraph-safe.
 */
extern "C" int mk_q4_verificar_greedy_preparar_draft_b1(
    const int32_t* alvos_i32,
    const int64_t* ids_target_i64,
    const int32_t* pos_atual_i32,
    int32_t* aceitos_out_i32,
    int64_t* ids_draft_sync_i64,
    int32_t* pos_draft_s1_i32,
    int32_t* pos_draft_s2_i32,
    void* stream_ptr
) {
    if (!alvos_i32 || !ids_target_i64 || !pos_atual_i32 || !aceitos_out_i32 ||
        !ids_draft_sync_i64 || !pos_draft_s1_i32 || !pos_draft_s2_i32) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_q4_verificar_greedy_preparar_draft_b1,
        dim3(1u), dim3(64), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_i32, ids_target_i64, pos_atual_i32, aceitos_out_i32,
        ids_draft_sync_i64, pos_draft_s1_i32, pos_draft_s2_i32
    );
    return int(hipGetLastError());
}

/**
 * Empacota `[alvos[0..3], aceitos[0], drafts[0..2]]` num buffer estático contíguo GPU `int32 [8]` (`32 B`)
 * permitindo 1 único D2H sync por passo no Mega-Grafo único `B = 1` Greedy `T = 4` MTP3.
 *
 * @param alvos_i32 Alvos argmax do target GPU `int32 [4]`.
 * @param aceitos_i32 Quantidade de tokens aceitos GPU `int32 [1]`.
 * @param drafts_i32 Próximos 3 rascunhos MTP3 GPU `int32 [3]`.
 * @param linhas_invalidas Indicador por linha da cabeça gulosa, `int32 [4]` (`nullptr` quando o alvo é amostrado).
 * @param saida8_i32 Buffer estático de saída GPU `int32 [8]`.
 * @param vaga_invalida_out Saída `int32 [1]`: 1 quando alguma linha aceita não é finita.
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em ponteiros nulos ou código `hipError_t`.
 * @llmdoc ABI v11 (salto v16): 1 wave (`< 1 µs`), 100% CUDAGraph-safe.
 *         Nota de layout: `B=1` usa `[alvos0..3, aceitos, drafts0..2]`, diferente do layout batched
 *         `[aceitos, tok0..3, draft0..2]` por faixa em `mk_q4_empacotar_saida_megagrafo_batched`.
 */
extern "C" int mk_q4_empacotar_saida_megagrafo_b1(
    const int32_t* alvos_i32,
    const int32_t* aceitos_i32,
    const int32_t* drafts_i32,
    const int32_t* linhas_invalidas,
    int32_t* saida8_i32,
    int32_t* vaga_invalida_out,
    void* stream_ptr
) {
    if (!alvos_i32 || !aceitos_i32 || !drafts_i32 || !saida8_i32 || !vaga_invalida_out) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_q4_empacotar_saida_megagrafo_b1,
        dim3(1u), dim3(64), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_i32, aceitos_i32, drafts_i32, linhas_invalidas, saida8_i32, vaga_invalida_out
    );
    return int(hipGetLastError());
}

/**
 * Espalha `h_alvo_ultimo`, `x_d_raiz` e `mixed_d1` dos buffers do lote `B` para os buffers estáticos por slot
 * em 1 único lançamento HIP `uint4` coalescido (`Grid = (4, B)`, `Block = 256`, 0 LDS, 0 barreiras, CUDAGraph-safe).
 *
 * @param x_target_lote Saída final do target BF16 `[B * T, 8192]` (pode ser `nullptr` se `h_alvo_por_slot == nullptr`).
 * @param x_d_raiz_lote Saída raiz do draft BF16 `[B, 8192]` (opcional; ambos `nullptr` quando sem MTP).
 * @param mixed_d1_lote Saída misturada `d1` BF16 `[B, 2048]` (opcional; ambos `nullptr` quando sem MTP).
 * @param aceitos_por_req Vetor GPU `int32 [B]` com `aceitos` (`1..T`) por requisição.
 * @param slot_ids Vetor GPU `int32 [B]` com `slot_id` de destino (`< 0` ou `>= n_slots` para padding -> no-op seguro).
 * @param h_alvo_por_slot Buffer estático por slot BF16 `[n_slots, 8192]` (alinhado a 16 B).
 * @param x_d_raiz_por_slot Buffer estático por slot BF16 `[n_slots, 8192]` (opcional, alinhado a 16 B).
 * @param mixed_d1_por_slot Buffer estático por slot BF16 `[n_slots, 2048]` (opcional, alinhado a 16 B).
 * @param n_slots Quantidade de slots válidos (`self.vagas`, `> 0`).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição no target (`1 <= T <= 4`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos/alinhamento inválidos ou código `hipError_t`.
 * @llmdoc Salto v19 ABI v13: elimina até 24 `__amd_rocclr_copyBuffer` D2D/passo em `B=8` sendo capturado diretamente
 *         no final do HIP Graph `draft_lote` (0 spill, `< 20` VGPRs, bit a bit exato). Contrato obrigatório do host:
 *         os `slot_ids` ativos (`0 <= s < n_slots`) devem ser distintos entre si no lote (padding usa `-1` como
 *         no-op seguro; duplicatas causariam escrita concorrente indefinida).
 */
extern "C" int mk_q4_espalhar_estados_lote_bf16(
    const uint16_t* x_target_lote,
    const uint16_t* x_d_raiz_lote,
    const uint16_t* mixed_d1_lote,
    const int32_t* aceitos_por_req,
    const int32_t* slot_ids,
    uint16_t* h_alvo_por_slot,
    uint16_t* x_d_raiz_por_slot,
    uint16_t* mixed_d1_por_slot,
    int n_slots,
    int B,
    int T,
    void* stream_ptr
) {
    if (!aceitos_por_req || !slot_ids || n_slots <= 0 ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if ((x_target_lote != nullptr) != (h_alvo_por_slot != nullptr)) return -1;
    if ((x_d_raiz_lote != nullptr) != (x_d_raiz_por_slot != nullptr)) return -1;
    if ((mixed_d1_lote != nullptr) != (mixed_d1_por_slot != nullptr)) return -1;
    const uintptr_t alinhamento =
        reinterpret_cast<uintptr_t>(x_target_lote) |
        reinterpret_cast<uintptr_t>(h_alvo_por_slot) |
        reinterpret_cast<uintptr_t>(x_d_raiz_lote) |
        reinterpret_cast<uintptr_t>(x_d_raiz_por_slot) |
        reinterpret_cast<uintptr_t>(mixed_d1_lote) |
        reinterpret_cast<uintptr_t>(mixed_d1_por_slot);
    if ((alinhamento & 15u) != 0u) return -1;
    hipLaunchKernelGGL(
        kernel_q4_espalhar_estados_lote_bf16,
        dim3(4u, uint32_t(B)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x_target_lote, x_d_raiz_lote, mixed_d1_lote, aceitos_por_req, slot_ids,
        h_alvo_por_slot, x_d_raiz_por_slot, mixed_d1_por_slot,
        uint32_t(n_slots), uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * Verifica greedy batched `T = 4` inteiramente na GPU e prepara `aceitos` (`1..4`), `ids_draft_sync` (`[B * 4]`)
 * e `pos_draft_sync/s1/s2` (`[B]`) para `1 <= B <= 8` (exercitado pelo host no Mega-Grafo em lote `B = 2 / 4 / 8`).
 *
 * @param alvos_i32 Saída argmax do target GPU `int32 [B * 4]`.
 * @param ids_target_i64 Tokens de entrada do target GPU `int64 [B * 4]` (`[tok_atual, d1, d2, d3]` por requisição).
 * @param pos_atual_i32 Posições lógicas iniciais GPU `int32 [B]`.
 * @param slot_ids_i32 Vetor GPU `int32 [B]` com `slot_id` (`< 0` ou `>= n_slots` indica padding -> no-op seguro).
 * @param aceitos_out_i32 Saída GPU `int32 [B]` recebendo `aceitos` (`1..4`) por requisição (`1` em padding).
 * @param ids_draft_sync_i64 Saída GPU `int64 [B * 4]` recebendo `a[k]` para `k < aceitos` e `0` no restante.
 * @param pos_draft_sync_i32 Saída GPU `int32 [B]` recebendo `pos_atual` (`0` em padding).
 * @param pos_draft_s1_i32 Saída GPU `int32 [B]` recebendo `pos_atual + aceitos` (`1` fixo em padding).
 * @param pos_draft_s2_i32 Saída GPU `int32 [B]` recebendo `pos_atual + aceitos + 1` (`2` fixo em padding).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param n_slots Quantidade de slots válidos (`self.vagas`, `> 0`; critério de padding `slot < 0 || slot >= n_slots`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing de buffers, ou código `hipError_t`.
 * @llmdoc ABI v14 (salto v20): aceita `1 <= B <= 8` e é exercitado pelo host no Mega-Grafo em lote `B=2/4/8`.
 *         `Grid=1, Block=64` (1 thread por requisição `r < B`, 0 LDS, 0 spill, 100% CUDAGraph-safe).
 *         Reproduz exatamente o host (`pos_ds = pos_ant`, `s1 = pos_ant + aceitos`, `s2 = s1 + 1` sem clamp,
 *         confiando na coluna sentinela `_pagina_pad`; padding grava `pos_ds = 0`, `s1 = 1`, `s2 = 2`).
 *         Inclui guarda fail-loud anti-aliasing em `uint64_t` contra sobreposição entre buffers
 *         de escrita e leitura ou entre buffers de escrita distintos.
 */
extern "C" int mk_q4_verificar_greedy_preparar_draft_batched(
    const int32_t* alvos_i32,
    const int64_t* ids_target_i64,
    const int32_t* pos_atual_i32,
    const int32_t* slot_ids_i32,
    int32_t* aceitos_out_i32,
    int64_t* ids_draft_sync_i64,
    int32_t* pos_draft_sync_i32,
    int32_t* pos_draft_s1_i32,
    int32_t* pos_draft_s2_i32,
    int B,
    int n_slots,
    void* stream_ptr
) {
    if (!alvos_i32 || !ids_target_i64 || !pos_atual_i32 || !slot_ids_i32 ||
        !aceitos_out_i32 || !ids_draft_sync_i64 || !pos_draft_sync_i32 ||
        !pos_draft_s1_i32 || !pos_draft_s2_i32 ||
        B <= 0 || B > int(kMaxBLote) || n_slots <= 0) {
        return -1;
    }
    const uint64_t tam_b_i32 = uint64_t(uint32_t(B)) * sizeof(int32_t);
    const uint64_t tam_bt_i32 = uint64_t(uint32_t(B)) * 4u * sizeof(int32_t);
    const uint64_t tam_bt_i64 = uint64_t(uint32_t(B)) * 4u * sizeof(int64_t);

    const void* outs_ptr[5] = {
        aceitos_out_i32,
        ids_draft_sync_i64,
        pos_draft_sync_i32,
        pos_draft_s1_i32,
        pos_draft_s2_i32,
    };
    const uint64_t outs_tam[5] = {
        tam_b_i32,
        tam_bt_i64,
        tam_b_i32,
        tam_b_i32,
        tam_b_i32,
    };
    const void* ins_ptr[4] = {
        alvos_i32,
        ids_target_i64,
        pos_atual_i32,
        slot_ids_i32,
    };
    const uint64_t ins_tam[4] = {
        tam_bt_i32,
        tam_bt_i64,
        tam_b_i32,
        tam_b_i32,
    };

    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (intervalos_sobrepoem_u64(outs_ptr[i], outs_tam[i], ins_ptr[j], ins_tam[j])) {
                return -1;
            }
        }
        for (int k = i + 1; k < 5; ++k) {
            if (intervalos_sobrepoem_u64(outs_ptr[i], outs_tam[i], outs_ptr[k], outs_tam[k])) {
                return -1;
            }
        }
    }

    hipLaunchKernelGGL(
        kernel_q4_verificar_greedy_preparar_draft_batched,
        dim3(1u), dim3(64), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_i32, ids_target_i64, pos_atual_i32, slot_ids_i32,
        aceitos_out_i32, ids_draft_sync_i64, pos_draft_sync_i32, pos_draft_s1_i32, pos_draft_s2_i32,
        uint32_t(B), int32_t(n_slots)
    );
    return int(hipGetLastError());
}

/**
 * Empacota `[aceitos, tok0..3, draft0..2]` para cada faixa `r < B` (`1 <= B <= 8`) num buffer estático contíguo
 * GPU `int32 [B, 8]` (`32..256 B`), permitindo 1 único D2H sync por passo no Mega-Grafo em lote `B = 2 / 4 / 8`.
 *
 * @param alvos_i32 Alvos argmax do target GPU `int32 [B * 4]`.
 * @param aceitos_i32 Quantidade de tokens aceitos GPU `int32 [B]`.
 * @param drafts_i32 Próximos 3 rascunhos MTP3 GPU `int32 [3, stride_draft]`.
 * @param linhas_invalidas Indicador por linha da cabeça gulosa, `int32 [B * 4]` (`nullptr` quando o alvo é amostrado).
 * @param saida_b8_i32 Buffer estático de saída GPU `int32 [B, 8]`.
 * @param vagas_invalidas_out Saída `int32 [B]`: 1 na vaga com alguma linha aceita não finita.
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param stride_draft Stride entre passos draft em `drafts_i32` (`stride_draft >= B`, igual a `_b_max_lote`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou aliasing de buffers, ou código `hipError_t`.
 * @llmdoc ABI v14 (salto v20): aceita `1 <= B <= 8` e é exercitado pelo host no Mega-Grafo em lote `B=2/4/8`.
 *         `Grid=1, Block=64` (`B * 8 <= 64`, 0 LDS, 0 spill, 100% CUDAGraph-safe).
 *         Nota de layout: o batched usa `[aceitos, tok0..3, draft0..2]` por faixa, diferente do layout `B=1`
 *         `[alvos0..3, aceitos, drafts0..2]` em `mk_q4_empacotar_saida_megagrafo_b1`.
 *         Inclui guarda fail-loud anti-aliasing em `uint64_t` (sem overflow `int`).
 */
extern "C" int mk_q4_empacotar_saida_megagrafo_batched(
    const int32_t* alvos_i32,
    const int32_t* aceitos_i32,
    const int32_t* drafts_i32,
    const int32_t* linhas_invalidas,
    int32_t* saida_b8_i32,
    int32_t* vagas_invalidas_out,
    int B,
    int stride_draft,
    void* stream_ptr
) {
    if (!alvos_i32 || !aceitos_i32 || !drafts_i32 || !saida_b8_i32 || !vagas_invalidas_out ||
        B <= 0 || B > int(kMaxBLote) || stride_draft < B) {
        return -1;
    }
    const uint64_t tam_out = uint64_t(uint32_t(B)) * 8u * sizeof(int32_t);
    const uint64_t tam_alvos = uint64_t(uint32_t(B)) * 4u * sizeof(int32_t);
    const uint64_t tam_aceitos = uint64_t(uint32_t(B)) * sizeof(int32_t);
    const uint64_t tam_drafts = (2u * uint64_t(uint32_t(stride_draft)) + uint64_t(uint32_t(B))) * sizeof(int32_t);
    if (intervalos_sobrepoem_u64(saida_b8_i32, tam_out, alvos_i32, tam_alvos) ||
        intervalos_sobrepoem_u64(saida_b8_i32, tam_out, aceitos_i32, tam_aceitos) ||
        intervalos_sobrepoem_u64(saida_b8_i32, tam_out, drafts_i32, tam_drafts)) {
        return -1;
    }

    hipLaunchKernelGGL(
        kernel_q4_empacotar_saida_megagrafo_batched,
        dim3(1u), dim3(64), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_i32, aceitos_i32, drafts_i32, linhas_invalidas, saida_b8_i32, vagas_invalidas_out,
        uint32_t(B), uint32_t(stride_draft)
    );
    return int(hipGetLastError());
}

/**
 * Calcula os logits BF16 `[L, V]` de `lm_head` via MFMA CDNA4 `16×16×32` NT streaming + máximos por bloco `[L, n_blks]`
 * (lendo `w_lm` BF16 1 única vez por passo para `1 <= L <= 32`, `H = 2048`, `V = 248320`, despachando `<1u>` em
 * `1 <= L <= 16` e `<2u>` em `17 <= L <= 32`). Em `1 <= L <= 16` quando todas as vagas estocásticas têm `1 <= top_k <= 64`,
 * o motor seleciona o caminho esparso `mk_q4_lm_head_poda2_topk_logits_bf16`; caso contrário (`top_k <= 0`, `top_k > 64`
 * ou `17 <= L <= 32`), despacha este export denso.
 *
 * @param mixed Entrada misturada final BF16 `[L, 2048]` (alinhada a 16 B).
 * @param w_lm Peso `lm_head.weight` BF16 `[V, 2048]` (alinhado a 16 B).
 * @param logits_out_bf16 Saída BF16 `[L, V]` (com `-0.0` canonicalizado para `+0.0`).
 * @param max_vals_out Saída FP32 `[L, n_blks]` (`n_blks = min(ceil(V / 512), 256)` na MI350X), propagando `NaN` (D-R32-1).
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param V Tamanho do vocabulário (`V > 0`, `248320` no Qwen4).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos/alinhamento/aliasing inválidos ou código `hipError_t`.
 * @llmdoc CDNA4 `16×16×32` BF16 (`<1u>` em `1 <= L <= 16`, `<2u>` em `17 <= L <= 32`): 1 única leitura NT de `w_lm` BF16
 *         dentro dos Mega-Grafos `B = 1..8`, com 0 spill, `<= 128 VGPRs` e `0 ds_bpermute`.
 */
extern "C" int mk_q4_lm_head_logits_lote_bf16(
    const uint16_t* mixed,
    const uint16_t* w_lm,
    uint16_t* logits_out_bf16,
    float* max_vals_out,
    int L,
    int V,
    void* stream_ptr
) {
    if (!mixed || !w_lm || !logits_out_bf16 || !max_vals_out ||
        L <= 0 || L > int(kMaxLDec) || V <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(logits_out_bf16) & 15u) != 0u || (V & 7) != 0) return -1;
    if (((reinterpret_cast<uintptr_t>(mixed) | reinterpret_cast<uintptr_t>(w_lm)) & 15u) != 0u) {
        return -1;
    }
    const uint32_t n_blks_cap = (uint32_t(V) + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 256u) ? 256u : ((n_blks_cap > 0u) ? n_blks_cap : 1u);

    const uint64_t tam_mixed = uint64_t(uint32_t(L)) * 2048u * sizeof(uint16_t);
    const uint64_t tam_w = uint64_t(uint32_t(V)) * 2048u * sizeof(uint16_t);
    const uint64_t tam_logits = uint64_t(uint32_t(L)) * uint64_t(uint32_t(V)) * sizeof(uint16_t);
    const uint64_t tam_max = uint64_t(uint32_t(L)) * uint64_t(n_blks) * sizeof(float);
    if (intervalos_sobrepoem_u64(logits_out_bf16, tam_logits, mixed, tam_mixed) ||
        intervalos_sobrepoem_u64(logits_out_bf16, tam_logits, w_lm, tam_w) ||
        intervalos_sobrepoem_u64(max_vals_out, tam_max, mixed, tam_mixed) ||
        intervalos_sobrepoem_u64(max_vals_out, tam_max, w_lm, tam_w) ||
        intervalos_sobrepoem_u64(logits_out_bf16, tam_logits, max_vals_out, tam_max)) {
        return -1;
    }

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (L <= 16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_lm_head_logits_mfma_bf16<1u>),
            dim3(n_blks), dim3(1024u), 0, stream,
            mixed, w_lm, logits_out_bf16, max_vals_out, uint32_t(L), uint32_t(V), n_blks
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_lm_head_logits_mfma_bf16<2u>),
            dim3(n_blks), dim3(1024u), 0, stream,
            mixed, w_lm, logits_out_bf16, max_vals_out, uint32_t(L), uint32_t(V), n_blks
        );
    }
    return int(hipGetLastError());
}

/**
 * Amostra e verifica rascunhos MTP3 (`T = 4`, `B = 1..8`, lotes mistos greedy + `temp > 0` + vagas dummy) com exatidão
 * Leviathan `δ = 0` na GPU e prepara os controles do draft (`alvos`, `aceitos`, `ids_draft_sync`, `pos_draft_sync/s1/s2`).
 *
 * @param logits_bf16 Logits BF16 `[B * 4, V]` gerados por `mk_q4_lm_head_logits_lote_bf16`.
 * @param max_vals_blks Máximos FP32 `[B * 4, n_blks]` gerados por `mk_q4_lm_head_logits_lote_bf16`.
 * @param hist_bf16_scratch Scratch GPU `uint32 [B * 4, 65536]` (256 KiB/linha, residente em L2/L3).
 * @param ids_target_i64 Entradas do target `int64 [B * 4]` (`[tok_atual, d0, d1, d2]` por requisição).
 * @param pos_atual_i32 Posições lógicas iniciais `int32 [B]`.
 * @param slot_ids_i32 Slots ativos `int32 [B]` (`< 0` ou `>= n_slots` indica vaga dummy -> no-op seguro).
 * @param params_lote_u32 Parâmetros mutáveis `uint32 [B, 8]`:
 *                        `[modo_flags (bit0=temp>0, bit1=usar_spec), inv_temp_f32, top_p_f32, min_p_f32, top_k_u32, seed_lo, seed_hi, 0]`.
 * @param scratch_linhas_i32 Scratch GPU `int32 [B * 8]` (`[tok[0..3], flag[0..3]]` por requisição).
 * @param alvos_out_i32 Saída `int32 [B * 4]` com os tokens amostrados/aceitos (ou `-1` em erro D-R32-1).
 * @param aceitos_out_i32 Saída `int32 [B]` com `aceitos in [1, 4]` (ou `0` em erro D-R32-1).
 * @param ids_draft_sync_i64 Saída `int64 [B * 4]` preenchida para a camada draft (`toks[0..aceitos-1]` + `0` no restante).
 * @param pos_draft_sync_i32 Saída `int32 [B]` (`pos_atual`; `0` em vaga dummy).
 * @param pos_draft_s1_i32 Saída `int32 [B]` (`pos_atual + aceitos`; `1` em vaga dummy).
 * @param pos_draft_s2_i32 Saída `int32 [B]` (`pos_atual + aceitos + 1`; `2` em vaga dummy).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param n_slots Quantidade de slots válidos (`self.vagas`, `> 0`).
 * @param V Tamanho do vocabulário (`V > 0`, `248320` no Qwen4).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos/aliasing inválidos ou código `hipError_t`.
 * @llmdoc Salto v26 ABI v15: ponte 100% GPU CUDAGraph-safe entre Target e Commit/Rollback + Draft MTP3 nos Mega-Grafos
 *         `B = 1..8` `temp > 0` e lotes mistos. Aplica histograma exato 16-bit BF16 + prefix sum 53-bit FP64 com partição
 *         contígua `[s_pref, next_pref)` sem corrida ULP, desempate por menor índice `v`, `0 ds_bpermute` e fail-loud
 *         D-R32-1 (`alvos = -1`, `aceitos = 0`) em `NaN`, `+Inf` ou massa nula/não-finita.
 */
extern "C" int mk_q4_amostrar_leviathan_preparar_draft_lote(
    const uint16_t* logits_bf16,
    const float* max_vals_blks,
    uint32_t* hist_bf16_scratch,
    const int64_t* ids_target_i64,
    const int32_t* pos_atual_i32,
    const int32_t* slot_ids_i32,
    const uint32_t* params_lote_u32,
    int32_t* scratch_linhas_i32,
    int32_t* alvos_out_i32,
    int32_t* aceitos_out_i32,
    int64_t* ids_draft_sync_i64,
    int32_t* pos_draft_sync_i32,
    int32_t* pos_draft_s1_i32,
    int32_t* pos_draft_s2_i32,
    int B,
    int n_slots,
    int V,
    void* stream_ptr
) {
    if (!logits_bf16 || !max_vals_blks || !hist_bf16_scratch || !ids_target_i64 || !pos_atual_i32 ||
        !slot_ids_i32 || !params_lote_u32 || !scratch_linhas_i32 || !alvos_out_i32 || !aceitos_out_i32 ||
        !ids_draft_sync_i64 || !pos_draft_sync_i32 || !pos_draft_s1_i32 || !pos_draft_s2_i32 ||
        B <= 0 || B > int(kMaxBLote) || n_slots <= 0 || V <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(logits_bf16) & 15u) != 0u || (V & 7) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(hist_bf16_scratch) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(ids_draft_sync_i64) | reinterpret_cast<uintptr_t>(ids_target_i64)) & 7u) != 0u) {
        return -1;
    }
    const uint32_t uB = uint32_t(B);
    const uint32_t n_blks_cap = (uint32_t(V) + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 256u) ? 256u : ((n_blks_cap > 0u) ? n_blks_cap : 1u);

    const void* escritos_ptr[8] = {
        hist_bf16_scratch, scratch_linhas_i32, alvos_out_i32, aceitos_out_i32,
        ids_draft_sync_i64, pos_draft_sync_i32, pos_draft_s1_i32, pos_draft_s2_i32,
    };
    const uint64_t escritos_tam[8] = {
        uint64_t(uB) * 4ull * 65536ull * sizeof(uint32_t),
        uint64_t(uB) * 8ull * sizeof(int32_t),
        uint64_t(uB) * 4ull * sizeof(int32_t),
        uint64_t(uB) * sizeof(int32_t),
        uint64_t(uB) * 4ull * sizeof(int64_t),
        uint64_t(uB) * sizeof(int32_t),
        uint64_t(uB) * sizeof(int32_t),
        uint64_t(uB) * sizeof(int32_t),
    };
    const void* lidos_ptr[6] = {
        logits_bf16, max_vals_blks, ids_target_i64, pos_atual_i32, slot_ids_i32, params_lote_u32,
    };
    const uint64_t lidos_tam[6] = {
        uint64_t(uB) * 4ull * uint64_t(uint32_t(V)) * sizeof(uint16_t),
        uint64_t(uB) * 4ull * uint64_t(n_blks) * sizeof(float),
        uint64_t(uB) * 4ull * sizeof(int64_t),
        uint64_t(uB) * sizeof(int32_t),
        uint64_t(uB) * sizeof(int32_t),
        uint64_t(uB) * 8ull * sizeof(uint32_t),
    };
    for (int iw = 0; iw < 8; ++iw) {
        for (int ir = 0; ir < 6; ++ir) {
            if (intervalos_sobrepoem_u64(escritos_ptr[iw], escritos_tam[iw], lidos_ptr[ir], lidos_tam[ir])) {
                return -1;
            }
        }
        for (int jw = iw + 1; jw < 8; ++jw) {
            if (intervalos_sobrepoem_u64(escritos_ptr[iw], escritos_tam[iw], escritos_ptr[jw], escritos_tam[jw])) {
                return -1;
            }
        }
    }

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (uB >= 2u && uint32_t(V) >= 4096u && (uint32_t(V) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(logits_bf16) & 15u) == 0u) {
        hipLaunchKernelGGL(
            kernel_q4_leviathan_k3_prefiltro_sharded,
            dim3(kQ4LevShards, 4u * uB), dim3(512u), 0, stream,
            logits_bf16, max_vals_blks, hist_bf16_scratch, slot_ids_i32, params_lote_u32,
            uB, int32_t(n_slots), uint32_t(V), n_blks
        );
        const hipError_t err0 = hipGetLastError();
        if (err0 != hipSuccess) return int(err0);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_amostrar_leviathan_lote_linhas<true>),
            dim3(4u * uB), dim3(1024u), 0, stream,
            logits_bf16, max_vals_blks, hist_bf16_scratch, ids_target_i64, slot_ids_i32,
            params_lote_u32, scratch_linhas_i32, uB, int32_t(n_slots), uint32_t(V), n_blks
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_amostrar_leviathan_lote_linhas<false>),
            dim3(4u * uB), dim3(1024u), 0, stream,
            logits_bf16, max_vals_blks, hist_bf16_scratch, ids_target_i64, slot_ids_i32,
            params_lote_u32, scratch_linhas_i32, uB, int32_t(n_slots), uint32_t(V), n_blks
        );
    }
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_q4_consolidar_leviathan_preparar_draft_lote,
        dim3(1u), dim3(64u), 0, stream,
        scratch_linhas_i32, pos_atual_i32, slot_ids_i32, params_lote_u32,
        alvos_out_i32, aceitos_out_i32, ids_draft_sync_i64,
        pos_draft_sync_i32, pos_draft_s1_i32, pos_draft_s2_i32,
        uB, int32_t(n_slots)
    );
    return int(hipGetLastError());
}

/**
 * Executa o passo GDN fundido Qwen4 com Deferred Register-Replay (Zero-Snapshot, 0-ULP Bit-Exato) para `B` slots (`1..8`).
 *
 * @param qkvzba Projeção BF16 `[B * T, 12352]`.
 * @param conv_ptrs Vetor GPU `uint64 [B]` com ponteiros para `conv_state[layer][slot_r]`.
 * @param s_ptrs Vetor GPU `uint64 [B]` com ponteiros para `estado_S[layer][slot_r]`.
 * @param slot_ids Vetor GPU `int32 [B]` com índice físico de cada vaga (`0..n_vagas-1` ou `< 0` para padding).
 * @param dev_gdn_replay_n Vetor GPU `int32 [n_vagas]` com passos pendentes de replay (`0..T_cap`).
 * @param dev_gdn_buf_idx Vetor GPU `int32 [n_vagas]` com índice ping-pong (`0` ou `1`) do buffer pendente.
 * @param gdn_replay_buf_camada Buffer ping-pong FP32 `[2, n_vagas, T_cap, 32, 260]` alinhado a 16 B.
 * @param w_conv,a_log,dt_bias,w_norm Pesos da camada GDN.
 * @param gated_out Saída BF16 `[B * T, 4096]` pronta para `mk_q4_out_proj_hc_injetar_bf16`.
 * @param n_vagas Capacidade total de vagas em `dev_gdn_replay_n`/`dev_gdn_buf_idx`/`gdn_replay_buf_camada`.
 * @param T_cap Capacidade máxima de passos por vaga no buffer de replay (`>= T`, tipicamente `8`).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param fundir_norm_gate `!= 0` usa single-launch `kernel_q4_gdn_passo_fundido_replay_lote_bf16` (`B=8`);
 *                         `0` usa Split-DV `SPLIT_DV=8/4/2` + `kernel_q4_gdn_rmsnorm_gate_inplace_bf16`.
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Ciclo 5A (ABI v16): reduz o tráfego HBM3 de `estado_S` de `7×` para `2×` em `T=4` (e `11× -> 2×` em `T=8`),
 *         0-ULP bit-exato frente ao rollback de `s_snaps`, `0 ds_bpermute`, `<= 128 VGPRs`, `0` spill, 100% CUDAGraph-safe.
 */
extern "C" int mk_q4_gdn_passo_fundido_replay_bf16(
    const uint16_t* qkvzba,
    const uint64_t* conv_ptrs,
    const uint64_t* s_ptrs,
    const int32_t* slot_ids,
    const int32_t* dev_gdn_replay_n,
    const int32_t* dev_gdn_buf_idx,
    float* gdn_replay_buf_camada,
    const uint16_t* w_conv,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    const uint16_t* w_norm,
    uint16_t* gated_out,
    int n_vagas,
    int T_cap,
    int B,
    int T,
    int fundir_norm_gate,
    void* stream_ptr
) {
    if (!qkvzba || !conv_ptrs || !s_ptrs || !slot_ids || !dev_gdn_replay_n || !dev_gdn_buf_idx ||
        !gdn_replay_buf_camada || !w_conv || !a_log || !dt_bias || !w_norm || !gated_out ||
        n_vagas <= 0 || T_cap < T || B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(gdn_replay_buf_camada) & 15u) != 0u) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (fundir_norm_gate != 0) {
        hipLaunchKernelGGL(
            kernel_q4_gdn_passo_fundido_replay_lote_bf16,
            dim3(kGdnHvQ4, uint32_t(B)), dim3(512), 0, stream,
            qkvzba, conv_ptrs, w_conv, a_log, dt_bias, w_norm, s_ptrs,
            slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
            gated_out, uint32_t(n_vagas), uint32_t(T_cap), uint32_t(B), uint32_t(T)
        );
        return int(hipGetLastError());
    }
    if (B == 1) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_gdn_passo_fundido_replay_splitdv_bf16<8u>),
            dim3(kGdnHvQ4, 1u, 8u), dim3(256), 0, stream,
            qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs,
            slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
            gated_out, uint32_t(n_vagas), uint32_t(T_cap), 1u, uint32_t(T)
        );
    } else if (B == 2) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_gdn_passo_fundido_replay_splitdv_bf16<4u>),
            dim3(kGdnHvQ4, 2u, 4u), dim3(256), 0, stream,
            qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs,
            slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
            gated_out, uint32_t(n_vagas), uint32_t(T_cap), 2u, uint32_t(T)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_gdn_passo_fundido_replay_splitdv_bf16<2u>),
            dim3(kGdnHvQ4, uint32_t(B), 2u), dim3(512), 0, stream,
            qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs,
            slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
            gated_out, uint32_t(n_vagas), uint32_t(T_cap), uint32_t(B), uint32_t(T)
        );
    }
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);
    const uint32_t L = uint32_t(B) * uint32_t(T);
    hipLaunchKernelGGL(
        kernel_q4_gdn_rmsnorm_gate_inplace_bf16,
        dim3(kGdnHvQ4, L), dim3(64), 0, stream,
        qkvzba, w_norm, gated_out, L
    );
    return int(hipGetLastError());
}

/**
 * Executa o passo GDN fundido Qwen4 com Deferred Register-Replay em **1 único lançamento HIP** para todo `B in 1..8`,
 * fundindo `kernel_q4_gdn_rmsnorm_gate_inplace_bf16` no epílogo do último CTA de cada `(h, req)` em `Split-DV` (`8/4/2`).
 *
 * @param qkvzba Projeção BF16 `[B * T, 12352]`.
 * @param conv_ptrs Vetor GPU `uint64 [B]` com ponteiros para `conv_state[layer][slot_r]`.
 * @param s_ptrs Vetor GPU `uint64 [B]` com ponteiros para `estado_S[layer][slot_r]`.
 * @param slot_ids Vetor GPU `int32 [B]` com índice físico de cada vaga (`0..n_vagas-1` ou `< 0` para padding).
 * @param dev_gdn_replay_n Vetor GPU `int32 [n_vagas]` com passos pendentes de replay (`0..T_cap`).
 * @param dev_gdn_buf_idx Vetor GPU `int32 [n_vagas]` com índice ping-pong (`0` ou `1`) do buffer pendente.
 * @param gdn_replay_buf_camada Buffer ping-pong FP32 `[2, n_vagas, T_cap, 32, 260]` alinhado a 16 B.
 * @param w_conv,a_log,dt_bias,w_norm Pesos da camada GDN.
 * @param gated_out Saída BF16 `[B * T, 4096]` pronta para `mk_q4_out_proj_hc_injetar_bf16`.
 * @param n_vagas Capacidade total de vagas em `dev_gdn_replay_n`/`dev_gdn_buf_idx`/`gdn_replay_buf_camada`.
 * @param T_cap Capacidade máxima de passos por vaga no buffer de replay (`>= T`).
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 32`, `B * T <= 32`).
 * @param fundir_norm_gate `!= 0` usa `kernel_q4_gdn_passo_fundido_replay_lote_bf16`; `0` usa `Split-DV` 1-launch com `tile_cnt_u32`.
 * @param tile_cnt_u32 Contador GPU zerado `uint32 [>= B * 32]` (`256` `uint32` cobrem todo `B <= 8`; `nullptr` usa `.bss` interno).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc G5b Qwen4: elimina 30 lançamentos separados de `gdn_rmsnorm_gate_inplace_bf16` por passo (target + 3× draft MTP3),
 *         mantendo `0-ULP` bit-a-bit, reset HIP-Graph-safe a `0u`, `<= 128` VGPRs, `0` spill e `0 ds_bpermute`.
 */
extern "C" int mk_q4_gdn_passo_fundido_replay_1launch_bf16(
    const uint16_t* qkvzba,
    const uint64_t* conv_ptrs,
    const uint64_t* s_ptrs,
    const int32_t* slot_ids,
    const int32_t* dev_gdn_replay_n,
    const int32_t* dev_gdn_buf_idx,
    float* gdn_replay_buf_camada,
    const uint16_t* w_conv,
    const uint16_t* a_log,
    const uint16_t* dt_bias,
    const uint16_t* w_norm,
    uint16_t* gated_out,
    int n_vagas,
    int T_cap,
    int B,
    int T,
    int fundir_norm_gate,
    uint32_t* tile_cnt_u32,
    void* stream_ptr
) {
    if (!qkvzba || !conv_ptrs || !s_ptrs || !slot_ids || !dev_gdn_replay_n || !dev_gdn_buf_idx ||
        !gdn_replay_buf_camada || !w_conv || !a_log || !dt_bias || !w_norm || !gated_out ||
        n_vagas <= 0 || T_cap < T || B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(gdn_replay_buf_camada) & 15u) != 0u) return -1;
    if (tile_cnt_u32 != nullptr && (reinterpret_cast<uintptr_t>(tile_cnt_u32) & 3u) != 0u) return -1;

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (fundir_norm_gate != 0) {
        hipLaunchKernelGGL(
            kernel_q4_gdn_passo_fundido_replay_lote_bf16,
            dim3(kGdnHvQ4, uint32_t(B)), dim3(512), 0, stream,
            qkvzba, conv_ptrs, w_conv, a_log, dt_bias, w_norm, s_ptrs,
            slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
            gated_out, uint32_t(n_vagas), uint32_t(T_cap), uint32_t(B), uint32_t(T)
        );
        return int(hipGetLastError());
    }
    if (B == 1) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_gdn_passo_fundido_replay_splitdv_bf16<8u, true>),
            dim3(kGdnHvQ4, 1u, 8u), dim3(256), 0, stream,
            qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs,
            slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
            gated_out, uint32_t(n_vagas), uint32_t(T_cap), 1u, uint32_t(T), w_norm, tile_cnt_u32
        );
    } else if (B == 2) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_gdn_passo_fundido_replay_splitdv_bf16<4u, true>),
            dim3(kGdnHvQ4, 2u, 4u), dim3(256), 0, stream,
            qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs,
            slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
            gated_out, uint32_t(n_vagas), uint32_t(T_cap), 2u, uint32_t(T), w_norm, tile_cnt_u32
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_q4_gdn_passo_fundido_replay_splitdv_bf16<2u, true>),
            dim3(kGdnHvQ4, uint32_t(B), 2u), dim3(512), 0, stream,
            qkvzba, conv_ptrs, w_conv, a_log, dt_bias, s_ptrs,
            slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_camada,
            gated_out, uint32_t(n_vagas), uint32_t(T_cap), uint32_t(B), uint32_t(T), w_norm, tile_cnt_u32
        );
    }
    return int(hipGetLastError());
}

/**
 * Materializa em HBM3 os passos de replay GDN Qwen4 pendentes para uma lista de slots e zera `dev_gdn_replay_n[slot] = 0`.
 *
 * @param gdn_s_base_ptrs Matriz GPU `uint64 [n_camadas_gdn, n_vagas]` com ponteiros para `estado_S[layer][slot]`.
 * @param slot_ids Vetor GPU `int32 [n_slots]` com os índices dos slots a comitar.
 * @param dev_gdn_replay_n Vetor GPU `int32 [n_vagas]` (lido no replay e zerado ao final para os slots informados).
 * @param dev_gdn_buf_idx Vetor GPU `int32 [n_vagas]` com o índice ping-pong do buffer pendente.
 * @param gdn_replay_buf_all Buffer FP32 `[n_camadas_gdn, 2, n_vagas, T_cap, 32, 260]` alinhado a 16 B.
 * @param n_camadas_gdn Quantidade de camadas GDN (`1 <= n_camadas_gdn <= 30`, tipicamente `30`).
 * @param n_vagas Capacidade total de vagas.
 * @param T_cap Capacidade máxima de passos por vaga no buffer de replay (`>= 1`).
 * @param n_slots Quantidade de slots na lista `slot_ids` (`0 <= n_slots <= n_vagas`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Ciclo 5A (ABI v16): garante consistência 0-ULP de `estado_S` em HBM3 antes de Tier-2 RAM, prefill
 *         incremental e finalização/evicção.
 */
extern "C" int mk_q4_gdn_commit_replay_slots(
    const uint64_t* gdn_s_base_ptrs,
    const int32_t* slot_ids,
    int32_t* dev_gdn_replay_n,
    const int32_t* dev_gdn_buf_idx,
    const float* gdn_replay_buf_all,
    int n_camadas_gdn,
    int n_vagas,
    int T_cap,
    int n_slots,
    void* stream_ptr
) {
    if (n_slots == 0) return 0;
    if (!gdn_s_base_ptrs || !slot_ids || !dev_gdn_replay_n || !dev_gdn_buf_idx || !gdn_replay_buf_all ||
        n_camadas_gdn <= 0 || n_camadas_gdn > int(kGdnCamadasQ4) || n_vagas <= 0 || T_cap <= 0 ||
        n_slots < 0 || n_slots > n_vagas) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(gdn_replay_buf_all) & 15u) != 0u) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        kernel_q4_gdn_commit_replay_aplicar,
        dim3(kGdnHvQ4, uint32_t(n_camadas_gdn), uint32_t(n_slots)), dim3(512), 0, stream,
        gdn_s_base_ptrs, slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx, gdn_replay_buf_all,
        uint32_t(n_camadas_gdn), uint32_t(n_vagas), uint32_t(T_cap), uint32_t(n_slots)
    );
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_q4_gdn_zerar_replay_slots,
        dim3(1u), dim3(64u), 0, stream,
        slot_ids, dev_gdn_replay_n, uint32_t(n_vagas), uint32_t(n_slots)
    );
    return int(hipGetLastError());
}

/**
 * Executa commit leve de `ple_conv_state` + 30 `conv_state` GDN e marca o Deferred Register-Replay Qwen4
 * (`dev_gdn_replay_n[slot] = aceitos`, `dev_gdn_buf_idx[slot] ^= 1`) sem chamar `rollback_gdn_s_batched` (`0×` HBM3 em `S`).
 *
 * @param ple_conv_ptrs Vetor GPU `uint64 [B]` com ponteiros para `ple_conv_state[slot_r]` (opcional).
 * @param ent_ple_conv Janela estendida PLE `[B, 8192, 9 + T]` BF16 (opcional).
 * @param gdn_conv_ptrs Matriz GPU `uint64 [30, B_stride_ptrs]` com ponteiros para `conv_state`.
 * @param qkvzba_gdn_all Projeções GDN `[30, L_cap, stride_qkv]` BF16 do passo atual.
 * @param aceitos_por_req Vetor GPU `int32 [B]` com `aceitos` (`1..T`).
 * @param slot_ids Vetor GPU `int32 [B]` com índice físico de cada vaga (`0..n_vagas-1` ou `< 0` para padding).
 * @param dev_gdn_replay_n Vetor GPU `int32 [n_vagas]` atualizado com `aceitos`.
 * @param dev_gdn_buf_idx Vetor GPU `int32 [n_vagas]` alternado (`^= 1`).
 * @param B_stride_ptrs,L_cap,stride_qkv Dimensões dos pools de convolução.
 * @param n_vagas Capacidade total de vagas em `dev_gdn_replay_n`/`dev_gdn_buf_idx`.
 * @param B Quantidade de requisições no bucket (`1 <= B <= 8`).
 * @param T Tokens por requisição (`1 <= T <= 8`, `B * T <= 32`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Ciclo 5A (ABI v16): 100% CUDAGraph-safe (0 host sync), elimina 100% do tráfego HBM3 de `rollback_gdn_s_batched`.
 */
extern "C" int mk_q4_commit_conv_e_marcar_replay_batched(
    const uint64_t* ple_conv_ptrs,
    const uint16_t* ent_ple_conv,
    const uint64_t* gdn_conv_ptrs,
    const uint16_t* qkvzba_gdn_all,
    const int32_t* aceitos_por_req,
    const int32_t* slot_ids,
    int32_t* dev_gdn_replay_n,
    int32_t* dev_gdn_buf_idx,
    int B_stride_ptrs,
    int L_cap,
    int stride_qkv,
    int n_vagas,
    int B,
    int T,
    void* stream_ptr
) {
    if (!gdn_conv_ptrs || !qkvzba_gdn_all || !aceitos_por_req || !slot_ids ||
        !dev_gdn_replay_n || !dev_gdn_buf_idx ||
        B_stride_ptrs < B || L_cap < B * T || stride_qkv < 8192 || n_vagas <= 0 ||
        B <= 0 || B > int(kMaxBLote) || T <= 0 || B * T > int(kMaxLDec)) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        kernel_q4_commit_conv_ple_gdn_batched,
        dim3(32u, 31u, uint32_t(B)), dim3(256), 0, stream,
        ple_conv_ptrs, ent_ple_conv, gdn_conv_ptrs, qkvzba_gdn_all, aceitos_por_req,
        uint32_t(B_stride_ptrs), uint32_t(L_cap), uint32_t(stride_qkv), uint32_t(B), uint32_t(T)
    );
    const hipError_t err1 = hipGetLastError();
    if (err1 != hipSuccess) return int(err1);

    hipLaunchKernelGGL(
        kernel_q4_marcar_gdn_replay_batched,
        dim3(1u), dim3(64u), 0, stream,
        aceitos_por_req, slot_ids, dev_gdn_replay_n, dev_gdn_buf_idx,
        uint32_t(n_vagas), uint32_t(B), uint32_t(T)
    );
    return int(hipGetLastError());
}

/**
 * T5b-Qwen4 (ABI v17): GEMM skinny duplo BF16 MFMA (`C1 = A @ W1^T`, `C2 = A @ W2^T` em 1 único lançamento,
 * zero cópia/concatenação de pesos HBM3) para fundir QSA `qkv_proj + idx_proj` e PLE `key_proj + value_proj`.
 *
 * @param A Ativação compartilhada BF16 `[L, K]` contígua (alinhada a 16 B).
 * @param W1,W2 Pesos residentes HBM3 BF16 `[N1, K]` e `[N2, K]` (alinhados a 16 B).
 * @param C1,C2 Saídas BF16 `[L, N1]` e `[L, N2]` contíguas.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param N1,N2 Dimensões de saída (`N1 >= 1`, `N2 >= 1`).
 * @param K Dimensão interna (`K > 0`, múltiplo de `64`; caso quente `2048`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos/alinhamento inválidos ou código `hipError_t`.
 * @llmdoc `B=1..8` (`1 <= L <= 32`): `duplo_l1` em `L = 1`, `sk8_k512` em `2 <= L <= 8` e `sk4n3_k256` em `9 <= L <= 32`.
 *         Atende `qkv + idx` da QSA (`9216 + 640`) e `key + val` do PLE (`8192 + 2048`), sempre com `K = 2048`.
 */
extern "C" int mk_q4_gemm_skinny_duplo_bf16(
    const uint16_t* A,
    const uint16_t* W1,
    const uint16_t* W2,
    uint16_t* C1,
    uint16_t* C2,
    int L,
    int N1,
    int N2,
    int K,
    void* stream_ptr
) {
    if (!A || !W1 || !W2 || !C1 || !C2 || L <= 0 || L > int(kMaxLDec) ||
        N1 <= 0 || N2 <= 0 || K <= 0 || (K & 63) != 0) {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(W1) |
          reinterpret_cast<uintptr_t>(W2)) & 15u) != 0u) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint32_t uL = uint32_t(L);
    const uint32_t uN1 = uint32_t(N1);
    const uint32_t uN2 = uint32_t(N2);
    const uint32_t uK = uint32_t(K);

    if (uL == 1u) {
        const uint32_t blks1 = (uN1 + 3u) >> 2;
        const uint32_t blks2 = (uN2 + 3u) >> 2;
        hipLaunchKernelGGL(
            kernel_q4_gemm_skinny_duplo_l1_bf16,
            dim3(blks1 + blks2), dim3(256), 0, stream,
            A, W1, W2, C1, C2, uN1, uN2, blks1, uK
        );
        return int(hipGetLastError());
    }

    if (uL <= 8u && (uK & 511u) == 0u) {
        const uint32_t blks1 = (uN1 + 15u) >> 4;
        const uint32_t blks2 = (uN2 + 15u) >> 4;
        if (uL <= 4u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_gemm_skinny_duplo_mfma_sk8_k512_bf16<4u>),
                dim3(blks1 + blks2), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uL, uN1, uN2, blks1, uK
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_q4_gemm_skinny_duplo_mfma_sk8_k512_bf16<8u>),
                dim3(blks1 + blks2), dim3(512), 0, stream,
                A, W1, W2, C1, C2, uL, uN1, uN2, blks1, uK
            );
        }
        return int(hipGetLastError());
    }

    if (uL > 8u && (uK & 255u) == 0u) {
        const uint32_t b1_48 = (uN1 + 47u) / 48u;
        const uint32_t b2_48 = (uN2 + 47u) / 48u;
        if (uL <= 16u) {
            hipLaunchKernelGGL(
                kernel_q4_gemm_skinny_duplo_mfma_sk4n3_k256_l16_bf16,
                dim3(b1_48 + b2_48), dim3(768), 0, stream,
                A, W1, W2, C1, C2, uL, uN1, uN2, b1_48, uK
            );
        } else {
            hipLaunchKernelGGL(
                kernel_q4_gemm_skinny_duplo_mfma_sk4n3_k256_l32_bf16,
                dim3(b1_48 + b2_48), dim3(768), 0, stream,
                A, W1, W2, C1, C2, uL, uN1, uN2, b1_48, uK
            );
        }
        return int(hipGetLastError());
    }
    return -1;
}

/**
 * Funde o prólogo de normalização do draft MTP3 (`embed_gemma_rmsnorm` || `gemma_rmsnorm(D=8192)`) em 1 único
 * lançamento heterogêneo 0-ULP (`Grid=2*L, Block=256`), eliminando 3 launches de 1–4 CTAs por passo em B=1 MTP3.
 *
 * @param ids_ptr Tensor GPU `int64 [L]` (`eh_i32 == 0`) ou `int32 [L]` (`eh_i32 != 0`).
 * @param eh_i32 `0` para `int64_t*`, diferente de `0` para `int32_t*`.
 * @param embed_bf16 Tabela `model.embed_tokens.weight` BF16 `[vocab, 2048]` alinhada a 16 B.
 * @param w_norm_emb_bf16 Pesos `draft::mtp.pre_fc_norm_embedding.weight` BF16 `[2048]` alinhados a 16 B.
 * @param out_emb_bf16 Saída normalizada do embedding BF16 `[L, 2048]` alinhada a 16 B.
 * @param x_hidden_bf16 Hidden HC de entrada BF16 `[L, 8192]` alinhado a 16 B.
 * @param w_norm_hid_bf16 Pesos `draft::mtp.pre_fc_norm_hidden.weight` BF16 `[8192]` alinhados a 16 B.
 * @param out_hid_bf16 Saída normalizada do hidden BF16 `[L, 8192]` alinhada a 16 B.
 * @param L Quantidade de tokens (`1 <= L <= 32`).
 * @param vocab Tamanho do vocabulário (`vocab > 0`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos/alinhamento inválidos ou código `hipError_t`.
 * @llmdoc Um lançamento com `2 * L` CTAs: metade para o embedding, metade para o estado oculto.
 */
extern "C" int mk_q4_draft_prologo_norm_bf16(
    const void* ids_ptr,
    int eh_i32,
    const uint16_t* embed_bf16,
    const uint16_t* w_norm_emb_bf16,
    uint16_t* out_emb_bf16,
    const uint16_t* x_hidden_bf16,
    const uint16_t* w_norm_hid_bf16,
    uint16_t* out_hid_bf16,
    int L,
    int vocab,
    void* stream_ptr
) {
    if (!ids_ptr || !embed_bf16 || !w_norm_emb_bf16 || !out_emb_bf16 ||
        !x_hidden_bf16 || !w_norm_hid_bf16 || !out_hid_bf16 ||
        L <= 0 || L > int(kMaxLDec) || vocab <= 0) {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(embed_bf16) | reinterpret_cast<uintptr_t>(w_norm_emb_bf16) |
          reinterpret_cast<uintptr_t>(out_emb_bf16) | reinterpret_cast<uintptr_t>(x_hidden_bf16) |
          reinterpret_cast<uintptr_t>(w_norm_hid_bf16) | reinterpret_cast<uintptr_t>(out_hid_bf16)) & 15u) != 0u) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_q4_draft_prologo_norm_bf16,
        dim3(2u * uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_ptr, uint32_t(eh_i32 != 0 ? 1u : 0u),
        embed_bf16, w_norm_emb_bf16, out_emb_bf16,
        x_hidden_bf16, w_norm_hid_bf16, out_hid_bf16,
        uint32_t(L), uint32_t(vocab)
    );
    return int(hipGetLastError());
}

// =================================================================================================
// PRESENCE PENALTY NATIVO EM GPU (HIP-Graph-safe, Bitmask 31 KB/vaga em L2, Occ=4, 0 spill)
// =================================================================================================

// @llmdoc Onda 3C-1 (Presence Penalty Sharded 8×): `Grid = (8, L, B)` (`256` CTAs em `B=8 L=4`, 1 por CU),
//         `Block = 256`, `Occ = 4`, 0 spill, `0 ds_bpermute`. Cada shard opera em faixa disjunta `[w_ini, w_fim)` de
//         `presenca_bits_u32`/`logits_bf16` (0 corridas, 0 atômicas) e atualiza sua fatia disjunta de `max_vals_blks`
//         com propagação NaN D-R32-1 (`max_k max_vals_blks[g,k] == max_global`, `0-ULP` bit-exato).
__global__ __launch_bounds__(256, 4) void kernel_q4_aplicar_presence_penalty_sharded_lote_bf16(
    uint16_t* __restrict__ logits_bf16,
    float* __restrict__ max_vals_blks,
    const uint32_t* __restrict__ presenca_bits_u32,
    const void* __restrict__ ids_spec_ptr,
    uint32_t ids_spec_eh_i64,
    const int32_t* __restrict__ slot_ids_i32,
    const float* __restrict__ pp_lote_f32,
    uint32_t B,
    uint32_t L,
    int32_t n_slots,
    uint32_t V,
    uint32_t v_words,
    uint32_t n_blks
) {
    const uint32_t s_id = blockIdx.x;
    const uint32_t l = blockIdx.y;
    const uint32_t b = blockIdx.z;
    if (s_id >= 8u || l >= L || b >= B) return;

    const int32_t slot = slot_ids_i32[b];
    if (slot < 0 || slot >= n_slots) return;

    const float pp = pp_lote_f32[b];
    if (pp == 0.0f) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t g = b * L + l;
    uint16_t* __restrict__ row_logits = logits_bf16 + uint64_t(g) * uint64_t(V);

    if (!isfinite(pp)) {
        if (s_id == 0u && tid == 0u) {
            row_logits[0] = 0x7FC0u;
            if (max_vals_blks != nullptr && n_blks > 0u) {
                max_vals_blks[uint64_t(g) * uint64_t(n_blks)] = NAN;
            }
        }
        return;
    }

    const uint32_t words_per_s = (v_words + 7u) >> 3;
    const uint32_t w_ini = s_id * words_per_s;
    const uint32_t w_fim = (w_ini < v_words) ? ((w_ini + words_per_s < v_words) ? (w_ini + words_per_s) : v_words) : w_ini;
    const uint32_t v_ini = (w_ini << 5 < V) ? (w_ini << 5) : V;
    const uint32_t v_fim = (w_fim << 5 < V) ? (w_fim << 5) : V;

    const uint32_t* __restrict__ bits_slot = presenca_bits_u32 + uint64_t(uint32_t(slot)) * uint64_t(v_words);
    for (uint32_t w = w_ini + tid; w < w_fim; w += 256u) {
        uint32_t mask = bits_slot[w];
        if (mask == 0u) continue;
        while (mask != 0u) {
            const uint32_t bit = uint32_t(__ffs(int(mask)) - 1);
            mask &= (mask - 1u);
            const uint32_t v = (w << 5) + bit;
            if (v < V) {
                const float z = bf16_para_f32(row_logits[v]);
                if (isfinite(z)) {
                    row_logits[v] = f32_para_bf16_rne(z - pp);
                }
            }
        }
    }

    if (tid == 0u && ids_spec_ptr != nullptr && l > 0u) {
        int32_t vistos_spec[16];
        uint32_t n_vistos_spec = 0u;
        const uint32_t l_lim = (l <= 16u) ? l : 16u;
        const int64_t* ids64 = reinterpret_cast<const int64_t*>(ids_spec_ptr);
        const int32_t* ids32 = reinterpret_cast<const int32_t*>(ids_spec_ptr);
        for (uint32_t j = 0u; j < l_lim; ++j) {
            const uint64_t idx_d = uint64_t(b) * uint64_t(L) + uint64_t(j + 1u);
            const int64_t dj64 = (ids_spec_eh_i64 != 0u) ? ids64[idx_d] : int64_t(ids32[idx_d]);
            if (dj64 < 0LL || dj64 >= int64_t(V)) continue;
            const int32_t dj = int32_t(dj64);
            const uint32_t uv = uint32_t(dj);
            if (uv < v_ini || uv >= v_fim) continue;
            if ((bits_slot[uv >> 5] & (1u << (uv & 31u))) != 0u) continue;
            bool dup = false;
            for (uint32_t p = 0u; p < n_vistos_spec; ++p) {
                if (vistos_spec[p] == dj) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            vistos_spec[n_vistos_spec++] = dj;
            const float z = bf16_para_f32(row_logits[uv]);
            if (isfinite(z)) {
                row_logits[uv] = f32_para_bf16_rne(z - pp);
            }
        }
    }

    if (max_vals_blks == nullptr || n_blks < 8u) return;
    __syncthreads();

    float mv_loc = -INFINITY;
    const uint32_t v_len = v_fim - v_ini;
    const uint16_t* slice_logits = row_logits + v_ini;
    {
        const uint32_t n_u4 = v_len >> 3;
        const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(slice_logits);
        for (uint32_t idx = tid; idx < n_u4; idx += 256u) {
            const uint4 p = row_u4[idx];
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.x & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.x >> 16)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.y & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.y >> 16)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.z & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.z >> 16)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.w & 0xFFFFu)));
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(uint16_t(p.w >> 16)));
        }
        const uint32_t tail_v = (n_u4 << 3) + tid;
        if (tail_v < v_len) {
            mv_loc = fmax_propagar_nan_f32(mv_loc, bf16_para_f32(slice_logits[tail_v]));
        }
    }

    __shared__ float s_max_w[4];
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    mv_loc = reduzir_max_wave64_prop_nan(mv_loc);
    if (lane == 0u) s_max_w[wave] = mv_loc;
    __syncthreads();

    const float mz = fmax_propagar_nan_f32(
        fmax_propagar_nan_f32(s_max_w[0], s_max_w[1]),
        fmax_propagar_nan_f32(s_max_w[2], s_max_w[3])
    );
    const uint32_t blk_ini = (s_id * n_blks) >> 3;
    const uint32_t blk_fim = ((s_id + 1u) * n_blks) >> 3;
    float* __restrict__ row_m = max_vals_blks + uint64_t(g) * uint64_t(n_blks);
    for (uint32_t k = blk_ini + tid; k < blk_fim; k += 256u) {
        row_m[k] = mz;
    }
}

// @llmdoc Marca no bitmask GPU `presenca_bits_u32 [n_slots, v_words]` os `aceitos_out_i32[b]` tokens aceitos em
//         `alvos_out_i32 [B, stride_alvos]` dentro do próprio Mega-Grafo (suportando Overlap Host-GPU com 0 H2D).
//         `Grid = 1`, `Block = 64`, `Occ = 4`, `0` LDS, `0` spill, `0 ds_bpermute`.
__global__ __launch_bounds__(64, 4) void kernel_q4_marcar_presenca_aceitos_lote(
    const int32_t* __restrict__ alvos_out_i32,
    const int32_t* __restrict__ aceitos_out_i32,
    const int32_t* __restrict__ slot_ids_i32,
    uint32_t* __restrict__ presenca_bits_u32,
    uint32_t B,
    uint32_t stride_alvos,
    uint32_t max_aceitos,
    int32_t n_slots,
    uint32_t V,
    uint32_t v_words
) {
    const uint32_t b = threadIdx.x;
    if (b >= B) return;
    const int32_t slot = slot_ids_i32[b];
    if (slot < 0 || slot >= n_slots) return;
    int32_t n_acc = aceitos_out_i32[b];
    if (n_acc <= 0) return;
    if (uint32_t(n_acc) > max_aceitos) n_acc = int32_t(max_aceitos);
    if (uint32_t(n_acc) > stride_alvos) n_acc = int32_t(stride_alvos);
    uint32_t* __restrict__ bits_slot = presenca_bits_u32 + uint64_t(uint32_t(slot)) * uint64_t(v_words);
    const int32_t* __restrict__ alvos_b = alvos_out_i32 + uint64_t(b) * uint64_t(stride_alvos);
    for (int32_t k = 0; k < n_acc; ++k) {
        const int32_t tok = alvos_b[k];
        if (tok >= 0 && uint32_t(tok) < V) {
            const uint32_t uv = uint32_t(tok);
            atomicOr(&bits_slot[uv >> 5], 1u << (uv & 31u));
        }
    }
}

/**
 * Aplica `presence_penalty` nativo em GPU (in-place em `logits_bf16` + recomputação exata de `max_vals_blks`)
 * para Mega-Grafo MTP3 (`L=4`) e DFlash2 (`L=T`), mantendo 100% compatibilidade com HIP Graph e `0` overhead
 * quando `pp_lote_f32[b] == 0.0f`.
 *
 * @param logits_bf16 Logits BF16 `[B * L, V]` modificados in-place antes do kernel de amostragem.
 * @param max_vals_blks Máximos FP32 `[B * L, n_blks]` atualizados quando alterado (`nullptr` no DFlash2).
 * @param presenca_bits_u32 Bitmask persistente `uint32 [n_slots, (V+31)/32]` de tokens gerados por vaga.
 * @param ids_spec_ptr Rascunhos especulativos `[B * L]` (`int64` em MTP3 Qwen4 ou `int32` em DFlash2; opcional).
 * @param ids_spec_eh_i64 Diferente de `0` para `int64_t*`, `0` para `int32_t*`.
 * @param slot_ids_i32 Índices físicos das vagas `int32 [B]` (`< 0` = dummy ignorada).
 * @param pp_lote_f32 Penalidades `presence_penalty` `float32 [B]` em `[-2.0, 2.0]` (`0.0` = no-op).
 * @param B Tamanho do bucket (`1 <= B <= 8`).
 * @param L Largura especulativa por vaga (`1 <= L <= 16`).
 * @param n_slots Capacidade total de vagas em `presenca_bits_u32`.
 * @param V Tamanho do vocabulário (`248320`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Reabilita Mega-Grafo `B=1..8` e DFlash2 com `presence_penalty != 0.0` preservando `Occ=4`, `0` spill,
 *         `0 ds_bpermute`, paridade RNE bit-exata para `±0.5/±1.0/±1.5/±2.0` e fail-loud D-R32-1.
 */
extern "C" int mk_q4_aplicar_presence_penalty_lote_bf16(
    uint16_t* logits_bf16,
    float* max_vals_blks,
    const uint32_t* presenca_bits_u32,
    const void* ids_spec_ptr,
    int ids_spec_eh_i64,
    const int32_t* slot_ids_i32,
    const float* pp_lote_f32,
    int B,
    int L,
    int n_slots,
    int V,
    void* stream_ptr
) {
    if (!logits_bf16 || !presenca_bits_u32 || !slot_ids_i32 || !pp_lote_f32 ||
        B <= 0 || B > int(kMaxBLote) || L <= 0 || L > 16 || n_slots <= 0 || V <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(logits_bf16) & 15u) != 0u || (V & 7) != 0) return -1;
    const uint32_t uV = uint32_t(V);
    const uint32_t v_words = (uV + 31u) >> 5;
    const uint32_t n_blks_cap = (uV + 511u) >> 9;
    const uint32_t n_blks = (n_blks_cap > 256u) ? 256u : ((n_blks_cap > 0u) ? n_blks_cap : 1u);
    if (uV < 4096u) return -1;
    hipLaunchKernelGGL(
        kernel_q4_aplicar_presence_penalty_sharded_lote_bf16,
        dim3(8u, uint32_t(L), uint32_t(B)), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        logits_bf16, max_vals_blks, presenca_bits_u32, ids_spec_ptr, uint32_t(ids_spec_eh_i64 != 0 ? 1u : 0u),
        slot_ids_i32, pp_lote_f32, uint32_t(B), uint32_t(L), int32_t(n_slots), uV, v_words, n_blks
    );
    return int(hipGetLastError());
}

/**
 * Atualiza o bitmask GPU `presenca_bits_u32` com os tokens aceitos no passo atual dentro do próprio Mega-Grafo.
 *
 * @param alvos_out_i32 Tokens aceitos/amostrados `int32 [B, stride_alvos]`.
 * @param aceitos_out_i32 Contagem de tokens aceitos por vaga `int32 [B]` (`0` em falha D-R32-1).
 * @param slot_ids_i32 Índices físicos das vagas `int32 [B]` (`< 0` = dummy ignorada).
 * @param presenca_bits_u32 Bitmask persistente `uint32 [n_slots, (V+31)/32]`.
 * @param B Tamanho do bucket (`1 <= B <= 8`).
 * @param stride_alvos Stride de `alvos_out_i32` por vaga (`4` em MTP3, `T` em DFlash2).
 * @param max_aceitos Limite superior de tokens aceitos por passo (`4` ou `T`).
 * @param n_slots Capacidade total de vagas em `presenca_bits_u32`.
 * @param V Tamanho do vocabulário (`248320`).
 * @param stream_ptr Ponteiro `hipStream_t` da stream ativa.
 * @return `0` (`hipSuccess`) em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Garante atualização atômica 100% GPU compatível com Overlap Host-GPU (`0` H2D por passo).
 */
extern "C" int mk_q4_marcar_presenca_aceitos_lote(
    const int32_t* alvos_out_i32,
    const int32_t* aceitos_out_i32,
    const int32_t* slot_ids_i32,
    uint32_t* presenca_bits_u32,
    int B,
    int stride_alvos,
    int max_aceitos,
    int n_slots,
    int V,
    void* stream_ptr
) {
    if (!alvos_out_i32 || !aceitos_out_i32 || !slot_ids_i32 || !presenca_bits_u32 ||
        B <= 0 || B > int(kMaxBLote) || stride_alvos <= 0 || max_aceitos <= 0 || n_slots <= 0 || V <= 0) {
        return -1;
    }
    const uint32_t uV = uint32_t(V);
    const uint32_t v_words = (uV + 31u) >> 5;
    hipLaunchKernelGGL(
        kernel_q4_marcar_presenca_aceitos_lote,
        dim3(1u), dim3(64u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        alvos_out_i32, aceitos_out_i32, slot_ids_i32, presenca_bits_u32,
        uint32_t(B), uint32_t(stride_alvos), uint32_t(max_aceitos), int32_t(n_slots), uV, v_words
    );
    return int(hipGetLastError());
}
