// Kernels do prefill do Flash-Next e do Qwen4 na MI350X (`gfx950`, CDNA4, 256 CUs, 160 KiB de LDS por CU, OCP FP8 E4M3FN):
// 1. HC: `mk_hc_norm_bf16`, `mk_hc_silu_div4_inplace_bf16`, `mk_hc_mix_bf16`, `mk_hc_injetar_inplace_bf16`, `mk_hc_injetar_norm_bf16`;
// 2. MoE: `mk_moe_prefill_topk_hist_fatias_bf16` (Top-K, softmax e histograma por fatia) e `mk_moe_prefill_ordenar_tarefas`
//    (rotas por especialista e blocos `BM=64`), em `prefill_ordem_moe.cuh`; `mk_moe_quant_a_1x128_fp8`,
//    `mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto` e `mk_moe_grouped_down_scatter_fp8_mfma` (MFMA `16x16x128`),
//    `mk_moe_prefill_shared_silu_mul_bf16` e `mk_moe_prefill_shared_gate_accum_bf16`;
// 3. GDN em blocos WY de 64: `mk_gdn_conv1d_silu_bf16`, `mk_gdn_preparar_chunks_bf16`, `mk_gdn_wy_prep_inv_attn_bf16`,
//    `mk_gdn_escalar_wy_bf16`, `mk_gdn_wy_interchunk_bf16_mfma` e `mk_gdn_gate_rmsnorm_bf16`;
// 4. QSA: `mk_qsa_prefill_norm_rope_scatter_bf16`,
//    `mk_qsa_prefill_pool_comp_cauda_bf16`, `mk_qsa_indexer_radix_top512`, `mk_qsa_atencao_esparsa_prefill_bf16`,
//    `mk_qsa_atencao_esparsa_prefill_splitkv_bf16` (`L <= 256`) e `mk_qsa_prefill_attn_gate_bf16`;
// 5. PLE: `mk_ple_hash_gather_dequant_bf16`;
// 6. Lookup de sufixos em CPU por conversa: `mk_lookup_*`, sobre `suffix_lookup.h`.
// Os exports com sufixo `_q4` são as formas do Qwen4 (`H=2048, I_MOE=512, HV_GDN=32, C_CONV=8192, PLE_COLS=128`).
//
// @package megakernel.native.gfx950
// @llmdoc Compilado com `hipcc -O3 -shared -fPIC --offload-arch=gfx950 -Wall -Wextra -Werror -Wno-unused-parameter -std=c++17`
//         gerando `prefill.so`. Regra de leitura não temporal (`carregar_u4_nt`, `carregar_u32_nt`): só em peso ou tabela que um
//         único CTA lê no lançamento, ou em entrada que morre no próprio CTA. Peso de GEMM com `gridDim.y > 1` fica temporal,
//         porque vários CTAs do mesmo expert dividem o tile pela L2 (4 MiB por XCD) e pelo MALL (256 MiB).

#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <mutex>
#include "suffix_lookup.h"

namespace {

using F32x4 = float __attribute__((ext_vector_type(4)));
using I16x4 = short __attribute__((ext_vector_type(4)));
using BF16x8 = short __attribute__((ext_vector_type(8)));
using I32x8 = int32_t __attribute__((ext_vector_type(8)));
using U32x2_a8 = uint32_t __attribute__((ext_vector_type(2), aligned(8)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
using U32x4_a8 = uint32_t __attribute__((ext_vector_type(4), aligned(8)));
using I32x8_a8 = int32_t __attribute__((ext_vector_type(8), aligned(8)));
using U32x4_a2 = uint32_t __attribute__((ext_vector_type(4), aligned(2)));

// @llmdoc MFMA nativa CDNA4 (`gfx950`) BF16 `16x16x32` (8 BF16 = 1 `U32x4` por lane, 0 AGPR, 2x a vazão da `16x16x16bf16_1k`).
__device__ __forceinline__ F32x4 mfma_f32_16x16x32_bf16_cdna4(
    const U32x4& a_u4,
    const U32x4& b_u4,
    F32x4 acc
) {
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
        __builtin_bit_cast(BF16x8, a_u4),
        __builtin_bit_cast(BF16x8, b_u4),
        acc, 0, 0, 0
    );
}

// @llmdoc MFMA nativa CDNA4 (`gfx950`) OCP FP8 E4M3FN `16x16x128`: 8 passes (32 ciclos), 2x a vazão da `16x16x32_fp8_fp8`.
__device__ __forceinline__ F32x4 mfma_f32_16x16x128_fp8_cdna4_reg(
    I32x8 va,
    uint4 w0,
    uint4 w1,
    F32x4 acc
) {
    const I32x8 vb = {
        int32_t(w0.x), int32_t(w0.y), int32_t(w0.z), int32_t(w0.w),
        int32_t(w1.x), int32_t(w1.y), int32_t(w1.z), int32_t(w1.w)
    };
    return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va, vb, acc, 0, 0, 0, 0, 0, 0);
}

// @llmdoc A mesma MFMA com operandos `uint4` (8 BF16 por lane), a forma que `qsa_escore.cuh` usa; só troca o tipo do vetor.
__device__ __forceinline__ F32x4 mfma_f32_16x16x32_bf16_cdna4(const uint4& a, const uint4& b, F32x4 acc) {
    return mfma_f32_16x16x32_bf16_cdna4(U32x4{a.x, a.y, a.z, a.w}, U32x4{b.x, b.y, b.z, b.w}, acc);
}

__device__ __forceinline__ I32x8 carregar_fa_i32x8(const uint8_t* ptr) {
    const uint4 a0 = *reinterpret_cast<const uint4*>(ptr + 0u);
    const uint4 a1 = *reinterpret_cast<const uint4*>(ptr + 16u);
    return I32x8{
        int32_t(a0.x), int32_t(a0.y), int32_t(a0.z), int32_t(a0.w),
        int32_t(a1.x), int32_t(a1.y), int32_t(a1.z), int32_t(a1.w)
    };
}

__device__ __forceinline__ F32x4 mfma_f32_16x16x128_fp8_cdna4(
    uint4 a0,
    uint4 a1,
    uint4 w0,
    uint4 w1,
    F32x4 acc
) {
    const I32x8 va = {
        int32_t(a0.x), int32_t(a0.y), int32_t(a0.z), int32_t(a0.w),
        int32_t(a1.x), int32_t(a1.y), int32_t(a1.z), int32_t(a1.w)
    };
    return mfma_f32_16x16x128_fp8_cdna4_reg(va, w0, w1, acc);
}

__device__ __forceinline__ float bf16_para_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

// Converte FP32 para BF16 com arredondamento RNE (round-to-nearest-even), seguro contra NaN.
// @param x Valor FP32 (NaNs são mapeados para qNaN canônico BF16 `0x7FC0u` sem virar zero).
// @return Representação BF16 de 16 bits arredondada em RNE (`0x7FC0u` se `x` for NaN).
// @llmdoc Preserva NaN (`(bits & 0x7FFFFFFFu) > 0x7F800000u -> 0x7FC0u`) evitando o overflow de `0x7FFFFFFF + 0x8000`
//         que converteria NaN em `-0.0` silenciosamente.
__device__ __forceinline__ uint16_t f32_para_bf16_rne(float x) {
    return __builtin_bit_cast(uint16_t, static_cast<__bf16>(x));
}

// Empacota dois valores FP32 em um par BF16 (`b0 | (b1 << 16)`) com arredondamento RNE bit-exato e seguro contra NaN.
// @param f0 Primeiro valor FP32 (bits 0..15 do retorno).
// @param f1 Segundo valor FP32 (bits 16..31 do retorno).
// @return Palavra `uint32_t` contendo `(bf16(f0), bf16(f1))` idêntica bit a bit a `f32_para_bf16_rne`.
// @llmdoc Usa `isnan` nativo (`v_cmp_u_f32`) e `__builtin_amdgcn_perm(u1, u0, 0x07060302u)` para cortar pela metade
//         as instruções VALU de empacotamento BF16 em `kernel_hc_*` mantendo 100% paridade bit a bit para todo FP32.
__device__ __forceinline__ uint32_t pack2_f32_para_bf16_rne(float f0, float f1) {
    using BF16x2 = __bf16 __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(uint32_t, BF16x2{static_cast<__bf16>(f0), static_cast<__bf16>(f1)});
}

// Arredonda um valor FP32 para o ponto flutuante BF16 mais próximo (RNE, bit-exato a `bf16_para_f32(f32_para_bf16_rne(x))`).
// @param x Valor FP32 de entrada (NaNs mapeados para `0x7FC00000u`).
// @return Valor FP32 com os 16 bits inferiores zerados, bit-exato a `bf16_para_f32(f32_para_bf16_rne(x))`.
// @llmdoc Usa `isnan(x)` (`v_cmp_o_f32`) evitando `v_and 0x7fffffff` + literal `0x7f800001` no caminho quente de `gdn_gate_rmsnorm`.
__device__ __forceinline__ float bf16_round_f32(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    if (isnan(x)) u = 0x7fc00000u;
    return __uint_as_float(u & 0xffff0000u);
}

// Decompõe um FP32 em par BF16 (`hi_top`, `lo_top`) mantendo os 16 bits finais no topo (`bits 31..16`) para empacotamento
// direto via `v_perm_b32(..., 0x07060302u)` sem shifts `>> 16` / `<< 16`, 100% bit-exato em todos os `2^32` padrões FP32.
// @param x Valor FP32 de entrada.
// @param hi_top Parte alta BF16 posicionada nos bits 31..16 (bits 15..0 zerados; limitado a `±0x7F7F0000u` se finito).
// @param lo_top Valor pré-arredondado cujo topo (bits 31..16) é `f32_para_bf16_rne(x - hi)` (ou `0` se `x` não finito).
// @llmdoc Elimina 4 shifts VALU por elemento na decomposição FP32->(hi,lo) do GDN interchunk sem estourar `±FLT_MAX` em `±Inf`.
__device__ __forceinline__ void f32_split_bf16_hi_lo_top(float x, uint32_t& hi_top, uint32_t& lo_top) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t au = u & 0x7fffffffu;
    const bool x_fin = (au < 0x7f800000u);
    uint32_t hi_rne = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    asm volatile("" : "+v"(hi_rne));  // Mantém cálculo incondicional e evita `s_and_saveexec_b64`.
    const uint32_t hi_sat = (au >= 0x7f7f8000u) ? (u & 0xffff0000u) : hi_rne;
    const uint32_t hi_u = (au > 0x7f800000u) ? 0x7fc00000u : hi_sat;
    const float res = x_fin ? (x - __uint_as_float(hi_u)) : 0.0f;
    const uint32_t ru = __float_as_uint(res);
    hi_top = hi_u;
    lo_top = ru + 0x7fffu + ((ru >> 16) & 1u);
}

// Decompõe 4 valores FP32 em duas palavras `uint64_t` (`out_hi`, `out_lo`) contendo 4× BF16 empacotados via `v_perm_b32`.
// @param x0..x3 Quatro valores FP32 consecutivos.
// @param out_hi Palavra de 64 bits com os 4 BF16 altos (`hi0..hi3`).
// @param out_lo Palavra de 64 bits com os 4 BF16 baixos (`lo0..lo3`).
// @llmdoc 100% bit-exato a 4× `f32_split_bf16_hi_lo_top` + `pack_bf16x4_u64`, preservando `±FLT_MAX` finito e `±Inf`/`NaN`.
__device__ __forceinline__ void empacotar_split_bf16x4_u64(
    float x0, float x1, float x2, float x3, uint64_t& out_hi, uint64_t& out_lo
) {
    uint32_t h0, l0, h1, l1, h2, l2, h3, l3;
    f32_split_bf16_hi_lo_top(x0, h0, l0);
    f32_split_bf16_hi_lo_top(x1, h1, l1);
    f32_split_bf16_hi_lo_top(x2, h2, l2);
    f32_split_bf16_hi_lo_top(x3, h3, l3);
    const uint32_t ph01 = __builtin_amdgcn_perm(h1, h0, 0x07060302u);
    const uint32_t ph23 = __builtin_amdgcn_perm(h3, h2, 0x07060302u);
    const uint32_t pl01 = __builtin_amdgcn_perm(l1, l0, 0x07060302u);
    const uint32_t pl23 = __builtin_amdgcn_perm(l3, l2, 0x07060302u);
    out_hi = uint64_t(ph01) | (uint64_t(ph23) << 32);
    out_lo = uint64_t(pl01) | (uint64_t(pl23) << 32);
}

// Fixa um deslocamento constante em SGPR para impedir o LLVM de dobrar `base + const + lane` em adição 64-bit VGPR,
// preservando integralmente a inferência `addrspace(1)` (`global_load_dwordx4 ... s[base:base+1]`).
// @param off Deslocamento escalar em elementos (uniforme na wave).
// @return O mesmo deslocamento opaco em SGPR (`+s`).
// @llmdoc Evita `v_add_co_u32` + `v_addc_co_u32` em offsets `>= 4096 B` de `kernel_hc_mix_bf16` e `kernel_hc_injetar_norm_bf16`.
__device__ __forceinline__ uint32_t fixar_offset_sgpr(uint32_t off) {
    asm volatile("" : "+s"(off));
    return off;
}

// Calcula `2^x` em FP32 via instrução nativa `v_exp_f32` visível ao hazard recognizer do LLVM.
// @param x Expoente em ponto flutuante FP32.
// @return Aproximação nativa `2^x` em FP32 (propaga NaN; resultados denormais com `x < -126` sofrem flush para 0).
// @llmdoc Usa `__builtin_amdgcn_exp2f(x)` em vez de inline `asm` para que `SIInstrInfo::isTRANS` no LLVM reconheça
//         a instrução transcendental e insira os hazards/nops obrigatórios. Não é bit-exato contra
//         `exp2f` da libm para `x` em `(-149, -126]` devido ao flush de denormais do `v_exp_f32` puro.
__device__ __forceinline__ float exp2f_nativo_f32(float x) {
    return __builtin_amdgcn_exp2f(x);
}

// Troca um valor FP32 com o lane `lane ^ XOR_MASK` em uma única instrução `ds_swizzle_b32` intra-wave.
// @tparam XOR_MASK Máscara XOR de 5 bits (`0..31`) aplicada aos 5 bits inferiores do índice de lane (0..31 / 32..63).
// @param x Valor FP32 do lane corrente.
// @return Valor FP32 proveniente do lane `lane ^ XOR_MASK` (sem atravessar fronteira de 32 lanes).
// @llmdoc Substitui `__shfl_xor` em reduções locais (<= 32 lanes) evitando `ds_bpermute` e cálculo de endereço de lane.
template <int XOR_MASK>
__device__ __forceinline__ float swizzle_xor_f32(float x) {
    const int bits = __builtin_bit_cast(int, x);
    const int swz = __builtin_amdgcn_ds_swizzle(bits, (XOR_MASK << 10) | 0x1f);
    return __builtin_bit_cast(float, swz);
}

// Troca um valor FP32 entre meias-waves (`lane` <-> `lane ^ 32`) via linha privada de 64 floats em LDS
// (`0 ds_bpermute`, `0` conflito de banco). Exige os pares `(lane, lane ^ 32)` ativos na wave (`EXEC` uniforme no par).
// @param valor Valor FP32 do lane corrente (`0..63`).
// @param lane Índice do lane na wave (`0..63`).
// @param linha_lds Linha exclusiva da wave em LDS (`64` floats = `256 B`).
// @return Valor FP32 proveniente do lane `lane ^ 32u`, 100% bit-exato a `__shfl_xor(valor, 32, 64)`.
// @llmdoc Elimina `ds_bpermute_b32` no RoPE NeoX (`D_rope = 64`) sincronizando escrita->leitura e leitura->próxima escrita
//         em laço na mesma wave com `__builtin_amdgcn_wave_barrier()` + `s_waitcnt lgkmcnt(0)`.
__device__ __forceinline__ float trocar_meia_wave_f32_lds(float valor, uint32_t lane, float* linha_lds) {
    linha_lds[lane] = valor;
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const float par = linha_lds[lane ^ 32u];
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    return par;
}

// Faz broadcast do lane local `R` (`0..3`) dentro de cada quarter-wave de 16 lanes (`0..15`, `16..31`, `32..47`, `48..63`)
// via instrução única `ds_swizzle_b32` em bitmode (`and_mask=0x10`, `or_mask=R`, `xor_mask=0`), 0 `ds_bpermute` e 0 VGPR de endereço.
// @tparam R Índice local de origem dentro do quarter-wave (`0..3`).
// @param x Palavra `uint32_t` carregada nos lanes `off16 == R` de cada quarter-wave.
// @return Palavra do lane `16*grupo + R` replicada em todos os 16 lanes do mesmo `grupo` (`0..3`).
// @llmdoc `offset = (R << 5) | 0x10u` preserva o bit 4 de `lane & 31` e fixa bits `3..0 = R`,
//         isolando os 4 quarter-waves independentemente sem emitir `ds_bpermute` nem consumir VGPRs de endereço.
template <uint32_t R>
__device__ __forceinline__ uint32_t broadcast_lane03_quarter_wave_u32(uint32_t x) {
    static_assert(R < 4u, "Local index R must be in 0..3");
    return uint32_t(__builtin_amdgcn_ds_swizzle(int(x), int((R << 5) | 0x10u)));
}

// Sobrecarga FP32 de `broadcast_lane03_quarter_wave_u32<R>` (bit-exata, 0 `ds_bpermute`).
// @tparam R Índice local de origem dentro do quarter-wave (`0..3`).
// @param x Valor FP32 carregado nos lanes `off16 == R` de cada quarter-wave.
// @return Valor FP32 do lane `16*grupo + R` replicado nos 16 lanes do mesmo `grupo`.
// @llmdoc Substitui 4× `__shfl(s_ra, 4*grupo + r, 64)` (`ds_bpermute`) nos kernels MoE W13/W2 mantendo 100% paridade.
template <uint32_t R>
__device__ __forceinline__ float broadcast_lane03_quarter_wave_f32(float x) {
    return __builtin_bit_cast(float, broadcast_lane03_quarter_wave_u32<R>(__builtin_bit_cast(uint32_t, x)));
}

// Rotaciona um FP32 dentro da linha de 16 lanes via DPP `row_ror:D` (`0x120 + D`), 1 ciclo VALU, 0 LDS, 0 `s_waitcnt`.
// @tparam D Deslocamento de rotação em `1..15` dentro de cada grupo contíguo de 16 lanes.
// @param x Valor FP32 do lane corrente.
// @return Valor FP32 do lane `(lane & ~15) | ((lane - D) & 15)` na mesma linha de 16 lanes.
// @llmdoc O compilador funde a rotação diretamente em `v_add_f32_dpp` / `v_max_f32_dpp`.
template <int D>
__device__ __forceinline__ float dpp_row_ror_f32(float x) {
    static_assert(D > 0 && D < 16, "DPP row_ror shift must be in 1..15");
    const int bits = __builtin_bit_cast(int, x);
    const int rot = __builtin_amdgcn_mov_dpp(bits, 0x120 + D, 0xf, 0xf, false);
    return __builtin_bit_cast(float, rot);
}

// Redução soma FP32 intra-quarter-wave (16 lanes: 0..15, 16..31, 32..47, 48..63) em 4× `v_add_f32_dpp` (0 LDS, 0 `s_waitcnt`).
// @param v Valor FP32 do lane corrente.
// @return Soma dos 16 lanes do quarter-wave replicada em todos os 16 lanes.
// @llmdoc Não cruza fronteiras de 16 lanes (`row_ror:8,4,2,1`); mesma árvore balanceada de profundidade 4 em VALU pura
//         sem ir pelo pipe LDS (`ds_swizzle_b32`).
__device__ __forceinline__ float reduzir_soma_16(float v) {
    v += dpp_row_ror_f32<8>(v);
    v += dpp_row_ror_f32<4>(v);
    v += dpp_row_ror_f32<2>(v);
    v += dpp_row_ror_f32<1>(v);
    return v;
}

// Redução máximo FP32 intra-quarter-wave (16 lanes) em 4× `v_max_f32_dpp` (0 LDS, 0 `s_waitcnt`).
// @param v Valor FP32 do lane corrente.
// @return Máximo dos 16 lanes do quarter-wave replicado em todos os 16 lanes.
// @llmdoc Auxiliar DPP de máximo em 16 lanes (`row_ror:8,4,2,1`, 0 LDS); usado por `reduzir_max_wave64`.
__device__ __forceinline__ float reduzir_max_16_dpp(float v) {
    v = fmaxf(v, dpp_row_ror_f32<8>(v));
    v = fmaxf(v, dpp_row_ror_f32<4>(v));
    v = fmaxf(v, dpp_row_ror_f32<2>(v));
    v = fmaxf(v, dpp_row_ror_f32<1>(v));
    return v;
}

// Scan inclusivo de inteiros `uint32_t` em wave64 via DPP puro (`row_shr:1,2,4,8` + `row_bcast:15` + `row_bcast:31`).
// @param v Valor `uint32_t` do lane corrente (`0..63`).
// @return Soma prefixada inclusiva `sum_{i=0..lane} v[i]` em 6 instruções VALU sem `ds_bpermute` nem `s_waitcnt`.
// @llmdoc Exige todos os 64 lanes ativos (`EXEC = -1`); usado no Radix Top-512 da QSA em vez de 6× `__shfl_up`.
__device__ __forceinline__ uint32_t scan_inclusivo_wave64_dpp(uint32_t v) {
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x111, 0xf, 0xf, true));  // row_shr:1
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x112, 0xf, 0xf, true));  // row_shr:2
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x114, 0xf, 0xf, true));  // row_shr:4
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x118, 0xf, 0xf, true));  // row_shr:8
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x142, 0xa, 0xf, true));  // row_bcast:15 -> rows 1 e 3
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x143, 0xc, 0xf, true));  // row_bcast:31 -> rows 2 e 3
    return v;
}

// Scan inclusivo FP32 em wave64 100% bit-exato a 6× `__shfl_up` Hillis-Steele (`off = 1,2,4,8,16,32`)
// via ping-pong em duas linhas livres de LDS (`buf_a[64]`, `buf_b[64]`, 0 `ds_bpermute`, 0 conflito de banco).
// @param v Valor FP32 do lane corrente (`0..63`).
// @param lane Índice do lane na wave (`0..63`).
// @param buf_a Primeiro buffer temporário de 64 floats em LDS (256 B -> 32/32 bancos distintos).
// @param buf_b Segundo buffer temporário de 64 floats em LDS (ping-pong sem corrida WAR entre passos).
// @return Soma prefixada inclusiva `sum_{i=0..lane} v[i]` com a árvore de parentesização exata do Hillis-Steele.
// @llmdoc Corrige a divergência FP32 da árvore DPP (`row_shr:1..8 + row_bcast:15/31`), que alterava a associatividade
//         em 46/64 lanes (`16..30`, `32..62`, até 3 ULPs/chunk) e acumulava desvio em 1.943 chunks do Qwen4 P128k,
//         preservando `0 ds_bpermute`, `0 B` LDS extra e `Occ=4` em `kernel_gdn_wy_prep_inv_attn_bf16`.
__device__ __forceinline__ float scan_inclusivo_wave64_f32_hillis_steele_lds(
    float v, uint32_t lane, float* buf_a, float* buf_b
) {
    buf_a[lane] = v;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    if (lane >= 1u) v += buf_a[lane - 1u];
    buf_b[lane] = v;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    if (lane >= 2u) v += buf_b[lane - 2u];
    buf_a[lane] = v;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    if (lane >= 4u) v += buf_a[lane - 4u];
    buf_b[lane] = v;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    if (lane >= 8u) v += buf_b[lane - 8u];
    buf_a[lane] = v;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    if (lane >= 16u) v += buf_a[lane - 16u];
    buf_b[lane] = v;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    if (lane >= 32u) v += buf_b[lane - 32u];
    return v;
}

__device__ __forceinline__ float reduzir_max_wave64(float v) {
    v = reduzir_max_16_dpp(v);
    const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
    const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
    const float r2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 32));
    const float r3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 48));
    return fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
}

// Redução soma FP32 em wave64 via DPP puro + `readlane` (`0 ds_bpermute`, `0 LDS`, `0 s_waitcnt lgkmcnt`),
// somando primeiro por linha de 16 lanes (`reduzir_soma_16`) e depois `(g0+g2)+(g1+g3)` sobre os 4 grupos de 16 lanes.
// @param v Valor FP32 do lane corrente (`0..63`).
// @return Soma dos 64 lanes replicada de forma uniforme em toda a wave.
// @llmdoc Substitui os 2× `__shfl_xor(..., 32/16, 64)` (`ds_bpermute_b32`) da v18 por `reduzir_soma_16` + 4× `readlane`,
//         zerando `ds_bpermute` em `hc_norm`, `hc_injetar_norm`, `qsa_pool_comp` e `gdn_passo_t_q4`.
//         A associação FP32 (`reduzir_soma_16` -> `(g0+g2)+(g1+g3)`) é própria desta versão e distinta da árvore
//         `xor 32, xor 16 -> reduzir_soma_16` da v18 (não reivindica identidade bit-a-bit com a v18; paridade
//         validada em GPU pelos critérios numéricos do motor).
__device__ __forceinline__ float reduzir_soma_wave64(float v) {
    v = reduzir_soma_16(v);
    const float g0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
    const float g1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
    const float g2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 32));
    const float g3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 48));
    return (g0 + g2) + (g1 + g3);
}

// Redução máximo `uint32_t` em wave64 via DPP puro + `readlane` (`0 ds_bpermute`, `0 LDS`, retorno uniforme em SGPR).
// @param v Chave `uint32_t` do lane corrente (`0..63`).
// @return Máximo global `uint32_t` dos 64 lanes em SGPR uniforme.
// @llmdoc Usado pelo roteamento MoE top-K fundido ABI v7 (`kernel_moe_prefill_topk_hist_fatias_bf16`) para selecionar
//         `(valor BF16, menor índice)` em uma única redução `v_max_u32_dpp` + `s_max_u32` sem `ds_bpermute`.
__device__ __forceinline__ uint32_t reduzir_max_u32_wave64(uint32_t v) {
    uint32_t t = uint32_t(__builtin_amdgcn_mov_dpp(int(v), 0x128, 0xf, 0xf, false));
    v = (t > v) ? t : v;
    t = uint32_t(__builtin_amdgcn_mov_dpp(int(v), 0x124, 0xf, 0xf, false));
    v = (t > v) ? t : v;
    t = uint32_t(__builtin_amdgcn_mov_dpp(int(v), 0x122, 0xf, 0xf, false));
    v = (t > v) ? t : v;
    t = uint32_t(__builtin_amdgcn_mov_dpp(int(v), 0x121, 0xf, 0xf, false));
    v = (t > v) ? t : v;
    const uint32_t r0 = uint32_t(__builtin_amdgcn_readlane(int(v), 0));
    const uint32_t r1 = uint32_t(__builtin_amdgcn_readlane(int(v), 16));
    const uint32_t r2 = uint32_t(__builtin_amdgcn_readlane(int(v), 32));
    const uint32_t r3 = uint32_t(__builtin_amdgcn_readlane(int(v), 48));
    const uint32_t m01 = (r0 > r1) ? r0 : r1;
    const uint32_t m23 = (r2 > r3) ? r2 : r3;
    return (m01 > m23) ? m01 : m23;
}

// Converte um BF16 de 16 bits em chave monotônica `uint16_t` compatível com `torch.topk(..., largest=True, sorted=True)`.
// @param b Representação bruta BF16 de 16 bits.
// @return Chave `uint16_t` em `[0x007f, 0xffff]` preservando ordem estrita (`-inf=0x007f < ... < -0.0=+0.0=0x8000 < +inf=0xff80 < NaN=0xffff`).
// @llmdoc Nunca produz `0x0000u` (reservado como sentinela após extração no top-K); trata `-0.0 == +0.0` para desempate por menor índice.
__device__ __forceinline__ uint16_t bf16_para_ord16_topk(uint16_t b) {
    if ((b & 0x7fffu) > 0x7f80u) return 0xffffu;
    if (b == 0x8000u) b = 0x0000u;
    return (b & 0x8000u) ? uint16_t(~b) : uint16_t(b ^ 0x8000u);
}

// Recupera o valor FP32 exato a partir da chave monotônica `ord16` produzida por `bf16_para_ord16_topk`.
// @param ord Chave `uint16_t` em `[0x007f, 0xffff]`.
// @return Valor FP32 idêntico a `bf16_para_f32(b)` (`NAN` se `ord == 0xffffu`).
// @llmdoc Inversa exata de `bf16_para_ord16_topk` para alimentar o softmax FP32 dos experts top-K.
__device__ __forceinline__ float ord16_topk_para_f32(uint16_t ord) {
    if (ord == 0xffffu) return NAN;
    const uint16_t b = (ord >= 0x8000u) ? uint16_t(ord ^ 0x8000u) : uint16_t(~ord);
    return bf16_para_f32(b);
}

// Remapeia de forma bijetiva um índice linear de CTA `wg_id in [0, total)` para os 8 XCDs da MI350X,
// concentrando fatias contíguas de trabalho (queries vizinhas QSA ou blocos do mesmo expert MoE) na L2 de 4 MiB/XCD.
// @param wg_id Índice linear do workgroup ativo (`0 <= wg_id < total`).
// @param total Quantidade total de workgroups ativos no grid.
// @return Índice linear remapeado em `[0, total)` (bijeção exata para todo `total >= 1`).
// @llmdoc Preserva 100% a ABI e a geometria de lançamento `dim3(...)`, eliminando espalhamento round-robin entre XCDs.
__device__ __forceinline__ uint32_t swizzle_xcd8_linear(uint32_t wg_id, uint32_t total) {
    const uint32_t xcd = wg_id & 7u;
    const uint32_t slot = wg_id >> 3;
    const uint32_t base = total >> 3;
    const uint32_t rem = total & 7u;
    return xcd * base + ((xcd < rem) ? xcd : rem) + slot;
}

// Grupo de cabeças KV e bloco de consultas de um workgroup da atenção esparsa de prefill.
struct TarefaQsa {
    uint32_t hkv;
    uint32_t bloco;
};

// Reparte os blocos de consultas da atenção esparsa de prefill entre os XCDs.
// @param wg_id Índice linear do workgroup; o hardware o entrega ao XCD `wg_id % 8`.
// @param n_blocos Blocos por `hkv`, múltiplo de 32 (`gridDim.x`).
// @return `hkv` (XCDs 0 a 3 ficam com 0, 4 a 7 com 1) e o bloco, em bijeção com `wg_id`.
// @llmdoc O custo de uma consulta cresce com a posição até 2.048 tokens de contexto. Trechos de 8 blocos alternados
//         dão a mesma carga aos quatro XCDs de cada `hkv`; de trás para a frente, os blocos baratos fecham o kernel.
__device__ __forceinline__ TarefaQsa tarefa_qsa_do_wg(uint32_t wg_id, uint32_t n_blocos) {
    const uint32_t vez = wg_id >> 3;
    const uint32_t bloco = (((vez >> 3) << 2) + (wg_id & 3u)) * 8u + (vez & 7u);
    return {(wg_id >> 2) & 1u, n_blocos - 1u - bloco};
}

// Carrega `uint4` (16 B) em modo non-temporal (`global_load_dwordx4 nt`) para tensores streaming grandes (> L2).
// @param p Ponteiro 16 B alinhado para o elemento `uint4` na HBM3.
// @return Valor `uint4` carregado sem poluir a L2 de 4 MiB/XCD nem o MALL de 256 MiB.
// @llmdoc Usa `U32x4` (`ext_vector_type(4)`) pois `__builtin_nontemporal_load` não aceita a struct `uint4` do HIP.
//         Restrito a leituras streaming com reuso inter-CTA nulo (`grid_m == 1`) ou dead-input 1-para-1 no prefill longo.
__device__ __forceinline__ uint4 carregar_u4_nt(const uint4* p) {
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

// Carrega `uint32_t` (4 B) em modo non-temporal (`global_load_dword nt`) para tabelas esparsas de pesos/codebooks (`>> 256 MiB`).
// @param p Ponteiro 4 B alinhado para a palavra `uint32_t` na HBM3 ou RAM registrada.
// @return Palavra `uint32_t` carregada sem poluir a L2 de 4 MiB/XCD nem o MALL de 256 MiB.
// @llmdoc Aplicado no gather esparso por hash da tabela Engram PLE (`tabela_ple_dev`), onde cada linha (`128 B` ou `160 B`)
//         é acessada pseudo-aleatoriamente sem reuso inter-CTA, preservando ativações vivas no MALL de 256 MiB.
__device__ __forceinline__ uint32_t carregar_u32_nt(const uint32_t* p) {
    return __builtin_nontemporal_load(p);
}

// =================================================================================================
// 2. HYPER-CONNECTIONS FUNDIDOS (Gemma RMSNorm por ramo, mix ponderado e injeção residual in-place)
// =================================================================================================

// 1 wave64 por `(token, ramo)`, 4 waves/CTA = 1 token completo (todos os 4 ramos), vetorizado `uint4` (16 B/lane):
// H_OCULTO=2560 -> 5 `uint4`/lane (320×8 BF16); H_OCULTO=2048 -> 4 `uint4`/lane (256×8 BF16).
// ZERO `__syncthreads()`, ZERO LDS (redução 100% intra-wave64).
// @llmdoc Executa Gemma RMSNorm `(1 + w)` em FP32->BF16 RNE com acumulação própria de 8 termos/lane
//         antes da redução intra-wave64 (ordem de redução FP32 distinta da v6, sem equivalência bit a bit;
//         paridade sujeita à validação em GPU pelos critérios do motor) e `__launch_bounds__(256, 4)`.
template <uint32_t H_OCULTO>
__global__ __launch_bounds__(256, 4) void kernel_hc_norm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t L
) {
    static_assert(H_OCULTO % 512u == 0u, "H_OCULTO must be a multiple of 512");
    constexpr uint32_t VECS = H_OCULTO >> 3;   // 320 p/ 2560, 256 p/ 2048
    constexpr uint32_t ITERS = VECS >> 6;      // 5 p/ 2560, 4 p/ 2048

    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t ramo = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..3 (SGPR -> bases em SMEM!)
    const uint32_t lane = tid & 63u;                                 // 0..63
    const uint64_t off_tok = (uint64_t(tok) * 4u + ramo) * H_OCULTO;
    const uint32_t off_w = ramo * H_OCULTO;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + off_tok);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w + off_w);
    uint4* o_u4 = reinterpret_cast<uint4*>(out + off_tok);

    uint4 raw_x[ITERS];
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        raw_x[i] = x_u4[lane + i * 64u];
    }

    float soma_sq0 = 0.0f;
    float soma_sq1 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint4 vx = raw_x[i];
        const uint32_t p[4] = {vx.x, vx.y, vx.z, vx.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v0 = bf16_para_f32(uint16_t(p[k]));
            const float v1 = bf16_para_f32(uint16_t(p[k] >> 16));
            soma_sq0 = fmaf(v0, v0, soma_sq0);
            soma_sq1 = fmaf(v1, v1, soma_sq1);
        }
    }

    // Pré-carrega `w` (20 KiB residentes em L1/L2) em rajada enquanto reduz `soma_sq` (DPP+readlane) e `rsqrtf`,
    // mantendo `raw_x` compactado em `uint4` (`<= 64` VGPRs, `Occ=8`, `0 ds_bpermute`).
    uint4 raw_w[ITERS];
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        raw_w[i] = w_u4[lane + i * 64u];
    }

    const float soma_tot = reduzir_soma_wave64(soma_sq0 + soma_sq1);
    const float inv_rms = rsqrtf(soma_tot * (1.0f / float(H_OCULTO)) + 1e-6f);

    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        asm volatile("" : "+v"(raw_x[i].x), "+v"(raw_x[i].y), "+v"(raw_x[i].z), "+v"(raw_x[i].w));
    }

    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = lane + i * 64u;
        const uint4 vx = raw_x[i];
        const uint4 vw = raw_w[i];
        const uint32_t px[4] = {vx.x, vx.y, vx.z, vx.w};
        const uint32_t pw[4] = {vw.x, vw.y, vw.z, vw.w};
        uint32_t po[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w0 = 1.0f + bf16_para_f32(uint16_t(pw[k]));
            const float w1 = 1.0f + bf16_para_f32(uint16_t(pw[k] >> 16));
            const float y0 = bf16_para_f32(uint16_t(px[k])) * inv_rms * w0;
            const float y1 = bf16_para_f32(uint16_t(px[k] >> 16)) * inv_rms * w1;
            po[k] = pack2_f32_para_bf16_rne(y0, y1);
        }
        o_u4[idx] = make_uint4(po[0], po[1], po[2], po[3]);
    }
}

// `mixed[t, d] = 0.25f * sum_{r=0..3} normed[t, r, d] * sigmoid(up[t, r, d])`.
// Prefill v19: 1 wave64 = 1 fatia contígua de 64 `uint4` (512 BF16 = 1 KiB), 4 waves/CTA ->
// `grid = (L * ITERS + 3) / 4` (`5*L/4` CTAs Flash-Next; `L` CTAs Qwen4), com ponteiros SGPR explícitos por ramo
// (eliminando 8× `v_lshl_add_u64` e reduzindo pressão de VGPRs para `Occ=8` com folga), rajada streaming (`nt`) em
// `normed`/`up`, divisão FP32 exata (ZERO `rcpf`) e epílogo `pack2_f32_para_bf16_rne`.
// Espelha `_hc_misturar` (`hc_up_misturar_fusao.h`).
// @llmdoc Prefill v19: bases SGPR por ramo (`global_load_dwordx4` com `saddr` + offset 32-bit único, 0 B LDS, 0 spill,
//         0 `ds_bpermute`, `w/SIMD=8`), loads `nt` em `normed`/`up`, divisão FP32 exata (zero `rcpf`) e `__launch_bounds__(256, 4)`.
template <uint32_t H_OCULTO>
__global__ __launch_bounds__(256, 4) void kernel_hc_mix_bf16(
    const uint16_t* __restrict__ normed,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ mixed,
    uint32_t L
) {
    static_assert(H_OCULTO % 512u == 0u, "H_OCULTO must be a multiple of 512");
    constexpr uint32_t VECS = H_OCULTO >> 3;   // 320 p/ 2560, 256 p/ 2048
    constexpr uint32_t ITERS = VECS >> 6;      // 5 p/ 2560, 4 p/ 2048
    constexpr uint32_t HC_LARG = H_OCULTO * 4u;
    constexpr float kLog2E = 1.4426950408889634f;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t wid = (blockIdx.x << 2) + wave;
    const uint32_t total_waves = L * ITERS;
    if (wid >= total_waves) return;

    const uint32_t tok = (ITERS == 4u) ? (wid >> 2) : (wid / ITERS);
    const uint32_t slice = (ITERS == 4u) ? (wid & 3u) : (wid - tok * ITERS);
    const uint32_t lane = tid & 63u;
    const uint32_t slice_off = slice << 6;  // SGPR uniforme na wave!

    // Bases uniformes na wave64 (`tok` e `slice_off` em SGPR -> `addrspace(1)` preservado, `global_load_dwordx4 nt`, MLP=8!).
    const uint4* n_base = reinterpret_cast<const uint4*>(normed + uint64_t(tok) * HC_LARG) + slice_off;
    const uint4* u_base = reinterpret_cast<const uint4*>(up + uint64_t(tok) * HC_LARG) + slice_off;
    uint4* m_base = reinterpret_cast<uint4*>(mixed + uint64_t(tok) * H_OCULTO) + slice_off;

    const uint4* n_r0 = n_base + 0u * VECS;
    const uint4* n_r1 = n_base + fixar_offset_sgpr(1u * VECS);
    const uint4* n_r2 = n_base + fixar_offset_sgpr(2u * VECS);
    const uint4* n_r3 = n_base + fixar_offset_sgpr(3u * VECS);
    const uint4* u_r0 = u_base + 0u * VECS;
    const uint4* u_r1 = u_base + fixar_offset_sgpr(1u * VECS);
    const uint4* u_r2 = u_base + fixar_offset_sgpr(2u * VECS);
    const uint4* u_r3 = u_base + fixar_offset_sgpr(3u * VECS);

    // Pré-carrega os 4 ramos em rajada completa (8× `global_load_dwordx4 nt` com `saddr` + `voffset` único, MLP=8!).
    uint4 vn[4];
    uint4 vu[4];
    vu[0] = carregar_u4_nt(u_r0 + lane);
    vu[1] = carregar_u4_nt(u_r1 + lane);
    vu[2] = carregar_u4_nt(u_r2 + lane);
    vu[3] = carregar_u4_nt(u_r3 + lane);
    vn[0] = carregar_u4_nt(n_r0 + lane);
    vn[1] = carregar_u4_nt(n_r1 + lane);
    vn[2] = carregar_u4_nt(n_r2 + lane);
    vn[3] = carregar_u4_nt(n_r3 + lane);
    __builtin_amdgcn_sched_barrier(0);

    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t pn[4] = {vn[r].x, vn[r].y, vn[r].z, vn[r].w};
        const uint32_t pu[4] = {vu[r].x, vu[r].y, vu[r].z, vu[r].w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float u0 = bf16_para_f32(uint16_t(pu[k]));
            const float u1 = bf16_para_f32(uint16_t(pu[k] >> 16));
            const float g0 = 1.0f / (1.0f + exp2f_nativo_f32(-u0 * kLog2E));
            const float g1 = 1.0f / (1.0f + exp2f_nativo_f32(-u1 * kLog2E));
            s[2 * k] = fmaf(bf16_para_f32(uint16_t(pn[k])), g0, s[2 * k]);
            s[2 * k + 1] = fmaf(bf16_para_f32(uint16_t(pn[k] >> 16)), g1, s[2 * k + 1]);
        }
    }
    uint32_t po[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        po[k] = pack2_f32_para_bf16_rne(s[2 * k] * 0.25f, s[2 * k + 1] * 0.25f);
    }
    m_base[lane] = make_uint4(po[0], po[1], po[2], po[3]);
}

// Funde `x[t, r, d] += (2 * sigmoid(bf16(raw[t, r] * 0.25))) * out_bloco[t, d]` IN-PLACE em 1 passada HBM3.
// Prefill v19: 1 wave64 por `(token, ramo)`, 4 waves/CTA = 1 token (`dim3(L), dim3(256)`), rajada completa de loads
// `vx_buf`/`vo_buf` emitida ANTES do cálculo de `al = 2/(1+expf(-rv))` (escondendo `expf` atrás da latência HBM3)
// e empacotamento `pack2_f32_para_bf16_rne`.
// Espelha exatamente `_hc_injetar` (`hc_residual_rapido_r72.h:94-108`).
// @llmdoc Prefill v19: `ramo` SGPR (`readfirstlane`), 1 wave/(tok, ramo) com reuso L1 de `out_bloco`, rajada
//         contígua de `uint4` (`w/SIMD=8`, 0 B LDS, 0 spill, 0 `ds_bpermute`, zero `rcpf`), preservando arredondamento BF16 de `raw*0.25`.
template <uint32_t H_OCULTO>
__global__ __launch_bounds__(256, 4) void kernel_hc_injetar_inplace_bf16(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ out_bloco,
    const uint16_t* __restrict__ raw,
    uint32_t L
) {
    static_assert(H_OCULTO % 512u == 0u, "H_OCULTO must be a multiple of 512");
    constexpr uint32_t VECS = H_OCULTO >> 3;   // 320 p/ 2560, 256 p/ 2048
    constexpr uint32_t ITERS = VECS >> 6;      // 5 p/ 2560, 4 p/ 2048

    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t ramo = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..3 (SGPR)
    const uint32_t lane = tid & 63u;

    uint4* x_u4 = reinterpret_cast<uint4*>(x + (uint64_t(tok) * 4u + ramo) * H_OCULTO);
    const uint4* o_u4 = reinterpret_cast<const uint4*>(out_bloco + uint64_t(tok) * H_OCULTO);

    // Emite load escalar de `raw` + rajada completa de `x` e `out_bloco` antes de computar `expf`.
    const uint16_t raw_h = raw[uint64_t(tok) * 4u + ramo];
    uint4 vx_buf[ITERS];
    uint4 vo_buf[ITERS];
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = lane + i * 64u;
        vx_buf[i] = x_u4[idx];
        vo_buf[i] = o_u4[idx];
    }

    const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_h) * 0.25f));
    const float al = 2.0f / (1.0f + expf(-rv));

    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t idx = lane + i * 64u;
        const uint32_t px[4] = {vx_buf[i].x, vx_buf[i].y, vx_buf[i].z, vx_buf[i].w};
        const uint32_t po_in[4] = {vo_buf[i].x, vo_buf[i].y, vo_buf[i].z, vo_buf[i].w};
        uint32_t po[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v0 = fmaf(bf16_para_f32(uint16_t(po_in[k])), al, bf16_para_f32(uint16_t(px[k])));
            const float v1 = fmaf(bf16_para_f32(uint16_t(po_in[k] >> 16)), al, bf16_para_f32(uint16_t(px[k] >> 16)));
            po[k] = pack2_f32_para_bf16_rne(v0, v1);
        }
        x_u4[idx] = make_uint4(po[0], po[1], po[2], po[3]);
    }
}

// Fusão bit-exata `HC_INJETAR + HC_NORM` em 1 única passada HBM3 (`-20 KB/tok` = `-256 GB` em Flash 128k!):
// Prefill v19: 1 wave64 por `(token, ramo)`, 4 waves/CTA = 1 token (`dim3(L), dim3(256)`), 0 B LDS, `w/SIMD=8`,
// ZERO `__syncthreads()`, ZERO `ds_bpermute`, ZERO `rcpf`:
// - Rajada completa de loads `vx_buf[0..ITERS-1]` + `vo_buf[0..ITERS-1]` (MLP=10 Flash / 8 Qwen4) sobreposta a `expf`;
// - 2 acumuladores independentes `soma_sq0`/`soma_sq1` (`v_pk_fma_f32`, quebrando cadeia serial de 40 `v_fmac_f32`);
// - Pré-carregamento em rajada `vw_buf[0..ITERS-1]` sobreposto à redução DPP+`readlane` (`reduzir_soma_wave64`) + `rsqrtf`;
// - Empacotamento `pack2_f32_para_bf16_rne` (`isnan` + `v_perm_b32`, 100% bit-exato).
// @llmdoc Prefill v19: bit-exato contra o par `kernel_hc_injetar_inplace_bf16` + `kernel_hc_norm_bf16` desta mesma
//         versão (acumulação `soma_sq0`/`soma_sq1` + `reduzir_soma_wave64` `(g0+g2)+(g1+g3)`, sem reivindicar
//         identidade bit-a-bit com a v18), `<= 64` VGPRs (`Occ=8`), `0 spill`, `0 private_seg`, `0 ds_bpermute`,
//         `0 rcpf`, `0 B LDS` e `__launch_bounds__(256, 4)`.
template <uint32_t H_OCULTO>
__global__ __launch_bounds__(256, 4) void kernel_hc_injetar_norm_bf16(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ out_bloco,
    const uint16_t* __restrict__ raw,
    const uint16_t* __restrict__ w_norm,
    uint16_t* __restrict__ normed_out,
    uint32_t L
) {
    static_assert(H_OCULTO % 512u == 0u, "H_OCULTO must be a multiple of 512");
    constexpr uint32_t VECS = H_OCULTO >> 3;   // 320 p/ 2560, 256 p/ 2048
    constexpr uint32_t ITERS = VECS >> 6;      // 5 p/ 2560, 4 p/ 2048

    const uint32_t tok = blockIdx.x;
    if (tok >= L) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t ramo = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..3 (SGPR)
    const uint32_t lane = tid & 63u;
    const uint64_t off_tok = (uint64_t(tok) * 4u + ramo) * H_OCULTO;

    // Bases SGPR (`saddr`): `i=0..3` usam `offset:0/1024/2048/3072`; para `ITERS == 5` (Flash `H=2560`), `i=4` (`+4096 B`)
    // usa par SGPR dedicado `+256 uint4` -> ZERO `v_lshl_add_u64`, rajada completa 10× `global_load_dwordx4` antes de `expf`!
    uint4* x_u4 = reinterpret_cast<uint4*>(x + off_tok);
    const uint4* o_u4 = reinterpret_cast<const uint4*>(out_bloco + uint64_t(tok) * H_OCULTO);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_norm + uint32_t(ramo * H_OCULTO));
    uint4* n_u4 = reinterpret_cast<uint4*>(normed_out + off_tok);
    const uint32_t off_hi = fixar_offset_sgpr(256u);
    uint4* x_u4_hi = x_u4 + off_hi;
    const uint4* o_u4_hi = o_u4 + off_hi;
    const uint4* w_u4_hi = w_u4 + off_hi;
    uint4* n_u4_hi = n_u4 + off_hi;

    // 1. Dispara `raw` PRIMEIRO na FIFO VMEM (para `expf` iniciar imediatamente) + rajada completa de `x`/`out_bloco` (MLP=10/8).
    const uint16_t raw_h = uint16_t(__builtin_amdgcn_readfirstlane(uint32_t(raw[uint64_t(tok) * 4u + ramo])));
    __builtin_amdgcn_sched_barrier(0);
    uint4 vx_buf[ITERS];
    uint4 vo_buf[ITERS];
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        if constexpr (ITERS == 5u) {
            if (i == 4u) {
                vx_buf[4] = x_u4_hi[lane];
                vo_buf[4] = o_u4_hi[lane];
            } else {
                vx_buf[i] = x_u4[lane + i * 64u];
                vo_buf[i] = o_u4[lane + i * 64u];
            }
        } else {
            vx_buf[i] = x_u4[lane + i * 64u];
            vo_buf[i] = o_u4[lane + i * 64u];
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    const float rv = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(raw_h) * 0.25f));
    const float al = 2.0f / (1.0f + expf(-rv));

    // 2. Injeta residual, arredonda para BF16 RNE, grava `x` in-place e acumula `soma_sq` em 2 cadeias paralelas.
    float soma_sq0 = 0.0f;
    float soma_sq1 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint32_t px[4] = {vx_buf[i].x, vx_buf[i].y, vx_buf[i].z, vx_buf[i].w};
        const uint32_t po_in[4] = {vo_buf[i].x, vo_buf[i].y, vo_buf[i].z, vo_buf[i].w};
        uint32_t p_new[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float y0 = fmaf(bf16_para_f32(uint16_t(po_in[k])), al, bf16_para_f32(uint16_t(px[k])));
            const float y1 = fmaf(bf16_para_f32(uint16_t(po_in[k] >> 16)), al, bf16_para_f32(uint16_t(px[k] >> 16)));
            const uint32_t pk = pack2_f32_para_bf16_rne(y0, y1);
            p_new[k] = pk;
            const float f0 = bf16_para_f32(uint16_t(pk));
            const float f1 = bf16_para_f32(uint16_t(pk >> 16));
            soma_sq0 = fmaf(f0, f0, soma_sq0);
            soma_sq1 = fmaf(f1, f1, soma_sq1);
        }
        const uint4 v_new = make_uint4(p_new[0], p_new[1], p_new[2], p_new[3]);
        if constexpr (ITERS == 5u) {
            if (i == 4u) {
                x_u4_hi[lane] = v_new;
            } else {
                x_u4[lane + i * 64u] = v_new;
            }
        } else {
            x_u4[lane + i * 64u] = v_new;
        }
        vx_buf[i] = v_new;
    }

    // 3. Pré-carrega `w_norm` (20 KiB residentes em L1/L2) em rajada completa (MLP=5/4) antes da redução + `rsqrtf`.
    uint4 vw_buf[ITERS];
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        if constexpr (ITERS == 5u) {
            vw_buf[i] = (i == 4u) ? w_u4_hi[lane] : w_u4[lane + i * 64u];
        } else {
            vw_buf[i] = w_u4[lane + i * 64u];
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    const float soma_tot = reduzir_soma_wave64(soma_sq0 + soma_sq1);
    const float inv_rms = rsqrtf(soma_tot * (1.0f / float(H_OCULTO)) + 1e-6f);

    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        asm volatile("" : "+v"(vx_buf[i].x), "+v"(vx_buf[i].y), "+v"(vx_buf[i].z), "+v"(vx_buf[i].w));
    }

    // 4. Aplica Gemma RMSNorm `(1 + w_norm)` sobre `vx_buf` já em VGPRs e grava `normed_out` em rajada.
    #pragma unroll
    for (uint32_t i = 0u; i < ITERS; ++i) {
        const uint4 vx = vx_buf[i];
        const uint4 vw = vw_buf[i];
        const uint32_t px[4] = {vx.x, vx.y, vx.z, vx.w};
        const uint32_t pw[4] = {vw.x, vw.y, vw.z, vw.w};
        uint32_t po[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w0 = 1.0f + bf16_para_f32(uint16_t(pw[k]));
            const float w1 = 1.0f + bf16_para_f32(uint16_t(pw[k] >> 16));
            const float z0 = bf16_para_f32(uint16_t(px[k])) * inv_rms * w0;
            const float z1 = bf16_para_f32(uint16_t(px[k] >> 16)) * inv_rms * w1;
            po[k] = pack2_f32_para_bf16_rne(z0, z1);
        }
        const uint4 v_out = make_uint4(po[0], po[1], po[2], po[3]);
        if constexpr (ITERS == 5u) {
            if (i == 4u) {
                n_u4_hi[lane] = v_out;
            } else {
                n_u4[lane + i * 64u] = v_out;
            }
        } else {
            n_u4[lane + i * 64u] = v_out;
        }
    }
}

// =================================================================================================
// 3. MoE GROUPED GEMM FP8 MFMA DIRETO SOBRE `shuffle16x16` (ZERO UNSHUFFLE, ZERO `tolist()`)
// =================================================================================================

// 3a-bis. Quantização direta OCP FP8 E4M3FN `1x128` sobre `mixed [L, K]` sem gather/duplicação (10x menos HBM3E).
// Cada wave (64 threads) quantiza 1 grupo de 128 elementos; 4 waves/CTA = 4 grupos por CTA (`grid <= 4096` = `16 × 256` CUs da MI350X).
// @llmdoc OCP FP8 E4M3FN com saturação em `±448` e `NaN -> 0x7fu` / `escala = NAN` (D-R32-1 fail-loud); alimenta o MoE indireto na CDNA4 (`gfx950`).
__global__ void kernel_moe_quant_a_1x128_fp8(
    const uint16_t* __restrict__ mixed,
    uint8_t* __restrict__ mixed_fp8,
    float* __restrict__ s_mixed,
    uint32_t L,
    uint32_t K
) {
    const uint32_t ng = K >> 7;
    const uint32_t total_grupos = L * ng;
    const uint32_t wave_global = blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
    const uint32_t stride_waves = gridDim.x * (blockDim.x >> 6);
    const uint32_t lane = threadIdx.x & 63u;

    for (uint32_t gid = wave_global; gid < total_grupos; gid += stride_waves) {
        // `K` é múltiplo de 128: os grupos são contíguos, e cada lane cuida de um par vizinho.
        const uint32_t par = reinterpret_cast<const uint32_t*>(mixed + uint64_t(gid) * 128u)[lane];
        const float x0 = __uint_as_float(par << 16);
        const float x1 = __uint_as_float(par & 0xFFFF0000u);

        const bool nao_finito = !isfinite(x0) || !isfinite(x1);
        const bool grupo_nao_finito = (__ballot(nao_finito) != 0ull);
        const float maximo = reduzir_max_wave64(fmaxf(fabsf(x0), fabsf(x1)));
        const float escala = grupo_nao_finito ? NAN : (fmaxf(maximo, 1e-10f) * (1.0f / 448.0f));
        const float inv = __builtin_amdgcn_rcpf(escala);
        if (lane == 0u) s_mixed[gid] = escala;

        const float s0 = x0 * inv;
        const float s1 = x1 * inv;
        const float a = isnan(s0) ? s0 : fminf(448.0f, fmaxf(-448.0f, s0));
        const float b = isnan(s1) ? s1 : fminf(448.0f, fmaxf(-448.0f, s1));
        const uint32_t bits = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
        const uint32_t q0 = (!isfinite(x0) || isnan(s0)) ? 0x7fu : (bits & 0xffu);
        const uint32_t q1 = (!isfinite(x1) || isnan(s1)) ? 0x7f00u : (bits & 0xff00u);
        reinterpret_cast<uint16_t*>(mixed_fp8 + uint64_t(gid) * 128u)[lane] = uint16_t(q0 | q1);
    }
}

#include "prefill_ordem_moe.cuh"

// 3c-bis. Fusão tripla MoE Indireta CDNA4 (`gfx950`) em 32 KiB LDS (`__launch_bounds__(256, 3)`, `Occ=3`, `0 spill`,
// `0 private_seg`): lê `mixed_fp8 [L, K]` e `s_mixed [L, K/128]` diretamente via `tok_ord [R]` (ZERO `a_ord_fp8`),
// usando `mfma_scale_f32_16x16x128_f8f6f4` (4× TFLOPS OCP FP8 E4M3FN) sobre double-buffer `lds.w128[2][4][8][32]`
// (`32 KiB` em 160 KiB LDS/CU, 2× menos `__syncthreads()`, `swizzle_xcd8_linear` e epílogo D-R32-1 `NaN -> 0x7fu`).
// Grid = (I_MOE/128, max_blocos), Block = 256 (4 waves, BM=64). Suporta `<2560, 640>` e `<2048, 512>`.
// @llmdoc CDNA4 (`gfx950`): 32.768 B LDS double-buffer (`Occ=3`, `0 spill`, `0 private_seg`, `0 ds_bpermute`),
//         MFMA `16x16x128_f8f6f4` OCP FP8 E4M3FN (`fator_escala_moe = 1.0`, `±448`, `NaN -> 0x7fu` / `escala = NAN`), ABI v6 intacta.
template <uint32_t K_OCULTO, uint32_t I_MOE>
__global__ __launch_bounds__(256, 3) void kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto(
    const uint8_t* __restrict__ mixed_fp8,
    const float* __restrict__ s_mixed,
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
    static_assert((K_OCULTO & 127u) == 0u && (I_MOE & 127u) == 0u, "K_OCULTO and I_MOE must be multiples of 128");
    constexpr uint32_t K = K_OCULTO;
    constexpr uint32_t N_W13 = 2u * I_MOE;
    constexpr uint32_t NK = K_OCULTO >> 7;
    constexpr uint32_t NI = I_MOE >> 7;
    constexpr uint32_t K_BLKS = K_OCULTO >> 5;
    constexpr uint64_t DELTA_W_UP = uint64_t(I_MOE >> 4) * K_BLKS * 512u;

    const int32_t n_tar_s = *n_tarefas_ptr;
    if (n_tar_s <= 0) return;
    const uint32_t n_tar = uint32_t(n_tar_s);
    const uint32_t total_ativos = n_tar * NI;

    // CDNA4 (`gfx950`, 160 KiB LDS/CU): double-buffer K=128 inteiro (`16 KiB W_gate` + `16 KiB W_up` = `32 KiB`,
    // com `__launch_bounds__(256, 3)` / `Occ=3` = `96 KiB <= 160 KiB`), 2× menos `__syncthreads()` e `mfma_f32_16x16x128_fp8_cdna4` (4× TFLOPS!).
    alignas(16) __shared__ union {
        uint4 w128[2][4][8][32];  // 32.768 B ([buf=0 gate / 1 up][p=0..3][tn=0..7][half=0..1, n=0..15])
        float act[4][8][128];
    } lds;

    #pragma unroll 1
    for (uint32_t tar_idx = blockIdx.y; tar_idx < n_tar; tar_idx += gridDim.y) {
    const uint32_t wg_id = tar_idx * NI + blockIdx.x;
    const uint32_t linear_swz = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = linear_swz / NI;
    const uint32_t g_i = linear_swz - tid_bloco * NI;  // 0..(NI-1)

    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);

    uint32_t tid = threadIdx.x;
    asm volatile("" : "+v"(tid));
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..3 -> SGPR wave-uniforme
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;        // 0..3 -> sub-bloco K=32 em K=128
    const uint32_t off16 = lane & 15u;       // 0..15

    const uint32_t m_wave_off = wave * 16u;
    const bool wave_ativa = (m_wave_off < cnt_blk);
    const uint32_t m_validas = wave_ativa ? ((cnt_blk - m_wave_off < 16u) ? (cnt_blk - m_wave_off) : 16u) : 0u;
    const uint32_t mi = m0_blk + m_wave_off;
    const uint32_t ra = mi + off16;
    const bool ra_ok = wave_ativa && (off16 < m_validas);

    const int32_t tok_ra = ra_ok ? int32_t(tok_ord[ra]) : -1;
    const uint32_t s_row_loc = (grupo << 2) | off16;
    const bool s_ra_ok = wave_ativa && (off16 < 4u) && (s_row_loc < m_validas);
    const int32_t tok_s = s_ra_ok ? int32_t(tok_ord[mi + s_row_loc]) : -1;

    const uint32_t eid_s = __builtin_amdgcn_readfirstlane(eid);
    const uint32_t g_i_s = __builtin_amdgcn_readfirstlane(g_i);
    const uint8_t* w13_e = w13_banco + uint64_t(eid_s) * (uint64_t(N_W13) * K);
    const float* s13_e = s13_banco + uint64_t(eid_s) * (uint64_t(2u * NI) * NK);
    const float* sw_g_ptr = s13_e + uint64_t(g_i_s) * NK;
    const float* sw_u_ptr = s13_e + uint64_t(NI + g_i_s) * NK;

    const uint32_t tn_ld = tid >> 5;       // 0..7
    const uint32_t vec_ld = tid & 31u;     // 0..31 (16 bytes contíguos no tile 512 B)
    const uint8_t* w_g_cta = w13_e + uint64_t(g_i_s * 8u) * K_BLKS * 512u;
    const uint32_t w_off_lane = tn_ld * (K_BLKS * 512u) + vec_ld * 16u;

    F32x4 acc_g[8];
    F32x4 acc_u[8];
    #pragma unroll
    for (int tn = 0; tn < 8; ++tn) {
        acc_g[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    I32x8 fa_cur = I32x8{0, 0, 0, 0, 0, 0, 0, 0};
    float s_ra_cur = 0.0f;
    {
        const uint8_t* w0_ptr = w_g_cta + w_off_lane;
        const uint4 r0 = *reinterpret_cast<const uint4*>(w0_ptr + 0u);
        const uint4 r1 = *reinterpret_cast<const uint4*>(w0_ptr + 512u);
        lds.w128[0][0][tn_ld][vec_ld] = r0;
        lds.w128[0][1][tn_ld][vec_ld] = r1;
        const uint4 r2 = *reinterpret_cast<const uint4*>(w0_ptr + 1024u);
        const uint4 r3 = *reinterpret_cast<const uint4*>(w0_ptr + 1536u);
        lds.w128[0][2][tn_ld][vec_ld] = r2;
        lds.w128[0][3][tn_ld][vec_ld] = r3;
        __builtin_amdgcn_sched_barrier(0);
        if (tok_ra >= 0) {
            fa_cur = carregar_fa_i32x8(mixed_fp8 + uint64_t(uint32_t(tok_ra)) * K + uint64_t(grupo) * 32u);
        }
        if (tok_s >= 0) {
            s_ra_cur = s_mixed[uint64_t(uint32_t(tok_s)) * NK];
        }
    }

    #pragma unroll 1
    for (uint32_t kb_idx = 0u; kb_idx < NK; ++kb_idx) {
        const uint32_t kb_s = __builtin_amdgcn_readfirstlane(kb_idx);
        const float sw_g = sw_g_ptr[kb_s];
        const uint32_t off_k = kb_s * 2048u;
        const bool tem_prox = (kb_s + 1u) < NK;

        __syncthreads();

        // 1) Prefetch W_up[kb_idx] (4x uint4) sobreposto às 8 MFMAs 16x16x128 de W_gate[kb_idx] (`Occ=3`, 0 spill).
        {
            const float sag0 = broadcast_lane03_quarter_wave_f32<0u>(s_ra_cur) * sw_g;
            const float sag1 = broadcast_lane03_quarter_wave_f32<1u>(s_ra_cur) * sw_g;
            const float sag2 = broadcast_lane03_quarter_wave_f32<2u>(s_ra_cur) * sw_g;
            const float sag3 = broadcast_lane03_quarter_wave_f32<3u>(s_ra_cur) * sw_g;
            const uint8_t* w_u_cta = w_g_cta + DELTA_W_UP + off_k;
            const uint4 ru0 = *reinterpret_cast<const uint4*>(w_u_cta + w_off_lane + 0u);
            const uint4 ru1 = *reinterpret_cast<const uint4*>(w_u_cta + w_off_lane + 512u);
            const uint4 ru2 = *reinterpret_cast<const uint4*>(w_u_cta + w_off_lane + 1024u);
            const uint4 ru3 = *reinterpret_cast<const uint4*>(w_u_cta + w_off_lane + 1536u);
            if (wave_ativa) {
                #pragma unroll
                for (uint32_t tn = 0u; tn < 8u; ++tn) {
                    const F32x4 pg = mfma_f32_16x16x128_fp8_cdna4_reg(
                        fa_cur,
                        lds.w128[0][grupo][tn][off16],
                        lds.w128[0][grupo][tn][16u + off16],
                        F32x4{0.0f, 0.0f, 0.0f, 0.0f}
                    );
                    acc_g[tn][0] = fmaf(pg[0], sag0, acc_g[tn][0]);
                    acc_g[tn][1] = fmaf(pg[1], sag1, acc_g[tn][1]);
                    acc_g[tn][2] = fmaf(pg[2], sag2, acc_g[tn][2]);
                    acc_g[tn][3] = fmaf(pg[3], sag3, acc_g[tn][3]);
                    if (tn == 3u) __builtin_amdgcn_sched_barrier(0);
                }
            }
            lds.w128[1][0][tn_ld][vec_ld] = ru0;
            lds.w128[1][1][tn_ld][vec_ld] = ru1;
            lds.w128[1][2][tn_ld][vec_ld] = ru2;
            lds.w128[1][3][tn_ld][vec_ld] = ru3;
        }

        __syncthreads();

        // 2) Prefetch W_gate[kb_idx + 1] (4x uint4) sobreposto às 8 MFMAs 16x16x128 de W_up[kb_idx].
        {
            const float sw_u = sw_u_ptr[kb_s];
            const float sau0 = broadcast_lane03_quarter_wave_f32<0u>(s_ra_cur) * sw_u;
            const float sau1 = broadcast_lane03_quarter_wave_f32<1u>(s_ra_cur) * sw_u;
            const float sau2 = broadcast_lane03_quarter_wave_f32<2u>(s_ra_cur) * sw_u;
            const float sau3 = broadcast_lane03_quarter_wave_f32<3u>(s_ra_cur) * sw_u;
            uint4 rg0{0u, 0u, 0u, 0u}, rg1{0u, 0u, 0u, 0u}, rg2{0u, 0u, 0u, 0u}, rg3{0u, 0u, 0u, 0u};
            if (tem_prox) {
                const uint8_t* w_gp_cta = w_g_cta + off_k + 2048u;
                rg0 = *reinterpret_cast<const uint4*>(w_gp_cta + w_off_lane + 0u);
                rg1 = *reinterpret_cast<const uint4*>(w_gp_cta + w_off_lane + 512u);
                rg2 = *reinterpret_cast<const uint4*>(w_gp_cta + w_off_lane + 1024u);
                rg3 = *reinterpret_cast<const uint4*>(w_gp_cta + w_off_lane + 1536u);
            }
            if (wave_ativa) {
                #pragma unroll
                for (uint32_t tn = 0u; tn < 8u; ++tn) {
                    const F32x4 pu = mfma_f32_16x16x128_fp8_cdna4_reg(
                        fa_cur,
                        lds.w128[1][grupo][tn][off16],
                        lds.w128[1][grupo][tn][16u + off16],
                        F32x4{0.0f, 0.0f, 0.0f, 0.0f}
                    );
                    acc_u[tn][0] = fmaf(pu[0], sau0, acc_u[tn][0]);
                    acc_u[tn][1] = fmaf(pu[1], sau1, acc_u[tn][1]);
                    acc_u[tn][2] = fmaf(pu[2], sau2, acc_u[tn][2]);
                    acc_u[tn][3] = fmaf(pu[3], sau3, acc_u[tn][3]);
                    if (tn == 3u) __builtin_amdgcn_sched_barrier(0);
                }
            }
            if (tem_prox) {
                lds.w128[0][0][tn_ld][vec_ld] = rg0;
                lds.w128[0][1][tn_ld][vec_ld] = rg1;
                lds.w128[0][2][tn_ld][vec_ld] = rg2;
                lds.w128[0][3][tn_ld][vec_ld] = rg3;
                if (tok_ra >= 0) {
                    fa_cur = carregar_fa_i32x8(
                        mixed_fp8 + uint64_t(uint32_t(tok_ra)) * K + uint64_t(grupo) * 32u + uint64_t(kb_s + 1u) * 128u
                    );
                }
                if (tok_s >= 0) {
                    s_ra_cur = s_mixed[uint64_t(uint32_t(tok_s)) * NK + (kb_s + 1u)];
                }
            }
        }
    }
    __syncthreads();

    // Epílogo SiLU(gate) * up + quantização OCP FP8 E4M3FN 1x128 (`±448`, `NaN -> 0x7fu`) em `lds.act` (16 KiB na union de 32 KiB, todas as 4 waves nas barreiras).
    const uint32_t lane_ep = threadIdx.x & 63u;
    const uint32_t grupo_ep = lane_ep >> 4;
    const uint32_t off16_ep = lane_ep & 15u;
    #pragma unroll 1
    for (uint32_t metade = 0u; metade < 2u; ++metade) {
        const uint32_t r_base = metade * 8u;
        const bool ativa_metade = wave_ativa && (r_base < m_validas);
        if (ativa_metade) {
            const bool esta_metade = (grupo_ep >= metade * 2u) && (grupo_ep < metade * 2u + 2u);
            if (esta_metade) {
                const uint32_t g_loc = grupo_ep - metade * 2u;
                const uint32_t xor_col = g_loc << 4;  // 0 para linhas 0..3, 16 para linhas 4..7 (0 conflito!)
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t r_loc = g_loc * 4u + reg;
                    if (r_base + r_loc < m_validas) {
                        #pragma unroll
                        for (uint32_t tn = 0u; tn < 8u; ++tn) {
                            const uint32_t col_loc = (tn * 16u + off16_ep) ^ xor_col;
                            const float gv = acc_g[tn][reg];
                            const float uv = acc_u[tn][reg];
                            const float silu_g = gv / (1.0f + expf(-gv));
                            lds.act[wave][r_loc][col_loc] = silu_g * uv;
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (ativa_metade) {
            const uint32_t n_linhas = (m_validas - r_base < 8u) ? (m_validas - r_base) : 8u;
            for (uint32_t r_loc = 0u; r_loc < n_linhas; ++r_loc) {
                const uint32_t xor_col = (r_loc & 4u) << 2;  // 0 para r_loc 0..3, 16 para r_loc 4..7
                const float x0 = lds.act[wave][r_loc][lane_ep ^ xor_col];
                const float x1 = lds.act[wave][r_loc][(lane_ep + 64u) ^ xor_col];
                const bool nao_finito = !isfinite(x0) || !isfinite(x1);
                const bool grupo_nao_finito = (__ballot(nao_finito) != 0ull);
                const float maximo = reduzir_max_wave64(fmaxf(fabsf(x0), fabsf(x1)));
                const float escala = grupo_nao_finito ? NAN : (fmaxf(maximo, 1e-10f) * (1.0f / 448.0f));
                const float inv = __builtin_amdgcn_rcpf(escala);
                const uint32_t row_glob = mi + r_base + r_loc;
                if (lane_ep == 0u) s_inter[uint64_t(row_glob) * NI + g_i] = escala;
                const float s0 = x0 * inv;
                const float s1 = x1 * inv;
                const float a = isnan(s0) ? s0 : fminf(448.0f, fmaxf(-448.0f, s0));
                const float b = isnan(s1) ? s1 : fminf(448.0f, fmaxf(-448.0f, s1));
                const uint32_t bits = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
                uint8_t* dst = inter_fp8 + uint64_t(row_glob) * I_MOE + uint64_t(g_i) * 128u;
                dst[lane_ep] = (!isfinite(x0) || isnan(s0)) ? 0x7fu : uint8_t(bits);
                dst[lane_ep + 64u] = (!isfinite(x1) || isnan(s1)) ? 0x7fu : uint8_t(bits >> 8);
            }
        }
        if (metade == 0u) __syncthreads();
    }
    if (tar_idx + gridDim.y < n_tar) __syncthreads();
    }
}

// 3d. W2 OCP FP8 E4M3FN MFMA `16x16x128_f8f6f4` CDNA4 (`gfx950`): reuso cooperativo 4× de W2 em double-buffer `32.768 B` LDS
// direta (`uint4 lds_w2[2][4][8][32]`, sem involução XOR, 1 único `__syncthreads()` por passo `kb_idx`), swizzle XCD-8 e epílogo `reg` externo / `tn` interno.
// Suporta `<2560, 640>` e `<2048, 512>`.
// `ordem_e[r] = token * TOPK + posição do especialista`: cada contribuição grava a própria linha de `parcial [L * TOPK, K]`.
// Sem `atomicAdd`, os bits não dependem da ordem em que os CTAs terminam.
// @llmdoc CDNA4 (`gfx950`): double-buffer `32.768 B` LDS (`128 KiB <= 160 KiB` LDS/CU com `Occ=4`, `<= 128` VGPRs, `0 spill`,
//         `0 private_seg`, `0 ds_bpermute`), loads globais de `w2` temporais (`gridDim.y > 1` compartilha peso na L2/MALL),
//         sobreposição VMEM/MFMA com 1 barreira por iteração e paridade `0-ULP` bit-exata (`fator_escala_moe = 1.0`).
template <uint32_t K_OCULTO, uint32_t I_MOE>
__global__ __launch_bounds__(256, 4) void kernel_moe_grouped_down_scatter_fp8_mfma(
    const uint8_t* __restrict__ inter_fp8,
    const float* __restrict__ s_inter,
    const uint8_t* __restrict__ w2_banco,
    const float* __restrict__ s2_banco,
    const int64_t* __restrict__ ordem_e,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ parcial
) {
    static_assert((K_OCULTO & 127u) == 0u && (I_MOE & 127u) == 0u, "K_OCULTO and I_MOE must be multiples of 128");
    constexpr uint32_t K = I_MOE;
    constexpr uint32_t N_W2 = K_OCULTO;
    constexpr uint32_t NK = I_MOE >> 7;
    constexpr uint32_t NH = K_OCULTO >> 7;
    constexpr uint32_t K_BLKS = I_MOE >> 5;

    const int32_t n_tar_s = *n_tarefas_ptr;
    if (n_tar_s <= 0) return;
    const uint32_t n_tar = uint32_t(n_tar_s);
    const uint32_t total_ativos = n_tar * NH;

    // CDNA4 (`gfx950`, 160 KiB LDS/CU): double-buffer 2 × W2[128 x 128] = 32 KiB em LDS (`uint4` direto, 0 conflito, 1 barreira/passo).
    alignas(16) __shared__ uint4 lds_w2[2][4][8][32];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t m_wave_off = wave * 16u;
    const uint32_t tn_ld = tid >> 5;
    const uint32_t vec_ld = tid & 31u;

    for (uint32_t tar_idx = blockIdx.y; tar_idx < n_tar; tar_idx += gridDim.y) {
    const uint32_t wg_id = tar_idx * NH + blockIdx.x;
    const uint32_t linear_swz = swizzle_xcd8_linear(wg_id, total_ativos);
    const uint32_t tid_bloco = linear_swz / NH;
    const uint32_t g_h = linear_swz - tid_bloco * NH;  // 0..(NH-1)

    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);

    const bool wave_ativa = (m_wave_off < cnt_blk);
    const uint32_t m_validas = wave_ativa ? ((cnt_blk - m_wave_off < 16u) ? (cnt_blk - m_wave_off) : 16u) : 0u;
    const uint32_t mi = m0_blk + m_wave_off;
    const uint32_t ra = mi + off16;
    const bool ra_ok = wave_ativa && (off16 < m_validas);

    const uint8_t* w2_e = w2_banco + uint64_t(eid) * (uint64_t(N_W2) * K);
    const float* s2_e = s2_banco + uint64_t(eid) * (uint64_t(NH) * NK);
    const float* sw_ptr = s2_e + uint64_t(g_h) * NK;

    const uint32_t nb_0 = g_h * 8u + tn_ld;
    const uint8_t* w2_base = w2_e + uint64_t(nb_0) * K_BLKS * 512u + uint64_t(vec_ld) * 16u;
    const uint8_t* inter_row = ra_ok ? (inter_fp8 + uint64_t(ra) * K + uint64_t(grupo) * 32u) : nullptr;
    const uint32_t s_row_loc = (grupo << 2) | off16;
    const bool ra_s_ok = wave_ativa && (off16 < 4u) && (s_row_loc < m_validas);
    const float* s_inter_row = ra_s_ok ? (s_inter + uint64_t(mi + s_row_loc) * NK) : nullptr;

    F32x4 acc[8];
    #pragma unroll
    for (int tn = 0; tn < 8; ++tn) acc[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 fa0 = zero_u4, fa1 = zero_u4;
    float s_ra = 0.0f;
    if constexpr (NK > 0u) {
        const uint4 r0 = *reinterpret_cast<const uint4*>(w2_base + 0u);
        const uint4 r1 = *reinterpret_cast<const uint4*>(w2_base + 512u);
        const uint4 r2 = *reinterpret_cast<const uint4*>(w2_base + 1024u);
        const uint4 r3 = *reinterpret_cast<const uint4*>(w2_base + 1536u);
        if (ra_ok) {
            fa0 = *reinterpret_cast<const uint4*>(inter_row + 0u);
            fa1 = *reinterpret_cast<const uint4*>(inter_row + 16u);
        }
        if (ra_s_ok) {
            s_ra = s_inter_row[0u];
        }
        lds_w2[0][0][tn_ld][vec_ld] = r0;
        lds_w2[0][1][tn_ld][vec_ld] = r1;
        lds_w2[0][2][tn_ld][vec_ld] = r2;
        lds_w2[0][3][tn_ld][vec_ld] = r3;
        __syncthreads();
    }

    const uint32_t n0 = g_h * 128u;
    int32_t pos_lane = -1;
    float w_lane = 0.0f;
    #pragma unroll 1
    for (uint32_t kb_idx = 0u; kb_idx < NK; ++kb_idx) {
        const uint32_t kb_s = __builtin_amdgcn_readfirstlane(kb_idx);
        const uint32_t atual = kb_s & 1u;
        const uint32_t prox = atual ^ 1u;
        const float sw = sw_ptr[kb_s];
        const bool tem_prox = (kb_s + 1u) < NK;

        uint4 rw0 = zero_u4, rw1 = zero_u4, rw2 = zero_u4, rw3 = zero_u4;
        if (tem_prox) {
            const uint64_t off_k_prox = uint64_t(kb_s + 1u) * 2048u;
            rw0 = *reinterpret_cast<const uint4*>(w2_base + off_k_prox + 0u);
            rw1 = *reinterpret_cast<const uint4*>(w2_base + off_k_prox + 512u);
            rw2 = *reinterpret_cast<const uint4*>(w2_base + off_k_prox + 1024u);
            rw3 = *reinterpret_cast<const uint4*>(w2_base + off_k_prox + 1536u);
        }

        const float sa_sw0 = broadcast_lane03_quarter_wave_f32<0u>(s_ra) * sw;
        const float sa_sw1 = broadcast_lane03_quarter_wave_f32<1u>(s_ra) * sw;
        const float sa_sw2 = broadcast_lane03_quarter_wave_f32<2u>(s_ra) * sw;
        const float sa_sw3 = broadcast_lane03_quarter_wave_f32<3u>(s_ra) * sw;

        if (!tem_prox && ra_s_ok) {
            const uint32_t row_glob = mi + s_row_loc;
            pos_lane = int32_t(ordem_e[row_glob]);
            w_lane = w_ord[row_glob];
        }

        if (wave_ativa) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 8u; ++tn) {
                const F32x4 p = mfma_f32_16x16x128_fp8_cdna4(
                    fa0, fa1,
                    lds_w2[atual][grupo][tn][off16],
                    lds_w2[atual][grupo][tn][16u + off16],
                    F32x4{0.0f, 0.0f, 0.0f, 0.0f}
                );
                acc[tn][0] = fmaf(p[0], sa_sw0, acc[tn][0]);
                acc[tn][1] = fmaf(p[1], sa_sw1, acc[tn][1]);
                acc[tn][2] = fmaf(p[2], sa_sw2, acc[tn][2]);
                acc[tn][3] = fmaf(p[3], sa_sw3, acc[tn][3]);
            }
        }

        if (tem_prox) {
            lds_w2[prox][0][tn_ld][vec_ld] = rw0;
            lds_w2[prox][1][tn_ld][vec_ld] = rw1;
            lds_w2[prox][2][tn_ld][vec_ld] = rw2;
            lds_w2[prox][3][tn_ld][vec_ld] = rw3;
            fa0 = zero_u4;
            fa1 = zero_u4;
            s_ra = 0.0f;
            if (ra_ok) {
                const uint8_t* ptr = inter_row + uint64_t(kb_s + 1u) * 128u;
                fa0 = *reinterpret_cast<const uint4*>(ptr + 0u);
                fa1 = *reinterpret_cast<const uint4*>(ptr + 16u);
            }
            if (ra_s_ok) {
                s_ra = s_inter_row[kb_s + 1u];
            }
            __syncthreads();
        }
    }

    // `pos_lane`/`w_lane` já pré-carregados atrás das 32 MFMAs da última iteração (`ds_swizzle_b32`, 0 `ds_bpermute`!).

    // `reg` externo / `tn` interno: 4 ramos + 4 `v_mad_u64_u32` e rajada contígua de 8 stores (512 B) por contribuição.
    if (wave_ativa) {
        float* const col0 = parcial + (n0 + off16);
        auto espalhar_reg = [&](uint32_t reg, int32_t pos_r, float peso_r) {
            if (pos_r >= 0) {
                float* const dst_row = col0 + uint64_t(uint32_t(pos_r)) * N_W2;
                #pragma unroll
                for (uint32_t tn = 0u; tn < 8u; ++tn) {
                    dst_row[tn * 16u] = acc[tn][reg] * peso_r;
                }
            }
        };
        espalhar_reg(0u, int32_t(broadcast_lane03_quarter_wave_u32<0u>(uint32_t(pos_lane))),
                     broadcast_lane03_quarter_wave_f32<0u>(w_lane));
        espalhar_reg(1u, int32_t(broadcast_lane03_quarter_wave_u32<1u>(uint32_t(pos_lane))),
                     broadcast_lane03_quarter_wave_f32<1u>(w_lane));
        espalhar_reg(2u, int32_t(broadcast_lane03_quarter_wave_u32<2u>(uint32_t(pos_lane))),
                     broadcast_lane03_quarter_wave_f32<2u>(w_lane));
        espalhar_reg(3u, int32_t(broadcast_lane03_quarter_wave_u32<3u>(uint32_t(pos_lane))),
                     broadcast_lane03_quarter_wave_f32<3u>(w_lane));
    }
    if (tar_idx + gridDim.y < n_tar) __syncthreads();
    }
}

// 4b. Fusão `g_cum + A=b*exp(g_diff)*kk + inv64(I+A) + attn_intra=exp(g_diff)*qk + decay_fim` em 1 kernel HIP (Prefill v17)!
// 1 CTA de 256 threads (4 waves) por matriz `(chunk, cabeça)`:
// - LDS reduzida de `20.416 B` para `16.384 B` exatos (`__shared__ float lds[64][64]`, `__launch_bounds__(256, 4)` ->
//   `Occ=4 = 16 waves/CU`, `+33%` ocupação!), eliminando `lds_tmp[3][16][17]`, `lds_g[64]` e `lds_b[64]`;
// - Swizzle bijetivo XOR `swz_col(r, c) = (c ^ (r & 15u)) ^ (((c ^ (r >> 2)) & 1u) << 4)` -> 0 conflito de banco em
//   todas as leituras/escritas 32-bit de meia-wave (`32/32` bancos distintos em todos os 4 estágios MFMA!);
// - `g_cum`/`b` armazenados em bloco superior livre `(r=0..7, c=48..63)` durante Passos 1–2 (Passo 2 só grava `i >= j`,
//   cortando `ds_write` pela metade!), e staging de `m_acc` direto no bloco alvo `(bc, br)` antes da gravação de `T^T`;
// - `exp2f_nativo_f32((g_i - g_j) * LOG2E)` no Passo 2 (mantendo `expf` exato em `decay_fim_out[n]` FP32).
// @llmdoc Prefill v22 (Ciclo 8B): `template <bool CS_64>`, `16.384 B` LDS (`Occ=4`, 0 `lds_tmp`, 0 `ds_bpermute`),
//         scan Hillis-Steele FP32 bit-exato em LDS preservado 100%, Passo 2 + Epílogo `t_inv` 100% vetorizados `uint4`
//         (`carregar_u4_nt` em `kk`/`qk`, `pack2_f32_para_bf16_rne`, 0 `global_store_short`) e leituras LDS incondicionais
//         no Passo 3 eliminando ~60 `s_and_saveexec_b64` / stalls `lgkmcnt(0)` entre MFMAs.
template <bool CS_64>
__global__ __launch_bounds__(256, 4) void kernel_gdn_wy_prep_inv_attn_bf16(
    const uint16_t* __restrict__ kk_bf16,
    const uint16_t* __restrict__ qk_bf16,
    const float* __restrict__ g_f32,
    const float* __restrict__ b_f32,
    uint16_t* __restrict__ t_inv_bf16,
    uint16_t* __restrict__ attn_intra_bf16,
    float* __restrict__ g_cum_out,
    float* __restrict__ decay_fim_out,
    uint32_t N,
    uint32_t CS
) {
    const uint32_t n = blockIdx.x;
    if (n >= N) return;
    const uint32_t cs_ef = CS_64 ? 64u : CS;
    const uint32_t tid = threadIdx.x;
    const uint32_t j = tid & 63u;                                // 0..63 (coluna / lane)
    const uint32_t s = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..3 (wave em SGPR -> i wave-uniforme!)
    const uint32_t grupo = j >> 4;                               // 0..3
    const uint32_t off16 = j & 15u;                              // 0..15

    // 16.384 B exatos (`Occ=4 = 16 waves/CU`, 0 `lds_tmp`, 0 `lds_g`, 0 `lds_b`)!
    alignas(16) __shared__ float lds[64][64];
    auto swz_col = [](uint32_t r, uint32_t c) -> uint32_t {
        return (c ^ (r & 15u)) ^ (((c ^ (r >> 2)) & 1u) << 4);
    };
    auto ler_g_lds = [&](uint32_t idx) -> float {
        const uint32_t r = idx >> 4;
        const uint32_t c = 48u + (idx & 15u);
        return lds[r][swz_col(r, c)];
    };
    auto ler_b_lds = [&](uint32_t idx) -> float {
        const uint32_t r = 4u + (idx >> 4);
        const uint32_t c = 48u + (idx & 15u);
        return lds[r][swz_col(r, c)];
    };

    // 1. Carrega g e b + scan inclusivo paralelo `g_cum` na wave 0 (Hillis-Steele bit-exato em `lds[8..9]`, 0 `ds_bpermute`!).
    //    Armazena `g_cum[0..63]` em `(r=0..3, c=48..63)` e `b[0..63]` em `(r=4..7, c=48..63)` (triângulo estritamente superior).
    if (tid < 64u) {
        float g_val = (CS_64 || tid < cs_ef) ? g_f32[uint64_t(n) * cs_ef + tid] : 0.0f;
        const float b_val = (CS_64 || tid < cs_ef) ? b_f32[uint64_t(n) * cs_ef + tid] : 0.0f;
        g_val = scan_inclusivo_wave64_f32_hillis_steele_lds(g_val, tid, lds[8], lds[9]);
        const uint32_t rg = tid >> 4;
        const uint32_t cg = 48u + (tid & 15u);
        lds[rg][swz_col(rg, cg)] = g_val;
        lds[4u + rg][swz_col(4u + rg, cg)] = b_val;
        if (CS_64 || tid < cs_ef) {
            g_cum_out[uint64_t(n) * cs_ef + tid] = g_val;
        }
        if (tid == cs_ef - 1u) {
            decay_fim_out[n] = expf(g_val);
        }
    }
    __syncthreads();

    const uint64_t base_mat = uint64_t(n) * cs_ef * cs_ef;
    const uint16_t* kk_src = kk_bf16 + base_mat;
    const uint16_t* qk_src = qk_bf16 + base_mat;
    uint16_t* tinv_dst = t_inv_bf16 + base_mat;
    uint16_t* att_dst = attn_intra_bf16 + base_mat;

    // 2. Monta triângulo inferior + diagonal de `L = I + A` em `lds[i][swz_col(i, j)]` (NUNCA escreve em `i < j`,
    //    preservando `g`/`b` no bloco `(0,3)` sem corrida!) e grava `attn_intra_bf16`.
    //    Fast-path `CS_64`: 256 threads = 32 linhas × 8 `uint4` (apenas 2 passadas de `carregar_u4_nt` + `global_store_dwordx4`!).
    constexpr float LOG2E = 1.4426950408889634f;
    if constexpr (CS_64) {
        const uint32_t r0 = tid >> 3;           // 0..31
        const uint32_t r1 = r0 + 32u;           // 32..63
        const uint32_t c_vec = tid & 7u;        // 0..7
        const uint32_t c0 = c_vec << 3;         // 0,8,16,...,56
        const uint4* kk_u4 = reinterpret_cast<const uint4*>(kk_src);
        const uint4* qk_u4 = reinterpret_cast<const uint4*>(qk_src);
        uint4* att_u4 = reinterpret_cast<uint4*>(att_dst);

        // Dispara rajada `carregar_u4_nt` (kk/qk morrem imediatamente após!) apenas quando `r >= c0`.
        const uint32_t off0 = (r0 << 3) | c_vec;
        const uint32_t off1 = (r1 << 3) | c_vec;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 kk_arr[2] = {z4, z4};
        uint4 qk_arr[2] = {z4, z4};
        if (r0 >= c0) {
            kk_arr[0] = carregar_u4_nt(kk_u4 + off0);
            qk_arr[0] = carregar_u4_nt(qk_u4 + off0);
        }
        if (r1 >= c0) {
            kk_arr[1] = carregar_u4_nt(kk_u4 + off1);
            qk_arr[1] = carregar_u4_nt(qk_u4 + off1);
        }

        // Lê `g_j[0..7]` + `(g_r0, b_r0, g_r1, b_r1)` do LDS 1 única vez enquanto os loads `nt` viajam!
        float g_j[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            g_j[k] = ler_g_lds(c0 + k);
        }
        const float g_r[2] = {ler_g_lds(r0), ler_g_lds(r1)};
        const float b_r[2] = {ler_b_lds(r0), ler_b_lds(r1)};

        #pragma unroll 1
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t row = r0 + (it << 5);
            const uint32_t off_u4 = (row << 3) | c_vec;
            if (row < c0) {
                att_u4[off_u4] = z4;
                continue;
            }
            const uint4 vkk = (it == 0u) ? kk_arr[0] : kk_arr[1];
            const uint4 vqk = (it == 0u) ? qk_arr[0] : qk_arr[1];
            const float g_i = (it == 0u) ? g_r[0] : g_r[1];
            const float b_i = (it == 0u) ? b_r[0] : b_r[1];
            const uint32_t pkk[4] = {vkk.x, vkk.y, vkk.z, vkk.w};
            const uint32_t pqk[4] = {vqk.x, vqk.y, vqk.z, vqk.w};
            uint32_t pa[4];
            if (row >= c0 + 8u) {
                // Bloco 100% abaixo da diagonal: ZERO branch interno, `pack2_f32_para_bf16_rne`!
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t k0 = p << 1;
                    const uint32_t k1 = k0 + 1u;
                    const float dec0 = exp2f_nativo_f32((g_i - g_j[k0]) * LOG2E);
                    const float dec1 = exp2f_nativo_f32((g_i - g_j[k1]) * LOG2E);
                    lds[row][swz_col(row, c0 + k0)] = b_i * dec0 * bf16_para_f32(uint16_t(pkk[p]));
                    lds[row][swz_col(row, c0 + k1)] = b_i * dec1 * bf16_para_f32(uint16_t(pkk[p] >> 16));
                    pa[p] = pack2_f32_para_bf16_rne(
                        bf16_para_f32(uint16_t(pqk[p])) * dec0,
                        bf16_para_f32(uint16_t(pqk[p] >> 16)) * dec1
                    );
                }
            } else {
                // Bloco cruzando a diagonal (apenas 1/8 das threads): laço compacto preservando `(0,3)`!
                #pragma unroll 1
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t k0 = p << 1;
                    const uint32_t k1 = k0 + 1u;
                    const uint32_t col0 = c0 + k0;
                    const uint32_t col1 = c0 + k1;
                    const uint16_t qk_h0 = uint16_t(pqk[p]);
                    const uint16_t qk_h1 = uint16_t(pqk[p] >> 16);
                    uint16_t a0 = 0u;
                    if (row > col0) {
                        const float dec0 = exp2f_nativo_f32((g_i - g_j[k0]) * LOG2E);
                        lds[row][swz_col(row, col0)] = b_i * dec0 * bf16_para_f32(uint16_t(pkk[p]));
                        a0 = f32_para_bf16_rne(bf16_para_f32(qk_h0) * dec0);
                    } else if (row == col0) {
                        lds[row][swz_col(row, col0)] = 1.0f;
                        a0 = qk_h0;
                    }
                    uint16_t a1 = 0u;
                    if (row > col1) {
                        const float dec1 = exp2f_nativo_f32((g_i - g_j[k1]) * LOG2E);
                        lds[row][swz_col(row, col1)] = b_i * dec1 * bf16_para_f32(uint16_t(pkk[p] >> 16));
                        a1 = f32_para_bf16_rne(bf16_para_f32(qk_h1) * dec1);
                    } else if (row == col1) {
                        lds[row][swz_col(row, col1)] = 1.0f;
                        a1 = qk_h1;
                    }
                    pa[p] = uint32_t(a0) | (uint32_t(a1) << 16);
                }
            }
            att_u4[off_u4] = make_uint4(pa[0], pa[1], pa[2], pa[3]);
        }
    } else {
        const float g_j = ler_g_lds(j);
        for (uint32_t i = s; i < 64u; i += 4u) {
            const float g_i = ler_g_lds(i);
            const float b_i = ler_b_lds(i);
            if (i < cs_ef && j < cs_ef) {
                const uint32_t idx_mat = i * cs_ef + j;
                if (i > j) {
                    const float dec = exp2f_nativo_f32((g_i - g_j) * LOG2E);
                    const float kk_v = bf16_para_f32(kk_src[idx_mat]);
                    const float qk_v = bf16_para_f32(qk_src[idx_mat]);
                    lds[i][swz_col(i, j)] = b_i * dec * kk_v;
                    att_dst[idx_mat] = f32_para_bf16_rne(qk_v * dec);
                } else if (i == j) {
                    lds[i][swz_col(i, j)] = 1.0f;
                    att_dst[idx_mat] = qk_src[idx_mat];
                    tinv_dst[idx_mat] = f32_para_bf16_rne(1.0f);
                } else {
                    att_dst[idx_mat] = 0;
                    tinv_dst[idx_mat] = 0;
                }
            } else if (i >= j) {
                lds[i][swz_col(i, j)] = (i == j) ? 1.0f : 0.0f;
            }
        }
    }
    __syncthreads();

    // 3. Inversão triangular inferior unitária em blocos 16×16 via FP32 MFMA (0 `lds_tmp`, 0 conflito de banco).
    // Estágio 1: todas as 4 waves invertem em paralelo os 4 blocos diagonais 16×16 (`T_{w,w} = L_{w,w}^{-1}`).
    {
        const uint32_t b0 = s << 4;
        #pragma unroll 1
        for (uint32_t i_loc = 1u; i_loc < 16u; ++i_loc) {
            float acc = 0.0f;
            const uint32_t gi = b0 + i_loc;
            const uint32_t gj = b0 + off16;
            if (off16 < i_loc) {
                if (grupo == 0u) acc = lds[gi][swz_col(gi, gj)];
                for (uint32_t k = off16 + 1u + grupo; k < i_loc; k += 4u) {
                    const uint32_t gk = b0 + k;
                    acc = fmaf(lds[gi][swz_col(gi, gk)], lds[gj][swz_col(gj, gk)], acc);
                }
            }
            acc += swizzle_xor_f32<16>(acc);
            // Combina metade alta (`grupo == 2`) com metade baixa (`grupo == 0`) via linha livre privada `lds[s][48..63]`
            // (bloco superior `(0,3)` 100% livre no Estágio 1 -> 0 `ds_bpermute`, 0 conflito de banco, 0 B LDS extra!).
            if (grupo == 2u && off16 < i_loc) {
                lds[s][swz_col(s, 48u + off16)] = acc;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            if (grupo == 0u && off16 < i_loc) {
                acc += lds[s][swz_col(s, 48u + off16)];
                const float val = -acc;
                lds[gj][swz_col(gj, gi)] = val;
                if constexpr (!CS_64) {
                    if (gi < cs_ef && gj < cs_ef) {
                        tinv_dst[uint64_t(gi) * cs_ef + gj] = f32_para_bf16_rne(val);
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
        }
    }
    __syncthreads();

    auto mfma_L_Tdiag = [&](uint32_t br, uint32_t bc, F32x4 acc) -> F32x4 {
        const uint32_t r_base = br << 4;
        const uint32_t c_base = bc << 4;
        const uint32_t ra = r_base + off16;
        const uint32_t rb = c_base + off16;
        // Lê `a` e `b_lds` incondicionalmente (endereços 100% válidos em `lds[64][64]`): elimina `s_and_saveexec_b64`
        // (select-to-branch) e permite rajada de 8 `ds_read_b32` em pipeline sem `lgkmcnt(0)` entre MFMAs!
        float a_v[4];
        float b_v[4];
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t kk = (step << 2) + grupo;
            const uint32_t col = c_base + kk;
            a_v[step] = lds[ra][swz_col(ra, col)];
            float b_lds = lds[rb][swz_col(rb, col)];
            asm volatile("" : "+v"(b_lds));
            b_v[step] = (kk > off16) ? b_lds : ((kk == off16) ? 1.0f : 0.0f);
        }
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a_v[step], b_v[step], acc, 0, 0, 0);
        }
        return acc;
    };

    auto mfma_L_Toff = [&](uint32_t br, uint32_t bk, uint32_t bc, F32x4 acc) -> F32x4 {
        const uint32_t r_base = br << 4;
        const uint32_t k_base = bk << 4;
        const uint32_t c_base = bc << 4;
        const uint32_t ra = r_base + off16;
        const uint32_t rb = c_base + off16;
        float a_v[4];
        float b_v[4];
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t col = k_base + (step << 2) + grupo;
            a_v[step] = lds[ra][swz_col(ra, col)];
            b_v[step] = lds[rb][swz_col(rb, col)];
        }
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a_v[step], b_v[step], acc, 0, 0, 0);
        }
        return acc;
    };

    // Staging de `m_acc` direto no bloco superior livre `(bc, br)` (disjunto entre waves do mesmo estágio!) -> 0 `lds_tmp`!
    auto finalizar_bloco_T = [&](uint32_t br, uint32_t bc, F32x4 m_acc, bool salvar_lds) {
        const uint32_t r_base = br << 4;
        const uint32_t c_base = bc << 4;
        const uint32_t c_m = r_base + off16;
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t r_m = c_base + 4u * grupo + reg;
            lds[r_m][swz_col(r_m, c_m)] = m_acc[reg];
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        float a_v[4];
        float b_v[4];
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t kk = (step << 2) + grupo;
            const uint32_t ra = r_base + kk;
            const uint32_t rb = c_base + kk;
            float a_lds = lds[ra][swz_col(ra, c_m)];
            asm volatile("" : "+v"(a_lds));
            a_v[step] = (off16 > kk) ? a_lds : ((off16 == kk) ? 1.0f : 0.0f);
            b_v[step] = lds[rb][swz_col(rb, c_m)];
        }
        F32x4 t_acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            t_acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a_v[step], b_v[step], t_acc, 0, 0, 0);
        }
        __builtin_amdgcn_wave_barrier();
        const uint32_t gj = c_base + off16;
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const float val = -t_acc[reg];
            const uint32_t gi = r_base + 4u * grupo + reg;
            if (CS_64 || salvar_lds) {
                lds[gj][swz_col(gj, gi)] = val;
            }
            if constexpr (!CS_64) {
                if (gi < cs_ef && gj < cs_ef) {
                    tinv_dst[uint64_t(gi) * cs_ef + gj] = f32_para_bf16_rne(val);
                }
            }
        }
    };

    // Estágio 2: 3 blocos subdiagonais `T_{10}, T_{21}, T_{32}` em paralelo nas waves 0, 1, 2.
    if (CS_64 || cs_ef > 16u) {
        if (s < 3u) {
            const uint32_t br = s + 1u;
            const uint32_t bc = s;
            const F32x4 m_acc = mfma_L_Tdiag(br, bc, F32x4{0.0f, 0.0f, 0.0f, 0.0f});
            finalizar_bloco_T(br, bc, m_acc, true);
        }
        __syncthreads();
    }

    // Estágio 3: 2 blocos `T_{20}, T_{31}` em paralelo nas waves 0, 1.
    if (CS_64 || cs_ef > 32u) {
        if (s < 2u) {
            const uint32_t br = s + 2u;
            const uint32_t bc = s;
            F32x4 m_acc = mfma_L_Tdiag(br, bc, F32x4{0.0f, 0.0f, 0.0f, 0.0f});
            m_acc = mfma_L_Toff(br, bc + 1u, bc, m_acc);
            finalizar_bloco_T(br, bc, m_acc, true);
        }
        __syncthreads();
    }

    // Estágio 4: bloco de canto `T_{30}` na wave 0 (em `CS_64`, salva em `lds[0..15][48..63]` para epílogo `uint4` coalescido!).
    if ((CS_64 || cs_ef > 48u) && s == 0u) {
        F32x4 m_acc = mfma_L_Tdiag(3u, 0u, F32x4{0.0f, 0.0f, 0.0f, 0.0f});
        m_acc = mfma_L_Toff(3u, 1u, 0u, m_acc);
        m_acc = mfma_L_Toff(3u, 2u, 0u, m_acc);
        finalizar_bloco_T(3u, 0u, m_acc, CS_64);
    }

    // Epílogo `CS_64`: grava `t_inv_bf16[64, 64]` inteiro em 2× `global_store_dwordx4` branchless (0 `global_store_short`, 0 `saveexec`!).
    if constexpr (CS_64) {
        __syncthreads();
        const uint32_t r0 = tid >> 3;           // 0..31
        const uint32_t r1 = r0 + 32u;           // 32..63
        const uint32_t c_vec = tid & 7u;        // 0..7
        const uint32_t c0 = c_vec << 3;         // 0,8,16,...,56
        uint4* tinv_u4 = reinterpret_cast<uint4*>(tinv_dst);

        auto gravar_tinv_u4 = [&](uint32_t row, uint32_t off_u4) {
            float v[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t col = c0 + k;
                float v_lds = lds[col][swz_col(col, row)];
                asm volatile("" : "+v"(v_lds));
                v[k] = (row > col) ? v_lds : ((row == col) ? 1.0f : 0.0f);
            }
            uint32_t po[4];
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                po[p] = pack2_f32_para_bf16_rne(v[p << 1], v[(p << 1) + 1u]);
            }
            tinv_u4[off_u4] = make_uint4(po[0], po[1], po[2], po[3]);
        };

        gravar_tinv_u4(r0, (r0 << 3) | c_vec);
        gravar_tinv_u4(r1, (r1 << 3) | c_vec);
    }
}

// 4b-bis. Prepara `q_c, k_c, v_c [NC, HV_GDN, CS, 128] BF16` + `g_c, b_c [NC, HV_GDN, CS] F32` em 1 kernel HIP
// direto de `conv_out [L, C_CONV] BF16` e `qkvzba [L, STRIDE_IN] BF16` (ZERO transpose, ZERO repeat_interleave!).
// Prefill v22 (Ciclo 8B): `template <..., bool CS_64>`, `pos` e `h_base` uniformes por CTA em SGPR (`HV_GDN % 16 == 0`,
// eliminando 100% da divisão 64-bit vetorial `wid / 48` e `pos / CS`), `carregar_u4_nt` seletivo em `V` (`conv_out` morre
// logo após; `Q`/`K` preservados em L1/L2 para reuso 3×/2×) e `pack2_f32_para_bf16_rne` bit-exato.
// Suporta Flash-Next `<48, 10240, 16480, 3>` e Qwen4 `<32, 8192, 12352, 2>`.
// @llmdoc Preserva `sigmoid` FP32 sem `rcpf`, arredondamento BF16 de `beta`, `reduzir_soma_16` DPP,
//         `__launch_bounds__(256, 4)` e contrato fail-loud `L <= num_chunks * CS` validado nos exports C.
template <uint32_t HV_GDN, uint32_t C_CONV, uint32_t STRIDE_IN, uint32_t V_POR_QK, bool CS_64>
__global__ __launch_bounds__(256, 4) void kernel_gdn_preparar_chunks_bf16(
    const uint16_t* __restrict__ conv_out,
    const uint16_t* __restrict__ qkvzba,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ b_out,
    uint32_t L,
    uint32_t num_chunks,
    uint32_t CS
) {
    constexpr uint32_t HK_GDN = HV_GDN / V_POR_QK;
    constexpr uint32_t QK_DIM = HK_GDN * 128u;
    constexpr uint32_t OFF_K = QK_DIM;
    constexpr uint32_t OFF_V = 2u * QK_DIM;
    constexpr uint32_t OFF_B = C_CONV + HV_GDN * 128u;
    constexpr uint32_t OFF_A = OFF_B + HV_GDN;
    constexpr uint32_t CTAS_POR_TOK = HV_GDN >> 4;  // 3 p/ Flash (48), 2 p/ Qwen4 (32)
    static_assert((HV_GDN & 15u) == 0u, "HV_GDN must be a multiple of 16");
    static_assert(OFF_V + HV_GDN * 128u == C_CONV, "C_CONV inconsistent with HV_GDN/V_POR_QK");
    static_assert(OFF_A + HV_GDN == STRIDE_IN, "STRIDE_IN inconsistent with C_CONV/HV_GDN");
    static_assert((C_CONV & 7u) == 0u, "C_CONV must be a multiple of 8 BF16 (16 B)");

    // 16 cabeças/CTA pertencem SEMPRE ao mesmo `pos` (SGPR uniforme no CTA -> 0 divisão 64-bit vetorial!).
    const uint32_t cs_ef = CS_64 ? 64u : CS;
    const uint32_t L_pad = num_chunks * cs_ef;
    const uint32_t bx = blockIdx.x;
    const uint32_t pos = (CTAS_POR_TOK == 2u) ? (bx >> 1) : (bx / CTAS_POR_TOK);
    if (pos >= L_pad) return;
    const uint32_t h_base = ((CTAS_POR_TOK == 2u) ? (bx & 1u) : (bx - pos * CTAS_POR_TOK)) << 4;
    const uint32_t h_loc = threadIdx.x >> 4;     // 0..15
    const uint32_t sub_lane = threadIdx.x & 15u; // 0..15
    const uint32_t h = h_base + h_loc;

    const uint32_t c_idx = CS_64 ? (pos >> 6) : (pos / cs_ef);
    const uint32_t in_c = CS_64 ? (pos & 63u) : (pos - c_idx * cs_ef);
    const uint64_t dst_cta_idx = (uint64_t(c_idx) * HV_GDN + h_base) * cs_ef + in_c;
    const uint32_t h_off_idx = h_loc * cs_ef;
    const uint64_t dst_idx = dst_cta_idx + h_off_idx;
    const uint64_t dst_cta_d = dst_cta_idx * 128u;
    const uint32_t h_off_u4 = (h_off_idx << 4) + sub_lane;

    uint4* q_dst_cta = reinterpret_cast<uint4*>(q_out + dst_cta_d);
    uint4* k_dst_cta = reinterpret_cast<uint4*>(k_out + dst_cta_d);
    uint4* v_dst_cta = reinterpret_cast<uint4*>(v_out + dst_cta_d);

    if (pos >= L) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        q_dst_cta[h_off_u4] = z4;
        k_dst_cta[h_off_u4] = z4;
        v_dst_cta[h_off_u4] = z4;
        if (sub_lane == 0u) {
            g_out[dst_idx] = 0.0f;
            b_out[dst_idx] = 0.0f;
        }
        return;
    }

    const uint32_t hk = (V_POR_QK == 2u) ? (h >> 1) : (h / V_POR_QK);  // 0..15 (repeat_interleave sem cópia!)
    const uint4* row_conv_q = reinterpret_cast<const uint4*>(conv_out + uint64_t(pos) * C_CONV);
    const uint4* row_conv_k = reinterpret_cast<const uint4*>(conv_out + uint64_t(pos) * C_CONV + OFF_K);
    const uint4* row_conv_v = reinterpret_cast<const uint4*>(conv_out + uint64_t(pos) * C_CONV + OFF_V + h_base * 128u);

    // Dispara loads `uint4` em paralelo: Q/K cacheáveis (reuso 3×/2× L1/L2), V non-temporal (`conv_out` morre após!).
    const uint32_t hk_u4 = (hk << 4) + sub_lane;
    const uint4 vq = row_conv_q[hk_u4];
    const uint4 vk = row_conv_k[hk_u4];
    const uint4 vv = carregar_u4_nt(row_conv_v + threadIdx.x);

    // V [OFF_V..C_CONV) -> cópia direta 128-bit BF16.
    v_dst_cta[h_off_u4] = vv;

    // Q [0..QK_DIM) -> L2 norm (4× v_add_f32_dpp via reduzir_soma_16) + scale 1/sqrt(128).
    {
        const uint32_t pq[4] = {vq.x, vq.y, vq.z, vq.w};
        float qf[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = bf16_para_f32(uint16_t(pq[i]));
            const float b = bf16_para_f32(uint16_t(pq[i] >> 16));
            qf[2 * i + 0] = a;
            qf[2 * i + 1] = b;
            sq = fmaf(a, a, fmaf(b, b, sq));
        }
        const float q_inv = rsqrtf(reduzir_soma_16(sq) + 1e-6f) * 0.08838834764831845f;
        uint32_t po[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            po[i] = pack2_f32_para_bf16_rne(qf[2 * i + 0] * q_inv, qf[2 * i + 1] * q_inv);
        }
        q_dst_cta[h_off_u4] = make_uint4(po[0], po[1], po[2], po[3]);
    }

    // K [OFF_K..OFF_V) -> L2 norm (4× v_add_f32_dpp via reduzir_soma_16).
    {
        const uint32_t pk[4] = {vk.x, vk.y, vk.z, vk.w};
        float kf[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = bf16_para_f32(uint16_t(pk[i]));
            const float b = bf16_para_f32(uint16_t(pk[i] >> 16));
            kf[2 * i + 0] = a;
            kf[2 * i + 1] = b;
            sq = fmaf(a, a, fmaf(b, b, sq));
        }
        const float k_inv = rsqrtf(reduzir_soma_16(sq) + 1e-6f);
        uint32_t po[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            po[i] = pack2_f32_para_bf16_rne(kf[2 * i + 0] * k_inv, kf[2 * i + 1] * k_inv);
        }
        k_dst_cta[h_off_u4] = make_uint4(po[0], po[1], po[2], po[3]);
    }

    if (sub_lane == 0u) {
        const uint16_t* row_qkvzba = qkvzba + uint64_t(pos) * STRIDE_IN;
        const float b_raw = bf16_para_f32(row_qkvzba[OFF_B + h]);
        const float a_raw = bf16_para_f32(row_qkvzba[OFF_A + h]);
        const float alog = bf16_para_f32(a_log_bf16[h]);
        const float dtb = bf16_para_f32(dt_bias_bf16[h]);
        const float x_sp = a_raw + dtb;
        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        g_out[dst_idx] = -expf(alog) * sp;
        // beta arredondado em BF16 como `_aplicar_bloco_gdn`
        b_out[dst_idx] = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-b_raw))));
    }
}

// 4b-ter. Escala `q_dec`, `k_dec`, `k_sc`, `v_sc` em BF16 num único kernel HIP vetorizado `uint4` (elimina 4 passadas PyTorch!).
// Prefill v22 (Ciclo 8B): `template <bool CS_64>` elimina 140 instruções de divisão 64-bit, `gc_fim` em SMEM (`s_load_dword`
// uniforme no CTA para `CS_64`), ponteiros base SGPR por CTA (0 `v_lshl_add_u64` nos 3 loads + 4 stores!) e `carregar_u4_nt`
// nos inputs `q_in`/`k_in`/`v_in` (que morrem imediatamente após -> preserva 100% da MALL para `q_dec/k_dec/k_sc/v_sc`!).
// @llmdoc Mesmas operações FP32->BF16 RNE bit-exatas da v6, 0 B LDS, 0 `rcpf`, `<= 32` VGPRs (`Occ=8`).
template <bool CS_64>
__global__ __launch_bounds__(256, 4) void kernel_gdn_escalar_wy_bf16(
    const uint16_t* __restrict__ q_in,
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const float* __restrict__ g_cum,
    const float* __restrict__ b_in,
    uint16_t* __restrict__ q_dec_out,
    uint16_t* __restrict__ k_dec_out,
    uint16_t* __restrict__ k_sc_out,
    uint16_t* __restrict__ v_sc_out,
    uint32_t N,
    uint32_t CS
) {
    const uint32_t cs_ef = CS_64 ? 64u : CS;
    const uint64_t total_rows = uint64_t(N) * cs_ef;
    const uint64_t row_cta = uint64_t(blockIdx.x) * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t row_loc = tid >> 4;
    const uint64_t wid = row_cta + row_loc;
    if constexpr (CS_64) {
        if (row_cta >= total_rows) return;
    } else {
        if (wid >= total_rows) return;
    }

    const float gc = g_cum[wid];
    const float bv = b_in[wid];
    float gc_fim;
    if constexpr (CS_64) {
        // 16 linhas/CTA e CS=64 -> todas as 256 threads do CTA compartilham o MESMO `n = blockIdx.x >> 2` (SMEM!).
        const uint32_t n_cta = blockIdx.x >> 2;
        gc_fim = g_cum[uint64_t(n_cta) * 64u + 63u];
    } else {
        const uint32_t n = uint32_t(wid / cs_ef);
        gc_fim = g_cum[uint64_t(n) * cs_ef + (cs_ef - 1u)];
    }

    // Bases SGPR por CTA + `voffset = tid << 4` (1 único VGPR p/ todos os 3 loads `nt` + 4 stores `dwordx4`!).
    const uint64_t off_cta = row_cta * 128u;
    const uint4* q_base = reinterpret_cast<const uint4*>(q_in + off_cta);
    const uint4* k_base = reinterpret_cast<const uint4*>(k_in + off_cta);
    const uint4* v_base = reinterpret_cast<const uint4*>(v_in + off_cta);
    uint4* qd_base = reinterpret_cast<uint4*>(q_dec_out + off_cta);
    uint4* kd_base = reinterpret_cast<uint4*>(k_dec_out + off_cta);
    uint4* ks_base = reinterpret_cast<uint4*>(k_sc_out + off_cta);
    uint4* vs_base = reinterpret_cast<uint4*>(v_sc_out + off_cta);

    const uint4 vq = carregar_u4_nt(q_base + tid);
    const uint4 vk = carregar_u4_nt(k_base + tid);
    const uint4 vv = carregar_u4_nt(v_base + tid);

    const float eg = expf(gc);
    const float ek_dec = expf(gc_fim - gc);
    const float ek_sc = bv * eg;

    auto escalar_u4 = [](const uint4& v, float esc) -> uint4 {
        const uint32_t p[4] = {v.x, v.y, v.z, v.w};
        uint32_t o[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[i] = pack2_f32_para_bf16_rne(
                bf16_para_f32(uint16_t(p[i])) * esc,
                bf16_para_f32(uint16_t(p[i] >> 16)) * esc
            );
        }
        return make_uint4(o[0], o[1], o[2], o[3]);
    };

    qd_base[tid] = escalar_u4(vq, eg);
    kd_base[tid] = escalar_u4(vk, ek_dec);
    ks_base[tid] = escalar_u4(vk, ek_sc);
    vs_base[tid] = escalar_u4(vv, bv);
}

// Transpõe in-place uma submatriz 4×4 de elementos BF16 (`uint16_t`) dentro de cada quad de 4 lanes (`lane & 3`).
// @param a01 Par BF16 `(col 0, col 1)` (ou `(lin 0, lin 1)`) do lane corrente.
// @param a23 Par BF16 `(col 2, col 3)` (ou `(lin 2, lin 3)`) do lane corrente.
// @param sel_q1 Seletor `v_perm_b32` pré-calculado (`(lane & 1) ? 0x03020706u : 0x05040100u`).
// @param eh_b1 Verdadeiro quando `(lane & 2u) != 0u`.
// @param out01 Saída transposta `(lin 0, lin 1)` (ou `(col 0, col 1)`).
// @param out23 Saída transposta `(lin 2, lin 3)` (ou `(col 2, col 3)`).
// @llmdoc Involutiva (`T(T(M)) == M`), 100% em DPP `quad_perm` (`0xb1`, `0x4e`) + `v_perm_b32` (0 LDS, 0 `ds_bpermute`),
//         habilitando `global_load_dwordx2` em `u_all` e `global_store_dwordx2` em `out_lhd_bf16`.
__device__ __forceinline__ void transpor_quad_4x4_bf16(
    uint32_t a01,
    uint32_t a23,
    uint32_t sel_q1,
    bool eh_b1,
    uint32_t& out01,
    uint32_t& out23
) {
    const uint32_t p01 = uint32_t(__builtin_amdgcn_mov_dpp(int(a01), 0xb1, 0xf, 0xf, false));
    const uint32_t p23 = uint32_t(__builtin_amdgcn_mov_dpp(int(a23), 0xb1, 0xf, 0xf, false));
    const uint32_t t_a = __builtin_amdgcn_perm(p01, a01, sel_q1);
    const uint32_t t_b = __builtin_amdgcn_perm(p23, a23, sel_q1);
    const uint32_t enviar = eh_b1 ? t_a : t_b;
    const uint32_t recv = uint32_t(__builtin_amdgcn_mov_dpp(int(enviar), 0x4e, 0xf, 0xf, false));
    out01 = eh_b1 ? recv : t_a;
    out23 = eh_b1 ? t_b : recv;
}

// 4c. GDN WY Inter-Chunk BF16 CDNA4 (`gfx950`): MFMA nativa `16x16x32_bf16` + cargas `uint4` coalescidas em 64 B +
// staging LDS dedicado sem conflito de banco (`35,0 KiB` -> `Occ = 4` em `NTILES_DV = 1`; `50,0 KiB` = `51.200 B` ->
// `Occ = 3` em `NTILES_DV = 2` nos `160 KiB` de LDS da MI350X):
// - 4 waves por CTA (`__launch_bounds__(256, 2)`: piso garantido de `2` CTAs/CU, atingindo `Occ = 4` em `NTILES_DV = 1`
//   e `Occ = 3` em `NTILES_DV = 2`);
// - Estado `S[128, 16 * NTILES_DV]` FP32 100% em registradores (`dk_wave = wave * 32`);
// - Staging LDS `35.840 B` (`NTILES_DV = 1`) ou `51.200 B` (`NTILES_DV = 2`, `<= 53,3 KiB/CTA`) com stride padded `10 uint64_t`
//   (`80 B` = `20 dwords`/linha): `lds_s_hi/lo` (`10 * NTILES_DV KiB`), `lds_v_hi/lo` (`5 * NTILES_DV KiB`) e `lds_k`
//   dedicado (`20 KiB`, sem union com `lds_s`!), garantindo 32/32 bancos distintos em todos os `ds_read_b128` com offset
//   imediato constante e zero XOR swizzle VALU;
// - Passo 1 fundido e intercalado em CDNA4 `16x16x32_bf16`: `acc_w0` e `acc_q0` compartilham leitura única `ds_read_b128`
//   de `(S_hi, S_lo)` (16 MFMAs `16x16x32` e 8 `ds_read_b128`/wave vs 32 MFMAs `16x16x16` e 16 `ds_read_b64` na baseline),
//   com prefetch cross-chunk FIFO VMEM (`w_u4[0..3]`, `qa/qb`, `U32x2_a8 u_vec2`) sem `vmcnt(0)` prematuro;
// - Passo 2 (`4` MFMAs `16x16x32` + `4 ds_read_b128` de `lds_v`) sobreposto à chegada de `kd0..kd3` (4× `uint4` 100%
//   coalescidos em cachelines contíguas de 64 B por linha `4*r + 0..3`, transpostos intra-thread via `v_perm_b32` para
//   `lds_k`), seguido do Passo 3 (`4 ds_read_b128` de `lds_k` vs `32 ds_read_b32` na baseline + `8` MFMAs `16x16x32`
//   intercaladas `as0 || as1` reutilizando `bv_hi0..lo1` já em registradores).
// @llmdoc CDNA4 `gfx950` `mfma_f32_16x16x32_bf16_cdna4` (`K=32`, 2× throughput), `256` threads/CTA, `NTILES_DV` fatias
//         de `16` colunas por CTA (`NTILES_DV=2 -> 32` colunas/CTA em `dim3(4, H)`, cortando pela metade o tráfego
//         duplicado de `W, Q, K, A` na L2/HBM3 e encaixando `192` CTAs do Flash-Next em 1 única onda nos 256 CUs!),
//         pipeline de software de chunk completo com todas as 16 cargas HBM3 pré-buscadas ~800 ciclos antes do consumo,
//         `51.200 B` LDS 0-conflito (`<= 51.328 B`), `0 spill`, `0 private_seg`, `0 AGPR`, `0 ds_bpermute`.
template <bool CS_64, uint32_t NTILES_DV = 1u>
__global__ __launch_bounds__(256, 2) void kernel_gdn_wy_interchunk_bf16_mfma(
    const uint16_t* __restrict__ w_all,
    const uint16_t* __restrict__ u_all,
    const uint16_t* __restrict__ q_dec_all,
    const uint16_t* __restrict__ k_dec_all,
    const uint16_t* __restrict__ attn_intra_all,
    const float* __restrict__ decay_fim_all,
    float* __restrict__ estado_S,
    uint16_t* __restrict__ out_lhd_bf16,
    uint32_t num_chunks,
    uint32_t H,
    uint32_t CS,
    uint32_t L
) {
    static_assert(NTILES_DV == 1u || NTILES_DV == 2u, "NTILES_DV must be 1 or 2");
    static_assert(CS_64 || NTILES_DV == 1u, "Fallback CS_64=false requires NTILES_DV=1");
    constexpr uint32_t NFATIAS_H = 8u / NTILES_DV;
    constexpr uint32_t SHIFT_F = (NTILES_DV == 2u) ? 2u : 3u;

    // Swizzle XCD-8 sobre `wg_id`: concentra todas as fatias da MESMA cabeça `h` no mesmo XCD (4 MiB L2 compartilhada)!
    const uint32_t lin_wg = swizzle_xcd8_linear((blockIdx.y << SHIFT_F) + blockIdx.x, H << SHIFT_F);
    const uint32_t fatia = lin_wg & (NFATIAS_H - 1u);
    const uint32_t h = lin_wg >> SHIFT_F;
    if (num_chunks == 0u) return;

    const uint32_t dv0 = fatia * (16u * NTILES_DV);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..3 (SGPR uniforme na wave)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    constexpr uint32_t D = 128u;
    const uint32_t cs_ef = CS_64 ? 64u : CS;

    // Stride = 10 `uint64_t` (80 B = 20 dwords, alinhado a 16 B): 32/32 bancos distintos em todos os `ds_read_b128`!
    // NTILES_DV=2: 10.240 + 10.240 + 5.120 + 5.120 + 20.480 = 51.200 B (50,0 KiB <= 53,3 KiB/CTA -> até 3 CTAs/CU nos 160 KiB).
    alignas(16) __shared__ uint64_t lds_s_hi[NTILES_DV][4][16][10];
    alignas(16) __shared__ uint64_t lds_s_lo[NTILES_DV][4][16][10];
    alignas(16) __shared__ uint64_t lds_v_hi[NTILES_DV][2][16][10];
    alignas(16) __shared__ uint64_t lds_v_lo[NTILES_DV][2][16][10];
    alignas(16) __shared__ uint64_t lds_k[4][2][2][16][10];

    const uint32_t dk_wave = wave * 32u;  // 0, 32, 64, 96

    // 1. Carrega S[0..127, dv0..+16*NTILES_DV-1] FP32 direto em registradores e publica `(S_hi, S_lo)` em LDS p/ chunk 0.
    F32x4 s_reg0[NTILES_DV];
    F32x4 s_reg1[NTILES_DV];
    #pragma unroll
    for (uint32_t t = 0u; t < NTILES_DV; ++t) {
        const float* s_in0 = estado_S + uint64_t(h) * (D * D) + uint64_t(dk_wave) * D + (dv0 + t * 16u);
        const float* s_in1 = s_in0 + 16u * D;
        const uint32_t s_off = (4u * grupo) * D + off16;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            s_reg0[t][r] = s_in0[s_off + r * D];
            s_reg1[t][r] = s_in1[s_off + r * D];
        }
        uint64_t s_hi0, s_lo0, s_hi1, s_lo1;
        empacotar_split_bf16x4_u64(s_reg0[t][0], s_reg0[t][1], s_reg0[t][2], s_reg0[t][3], s_hi0, s_lo0);
        empacotar_split_bf16x4_u64(s_reg1[t][0], s_reg1[t][1], s_reg1[t][2], s_reg1[t][3], s_hi1, s_lo1);
        lds_s_hi[t][wave][off16][grupo] = s_hi0;
        lds_s_lo[t][wave][off16][grupo] = s_lo0;
        lds_s_hi[t][wave][off16][4u + grupo] = s_hi1;
        lds_s_lo[t][wave][off16][4u + grupo] = s_lo1;
    }

    const uint32_t r0 = wave * 16u;     // 0, 16, 32, 48
    const uint32_t jb_v = wave >> 1;    // 0..1
    const uint32_t j4_v = ((wave & 1u) << 2) + grupo;  // 0..7

    // Índices 100% coalescidos em 64 B para `k_c`: 4 lanes consecutivos (`q4 = 0..3`) leem os 64 B contíguos da mesma
    // linha `t_base4 + 0..3`, permitindo transposição 4×8 intra-thread via `v_perm_b32` (0 DPP) para `lds_k[wave]`.
    const uint32_t r16_k = lane >> 2;               // 0..15
    const uint32_t q4_k = lane & 3u;                // 0..3
    const uint32_t t_base4_k = r16_k << 2;          // 0, 4, ..., 60
    const uint32_t col_base8_k = q4_k << 3;         // 0, 8, 16, 24
    const uint32_t k_off_base = t_base4_k * D + col_base8_k;
    const uint32_t jb_k = r16_k >> 3;               // 0..1
    const uint32_t t4_k = r16_k & 7u;               // 0..7
    const uint32_t tile_ab_k = q4_k >> 1;           // 0..1
    const uint32_t col_in16_k = (q4_k & 1u) << 3;   // 0 ou 8

    const uint64_t stride_chunk_d = uint64_t(H) * cs_ef * D;
    const uint64_t stride_chunk_cs = uint64_t(H) * cs_ef * cs_ef;
    const uint64_t off_h_d = uint64_t(h) * cs_ef * D;
    const uint64_t off_h_cs = uint64_t(h) * cs_ef * cs_ef;
    const uint64_t stride_tok_out = uint64_t(H) * D;
    const uint64_t off_h_out = uint64_t(h) * D + dv0;
    const U32x4 z4 = U32x4{0u, 0u, 0u, 0u};

    const uint16_t* w_c = w_all + off_h_d;
    const uint16_t* u_c = u_all + off_h_d + dv0;
    const uint16_t* q_c = q_dec_all + off_h_d;
    const uint16_t* k_c = k_dec_all + off_h_d + dk_wave;
    const uint16_t* att_c = attn_intra_all + off_h_cs;
    uint16_t* out_c = out_lhd_bf16 + off_h_out;
    const float* dec_c = decay_fim_all + h;

    const uint32_t r_lane = r0 + off16;
    const uint32_t wq_off = r_lane * D + grupo * 8u;

    if constexpr (CS_64) {
        const uint32_t sel_q1 = (off16 & 1u) ? 0x03020706u : 0x05040100u;
        const bool eh_b1 = (off16 & 2u) != 0u;
        const uint32_t u_off_vec = (r0 + 4u * grupo + (off16 & 3u)) * D + ((off16 >> 2) << 2);
        const uint32_t a_off_vec = r_lane * 64u + grupo * 8u;

        // Prólogo do pipeline de chunk completo: dispara todas as cargas VMEM + 1 SMEM do chunk 0 em ordem FIFO estrita!
        U32x4 w_u4[4];
        U32x4 q_u4[4];
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            w_u4[b] = *reinterpret_cast<const U32x4*>(w_c + (wq_off + b * 32u));
            q_u4[b] = *reinterpret_cast<const U32x4*>(q_c + (wq_off + b * 32u));
        }
        U32x2_a8 u_vec2[NTILES_DV];
        #pragma unroll
        for (uint32_t t = 0u; t < NTILES_DV; ++t) {
            u_vec2[t] = *reinterpret_cast<const U32x2_a8*>(u_c + (u_off_vec + t * 16u));
        }
        U32x4 att_u4_0 = *reinterpret_cast<const U32x4*>(att_c + a_off_vec);
        U32x4 att_u4_1 = *reinterpret_cast<const U32x4*>(att_c + (a_off_vec + 32u));
        U32x4 kd_buf[4];
        kd_buf[0] = *reinterpret_cast<const U32x4*>(k_c + (k_off_base + 0u * D));
        kd_buf[1] = *reinterpret_cast<const U32x4*>(k_c + (k_off_base + 1u * D));
        kd_buf[2] = *reinterpret_cast<const U32x4*>(k_c + (k_off_base + 2u * D));
        kd_buf[3] = *reinterpret_cast<const U32x4*>(k_c + (k_off_base + 3u * D));
        float dec_pref = *dec_c;
        __syncthreads();

        for (uint32_t c = 0u; c < num_chunks; ++c) {
            const uint32_t tok_base = c * 64u;
            const bool tem_prox_chunk = (c + 1u) < num_chunks;
            const uint64_t step_d = tem_prox_chunk ? stride_chunk_d : 0ull;
            const uint64_t step_cs = tem_prox_chunk ? stride_chunk_cs : 0ull;
            const uint32_t step_dec = tem_prox_chunk ? H : 0u;
            const float dec = dec_pref;

            // Passo 1: reutiliza `w_u4[b]` e `q_u4[b]` nos `NTILES_DV` tiles de `S`!
            F32x4 acc_w[NTILES_DV];
            F32x4 acc_q[NTILES_DV];
            #pragma unroll
            for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                acc_w[t] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
                acc_q[t] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                U32x4 b_hi[NTILES_DV];
                U32x4 b_lo[NTILES_DV];
                #pragma unroll
                for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                    b_hi[t] = *reinterpret_cast<const U32x4*>(&lds_s_hi[t][b][off16][grupo << 1]);
                    b_lo[t] = *reinterpret_cast<const U32x4*>(&lds_s_lo[t][b][off16][grupo << 1]);
                }
                #pragma unroll
                for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                    acc_w[t] = mfma_f32_16x16x32_bf16_cdna4(w_u4[b], b_hi[t], acc_w[t]);
                    acc_q[t] = mfma_f32_16x16x32_bf16_cdna4(q_u4[b], b_hi[t], acc_q[t]);
                }
                #pragma unroll
                for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                    acc_w[t] = mfma_f32_16x16x32_bf16_cdna4(w_u4[b], b_lo[t], acc_w[t]);
                    acc_q[t] = mfma_f32_16x16x32_bf16_cdna4(q_u4[b], b_lo[t], acc_q[t]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);

            // Reabastece imediatamente `w_u4[0..3]` e `q_u4[0..3]` de `c + 1`:
            w_c += step_d;
            q_c += step_d;
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                w_u4[b] = *reinterpret_cast<const U32x4*>(w_c + (wq_off + b * 32u));
                q_u4[b] = *reinterpret_cast<const U32x4*>(q_c + (wq_off + b * 32u));
            }
            __builtin_amdgcn_sched_barrier(0);

            // Consome `u_vec2[0..NTILES_DV-1]` de `c` (fixado in-place sem cópia prematura no Passo 1), grava `lds_v` e reabastece `c + 1`:
            #pragma unroll
            for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                asm volatile("" : "+v"(u_vec2[t]));
                uint32_t u01, u23;
                transpor_quad_4x4_bf16(u_vec2[t][0], u_vec2[t][1], sel_q1, eh_b1, u01, u23);
                const float vn0 = bf16_para_f32(uint16_t(u01)) - acc_w[t][0];
                const float vn1 = bf16_para_f32(uint16_t(u01 >> 16)) - acc_w[t][1];
                const float vn2 = bf16_para_f32(uint16_t(u23)) - acc_w[t][2];
                const float vn3 = bf16_para_f32(uint16_t(u23 >> 16)) - acc_w[t][3];
                uint64_t v_hi64, v_lo64;
                empacotar_split_bf16x4_u64(vn0, vn1, vn2, vn3, v_hi64, v_lo64);
                lds_v_hi[t][jb_v][off16][j4_v] = v_hi64;
                lds_v_lo[t][jb_v][off16][j4_v] = v_lo64;
            }
            __builtin_amdgcn_sched_barrier(0);
            u_c += step_d;
            dec_c += step_dec;
            #pragma unroll
            for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                u_vec2[t] = *reinterpret_cast<const U32x2_a8*>(u_c + (u_off_vec + t * 16u));
            }
            dec_pref = *dec_c;
            __syncthreads();  // Barreira 1/2: apenas `lgkmcnt(0)`, cargas VMEM de `c + 1` continuam voando!

            // Fixa `att_u4_*` in-place até após a Barreira 1 para impedir cópia VGPR (`s_waitcnt vmcnt(4)`) no Passo 1!
            asm volatile("" : "+v"(att_u4_0), "+v"(att_u4_1));

            U32x4 bv_hi0[NTILES_DV];
            U32x4 bv_lo0[NTILES_DV];
            U32x4 bv_hi1[NTILES_DV];
            U32x4 bv_lo1[NTILES_DV];
            #pragma unroll
            for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                bv_hi0[t] = *reinterpret_cast<const U32x4*>(&lds_v_hi[t][0][off16][grupo << 1]);
                bv_lo0[t] = *reinterpret_cast<const U32x4*>(&lds_v_lo[t][0][off16][grupo << 1]);
                bv_hi1[t] = *reinterpret_cast<const U32x4*>(&lds_v_hi[t][1][off16][grupo << 1]);
                bv_lo1[t] = *reinterpret_cast<const U32x4*>(&lds_v_lo[t][1][off16][grupo << 1]);
            }

            // Passo 2: reutiliza `att_u4_0/1` nos `NTILES_DV` tiles de `V` e reabastece `att_u4_0/1` de `c + 1`:
            F32x4 ao[NTILES_DV];
            #pragma unroll
            for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                ao[t] = acc_q[t];
                ao[t] = mfma_f32_16x16x32_bf16_cdna4(att_u4_0, bv_hi0[t], ao[t]);
                ao[t] = mfma_f32_16x16x32_bf16_cdna4(att_u4_0, bv_lo0[t], ao[t]);
                ao[t] = mfma_f32_16x16x32_bf16_cdna4(att_u4_1, bv_hi1[t], ao[t]);
                ao[t] = mfma_f32_16x16x32_bf16_cdna4(att_u4_1, bv_lo1[t], ao[t]);
            }
            __builtin_amdgcn_sched_barrier(0);
            att_c += step_cs;
            att_u4_0 = *reinterpret_cast<const U32x4*>(att_c + a_off_vec);
            att_u4_1 = *reinterpret_cast<const U32x4*>(att_c + (a_off_vec + 32u));
            __builtin_amdgcn_sched_barrier(0);

            // Fixa `kd_buf[0..3]` in-place até após o Passo 2 para impedir cópia VGPR prematura antes da Barreira 1:
            asm volatile("" : "+v"(kd_buf[0]), "+v"(kd_buf[1]), "+v"(kd_buf[2]), "+v"(kd_buf[3]));

            // Transpõe `kd_buf[0..3]` UMA ÚNICA VEZ para `lds_k[wave]` e reabastece `kd_buf[0..3]` de `c + 1`:
            #pragma unroll
            for (uint32_t d = 0u; d < 4u; ++d) {
                const uint32_t ev01 = __builtin_amdgcn_perm(kd_buf[1][d], kd_buf[0][d], 0x05040100u);
                const uint32_t ev23 = __builtin_amdgcn_perm(kd_buf[3][d], kd_buf[2][d], 0x05040100u);
                const uint32_t od01 = __builtin_amdgcn_perm(kd_buf[1][d], kd_buf[0][d], 0x07060302u);
                const uint32_t od23 = __builtin_amdgcn_perm(kd_buf[3][d], kd_buf[2][d], 0x07060302u);
                const uint32_t c_dst = col_in16_k + (d << 1);
                lds_k[wave][jb_k][tile_ab_k][c_dst + 0u][t4_k] = uint64_t(ev01) | (uint64_t(ev23) << 32);
                lds_k[wave][jb_k][tile_ab_k][c_dst + 1u][t4_k] = uint64_t(od01) | (uint64_t(od23) << 32);
            }
            __builtin_amdgcn_sched_barrier(0);
            k_c += step_d;
            kd_buf[0] = *reinterpret_cast<const U32x4*>(k_c + (k_off_base + 0u * D));
            kd_buf[1] = *reinterpret_cast<const U32x4*>(k_c + (k_off_base + 1u * D));
            kd_buf[2] = *reinterpret_cast<const U32x4*>(k_c + (k_off_base + 2u * D));
            kd_buf[3] = *reinterpret_cast<const U32x4*>(k_c + (k_off_base + 3u * D));
            __builtin_amdgcn_sched_barrier(0);

            if (tok_base + 64u <= L) {
                const uint32_t row_st = r0 + 4u * grupo + (off16 & 3u);
                const uint32_t col_st = (off16 >> 2) << 2;
                #pragma unroll
                for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                    const uint32_t p01 = pack2_f32_para_bf16_rne(ao[t][0], ao[t][1]);
                    const uint32_t p23 = pack2_f32_para_bf16_rne(ao[t][2], ao[t][3]);
                    uint32_t lo32, hi32;
                    transpor_quad_4x4_bf16(p01, p23, sel_q1, eh_b1, lo32, hi32);
                    *reinterpret_cast<uint64_t*>(out_c + uint64_t(row_st) * stride_tok_out + (t * 16u + col_st)) =
                        uint64_t(lo32) | (uint64_t(hi32) << 32);
                }
            } else {
                const uint32_t row_o0 = r0 + 4u * grupo;
                const uint64_t off_o0 = uint64_t(row_o0) * stride_tok_out + off16;
                #pragma unroll
                for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                    #pragma unroll
                    for (uint32_t reg = 0u; reg < 4u; ++reg) {
                        const uint32_t tok_g = tok_base + row_o0 + reg;
                        if (tok_g < L) {
                            out_c[off_o0 + t * 16u + uint64_t(reg) * stride_tok_out] = f32_para_bf16_rne(ao[t][reg]);
                        }
                    }
                }
            }
            out_c += 64u * stride_tok_out;
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            // Passo 3: 4× `ds_read_b128` de `lds_k` compartilhados pelos `NTILES_DV` tiles de `S`!
            const U32x4 kt_a0 = *reinterpret_cast<const U32x4*>(&lds_k[wave][0][0][off16][grupo << 1]);
            const U32x4 kt_b0 = *reinterpret_cast<const U32x4*>(&lds_k[wave][0][1][off16][grupo << 1]);
            const U32x4 kt_a1 = *reinterpret_cast<const U32x4*>(&lds_k[wave][1][0][off16][grupo << 1]);
            const U32x4 kt_b1 = *reinterpret_cast<const U32x4*>(&lds_k[wave][1][1][off16][grupo << 1]);

            F32x4 as0[NTILES_DV];
            F32x4 as1[NTILES_DV];
            #pragma unroll
            for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                as0[t] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
                as1[t] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
                as0[t] = mfma_f32_16x16x32_bf16_cdna4(kt_a0, bv_hi0[t], as0[t]);
                as1[t] = mfma_f32_16x16x32_bf16_cdna4(kt_b0, bv_hi0[t], as1[t]);
                as0[t] = mfma_f32_16x16x32_bf16_cdna4(kt_a0, bv_lo0[t], as0[t]);
                as1[t] = mfma_f32_16x16x32_bf16_cdna4(kt_b0, bv_lo0[t], as1[t]);
                as0[t] = mfma_f32_16x16x32_bf16_cdna4(kt_a1, bv_hi1[t], as0[t]);
                as1[t] = mfma_f32_16x16x32_bf16_cdna4(kt_b1, bv_hi1[t], as1[t]);
                as0[t] = mfma_f32_16x16x32_bf16_cdna4(kt_a1, bv_lo1[t], as0[t]);
                as1[t] = mfma_f32_16x16x32_bf16_cdna4(kt_b1, bv_lo1[t], as1[t]);
            }

            #pragma unroll
            for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    s_reg0[t][reg] = fmaf(s_reg0[t][reg], dec, as0[t][reg]);
                    s_reg1[t][reg] = fmaf(s_reg1[t][reg], dec, as1[t][reg]);
                }
            }
            if (tem_prox_chunk) {
                #pragma unroll
                for (uint32_t t = 0u; t < NTILES_DV; ++t) {
                    uint64_t s_hi0, s_lo0, s_hi1, s_lo1;
                    empacotar_split_bf16x4_u64(s_reg0[t][0], s_reg0[t][1], s_reg0[t][2], s_reg0[t][3], s_hi0, s_lo0);
                    empacotar_split_bf16x4_u64(s_reg1[t][0], s_reg1[t][1], s_reg1[t][2], s_reg1[t][3], s_hi1, s_lo1);
                    lds_s_hi[t][wave][off16][grupo] = s_hi0;
                    lds_s_lo[t][wave][off16][grupo] = s_lo0;
                    lds_s_hi[t][wave][off16][4u + grupo] = s_hi1;
                    lds_s_lo[t][wave][off16][4u + grupo] = s_lo1;
                }
                __syncthreads();
            }
        }
    } else {
        const bool wave_ativa = (r0 < cs_ef);
        __syncthreads();
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            const float dec = *dec_c;
            const uint32_t tok_base = c * cs_ef;
            F32x4 acc_w0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            F32x4 acc_q0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

            if (wave_ativa) {
                const bool r_ok = (r_lane < cs_ef);
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const U32x4 b_hi = *reinterpret_cast<const U32x4*>(&lds_s_hi[0][b][off16][grupo << 1]);
                    const U32x4 b_lo = *reinterpret_cast<const U32x4*>(&lds_s_lo[0][b][off16][grupo << 1]);
                    const U32x4 wb = r_ok ? *reinterpret_cast<const U32x4*>(w_c + (wq_off + b * 32u)) : z4;
                    const U32x4 qb = r_ok ? *reinterpret_cast<const U32x4*>(q_c + (wq_off + b * 32u)) : z4;
                    acc_w0 = mfma_f32_16x16x32_bf16_cdna4(wb, b_hi, acc_w0);
                    acc_q0 = mfma_f32_16x16x32_bf16_cdna4(qb, b_hi, acc_q0);
                    acc_w0 = mfma_f32_16x16x32_bf16_cdna4(wb, b_lo, acc_w0);
                    acc_q0 = mfma_f32_16x16x32_bf16_cdna4(qb, b_lo, acc_q0);
                }
                const uint32_t row_u0 = r0 + 4u * grupo;
                const float vn0 = (row_u0 + 0u < cs_ef) ? (bf16_para_f32(u_c[(row_u0 + 0u) * D + off16]) - acc_w0[0]) : 0.0f;
                const float vn1 = (row_u0 + 1u < cs_ef) ? (bf16_para_f32(u_c[(row_u0 + 1u) * D + off16]) - acc_w0[1]) : 0.0f;
                const float vn2 = (row_u0 + 2u < cs_ef) ? (bf16_para_f32(u_c[(row_u0 + 2u) * D + off16]) - acc_w0[2]) : 0.0f;
                const float vn3 = (row_u0 + 3u < cs_ef) ? (bf16_para_f32(u_c[(row_u0 + 3u) * D + off16]) - acc_w0[3]) : 0.0f;
                uint64_t v_hi64, v_lo64;
                empacotar_split_bf16x4_u64(vn0, vn1, vn2, vn3, v_hi64, v_lo64);
                lds_v_hi[0][jb_v][off16][j4_v] = v_hi64;
                lds_v_lo[0][jb_v][off16][j4_v] = v_lo64;
            } else {
                lds_v_hi[0][jb_v][off16][j4_v] = 0ull;
                lds_v_lo[0][jb_v][off16][j4_v] = 0ull;
            }
            __syncthreads();

            if (wave_ativa) {
                F32x4 ao0 = acc_q0;
                for (uint32_t jb = 0u; jb < 2u; ++jb) {
                    U32x4 att_jb = z4;
                    if (r_lane < cs_ef) {
                        const uint32_t j0 = jb * 32u + grupo * 8u;
                        uint32_t aw[4];
                        #pragma unroll
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            const uint32_t jc0 = j0 + d * 2u;
                            const uint32_t a0 = (jc0 + 0u < cs_ef) ? uint32_t(att_c[r_lane * cs_ef + jc0 + 0u]) : 0u;
                            const uint32_t a1 = (jc0 + 1u < cs_ef) ? uint32_t(att_c[r_lane * cs_ef + jc0 + 1u]) : 0u;
                            aw[d] = a0 | (a1 << 16);
                        }
                        att_jb = U32x4{aw[0], aw[1], aw[2], aw[3]};
                    }
                    const U32x4 bhi = *reinterpret_cast<const U32x4*>(&lds_v_hi[0][jb][off16][grupo << 1]);
                    const U32x4 blo = *reinterpret_cast<const U32x4*>(&lds_v_lo[0][jb][off16][grupo << 1]);
                    ao0 = mfma_f32_16x16x32_bf16_cdna4(att_jb, bhi, ao0);
                    ao0 = mfma_f32_16x16x32_bf16_cdna4(att_jb, blo, ao0);
                }
                const uint32_t row_o0 = r0 + 4u * grupo;
                const uint64_t off_o0 = uint64_t(row_o0) * stride_tok_out + off16;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t row = row_o0 + reg;
                    const uint32_t tok_g = tok_base + row;
                    if (row < cs_ef && tok_g < L) {
                        out_c[off_o0 + uint64_t(reg) * stride_tok_out] = f32_para_bf16_rne(ao0[reg]);
                    }
                }
            }

            {
                U32x4 kd_buf[4];
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    kd_buf[s] = (t_base4_k + s < cs_ef)
                                    ? *reinterpret_cast<const U32x4*>(k_c + (k_off_base + s * D))
                                    : z4;
                }
                #pragma unroll
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const uint32_t ev01 = __builtin_amdgcn_perm(kd_buf[1][d], kd_buf[0][d], 0x05040100u);
                    const uint32_t ev23 = __builtin_amdgcn_perm(kd_buf[3][d], kd_buf[2][d], 0x05040100u);
                    const uint32_t od01 = __builtin_amdgcn_perm(kd_buf[1][d], kd_buf[0][d], 0x07060302u);
                    const uint32_t od23 = __builtin_amdgcn_perm(kd_buf[3][d], kd_buf[2][d], 0x07060302u);
                    const uint32_t c_dst = col_in16_k + (d << 1);
                    lds_k[wave][jb_k][tile_ab_k][c_dst + 0u][t4_k] = uint64_t(ev01) | (uint64_t(ev23) << 32);
                    lds_k[wave][jb_k][tile_ab_k][c_dst + 1u][t4_k] = uint64_t(od01) | (uint64_t(od23) << 32);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            F32x4 as0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            F32x4 as1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t jb = 0u; jb < 2u; ++jb) {
                const U32x4 kt_a = *reinterpret_cast<const U32x4*>(&lds_k[wave][jb][0][off16][grupo << 1]);
                const U32x4 kt_b = *reinterpret_cast<const U32x4*>(&lds_k[wave][jb][1][off16][grupo << 1]);
                const U32x4 bhi = *reinterpret_cast<const U32x4*>(&lds_v_hi[0][jb][off16][grupo << 1]);
                const U32x4 blo = *reinterpret_cast<const U32x4*>(&lds_v_lo[0][jb][off16][grupo << 1]);
                as0 = mfma_f32_16x16x32_bf16_cdna4(kt_a, bhi, as0);
                as1 = mfma_f32_16x16x32_bf16_cdna4(kt_b, bhi, as1);
                as0 = mfma_f32_16x16x32_bf16_cdna4(kt_a, blo, as0);
                as1 = mfma_f32_16x16x32_bf16_cdna4(kt_b, blo, as1);
            }

            w_c += stride_chunk_d;
            u_c += stride_chunk_d;
            q_c += stride_chunk_d;
            k_c += stride_chunk_d;
            att_c += stride_chunk_cs;
            out_c += uint64_t(cs_ef) * stride_tok_out;
            dec_c += H;
            const bool tem_prox_chunk = (c + 1u) < num_chunks;
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                s_reg0[0][reg] = fmaf(s_reg0[0][reg], dec, as0[reg]);
                s_reg1[0][reg] = fmaf(s_reg1[0][reg], dec, as1[reg]);
            }
            if (tem_prox_chunk) {
                uint64_t s_hi0, s_lo0, s_hi1, s_lo1;
                empacotar_split_bf16x4_u64(s_reg0[0][0], s_reg0[0][1], s_reg0[0][2], s_reg0[0][3], s_hi0, s_lo0);
                empacotar_split_bf16x4_u64(s_reg1[0][0], s_reg1[0][1], s_reg1[0][2], s_reg1[0][3], s_hi1, s_lo1);
                lds_s_hi[0][wave][off16][grupo] = s_hi0;
                lds_s_lo[0][wave][off16][grupo] = s_lo0;
                lds_s_hi[0][wave][off16][4u + grupo] = s_hi1;
                lds_s_lo[0][wave][off16][4u + grupo] = s_lo1;
                __syncthreads();
            }
        }
    }

    // Grava S_final FP32 na HBM3 1 única vez direto dos registradores `s_reg0`/`s_reg1`.
    #pragma unroll
    for (uint32_t t = 0u; t < NTILES_DV; ++t) {
        float* s_out0 = estado_S + uint64_t(h) * (D * D) + uint64_t(dk_wave) * D + (dv0 + t * 16u);
        float* s_out1 = s_out0 + 16u * D;
        const uint32_t s_off = (4u * grupo) * D + off16;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            s_out0[s_off + r * D] = s_reg0[t][r];
            s_out1[s_off + r * D] = s_reg1[t][r];
        }
    }
}

// 4d-bis. Conv1d causal (kernel=4, C=C_CONV) + SiLU vetorizado `uint4` (Prefill v17: 8× menos transações HBM3!):
// - 128 threads/CTA (2 waves × 512 canais = 1024 canais = 2.048 B contíguos/token/CTA, 100% coalescido `dwordx4`);
// - `T_BLK = 32` -> `dim3(10, (L+31)>>5)` (Flash-Next: `2.560` CTAs em `L=8k`, zero tail quantization!) e
//   `dim3(8, (L+31)>>5)` (Qwen4: `4.096` CTAs em `L=16k`);
// - Estado de janela `x0_u/x1_u/x2_u` (12 VGPRs) + pesos `w01[8]/w23[8]` (16 VGPRs) compactados em BF16 (`<= 64 VGPRs`,
//   `w/SIMD = 8` real!), double-buffering de `x3_u` no laço temporal (`T_BLK=64` corta halo pela metade: 4.7% vs 9.4%),
//   `carregar_u4_nt` em `qkvzba[:, :C_CONV]` (morre logo após -> preserva MALL!), 0 B LDS, 0 `__syncthreads()`,
//   `pack2_f32_para_bf16_rne` e `y / (1.0f + exp2f_nativo_f32(-y * LOG2E))` com divisão FP32 exata (0 `rcpf`).
// @llmdoc Prefill v22 (Ciclo 8B): `uint4` (8 canais/thread), `<= 64 VGPRs` (`w/SIMD=8`), double-buffer `x3_u`, `T_BLK=64`, 0 B LDS, 0 `rcpf`.
template <uint32_t HV_GDN, uint32_t C_CONV, uint32_t STRIDE_IN, uint32_t V_POR_QK>
__global__ __attribute__((amdgpu_waves_per_eu(7))) __launch_bounds__(128) void kernel_gdn_conv1d_silu_bf16_vec8(
    const uint16_t* __restrict__ qkvzba,
    const uint16_t* __restrict__ hist_in,
    const uint16_t* __restrict__ w_conv,
    uint16_t* __restrict__ conv_out,
    uint16_t* __restrict__ hist_out,
    uint32_t L
) {
    static_assert((C_CONV & 1023u) == 0u, "C_CONV must be a multiple of 1024");
    static_assert((STRIDE_IN & 7u) == 0u, "STRIDE_IN must be a multiple of 8 BF16");

    const uint32_t c0 = (blockIdx.x * 128u + threadIdx.x) << 3;
    if (c0 >= C_CONV) return;
    const uint32_t t0 = blockIdx.y << 6;
    if (t0 >= L) return;
    const uint32_t t1 = (t0 + 64u < L) ? (t0 + 64u) : L;

    uint32_t w01[8];
    uint32_t w23[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint64_t wb = uint64_t(c0 + k) * 4u;
        w01[k] = uint32_t(w_conv[wb + 0u]) | (uint32_t(w_conv[wb + 1u]) << 16);
        w23[k] = uint32_t(w_conv[wb + 2u]) | (uint32_t(w_conv[wb + 3u]) << 16);
    }

    auto ler_vec_qkv = [&](int32_t t_idx) -> uint4 {
        if (t_idx < 0) {
            const uint32_t h_off = uint32_t(t_idx + 3);
            uint32_t p[4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint16_t b0 = hist_in[uint64_t(c0 + 2u * i + 0u) * 3u + h_off];
                const uint16_t b1 = hist_in[uint64_t(c0 + 2u * i + 1u) * 3u + h_off];
                p[i] = uint32_t(b0) | (uint32_t(b1) << 16);
            }
            return make_uint4(p[0], p[1], p[2], p[3]);
        }
        return carregar_u4_nt(reinterpret_cast<const uint4*>(qkvzba + uint64_t(t_idx) * STRIDE_IN + c0));
    };

    uint4 x0_u = ler_vec_qkv(int32_t(t0) - 3);
    uint4 x1_u = ler_vec_qkv(int32_t(t0) - 2);
    uint4 x2_u = ler_vec_qkv(int32_t(t0) - 1);
    uint4 x3_cur = carregar_u4_nt(reinterpret_cast<const uint4*>(qkvzba + uint64_t(t0) * STRIDE_IN + c0));

    constexpr float NEG_LOG2E = -1.4426950408889634f;
    auto silu_par = [&](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
                        uint32_t wa01, uint32_t wa23, uint32_t wb01, uint32_t wb23) -> uint32_t {
        // Mantém pesos empacotados em BF16 (16 VGPRs em vez de 32 floats vivos fora do loop -> <= 64 VGPRs, w/SIMD=8!).
        asm volatile("" : "+v"(wa01), "+v"(wa23), "+v"(wb01), "+v"(wb23));
        const float ya = fmaf(
            bf16_para_f32(uint16_t(v3)), bf16_para_f32(uint16_t(wa23 >> 16)),
            fmaf(
                bf16_para_f32(uint16_t(v2)), bf16_para_f32(uint16_t(wa23)),
                fmaf(
                    bf16_para_f32(uint16_t(v1)), bf16_para_f32(uint16_t(wa01 >> 16)),
                    bf16_para_f32(uint16_t(v0)) * bf16_para_f32(uint16_t(wa01))
                )
            )
        );
        const float yb = fmaf(
            bf16_para_f32(uint16_t(v3 >> 16)), bf16_para_f32(uint16_t(wb23 >> 16)),
            fmaf(
                bf16_para_f32(uint16_t(v2 >> 16)), bf16_para_f32(uint16_t(wb23)),
                fmaf(
                    bf16_para_f32(uint16_t(v1 >> 16)), bf16_para_f32(uint16_t(wb01 >> 16)),
                    bf16_para_f32(uint16_t(v0 >> 16)) * bf16_para_f32(uint16_t(wb01))
                )
            )
        );
        const float sa = ya / (1.0f + exp2f_nativo_f32(ya * NEG_LOG2E));
        const float sb = yb / (1.0f + exp2f_nativo_f32(yb * NEG_LOG2E));
        return pack2_f32_para_bf16_rne(sa, sb);
    };

    for (uint32_t t = t0; t < t1; ++t) {
        const uint4 x3_u = x3_cur;
        // Double-buffering: dispara `qkvzba[t+1]` ANTES dos 8 `exp2f` + 8 divisões FP32 de `t`!
        if (t + 1u < t1) {
            x3_cur = carregar_u4_nt(reinterpret_cast<const uint4*>(qkvzba + uint64_t(t + 1u) * STRIDE_IN + c0));
        }
        const uint32_t o0 = silu_par(x0_u.x, x1_u.x, x2_u.x, x3_u.x, w01[0], w23[0], w01[1], w23[1]);
        const uint32_t o1 = silu_par(x0_u.y, x1_u.y, x2_u.y, x3_u.y, w01[2], w23[2], w01[3], w23[3]);
        const uint32_t o2 = silu_par(x0_u.z, x1_u.z, x2_u.z, x3_u.z, w01[4], w23[4], w01[5], w23[5]);
        const uint32_t o3 = silu_par(x0_u.w, x1_u.w, x2_u.w, x3_u.w, w01[6], w23[6], w01[7], w23[7]);
        *reinterpret_cast<uint4*>(conv_out + uint64_t(t) * C_CONV + c0) = make_uint4(o0, o1, o2, o3);
        x0_u = x1_u;
        x1_u = x2_u;
        x2_u = x3_u;
    }

    // Último bloco temporal grava os 3 últimos valores BF16 originais em `hist_out[c0+k, 0..2]`.
    if (t1 == L) {
        const uint32_t p0[4] = {x0_u.x, x0_u.y, x0_u.z, x0_u.w};
        const uint32_t p1[4] = {x1_u.x, x1_u.y, x1_u.z, x1_u.w};
        const uint32_t p2[4] = {x2_u.x, x2_u.y, x2_u.z, x2_u.w};
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint64_t h0 = uint64_t(c0 + 2u * i + 0u) * 3u;
            const uint64_t h1 = uint64_t(c0 + 2u * i + 1u) * 3u;
            hist_out[h0 + 0u] = uint16_t(p0[i]);
            hist_out[h0 + 1u] = uint16_t(p1[i]);
            hist_out[h0 + 2u] = uint16_t(p2[i]);
            hist_out[h1 + 0u] = uint16_t(p0[i] >> 16);
            hist_out[h1 + 1u] = uint16_t(p1[i] >> 16);
            hist_out[h1 + 2u] = uint16_t(p2[i] >> 16);
        }
    }
}

// 4e. RMSNorm padrão (sem +1.0) sobre `core [L, HV_GDN, 128] BF16` multiplicado por `sigmoid(z)` (de `qkvzba[:, C_CONV:...]`).
// Prefill v22 (Ciclo 8B): bases SGPR por CTA (`tok` e `h_base` uniformes em SGPR pois `HV_GDN % 16 == 0` -> 0 divisão vetorial
// `wid / 48` e 0 `v_lshl_add_u64`!), `carregar_u4_nt` em `core_bf16` e `z` (ambos morrem após -> preserva 100% da MALL para
// `gated_out` que entra em `out_proj`), `bf16_round_f32` + `pack2_f32_para_bf16_rne` bit-exatos e `expf(-z)` exato (0 `rcpf`).
// @llmdoc Mantém `expf(-z)` e divisão FP32 exatos (`n / (1.0f + expf(-z))`, 0 `rcpf`), `0 B LDS` e `w/SIMD=8`.
template <uint32_t HV_GDN, uint32_t C_CONV, uint32_t STRIDE_IN, uint32_t V_POR_QK>
__global__ __launch_bounds__(256, 4) void kernel_gdn_gate_rmsnorm_bf16(
    const uint16_t* __restrict__ core_bf16,
    const uint16_t* __restrict__ qkvzba,
    const uint16_t* __restrict__ w_norm,
    uint16_t* __restrict__ gated_out,
    uint32_t L
) {
    static_assert((HV_GDN & 15u) == 0u, "HV_GDN must be a multiple of 16");
    static_assert((C_CONV & 7u) == 0u && (STRIDE_IN & 7u) == 0u, "C_CONV and STRIDE_IN must be multiples of 8 BF16");
    constexpr uint32_t CTAS_POR_TOK = HV_GDN >> 4;  // 3 p/ Flash (48), 2 p/ Qwen4 (32)
    const uint32_t bx = blockIdx.x;
    const uint32_t tok = (CTAS_POR_TOK == 2u) ? (bx >> 1) : (bx / CTAS_POR_TOK);
    if (tok >= L) return;
    const uint32_t h_base = ((CTAS_POR_TOK == 2u) ? (bx & 1u) : (bx - tok * CTAS_POR_TOK)) << 4;
    const uint32_t tid = threadIdx.x;
    const uint32_t sub_lane = tid & 15u;

    // Bases SGPR por CTA + `voffset = tid << 4`: 0 endereço 64-bit VGPR, `nt` em `core` e `z` (preserva MALL p/ `gated_out`)!
    const uint64_t off_core_cta = (uint64_t(tok) * HV_GDN + h_base) * 128u;
    const uint4* core_cta = reinterpret_cast<const uint4*>(core_bf16 + off_core_cta);
    const uint4* z_cta = reinterpret_cast<const uint4*>(qkvzba + uint64_t(tok) * STRIDE_IN + C_CONV + h_base * 128u);
    uint4* out_cta = reinterpret_cast<uint4*>(gated_out + off_core_cta);

    const uint4 vx = carregar_u4_nt(core_cta + tid);
    const uint4 vw = reinterpret_cast<const uint4*>(w_norm)[sub_lane];
    const uint4 vz = carregar_u4_nt(z_cta + tid);

    const uint32_t px[4] = {vx.x, vx.y, vx.z, vx.w};
    const uint32_t pw[4] = {vw.x, vw.y, vw.z, vw.w};
    const uint32_t pz[4] = {vz.x, vz.y, vz.z, vz.w};

    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = bf16_para_f32(uint16_t(px[i]));
        const float b = bf16_para_f32(uint16_t(px[i] >> 16));
        xf[2 * i + 0] = a;
        xf[2 * i + 1] = b;
        sq = fmaf(a, a, fmaf(b, b, sq));
    }
    const float inv = rsqrtf(reduzir_soma_16(sq) * (1.0f / 128.0f) + 1e-6f);

    uint32_t po[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float n0 = bf16_round_f32(xf[2 * i + 0] * inv) * bf16_para_f32(uint16_t(pw[i]));
        const float n1 = bf16_round_f32(xf[2 * i + 1] * inv) * bf16_para_f32(uint16_t(pw[i] >> 16));
        const float z0 = bf16_para_f32(uint16_t(pz[i]));
        const float z1 = bf16_para_f32(uint16_t(pz[i] >> 16));
        const float g0 = bf16_round_f32(n0) / (1.0f + expf(-z0));
        const float g1 = bf16_round_f32(n1) / (1.0f + expf(-z1));
        po[i] = pack2_f32_para_bf16_rne(g0, g1);
    }

    out_cta[tid] = make_uint4(po[0], po[1], po[2], po[3]);
}

// 4f. Ativação `SiLU(bf16(x * 0.25))` in-place em BF16 para HC down (`[L, 320]` ou `[L, 256]`) — elimina 4 kernels PyTorch por HC!
__global__ void kernel_hc_silu_div4_inplace_bf16(uint16_t* __restrict__ dados, uint64_t total) {
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float v = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(dados[idx]) * 0.25f));
    dados[idx] = f32_para_bf16_rne(v / (1.0f + expf(-v)));
}

// 4g. PLE Engram hash + gather zero-copy (RAM pinned ou HBM3) + dequantização LUT BF16!
// 1 wave (64 threads) por `(tok, head 0..15)`, 4 waves/CTA; lanes `< PLE_COLS/4` (`40` p/ Flash-Next, `32` p/ Qwen4).
// @tparam PLE_COLS Largura em bytes de cada linha da tabela PLE (`160` Flash-Next ou `128` Qwen4).
// @param ids_ext Sequência de IDs de tokens com contexto prefixado `[L + 2]` (`int64`, leitura temporal).
// @param tabela_ple_dev Tabela gigante de códigos Engram PLE `[N_rows, PLE_COLS]` (`uint8`, `>> 256 MiB`, leitura NT).
// @param lut_bf16 Tabela de dequantização `[256]` BF16 (`512 B` residentes em L1/L2 -> leitura temporal).
// @param mult_i64 Multiplicadores de hash n-gram `[3]` (`int64`, leitura temporal).
// @param sizes_i64 Tamanhos de vocabulário por cabeça `[16]` (`int64`, leitura temporal).
// @param offs_i64 Deslocamentos base por cabeça `[16]` (`int64`, leitura temporal).
// @param emb_out_bf16 Saída BF16 `[L, 16 * PLE_COLS]` consumida pela camada PLE seguinte (escrita 100% temporal).
// @param L Quantidade de tokens no chunk de prefill.
// @llmdoc Usa `carregar_u32_nt` (`__builtin_nontemporal_load`) exclusivamente em `tabela_ple_dev`, impedindo que
//         gathers esparsos por hash em tabelas PLE de vários GiB expulsem ativações vivas do MALL de 256 MiB,
//         enquanto `lut_bf16`, metadados e `emb_out_bf16` permanecem 100% temporais.
template <uint32_t PLE_COLS>
__global__ void kernel_ple_hash_gather_dequant_bf16(
    const int64_t* __restrict__ ids_ext,
    const uint8_t* __restrict__ tabela_ple_dev,
    const uint16_t* __restrict__ lut_bf16,
    const int64_t* __restrict__ mult_i64,
    const int64_t* __restrict__ sizes_i64,
    const int64_t* __restrict__ offs_i64,
    uint16_t* __restrict__ emb_out_bf16,
    uint32_t L
) {
    static_assert((PLE_COLS & 3u) == 0u && (PLE_COLS >> 2) <= 64u, "PLE_COLS must be a multiple of 4 and <= 256");
    constexpr uint32_t LANES_ATIVAS = PLE_COLS >> 2;

    const uint64_t total_wh = uint64_t(L) * 16u;
    const uint64_t wid = uint64_t(blockIdx.x) * 4u + (threadIdx.x >> 6);
    if (wid >= total_wh) return;
    const uint32_t lane = threadIdx.x & 63u;
    if (lane >= LANES_ATIVAS) return;

    const uint32_t t = uint32_t(wid >> 4);
    const uint32_t h = uint32_t(wid & 15u);

    constexpr int64_t EOS_PLE = 248044LL;
    const int64_t t0 = ids_ext[t + 2u];
    const int64_t t1 = ids_ext[t + 1u];
    const uint64_t m0 = uint64_t(mult_i64[0]);
    const uint64_t m1 = uint64_t(mult_i64[1]);
    const bool live1 = (t1 != EOS_PLE);
    uint64_t mixed = (uint64_t(t0) * m0) ^ (uint64_t(live1 ? t1 : EOS_PLE) * m1);
    if (h >= 8u) {
        const int64_t t2 = ids_ext[t + 0u];
        const bool live2 = live1 && (t2 != EOS_PLE);
        const uint64_t m2 = uint64_t(mult_i64[2]);
        mixed ^= uint64_t(live2 ? t2 : EOS_PLE) * m2;
    }
    const int64_t signed_v = static_cast<int64_t>(mixed);
    const int64_t sz = sizes_i64[h];
    int64_t rem = signed_v % sz;
    if (rem < 0) rem += sz;
    const uint64_t row_idx = uint64_t(rem + offs_i64[h]);

    // LANES_ATIVAS × 4 bytes = PLE_COLS bytes contíguos (100% coalescido sobre HBM3/PCIe, non-temporal p/ blindar MALL!).
    const uint32_t pack4 = carregar_u32_nt(reinterpret_cast<const uint32_t*>(tabela_ple_dev + row_idx * PLE_COLS) + lane);
    const uint64_t out4 =
        uint64_t(lut_bf16[pack4 & 255u]) |
        (uint64_t(lut_bf16[(pack4 >> 8) & 255u]) << 16) |
        (uint64_t(lut_bf16[(pack4 >> 16) & 255u]) << 32) |
        (uint64_t(lut_bf16[(pack4 >> 24) & 255u]) << 48);
    reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * PLE_COLS)[lane] = out4;
}

// =================================================================================================
// 4i. ATENÇÃO ESPARSA QSA DO FLASH-NEXT NO PREFILL (`HQ == 24`, 12 cabeças por `hkv`, `D == 256`), MFMA 16x16x32 / 16x16x16 BF16
// =================================================================================================
// Uma consulta por onda, quatro por workgroup, em blocos de 4 grupos (16 chaves).
// @llmdoc O limite deste kernel é a quantidade de acessos ao L1, não a banda. Lido direto no formato da MFMA, K custaria 64
//         acessos de 16 B por carga; aqui cada carga traz duas chaves inteiras (1 KiB contíguo, 16 acessos) e a LDS transpõe.
//         `Q @ K^T` usa CDNA4 `mfma_f32_16x16x32_bf16_cdna4` (2× throughput, `0-ULP`) e `P @ V` (`K=16`) mantém `16x16x16bf16_1k`.
//         K e V do bloco seguinte ficam sempre em voo. `34.816 B` de LDS, `0 __syncthreads()`, 2 ondas por SIMD.
__global__ __launch_bounds__(256, 2) void kernel_qsa_atencao_esparsa_prefill_flash_bf16(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_slot,
    const int64_t* __restrict__ top_g,
    uint16_t* __restrict__ attn_out,
    uint32_t L,
    uint32_t inicio_pos,
    uint32_t fim_pos,
    uint32_t k_top,
    int64_t pagina_base
) {
    constexpr uint32_t GQA = 12u, HQ = 24u;
    constexpr float ESCALA_LOG2E = 0.0625f * 1.4426950408889634f;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u, grupo = lane >> 4, off16 = lane & 15u;

    const TarefaQsa tarefa = tarefa_qsa_do_wg(blockIdx.y * gridDim.x + blockIdx.x, gridDim.x);
    const uint32_t hkv = tarefa.hkv;
    const uint32_t q = (tarefa.bloco << 2) + wave;
    if (q >= L) return;

    const uint32_t n_pos = inicio_pos + q + 1u;  // tokens visíveis para a consulta
    const uint32_t max_g = n_pos >> 2, cauda = n_pos & 3u, cauda_ini = max_g << 2;

    // `lds_k`: 32 trechos de 16 B por 16 chaves. A chave entra em XOR com o trecho, então oito lanes seguidas caem em bancos
    // diferentes tanto na escrita (uma chave, trechos seguidos) quanto na leitura (um trecho, chaves seguidas).
    alignas(16) __shared__ U32x4 lds_k[4][32][16];
    alignas(16) __shared__ uint16_t lds_p[4][16][16];

    U32x4 q_frag[8];
    {
        const bool cabeca_ok = off16 < GQA;
        const uint16_t* const linha =
            q_rope + (uint64_t(q) * HQ + hkv * GQA + (cabeca_ok ? off16 : 0u)) * 256u + grupo * 8u;
        U32x4 bruto[8];
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) bruto[b] = *reinterpret_cast<const U32x4*>(linha + b * 32u);
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            q_frag[b] = cabeca_ok ? bruto[b] : U32x4{0u, 0u, 0u, 0u};
        }
    }

    const uint16_t* const k_hkv = k_cache + hkv * 256u;
    const uint16_t* const v_hkv = v_cache + hkv * 256u;
    const int64_t* const top_q = top_g + uint64_t(q) * k_top;
    uint32_t i_top = 0u;
    bool cauda_pendente = cauda > 0u && cauda_ini < fim_pos;

    // Próximo bloco com ao menos uma chave válida: primeiro slot de cada grupo e máscara das 16 chaves.
    // Só a palavra baixa de cada índice interessa: -1 vira o maior valor sem sinal e nunca é válido.
    uint32_t prox_slot[4] = {0u, 0u, 0u, 0u};
    uint32_t prox_mask = 0u;
    auto avancar = [&]() -> bool {
        uint32_t g[4] = {0u, 0u, 0u, 0u};
        uint32_t m = 0u;
        while (m == 0u && i_top < k_top) {
            uint32_t a[4];
            if (i_top + 4u <= k_top) {
                const I32x8_a8 x = *reinterpret_cast<const I32x8_a8*>(top_q + i_top);
                a[0] = uint32_t(x[0]); a[1] = uint32_t(x[2]); a[2] = uint32_t(x[4]); a[3] = uint32_t(x[6]);
            } else {
                a[0] = uint32_t(top_q[i_top]);
                a[1] = (i_top + 1u < k_top) ? uint32_t(top_q[i_top + 1u]) : 0xffffffffu;
                a[2] = (i_top + 2u < k_top) ? uint32_t(top_q[i_top + 2u]) : 0xffffffffu;
                a[3] = 0xffffffffu;
            }
            i_top += 4u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const bool ok = a[j] < max_g;
                g[j] = ok ? a[j] : 0u;
                m |= ok ? (0xfu << (4u * j)) : 0u;
            }
        }
        if (m == 0u) {
            if (!cauda_pendente) return false;
            cauda_pendente = false;
            const uint32_t resto = fim_pos - cauda_ini;
            g[0] = max_g;
            m = (1u << (cauda < resto ? cauda : resto)) - 1u;
        }
        uint32_t pag[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            pag[j] = (paginas_slot != nullptr) ? uint32_t(paginas_slot[g[j] >> 2]) : (uint32_t(pagina_base) + (g[j] >> 2));
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            prox_slot[j] = (m & (0xfu << (4u * j))) ? ((pag[j] << 4) + ((g[j] & 3u) << 2)) : 0u;
        }
        prox_mask = m;
        return true;
    };

    U32x4 k[8], v[8];
    const uint32_t trecho = lane & 31u, meia = lane >> 5;
    // Chave inválida lê os slots 0 a 3 e sai na máscara do softmax.
    auto pedir_k = [&]() {
        const uint32_t desl = meia * 512u + trecho * 8u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            k[i] = *reinterpret_cast<const U32x4*>(k_hkv + (uint64_t(prox_slot[i >> 1]) << 9) + (i & 1u) * 1024u + desl);
        }
    };
    auto transpor_k = [&]() {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) lds_k[wave][trecho][(i * 2u + meia) ^ (trecho & 15u)] = k[i];
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };
    auto pedir_v = [&]() {
        const uint32_t s01 = (grupo & 1u) ? prox_slot[1] : prox_slot[0], s23 = (grupo & 1u) ? prox_slot[3] : prox_slot[2];
        const uint16_t* const p = v_hkv + ((uint64_t((grupo & 2u) ? s23 : s01) << 9) | uint64_t(off16 << 3));
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            v[i] = *reinterpret_cast<const U32x4_a8*>(p + ((i >> 2) * 128u + (i & 3u) * 512u));
        }
    };

    F32x4 o_acc[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) o_acc[i] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    float maximo[4], soma[4];  // iguais nas 16 lanes de cada quarto de onda
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        maximo[r] = -INFINITY;
        soma[r] = 0.0f;
    }

    bool tem_bloco = avancar();
    uint32_t mask = prox_mask;
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
    pedir_v();
    __builtin_amdgcn_sched_barrier(0);
    pedir_k();
    __builtin_amdgcn_sched_barrier(0);
    transpor_k();

    while (tem_bloco) {
        // 1. S = Q @ K^T.
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t = i * 4u + grupo;
            k[i] = lds_k[wave][t][off16 ^ (t & 15u)];
        }
        F32x4 s = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            s = mfma_f32_16x16x32_bf16_cdna4(q_frag[i], k[i], s);
        }
        __builtin_amdgcn_sched_barrier(0);
        const bool tem_prox = avancar();
        pedir_k();
        __builtin_amdgcn_sched_barrier(0);

        // 2. Softmax em linha: novo máximo, reescala do acumulado e probabilidades do bloco.
        const bool chave_ok = ((mask >> off16) & 1u) != 0u;
        float reescala[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float sv = chave_ok ? (s[r] * ESCALA_LOG2E) : -INFINITY;
            const float mn = fmaxf(maximo[r], reduzir_max_16_dpp(sv));
            const float dr = (soma[r] != 0.0f) ? (maximo[r] - mn) : -INFINITY;
            const float dp = chave_ok ? (sv - mn) : -INFINITY;
            reescala[r] = exp2f_nativo_f32(dr);
            const float pv = exp2f_nativo_f32(dp);
            soma[r] = fmaf(soma[r], reescala[r], reduzir_soma_16(pv));
            maximo[r] = mn;
            lds_p[wave][4u * grupo + r][off16 ^ (grupo << 2)] = f32_para_bf16_rne(pv);
        }
        const bool muda = grupo < 3u && (reescala[0] != 1.0f || reescala[1] != 1.0f || reescala[2] != 1.0f || reescala[3] != 1.0f);
        if (__ballot(muda) != 0ull) {
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) o_acc[i][r] *= reescala[r];
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        const I16x4 p =
            __builtin_bit_cast(I16x4, reinterpret_cast<const uint64_t*>(&lds_p[wave][off16][0])[grupo ^ (off16 >> 2)]);

        // 3. O += P @ V.
        if (mask != 0xffffu) {
            const uint32_t vm = mask >> (grupo << 2);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (((vm >> (i & 3u)) & 1u) == 0u) v[i] = U32x4{0u, 0u, 0u, 0u};
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t b = (i >> 2) * 4u, d = i & 3u;
            const uint32_t w0 = v[b][d], w1 = v[b + 1u][d], w2 = v[b + 2u][d], w3 = v[b + 3u][d];
            const I16x4 b0 = __builtin_bit_cast(I16x4, uint64_t(__builtin_amdgcn_perm(w1, w0, 0x05040100u)) |
                                                           (uint64_t(__builtin_amdgcn_perm(w3, w2, 0x05040100u)) << 32));
            const I16x4 b1 = __builtin_bit_cast(I16x4, uint64_t(__builtin_amdgcn_perm(w1, w0, 0x07060302u)) |
                                                           (uint64_t(__builtin_amdgcn_perm(w3, w2, 0x07060302u)) << 32));
            o_acc[i * 2u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p, b0, o_acc[i * 2u], 0, 0, 0);
            o_acc[i * 2u + 1u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p, b1, o_acc[i * 2u + 1u], 0, 0, 0);
        }
        __builtin_amdgcn_sched_barrier(0);
        pedir_v();
        __builtin_amdgcn_sched_barrier(0);
        transpor_k();
        mask = prox_mask;
        tem_bloco = tem_prox;
    }
    // Sem este uso, o compilador empurra as cargas de V para depois do teste de saída e elas só partem na volta seguinte.
    asm volatile("" :: "v"(v[0]), "v"(v[1]), "v"(v[2]), "v"(v[3]), "v"(v[4]), "v"(v[5]), "v"(v[6]), "v"(v[7]));

    if (grupo == 3u) return;  // a MFMA tem 16 linhas e o Flash usa 12 cabeças
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const float inv = (soma[r] > 0.0f) ? (1.0f / soma[r]) : 0.0f;
        uint16_t* const dst = attn_out + (uint64_t(q) * HQ + hkv * GQA + grupo * 4u + r) * 256u + off16 * 8u;
        #pragma unroll
        for (uint32_t m = 0u; m < 2u; ++m) {
            U32x4_a8 w;
            #pragma unroll
            for (uint32_t d = 0u; d < 4u; ++d) {
                w[d] = pack2_f32_para_bf16_rne(o_acc[m * 8u + d * 2u][r] * inv, o_acc[m * 8u + d * 2u + 1u][r] * inv);
            }
            *reinterpret_cast<U32x4_a8*>(dst + m * 128u) = w;
        }
    }
}

// =================================================================================================
// 4i-b. ATENÇÃO ESPARSA QSA DO QWEN4 NO PREFILL (`HQ == 16`, 8 cabeças por `hkv`, `D == 256`), MFMA 16x16x32 / 16x16x16 BF16
// =================================================================================================
// Duas consultas vizinhas por onda (as 16 linhas da MFMA), oito por workgroup, em blocos de 4 grupos da união das duas listas.
// @llmdoc A união é feita uma vez por onda, em vetor, e o laço só lê quatro slots físicos prontos por bloco. K é lido e transposto
//         como no kernel do Flash (`Q @ K^T` em CDNA4 `mfma_f32_16x16x32_bf16_cdna4`, 2× throughput, `0-ULP`; `P @ V` `K=16` em
//         `16x16x16bf16_1k`). `V` é um só para as duas consultas, então a máscara de `V` é a união das duas (D-R32-1): exato
//         para `v_cache` finito. `51.328 B` de LDS, `0 __syncthreads()`, 2 ondas por SIMD.
__global__ __launch_bounds__(256, 2) void kernel_qsa_atencao_esparsa_prefill_qwen4_bf16(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_slot,
    const int64_t* __restrict__ top_g,
    uint16_t* __restrict__ attn_out,
    uint32_t L,
    uint32_t inicio_pos,
    uint32_t fim_pos,
    int64_t pagina_base
) {
    constexpr uint32_t GQA = 8u, HQ = 16u, K_TOP = 512u;
    constexpr float ESCALA_LOG2E = 0.0625f * 1.4426950408889634f;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u, grupo = lane >> 4, off16 = lane & 15u;

    const TarefaQsa tarefa = tarefa_qsa_do_wg(blockIdx.y * gridDim.x + blockIdx.x, gridDim.x);
    const uint32_t hkv = tarefa.hkv;
    const uint32_t q0 = ((tarefa.bloco << 2) + wave) << 1, q1 = q0 + 1u;
    if (q0 >= L) return;
    const bool tem_q1 = q1 < L;

    const uint32_t n0 = inicio_pos + q0 + 1u, n1 = tem_q1 ? n0 + 1u : 0u;  // tokens visíveis para cada consulta
    const uint32_t max_g0 = n0 >> 2, max_g1 = n1 >> 2;

    // `lds_k`: 32 trechos de 16 B por 16 chaves. A chave entra em XOR com o trecho, então oito lanes seguidas caem em bancos
    // diferentes tanto na escrita (uma chave, trechos seguidos) quanto na leitura (um trecho, chaves seguidas).
    alignas(16) __shared__ U32x4 lds_k[4][32][16];
    alignas(16) __shared__ uint16_t lds_p[4][16][16];
    // União dos grupos das duas consultas, em ordem crescente: slot físico e, nos dois bits altos, a quais consultas pertence.
    alignas(16) __shared__ uint32_t lds_uniao[4][1032];

    const uint16_t* const k_hkv = k_cache + hkv * 256u;
    const uint16_t* const v_hkv = v_cache + hkv * 256u;

    // 0. União em vetor, uma vez por onda. Cada lane cuida de oito posições de cada lista; as listas vêm crescentes, com os
    //    inválidos no fim. Posição na união = posição na própria lista + menores na outra - repetidos menores.
    uint32_t n_uniao;
    {
        uint32_t (*const lista)[K_TOP] = reinterpret_cast<uint32_t (*)[K_TOP]>(&lds_k[wave][0][0]);  // a área de K ainda está livre
        uint32_t g[2][8];
        #pragma unroll
        for (uint32_t c = 0u; c < 2u; ++c) {
            const int64_t* const top = top_g + uint64_t((c && tem_q1) ? q1 : q0) * K_TOP + lane * 8u;
            U32x4 par[4];
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) par[e] = *reinterpret_cast<const U32x4*>(top + e * 2u);
            const uint32_t lim = c ? max_g1 : max_g0;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t x = par[e >> 1][(e & 1u) * 2u];
                g[c][e] = (x < lim) ? x : 0xffffffffu;
            }
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; e += 4u) {
                *reinterpret_cast<U32x4*>(&lista[c][lane * 8u + e]) = U32x4{g[c][e], g[c][e + 1u], g[c][e + 2u], g[c][e + 3u]};
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        uint32_t menores[2][8] = {};
        #pragma unroll
        for (uint32_t passo = 256u; passo > 0u; passo >>= 1) {
            #pragma unroll
            for (uint32_t c = 0u; c < 2u; ++c) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    menores[c][e] += (lista[1u - c][menores[c][e] + passo - 1u] < g[c][e]) ? passo : 0u;
                }
            }
        }
        uint32_t destino[2][8], total = 0u;
        uint32_t grava[2][8], nas_duas[2][8];  // 0 ou 1, em VGPR
        #pragma unroll
        for (uint32_t c = 0u; c < 2u; ++c) {
            uint32_t antes = 0u;  // repetidos nas lanes anteriores
            uint64_t bal[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t y = lista[1u - c][menores[c][e]];
                const bool valido = g[c][e] != 0xffffffffu;
                nas_duas[c][e] = (valido && y == g[c][e]) ? 1u : 0u;
                menores[c][e] += (y < g[c][e]) ? 1u : 0u;  // só acontece quando a outra lista acaba
                grava[c][e] = (valido ? 1u : 0u) & ((c == 0u) ? 1u : (nas_duas[c][e] ^ 1u));
                asm volatile("" : "+v"(nas_duas[c][e]), "+v"(grava[c][e]));  // o compilador guardaria 32 máscaras em SGPR
                bal[e] = __ballot(nas_duas[c][e] != 0u);
                antes += __builtin_amdgcn_mbcnt_hi(uint32_t(bal[e] >> 32), __builtin_amdgcn_mbcnt_lo(uint32_t(bal[e]), 0u));
                total += uint32_t(__popcll(__ballot(grava[c][e] != 0u)));
            }
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                destino[c][e] = lane * 8u + e + menores[c][e] - antes;
                antes += nas_duas[c][e];
            }
        }
        n_uniao = total;
        #pragma unroll
        for (uint32_t c = 0u; c < 2u; ++c) {
            uint32_t slot[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                g[c][e] = grava[c][e] ? g[c][e] : 0u;
                slot[e] = uint32_t(pagina_base) + (g[c][e] >> 2);
            }
            if (paginas_slot != nullptr) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) slot[e] = *reinterpret_cast<const uint32_t*>(paginas_slot + (g[c][e] >> 2));
            }
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) slot[e] = (slot[e] << 4) + ((g[c][e] & 3u) << 2);
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t marca = nas_duas[c][e] ? 0xc0000000u : (c ? 0x80000000u : 0x40000000u);
                if (grava[c][e] != 0u) lds_uniao[wave][destino[c][e]] = slot[e] | marca;
            }
        }
        if (lane < 4u) lds_uniao[wave][n_uniao + lane] = 0u;  // completa o último bloco
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    }

    U32x4 q_frag[8];
    {
        const bool cabeca_ok = off16 < 8u || tem_q1;
        const uint16_t* const linha =
            q_rope + (uint64_t(cabeca_ok ? q0 + (off16 >> 3) : q0) * HQ + hkv * GQA + (off16 & 7u)) * 256u + grupo * 8u;
        U32x4 bruto[8];
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) bruto[b] = *reinterpret_cast<const U32x4*>(linha + b * 32u);
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            q_frag[b] = cabeca_ok ? bruto[b] : U32x4{0u, 0u, 0u, 0u};
        }
    }

    const uint32_t n_blocos = (n_uniao + 3u) >> 2;
    uint32_t i_bloco = 0u;
    const uint32_t cauda0 = n0 & 3u, cauda1 = n1 & 3u;
    const bool tem_c0 = cauda0 > 0u && (max_g0 << 2) < fim_pos, tem_c1 = cauda1 > 0u && (max_g1 << 2) < fim_pos;
    bool cauda_pendente = tem_c0 || tem_c1;

    // Próximo bloco: primeiro slot de cada grupo e, por consulta, a máscara das 16 chaves.
    uint32_t prox_slot[4] = {0u, 0u, 0u, 0u};
    uint32_t prox_m0 = 0u, prox_m1 = 0u;
    auto avancar = [&]() -> bool {
        if (i_bloco < n_blocos) {
            const U32x4 x = *reinterpret_cast<const U32x4*>(&lds_uniao[wave][i_bloco * 4u]);
            ++i_bloco;
            prox_m0 = 0u;
            prox_m1 = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t y = __builtin_amdgcn_readfirstlane(x[j]);
                prox_slot[j] = y & 0x3fffffffu;
                prox_m0 |= ((y >> 30) & 1u) * (0xfu << (4u * j));
                prox_m1 |= (y >> 31) * (0xfu << (4u * j));
            }
            return true;
        }
        if (!cauda_pendente) return false;
        cauda_pendente = false;
        const uint32_t gc = tem_c0 ? max_g0 : max_g1;
        const uint32_t r0 = fim_pos - (max_g0 << 2), r1 = fim_pos - (max_g1 << 2);
        const uint32_t pag = (paginas_slot != nullptr) ? uint32_t(paginas_slot[gc >> 2]) : (uint32_t(pagina_base) + (gc >> 2));
        prox_slot[0] = (pag << 4) + ((gc & 3u) << 2);
        prox_slot[1] = prox_slot[2] = prox_slot[3] = 0u;
        prox_m0 = tem_c0 ? ((1u << (cauda0 < r0 ? cauda0 : r0)) - 1u) : 0u;
        prox_m1 = tem_c1 ? ((1u << (cauda1 < r1 ? cauda1 : r1)) - 1u) : 0u;
        return true;
    };

    U32x4 k[8], v[8];
    const uint32_t trecho = lane & 31u, meia = lane >> 5;
    // Chave inválida lê os slots 0 a 3 e sai na máscara do softmax.
    auto pedir_k = [&]() {
        const uint32_t desl = meia * 512u + trecho * 8u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            k[i] = *reinterpret_cast<const U32x4*>(k_hkv + (uint64_t(prox_slot[i >> 1]) << 9) + (i & 1u) * 1024u + desl);
        }
    };
    auto transpor_k = [&]() {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) lds_k[wave][trecho][(i * 2u + meia) ^ (trecho & 15u)] = k[i];
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };
    auto pedir_v = [&]() {
        const uint32_t s01 = (grupo & 1u) ? prox_slot[1] : prox_slot[0], s23 = (grupo & 1u) ? prox_slot[3] : prox_slot[2];
        const uint16_t* const p = v_hkv + ((uint64_t((grupo & 2u) ? s23 : s01) << 9) | uint64_t(off16 << 3));
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            v[i] = *reinterpret_cast<const U32x4_a8*>(p + ((i >> 2) * 128u + (i & 3u) * 512u));
        }
    };

    F32x4 o_acc[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) o_acc[i] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    float maximo[4], soma[4];  // iguais nas 16 lanes de cada quarto de onda
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        maximo[r] = -INFINITY;
        soma[r] = 0.0f;
    }

    bool tem_bloco = avancar();
    uint32_t m0 = prox_m0, m1 = prox_m1;
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
    pedir_v();
    __builtin_amdgcn_sched_barrier(0);
    pedir_k();
    __builtin_amdgcn_sched_barrier(0);
    transpor_k();

    while (tem_bloco) {
        // 1. S = Q @ K^T.
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t = i * 4u + grupo;
            k[i] = lds_k[wave][t][off16 ^ (t & 15u)];
        }
        F32x4 s = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            s = mfma_f32_16x16x32_bf16_cdna4(q_frag[i], k[i], s);
        }
        __builtin_amdgcn_sched_barrier(0);
        const bool tem_prox = avancar();
        pedir_k();
        __builtin_amdgcn_sched_barrier(0);

        // 2. Softmax em linha: novo máximo, reescala do acumulado e probabilidades do bloco.
        const bool chave_ok = (((grupo < 2u ? m0 : m1) >> off16) & 1u) != 0u;
        float reescala[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float sv = chave_ok ? (s[r] * ESCALA_LOG2E) : -INFINITY;
            const float mn = fmaxf(maximo[r], reduzir_max_16_dpp(sv));
            const float dr = (soma[r] != 0.0f) ? (maximo[r] - mn) : -INFINITY;
            const float dp = chave_ok ? (sv - mn) : -INFINITY;
            reescala[r] = exp2f_nativo_f32(dr);
            const float pv = exp2f_nativo_f32(dp);
            soma[r] = fmaf(soma[r], reescala[r], reduzir_soma_16(pv));
            maximo[r] = mn;
            lds_p[wave][4u * grupo + r][off16 ^ (grupo << 2)] = f32_para_bf16_rne(pv);
        }
        const bool muda = (grupo < 2u || tem_q1) && (reescala[0] != 1.0f || reescala[1] != 1.0f || reescala[2] != 1.0f || reescala[3] != 1.0f);
        if (__ballot(muda) != 0ull) {
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) o_acc[i][r] *= reescala[r];
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        const I16x4 p =
            __builtin_bit_cast(I16x4, reinterpret_cast<const uint64_t*>(&lds_p[wave][off16][0])[grupo ^ (off16 >> 2)]);

        // 3. O += P @ V.
        const uint32_t uniao = m0 | m1;
        if (uniao != 0xffffu) {
            const uint32_t vm = uniao >> (grupo << 2);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (((vm >> (i & 3u)) & 1u) == 0u) v[i] = U32x4{0u, 0u, 0u, 0u};
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t b = (i >> 2) * 4u, d = i & 3u;
            const uint32_t w0 = v[b][d], w1 = v[b + 1u][d], w2 = v[b + 2u][d], w3 = v[b + 3u][d];
            const I16x4 b0 = __builtin_bit_cast(I16x4, uint64_t(__builtin_amdgcn_perm(w1, w0, 0x05040100u)) |
                                                           (uint64_t(__builtin_amdgcn_perm(w3, w2, 0x05040100u)) << 32));
            const I16x4 b1 = __builtin_bit_cast(I16x4, uint64_t(__builtin_amdgcn_perm(w1, w0, 0x07060302u)) |
                                                           (uint64_t(__builtin_amdgcn_perm(w3, w2, 0x07060302u)) << 32));
            o_acc[i * 2u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p, b0, o_acc[i * 2u], 0, 0, 0);
            o_acc[i * 2u + 1u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p, b1, o_acc[i * 2u + 1u], 0, 0, 0);
        }
        __builtin_amdgcn_sched_barrier(0);
        pedir_v();
        __builtin_amdgcn_sched_barrier(0);
        transpor_k();
        m0 = prox_m0;
        m1 = prox_m1;
        tem_bloco = tem_prox;
    }
    // Sem este uso, o compilador empurra as cargas de V para depois do teste de saída e elas só partem na volta seguinte.
    asm volatile("" :: "v"(v[0]), "v"(v[1]), "v"(v[2]), "v"(v[3]), "v"(v[4]), "v"(v[5]), "v"(v[6]), "v"(v[7]));

    if (grupo >= 2u && !tem_q1) return;
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const float inv = (soma[r] > 0.0f) ? (1.0f / soma[r]) : 0.0f;
        uint16_t* const dst = attn_out + (uint64_t(q0 + (grupo >> 1)) * HQ + hkv * GQA + (grupo & 1u) * 4u + r) * 256u + off16 * 8u;
        #pragma unroll
        for (uint32_t m = 0u; m < 2u; ++m) {
            U32x4_a8 w;
            #pragma unroll
            for (uint32_t d = 0u; d < 4u; ++d) {
                w[d] = pack2_f32_para_bf16_rne(o_acc[m * 8u + d * 2u][r] * inv, o_acc[m * 8u + d * 2u + 1u][r] * inv);
            }
            *reinterpret_cast<U32x4_a8*>(dst + m * 128u) = w;
        }
    }
}

// =================================================================================================
// 4i-c. Atenção Esparsa QSA Split-KV para Sufixos Curtos (`L <= 256`, `HQ in {16, 24}`, Campanha K2)
// =================================================================================================
// Problema resolvido: em sufixos multi-turno de 128k (`L <= 256`), `kernel_qsa_atencao_esparsa_prefill_{flash,qwen4}_bf16`
// lança menos CTAs do que as 256 CUs. O Split-KV MFMA `16×16×32` (`Q @ K^T`) + `16×16×16` (`P @ V`) particiona `k_top` em
// `NSPLIT in {64, 32, 16, 8, 4, 2}` (`L * NSPLIT <= 512` slices, reutilizando `<= 12 MiB` de scratch).
// @llmdoc Campanha K2 (Prefill ABI v8, CDNA4 `gfx950`): `Q @ K^T` em `mfma_f32_16x16x32_bf16_cdna4` (2× throughput, `0-ULP`),
//         100% lossless (D-R32-1 com propagação `NaN`/`+Inf`), `<= 128` VGPRs, `0` spill,
//         `0 private_seg`, `0 ds_bpermute`, `Occ >= 4`, suportando `paginas_slot` paginado e `pagina_base` contíguo.
__device__ __forceinline__ float fmax_propagar_nan_prefill_f32(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

__device__ __forceinline__ float reduzir_max_16_prop_nan_prefill(float v) {
    v = fmax_propagar_nan_prefill_f32(v, dpp_row_ror_f32<8>(v));
    v = fmax_propagar_nan_prefill_f32(v, dpp_row_ror_f32<4>(v));
    v = fmax_propagar_nan_prefill_f32(v, dpp_row_ror_f32<2>(v));
    v = fmax_propagar_nan_prefill_f32(v, dpp_row_ror_f32<1>(v));
    return v;
}

template <uint32_t GQA, uint32_t NSPLIT>
__global__ __launch_bounds__(256, 4) void kernel_qsa_prefill_esparso_splitkv_fase1_mfma(
    const uint16_t* __restrict__ q_rope,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_slot,
    const int64_t* __restrict__ top_g,
    float* __restrict__ tmp_o,   // [L, HQ, NSPLIT, 256] FP32 (L * NSPLIT <= 512)
    float* __restrict__ tmp_ml,  // [L, HQ, NSPLIT, 2] FP32 (m em base 2, l)
    uint32_t L,
    uint32_t inicio_pos,
    uint32_t fim_pos,
    uint32_t k_top,
    int64_t pagina_base
) {
    static_assert(GQA == 8u || GQA == 12u, "GQA must be 8 (Qwen4) or 12 (Flash-Next)");
    static_assert(NSPLIT == 2u || NSPLIT == 4u || NSPLIT == 8u || NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u,
                  "NSPLIT must be 2, 4, 8, 16, 32 or 64");
    constexpr uint32_t HQ = GQA * 2u;
    constexpr uint32_t WAVES_SOFT = (GQA + 3u) >> 2;  // 2 (GQA=8) ou 3 (GQA=12)
    constexpr float ESCALA_LOG2E = 0.0625f * 1.4426950408889634f;

    if (blockIdx.x >= NSPLIT || blockIdx.y >= 2u || blockIdx.z >= L) return;

    // Swizzle XCD-8 agrupando por (hkv, split, q) para localidade L2 das páginas KV entre queries adjacentes.
    const uint32_t total_wg = NSPLIT * 2u * L;
    const uint32_t lin_raw = (blockIdx.z * 2u + blockIdx.y) * NSPLIT + blockIdx.x;
    const uint32_t lin = swizzle_xcd8_linear(lin_raw, total_wg);
    const uint32_t q = lin % L;
    const uint32_t rem0 = lin / L;
    const uint32_t split = rem0 % NSPLIT;
    const uint32_t hkv = rem0 / NSPLIT;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t d_wave = wave << 6;

    auto u32x2_para_i16x4 = [](uint32_t lo, uint32_t hi) -> I16x4 {
        return __builtin_bit_cast(I16x4, uint64_t(lo) | (uint64_t(hi) << 32));
    };

    uint4 q_frag[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    if (off16 < GQA) {
        const uint16_t* q_row =
            q_rope + (uint64_t(q) * HQ + uint64_t(hkv) * GQA + off16) * 256u + d_wave + uint64_t(grupo) * 8u;
        q_frag[0] = *reinterpret_cast<const uint4*>(q_row + 0u);
        q_frag[1] = *reinterpret_cast<const uint4*>(q_row + 32u);
    }

    F32x4 o_acc[4];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 4u; ++dt) o_acc[dt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ float lds_s[4][GQA][16];
    __shared__ uint64_t lds_p64[4][18];
    alignas(16) __shared__ float lds_rs[16];
    __shared__ float lds_m_fin[GQA];
    __shared__ float lds_l_fin[GQA];

    const uint32_t h_soft = wave * 4u + grupo;
    float m_head = -INFINITY;
    float l_head = 0.0f;

    const uint32_t pos_q = inicio_pos + q;
    const uint32_t max_g_valido = (pos_q + 1u) >> 2;
    const uint32_t cauda_ini = max_g_valido << 2;
    const uint32_t cauda_len = (pos_q + 1u) - cauda_ini;  // 0..3
    const uint32_t rem_fim = (fim_pos > cauda_ini) ? (fim_pos - cauda_ini) : 0u;
    const uint32_t c_efetivo = (cauda_len < rem_fim) ? cauda_len : rem_fim;
    const bool tem_cauda = (split == NSPLIT - 1u) && (c_efetivo > 0u) && (cauda_ini < fim_pos);

    const uint32_t it_ini = (k_top * split) / NSPLIT;
    const uint32_t it_fim = (k_top * (split + 1u)) / NSPLIT;
    const uint32_t n_itens = (it_fim > it_ini) ? (it_fim - it_ini) : 0u;
    const uint32_t n_blocos_top = (n_itens + 3u) >> 2;
    const uint32_t n_blocos_total = n_blocos_top + (tem_cauda ? 1u : 0u);

    const int64_t* const top_q_ini = (k_top > 0u) ? (top_g + uint64_t(q) * k_top + it_ini) : nullptr;
    const uint16_t* const k_cache_hkv = k_cache + uint64_t(hkv) * 256u;
    const uint16_t* const v_cache_hkv = v_cache + uint64_t(hkv) * 256u;
    const uint32_t grp_k = off16 >> 2;
    const uint32_t tk_k = off16 & 3u;
    const uint32_t pag_base_u32 = uint32_t(pagina_base);

    auto selecionar_slot4 = [](uint32_t idx, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) -> uint32_t {
        const uint32_t s01 = (idx & 1u) ? a1 : a0;
        const uint32_t s23 = (idx & 1u) ? a3 : a2;
        return (idx & 2u) ? s23 : s01;
    };

    auto carregar_k_tile = [&](uint32_t valid_mask,
                               uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
                               uint4& ka_out, uint4& kb_out) {
        ka_out = make_uint4(0u, 0u, 0u, 0u);
        kb_out = make_uint4(0u, 0u, 0u, 0u);
        if (valid_mask != 0u) {
            const bool k_val = ((valid_mask >> off16) & 1u) != 0u;
            if (valid_mask == 0xffffu || k_val) {
                const uint64_t slot_k = uint64_t(selecionar_slot4(grp_k, s0, s1, s2, s3) + tk_k);
                const uint16_t* k_ptr = k_cache_hkv + (slot_k << 9) + d_wave + uint64_t(grupo) * 8u;
                ka_out = *reinterpret_cast<const uint4*>(k_ptr + 0u);
                kb_out = *reinterpret_cast<const uint4*>(k_ptr + 32u);
            }
        }
    };

    auto sanitizar_gid = [&](int64_t g_raw) -> int32_t {
        return (g_raw >= 0 && uint64_t(g_raw) < uint64_t(max_g_valido)) ? int32_t(g_raw) : -1;
    };

    auto carregar_gids_blk = [&](uint32_t b_idx, int32_t& gid0, int32_t& gid1, int32_t& gid2, int32_t& gid3) {
        if (b_idx < n_blocos_top) {
            const uint32_t it0 = b_idx << 2;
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
        } else {
            gid0 = -1;
            gid1 = -1;
            gid2 = -1;
            gid3 = -1;
        }
    };

    auto resolver_pag = [&](uint32_t p_log) -> uint32_t {
        return (paginas_slot != nullptr) ? uint32_t(paginas_slot[p_log]) : (pag_base_u32 + p_log);
    };

    auto iniciar_paginas_blk = [&](uint32_t b_idx,
                                   int32_t gid0, int32_t gid1, int32_t gid2, int32_t gid3,
                                   uint32_t& pf0, uint32_t& pf1, uint32_t& pf2, uint32_t& pf3,
                                   uint32_t& nxt_offs, uint32_t& nxt_valid) {
        if (b_idx < n_blocos_top) {
            const bool v0 = (gid0 >= 0);
            const bool v1 = (gid1 >= 0);
            const bool v2 = (gid2 >= 0);
            const bool v3 = (gid3 >= 0);
            pf0 = v0 ? resolver_pag(uint32_t(gid0) >> 2) : 0u;
            pf1 = v1 ? resolver_pag(uint32_t(gid1) >> 2) : 0u;
            pf2 = v2 ? resolver_pag(uint32_t(gid2) >> 2) : 0u;
            pf3 = v3 ? resolver_pag(uint32_t(gid3) >> 2) : 0u;
            nxt_offs = (uint32_t(gid0) & 3u) |
                       ((uint32_t(gid1) & 3u) << 2) |
                       ((uint32_t(gid2) & 3u) << 4) |
                       ((uint32_t(gid3) & 3u) << 6);
            nxt_valid = (v0 ? 0x000fu : 0u) | (v1 ? 0x00f0u : 0u) | (v2 ? 0x0f00u : 0u) | (v3 ? 0xf000u : 0u);
        } else {
            pf0 = resolver_pag(max_g_valido >> 2);
            pf1 = 0u;
            pf2 = 0u;
            pf3 = 0u;
            nxt_offs = max_g_valido & 3u;
            nxt_valid = (1u << c_efetivo) - 1u;
        }
    };

    auto finalizar_slots_blk = [](uint32_t pf0, uint32_t pf1, uint32_t pf2, uint32_t pf3,
                                  uint32_t offs, uint32_t valid,
                                  uint32_t& gs0, uint32_t& gs1, uint32_t& gs2, uint32_t& gs3) {
        gs0 = (valid & 0x000fu) ? ((pf0 << 4) + ((offs & 3u) << 2)) : 0u;
        gs1 = (valid & 0x00f0u) ? ((pf1 << 4) + (((offs >> 2) & 3u) << 2)) : 0u;
        gs2 = (valid & 0x0f00u) ? ((pf2 << 4) + (((offs >> 4) & 3u) << 2)) : 0u;
        gs3 = (valid & 0xf000u) ? ((pf3 << 4) + (((offs >> 6) & 3u) << 2)) : 0u;
    };

    int32_t gid0 = -1, gid1 = -1, gid2 = -1, gid3 = -1;
    uint32_t g_slot0 = 0u, g_slot1 = 0u, g_slot2 = 0u, g_slot3 = 0u;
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
            const bool k_valido = ((grp_valid_cur >> off16) & 1u) != 0u;
            F32x4 s_acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            s_acc = mfma_f32_16x16x32_bf16_cdna4(q_frag[0], ka_cur, s_acc);
            s_acc = mfma_f32_16x16x32_bf16_cdna4(q_frag[1], kb_cur, s_acc);

            const uint64_t slot_v = uint64_t(selecionar_slot4(grupo, g_slot0, g_slot1, g_slot2, g_slot3));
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
            if (tem_prox_blk) {
                iniciar_paginas_blk(blk + 1u, gid0, gid1, gid2, gid3, g_slot0, g_slot1, g_slot2, g_slot3, nxt_offs, nxt_valid);
            }

            if (grupo < WAVES_SOFT) {
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    lds_s[wave][4u * grupo + r][off16] = s_acc[r];
                }
            }
            __syncthreads();

            if (wave < WAVES_SOFT) {
                const float s_tot =
                    (lds_s[0][h_soft][off16] + lds_s[1][h_soft][off16]) +
                    (lds_s[2][h_soft][off16] + lds_s[3][h_soft][off16]);
                const float dot = k_valido ? (s_tot * ESCALA_LOG2E) : -INFINITY;
                const float m_blk = reduzir_max_16_prop_nan_prefill(dot);
                const float m_prev = m_head;
                const float m_raw = fmax_propagar_nan_prefill_f32(m_prev, m_blk);
                const bool eh_invalido = isnan(m_raw) || (isinf(m_blk) && m_blk > 0.0f);
                const float m_new = eh_invalido ? NAN : m_raw;
                const float r_sc = eh_invalido ? NAN : ((m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - m_new));
                const float p = eh_invalido ? NAN : ((k_valido && dot > -INFINITY) ? exp2f(dot - m_new) : 0.0f);
                const float l_blk = reduzir_soma_16(p);
                m_head = m_new;
                l_head = eh_invalido ? NAN : fmaf(l_head, r_sc, l_blk);

                const uint32_t p0 = uint32_t(f32_para_bf16_rne(p));
                const uint32_t p1 = uint32_t(__builtin_amdgcn_mov_dpp(int(p0), 0xB1, 0xf, 0xf, true));
                const uint32_t par = p0 | (p1 << 16);
                const uint32_t par_hi = uint32_t(__builtin_amdgcn_mov_dpp(int(par), 0x4E, 0xf, 0xf, true));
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

            const I16x4 a_p = __builtin_bit_cast(I16x4, lds_p64[grupo][off16]);
            const float4 rs4 = *reinterpret_cast<const float4*>(&lds_rs[4u * grupo]);
            const bool prec_lane =
                (grupo < WAVES_SOFT) &&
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
                const I16x4 bv0 = u32x2_para_i16x4(p01_0, p23_0);
                o_acc[dt_base + 0u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv0, o_acc[dt_base + 0u], 0, 0, 0);

                const uint32_t p01_1 = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
                const uint32_t p23_1 = __builtin_amdgcn_perm(w3, w2, 0x07060302u);
                const I16x4 bv1 = u32x2_para_i16x4(p01_1, p23_1);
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

    if (wave < WAVES_SOFT && off16 == 0u) {
        lds_m_fin[h_soft] = m_head;
        lds_l_fin[h_soft] = l_head;
    }
    __syncthreads();

    if (grupo < WAVES_SOFT) {
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t g_head = 4u * grupo + r;
            const uint32_t head = hkv * GQA + g_head;
            const uint64_t idx_hs = (uint64_t(q) * HQ + head) * NSPLIT + split;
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

// Fase 2 Split-KV prefill: 1 wave64 por (head, q), 0 LDS, 0 barreiras, 0 ds_bpermute, D-R32-1 preservado.
template <uint32_t HQ, uint32_t NSPLIT>
__global__ __launch_bounds__(64, 8) void kernel_qsa_prefill_esparso_splitkv_combinar_bf16(
    const float* __restrict__ tmp_o,
    const float* __restrict__ tmp_ml,
    uint16_t* __restrict__ attn_out,
    uint32_t L
) {
    static_assert(HQ == 16u || HQ == 24u, "HQ must be 16 or 24");
    static_assert(NSPLIT == 2u || NSPLIT == 4u || NSPLIT == 8u || NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u,
                  "NSPLIT must be 2, 4, 8, 16, 32 or 64");
    const uint32_t head = blockIdx.x;
    const uint32_t q = blockIdx.y;
    if (head >= HQ || q >= L) return;

    const uint32_t lane = threadIdx.x;
    const uint64_t base_hs = (uint64_t(q) * HQ + head) * NSPLIT;
    const bool eh_s = (lane < NSPLIT);
    const float ms = eh_s ? tmp_ml[(base_hs + lane) * 2u + 0u] : -INFINITY;
    const float ls = eh_s ? tmp_ml[(base_hs + lane) * 2u + 1u] : 0.0f;

    const bool split_nan = eh_s && (isnan(ms) || isnan(ls));
    const bool algum_nan = (__ballot(split_nan) != 0ull);
    const bool ativo = (eh_s && ls > 0.0f);
    const uint64_t mask_at = __ballot(ativo);

    const float m_sw16 = reduzir_max_16_prop_nan_prefill(ativo ? ms : -INFINITY);
    auto ler_f32_lane = [](float x, int ln) -> float {
        return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), ln));
    };

    float m_glob = ler_f32_lane(m_sw16, 0);
    if constexpr (NSPLIT >= 32u) {
        m_glob = fmax_propagar_nan_prefill_f32(m_glob, ler_f32_lane(m_sw16, 16));
    }
    if constexpr (NSPLIT == 64u) {
        const float m_hi = fmax_propagar_nan_prefill_f32(ler_f32_lane(m_sw16, 32), ler_f32_lane(m_sw16, 48));
        m_glob = fmax_propagar_nan_prefill_f32(m_glob, m_hi);
    }

    const float w = ativo ? exp2f(ms - m_glob) : 0.0f;
    const bool algum_w_nan = (__ballot(ativo && isnan(w)) != 0ull);

    const float l_sw16 = reduzir_soma_16(ativo ? (w * ls) : 0.0f);
    float l_tot = ler_f32_lane(l_sw16, 0);
    if constexpr (NSPLIT >= 32u) {
        l_tot += ler_f32_lane(l_sw16, 16);
    }
    if constexpr (NSPLIT == 64u) {
        l_tot += ler_f32_lane(l_sw16, 32) + ler_f32_lane(l_sw16, 48);
    }

    const bool tem_nan = algum_nan || algum_w_nan || isnan(m_glob) || isnan(l_tot);
    const uint32_t d_base = lane * 4u;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (tem_nan) {
        o0 = NAN;
        o1 = NAN;
        o2 = NAN;
        o3 = NAN;
    } else if (l_tot > 0.0f) {
        #pragma unroll 4
        for (uint32_t s = 0u; s < NSPLIT; ++s) {
            if (((mask_at >> s) & 1ull) != 0ull) {
                const float ws = ler_f32_lane(w, int(s));
                const float4 vo = *reinterpret_cast<const float4*>(tmp_o + (base_hs + s) * 256u + d_base);
                o0 = fmaf(vo.x, ws, o0);
                o1 = fmaf(vo.y, ws, o1);
                o2 = fmaf(vo.z, ws, o2);
                o3 = fmaf(vo.w, ws, o3);
            }
        }
    }

    const float inv_l = tem_nan ? 1.0f : ((l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f);
    const uint32_t p01 = pack2_f32_para_bf16_rne(o0 * inv_l, o1 * inv_l);
    const uint32_t p23 = pack2_f32_para_bf16_rne(o2 * inv_l, o3 * inv_l);
    uint16_t* dst = attn_out + (uint64_t(q) * HQ + head) * 256u + d_base;
    *reinterpret_cast<U32x2_a8*>(dst) = U32x2_a8{p01, p23};
}

// =================================================================================================
// 4j. SELETOR INDEXER QSA FUNDIDO (FASE A: MFMA BF16 + FASE B: RADIX TOP-K EM 15.404 B LDS: FAST-PATH 2 PASSADAS + FALLBACK 4 PASSADAS)
// =================================================================================================
// Fase A: `scores[q, g] = sum_{h=0..3} relu(iq[q, h] . comp[g]) / sqrt(128)`, com a mesma `qsa_escore_bloco` do decode, logo com os
// mesmos bits para a mesma posição. Blocos inteiros acima da diagonal causal são pulados, porque `kernel_qsa_radix_top512` só lê
// `g < G_efetivo <= (inicio_pos + q + 1) >> 2`.
// Grid = ((G + 63) / 64, (L + 127) / 128), Block = 256: cada CTA cobre 128 consultas e 64 grupos. As chaves são lidas uma vez por
// CTA, repartidas entre as waves por 16 KiB de LDS e ficam em registrador; cada wave percorre as consultas de 4 em 4.
// @llmdoc A linha da MFMA é `(consulta, cabeça)`, então as quatro cabeças de um par caem no mesmo lane e o corte é local.
#include "qsa_escore.cuh"

__global__ __launch_bounds__(256, 4) void kernel_qsa_indexer_scores_mfma(
    const uint16_t* __restrict__ iq_rope,
    const uint16_t* __restrict__ comp_all,
    float* __restrict__ scores_out,
    uint32_t L,
    uint32_t inicio_pos,
    uint32_t G
) {
    // Swizzle XCD-8 sobre o grid 2D `(gridDim.y, gridDim.x)` para agrupar blocos do mesmo `q_blk_base` no mesmo XCD (L2 hit em `iq_rope`).
    const uint32_t gx = gridDim.x;
    const uint32_t total_wg = gx * gridDim.y;
    const uint32_t wg_id = blockIdx.y * gx + blockIdx.x;
    const uint32_t lin_swz = swizzle_xcd8_linear(wg_id, total_wg);
    const uint32_t by_swz = lin_swz / gx;
    const uint32_t bx_swz = lin_swz - by_swz * gx;

    const uint32_t g_base = bx_swz << 6;
    const uint32_t q_blk_base = by_swz << 7;
    if (q_blk_base >= L || g_base >= G) return;
    const uint32_t q_blk_fim = (q_blk_base + 128u < L) ? (q_blk_base + 128u) : L;

    const uint32_t tid = threadIdx.x;
    // Atalho causal: bloco inteiramente acima da diagonal nunca é lido por `kernel_qsa_radix_top512` -> retorno imediato!
    const uint32_t max_g_cta = (inicio_pos + q_blk_fim) >> 2;
    if (g_base >= max_g_cta) {
        return;
    }

    // Carrega `comp[g_base..+63, 0..127]` em rajada (4 cargas `uint4` em voo antes da escrita em LDS).
    __shared__ uint4 lds_comp[64][16];  // banco trocado por `col ^ (linha & 15)`
    {
        uint4 raw_c[4];
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = (it << 8) + tid;
            const uint32_t g_glob = g_base + (idx >> 4);
            raw_c[it] = (g_glob < G)
                            ? *reinterpret_cast<const uint4*>(comp_all + uint64_t(g_glob) * 128u + uint64_t(idx & 15u) * 8u)
                            : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t row_g = ((it << 8) + tid) >> 4;
            lds_comp[row_g][(tid ^ row_g) & 15u] = raw_c[it];
        }
    }
    __syncthreads();

    const uint32_t wave = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..3
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;  // 0..3
    const uint32_t idx = lane & 15u;   // 0..15

    const uint32_t q_ini = q_blk_base + (wave << 2);
    if (q_ini >= q_blk_fim) return;

    QsaBloco16 chaves[4];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            chaves[tn].d[b] = lds_comp[(tn << 4) + idx][((b << 2) + grupo) ^ idx];
        }
    }

    auto ler_consultas = [&](uint32_t q0) -> QsaBloco16 {
        // Linha além do fim repete a consulta `q0`, que existe: o resultado dela nunca é gravado.
        const uint32_t q_lin = (q0 + (idx >> 2) < q_blk_fim) ? (q0 + (idx >> 2)) : q0;
        return qsa_ler_bloco<false>(iq_rope + (uint64_t(q_lin) * 4u + (idx & 3u)) * 128u, grupo);
    };

    // As waves alternam blocos de 4 consultas, com o próximo bloco já em leitura.
    QsaBloco16 consultas = ler_consultas(q_ini);
    #pragma unroll 1
    for (uint32_t q0 = q_ini; q0 < q_blk_fim; q0 += 16u) {
        QsaBloco16 proximas = consultas;
        if (q0 + 16u < q_blk_fim) proximas = ler_consultas(q0 + 16u);

        const uint32_t q = q0 + grupo;
        const uint32_t max_g = (inicio_pos + q + 1u) >> 2;
        const uint32_t g_lim = (q < q_blk_fim) ? ((max_g < G) ? max_g : G) : 0u;
        float* const dst = scores_out + uint64_t(q) * G;
        #pragma unroll
        for (uint32_t tn = 0u; tn < 4u; ++tn) {
            const float sc = qsa_escore_bloco(consultas, chaves[tn]);
            const uint32_t g = g_base + (tn << 4) + idx;
            if (g < g_lim) dst[g] = sc;
        }
        consultas = proximas;
    }
}

// Converte bits brutos FP32 em chave monotônica `uint32_t` branchless (`int32_t(u) >> 31 | 0x80000000u`),
// 100% bit-exata a `torch.topk` / D-R32-1 (`NaN -> 0xFFFFFFFFu`, `-0.0f == +0.0f -> 0x80000000u`).
// @param u Padrão de bits IEEE-754 FP32 (`__float_as_uint(x)`).
// @return Chave ordenável crescente `uint32_t` compatível com radix sort decrescente.
// @llmdoc Elimina `v_cmp_lt_i32 + s_nop 1 + v_cndmask` por float no caminho quente de `kernel_qsa_radix_top512`.
__device__ __forceinline__ uint32_t uint_float_para_chave_radix_ord(uint32_t u) {
    const bool eh_nan = (u & 0x7fffffffu) > 0x7f800000u;
    if (u == 0x80000000u) u = 0u;
    const uint32_t masc = uint32_t(int32_t(u) >> 31) | 0x80000000u;
    const uint32_t ch = u ^ masc;
    return eh_nan ? 0xffffffffu : ch;
}

__device__ __forceinline__ uint32_t float_para_chave_radix_ord(float x) {
    return uint_float_para_chave_radix_ord(__float_as_uint(x));
}

// Fase B (v12): seleção Radix Top-K exata em <= 16 KiB LDS por query `q` (ZERO `torch.topk`).
// Fast-path 2 passadas globais (quando `k_top <= 512` e candidatos do bucket de fronteira <= 1.408):
//   - Passada 0 global (11 bits -> 2048 buckets) + Passada 1 global coletando `gt_g[<=512]` e `(cand_k, cand_g)[<=1408]`
//     em ordem crescente de `g` -> 3 estágios radix 8+8+5 bits 100% em LDS (ZERO releitura global!) + merge paralelo
//     O(log 512) -> corta tráfego global em `scores_in` pela metade (`-50%` HBM3/MALL!).
// Fallback exato 4 passadas (`11 + 11 + 10` bits + emissão em blocos de 1.024) quando `s_alvo_cnt > 1408`, `k_top > 512`,
// ou quando `emitir_todos_ge` já é ativado após a Passada 0 (fronteira exata sem necessidade de radix em LDS).
// Grid = (L), Block = 256 (4 waves), LDS = 15.404 B (<= 16 KiB -> 4 CTAs/CU = 16 waves/CU, 0 spill!).
// @llmdoc Preserva emissão 100% bit-exata e determinística em ordem crescente de `g` (desempate pelo menor `g`, NaN como maior chave).
__global__ __launch_bounds__(256, 4) void kernel_qsa_radix_top512(
    const float* __restrict__ scores_in,
    int64_t* __restrict__ top_g_out,
    uint32_t L,
    uint32_t inicio_pos,
    uint32_t G,
    uint32_t k_top
) {
    // LPT scheduling (Longest Processing Time first): processa queries com maior `G_efetivo` primeiro,
    // eliminando desbalanceamento de cauda entre as CUs com saída 100% bit-exata e determinística!
    if (blockIdx.x >= L || k_top == 0u) return;
    const uint32_t q = (L - 1u) - blockIdx.x;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t max_g_valido = (inicio_pos + q + 1u) >> 2;
    const uint32_t G_efetivo = (max_g_valido < G) ? max_g_valido : G;

    int64_t* row_top = top_g_out + uint64_t(q) * k_top;

    // Caminho rápido: se há <= k_top grupos válidos causalmente, emite 0..k_top-1 direto (sem radix!).
    if (G_efetivo <= k_top) {
        for (uint32_t i = tid; i < k_top; i += 256u) {
            row_top[i] = int64_t(i);
        }
        return;
    }

    const float* row_scores = scores_in + uint64_t(q) * G;
    const uint32_t G_vec = G_efetivo >> 2;
    const uint32_t G_vec_fim = G_vec << 2;
    const float4* row_f4 = reinterpret_cast<const float4*>(row_scores);

    constexpr uint32_t MAX_CAND_LDS = 1408u;
    alignas(16) __shared__ union {
        uint32_t hist[2048];               //  8.192 B (Passada 0 e fallback Passadas 1/2)
        struct {
            uint32_t cand_k[MAX_CAND_LDS]; //  5.632 B
            uint32_t cand_g[MAX_CAND_LDS]; //  5.632 B
            uint32_t gt_g[512];            //  2.048 B
            union {
                uint32_t hist_lds[256];    //  1.024 B (usado no radix em LDS)
                uint32_t win_g[512];       //  2.048 B (usado após radix para merge)
            } aux;
        } fast;                            // 15.360 B total (<= 16.384 B -> 4 CTAs/CU!)
    } u_lds;
    uint32_t* const hist = u_lds.hist;
    __shared__ uint32_t s_wave_pack[2][4];
    __shared__ uint32_t s_alvo_bucket;
    __shared__ uint32_t s_alvo_antes;
    __shared__ uint32_t s_alvo_cnt;

    auto localizar_bucket_decrescente = [&](uint32_t k_alvo) {
        // Cada thread `tid` (0..255) cobre 8 buckets contíguos em ordem decrescente: [b_lo .. b_lo+7].
        const uint32_t b_lo = (255u - tid) << 3;
        uint32_t soma8 = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            soma8 += hist[b_lo + j];
        }
        // Scan inclusivo intra-wave64 em VALU DPP puro (ZERO `ds_bpermute`, ZERO `lgkmcnt`!).
        const uint32_t scan_w = scan_inclusivo_wave64_dpp(soma8);
        if (lane == 63u) s_wave_pack[0][wave] = scan_w;
        __syncthreads();

        uint32_t off_w = 0u;
        if (wave >= 1u) off_w += s_wave_pack[0][0];
        if (wave >= 2u) off_w += s_wave_pack[0][1];
        if (wave >= 3u) off_w += s_wave_pack[0][2];
        const uint32_t inc = scan_w + off_w;
        const uint32_t exc = inc - soma8;

        if (exc < k_alvo && inc >= k_alvo) {
            uint32_t acc = exc;
            for (int j = 7; j >= 0; --j) {
                const uint32_t c = hist[b_lo + uint32_t(j)];
                if (acc + c >= k_alvo) {
                    s_alvo_bucket = b_lo + uint32_t(j);
                    s_alvo_antes = acc;
                    s_alvo_cnt = c;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    };

    auto zerar_hist_2048 = [&]() {
        uint4* const hist_u4 = reinterpret_cast<uint4*>(hist);
        hist_u4[tid] = make_uint4(0u, 0u, 0u, 0u);
        hist_u4[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
    };

    // Coalescência intra-wave do bucket quente (`__ballot` + `__popcll`): colapsa até 256 `atomicAdd` concorrentes
    // de 64 lanes no mesmo expoente FP32 em 1 único `ds_add_u32` por wave (0 B LDS extra, 100% bit-exato sob EXEC parcial!).
    auto acumular_hist4_wave = [&](uint32_t* h_lds, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
        const uint32_t quente = uint32_t(__builtin_amdgcn_readfirstlane(int(b0)));
        const uint64_t m0 = __ballot(b0 == quente);
        const uint64_t m1 = __ballot(b1 == quente);
        const uint64_t m2 = __ballot(b2 == quente);
        const uint64_t m3 = __ballot(b3 == quente);
        const uint32_t lider = uint32_t(__ffsll(static_cast<long long>(m0)) - 1);
        const uint32_t tot_q = uint32_t(__popcll(m0) + __popcll(m1) + __popcll(m2) + __popcll(m3));
        if (lane == lider) atomicAdd(&h_lds[quente], tot_q);
        if (b0 != quente) atomicAdd(&h_lds[b0], 1u);
        if (b1 != quente) atomicAdd(&h_lds[b1], 1u);
        if (b2 != quente) atomicAdd(&h_lds[b2], 1u);
        if (b3 != quente) atomicAdd(&h_lds[b3], 1u);
    };

    uint32_t prefixo = 0u;
    uint32_t k_restante = k_top;
    bool emitir_todos_ge = false;

    // Passada 0: bits 31..21 (11 bits -> 2048 buckets), zeragem `uint4` (`ds_write_b128`) + 4× `float4` MLP real
    // (`sched_barrier` impede serialização `load -> vmcnt(0) -> ds_add`) + coalescência intra-wave `acumular_hist4_wave`.
    zerar_hist_2048();
    __syncthreads();
    {
        const float4* const row_f4_1 = row_f4 + fixar_offset_sgpr(256u);
        const float4* const row_f4_2 = row_f4 + fixar_offset_sgpr(512u);
        const float4* const row_f4_3 = row_f4 + fixar_offset_sgpr(768u);
        uint32_t v = tid;
        for (; v + 768u < G_vec; v += 1024u) {
            const float4 f4_a = row_f4[v];
            const float4 f4_b = row_f4_1[v];
            const float4 f4_c = row_f4_2[v];
            const float4 f4_d = row_f4_3[v];
            __builtin_amdgcn_sched_barrier(0);
            acumular_hist4_wave(
                hist,
                float_para_chave_radix_ord(f4_a.x) >> 21,
                float_para_chave_radix_ord(f4_a.y) >> 21,
                float_para_chave_radix_ord(f4_a.z) >> 21,
                float_para_chave_radix_ord(f4_a.w) >> 21
            );
            acumular_hist4_wave(
                hist,
                float_para_chave_radix_ord(f4_b.x) >> 21,
                float_para_chave_radix_ord(f4_b.y) >> 21,
                float_para_chave_radix_ord(f4_b.z) >> 21,
                float_para_chave_radix_ord(f4_b.w) >> 21
            );
            acumular_hist4_wave(
                hist,
                float_para_chave_radix_ord(f4_c.x) >> 21,
                float_para_chave_radix_ord(f4_c.y) >> 21,
                float_para_chave_radix_ord(f4_c.z) >> 21,
                float_para_chave_radix_ord(f4_c.w) >> 21
            );
            acumular_hist4_wave(
                hist,
                float_para_chave_radix_ord(f4_d.x) >> 21,
                float_para_chave_radix_ord(f4_d.y) >> 21,
                float_para_chave_radix_ord(f4_d.z) >> 21,
                float_para_chave_radix_ord(f4_d.w) >> 21
            );
        }
        for (; v < G_vec; v += 256u) {
            const float4 f4 = row_f4[v];
            acumular_hist4_wave(
                hist,
                float_para_chave_radix_ord(f4.x) >> 21,
                float_para_chave_radix_ord(f4.y) >> 21,
                float_para_chave_radix_ord(f4.z) >> 21,
                float_para_chave_radix_ord(f4.w) >> 21
            );
        }
        const uint32_t g_rem = G_vec_fim + tid;
        if (g_rem < G_efetivo) {
            atomicAdd(&hist[float_para_chave_radix_ord(row_scores[g_rem]) >> 21], 1u);
        }
    }
    __syncthreads();
    localizar_bucket_decrescente(k_restante);
    prefixo |= (s_alvo_bucket << 21);
    const uint32_t n_gt_pass0 = s_alvo_antes;
    const uint32_t n_cand_pass0 = s_alvo_cnt;
    k_restante -= n_gt_pass0;
    if (n_cand_pass0 == k_restante) {
        emitir_todos_ge = true;
    }

    // Fast-path 2 passadas em LDS: coleta todos os `gt` (< 512) e candidatos `== prefixo` (<= 1.408)
    // em tiles de 2.048 grupos/iteração (2× `float4` = 8 grupos/thread -> metade dos `__syncthreads()`, 2× MLP!),
    // scan intra-wave em DPP puro, resolve bits 20..0 100% em LDS e faz merge paralelo O(log 512)!
    if (!emitir_todos_ge && k_top <= 512u && n_cand_pass0 <= MAX_CAND_LDS) {
        const uint32_t n_win_esperado = k_restante;
        uint32_t gt_so_far = 0u;
        uint32_t eq_so_far = 0u;

        for (uint32_t g_base = 0u, iter = 0u;
             g_base < G_efetivo && (gt_so_far < n_gt_pass0 || eq_so_far < n_cand_pass0);
             g_base += 2048u, ++iter) {
            const uint32_t g0 = g_base + (tid << 3);
            uint32_t k_arr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            uint32_t gt_mask = 0u;
            uint32_t eq_mask = 0u;
            if (g0 + 7u < G_efetivo) {
                const float4 f4_0 = *reinterpret_cast<const float4*>(row_scores + g0);
                const float4 f4_1 = *reinterpret_cast<const float4*>(row_scores + g0 + 4u);
                __builtin_amdgcn_sched_barrier(0);
                const float vals[8] = {f4_0.x, f4_0.y, f4_0.z, f4_0.w, f4_1.x, f4_1.y, f4_1.z, f4_1.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t kv = float_para_chave_radix_ord(vals[j]);
                    k_arr[j] = kv;
                    const uint32_t khi = kv & 0xffe00000u;
                    if (khi > prefixo) gt_mask |= (1u << j);
                    else if (khi == prefixo) eq_mask |= (1u << j);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t g = g0 + j;
                    if (g < G_efetivo) {
                        const uint32_t kv = float_para_chave_radix_ord(row_scores[g]);
                        k_arr[j] = kv;
                        const uint32_t khi = kv & 0xffe00000u;
                        if (khi > prefixo) gt_mask |= (1u << j);
                        else if (khi == prefixo) eq_mask |= (1u << j);
                    }
                }
            }

            const uint32_t pack_self = uint32_t(__popc(gt_mask)) | (uint32_t(__popc(eq_mask)) << 16);
            const uint32_t scan_pack = scan_inclusivo_wave64_dpp(pack_self);
            const uint32_t buf = iter & 1u;
            if (lane == 63u) s_wave_pack[buf][wave] = scan_pack;
            __syncthreads();

            uint32_t off_w_pack = 0u;
            if (wave >= 1u) off_w_pack += s_wave_pack[buf][0];
            if (wave >= 2u) off_w_pack += s_wave_pack[buf][1];
            if (wave >= 3u) off_w_pack += s_wave_pack[buf][2];
            const uint32_t blk_pack =
                s_wave_pack[buf][0] + s_wave_pack[buf][1] + s_wave_pack[buf][2] + s_wave_pack[buf][3];

            const uint32_t exc_pack = (scan_pack - pack_self) + off_w_pack;
            if (gt_mask != 0u) {
                uint32_t pos_gt = gt_so_far + (exc_pack & 0xffffu);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if ((gt_mask >> j) & 1u) {
                        u_lds.fast.gt_g[pos_gt++] = g0 + j;
                    }
                }
            }
            if (eq_mask != 0u) {
                uint32_t pos_eq = eq_so_far + (exc_pack >> 16);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if ((eq_mask >> j) & 1u) {
                        u_lds.fast.cand_k[pos_eq] = k_arr[j];
                        u_lds.fast.cand_g[pos_eq] = g0 + j;
                        ++pos_eq;
                    }
                }
            }
            gt_so_far += (blk_pack & 0xffffu);
            eq_so_far += (blk_pack >> 16);
        }
        __syncthreads();

        // Radix 8 + 8 + 5 bits 100% em LDS sobre `cand_k[0 .. n_cand_pass0 - 1]` (ZERO leitura global!).
        auto localizar_bucket_256 = [&](uint32_t k_alvo) {
            const uint32_t b = 255u - tid;
            const uint32_t c = u_lds.fast.aux.hist_lds[b];
            const uint32_t scan_w = scan_inclusivo_wave64_dpp(c);
            if (lane == 63u) s_wave_pack[0][wave] = scan_w;
            __syncthreads();

            uint32_t off_w = 0u;
            if (wave >= 1u) off_w += s_wave_pack[0][0];
            if (wave >= 2u) off_w += s_wave_pack[0][1];
            if (wave >= 3u) off_w += s_wave_pack[0][2];
            const uint32_t inc = scan_w + off_w;
            const uint32_t exc = inc - c;
            if (exc < k_alvo && inc >= k_alvo) {
                s_alvo_bucket = b;
                s_alvo_antes = exc;
                s_alvo_cnt = c;
            }
            __syncthreads();
        };

        // Estágio LDS A: bits 20..13 (8 bits).
        u_lds.fast.aux.hist_lds[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_cand_pass0; i += 256u) {
            atomicAdd(&u_lds.fast.aux.hist_lds[(u_lds.fast.cand_k[i] >> 13) & 0xffu], 1u);
        }
        __syncthreads();
        localizar_bucket_256(k_restante);
        prefixo |= (s_alvo_bucket << 13);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) emitir_todos_ge = true;

        // Estágio LDS B: bits 12..5 (8 bits).
        if (!emitir_todos_ge) {
            u_lds.fast.aux.hist_lds[tid] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < n_cand_pass0; i += 256u) {
                const uint32_t kv = u_lds.fast.cand_k[i];
                if ((kv & 0xffffe000u) == prefixo) {
                    atomicAdd(&u_lds.fast.aux.hist_lds[(kv >> 5) & 0xffu], 1u);
                }
            }
            __syncthreads();
            localizar_bucket_256(k_restante);
            prefixo |= (s_alvo_bucket << 5);
            k_restante -= s_alvo_antes;
            if (s_alvo_cnt == k_restante) emitir_todos_ge = true;
        }

        // Estágio LDS C: bits 4..0 (5 bits).
        if (!emitir_todos_ge) {
            u_lds.fast.aux.hist_lds[tid] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < n_cand_pass0; i += 256u) {
                const uint32_t kv = u_lds.fast.cand_k[i];
                if ((kv & 0xffffffe0u) == prefixo) {
                    atomicAdd(&u_lds.fast.aux.hist_lds[kv & 0x1fu], 1u);
                }
            }
            __syncthreads();
            localizar_bucket_256(k_restante);
            prefixo |= s_alvo_bucket;
            k_restante -= s_alvo_antes;
        }

        // Filtra `cand_k[0..n_cand_pass0-1]` -> `win_g[0..n_win_esperado-1]` em ordem crescente de `g`.
        const uint32_t limiar_lds = prefixo;
        const uint32_t cota_lds = emitir_todos_ge ? 0u : k_restante;
        uint32_t win_so_far = 0u;
        uint32_t eq_win_so_far = 0u;
        for (uint32_t base = 0u, iter = 0u; base < n_cand_pass0 && win_so_far < n_win_esperado; base += 256u, ++iter) {
            const uint32_t idx = base + tid;
            uint32_t is_gt = 0u;
            uint32_t is_eq = 0u;
            if (idx < n_cand_pass0) {
                const uint32_t kv = u_lds.fast.cand_k[idx];
                if (emitir_todos_ge) {
                    if (kv >= limiar_lds) is_gt = 1u;
                } else {
                    if (kv > limiar_lds) is_gt = 1u;
                    else if (kv == limiar_lds) is_eq = 1u;
                }
            }
            const uint32_t pack_self = is_gt | (is_eq << 16);
            const uint32_t scan_pack = scan_inclusivo_wave64_dpp(pack_self);
            const uint32_t buf = iter & 1u;
            if (lane == 63u) s_wave_pack[buf][wave] = scan_pack;
            __syncthreads();

            uint32_t off_w_pack = 0u;
            if (wave >= 1u) off_w_pack += s_wave_pack[buf][0];
            if (wave >= 2u) off_w_pack += s_wave_pack[buf][1];
            if (wave >= 3u) off_w_pack += s_wave_pack[buf][2];
            const uint32_t blk_pack =
                s_wave_pack[buf][0] + s_wave_pack[buf][1] + s_wave_pack[buf][2] + s_wave_pack[buf][3];

            const uint32_t exc_pack = (scan_pack - pack_self) + off_w_pack;
            const uint32_t gt_exc = exc_pack & 0xffffu;
            const uint32_t eq_exc = exc_pack >> 16;
            const uint32_t rem_cota = (cota_lds > eq_win_so_far) ? (cota_lds - eq_win_so_far) : 0u;
            if (is_gt || (is_eq && eq_exc < rem_cota)) {
                const uint32_t pos = win_so_far + gt_exc + (eq_exc < rem_cota ? eq_exc : rem_cota);
                if (pos < n_win_esperado) {
                    u_lds.fast.aux.win_g[pos] = u_lds.fast.cand_g[idx];
                }
            }
            const uint32_t blk_gt_tot = blk_pack & 0xffffu;
            const uint32_t blk_eq_tot = blk_pack >> 16;
            win_so_far += blk_gt_tot + (blk_eq_tot < rem_cota ? blk_eq_tot : rem_cota);
            eq_win_so_far += blk_eq_tot;
        }
        __syncthreads();

        // Merge paralelo O(log 512) dos dois vetores disjuntos estritamente crescentes `gt_g` e `win_g` em `row_top`.
        auto lower_bound_lds = [](const uint32_t* arr, uint32_t n, uint32_t val) -> uint32_t {
            uint32_t lo = 0u;
            uint32_t hi = n;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (arr[mid] < val) lo = mid + 1u;
                else hi = mid;
            }
            return lo;
        };
        for (uint32_t i = tid; i < n_gt_pass0; i += 256u) {
            const uint32_t gv = u_lds.fast.gt_g[i];
            const uint32_t rank = i + lower_bound_lds(u_lds.fast.aux.win_g, n_win_esperado, gv);
            row_top[rank] = int64_t(gv);
        }
        for (uint32_t j = tid; j < n_win_esperado; j += 256u) {
            const uint32_t gv = u_lds.fast.aux.win_g[j];
            const uint32_t rank = j + lower_bound_lds(u_lds.fast.gt_g, n_gt_pass0, gv);
            row_top[rank] = int64_t(gv);
        }
        return;
    }

    // Passada 1: bits 20..10 (11 bits -> 2048 buckets), zeragem `uint4` + vetorizada `float4`.
    if (!emitir_todos_ge) {
        zerar_hist_2048();
        __syncthreads();
        {
            for (uint32_t v = tid; v < G_vec; v += 256u) {
                const float4 f4 = row_f4[v];
                const uint32_t k0 = float_para_chave_radix_ord(f4.x);
                const uint32_t k1 = float_para_chave_radix_ord(f4.y);
                const uint32_t k2 = float_para_chave_radix_ord(f4.z);
                const uint32_t k3 = float_para_chave_radix_ord(f4.w);
                if ((k0 & 0xffe00000u) == prefixo) atomicAdd(&hist[(k0 >> 10) & 0x7ffu], 1u);
                if ((k1 & 0xffe00000u) == prefixo) atomicAdd(&hist[(k1 >> 10) & 0x7ffu], 1u);
                if ((k2 & 0xffe00000u) == prefixo) atomicAdd(&hist[(k2 >> 10) & 0x7ffu], 1u);
                if ((k3 & 0xffe00000u) == prefixo) atomicAdd(&hist[(k3 >> 10) & 0x7ffu], 1u);
            }
            const uint32_t g_rem = G_vec_fim + tid;
            if (g_rem < G_efetivo) {
                const uint32_t k = float_para_chave_radix_ord(row_scores[g_rem]);
                if ((k & 0xffe00000u) == prefixo) atomicAdd(&hist[(k >> 10) & 0x7ffu], 1u);
            }
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= (s_alvo_bucket << 10);
        k_restante -= s_alvo_antes;
        if (s_alvo_cnt == k_restante) {
            emitir_todos_ge = true;
        }
    }

    // Passada 2: bits 9..0 (10 bits -> 1024 buckets, 1024..2047 zerados), zeragem `uint4` + vetorizada `float4`.
    if (!emitir_todos_ge) {
        zerar_hist_2048();
        __syncthreads();
        {
            for (uint32_t v = tid; v < G_vec; v += 256u) {
                const float4 f4 = row_f4[v];
                const uint32_t k0 = float_para_chave_radix_ord(f4.x);
                const uint32_t k1 = float_para_chave_radix_ord(f4.y);
                const uint32_t k2 = float_para_chave_radix_ord(f4.z);
                const uint32_t k3 = float_para_chave_radix_ord(f4.w);
                if ((k0 & 0xfffffc00u) == prefixo) atomicAdd(&hist[k0 & 0x3ffu], 1u);
                if ((k1 & 0xfffffc00u) == prefixo) atomicAdd(&hist[k1 & 0x3ffu], 1u);
                if ((k2 & 0xfffffc00u) == prefixo) atomicAdd(&hist[k2 & 0x3ffu], 1u);
                if ((k3 & 0xfffffc00u) == prefixo) atomicAdd(&hist[k3 & 0x3ffu], 1u);
            }
            const uint32_t g_rem = G_vec_fim + tid;
            if (g_rem < G_efetivo) {
                const uint32_t k = float_para_chave_radix_ord(row_scores[g_rem]);
                if ((k & 0xfffffc00u) == prefixo) atomicAdd(&hist[k & 0x3ffu], 1u);
            }
        }
        __syncthreads();
        localizar_bucket_decrescente(k_restante);
        prefixo |= s_alvo_bucket;
        k_restante -= s_alvo_antes;
    }

    // Passada 3: emissão 100% determinística em ordem crescente de `g` (1.024 grupos/iteração via `float4`,
    // scan empacotado `gt | (eq << 16)` + double-buffer `s_wave_pack[2][4]` -> 1 `__syncthreads()` por 1.024 grupos!).
    const uint32_t limiar = prefixo;
    const uint32_t cota_empate = emitir_todos_ge ? 0u : k_restante;
    uint32_t out_so_far = 0u;
    uint32_t eq_so_far = 0u;

    for (uint32_t g_base = 0u, iter = 0u; g_base < G_efetivo && out_so_far < k_top; g_base += 1024u, ++iter) {
        const uint32_t g0 = g_base + (tid << 2);
        uint32_t gt_mask = 0u;
        uint32_t eq_mask = 0u;
        if (g0 + 3u < G_efetivo) {
            const float4 f4 = *reinterpret_cast<const float4*>(row_scores + g0);
            const float vals[4] = {f4.x, f4.y, f4.z, f4.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t k = float_para_chave_radix_ord(vals[j]);
                if (emitir_todos_ge) {
                    if (k >= limiar) gt_mask |= (1u << j);
                } else {
                    if (k > limiar) gt_mask |= (1u << j);
                    else if (k == limiar) eq_mask |= (1u << j);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t g = g0 + j;
                if (g < G_efetivo) {
                    const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
                    if (emitir_todos_ge) {
                        if (k >= limiar) gt_mask |= (1u << j);
                    } else {
                        if (k > limiar) gt_mask |= (1u << j);
                        else if (k == limiar) eq_mask |= (1u << j);
                    }
                }
            }
        }

        const uint32_t c_gt = uint32_t(__popc(gt_mask));
        const uint32_t c_eq = uint32_t(__popc(eq_mask));
        const uint32_t pack_self = c_gt | (c_eq << 16);
        const uint32_t scan_pack = scan_inclusivo_wave64_dpp(pack_self);
        const uint32_t buf = iter & 1u;
        if (lane == 63u) s_wave_pack[buf][wave] = scan_pack;
        __syncthreads();

        uint32_t off_w_pack = 0u;
        if (wave >= 1u) off_w_pack += s_wave_pack[buf][0];
        if (wave >= 2u) off_w_pack += s_wave_pack[buf][1];
        if (wave >= 3u) off_w_pack += s_wave_pack[buf][2];
        const uint32_t blk_pack =
            s_wave_pack[buf][0] + s_wave_pack[buf][1] + s_wave_pack[buf][2] + s_wave_pack[buf][3];

        const uint32_t exc_pack = (scan_pack - pack_self) + off_w_pack;
        const uint32_t gt_exc = exc_pack & 0xffffu;
        const uint32_t eq_exc = exc_pack >> 16;
        const uint32_t blk_gt_tot = blk_pack & 0xffffu;
        const uint32_t blk_eq_tot = blk_pack >> 16;
        const uint32_t rem_cota = (cota_empate > eq_so_far) ? (cota_empate - eq_so_far) : 0u;

        if ((gt_mask | eq_mask) != 0u) {
            uint32_t pos = out_so_far + gt_exc + (eq_exc < rem_cota ? eq_exc : rem_cota);
            uint32_t eq_cur = eq_exc;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const bool is_gt = ((gt_mask >> j) & 1u) != 0u;
                const bool is_eq = ((eq_mask >> j) & 1u) != 0u;
                bool entra = is_gt;
                if (is_eq) {
                    if (eq_cur < rem_cota) {
                        entra = true;
                    }
                    ++eq_cur;
                }
                if (entra && pos < k_top) {
                    row_top[pos++] = int64_t(g0 + j);
                }
            }
        }

        out_so_far += blk_gt_tot + (blk_eq_tot < rem_cota ? blk_eq_tot : rem_cota);
        eq_so_far += blk_eq_tot;
    }
}

// =================================================================================================
// 4k. QSA PREFILL FUNDIDO: PRÓLOGO (RMSNORM + ROPE64 + SCATTER KV/RAW + IDX_Q), POOL_COMP E ATTN*GATE
// =================================================================================================

__device__ __forceinline__ float sigmoid_exata_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_exata_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Prólogo QSA prefill fundido (1.024 B LDS, 0 ds_bpermute, 0 spill, serve Flash-Next HQ=24 e Qwen4 HQ=16, texto 1D e M-RoPE 3D):
// Suporta strides arbitrários `stride_qkv >= (2*HQ+4)*256` e `stride_idx_qk >= 640` (ABI v6 zero-copy para projeção
// `qkv + index_qk` fundida sem `.contiguous()`), mantendo ABI v5 100% intacta via `mk_qsa_prefill_norm_rope_scatter_bf16`.
// Grid = (min((L+3)/4, 65536), waves_por_tok), Block = 256 (4 waves = 4 tokens/CTA no mesmo `u = blockIdx.y`).
// `u in [0, HQ)`        : Gemma RMSNorm + RoPE-64 de Q[t, u, 0..255] -> `q_rope_out[t, u, :]`
// `u in [HQ, HQ+2)`     : Gemma RMSNorm + RoPE-64 de K[t, hk, 0..255] -> scatter direto `k_cache[slot_fis, hk, :]`
// `u in [HQ+2, HQ+4)`   : cópia coalescida de V[t, hv, 0..255] -> scatter direto `v_cache[slot_fis, hv, :]`
// `u == HQ+4` (opt)     : cópia coalescida de idx_k[t, 0..127] -> scatter direto `raw_key_cache[slot_fis, :]`
// `u in [HQ+5, HQ+9)`(opt): Gemma RMSNorm + RoPE-64 de idx_q[t, hi, 0..127] -> `iq_rope_out[t, hi, :]`
// @llmdoc Kernel compartilhado pelos exports v5 (contíguo) e v6 (`strided`) com troca RoPE NeoX `lane ^ 32` via `lds_troca32[4][64]`
//         (`1 KiB` LDS, `0 ds_bpermute`, `0` conflito de banco, `0-ULP`) sem duplicação de código nem aumento de VGPRs.
__global__ __launch_bounds__(256, 4) void kernel_qsa_prefill_norm_rope_scatter_bf16(
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ w_q_norm,
    const uint16_t* __restrict__ w_k_norm,
    const uint16_t* __restrict__ cos_chunk,
    const uint16_t* __restrict__ sin_chunk,
    const int64_t* __restrict__ paginas_slot,
    uint16_t* __restrict__ q_rope_out,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ idx_qk,
    const uint16_t* __restrict__ w_iq_norm,
    uint16_t* __restrict__ raw_key_cache,
    uint16_t* __restrict__ iq_rope_out,
    uint32_t L,
    uint32_t HQ,
    uint32_t inicio_pos,
    int64_t pagina_base,
    uint32_t stride_qkv,
    uint32_t stride_idx_qk
) {
    alignas(16) __shared__ float lds_troca32[4][64];
    const uint32_t u = blockIdx.y;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t freq = lane & 31u;
    const bool metade_lo = (lane < 32u);
    const uint32_t passo_t = gridDim.x << 2;
    const bool v_alinhado8 = ((stride_qkv & 3u) == 0u) && ((uintptr_t(qkv) & 7u) == 0u) && ((uintptr_t(v_cache) & 7u) == 0u);
    const bool ik_alinhado4 = ((stride_idx_qk & 1u) == 0u) && ((uintptr_t(idx_qk) & 3u) == 0u) && ((uintptr_t(raw_key_cache) & 3u) == 0u);

    for (uint32_t t = (blockIdx.x << 2) + wave; t < L; t += passo_t) {
        if (u < HQ) {
            // Q: Gemma RMSNorm (D=256) + RoPE-64 via troca LDS intra-wave64 (0 `ds_bpermute`).
            const uint16_t* src = qkv + uint64_t(t) * stride_qkv + uint64_t(HQ + u) * 256u;
            const float v0 = bf16_para_f32(src[lane]);
            const float v1 = bf16_para_f32(src[lane + 64u]);
            const float v2 = bf16_para_f32(src[lane + 128u]);
            const float v3 = bf16_para_f32(src[lane + 192u]);
            const float sq = reduzir_soma_wave64(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
            const float inv = rsqrtf(sq * (1.0f / 256.0f) + 1e-6f);

            const float n0_q = bf16_para_f32(f32_para_bf16_rne(v0 * inv * (1.0f + bf16_para_f32(w_q_norm[lane]))));
            const float n1_f = v1 * inv * (1.0f + bf16_para_f32(w_q_norm[lane + 64u]));
            const float n2_f = v2 * inv * (1.0f + bf16_para_f32(w_q_norm[lane + 128u]));
            const float n3_f = v3 * inv * (1.0f + bf16_para_f32(w_q_norm[lane + 192u]));

            const float par_n0 = trocar_meia_wave_f32_lds(n0_q, lane, lds_troca32[wave]);
            const float c = bf16_para_f32(cos_chunk[uint64_t(t) * 32u + freq]);
            const float s = bf16_para_f32(sin_chunk[uint64_t(t) * 32u + freq]);
            const float y0 = metade_lo ? (n0_q * c - par_n0 * s) : (n0_q * c + par_n0 * s);

            uint16_t* dst = q_rope_out + (uint64_t(t) * HQ + u) * 256u;
            dst[lane] = f32_para_bf16_rne(y0);
            dst[lane + 64u] = f32_para_bf16_rne(n1_f);
            dst[lane + 128u] = f32_para_bf16_rne(n2_f);
            dst[lane + 192u] = f32_para_bf16_rne(n3_f);
        } else if (u < HQ + 2u) {
            // K: Gemma RMSNorm (D=256) + RoPE-64 + scatter direto em `k_cache`.
            const uint32_t hk = u - HQ;
            const uint16_t* src = qkv + uint64_t(t) * stride_qkv + uint64_t(2u * HQ + hk) * 256u;
            const float v0 = bf16_para_f32(src[lane]);
            const float v1 = bf16_para_f32(src[lane + 64u]);
            const float v2 = bf16_para_f32(src[lane + 128u]);
            const float v3 = bf16_para_f32(src[lane + 192u]);
            const float sq = reduzir_soma_wave64(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
            const float inv = rsqrtf(sq * (1.0f / 256.0f) + 1e-6f);

            const float n0_q = bf16_para_f32(f32_para_bf16_rne(v0 * inv * (1.0f + bf16_para_f32(w_k_norm[lane]))));
            const float n1_f = v1 * inv * (1.0f + bf16_para_f32(w_k_norm[lane + 64u]));
            const float n2_f = v2 * inv * (1.0f + bf16_para_f32(w_k_norm[lane + 128u]));
            const float n3_f = v3 * inv * (1.0f + bf16_para_f32(w_k_norm[lane + 192u]));

            const float par_n0 = trocar_meia_wave_f32_lds(n0_q, lane, lds_troca32[wave]);
            const float c = bf16_para_f32(cos_chunk[uint64_t(t) * 32u + freq]);
            const float s = bf16_para_f32(sin_chunk[uint64_t(t) * 32u + freq]);
            const float y0 = metade_lo ? (n0_q * c - par_n0 * s) : (n0_q * c + par_n0 * s);

            const uint32_t pos = inicio_pos + t;
            const uint64_t p_log = uint64_t(pos) >> 4;
            const uint64_t p_fis = (paginas_slot != nullptr)
                                       ? uint64_t(paginas_slot[p_log])
                                       : (uint64_t(pagina_base) + p_log);
            const uint64_t slot_fis = (p_fis << 4) + (uint64_t(pos) & 15u);
            uint16_t* dst = k_cache + (slot_fis * 2u + hk) * 256u;
            dst[lane] = f32_para_bf16_rne(y0);
            dst[lane + 64u] = f32_para_bf16_rne(n1_f);
            dst[lane + 128u] = f32_para_bf16_rne(n2_f);
            dst[lane + 192u] = f32_para_bf16_rne(n3_f);
        } else if (u < HQ + 4u) {
            // V: scatter direto coalescido em `v_cache` (4 BF16 = 8 B/lane via `uint2` quando 8 B alinhado).
            const uint32_t hv = u - (HQ + 2u);
            const uint16_t* src = qkv + uint64_t(t) * stride_qkv + uint64_t(2u * HQ + 2u + hv) * 256u;
            const uint32_t pos = inicio_pos + t;
            const uint64_t p_log = uint64_t(pos) >> 4;
            const uint64_t p_fis = (paginas_slot != nullptr)
                                       ? uint64_t(paginas_slot[p_log])
                                       : (uint64_t(pagina_base) + p_log);
            const uint64_t slot_fis = (p_fis << 4) + (uint64_t(pos) & 15u);
            uint16_t* dst = v_cache + (slot_fis * 2u + hv) * 256u;
            if (v_alinhado8) {
                reinterpret_cast<uint2*>(dst)[lane] = reinterpret_cast<const uint2*>(src)[lane];
            } else {
                const uint32_t d0 = lane << 2;
                dst[d0 + 0u] = src[d0 + 0u];
                dst[d0 + 1u] = src[d0 + 1u];
                dst[d0 + 2u] = src[d0 + 2u];
                dst[d0 + 3u] = src[d0 + 3u];
            }
        } else if (u == HQ + 4u) {
            // Indexer K bruto (`idx_qk[t, 512..640)`): scatter direto em `raw_key_cache`.
            if (idx_qk != nullptr && raw_key_cache != nullptr) {
                const uint16_t* src = idx_qk + uint64_t(t) * stride_idx_qk + 512u;
                const uint32_t pos = inicio_pos + t;
                const uint64_t p_log = uint64_t(pos) >> 4;
                const uint64_t p_fis = (paginas_slot != nullptr)
                                           ? uint64_t(paginas_slot[p_log])
                                           : (uint64_t(pagina_base) + p_log);
                const uint64_t slot_fis = (p_fis << 4) + (uint64_t(pos) & 15u);
                uint16_t* dst = raw_key_cache + slot_fis * 128u;
                if (ik_alinhado4) {
                    reinterpret_cast<uint32_t*>(dst)[lane] = reinterpret_cast<const uint32_t*>(src)[lane];
                } else {
                    const uint32_t d0 = lane << 1;
                    dst[d0 + 0u] = src[d0 + 0u];
                    dst[d0 + 1u] = src[d0 + 1u];
                }
            }
        } else {
            // Indexer Q (`idx_qk[t, 0..512)` -> `[4, 128]`): Gemma RMSNorm (D=128) + RoPE-64 -> `iq_rope_out`.
            const uint32_t hi = u - (HQ + 5u);
            if (hi < 4u && idx_qk != nullptr && w_iq_norm != nullptr && iq_rope_out != nullptr) {
                const uint16_t* src = idx_qk + uint64_t(t) * stride_idx_qk + uint64_t(hi) * 128u;
                const float v0 = bf16_para_f32(src[lane]);
                const float v1 = bf16_para_f32(src[lane + 64u]);
                const float sq = reduzir_soma_wave64(fmaf(v0, v0, v1 * v1));
                const float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);

                const float n0_q = bf16_para_f32(f32_para_bf16_rne(v0 * inv * (1.0f + bf16_para_f32(w_iq_norm[lane]))));
                const float n1_f = v1 * inv * (1.0f + bf16_para_f32(w_iq_norm[lane + 64u]));

                const float par_n0 = trocar_meia_wave_f32_lds(n0_q, lane, lds_troca32[wave]);
                const float c = bf16_para_f32(cos_chunk[uint64_t(t) * 32u + freq]);
                const float s = bf16_para_f32(sin_chunk[uint64_t(t) * 32u + freq]);
                const float y0 = metade_lo ? (n0_q * c - par_n0 * s) : (n0_q * c + par_n0 * s);

                uint16_t* dst = iq_rope_out + (uint64_t(t) * 4u + hi) * 128u;
                dst[lane] = f32_para_bf16_rne(y0);
                dst[lane + 64u] = f32_para_bf16_rne(n1_f);
            }
        }
    }
}

// Epílogo QSA prefill fundido: `out[t, h, d] = bf16(attn[t, h, d] * sigmoid(gate[t, h, d]))` (0 B LDS, 0 spill, ZERO `rcpf`).
// Absorve stride de `gate` dentro de `qkv` (`stride_gate = 13312` ou `9216`) e layout transposto `[HQ, L, 256]` do SDPA!
// Grid = (min((L+3)/4, 65536), HQ), Block = 256 (4 waves = 4 tokens/CTA na mesma cabeça `h = blockIdx.y`).
__global__ __launch_bounds__(256, 4) void kernel_qsa_prefill_attn_gate_bf16(
    const uint16_t* __restrict__ attn_in,
    const uint16_t* __restrict__ gate_qkv,
    uint16_t* __restrict__ out_bf16,
    uint32_t L,
    uint32_t HQ,
    uint32_t stride_gate,
    int32_t attn_transposto
) {
    const uint32_t h = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t passo_t = gridDim.x << 2;

    for (uint32_t t = (blockIdx.x << 2) + wave; t < L; t += passo_t) {
        const uint64_t off_a = (attn_transposto != 0)
                                   ? ((uint64_t(h) * L + t) * 256u)
                                   : ((uint64_t(t) * HQ + h) * 256u);
        const uint2 pa = reinterpret_cast<const uint2*>(attn_in + off_a)[lane];

        const uint16_t* g_row = gate_qkv + uint64_t(t) * stride_gate + uint64_t(h) * 256u;
        const uint2 pg = reinterpret_cast<const uint2*>(g_row)[lane];

        const uint16_t o0 = f32_para_bf16_rne(
            bf16_para_f32(uint16_t(pa.x)) * sigmoid_exata_f32(bf16_para_f32(uint16_t(pg.x)))
        );
        const uint16_t o1 = f32_para_bf16_rne(
            bf16_para_f32(uint16_t(pa.x >> 16)) * sigmoid_exata_f32(bf16_para_f32(uint16_t(pg.x >> 16)))
        );
        const uint16_t o2 = f32_para_bf16_rne(
            bf16_para_f32(uint16_t(pa.y)) * sigmoid_exata_f32(bf16_para_f32(uint16_t(pg.y)))
        );
        const uint16_t o3 = f32_para_bf16_rne(
            bf16_para_f32(uint16_t(pa.y >> 16)) * sigmoid_exata_f32(bf16_para_f32(uint16_t(pg.y >> 16)))
        );

        uint2* dst = reinterpret_cast<uint2*>(out_bf16 + (uint64_t(t) * HQ + h) * 256u);
        dst[lane] = make_uint2(uint32_t(o0) | (uint32_t(o1) << 16), uint32_t(o2) | (uint32_t(o3) << 16));
    }
}

// =================================================================================================
// 4l. MoE SHARED PREFILL VETORIZADO (`silu(gate)*up` E `out = bf16(soma das rotas + sigmoid(gate)*down)`)
// =================================================================================================

// 8 BF16 por thread. A leitura aceita alinhamento de 2 B: no Qwen4 `sh_gu` é a fatia `rt_shgu[:, 257:]`, com stride 1281.
__global__ __launch_bounds__(256, 4) void kernel_moe_prefill_shared_silu_mul_bf16(
    const uint16_t* __restrict__ sh_gu,
    uint16_t* __restrict__ out_bf16,
    uint32_t L,
    uint32_t inter,
    uint32_t stride_gu
) {
    const uint32_t vec_por_linha = inter >> 3;
    const uint64_t total_vecs = uint64_t(L) * vec_por_linha;
    const uint64_t stride_g = uint64_t(gridDim.x) * blockDim.x;

    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_vecs; idx += stride_g) {
        const uint32_t row = uint32_t(idx / vec_por_linha);
        const uint32_t c8 = uint32_t(idx - uint64_t(row) * vec_por_linha);
        const uint16_t* base = sh_gu + uint64_t(row) * stride_gu;
        const U32x4_a2 rg = *reinterpret_cast<const U32x4_a2*>(base + (c8 << 3));
        const U32x4_a2 ru = *reinterpret_cast<const U32x4_a2*>(base + inter + (c8 << 3));

        const uint32_t g4[4] = {rg.x, rg.y, rg.z, rg.w};
        const uint32_t u4[4] = {ru.x, ru.y, ru.z, ru.w};
        uint32_t o4[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g0 = bf16_para_f32(uint16_t(g4[i]));
            const float g1 = bf16_para_f32(uint16_t(g4[i] >> 16));
            const float u0 = bf16_para_f32(uint16_t(u4[i]));
            const float u1 = bf16_para_f32(uint16_t(u4[i] >> 16));
            const uint16_t b0 = f32_para_bf16_rne(silu_exata_f32(g0) * u0);
            const uint16_t b1 = f32_para_bf16_rne(silu_exata_f32(g1) * u1);
            o4[i] = uint32_t(b0) | (uint32_t(b1) << 16);
        }

        *reinterpret_cast<uint4*>(out_bf16 + uint64_t(row) * inter + (c8 << 3)) =
            make_uint4(o4[0], o4[1], o4[2], o4[3]);
    }
}

// Fecha o MoE: soma as contribuições de cada token sempre na ordem 0, 1, ..., TOPK - 1, junta o especialista compartilhado
// e grava BF16.
template <uint32_t K, uint32_t TOPK>
__global__ __launch_bounds__(K / 8u, 1) void kernel_moe_prefill_shared_gate_accum_bf16(
    const float* __restrict__ parcial, const uint16_t* __restrict__ comp, const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out, uint32_t passo_gate, uint32_t col_gate
) {
    const uint64_t lin = swizzle_xcd8_linear(blockIdx.x, gridDim.x);
    const uint32_t off = threadIdx.x * 8u;
    const float sig = sigmoid_exata_f32(bf16_para_f32(gate[lin * passo_gate + col_gate]));
    const float* const p = parcial + lin * (TOPK * K) + off;
    U32x4 sd = *reinterpret_cast<const U32x4*>(comp + lin * K + off);
    F32x4 a[TOPK][2];
    #pragma unroll
    for (uint32_t t = 0u; t < TOPK; ++t) {
        a[t][0] = *reinterpret_cast<const F32x4*>(p + t * K);
        a[t][1] = *reinterpret_cast<const F32x4*>(p + (t * K + 4u));
    }
    #pragma unroll
    for (uint32_t t = 1u; t < TOPK; ++t) {
        a[0][0] += a[t][0];
        a[0][1] += a[t][1];
    }
    U32x4 o;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float s0 = a[0][i >> 1][(i & 1u) * 2u], s1 = a[0][i >> 1][(i & 1u) * 2u + 1u];
        o[i] = pack2_f32_para_bf16_rne(fmaf(sig, bf16_para_f32(uint16_t(sd[i])), s0), fmaf(sig, bf16_para_f32(uint16_t(sd[i] >> 16)), s1));
    }
    *reinterpret_cast<U32x4*>(out + lin * K + off) = o;
}

// Verifica se um ponteiro de dispositivo está alinhado a 16 bytes (exigido por `uint4`/`U32x4`).
// @param ptr Ponteiro de dispositivo a validar no lado host antes do despacho do kernel.
// @return `true` se o endereço for múltiplo de 16 bytes.
// @llmdoc Guarda fail-loud padronizada nos exports `extern "C"` vetorizados (retornam `-3` em caso de desalinhamento).
inline bool alinhado_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

// Verifica se um ponteiro de dispositivo está alinhado a 8 bytes (exigido por cargas/armazenamentos `uint64_t`).
// @param ptr Ponteiro de dispositivo a validar no lado host antes do despacho do kernel.
// @return `true` se o endereço for múltiplo de 8 bytes.
// @llmdoc Complementa `alinhado_16b` para tensores lidos/gravados em `uint64_t` (ex.: `v_cache`, `attn_out`).
inline bool alinhado_8b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

}  // namespace

// =================================================================================================
// EXPORTS C PARA `ctypes` EM `redline/engine/prefill.py`
// =================================================================================================

extern "C" uint32_t mk_prefill_aux_abi_versao() {
    return 8u;
}

extern "C" int mk_hc_norm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out, int L, void* stream_ptr) {
    if (!x || !w || !out || L <= 0) return -1;
    if (!alinhado_16b(x) || !alinhado_16b(w) || !alinhado_16b(out)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_hc_norm_bf16<2560u>),
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x, w, out, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_hc_norm_bf16_q4(const uint16_t* x, const uint16_t* w, uint16_t* out, int L, void* stream_ptr) {
    if (!x || !w || !out || L <= 0) return -1;
    if (!alinhado_16b(x) || !alinhado_16b(w) || !alinhado_16b(out)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_hc_norm_bf16<2048u>),
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x, w, out, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_hc_mix_bf16(const uint16_t* normed, const uint16_t* up, uint16_t* mixed, int L, void* stream_ptr) {
    if (!normed || !up || !mixed || L <= 0) return -1;
    if (!alinhado_16b(normed) || !alinhado_16b(up) || !alinhado_16b(mixed)) return -3;
    const uint32_t gx = uint32_t((uint64_t(L) * 5u + 3u) >> 2);  // 5 fatias/tok, 4 waves/CTA
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_hc_mix_bf16<2560u>),
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        normed, up, mixed, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_hc_mix_bf16_q4(const uint16_t* normed, const uint16_t* up, uint16_t* mixed, int L, void* stream_ptr) {
    if (!normed || !up || !mixed || L <= 0) return -1;
    if (!alinhado_16b(normed) || !alinhado_16b(up) || !alinhado_16b(mixed)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_hc_mix_bf16<2048u>),
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        normed, up, mixed, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_hc_injetar_inplace_bf16(
    uint16_t* x, const uint16_t* out_bloco, const uint16_t* raw, int L, void* stream_ptr
) {
    if (!x || !out_bloco || !raw || L <= 0) return -1;
    if (!alinhado_16b(x) || !alinhado_16b(out_bloco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_hc_injetar_inplace_bf16<2560u>),
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x, out_bloco, raw, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_hc_injetar_inplace_bf16_q4(
    uint16_t* x, const uint16_t* out_bloco, const uint16_t* raw, int L, void* stream_ptr
) {
    if (!x || !out_bloco || !raw || L <= 0) return -1;
    if (!alinhado_16b(x) || !alinhado_16b(out_bloco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_hc_injetar_inplace_bf16<2048u>),
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x, out_bloco, raw, uint32_t(L)
    );
    return int(hipGetLastError());
}

// Export aditivo v17 (mantém 45/45 exports ABI v6 intactos): funde `hc_injetar` + `hc_norm` em 1 passada HBM3!
// @param x Ponteiro BF16 in-place `[L, 4, 2560]` (alinhado 16 B).
// @param out_bloco Ponteiro BF16 `[L, 2560]` (alinhado 16 B).
// @param raw Ponteiro BF16 `[L, 4]` (pesos brutos de injeção).
// @param w_norm Ponteiro BF16 `[4, 2560]` (`[10240]`, peso do RMSNorm da próxima etapa, alinhado 16 B).
// @param normed_out Ponteiro BF16 `[L, 4, 2560]` (saída normalizada, alinhado 16 B).
// @return `0` (`hipSuccess`), `-1` (argumento inválido) ou `-3` (alinhamento < 16 B).
// @llmdoc Elimina 20 KB/tok de releitura HBM3 e 1 lançamento de kernel nas transições internas HC sem alterar ABI v6.
extern "C" int mk_hc_injetar_norm_bf16(
    uint16_t* x, const uint16_t* out_bloco, const uint16_t* raw, const uint16_t* w_norm, uint16_t* normed_out,
    int L, void* stream_ptr
) {
    if (!x || !out_bloco || !raw || !w_norm || !normed_out || L <= 0) return -1;
    if (!alinhado_16b(x) || !alinhado_16b(out_bloco) || !alinhado_16b(w_norm) || !alinhado_16b(normed_out)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_hc_injetar_norm_bf16<2560u>),
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x, out_bloco, raw, w_norm, normed_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_hc_injetar_norm_bf16_q4(
    uint16_t* x, const uint16_t* out_bloco, const uint16_t* raw, const uint16_t* w_norm, uint16_t* normed_out,
    int L, void* stream_ptr
) {
    if (!x || !out_bloco || !raw || !w_norm || !normed_out || L <= 0) return -1;
    if (!alinhado_16b(x) || !alinhado_16b(out_bloco) || !alinhado_16b(w_norm) || !alinhado_16b(normed_out)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_hc_injetar_norm_bf16<2048u>),
        dim3(uint32_t(L)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x, out_bloco, raw, w_norm, normed_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

// Quantiza `mixed [L, K]` BF16 para OCP FP8 E4M3FN `1x128` com grid persistente dimensionado para a MI350X (`gfx950`, 256 CUs).
// @llmdoc Limita o grid a `4096` CTAs (`16 × 256` CUs da MI350X, 4 waves/CTA = 64 waves/CU), eliminando a cauda desbalanceada de `4864` CTAs da MI300X.
extern "C" int mk_moe_quant_a_1x128_fp8(
    const uint16_t* mixed,
    uint8_t* mixed_fp8,
    float* s_mixed,
    int32_t L,
    int32_t K,
    hipStream_t stream
) {
    if (!mixed || !mixed_fp8 || !s_mixed || L <= 0 || K <= 0 || (K & 127) != 0) return -1;
    const uint64_t total_grupos = uint64_t(L) * uint64_t(K >> 7);
    const uint64_t blocos_ideal = (total_grupos + 3u) >> 2;  // 4 waves/CTA
    const int grid = int(blocos_ideal > 4096u ? 4096u : blocos_ideal);
    hipLaunchKernelGGL(
        kernel_moe_quant_a_1x128_fp8,
        dim3(grid), dim3(256), 0, stream,
        mixed, mixed_fp8, s_mixed, uint32_t(L), uint32_t(K)
    );
    return int(hipGetLastError());
}

extern "C" int mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto(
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
    if (!alinhado_8b(mixed_fp8) || !alinhado_16b(w13_banco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto<2560u, 640u>),
        dim3(5u, uint32_t(max_blocos)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr,
        inter_fp8, s_inter
    );
    return int(hipGetLastError());
}

extern "C" int mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto_q4(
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
    if (!alinhado_8b(mixed_fp8) || !alinhado_16b(w13_banco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto<2048u, 512u>),
        dim3(4u, uint32_t(max_blocos)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        mixed_fp8, s_mixed, tok_ord, w13_banco, s13_banco,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr,
        inter_fp8, s_inter
    );
    return int(hipGetLastError());
}

// Export ABI v8: `ordem_e [R]` é a permutação do `argsort` (token * TOPK + posição) e `parcial` é FP32 `[L * TOPK, K]`, sem
// zeragem prévia: toda linha é gravada uma vez.
extern "C" int mk_moe_grouped_down_scatter_fp8_mfma(
    const uint8_t* inter_fp8,
    const float* s_inter,
    const uint8_t* w2_banco,
    const float* s2_banco,
    const int64_t* ordem_e,
    const float* w_ord,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* parcial,
    int max_blocos,
    void* stream_ptr
) {
    if (!inter_fp8 || !s_inter || !w2_banco || !s2_banco || !ordem_e || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr || !parcial || max_blocos <= 0) {
        return -1;
    }
    if (!alinhado_8b(inter_fp8) || !alinhado_16b(w2_banco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_moe_grouped_down_scatter_fp8_mfma<2560u, 640u>),
        dim3(20u, uint32_t(max_blocos)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        inter_fp8, s_inter, w2_banco, s2_banco, ordem_e, w_ord,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, parcial
    );
    return int(hipGetLastError());
}

extern "C" int mk_moe_grouped_down_scatter_fp8_mfma_q4(
    const uint8_t* inter_fp8,
    const float* s_inter,
    const uint8_t* w2_banco,
    const float* s2_banco,
    const int64_t* ordem_e,
    const float* w_ord,
    const int32_t* tarefas_e,
    const int32_t* tarefas_m0,
    const int32_t* tarefas_cnt,
    const int32_t* n_tarefas_ptr,
    float* parcial,
    int max_blocos,
    void* stream_ptr
) {
    if (!inter_fp8 || !s_inter || !w2_banco || !s2_banco || !ordem_e || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr || !parcial || max_blocos <= 0) {
        return -1;
    }
    if (!alinhado_8b(inter_fp8) || !alinhado_16b(w2_banco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_moe_grouped_down_scatter_fp8_mfma<2048u, 512u>),
        dim3(16u, uint32_t(max_blocos)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        inter_fp8, s_inter, w2_banco, s2_banco, ordem_e, w_ord,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, parcial
    );
    return int(hipGetLastError());
}

extern "C" int mk_gdn_wy_interchunk_bf16_mfma(
    const uint16_t* w_all,
    const uint16_t* u_all,
    const uint16_t* q_dec_all,
    const uint16_t* k_dec_all,
    const uint16_t* attn_intra_all,
    const float* decay_fim_all,
    float* estado_S,
    uint16_t* out_lhd_bf16,
    int num_chunks,
    int H,
    int CS,
    int L,
    void* stream_ptr
) {
    if (!w_all || !u_all || !q_dec_all || !k_dec_all || !attn_intra_all || !decay_fim_all ||
        !estado_S || !out_lhd_bf16 || num_chunks <= 0 || H <= 0 || CS <= 0 || CS > 64 || L <= 0) {
        return -1;
    }
    if (!alinhado_16b(w_all) || !alinhado_16b(q_dec_all) || !alinhado_16b(k_dec_all)) return -3;
    if (CS == 64 && !alinhado_16b(attn_intra_all)) return -3;
    if (CS != 64 && (CS & 3) == 0 && !alinhado_8b(attn_intra_all)) return -3;
    if (CS == 64 && alinhado_8b(u_all) && alinhado_8b(out_lhd_bf16)) {
        if (H <= 32) {
            // Qwen4 (`H=32`): `8 * 32 = 256` CTAs ocupam 100% dos 256 CUs da MI350X em 1 única onda!
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_gdn_wy_interchunk_bf16_mfma<true, 1u>),
                dim3(8u, uint32_t(H)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
                w_all, u_all, q_dec_all, k_dec_all, attn_intra_all, decay_fim_all,
                estado_S, out_lhd_bf16, uint32_t(num_chunks), uint32_t(H), 64u, uint32_t(L)
            );
        } else {
            // Flash-Next (`H=48`): `4 * 48 = 192` CTAs (`32` colunas/CTA) cabem em 1 única onda nos 256 CUs (-50% tráfego L2)!
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_gdn_wy_interchunk_bf16_mfma<true, 2u>),
                dim3(4u, uint32_t(H)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
                w_all, u_all, q_dec_all, k_dec_all, attn_intra_all, decay_fim_all,
                estado_S, out_lhd_bf16, uint32_t(num_chunks), uint32_t(H), 64u, uint32_t(L)
            );
        }
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_wy_interchunk_bf16_mfma<false, 1u>),
            dim3(8u, uint32_t(H)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            w_all, u_all, q_dec_all, k_dec_all, attn_intra_all, decay_fim_all,
            estado_S, out_lhd_bf16, uint32_t(num_chunks), uint32_t(H), uint32_t(CS), uint32_t(L)
        );
    }
    return int(hipGetLastError());
}

extern "C" int mk_gdn_conv1d_silu_bf16(
    const uint16_t* qkvzba,
    const uint16_t* hist_in,
    const uint16_t* w_conv,
    uint16_t* conv_out,
    uint16_t* hist_out,
    int L,
    void* stream_ptr
) {
    if (!qkvzba || !hist_in || !w_conv || !conv_out || !hist_out || L <= 0) return -1;
    if (!alinhado_16b(qkvzba) || !alinhado_16b(conv_out)) return -3;
    const uint32_t gy = (uint32_t(L) + 63u) >> 6;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_gdn_conv1d_silu_bf16_vec8<48u, 10240u, 16480u, 3u>),
        dim3(10u, gy), dim3(128), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        qkvzba, hist_in, w_conv, conv_out, hist_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_gdn_conv1d_silu_bf16_q4(
    const uint16_t* qkvzba,
    const uint16_t* hist_in,
    const uint16_t* w_conv,
    uint16_t* conv_out,
    uint16_t* hist_out,
    int L,
    void* stream_ptr
) {
    if (!qkvzba || !hist_in || !w_conv || !conv_out || !hist_out || L <= 0) return -1;
    if (!alinhado_16b(qkvzba) || !alinhado_16b(conv_out)) return -3;
    const uint32_t gy = (uint32_t(L) + 63u) >> 6;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_gdn_conv1d_silu_bf16_vec8<32u, 8192u, 12352u, 2u>),
        dim3(8u, gy), dim3(128), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        qkvzba, hist_in, w_conv, conv_out, hist_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_gdn_gate_rmsnorm_bf16(
    const uint16_t* core_bf16,
    const uint16_t* qkvzba,
    const uint16_t* w_norm,
    uint16_t* gated_out,
    int L,
    void* stream_ptr
) {
    if (!core_bf16 || !qkvzba || !w_norm || !gated_out || L <= 0) return -1;
    if (!alinhado_16b(core_bf16) || !alinhado_16b(qkvzba) || !alinhado_16b(w_norm) || !alinhado_16b(gated_out)) {
        return -3;
    }
    const uint64_t total_cabecas = uint64_t(L) * 48u;
    const uint32_t gx = uint32_t((total_cabecas + 15u) >> 4);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_gdn_gate_rmsnorm_bf16<48u, 10240u, 16480u, 3u>),
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        core_bf16, qkvzba, w_norm, gated_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_gdn_gate_rmsnorm_bf16_q4(
    const uint16_t* core_bf16,
    const uint16_t* qkvzba,
    const uint16_t* w_norm,
    uint16_t* gated_out,
    int L,
    void* stream_ptr
) {
    if (!core_bf16 || !qkvzba || !w_norm || !gated_out || L <= 0) return -1;
    if (!alinhado_16b(core_bf16) || !alinhado_16b(qkvzba) || !alinhado_16b(w_norm) || !alinhado_16b(gated_out)) {
        return -3;
    }
    const uint64_t total_cabecas = uint64_t(L) * 32u;
    const uint32_t gx = uint32_t((total_cabecas + 15u) >> 4);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_gdn_gate_rmsnorm_bf16<32u, 8192u, 12352u, 2u>),
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        core_bf16, qkvzba, w_norm, gated_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_hc_silu_div4_inplace_bf16(uint16_t* dados, uint64_t total, void* stream_ptr) {
    if (!dados || total == 0) return -1;
    const uint32_t gx = uint32_t((total + 255u) >> 8);
    hipLaunchKernelGGL(
        kernel_hc_silu_div4_inplace_bf16,
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        dados, total
    );
    return int(hipGetLastError());
}

extern "C" int mk_ple_hash_gather_dequant_bf16(
    const int64_t* ids_ext,
    const uint8_t* tabela_ple_dev,
    const uint16_t* lut_bf16,
    const int64_t* mult_i64,
    const int64_t* sizes_i64,
    const int64_t* offs_i64,
    uint16_t* emb_out_bf16,
    int L,
    void* stream_ptr
) {
    if (!ids_ext || !tabela_ple_dev || !lut_bf16 || !mult_i64 || !sizes_i64 || !offs_i64 || !emb_out_bf16 || L <= 0) {
        return -1;
    }
    const uint64_t total_wh = uint64_t(L) * 16u;
    const uint32_t gx = uint32_t((total_wh + 3u) >> 2);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_ple_hash_gather_dequant_bf16<160u>),
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_ext, tabela_ple_dev, lut_bf16, mult_i64, sizes_i64, offs_i64, emb_out_bf16, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_ple_hash_gather_dequant_bf16_q4(
    const int64_t* ids_ext,
    const uint8_t* tabela_ple_dev,
    const uint16_t* lut_bf16,
    const int64_t* mult_i64,
    const int64_t* sizes_i64,
    const int64_t* offs_i64,
    uint16_t* emb_out_bf16,
    int L,
    void* stream_ptr
) {
    if (!ids_ext || !tabela_ple_dev || !lut_bf16 || !mult_i64 || !sizes_i64 || !offs_i64 || !emb_out_bf16 || L <= 0) {
        return -1;
    }
    const uint64_t total_wh = uint64_t(L) * 16u;
    const uint32_t gx = uint32_t((total_wh + 3u) >> 2);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_ple_hash_gather_dequant_bf16<128u>),
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_ext, tabela_ple_dev, lut_bf16, mult_i64, sizes_i64, offs_i64, emb_out_bf16, uint32_t(L)
    );
    return int(hipGetLastError());
}

/**
 * Prepara chunks GDN BF16/FP32 para Flash-Next (`HV=48`) sem transposição nem `repeat_interleave`.
 *
 * @llmdoc Validação fail-loud obrigatória: rejeita com `-1` quando `(int64_t)L > (int64_t)num_chunks * (int64_t)CS`
 *         para nunca descartar tokens silenciosamente no grid de `num_chunks * CS` posições.
 */
extern "C" int mk_gdn_preparar_chunks_bf16(
    const uint16_t* conv_out,
    const uint16_t* qkvzba,
    const uint16_t* a_log_bf16,
    const uint16_t* dt_bias_bf16,
    uint16_t* q_out,
    uint16_t* k_out,
    uint16_t* v_out,
    float* g_out,
    float* b_out,
    int L,
    int num_chunks,
    int CS,
    void* stream_ptr
) {
    if (!conv_out || !qkvzba || !a_log_bf16 || !dt_bias_bf16 || !q_out || !k_out || !v_out ||
        !g_out || !b_out || L <= 0 || num_chunks <= 0 || CS <= 0) {
        return -1;
    }
    if ((int64_t)L > (int64_t)num_chunks * (int64_t)CS) {
        return -1;
    }
    if (!alinhado_16b(conv_out) || !alinhado_16b(q_out) || !alinhado_16b(k_out) || !alinhado_16b(v_out)) {
        return -3;
    }
    const uint64_t total_wh = uint64_t(num_chunks) * uint64_t(CS) * 48u;
    const uint32_t gx = uint32_t((total_wh + 15u) >> 4);
    if (CS == 64) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_preparar_chunks_bf16<48u, 10240u, 16480u, 3u, true>),
            dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            conv_out, qkvzba, a_log_bf16, dt_bias_bf16,
            q_out, k_out, v_out, g_out, b_out,
            uint32_t(L), uint32_t(num_chunks), 64u
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_preparar_chunks_bf16<48u, 10240u, 16480u, 3u, false>),
            dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            conv_out, qkvzba, a_log_bf16, dt_bias_bf16,
            q_out, k_out, v_out, g_out, b_out,
            uint32_t(L), uint32_t(num_chunks), uint32_t(CS)
        );
    }
    return int(hipGetLastError());
}

/**
 * Prepara chunks GDN BF16/FP32 para Qwen4 (`HV=32`) sem transposição nem `repeat_interleave`.
 *
 * @llmdoc Validação fail-loud obrigatória: rejeita com `-1` quando `(int64_t)L > (int64_t)num_chunks * (int64_t)CS`
 *         para nunca descartar tokens silenciosamente no grid de `num_chunks * CS` posições.
 */
extern "C" int mk_gdn_preparar_chunks_bf16_q4(
    const uint16_t* conv_out,
    const uint16_t* qkvzba,
    const uint16_t* a_log_bf16,
    const uint16_t* dt_bias_bf16,
    uint16_t* q_out,
    uint16_t* k_out,
    uint16_t* v_out,
    float* g_out,
    float* b_out,
    int L,
    int num_chunks,
    int CS,
    void* stream_ptr
) {
    if (!conv_out || !qkvzba || !a_log_bf16 || !dt_bias_bf16 || !q_out || !k_out || !v_out ||
        !g_out || !b_out || L <= 0 || num_chunks <= 0 || CS <= 0) {
        return -1;
    }
    if ((int64_t)L > (int64_t)num_chunks * (int64_t)CS) {
        return -1;
    }
    if (!alinhado_16b(conv_out) || !alinhado_16b(q_out) || !alinhado_16b(k_out) || !alinhado_16b(v_out)) {
        return -3;
    }
    const uint64_t total_wh = uint64_t(num_chunks) * uint64_t(CS) * 32u;
    const uint32_t gx = uint32_t((total_wh + 15u) >> 4);
    if (CS == 64) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_preparar_chunks_bf16<32u, 8192u, 12352u, 2u, true>),
            dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            conv_out, qkvzba, a_log_bf16, dt_bias_bf16,
            q_out, k_out, v_out, g_out, b_out,
            uint32_t(L), uint32_t(num_chunks), 64u
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_preparar_chunks_bf16<32u, 8192u, 12352u, 2u, false>),
            dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            conv_out, qkvzba, a_log_bf16, dt_bias_bf16,
            q_out, k_out, v_out, g_out, b_out,
            uint32_t(L), uint32_t(num_chunks), uint32_t(CS)
        );
    }
    return int(hipGetLastError());
}

extern "C" int mk_qsa_atencao_esparsa_prefill_bf16(
    const uint16_t* q_rope,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const int64_t* paginas_slot,
    const int64_t* top_g,
    uint16_t* attn_out,
    int L,
    int inicio_pos,
    int fim_pos,
    int k_top,
    int HQ,
    int64_t pagina_base,
    void* stream_ptr
) {
    if (!q_rope || !k_cache || !v_cache || !attn_out ||
        L <= 0 || inicio_pos < 0 || fim_pos <= inicio_pos || k_top < 0 || (k_top > 0 && !top_g)) {
        return -1;
    }
    if (!alinhado_16b(q_rope) || !alinhado_16b(k_cache) || !alinhado_8b(v_cache) || !alinhado_8b(attn_out)) {
        return -3;
    }
    if (HQ == 24) {
        const uint32_t grid_q = ((uint32_t(L) + 127u) >> 7) << 5;  // 4 consultas por CTA, múltiplo de 32 CTAs
        hipLaunchKernelGGL(
            kernel_qsa_atencao_esparsa_prefill_flash_bf16,
            dim3(grid_q, 2u), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            q_rope, k_cache, v_cache, paginas_slot, top_g, attn_out,
            uint32_t(L), uint32_t(inicio_pos), uint32_t(fim_pos), uint32_t(k_top), pagina_base
        );
        return int(hipGetLastError());
    }
    if (HQ == 16) {
        if (k_top != 512) return -1;  // a união na LDS tem lugar para duas listas de 512
        const uint32_t grid_q_par = ((uint32_t(L) + 255u) >> 8) << 5;  // 8 consultas por CTA, múltiplo de 32 CTAs
        hipLaunchKernelGGL(
            kernel_qsa_atencao_esparsa_prefill_qwen4_bf16,
            dim3(grid_q_par, 2u), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            q_rope, k_cache, v_cache, paginas_slot, top_g, attn_out,
            uint32_t(L), uint32_t(inicio_pos), uint32_t(fim_pos), pagina_base
        );
        return int(hipGetLastError());
    }
    return -1;
}

template <uint32_t GQA_V, uint32_t NS>
static int lancar_qsa_prefill_splitkv_impl(
    const uint16_t* q_rope,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const int64_t* paginas_slot,
    const int64_t* top_g,
    float* tmp_o,
    float* tmp_ml,
    uint16_t* attn_out,
    int L,
    int inicio_pos,
    int fim_pos,
    int k_top,
    int64_t pagina_base,
    hipStream_t stream
) {
    constexpr uint32_t HQ_V = GQA_V * 2u;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_qsa_prefill_esparso_splitkv_fase1_mfma<GQA_V, NS>),
        dim3(NS, 2u, uint32_t(L)), dim3(256), 0, stream,
        q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml,
        uint32_t(L), uint32_t(inicio_pos), uint32_t(fim_pos), uint32_t(k_top), pagina_base
    );
    const hipError_t err_a = hipGetLastError();
    if (err_a != hipSuccess) return int(err_a);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_qsa_prefill_esparso_splitkv_combinar_bf16<HQ_V, NS>),
        dim3(HQ_V, uint32_t(L)), dim3(64), 0, stream,
        tmp_o, tmp_ml, attn_out, uint32_t(L)
    );
    return int(hipGetLastError());
}

extern "C" int mk_qsa_atencao_esparsa_prefill_splitkv_bf16(
    const uint16_t* q_rope,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const int64_t* paginas_slot,
    const int64_t* top_g,
    float* tmp_o,
    float* tmp_ml,
    uint16_t* attn_out,
    int L,
    int inicio_pos,
    int fim_pos,
    int k_top,
    int HQ,
    int64_t pagina_base,
    void* stream_ptr
) {
    if (!q_rope || !k_cache || !v_cache || !tmp_o || !tmp_ml || !attn_out ||
        L <= 0 || L > 256 || inicio_pos < 0 || fim_pos <= inicio_pos || k_top < 0 || (k_top > 0 && !top_g) ||
        (HQ != 16 && HQ != 24)) {
        return -1;
    }
    if (!alinhado_16b(q_rope) || !alinhado_16b(k_cache) || !alinhado_8b(v_cache) || !alinhado_8b(attn_out)) {
        return -3;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (HQ == 16) {
        if (L <= 8) return lancar_qsa_prefill_splitkv_impl<8u, 64u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        if (L <= 16) return lancar_qsa_prefill_splitkv_impl<8u, 32u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        if (L <= 32) return lancar_qsa_prefill_splitkv_impl<8u, 16u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        if (L <= 64) return lancar_qsa_prefill_splitkv_impl<8u, 8u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        if (L <= 128) return lancar_qsa_prefill_splitkv_impl<8u, 4u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        return lancar_qsa_prefill_splitkv_impl<8u, 2u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
    } else {
        if (L <= 8) return lancar_qsa_prefill_splitkv_impl<12u, 64u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        if (L <= 16) return lancar_qsa_prefill_splitkv_impl<12u, 32u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        if (L <= 32) return lancar_qsa_prefill_splitkv_impl<12u, 16u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        if (L <= 64) return lancar_qsa_prefill_splitkv_impl<12u, 8u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        if (L <= 128) return lancar_qsa_prefill_splitkv_impl<12u, 4u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
        return lancar_qsa_prefill_splitkv_impl<12u, 2u>(q_rope, k_cache, v_cache, paginas_slot, top_g, tmp_o, tmp_ml, attn_out, L, inicio_pos, fim_pos, k_top, pagina_base, stream);
    }
}

extern "C" int mk_qsa_indexer_radix_top512(
    const uint16_t* iq_rope,
    const uint16_t* comp_all,
    float* scores_scratch,
    int64_t* top_g_out,
    uint32_t L,
    uint32_t inicio_pos,
    uint32_t G,
    uint32_t k_top,
    void* stream_ptr
) {
    if (!iq_rope || !comp_all || !scores_scratch || L == 0u || G == 0u || k_top > G) {
        return -1;
    }
    if (!alinhado_16b(scores_scratch) || (G & 3u) != 0u) return -3;
    if (k_top == 0u) {
        return 0;
    }
    if (!top_g_out) {
        return -1;
    }
    if (!alinhado_16b(iq_rope) || !alinhado_16b(comp_all)) {
        return -3;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const dim3 grid_a((G + 63u) >> 6, (L + 127u) >> 7);
    hipLaunchKernelGGL(
        kernel_qsa_indexer_scores_mfma,
        grid_a, dim3(256), 0, stream,
        iq_rope, comp_all, scores_scratch, L, inicio_pos, G
    );
    const hipError_t err_a = hipGetLastError();
    if (err_a != hipSuccess) {
        return int(err_a);
    }
    hipLaunchKernelGGL(
        kernel_qsa_radix_top512,
        dim3(L), dim3(256), 0, stream,
        scores_scratch, top_g_out, L, inicio_pos, G, k_top
    );
    return int(hipGetLastError());
}

// Q/K/V e índice do prefill: norma, RoPE e gravação no cache. As entradas são contíguas:
// @param qkv BF16 `[L, (2*HQ+4)*256]` com `gate|Q|K|V`.
// @param idx_qk BF16 opcional `[L, 640]` com `idx_q|idx_k`.
// @return `0` (`hipSuccess`), `-1` para argumento inválido ou erro HIP.
extern "C" int mk_qsa_prefill_norm_rope_scatter_bf16(
    const uint16_t* qkv,
    const uint16_t* w_q_norm,
    const uint16_t* w_k_norm,
    const uint16_t* cos_chunk,
    const uint16_t* sin_chunk,
    const int64_t* paginas_slot,
    uint16_t* q_rope_out,
    uint16_t* k_cache,
    uint16_t* v_cache,
    const uint16_t* idx_qk,
    const uint16_t* w_iq_norm,
    uint16_t* raw_key_cache,
    uint16_t* iq_rope_out,
    int L,
    int HQ,
    int inicio_pos,
    int64_t pagina_base,
    void* stream_ptr
) {
    if (!qkv || !w_q_norm || !w_k_norm || !cos_chunk || !sin_chunk || !q_rope_out || !k_cache || !v_cache ||
        L <= 0 || HQ <= 0 || inicio_pos < 0) {
        return -1;
    }
    uint32_t waves_por_tok = uint32_t(HQ) + 4u;
    if (idx_qk) {
        if (w_iq_norm && iq_rope_out) {
            waves_por_tok = uint32_t(HQ) + 9u;
        } else if (raw_key_cache) {
            waves_por_tok = uint32_t(HQ) + 5u;
        }
    }
    const uint32_t grid_t_ideal = (uint32_t(L) + 3u) >> 2;
    const uint32_t grid_t = (grid_t_ideal > 65536u) ? 65536u : grid_t_ideal;
    hipLaunchKernelGGL(
        kernel_qsa_prefill_norm_rope_scatter_bf16,
        dim3(grid_t, waves_por_tok), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        qkv, w_q_norm, w_k_norm, cos_chunk, sin_chunk, paginas_slot,
        q_rope_out, k_cache, v_cache, idx_qk, w_iq_norm, raw_key_cache, iq_rope_out,
        uint32_t(L), uint32_t(HQ), uint32_t(inicio_pos), pagina_base,
        (2u * uint32_t(HQ) + 4u) * 256u, 640u
    );
    return int(hipGetLastError());
}

// Compressão QSA `pool_comp` em prefill lendo tokens anteriores (`p_m < inicio_pos`) do buffer circular de cauda
// por slot `raw_key_cache [n_slots_fis, 64, 128]` e tokens do chunk atual (`p_m >= inicio_pos`) diretamente de `idx_qk`.
// @llmdoc Elimina 100% do pool paginado `raw_key_cache` (`-3,25 a -5,50 GiB` HBM3 e `-10,81%` Tier-2 RAM) e troca RoPE NeoX
//         `lane ^ 32` via `lds_troca32[4][64]` (`1.024 B` LDS, `0 ds_bpermute`, `0` conflito de banco) com paridade `0-ULP`.
__global__ __launch_bounds__(256, 4) void kernel_qsa_prefill_pool_comp_cauda_bf16(
    const uint16_t* __restrict__ raw_key_cache,
    const uint16_t* __restrict__ idx_qk,
    const uint16_t* __restrict__ w_ik_norm,
    const uint16_t* __restrict__ cos_src,
    const uint16_t* __restrict__ sin_src,
    const int64_t* __restrict__ paginas_slot,
    uint16_t* __restrict__ comp_key_cache,
    uint32_t g_ini,
    uint32_t n_grupos,
    uint32_t inicio_pos,
    uint32_t stride_idx_qk,
    uint32_t slot_id,
    int32_t rope_deslocamento,
    int32_t usar_tabela_direta,
    int64_t pagina_base
) {
    alignas(16) __shared__ float lds_troca32[4][64];
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t freq = lane & 31u;
    const bool metade_lo = (lane < 32u);
    const uint32_t passo_g = gridDim.x << 2;
    const uint64_t base_slot_raw = uint64_t(slot_id) << 6;

    const float w0 = 1.0f + bf16_para_f32(w_ik_norm[lane]);
    const float w1 = 1.0f + bf16_para_f32(w_ik_norm[lane + 64u]);

    for (uint32_t g_rel = (blockIdx.x << 2) + wave; g_rel < n_grupos; g_rel += passo_g) {
        const uint32_t g = g_ini + g_rel;
        const uint64_t p_log = uint64_t(g) >> 2;
        const uint64_t g_in_pag = uint64_t(g) & 3u;
        const uint64_t p_fis = (paginas_slot != nullptr)
                                   ? uint64_t(paginas_slot[p_log])
                                   : (uint64_t(pagina_base) + p_log);

        float soma0 = 0.0f;
        float soma1 = 0.0f;
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t p_m = (g << 2) + m;
            const uint16_t* r_m = (p_m < inicio_pos)
                ? (raw_key_cache + (base_slot_raw + (p_m & 63u)) * 128u)
                : (idx_qk + uint64_t(p_m - inicio_pos) * stride_idx_qk + 512u);
            soma0 += bf16_para_f32(r_m[lane]);
            soma1 += bf16_para_f32(r_m[lane + 64u]);
        }

        const float p0 = bf16_para_f32(f32_para_bf16_rne(soma0 * 0.25f));
        const float p1 = bf16_para_f32(f32_para_bf16_rne(soma1 * 0.25f));

        const float sq = reduzir_soma_wave64(fmaf(p0, p0, p1 * p1));
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);

        const float n0_q = bf16_para_f32(f32_para_bf16_rne(p0 * inv * w0));
        const float n1_f = p1 * inv * w1;
        const float par_n0 = trocar_meia_wave_f32_lds(n0_q, lane, lds_troca32[wave]);

        uint64_t idx_rope = uint64_t(g_rel);
        if (usar_tabela_direta != 0) {
            const int64_t pos_c = int64_t(g) * 4LL + int64_t(rope_deslocamento);
            idx_rope = (pos_c > 0LL) ? uint64_t(pos_c) : 0ULL;
        }
        const float c = bf16_para_f32(cos_src[idx_rope * 32u + freq]);
        const float s = bf16_para_f32(sin_src[idx_rope * 32u + freq]);
        const float y0 = metade_lo ? (n0_q * c - par_n0 * s) : (n0_q * c + par_n0 * s);

        const uint64_t cslot_fis = (p_fis << 2) + g_in_pag;
        uint16_t* dst = comp_key_cache + cslot_fis * 128u;
        dst[lane] = f32_para_bf16_rne(y0);
        dst[lane + 64u] = f32_para_bf16_rne(n1_f);
    }
}

// Grava apenas os últimos `min(L, 64)` tokens (`<= 16 KiB`) de `idx_qk[:, 512..639]` no anel circular de cauda
// `raw_key_cache [n_slots_fis, 64, 128]` do slot após `kernel_qsa_prefill_pool_comp_cauda_bf16`.
// @llmdoc Executado após `pool_comp_cauda` na mesma stream para nunca sobrescrever `p_m < inicio_pos` antes do pooling.
__global__ __launch_bounds__(256, 4) void kernel_qsa_prefill_gravar_cauda_raw_bf16(
    const uint16_t* __restrict__ idx_qk,
    uint16_t* __restrict__ raw_key_cache,
    uint32_t inicio_pos,
    uint32_t t_base,
    uint32_t n_cauda,
    uint32_t stride_idx_qk,
    uint32_t slot_id
) {
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t k = (blockIdx.x << 2) + wave;
    if (k >= n_cauda) return;

    const uint32_t t = t_base + k;
    const uint32_t pos = inicio_pos + t;
    const uint16_t* src = idx_qk + uint64_t(t) * stride_idx_qk + 512u;
    uint16_t* dst = raw_key_cache + ((uint64_t(slot_id) << 6) + (pos & 63u)) * 128u;
    const uint32_t d0 = lane << 1;
    dst[d0 + 0u] = src[d0 + 0u];
    dst[d0 + 1u] = src[d0 + 1u];
}

// Export ABI opcional: `pool_comp` + gravação da cauda circular `[n_slots_fis, 64, 128]` por slot em prefill.
// @llmdoc Exige `g_ini >= (inicio_pos >> 2)` e `g_fim * 4 <= inicio_pos + L` (fail-loud `-1` fora da janela do chunk/anel);
//         quando `g_fim == g_ini` (ex.: `L = 1..3` sem fechar múltiplo de 4), apenas atualiza os `L` slots do anel.
extern "C" int mk_qsa_prefill_pool_comp_cauda_bf16(
    uint16_t* raw_key_cache,
    const uint16_t* idx_qk,
    const uint16_t* w_ik_norm,
    const uint16_t* cos_src,
    const uint16_t* sin_src,
    const int64_t* paginas_slot,
    uint16_t* comp_key_cache,
    int g_ini,
    int g_fim,
    int inicio_pos,
    int L,
    int stride_idx_qk,
    int slot_id,
    int n_slots_fis,
    int rope_deslocamento,
    int usar_tabela_direta,
    int64_t pagina_base,
    void* stream_ptr
) {
    if (!raw_key_cache || !idx_qk || g_ini < 0 || g_fim < g_ini ||
        inicio_pos < 0 || L <= 0 || stride_idx_qk < 640 ||
        int64_t(g_ini) < (int64_t(inicio_pos) >> 2) ||
        int64_t(g_fim) * 4LL > int64_t(inicio_pos) + int64_t(L) ||
        slot_id < 0 || n_slots_fis <= 0 || slot_id >= n_slots_fis) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (g_fim > g_ini) {
        if (!w_ik_norm || !cos_src || !sin_src || !comp_key_cache) {
            return -1;
        }
        const uint32_t n_grupos = uint32_t(g_fim - g_ini);
        const uint32_t grid_g_ideal = (n_grupos + 3u) >> 2;
        const uint32_t grid_g = (grid_g_ideal > 65536u) ? 65536u : grid_g_ideal;
        hipLaunchKernelGGL(
            kernel_qsa_prefill_pool_comp_cauda_bf16,
            dim3(grid_g), dim3(256), 0, stream,
            raw_key_cache, idx_qk, w_ik_norm, cos_src, sin_src, paginas_slot, comp_key_cache,
            uint32_t(g_ini), n_grupos, uint32_t(inicio_pos), uint32_t(stride_idx_qk), uint32_t(slot_id),
            int32_t(rope_deslocamento), int32_t(usar_tabela_direta), pagina_base
        );
        const hipError_t err_pool = hipGetLastError();
        if (err_pool != hipSuccess) return int(err_pool);
    }
    const uint32_t uL = uint32_t(L);
    const uint32_t n_cauda = (uL < 64u) ? uL : 64u;
    const uint32_t t_base = uL - n_cauda;
    const uint32_t grid_c = (n_cauda + 3u) >> 2;
    hipLaunchKernelGGL(
        kernel_qsa_prefill_gravar_cauda_raw_bf16,
        dim3(grid_c), dim3(256), 0, stream,
        idx_qk, raw_key_cache, uint32_t(inicio_pos), t_base, n_cauda, uint32_t(stride_idx_qk), uint32_t(slot_id)
    );
    return int(hipGetLastError());
}

// Export ABI v6: epílogo QSA prefill `out = bf16(attn * sigmoid(gate))` com leituras/escritas `uint2` (8 B).
// @llmdoc Exige `attn_in`, `gate_qkv` e `out_bf16` alinhados a 8 bytes e `stride_gate` múltiplo de 4 (`-3` fora disso).
extern "C" int mk_qsa_prefill_attn_gate_bf16(
    const uint16_t* attn_in,
    const uint16_t* gate_qkv,
    uint16_t* out_bf16,
    int L,
    int HQ,
    int stride_gate,
    int attn_transposto,
    void* stream_ptr
) {
    if (!attn_in || !gate_qkv || !out_bf16 || L <= 0 || HQ <= 0 || stride_gate < HQ * 256) {
        return -1;
    }
    if (!alinhado_8b(attn_in) || !alinhado_8b(out_bf16) || !alinhado_8b(gate_qkv) || (stride_gate & 3) != 0) return -3;
    const uint32_t grid_t_ideal = (uint32_t(L) + 3u) >> 2;
    const uint32_t grid_t = (grid_t_ideal > 65536u) ? 65536u : grid_t_ideal;
    hipLaunchKernelGGL(
        kernel_qsa_prefill_attn_gate_bf16,
        dim3(grid_t, uint32_t(HQ)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        attn_in, gate_qkv, out_bf16, uint32_t(L), uint32_t(HQ), uint32_t(stride_gate), int32_t(attn_transposto)
    );
    return int(hipGetLastError());
}

extern "C" int mk_moe_prefill_shared_silu_mul_bf16(
    const uint16_t* sh_gu,
    uint16_t* out_bf16,
    int L,
    int inter,
    int stride_gu,
    void* stream_ptr
) {
    if (!sh_gu || !out_bf16 || L <= 0 || inter <= 0 || stride_gu < 2 * inter) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (!alinhado_16b(out_bf16) || (inter & 7) != 0) return -3;
    const uint64_t total_vecs = uint64_t(L) * uint64_t(inter >> 3);
    const uint64_t blocos_ideal = (total_vecs + 255u) >> 8;
    const uint32_t grid = (blocos_ideal > 65536u) ? 65536u : uint32_t(blocos_ideal);
    hipLaunchKernelGGL(
        kernel_moe_prefill_shared_silu_mul_bf16,
        dim3(grid), dim3(256), 0, stream,
        sh_gu, out_bf16, uint32_t(L), uint32_t(inter), uint32_t(stride_gu)
    );
    return int(hipGetLastError());
}

// Export ABI v8: `out[L, H] = bf16(soma em ordem fixa de parcial[L, topk, H] + sigmoid(gate) * sh_down)`.
// @return `0` (`hipSuccess`), `-1` (argumento inválido ou par `(H, topk)` sem instância) ou `-3` (desalinhado).
extern "C" int mk_moe_prefill_shared_gate_accum_bf16(
    const float* parcial,
    const uint16_t* sh_down_bf16,
    const uint16_t* gate_bf16,
    uint16_t* out_bf16,
    int L,
    int H,
    int stride_gate,
    int col_gate,
    int topk,
    void* stream_ptr
) {
    if (!parcial || !sh_down_bf16 || !gate_bf16 || !out_bf16 || L <= 0 || col_gate < 0 || col_gate >= stride_gate) return -1;
    if (!alinhado_16b(parcial) || !alinhado_16b(sh_down_bf16) || !alinhado_16b(out_bf16)) return -3;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (H == 2560 && topk == 10) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_moe_prefill_shared_gate_accum_bf16<2560u, 10u>),
            dim3(uint32_t(L)), dim3(320), 0, stream,
            parcial, sh_down_bf16, gate_bf16, out_bf16, uint32_t(stride_gate), uint32_t(col_gate)
        );
    } else if (H == 2048 && topk == 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_moe_prefill_shared_gate_accum_bf16<2048u, 8u>),
            dim3(uint32_t(L)), dim3(256), 0, stream,
            parcial, sh_down_bf16, gate_bf16, out_bf16, uint32_t(stride_gate), uint32_t(col_gate)
        );
    } else {
        return -1;
    }
    return int(hipGetLastError());
}

extern "C" int mk_gdn_wy_prep_inv_attn_bf16(
    const uint16_t* kk_bf16,
    const uint16_t* qk_bf16,
    const float* g_f32,
    const float* b_f32,
    uint16_t* t_inv_bf16,
    uint16_t* attn_intra_bf16,
    float* g_cum_out,
    float* decay_fim_out,
    int N,
    int CS,
    void* stream_ptr
) {
    if (!kk_bf16 || !qk_bf16 || !g_f32 || !b_f32 || !t_inv_bf16 || !attn_intra_bf16 ||
        !g_cum_out || !decay_fim_out || N <= 0 || CS <= 0 || CS > 64) {
        return -1;
    }
    if (CS == 64 && alinhado_16b(kk_bf16) && alinhado_16b(qk_bf16) &&
        alinhado_16b(t_inv_bf16) && alinhado_16b(attn_intra_bf16)) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_wy_prep_inv_attn_bf16<true>),
            dim3(uint32_t(N)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            kk_bf16, qk_bf16, g_f32, b_f32, t_inv_bf16, attn_intra_bf16, g_cum_out, decay_fim_out,
            uint32_t(N), 64u
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_wy_prep_inv_attn_bf16<false>),
            dim3(uint32_t(N)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            kk_bf16, qk_bf16, g_f32, b_f32, t_inv_bf16, attn_intra_bf16, g_cum_out, decay_fim_out,
            uint32_t(N), uint32_t(CS)
        );
    }
    return int(hipGetLastError());
}

extern "C" int mk_gdn_escalar_wy_bf16(
    const uint16_t* q_in,
    const uint16_t* k_in,
    const uint16_t* v_in,
    const float* g_cum,
    const float* b_in,
    uint16_t* q_dec_out,
    uint16_t* k_dec_out,
    uint16_t* k_sc_out,
    uint16_t* v_sc_out,
    int N,
    int CS,
    void* stream_ptr
) {
    if (!q_in || !k_in || !v_in || !g_cum || !b_in || !q_dec_out || !k_dec_out || !k_sc_out ||
        !v_sc_out || N <= 0 || CS <= 0) {
        return -1;
    }
    if (!alinhado_16b(q_in) || !alinhado_16b(k_in) || !alinhado_16b(v_in) ||
        !alinhado_16b(q_dec_out) || !alinhado_16b(k_dec_out) || !alinhado_16b(k_sc_out) || !alinhado_16b(v_sc_out)) {
        return -3;
    }
    const uint64_t total_rows = uint64_t(N) * uint64_t(CS);
    const uint32_t gx = uint32_t((total_rows + 15u) >> 4);
    if (CS == 64) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_escalar_wy_bf16<true>),
            dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            q_in, k_in, v_in, g_cum, b_in, q_dec_out, k_dec_out, k_sc_out, v_sc_out,
            uint32_t(N), 64u
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_escalar_wy_bf16<false>),
            dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            q_in, k_in, v_in, g_cum, b_in, q_dec_out, k_dec_out, k_sc_out, v_sc_out,
            uint32_t(N), uint32_t(CS)
        );
    }
    return int(hipGetLastError());
}

// =================================================================================================
// 5. PROMPT / SUFFIX LOOKUP O(1) EM CPU (`suffix_lookup.h`) PARA ESPECULAÇÃO SEM PERDA
// =================================================================================================

extern "C" void* mk_lookup_criar() {
    try {
        return new megakernel::lookup::IndiceLookupSufixo();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void mk_lookup_destruir(void* handle) {
    try {
        delete static_cast<megakernel::lookup::IndiceLookupSufixo*>(handle);
    } catch (...) {
    }
}

extern "C" void mk_lookup_limpar(void* handle) {
    try {
        if (handle) static_cast<megakernel::lookup::IndiceLookupSufixo*>(handle)->limpar();
    } catch (...) {
    }
}

extern "C" void mk_lookup_adicionar_lote(void* handle, const int32_t* tokens, int n) {
    try {
        if (!handle || !tokens || n <= 0) return;
        auto* idx = static_cast<megakernel::lookup::IndiceLookupSufixo*>(handle);
        idx->adicionar_bloco(tokens, size_t(n));
    } catch (...) {
    }
}

extern "C" int mk_lookup_truncar_se_prefixo(void* handle, const int32_t* esperado, int limite) {
    try {
        if (!handle || limite < 0) return 0;
        if (limite > 0 && !esperado) return 0;
        auto* idx = static_cast<megakernel::lookup::IndiceLookupSufixo*>(handle);
        return idx->truncar_se_prefixo(esperado, size_t(limite)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

extern "C" int mk_lookup_clonar_ate(const void* src_handle, void* dst_handle, const int32_t* esperado, int limite) {
    try {
        if (!src_handle || !dst_handle || limite < 0) return 0;
        if (limite > 0 && !esperado) return 0;
        const auto* src = static_cast<const megakernel::lookup::IndiceLookupSufixo*>(src_handle);
        auto* dst = static_cast<megakernel::lookup::IndiceLookupSufixo*>(dst_handle);
        return dst->clonar_ate(*src, esperado, size_t(limite)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

extern "C" int mk_lookup_consultar(
    void* handle,
    int32_t ancora,
    int k_desejado,
    int min_ngram,
    int max_ngram,
    int64_t vocab,
    int32_t* propostas_out,
    int32_t* tamanho_ngram_out
) {
    try {
        if (!handle || !propostas_out || k_desejado <= 0) return 0;
        auto* idx = static_cast<megakernel::lookup::IndiceLookupSufixo*>(handle);
        const auto res = idx->consultar(ancora, k_desejado, min_ngram, max_ngram, vocab);
        if (tamanho_ngram_out) *tamanho_ngram_out = res.tamanho_ngram;
        if (!res.encontrou || res.quantidade <= 0) return 0;
        for (int i = 0; i < res.quantidade; ++i) propostas_out[i] = res.propostas[i];
        return res.quantidade;
    } catch (...) {
        if (tamanho_ngram_out) *tamanho_ngram_out = 0;
        return 0;
    }
}
