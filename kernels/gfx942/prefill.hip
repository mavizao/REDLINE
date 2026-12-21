// Kernels auxiliares nativos HIP (gfx942 / CDNA3) para o prefill matricial de alta vazão (Prefill v23 P2, ABI v7):
// 1. `mk_unshuffle_dequant_fnuz_bf16`: gather + unshuffle16x16 + dequantização FP8 FNUZ -> BF16 (`carregar_u4_nt` em `w_banco`).
// 2. HC Fundido vetorizado `uint4` v23 (`mk_hc_norm_bf16`, `mk_hc_mix_bf16`, `mk_hc_injetar_inplace_bf16`,
//    `mk_hc_injetar_norm_bf16`, 0 B LDS, `w/SIMD=8`, 0 `ds_bpermute`, 0 `v_add_co_u32` em Flash-Next/Qwen4):
//    `fixar_offset_sgpr` preserva `addrspace(1)` em SGPRs (eliminando 64-bit VGPR pointer adds em offsets >= 4096 B),
//    `__builtin_amdgcn_sched_barrier(0)` garante rajada completa MLP=8 em `hc_mix` e `raw_h` primeiro (`vmcnt(10)`) +
//    MLP=10/5 em `hc_injetar_norm` sobreposta a `expf`/redução, `pack2_f32_para_bf16_rne` e `reduzir_soma_wave64`.
// 3. MoE Grouped GEMM FP8 MFMA v22 `BM=64` + Roteamento MoE Fundido ABI v7 (`Occ=4..8`, `<= 128` VGPRs, `0 spill`, `0 ds_bpermute`):
//    - `mk_moe_prefill_topk_softmax_hist_bf16`: leitura única BF16 -> top-K exato (`v_max_u32_dpp`+`readlane`, 0 `ds_bpermute`),
//      softmax FP32 exato (0 `rcpf`) e histograma LDS `s_hist[E]` (Flash `E=512,K=10` e Qwen4 `E=256,K=8`);
//    - `mk_moe_prefill_mapear_ordem_fp32`: funde `tok_ord = ordem_e / K` + `w_ord = flat_w[ordem_e]` em 1 passada coalescida;
//    - `mk_moe_construir_tarefas_hist_i32_gpu`: prefix sum exclusivo `inis` + blocos `BM=64` direto do histograma `int32`;
//    - `mk_moe_quant_a_1x128_fnuz`: quantização direta FP8 E4M3FNUZ `1x128` sobre `mixed [L, K]`;
//    - `mk_moe_quant_gather_a_1x128_fnuz`: gather + quantização FP8 E4M3FNUZ `1x128` (compatibilidade);
//    - `mk_moe_construir_tarefas_gpu`: particionamento em blocos BM=64 na GPU sem sincronização host (compatibilidade v5/v6);
//    - `mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto`: W13 FP8 MFMA indireto `BM=64` (`256` threads = 4 waves,
//      `16.384 B` LDS com involução XOR 1-bit, `Occ=4`, `<= 128` VGPRs, `0 spill`, `0 ds_bpermute` via `ds_swizzle`
//      `broadcast_lane03_quarter_wave`, ordem FIFO VMEM ótima `W_gate_prox` antes de `fa0_prox/fa1_prox`, `sched_barrier`
//      eliminando `s_nop` MFMA->VALU, swizzle XCD-8 temporal sem `nt`, SiLU `expf` + NaN->`0x80u`);
//    - `mk_moe_grouped_gate_up_silu_quant_fp8_mfma`: versão direta `BM=64` sobre `a_ord_fp8` (compatibilidade);
//    - `mk_moe_grouped_down_scatter_fp8_mfma`: W2 FP8 MFMA `BM=64` (`256` threads, `16.384 B` LDS, `Occ=4`, `114–116` VGPRs,
//      `0 spill`, `0 ds_bpermute` via `ds_swizzle`, escala `sw` em SMEM, ordem FIFO VMEM ótima `ds_write_b128(rw0..3)`
//      antes de `fa0..fa3/s_ra`, prefetch de `tok_ord/w_ord` atrás das 32 MFMAs finais, 0 `nt` em W2).
// 4. GDN WY Chunkwise 64 FP32/BF16 v22 (`Occ=4..8`, `0 spill`, `0 ds_bpermute`):
//    - `mk_gdn_wy_interchunk_bf16_mfma`: especialização `template <bool CS_64>` (`<true>` = `115` VGPRs, `56` SGPRs,
//      `12.288 B` LDS `WaveSLds` union, `Occ=4`, `0 spill`, `0 saveexec` no caminho quente), swizzle XCD-8 2D `(h, fatia)`,
//      fusão+interleaving `Passo 1 (w@S || q@S)` sobre leitura única de `lds_ws.s_hl` (`-50% ds_read_b64`, 2× ILP MFMA,
//      0 ULP bit-exato) com `q_c` double-buffered, `uint32_t u_raw[4]` desempacotado (prefetch cross-chunk `w_{c+1}/u_{c+1}`
//      sem `vmcnt(0)` prematuro), `att_c`+`k_c` sobrepostos a `f32_split(vnew)` + Barreira 1, e `k_stage` lote 0 gravado
//      antes dos stores `out_c` (fast-path escalar `chunk_cheio`);
//    - `mk_gdn_wy_prep_inv_attn_bf16`: `template <bool CS_64>`, `16.384 B` LDS exatos (`Occ=4`, `0 ds_bpermute`,
//      `scan_inclusivo_wave64_f32_hillis_steele_lds` 100% bit-exato), Passo 2 + epílogo `t_inv` vetorizados `uint4`
//      (`carregar_u4_nt` em `kk`/`qk`, `pack2_f32_para_bf16_rne`, `8×` menos transações HBM3) e Passo 3 sem `saveexec`;
//    - `mk_gdn_escalar_wy_bf16`: `template <bool CS_64>` (`gc_fim` em SMEM, 0 divisão 64-bit, `carregar_u4_nt` em `q/k/v`,
//      `29` VGPRs, `Occ=8`, `0 B` LDS);
//    - `mk_gdn_conv1d_silu_bf16`: v22 vetorizado `uint4` (`8` canais/thread, pesos BF16 compactos `62` VGPRs -> `w/SIMD=8`,
//      double-buffer `x3_cur`, `T_BLK=64` reduzindo halo pela metade, `carregar_u4_nt`, `pack2_f32_para_bf16_rne`, 0 `rcpf`);
//    - `mk_gdn_preparar_chunks_bf16` e `mk_gdn_gate_rmsnorm_bf16`: bases SGPR uniformes por CTA (0 divisão vetorial
//      `wid / 48`), `carregar_u4_nt` seletivo (`V` em `preparar_chunks`; `core`/`z` em `gate_rmsnorm`), `pack2` (`Occ=8`, 0 B LDS).
// 5. QSA Atenção Esparsa Paginada Direta v20 (`Occ=4`, `<= 128` VGPRs ELF, `0 spill`, `0 private_seg`, `0 ds_bpermute`):
//    - Qwen4 (`HQ=16`, `GQA=8`, `grid.y=2`): `kernel_qsa_atencao_esparsa_prefill_bf16_par<8u>` (`14.848 B` LDS,
//      `0 __syncthreads()`, `Q_REG_N=10` + `Q_LDS_N=6` + `lds_p[4][16][16]` XOR 0-conflito -> **0 `ds_bpermute`**):
//      2 queries consecutivas `(q0, q1)`/wave, swizzle XCD-8 contíguo, pipeline SGPR de blocos KV sobreposto à 2ª metade
//      de `V`, double-buffer `qla/qlb` em `lds_q`, softmax DPP puro e `V`/epílogo `U32x4_a8` com `pack2_f32_para_bf16_rne`;
//    - Flash-Next (`HQ=24`, `GQA=12`, `grid.y=2`, todos os `L`): `kernel_qsa_atencao_esparsa_prefill_bf16<12u>`
//      (`16.384 B` LDS wave-privada com `lds_p` XOR 0-conflito sobreposto ao rescale -> **0 `ds_bpermute`**, `0 __syncthreads()`,
//      slots 32-bit em SGPRs `90` SGPRs, double-buffer `qla/qlb`, swizzle XCD-8 contíguo, `U32x4_a8` + `pack2_f32_para_bf16_rne`) +
//      Indexer MFMA v15 + Radix Top-K v21 (LPT + 4× float4 MLP) + Prólogo/Epílogo ABI v6.
// 6. MoE Shared Prefill vetorizado (`mk_moe_prefill_shared_silu_mul_bf16`, `mk_moe_prefill_shared_gate_accum_bf16`).
// 7. Variantes Qwen4 (`*_q4`: H=2048, I_MOE=512, HV_GDN=32, C_CONV=8192, PLE_COLS=128) preservando 100% Flash-Next.
//
// @package megakernel.native.gfx942
// @llmdoc Compilado com `hipcc -O3 -shared -fPIC --offload-arch=gfx942` (zero ATOM, zero aiter, zero SHA gate).
//         Opera 100% sobre os pesos residentes HBM3 (`shuffle16x16` + escalas 128x128 já dobradas ×2 para FNUZ).
//         Regra física CDNA3 (`gfx942`) de blindagem Non-Temporal do MALL de `256 MiB` (`MALL Pinning`):
//         (a) Loads non-temporais (`carregar_u4_nt` / `carregar_u32_nt` / `__builtin_nontemporal_load`) em pesos/tabelas
//             de streaming são aplicados SOMENTE quando cada byte de peso é lido por 1 único CTA no lançamento
//             (`grid_m == 1` / reuso inter-CTA nulo, ex.: `w_banco` em `kernel_unshuffle_dequant_fnuz_bf16` e
//             `tabela_ple_dev` em `kernel_ple_hash_gather_dequant_bf16`), ou em entradas efêmeras dead-on-arrival `> L2`
//             que morrem no próprio CTA consumidor;
//         (b) JAMAIS se aplica `NT` em pesos de GEMMs 2D tiled com `grid_m > 1` (como os 3 kernels MoE Grouped GEMM FP8
//             `BM=64` com `gridDim.y = max_blocos > 1` e `swizzle_xcd8_linear`, onde múltiplos CTAs do mesmo expert
//             compartilham o mesmo tile de `W13`/`W2` via L2 de `4 MiB/XCD` e MALL de `256 MiB`), nem em pesos 1D/conv
//             compactos reutilizados ao longo de `L` tokens, nem em leituras/escritas de ativações produtor->consumidor.

#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <mutex>
#include "suffix_lookup.h"

namespace {

using F32x4 = float __attribute__((ext_vector_type(4)));
using I16x4 = short __attribute__((ext_vector_type(4)));
using U32x2_a8 = uint32_t __attribute__((ext_vector_type(2), aligned(8)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
using U32x4_a8 = uint32_t __attribute__((ext_vector_type(4), aligned(8)));

// Tabela constante de decodificação exata E4M3FNUZ (bias = 8, 0x80 = NaN, 0x00 = +0.0).
__constant__ float kLutFnuz[256];
static std::atomic<uint64_t> gLutMascaraDispositivos{0ull};
static std::mutex gLutMutex;

static hipError_t inicializar_lut_fnuz_se_necessario(hipStream_t stream) {
    int dev = 0;
    const hipError_t e_dev = hipGetDevice(&dev);
    if (e_dev != hipSuccess) return e_dev;
    if (dev < 0 || dev >= 64) return hipErrorInvalidDevice;
    const uint64_t bit = 1ull << uint32_t(dev);
    if ((gLutMascaraDispositivos.load(std::memory_order_acquire) & bit) != 0ull) {
        return hipSuccess;
    }

    std::lock_guard<std::mutex> lk(gLutMutex);
    if ((gLutMascaraDispositivos.load(std::memory_order_relaxed) & bit) != 0ull) {
        return hipSuccess;
    }
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    const hipError_t e_cap = hipStreamIsCapturing(stream, &cap_st);
    if (e_cap != hipSuccess) return e_cap;
    if (cap_st != hipStreamCaptureStatusNone) {
        return hipErrorStreamCaptureUnsupported;
    }

    float h_lut[256];
    for (int v = 0; v < 256; ++v) {
        if (v == 0x80) {
            h_lut[v] = NAN;
            continue;
        }
        int sinal = (v >> 7) & 1;
        int e = (v >> 3) & 15;
        int m = v & 7;
        float x = (e == 0) ? (float(m) * 0.0009765625f)
                           : ((1.0f + float(m) * 0.125f) * ldexpf(1.0f, e - 8));
        h_lut[v] = sinal ? -x : x;
    }
    const hipError_t err = hipMemcpyToSymbol(HIP_SYMBOL(kLutFnuz), h_lut, sizeof(h_lut), 0, hipMemcpyHostToDevice);
    if (err != hipSuccess) return err;
    gLutMascaraDispositivos.fetch_or(bit, std::memory_order_release);
    return hipSuccess;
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
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// Empacota dois valores FP32 em um par BF16 (`b0 | (b1 << 16)`) com arredondamento RNE bit-exato e seguro contra NaN.
// @param f0 Primeiro valor FP32 (bits 0..15 do retorno).
// @param f1 Segundo valor FP32 (bits 16..31 do retorno).
// @return Palavra `uint32_t` contendo `(bf16(f0), bf16(f1))` idêntica bit a bit a `f32_para_bf16_rne`.
// @llmdoc Usa `isnan` nativo (`v_cmp_u_f32`) e `__builtin_amdgcn_perm(u1, u0, 0x07060302u)` para cortar pela metade
//         as instruções VALU de empacotamento BF16 em `kernel_hc_*` mantendo 100% paridade bit a bit para todo FP32.
__device__ __forceinline__ uint32_t pack2_f32_para_bf16_rne(float f0, float f1) {
    uint32_t u0 = __float_as_uint(f0);
    uint32_t u1 = __float_as_uint(f1);
    u0 += 0x7fffu + ((u0 >> 16) & 1u);
    u1 += 0x7fffu + ((u1 >> 16) & 1u);
    if (isnan(f0)) u0 = 0x7fc00000u;
    if (isnan(f1)) u1 = 0x7fc00000u;
    return __builtin_amdgcn_perm(u1, u0, 0x07060302u);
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

// Decompõe um FP32 em par BF16 (`hi`, `lo`) de forma branchless, preservando finitude perto de `FLT_MAX` e propagando `±inf`/`NaN`.
// @param x Valor FP32 de entrada.
// @param hi Parte alta BF16 (arredondada em RNE, limitada a `±0x7F7Fu` se `x` for finito e RNE estourar para `±inf`).
// @param lo Parte baixa BF16 (`f32_para_bf16_rne(x - bf16_para_f32(hi))` para `x` finito, ou `0` se `x` for não finito).
// @llmdoc Seleção 100% branchless (0 `v_cmp_class_f32`, 0 teste NaN redundante no resíduo finito, 100% bit-exata para todos os
//         `2^32` padrões FP32): para `|x|` em `[0x7f7f8000, 0x7f800000]` (overflow de RNE ou `±inf`), `u >> 16` fornece
//         exatamente `0x7f7f`/`0xff7f` ou `0x7f80`/`0xff80`; o resíduo `x - hi_ef` finito nunca estoura nem produz NaN.
[[maybe_unused]] __device__ __forceinline__ void f32_split_bf16_hi_lo(float x, uint16_t& hi, uint16_t& lo) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t au = u & 0x7fffffffu;
    const bool x_fin = (au < 0x7f800000u);
    uint32_t hi_rne = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    asm volatile("" : "+v"(hi_rne));  // Mantém cálculo incondicional e evita `s_and_saveexec_b64` (select-to-branch).
    const uint32_t hi_sat = (au >= 0x7f7f8000u) ? (u >> 16) : hi_rne;
    const uint32_t hi_u = (au > 0x7f800000u) ? 0x7fc0u : hi_sat;
    const float res = x_fin ? (x - __uint_as_float(hi_u << 16)) : 0.0f;
    const uint32_t ru = __float_as_uint(res);
    hi = uint16_t(hi_u);
    lo = uint16_t((ru + 0x7fffu + ((ru >> 16) & 1u)) >> 16);
}

// Decompõe um FP32 em par BF16 (`hi_top`, `lo_top`) mantendo os 16 bits finais no topo (`bits 31..16`) para empacotamento
// direto via `v_perm_b32(..., 0x07060302u)` sem shifts `>> 16` / `<< 16`, 100% bit-exato contra `f32_split_bf16_hi_lo`.
// @param x Valor FP32 de entrada.
// @param hi_top Parte alta BF16 posicionada nos bits 31..16 (bits 15..0 zerados; limitado a `±0x7F7F0000u` se finito).
// @param lo_top Valor pré-arredondado cujo topo (bits 31..16) é `f32_para_bf16_rne(x - hi)` (ou `0` se `x` não finito).
// @llmdoc Elimina 4 shifts VALU por elemento na decomposição FP32->(hi,lo) do GDN interchunk mantendo 100% paridade bit a bit.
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
// @llmdoc 100% bit-exato a 4× `f32_split_bf16_hi_lo` + `pack_bf16x4_u64`, economizando ~20 VALUs por quadrupla.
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
//         a instrução transcendental e insira os hazards/nops obrigatórios em gfx942. Não é bit-exato contra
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

// Faz broadcast do lane local `R` (`0..3`) dentro de cada quarter-wave de 16 lanes (`0..15`, `16..31`, `32..47`, `48..63`)
// via instrução única `ds_swizzle_b32` em bitmode (`and_mask=0x10`, `or_mask=R`, `xor_mask=0`), 0 `ds_bpermute` e 0 VGPR de endereço.
// @tparam R Índice local de origem dentro do quarter-wave (`0..3`).
// @param x Palavra `uint32_t` carregada nos lanes `off16 == R` de cada quarter-wave.
// @return Palavra do lane `16*grupo + R` replicada em todos os 16 lanes do mesmo `grupo` (`0..3`).
// @llmdoc No `gfx942`, `offset = (R << 5) | 0x10u` preserva o bit 4 de `lane & 31` e fixa bits `3..0 = R`,
//         isolando os 4 quarter-waves independentemente sem emitir `ds_bpermute` nem consumir VGPRs de endereço.
template <uint32_t R>
__device__ __forceinline__ uint32_t broadcast_lane03_quarter_wave_u32(uint32_t x) {
    static_assert(R < 4u, "Indice local R deve estar em 0..3");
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
// @llmdoc Mesmo idioma validado de `dpp_red.h` (`gfx942`), fundido diretamente em `v_add_f32_dpp` / `v_max_f32_dpp`.
template <int D>
__device__ __forceinline__ float dpp_row_ror_f32(float x) {
    static_assert(D > 0 && D < 16, "Deslocamento DPP row_ror deve estar em 1..15");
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
// @llmdoc Usado pelo roteamento MoE top-K fundido ABI v7 (`kernel_moe_prefill_topk_softmax_hist_bf16`) para selecionar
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

// Remapeia de forma bijetiva um índice linear de CTA `wg_id in [0, total)` para os 8 XCDs da MI300X (`gfx942`),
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

// Grava `U32x4` (2 `long long`) em uma fatia `[64]` de LDS aplicando a involução XOR de 1 bit `idx ^ ((idx >> 4) & 1u)`.
// @param tile Fatia de 64 `long long` (512 B, alinhada a 16 B) em LDS.
// @param vec_ld Índice do vetor de 16 B (`0..31`) dentro da fatia.
// @param rw Quatro palavras de 32 bits carregadas de HBM3 (`shuffle16x16`).
// @llmdoc Elimina o conflito de banco 2-way (`off16` vs `off16 + 8`) em `ds_read2st64_b64` com 0 B de LDS extra.
__device__ __forceinline__ void gravar_w128_lds_swz(
    long long (&tile)[64],
    uint32_t vec_ld,
    const U32x4& rw
) {
    const bool trocar = (vec_ld & 8u) != 0u;
    const U32x4 v = trocar ? U32x4{rw[2], rw[3], rw[0], rw[1]} : rw;
    reinterpret_cast<U32x4*>(tile)[vec_ld] = v;
}

// =================================================================================================
// 1. UNSHUFFLE + DEQUANT FNUZ -> BF16 (compatibilidade)
// =================================================================================================
// Desfaz o layout `shuffle16x16` e dequantiza `w_banco` FP8 E4M3FNUZ para `out_bf16` BF16 por expert único selecionado.
// @param w_banco Banco de pesos FP8 `[E, N, K]` em layout `shuffle16x16` (alinhado a 16 B).
// @param s_banco Escalas FP32 `128x128` `[E, N/128, K/128]` (reutilizadas por 1.024 threads vizinhas -> leitura temporal).
// @param ids_experts Índices `[B]` dos experts únicos ativos a desempacotar.
// @param out_bf16 Saída BF16 `[B, N, K]` consumida pelo BMM seguinte (escrita 100% temporal).
// @param B Quantidade de experts únicos no lote (`grid_m == 1` por expert).
// @param N Dimensão de saída da projeção (`N % 128 == 0`).
// @param K Dimensão de redução (`K % 128 == 0`).
// @llmdoc Cada bloco de 16 B de `w_banco` é lido por exatamente 1 única thread / 1 único CTA (`grid_m == 1`, reuso
//         inter-CTA = 0), portanto usa `carregar_u4_nt` para evitar varrer o MALL de 256 MiB com centenas de MiB de
//         pesos FP8; `s_banco` e `out_bf16` permanecem 100% temporais.
__global__ void kernel_unshuffle_dequant_fnuz_bf16(
    const uint8_t* __restrict__ w_banco,
    const float* __restrict__ s_banco,
    const int64_t* __restrict__ ids_experts,
    uint16_t* __restrict__ out_bf16,
    uint32_t B,
    uint32_t N,
    uint32_t K
) {
    const uint32_t blocos_k16 = K >> 4;
    const uint64_t total_blocos = uint64_t(B) * uint64_t(N) * uint64_t(blocos_k16);
    const uint32_t s_cols = K >> 7;
    const uint32_t s_rows = N >> 7;
    const uint64_t stride_w_expert = uint64_t(N) * uint64_t(K);
    const uint64_t stride_s_expert = uint64_t(s_rows) * uint64_t(s_cols);
    const uint32_t k_div_32 = K >> 5;

    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_blocos;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t b = uint32_t(idx / (uint64_t(N) * blocos_k16));
        const uint32_t rem = uint32_t(idx - uint64_t(b) * uint64_t(N) * blocos_k16);
        const uint32_t row = rem / blocos_k16;
        const uint32_t col16 = rem - row * blocos_k16;
        const uint32_t col = col16 << 4;

        const uint64_t eid = uint64_t(ids_experts[b]);
        const uint32_t nb = row >> 4;
        const uint32_t r16 = row & 15u;
        const uint32_t kb = col16 >> 1;
        const uint32_t half = col16 & 1u;

        const uint64_t off_shuf = ((((uint64_t(nb) * k_div_32 + kb) * 2u + half) * 16u + r16) << 4);
        const uint4 raw = carregar_u4_nt(reinterpret_cast<const uint4*>(w_banco + eid * stride_w_expert + off_shuf));
        const float esc = s_banco[eid * stride_s_expert + uint64_t(row >> 7) * s_cols + (col >> 7)];

        const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t out_pares[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = w4[i];
            const uint16_t b0 = f32_para_bf16_rne(kLutFnuz[v & 0xffu] * esc);
            const uint16_t b1 = f32_para_bf16_rne(kLutFnuz[(v >> 8) & 0xffu] * esc);
            const uint16_t b2 = f32_para_bf16_rne(kLutFnuz[(v >> 16) & 0xffu] * esc);
            const uint16_t b3 = f32_para_bf16_rne(kLutFnuz[(v >> 24) & 0xffu] * esc);
            out_pares[2 * i] = uint32_t(b0) | (uint32_t(b1) << 16);
            out_pares[2 * i + 1] = uint32_t(b2) | (uint32_t(b3) << 16);
        }

        uint4* dst = reinterpret_cast<uint4*>(out_bf16 + (uint64_t(b) * N + row) * K + col);
        dst[0] = make_uint4(out_pares[0], out_pares[1], out_pares[2], out_pares[3]);
        dst[1] = make_uint4(out_pares[4], out_pares[5], out_pares[6], out_pares[7]);
    }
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
    static_assert(H_OCULTO % 512u == 0u, "H_OCULTO deve ser multiplo de 512");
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
    static_assert(H_OCULTO % 512u == 0u, "H_OCULTO deve ser multiplo de 512");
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
    static_assert(H_OCULTO % 512u == 0u, "H_OCULTO deve ser multiplo de 512");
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
    static_assert(H_OCULTO % 512u == 0u, "H_OCULTO deve ser multiplo de 512");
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

// 3a. Gather `x_bf16[tok_ord[r]]` + quantização FP8 E4M3FNUZ `1x128` em 1 kernel.
// Cada wave (64 threads) quantiza 1 grupo de 128 elementos; 4 waves/CTA = 4 grupos por CTA.
__global__ void kernel_moe_quant_gather_a_1x128_fnuz(
    const uint16_t* __restrict__ x_bf16,
    const int64_t* __restrict__ tok_ord,
    uint8_t* __restrict__ a_ord_fp8,
    float* __restrict__ sa_ord,
    uint32_t R,
    uint32_t K
) {
    const uint32_t ng = K >> 7;  // 20 para K=2560
    const uint64_t total_grupos = uint64_t(R) * ng;
    const uint32_t wave_global = blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
    const uint32_t stride_waves = gridDim.x * (blockDim.x >> 6);
    const uint32_t lane = threadIdx.x & 63u;

    for (uint64_t gid = wave_global; gid < total_grupos; gid += stride_waves) {
        const uint32_t r = uint32_t(gid / ng);
        const uint32_t g = uint32_t(gid - uint64_t(r) * ng);
        const uint64_t tok = uint64_t(tok_ord[r]);
        const uint16_t* src = x_bf16 + tok * K + uint64_t(g) * 128u;
        const float x0 = bf16_para_f32(src[lane]);
        const float x1 = bf16_para_f32(src[lane + 64u]);

        const float maximo = reduzir_max_wave64(fmaxf(fabsf(x0), fabsf(x1)));
        const float escala = fmaxf(maximo, 1e-10f) * (1.0f / 240.0f);
        const float inv = __builtin_amdgcn_rcpf(escala);
        if (lane == 0u) sa_ord[gid] = escala;

        const float a = fminf(240.0f, fmaxf(-240.0f, x0 * inv));
        const float b = fminf(240.0f, fmaxf(-240.0f, x1 * inv));
        const uint32_t bits = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
        uint8_t* dst = a_ord_fp8 + uint64_t(r) * K + uint64_t(g) * 128u;
        dst[lane] = uint8_t(bits);
        dst[lane + 64u] = uint8_t(bits >> 8);
    }
}

// 3a-bis. Quantização direta FP8 E4M3FNUZ `1x128` sobre `mixed [L, K]` sem gather/duplicação (10x menos HBM3).
// Cada wave (64 threads) quantiza 1 grupo de 128 elementos; 4 waves/CTA = 4 grupos por CTA.
// @llmdoc Produz exatamente os mesmos bytes FP8 e escalas F32 que `kernel_moe_quant_gather_a_1x128_fnuz` para cada
//         token `r in [0, L)`, alimentando `kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto` sem `a_ord_fp8`.
__global__ void kernel_moe_quant_a_1x128_fnuz(
    const uint16_t* __restrict__ mixed,
    uint8_t* __restrict__ mixed_fp8,
    float* __restrict__ s_mixed,
    uint32_t L,
    uint32_t K
) {
    const uint32_t ng = K >> 7;
    const uint64_t total_grupos = uint64_t(L) * ng;
    const uint32_t wave_global = blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
    const uint32_t stride_waves = gridDim.x * (blockDim.x >> 6);
    const uint32_t lane = threadIdx.x & 63u;

    for (uint64_t gid = wave_global; gid < total_grupos; gid += stride_waves) {
        const uint32_t r = uint32_t(gid / ng);
        const uint32_t g = uint32_t(gid - uint64_t(r) * ng);
        const uint16_t* src = mixed + uint64_t(r) * K + uint64_t(g) * 128u;
        const float x0 = bf16_para_f32(src[lane]);
        const float x1 = bf16_para_f32(src[lane + 64u]);

        const float maximo = reduzir_max_wave64(fmaxf(fabsf(x0), fabsf(x1)));
        const float escala = fmaxf(maximo, 1e-10f) * (1.0f / 240.0f);
        const float inv = __builtin_amdgcn_rcpf(escala);
        if (lane == 0u) s_mixed[gid] = escala;

        const float a = fminf(240.0f, fmaxf(-240.0f, x0 * inv));
        const float b = fminf(240.0f, fmaxf(-240.0f, x1 * inv));
        const uint32_t bits = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
        uint8_t* dst = mixed_fp8 + uint64_t(r) * K + uint64_t(g) * 128u;
        dst[lane] = uint8_t(bits);
        dst[lane + 64u] = uint8_t(bits >> 8);
    }
}

// 3b. Constrói lista de tarefas `(eid, m0, cnt)` de blocos BM=64 na GPU (ZERO sync CPU-GPU).
// 1 único CTA de 512 threads (1 thread por expert 0..511).
__global__ void kernel_moe_construir_tarefas_gpu(
    const int64_t* __restrict__ e_unicos,
    const int64_t* __restrict__ contagens,
    const int64_t* __restrict__ inicios,
    const int32_t* __restrict__ n_ativos_ptr,
    int32_t* __restrict__ tarefas_e,
    int32_t* __restrict__ tarefas_m0,
    int32_t* __restrict__ tarefas_cnt,
    int32_t* __restrict__ n_tarefas_out,
    int32_t n_ativos_fixo
) {
    const uint32_t tid = threadIdx.x;
    const int32_t n_ativos_s = (n_ativos_ptr != nullptr) ? *n_ativos_ptr : n_ativos_fixo;
    const uint32_t n_ativos = (n_ativos_s <= 0) ? 0u : ((n_ativos_s > 512) ? 512u : uint32_t(n_ativos_s));

    __shared__ int32_t s_blocos[512];
    __shared__ int32_t s_off[512];

    int32_t nb = 0;
    int32_t eid = 0;
    int32_t cnt = 0;
    int32_t ini = 0;
    if (tid < n_ativos) {
        eid = int32_t(e_unicos[tid]);
        cnt = int32_t(contagens[tid]);
        ini = int32_t(inicios[tid]);
        nb = (cnt + 63) >> 6;
    }
    s_blocos[tid] = nb;
    __syncthreads();

    // Prefix sum exclusivo simples em LDS (512 elementos = 9 passos, < 1 µs).
    if (tid == 0u) {
        int32_t acc = 0;
        for (uint32_t i = 0; i < 512u; ++i) {
            s_off[i] = acc;
            acc += s_blocos[i];
        }
        *n_tarefas_out = acc;
    }
    __syncthreads();

    if (tid < n_ativos && nb > 0) {
        const int32_t base = s_off[tid];
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t m0 = ini + b * 64;
            const int32_t rem = cnt - b * 64;
            tarefas_e[base + b] = eid;
            tarefas_m0[base + b] = m0;
            tarefas_cnt[base + b] = rem < 64 ? rem : 64;
        }
    }
}

// 3b-v7a. Roteamento MoE fundido ABI v7: leitura única BF16 -> top-K exato (`v_max_u32_dpp` + `readlane`, 0 `ds_bpermute`)
// + softmax FP32 exato (0 `rcpf`) + histograma LDS `s_hist[E_EXP]` drenado em 1 `atomicAdd` global por expert/CTA.
// Suporta Flash-Next `<512u, 10u>` e Qwen4 `<256u, 8u>` com qualquer `stride_logits >= E_EXP` (ex.: 513 e 1281).
// @tparam E_EXP Número de experts roteados (`512` Flash-Next ou `256` Qwen4; múltiplo de 64).
// @tparam K_TOP Número de experts selecionados por token (`10` Flash-Next ou `8` Qwen4; `1 <= K_TOP <= 16`).
// @llmdoc Elimina cast BF16->FP32 `[L, E]`, `torch.topk`, `torch.softmax` e `torch.bincount` em 1 único kernel HIP
//         (`<= 32` VGPRs, `Occ=8`, `0 spill`, `0 private_seg`, `0 ds_bpermute`, `0 rcpf`), preservando 100% a ordem de
//         desempate de `torch.topk(..., largest=True, sorted=True)` (maior valor; em empate, menor índice de expert).
template <uint32_t E_EXP, uint32_t K_TOP>
__global__ __launch_bounds__(256, 4) void kernel_moe_prefill_topk_softmax_hist_bf16(
    const uint16_t* __restrict__ proj_gate_bf16,
    int32_t* __restrict__ topk_ids_out,
    float* __restrict__ topk_w_out,
    int32_t* __restrict__ cnts_out,
    uint32_t L,
    uint32_t stride_logits
) {
    static_assert((E_EXP & 63u) == 0u && E_EXP >= 64u && E_EXP <= 512u, "E_EXP deve ser multiplo de 64 em [64, 512]");
    static_assert(K_TOP >= 1u && K_TOP <= 16u, "K_TOP deve estar em [1, 16]");
    constexpr uint32_t ELEMS = E_EXP >> 6;  // 8 para E=512, 4 para E=256

    __shared__ uint32_t s_hist[E_EXP];
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < E_EXP; e += 256u) {
        s_hist[e] = 0u;
    }
    __syncthreads();

    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t n_waves = gridDim.x << 2;

    for (uint32_t tok = (blockIdx.x << 2) + wave; tok < L; tok += n_waves) {
        const uint16_t* row = proj_gate_bf16 + uint64_t(tok) * stride_logits;

        uint32_t ch[ELEMS];
        uint32_t local_max = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < ELEMS; ++i) {
            const uint32_t eid = (i << 6) + lane;
            const uint16_t ord = bf16_para_ord16_topk(row[eid]);
            const uint32_t chave = (uint32_t(ord) << 16) | (0xffffu - eid);
            ch[i] = chave;
            if (chave > local_max) local_max = chave;
        }

        uint32_t my_id = 0u;
        float my_val = 0.0f;
        float max_v = 0.0f;

        #pragma unroll
        for (uint32_t k = 0u; k < K_TOP; ++k) {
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

        // Softmax FP32 exato paralelizado nos lanes `0..K_TOP-1` via `reduzir_soma_16` DPP (0 `ds_bpermute`, 0 `rcpf`).
        const float e_val = (lane < K_TOP) ? expf(my_val - max_v) : 0.0f;
        const float sum_e = reduzir_soma_16(e_val);
        if (lane < K_TOP) {
            const uint64_t out_off = uint64_t(tok) * K_TOP + lane;
            topk_ids_out[out_off] = int32_t(my_id);
            topk_w_out[out_off] = e_val / sum_e;
            atomicAdd(&s_hist[my_id], 1u);
        }
    }

    __syncthreads();
    for (uint32_t e = tid; e < E_EXP; e += 256u) {
        const uint32_t c = s_hist[e];
        if (c > 0u) {
            atomicAdd(&cnts_out[e], int32_t(c));
        }
    }
}

// 3b-v7b. Funde `tok_ord = ordem_e // K` e `w_ord = flat_w[ordem_e]` em 1 única passada coalescida (0 B LDS, 0 `ds_bpermute`).
// @tparam K_TOP Número de experts por token (`10` Flash-Next, `8` Qwen4; `0` usa `k_dyn`).
// @llmdoc Substitui `torch.div(ordem_e, K, rounding_mode="floor")` + `flat_w[ordem_e]` por 1 micro-kernel HIP `Occ=8`.
template <uint32_t K_TOP>
__global__ __launch_bounds__(256, 4) void kernel_moe_prefill_mapear_ordem_fp32(
    const int64_t* __restrict__ ordem_e,
    const float* __restrict__ flat_w,
    int64_t* __restrict__ tok_ord_out,
    float* __restrict__ w_ord_out,
    uint32_t R,
    uint32_t k_dyn
) {
    const uint32_t tid_global = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t r = tid_global; r < R; r += stride) {
        const uint64_t idx = uint64_t(ordem_e[r]);
        uint64_t tok;
        if constexpr (K_TOP == 8u) {
            tok = idx >> 3;
        } else if constexpr (K_TOP > 0u) {
            tok = idx / K_TOP;
        } else {
            tok = idx / k_dyn;
        }
        tok_ord_out[r] = int64_t(tok);
        w_ord_out[r] = flat_w[idx];
    }
}

// 3b-v7c. Constrói lista de tarefas `(eid, m0, cnt)` de blocos `BM=64` direto do histograma `cnts_E` (`int32_t[E]`),
// fundindo `inis = cumsum(cnts) - cnts` + `construir_tarefas_gpu` em 1 CTA de 512 threads (0 `ds_bpermute`).
// @llmdoc Elimina `torch.bincount`, `torch.cumsum`, subtração e `e_ids_512`/`e_ids_256` no caminho ABI v7.
__global__ __launch_bounds__(512, 1) void kernel_moe_construir_tarefas_hist_i32_gpu(
    const int32_t* __restrict__ cnts_E,
    int32_t* __restrict__ tarefas_e,
    int32_t* __restrict__ tarefas_m0,
    int32_t* __restrict__ tarefas_cnt,
    int32_t* __restrict__ n_tarefas_out,
    uint32_t E
) {
    const uint32_t tid = threadIdx.x;
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_ini[512];
    __shared__ int32_t s_off[512];

    const int32_t cnt = (tid < E) ? cnts_E[tid] : 0;
    s_cnt[tid] = cnt;
    __syncthreads();

    if (tid == 0u) {
        int32_t acc_ini = 0;
        int32_t acc_blk = 0;
        for (uint32_t i = 0u; i < 512u; ++i) {
            const int32_t c = s_cnt[i];
            s_ini[i] = acc_ini;
            s_off[i] = acc_blk;
            acc_ini += c;
            acc_blk += (c + 63) >> 6;
        }
        *n_tarefas_out = acc_blk;
    }
    __syncthreads();

    if (tid < E && cnt > 0) {
        const int32_t ini = s_ini[tid];
        const int32_t base = s_off[tid];
        const int32_t nb = (cnt + 63) >> 6;
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t m0 = ini + b * 64;
            const int32_t rem = cnt - b * 64;
            tarefas_e[base + b] = int32_t(tid);
            tarefas_m0[base + b] = m0;
            tarefas_cnt[base + b] = (rem < 64) ? rem : 64;
        }
    }
}

// 3c. Fusão tripla MoE (cooperativo 4x reuso de W13 em LDS via uint4 coalescido + grid (I_MOE/128, max_blocos) p/ L2!):
// W13 FP8 MFMA direto sobre `shuffle16x16` + SiLU*up + quantização FP8 `1x128`.
// Grid = (I_MOE/128, max_blocos), Block = 256 (4 waves, BM=64).
// Suporta Flash-Next `<2560, 640>` e Qwen4 `<2048, 512>`.
// @llmdoc Regra física CDNA3 (`grid_m > 1`): nos 3 kernels MoE Grouped GEMM `BM=64` (`3c`, `3c-bis`, `3d`),
//         `gridDim.y = max_blocos > 1` instancia múltiplos CTAs por expert `eid` (`nb = ceil(cnt/64) > 1`),
//         compartilhando o mesmo tile de peso `w13_banco[eid]`/`w2_banco[eid]` via L2 (`4 MiB/XCD`) e MALL (`256 MiB`);
//         por isso os loads de pesos em MoE Grouped `BM=64` permanecem estritamente temporais (zero bypass L2/MALL).
template <uint32_t K_OCULTO, uint32_t I_MOE>
__global__ __launch_bounds__(256, 2) void kernel_moe_grouped_gate_up_silu_quant_fp8_mfma(
    const uint8_t* __restrict__ a_ord_fp8,
    const float* __restrict__ sa_ord,
    const uint8_t* __restrict__ w13_banco,
    const float* __restrict__ s13_banco,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    uint8_t* __restrict__ inter_fp8,
    float* __restrict__ s_inter
) {
    static_assert((K_OCULTO & 127u) == 0u && (I_MOE & 127u) == 0u, "K_OCULTO e I_MOE devem ser multiplos de 128");
    const int32_t n_tar_s = *n_tarefas_ptr;
    if (n_tar_s <= 0) return;
    const uint32_t n_tar = uint32_t(n_tar_s);

    const uint32_t g_i = blockIdx.x;  // 0..(NI-1) (cada grupo = 128 cols de gate e 128 cols de up)
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;          // 0..3
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;        // 0..3
    const uint32_t off16 = lane & 15u;       // 0..15
    const uint32_t m_wave_off = wave * 16u;

    constexpr uint32_t K = K_OCULTO;
    constexpr uint32_t N_W13 = 2u * I_MOE;
    constexpr uint32_t NK = K_OCULTO >> 7;
    constexpr uint32_t NI = I_MOE >> 7;
    constexpr uint32_t K_BLKS = K_OCULTO >> 5;

    // Union de 16 KiB: durante K-loop guarda 1 bloco inteiro [128 cols x 128 K] = 16 KiB (primeiro gate, depois up),
    // eliminando pg[8]/pu[8] (-60 VGPRs -> Occupancy=4!) e cortando __syncthreads() pela metade!
    __shared__ union {
        long long w128[4][8][64];  // [p=0..3][tn=0..7][64 long longs = 512 B] = 16.384 B exatos!
        float act[4][8][128];
    } lds;

    const uint32_t tn_ld = tid >> 5;       // 0..7
    const uint32_t vec_ld = tid & 31u;     // 0..31 (16 bytes contíguos no tile 512 B)
    const uint32_t nb_g0 = g_i * 8u + tn_ld;
    const uint32_t nb_u0 = (I_MOE >> 4) + g_i * 8u + tn_ld;
    const uint32_t idx_ll = ((grupo >> 1) << 5) | (off16 << 1) | (grupo & 1u);

    for (uint32_t tar_idx = blockIdx.y; tar_idx < n_tar; tar_idx += gridDim.y) {
    const uint32_t tid_bloco = tar_idx;
    const uint32_t eid = uint32_t(tarefas_e[tid_bloco]);
    const uint32_t m0_blk = uint32_t(tarefas_m0[tid_bloco]);
    const uint32_t cnt_blk = uint32_t(tarefas_cnt[tid_bloco]);

    const bool wave_ativa = (m_wave_off < cnt_blk);
    const uint32_t m_validas = wave_ativa ? ((cnt_blk - m_wave_off < 16u) ? (cnt_blk - m_wave_off) : 16u) : 0u;
    const uint32_t mi = m0_blk + m_wave_off;
    const uint32_t ra = mi + off16;
    const bool ra_ok = wave_ativa && (off16 < m_validas);

    const uint8_t* w13_e = w13_banco + uint64_t(eid) * (uint64_t(N_W13) * K);
    const float* s13_e = s13_banco + uint64_t(eid) * (uint64_t(2u * NI) * NK);
    const float* sw_g_ptr = s13_e + uint64_t(g_i) * NK;
    const float* sw_u_ptr = s13_e + uint64_t(NI + g_i) * NK;

    F32x4 acc_g[8];
    F32x4 acc_u[8];
    #pragma unroll
    for (int tn = 0; tn < 8; ++tn) {
        acc_g[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    for (uint32_t kb_idx = 0; kb_idx < NK; ++kb_idx) {
        const uint32_t kb = kb_idx * 128u;
        long long fa[4];
        #pragma unroll
        for (uint32_t p = 0; p < 4u; ++p) {
            const uint32_t col = kb + p * 32u + grupo * 8u;
            fa[p] = ra_ok ? *reinterpret_cast<const long long*>(a_ord_fp8 + uint64_t(ra) * K + col) : 0LL;
        }

        const float sw_g = sw_g_ptr[kb_idx];
        const float sw_u = sw_u_ptr[kb_idx];
        float sa[4];
        #pragma unroll
        for (uint32_t reg = 0; reg < 4u; ++reg) {
            const uint32_t row_loc = 4u * grupo + reg;
            sa[reg] = (wave_ativa && row_loc < m_validas) ? sa_ord[uint64_t(mi + row_loc) * NK + kb_idx] : 0.0f;
        }

        // 1) Carrega W_gate[128 x 128] cooperativamente (4 loads uint4/thread -> 16 KiB) e acumula acc_g[0..7].
        #pragma unroll
        for (uint32_t p = 0; p < 4u; ++p) {
            const uint32_t k_blk = kb_idx * 4u + p;
            const uint64_t off_g = (uint64_t(nb_g0) * K_BLKS + k_blk) * 512u + uint64_t(vec_ld) * 16u;
            reinterpret_cast<uint4*>(lds.w128[p][tn_ld])[vec_ld] = *reinterpret_cast<const uint4*>(w13_e + off_g);
        }
        __syncthreads();

        if (wave_ativa) {
            #pragma unroll
            for (uint32_t tn = 0; tn < 8u; ++tn) {
                F32x4 pg = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t p = 0; p < 4u; ++p) {
                    pg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[p], lds.w128[p][tn][idx_ll], pg, 0, 0, 0);
                }
                #pragma unroll
                for (uint32_t reg = 0; reg < 4u; ++reg) {
                    acc_g[tn][reg] = fmaf(pg[reg], sa[reg] * sw_g, acc_g[tn][reg]);
                }
            }
        }
        __syncthreads();

        // 2) Carrega W_up[128 x 128] cooperativamente (16 KiB) e acumula acc_u[0..7].
        #pragma unroll
        for (uint32_t p = 0; p < 4u; ++p) {
            const uint32_t k_blk = kb_idx * 4u + p;
            const uint64_t off_u = (uint64_t(nb_u0) * K_BLKS + k_blk) * 512u + uint64_t(vec_ld) * 16u;
            reinterpret_cast<uint4*>(lds.w128[p][tn_ld])[vec_ld] = *reinterpret_cast<const uint4*>(w13_e + off_u);
        }
        __syncthreads();

        if (wave_ativa) {
            #pragma unroll
            for (uint32_t tn = 0; tn < 8u; ++tn) {
                F32x4 pu = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t p = 0; p < 4u; ++p) {
                    pu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa[p], lds.w128[p][tn][idx_ll], pu, 0, 0, 0);
                }
                #pragma unroll
                for (uint32_t reg = 0; reg < 4u; ++reg) {
                    acc_u[tn][reg] = fmaf(pu[reg], sa[reg] * sw_u, acc_u[tn][reg]);
                }
            }
        }
        __syncthreads();
    }

    // SiLU(gate) * up + quantização FP8 E4M3FNUZ 1x128 por linha via LDS privada da wave (16 KiB).
    // Todas as 4 waves participam dos __syncthreads() (sem return/break divergente) para barreira real de compilador e hardware.
    #pragma unroll
    for (uint32_t metade = 0; metade < 2u; ++metade) {
        const uint32_t r_base = metade * 8u;
        const bool ativa_metade = wave_ativa && (r_base < m_validas);
        if (ativa_metade) {
            const bool esta_metade = (grupo >= metade * 2u) && (grupo < metade * 2u + 2u);
            if (esta_metade) {
                const uint32_t g_loc = grupo - metade * 2u;  // 0 ou 1 -> linhas 0..3 ou 4..7
                #pragma unroll
                for (uint32_t tn = 0; tn < 8u; ++tn) {
                    const uint32_t col_loc = tn * 16u + off16;
                    #pragma unroll
                    for (uint32_t reg = 0; reg < 4u; ++reg) {
                        const uint32_t r_loc = g_loc * 4u + reg;
                        if (r_base + r_loc < m_validas) {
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
            for (uint32_t r_loc = 0; r_loc < n_linhas; ++r_loc) {
                const float x0 = lds.act[wave][r_loc][lane];
                const float x1 = lds.act[wave][r_loc][lane + 64u];
                const float maximo = reduzir_max_wave64(fmaxf(fabsf(x0), fabsf(x1)));
                const float escala = fmaxf(maximo, 1e-10f) * (1.0f / 240.0f);
                const float inv = __builtin_amdgcn_rcpf(escala);
                const uint32_t row_glob = mi + r_base + r_loc;
                if (lane == 0u) s_inter[uint64_t(row_glob) * NI + g_i] = escala;
                const float a = fminf(240.0f, fmaxf(-240.0f, x0 * inv));
                const float b = fminf(240.0f, fmaxf(-240.0f, x1 * inv));
                const uint32_t bits = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
                uint8_t* dst = inter_fp8 + uint64_t(row_glob) * I_MOE + uint64_t(g_i) * 128u;
                dst[lane] = uint8_t(bits);
                dst[lane + 64u] = uint8_t(bits >> 8);
            }
        }
        if (metade == 0u) __syncthreads();
    }
    if (tar_idx + gridDim.y < n_tar) __syncthreads();
    }
}

// 3c-bis. Fusão tripla MoE Indireta v13 em 16 KiB LDS (Occupancy=4, 126/128 VGPRs ELF, 0 VGPR spill):
// Lê `mixed_fp8 [L, K]` e `s_mixed [L, K/128]` diretamente via `tok_ord [R]` (ZERO `a_ord_fp8`),
// reutilizando `tok_ra` via broadcast intra-wave `__shfl` 1× por `kb_idx`, com:
//   - Swizzle bijetivo de grade `swizzle_xcd8_linear` agrupando `NI` colunas e blocos consecutivos do mesmo expert
//     no mesmo XCD para aumentar localidade L2 de `mixed_fp8` e `W13`;
//   - Involução XOR de 1 bit em `lds.w128` (`idx_ll ^ ((idx_ll >> 4) & 1u)`) eliminando o conflito de banco
//     2-way em `ds_read2st64_b64` com 0 B de LDS extra;
//   - Bloco único `if (tok_ok)` por meia-iteração para emissão concorrente de `s_mixed`/`fa0`/`fa1`;
//   - Pipeline 4-way de acumuladores `pg[4]`/`pu[4]` separando as 8 MFMAs dos `fmaf`;
//   - Epílogo `reg` externo / `tn` interno + swizzle XOR sem conflito em `lds.act`.
// Grid = (I_MOE/128, max_blocos), Block = 256 (4 waves, BM=64). Suporta `<2560, 640>` e `<2048, 512>`.
// @llmdoc Prefill v13/v17-BoB: preserva exatamente 16.384 B de LDS (`Occ=4`, `0 spill`, `0 private_seg`), ABI v6 intacta,
//         elimina conflito 2-way em `lds.w128`, serialização VMEM em `s_mixed`/`fa0`/`fa1` e `s_nop 5..6` entre MFMA/FMA.
template <uint32_t K_OCULTO, uint32_t I_MOE>
__global__ __launch_bounds__(256, 4) void kernel_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto(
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
    static_assert((K_OCULTO & 127u) == 0u && (I_MOE & 127u) == 0u, "K_OCULTO e I_MOE devem ser multiplos de 128");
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

    // Union de 16 KiB: preserva 4 CTAs/CU em 64 KiB LDS (Occupancy=4 na MI300X).
    __shared__ union {
        long long w128[4][8][64];  // 16.384 B exatos (involução XOR 1 bit -> 0 conflito de banco!)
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

    // Impede LICM de manter derivações de `threadIdx.x` vivas através do laço grid-stride (0 instruções, 0 spill!).
    uint32_t tid = threadIdx.x;
    asm volatile("" : "+v"(tid));
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..3 -> SGPR wave-uniforme
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;        // 0..3
    const uint32_t off16 = lane & 15u;       // 0..15

    const uint32_t m_wave_off = wave * 16u;
    const bool wave_ativa = (m_wave_off < cnt_blk);
    const uint32_t m_validas = wave_ativa ? ((cnt_blk - m_wave_off < 16u) ? (cnt_blk - m_wave_off) : 16u) : 0u;
    const uint32_t mi = m0_blk + m_wave_off;
    const uint32_t ra = mi + off16;
    const bool ra_ok = wave_ativa && (off16 < m_validas);

    // Resolve `tok_ra` (ativação) e `tok_s` (escala apenas nos 16 lanes `off16 < 4`) 1 única vez antes do laço K:
    // 4× menos loads de `s_mixed`, 0 `ds_bpermute` via `broadcast_lane03_quarter_wave_f32<0..3>` e -6 VGPRs de endereço!
    const int64_t tok_ra = ra_ok ? tok_ord[ra] : -1;
    const bool tok_ok = (tok_ra >= 0);
    const uint8_t* a_tok_base = tok_ok ? (mixed_fp8 + uint64_t(tok_ra) * K + uint64_t(grupo) * 8u) : nullptr;
    const uint32_t s_row_loc = (grupo << 2) | off16;
    const bool s_ra_ok = wave_ativa && (off16 < 4u) && (s_row_loc < m_validas);
    const int64_t tok_s = s_ra_ok ? tok_ord[mi + s_row_loc] : -1;
    const bool tok_s_ok = (tok_s >= 0);
    const float* s_tok_base = tok_s_ok ? (s_mixed + uint64_t(tok_s) * NK) : nullptr;

    const uint8_t* w13_e = w13_banco + uint64_t(eid) * (uint64_t(N_W13) * K);
    const float* s13_e = s13_banco + uint64_t(eid) * (uint64_t(2u * NI) * NK);
    const float* sw_g_ptr = s13_e + uint64_t(g_i) * NK;
    const float* sw_u_ptr = s13_e + uint64_t(NI + g_i) * NK;

    const uint32_t tn_ld = tid >> 5;       // 0..7
    const uint32_t vec_ld = tid & 31u;     // 0..31 (16 bytes contíguos no tile 512 B)
    const uint32_t nb_g0 = g_i * 8u + tn_ld;
    // Involução XOR de 1 bit: `off16` (0..7) e `off16 + 8` (8..15) acessam pares de bancos complementares -> 0 conflito!
    const uint32_t idx_ll = ((grupo >> 1) << 5) | (off16 << 1) | ((grupo & 1u) ^ (off16 >> 3));
    const uint8_t* w_g_base = w13_e + uint64_t(nb_g0) * K_BLKS * 512u + uint64_t(vec_ld) * 16u;

    F32x4 acc_g[8];
    F32x4 acc_u[8];
    #pragma unroll
    for (int tn = 0; tn < 8; ++tn) {
        acc_g[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    // Prólogo double-buffered (8 KiB W_gate em `lds.w128[0..1]` + 8 KiB W_up em `lds.w128[2..3]` = 16 KiB):
    // carrega W_gate[kb_idx = 0, half = 0] em `lds.w128[0..1]` sobreposto ao disparo inicial de `fa0/fa1/s_ra`.
    long long fa0_cur = 0LL, fa1_cur = 0LL;
    float s_ra_cur = 0.0f;
    {
        const U32x4 r0 = *reinterpret_cast<const U32x4*>(w_g_base + 0u);
        const U32x4 r1 = *reinterpret_cast<const U32x4*>(w_g_base + 512u);
        if (tok_ok) {
            fa0_cur = *reinterpret_cast<const long long*>(a_tok_base);
            fa1_cur = *reinterpret_cast<const long long*>(a_tok_base + 32u);
        }
        if (tok_s_ok) {
            s_ra_cur = s_tok_base[0u];
        }
        gravar_w128_lds_swz(lds.w128[0][tn_ld], vec_ld, r0);
        gravar_w128_lds_swz(lds.w128[1][tn_ld], vec_ld, r1);
    }

    auto executar_meia_k = [&](uint32_t kb_idx, uint32_t half,
                               long long fa0, long long fa1,
                               float sa0, float sa1, float sa2, float sa3,
                               float sw_g, float sw_u,
                               bool tem_prox,
                               bool carregar_s_prox,
                               long long& fa0_prox, long long& fa1_prox, float& s_ra_prox) {
        const uint32_t off_half = (kb_idx * 4u + half * 2u) * 512u;

        // 1) Consome W_gate[kb_idx, half] em `lds.w128[0..1]` sobreposto ao prefetch de W_up -> `lds.w128[2..3]`.
        //    Dispara ambos `U32x4` de W_up em rajada antes de `grp=0` (esconde latência L2/MALL atrás de 8 MFMAs),
        //    grava `lds.w128[2..3]` após `grp=0` (liberando 8 VGPRs) e computa `grp=1` sem nenhum `vmcnt(0)` no fim!
        {
            const float sag0 = sa0 * sw_g;
            const float sag1 = sa1 * sw_g;
            const float sag2 = sa2 * sw_g;
            const float sag3 = sa3 * sw_g;
            const uint8_t* w_u_ptr = w_g_base + DELTA_W_UP + off_half;
            const U32x4 rw0 = *reinterpret_cast<const U32x4*>(w_u_ptr + 0u);
            const U32x4 rw1 = *reinterpret_cast<const U32x4*>(w_u_ptr + 512u);
            if (wave_ativa) {
                F32x4 pg[4];
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    pg[t] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                        fa0, lds.w128[0][t][idx_ll], F32x4{0.0f, 0.0f, 0.0f, 0.0f}, 0, 0, 0
                    );
                }
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    pg[t] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                        fa1, lds.w128[1][t][idx_ll], pg[t], 0, 0, 0
                    );
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    acc_g[t][0] = fmaf(pg[t][0], sag0, acc_g[t][0]);
                    acc_g[t][1] = fmaf(pg[t][1], sag1, acc_g[t][1]);
                    acc_g[t][2] = fmaf(pg[t][2], sag2, acc_g[t][2]);
                    acc_g[t][3] = fmaf(pg[t][3], sag3, acc_g[t][3]);
                }
            }
            gravar_w128_lds_swz(lds.w128[2][tn_ld], vec_ld, rw0);
            gravar_w128_lds_swz(lds.w128[3][tn_ld], vec_ld, rw1);
            if (wave_ativa) {
                F32x4 pg[4];
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    pg[t] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                        fa0, lds.w128[0][4u + t][idx_ll], F32x4{0.0f, 0.0f, 0.0f, 0.0f}, 0, 0, 0
                    );
                }
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    pg[t] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                        fa1, lds.w128[1][4u + t][idx_ll], pg[t], 0, 0, 0
                    );
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    acc_g[4u + t][0] = fmaf(pg[t][0], sag0, acc_g[4u + t][0]);
                    acc_g[4u + t][1] = fmaf(pg[t][1], sag1, acc_g[4u + t][1]);
                    acc_g[4u + t][2] = fmaf(pg[t][2], sag2, acc_g[4u + t][2]);
                    acc_g[4u + t][3] = fmaf(pg[t][3], sag3, acc_g[4u + t][3]);
                }
            }
        }

        // 2) Consome W_up[kb_idx, half] em `lds.w128[2..3]` sobreposto ao prefetch do próximo W_gate -> `lds.w128[0..1]`.
        //    Ordem FIFO VMEM ótima: dispara `W_gate_prox` ANTES de `grp=0`, grava `lds.w128[0..1]` após `grp=0` (sem
        //    nenhum gather indireto `mixed_fp8` bloqueando a fila VMEM!), e então dispara `fa0_prox`/`fa1_prox`/`s_ra_prox`
        //    ocultos atrás das 8 MFMAs + 16 FMAs de `grp=1` + `__syncthreads()`!
        __syncthreads();
        fa0_prox = 0LL;
        fa1_prox = 0LL;
        {
            const float sau0 = sa0 * sw_u;
            const float sau1 = sa1 * sw_u;
            const float sau2 = sa2 * sw_u;
            const float sau3 = sa3 * sw_u;
            const uint32_t off_prox = off_half + 1024u;
            const uint8_t* w_gp_ptr = w_g_base + off_prox;
            U32x4 rw0 = U32x4{0u, 0u, 0u, 0u};
            U32x4 rw1 = U32x4{0u, 0u, 0u, 0u};
            if (tem_prox) {
                rw0 = *reinterpret_cast<const U32x4*>(w_gp_ptr + 0u);
                rw1 = *reinterpret_cast<const U32x4*>(w_gp_ptr + 512u);
            }
            if (wave_ativa) {
                F32x4 pu[4];
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    pu[t] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                        fa0, lds.w128[2][t][idx_ll], F32x4{0.0f, 0.0f, 0.0f, 0.0f}, 0, 0, 0
                    );
                }
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    pu[t] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                        fa1, lds.w128[3][t][idx_ll], pu[t], 0, 0, 0
                    );
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    acc_u[t][0] = fmaf(pu[t][0], sau0, acc_u[t][0]);
                    acc_u[t][1] = fmaf(pu[t][1], sau1, acc_u[t][1]);
                    acc_u[t][2] = fmaf(pu[t][2], sau2, acc_u[t][2]);
                    acc_u[t][3] = fmaf(pu[t][3], sau3, acc_u[t][3]);
                }
            }
            if (tem_prox) {
                gravar_w128_lds_swz(lds.w128[0][tn_ld], vec_ld, rw0);
                gravar_w128_lds_swz(lds.w128[1][tn_ld], vec_ld, rw1);
                if (tok_ok) {
                    const uint32_t off_a_prox = (kb_idx * 2u + half + 1u) * 64u;
                    const uint8_t* a_ptr = a_tok_base + off_a_prox;
                    fa0_prox = *reinterpret_cast<const long long*>(a_ptr);
                    fa1_prox = *reinterpret_cast<const long long*>(a_ptr + 32u);
                }
                if (carregar_s_prox) {
                    s_ra_prox = tok_s_ok ? s_tok_base[kb_idx + 1u] : 0.0f;
                }
            }
            if (wave_ativa) {
                F32x4 pu[4];
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    pu[t] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                        fa0, lds.w128[2][4u + t][idx_ll], F32x4{0.0f, 0.0f, 0.0f, 0.0f}, 0, 0, 0
                    );
                }
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    pu[t] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                        fa1, lds.w128[3][4u + t][idx_ll], pu[t], 0, 0, 0
                    );
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    acc_u[4u + t][0] = fmaf(pu[t][0], sau0, acc_u[4u + t][0]);
                    acc_u[4u + t][1] = fmaf(pu[t][1], sau1, acc_u[4u + t][1]);
                    acc_u[4u + t][2] = fmaf(pu[t][2], sau2, acc_u[4u + t][2]);
                    acc_u[4u + t][3] = fmaf(pu[t][3], sau3, acc_u[4u + t][3]);
                }
            }
        }
    };

    for (uint32_t kb_idx = 0u; kb_idx < NK; ++kb_idx) {
        const uint32_t kb_s = __builtin_amdgcn_readfirstlane(kb_idx);
        const float sw_g = sw_g_ptr[kb_s];
        const float sw_u = sw_u_ptr[kb_s];

        __syncthreads();  // W_gate[kb_idx, 0] pronto em `lds.w128[0..1]`; `fa0_cur/fa1_cur/s_ra_cur` já em voo!

        // Broadcast intra-quarter-wave via `ds_swizzle_b32` bitmode (0 `ds_bpermute`, 0 VGPR de endereço!).
        const float sa0 = broadcast_lane03_quarter_wave_f32<0u>(s_ra_cur);
        const float sa1 = broadcast_lane03_quarter_wave_f32<1u>(s_ra_cur);
        const float sa2 = broadcast_lane03_quarter_wave_f32<2u>(s_ra_cur);
        const float sa3 = broadcast_lane03_quarter_wave_f32<3u>(s_ra_cur);

        // half = 0 (`tem_prox` sempre verdadeiro em tempo de compilação; pré-carrega `fa0/fa1` de `half = 1`).
        long long fa0_h1 = 0LL, fa1_h1 = 0LL;
        float s_dummy = 0.0f;
        executar_meia_k(kb_idx, 0u, fa0_cur, fa1_cur, sa0, sa1, sa2, sa3, sw_g, sw_u,
                        true, false, fa0_h1, fa1_h1, s_dummy);

        __syncthreads();  // W_gate[kb_idx, 1] pronto em `lds.w128[0..1]`; `fa0_h1/fa1_h1` já chegaram!

        // half = 1 (pré-carrega `fa0/fa1/s_ra` de `kb_idx + 1, half = 0`).
        const bool tem_prox_k = (kb_idx + 1u) < NK;
        long long fa0_nk = 0LL, fa1_nk = 0LL;
        float s_ra_nk = 0.0f;
        executar_meia_k(kb_idx, 1u, fa0_h1, fa1_h1, sa0, sa1, sa2, sa3, sw_g, sw_u,
                        tem_prox_k, true, fa0_nk, fa1_nk, s_ra_nk);
        fa0_cur = fa0_nk;
        fa1_cur = fa1_nk;
        s_ra_cur = s_ra_nk;
    }
    __syncthreads();

    // Epílogo SiLU(gate) * up + quantização FP8 E4M3FNUZ 1x128 em 16 KiB LDS (todas as 4 waves nas barreiras).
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
                const float maximo = reduzir_max_wave64(fmaxf(fabsf(x0), fabsf(x1)));
                const float escala = fmaxf(maximo, 1e-10f) * (1.0f / 240.0f);
                const float inv = __builtin_amdgcn_rcpf(escala);
                const uint32_t row_glob = mi + r_base + r_loc;
                if (lane_ep == 0u) s_inter[uint64_t(row_glob) * NI + g_i] = escala;
                const float s0 = x0 * inv;
                const float s1 = x1 * inv;
                const float a = isnan(s0) ? s0 : fminf(240.0f, fmaxf(-240.0f, s0));
                const float b = isnan(s1) ? s1 : fminf(240.0f, fmaxf(-240.0f, s1));
                const uint32_t bits = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
                uint8_t* dst = inter_fp8 + uint64_t(row_glob) * I_MOE + uint64_t(g_i) * 128u;
                dst[lane_ep] = isnan(x0) ? 0x80u : uint8_t(bits);
                dst[lane_ep + 64u] = isnan(x1) ? 0x80u : uint8_t(bits >> 8);
            }
        }
        if (metade == 0u) __syncthreads();
    }
    if (tar_idx + gridDim.y < n_tar) __syncthreads();
    }
}

// 3d. W2 FP8 MFMA v13 (cooperativo 4x reuso de W2 em 16 KiB LDS com involução XOR 1-bit sem conflito de banco +
// swizzle XCD-8 agrupando NH=20/16 colunas e blocos consecutivos do mesmo expert na L2/XCD + bloco único `if (ra_ok)`
// para loads concorrentes de `inter_fp8`/`s_inter` + epílogo `reg` externo / `tn` interno nos `atomicAdd` FP32).
// Suporta `<2560, 640>` e `<2048, 512>`.
// @llmdoc Prefill v13/v17-BoB: preserva exatamente 16.384 B LDS (`Occ=4`, `128` VGPRs ELF, `0 spill`, `0 private_seg`),
//         ABI v6 intacta, elimina conflito 2-way em `lds_w2` e compartilha o cálculo de ponteiro `saida_acc` no epílogo.
template <uint32_t K_OCULTO, uint32_t I_MOE>
__global__ __launch_bounds__(256, 4) void kernel_moe_grouped_down_scatter_fp8_mfma(
    const uint8_t* __restrict__ inter_fp8,
    const float* __restrict__ s_inter,
    const uint8_t* __restrict__ w2_banco,
    const float* __restrict__ s2_banco,
    const int64_t* __restrict__ tok_ord,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tarefas_e,
    const int32_t* __restrict__ tarefas_m0,
    const int32_t* __restrict__ tarefas_cnt,
    const int32_t* __restrict__ n_tarefas_ptr,
    float* __restrict__ saida_acc
) {
    static_assert((K_OCULTO & 127u) == 0u && (I_MOE & 127u) == 0u, "K_OCULTO e I_MOE devem ser multiplos de 128");
    constexpr uint32_t K = I_MOE;
    constexpr uint32_t N_W2 = K_OCULTO;
    constexpr uint32_t NK = I_MOE >> 7;
    constexpr uint32_t NH = K_OCULTO >> 7;
    constexpr uint32_t K_BLKS = I_MOE >> 5;

    const int32_t n_tar_s = *n_tarefas_ptr;
    if (n_tar_s <= 0) return;
    const uint32_t n_tar = uint32_t(n_tar_s);
    const uint32_t total_ativos = n_tar * NH;

    // Bloco único W2[128 x 128] = 16 KiB em LDS com involução XOR 1-bit: Occupancy=4 + 0 conflito de banco!
    __shared__ long long lds_w2[4][8][64];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t m_wave_off = wave * 16u;
    const uint32_t tn_ld = tid >> 5;
    const uint32_t vec_ld = tid & 31u;
    const uint32_t idx_ll = ((grupo >> 1) << 5) | (off16 << 1) | ((grupo & 1u) ^ (off16 >> 3));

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
    const uint8_t* inter_row = ra_ok ? (inter_fp8 + uint64_t(ra) * K + uint64_t(grupo) * 8u) : nullptr;
    const uint32_t s_row_loc = (grupo << 2) | off16;
    const bool ra_s_ok = wave_ativa && (off16 < 4u) && (s_row_loc < m_validas);
    const float* s_inter_row = ra_s_ok ? (s_inter + uint64_t(mi + s_row_loc) * NK) : nullptr;

    F32x4 acc[8];
    #pragma unroll
    for (int tn = 0; tn < 8; ++tn) acc[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    // Prólogo do pipeline: carrega W2[kb_idx = 0] completo (16 KiB = 4× U32x4) em LDS com involução XOR 1-bit
    // sobreposto ao disparo inicial de `inter_fp8`/`s_inter` de `kb_idx = 0` (0 VGPR extra!).
    long long fa0 = 0LL, fa1 = 0LL, fa2 = 0LL, fa3 = 0LL;
    float s_ra = 0.0f;
    {
        const U32x4 r0 = *reinterpret_cast<const U32x4*>(w2_base + 0u);
        const U32x4 r1 = *reinterpret_cast<const U32x4*>(w2_base + 512u);
        const U32x4 r2 = *reinterpret_cast<const U32x4*>(w2_base + 1024u);
        const U32x4 r3 = *reinterpret_cast<const U32x4*>(w2_base + 1536u);
        if (ra_ok) {
            fa0 = *reinterpret_cast<const long long*>(inter_row + 0u);
            fa1 = *reinterpret_cast<const long long*>(inter_row + 32u);
            fa2 = *reinterpret_cast<const long long*>(inter_row + 64u);
            fa3 = *reinterpret_cast<const long long*>(inter_row + 96u);
        }
        if (ra_s_ok) {
            s_ra = s_inter_row[0u];
        }
        gravar_w128_lds_swz(lds_w2[0][tn_ld], vec_ld, r0);
        gravar_w128_lds_swz(lds_w2[1][tn_ld], vec_ld, r1);
        gravar_w128_lds_swz(lds_w2[2][tn_ld], vec_ld, r2);
        gravar_w128_lds_swz(lds_w2[3][tn_ld], vec_ld, r3);
    }

    const uint32_t n0 = g_h * 128u;
    int32_t tok_lane = -1;
    float w_lane = 0.0f;
    for (uint32_t kb_idx = 0u; kb_idx < NK; ++kb_idx) {
        const uint32_t kb_s = __builtin_amdgcn_readfirstlane(kb_idx);
        const float sw = sw_ptr[kb_s];
        const bool tem_prox = (kb_idx + 1u) < NK;

        __syncthreads();  // W2[kb_idx] pronto em LDS; `fa0..fa3` e `s_ra` já em voo desde o prólogo/iteração anterior!

        // Prefetch de W2[kb_idx + 1] em 4× `U32x4` sobreposto às 32 MFMAs.
        U32x4 rw0 = U32x4{0u, 0u, 0u, 0u};
        U32x4 rw1 = U32x4{0u, 0u, 0u, 0u};
        U32x4 rw2 = U32x4{0u, 0u, 0u, 0u};
        U32x4 rw3 = U32x4{0u, 0u, 0u, 0u};
        if (tem_prox) {
            const uint64_t off_k_prox = uint64_t(kb_idx + 1u) * 2048u;
            rw0 = *reinterpret_cast<const U32x4*>(w2_base + off_k_prox + 0u);
            rw1 = *reinterpret_cast<const U32x4*>(w2_base + off_k_prox + 512u);
            rw2 = *reinterpret_cast<const U32x4*>(w2_base + off_k_prox + 1024u);
            rw3 = *reinterpret_cast<const U32x4*>(w2_base + off_k_prox + 1536u);
        }

        // Broadcast intra-quarter-wave via `ds_swizzle_b32` bitmode (0 `ds_bpermute`, -8 VGPRs de endereço!).
        const float sa_sw0 = broadcast_lane03_quarter_wave_f32<0u>(s_ra) * sw;
        const float sa_sw1 = broadcast_lane03_quarter_wave_f32<1u>(s_ra) * sw;
        const float sa_sw2 = broadcast_lane03_quarter_wave_f32<2u>(s_ra) * sw;
        const float sa_sw3 = broadcast_lane03_quarter_wave_f32<3u>(s_ra) * sw;

        // Na última iteração, dispara `tok_ord`/`w_ord` APÓS consumir `s_ra` (evita `vmcnt(0)` precoce -> sobrepõe às 32 MFMAs!).
        if (!tem_prox && ra_s_ok) {
            const uint32_t row_glob = mi + s_row_loc;
            tok_lane = int32_t(tok_ord[row_glob]);
            w_lane = w_ord[row_glob];
        }

        // 8 tiles independentes `tn=0..7` em pipeline MFMA limpo (0 serialização `lgkmcnt(0)` no K-loop!).
        if (wave_ativa) {
            #pragma unroll
            for (uint32_t tn = 0u; tn < 8u; ++tn) {
                F32x4 p = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
                p = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa0, lds_w2[0][tn][idx_ll], p, 0, 0, 0);
                p = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa1, lds_w2[1][tn][idx_ll], p, 0, 0, 0);
                p = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa2, lds_w2[2][tn][idx_ll], p, 0, 0, 0);
                p = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fa3, lds_w2[3][tn][idx_ll], p, 0, 0, 0);
                acc[tn][0] = fmaf(p[0], sa_sw0, acc[tn][0]);
                acc[tn][1] = fmaf(p[1], sa_sw1, acc[tn][1]);
                acc[tn][2] = fmaf(p[2], sa_sw2, acc[tn][2]);
                acc[tn][3] = fmaf(p[3], sa_sw3, acc[tn][3]);
            }
        }

        if (tem_prox) {
            // Ordem FIFO VMEM ótima: grava `rw0..rw3` (já residentes após as 32 MFMAs -> 0 stall!) em `lds_w2` ANTES
            // de disparar `fa0..fa3`/`s_ra` do próximo `kb_idx` (ocultos atrás de `ds_write_b128` + `__syncthreads()`!).
            __syncthreads();
            gravar_w128_lds_swz(lds_w2[0][tn_ld], vec_ld, rw0);
            gravar_w128_lds_swz(lds_w2[1][tn_ld], vec_ld, rw1);
            gravar_w128_lds_swz(lds_w2[2][tn_ld], vec_ld, rw2);
            gravar_w128_lds_swz(lds_w2[3][tn_ld], vec_ld, rw3);
            fa0 = 0LL;
            fa1 = 0LL;
            fa2 = 0LL;
            fa3 = 0LL;
            s_ra = 0.0f;
            if (ra_ok) {
                const uint8_t* ptr = inter_row + (kb_idx + 1u) * 128u;
                fa0 = *reinterpret_cast<const long long*>(ptr + 0u);
                fa1 = *reinterpret_cast<const long long*>(ptr + 32u);
                fa2 = *reinterpret_cast<const long long*>(ptr + 64u);
                fa3 = *reinterpret_cast<const long long*>(ptr + 96u);
            }
            if (ra_s_ok) {
                s_ra = s_inter_row[kb_idx + 1u];
            }
        }
    }

    // `tok_lane`/`w_lane` já pré-carregados atrás das 32 MFMAs da última iteração (`ds_swizzle_b32`, 0 `ds_bpermute`!).

    // `reg` externo / `tn` interno: 4 ramos + 4 `v_mad_u64_u32` e rajada contígua de 8 `atomicAdd` (512 B) por linha de token.
    if (wave_ativa) {
        float* const saida_col0 = saida_acc + (n0 + off16);
        auto espalhar_reg = [&](uint32_t reg, int32_t tok_r, float peso_r) {
            if (tok_r >= 0) {
                float* const dst_row = saida_col0 + uint64_t(uint32_t(tok_r)) * N_W2;
                #pragma unroll
                for (uint32_t tn = 0u; tn < 8u; ++tn) {
                    atomicAdd(dst_row + tn * 16u, acc[tn][reg] * peso_r);
                }
            }
        };
        espalhar_reg(0u, int32_t(broadcast_lane03_quarter_wave_u32<0u>(uint32_t(tok_lane))),
                     broadcast_lane03_quarter_wave_f32<0u>(w_lane));
        espalhar_reg(1u, int32_t(broadcast_lane03_quarter_wave_u32<1u>(uint32_t(tok_lane))),
                     broadcast_lane03_quarter_wave_f32<1u>(w_lane));
        espalhar_reg(2u, int32_t(broadcast_lane03_quarter_wave_u32<2u>(uint32_t(tok_lane))),
                     broadcast_lane03_quarter_wave_f32<2u>(w_lane));
        espalhar_reg(3u, int32_t(broadcast_lane03_quarter_wave_u32<3u>(uint32_t(tok_lane))),
                     broadcast_lane03_quarter_wave_f32<3u>(w_lane));
    }
    if (tar_idx + gridDim.y < n_tar) __syncthreads();
    }
}

// =================================================================================================
// 4. GDN WY INTER-CHUNK COM MFMA FP32 (`16x16x4`) E BF16/REGISTRADORES (`S [128, 16]`)
// =================================================================================================
// Grid = (H=48, 8 fatias de 16 colunas de D_v=128) = 384 CTAs, Block = 256 (4 waves).
// Entrada:
//   w_all      [NC, H, CS, 128] FP32
//   u_all      [NC, H, CS, 128] FP32
//   q_dec_all  [NC, H, CS, 128] FP32
//   k_dec_all  [NC, H, CS, 128] FP32
//   attn_intra [NC, H, CS, CS]  FP32
//   decay_fim  [NC, H]          FP32
//   estado_S   [H, 128, 128]    FP32 (in-place: lido 1x no início e gravado 1x no fim!)
// Saída:
//   out_all    [NC, H, CS, 128] FP32
//
// Em CDNA3 `__builtin_amdgcn_mfma_f32_16x16x4f32(a, b, acc, 0, 0, 0)`:
//   lane = tid & 63, col_c = lane & 15 (0..15), k4 = lane >> 4 (0..3)
//   a = A[col_c, k_base + k4]  (A é [16, 4], indexado por col_c na linha e k4 na coluna!)
//   b = B[k_base + k4, col_c]  (B é [4, 16], indexado por k4 na linha e col_c na coluna!)
//   Wait: na convenção AMD MFMA 16x16x4f32:
//     D[row = 4*k4 + reg, col = col_c] = sum_{kk=0..3} A[row_a = col_c?, ...]
//   Vamos conferir a ordem exata A vs B da MFMA f32_16x16x4:
//     Em CDNA (`v_mfma_f32_16x16x4f32`):
//       srcA (lane i): linha = i % 16, k = i / 16 (0..3)
//       srcB (lane i): coluna = i % 16, k = i / 16 (0..3)
//       dstD (lane i, reg r=0..3): coluna = i % 16, linha = (i / 16) * 4 + r
//     Ou seja, D[linha = 4*grupo + reg, coluna = off16] = sum_k srcA[linha, k] * srcB[k, coluna] ->
//     Atenção! Na instrução AMD `v_mfma_f32_16x16x4f32(a, b, c)`:
//       `D[m = 4*grupo + reg, n = off16] = sum_k A[m, k] * B[k, n]` exige:
//       - `a` do lane `(grupo, off16)` recebe `B[k = grupo, n = off16]` OU `A[m = off16, k = grupo]`?
//       Na ISA CDNA3 (e igual ao `mfma_f32_16x16x32_fp8_fp8` acima!):
//       `D[m = 4*grupo + reg, n = off16] = sum_k arg1[n = off16, k = grupo] ...`
//       EXATAMENTE: em `moe_composto_device.h:869-885`:
//         `fa` (1º arg) carrega `A[mi + off16, col = k]` (`row = off16`)
//         `fw` (2º arg) carrega `W[ni + off16, col = k]` (`col_saida = off16`)
//         e `parcial[reg]` sai em `(row = mi + 4*grupo + reg, col = ni + off16)`!
//       Espere: em `mfma(A_in, B_in, C)`:
//         `C_out[m = 4*grupo + reg, n = off16] = sum_k A_in_mat[m, k] * B_in_mat[n, k]`
//         onde `A_in` no lane `off16 + 16*grupo` contém `A_in_mat[off16, grupo]` (e o hardware faz o broadcast de `m`),
//         e `B_in` no lane `off16 + 16*grupo` contém `B_in_mat[off16, grupo]` (que fica fixo na coluna `n = off16`)!
//       Exatamente isso! `arg0` = linha `off16` da matriz esquerda (índice M), `arg1` = coluna `off16` da matriz direita (índice N),
//       ambos no `k = grupo`, e a saída `acc[reg]` é `(M = 4*grupo + reg, N = off16)`!
__global__ __launch_bounds__(256, 2) void kernel_gdn_wy_interchunk_mfma_f32(
    const float* __restrict__ w_all,
    const float* __restrict__ u_all,
    const float* __restrict__ q_dec_all,
    const float* __restrict__ k_dec_all,
    const float* __restrict__ attn_intra_all,
    const float* __restrict__ decay_fim_all,
    float* __restrict__ estado_S,
    float* __restrict__ out_all,
    uint32_t num_chunks,
    uint32_t H,
    uint32_t CS
) {
    const uint32_t h = blockIdx.x;
    const uint32_t fatia = blockIdx.y;  // 0..7 -> colunas dv = fatia*16 .. +15
    const uint32_t dv0 = fatia * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;     // 0..3 -> cada wave cobre 16 linhas do chunk (4*16 = 64 = CS!)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    constexpr uint32_t D = 128u;
    // LDS total: S[128][16] (8 KiB) + v_new[64][16] (4 KiB) = apenas 12 KiB!
    __shared__ float lds_S[128][16];
    __shared__ float lds_vnew[64][16];

    // 1. Carrega fatia S[0..127, dv0..dv0+15] da HBM3 1 ÚNICA VEZ!
    float* s_ptr = estado_S + uint64_t(h) * (D * D) + dv0;
    for (uint32_t idx = tid; idx < D * 16u; idx += 256u) {
        const uint32_t dk = idx >> 4;
        const uint32_t dv = idx & 15u;
        lds_S[dk][dv] = s_ptr[uint64_t(dk) * D + dv];
    }
    __syncthreads();

    const uint64_t stride_chunk_d = uint64_t(H) * CS * D;
    const uint64_t stride_chunk_cs = uint64_t(H) * CS * CS;
    const uint64_t off_h_d = uint64_t(h) * CS * D;
    const uint64_t off_h_cs = uint64_t(h) * CS * CS;
    const uint32_t r0 = wave * 16u;
    const bool wave_ativa = (r0 < CS);
    const uint32_t r_lane = r0 + off16;
    const bool r_lane_ok = (r_lane < CS);

    for (uint32_t c = 0; c < num_chunks; ++c) {
        const float* w_c = w_all + uint64_t(c) * stride_chunk_d + off_h_d;
        const float* u_c = u_all + uint64_t(c) * stride_chunk_d + off_h_d;
        const float* q_c = q_dec_all + uint64_t(c) * stride_chunk_d + off_h_d;
        const float* k_c = k_dec_all + uint64_t(c) * stride_chunk_d + off_h_d;
        const float* att_c = attn_intra_all + uint64_t(c) * stride_chunk_cs + off_h_cs;
        float* out_c = out_all + uint64_t(c) * stride_chunk_d + off_h_d;
        const float dec = decay_fim_all[uint64_t(c) * H + h];

        // Passo 1: acc_w = w_c[r0..r0+15, :] @ S[:, dv0..dv0+15]
        //          acc_q = q_c[r0..r0+15, :] @ S[:, dv0..dv0+15]  (reusa S da LDS!)
        F32x4 acc_w = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc_q = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        if (wave_ativa) {
            for (uint32_t dk = 0; dk < D; dk += 4u) {
                const float b_s = lds_S[dk + grupo][off16];
                const float a_w = r_lane_ok ? w_c[uint64_t(r_lane) * D + dk + grupo] : 0.0f;
                const float a_q = r_lane_ok ? q_c[uint64_t(r_lane) * D + dk + grupo] : 0.0f;
                acc_w = __builtin_amdgcn_mfma_f32_16x16x4f32(a_w, b_s, acc_w, 0, 0, 0);
                acc_q = __builtin_amdgcn_mfma_f32_16x16x4f32(a_q, b_s, acc_q, 0, 0, 0);
            }
            // v_new = u_c - acc_w -> grava em lds_vnew[CS, 16].
            #pragma unroll
            for (uint32_t reg = 0; reg < 4u; ++reg) {
                const uint32_t row = r0 + 4u * grupo + reg;
                if (row < CS) {
                    lds_vnew[row][off16] = u_c[uint64_t(row) * D + dv0 + off16] - acc_w[reg];
                } else {
                    lds_vnew[row][off16] = 0.0f;
                }
            }
        }
        __syncthreads();

        // Passo 2: out = acc_q + attn_intra @ lds_vnew
        if (wave_ativa) {
            F32x4 acc_o = acc_q;
            for (uint32_t j = 0; j < CS; j += 4u) {
                const uint32_t jj = j + grupo;
                const float a_att = (r_lane_ok && jj < CS) ? att_c[uint64_t(r_lane) * CS + jj] : 0.0f;
                const float b_v = (jj < CS) ? lds_vnew[jj][off16] : 0.0f;
                acc_o = __builtin_amdgcn_mfma_f32_16x16x4f32(a_att, b_v, acc_o, 0, 0, 0);
            }
            #pragma unroll
            for (uint32_t reg = 0; reg < 4u; ++reg) {
                const uint32_t row = r0 + 4u * grupo + reg;
                if (row < CS) {
                    out_c[uint64_t(row) * D + dv0 + off16] = acc_o[reg];
                }
            }
        }

        // Passo 3: S = S * dec + k_c^T @ lds_vnew  (4 waves cobrem D=128 em 2 blocos de 16 cada: dk0 = wave*32 + b*16).
        #pragma unroll
        for (uint32_t b = 0; b < 2u; ++b) {
            const uint32_t dk0 = wave * 32u + b * 16u;
            F32x4 acc_s = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t j = 0; j < CS; j += 4u) {
                const uint32_t jj = j + grupo;
                // k_c^T[dk0 + off16, jj] = k_c[jj, dk0 + off16]
                const float a_kt = (jj < CS) ? k_c[uint64_t(jj) * D + dk0 + off16] : 0.0f;
                const float b_v = (jj < CS) ? lds_vnew[jj][off16] : 0.0f;
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(a_kt, b_v, acc_s, 0, 0, 0);
            }
            #pragma unroll
            for (uint32_t reg = 0; reg < 4u; ++reg) {
                const uint32_t dk = dk0 + 4u * grupo + reg;
                lds_S[dk][off16] = fmaf(lds_S[dk][off16], dec, acc_s[reg]);
            }
        }
        __syncthreads();
    }

    // Grava S_final na HBM3 1 ÚNICA VEZ!
    for (uint32_t idx = tid; idx < D * 16u; idx += 256u) {
        const uint32_t dk = idx >> 4;
        const uint32_t dv = idx & 15u;
        s_ptr[uint64_t(dk) * D + dv] = lds_S[dk][dv];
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
    static_assert((HV_GDN & 15u) == 0u, "HV_GDN deve ser multiplo de 16");
    static_assert(OFF_V + HV_GDN * 128u == C_CONV, "C_CONV inconsistente com HV_GDN/V_POR_QK");
    static_assert(OFF_A + HV_GDN == STRIDE_IN, "STRIDE_IN inconsistente com C_CONV/HV_GDN");
    static_assert((C_CONV & 7u) == 0u, "C_CONV deve ser multiplo de 8 BF16 (16 B)");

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

// 4b-quater. Mantém `kernel_gdn_wy_inv64_f32` compatível (chamado apenas em testes legados).
__global__ __launch_bounds__(64, 1) void kernel_gdn_wy_inv64_f32(
    const float* __restrict__ A_all,
    float* __restrict__ T_inv_all,
    uint32_t N,
    uint32_t CS
) {
    const uint32_t n = blockIdx.x;
    if (n >= N) return;
    const uint32_t j = threadIdx.x;
    __shared__ float lds[64][65];
    const float* a_src = A_all + uint64_t(n) * CS * CS;
    float* t_dst = T_inv_all + uint64_t(n) * CS * CS;
    for (uint32_t i = 0; i < CS; ++i) {
        if (j < CS) lds[i][j] = (i > j) ? a_src[uint64_t(i) * CS + j] : (i == j ? 1.0f : 0.0f);
    }
    __syncthreads();
    if (j >= CS) return;
    for (uint32_t i = 0; i < j; ++i) t_dst[uint64_t(i) * CS + j] = 0.0f;
    t_dst[uint64_t(j) * CS + j] = 1.0f;
    for (uint32_t i = j + 1u; i < CS; ++i) {
        float acc = lds[i][j];
        for (uint32_t k = j + 1u; k < i; ++k) acc = fmaf(lds[i][k], lds[j][k], acc);
        const float val = -acc;
        lds[j][i] = val;
        t_dst[uint64_t(i) * CS + j] = val;
    }
}

// 4c. GDN WY Inter-Chunk BF16 v14 (restaurado Best-of-Both da baseline `67b57edd2`): Swizzle XCD-8 2D (`8×` localidade L2 por cabeça) + Prefetch real cross-chunk + Union-Aliasing `lds_k` sobre `lds_s` (12,0 KiB LDS, Occ=4):
// Estado `S[128, 16]` 100% em registradores (`s_reg0`/`s_reg1` = 8 VGPRs/thread, zero `lds_S`);
// `lds_ws[4]` (`8.192 B`) faz union por wave entre `s_hl[16][16]` (swizzle XOR 0 conflito) e `k_stage[32][32]`
// (2 blocos `jt` por rajada com `ds_read_b32` + `v_perm_b32` e swizzle XOR sem conflito de banco);
// `lds_v[16][32]` (`4.096 B`) com swizzle XOR sem conflito -> LDS total = `12.288 B` (`12,0 KiB <= 16 KiB`; ocupação `Occ=4`).
// Swizzle XCD-8 sobre `(blockIdx.y << 3) + blockIdx.x`: agrupa todas as 8 fatias `dv` da MESMA cabeça `h` no
// mesmo XCD (compartilham 100% de `w_all`, `q_dec_all`, `k_dec_all`, `attn_intra_all` no L2 local de 4 MiB/XCD).
// Cross-chunk prefetch sem `vmcnt(0)` precoce: `carregar_wu_ptr` mantém `u_raw[0..3]` desempacotado até depois das
// 16 MFMAs de `w@S` (Passo 1a, onde `vnew` e seu `f32_split_bf16_hi_lo` são escritos em `lds_v` antes de `q@S`),
// permitindo sobrepor `w_{c+1}/u_{c+1}` (disparados após `k@vnew`) ao `f32_split_bf16_hi_lo` de `s_reg` (branchless
// sem `s_and_saveexec`) + `ds_write_b64` + Barreira 2. Apenas 2 `__syncthreads()`/chunk.
// Grid = (8 fatias de 16 cols de D_v=128, H) -> 384 CTAs no Flash-Next e 256 CTAs no Qwen4.
// @llmdoc Prefill v21 (Ciclo 7C-Podado): especialização `template <bool CS_64>` (`CS==64` zero branches/zeros mortos),
//         swizzle XCD-8 2D `(h, fatia)`, fusão+interleaving `Passo 1 (w@S || q@S)` sobre leitura única de `lds_ws.s_hl`
//         (`-50% ds_read_b64`, 2× ILP MFMA, 0 ULP bit-exato) com `q_c` double-buffered `qa/qb`, `uint32_t u_raw[4]`
//         desempacotado (elimina `vmcnt(0)` prematuro no prefetch cross-chunk `w_{c+1}/u_{c+1}`), `att_c`+`k_c`
//         disparados antes de `f32_split(vnew)` + Barreira 1, `k_stage` lote 0 gravado antes dos stores `out_c`
//         (fast-path escalar `chunk_cheio`, zero `vmcnt(0)` bloqueando Passo 3), `f32_split` sem `saveexec`,
//         `12.288 B` LDS (`Occ=4`), `<=128` VGPRs, `0 spill`, `0 private_seg` e `0 ds_bpermute`.
template <bool CS_64>
__global__ __launch_bounds__(256, 4) void kernel_gdn_wy_interchunk_bf16_mfma(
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
    // Swizzle XCD-8 sobre `wg_id = blockIdx.y * 8 + blockIdx.x`: concentra todas as 8 fatias da MESMA cabeça `h` no mesmo XCD!
    const uint32_t lin_wg = swizzle_xcd8_linear((blockIdx.y << 3) + blockIdx.x, H << 3);
    const uint32_t fatia = lin_wg & 7u;  // 0..7 -> colunas dv = fatia*16 .. +15
    const uint32_t h = lin_wg >> 3;      // 0..H-1
    if (num_chunks == 0u) return;
    const uint32_t dv0 = fatia * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..3 (SGPR)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    constexpr uint32_t D = 128u;
    const uint32_t cs_ef = CS_64 ? 64u : CS;
    // LDS total = 8.192 B (`lds_ws[4]`) + 4.096 B (`lds_v`) = 12.288 B (12,0 KiB <= 16 KiB; Occ=4).
    union WaveSLds {
        uint64_t s_hl[16][16];      // 2.048 B/wave: [dv=0..15][(k4_loc*2 + is_lo) ^ dv] -> 0 conflito de banco!
        uint16_t k_stage[32][32];   // 2.048 B/wave: staging de 2 blocos `jt` (32×32 BF16) com swizzle XOR!
    };
    alignas(16) __shared__ WaveSLds lds_ws[4];   // 8.192 B
    __shared__ uint64_t lds_v[16][32];           // 4.096 B: [dv=0..15][(j4*2 + is_lo) ^ dv] -> 0 conflito de banco!

    const uint32_t dk_wave = wave * 32u;

    // 1. Carrega S[0..127, dv0..dv0+15] FP32 direto em registradores (`s_reg0`, `s_reg1` = 8 VGPRs, ZERO `lds_S`!)
    //    e pré-calcula `lds_ws[wave].s_hl` para o chunk 0. Bases `s_in0`/`s_in1` são 100% SGPR!
    F32x4 s_reg0, s_reg1;
    {
        const float* s_in0 = estado_S + uint64_t(h) * (D * D) + uint64_t(dk_wave) * D + dv0;
        const float* s_in1 = s_in0 + 16u * D;
        const uint32_t s_off = (4u * grupo) * D + off16;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            s_reg0[r] = s_in0[s_off + r * D];
            s_reg1[r] = s_in1[s_off + r * D];
        }
    }
    {
        uint64_t s_hi0, s_lo0, s_hi1, s_lo1;
        empacotar_split_bf16x4_u64(s_reg0[0], s_reg0[1], s_reg0[2], s_reg0[3], s_hi0, s_lo0);
        empacotar_split_bf16x4_u64(s_reg1[0], s_reg1[1], s_reg1[2], s_reg1[3], s_hi1, s_lo1);
        lds_ws[wave].s_hl[off16][(grupo << 1) ^ off16] = s_hi0;
        lds_ws[wave].s_hl[off16][((grupo << 1) | 1u) ^ off16] = s_lo0;
        lds_ws[wave].s_hl[off16][((4u + grupo) << 1) ^ off16] = s_hi1;
        lds_ws[wave].s_hl[off16][(((4u + grupo) << 1) | 1u) ^ off16] = s_lo1;
    }

    const uint64_t stride_chunk_d = uint64_t(H) * cs_ef * D;
    const uint64_t stride_chunk_cs = uint64_t(H) * cs_ef * cs_ef;
    const uint64_t off_h_d = uint64_t(h) * cs_ef * D;
    const uint64_t off_h_cs = uint64_t(h) * cs_ef * cs_ef;
    const uint64_t stride_tok_out = uint64_t(H) * D;
    const uint64_t off_h_out = uint64_t(h) * D + dv0;
    const uint32_t r0 = wave * 16u;
    const bool wave_ativa = CS_64 ? true : (r0 < cs_ef);
    const uint32_t n_jt = CS_64 ? 4u : ((cs_ef + 15u) >> 4);
    const U32x4 z4 = U32x4{0u, 0u, 0u, 0u};

    auto pack_bf16x4 = [](uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3) -> I16x4 {
        return I16x4{short(b0), short(b1), short(b2), short(b3)};
    };
    auto u32x4_lo_i16x4 = [](const U32x4& v) -> I16x4 {
        const uint64_t lo = uint64_t(v[0]) | (uint64_t(v[1]) << 32);
        return __builtin_bit_cast(I16x4, lo);
    };
    auto u32x4_hi_i16x4 = [](const U32x4& v) -> I16x4 {
        const uint64_t hi = uint64_t(v[2]) | (uint64_t(v[3]) << 32);
        return __builtin_bit_cast(I16x4, hi);
    };

    // Ponteiros por chunk 100% em SGPRs (avanço escalar no laço, ZERO 64-bit VGPR pointers hoisted por LICM!).
    const uint16_t* w_c = w_all + off_h_d;
    const uint16_t* u_c = u_all + off_h_d + dv0;
    const uint16_t* q_c = q_dec_all + off_h_d;
    const uint16_t* k_c = k_dec_all + off_h_d + dk_wave;
    const uint16_t* att_c = attn_intra_all + off_h_cs;
    uint16_t* out_c = out_lhd_bf16 + off_h_out;
    const float* dec_c = decay_fim_all + h;

    // `u_dst` em `uint32_t[4]` evita empacotamento `v_perm_b32` + `s_waitcnt vmcnt(0)` prematuro no PHI do laço!
    // Ordem FIFO VMEM ótima: `w_dst` + `qa_dst/qb_dst` (consumidos no início do Passo 1) ANTES de `u_dst` (consumido após 32 MFMAs!).
    auto carregar_wu_ptr = [&](const uint16_t* wp, const uint16_t* up, const uint16_t* qp,
                               U32x4 (&w_dst)[4], uint32_t (&u_dst)[4], U32x4& qa_dst, U32x4& qb_dst) {
        if constexpr (CS_64) {
            const uint32_t r_lane = r0 + off16;
            const uint32_t row_u0 = r0 + 4u * grupo;
            const uint32_t w_off = r_lane * D + grupo * 8u;
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                w_dst[b] = *reinterpret_cast<const U32x4*>(wp + (w_off + b * 32u));
            }
            qa_dst = *reinterpret_cast<const U32x4*>(qp + (w_off + 0u));
            qb_dst = *reinterpret_cast<const U32x4*>(qp + (w_off + 32u));
            const uint32_t u_off0 = row_u0 * D + off16;
            u_dst[0] = uint32_t(up[u_off0 + 0u * D]);
            u_dst[1] = uint32_t(up[u_off0 + 1u * D]);
            u_dst[2] = uint32_t(up[u_off0 + 2u * D]);
            u_dst[3] = uint32_t(up[u_off0 + 3u * D]);
        } else {
            if (!wave_ativa) {
                qa_dst = z4;
                qb_dst = z4;
                return;
            }
            const uint32_t r_lane = r0 + off16;
            const uint32_t row_u0 = r0 + 4u * grupo;
            if (r_lane < cs_ef) {
                const uint32_t w_off = r_lane * D + grupo * 8u;
                #pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    w_dst[b] = *reinterpret_cast<const U32x4*>(wp + (w_off + b * 32u));
                }
                qa_dst = *reinterpret_cast<const U32x4*>(qp + (w_off + 0u));
                qb_dst = *reinterpret_cast<const U32x4*>(qp + (w_off + 32u));
            } else {
                #pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    w_dst[b] = z4;
                }
                qa_dst = z4;
                qb_dst = z4;
            }
            u_dst[0] = uint32_t(up[((row_u0 + 0u < cs_ef) ? (row_u0 + 0u) : 0u) * D + off16]);
            u_dst[1] = uint32_t(up[((row_u0 + 1u < cs_ef) ? (row_u0 + 1u) : 0u) * D + off16]);
            u_dst[2] = uint32_t(up[((row_u0 + 2u < cs_ef) ? (row_u0 + 2u) : 0u) * D + off16]);
            u_dst[3] = uint32_t(up[((row_u0 + 3u < cs_ef) ? (row_u0 + 3u) : 0u) * D + off16]);
        }
    };

    // Prólogo cross-chunk: pré-dispara `w_0`, `q_0[0..63]` e `u_0` antes da barreira inicial (zero `vmcnt` no Passo 1!).
    U32x4 w_u4[4];
    uint32_t u_raw[4];
    U32x4 qa_pref = z4;
    U32x4 qb_pref = z4;
    if constexpr (!CS_64) {
        w_u4[0] = z4; w_u4[1] = z4; w_u4[2] = z4; w_u4[3] = z4;
        u_raw[0] = 0u; u_raw[1] = 0u; u_raw[2] = 0u; u_raw[3] = 0u;
    }
    carregar_wu_ptr(w_c, u_c, q_c, w_u4, u_raw, qa_pref, qb_pref);
    __syncthreads();

    const uint32_t j4_w = (r0 >> 2) + grupo;
    const uint32_t k_ld_row = lane >> 2;
    const uint32_t k_ld_col = (lane & 3u) << 3;
    const uint32_t k_off0 = k_ld_row * D + k_ld_col;
    const uint32_t k_wr_col = ((lane & 3u) ^ (((k_ld_row >> 2) & 1u) << 1)) << 3;
    const uint32_t k_rd_swz = (grupo & 1u) << 4;
    const uint32_t col_k0 = (off16 & ~1u) ^ k_rd_swz;
    const uint32_t col_k1 = (16u + (off16 & ~1u)) ^ k_rd_swz;
    const uint32_t perm_k_sel = (off16 & 1u) ? 0x07060302u : 0x05040100u;
    const uint32_t g4 = grupo << 2;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const float dec = *dec_c;
        const uint32_t tok_base = c * cs_ef;

        // Passo 1 fundido + intercalado: `acc_w0 = w_c @ S` e `acc_q0 = q_c @ S` lendo `lds_ws[b].s_hl`
        // UMA ÚNICA VEZ com `qa_pref`/`qb_pref` já pré-buscados cross-chunk (`0 s_nop 3` no interleaving!).
        F32x4 acc_w0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc_q0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        U32x4 att_u4_0 = z4, att_u4_1 = z4;
        U32x4 kd_buf[4];

        if (wave_ativa) {
            const uint32_t r_lane = r0 + off16;
            const bool r_ok = CS_64 ? true : (r_lane < cs_ef);
            const uint32_t q_off = r_lane * D + grupo * 8u;
            const uint32_t sc0 = (grupo * 4u) ^ off16;
            const uint32_t sc1 = sc0 ^ 1u;
            const uint32_t sc2 = sc0 ^ 2u;
            const uint32_t sc3 = sc0 ^ 3u;

            U32x4 qa = qa_pref;
            U32x4 qb = qb_pref;

            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const I16x4 bs_hi0 = __builtin_bit_cast(I16x4, lds_ws[b].s_hl[off16][sc0]);
                const I16x4 bs_lo0 = __builtin_bit_cast(I16x4, lds_ws[b].s_hl[off16][sc1]);
                const I16x4 bs_hi1 = __builtin_bit_cast(I16x4, lds_ws[b].s_hl[off16][sc2]);
                const I16x4 bs_lo1 = __builtin_bit_cast(I16x4, lds_ws[b].s_hl[off16][sc3]);
                const I16x4 aw0 = u32x4_lo_i16x4(w_u4[b]);
                const I16x4 aw1 = u32x4_hi_i16x4(w_u4[b]);
                const U32x4 q_cur = ((b & 1u) == 0u) ? qa : qb;
                const I16x4 aq0 = u32x4_lo_i16x4(q_cur);
                const I16x4 aq1 = u32x4_hi_i16x4(q_cur);

                acc_w0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aw0, bs_hi0, acc_w0, 0, 0, 0);
                acc_q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aq0, bs_hi0, acc_q0, 0, 0, 0);
                acc_w0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aw0, bs_lo0, acc_w0, 0, 0, 0);
                acc_q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aq0, bs_lo0, acc_q0, 0, 0, 0);
                acc_w0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aw1, bs_hi1, acc_w0, 0, 0, 0);
                acc_q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aq1, bs_hi1, acc_q0, 0, 0, 0);
                acc_w0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aw1, bs_lo1, acc_w0, 0, 0, 0);
                acc_q0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aq1, bs_lo1, acc_q0, 0, 0, 0);

                if (b == 0u) {
                    qa = r_ok ? *reinterpret_cast<const U32x4*>(q_c + (q_off + 64u)) : z4;
                } else if (b == 1u) {
                    qb = r_ok ? *reinterpret_cast<const U32x4*>(q_c + (q_off + 96u)) : z4;
                }
            }
        }

        // Ordem FIFO VMEM ótima: dispara `kd_buf[0..3]` ANTES de `att_u4_0/1` para que `kd_buf[0..1]` cheguem primeiro
        // logo após Barreira 1 (antes dos stores de `out_c` e sem stall `vmcnt(0)` no Passo 3!).
        if constexpr (CS_64) {
            kd_buf[0] = *reinterpret_cast<const U32x4*>(k_c + (k_off0 + 0u * 16u * D));
            kd_buf[1] = *reinterpret_cast<const U32x4*>(k_c + (k_off0 + 1u * 16u * D));
            kd_buf[2] = *reinterpret_cast<const U32x4*>(k_c + (k_off0 + 2u * 16u * D));
            kd_buf[3] = *reinterpret_cast<const U32x4*>(k_c + (k_off0 + 3u * 16u * D));
            const uint32_t a_off = (r0 + off16) * 64u + grupo * 8u;
            att_u4_0 = *reinterpret_cast<const U32x4*>(att_c + a_off);
            att_u4_1 = *reinterpret_cast<const U32x4*>(att_c + (a_off + 32u));
        } else {
            #pragma unroll
            for (uint32_t jt = 0u; jt < 4u; ++jt) {
                const uint32_t row_k = jt * 16u + k_ld_row;
                kd_buf[jt] = (row_k < cs_ef)
                                 ? *reinterpret_cast<const U32x4*>(k_c + (k_off0 + jt * 16u * D))
                                 : z4;
            }
        }

        // Consome `u_raw` + `acc_w0` e grava `lds_v` via `empacotar_split_bf16x4_u64` (enquanto `k_c` e `att_c` voam!).
        if (wave_ativa) {
            if constexpr (CS_64) {
                const float vn0 = bf16_para_f32(uint16_t(u_raw[0])) - acc_w0[0];
                const float vn1 = bf16_para_f32(uint16_t(u_raw[1])) - acc_w0[1];
                const float vn2 = bf16_para_f32(uint16_t(u_raw[2])) - acc_w0[2];
                const float vn3 = bf16_para_f32(uint16_t(u_raw[3])) - acc_w0[3];
                uint64_t v_hi64, v_lo64;
                empacotar_split_bf16x4_u64(vn0, vn1, vn2, vn3, v_hi64, v_lo64);
                lds_v[off16][(j4_w << 1) ^ off16] = v_hi64;
                lds_v[off16][((j4_w << 1) | 1u) ^ off16] = v_lo64;
            } else {
                const uint32_t row_u0 = r0 + 4u * grupo;
                const float vn0 = (row_u0 + 0u < cs_ef) ? (bf16_para_f32(uint16_t(u_raw[0])) - acc_w0[0]) : 0.0f;
                const float vn1 = (row_u0 + 1u < cs_ef) ? (bf16_para_f32(uint16_t(u_raw[1])) - acc_w0[1]) : 0.0f;
                const float vn2 = (row_u0 + 2u < cs_ef) ? (bf16_para_f32(uint16_t(u_raw[2])) - acc_w0[2]) : 0.0f;
                const float vn3 = (row_u0 + 3u < cs_ef) ? (bf16_para_f32(uint16_t(u_raw[3])) - acc_w0[3]) : 0.0f;
                uint64_t v_hi64, v_lo64;
                empacotar_split_bf16x4_u64(vn0, vn1, vn2, vn3, v_hi64, v_lo64);
                lds_v[off16][(j4_w << 1) ^ off16] = v_hi64;
                lds_v[off16][((j4_w << 1) | 1u) ^ off16] = v_lo64;
            }
        } else {
            lds_v[off16][(j4_w << 1) ^ off16] = 0ull;
            lds_v[off16][((j4_w << 1) | 1u) ^ off16] = 0ull;
        }
        __syncthreads();  // Barreira 1/2 do chunk: `lds_v` pronto e `lds_ws[wave]` livre para `k_stage`.

        // Grava Lote 0 de `k_stage` (`jt = 0, 1`) IMEDIATAMENTE após Barreira 1 (sobreposto às 8 MFMAs do Passo 2!).
        *reinterpret_cast<U32x4*>(&lds_ws[wave].k_stage[k_ld_row][k_wr_col]) = kd_buf[0];
        if (CS_64 || 1u < n_jt) {
            *reinterpret_cast<U32x4*>(&lds_ws[wave].k_stage[16u + k_ld_row][k_wr_col]) = kd_buf[1];
        }

        // Passo 2: `ao0 = acc_q0 + attn_intra @ (v_hi + v_lo)` — adia stores de `out_c` para depois de `ds_write_b128(kd_buf[2..3])`!
        F32x4 ao0 = acc_q0;
        if (wave_ativa) {
            if constexpr (CS_64) {
                const uint32_t vc0 = (grupo * 4u + 0u) ^ off16;
                const uint32_t vc1 = (grupo * 4u + 1u) ^ off16;
                const uint32_t vc2 = (grupo * 4u + 2u) ^ off16;
                const uint32_t vc3 = (grupo * 4u + 3u) ^ off16;
                const I16x4 bv_hi0 = __builtin_bit_cast(I16x4, lds_v[off16][vc0]);
                const I16x4 bv_lo0 = __builtin_bit_cast(I16x4, lds_v[off16][vc1]);
                const I16x4 bv_hi1 = __builtin_bit_cast(I16x4, lds_v[off16][vc2]);
                const I16x4 bv_lo1 = __builtin_bit_cast(I16x4, lds_v[off16][vc3]);
                const I16x4 aa0 = u32x4_lo_i16x4(att_u4_0);
                const I16x4 aa1 = u32x4_hi_i16x4(att_u4_0);
                ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aa0, bv_hi0, ao0, 0, 0, 0);
                ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aa0, bv_lo0, ao0, 0, 0, 0);
                ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aa1, bv_hi1, ao0, 0, 0, 0);
                ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aa1, bv_lo1, ao0, 0, 0, 0);

                const I16x4 bv_hi2 = __builtin_bit_cast(I16x4, lds_v[off16][16u + vc0]);
                const I16x4 bv_lo2 = __builtin_bit_cast(I16x4, lds_v[off16][16u + vc1]);
                const I16x4 bv_hi3 = __builtin_bit_cast(I16x4, lds_v[off16][16u + vc2]);
                const I16x4 bv_lo3 = __builtin_bit_cast(I16x4, lds_v[off16][16u + vc3]);
                const I16x4 aa2 = u32x4_lo_i16x4(att_u4_1);
                const I16x4 aa3 = u32x4_hi_i16x4(att_u4_1);
                ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aa2, bv_hi2, ao0, 0, 0, 0);
                ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aa2, bv_lo2, ao0, 0, 0, 0);
                ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aa3, bv_hi3, ao0, 0, 0, 0);
                ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aa3, bv_lo3, ao0, 0, 0, 0);
            } else {
                const uint32_t r_lane = r0 + off16;
                const bool r_lane_ok = (r_lane < cs_ef);
                for (uint32_t j = 0u; j < cs_ef; j += 16u) {
                    const uint32_t jj = j + grupo * 4u;
                    I16x4 a_att = I16x4{0, 0, 0, 0};
                    if (r_lane_ok && (cs_ef & 3u) == 0u && jj + 3u < cs_ef) {
                        const uint64_t raw_a = *reinterpret_cast<const uint64_t*>(att_c + (r_lane * cs_ef + jj));
                        a_att = __builtin_bit_cast(I16x4, raw_a);
                    } else if (r_lane_ok) {
                        a_att = pack_bf16x4(
                            (jj + 0u < cs_ef) ? att_c[r_lane * cs_ef + jj + 0u] : 0,
                            (jj + 1u < cs_ef) ? att_c[r_lane * cs_ef + jj + 1u] : 0,
                            (jj + 2u < cs_ef) ? att_c[r_lane * cs_ef + jj + 2u] : 0,
                            (jj + 3u < cs_ef) ? att_c[r_lane * cs_ef + jj + 3u] : 0
                        );
                    }
                    const uint32_t j4 = (j >> 2) + grupo;
                    const I16x4 bv_hi = __builtin_bit_cast(I16x4, lds_v[off16][(j4 << 1) ^ off16]);
                    const I16x4 bv_lo = __builtin_bit_cast(I16x4, lds_v[off16][((j4 << 1) | 1u) ^ off16]);
                    ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_att, bv_hi, ao0, 0, 0, 0);
                    ao0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_att, bv_lo, ao0, 0, 0, 0);
                }
            }
        }

        auto gravar_out_c = [&](const F32x4& v_out) {
            const uint32_t row_o0 = r0 + 4u * grupo;
            const uint32_t off_o0 = row_o0 * uint32_t(stride_tok_out) + off16;
            // Fast-path escalar uniforme (SGPR): 0 `s_and_saveexec_b64` nos 255/256 chunks cheios!
            if (CS_64 && (tok_base + 64u <= L)) {
                out_c[off_o0 + 0u] = f32_para_bf16_rne(v_out[0]);
                out_c[off_o0 + uint32_t(stride_tok_out)] = f32_para_bf16_rne(v_out[1]);
                out_c[off_o0 + 2u * uint32_t(stride_tok_out)] = f32_para_bf16_rne(v_out[2]);
                out_c[off_o0 + 3u * uint32_t(stride_tok_out)] = f32_para_bf16_rne(v_out[3]);
            } else {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t row = row_o0 + reg;
                    const uint32_t tok_g = tok_base + row;
                    if (row < cs_ef && tok_g < L) {
                        out_c[off_o0 + reg * uint32_t(stride_tok_out)] = f32_para_bf16_rne(v_out[reg]);
                    }
                }
            }
        };

        // Passo 3: S = S * dec + k_c^T @ (v_hi + v_lo) com `as0`/`as1` intercalados (2× ILP MFMA, 0 ULP!).
        F32x4 as0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 as1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

        auto acumular_k_sub = [&](uint32_t jt_abs, uint32_t jt_sub) {
            const uint32_t v_base_hi = (((jt_abs & 1u) * 8u + grupo * 2u) ^ off16) + ((jt_abs & 2u) << 3);
            const uint32_t v_base_lo = v_base_hi ^ 1u;
            const I16x4 bv_hi = __builtin_bit_cast(I16x4, lds_v[off16][v_base_hi]);
            const I16x4 bv_lo = __builtin_bit_cast(I16x4, lds_v[off16][v_base_lo]);
            const uint32_t rb = jt_sub * 16u + g4;

            const uint32_t w00 = *reinterpret_cast<const uint32_t*>(&lds_ws[wave].k_stage[rb + 0u][col_k0]);
            const uint32_t w01 = *reinterpret_cast<const uint32_t*>(&lds_ws[wave].k_stage[rb + 1u][col_k0]);
            const uint32_t w02 = *reinterpret_cast<const uint32_t*>(&lds_ws[wave].k_stage[rb + 2u][col_k0]);
            const uint32_t w03 = *reinterpret_cast<const uint32_t*>(&lds_ws[wave].k_stage[rb + 3u][col_k0]);
            const uint32_t p0_01 = __builtin_amdgcn_perm(w01, w00, perm_k_sel);
            const uint32_t p0_23 = __builtin_amdgcn_perm(w03, w02, perm_k_sel);
            const I16x4 akt0 = __builtin_bit_cast(I16x4, uint64_t(p0_01) | (uint64_t(p0_23) << 32));

            const uint32_t w10 = *reinterpret_cast<const uint32_t*>(&lds_ws[wave].k_stage[rb + 0u][col_k1]);
            const uint32_t w11 = *reinterpret_cast<const uint32_t*>(&lds_ws[wave].k_stage[rb + 1u][col_k1]);
            const uint32_t w12 = *reinterpret_cast<const uint32_t*>(&lds_ws[wave].k_stage[rb + 2u][col_k1]);
            const uint32_t w13 = *reinterpret_cast<const uint32_t*>(&lds_ws[wave].k_stage[rb + 3u][col_k1]);
            const uint32_t p1_01 = __builtin_amdgcn_perm(w11, w10, perm_k_sel);
            const uint32_t p1_23 = __builtin_amdgcn_perm(w13, w12, perm_k_sel);
            const I16x4 akt1 = __builtin_bit_cast(I16x4, uint64_t(p1_01) | (uint64_t(p1_23) << 32));

            // Intercala `as0` e `as1` para maximizar distância de pipeline MFMA (mesma ordem exata por acumulador!).
            as0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(akt0, bv_hi, as0, 0, 0, 0);
            as1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(akt1, bv_hi, as1, 0, 0, 0);
            as0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(akt0, bv_lo, as0, 0, 0, 0);
            as1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(akt1, bv_lo, as1, 0, 0, 0);
        };

        // Lote 0 (`jt = 0, 1`): `k_stage` já gravado antes de Passo 2; esconde writeback MFMA de `ao0` (`0 s_nop 5`)!
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        acumular_k_sub(0u, 0u);
        if (CS_64 || 1u < n_jt) {
            acumular_k_sub(1u, 1u);
        }

        // Lote 1 (`jt = 2, 3`): grava `kd_buf[2..3]` em `k_stage` e emite stores de `out_c` na janela do `lgkmcnt(0)` ->
        // ZERO `vmcnt(0)` esperando stores de `out_c` e ZERO `s_nop 5` em `ao0`!
        if constexpr (CS_64) {
            __builtin_amdgcn_wave_barrier();
            *reinterpret_cast<U32x4*>(&lds_ws[wave].k_stage[k_ld_row][k_wr_col]) = kd_buf[2];
            *reinterpret_cast<U32x4*>(&lds_ws[wave].k_stage[16u + k_ld_row][k_wr_col]) = kd_buf[3];
            gravar_out_c(ao0);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            acumular_k_sub(2u, 0u);
            acumular_k_sub(3u, 1u);
        } else {
            if (2u < n_jt) {
                __builtin_amdgcn_wave_barrier();
                *reinterpret_cast<U32x4*>(&lds_ws[wave].k_stage[k_ld_row][k_wr_col]) = kd_buf[2];
                if (3u < n_jt) {
                    *reinterpret_cast<U32x4*>(&lds_ws[wave].k_stage[16u + k_ld_row][k_wr_col]) = kd_buf[3];
                }
                if (wave_ativa) {
                    gravar_out_c(ao0);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();
                acumular_k_sub(2u, 0u);
                if (3u < n_jt) {
                    acumular_k_sub(3u, 1u);
                }
            } else if (wave_ativa) {
                gravar_out_c(ao0);
            }
        }
        __builtin_amdgcn_wave_barrier();  // Conclui leitura de `k_stage` desta wave antes de reescrever `s_hl`!

        // Avança ponteiros SGPR e dispara `w_{c+1}/u_{c+1}/q_{c+1}[0..63]` ANTES de `fmaf(s_reg, dec, as)`
        // (preenchendo a latência MFMA->VALU da última MFMA do Passo 3!).
        w_c += stride_chunk_d;
        u_c += stride_chunk_d;
        q_c += stride_chunk_d;
        k_c += stride_chunk_d;
        att_c += stride_chunk_cs;
        out_c += uint64_t(cs_ef) * stride_tok_out;
        dec_c += H;
        const bool tem_prox_chunk = (c + 1u) < num_chunks;
        if (tem_prox_chunk) {
            carregar_wu_ptr(w_c, u_c, q_c, w_u4, u_raw, qa_pref, qb_pref);
        }

        // Atualiza `s_reg0`/`s_reg1` em registradores (0 LDS!) e grava `s_hl` via `empacotar_split_bf16x4_u64`.
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            s_reg0[reg] = fmaf(s_reg0[reg], dec, as0[reg]);
            s_reg1[reg] = fmaf(s_reg1[reg], dec, as1[reg]);
        }
        if (tem_prox_chunk) {
            uint64_t s_hi0, s_lo0, s_hi1, s_lo1;
            empacotar_split_bf16x4_u64(s_reg0[0], s_reg0[1], s_reg0[2], s_reg0[3], s_hi0, s_lo0);
            lds_ws[wave].s_hl[off16][(grupo << 1) ^ off16] = s_hi0;
            lds_ws[wave].s_hl[off16][((grupo << 1) | 1u) ^ off16] = s_lo0;
            empacotar_split_bf16x4_u64(s_reg1[0], s_reg1[1], s_reg1[2], s_reg1[3], s_hi1, s_lo1);
            lds_ws[wave].s_hl[off16][((4u + grupo) << 1) ^ off16] = s_hi1;
            lds_ws[wave].s_hl[off16][(((4u + grupo) << 1) | 1u) ^ off16] = s_lo1;
            __syncthreads();  // Barreira 2/2 do chunk: `lds_ws` pronto e `lds_v` livre para o próximo chunk.
        }
    }

    // Grava S_final FP32 na HBM3 1 única vez direto dos registradores `s_reg0`/`s_reg1` (sem CSE de endereço 64b no laço!).
    {
        float* s_out0 = estado_S + uint64_t(h) * (D * D) + dv0;
        const uint32_t dk0 = dk_wave + 4u * grupo;
        const uint32_t dk1 = dk0 + 16u;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            s_out0[(dk0 + r) * D + off16] = s_reg0[r];
            s_out0[(dk1 + r) * D + off16] = s_reg1[r];
        }
    }
}

// 4d. Conv1d causal (kernel=4, C=C_CONV) + SiLU direto sobre `qkvzba [L, STRIDE_IN]` (ZERO transpose, ZERO MIOpen!).
// Atualiza `novo_hist [C_CONV, 3]` na mesma passada. Suporta Flash-Next `<48, 10240, 16480, 3>` e Qwen4 `<32, 8192, 12352, 2>`.
// @llmdoc Restaurado da v7 no v9: 256 canais contíguos/CTA (`dim3(40, gy)` / `dim3(32, gy)`), 0 B LDS e SiLU FP32 exata.
template <uint32_t HV_GDN, uint32_t C_CONV, uint32_t STRIDE_IN, uint32_t V_POR_QK>
__global__ void kernel_gdn_conv1d_silu_bf16(
    const uint16_t* __restrict__ qkvzba,
    const uint16_t* __restrict__ hist_in,
    const uint16_t* __restrict__ w_conv,
    uint16_t* __restrict__ conv_out,
    uint16_t* __restrict__ hist_out,
    uint32_t L
) {
    // Para máxima coalescência na leitura de `qkvzba[t, c]` (stride STRIDE_IN):
    // cada thread fixa 1 canal `c = blockIdx.x * 256 + threadIdx.x` (256 canais contíguos!) e percorre uma fatia de tempo.
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C_CONV) return;

    const float w0 = bf16_para_f32(w_conv[uint64_t(c) * 4u + 0u]);
    const float w1 = bf16_para_f32(w_conv[uint64_t(c) * 4u + 1u]);
    const float w2 = bf16_para_f32(w_conv[uint64_t(c) * 4u + 2u]);
    const float w3 = bf16_para_f32(w_conv[uint64_t(c) * 4u + 3u]);

    const uint32_t t0 = blockIdx.y * 256u;
    const uint32_t t1 = (t0 + 256u < L) ? (t0 + 256u) : L;
    if (t0 >= L) return;

    auto ler_qkv = [&](int32_t t_idx) -> float {
        if (t_idx < 0) {
            return bf16_para_f32(hist_in[uint64_t(c) * 3u + uint32_t(t_idx + 3)]);
        }
        return bf16_para_f32(qkvzba[uint64_t(t_idx) * STRIDE_IN + c]);
    };

    float x0 = ler_qkv(int32_t(t0) - 3);
    float x1 = ler_qkv(int32_t(t0) - 2);
    float x2 = ler_qkv(int32_t(t0) - 1);

    for (uint32_t t = t0; t < t1; ++t) {
        const float x3 = bf16_para_f32(qkvzba[uint64_t(t) * STRIDE_IN + c]);
        const float y = fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)));
        const float silu = y / (1.0f + expf(-y));
        conv_out[uint64_t(t) * C_CONV + c] = f32_para_bf16_rne(silu);
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }

    // Último bloco temporal grava os 3 últimos valores em `hist_out[c, 0..2]`.
    if (t1 == L) {
        hist_out[uint64_t(c) * 3u + 0u] = f32_para_bf16_rne(x0);
        hist_out[uint64_t(c) * 3u + 1u] = f32_para_bf16_rne(x1);
        hist_out[uint64_t(c) * 3u + 2u] = f32_para_bf16_rne(x2);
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
__global__ __launch_bounds__(128, 8) void kernel_gdn_conv1d_silu_bf16_vec8(
    const uint16_t* __restrict__ qkvzba,
    const uint16_t* __restrict__ hist_in,
    const uint16_t* __restrict__ w_conv,
    uint16_t* __restrict__ conv_out,
    uint16_t* __restrict__ hist_out,
    uint32_t L
) {
    static_assert((C_CONV & 1023u) == 0u, "C_CONV deve ser multiplo de 1024");
    static_assert((STRIDE_IN & 7u) == 0u, "STRIDE_IN deve ser multiplo de 8 BF16");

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
    static_assert((HV_GDN & 15u) == 0u, "HV_GDN deve ser multiplo de 16");
    static_assert((C_CONV & 7u) == 0u && (STRIDE_IN & 7u) == 0u, "C_CONV e STRIDE_IN devem ser multiplos de 8 BF16");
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
    static_assert((PLE_COLS & 3u) == 0u && (PLE_COLS >> 2) <= 64u, "PLE_COLS deve ser multiplo de 4 e <= 256");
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

// Gather PLE prefill híbrido `0-ULP` (prefixo `[0, linhas_hbm3)` em HBM3 + cauda `[linhas_hbm3, total_linhas)` em RAM zero-copy).
// @llmdoc Usa `carregar_u32_nt` nos dois planos PLE para blindar o MALL de 256 MiB e emite `0x7FC0` fail-loud D-R32-1 fora dos limites.
template <uint32_t PLE_COLS>
__global__ void kernel_ple_hash_gather_hibrido_dequant_bf16(
    const int64_t* __restrict__ ids_ext,
    const uint8_t* __restrict__ tabela_ple_hbm3_dev,
    const uint8_t* __restrict__ tabela_ple_host_cauda_dev,
    const uint16_t* __restrict__ lut_bf16,
    const int64_t* __restrict__ mult_i64,
    const int64_t* __restrict__ sizes_i64,
    const int64_t* __restrict__ offs_i64,
    uint16_t* __restrict__ emb_out_bf16,
    uint64_t total_linhas,
    uint64_t linhas_hbm3,
    uint32_t L
) {
    static_assert((PLE_COLS & 3u) == 0u && (PLE_COLS >> 2) <= 64u, "PLE_COLS deve ser multiplo de 4 e <= 256");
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
    const int64_t off = offs_i64[h];
    if (sz <= 0 || off < 0) {
        reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * PLE_COLS)[lane] = 0x7fc07fc07fc07fc0ULL;
        return;
    }
    int64_t rem = signed_v % sz;
    if (rem < 0) rem += sz;
    const uint64_t row_idx = uint64_t(rem) + uint64_t(off);
    if (row_idx >= total_linhas) {
        reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * PLE_COLS)[lane] = 0x7fc07fc07fc07fc0ULL;
        return;
    }

    uint32_t pack4 = 0u;
    if (row_idx < linhas_hbm3) {
        if (tabela_ple_hbm3_dev == nullptr) {
            reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * PLE_COLS)[lane] = 0x7fc07fc07fc07fc0ULL;
            return;
        }
        pack4 = carregar_u32_nt(reinterpret_cast<const uint32_t*>(tabela_ple_hbm3_dev + row_idx * PLE_COLS) + lane);
    } else {
        if (tabela_ple_host_cauda_dev == nullptr) {
            reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * PLE_COLS)[lane] = 0x7fc07fc07fc07fc0ULL;
            return;
        }
        pack4 = carregar_u32_nt(
            reinterpret_cast<const uint32_t*>(tabela_ple_host_cauda_dev + (row_idx - linhas_hbm3) * PLE_COLS) + lane
        );
    }
    const uint64_t out4 =
        uint64_t(lut_bf16[pack4 & 255u]) |
        (uint64_t(lut_bf16[(pack4 >> 8) & 255u]) << 16) |
        (uint64_t(lut_bf16[(pack4 >> 16) & 255u]) << 32) |
        (uint64_t(lut_bf16[(pack4 >> 24) & 255u]) << 48);
    reinterpret_cast<uint64_t*>(emb_out_bf16 + wid * PLE_COLS)[lane] = out4;
}

// =================================================================================================
// 4h. GDN DECODE RÁPIDO NATIVO HIP PARA QWEN4 (`L = 1..4`, 32 CTAs × 256 threads, 0 SPILL!)
// =================================================================================================
// 1 CTA (256 threads = 4 waves) por cabeça `h = 0..31`:
// - Cada thread fixa coluna `dv = tid & 127` e metade `half = tid >> 7` (`dk = half*64 .. +63`).
// - Mantém toda a matriz `S[128, 128]` em 64 VGPRs/thread (100% SROA via `#pragma unroll`, ScratchSize = 0!)
//   e apenas ~2,6 KiB de LDS para vetores `q/k/v/pred/core`!
// - Funde: L2-norm(Q)/sqrt(128) + L2-norm(K) + g/beta + recorrência DeltaNet exata + RMSNorm(w_norm) * sigmoid(z).
// - Quando `s_snaps_opt != nullptr`, grava `S_snaps[t, h, :, :]` (`t = 0..L-1`) para rollback MTP3 bit-exato!
__global__ __launch_bounds__(256, 1) void kernel_gdn_passo_t_bf16_q4(
    const uint16_t* __restrict__ conv_out,
    const uint16_t* __restrict__ qkvzba,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ w_norm_bf16,
    float* __restrict__ estado_S,
    float* __restrict__ s_snaps_opt,
    uint16_t* __restrict__ gated_out_bf16,
    uint32_t L
) {
    const uint32_t h = blockIdx.x;  // 0..31
    if (h >= 32u) return;
    const uint32_t hk = h >> 1;     // 0..15 (`v_por_qk = 2`)
    const uint32_t tid = threadIdx.x;
    const uint32_t dv = tid & 127u;
    const uint32_t half = tid >> 7;      // 0 ou 1
    const uint32_t dk_base = half * 64u; // 0 ou 64
    const uint32_t wave = tid >> 6;      // 0..3
    const uint32_t lane = tid & 63u;

    __shared__ float lds_q[128];
    __shared__ float lds_k[128];
    __shared__ float lds_v[128];
    __shared__ float lds_pred[128];
    __shared__ float lds_core[128];
    __shared__ float lds_qsq[2];
    __shared__ float lds_ksq[2];
    __shared__ float lds_csq[2];
    __shared__ float lds_decay;
    __shared__ float lds_beta;

    const float alog = bf16_para_f32(a_log_bf16[h]);
    const float dtb = bf16_para_f32(dt_bias_bf16[h]);
    const float w_n = (half == 0u) ? bf16_para_f32(w_norm_bf16[dv]) : 0.0f;

    // 1. Carrega S[h, dk_base..+63, dv] da HBM3 1 única vez em 64 VGPRs (100% coalescido em dv!).
    float* s_hbm = estado_S + uint64_t(h) * 16384u;
    float s_reg[64];
    #pragma unroll
    for (uint32_t i = 0; i < 64u; ++i) {
        s_reg[i] = s_hbm[uint64_t(dk_base + i) * 128u + dv];
    }

    for (uint32_t t = 0; t < L; ++t) {
        const uint16_t* row_conv = conv_out + uint64_t(t) * 8192u;
        const uint16_t* row_qkvzba = qkvzba + uint64_t(t) * 12352u;

        // 2. Carrega Q, K, V e reduz normas L2 nas waves 0 e 1 (`half == 0`).
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        if (half == 0u) {
            q_raw = bf16_para_f32(row_conv[uint64_t(hk) * 128u + dv]);
            k_raw = bf16_para_f32(row_conv[2048u + uint64_t(hk) * 128u + dv]);
            const float qs = reduzir_soma_wave64(q_raw * q_raw);
            const float ks = reduzir_soma_wave64(k_raw * k_raw);
            if (lane == 0u) {
                lds_qsq[wave] = qs;
                lds_ksq[wave] = ks;
            }
            lds_v[dv] = bf16_para_f32(row_conv[4096u + uint64_t(h) * 128u + dv]);
        }
        if (tid == 0u) {
            const float b_raw = bf16_para_f32(row_qkvzba[12288u + h]);
            const float a_raw = bf16_para_f32(row_qkvzba[12320u + h]);
            const float x_sp = a_raw + dtb;
            const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            lds_decay = expf(-expf(alog) * sp);
            lds_beta = bf16_para_f32(f32_para_bf16_rne(1.0f / (1.0f + expf(-b_raw))));
        }
        __syncthreads();

        if (half == 0u) {
            const float q_inv = rsqrtf(lds_qsq[0] + lds_qsq[1] + 1e-6f) * 0.08838834764831845f;
            const float k_inv = rsqrtf(lds_ksq[0] + lds_ksq[1] + 1e-6f);
            lds_q[dv] = q_raw * q_inv;
            lds_k[dv] = k_raw * k_inv;
        }
        __syncthreads();

        const float dec = lds_decay;
        const float beta = lds_beta;

        // 3. Decai S e calcula pred_part = sum_{dk} k[dk] * S_dec[dk, dv].
        float pred_part = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 64u; ++i) {
            const float sd = s_reg[i] * dec;
            s_reg[i] = sd;
            pred_part = fmaf(lds_k[dk_base + i], sd, pred_part);
        }
        if (half == 1u) {
            lds_pred[dv] = pred_part;
        }
        __syncthreads();

        if (half == 0u) {
            const float pred = pred_part + lds_pred[dv];
            lds_pred[dv] = beta * (lds_v[dv] - pred);
        }
        __syncthreads();

        const float delta = lds_pred[dv];

        // 4. Atualiza S = S_dec + k^T * delta e acumula core_part = sum_{dk} q[dk] * S_new[dk, dv].
        float core_part = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 64u; ++i) {
            const float sn = fmaf(lds_k[dk_base + i], delta, s_reg[i]);
            s_reg[i] = sn;
            core_part = fmaf(lds_q[dk_base + i], sn, core_part);
        }
        if (half == 1u) {
            lds_core[dv] = core_part;
        }
        __syncthreads();

        // 5. RMSNorm padrão (sem +1.0) + gate sigmoid(z) -> grava `gated_out_bf16[t, h, dv]`.
        float c_bf = 0.0f;
        if (half == 0u) {
            c_bf = bf16_para_f32(f32_para_bf16_rne(core_part + lds_core[dv]));
            const float c_sq = reduzir_soma_wave64(c_bf * c_bf);
            if (lane == 0u) {
                lds_csq[wave] = c_sq;
            }
        }
        __syncthreads();

        if (half == 0u) {
            const float inv_rms = rsqrtf((lds_csq[0] + lds_csq[1]) * (1.0f / 128.0f) + 1e-6f);
            const float n_val = bf16_para_f32(f32_para_bf16_rne(c_bf * inv_rms)) * w_n;
            const float z_val = bf16_para_f32(row_qkvzba[8192u + uint64_t(h) * 128u + dv]);
            const float g_val = bf16_para_f32(f32_para_bf16_rne(n_val)) / (1.0f + expf(-z_val));
            gated_out_bf16[(uint64_t(t) * 32u + h) * 128u + dv] = f32_para_bf16_rne(g_val);
        }

        // 6. Snapshot opcional `S_snaps[t, h, :, :]` para rollback MTP3 bit-exato em 1 cópia.
        if (s_snaps_opt != nullptr) {
            float* snap_h = s_snaps_opt + (uint64_t(t) * 32u + h) * 16384u;
            #pragma unroll
            for (uint32_t i = 0; i < 64u; ++i) {
                snap_h[uint64_t(dk_base + i) * 128u + dv] = s_reg[i];
            }
        }
        __syncthreads();
    }

    // 7. Grava S final na HBM3 1 única vez.
    #pragma unroll
    for (uint32_t i = 0; i < 64u; ++i) {
        s_hbm[uint64_t(dk_base + i) * 128u + dv] = s_reg[i];
    }
}

// =================================================================================================
// 4i. ATENÇÃO ESPARSA QSA PAGINADA DIRETA v14/v18 COM MFMA 16x16x16 BF16 (`fim_pos > 2048`, HQ=24 / HQ=16, D=256)
// =================================================================================================
// Fallback `<GQA>` restaurado Best-of-Both da baseline `67b57edd2` (`Occ=4`, `124` VGPRs ELF, `0 spill`, `U32x4_a8`
// em `V` e epílogo, `14.336 B / 10.240 B` LDS wave-privada, `0 __syncthreads()`): usado para `HQ == 24` em todos os `L`.
// @llmdoc Prefill v20 (Ciclo 6A): fallback `U32x4_a8` com swizzle XCD-8 linear 2D `(hkv, bx)`, slots 32-bit em SGPRs,
//         double-buffer `qla/qlb` em `lds_q`, `lds_p` XOR 0-conflito sobreposto ao rescale (`0 ds_bpermute`), prefetch SMEM
//         2 estágios sobreposto a `O += P @ V`, `pack2_f32_para_bf16_rne` no epílogo, `16.384 B` LDS (`0 __syncthreads()`),
//         `Occ=4`, `124` VGPRs, `90` SGPRs, `0 spill` e `0 private_seg`.
template <uint32_t GQA>
__global__ __launch_bounds__(256, 4) void kernel_qsa_atencao_esparsa_prefill_bf16(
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
    static_assert(GQA > 0u && GQA <= 16u, "GQA deve estar em 1..16");
    constexpr uint32_t Q_REG_B = 4u;                                  // 4 blocos U32x4 (128 BF16 = 8 frags) em VGPRs
    constexpr uint32_t Q_REG_N = Q_REG_B * 2u;                        // 8 frags (16 VGPRs) em VGPRs
    constexpr uint32_t Q_LDS_N = 16u - Q_REG_N;                       // 8 frags em LDS
    constexpr uint32_t Q_LDS_ROW = GQA + 1u;                          // +1 coluna sentinela `0ULL` (zero ramo no laço!)
    constexpr uint32_t Q_LDS_GRP_STRIDE = Q_LDS_N * Q_LDS_ROW + 4u;   // +4 u64 (+32 B) -> stride % 128 B == 96 B (bancos iniciais {0, 24, 16, 8})

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);   // 0..3 -> SGPR wave-uniforme!
    const uint32_t lane = tid & 63u;   // 0..63
    const uint32_t grupo = lane >> 4;  // 0..3
    const uint32_t off16 = lane & 15u; // 0..15

    // Swizzle XCD-8 completo sobre `(blockIdx.y, blockIdx.x)`: cada XCD concentra queries contíguas da MESMA `hkv`.
    const uint32_t gx = gridDim.x;
    const uint32_t total_wg = gx << 1;
    const uint32_t wg_id = blockIdx.y * gx + blockIdx.x;
    const uint32_t lin_swz = swizzle_xcd8_linear(wg_id, total_wg);
    const uint32_t hkv = (lin_swz >= gx) ? 1u : 0u;
    const uint32_t bx_swz = lin_swz - (hkv ? gx : 0u);
    const uint32_t q = (bx_swz << 2) + wave;
    if (q >= L || hkv >= 2u) return;

    constexpr uint32_t HQ = GQA * 2u;
    const uint32_t pos_q = inicio_pos + q;
    const uint32_t max_g_valido = (pos_q + 1u) >> 2;
    const uint32_t cauda_ini = max_g_valido << 2;
    const uint32_t cauda_len = (pos_q + 1u) - cauda_ini;  // 0..3
    const bool tem_cauda = (cauda_len > 0u) && (cauda_ini < fim_pos);

    auto u32x4_lo_i16x4 = [](const U32x4& v) -> I16x4 {
        const uint64_t lo = uint64_t(v[0]) | (uint64_t(v[1]) << 32);
        return __builtin_bit_cast(I16x4, lo);
    };
    auto u32x4_hi_i16x4 = [](const U32x4& v) -> I16x4 {
        const uint64_t hi = uint64_t(v[2]) | (uint64_t(v[3]) << 32);
        return __builtin_bit_cast(I16x4, hi);
    };

    // 1. Carrega Q[q, hkv*GQA + off16, :] em `q_frag[Q_REG_N]` (VGPRs) + `lds_q[4][4][Q_LDS_GRP_STRIDE]`.
    // `lds_p[4][16][16]` (2.048 B) transpõe `P[16×16]` BF16 via swizzle XOR 0-conflito (`16.384 B` totais -> `Occ=4`,
    // `0 ds_bpermute`, `0 __syncthreads()`).
    __shared__ uint64_t lds_q[4][4][Q_LDS_GRP_STRIDE];
    alignas(16) __shared__ float lds_m[4][16];
    alignas(16) __shared__ float lds_l[4][16];
    alignas(16) __shared__ uint16_t lds_p[4][16][16];
    I16x4 q_frag[Q_REG_N];
    if (off16 < GQA) {
        const uint16_t* q_row =
            q_rope + (uint64_t(q) * HQ + uint64_t(hkv) * GQA + off16) * 256u + uint64_t(grupo) * 8u;
        #pragma unroll
        for (uint32_t b = 0u; b < Q_REG_B; ++b) {
            const U32x4 raw = *reinterpret_cast<const U32x4*>(q_row + b * 32u);
            q_frag[b * 2u + 0u] = u32x4_lo_i16x4(raw);
            q_frag[b * 2u + 1u] = u32x4_hi_i16x4(raw);
        }
        #pragma unroll
        for (uint32_t b = Q_REG_B; b < 8u; ++b) {
            const U32x4 raw = *reinterpret_cast<const U32x4*>(q_row + b * 32u);
            const uint32_t lb = (b - Q_REG_B) * 2u;
            lds_q[wave][grupo][(lb + 0u) * Q_LDS_ROW + off16] = uint64_t(raw[0]) | (uint64_t(raw[1]) << 32);
            lds_q[wave][grupo][(lb + 1u) * Q_LDS_ROW + off16] = uint64_t(raw[2]) | (uint64_t(raw[3]) << 32);
        }
    } else {
        #pragma unroll
        for (uint32_t dt = 0u; dt < Q_REG_N; ++dt) {
            q_frag[dt] = I16x4{0, 0, 0, 0};
        }
        if (off16 == GQA) {
            #pragma unroll
            for (uint32_t lb = 0u; lb < Q_LDS_N; ++lb) {
                lds_q[wave][grupo][lb * Q_LDS_ROW + GQA] = 0ull;
            }
        }
    }
    if (off16 == 0u) {
        *reinterpret_cast<float4*>(&lds_m[wave][4u * grupo]) = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        *reinterpret_cast<float4*>(&lds_l[wave][4u * grupo]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    const uint32_t q_col_lds = (off16 < GQA) ? off16 : GQA;

    // Acumuladores FP32 `O[16, 256]` (layout `o_acc[half*8 + e]` = `col = half*128 + off16*8 + e`).
    F32x4 o_acc[16];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o_acc[dt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t off_hkv = hkv * 256u;
    const uint16_t* const k_cache_hkv = k_cache + off_hkv;
    const uint16_t* const v_cache_hkv = v_cache + off_hkv;
    const int64_t* top_q = (k_top > 0u) ? (top_g + uint64_t(q) * k_top) : nullptr;
    const uint32_t n_blocos_top = (k_top + 3u) >> 2;
    const uint32_t n_blocos_total = n_blocos_top + (tem_cauda ? 1u : 0u);
    constexpr float ESCALA_LOG2E = 0.0625f * 1.4426950408889634f;

    auto selecionar_slot4 = [](uint32_t idx, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) -> uint32_t {
        const uint32_t s01 = (idx & 1u) ? a1 : a0;
        const uint32_t s23 = (idx & 1u) ? a3 : a2;
        return (idx & 2u) ? s23 : s01;
    };

    auto carregar_gids_blk = [&](uint32_t b_idx, int64_t& gid0, int64_t& gid1, int64_t& gid2, int64_t& gid3) {
        if (b_idx < n_blocos_top) {
            const uint32_t it0 = b_idx << 2;
            if (it0 + 3u < k_top) {
                gid0 = top_q[it0 + 0u];
                gid1 = top_q[it0 + 1u];
                gid2 = top_q[it0 + 2u];
                gid3 = top_q[it0 + 3u];
            } else {
                gid0 = (it0 + 0u < k_top) ? top_q[it0 + 0u] : -1LL;
                gid1 = (it0 + 1u < k_top) ? top_q[it0 + 1u] : -1LL;
                gid2 = (it0 + 2u < k_top) ? top_q[it0 + 2u] : -1LL;
                gid3 = -1LL;
            }
        } else {
            gid0 = -1LL;
            gid1 = -1LL;
            gid2 = -1LL;
            gid3 = -1LL;
        }
    };

    auto iniciar_paginas_blk = [&](uint32_t b_idx,
                                   int64_t gid0, int64_t gid1, int64_t gid2, int64_t gid3,
                                   uint32_t& pf0, uint32_t& pf1, uint32_t& pf2, uint32_t& pf3,
                                   uint32_t& nxt_offs, uint32_t& nxt_valid) {
        if (b_idx < n_blocos_top) {
            const uint64_t u0 = uint64_t(gid0);
            const uint64_t u1 = uint64_t(gid1);
            const uint64_t u2 = uint64_t(gid2);
            const uint64_t u3 = uint64_t(gid3);
            const bool v0 = ((u0 >> 32) == 0ull) && (uint32_t(u0) < max_g_valido);
            const bool v1 = ((u1 >> 32) == 0ull) && (uint32_t(u1) < max_g_valido);
            const bool v2 = ((u2 >> 32) == 0ull) && (uint32_t(u2) < max_g_valido);
            const bool v3 = ((u3 >> 32) == 0ull) && (uint32_t(u3) < max_g_valido);

            const uint32_t pl0 = v0 ? (uint32_t(u0) >> 2) : 0u;
            const uint32_t pl1 = v1 ? (uint32_t(u1) >> 2) : 0u;
            const uint32_t pl2 = v2 ? (uint32_t(u2) >> 2) : 0u;
            const uint32_t pl3 = v3 ? (uint32_t(u3) >> 2) : 0u;

            pf0 = 0u;
            pf1 = 0u;
            pf2 = 0u;
            pf3 = 0u;
            if (paginas_slot != nullptr) {
                if (v0) pf0 = uint32_t(paginas_slot[pl0]);
                if (v1) pf1 = uint32_t(paginas_slot[pl1]);
                if (v2) pf2 = uint32_t(paginas_slot[pl2]);
                if (v3) pf3 = uint32_t(paginas_slot[pl3]);
            } else {
                const uint32_t pb = uint32_t(pagina_base);
                pf0 = pb + pl0;
                pf1 = pb + pl1;
                pf2 = pb + pl2;
                pf3 = pb + pl3;
            }
            nxt_offs = (uint32_t(u0) & 3u) |
                       ((uint32_t(u1) & 3u) << 2) |
                       ((uint32_t(u2) & 3u) << 4) |
                       ((uint32_t(u3) & 3u) << 6);
            nxt_valid = (v0 ? 0x000fu : 0u) | (v1 ? 0x00f0u : 0u) | (v2 ? 0x0f00u : 0u) | (v3 ? 0xf000u : 0u);
        } else {
            const uint32_t p_log = max_g_valido >> 2;
            pf0 = (paginas_slot != nullptr)
                      ? uint32_t(paginas_slot[p_log])
                      : (uint32_t(pagina_base) + p_log);
            pf1 = 0u;
            pf2 = 0u;
            pf3 = 0u;
            nxt_offs = max_g_valido & 3u;
            const uint32_t rem_fim = fim_pos - cauda_ini;
            const uint32_t c_efetivo = (cauda_len < rem_fim) ? cauda_len : rem_fim;
            nxt_valid = (c_efetivo > 0u) ? ((1u << c_efetivo) - 1u) : 0u;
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

    int64_t gid0 = -1LL, gid1 = -1LL, gid2 = -1LL, gid3 = -1LL;
    uint32_t g_slot0 = 0u, g_slot1 = 0u, g_slot2 = 0u, g_slot3 = 0u;
    uint32_t grp_valid = 0u;
    if (n_blocos_total > 0u) {
        carregar_gids_blk(0u, gid0, gid1, gid2, gid3);
        uint32_t pf0 = 0u, pf1 = 0u, pf2 = 0u, pf3 = 0u;
        uint32_t nxt_offs = 0u;
        iniciar_paginas_blk(0u, gid0, gid1, gid2, gid3, pf0, pf1, pf2, pf3, nxt_offs, grp_valid);
        if (n_blocos_total > 1u) {
            carregar_gids_blk(1u, gid0, gid1, gid2, gid3);
        }
        finalizar_slots_blk(pf0, pf1, pf2, pf3, nxt_offs, grp_valid, g_slot0, g_slot1, g_slot2, g_slot3);
    }

    for (uint32_t blk = 0u; blk < n_blocos_total; ++blk) {
        const uint32_t grp_valid_cur = grp_valid;
        const bool tem_prox_blk = (blk + 1u) < n_blocos_total;
        I16x4 a_p = I16x4{0, 0, 0, 0};
        const uint16_t* vp0 = v_cache_hkv;

        if (grp_valid_cur != 0u) {
            const uint32_t grp_k = off16 >> 2;
            const uint32_t tk_k = off16 & 3u;
            const uint32_t slot_k_base = selecionar_slot4(grp_k, g_slot0, g_slot1, g_slot2, g_slot3);
            const bool k_valido = ((grp_valid_cur >> off16) & 1u) != 0u;
            const uint32_t slot_k_safe = k_valido ? (slot_k_base + tk_k) : 0u;
            const uint64_t off_k_el = (uint64_t(slot_k_safe) << 9) | uint64_t(grupo << 3);
            const uint16_t* k_ptr = k_cache_hkv + off_k_el;

            U32x4 ka = *reinterpret_cast<const U32x4*>(k_ptr + 0u);
            U32x4 kb = *reinterpret_cast<const U32x4*>(k_ptr + 32u);

            F32x4 s_acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[0u], u32x4_lo_i16x4(ka), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[1u], u32x4_hi_i16x4(ka), s_acc, 0, 0, 0);
            ka = *reinterpret_cast<const U32x4*>(k_ptr + 64u);

            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[2u], u32x4_lo_i16x4(kb), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[3u], u32x4_hi_i16x4(kb), s_acc, 0, 0, 0);
            kb = *reinterpret_cast<const U32x4*>(k_ptr + 96u);

            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[4u], u32x4_lo_i16x4(ka), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[5u], u32x4_hi_i16x4(ka), s_acc, 0, 0, 0);
            ka = *reinterpret_cast<const U32x4*>(k_ptr + 128u);

            I16x4 qla0 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][0u * Q_LDS_ROW + q_col_lds]);
            I16x4 qla1 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][1u * Q_LDS_ROW + q_col_lds]);

            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[6u], u32x4_lo_i16x4(kb), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[7u], u32x4_hi_i16x4(kb), s_acc, 0, 0, 0);
            kb = *reinterpret_cast<const U32x4*>(k_ptr + 160u);

            I16x4 qlb0 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][2u * Q_LDS_ROW + q_col_lds]);
            I16x4 qlb1 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][3u * Q_LDS_ROW + q_col_lds]);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qla0, u32x4_lo_i16x4(ka), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qla1, u32x4_hi_i16x4(ka), s_acc, 0, 0, 0);
            ka = *reinterpret_cast<const U32x4*>(k_ptr + 192u);

            qla0 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][4u * Q_LDS_ROW + q_col_lds]);
            qla1 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][5u * Q_LDS_ROW + q_col_lds]);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qlb0, u32x4_lo_i16x4(kb), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qlb1, u32x4_hi_i16x4(kb), s_acc, 0, 0, 0);
            kb = *reinterpret_cast<const U32x4*>(k_ptr + 224u);

            qlb0 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][6u * Q_LDS_ROW + q_col_lds]);
            qlb1 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][7u * Q_LDS_ROW + q_col_lds]);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qla0, u32x4_lo_i16x4(ka), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qla1, u32x4_hi_i16x4(ka), s_acc, 0, 0, 0);

            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qlb0, u32x4_lo_i16x4(kb), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qlb1, u32x4_hi_i16x4(kb), s_acc, 0, 0, 0);

            // Calcula `vp0` na janela de latência MFMA->VALU logo após a 16ª MFMA (libera `g_slot0..3` cedo!).
            const uint32_t slot_v = selecionar_slot4(grupo, g_slot0, g_slot1, g_slot2, g_slot3);
            vp0 = v_cache_hkv + ((uint64_t(slot_v) << 9) | uint64_t(off16 << 3));

            float rescale[4];
            uint16_t p_bf[4];
            #pragma unroll
            for (uint32_t par = 0u; par < 2u; ++par) {
                const uint32_t r0 = par * 2u + 0u;
                const uint32_t r1 = par * 2u + 1u;
                const float2 mp = *reinterpret_cast<const float2*>(&lds_m[wave][4u * grupo + r0]);
                const float2 lp = *reinterpret_cast<const float2*>(&lds_l[wave][4u * grupo + r0]);
                const float sv0 = k_valido ? (s_acc[r0] * ESCALA_LOG2E) : -INFINITY;
                const float sv1 = k_valido ? (s_acc[r1] * ESCALA_LOG2E) : -INFINITY;
                const float mt0 = reduzir_max_16_dpp(sv0);
                const float mt1 = reduzir_max_16_dpp(sv1);
                const float mn0 = fmaxf(mp.x, mt0);
                const float mn1 = fmaxf(mp.y, mt1);
                const float diff_r0 = (lp.x != 0.0f) ? (mp.x - mn0) : -INFINITY;
                const float diff_r1 = (lp.y != 0.0f) ? (mp.y - mn1) : -INFINITY;
                const float diff_p0 = k_valido ? (sv0 - mn0) : -INFINITY;
                const float diff_p1 = k_valido ? (sv1 - mn1) : -INFINITY;
                const float rs0 = exp2f_nativo_f32(diff_r0);
                const float rs1 = exp2f_nativo_f32(diff_r1);
                const float pv0 = exp2f_nativo_f32(diff_p0);
                const float pv1 = exp2f_nativo_f32(diff_p1);
                const float lt0 = reduzir_soma_16(pv0);
                const float lt1 = reduzir_soma_16(pv1);
                if (off16 == 0u) {
                    *reinterpret_cast<float2*>(&lds_m[wave][4u * grupo + r0]) = make_float2(mn0, mn1);
                    *reinterpret_cast<float2*>(&lds_l[wave][4u * grupo + r0]) =
                        make_float2(fmaf(lp.x, rs0, lt0), fmaf(lp.y, rs1, lt1));
                }
                rescale[r0] = rs0;
                rescale[r1] = rs1;
                p_bf[r0] = f32_para_bf16_rne(pv0);
                p_bf[r1] = f32_para_bf16_rne(pv1);
            }

            // Transpõe `P[16×16]` BF16 via `lds_p[wave][16][16]` com swizzle XOR 0-conflito (`0 ds_bpermute`,
            // `0 __syncthreads()`), escondendo a latência dos 4× `ds_write_b16` atrás do rescale de `o_acc`!
            const uint32_t p_col_swz = off16 ^ (grupo << 2);
            lds_p[wave][4u * grupo + 0u][p_col_swz] = p_bf[0];
            lds_p[wave][4u * grupo + 1u][p_col_swz] = p_bf[1];
            lds_p[wave][4u * grupo + 2u][p_col_swz] = p_bf[2];
            lds_p[wave][4u * grupo + 3u][p_col_swz] = p_bf[3];

            const bool prec_lane =
                ((4u * grupo + 0u < GQA) && (rescale[0] != 1.0f)) ||
                ((4u * grupo + 1u < GQA) && (rescale[1] != 1.0f)) ||
                ((4u * grupo + 2u < GQA) && (rescale[2] != 1.0f)) ||
                ((4u * grupo + 3u < GQA) && (rescale[3] != 1.0f));

            if (__ballot(prec_lane) != 0ull) {
                #pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    o_acc[dt][0] *= rescale[0];
                    o_acc[dt][1] *= rescale[1];
                    o_acc[dt][2] *= rescale[2];
                    o_acc[dt][3] *= rescale[3];
                }
            }

            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            const uint32_t p_blk_swz = grupo ^ (off16 >> 2);
            const uint64_t a_p_u64 = reinterpret_cast<const uint64_t*>(&lds_p[wave][off16][0])[p_blk_swz];
            a_p = __builtin_bit_cast(I16x4, a_p_u64);
        }

        uint32_t pf0 = 0u, pf1 = 0u, pf2 = 0u, pf3 = 0u;
        uint32_t nxt_offs = 0u, nxt_valid = 0u;
        if (tem_prox_blk) {
            iniciar_paginas_blk(blk + 1u, gid0, gid1, gid2, gid3, pf0, pf1, pf2, pf3, nxt_offs, nxt_valid);
        }

        if (grp_valid_cur != 0u) {
            U32x4_a8 va0 = *reinterpret_cast<const U32x4_a8*>(vp0 + 0u);
            U32x4_a8 va1 = *reinterpret_cast<const U32x4_a8*>(vp0 + 512u);
            U32x4_a8 va2 = *reinterpret_cast<const U32x4_a8*>(vp0 + 1024u);
            U32x4_a8 va3 = *reinterpret_cast<const U32x4_a8*>(vp0 + 1536u);

            auto aplicar_mascara_v = [&](U32x4_a8& r0, U32x4_a8& r1, U32x4_a8& r2, U32x4_a8& r3) {
                if (grp_valid_cur != 0xffffu) {
                    const uint32_t vm = (grp_valid_cur >> (grupo << 2)) & 0xfu;
                    const U32x4_a8 z4 = U32x4_a8{0u, 0u, 0u, 0u};
                    if ((vm & 1u) == 0u) r0 = z4;
                    if ((vm & 2u) == 0u) r1 = z4;
                    if ((vm & 4u) == 0u) r2 = z4;
                    if ((vm & 8u) == 0u) r3 = z4;
                }
            };

            auto perm_bv_lo = [](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) -> I16x4 {
                const uint32_t p01 = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
                const uint32_t p23 = __builtin_amdgcn_perm(w3, w2, 0x05040100u);
                return __builtin_bit_cast(I16x4, uint64_t(p01) | (uint64_t(p23) << 32));
            };
            auto perm_bv_hi = [](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) -> I16x4 {
                const uint32_t p01 = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
                const uint32_t p23 = __builtin_amdgcn_perm(w3, w2, 0x07060302u);
                return __builtin_bit_cast(I16x4, uint64_t(p01) | (uint64_t(p23) << 32));
            };
            auto mfma_v_metade = [&](uint32_t base_dt, const U32x4_a8& r0, const U32x4_a8& r1,
                                     const U32x4_a8& r2, const U32x4_a8& r3) {
                I16x4 bv_a = perm_bv_lo(r0[0], r1[0], r2[0], r3[0]);
                I16x4 bv_b = perm_bv_hi(r0[0], r1[0], r2[0], r3[0]);
                o_acc[base_dt + 0u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv_a, o_acc[base_dt + 0u], 0, 0, 0);
                bv_a = perm_bv_lo(r0[1], r1[1], r2[1], r3[1]);
                o_acc[base_dt + 1u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv_b, o_acc[base_dt + 1u], 0, 0, 0);
                bv_b = perm_bv_hi(r0[1], r1[1], r2[1], r3[1]);
                o_acc[base_dt + 2u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv_a, o_acc[base_dt + 2u], 0, 0, 0);
                bv_a = perm_bv_lo(r0[2], r1[2], r2[2], r3[2]);
                o_acc[base_dt + 3u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv_b, o_acc[base_dt + 3u], 0, 0, 0);
                bv_b = perm_bv_hi(r0[2], r1[2], r2[2], r3[2]);
                o_acc[base_dt + 4u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv_a, o_acc[base_dt + 4u], 0, 0, 0);
                bv_a = perm_bv_lo(r0[3], r1[3], r2[3], r3[3]);
                o_acc[base_dt + 5u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv_b, o_acc[base_dt + 5u], 0, 0, 0);
                bv_b = perm_bv_hi(r0[3], r1[3], r2[3], r3[3]);
                o_acc[base_dt + 6u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv_a, o_acc[base_dt + 6u], 0, 0, 0);
                o_acc[base_dt + 7u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv_b, o_acc[base_dt + 7u], 0, 0, 0);
            };

            aplicar_mascara_v(va0, va1, va2, va3);
            mfma_v_metade(0u, va0, va1, va2, va3);
            __builtin_amdgcn_sched_barrier(0);

            va0 = *reinterpret_cast<const U32x4_a8*>(vp0 + 128u);
            va1 = *reinterpret_cast<const U32x4_a8*>(vp0 + 512u + 128u);
            va2 = *reinterpret_cast<const U32x4_a8*>(vp0 + 1024u + 128u);
            va3 = *reinterpret_cast<const U32x4_a8*>(vp0 + 1536u + 128u);
            aplicar_mascara_v(va0, va1, va2, va3);

            mfma_v_metade(8u, va0, va1, va2, va3);
        }

        if (tem_prox_blk) {
            asm volatile("" : "+s"(pf0), "+s"(pf1), "+s"(pf2), "+s"(pf3));
            finalizar_slots_blk(pf0, pf1, pf2, pf3, nxt_offs, nxt_valid, g_slot0, g_slot1, g_slot2, g_slot3);
            grp_valid = nxt_valid;
            if (blk + 2u < n_blocos_total) {
                carregar_gids_blk(blk + 2u, gid0, gid1, gid2, gid3);
            }
        }
    }

    const uint32_t off16_ep = threadIdx.x & 15u;
    const float4 l_fin4 = *reinterpret_cast<const float4*>(&lds_l[wave][4u * grupo]);
    const float l_fin[4] = {l_fin4.x, l_fin4.y, l_fin4.z, l_fin4.w};
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t g_head = 4u * grupo + reg;
        if (g_head < GQA) {
            const float lg = l_fin[reg];
            const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            uint16_t* dst =
                attn_out + (uint64_t(q) * HQ + uint64_t(hkv) * GQA + g_head) * 256u + uint64_t(off16_ep) * 8u;
            #pragma unroll
            for (uint32_t half_v = 0u; half_v < 2u; ++half_v) {
                const uint32_t base_dt = half_v * 8u;
                const uint32_t w0 = pack2_f32_para_bf16_rne(
                    o_acc[base_dt + 0u][reg] * inv_l, o_acc[base_dt + 1u][reg] * inv_l);
                const uint32_t w1 = pack2_f32_para_bf16_rne(
                    o_acc[base_dt + 2u][reg] * inv_l, o_acc[base_dt + 3u][reg] * inv_l);
                const uint32_t w2 = pack2_f32_para_bf16_rne(
                    o_acc[base_dt + 4u][reg] * inv_l, o_acc[base_dt + 5u][reg] * inv_l);
                const uint32_t w3 = pack2_f32_para_bf16_rne(
                    o_acc[base_dt + 6u][reg] * inv_l, o_acc[base_dt + 7u][reg] * inv_l);
                *reinterpret_cast<U32x4_a8*>(dst + half_v * 128u) = U32x4_a8{w0, w1, w2, w3};
            }
        }
    }
}

// 4i-b. Atenção Esparsa QSA 2-Queries-por-Wave (`H_BLK == 8u`, Qwen4 `HQ == 16`, `GQA == 8`, `grid.y = 2`):
// - 1 grupo de 8 cabeças por `hkv`, 2 queries consecutivas `(q0, q1)`/wave preenchendo 16/16 linhas MFMA
//   (vencedor comprovado bit-exato `705–713 ms` em Qwen4 128k), com união ordenada 2-ponteiros lossless em SGPRs,
//   ZERO LDS cooperativa e swizzle XCD-8;
// - Nota: Flash-Next (`HQ == 24`) sempre despacha `kernel_qsa_atencao_esparsa_prefill_bf16<12u>` (`grid.y = 2`)
//   no export `mk_qsa_atencao_esparsa_prefill_bf16`; apenas `H_BLK == 8u` é compilado e validado em silício.
// @llmdoc Prefill v20 (Ciclo 6A): `kernel_qsa_atencao_esparsa_prefill_bf16_par<8u>` para Qwen4 `HQ=16` (`grid.y=2`),
//         2 queries/wave, `Q_REG_N=10` + `Q_LDS_N=6` + `lds_p[4][16][16]` XOR 0-conflito (`0 ds_bpermute`, `14.848 B` LDS,
//         `0 __syncthreads()`), pipeline SGPR de `carregar_prox_bloco_par` sobreposto à 2ª metade de `V`, double-buffer
//         `qla/qlb`, swizzle XCD-8, softmax DPP puro, `V` + epílogo `U32x4_a8` com `pack2_f32_para_bf16_rne`, `Occ=4`,
//         `128` VGPRs, `95` SGPRs, `0 spill` e `0 private_seg`.
//         Nota D-R32-1 (A2): como uma única MFMA `16x16x16` compartilha a matriz `B` (`V`) entre `q0` e `q1` e o kernel
//         opera no teto de 128 registradores (`Occ=4`, 0 spill), `aplicar_mascara_v4` mascara apenas `valid_union = m0|m1`
//         (separar `m0`/`m1` em 2 passes causa >=30 VGPR spills / 136 B `private_seg` no ELF). Exato e 100% lossless
//         para `v_cache` finito (fluxo normal de inferência); não-finitos em `v_cache` de `m0 ^ m1` propagariam `0*inf`.
template <uint32_t H_BLK>
__global__ __launch_bounds__(256, 4) void kernel_qsa_atencao_esparsa_prefill_bf16_par(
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
    static_assert(H_BLK == 8u, "Apenas H_BLK=8 (Qwen4 HQ=16) é instanciado e validado; HQ=24 usa <12u>");
    constexpr uint32_t SUBS_POR_HKV = 1u;
    constexpr uint32_t GQA = H_BLK * SUBS_POR_HKV;  // 8 (Qwen4)
    constexpr uint32_t HQ = GQA * 2u;               // 16 (Qwen4)
    constexpr uint32_t Q_REG_N = 10u;               // 10 frags (20 VGPRs = 5× U32x4) em VGPRs
    constexpr uint32_t Q_LDS_N = 16u - Q_REG_N;     // 6 frags em LDS (`12.288 B + 512 B + 2.048 B lds_p = 14.848 B <= 16 KiB`, Occ=4!)
    constexpr uint32_t Q_LDS_ROW = 16u;             // 16 linhas exatas (`0..7` = q0, `8..15` = q1; stride 128 B -> 0 conflito!)

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    const uint32_t gx = gridDim.x;
    const uint32_t gx_hkv = (SUBS_POR_HKV == 2u) ? (gx << 1) : gx;
    const uint32_t total_wg = gx_hkv << 1;
    const uint32_t wg_id = blockIdx.y * gx + blockIdx.x;
    const uint32_t lin_swz = swizzle_xcd8_linear(wg_id, total_wg);
    const uint32_t hkv = (lin_swz >= gx_hkv) ? 1u : 0u;
    const uint32_t rem_hkv = lin_swz - (hkv ? gx_hkv : 0u);
    const uint32_t bx_swz = (SUBS_POR_HKV == 2u) ? (rem_hkv >> 1) : rem_hkv;
    const uint32_t sub = (SUBS_POR_HKV == 2u) ? (rem_hkv & 1u) : 0u;
    const uint32_t h_ini = hkv * GQA + sub * H_BLK;
    const uint32_t q0 = ((bx_swz << 2) + wave) << 1;
    const uint32_t q1 = q0 + 1u;
    if (q0 >= L || hkv >= 2u) return;
    const bool tem_q1 = (q1 < L);

    const uint32_t pos_q0 = inicio_pos + q0;
    const uint32_t pos_q1 = pos_q0 + 1u;
    const uint32_t max_g0 = (pos_q0 + 1u) >> 2;
    const uint32_t max_g1 = tem_q1 ? ((pos_q1 + 1u) >> 2) : 0u;

    const uint32_t cauda_ini0 = max_g0 << 2;
    const uint32_t cauda_len0 = (pos_q0 + 1u) - cauda_ini0;
    const bool tem_cauda0 = (cauda_len0 > 0u) && (cauda_ini0 < fim_pos);

    const uint32_t cauda_ini1 = max_g1 << 2;
    const uint32_t cauda_len1 = tem_q1 ? ((pos_q1 + 1u) - cauda_ini1) : 0u;
    const bool tem_cauda1 = tem_q1 && (cauda_len1 > 0u) && (cauda_ini1 < fim_pos);

    auto u32x4_lo_i16x4 = [](const U32x4& v) -> I16x4 {
        const uint64_t lo = uint64_t(v[0]) | (uint64_t(v[1]) << 32);
        return __builtin_bit_cast(I16x4, lo);
    };
    auto u32x4_hi_i16x4 = [](const U32x4& v) -> I16x4 {
        const uint64_t hi = uint64_t(v[2]) | (uint64_t(v[3]) << 32);
        return __builtin_bit_cast(I16x4, hi);
    };

    __shared__ uint64_t lds_q[4][4][Q_LDS_N * Q_LDS_ROW];
    alignas(16) __shared__ float lds_ml[4][32];
    alignas(16) __shared__ uint16_t lds_p[4][16][16];
    I16x4 q_frag[Q_REG_N];
    const uint32_t h_lane = off16 & 7u;
    const bool lane_q_valida = ((off16 < 8u) || tem_q1) && (h_lane < H_BLK);
    if (lane_q_valida) {
        const uint32_t q_lane = (off16 < 8u) ? q0 : q1;
        const uint16_t* q_row =
            q_rope + (uint64_t(q_lane) * HQ + uint64_t(h_ini + h_lane)) * 256u + uint64_t(grupo) * 8u;
        #pragma unroll
        for (uint32_t b = 0u; b < 5u; ++b) {
            const U32x4 raw = *reinterpret_cast<const U32x4*>(q_row + b * 32u);
            q_frag[b * 2u + 0u] = u32x4_lo_i16x4(raw);
            q_frag[b * 2u + 1u] = u32x4_hi_i16x4(raw);
        }
        #pragma unroll
        for (uint32_t b = 5u; b < 8u; ++b) {
            const U32x4 raw = *reinterpret_cast<const U32x4*>(q_row + b * 32u);
            const uint32_t lb = (b - 5u) * 2u;
            lds_q[wave][grupo][(lb + 0u) * Q_LDS_ROW + off16] = uint64_t(raw[0]) | (uint64_t(raw[1]) << 32);
            lds_q[wave][grupo][(lb + 1u) * Q_LDS_ROW + off16] = uint64_t(raw[2]) | (uint64_t(raw[3]) << 32);
        }
    } else {
        #pragma unroll
        for (uint32_t dt = 0u; dt < Q_REG_N; ++dt) {
            q_frag[dt] = I16x4{0, 0, 0, 0};
        }
        #pragma unroll
        for (uint32_t lb = 0u; lb < Q_LDS_N; ++lb) {
            lds_q[wave][grupo][lb * Q_LDS_ROW + off16] = 0ull;
        }
    }
    if (off16 == 0u) {
        *reinterpret_cast<float4*>(&lds_ml[wave][4u * grupo]) = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        *reinterpret_cast<float4*>(&lds_ml[wave][16u + 4u * grupo]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    F32x4 o_acc[16];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o_acc[dt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t off_hkv = hkv * 256u;
    const uint16_t* const k_cache_hkv = k_cache + off_hkv;
    const uint16_t* const v_cache_hkv = v_cache + off_hkv;
    const int64_t* const top_q0 = (k_top > 0u) ? (top_g + uint64_t(q0) * k_top) : nullptr;
    const int64_t* const top_q1 = (k_top > 0u && tem_q1) ? (top_g + uint64_t(q1) * k_top) : nullptr;
    constexpr float ESCALA_LOG2E = 0.0625f * 1.4426950408889634f;
    constexpr int64_t FIM_SENT = 0x7fffffffffffffffLL;

    auto selecionar_slot4 = [](uint32_t idx, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) -> uint32_t {
        const uint32_t s01 = (idx & 1u) ? a1 : a0;
        const uint32_t s23 = (idx & 1u) ? a3 : a2;
        return (idx & 2u) ? s23 : s01;
    };

    uint32_t i0 = 0u;
    uint32_t i1 = tem_q1 ? 0u : k_top;
    int64_t cur0 = (k_top > 0u) ? top_q0[0] : FIM_SENT;
    int64_t cur1 = (tem_q1 && k_top > 0u) ? top_q1[0] : FIM_SENT;
    bool cauda_pendente = tem_cauda0 || tem_cauda1;

    auto carregar_prox_bloco_par = [&](uint32_t& gs0, uint32_t& gs1, uint32_t& gs2, uint32_t& gs3,
                                       uint32_t& out_mask_dual) -> bool {
        if (i0 < k_top || i1 < k_top) {
            uint32_t gids[4] = {0u, 0u, 0u, 0u};
            uint32_t m0 = 0u;
            uint32_t m1 = 0u;
            uint32_t n_emit = 0u;
            while (n_emit < 4u && (i0 < k_top || i1 < k_top)) {
                int64_t g_sel = -1LL;
                bool v0 = false;
                bool v1 = false;
                if (cur0 == cur1) {
                    g_sel = cur0;
                    v0 = (g_sel >= 0) && (uint64_t(g_sel) < uint64_t(max_g0));
                    v1 = (g_sel >= 0) && (uint64_t(g_sel) < uint64_t(max_g1));
                    ++i0;
                    ++i1;
                    const int64_t nxt0 = (i0 < k_top) ? top_q0[i0] : FIM_SENT;
                    const int64_t nxt1 = (i1 < k_top) ? top_q1[i1] : FIM_SENT;
                    cur0 = nxt0;
                    cur1 = nxt1;
                } else if (cur0 < cur1) {
                    g_sel = cur0;
                    v0 = (g_sel >= 0) && (uint64_t(g_sel) < uint64_t(max_g0));
                    ++i0;
                    cur0 = (i0 < k_top) ? top_q0[i0] : FIM_SENT;
                } else {
                    g_sel = cur1;
                    v1 = (g_sel >= 0) && (uint64_t(g_sel) < uint64_t(max_g1));
                    ++i1;
                    cur1 = (i1 < k_top) ? top_q1[i1] : FIM_SENT;
                }
                if (v0 || v1) {
                    gids[n_emit] = uint32_t(g_sel);
                    const uint32_t nibble = 0xfu << (n_emit << 2);
                    if (v0) m0 |= nibble;
                    if (v1) m1 |= nibble;
                    ++n_emit;
                }
            }
            if (n_emit > 0u) {
                out_mask_dual = m0 | (m1 << 16);
                uint32_t pf0 = 0u, pf1 = 0u, pf2 = 0u, pf3 = 0u;
                if (paginas_slot != nullptr) {
                    pf0 = uint32_t(paginas_slot[gids[0] >> 2]);
                    if (n_emit > 1u) pf1 = uint32_t(paginas_slot[gids[1] >> 2]);
                    if (n_emit > 2u) pf2 = uint32_t(paginas_slot[gids[2] >> 2]);
                    if (n_emit > 3u) pf3 = uint32_t(paginas_slot[gids[3] >> 2]);
                } else {
                    const uint32_t pb = uint32_t(pagina_base);
                    pf0 = pb + (gids[0] >> 2);
                    pf1 = pb + (gids[1] >> 2);
                    pf2 = pb + (gids[2] >> 2);
                    pf3 = pb + (gids[3] >> 2);
                }
                gs0 = (pf0 << 4) + ((gids[0] & 3u) << 2);
                gs1 = (n_emit > 1u) ? ((pf1 << 4) + ((gids[1] & 3u) << 2)) : 0u;
                gs2 = (n_emit > 2u) ? ((pf2 << 4) + ((gids[2] & 3u) << 2)) : 0u;
                gs3 = (n_emit > 3u) ? ((pf3 << 4) + ((gids[3] & 3u) << 2)) : 0u;
                return true;
            }
        }

        if (cauda_pendente) {
            cauda_pendente = false;
            const uint32_t g_cauda = tem_cauda0 ? max_g0 : max_g1;
            const uint32_t pf0 = (paginas_slot != nullptr)
                                     ? uint32_t(paginas_slot[g_cauda >> 2])
                                     : (uint32_t(pagina_base) + (g_cauda >> 2));
            gs0 = (pf0 << 4) + ((g_cauda & 3u) << 2);
            gs1 = 0u;
            gs2 = 0u;
            gs3 = 0u;
            const uint32_t c_ef0 = tem_cauda0 ? ((cauda_len0 < (fim_pos - cauda_ini0)) ? cauda_len0 : (fim_pos - cauda_ini0)) : 0u;
            const uint32_t c_ef1 = tem_cauda1 ? ((cauda_len1 < (fim_pos - cauda_ini1)) ? cauda_len1 : (fim_pos - cauda_ini1)) : 0u;
            const uint32_t m0 = (c_ef0 > 0u) ? ((1u << c_ef0) - 1u) : 0u;
            const uint32_t m1 = (c_ef1 > 0u) ? ((1u << c_ef1) - 1u) : 0u;
            out_mask_dual = m0 | (m1 << 16);
            return (out_mask_dual != 0u);
        }
        out_mask_dual = 0u;
        return false;
    };

    // Pipeline SGPR: pré-carrega o bloco 0 no prólogo e dispara o bloco `k+1` sobreposto à 2ª metade de `V`!
    uint32_t g_slot0 = 0u, g_slot1 = 0u, g_slot2 = 0u, g_slot3 = 0u;
    uint32_t mask_dual_cur = 0u;
    bool tem_bloco_cur = carregar_prox_bloco_par(g_slot0, g_slot1, g_slot2, g_slot3, mask_dual_cur);

    while (tem_bloco_cur) {
        const uint32_t valid_union = (mask_dual_cur | (mask_dual_cur >> 16)) & 0xffffu;
        const uint32_t slot_k_base = selecionar_slot4(off16 >> 2, g_slot0, g_slot1, g_slot2, g_slot3);
        const bool k_carregar = ((valid_union >> off16) & 1u) != 0u;
        const uint32_t slot_k_safe = k_carregar ? (slot_k_base + (off16 & 3u)) : 0u;
        const uint16_t* const k_ptr = k_cache_hkv + ((uint64_t(slot_k_safe) << 9) | uint64_t(grupo << 3));

        U32x4 ka = *reinterpret_cast<const U32x4*>(k_ptr + 0u);
        U32x4 kb = *reinterpret_cast<const U32x4*>(k_ptr + 32u);

        F32x4 s_acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[0u], u32x4_lo_i16x4(ka), s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[1u], u32x4_hi_i16x4(ka), s_acc, 0, 0, 0);
        ka = *reinterpret_cast<const U32x4*>(k_ptr + 64u);

        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[2u], u32x4_lo_i16x4(kb), s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[3u], u32x4_hi_i16x4(kb), s_acc, 0, 0, 0);
        kb = *reinterpret_cast<const U32x4*>(k_ptr + 96u);

        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[4u], u32x4_lo_i16x4(ka), s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[5u], u32x4_hi_i16x4(ka), s_acc, 0, 0, 0);
        ka = *reinterpret_cast<const U32x4*>(k_ptr + 128u);

        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[6u], u32x4_lo_i16x4(kb), s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[7u], u32x4_hi_i16x4(kb), s_acc, 0, 0, 0);
        kb = *reinterpret_cast<const U32x4*>(k_ptr + 160u);

        I16x4 qla0 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][0u * Q_LDS_ROW + off16]);
        I16x4 qla1 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][1u * Q_LDS_ROW + off16]);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[8u], u32x4_lo_i16x4(ka), s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[9u], u32x4_hi_i16x4(ka), s_acc, 0, 0, 0);
        ka = *reinterpret_cast<const U32x4*>(k_ptr + 192u);

        I16x4 qlb0 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][2u * Q_LDS_ROW + off16]);
        I16x4 qlb1 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][3u * Q_LDS_ROW + off16]);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qla0, u32x4_lo_i16x4(kb), s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qla1, u32x4_hi_i16x4(kb), s_acc, 0, 0, 0);
        kb = *reinterpret_cast<const U32x4*>(k_ptr + 224u);

        qla0 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][4u * Q_LDS_ROW + off16]);
        qla1 = __builtin_bit_cast(I16x4, lds_q[wave][grupo][5u * Q_LDS_ROW + off16]);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qlb0, u32x4_lo_i16x4(ka), s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qlb1, u32x4_hi_i16x4(ka), s_acc, 0, 0, 0);

        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qla0, u32x4_lo_i16x4(kb), s_acc, 0, 0, 0);
        s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(qla1, u32x4_hi_i16x4(kb), s_acc, 0, 0, 0);

        // Calcula `vp0` na janela de latência MFMA->VALU (`g_slot0..3` ficam livres para o prefetch do próximo bloco!).
        const uint32_t slot_v = selecionar_slot4(grupo, g_slot0, g_slot1, g_slot2, g_slot3);
        const uint16_t* const vp0 = v_cache_hkv + ((uint64_t(slot_v) << 9) | uint64_t(off16 << 3));

        // 4. Online softmax FP32 100% DPP em 2 pares `float2` independente para `q0` (`grupo 0..1`) e `q1` (`grupo 2..3`).
        const uint32_t mask_q = (grupo < 2u) ? (mask_dual_cur & 0xffffu) : (mask_dual_cur >> 16);
        const bool k_valido = ((mask_q >> off16) & 1u) != 0u;
        float rescale[4];
        uint16_t p_bf[4];
        #pragma unroll
        for (uint32_t par = 0u; par < 2u; ++par) {
            const uint32_t r0 = par * 2u + 0u;
            const uint32_t r1 = par * 2u + 1u;
            const float2 mp = *reinterpret_cast<const float2*>(&lds_ml[wave][4u * grupo + r0]);
            const float2 lp = *reinterpret_cast<const float2*>(&lds_ml[wave][16u + 4u * grupo + r0]);
            const float sv0 = k_valido ? (s_acc[r0] * ESCALA_LOG2E) : -INFINITY;
            const float sv1 = k_valido ? (s_acc[r1] * ESCALA_LOG2E) : -INFINITY;
            const float mt0 = reduzir_max_16_dpp(sv0);
            const float mt1 = reduzir_max_16_dpp(sv1);
            const float mn0 = fmaxf(mp.x, mt0);
            const float mn1 = fmaxf(mp.y, mt1);
            const float diff_r0 = (lp.x != 0.0f) ? (mp.x - mn0) : -INFINITY;
            const float diff_r1 = (lp.y != 0.0f) ? (mp.y - mn1) : -INFINITY;
            const float diff_p0 = k_valido ? (sv0 - mn0) : -INFINITY;
            const float diff_p1 = k_valido ? (sv1 - mn1) : -INFINITY;
            const float rs0 = exp2f_nativo_f32(diff_r0);
            const float rs1 = exp2f_nativo_f32(diff_r1);
            const float pv0 = exp2f_nativo_f32(diff_p0);
            const float pv1 = exp2f_nativo_f32(diff_p1);
            const float lt0 = reduzir_soma_16(pv0);
            const float lt1 = reduzir_soma_16(pv1);
            if (off16 == 0u) {
                *reinterpret_cast<float2*>(&lds_ml[wave][4u * grupo + r0]) = make_float2(mn0, mn1);
                *reinterpret_cast<float2*>(&lds_ml[wave][16u + 4u * grupo + r0]) =
                    make_float2(fmaf(lp.x, rs0, lt0), fmaf(lp.y, rs1, lt1));
            }
            rescale[r0] = rs0;
            rescale[r1] = rs1;
            p_bf[r0] = f32_para_bf16_rne(pv0);
            p_bf[r1] = f32_para_bf16_rne(pv1);
        }

        // 5. Transpõe `P[16×16]` BF16 via `lds_p[wave][16][16]` com swizzle XOR 0-conflito (`0 ds_bpermute`,
        //    `0 __syncthreads()`, 100% bit-exato), sobrepondo os 4× `ds_write_b16` ao rescale de `o_acc`!
        const uint32_t p_col_swz = off16 ^ (grupo << 2);
        lds_p[wave][4u * grupo + 0u][p_col_swz] = p_bf[0];
        lds_p[wave][4u * grupo + 1u][p_col_swz] = p_bf[1];
        lds_p[wave][4u * grupo + 2u][p_col_swz] = p_bf[2];
        lds_p[wave][4u * grupo + 3u][p_col_swz] = p_bf[3];

        const uint32_t h_gbase = (grupo & 1u) * 4u;
        const bool grupo_ativo = (grupo < 2u) || tem_q1;
        const bool prec_lane =
            grupo_ativo &&
            (((h_gbase + 0u < H_BLK) && (rescale[0] != 1.0f)) ||
             ((h_gbase + 1u < H_BLK) && (rescale[1] != 1.0f)) ||
             ((h_gbase + 2u < H_BLK) && (rescale[2] != 1.0f)) ||
             ((h_gbase + 3u < H_BLK) && (rescale[3] != 1.0f)));
        if (__ballot(prec_lane) != 0ull) {
            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                o_acc[dt][0] *= rescale[0];
                o_acc[dt][1] *= rescale[1];
                o_acc[dt][2] *= rescale[2];
                o_acc[dt][3] *= rescale[3];
            }
        }

        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        const uint32_t p_blk_swz = grupo ^ (off16 >> 2);
        const uint64_t a_p_u64 = reinterpret_cast<const uint64_t*>(&lds_p[wave][off16][0])[p_blk_swz];
        const I16x4 a_p = __builtin_bit_cast(I16x4, a_p_u64);

        // 6. `O += P @ V` vetorizado em `8× U32x4_a8` (256 B/quarter-wave -> 2× menos transações VMEM que `U32x2_a8`!).
        //    Nota (A2): mascara `valid_union = m0 | m1` (exato para `v_cache` finito; separar `m0`/`m1` em 2 passes
        //    no laço interno excede o teto de 128 registradores `Occ=4`, gerando 30+ VGPR spills / 136 B `private_seg`).
        U32x4_a8 va0 = *reinterpret_cast<const U32x4_a8*>(vp0 + 0u);
        U32x4_a8 va1 = *reinterpret_cast<const U32x4_a8*>(vp0 + 512u);
        U32x4_a8 va2 = *reinterpret_cast<const U32x4_a8*>(vp0 + 1024u);
        U32x4_a8 va3 = *reinterpret_cast<const U32x4_a8*>(vp0 + 1536u);

        auto aplicar_mascara_v4 = [&](U32x4_a8& r0, U32x4_a8& r1, U32x4_a8& r2, U32x4_a8& r3) {
            if (valid_union != 0xffffu) {
                const uint32_t vm = (valid_union >> (grupo << 2)) & 0xfu;
                const U32x4_a8 z4 = U32x4_a8{0u, 0u, 0u, 0u};
                if ((vm & 1u) == 0u) r0 = z4;
                if ((vm & 2u) == 0u) r1 = z4;
                if ((vm & 4u) == 0u) r2 = z4;
                if ((vm & 8u) == 0u) r3 = z4;
            }
        };

        auto mfma_v_dw = [&](uint32_t dt_base, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
            const uint32_t p01_0 = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
            const uint32_t p23_0 = __builtin_amdgcn_perm(w3, w2, 0x05040100u);
            const I16x4 bv0 = __builtin_bit_cast(I16x4, uint64_t(p01_0) | (uint64_t(p23_0) << 32));
            o_acc[dt_base + 0u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv0, o_acc[dt_base + 0u], 0, 0, 0);

            const uint32_t p01_1 = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
            const uint32_t p23_1 = __builtin_amdgcn_perm(w3, w2, 0x07060302u);
            const I16x4 bv1 = __builtin_bit_cast(I16x4, uint64_t(p01_1) | (uint64_t(p23_1) << 32));
            o_acc[dt_base + 1u] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, bv1, o_acc[dt_base + 1u], 0, 0, 0);
        };

        aplicar_mascara_v4(va0, va1, va2, va3);
        mfma_v_dw(0u, va0[0], va1[0], va2[0], va3[0]);
        mfma_v_dw(2u, va0[1], va1[1], va2[1], va3[1]);
        mfma_v_dw(4u, va0[2], va1[2], va2[2], va3[2]);
        mfma_v_dw(6u, va0[3], va1[3], va2[3], va3[3]);
        __builtin_amdgcn_sched_barrier(0);

        va0 = *reinterpret_cast<const U32x4_a8*>(vp0 + 128u);
        va1 = *reinterpret_cast<const U32x4_a8*>(vp0 + 512u + 128u);
        va2 = *reinterpret_cast<const U32x4_a8*>(vp0 + 1024u + 128u);
        va3 = *reinterpret_cast<const U32x4_a8*>(vp0 + 1536u + 128u);
        // Prefetch do próximo bloco KV (merge 2-ponteiros + `paginas_slot` em SGPRs) enquanto `va0..va3` voam em VMEM!
        // `g_slot0..3` e `mask_dual_cur` do bloco atual já foram consumidos acima (`vp0` e `valid_union` preservados).
        tem_bloco_cur = carregar_prox_bloco_par(g_slot0, g_slot1, g_slot2, g_slot3, mask_dual_cur);
        aplicar_mascara_v4(va0, va1, va2, va3);

        mfma_v_dw(8u, va0[0], va1[0], va2[0], va3[0]);
        mfma_v_dw(10u, va0[1], va1[1], va2[1], va3[1]);
        mfma_v_dw(12u, va0[2], va1[2], va2[2], va3[2]);
        mfma_v_dw(14u, va0[3], va1[3], va2[3], va3[3]);
    }

    // 7. Epílogo `U32x4_a8` (256 B/quarter-wave).
    const uint32_t lane_ep = threadIdx.x & 63u;
    const uint32_t grupo_ep = lane_ep >> 4;
    const uint32_t off16_ep = lane_ep & 15u;
    const bool eh_q1 = (grupo_ep >= 2u);
    if (!eh_q1 || tem_q1) {
        const uint32_t q_out = eh_q1 ? q1 : q0;
        const uint32_t h_base = (eh_q1 ? (grupo_ep - 2u) : grupo_ep) * 4u;
        const float4 l_fin4 = *reinterpret_cast<const float4*>(&lds_ml[wave][16u + 4u * grupo_ep]);
        const float l_fin[4] = {l_fin4.x, l_fin4.y, l_fin4.z, l_fin4.w};
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t h_loc = h_base + reg;
            if (h_loc < H_BLK) {
                const float lg = l_fin[reg];
                const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
                uint16_t* dst =
                    attn_out + (uint64_t(q_out) * HQ + uint64_t(h_ini + h_loc)) * 256u + uint64_t(off16_ep) * 8u;
                #pragma unroll
                for (uint32_t half_v = 0u; half_v < 2u; ++half_v) {
                    const uint32_t base_dt = half_v * 8u;
                    const uint32_t w0 = pack2_f32_para_bf16_rne(
                        o_acc[base_dt + 0u][reg] * inv_l, o_acc[base_dt + 1u][reg] * inv_l);
                    const uint32_t w1 = pack2_f32_para_bf16_rne(
                        o_acc[base_dt + 2u][reg] * inv_l, o_acc[base_dt + 3u][reg] * inv_l);
                    const uint32_t w2 = pack2_f32_para_bf16_rne(
                        o_acc[base_dt + 4u][reg] * inv_l, o_acc[base_dt + 5u][reg] * inv_l);
                    const uint32_t w3 = pack2_f32_para_bf16_rne(
                        o_acc[base_dt + 6u][reg] * inv_l, o_acc[base_dt + 7u][reg] * inv_l);
                    *reinterpret_cast<U32x4_a8*>(dst + half_v * 128u) = U32x4_a8{w0, w1, w2, w3};
                }
            }
        }
    }
}

// =================================================================================================
// 4i-c. Atenção Esparsa QSA Split-KV para Sufixos Curtos (`L <= 256`, `HQ in {16, 24}`, Campanha K2)
// =================================================================================================
// Problema resolvido: em sufixos multi-turno de 128k (`L <= 256`), `kernel_qsa_atencao_esparsa_prefill_bf16{_par}`
// lança poucos CTAs de 304 CUs (`459–847 us/camada`). O Split-KV MFMA `16×16×16` particiona `k_top` em
// `NSPLIT in {64, 32, 16, 8, 4, 2}` (`L * NSPLIT <= 512` slices, reutilizando `<= 12 MiB` de scratch) saturando 304 CUs.
// @llmdoc Campanha K2 (Prefill ABI v8): 100% lossless (D-R32-1 com propagação `NaN`/`+Inf`), `<= 128` VGPRs, `0` spill,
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
    static_assert(GQA == 8u || GQA == 12u, "GQA deve ser 8 (Qwen4) ou 12 (Flash-Next)");
    static_assert(NSPLIT == 2u || NSPLIT == 4u || NSPLIT == 8u || NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u,
                  "NSPLIT deve ser 2, 4, 8, 16, 32 ou 64");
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

    I16x4 q_frag[4];
    if (off16 < GQA) {
        const uint16_t* q_row =
            q_rope + (uint64_t(q) * HQ + uint64_t(hkv) * GQA + off16) * 256u + d_wave + uint64_t(grupo) * 8u;
        const uint4 rq0 = *reinterpret_cast<const uint4*>(q_row + 0u);
        const uint4 rq1 = *reinterpret_cast<const uint4*>(q_row + 32u);
        q_frag[0] = u32x2_para_i16x4(rq0.x, rq0.y);
        q_frag[1] = u32x2_para_i16x4(rq0.z, rq0.w);
        q_frag[2] = u32x2_para_i16x4(rq1.x, rq1.y);
        q_frag[3] = u32x2_para_i16x4(rq1.z, rq1.w);
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) q_frag[i] = I16x4{0, 0, 0, 0};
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
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[0], u32x2_para_i16x4(ka_cur.x, ka_cur.y), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[1], u32x2_para_i16x4(ka_cur.z, ka_cur.w), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[2], u32x2_para_i16x4(kb_cur.x, kb_cur.y), s_acc, 0, 0, 0);
            s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_frag[3], u32x2_para_i16x4(kb_cur.z, kb_cur.w), s_acc, 0, 0, 0);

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
    static_assert(HQ == 16u || HQ == 24u, "HQ deve ser 16 ou 24");
    static_assert(NSPLIT == 2u || NSPLIT == 4u || NSPLIT == 8u || NSPLIT == 16u || NSPLIT == 32u || NSPLIT == 64u,
                  "NSPLIT deve ser 2, 4, 8, 16, 32 ou 64");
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
// Fase A (v12): calcula `scores[q, g] = sum_{h=0..3} dot_f32(iq[q, h], comp[g]) / sqrt(128)` diretamente
// acumulando as 4 cabeças nos mesmos AccVGPRs (ZERO tensor `[4, L, G]` na HBM3!) e pula blocos
// inteiramente acima da diagonal causal (ZERO escrita morta de `-INFINITY`, pois `kernel_qsa_radix_top512`
// só lê `g < G_efetivo <= (inicio_pos + q + 1) >> 2`!).
// Grid = ((G + 63) / 64, (L + 127) / 128), Block = 256 (4 waves, BM=128 = 2× reuso de `lds_comp`, BN=64).
// LDS = `lds_comp[64][32]` = 16.384 B exatos (swizzle XOR `col ^ (row & 15u)` = 0 conflito de banco nas leituras,
// 4 CTAs/CU = 16 waves/CU -> `+33%` ocupação vs 16.896 B!), loads `U32x4` de `iq_rope` (`2×` menos instruções).
// @llmdoc Mantém 16.384 B LDS (`Occ=4`), 0 spill e 0 `private_seg`. Nota numérica: o carregamento `U32x4`
//         em `b*32 + grupo*8 + {0..3}/{4..7}` altera a ordem associativa das somas FP32 das MFMAs em relação
//         à v11 (não é bit-exato e pode diferir em cancelamento próximo a zero; validado em silício na MI300X
//         com `32/32` tokens greedy idênticos em Qwen4 64k e Flash-Next 64k/128k).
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

    // Carrega `comp[g_base..+63, 0..127]` em rajada (4 loads `uint4` em voo antes da escrita em LDS -> 1 `vmcnt(0)` em vez de 4!).
    __shared__ uint64_t lds_comp[64][32];
    {
        uint4 raw_c[4];
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = (it << 8) + tid;
            const uint32_t row_g = idx >> 4;
            const uint32_t vec_d = idx & 15u;
            const uint32_t g_glob = g_base + row_g;
            raw_c[it] = (g_glob < G)
                            ? *reinterpret_cast<const uint4*>(comp_all + uint64_t(g_glob) * 128u + uint64_t(vec_d) * 8u)
                            : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = (it << 8) + tid;
            const uint32_t row_g = idx >> 4;
            const uint32_t vec_d = idx & 15u;
            const uint32_t swz = row_g & 15u;
            const uint32_t c0 = (vec_d * 2u + 0u) ^ swz;
            const uint32_t c1 = (vec_d * 2u + 1u) ^ swz;
            lds_comp[row_g][c0] = uint64_t(raw_c[it].x) | (uint64_t(raw_c[it].y) << 32);
            lds_comp[row_g][c1] = uint64_t(raw_c[it].z) | (uint64_t(raw_c[it].w) << 32);
        }
    }
    __syncthreads();

    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0..3
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    const uint32_t q0_m0 = q_blk_base + (wave << 4);
    if (q0_m0 >= L) return;
    const uint32_t q0_m1 = q0_m0 + 64u;
    const bool tem_m1 = (q0_m1 < L);
    const uint32_t q_lane0 = q0_m0 + off16;
    const uint32_t q_lane1 = q0_m1 + off16;
    const bool ok0 = (q_lane0 < L);
    const bool ok1 = tem_m1 && (q_lane1 < L);

    F32x4 acc0[4];
    F32x4 acc1[4];
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
        acc0[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        acc1[tn] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    auto u32x4_lo_i16x4 = [](const U32x4& v) -> I16x4 {
        const uint64_t lo = uint64_t(v[0]) | (uint64_t(v[1]) << 32);
        return __builtin_bit_cast(I16x4, lo);
    };
    auto u32x4_hi_i16x4 = [](const U32x4& v) -> I16x4 {
        const uint64_t hi = uint64_t(v[2]) | (uint64_t(v[3]) << 32);
        return __builtin_bit_cast(I16x4, hi);
    };

    const uint16_t* iq_base0 = ok0 ? (iq_rope + uint64_t(q_lane0) * 512u + uint64_t(grupo) * 8u) : nullptr;
    const uint16_t* iq_base1 = ok1 ? (iq_rope + uint64_t(q_lane1) * 512u + uint64_t(grupo) * 8u) : nullptr;

    // 4 blocos de K=32 (D=128): dispara pares de cabeças `(h=0,1)` e `(h=2,3)` em rajada (4× `global_load_dwordx4` em voo,
    // ZERO `if (tem_m1)` no laço MFMA -> elimina cópias `v_mov_b64` de PHI e 24+ `s_waitcnt vmcnt(0)` seriais!).
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t col_lo = ((b << 3) + (grupo << 1)) ^ off16;
        const uint32_t col_hi = col_lo ^ 1u;
        I16x4 b_lo[4];
        I16x4 b_hi[4];
        #pragma unroll
        for (uint32_t tn = 0u; tn < 4u; ++tn) {
            const uint32_t r = (tn << 4) + off16;
            b_lo[tn] = __builtin_bit_cast(I16x4, lds_comp[r][col_lo]);
            b_hi[tn] = __builtin_bit_cast(I16x4, lds_comp[r][col_hi]);
        }
        const uint32_t d_blk = b << 5;
        #pragma unroll
        for (uint32_t hp = 0u; hp < 2u; ++hp) {
            const uint32_t h0_off = ((hp << 1) << 7) + d_blk;
            U32x4 r0_a = U32x4{0u, 0u, 0u, 0u};
            U32x4 r0_b = U32x4{0u, 0u, 0u, 0u};
            U32x4 r1_a = U32x4{0u, 0u, 0u, 0u};
            U32x4 r1_b = U32x4{0u, 0u, 0u, 0u};
            if (ok0) {
                r0_a = *reinterpret_cast<const U32x4*>(iq_base0 + h0_off);
                r0_b = *reinterpret_cast<const U32x4*>(iq_base0 + h0_off + 128u);
            }
            if (ok1) {
                r1_a = *reinterpret_cast<const U32x4*>(iq_base1 + h0_off);
                r1_b = *reinterpret_cast<const U32x4*>(iq_base1 + h0_off + 128u);
            }

            const I16x4 a0a_lo = u32x4_lo_i16x4(r0_a);
            const I16x4 a0a_hi = u32x4_hi_i16x4(r0_a);
            const I16x4 a0b_lo = u32x4_lo_i16x4(r0_b);
            const I16x4 a0b_hi = u32x4_hi_i16x4(r0_b);
            const I16x4 a1a_lo = u32x4_lo_i16x4(r1_a);
            const I16x4 a1a_hi = u32x4_hi_i16x4(r1_a);
            const I16x4 a1b_lo = u32x4_lo_i16x4(r1_b);
            const I16x4 a1b_hi = u32x4_hi_i16x4(r1_b);

            #pragma unroll
            for (uint32_t tn = 0u; tn < 4u; ++tn) {
                acc0[tn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0a_lo, b_lo[tn], acc0[tn], 0, 0, 0);
                acc1[tn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1a_lo, b_lo[tn], acc1[tn], 0, 0, 0);
                acc0[tn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0a_hi, b_hi[tn], acc0[tn], 0, 0, 0);
                acc1[tn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1a_hi, b_hi[tn], acc1[tn], 0, 0, 0);
            }
            #pragma unroll
            for (uint32_t tn = 0u; tn < 4u; ++tn) {
                acc0[tn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0b_lo, b_lo[tn], acc0[tn], 0, 0, 0);
                acc1[tn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1b_lo, b_lo[tn], acc1[tn], 0, 0, 0);
                acc0[tn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0b_hi, b_hi[tn], acc0[tn], 0, 0, 0);
                acc1[tn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1b_hi, b_hi[tn], acc1[tn], 0, 0, 0);
            }
        }
    }

    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t q = q0_m0 + (grupo << 2) + reg;
        if (q < L) {
            const uint32_t max_g = (inicio_pos + q + 1u) >> 2;
            const uint32_t g_lim = (max_g < G) ? max_g : G;
            float* dst = scores_out + uint64_t(q) * G;
            #pragma unroll
            for (uint32_t tn = 0u; tn < 4u; ++tn) {
                const uint32_t g = g_base + (tn << 4) + off16;
                if (g < g_lim) {
                    dst[g] = acc0[tn][reg] * INV_SQRT_128;
                }
            }
        }
    }
    if (tem_m1) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t q = q0_m1 + (grupo << 2) + reg;
            if (q < L) {
                const uint32_t max_g = (inicio_pos + q + 1u) >> 2;
                const uint32_t g_lim = (max_g < G) ? max_g : G;
                float* dst = scores_out + uint64_t(q) * G;
                #pragma unroll
                for (uint32_t tn = 0u; tn < 4u; ++tn) {
                    const uint32_t g = g_base + (tn << 4) + off16;
                    if (g < g_lim) {
                        dst[g] = acc1[tn][reg] * INV_SQRT_128;
                    }
                }
            }
        }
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
    // eliminando desbalanceamento de cauda nos 304 CUs com saída 100% bit-exata e determinística!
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
    const bool alinhado16 = ((uintptr_t(row_scores) & 15u) == 0u);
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
    if (alinhado16) {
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
    } else {
        for (uint32_t g = tid; g < G_efetivo; g += 256u) {
            atomicAdd(&hist[float_para_chave_radix_ord(row_scores[g]) >> 21], 1u);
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
            if (alinhado16 && g0 + 7u < G_efetivo) {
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
        if (alinhado16) {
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
        } else {
            for (uint32_t g = tid; g < G_efetivo; g += 256u) {
                const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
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
        if (alinhado16) {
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
        } else {
            for (uint32_t g = tid; g < G_efetivo; g += 256u) {
                const uint32_t k = float_para_chave_radix_ord(row_scores[g]);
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
        if (alinhado16 && g0 + 3u < G_efetivo) {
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

// Prólogo QSA prefill fundido (0 B LDS, 0 spill, serve Flash-Next HQ=24 e Qwen4 HQ=16, texto 1D e M-RoPE 3D):
// Suporta strides arbitrários `stride_qkv >= (2*HQ+4)*256` e `stride_idx_qk >= 640` (ABI v6 zero-copy para projeção
// `qkv + index_qk` fundida sem `.contiguous()`), mantendo ABI v5 100% intacta via `mk_qsa_prefill_norm_rope_scatter_bf16`.
// Grid = (min((L+3)/4, 65536), waves_por_tok), Block = 256 (4 waves = 4 tokens/CTA no mesmo `u = blockIdx.y`).
// `u in [0, HQ)`        : Gemma RMSNorm + RoPE-64 de Q[t, u, 0..255] -> `q_rope_out[t, u, :]`
// `u in [HQ, HQ+2)`     : Gemma RMSNorm + RoPE-64 de K[t, hk, 0..255] -> scatter direto `k_cache[slot_fis, hk, :]`
// `u in [HQ+2, HQ+4)`   : cópia coalescida de V[t, hv, 0..255] -> scatter direto `v_cache[slot_fis, hv, :]`
// `u == HQ+4` (opt)     : cópia coalescida de idx_k[t, 0..127] -> scatter direto `raw_key_cache[slot_fis, :]`
// `u in [HQ+5, HQ+9)`(opt): Gemma RMSNorm + RoPE-64 de idx_q[t, hi, 0..127] -> `iq_rope_out[t, hi, :]`
// @llmdoc Kernel compartilhado pelos exports v5 (contíguo) e v6 (`strided`) sem duplicação de código nem aumento de VGPRs.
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
    const uint32_t u = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t freq = lane & 31u;
    const bool metade_lo = (lane < 32u);
    const uint32_t passo_t = gridDim.x << 2;
    const bool v_alinhado8 = ((stride_qkv & 3u) == 0u) && ((uintptr_t(qkv) & 7u) == 0u) && ((uintptr_t(v_cache) & 7u) == 0u);
    const bool ik_alinhado4 = ((stride_idx_qk & 1u) == 0u) && ((uintptr_t(idx_qk) & 3u) == 0u) && ((uintptr_t(raw_key_cache) & 3u) == 0u);

    for (uint32_t t = (blockIdx.x << 2) + wave; t < L; t += passo_t) {
        if (u < HQ) {
            // Q: Gemma RMSNorm (D=256) + RoPE-64 via shuffle intra-wave64.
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

            const float par_n0 = __shfl_xor(n0_q, 32, 64);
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

            const float par_n0 = __shfl_xor(n0_q, 32, 64);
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

                const float par_n0 = __shfl_xor(n0_q, 32, 64);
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

// Compressão QSA `pool_comp` fundida (0 B LDS, 0 spill, livre de race cross-CTA):
// Para cada grupo completo `g in [g_ini, g_fim)`: média FP32->BF16 dos 4 tokens em `raw_key_cache` +
// Gemma RMSNorm (`w_ik_norm [128]`) + RoPE-64 + scatter direto em `comp_key_cache`.
// 4 waves/CTA = 4 grupos consecutivos (1 página física inteira quando alinhado!).
__global__ __launch_bounds__(256, 4) void kernel_qsa_prefill_pool_comp_bf16(
    const uint16_t* __restrict__ raw_key_cache,
    const uint16_t* __restrict__ w_ik_norm,
    const uint16_t* __restrict__ cos_src,
    const uint16_t* __restrict__ sin_src,
    const int64_t* __restrict__ paginas_slot,
    uint16_t* __restrict__ comp_key_cache,
    uint32_t g_ini,
    uint32_t n_grupos,
    int32_t rope_deslocamento,
    int32_t usar_tabela_direta,
    int64_t pagina_base
) {
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t freq = lane & 31u;
    const bool metade_lo = (lane < 32u);
    const uint32_t passo_g = gridDim.x << 2;

    const float w0 = 1.0f + bf16_para_f32(w_ik_norm[lane]);
    const float w1 = 1.0f + bf16_para_f32(w_ik_norm[lane + 64u]);

    for (uint32_t g_rel = (blockIdx.x << 2) + wave; g_rel < n_grupos; g_rel += passo_g) {
        const uint32_t g = g_ini + g_rel;
        const uint64_t p_log = uint64_t(g) >> 2;
        const uint64_t g_in_pag = uint64_t(g) & 3u;
        const uint64_t p_fis = (paginas_slot != nullptr)
                                   ? uint64_t(paginas_slot[p_log])
                                   : (uint64_t(pagina_base) + p_log);
        const uint64_t raw_slot0 = (p_fis << 4) + (g_in_pag << 2);
        const uint16_t* r0 = raw_key_cache + (raw_slot0 + 0u) * 128u;
        const uint16_t* r1 = raw_key_cache + (raw_slot0 + 1u) * 128u;
        const uint16_t* r2 = raw_key_cache + (raw_slot0 + 2u) * 128u;
        const uint16_t* r3 = raw_key_cache + (raw_slot0 + 3u) * 128u;

        const float m0 = (bf16_para_f32(r0[lane]) + bf16_para_f32(r1[lane]) +
                          bf16_para_f32(r2[lane]) + bf16_para_f32(r3[lane])) * 0.25f;
        const float m1 = (bf16_para_f32(r0[lane + 64u]) + bf16_para_f32(r1[lane + 64u]) +
                          bf16_para_f32(r2[lane + 64u]) + bf16_para_f32(r3[lane + 64u])) * 0.25f;
        const float p0 = bf16_para_f32(f32_para_bf16_rne(m0));
        const float p1 = bf16_para_f32(f32_para_bf16_rne(m1));

        const float sq = reduzir_soma_wave64(fmaf(p0, p0, p1 * p1));
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);

        const float n0_q = bf16_para_f32(f32_para_bf16_rne(p0 * inv * w0));
        const float n1_f = p1 * inv * w1;
        const float par_n0 = __shfl_xor(n0_q, 32, 64);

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
    const bool gate_alinhado = ((stride_gate & 3u) == 0u) && ((uintptr_t(gate_qkv) & 7u) == 0u);

    for (uint32_t t = (blockIdx.x << 2) + wave; t < L; t += passo_t) {
        const uint64_t off_a = (attn_transposto != 0)
                                   ? ((uint64_t(h) * L + t) * 256u)
                                   : ((uint64_t(t) * HQ + h) * 256u);
        const uint2 pa = reinterpret_cast<const uint2*>(attn_in + off_a)[lane];

        const uint16_t* g_row = gate_qkv + uint64_t(t) * stride_gate + uint64_t(h) * 256u;
        uint2 pg;
        if (gate_alinhado) {
            pg = reinterpret_cast<const uint2*>(g_row)[lane];
        } else {
            const uint32_t d0 = lane << 2;
            pg.x = uint32_t(g_row[d0 + 0u]) | (uint32_t(g_row[d0 + 1u]) << 16);
            pg.y = uint32_t(g_row[d0 + 2u]) | (uint32_t(g_row[d0 + 3u]) << 16);
        }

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
// 4l. MoE SHARED PREFILL VETORIZADO (`silu(gate)*up` E `out = bf16(acum_f32 + sigmoid(gate)*down)`)
// =================================================================================================

// Caminho vetorizado `uint4` (8 BF16/thread, 0 B LDS, 0 spill, ZERO `rcpf`).
__global__ __launch_bounds__(256, 4) void kernel_moe_prefill_shared_silu_mul_bf16_vec8(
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
        const uint4 rg = *reinterpret_cast<const uint4*>(base + (c8 << 3));
        const uint4 ru = *reinterpret_cast<const uint4*>(base + inter + (c8 << 3));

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

// Caminho escalar seguro para `sh_gu` não alinhado a 16 B (ex.: fatia Qwen4 `rt_shgu[:, 257:]` com `stride=1281`).
__global__ __launch_bounds__(256, 4) void kernel_moe_prefill_shared_silu_mul_bf16_esc(
    const uint16_t* __restrict__ sh_gu,
    uint16_t* __restrict__ out_bf16,
    uint32_t L,
    uint32_t inter,
    uint32_t stride_gu
) {
    const uint64_t total = uint64_t(L) * inter;
    const uint64_t stride_g = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride_g) {
        const uint32_t row = uint32_t(idx / inter);
        const uint32_t col = uint32_t(idx - uint64_t(row) * inter);
        const uint16_t* base = sh_gu + uint64_t(row) * stride_gu;
        const float g = bf16_para_f32(base[col]);
        const float u = bf16_para_f32(base[inter + col]);
        out_bf16[idx] = f32_para_bf16_rne(silu_exata_f32(g) * u);
    }
}

// Fusão final do MoE Shared (1 CTA/linha -> `sigmoid(gate)` computado 1x por linha, `uint4`+`float4`, 0 B LDS, 0 spill):
// `out_bf16[row, col] = bf16(acum_f32[row, col] + sigmoid(gate_bf16[row, col_gate]) * sh_down_bf16[row, col])`,
// com limpeza opcional `acum_f32[row, col] = 0.0f` na mesma passada para reutilizar o scratch FP32 sem `zero_()`.
__global__ __launch_bounds__(256, 4) void kernel_moe_prefill_shared_gate_accum_bf16_vec8(
    float* __restrict__ acum_f32,
    const uint16_t* __restrict__ sh_down_bf16,
    const uint16_t* __restrict__ gate_bf16,
    uint16_t* __restrict__ out_bf16,
    uint32_t L,
    uint32_t H,
    uint32_t stride_gate,
    uint32_t col_gate,
    int32_t zerar_acum
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t vec_por_linha = H >> 3;
    const float4 zf4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t row = blockIdx.x; row < L; row += gridDim.x) {
        const float g_val = bf16_para_f32(gate_bf16[uint64_t(row) * stride_gate + col_gate]);
        const float sig = sigmoid_exata_f32(g_val);

        float* a_row = acum_f32 + uint64_t(row) * H;
        const uint16_t* d_row = sh_down_bf16 + uint64_t(row) * H;
        uint16_t* o_row = out_bf16 + uint64_t(row) * H;

        for (uint32_t c8 = tid; c8 < vec_por_linha; c8 += 256u) {
            const uint32_t off = c8 << 3;
            const uint4 sd = *reinterpret_cast<const uint4*>(d_row + off);
            const float4 a0 = *reinterpret_cast<const float4*>(a_row + off);
            const float4 a1 = *reinterpret_cast<const float4*>(a_row + off + 4u);

            const uint16_t b0 = f32_para_bf16_rne(fmaf(sig, bf16_para_f32(uint16_t(sd.x)), a0.x));
            const uint16_t b1 = f32_para_bf16_rne(fmaf(sig, bf16_para_f32(uint16_t(sd.x >> 16)), a0.y));
            const uint16_t b2 = f32_para_bf16_rne(fmaf(sig, bf16_para_f32(uint16_t(sd.y)), a0.z));
            const uint16_t b3 = f32_para_bf16_rne(fmaf(sig, bf16_para_f32(uint16_t(sd.y >> 16)), a0.w));
            const uint16_t b4 = f32_para_bf16_rne(fmaf(sig, bf16_para_f32(uint16_t(sd.z)), a1.x));
            const uint16_t b5 = f32_para_bf16_rne(fmaf(sig, bf16_para_f32(uint16_t(sd.z >> 16)), a1.y));
            const uint16_t b6 = f32_para_bf16_rne(fmaf(sig, bf16_para_f32(uint16_t(sd.w)), a1.z));
            const uint16_t b7 = f32_para_bf16_rne(fmaf(sig, bf16_para_f32(uint16_t(sd.w >> 16)), a1.w));

            *reinterpret_cast<uint4*>(o_row + off) = make_uint4(
                uint32_t(b0) | (uint32_t(b1) << 16),
                uint32_t(b2) | (uint32_t(b3) << 16),
                uint32_t(b4) | (uint32_t(b5) << 16),
                uint32_t(b6) | (uint32_t(b7) << 16)
            );
            if (zerar_acum != 0) {
                *reinterpret_cast<float4*>(a_row + off) = zf4;
                *reinterpret_cast<float4*>(a_row + off + 4u) = zf4;
            }
        }
    }
}

// Caminho escalar seguro quando `H` não for múltiplo de 8 ou ponteiros não estiverem alinhados a 16 B.
__global__ __launch_bounds__(256, 4) void kernel_moe_prefill_shared_gate_accum_bf16_esc(
    float* __restrict__ acum_f32,
    const uint16_t* __restrict__ sh_down_bf16,
    const uint16_t* __restrict__ gate_bf16,
    uint16_t* __restrict__ out_bf16,
    uint32_t L,
    uint32_t H,
    uint32_t stride_gate,
    uint32_t col_gate,
    int32_t zerar_acum
) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t row = blockIdx.x; row < L; row += gridDim.x) {
        const float g_val = bf16_para_f32(gate_bf16[uint64_t(row) * stride_gate + col_gate]);
        const float sig = sigmoid_exata_f32(g_val);
        float* a_row = acum_f32 + uint64_t(row) * H;
        const uint16_t* d_row = sh_down_bf16 + uint64_t(row) * H;
        uint16_t* o_row = out_bf16 + uint64_t(row) * H;
        for (uint32_t col = tid; col < H; col += 256u) {
            o_row[col] = f32_para_bf16_rne(fmaf(sig, bf16_para_f32(d_row[col]), a_row[col]));
            if (zerar_acum != 0) {
                a_row[col] = 0.0f;
            }
        }
    }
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
// EXPORTS C PARA `ctypes` EM `runtime/prefill_mi300.py`
// =================================================================================================

extern "C" uint32_t mk_prefill_aux_abi_versao() {
    return 7u;
}

extern "C" int mk_unshuffle_dequant_fnuz_bf16(
    const uint8_t* w_banco,
    const float* s_banco,
    const int64_t* ids_experts,
    uint16_t* out_bf16,
    int B,
    int N,
    int K,
    void* stream_ptr
) {
    if (!w_banco || !s_banco || !ids_experts || !out_bf16 || B <= 0 || N <= 0 || K <= 0 ||
        (N & 127) != 0 || (K & 127) != 0) {
        return -1;
    }
    if (inicializar_lut_fnuz_se_necessario(reinterpret_cast<hipStream_t>(stream_ptr)) != hipSuccess) {
        return -2;
    }
    const uint64_t total_blocos = uint64_t(B) * uint64_t(N) * uint64_t(K >> 4);
    const int threads = 256;
    const uint64_t blocos_ideal = (total_blocos + threads - 1) / threads;
    const int grid = int(blocos_ideal > 2432u ? 2432u : blocos_ideal);
    hipLaunchKernelGGL(
        kernel_unshuffle_dequant_fnuz_bf16,
        dim3(grid), dim3(threads), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        w_banco, s_banco, ids_experts, out_bf16, uint32_t(B), uint32_t(N), uint32_t(K)
    );
    return int(hipGetLastError());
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

extern "C" int mk_moe_quant_a_1x128_fnuz(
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
    const int grid = int(blocos_ideal > 4864u ? 4864u : blocos_ideal);
    hipLaunchKernelGGL(
        kernel_moe_quant_a_1x128_fnuz,
        dim3(grid), dim3(256), 0, stream,
        mixed, mixed_fp8, s_mixed, uint32_t(L), uint32_t(K)
    );
    return int(hipGetLastError());
}

extern "C" int mk_moe_quant_gather_a_1x128_fnuz(
    const uint16_t* x_bf16,
    const int64_t* tok_ord,
    uint8_t* a_ord_fp8,
    float* sa_ord,
    int R,
    int K,
    void* stream_ptr
) {
    if (!x_bf16 || !tok_ord || !a_ord_fp8 || !sa_ord || R <= 0 || K <= 0 || (K & 127) != 0) return -1;
    const uint64_t total_grupos = uint64_t(R) * uint64_t(K >> 7);
    const uint64_t blocos_ideal = (total_grupos + 3u) >> 2;  // 4 waves/CTA
    const int grid = int(blocos_ideal > 4864u ? 4864u : blocos_ideal);
    hipLaunchKernelGGL(
        kernel_moe_quant_gather_a_1x128_fnuz,
        dim3(grid), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        x_bf16, tok_ord, a_ord_fp8, sa_ord, uint32_t(R), uint32_t(K)
    );
    return int(hipGetLastError());
}

// Export ABI v5/v6: constrói tarefas `BM=64` na GPU a partir de `(e_unicos, contagens, inicios)`.
// @llmdoc Valida fail-loud `1 <= n_ativos_fixo <= 512` quando `n_ativos_ptr == nullptr` (e clamp `[0, 512]` em device),
//         garantindo matematicamente que o kernel de 512 threads cobre 100% dos experts sem OOB em `s_blocos[512]`.
extern "C" int mk_moe_construir_tarefas_gpu(
    const int64_t* e_unicos,
    const int64_t* contagens,
    const int64_t* inicios,
    const int32_t* n_ativos_ptr,
    int32_t* tarefas_e,
    int32_t* tarefas_m0,
    int32_t* tarefas_cnt,
    int32_t* n_tarefas_out,
    int n_ativos_fixo,
    void* stream_ptr
) {
    if (!e_unicos || !contagens || !inicios || !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_out) return -1;
    if (!n_ativos_ptr && (n_ativos_fixo <= 0 || n_ativos_fixo > 512)) return -1;
    hipLaunchKernelGGL(
        kernel_moe_construir_tarefas_gpu,
        dim3(1), dim3(512), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        e_unicos, contagens, inicios, n_ativos_ptr,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_out, int32_t(n_ativos_fixo)
    );
    return int(hipGetLastError());
}

// Export ABI v7: roteamento MoE fundido BF16 -> top-K (`int32`) + softmax FP32 + histograma `cnts_out` (`int32`).
// @param proj_gate_bf16 Ponteiro BF16 `[L, stride_logits]` (Flash `E=512, K=10, stride>=512`; Qwen4 `E=256, K=8, stride>=256`).
// @param topk_ids_out Saída `int32` `[L, K]` com os experts vencedores em ordem decrescente (desempate por menor índice).
// @param topk_w_out Saída `float32` `[L, K]` com softmax FP32 exato sobre os `K` logits escolhidos.
// @param cnts_out Saída `int32` `[E]` com contagens por expert (zerada internamente via `hipMemsetAsync`).
// @param L Número de tokens no chunk (`L > 0`).
// @param E Número de experts (`512` ou `256`).
// @param K Número de experts ativos por token (`10` para `E=512`, `8` para `E=256`).
// @param stride_logits Stride em elementos BF16 entre linhas de `proj_gate_bf16` (`>= E`).
// @param stream_ptr Ponteiro de stream HIP (`hipStream_t`).
// @return `0` (`hipSuccess`) ou `-1` (argumentos inválidos) ou código de erro HIP.
// @llmdoc Preserva 100% retrocompatibilidade ABI v5/v6; elimina cast FP32 + `topk` + `softmax` + `bincount` do PyTorch.
extern "C" int mk_moe_prefill_topk_softmax_hist_bf16(
    const uint16_t* proj_gate_bf16,
    int32_t* topk_ids_out,
    float* topk_w_out,
    int32_t* cnts_out,
    int L,
    int E,
    int K,
    int stride_logits,
    void* stream_ptr
) {
    if (!proj_gate_bf16 || !topk_ids_out || !topk_w_out || !cnts_out ||
        L <= 0 || E <= 0 || K <= 0 || stride_logits < E) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const hipError_t err_zero = hipMemsetAsync(cnts_out, 0, size_t(E) * sizeof(int32_t), stream);
    if (err_zero != hipSuccess) return int(err_zero);

    const uint32_t ctas_ideal = (uint32_t(L) + 3u) >> 2;
    const uint32_t gx = (ctas_ideal > 1216u) ? 1216u : ctas_ideal;
    if (E == 512 && K == 10) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_moe_prefill_topk_softmax_hist_bf16<512u, 10u>),
            dim3(gx), dim3(256), 0, stream,
            proj_gate_bf16, topk_ids_out, topk_w_out, cnts_out, uint32_t(L), uint32_t(stride_logits)
        );
        return int(hipGetLastError());
    }
    if (E == 256 && K == 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_moe_prefill_topk_softmax_hist_bf16<256u, 8u>),
            dim3(gx), dim3(256), 0, stream,
            proj_gate_bf16, topk_ids_out, topk_w_out, cnts_out, uint32_t(L), uint32_t(stride_logits)
        );
        return int(hipGetLastError());
    }
    return -1;
}

// Export ABI v7: mapeia `ordem_e` (`int64[R]`) e `flat_w` (`float32[R]`) para `tok_ord_out` (`int64[R]`) e `w_ord_out` (`float32[R]`).
// @param ordem_e Índices de permutação `[R]` (`int64`) produzidos por `torch.argsort`.
// @param flat_w Pesos softmax `[R]` (`float32`) achatados de `topk_w [L, K]`.
// @param tok_ord_out Saída `[R]` (`int64`) com `ordem_e[r] // K`.
// @param w_ord_out Saída `[R]` (`float32`) com `flat_w[ordem_e[r]]`.
// @param R Total de pares `(token, expert)` (`L * K > 0`).
// @param K Número de experts por token (`K > 0`; fast-path especializado para `10` e `8`).
// @param stream_ptr Ponteiro de stream HIP (`hipStream_t`).
// @return `0` (`hipSuccess`) ou `-1` (argumento inválido).
// @llmdoc Substitui `torch.div(ordem_e, K, rounding_mode="floor")` + `flat_w[ordem_e]` em 1 kernel coalescido 0 B LDS.
extern "C" int mk_moe_prefill_mapear_ordem_fp32(
    const int64_t* ordem_e,
    const float* flat_w,
    int64_t* tok_ord_out,
    float* w_ord_out,
    int R,
    int K,
    void* stream_ptr
) {
    if (!ordem_e || !flat_w || !tok_ord_out || !w_ord_out || R <= 0 || K <= 0) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint32_t ctas_ideal = (uint32_t(R) + 255u) >> 8;
    const uint32_t gx = (ctas_ideal > 2432u) ? 2432u : ctas_ideal;
    if (K == 10) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_moe_prefill_mapear_ordem_fp32<10u>),
            dim3(gx), dim3(256), 0, stream,
            ordem_e, flat_w, tok_ord_out, w_ord_out, uint32_t(R), 10u
        );
    } else if (K == 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_moe_prefill_mapear_ordem_fp32<8u>),
            dim3(gx), dim3(256), 0, stream,
            ordem_e, flat_w, tok_ord_out, w_ord_out, uint32_t(R), 8u
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_moe_prefill_mapear_ordem_fp32<0u>),
            dim3(gx), dim3(256), 0, stream,
            ordem_e, flat_w, tok_ord_out, w_ord_out, uint32_t(R), uint32_t(K)
        );
    }
    return int(hipGetLastError());
}

// Export ABI v7: constrói tarefas `BM=64` direto do histograma `cnts_E` (`int32[E]`), fundindo `cumsum - cnts`.
// @param cnts_E Histograma `[E]` (`int32`) produzido por `mk_moe_prefill_topk_softmax_hist_bf16`.
// @param tarefas_e Saída `[cap_blk]` (`int32`) com ID do expert de cada bloco `BM=64`.
// @param tarefas_m0 Saída `[cap_blk]` (`int32`) com deslocamento inicial ordenado `m0`.
// @param tarefas_cnt Saída `[cap_blk]` (`int32`) com contagem de linhas válidas (`1..64`).
// @param n_tarefas_out Saída `[1]` (`int32`) com quantidade total de tarefas geradas.
// @param E Número de experts (`1 <= E <= 512`).
// @param stream_ptr Ponteiro de stream HIP (`hipStream_t`).
// @return `0` (`hipSuccess`) ou `-1` (argumento inválido).
// @llmdoc Elimina `torch.cumsum(cnts) - cnts` e o vetor constante `e_ids` no roteamento MoE de prefill ABI v7.
extern "C" int mk_moe_construir_tarefas_hist_i32_gpu(
    const int32_t* cnts_E,
    int32_t* tarefas_e,
    int32_t* tarefas_m0,
    int32_t* tarefas_cnt,
    int32_t* n_tarefas_out,
    int E,
    void* stream_ptr
) {
    if (!cnts_E || !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_out || E <= 0 || E > 512) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_moe_construir_tarefas_hist_i32_gpu,
        dim3(1), dim3(512), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        cnts_E, tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_out, uint32_t(E)
    );
    return int(hipGetLastError());
}

extern "C" int mk_moe_grouped_gate_up_silu_quant_fp8_mfma(
    const uint8_t* a_ord_fp8,
    const float* sa_ord,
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
    if (!a_ord_fp8 || !sa_ord || !w13_banco || !s13_banco || !tarefas_e || !tarefas_m0 ||
        !tarefas_cnt || !n_tarefas_ptr || !inter_fp8 || !s_inter || max_blocos <= 0) {
        return -1;
    }
    if (!alinhado_8b(a_ord_fp8) || !alinhado_16b(w13_banco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_moe_grouped_gate_up_silu_quant_fp8_mfma<2560u, 640u>),
        dim3(5u, uint32_t(max_blocos)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        a_ord_fp8, sa_ord, w13_banco, s13_banco,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr,
        inter_fp8, s_inter
    );
    return int(hipGetLastError());
}

extern "C" int mk_moe_grouped_gate_up_silu_quant_fp8_mfma_q4(
    const uint8_t* a_ord_fp8,
    const float* sa_ord,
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
    if (!a_ord_fp8 || !sa_ord || !w13_banco || !s13_banco || !tarefas_e || !tarefas_m0 ||
        !tarefas_cnt || !n_tarefas_ptr || !inter_fp8 || !s_inter || max_blocos <= 0) {
        return -1;
    }
    if (!alinhado_8b(a_ord_fp8) || !alinhado_16b(w13_banco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_moe_grouped_gate_up_silu_quant_fp8_mfma<2048u, 512u>),
        dim3(4u, uint32_t(max_blocos)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        a_ord_fp8, sa_ord, w13_banco, s13_banco,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr,
        inter_fp8, s_inter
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

extern "C" int mk_moe_grouped_down_scatter_fp8_mfma(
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
    float* saida_acc,
    int max_blocos,
    void* stream_ptr
) {
    if (!inter_fp8 || !s_inter || !w2_banco || !s2_banco || !tok_ord || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr || !saida_acc || max_blocos <= 0) {
        return -1;
    }
    if (!alinhado_8b(inter_fp8) || !alinhado_16b(w2_banco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_moe_grouped_down_scatter_fp8_mfma<2560u, 640u>),
        dim3(20u, uint32_t(max_blocos)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        inter_fp8, s_inter, w2_banco, s2_banco, tok_ord, w_ord,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, saida_acc
    );
    return int(hipGetLastError());
}

extern "C" int mk_moe_grouped_down_scatter_fp8_mfma_q4(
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
    float* saida_acc,
    int max_blocos,
    void* stream_ptr
) {
    if (!inter_fp8 || !s_inter || !w2_banco || !s2_banco || !tok_ord || !w_ord ||
        !tarefas_e || !tarefas_m0 || !tarefas_cnt || !n_tarefas_ptr || !saida_acc || max_blocos <= 0) {
        return -1;
    }
    if (!alinhado_8b(inter_fp8) || !alinhado_16b(w2_banco)) return -3;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_moe_grouped_down_scatter_fp8_mfma<2048u, 512u>),
        dim3(16u, uint32_t(max_blocos)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        inter_fp8, s_inter, w2_banco, s2_banco, tok_ord, w_ord,
        tarefas_e, tarefas_m0, tarefas_cnt, n_tarefas_ptr, saida_acc
    );
    return int(hipGetLastError());
}

extern "C" int mk_gdn_wy_interchunk_mfma_f32(
    const float* w_all,
    const float* u_all,
    const float* q_dec_all,
    const float* k_dec_all,
    const float* attn_intra_all,
    const float* decay_fim_all,
    float* estado_S,
    float* out_all,
    int num_chunks,
    int H,
    int CS,
    void* stream_ptr
) {
    if (!w_all || !u_all || !q_dec_all || !k_dec_all || !attn_intra_all || !decay_fim_all ||
        !estado_S || !out_all || num_chunks <= 0 || H <= 0 || CS <= 0 || CS > 64) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_gdn_wy_interchunk_mfma_f32,
        dim3(uint32_t(H), 8u), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        w_all, u_all, q_dec_all, k_dec_all, attn_intra_all, decay_fim_all,
        estado_S, out_all, uint32_t(num_chunks), uint32_t(H), uint32_t(CS)
    );
    return int(hipGetLastError());
}

extern "C" int mk_gdn_wy_inv64_f32(
    const float* A_all,
    float* T_inv_all,
    int N,
    int CS,
    void* stream_ptr
) {
    if (!A_all || !T_inv_all || N <= 0 || CS <= 0 || CS > 64) return -1;
    hipLaunchKernelGGL(
        kernel_gdn_wy_inv64_f32,
        dim3(uint32_t(N)), dim3(64), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        A_all, T_inv_all, uint32_t(N), uint32_t(CS)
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
    if (CS == 64) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_wy_interchunk_bf16_mfma<true>),
            dim3(8u, uint32_t(H)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            w_all, u_all, q_dec_all, k_dec_all, attn_intra_all, decay_fim_all,
            estado_S, out_lhd_bf16, uint32_t(num_chunks), uint32_t(H), 64u, uint32_t(L)
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_wy_interchunk_bf16_mfma<false>),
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
    if (alinhado_16b(qkvzba) && alinhado_16b(conv_out)) {
        const uint32_t gy = (uint32_t(L) + 63u) >> 6;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_conv1d_silu_bf16_vec8<48u, 10240u, 16480u, 3u>),
            dim3(10u, gy), dim3(128), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            qkvzba, hist_in, w_conv, conv_out, hist_out, uint32_t(L)
        );
    } else {
        const uint32_t gy = (uint32_t(L) + 255u) >> 8;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_conv1d_silu_bf16<48u, 10240u, 16480u, 3u>),
            dim3(40u, gy), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            qkvzba, hist_in, w_conv, conv_out, hist_out, uint32_t(L)
        );
    }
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
    if (alinhado_16b(qkvzba) && alinhado_16b(conv_out)) {
        const uint32_t gy = (uint32_t(L) + 63u) >> 6;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_conv1d_silu_bf16_vec8<32u, 8192u, 12352u, 2u>),
            dim3(8u, gy), dim3(128), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            qkvzba, hist_in, w_conv, conv_out, hist_out, uint32_t(L)
        );
    } else {
        const uint32_t gy = (uint32_t(L) + 255u) >> 8;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_gdn_conv1d_silu_bf16<32u, 8192u, 12352u, 2u>),
            dim3(32u, gy), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            qkvzba, hist_in, w_conv, conv_out, hist_out, uint32_t(L)
        );
    }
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

/**
 * Executa hash n-gram + gather híbrido `0-ULP` (HBM3 + cauda RAM zero-copy) da tabela PLE de 160 colunas no prefill.
 *
 * @param ids_ext IDs estendidos `int64 [L + 2]`.
 * @param tabela_ple_hbm3_dev Prefixo FP8 residente em HBM3 `[linhas_hbm3, 160]` (`nullptr` permitido se `linhas_hbm3 == 0`).
 * @param tabela_ple_host_cauda_dev Cauda FP8 em RAM zero-copy `[total_linhas - linhas_hbm3, 160]` (`nullptr` se `100%` HBM3).
 * @param lut_bf16 LUT BF16 `[256]`.
 * @param mult_i64,sizes_i64,offs_i64 Metadados de hash PLE.
 * @param emb_out_bf16 Saída BF16 `[L, 2560]`.
 * @param total_linhas Total de linhas físicas da tabela PLE (`320.001.536`).
 * @param linhas_hbm3 Quantidade de linhas iniciais `[0, linhas_hbm3)` em HBM3.
 * @param L Quantidade de tokens no chunk.
 * @param stream_ptr Stream HIP ativa.
 * @return `0` em sucesso, `-1` em argumentos inválidos ou código `hipError_t`.
 * @llmdoc Export opcional retrocompatível com ABI v5..v7 de `prefill.so`; `0-ULP` bit-idêntico ao gather puro RAM.
 */
extern "C" int mk_ple_hash_gather_hibrido_dequant_bf16(
    const int64_t* ids_ext,
    const uint8_t* tabela_ple_hbm3_dev,
    const uint8_t* tabela_ple_host_cauda_dev,
    const uint16_t* lut_bf16,
    const int64_t* mult_i64,
    const int64_t* sizes_i64,
    const int64_t* offs_i64,
    uint16_t* emb_out_bf16,
    uint64_t total_linhas,
    uint64_t linhas_hbm3,
    int L,
    void* stream_ptr
) {
    if (!ids_ext || !lut_bf16 || !mult_i64 || !sizes_i64 || !offs_i64 || !emb_out_bf16 ||
        total_linhas == 0ULL || linhas_hbm3 > total_linhas ||
        (linhas_hbm3 > 0ULL && !tabela_ple_hbm3_dev) ||
        (linhas_hbm3 < total_linhas && !tabela_ple_host_cauda_dev) ||
        L <= 0) {
        return -1;
    }
    const uint64_t total_wh = uint64_t(L) * 16u;
    const uint32_t gx = uint32_t((total_wh + 3u) >> 2);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(kernel_ple_hash_gather_hibrido_dequant_bf16<160u>),
        dim3(gx), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        ids_ext, tabela_ple_hbm3_dev, tabela_ple_host_cauda_dev,
        lut_bf16, mult_i64, sizes_i64, offs_i64, emb_out_bf16,
        total_linhas, linhas_hbm3, uint32_t(L)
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

extern "C" int mk_gdn_passo_t_bf16_q4(
    const uint16_t* conv_out,
    const uint16_t* qkvzba,
    const uint16_t* a_log_bf16,
    const uint16_t* dt_bias_bf16,
    const uint16_t* w_norm_bf16,
    float* estado_S,
    float* s_snaps_opt,
    uint16_t* gated_out_bf16,
    int L,
    void* stream_ptr
) {
    if (!conv_out || !qkvzba || !a_log_bf16 || !dt_bias_bf16 || !w_norm_bf16 ||
        !estado_S || !gated_out_bf16 || L <= 0) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_gdn_passo_t_bf16_q4,
        dim3(32u), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        conv_out, qkvzba, a_log_bf16, dt_bias_bf16, w_norm_bf16,
        estado_S, s_snaps_opt, gated_out_bf16, uint32_t(L)
    );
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
        const uint32_t grid_q = (uint32_t(L) + 3u) >> 2;  // 4 waves = 4 queries/CTA (vencedor comprovado em silício HQ=24)
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_qsa_atencao_esparsa_prefill_bf16<12u>),
            dim3(grid_q, 2u), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            q_rope, k_cache, v_cache, paginas_slot, top_g, attn_out,
            uint32_t(L), uint32_t(inicio_pos), uint32_t(fim_pos), uint32_t(k_top), pagina_base
        );
        return int(hipGetLastError());
    }
    if (HQ == 16) {
        const uint32_t grid_q_par = (uint32_t(L) + 7u) >> 3;  // 4 waves × 2 queries = 8 queries por CTA
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(kernel_qsa_atencao_esparsa_prefill_bf16_par<8u>),
            dim3(grid_q_par, 2u), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            q_rope, k_cache, v_cache, paginas_slot, top_g, attn_out,
            uint32_t(L), uint32_t(inicio_pos), uint32_t(fim_pos), uint32_t(k_top), pagina_base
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

// Export ABI v6 com strides explícitos em elementos BF16 por token (`stride_qkv >= (2*HQ+4)*256`,
// `stride_idx_qk >= 640` quando `idx_qk != nullptr`, ou `stride_idx_qk >= 0` quando `idx_qk == nullptr`).
// @param qkv Ponteiro BF16 para `[L, stride_qkv]` contendo `gate|Q|K|V` nos primeiros `(2*HQ+4)*256` elementos de cada linha.
// @param idx_qk Ponteiro BF16 opcional para `[L, stride_idx_qk]` contendo `idx_q|idx_k` nos primeiros `640` elementos de cada linha.
// @param stride_qkv Passo de linha de `qkv` em elementos BF16 (ex.: `13952` na projeção fundida Flash-Next).
// @param stride_idx_qk Passo de linha de `idx_qk` em elementos BF16 (ex.: `13952` na projeção fundida Flash-Next; `0` permitido quando `idx_qk == nullptr`).
// @return `0` (`hipSuccess`) ou código negativo `-1` (argumento/stride inválido) / erro HIP.
// @llmdoc Permite consumir a saída fundida `F.linear(mixed, W_qkv_idx)` 100% zero-copy sem `.contiguous()`.
extern "C" int mk_qsa_prefill_norm_rope_scatter_strided_bf16(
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
    int stride_qkv,
    int stride_idx_qk,
    void* stream_ptr
) {
    if (!qkv || !w_q_norm || !w_k_norm || !cos_chunk || !sin_chunk || !q_rope_out || !k_cache || !v_cache ||
        L <= 0 || HQ <= 0 || inicio_pos < 0) {
        return -1;
    }
    const int64_t d_qkv = (int64_t(2) * int64_t(HQ) + 4LL) * 256LL;
    constexpr int64_t d_idx_qk = 640LL;
    if (int64_t(stride_qkv) < d_qkv || stride_idx_qk < 0 || (idx_qk != nullptr && int64_t(stride_idx_qk) < d_idx_qk)) {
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
        uint32_t(stride_qkv), uint32_t(stride_idx_qk)
    );
    return int(hipGetLastError());
}

// Export ABI v5 preservado 100% intacto (delega ao mesmo kernel com strides contíguos padrão).
// @llmdoc Retrocompatibilidade estrita com chamadores ABI v5 sem duplicar código nem elevar VGPRs.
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
    if (HQ <= 0) {
        return -1;
    }
    const int stride_qkv_padrao = (2 * HQ + 4) * 256;
    return mk_qsa_prefill_norm_rope_scatter_strided_bf16(
        qkv, w_q_norm, w_k_norm, cos_chunk, sin_chunk, paginas_slot,
        q_rope_out, k_cache, v_cache, idx_qk, w_iq_norm, raw_key_cache, iq_rope_out,
        L, HQ, inicio_pos, pagina_base, stride_qkv_padrao, 640, stream_ptr
    );
}

extern "C" int mk_qsa_prefill_pool_comp_bf16(
    const uint16_t* raw_key_cache,
    const uint16_t* w_ik_norm,
    const uint16_t* cos_src,
    const uint16_t* sin_src,
    const int64_t* paginas_slot,
    uint16_t* comp_key_cache,
    int g_ini,
    int g_fim,
    int rope_deslocamento,
    int usar_tabela_direta,
    int64_t pagina_base,
    void* stream_ptr
) {
    if (!raw_key_cache || !w_ik_norm || !cos_src || !sin_src || !comp_key_cache || g_ini < 0 || g_fim < g_ini) {
        return -1;
    }
    if (g_fim == g_ini) {
        return 0;
    }
    const uint32_t n_grupos = uint32_t(g_fim - g_ini);
    const uint32_t grid_g_ideal = (n_grupos + 3u) >> 2;
    const uint32_t grid_g = (grid_g_ideal > 65536u) ? 65536u : grid_g_ideal;
    hipLaunchKernelGGL(
        kernel_qsa_prefill_pool_comp_bf16,
        dim3(grid_g), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
        raw_key_cache, w_ik_norm, cos_src, sin_src, paginas_slot, comp_key_cache,
        uint32_t(g_ini), n_grupos, int32_t(rope_deslocamento), int32_t(usar_tabela_direta), pagina_base
    );
    return int(hipGetLastError());
}

// Compressão QSA `pool_comp` em prefill lendo tokens anteriores (`p_m < inicio_pos`) do buffer circular de cauda
// por slot `raw_key_cache [n_slots_fis, 64, 128]` e tokens do chunk atual (`p_m >= inicio_pos`) diretamente de `idx_qk`.
// @llmdoc Elimina 100% do pool paginado `raw_key_cache` (`-3,25 a -5,50 GiB` HBM3 e `-10,81%` Tier-2 RAM) com paridade `0-ULP`.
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
    const uint32_t wave = threadIdx.x >> 6;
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
        const float par_n0 = __shfl_xor(n0_q, 32, 64);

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
// @llmdoc Exige ponteiros `attn_in` e `out_bf16` alinhados a 8 bytes (`-3` fail-loud), preservando fallback escalar de `gate_qkv`.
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
    if (!alinhado_8b(attn_in) || !alinhado_8b(out_bf16)) return -3;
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
    const bool alinhado16 =
        ((uintptr_t(sh_gu) & 15u) == 0u) && ((uintptr_t(out_bf16) & 15u) == 0u) &&
        ((inter & 7) == 0) && ((stride_gu & 7) == 0);
    if (alinhado16) {
        const uint64_t total_vecs = uint64_t(L) * uint64_t(inter >> 3);
        const uint64_t blocos_ideal = (total_vecs + 255u) >> 8;
        const uint32_t grid = (blocos_ideal > 65536u) ? 65536u : uint32_t(blocos_ideal);
        hipLaunchKernelGGL(
            kernel_moe_prefill_shared_silu_mul_bf16_vec8,
            dim3(grid), dim3(256), 0, stream,
            sh_gu, out_bf16, uint32_t(L), uint32_t(inter), uint32_t(stride_gu)
        );
    } else {
        const uint64_t total = uint64_t(L) * uint64_t(inter);
        const uint64_t blocos_ideal = (total + 255u) >> 8;
        const uint32_t grid = (blocos_ideal > 65536u) ? 65536u : uint32_t(blocos_ideal);
        hipLaunchKernelGGL(
            kernel_moe_prefill_shared_silu_mul_bf16_esc,
            dim3(grid), dim3(256), 0, stream,
            sh_gu, out_bf16, uint32_t(L), uint32_t(inter), uint32_t(stride_gu)
        );
    }
    return int(hipGetLastError());
}

extern "C" int mk_moe_prefill_shared_gate_accum_bf16(
    float* acum_f32,
    const uint16_t* sh_down_bf16,
    const uint16_t* gate_bf16,
    uint16_t* out_bf16,
    int L,
    int H,
    int stride_gate,
    int col_gate,
    int zerar_acum,
    void* stream_ptr
) {
    if (!acum_f32 || !sh_down_bf16 || !gate_bf16 || !out_bf16 ||
        L <= 0 || H <= 0 || stride_gate <= 0 || col_gate < 0 || col_gate >= stride_gate) {
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint32_t grid = (uint32_t(L) > 65536u) ? 65536u : uint32_t(L);
    const bool alinhado16 =
        ((uintptr_t(acum_f32) & 15u) == 0u) && ((uintptr_t(sh_down_bf16) & 15u) == 0u) &&
        ((uintptr_t(out_bf16) & 15u) == 0u) && ((H & 7) == 0);
    if (alinhado16) {
        hipLaunchKernelGGL(
            kernel_moe_prefill_shared_gate_accum_bf16_vec8,
            dim3(grid), dim3(256), 0, stream,
            acum_f32, sh_down_bf16, gate_bf16, out_bf16,
            uint32_t(L), uint32_t(H), uint32_t(stride_gate), uint32_t(col_gate), int32_t(zerar_acum)
        );
    } else {
        hipLaunchKernelGGL(
            kernel_moe_prefill_shared_gate_accum_bf16_esc,
            dim3(grid), dim3(256), 0, stream,
            acum_f32, sh_down_bf16, gate_bf16, out_bf16,
            uint32_t(L), uint32_t(H), uint32_t(stride_gate), uint32_t(col_gate), int32_t(zerar_acum)
        );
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
// 5. PROMPT / SUFFIX LOOKUP O(1) EM CPU (`lookup_sufixo_mi300.h`) PARA ESPECULAÇÃO SEM PERDA
// =================================================================================================

extern "C" void* mk_lookup_criar() {
    try {
        return new megakernel::mi300::spec::IndiceLookupSufixo();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void mk_lookup_destruir(void* handle) {
    try {
        delete static_cast<megakernel::mi300::spec::IndiceLookupSufixo*>(handle);
    } catch (...) {
    }
}

extern "C" void mk_lookup_limpar(void* handle) {
    try {
        if (handle) static_cast<megakernel::mi300::spec::IndiceLookupSufixo*>(handle)->limpar();
    } catch (...) {
    }
}

extern "C" void mk_lookup_adicionar_lote(void* handle, const int32_t* tokens, int n) {
    try {
        if (!handle || !tokens || n <= 0) return;
        auto* idx = static_cast<megakernel::mi300::spec::IndiceLookupSufixo*>(handle);
        idx->adicionar_bloco(tokens, size_t(n));
    } catch (...) {
    }
}

extern "C" int mk_lookup_truncar_se_prefixo(void* handle, const int32_t* esperado, int limite) {
    try {
        if (!handle || limite < 0) return 0;
        if (limite > 0 && !esperado) return 0;
        auto* idx = static_cast<megakernel::mi300::spec::IndiceLookupSufixo*>(handle);
        return idx->truncar_se_prefixo(esperado, size_t(limite)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

extern "C" int mk_lookup_clonar_ate(const void* src_handle, void* dst_handle, const int32_t* esperado, int limite) {
    try {
        if (!src_handle || !dst_handle || limite < 0) return 0;
        if (limite > 0 && !esperado) return 0;
        const auto* src = static_cast<const megakernel::mi300::spec::IndiceLookupSufixo*>(src_handle);
        auto* dst = static_cast<megakernel::mi300::spec::IndiceLookupSufixo*>(dst_handle);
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
        auto* idx = static_cast<megakernel::mi300::spec::IndiceLookupSufixo*>(handle);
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
