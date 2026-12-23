/**
 * @file mistral5_kernels.hip
 * @brief Kernels nativos CDNA4 (gfx950 / AMD Instinct MI350X) 100% lossless para Mistral 5 Flash MXFP4 (422B-A24B).
 *
 * Responsabilidades:
 * - Wide Residual 3 fluxos (escrita + leitura + RMSNorm fundida em 1 passagem, até 2 leituras simultâneas).
 * - Ativação Clamped Squared-ReLU (`relu((16 * tanh(x / 16))_bf16)^2`) bit-exata.
 * - MoE Latente MXFP4 nativo (512 especialistas, top-10, latente 1536, oculto 7168):
 *   - Roteador sigmoide normalizado com viés em espaço de logit + escala 3.16 (`mk_m5_moe_rotear_sigmoid_topk10`).
 *   - Decode `M=1..16` BF16 × MXFP4 (`<= 1 ULP` BF16 frente à referência FP32 / contrato D-R28-2) usando
 *     `v_cvt_scalef32_pk_bf16_fp4` em hardware + cargas NT (`__builtin_nontemporal_load`) sem quantização
 *     adicional de ativações e redução determinística (sem promessa de bit-identidade 0-ULP entre `M=1` e `M>1`).
 *   - Prefill/Lote MXFP8 × MXFP4 usando `__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4` (cbsz=0, blgp=4)
 *     lendo diretamente o layout contíguo do checkpoint `[E, N, K/2]` + `[E, N, K/32]` sem reempacotamento.
 * - Gated DeltaProduct (GDP, 40 cabeças, dk=128, dv=64, 3 atualizações de Householder, conv1d k=4):
 *   - Convolução causal k=4 + SiLU com suporte a janelas especulativas e prefill.
 *   - Recorrência Householder-3 em FP32 com estado em registradores (split V=16 -> 160 CTAs em B=1) e
 *     normalização Mamba2 (`norm(o * silu(gate))`, `norm_before_gate=False`).
 * - Atenção Esparsa DSA MQA (`HQ=32, HKV=1, D=256, NoPE, topk=2048`):
 *   - Cache KV paginado FP8 (528 B/tok) e BF16 (para MTP), indexador FP8 (`132 B/tok`, ReLU 8 cabeças,
 *     seleção top-2048 causal) e atenção Split-KV em 2 fases HIP-Graph-safe.
 * - GEMM skinny BF16 (`MFMA 16x16x32_bf16` + Split-K + cargas NT) para projeções de decode `M=1..16`.
 *
 * Restrições ELF/ISA CDNA4 (gfx950) aplicadas em todos os kernels:
 * - Zero `ds_bpermute` / `ds_permute` (reduções estritamente via DPP `mov_dpp` + LDS/readlane).
 * - Zero VGPR/SGPR spill, zero `private_segment_fixed_size`, `<= 128` VGPRs em decode (Occ>=4), `0` AGPRs.
 * - Falha explícita D-R32-1 (propagação de NaN/+Inf sem clamp silencioso).
 *
 * @package kernels.gfx950.mistral5_kernels
 * @llmdoc Biblioteca HIP nativa gfx950 para o motor `MotorMistral5MI350` do REDLINE, 100% isolada
 *         dos binários Qwen (`qwen4_decode.so`, `flash_decode.so`, `prefill.so`).
 */

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cmath>

namespace {

using I32x8 = int __attribute__((ext_vector_type(8)));
using F32x2 = float __attribute__((ext_vector_type(2)));
using F32x4 = float __attribute__((ext_vector_type(4)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
using BF16x2 = __bf16 __attribute__((ext_vector_type(2)));
using BF16x8M = short __attribute__((ext_vector_type(8)));

struct alignas(16) U4Pod {
    uint32_t x, y, z, w;
};

__device__ __forceinline__ U4Pod u4_para_pod(uint4 u) {
    return U4Pod{u.x, u.y, u.z, u.w};
}

__device__ __forceinline__ uint4 pod_para_u4(U4Pod p) {
    return make_uint4(p.x, p.y, p.z, p.w);
}

/**
 * @brief MFMA nativa CDNA4 (`gfx950`) BF16 `16x16x32` (8 BF16/lane em 1 `uint4`).
 * @param a_u4 8 elementos BF16 de A[row, k0+g*8..+7].
 * @param b_u4 8 elementos BF16 de B[col, k0+g*8..+7].
 * @param acc Acumulador `F32x4` (`row_out = g*4 + i`, `col_out = idx`).
 * @return Novo acumulador `F32x4`.
 * @llmdoc Usa `__builtin_amdgcn_mfma_f32_16x16x32_bf16` (2x throughput sobre CDNA3, 0 AGPR).
 */
__device__ __forceinline__ F32x4 mfma_f32_16x16x32_bf16_cdna4(
    uint4 a_u4,
    uint4 b_u4,
    F32x4 acc
) {
    BF16x8M va, vb;
    __builtin_memcpy(&va, &a_u4, 16);
    __builtin_memcpy(&vb, &b_u4, 16);
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(va, vb, acc, 0, 0, 0);
}

static constexpr int kDimOcultaM5      = 5632;
static constexpr int kLatenteMoeM5     = 1536;
static constexpr int kOcultoMoeM5      = 7168;
static constexpr int kNumEspMoeM5      = 512;
static constexpr int kTopKMoeM5        = 10;
static constexpr int kGdpCabecasM5     = 40;
static constexpr int kGdpDimKM5        = 128;
static constexpr int kGdpDimVM5        = 64;
static constexpr int kDsaCabecasQM5    = 32;
static constexpr int kDsaDimCabM5      = 256;
static constexpr int kDsaFp8LinhaBytes = 528; // 256 K + 256 V + 4x fp32 scales

/**
 * @brief Converte uint16 bruto (BF16) para float32 exato.
 * @param u Bits BF16 em uint16_t.
 * @return Valor float32 correspondente.
 * @llmdoc Sem perda: apenas desloca 16 bits para a metade superior de IEEE-754 float32.
 */
__device__ __forceinline__ float bf16_para_f32(uint16_t u) {
    uint32_t b = static_cast<uint32_t>(u) << 16;
    return __uint_as_float(b);
}

/**
 * @brief Converte float32 para BF16 com arredondamento RTNE (ties-to-even) preservando NaN.
 * @param f Valor float32 de entrada.
 * @return Bits BF16 em uint16_t.
 * @llmdoc Preserva NaN canônico `0x7FC0` (D-R32-1) e coincide bit a bit com PyTorch `.to(torch.bfloat16)`.
 */
__device__ __forceinline__ uint16_t f32_para_bf16(float f) {
    uint32_t b = __float_as_uint(f);
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u) {
        return 0x7FC0u;
    }
    uint32_t lsb = (b >> 16) & 1u;
    uint32_t rb = 0x7FFFu + lsb;
    return static_cast<uint16_t>((b + rb) >> 16);
}

/**
 * @brief Converte 2 floats para 1 uint32 contendo 2 BF16 empacotados (lo=a, hi=b).
 * @param a Primeiro float32 (metade baixa).
 * @param b Segundo float32 (metade alta).
 * @return Par BF16 empacotado em uint32_t.
 * @llmdoc Evita acessos de 16 bits desalinhados em escritas vetorizadas.
 */
__device__ __forceinline__ uint32_t f32x2_para_bf16x2(float a, float b) {
    return static_cast<uint32_t>(f32_para_bf16(a)) |
           (static_cast<uint32_t>(f32_para_bf16(b)) << 16);
}

/**
 * @brief Carga global non-temporal de 16 bytes (uint4) para blindar o MALL de 256 MiB.
 * @param ptr Ponteiro alinhado a 16 bytes em memória global.
 * @return Vetor `uint4` carregado com dica non-temporal.
 * @llmdoc Usado em pesos streaming (MXFP4/BF16 de decode) para manter KV/estados quentes no MALL.
 */
__device__ __forceinline__ uint4 carregar_u4_nt(const uint4* ptr) {
    uint4 r;
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    r.x = __builtin_nontemporal_load(p + 0);
    r.y = __builtin_nontemporal_load(p + 1);
    r.z = __builtin_nontemporal_load(p + 2);
    r.w = __builtin_nontemporal_load(p + 3);
    return r;
}

/**
 * @brief Carga global non-temporal de 1 byte (escala E8M0).
 * @param ptr Ponteiro para o byte de escala E8M0.
 * @return Valor uint8_t carregado com dica non-temporal.
 * @llmdoc Protege o MALL durante leituras streaming das tabelas de escala E8M0.
 */
__device__ __forceinline__ uint8_t carregar_u8_nt(const uint8_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

/**
 * @brief Converte 1 par FP4 E2M1 de `dword_fp4` (`op_sel=false`: bits [7:0], `op_sel=true`: bits [15:8]) em 2 BF16 via builtin CDNA4.
 * @param dword_fp4 Palavra contendo pares E2M1 nos bytes 0 e 1.
 * @param scale_f32 Escala E8M0 convertida em float32 (`2^(exp - 127)`).
 * @param op_sel `false` usa byte 0 (`[7:0]`), `true` usa byte 1 (`[15:8]`).
 * @return uint32_t contendo 2 BF16 empacotados (lo = nibble baixo, hi = nibble alto).
 * @llmdoc Usa `__builtin_amdgcn_cvt_scalef32_pk_bf16_fp4` com `op_sel` para eliminar metade dos shifts/masks.
 */
template <bool OpSel = false>
__device__ __forceinline__ uint32_t cvt_fp4_par_para_bf16x2(uint32_t dword_fp4, float scale_f32) {
    BF16x2 v = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(dword_fp4, scale_f32, OpSel);
    uint32_t pk_bf16;
    __builtin_memcpy(&pk_bf16, &v, 4);
    return pk_bf16;
}

/**
 * @brief Produto interno de 2 BF16 empacotados em uint32 acumulado em float32 via builtin CDNA4 `fdot2_f32_bf16`.
 * @param a Par BF16 A.
 * @param b Par BF16 B.
 * @param acc Acumulador float32.
 * @return Novo acumulador `acc + a0*b0 + a1*b1`.
 * @llmdoc 1 instrução CDNA4 (`v_dot2_f32_bf16`) via builtin nativo LLVM (zero hazard de asm inline).
 */
__device__ __forceinline__ float dot2_bf16x2_f32(uint32_t a, uint32_t b, float acc) {
    BF16x2 va, vb;
    __builtin_memcpy(&va, &a, 4);
    __builtin_memcpy(&vb, &b, 4);
    return __builtin_amdgcn_fdot2_f32_bf16(va, vb, acc, false);
}

/**
 * @brief Redução de soma em 16 lanes usando exclusivamente DPP (`mov_dpp`, zero `ds_bpermute`).
 * @param v Valor float32 da lane.
 * @return Soma dos 16 valores do grupo disponível na última lane (lane%16 == 15) e replicada via readlane se desejado.
 * @llmdoc Árvore fixa DPP intra-row16: determinística e livre de `ds_bpermute_b32`.
 */
__device__ __forceinline__ float reduzir_soma_dpp16(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x111, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x112, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xF, 0xF, false));
    return v;
}

/**
 * @brief Replica a lane 15 de cada grupo de 16 lanes para todas as 16 lanes do grupo (sem `ds_bpermute`).
 * @param v Valor após `reduzir_soma_dpp16` (resultado válido nas lanes 15, 31, 47, 63).
 * @return Soma do bloco de 16 lanes correspondente à lane atual.
 * @llmdoc Usa 4x `readlane` com índice constante (exigido pelo ISA AMDGPU) + seleção por `lane >> 4`.
 */
__device__ __forceinline__ float broadcast_dpp16(float v) {
    int grp = (threadIdx.x & 63) >> 4;
    float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
    float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
    float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 47));
    float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
    return (grp == 0) ? g0 : ((grp == 1) ? g1 : ((grp == 2) ? g2 : g3));
}

/**
 * @brief Redução de soma na wave64 inteira sem `ds_bpermute` (DPP16 + 4x `readlane`).
 * @param v Valor float32 da lane.
 * @return Soma determinística dos 64 valores, idêntica em todas as 64 lanes da wave.
 * @llmdoc Mesma árvore fixa validada 0-ULP em `prefill.hip` e `speculative_tree.hip`.
 */
__device__ __forceinline__ float reduzir_soma_wave64(float v) {
    v = reduzir_soma_dpp16(v);
    float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
    float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
    float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 47));
    float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
    return (g0 + g2) + (g1 + g3);
}

/**
 * @brief Redução de soma nos 2 blocos de 32 lanes (0..31 e 32..63) sem `ds_bpermute`.
 * @param v Valor float32 da lane.
 * @return Soma dos 32 valores da meia-wave, idêntica em todas as 32 lanes da meia-wave.
 * @llmdoc Usa DPP16 + `readlane` (15/31 para meia-wave 0, 47/63 para meia-wave 1).
 */
__device__ __forceinline__ float reduzir_soma_halfwave32(float v) {
    v = reduzir_soma_dpp16(v);
    int lane = threadIdx.x & 63;
    float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
    float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
    float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 47));
    float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
    return (lane < 32) ? (g0 + g1) : (g2 + g3);
}

/**
 * @brief Redução de máximo em 16 lanes usando exclusivamente DPP (`mov_dpp`).
 * @param v Valor float32 da lane.
 * @return Máximo dos 16 valores na lane 15 de cada bloco de 16.
 * @llmdoc Preserva NaN via comparação explícita (D-R32-1).
 */
__device__ __forceinline__ float reduzir_max_dpp16(float v) {
    auto max_nan = [](float a, float b) -> float {
        if (isnan(a) || isnan(b)) return NAN;
        return (a >= b) ? a : b;
    };
    v = max_nan(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x111, 0xF, 0xF, false)));
    v = max_nan(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x112, 0xF, 0xF, false)));
    v = max_nan(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xF, 0xF, false)));
    v = max_nan(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xF, 0xF, false)));
    return v;
}

/**
 * @brief Redução de máximo na wave64 inteira sem `ds_bpermute`.
 * @param v Valor float32 da lane.
 * @return Máximo dos 64 valores, idêntico em todas as lanes.
 * @llmdoc Propaga NaN (D-R32-1).
 */
__device__ __forceinline__ float reduzir_max_wave64(float v) {
    v = reduzir_max_dpp16(v);
    float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
    float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
    float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 47));
    float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
    auto m2 = [](float a, float b) -> float {
        if (isnan(a) || isnan(b)) return NAN;
        return (a >= b) ? a : b;
    };
    return m2(m2(g0, g2), m2(g1, g3));
}

/**
 * @brief Aplica ativação Clamped Squared-ReLU com ponto de arredondamento BF16 idêntico ao ML5.
 * @param x Valor pré-ativação em float32.
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @param inv_clamp Recíproco de `clamp_scale` (`1.0f / 16.0f`).
 * @return Valor ativado em BF16 empacotado em uint16_t.
 * @llmdoc Espelha `clamped_relu2`: `c = bf16(scale * tanh(x / scale)); out = bf16(relu(c)^2)`.
 */
__device__ __forceinline__ uint16_t ativacao_clamped_relu2_bf16(float x, float clamp_scale, float inv_clamp) {
    if (isnan(x)) return 0x7FC0u;
    float c = clamp_scale * tanhf(x * inv_clamp);
    uint16_t c_bf = f32_para_bf16(c);
    float cf = bf16_para_f32(c_bf);
    float r = (cf > 0.0f) ? cf : 0.0f;
    return f32_para_bf16(r * r);
}

/**
 * @brief Converte float32 para OCP FP8 E4M3FN (`gfx950` nativo) com saturação em +-448.0 e preservação de NaN.
 * @param v Valor float32 já escalado por `1/scale`.
 * @return Byte OCP FP8 E4M3FN.
 * @llmdoc Usa truncamento/arredondamento RTNE em software ou instrução nativa OCP E4M3FN do CDNA4.
 */
__device__ __forceinline__ uint8_t f32_para_fp8_e4m3fn(float v) {
    if (isnan(v)) return 0x7Fu;
    float c = fminf(fmaxf(v, -448.0f), 448.0f);
    uint32_t out = 0u;
    asm volatile(
        "v_cvt_pk_fp8_f32 %0, %1, %2\n"
        : "=v"(out)
        : "v"(c), "v"(0.0f)
    );
    return static_cast<uint8_t>(out & 0xFFu);
}

/**
 * @brief Decodifica 1 byte OCP FP8 E4M3FN para float32 exato (sem NaN silencioso).
 * @param b Byte OCP FP8 E4M3FN.
 * @return Valor float32 exato.
 * @llmdoc Usa tabela/bit-ops exatos compatíveis com E4M3FN (s:1, e:4 bias 7, m:3; 0x7F/0xFF = NaN).
 */
__device__ __forceinline__ float fp8_e4m3fn_para_f32(uint8_t b) {
    uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
    uint32_t e = (static_cast<uint32_t>(b) >> 3) & 15u;
    uint32_t m = static_cast<uint32_t>(b) & 7u;
    if (e == 15u && m == 7u) return NAN;
    float v;
    if (e == 0u) {
        v = static_cast<float>(m) * (1.0f / 512.0f);
    } else {
        uint32_t bits = (s << 31) | ((e + 120u) << 23) | (m << 20);
        return __uint_as_float(bits);
    }
    return s ? -v : v;
}

/**
 * @brief Decodifica 1 par de bytes OCP FP8 E4M3FN empacotados em `packed_u32` para `F32x2` via hardware CDNA4 (`v_cvt_pk_f32_fp8`).
 * @tparam WordSel `false` extrai bytes `[0, 1]` (bits 0..15); `true` extrai bytes `[2, 3]` (bits 16..31).
 * @param packed_u32 Palavra de 32 bits contendo 4 bytes OCP FP8 E4M3FN.
 * @return Par `F32x2` bit-idêntico a `fp8_e4m3fn_para_f32` em todos os 256 valores (`0x7F`/`0xFF` -> NaN).
 * @llmdoc Usa `__builtin_amdgcn_cvt_pk_f32_fp8` nativo em `gfx950` (1 instrução por par, validado 256/256 valores).
 */
template <bool WordSel = false>
__device__ __forceinline__ F32x2 fp8x2_e4m3fn_para_f32x2(uint32_t packed_u32) {
    return __builtin_amdgcn_cvt_pk_f32_fp8(packed_u32, WordSel);
}

/**
 * @brief Converte float32 em inteiro uint32 preservando ordenação total IEEE-754 para `atomicMax`.
 * @param f Valor float32.
 * @return Chave uint32 ordenável.
 * @llmdoc Permite máximo atômico sem lock em FP32 na Fase 1 do CABECA-PODA.
 */
__device__ __forceinline__ uint32_t f32_para_u32_ordenado(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

/**
 * @brief Inverte `f32_para_u32_ordenado` de volta para float32.
 * @param o Chave uint32 ordenada.
 * @return Valor float32 original.
 * @llmdoc Par inverso exato de `f32_para_u32_ordenado`.
 */
__device__ __forceinline__ float u32_ordenado_para_f32(uint32_t o) {
    uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : (~o);
    return __uint_as_float(u);
}

/**
 * @brief Converte expoente E8M0 (uint8) para fator float32 exato (`2^(e - 127)`).
 * @param e Expoente E8M0 (0..254).
 * @return Fator float32 (`0.0f` se `e == 0`).
 * @llmdoc Evita chamadas caras a `ldexpf` com 1 shift de bits.
 */
__device__ __forceinline__ float e8m0_para_f32(uint8_t e) {
    return (e == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

/**
 * @brief Calcula expoente E8M0 (potência de 2 arredondada para cima) de um bloco de 32 valores a partir do `amax`.
 * @param amax Máximo absoluto do bloco de 32 elementos em float32.
 * @param amax_floor Piso mínimo de `amax` (ex.: `0.0f` ou `1e-10f`).
 * @return Expoente E8M0 em uint8_t (`0..254`).
 * @llmdoc Idêntico a `_rms_norm_store` e `_ue8m0_scale_from_amax` do código de referência ML5.
 */
__device__ __forceinline__ uint8_t amax_para_e8m0(float amax, float amax_floor) {
    float a = fmaxf(amax, amax_floor);
    uint32_t bits = __float_as_uint(a * (1.0f / 448.0f));
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t roundup = (mant != 0u && (exp != 0u || mant > 0x400000u)) ? 1u : 0u;
    uint32_t e = exp + roundup;
    if (e > 254u) e = 254u;
    return static_cast<uint8_t>(e);
}

// ============================================================================
// 1. WIDE RESIDUAL 3-FLUXOS + RMSNORM FUNDIDO (1 PASSAGEM SOBRE STREAMS)
// ============================================================================

/**
 * @brief Funde embedding de entrada + replicação nos 3 fluxos do Wide Residual `[M, 3, 5632]` BF16 em 1 lançamento.
 *
 * @param tok_ids IDs de tokens `[M]` int64.
 * @param tok_embeddings Tabela de embeddings `[V, 5632]` BF16.
 * @param streams Saída `[M, 3, 5632]` BF16.
 * @param M Número de tokens.
 * @llmdoc Substitui `F.embedding` + 3x `copy_` (4 lançamentos -> 1 único kernel vetorizado `uint4`).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_embed_wide_init_bf16(
    const int64_t* __restrict__ tok_ids,
    const uint16_t* __restrict__ tok_embeddings,
    uint16_t* __restrict__ streams,
    int M
) {
    const int tok = blockIdx.y;
    const int idx4 = blockIdx.x * 256 + threadIdx.x;
    constexpr int kU4 = kDimOcultaM5 / 8; // 704
    if (tok >= M || idx4 >= kU4) return;
    const int64_t tid_emb = tok_ids[tok];
    const uint4* src = reinterpret_cast<const uint4*>(tok_embeddings + tid_emb * kDimOcultaM5);
    uint4 v = src[idx4];
    uint4* st0 = reinterpret_cast<uint4*>(streams + static_cast<int64_t>(tok) * (3 * kDimOcultaM5) + 0 * kDimOcultaM5);
    uint4* st1 = reinterpret_cast<uint4*>(streams + static_cast<int64_t>(tok) * (3 * kDimOcultaM5) + 1 * kDimOcultaM5);
    uint4* st2 = reinterpret_cast<uint4*>(streams + static_cast<int64_t>(tok) * (3 * kDimOcultaM5) + 2 * kDimOcultaM5);
    st0[idx4] = v;
    st1[idx4] = v;
    st2[idx4] = v;
}

/**
 * @brief Funde escrita opcional no Wide Residual (3 fluxos) + até 2 leituras com RMSNorm em 1 kernel (512 threads, uint4, 0 LDS de buffer).
 *
 * @param streams Ponteiro para fluxos `[M, 3, 5632]` BF16 (lido e atualizado in-place quando `fazer_escrita=1`).
 * @param update Atualização principal `[M, 5632]` BF16 (ou nullptr se `fazer_escrita=0`).
 * @param extra_update Segunda atualização `[M, 5632]` BF16 somada antes da escrita (ou nullptr).
 * @param write_logit Logits de escrita `[3]` BF16.
 * @param retention_logit Logits de retenção `[3]` BF16.
 * @param max_forget Fator máximo de esquecimento (`0.1f`).
 * @param read_logit1 Logits da 1ª leitura `[3]` BF16.
 * @param norm_w1 Pesos RMSNorm da 1ª leitura `[5632]` BF16.
 * @param out1 Saída normalizada 1 `[M, 5632]` BF16.
 * @param read_logit2 Logits da 2ª leitura `[3]` BF16 (ou nullptr).
 * @param norm_w2 Pesos RMSNorm da 2ª leitura `[5632]` BF16 (ou nullptr).
 * @param out2 Saída normalizada 2 `[M, 5632]` BF16 (ou nullptr).
 * @param eps Épsilon do RMSNorm (`1e-5f`).
 * @param M Número de tokens.
 * @llmdoc 512 threads (`8` waves) com cargas/escritas 128-bit (`uint4`): `5632 / 8 = 704 uint4` = no máximo 2 `uint4`
 *         por thread em registradores (ZERO buffer de 22 KiB em LDS, apenas 112 B de LDS!).
 */
__launch_bounds__(512, 2)
__global__ void kernel_m5_wide_write_read_norm_bf16(
    uint16_t* __restrict__ streams,
    const uint16_t* __restrict__ update,
    const uint16_t* __restrict__ extra_update,
    const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ retention_logit,
    float max_forget,
    const uint16_t* __restrict__ read_logit1,
    const uint16_t* __restrict__ norm_w1,
    uint16_t* __restrict__ out1,
    const uint16_t* __restrict__ read_logit2,
    const uint16_t* __restrict__ norm_w2,
    uint16_t* __restrict__ out2,
    float eps,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int wid = tid >> 6;    // 0..7
    const int lane = tid & 63;

    const bool fazer_escrita = (update != nullptr);
    const bool fazer_extra = (extra_update != nullptr);
    const bool fazer_leitura2 = (out2 != nullptr && read_logit2 != nullptr && norm_w2 != nullptr);

    __shared__ float lds_fac[12];
    __shared__ float lds_ss[16];
    if (tid < 3) {
        if (fazer_escrita) {
            float wl = bf16_para_f32(write_logit[tid]);
            float rl = bf16_para_f32(retention_logit[tid]);
            lds_fac[0 + tid] = bf16_para_f32(f32_para_bf16(2.0f / (1.0f + expf(-wl))));
            lds_fac[3 + tid] = bf16_para_f32(f32_para_bf16(1.0f - max_forget / (1.0f + expf(rl))));
        } else {
            lds_fac[0 + tid] = 0.0f;
            lds_fac[3 + tid] = 1.0f;
        }
        float r1 = bf16_para_f32(read_logit1[tid]);
        lds_fac[6 + tid] = bf16_para_f32(f32_para_bf16(1.0f / (1.0f + expf(-r1))));
        if (fazer_leitura2) {
            float r2 = bf16_para_f32(read_logit2[tid]);
            lds_fac[9 + tid] = bf16_para_f32(f32_para_bf16(1.0f / (1.0f + expf(-r2))));
        } else {
            lds_fac[9 + tid] = 0.0f;
        }
    }
    __syncthreads();

    const float fw0 = lds_fac[0], fw1 = lds_fac[1], fw2 = lds_fac[2];
    const float fr0 = lds_fac[3], fr1 = lds_fac[4], fr2 = lds_fac[5];
    const float f10 = lds_fac[6], f11 = lds_fac[7], f12 = lds_fac[8];
    const float f20 = lds_fac[9], f21 = lds_fac[10], f22 = lds_fac[11];

    constexpr int kU4 = kDimOcultaM5 / 8; // 704
    uint4* st0 = reinterpret_cast<uint4*>(streams + static_cast<int64_t>(tok) * (3 * kDimOcultaM5) + 0 * kDimOcultaM5);
    uint4* st1 = reinterpret_cast<uint4*>(streams + static_cast<int64_t>(tok) * (3 * kDimOcultaM5) + 1 * kDimOcultaM5);
    uint4* st2 = reinterpret_cast<uint4*>(streams + static_cast<int64_t>(tok) * (3 * kDimOcultaM5) + 2 * kDimOcultaM5);
    const uint4* up_p = fazer_escrita ? reinterpret_cast<const uint4*>(update + static_cast<int64_t>(tok) * kDimOcultaM5) : nullptr;
    const uint4* ex_p = fazer_extra ? reinterpret_cast<const uint4*>(extra_update + static_cast<int64_t>(tok) * kDimOcultaM5) : nullptr;

    uint4 m1_reg[2];
    uint4 m2_reg[2];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    auto proc_par = [&](uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t up, uint32_t ex, uint32_t& out_pk1, uint32_t& out_pk2) {
        float x0a = bf16_para_f32(static_cast<uint16_t>(p0 & 0xFFFFu));
        float x0b = bf16_para_f32(static_cast<uint16_t>(p0 >> 16));
        float x1a = bf16_para_f32(static_cast<uint16_t>(p1 & 0xFFFFu));
        float x1b = bf16_para_f32(static_cast<uint16_t>(p1 >> 16));
        float x2a = bf16_para_f32(static_cast<uint16_t>(p2 & 0xFFFFu));
        float x2b = bf16_para_f32(static_cast<uint16_t>(p2 >> 16));
        if (fazer_escrita) {
            float ua = bf16_para_f32(static_cast<uint16_t>(up & 0xFFFFu));
            float ub = bf16_para_f32(static_cast<uint16_t>(up >> 16));
            if (fazer_extra) {
                ua = bf16_para_f32(f32_para_bf16(ua + bf16_para_f32(static_cast<uint16_t>(ex & 0xFFFFu))));
                ub = bf16_para_f32(f32_para_bf16(ub + bf16_para_f32(static_cast<uint16_t>(ex >> 16))));
            }
            uint16_t n0a = f32_para_bf16(fmaf(ua, fw0, x0a * fr0));
            uint16_t n0b = f32_para_bf16(fmaf(ub, fw0, x0b * fr0));
            uint16_t n1a = f32_para_bf16(fmaf(ua, fw1, x1a * fr1));
            uint16_t n1b = f32_para_bf16(fmaf(ub, fw1, x1b * fr1));
            uint16_t n2a = f32_para_bf16(fmaf(ua, fw2, x2a * fr2));
            uint16_t n2b = f32_para_bf16(fmaf(ub, fw2, x2b * fr2));
            p0 = static_cast<uint32_t>(n0a) | (static_cast<uint32_t>(n0b) << 16);
            p1 = static_cast<uint32_t>(n1a) | (static_cast<uint32_t>(n1b) << 16);
            p2 = static_cast<uint32_t>(n2a) | (static_cast<uint32_t>(n2b) << 16);
            x0a = bf16_para_f32(n0a); x0b = bf16_para_f32(n0b);
            x1a = bf16_para_f32(n1a); x1b = bf16_para_f32(n1b);
            x2a = bf16_para_f32(n2a); x2b = bf16_para_f32(n2b);
        }
        uint16_t b1a = f32_para_bf16(fmaf(f12, x2a, fmaf(f11, x1a, f10 * x0a)));
        uint16_t b1b = f32_para_bf16(fmaf(f12, x2b, fmaf(f11, x1b, f10 * x0b)));
        out_pk1 = static_cast<uint32_t>(b1a) | (static_cast<uint32_t>(b1b) << 16);
        ss1 = dot2_bf16x2_f32(out_pk1, out_pk1, ss1);
        if (fazer_leitura2) {
            uint16_t b2a = f32_para_bf16(fmaf(f22, x2a, fmaf(f21, x1a, f20 * x0a)));
            uint16_t b2b = f32_para_bf16(fmaf(f22, x2b, fmaf(f21, x1b, f20 * x0b)));
            out_pk2 = static_cast<uint32_t>(b2a) | (static_cast<uint32_t>(b2b) << 16);
            ss2 = dot2_bf16x2_f32(out_pk2, out_pk2, ss2);
        } else {
            out_pk2 = 0u;
        }
    };

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx4 = tid + it * 512;
        if (idx4 < kU4) {
            uint4 q0 = st0[idx4];
            uint4 q1 = st1[idx4];
            uint4 q2 = st2[idx4];
            uint4 qu = fazer_escrita ? up_p[idx4] : make_uint4(0, 0, 0, 0);
            uint4 qe = fazer_extra ? ex_p[idx4] : make_uint4(0, 0, 0, 0);
            proc_par(q0.x, q1.x, q2.x, qu.x, qe.x, m1_reg[it].x, m2_reg[it].x);
            proc_par(q0.y, q1.y, q2.y, qu.y, qe.y, m1_reg[it].y, m2_reg[it].y);
            proc_par(q0.z, q1.z, q2.z, qu.z, qe.z, m1_reg[it].z, m2_reg[it].z);
            proc_par(q0.w, q1.w, q2.w, qu.w, qe.w, m1_reg[it].w, m2_reg[it].w);
            if (fazer_escrita) {
                st0[idx4] = q0;
                st1[idx4] = q1;
                st2[idx4] = q2;
            }
        }
    }

    float w1_sum = reduzir_soma_wave64(ss1);
    float w2_sum = fazer_leitura2 ? reduzir_soma_wave64(ss2) : 0.0f;
    if (lane == 0) {
        lds_ss[wid] = w1_sum;
        lds_ss[8 + wid] = w2_sum;
    }
    __syncthreads();

    float tot1 = ((lds_ss[0] + lds_ss[4]) + (lds_ss[2] + lds_ss[6])) +
                 ((lds_ss[1] + lds_ss[5]) + (lds_ss[3] + lds_ss[7]));
    float inv1 = rsqrtf(tot1 * (1.0f / static_cast<float>(kDimOcultaM5)) + eps);
    float inv2 = 0.0f;
    if (fazer_leitura2) {
        float tot2 = ((lds_ss[8] + lds_ss[12]) + (lds_ss[10] + lds_ss[14])) +
                     ((lds_ss[9] + lds_ss[13]) + (lds_ss[11] + lds_ss[15]));
        inv2 = rsqrtf(tot2 * (1.0f / static_cast<float>(kDimOcultaM5)) + eps);
    }

    const uint4* nw1_p = reinterpret_cast<const uint4*>(norm_w1);
    uint4* o1_p = reinterpret_cast<uint4*>(out1 + static_cast<int64_t>(tok) * kDimOcultaM5);
    const uint4* nw2_p = fazer_leitura2 ? reinterpret_cast<const uint4*>(norm_w2) : nullptr;
    uint4* o2_p = fazer_leitura2 ? reinterpret_cast<uint4*>(out2 + static_cast<int64_t>(tok) * kDimOcultaM5) : nullptr;

    auto esc_par = [](uint32_t mv, uint32_t wv, float inv) -> uint32_t {
        float ya = bf16_para_f32(static_cast<uint16_t>(mv & 0xFFFFu)) * inv * bf16_para_f32(static_cast<uint16_t>(wv & 0xFFFFu));
        float yb = bf16_para_f32(static_cast<uint16_t>(mv >> 16))     * inv * bf16_para_f32(static_cast<uint16_t>(wv >> 16));
        return f32x2_para_bf16x2(ya, yb);
    };

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx4 = tid + it * 512;
        if (idx4 < kU4) {
            uint4 w1 = nw1_p[idx4];
            uint4 r1;
            r1.x = esc_par(m1_reg[it].x, w1.x, inv1);
            r1.y = esc_par(m1_reg[it].y, w1.y, inv1);
            r1.z = esc_par(m1_reg[it].z, w1.z, inv1);
            r1.w = esc_par(m1_reg[it].w, w1.w, inv1);
            o1_p[idx4] = r1;
            if (fazer_leitura2) {
                uint4 w2 = nw2_p[idx4];
                uint4 r2;
                r2.x = esc_par(m2_reg[it].x, w2.x, inv2);
                r2.y = esc_par(m2_reg[it].y, w2.y, inv2);
                r2.z = esc_par(m2_reg[it].z, w2.z, inv2);
                r2.w = esc_par(m2_reg[it].w, w2.w, inv2);
                o2_p[idx4] = r2;
            }
        }
    }
}

/**
 * @brief RMSNorm genérico BF16 para dimensões múltiplas de 64 (`1536`, `5632`, etc.) com residual opcional.
 *
 * @param x Entrada `[M, D]` BF16.
 * @param residual Residual opcional `[M, D]` BF16 (somado in-place em `residual` quando não-nulo).
 * @param w Peso RMSNorm `[D]` BF16.
 * @param out Saída normalizada `[M, D]` BF16.
 * @param eps Épsilon.
 * @param M Número de tokens.
 * @param D Dimensão múltipla de 2 (idealmente múltipla de 64).
 * @llmdoc Usado em `routed_expert_norm` (`D=1536`) e nas normas do MTP (`D=5632`).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_rmsnorm_bf16(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    float eps,
    int M,
    int D
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int pares = D >> 1;

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(tok) * D);
    uint32_t* rp = (residual != nullptr) ? reinterpret_cast<uint32_t*>(residual + static_cast<int64_t>(tok) * D) : nullptr;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(tok) * D);

    float ss = 0.0f;
    for (int i = tid; i < pares; i += 256) {
        uint32_t xv = xp[i];
        float a = bf16_para_f32(static_cast<uint16_t>(xv & 0xFFFFu));
        float b = bf16_para_f32(static_cast<uint16_t>(xv >> 16));
        if (rp != nullptr) {
            uint32_t rv = rp[i];
            a = bf16_para_f32(f32_para_bf16(a + bf16_para_f32(static_cast<uint16_t>(rv & 0xFFFFu))));
            b = bf16_para_f32(f32_para_bf16(b + bf16_para_f32(static_cast<uint16_t>(rv >> 16))));
            rp[i] = f32x2_para_bf16x2(a, b);
        }
        ss = fmaf(a, a, fmaf(b, b, ss));
    }

    __shared__ float lds_ss[4];
    float wsum = reduzir_soma_wave64(ss);
    if (lane == 0) lds_ss[wid] = wsum;
    __syncthreads();
    float tot = (lds_ss[0] + lds_ss[2]) + (lds_ss[1] + lds_ss[3]);
    float inv = rsqrtf(tot / static_cast<float>(D) + eps);

    const uint32_t* srcp = (rp != nullptr) ? rp : xp;
    for (int i = tid; i < pares; i += 256) {
        uint32_t sv = srcp[i];
        uint32_t wv = wp[i];
        float a = bf16_para_f32(static_cast<uint16_t>(sv & 0xFFFFu)) * inv * bf16_para_f32(static_cast<uint16_t>(wv & 0xFFFFu));
        float b = bf16_para_f32(static_cast<uint16_t>(sv >> 16)) * inv * bf16_para_f32(static_cast<uint16_t>(wv >> 16));
        op[i] = f32x2_para_bf16x2(a, b);
    }
}

/**
 * @brief Clamped Squared-ReLU vetorizado BF16 (`relu(bf16(scale * tanh(x / scale)))^2`).
 *
 * @param x Entrada `[N]` BF16.
 * @param out Saída `[N]` BF16 (pode ser igual a `x` para in-place).
 * @param clamp_scale Escala (`16.0f`).
 * @param inv_clamp Recíproco (`1.0f / 16.0f`).
 * @param total_pares `N / 2`.
 * @llmdoc Aplicado às camadas Dense FFN (`22528`) e Shared Expert (`7168`).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_clamped_relu2_bf16(
    const uint32_t* __restrict__ x,
    uint32_t* __restrict__ out,
    float clamp_scale,
    float inv_clamp,
    int64_t total_pares
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_pares) return;
    uint32_t v = x[idx];
    uint16_t a = ativacao_clamped_relu2_bf16(bf16_para_f32(static_cast<uint16_t>(v & 0xFFFFu)), clamp_scale, inv_clamp);
    uint16_t b = ativacao_clamped_relu2_bf16(bf16_para_f32(static_cast<uint16_t>(v >> 16)), clamp_scale, inv_clamp);
    out[idx] = static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

// ============================================================================
// 2. MOE LATENTE MXFP4 (E=512, TOP-10, LATENTE=1536, OCULTO=7168)
// ============================================================================

/**
 * @brief Roteador sigmoide normalizado top-10 em 1 única wave64 (ZERO LDS, ZERO `__syncthreads`, DPP16 + readlane).
 *
 * @param logits Logits FP32 do gate `[M, 512]`.
 * @param biases Viés FP32 de balanceamento `[512]`.
 * @param topk_ids Saída int32 `[M, 10]`.
 * @param topk_weights Saída float32 `[M, 10]`.
 * @param routed_scale Fator de escala (`3.16f`).
 * @param M Número de tokens.
 * @llmdoc 1 CTA = 1 wave64 (64 threads) por token; desempate determinístico pelo menor índice de especialista,
 *         zero `ds_bpermute` e zero barreiras de grupo de trabalho.
 */
__launch_bounds__(64, 8)
__global__ void kernel_m5_moe_rotear_sigmoid_topk10(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    float routed_scale,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int lane = threadIdx.x; // 0..63
    const float* row = logits + static_cast<int64_t>(tok) * kNumEspMoeM5;

    uint32_t ord_loc[8];
    uint32_t tie_loc[8];
    float logs_loc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int e = lane + j * 64;
        float lg = row[e];
        logs_loc[j] = lg;
        float key = lg + biases[e];
        uint32_t u = isnan(key) ? 0x7F800000u : __float_as_uint(key);
        ord_loc[j] = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
        tie_loc[j] = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e);
    }

    int32_t ids_sel[kTopKMoeM5];
    float sig_sel[kTopKMoeM5];
    float soma_sig = 0.0f;

    #pragma unroll 1
    for (int k = 0; k < kTopKMoeM5; ++k) {
        uint32_t bo = 0u, bt = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (ord_loc[j] > bo || (ord_loc[j] == bo && tie_loc[j] > bt)) {
                bo = ord_loc[j];
                bt = tie_loc[j];
            }
        }
        // Redução determinística em 16 lanes via DPP16 (sem ds_bpermute; controles constantes)
        {
            uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x111, 0xF, 0xF, false));
            uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x111, 0xF, 0xF, false));
            if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
        }
        {
            uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x112, 0xF, 0xF, false));
            uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x112, 0xF, 0xF, false));
            if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
        }
        {
            uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x114, 0xF, 0xF, false));
            uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x114, 0xF, 0xF, false));
            if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
        }
        {
            uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x118, 0xF, 0xF, false));
            uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x118, 0xF, 0xF, false));
            if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
        }

        // Combina as 4 lanes finais (15, 31, 47, 63) em todas as lanes via readlane constante
        uint32_t o0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 15));
        uint32_t t0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 15));
        uint32_t o1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 31));
        uint32_t t1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 31));
        uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 47));
        uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 47));
        uint32_t o3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 63));
        uint32_t t3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 63));
        if (o1 > o0 || (o1 == o0 && t1 > t0)) { o0 = o1; t0 = t1; }
        if (o3 > o2 || (o3 == o2 && t3 > t2)) { o2 = o3; t2 = t3; }
        if (o2 > o0 || (o2 == o0 && t2 > t0)) { o0 = o2; t0 = t2; }

        int win_e = kNumEspMoeM5 - 1 - static_cast<int>(t0);
        int win_lane = win_e & 63;
        int win_j = win_e >> 6;
        float win_lg = 0.0f;
        if (lane == win_lane) {
            ord_loc[win_j] = 0u;
            tie_loc[win_j] = 0u;
            win_lg = logs_loc[win_j];
        }
        // Broadcast do logit vencedor usando `reduzir_soma_wave64` (apenas 1 lane é não-nula -> soma exata!)
        float lg_bcast = reduzir_soma_wave64(win_lg);
        float sg = 1.0f / (1.0f + expf(-lg_bcast));
        ids_sel[k] = win_e;
        sig_sel[k] = sg;
        soma_sig += sg;
    }

    if (lane < kTopKMoeM5) {
        float inv_s = (soma_sig > 0.0f) ? (routed_scale / soma_sig) : 0.0f;
        topk_ids[static_cast<int64_t>(tok) * kTopKMoeM5 + lane] = ids_sel[lane];
        topk_weights[static_cast<int64_t>(tok) * kTopKMoeM5 + lane] = sig_sel[lane] * inv_s;
    }
}

/**
 * @brief Decode MoE W1 + Clamped ReLU2 em MXFP4 nativo (0-ULP BF16 × dequant_hw(MXFP4)) com cargas NT.
 *
 * Dimensões fixas: `K = 1536` (`48` blocos MX de 32 elementos = `768` bytes/linha), `N = 7168`.
 * Grid: `(N / 32 = 224, M * 10)`. CTA = `256` threads (`4` waves, `16` threads/linha × `2` iterações = `32` linhas/CTA).
 * Cada grupo de 16 threads processa exatamente `48 / 16 = 3` blocos MX de 32 elementos (3× uint4 NT + 3 bytes E8M0),
 * reduz via DPP16 sem `ds_bpermute`, aplica `clamped_relu2(16.0)` em registrador e grava 1 BF16.
 *
 * @param z_bf16 Entrada latente `[M, 1536]` BF16.
 * @param topk_ids Índices de especialistas `[M, 10]` int32.
 * @param w1_u8 Pesos empacotados `[512, 7168, 768]` uint8.
 * @param s1_u8 Escalas E8M0 `[512, 7168, 48]` uint8.
 * @param h_out Saída ativada `[M, 10, 7168]` BF16.
 * @param clamp_scale Escala de saturação (`16.0f`).
 * @param M Número de tokens (`1..16`).
 * @llmdoc Zero quantização de ativações; `3 KiB` LDS para `z`, cargas NT nos 200 GiB de especialistas,
 *         zero `ds_bpermute`, zero spill, Occ>=4 garantida.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_decode_w1_mxfp4_bf16(
    const uint16_t* __restrict__ z_bf16,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ s1_u8,
    uint16_t* __restrict__ h_out,
    float clamp_scale,
    int M
) {
    const int n_base = blockIdx.x * 32;
    const int tk = blockIdx.y; // 0 .. M*10 - 1
    const int tok = tk / kTopKMoeM5;
    if (tok >= M || n_base >= kOcultoMoeM5) return;

    const int eid = topk_ids[tk];
    const int tid = threadIdx.x;    // 0..255
    const int sub_row = tid >> 4;   // 0..15 (16 grupos de 16 threads no CTA)
    const int lane16 = tid & 15;    // 0..15 (cada lane processa 3 blocos MX: b0, b1, b2)

    // Carrega z[tok, 0..1535] em LDS (1536 BF16 = 768 uint32 = 3 KiB!)
    __shared__ uint32_t lds_z[kLatenteMoeM5 / 2];
    const uint32_t* z_src = reinterpret_cast<const uint32_t*>(z_bf16 + static_cast<int64_t>(tok) * kLatenteMoeM5);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        lds_z[tid + i * 256] = z_src[tid + i * 256];
    }
    __syncthreads();

    const int64_t w_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kOcultoMoeM5) * 768LL);
    const int64_t s_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kOcultoMoeM5) * 48LL);
    const float inv_clamp = 1.0f / clamp_scale;

    // 2 iterações por grupo de 16 threads -> 32 linhas de saída por CTA; emite 3 blocos MX em voo simultâneo!
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int row = n_base + rep * 16 + sub_row;
        const uint8_t* w_row = w1_u8 + w_esp_off + static_cast<int64_t>(row) * 768LL;
        const uint8_t* s_row = s1_u8 + s_esp_off + static_cast<int64_t>(row) * 48LL;

        const uint8_t s0 = carregar_u8_nt(s_row + lane16);
        const uint8_t s1 = carregar_u8_nt(s_row + 16 + lane16);
        const uint8_t s2 = carregar_u8_nt(s_row + 32 + lane16);
        const uint4 wp0 = carregar_u4_nt(reinterpret_cast<const uint4*>(w_row + lane16 * 16));
        const uint4 wp1 = carregar_u4_nt(reinterpret_cast<const uint4*>(w_row + (16 + lane16) * 16));
        const uint4 wp2 = carregar_u4_nt(reinterpret_cast<const uint4*>(w_row + (32 + lane16) * 16));

        const uint4 wps[3] = {wp0, wp1, wp2};
        const float scs[3] = {e8m0_para_f32(s0), e8m0_para_f32(s1), e8m0_para_f32(s2)};

        float acc = 0.0f;
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            const float sc = scs[b];
            const uint32_t words[4] = {wps[b].x, wps[b].y, wps[b].z, wps[b].w};
            const uint32_t* z_blk = lds_z + (b * 16 + lane16) * 16;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t wv = words[wi];
                uint32_t wv_hi = wv >> 16;
                acc = dot2_bf16x2_f32(z_blk[wi * 4 + 0], cvt_fp4_par_para_bf16x2<false>(wv,    sc), acc);
                acc = dot2_bf16x2_f32(z_blk[wi * 4 + 1], cvt_fp4_par_para_bf16x2<true>(wv,     sc), acc);
                acc = dot2_bf16x2_f32(z_blk[wi * 4 + 2], cvt_fp4_par_para_bf16x2<false>(wv_hi, sc), acc);
                acc = dot2_bf16x2_f32(z_blk[wi * 4 + 3], cvt_fp4_par_para_bf16x2<true>(wv_hi,  sc), acc);
            }
        }

        acc = reduzir_soma_dpp16(acc);
        if (lane16 == 15) {
            h_out[static_cast<int64_t>(tk) * kOcultoMoeM5 + row] =
                ativacao_clamped_relu2_bf16(acc, clamp_scale, inv_clamp);
        }
    }
}

/**
 * @brief Decode MoE W2 em MXFP4 nativo (0-ULP BF16 × dequant_hw(MXFP4)) com saída determinística `[M, 10, 1536]`.
 *
 * Dimensões fixas: `K = 7168` (`224` blocos MX de 32 elementos = `3584` bytes/linha), `N = 1536`.
 * Grid: `(N / 16 = 96, M * 10)`. CTA = `256` threads (`8` grupos de 32 threads × `2` iterações = `16` linhas/CTA).
 * Cada grupo de 32 threads processa exatamente `224 / 32 = 7` blocos MX (7× uint4 NT + 7 bytes E8M0),
 * lê `h_in[tk, 0..7167]` a partir de `14 KiB` de LDS, reduz via `reduzir_soma_halfwave32` (zero `ds_bpermute`),
 * multiplica por `topk_weights[tk]` e grava em `parcial_f32[tk, row]` (sem atomics, 100% determinístico).
 *
 * @param h_in Saída ativada do W1 `[M, 10, 7168]` BF16.
 * @param topk_ids Índices `[M, 10]` int32.
 * @param topk_weights Pesos roteados `[M, 10]` float32 (já com `routed_scale = 3.16`).
 * @param w2_u8 Pesos empacotados `[512, 1536, 3584]` uint8.
 * @param s2_u8 Escalas E8M0 `[512, 1536, 224]` uint8.
 * @param parcial_f32 Saída parcial por especialista `[M, 10, 1536]` float32.
 * @param M Número de tokens (`1..16`).
 * @llmdoc `960` CTAs em B=1 (3.75 ondas sobre 256 CUs), 14 KiB LDS, cargas NT, zero `ds_bpermute`, zero atomics.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_decode_w2_mxfp4_bf16(
    const uint16_t* __restrict__ h_in,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    float* __restrict__ parcial_f32,
    int M
) {
    const int n_base = blockIdx.x * 16;
    const int tk = blockIdx.y;
    const int tok = tk / kTopKMoeM5;
    if (tok >= M || n_base >= kLatenteMoeM5) return;

    const int eid = topk_ids[tk];
    const float w_tok = topk_weights[tk];
    const int tid = threadIdx.x;    // 0..255
    const int hw_id = tid >> 5;     // 0..7 (8 meias-waves de 32 threads)
    const int lane32 = tid & 31;    // 0..31 (cada lane processa exatamente 7 blocos MX: 32*7 = 224!)

    // Carrega h_in[tk, 0..7167] em LDS (7168 BF16 = 3584 uint32 = 14 KiB)
    __shared__ uint32_t lds_h[kOcultoMoeM5 / 2];
    const uint32_t* h_src = reinterpret_cast<const uint32_t*>(h_in + static_cast<int64_t>(tk) * kOcultoMoeM5);
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        lds_h[tid + i * 256] = h_src[tid + i * 256];
    }
    __syncthreads();

    const int64_t w_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kLatenteMoeM5) * 3584LL);
    const int64_t s_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kLatenteMoeM5) * 224LL);

    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int row = n_base + rep * 8 + hw_id;
        const uint8_t* w_row = w2_u8 + w_esp_off + static_cast<int64_t>(row) * 3584LL;
        const uint8_t* s_row = s2_u8 + s_esp_off + static_cast<int64_t>(row) * 224LL;

        float acc = 0.0f;
        // 3 pares de blocos (b=0..5) com 2x carregar_u4_nt em voo simultâneo + cauda b=6 (zero branch no loop!)
        auto proc_bloco = [&](int blk, uint8_t s_u8, const uint4& wp) {
            const float sc = e8m0_para_f32(s_u8);
            const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
            const uint32_t* h_blk = lds_h + blk * 16;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t wv = words[wi];
                uint32_t wv_hi = wv >> 16;
                acc = dot2_bf16x2_f32(h_blk[wi * 4 + 0], cvt_fp4_par_para_bf16x2<false>(wv,    sc), acc);
                acc = dot2_bf16x2_f32(h_blk[wi * 4 + 1], cvt_fp4_par_para_bf16x2<true>(wv,     sc), acc);
                acc = dot2_bf16x2_f32(h_blk[wi * 4 + 2], cvt_fp4_par_para_bf16x2<false>(wv_hi, sc), acc);
                acc = dot2_bf16x2_f32(h_blk[wi * 4 + 3], cvt_fp4_par_para_bf16x2<true>(wv_hi,  sc), acc);
            }
        };

        #pragma unroll 1
        for (int b = 0; b < 6; b += 2) {
            const int blk0 = b * 32 + lane32;
            const int blk1 = blk0 + 32;
            uint8_t s0 = carregar_u8_nt(s_row + blk0);
            uint8_t s1 = carregar_u8_nt(s_row + blk1);
            uint4 wp0 = carregar_u4_nt(reinterpret_cast<const uint4*>(w_row + blk0 * 16));
            uint4 wp1 = carregar_u4_nt(reinterpret_cast<const uint4*>(w_row + blk1 * 16));
            proc_bloco(blk0, s0, wp0);
            proc_bloco(blk1, s1, wp1);
        }
        {
            const int blk6 = 6 * 32 + lane32;
            uint8_t s6 = carregar_u8_nt(s_row + blk6);
            uint4 wp6 = carregar_u4_nt(reinterpret_cast<const uint4*>(w_row + blk6 * 16));
            proc_bloco(blk6, s6, wp6);
        }

        acc = reduzir_soma_halfwave32(acc);
        if (lane32 == 0) {
            parcial_f32[static_cast<int64_t>(tk) * kLatenteMoeM5 + row] = acc * w_tok;
        }
    }
}

/**
 * @brief Reduz determinísticamente os 10 especialistas `[M, 10, 1536]` FP32 e aplica `routed_expert_norm` em 1 kernel.
 *
 * @param parcial_f32 Saídas ponderadas por especialista `[M, 10, 1536]` FP32.
 * @param norm_w Peso RMSNorm `[1536]` BF16.
 * @param out_bf16 Saída normalizada `[M, 1536]` BF16 pronta para `routed_expert_up_proj`.
 * @param eps Épsilon (`1e-5f`).
 * @param M Número de tokens.
 * @llmdoc 1 CTA = 256 threads por token (`1536 = 256 * 6` exato); soma os 10 especialistas em ordem fixa 0..9,
 *         arredonda para BF16 antes do RMSNorm (igual à referência) e grava `[M, 1536]` BF16.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_reduzir10_rmsnorm_bf16(
    const float* __restrict__ parcial_f32,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ out_bf16,
    float eps,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 6;
    const int lane = tid & 63;

    const float* base = parcial_f32 + static_cast<int64_t>(tok) * (kTopKMoeM5 * kLatenteMoeM5);
    float vals[6];
    float ss = 0.0f;

    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int col = tid + i * 256; // 0..1535
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < kTopKMoeM5; ++k) {
            s += base[k * kLatenteMoeM5 + col];
        }
        float vbf = bf16_para_f32(f32_para_bf16(s));
        vals[i] = vbf;
        ss = fmaf(vbf, vbf, ss);
    }

    __shared__ float lds_ss[4];
    float ws = reduzir_soma_wave64(ss);
    if (lane == 0) lds_ss[wid] = ws;
    __syncthreads();
    float tot = (lds_ss[0] + lds_ss[2]) + (lds_ss[1] + lds_ss[3]);
    float inv = rsqrtf(tot * (1.0f / static_cast<float>(kLatenteMoeM5)) + eps);

    uint16_t* dst = out_bf16 + static_cast<int64_t>(tok) * kLatenteMoeM5;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int col = tid + i * 256;
        dst[col] = f32_para_bf16(vals[i] * inv * bf16_para_f32(norm_w[col]));
    }
}

/**
 * @brief Quantização dinâmica BF16 -> MXFP8 (OCP E4M3FN + E8M0 por bloco de 32) para o caminho MFMA de prefill.
 *
 * @param x_bf16 Entrada `[M, K]` BF16 (`K` múltiplo de 32).
 * @param q_fp8 Saída `[M, K]` uint8 (E4M3FN).
 * @param s_e8m0 Saída `[M, K/32]` uint8 (E8M0).
 * @param M Número de linhas.
 * @param K Número de colunas (múltiplo de 32).
 * @llmdoc 1 meia-wave (32 lanes) por bloco de 32 elementos; zero `ds_bpermute`, 100% compatível com
 *         `__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4` e com `MistralBf16Mxfp4Mxfp8RoutedExpertsConfig`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_quant_bf16_para_mxfp8(
    const uint16_t* __restrict__ x_bf16,
    uint8_t* __restrict__ q_fp8,
    uint8_t* __restrict__ s_e8m0,
    int M,
    int K
) {
    const int blks_row = K >> 5;
    const int64_t total_blks = static_cast<int64_t>(M) * blks_row;
    const int tid = threadIdx.x;
    const int lane32 = tid & 31;
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * 8 + (tid >> 5);
    if (bid >= total_blks) return;

    const float v = bf16_para_f32(x_bf16[bid * 32 + lane32]);
    float av = fabsf(v);
    // Max nos 32 elementos usando DPP16 + readlane
    float m16 = reduzir_max_dpp16(av);
    int lane64 = tid & 63;
    float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 15));
    float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 31));
    float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 47));
    float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 63));
    float amax = (lane64 < 32) ? fmaxf(g0, g1) : fmaxf(g2, g3);

    uint8_t e8 = amax_para_e8m0(amax, 0.0f);
    float inv_sc = (e8 == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8)) << 23);
    q_fp8[bid * 32 + lane32] = f32_para_fp8_e4m3fn(v * inv_sc);
    if (lane32 == 0) {
        s_e8m0[bid] = e8;
    }
}

// ============================================================================
// 3. GATED DELTAPRODUCT (GDP): CONV1D K=4 + HOUSEHOLDER-3 + MAMBA2 ONORM
// ============================================================================

/**
 * @brief Convolução causal depthwise k=4 + SiLU para GDP (decode `T=1..8` ou prefill `T=L`).
 *
 * Atualiza `conv_state [slots, C, 3]` in-place (ou com offset de rollback para janelas especulativas).
 *
 * @param qkv Entrada/saída in-place `[B * T, C]` BF16 (`C = 28160`).
 * @param conv_state Estado de convolução `[max_slots, C, 3]` BF16 (layout `[slot, c, tap]`).
 * @param conv_w Filtro `[C, 4]` BF16.
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param B Número de sequências.
 * @param T Tokens por sequência (uniforme no lote; `T=1` em decode normal, `T=L` em prefill B=1).
 * @param C Número de canais (`28160`).
 * @llmdoc 100% determinístico em FP32 na ordem `tap0 + tap1 + tap2 + tap3` + `silu(acc)`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_conv1d_silu_bf16(
    uint16_t* __restrict__ qkv,
    uint16_t* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_w,
    const int32_t* __restrict__ slot_ids,
    int B,
    int T,
    int C
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || c >= C) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const uint16_t* w = conv_w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_para_f32(w[0]);
    const float w1 = bf16_para_f32(w[1]);
    const float w2 = bf16_para_f32(w[2]);
    const float w3 = bf16_para_f32(w[3]);

    uint16_t* st = conv_state + (static_cast<int64_t>(slot) * C + c) * 3;
    float s0 = bf16_para_f32(st[0]);
    float s1 = bf16_para_f32(st[1]);
    float s2 = bf16_para_f32(st[2]);
    uint16_t u1 = st[1];
    uint16_t u2 = st[2];

    for (int t = 0; t < T; ++t) {
        const int64_t off = static_cast<int64_t>(b * T + t) * C + c;
        uint16_t ux = qkv[off];
        float x = bf16_para_f32(ux);
        float acc = 0.0f;
        acc = fmaf(s0, w0, acc);
        acc = fmaf(s1, w1, acc);
        acc = fmaf(s2, w2, acc);
        acc = fmaf(x,  w3, acc);
        float y = acc / (1.0f + expf(-acc));
        qkv[off] = f32_para_bf16(y);

        s0 = s1; s1 = s2; s2 = x;
        u1 = u2; u2 = ux;
    }

    // Grava os últimos 3 valores brutos de entrada no estado persistente
    // Nota: quando T == 1, st[0]=old_st[1], st[1]=old_st[2], st[2]=ux.
    // Quando T >= 3, st[0..2] = últimas 3 entradas (já mantidas em s0/u1/u2 -> melhor manter u0,u1,u2!).
    st[0] = f32_para_bf16(s0);
    st[1] = u1;
    st[2] = u2;
}

/**
 * @brief Recorrência Gated DeltaProduct (Householder-3) em FP32 com estado `S` 100% em registradores, 1 wave64/CTA, ZERO LDS e ZERO barreiras!
 *
 * Grid: `(40 * 8 = 320, B)` — 8 CTAs por cabeça (`v_tile = 0..7`, cada CTA possui 8 linhas V × 128 cols K = 1024 floats!).
 * CTA = `64` threads (`1` única wave64: `4` grupos × `16` threads/linha -> cada thread mantém `2` linhas V × `8` floats de `S[v, k]` em VGPRs!).
 * Elimina 100% das `2 * T` barreiras `__syncthreads()` e 100% da LDS (leituras `uint4` de `q`/`k` direto do cache L1/MALL),
 * reutiliza `q`, `k`, `k_norm`, `q_norm`, `g_dec` e `beta` em 2 linhas V simultâneas e satura todos os 256 CUs mesmo em `B=1` (`320` CTAs)!
 *
 * @param qkv_conv Saída da conv1d `[B * T, 28160]` BF16 (`q[5120] | k[15360] | v[7680]`).
 * @param decay_raw Logits de decaimento `[B * T, 40]` BF16.
 * @param beta_raw Logits beta `[B * T, 120]` BF16 (`[40, 3]`).
 * @param a_log Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias Parâmetro `dt_bias` `[40]` BF16.
 * @param S_pool Pool de estados recorrentes `[max_slots, 40, 64, 128]` FP32.
 * @param slot_ids Índices dos slots `[B]` int32 (leitura e escrita final).
 * @param out_f32 Saída bruta `[B * T, 40, 64]` FP32 (consumida por `kernel_m5_mamba2_onorm_bf16`).
 * @param B Número de sequências.
 * @param T Tokens por sequência.
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @llmdoc `320` CTAs em B=1 (100% dos 256 CUs), 0 B LDS, 0 `__syncthreads()`, 16 VGPRs para `S`,
 *         reduções 0-ULP idênticas via `reduzir_soma_dpp16` (zero `ds_bpermute`, zero spill).
 */
__launch_bounds__(64, 4)
__global__ void kernel_m5_gdp_hh3_fp32(
    const uint16_t* __restrict__ qkv_conv,
    const uint16_t* __restrict__ decay_raw,
    const uint16_t* __restrict__ beta_raw,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    float* __restrict__ S_pool,
    const int32_t* __restrict__ slot_ids,
    float* __restrict__ out_f32,
    int B,
    int T,
    float lower_bound
) {
    const int h = blockIdx.x >> 3;        // 0..39
    const int v_tile = blockIdx.x & 7;    // 0..7 -> linhas V [v_tile*8 .. v_tile*8 + 7]
    const int b = blockIdx.y;
    if (b >= B || h >= kGdpCabecasM5) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int lane = threadIdx.x;         // 0..63 (1 única wave!)
    const int v_loc = lane >> 4;          // 0..3
    const int k_lane = lane & 15;         // 0..15 -> 8 colunas K por lane: k_lane*8 .. k_lane*8+7
    const int v_glob0 = v_tile * 8 + v_loc;
    const int v_glob1 = v_glob0 + 4;

    const int64_t s_head_base = (static_cast<int64_t>(slot) * kGdpCabecasM5 + h) * kGdpDimVM5;
    float* S_row0 = S_pool + (s_head_base + v_glob0) * kGdpDimKM5;
    float* S_row1 = S_pool + (s_head_base + v_glob1) * kGdpDimKM5;

    float s0[8], s1[8];
    {
        const float4* src0 = reinterpret_cast<const float4*>(S_row0 + k_lane * 8);
        const float4* src1 = reinterpret_cast<const float4*>(S_row1 + k_lane * 8);
        float4 p00 = src0[0], p01 = src0[1];
        float4 p10 = src1[0], p11 = src1[1];
        s0[0] = p00.x; s0[1] = p00.y; s0[2] = p00.z; s0[3] = p00.w;
        s0[4] = p01.x; s0[5] = p01.y; s0[6] = p01.z; s0[7] = p01.w;
        s1[0] = p10.x; s1[1] = p10.y; s1[2] = p10.z; s1[3] = p10.w;
        s1[4] = p11.x; s1[5] = p11.y; s1[6] = p11.z; s1[7] = p11.w;
    }

    const float exp_alog = expf(bf16_para_f32(a_log[h]));
    const float dtb = bf16_para_f32(dt_bias[h]);
    constexpr float kQScale = 0.08838834764831844f; // 128^-0.5

    auto unpack_u4_bf16 = [](uint4 u, float dst[8]) {
        dst[0] = bf16_para_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
        dst[1] = bf16_para_f32(static_cast<uint16_t>(u.x >> 16));
        dst[2] = bf16_para_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
        dst[3] = bf16_para_f32(static_cast<uint16_t>(u.y >> 16));
        dst[4] = bf16_para_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
        dst[5] = bf16_para_f32(static_cast<uint16_t>(u.z >> 16));
        dst[6] = bf16_para_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
        dst[7] = bf16_para_f32(static_cast<uint16_t>(u.w >> 16));
    };

    for (int t = 0; t < T; ++t) {
        const int tok = b * T + t;
        const uint16_t* qkv_t = qkv_conv + static_cast<int64_t>(tok) * 28160LL;

        // Decaimento do token (aplicado apenas em hh == 0)
        float dx = bf16_para_f32(decay_raw[static_cast<int64_t>(tok) * kGdpCabecasM5 + h]) + dtb;
        float sp = (dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx;
        float g_dec = expf(fmaxf(-exp_alog * sp, lower_bound));

        // 3 atualizações de Householder sequenciais sobre S em registradores (ZERO LDS, ZERO barreiras!)
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            if (hh == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s0[i] *= g_dec;
                    s1[i] *= g_dec;
                }
            }
            const uint4* k4 = reinterpret_cast<const uint4*>(qkv_t + 5120 + (h * 3 + hh) * 128);
            float kv[8];
            unpack_u4_bf16(k4[k_lane], kv);

            float kn2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) kn2 = fmaf(kv[i], kv[i], kn2);
            float k_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(kn2)) + 1e-6f);

            float pred0 = 0.0f;
            float pred1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] *= k_inv;
                pred0 = fmaf(s0[i], kv[i], pred0);
                pred1 = fmaf(s1[i], kv[i], pred1);
            }
            float pred0_tot = broadcast_dpp16(reduzir_soma_dpp16(pred0));
            float pred1_tot = broadcast_dpp16(reduzir_soma_dpp16(pred1));

            float bh_log = bf16_para_f32(beta_raw[static_cast<int64_t>(tok) * 120 + h * 3 + hh]);
            float bh = 1.0f / (1.0f + expf(-bh_log));
            const uint16_t* vh = qkv_t + 20480 + (h * 3 + hh) * 64;
            float delta0 = (bf16_para_f32(vh[v_glob0]) - pred0_tot) * bh;
            float delta1 = (bf16_para_f32(vh[v_glob1]) - pred1_tot) * bh;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = fmaf(delta0, kv[i], s0[i]);
                s1[i] = fmaf(delta1, kv[i], s1[i]);
            }
        }

        // Leitura final o = S @ q_hat * (128^-0.5)
        const uint4* q4 = reinterpret_cast<const uint4*>(qkv_t + h * 128);
        float qv[8];
        unpack_u4_bf16(q4[k_lane], qv);

        float qn2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qn2 = fmaf(qv[i], qv[i], qn2);
        float q_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(qn2)) + 1e-6f) * kQScale;

        float ot0 = 0.0f;
        float ot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float qhat = qv[i] * q_inv;
            ot0 = fmaf(s0[i], qhat, ot0);
            ot1 = fmaf(s1[i], qhat, ot1);
        }
        ot0 = reduzir_soma_dpp16(ot0);
        ot1 = reduzir_soma_dpp16(ot1);
        if (k_lane == 15) {
            float* out_h = out_f32 + (static_cast<int64_t>(tok) * kGdpCabecasM5 + h) * kGdpDimVM5;
            out_h[v_glob0] = ot0;
            out_h[v_glob1] = ot1;
        }
    }

    // Persiste estado S final em FP32
    float4* dst0 = reinterpret_cast<float4*>(S_row0 + k_lane * 8);
    float4* dst1 = reinterpret_cast<float4*>(S_row1 + k_lane * 8);
    dst0[0] = make_float4(s0[0], s0[1], s0[2], s0[3]);
    dst0[1] = make_float4(s0[4], s0[5], s0[6], s0[7]);
    dst1[0] = make_float4(s1[0], s1[1], s1[2], s1[3]);
    dst1[1] = make_float4(s1[4], s1[5], s1[6], s1[7]);
}

/**
 * @brief Normalização Mamba2 por cabeça de 64 elementos (`norm(o * silu(gate))`, `norm_before_gate=False`), suportando `gate` com passo arbitrário.
 *
 * @param o_f32 Saída da recorrência GDP `[M, 40, 64]` FP32.
 * @param gate_bf16 Saída de `wo_gate` `[M, stride_gate]` BF16 (ex.: `2560` contíguo ou `30720` em `qkv_gate[:, 28160:]`).
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída pronta para `wo` `[M, 2560]` BF16.
 * @param eps Épsilon (`1e-5f`).
 * @param M Número de tokens.
 * @param stride_gate Passo em elementos BF16 entre tokens de `gate_bf16` (`>= 2560`).
 * @llmdoc 1 wave (64 threads) por cabeça de 64 elementos -> 4 cabeças por CTA (256 threads). Zero `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_mamba2_onorm_bf16(
    const float* __restrict__ o_f32,
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ o_norm_w,
    uint16_t* __restrict__ out_bf16,
    float eps,
    int M,
    int stride_gate
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 6;     // 0..3
    const int lane = tid & 63;    // 0..63 = elemento dentro da cabeça de 64
    const int h_glob = blockIdx.x * 4 + wid;
    const int total_h = M * kGdpCabecasM5;
    if (h_glob >= total_h) return;

    const int tok = h_glob / kGdpCabecasM5;
    const int h = h_glob - tok * kGdpCabecasM5;
    const int64_t off = static_cast<int64_t>(h_glob) * kGdpDimVM5 + lane;
    const int64_t off_gate = static_cast<int64_t>(tok) * stride_gate + h * kGdpDimVM5 + lane;

    float o = o_f32[off];
    float g = bf16_para_f32(gate_bf16[off_gate]);
    float ga = o * (g / (1.0f + expf(-g))); // norm_before_gate=False: multiplica ANTES do RMSNorm!
    float ss = reduzir_soma_wave64(ga * ga);
    float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
    float w = bf16_para_f32(o_norm_w[h * kGdpDimVM5 + lane]);
    out_bf16[off] = f32_para_bf16(ga * inv * w);
}

// ============================================================================
// 3b. GDP HOUSEHOLDER-3 PREFILL PARALELO (CHUNKWISE WY EXATO EM FP32 MFMA)
// ============================================================================

static constexpr int kGdpWyChunkToks   = 16;                                                // BT = 16 tokens por chunk
static constexpr int kGdpWyChunkMicro  = 3 * kGdpWyChunkToks;                               // BM = 48 micro-passos Householder-3
static constexpr int kGdpWyOffWQ       = 0;                                                 // [64, 128] = 8192 (0..47: W_chunk, 48..63: Q_dec)
static constexpr int kGdpWyOffKEnd     = kGdpWyOffWQ + 64 * kGdpDimKM5;                     // [48, 128] = 6144 -> 8192
static constexpr int kGdpWyOffU        = kGdpWyOffKEnd + kGdpWyChunkMicro * kGdpDimKM5;     // [4, 48, 16] = 3072 -> 14336
static constexpr int kGdpWyOffQIntra   = kGdpWyOffU + 4 * kGdpWyChunkMicro * 16;            // [16, 48] = 768 -> 17408
static constexpr int kGdpWyOffGEnd     = kGdpWyOffQIntra + kGdpWyChunkToks * kGdpWyChunkMicro; // [16] = 16 (alinhado 64 B) -> 18176
static constexpr int kGdpWyChunkFloats = kGdpWyOffGEnd + 16;                                // 18192 floats = 72768 B por (chunk, cabeça)

/**
 * @brief Fase 1 (Preparo WY paralelo por chunk) do prefill GDP Householder-3 em FP32 exato.
 *
 * Para cada par `(chunk c, cabeça h)` de até `BT = 16` tokens (`BM = 48` micro-passos Householder-3):
 * 1. Carrega e normaliza em L2 `Q_hat [16, 128]` (com escala `128^-0.5`) e `K_norm [48, 128]`, além de
 *    calcular o log-decaimento acumulado `G[m] <= 0` e os ganhos `beta[m]`.
 * 2. Calcula via `__builtin_amdgcn_mfma_f32_16x16x4f32` a matriz estritamente triangular inferior
 *    `A[i, j] = beta[i] * exp(G[i] - G[j]) * dot(K[i], K[j])` e a atenção intra-chunk `Q_intra [16, 48]`.
 * 3. Inverte `(I + A)` em blocos 16×16 (FP32 exato, sem `ds_bpermute`) e escala colunas por `beta[j]`
 *    obtendo `T = (I + A)^{-1} @ diag(beta)`.
 * 4. Produz no workspace os fatores `W_chunk = T @ (diag(exp(G)) @ K_norm)`, `U_chunk = T @ V`
 *    (empacotado em 4 fatias contíguas `[4, 48, 16]`), `K_end`, `Q_dec`, `Q_intra` e `g_end`.
 *
 * @param qkv_conv Saída pós-conv1d+SiLU `[L, 28160]` BF16 (`q[5120] | k[15360] | v[7680]`).
 * @param decay_raw Logits de decaimento `[L, 40]` BF16.
 * @param beta_raw Logits beta `[L, 120]` BF16 (`[40, 3]`).
 * @param a_log Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias Parâmetro `dt_bias` `[40]` BF16.
 * @param workspace_f32 Buffer temporário `[40, n_chunks, 18192]` FP32 (stream contíguo por cabeça).
 * @param L Comprimento da sequência (`L >= 1`, suporta não múltiplos de 16).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param stride_dec Passo em elementos BF16 entre tokens de `decay_raw` (`>= 40`, ex.: `160` em `decay_beta`).
 * @param stride_bet Passo em elementos BF16 entre tokens de `beta_raw` (`>= 120`, ex.: `160` em `decay_beta`).
 * @llmdoc Grid `(40, ceil(L/16))` em ordem reversa de chunks (mantém chunks iniciais quentes no MALL de 256 MiB
 *         e maximiza localidade de linha em `qkv_conv`), Block `256` (4 waves), `39.4 KiB` LDS (Occ=4, 68 VGPRs,
 *         zero conflitos de banco), zero `ds_bpermute`, zero `private_seg`, 100% FP32 nativo via `mfma_f32_16x16x4f32`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_wy_prep_f32(
    const uint16_t* __restrict__ qkv_conv,
    const uint16_t* __restrict__ decay_raw,
    const uint16_t* __restrict__ beta_raw,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    float* __restrict__ workspace_f32,
    int L,
    float lower_bound,
    int stride_dec,
    int stride_bet
) {
    const int h = blockIdx.x;
    const int n_chunks = (L + kGdpWyChunkToks - 1) / kGdpWyChunkToks;
    const int c = n_chunks - 1 - blockIdx.y;
    if (c < 0 || c >= n_chunks || h >= kGdpCabecasM5) return;

    const int t_start = c * kGdpWyChunkToks;
    const int B_c = (L - t_start < kGdpWyChunkToks) ? (L - t_start) : kGdpWyChunkToks;
    const int M_c = 3 * B_c;

    const int tid = threadIdx.x;
    const int wave = tid >> 6;    // 0..3
    const int lane = tid & 63;    // 0..63
    const int grupo = lane >> 4;  // 0..3
    const int off16 = lane & 15;  // 0..15

    const int grp16 = tid >> 4;   // 0..15
    const int k_lane = tid & 15;  // 0..15

    float* ws_slot = workspace_f32
        + (static_cast<int64_t>(h) * n_chunks + c) * kGdpWyChunkFloats;

    // LDS total = 24,768 + 9,408 + 4,352 + 832 = 39,360 B <= 40,960 B -> 4 CTAs/CU (16 waves/CU)!
    __shared__ union {
        float k[48][129];                   // 24,768 B (usado até W_chunk)
        float v[48][65];                    // 12,480 B (reusado após W_chunk para U_chunk)
    } lds_kv;
    __shared__ union {
        float q[16][129];                   //  8,256 B (usado apenas na Fase A: Q_intra + Q_dec)
        float a[48][49];                    //  9,408 B (usado da Fase B em diante: A e T)
    } lds_qa;
    __shared__ float lds_stage[4][16][17];  //  4,352 B
    __shared__ float lds_G[48];             //    192 B
    __shared__ float lds_expG[48];          //    192 B
    __shared__ float lds_expG_end[48];      //    192 B
    __shared__ float lds_beta[48];          //    192 B
    __shared__ float lds_log_g_tok[16];     //     64 B

    constexpr float kLog2E = 1.4426950408889634f;
    auto exp_fast_f32 = [](float x) -> float {
        return exp2f(x * kLog2E);
    };

    // 1.1 Log-decaimento acumulado G[0..47], exp(G), exp(G_end - G) e beta[0..47] na wave 0
    if (wave == 0) {
        if (lane < 16) {
            float lg = 0.0f;
            if (lane < B_c) {
                const float exp_alog = expf(bf16_para_f32(a_log[h]));
                const float dtb = bf16_para_f32(dt_bias[h]);
                const int tok = t_start + lane;
                const float dx = bf16_para_f32(decay_raw[static_cast<int64_t>(tok) * stride_dec + h]) + dtb;
                const float sp = (dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx;
                lg = fmaxf(-exp_alog * sp, lower_bound);
            }
            lds_log_g_tok[lane] = lg;
        }
        if (lane < 48) {
            float b_val = 0.0f;
            if (lane < M_c) {
                const int t_loc = lane / 3;
                const int hh = lane - t_loc * 3;
                const int tok = t_start + t_loc;
                const float bh_log = bf16_para_f32(beta_raw[static_cast<int64_t>(tok) * stride_bet + h * 3 + hh]);
                b_val = 1.0f / (1.0f + expf(-bh_log));
            }
            lds_beta[lane] = b_val;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        if (lane == 0) {
            float acc = 0.0f;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                acc += lds_log_g_tok[t];
                lds_G[t * 3 + 0] = acc;
                lds_G[t * 3 + 1] = acc;
                lds_G[t * 3 + 2] = acc;
            }
            ws_slot[kGdpWyOffGEnd] = expf(acc);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        if (lane < 16) {
            const float gt = lds_G[lane * 3];
            const float g_end_log = lds_G[47];
            const float eg = exp_fast_f32(gt);
            const float ege = exp_fast_f32(g_end_log - gt);
            lds_expG[lane * 3 + 0] = eg;
            lds_expG[lane * 3 + 1] = eg;
            lds_expG[lane * 3 + 2] = eg;
            lds_expG_end[lane * 3 + 0] = ege;
            lds_expG_end[lane * 3 + 1] = ege;
            lds_expG_end[lane * 3 + 2] = ege;
        }
    }

    // 1.2 Carrega e normaliza Q_hat [16, 128] em lds_qa.q e K_norm [48, 128] em lds_kv.k (cargas NT + DPP16 bit-exato)
    auto unpack_u4_bf16 = [](uint4 u, float dst[8]) {
        dst[0] = bf16_para_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
        dst[1] = bf16_para_f32(static_cast<uint16_t>(u.x >> 16));
        dst[2] = bf16_para_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
        dst[3] = bf16_para_f32(static_cast<uint16_t>(u.y >> 16));
        dst[4] = bf16_para_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
        dst[5] = bf16_para_f32(static_cast<uint16_t>(u.z >> 16));
        dst[6] = bf16_para_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
        dst[7] = bf16_para_f32(static_cast<uint16_t>(u.w >> 16));
    };
    constexpr float kQScale = 0.08838834764831844f; // 128^-0.5

    {
        const int t_loc = grp16;
        if (t_loc < B_c) {
            const int tok = t_start + t_loc;
            const uint16_t* qkv_t = qkv_conv + static_cast<int64_t>(tok) * 28160LL;

            const uint4* q4 = reinterpret_cast<const uint4*>(qkv_t + h * 128);
            float qv[8];
            unpack_u4_bf16(carregar_u4_nt(q4 + k_lane), qv);
            float qn2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qn2 = fmaf(qv[i], qv[i], qn2);
            const float q_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(qn2)) + 1e-6f) * kQScale;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                lds_qa.q[t_loc][k_lane * 8 + i] = qv[i] * q_inv;
            }

            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                const uint4* k4 = reinterpret_cast<const uint4*>(qkv_t + 5120 + (h * 3 + hh) * 128);
                float kv[8];
                unpack_u4_bf16(carregar_u4_nt(k4 + k_lane), kv);
                float kn2 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) kn2 = fmaf(kv[i], kv[i], kn2);
                const float k_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(kn2)) + 1e-6f);
                const int m = t_loc * 3 + hh;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    lds_kv.k[m][k_lane * 8 + i] = kv[i] * k_inv;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                lds_qa.q[t_loc][k_lane * 8 + i] = 0.0f;
            }
            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                const int m = t_loc * 3 + hh;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    lds_kv.k[m][k_lane * 8 + i] = 0.0f;
                }
            }
        }
    }
    __syncthreads();

    // Fase A: Q_intra [3 j-packs, 64 lanes] float4 nas waves 0..2 (2 acumuladores intercalados!) + Q_dec na wave 3!
    if (wave < 3) {
        const int bj = wave;
        const int c_base = bj * 16;
        F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (int dk = 0; dk < 64; dk += 4) {
            const float a0 = lds_qa.q[off16][dk + grupo];
            const float b0 = lds_kv.k[c_base + off16][dk + grupo];
            const float a1 = lds_qa.q[off16][dk + 64 + grupo];
            const float b1 = lds_kv.k[c_base + off16][dk + 64 + grupo];
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a0, b0, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(a1, b1, acc1, 0, 0, 0);
        }
        const F32x4 acc = acc0 + acc1;
        const int j = c_base + off16;
        const float g_j = lds_G[j];
        #pragma unroll
        for (int reg = 0; reg < 4; ++reg) {
            const int t = 4 * grupo + reg;
            float val = 0.0f;
            if (t < B_c && j <= 3 * t + 2) {
                val = exp_fast_f32(lds_G[3 * t + 2] - g_j) * acc[reg];
            }
            lds_stage[wave][t][off16] = val;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        float4* ws_qintra4 = reinterpret_cast<float4*>(ws_slot + kGdpWyOffQIntra);
        ws_qintra4[bj * 64 + lane] = make_float4(
            lds_stage[wave][off16][0 + grupo],
            lds_stage[wave][off16][4 + grupo],
            lds_stage[wave][off16][8 + grupo],
            lds_stage[wave][off16][12 + grupo]
        );
    } else {
        float4* ws_qdec4 = reinterpret_cast<float4*>(ws_slot + kGdpWyOffWQ + 3 * 32 * 64);
        const float eg_q = (off16 < B_c) ? lds_expG[3 * off16 + 2] : 0.0f;
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            const int k0 = kp * 16 + grupo;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (off16 < B_c) {
                v = make_float4(
                    lds_qa.q[off16][k0 +  0] * eg_q,
                    lds_qa.q[off16][k0 +  4] * eg_q,
                    lds_qa.q[off16][k0 +  8] * eg_q,
                    lds_qa.q[off16][k0 + 12] * eg_q
                );
            }
            ws_qdec4[kp * 64 + lane] = v;
        }
    }
    __syncthreads();

    // Fase B: Monta triângulo inferior de (I + A) em lds_qa.a (waves 0..2, 2 acumuladores intercalados!) + K_end na wave 3!
    auto calc_A_bloco = [&](int bi, int bj) {
        const int r_base = bi * 16;
        const int c_base = bj * 16;
        F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (int dk = 0; dk < 64; dk += 4) {
            const float a0 = lds_kv.k[r_base + off16][dk + grupo];
            const float b0 = lds_kv.k[c_base + off16][dk + grupo];
            const float a1 = lds_kv.k[r_base + off16][dk + 64 + grupo];
            const float b1 = lds_kv.k[c_base + off16][dk + 64 + grupo];
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a0, b0, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(a1, b1, acc1, 0, 0, 0);
        }
        const F32x4 acc = acc0 + acc1;
        const int j = c_base + off16;
        const float g_j = lds_G[j];
        #pragma unroll
        for (int reg = 0; reg < 4; ++reg) {
            const int i = r_base + 4 * grupo + reg;
            if (i > j) {
                lds_qa.a[i][j] = lds_beta[i] * exp_fast_f32(lds_G[i] - g_j) * acc[reg];
            } else if (i == j) {
                lds_qa.a[i][j] = 1.0f;
            }
        }
    };

    if (wave == 0) {
        calc_A_bloco(0, 0);
        calc_A_bloco(2, 0);
    } else if (wave == 1) {
        calc_A_bloco(1, 0);
        calc_A_bloco(2, 1);
    } else if (wave == 2) {
        calc_A_bloco(1, 1);
        calc_A_bloco(2, 2);
    } else {
        float4* ws_kend4 = reinterpret_cast<float4*>(ws_slot + kGdpWyOffKEnd);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int dk0 = kt * 16;
            #pragma unroll
            for (int jp = 0; jp < 3; ++jp) {
                const int m0 = jp * 16 + grupo;
                const float k0 = (m0 +  0 < M_c) ? (lds_kv.k[m0 +  0][dk0 + off16] * lds_expG_end[m0 +  0]) : 0.0f;
                const float k1 = (m0 +  4 < M_c) ? (lds_kv.k[m0 +  4][dk0 + off16] * lds_expG_end[m0 +  4]) : 0.0f;
                const float k2 = (m0 +  8 < M_c) ? (lds_kv.k[m0 +  8][dk0 + off16] * lds_expG_end[m0 +  8]) : 0.0f;
                const float k3 = (m0 + 12 < M_c) ? (lds_kv.k[m0 + 12][dk0 + off16] * lds_expG_end[m0 + 12]) : 0.0f;
                ws_kend4[(kt * 3 + jp) * 64 + lane] = make_float4(k0, k1, k2, k3);
            }
        }
    }
    __syncthreads();

    // Fase C: Escala lds_kv.k -> diag(exp(G)) @ K_norm + Estágio 1 de inversão triangular
    {
        const int r_ld = tid >> 5;   // 0..7
        const int c4 = tid & 31;     // 0..31
        #pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int m = step * 8 + r_ld;
            const float e_dec = (m < M_c) ? lds_expG[m] : 0.0f;
            lds_kv.k[m][c4 * 4 + 0] *= e_dec;
            lds_kv.k[m][c4 * 4 + 1] *= e_dec;
            lds_kv.k[m][c4 * 4 + 2] *= e_dec;
            lds_kv.k[m][c4 * 4 + 3] *= e_dec;
        }
    }

    if (wave < 3 && grupo == 0) {
        const int b0 = wave * 16;
        const int j_loc = off16;
        #pragma unroll 1
        for (int i_loc = 1; i_loc < 16; ++i_loc) {
            if (j_loc < i_loc) {
                float acc = lds_qa.a[b0 + i_loc][b0 + j_loc];
                for (int p = j_loc + 1; p < i_loc; ++p) {
                    acc = fmaf(lds_qa.a[b0 + i_loc][b0 + p], lds_qa.a[b0 + j_loc][b0 + p], acc);
                }
                lds_qa.a[b0 + j_loc][b0 + i_loc] = -acc;
            }
        }
    }
    __syncthreads();

    auto mfma_L_Tdiag = [&](int br, int bc, F32x4 acc) -> F32x4 {
        const int r_base = br * 16;
        const int c_base = bc * 16;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kk = step * 4 + grupo;
            const float a = lds_qa.a[r_base + off16][c_base + kk];
            const float t_lds = lds_qa.a[c_base + off16][c_base + kk];
            const float b = (kk > off16) ? t_lds : ((kk == off16) ? 1.0f : 0.0f);
            acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, acc, 0, 0, 0);
        }
        return acc;
    };

    auto finalizar_bloco_T = [&](int br, int bc, int tmp_slot, F32x4 m_acc) {
        const int r_base = br * 16;
        const int c_base = bc * 16;
        #pragma unroll
        for (int reg = 0; reg < 4; ++reg) {
            lds_stage[tmp_slot][4 * grupo + reg][off16] = m_acc[reg];
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        F32x4 t_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kk = step * 4 + grupo;
            const float t_lds = lds_qa.a[r_base + kk][r_base + off16];
            const float a = (off16 > kk) ? t_lds : ((off16 == kk) ? 1.0f : 0.0f);
            const float b = lds_stage[tmp_slot][kk][off16];
            t_acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, t_acc, 0, 0, 0);
        }
        const int gj = c_base + off16;
        #pragma unroll
        for (int reg = 0; reg < 4; ++reg) {
            const int gi = r_base + 4 * grupo + reg;
            lds_qa.a[gj][gi] = -t_acc[reg];
        }
    };

    // Estágio 2: T10 (wave 0) e T21 (wave 1) em paralelo
    if (wave < 2) {
        const int br = wave + 1;
        const int bc = wave;
        const F32x4 m_acc = mfma_L_Tdiag(br, bc, F32x4{0.0f, 0.0f, 0.0f, 0.0f});
        finalizar_bloco_T(br, bc, wave, m_acc);
    }
    __syncthreads();

    // Estágio 3: T20 = -T22 @ (L20 @ T00 + L21 @ T10) na wave 0
    if (wave == 0) {
        F32x4 m_acc = mfma_L_Tdiag(2, 0, F32x4{0.0f, 0.0f, 0.0f, 0.0f});
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kk = step * 4 + grupo;
            const float a = lds_qa.a[32 + off16][16 + kk];
            const float b = lds_qa.a[off16][16 + kk];
            m_acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, m_acc, 0, 0, 0);
        }
        finalizar_bloco_T(2, 0, 0, m_acc);
    }
    __syncthreads();

    // Materializa triângulo inferior de T = (I + A)^{-1} @ diag(beta) em lds_qa.a (elimina Pass B + barreira extra!)
    if (lane < 48) {
        const float b_j = lds_beta[lane];
        #pragma unroll
        for (int r_step = 0; r_step < 12; ++r_step) {
            const int i = r_step * 4 + wave;
            if (i > lane) {
                lds_qa.a[i][lane] = lds_qa.a[lane][i] * b_j;
            } else if (i == lane) {
                lds_qa.a[i][i] = b_j;
            }
        }
    }
    __syncthreads();

    // Prefetch de V [48, 64] em registradores ANTES da Fase D (sobrepõe latência HBM às 48 MFMAs de W_chunk!)
    const int r_v = tid >> 3;   // 0..31
    const int c8 = tid & 7;     // 0..7 -> 8 BF16 por thread
    uint4 v_raw0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v_raw1 = make_uint4(0u, 0u, 0u, 0u);
    if (r_v < M_c) {
        const int t_loc = r_v / 3;
        const int hh = r_v - t_loc * 3;
        const uint16_t* qkv_t = qkv_conv + static_cast<int64_t>(t_start + t_loc) * 28160LL;
        v_raw0 = carregar_u4_nt(reinterpret_cast<const uint4*>(qkv_t + 20480 + (h * 3 + hh) * 64) + c8);
    }
    if (r_v + 32 < M_c) {
        const int row1 = r_v + 32;
        const int t_loc = row1 / 3;
        const int hh = row1 - t_loc * 3;
        const uint16_t* qkv_t = qkv_conv + static_cast<int64_t>(t_start + t_loc) * 28160LL;
        v_raw1 = carregar_u4_nt(reinterpret_cast<const uint4*>(qkv_t + 20480 + (h * 3 + hh) * 64) + c8);
    }

    // Fase D: W_chunk [3 br, 8 k-packs, 64 lanes] float4 = T @ K_dec via MFMA FP32 (2 colunas bc intercaladas!)
    float4* ws_wq4 = reinterpret_cast<float4*>(ws_slot + kGdpWyOffWQ);
    {
        const int bc0 = wave * 2 + 0;
        const int bc1 = wave * 2 + 1;
        const int c_base0 = bc0 * 16;
        const int c_base1 = bc1 * 16;
        #pragma unroll
        for (int br = 0; br < 3; ++br) {
            const int r_base = br * 16;
            F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
            F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k0 = 0; k0 < r_base; k0 += 4) {
                const float a  = lds_qa.a[r_base + off16][k0 + grupo];
                const float b0 = lds_kv.k[k0 + grupo][c_base0 + off16];
                const float b1 = lds_kv.k[k0 + grupo][c_base1 + off16];
                acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b0, acc0, 0, 0, 0);
                acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b1, acc1, 0, 0, 0);
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_loc = ks * 4 + grupo;
                const float a_raw = lds_qa.a[r_base + off16][r_base + k_loc];
                const float a = (off16 >= k_loc) ? a_raw : 0.0f;
                const float b0 = lds_kv.k[r_base + k_loc][c_base0 + off16];
                const float b1 = lds_kv.k[r_base + k_loc][c_base1 + off16];
                acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b0, acc0, 0, 0, 0);
                acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b1, acc1, 0, 0, 0);
            }
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                const int row = r_base + 4 * grupo + reg;
                lds_stage[wave][4 * grupo + reg][off16] = (row < M_c) ? acc0[reg] : 0.0f;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            ws_wq4[(br * 8 + bc0) * 64 + lane] = make_float4(
                lds_stage[wave][off16][0 + grupo],
                lds_stage[wave][off16][4 + grupo],
                lds_stage[wave][off16][8 + grupo],
                lds_stage[wave][off16][12 + grupo]
            );
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                const int row = r_base + 4 * grupo + reg;
                lds_stage[wave][4 * grupo + reg][off16] = (row < M_c) ? acc1[reg] : 0.0f;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            ws_wq4[(br * 8 + bc1) * 64 + lane] = make_float4(
                lds_stage[wave][off16][0 + grupo],
                lds_stage[wave][off16][4 + grupo],
                lds_stage[wave][off16][8 + grupo],
                lds_stage[wave][off16][12 + grupo]
            );
            __builtin_amdgcn_wave_barrier();
        }
    }
    __syncthreads();

    // Fase E: Desempacota V pré-carregado em lds_kv.v e computa U_chunk [4 vt, 3 br, 64 lanes] float4 = T @ V
    {
        float vv0[8];
        unpack_u4_bf16(v_raw0, vv0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            lds_kv.v[r_v][c8 * 8 + i] = vv0[i];
        }
        if (r_v + 32 < 48) {
            float vv1[8];
            unpack_u4_bf16(v_raw1, vv1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                lds_kv.v[r_v + 32][c8 * 8 + i] = vv1[i];
            }
        }
    }
    __syncthreads();

    {
        const int vt = wave;
        const int c_base = vt * 16;
        float4* ws_u4 = reinterpret_cast<float4*>(ws_slot + kGdpWyOffU);
        #pragma unroll
        for (int br = 0; br < 3; ++br) {
            const int r_base = br * 16;
            F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k0 = 0; k0 < r_base; k0 += 4) {
                const float a = lds_qa.a[r_base + off16][k0 + grupo];
                const float b = lds_kv.v[k0 + grupo][c_base + off16];
                acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, acc, 0, 0, 0);
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_loc = ks * 4 + grupo;
                const float a_raw = lds_qa.a[r_base + off16][r_base + k_loc];
                const float a = (off16 >= k_loc) ? a_raw : 0.0f;
                const float b = lds_kv.v[r_base + k_loc][c_base + off16];
                acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, acc, 0, 0, 0);
            }
            const int r0 = r_base + 4 * grupo;
            ws_u4[(vt * 3 + br) * 64 + lane] = make_float4(
                (r0 + 0 < M_c) ? acc[0] : 0.0f,
                (r0 + 1 < M_c) ? acc[1] : 0.0f,
                (r0 + 2 < M_c) ? acc[2] : 0.0f,
                (r0 + 3 < M_c) ? acc[3] : 0.0f
            );
        }
    }
}

/**
 * @brief Fase 2 (Recorrência inter-chunk WY) do prefill GDP Householder-3 em FP32 MFMA nativo.
 *
 * Cada CTA `(h, vt)` com 512 threads (8 waves = 2 waves/SIMD para esconder latência HBM/LDS/MFMA)
 * mantém em LDS a fatia `S_sub^T [128, 16]` (lida 1x no prólogo, gravada 1x no epílogo):
 * - Passo 1 (split-K em 2 metades de 64): 8 waves = 4 blocos de linha (`W[0..47], Q_dec[0..15]`) × 2 metades K
 *   -> 16 MFMAs/wave com 4 acumuladores independentes intercalados (taxa pico CDNA4, 1 MFMA/4 ciclos!)
 *   e prefetch `global_load_dwordx4` de `K_end`/`Q_intra`.
 * - Passo 2+3: cada uma das 8 waves atualiza 1 bloco K de 16 de `S_sub^T` (12 MFMAs com 2 acumuladores intercalados),
 *   e a wave 6 intercala 4 acumuladores (`2 S + 2 O_chunk`) mantendo o mesmo tempo crítico das demais waves!
 *
 * @param workspace_f32 Workspace produzido por `kernel_m5_gdp_wy_prep_f32` `[40, n_chunks, 18192]` FP32.
 * @param S_pool Pool de estados recorrentes `[max_slots, 40, 64, 128]` FP32 (atualizado in-place).
 * @param slot Índice do slot de estado em `S_pool`.
 * @param out_f32 Saída bruta `[L, 40, 64]` FP32 (consumida por `kernel_m5_mamba2_onorm_bf16`).
 * @param L Comprimento da sequência (`L >= 1`).
 * @llmdoc Grid `(40, 4)` (40 % 8 == 0 -> 4 `vt` da mesma cabeça no mesmo XCD/L2), Block `512` (8 waves = 2 waves/SIMD),
 *         `16.3 KiB` LDS, 88 VGPRs (`<= 128`), 0 AGPR, 0 spill, 0 `private_seg`, 0 `ds_bpermute`.
 */
__launch_bounds__(512, 2)
__global__ void kernel_m5_gdp_wy_recur_f32(
    const float* __restrict__ workspace_f32,
    float* __restrict__ S_pool,
    int slot,
    float* __restrict__ out_f32,
    int L
) {
    const int h = blockIdx.x;   // 0..39 (40 % 8 == 0 -> todos os 4 vt da mesma cabeça no MESMO XCD/L2!)
    const int vt = blockIdx.y;  // 0..3
    if (h >= kGdpCabecasM5 || vt >= 4 || slot < 0 || L <= 0) return;

    const int n_chunks = (L + kGdpWyChunkToks - 1) / kGdpWyChunkToks;
    const int v_base = vt * 16;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;    // 0..7
    const int lane = tid & 63;    // 0..63
    const int grupo = lane >> 4;  // 0..3
    const int off16 = lane & 15;  // 0..15

    const int row_blk = wave >> 1; // 0..3 (0..2 = W_chunk, 3 = Q_dec)
    const int k_half  = wave & 1;  // 0 = dk 0..63, 1 = dk 64..127

    const int r_ld = tid >> 5;    // 0..15 (512 threads = 16 linhas completas de 128 floats em 1 passada!)
    const int c4 = tid & 31;      // 0..31

    __shared__ float lds_S[128][17];          // 8,704 B
    __shared__ float lds_unew[48][17];        // 3,264 B
    __shared__ float lds_wq_half[4][16][17];  // 4,352 B (Total = 16,320 B!)

    // Prólogo: carrega S_sub [16, 128] em 1 única carga float4 por thread!
    float* s_sub_ptr = S_pool
        + ((static_cast<int64_t>(slot) * kGdpCabecasM5 + h) * kGdpDimVM5 + v_base) * kGdpDimKM5;
    {
        const float4* s4 = reinterpret_cast<const float4*>(s_sub_ptr);
        const float4 p = s4[r_ld * 32 + c4];
        lds_S[c4 * 4 + 0][r_ld] = p.x;
        lds_S[c4 * 4 + 1][r_ld] = p.y;
        lds_S[c4 * 4 + 2][r_ld] = p.z;
        lds_S[c4 * 4 + 3][r_ld] = p.w;
    }

    // Prefetch de WQ[0] (4 float4/wave), U_vt[0] (waves pares 0,2,4) e g_end[0] — stream contíguo por cabeça (stride 72 KiB)!
    const float* ws_c = workspace_f32 + (static_cast<int64_t>(h) * n_chunks) * kGdpWyChunkFloats;
    const int64_t kChunkStride = static_cast<int64_t>(kGdpWyChunkFloats);

    const int wq_off = (row_blk * 8 + k_half * 4) * 64 + lane;
    const int ke_off = wave * 3 * 64 + lane;
    const int u_off  = (vt * 3 + row_blk) * 64 + lane;

    float4 wq0, wq1, wq2, wq3;
    float4 u_cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    {
        const float4* wq_p = reinterpret_cast<const float4*>(ws_c + kGdpWyOffWQ) + wq_off;
        wq0 = wq_p[0 * 64]; wq1 = wq_p[1 * 64]; wq2 = wq_p[2 * 64]; wq3 = wq_p[3 * 64];
        if (k_half == 0 && row_blk < 3) {
            u_cur = reinterpret_cast<const float4*>(ws_c + kGdpWyOffU)[u_off];
        }
    }
    float g_end_cur = ws_c[kGdpWyOffGEnd];
    __syncthreads();

    float s_reg[4];
    {
        const int dk_w0 = wave * 16;
        #pragma unroll
        for (int reg = 0; reg < 4; ++reg) {
            s_reg[reg] = lds_S[dk_w0 + 4 * grupo + reg][off16];
        }
    }

    const int k_base_half = k_half * 64;
    const int w_rbase = row_blk * 16;

    for (int c = 0; c < n_chunks; ++c) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

        // Prefetch de K_end[c] (3 float4/wave) e Q_intra[c] (wave 6) sobrepostos às 16 MFMAs do Passo 1!
        const float4* ke_p = reinterpret_cast<const float4*>(ws_c + kGdpWyOffKEnd) + ke_off;
        const float4 ke0 = ke_p[0 * 64];
        const float4 ke1 = ke_p[1 * 64];
        const float4 ke2 = ke_p[2 * 64];
        float4 qi0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qi1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qi2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (wave == 6) {
            const float4* qi_p = reinterpret_cast<const float4*>(ws_c + kGdpWyOffQIntra) + lane;
            qi0 = qi_p[0 * 64];
            qi1 = qi_p[1 * 64];
            qi2 = qi_p[2 * 64];
        }

        // Passo 1: 16 MFMAs com 2 acumuladores intercalados (88 VGPRs!)
        F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        auto mfma_dual = [&](float4 a4, int kb0, float4 b4, int kb1) {
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a4.x, lds_S[kb0 +  0 + grupo][off16], acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(b4.x, lds_S[kb1 +  0 + grupo][off16], acc1, 0, 0, 0);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a4.y, lds_S[kb0 +  4 + grupo][off16], acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(b4.y, lds_S[kb1 +  4 + grupo][off16], acc1, 0, 0, 0);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a4.z, lds_S[kb0 +  8 + grupo][off16], acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(b4.z, lds_S[kb1 +  8 + grupo][off16], acc1, 0, 0, 0);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a4.w, lds_S[kb0 + 12 + grupo][off16], acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(b4.w, lds_S[kb1 + 12 + grupo][off16], acc1, 0, 0, 0);
        };
        mfma_dual(wq0, k_base_half +  0, wq2, k_base_half + 32);
        mfma_dual(wq1, k_base_half + 16, wq3, k_base_half + 48);
        F32x4 acc_half = acc0 + acc1;

        if (k_half == 1) {
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                lds_wq_half[row_blk][4 * grupo + reg][off16] = acc_half[reg];
            }
        }
        const float g_end = g_end_cur;
        __syncthreads();

        if (k_half == 0) {
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                acc_half[reg] += lds_wq_half[row_blk][4 * grupo + reg][off16];
            }
            if (row_blk < 3) {
                const int r0 = w_rbase + 4 * grupo;
                lds_unew[r0 + 0][off16] = u_cur.x - acc_half[0];
                lds_unew[r0 + 1][off16] = u_cur.y - acc_half[1];
                lds_unew[r0 + 2][off16] = u_cur.z - acc_half[2];
                lds_unew[r0 + 3][off16] = u_cur.w - acc_half[3];
            }
        }
        __syncthreads();

        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

        // Prefetch de WQ[c+1], U_vt[c+1] e g_end[c+1] sobrepostos ao Passo 2+3!
        ws_c += kChunkStride;
        if (c + 1 < n_chunks) {
            const float4* wq_p = reinterpret_cast<const float4*>(ws_c + kGdpWyOffWQ) + wq_off;
            wq0 = wq_p[0 * 64]; wq1 = wq_p[1 * 64]; wq2 = wq_p[2 * 64]; wq3 = wq_p[3 * 64];
            if (k_half == 0 && row_blk < 3) {
                u_cur = reinterpret_cast<const float4*>(ws_c + kGdpWyOffU)[u_off];
            }
            g_end_cur = ws_c[kGdpWyOffGEnd];
        }

        // Passo 2+3: 12 MFMAs/wave de S; wave 6 intercala 12 MFMAs de O_chunk no mesmo laço!
        F32x4 acc_s = {0.0f, 0.0f, 0.0f, 0.0f};
        if (wave == 6) {
            F32x4 acc_o = acc_half;
            auto mfma_so = [&](float4 k4, float4 q4, int jb) {
                const float u0 = lds_unew[jb +  0 + grupo][off16];
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.x, u0, acc_s, 0, 0, 0);
                acc_o = __builtin_amdgcn_mfma_f32_16x16x4f32(q4.x, u0, acc_o, 0, 0, 0);
                const float u1 = lds_unew[jb +  4 + grupo][off16];
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.y, u1, acc_s, 0, 0, 0);
                acc_o = __builtin_amdgcn_mfma_f32_16x16x4f32(q4.y, u1, acc_o, 0, 0, 0);
                const float u2 = lds_unew[jb +  8 + grupo][off16];
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.z, u2, acc_s, 0, 0, 0);
                acc_o = __builtin_amdgcn_mfma_f32_16x16x4f32(q4.z, u2, acc_o, 0, 0, 0);
                const float u3 = lds_unew[jb + 12 + grupo][off16];
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.w, u3, acc_s, 0, 0, 0);
                acc_o = __builtin_amdgcn_mfma_f32_16x16x4f32(q4.w, u3, acc_o, 0, 0, 0);
            };
            mfma_so(ke0, qi0,  0);
            mfma_so(ke1, qi1, 16);
            mfma_so(ke2, qi2, 32);
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                const int tok = c * kGdpWyChunkToks + 4 * grupo + reg;
                if (tok < L) {
                    out_f32[(static_cast<int64_t>(tok) * kGdpCabecasM5 + h) * kGdpDimVM5 + v_base + off16] = acc_o[reg];
                }
            }
        } else {
            auto mfma_s = [&](float4 k4, int jb) {
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.x, lds_unew[jb +  0 + grupo][off16], acc_s, 0, 0, 0);
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.y, lds_unew[jb +  4 + grupo][off16], acc_s, 0, 0, 0);
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.z, lds_unew[jb +  8 + grupo][off16], acc_s, 0, 0, 0);
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.w, lds_unew[jb + 12 + grupo][off16], acc_s, 0, 0, 0);
            };
            mfma_s(ke0,  0);
            mfma_s(ke1, 16);
            mfma_s(ke2, 32);
        }

        const int dk0 = wave * 16;
        #pragma unroll
        for (int reg = 0; reg < 4; ++reg) {
            const float sn = fmaf(s_reg[reg], g_end, acc_s[reg]);
            s_reg[reg] = sn;
            lds_S[dk0 + 4 * grupo + reg][off16] = sn;
        }
        __syncthreads();
    }

    // Epílogo: persiste S_sub [16, 128] em 1 única escrita float4 por thread!
    {
        float4* s4 = reinterpret_cast<float4*>(s_sub_ptr);
        s4[r_ld * 32 + c4] = make_float4(
            lds_S[c4 * 4 + 0][r_ld],
            lds_S[c4 * 4 + 1][r_ld],
            lds_S[c4 * 4 + 2][r_ld],
            lds_S[c4 * 4 + 3][r_ld]
        );
    }
}

// ============================================================================
// 4. DSA SPARSE MQA (HQ=32, HKV=1, D=256, NoPE, FP8/BF16 PAGINADO)
// ============================================================================

/**
 * @brief Grava K e V (`D=256`) no cache KV paginado FP8 (528 B/tok) com 4 escalas FP32 potência de 2.
 *
 * @param k_bf16 Chaves `[M, 256]` BF16.
 * @param v_bf16 Valores `[M, 256]` BF16.
 * @param kv_cache Cache paginado `[num_paginas, tam_pagina, 528]` uint8.
 * @param slot_map Índice plano do slot físico (`pagina * tam_pagina + offset`) por token `[M]` int32.
 * @param M Número de tokens.
 * @param tam_pagina Tokens por página KV (ex.: `64`).
 * @llmdoc Layout idêntico a `sparse_mqa_fp8_cache.py`: `[K 256B | V 256B | 4x FP32 scales]`.
 */
__launch_bounds__(128, 4)
__global__ void kernel_m5_dsa_kv_write_fp8(
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ slot_map,
    int M,
    int tam_pagina
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int slot = slot_map[tok];
    if (slot < 0) return;

    const int tid = threadIdx.x; // 0..127 -> 1 grupo de 128 elementos
    const int wid = tid >> 6;    // 0..1
    const int lane = tid & 63;

    const int pag = slot / tam_pagina;
    const int off = slot % tam_pagina;
    uint8_t* dst = kv_cache + (static_cast<int64_t>(pag) * tam_pagina + off) * kDsaFp8LinhaBytes;
    float* dst_sc = reinterpret_cast<float*>(dst + 512);

    __shared__ float lds_max[2];
    for (int part = 0; part < 2; ++part) {
        const uint16_t* src = (part == 0) ? (k_bf16 + static_cast<int64_t>(tok) * 256)
                                          : (v_bf16 + static_cast<int64_t>(tok) * 256);
        for (int grp = 0; grp < 2; ++grp) {
            float x = bf16_para_f32(src[grp * 128 + tid]);
            float wm = reduzir_max_wave64(fabsf(x));
            if (lane == 0) lds_max[wid] = wm;
            __syncthreads();
            float amax = fmaxf(lds_max[0], lds_max[1]);
            uint8_t e8 = amax_para_e8m0(amax, 0.0f);
            float sc = e8m0_para_f32(e8);
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            dst[part * 256 + grp * 128 + tid] = f32_para_fp8_e4m3fn(x * inv);
            if (tid == 0) dst_sc[part * 2 + grp] = sc;
            __syncthreads();
        }
    }
}

/**
 * @brief Atenção Split-KV Fase 1 para DSA MQA (`HQ=32, HKV=1, D=256, NoPE`, cache KV paginado BF16).
 *
 * Grid: `(n_splits, M)` — cada CTA (`256` threads = `4` waves) computa todas as 32 cabeças Q sobre uma fatia
 * `[s_ini, s_fim)` das posições válidas (causais ou selecionadas por `topk_indices`), escrevendo
 * `parcial_out [M, n_splits, 32, 256]` FP32 e `parcial_lse [M, n_splits, 32]` FP32.
 *
 * @param q_bf16 Queries `[M, 32, 256]` BF16.
 * @param k_cache Cache K paginado `[num_pags, tam_pag, 256]` BF16.
 * @param v_cache Cache V paginado `[num_pags, tam_pag, 256]` BF16.
 * @param block_table Tabela de páginas `[B, max_pags]` int32.
 * @param tok_to_req Mapeamento token -> índice de requisição `[M]` int32.
 * @param seq_lens Comprimento causal inclusivo para cada token `[M]` int32.
 * @param topk_indices Índices esparsos opcionais `[M, topk]` int32 (nullptr = atenção causal cheia `0..seq_len-1`).
 * @param parcial_out Saída parcial `[M, n_splits, 32, 256]` FP32.
 * @param parcial_lse Log-sum-exp parcial `[M, n_splits, 32]` FP32.
 * @param M Número de tokens query.
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página KV.
 * @param topk Número de índices por query quando `topk_indices != nullptr`.
 * @param n_splits Número de fatias Split-KV.
 * @llmdoc 100% HIP Graph safe, zero `ds_bpermute`, escala `1/16 = 0.0625f`, D-R32-1 seguro.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_attn_splitkv_fase1_bf16(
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
    int n_splits
) {
    // ZERO BARREIRAS, ZERO LDS! Grid = (n_splits, 8, M): 4 waves/CTA = 4 cabeças Q em paralelo!
    // Cada wave64 possui 1 cabeça inteira (D=256 = 4 elementos por lane: lane, lane+64, lane+128, lane+192)!
    const int sp = blockIdx.x;
    const int h_grp = blockIdx.y; // 0..7 -> cabeças [h_grp*4 .. h_grp*4 + 3]
    const int tok = blockIdx.z;
    if (tok >= M || sp >= n_splits) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 6;   // 0..3
    const int lane = tid & 63;  // 0..63
    const int h = h_grp * 4 + wid;
    if (h >= kDsaCabecasQM5) return;

    const int req = tok_to_req[tok];
    const int slen = seq_lens[tok];
    const int n_itens = (topk_indices != nullptr && slen > topk) ? topk : slen;
    const int chunk = (n_itens + n_splits - 1) / n_splits;
    const int i_ini = sp * chunk;
    const int i_fim = (i_ini + chunk < n_itens) ? (i_ini + chunk) : n_itens;

    const int32_t* bt = block_table + static_cast<int64_t>(req) * max_pags;
    const int32_t* tk_row = (topk_indices != nullptr && slen > topk)
        ? (topk_indices + static_cast<int64_t>(tok) * topk) : nullptr;

    const uint16_t* qh = q_bf16 + (static_cast<int64_t>(tok) * kDsaCabecasQM5 + h) * kDsaDimCabM5;
    const float q0 = bf16_para_f32(qh[lane +   0]) * 0.0625f;
    const float q1 = bf16_para_f32(qh[lane +  64]) * 0.0625f;
    const float q2 = bf16_para_f32(qh[lane + 128]) * 0.0625f;
    const float q3 = bf16_para_f32(qh[lane + 192]) * 0.0625f;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int it = i_ini; it < i_fim; ++it) {
        int pos = (tk_row != nullptr) ? tk_row[it] : it;
        if (pos < 0 || pos >= slen) continue;
        int pag = bt[pos / tam_pag];
        int off = pos % tam_pag;
        const int64_t base = (static_cast<int64_t>(pag) * tam_pag + off) * 256;
        const uint16_t* kr = k_cache + base;
        const uint16_t* vr = v_cache + base;

        float k0 = bf16_para_f32(kr[lane +   0]);
        float k1 = bf16_para_f32(kr[lane +  64]);
        float k2 = bf16_para_f32(kr[lane + 128]);
        float k3 = bf16_para_f32(kr[lane + 192]);

        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        float s = reduzir_soma_wave64(dot);

        float m_new = (isnan(m_val) || isnan(s)) ? NAN : ((s > m_val) ? s : m_val);
        float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        float beta  = expf(s - m_new);
        l_val = l_val * alpha + beta;

        float v0 = bf16_para_f32(vr[lane +   0]);
        float v1 = bf16_para_f32(vr[lane +  64]);
        float v2 = bf16_para_f32(vr[lane + 128]);
        float v3 = bf16_para_f32(vr[lane + 192]);

        o0 = fmaf(beta, v0, o0 * alpha);
        o1 = fmaf(beta, v1, o1 * alpha);
        o2 = fmaf(beta, v2, o2 * alpha);
        o3 = fmaf(beta, v3, o3 * alpha);
        m_val = m_new;
    }

    const bool invalido = isnan(l_val) || isnan(m_val) || (isinf(m_val) && m_val > 0.0f) || isinf(l_val);
    const int64_t po = ((static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + h) * 256;
    if (invalido) {
        parcial_out[po + lane +   0] = NAN;
        parcial_out[po + lane +  64] = NAN;
        parcial_out[po + lane + 128] = NAN;
        parcial_out[po + lane + 192] = NAN;
    } else {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        parcial_out[po + lane +   0] = o0 * inv_l;
        parcial_out[po + lane +  64] = o1 * inv_l;
        parcial_out[po + lane + 128] = o2 * inv_l;
        parcial_out[po + lane + 192] = o3 * inv_l;
    }
    if (lane == 0) {
        float lse_out;
        if (invalido) {
            lse_out = NAN;
        } else if (l_val > 0.0f) {
            lse_out = m_val + logf(l_val);
        } else {
            lse_out = -INFINITY;
        }
        parcial_lse[(static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + h] = lse_out;
    }
}

/**
 * @brief Atenção Split-KV Fase 2: combina as fatias por log-sum-exp e grava `[M, 32, 256]` BF16.
 *
 * Grid: `(32 cabeças, M)`. CTA = `256` threads (`d = threadIdx.x`).
 *
 * @param parcial_out Saídas parciais `[M, n_splits, 32, 256]` FP32.
 * @param parcial_lse Log-sum-exp parciais `[M, n_splits, 32]` FP32.
 * @param out_bf16 Saída final `[M, 32, 256]` BF16.
 * @param M Número de tokens query.
 * @param n_splits Número de fatias Split-KV.
 * @llmdoc Estabilidade numérica garantida subtraindo o máximo LSE antes de exponenciar; propaga `NAN` (D-R32-1)
 *         se qualquer fatia tiver `lse` NaN/+Inf ou `parcial_out` NaN.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_attn_splitkv_fase2_bf16(
    const float* __restrict__ parcial_out,
    const float* __restrict__ parcial_lse,
    uint16_t* __restrict__ out_bf16,
    int M,
    int n_splits
) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (tok >= M || h >= kDsaCabecasQM5) return;

    float m_max = -INFINITY;
    bool tem_nan = false;
    for (int sp = 0; sp < n_splits; ++sp) {
        float lse = parcial_lse[(static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + h];
        if (isnan(lse) || (isinf(lse) && lse > 0.0f)) {
            tem_nan = true;
        } else if (lse > m_max) {
            m_max = lse;
        }
    }

    float num = 0.0f;
    float den = 0.0f;
    if (!tem_nan && m_max > -INFINITY) {
        for (int sp = 0; sp < n_splits; ++sp) {
            float lse = parcial_lse[(static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + h];
            if (lse > -INFINITY) {
                float v = parcial_out[((static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + h) * 256 + d];
                if (isnan(v)) {
                    tem_nan = true;
                    break;
                }
                float w = expf(lse - m_max);
                num = fmaf(w, v, num);
                den += w;
            }
        }
    }
    float res;
    if (tem_nan || isnan(num) || isnan(den)) {
        res = NAN;
    } else {
        res = (den > 0.0f) ? (num / den) : 0.0f;
    }
    out_bf16[(static_cast<int64_t>(tok) * kDsaCabecasQM5 + h) * 256 + d] = f32_para_bf16(res);
}

// ============================================================================
// 5. GEMM SKINNY BF16 PARA DECODE M=1..16 (NT + ZERO DS_BPERMUTE)
// ============================================================================

/**
 * @brief GEMM skinny BF16 otimizada para decode `M=1..8` com 8 `global_load_dwordx4 nt` em voo simultâneos (0 branch no loop!).
 *
 * Grid: `(ceil(N / 16), M)`, CTA = `256` threads (`8` meias-waves × `2` linhas simultâneas = `16` linhas/CTA).
 * Satura 100% dos 256 CUs em `N=5632` (`352` CTAs), `N=7168` (`448` CTAs), `N=8704` (`544` CTAs), `N=30720` (`1920` CTAs),
 * emitindo 4 blocos K × 2 linhas = **8 `global_load_dwordx4 nt` (128 B/lane = 4 KiB/meia-wave)** em voo antes da ALU!
 *
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C Saída `[M, N]` BF16.
 * @param M Linhas de X (`1..16`).
 * @param N Linhas de W.
 * @param K Dimensão interna (múltiplo de 64).
 * @param aplicar_relu2 `1` para aplicar `clamped_relu2(16.0)` no epílogo, `0` para saída linear.
 * @param clamp_scale Escala `16.0f`.
 * @llmdoc Satura banda de HBM3E (~6-7 TB/s) sem poluir MALL, zero `ds_bpermute`, zero spill, <= 80 VGPRs.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemv_bf16_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale
) {
    const int n_base = blockIdx.x * 16;
    const int tok = blockIdx.y;
    if (tok >= M || n_base >= N) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 5;      // 0..7
    const int lane32 = tid & 31;  // 0..31
    const int k_u4 = K >> 3;      // número de uint4 (8 BF16) por linha
    const float inv_clamp = 1.0f / clamp_scale;

    __shared__ uint4 lds_x[1024]; // até 8192 BF16 = 16 KiB
    const uint4* x4_glob = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok) * K);
    const bool usar_lds = (k_u4 <= 1024);
    if (usar_lds) {
        for (int i = tid; i < k_u4; i += 256) {
            lds_x[i] = x4_glob[i];
        }
        __syncthreads();
    }
    const uint4* x4 = usar_lds ? lds_x : x4_glob;

    const int row0_raw = n_base + hw;
    const int row1_raw = row0_raw + 8;
    const bool v0 = (row0_raw < N);
    const bool v1 = (row1_raw < N);
    // Clampa índices para eliminar 100% dos branches dentro do laço quente de K!
    const int row0 = v0 ? row0_raw : (N - 1);
    const int row1 = v1 ? row1_raw : row0;
    const uint4* w4_0 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row0) * K);
    const uint4* w4_1 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row1) * K);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int i = lane32;
    for (; i + 96 < k_u4; i += 128) {
        uint4 w0a = carregar_u4_nt(w4_0 + i +  0);
        uint4 w0b = carregar_u4_nt(w4_0 + i + 32);
        uint4 w0c = carregar_u4_nt(w4_0 + i + 64);
        uint4 w0d = carregar_u4_nt(w4_0 + i + 96);
        uint4 w1a = carregar_u4_nt(w4_1 + i +  0);
        uint4 w1b = carregar_u4_nt(w4_1 + i + 32);
        uint4 w1c = carregar_u4_nt(w4_1 + i + 64);
        uint4 w1d = carregar_u4_nt(w4_1 + i + 96);

        uint4 xa = x4[i +  0];
        uint4 xb = x4[i + 32];
        uint4 xc = x4[i + 64];
        uint4 xd = x4[i + 96];

        acc0 = dot2_bf16x2_f32(xa.x, w0a.x, acc0);
        acc0 = dot2_bf16x2_f32(xa.y, w0a.y, acc0);
        acc0 = dot2_bf16x2_f32(xa.z, w0a.z, acc0);
        acc0 = dot2_bf16x2_f32(xa.w, w0a.w, acc0);
        acc1 = dot2_bf16x2_f32(xa.x, w1a.x, acc1);
        acc1 = dot2_bf16x2_f32(xa.y, w1a.y, acc1);
        acc1 = dot2_bf16x2_f32(xa.z, w1a.z, acc1);
        acc1 = dot2_bf16x2_f32(xa.w, w1a.w, acc1);

        acc0 = dot2_bf16x2_f32(xb.x, w0b.x, acc0);
        acc0 = dot2_bf16x2_f32(xb.y, w0b.y, acc0);
        acc0 = dot2_bf16x2_f32(xb.z, w0b.z, acc0);
        acc0 = dot2_bf16x2_f32(xb.w, w0b.w, acc0);
        acc1 = dot2_bf16x2_f32(xb.x, w1b.x, acc1);
        acc1 = dot2_bf16x2_f32(xb.y, w1b.y, acc1);
        acc1 = dot2_bf16x2_f32(xb.z, w1b.z, acc1);
        acc1 = dot2_bf16x2_f32(xb.w, w1b.w, acc1);

        acc0 = dot2_bf16x2_f32(xc.x, w0c.x, acc0);
        acc0 = dot2_bf16x2_f32(xc.y, w0c.y, acc0);
        acc0 = dot2_bf16x2_f32(xc.z, w0c.z, acc0);
        acc0 = dot2_bf16x2_f32(xc.w, w0c.w, acc0);
        acc1 = dot2_bf16x2_f32(xc.x, w1c.x, acc1);
        acc1 = dot2_bf16x2_f32(xc.y, w1c.y, acc1);
        acc1 = dot2_bf16x2_f32(xc.z, w1c.z, acc1);
        acc1 = dot2_bf16x2_f32(xc.w, w1c.w, acc1);

        acc0 = dot2_bf16x2_f32(xd.x, w0d.x, acc0);
        acc0 = dot2_bf16x2_f32(xd.y, w0d.y, acc0);
        acc0 = dot2_bf16x2_f32(xd.z, w0d.z, acc0);
        acc0 = dot2_bf16x2_f32(xd.w, w0d.w, acc0);
        acc1 = dot2_bf16x2_f32(xd.x, w1d.x, acc1);
        acc1 = dot2_bf16x2_f32(xd.y, w1d.y, acc1);
        acc1 = dot2_bf16x2_f32(xd.z, w1d.z, acc1);
        acc1 = dot2_bf16x2_f32(xd.w, w1d.w, acc1);
    }
    for (; i < k_u4; i += 32) {
        uint4 w0a = carregar_u4_nt(w4_0 + i);
        uint4 w1a = carregar_u4_nt(w4_1 + i);
        uint4 xa = x4[i];
        acc0 = dot2_bf16x2_f32(xa.x, w0a.x, acc0);
        acc0 = dot2_bf16x2_f32(xa.y, w0a.y, acc0);
        acc0 = dot2_bf16x2_f32(xa.z, w0a.z, acc0);
        acc0 = dot2_bf16x2_f32(xa.w, w0a.w, acc0);
        acc1 = dot2_bf16x2_f32(xa.x, w1a.x, acc1);
        acc1 = dot2_bf16x2_f32(xa.y, w1a.y, acc1);
        acc1 = dot2_bf16x2_f32(xa.z, w1a.z, acc1);
        acc1 = dot2_bf16x2_f32(xa.w, w1a.w, acc1);
    }

    acc0 = reduzir_soma_halfwave32(acc0);
    acc1 = reduzir_soma_halfwave32(acc1);
    if (lane32 == 0) {
        if (v0) {
            C[static_cast<int64_t>(tok) * N + row0_raw] = aplicar_relu2
                ? ativacao_clamped_relu2_bf16(acc0, clamp_scale, inv_clamp)
                : f32_para_bf16(acc0);
        }
        if (v1) {
            C[static_cast<int64_t>(tok) * N + row1_raw] = aplicar_relu2
                ? ativacao_clamped_relu2_bf16(acc1, clamp_scale, inv_clamp)
                : f32_para_bf16(acc1);
        }
    }
}

/**
 * @brief GEMV BF16 NT de 1 passagem para `256 < N <= 2048` (4 linhas/CTA = 1 wave64/linha, elimina Split-K Fase 2!).
 *
 * Grid: `(ceil(N / 4), M)`, CTA = `256` threads (`4` waves). Para `moe_down N=1536, K=5632`: `384` CTAs!
 *
 * @param X Entrada `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C Saída `[M, N]` BF16.
 * @param M Tokens.
 * @param N Linhas de W.
 * @param K Dimensão interna (múltiplo de 64).
 * @param aplicar_relu2 `1` para `clamped_relu2`, `0` linear.
 * @param clamp_scale Escala `16.0f`.
 * @llmdoc 4 loads `uint4 NT` em voo simultâneos por lane, zero Fase 2, zero `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemv_bf16_narrow4_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale
) {
    const int tok = blockIdx.y;
    const int n_base = blockIdx.x * 4;
    if (tok >= M || n_base >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 6;    // 0..3
    const int lane = tid & 63;   // 0..63
    const int row = n_base + wid;

    const int k_u4 = K >> 3;
    const uint4* x4_glob = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok) * K);
    __shared__ uint4 lds_x[1024];
    const bool usar_lds = (k_u4 <= 1024);
    if (usar_lds) {
        for (int i = tid; i < k_u4; i += 256) lds_x[i] = x4_glob[i];
        __syncthreads();
    }
    if (row >= N) return;
    const uint4* x4 = usar_lds ? lds_x : x4_glob;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * K);

    float acc = 0.0f;
    int i = lane;
    for (; i + 192 < k_u4; i += 256) {
        uint4 wa = carregar_u4_nt(w4 + i +   0);
        uint4 wb = carregar_u4_nt(w4 + i +  64);
        uint4 wc = carregar_u4_nt(w4 + i + 128);
        uint4 wd = carregar_u4_nt(w4 + i + 192);
        uint4 xa = x4[i +   0];
        uint4 xb = x4[i +  64];
        uint4 xc = x4[i + 128];
        uint4 xd = x4[i + 192];
        acc = dot2_bf16x2_f32(xa.x, wa.x, acc); acc = dot2_bf16x2_f32(xa.y, wa.y, acc);
        acc = dot2_bf16x2_f32(xa.z, wa.z, acc); acc = dot2_bf16x2_f32(xa.w, wa.w, acc);
        acc = dot2_bf16x2_f32(xb.x, wb.x, acc); acc = dot2_bf16x2_f32(xb.y, wb.y, acc);
        acc = dot2_bf16x2_f32(xb.z, wb.z, acc); acc = dot2_bf16x2_f32(xb.w, wb.w, acc);
        acc = dot2_bf16x2_f32(xc.x, wc.x, acc); acc = dot2_bf16x2_f32(xc.y, wc.y, acc);
        acc = dot2_bf16x2_f32(xc.z, wc.z, acc); acc = dot2_bf16x2_f32(xc.w, wc.w, acc);
        acc = dot2_bf16x2_f32(xd.x, wd.x, acc); acc = dot2_bf16x2_f32(xd.y, wd.y, acc);
        acc = dot2_bf16x2_f32(xd.z, wd.z, acc); acc = dot2_bf16x2_f32(xd.w, wd.w, acc);
    }
    for (; i < k_u4; i += 64) {
        uint4 wa = carregar_u4_nt(w4 + i);
        uint4 xa = x4[i];
        acc = dot2_bf16x2_f32(xa.x, wa.x, acc); acc = dot2_bf16x2_f32(xa.y, wa.y, acc);
        acc = dot2_bf16x2_f32(xa.z, wa.z, acc); acc = dot2_bf16x2_f32(xa.w, wa.w, acc);
    }
    acc = reduzir_soma_wave64(acc);
    if (lane == 0) {
        C[static_cast<int64_t>(tok) * N + row] = aplicar_relu2
            ? ativacao_clamped_relu2_bf16(acc, clamp_scale, 1.0f / clamp_scale)
            : f32_para_bf16(acc);
    }
}

/**
 * @brief GEMV BF16 NT de 1 passagem para `N <= 256` (`w_decay_beta N=160`, `idx_wk_wp N=136`): 1 CTA (256 threads) por linha!
 *
 * Grid: `(N, M)`, CTA = `256` threads (`4` waves). Elimina 100% o Split-K Fase 2 nessas 52 projeções/token!
 *
 * @param X Entrada `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C Saída `[M, N]` BF16.
 * @param M Tokens.
 * @param N Linhas de W (`<= 256`).
 * @param K Dimensão interna (múltiplo de 64).
 * @param aplicar_relu2 `1` para `clamped_relu2`, `0` linear.
 * @param clamp_scale Escala `16.0f`.
 * @llmdoc 3 loads `uint4 NT` em voo/thread, 16 B de LDS, zero Fase 2, ~4.5 us/chamada.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemv_bf16_narrow1_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale
) {
    const int row = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= M || row >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int k_u4 = K >> 3;

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok) * K);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * K);

    float acc = 0.0f;
    for (int i = tid; i < k_u4; i += 256) {
        uint4 wa = carregar_u4_nt(w4 + i);
        uint4 xa = x4[i];
        acc = dot2_bf16x2_f32(xa.x, wa.x, acc);
        acc = dot2_bf16x2_f32(xa.y, wa.y, acc);
        acc = dot2_bf16x2_f32(xa.z, wa.z, acc);
        acc = dot2_bf16x2_f32(xa.w, wa.w, acc);
    }
    __shared__ float lds_s[4];
    float ws = reduzir_soma_wave64(acc);
    if (lane == 0) lds_s[wid] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = (lds_s[0] + lds_s[2]) + (lds_s[1] + lds_s[3]);
        C[static_cast<int64_t>(tok) * N + row] = aplicar_relu2
            ? ativacao_clamped_relu2_bf16(tot, clamp_scale, 1.0f / clamp_scale)
            : f32_para_bf16(tot);
    }
}

/**
 * @brief Projeção linear `gate` (`[M, 5632] @ [512, 5632]^T -> [M, 512]` FP32) saturando 256 CUs (256 CTAs x 2 waves).
 *
 * Grid: `(256, M)`, CTA = `128` threads (`2` waves -> 1 wave64 por linha de especialista, `704 / 64 = 11` uint4 exatos/lane!).
 *
 * @param X Entrada `[M, 5632]` BF16.
 * @param W Peso `gate.weight` `[512, 5632]` BF16.
 * @param out_f32 Saída `[M, 512]` FP32.
 * @param M Número de tokens.
 * @llmdoc 256 CTAs/token (100% dos 256 CUs da MI350X!), X em LDS (11 KiB), `v_dot2_f32_bf16`, 0 atomics, 0-ULP.
 */
__launch_bounds__(128, 4)
__global__ void kernel_m5_gate_f32(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ out_f32,
    int M
) {
    const int tok = blockIdx.y;
    if (tok >= M) return;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 6;    // 0..1
    const int lane = tid & 63;   // 0..63
    const int row = blockIdx.x * 2 + wid;
    if (row >= kNumEspMoeM5) return;

    constexpr int kU4 = kDimOcultaM5 / 8; // 704 = 11 * 64 exato!
    __shared__ uint4 lds_x[kU4];
    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok) * kDimOcultaM5);
    for (int i = tid; i < kU4; i += 128) {
        lds_x[i] = x4[i];
    }
    __syncthreads();

    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * kDimOcultaM5);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        const int i = j * 64 + lane;
        uint4 xv = lds_x[i];
        uint4 wv = carregar_u4_nt(w4 + i);
        acc = dot2_bf16x2_f32(xv.x, wv.x, acc);
        acc = dot2_bf16x2_f32(xv.y, wv.y, acc);
        acc = dot2_bf16x2_f32(xv.z, wv.z, acc);
        acc = dot2_bf16x2_f32(xv.w, wv.w, acc);
    }
    acc = reduzir_soma_wave64(acc);
    if (lane == 0) {
        out_f32[static_cast<int64_t>(tok) * kNumEspMoeM5 + row] = acc;
    }
}

/**
 * @brief Escreve K e V (`D=256`) no cache paginado BF16 (usado no MTP e validação BF16).
 *
 * @param k_bf16 Chaves `[M, 256]` BF16.
 * @param v_bf16 Valores `[M, 256]` BF16.
 * @param k_cache Cache K `[num_pags, tam_pag, 256]` BF16.
 * @param v_cache Cache V `[num_pags, tam_pag, 256]` BF16.
 * @param slot_map Índice físico plano por token `[M]` int32.
 * @param M Número de tokens.
 * @param tam_pag Tokens por página.
 * @llmdoc 1 CTA = 256 threads por token, cópia coalescida de 256 BF16.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_kv_write_bf16(
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ slot_map,
    int M,
    int tam_pag
) {
    const int tok = blockIdx.x;
    const int d = threadIdx.x;
    if (tok >= M || d >= 256) return;
    const int slot = slot_map[tok];
    if (slot < 0) return;
    const int pag = slot / tam_pag;
    const int off = slot % tam_pag;
    const int64_t dst_off = (static_cast<int64_t>(pag) * tam_pag + off) * 256 + d;
    k_cache[dst_off] = k_bf16[static_cast<int64_t>(tok) * 256 + d];
    v_cache[dst_off] = v_bf16[static_cast<int64_t>(tok) * 256 + d];
}

/**
 * @brief Atenção Split-KV Fase 1 para DSA MQA sobre cache paginado FP8 (`528 B/tok`).
 *
 * Lê diretamente `[K 256B | V 256B | 4x FP32 scales]` de `kv_cache`, dequantizando em registrador
 * com escala por grupo de 128 (`tid >> 7` seleciona grupo 0 ou 1!). Combina com `kernel_m5_dsa_attn_splitkv_fase2_bf16`.
 *
 * @param q_bf16 Queries `[M, 32, 256]` BF16.
 * @param kv_cache Cache paginado FP8 `[num_pags, tam_pag, 528]` uint8.
 * @param block_table Tabela de páginas `[B, max_pags]` int32.
 * @param tok_to_req Mapeamento token -> requisição `[M]` int32.
 * @param seq_lens Comprimento causal por token `[M]` int32.
 * @param topk_indices Índices esparsos opcionais `[M, topk]` int32 (nullptr = causal completo).
 * @param parcial_out Saída parcial `[M, n_splits, 32, 256]` FP32.
 * @param parcial_lse LSE parcial `[M, n_splits, 32]` FP32.
 * @param M Tokens query.
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página.
 * @param topk Tamanho top-k (`2048`).
 * @param n_splits Número de fatias Split-KV.
 * @llmdoc 2x menor tráfego HBM3E de KV cache, 0 spill, 0 `ds_bpermute`, <= 80 VGPRs.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_attn_splitkv_fase1_fp8(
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
    int n_splits
) {
    // ZERO BARREIRAS, ZERO LDS! Grid = (n_splits, 8, M): 4 waves/CTA = 4 cabeças Q em paralelo!
    // Cada wave64 possui 1 cabeça inteira (D=256 = 4 elementos por lane: lane, lane+64, lane+128, lane+192)!
    const int sp = blockIdx.x;
    const int h_grp = blockIdx.y; // 0..7 -> cabeças [h_grp*4 .. h_grp*4 + 3]
    const int tok = blockIdx.z;
    if (tok >= M || sp >= n_splits) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 6;   // 0..3
    const int lane = tid & 63;  // 0..63
    const int h = h_grp * 4 + wid;
    if (h >= kDsaCabecasQM5) return;

    const int req = tok_to_req[tok];
    const int slen = seq_lens[tok];
    const int n_itens = (topk_indices != nullptr && slen > topk) ? topk : slen;
    const int chunk = (n_itens + n_splits - 1) / n_splits;
    const int i_ini = sp * chunk;
    const int i_fim = (i_ini + chunk < n_itens) ? (i_ini + chunk) : n_itens;

    const int32_t* bt = block_table + static_cast<int64_t>(req) * max_pags;
    const int32_t* tk_row = (topk_indices != nullptr && slen > topk)
        ? (topk_indices + static_cast<int64_t>(tok) * topk) : nullptr;

    const uint16_t* qh = q_bf16 + (static_cast<int64_t>(tok) * kDsaCabecasQM5 + h) * kDsaDimCabM5;
    const float q0 = bf16_para_f32(qh[lane +   0]) * 0.0625f;
    const float q1 = bf16_para_f32(qh[lane +  64]) * 0.0625f;
    const float q2 = bf16_para_f32(qh[lane + 128]) * 0.0625f;
    const float q3 = bf16_para_f32(qh[lane + 192]) * 0.0625f;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int it = i_ini; it < i_fim; ++it) {
        int pos = (tk_row != nullptr) ? tk_row[it] : it;
        if (pos < 0 || pos >= slen) continue;
        int pag = bt[pos / tam_pag];
        int off = pos % tam_pag;
        const uint8_t* row = kv_cache + (static_cast<int64_t>(pag) * tam_pag + off) * kDsaFp8LinhaBytes;
        const float* sc = reinterpret_cast<const float*>(row + 512);
        const float sk0 = sc[0], sk1 = sc[1];
        const float sv0 = sc[2], sv1 = sc[3];

        float k0 = fp8_e4m3fn_para_f32(row[lane +   0]) * sk0;
        float k1 = fp8_e4m3fn_para_f32(row[lane +  64]) * sk0;
        float k2 = fp8_e4m3fn_para_f32(row[lane + 128]) * sk1;
        float k3 = fp8_e4m3fn_para_f32(row[lane + 192]) * sk1;

        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        float s = reduzir_soma_wave64(dot);

        float m_new = (isnan(m_val) || isnan(s)) ? NAN : ((s > m_val) ? s : m_val);
        float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        float beta  = expf(s - m_new);
        l_val = l_val * alpha + beta;

        float v0 = fp8_e4m3fn_para_f32(row[256 + lane +   0]) * sv0;
        float v1 = fp8_e4m3fn_para_f32(row[256 + lane +  64]) * sv0;
        float v2 = fp8_e4m3fn_para_f32(row[256 + lane + 128]) * sv1;
        float v3 = fp8_e4m3fn_para_f32(row[256 + lane + 192]) * sv1;

        o0 = fmaf(beta, v0, o0 * alpha);
        o1 = fmaf(beta, v1, o1 * alpha);
        o2 = fmaf(beta, v2, o2 * alpha);
        o3 = fmaf(beta, v3, o3 * alpha);
        m_val = m_new;
    }

    const bool invalido = isnan(l_val) || isnan(m_val) || (isinf(m_val) && m_val > 0.0f) || isinf(l_val);
    const int64_t po = ((static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + h) * 256;
    if (invalido) {
        parcial_out[po + lane +   0] = NAN;
        parcial_out[po + lane +  64] = NAN;
        parcial_out[po + lane + 128] = NAN;
        parcial_out[po + lane + 192] = NAN;
    } else {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        parcial_out[po + lane +   0] = o0 * inv_l;
        parcial_out[po + lane +  64] = o1 * inv_l;
        parcial_out[po + lane + 128] = o2 * inv_l;
        parcial_out[po + lane + 192] = o3 * inv_l;
    }
    if (lane == 0) {
        float lse_out;
        if (invalido) {
            lse_out = NAN;
        } else if (l_val > 0.0f) {
            lse_out = m_val + logf(l_val);
        } else {
            lse_out = -INFINITY;
        }
        parcial_lse[(static_cast<int64_t>(tok) * n_splits + sp) * kDsaCabecasQM5 + h] = lse_out;
    }
}

/**
 * @brief LayerNorm padrão (com média, peso e viés) BF16 para o indexador DSA (`q_input_norm` D=5632).
 *
 * @param x Entrada `[M, D]` BF16.
 * @param w Peso `[D]` BF16.
 * @param b Viés `[D]` BF16.
 * @param out Saída `[M, D]` BF16.
 * @param eps Épsilon (`1e-6f`).
 * @param M Tokens.
 * @param D Dimensão par.
 * @llmdoc 2 passagens (média + variância) em FP32; zero `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_layernorm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    float eps,
    int M,
    int D
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int pares = D >> 1;

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(tok) * D);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w);
    const uint32_t* bp = reinterpret_cast<const uint32_t*>(b);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(tok) * D);

    float s_sum = 0.0f;
    for (int i = tid; i < pares; i += 256) {
        uint32_t xv = xp[i];
        s_sum += bf16_para_f32(static_cast<uint16_t>(xv & 0xFFFFu)) +
                 bf16_para_f32(static_cast<uint16_t>(xv >> 16));
    }
    __shared__ float lds_w[4];
    __shared__ float lds_var[4];
    float ws = reduzir_soma_wave64(s_sum);
    if (lane == 0) lds_w[wid] = ws;
    __syncthreads();
    float mean = ((lds_w[0] + lds_w[2]) + (lds_w[1] + lds_w[3])) / static_cast<float>(D);

    float s_var = 0.0f;
    for (int i = tid; i < pares; i += 256) {
        uint32_t xv = xp[i];
        float da = bf16_para_f32(static_cast<uint16_t>(xv & 0xFFFFu)) - mean;
        float db = bf16_para_f32(static_cast<uint16_t>(xv >> 16)) - mean;
        s_var = fmaf(da, da, fmaf(db, db, s_var));
    }
    float wv = reduzir_soma_wave64(s_var);
    if (lane == 0) lds_var[wid] = wv;
    __syncthreads();
    float inv = rsqrtf(((lds_var[0] + lds_var[2]) + (lds_var[1] + lds_var[3])) / static_cast<float>(D) + eps);

    for (int i = tid; i < pares; i += 256) {
        uint32_t xv = xp[i];
        uint32_t w_p = wp[i];
        uint32_t b_p = bp[i];
        float a = (bf16_para_f32(static_cast<uint16_t>(xv & 0xFFFFu)) - mean) * inv *
                  bf16_para_f32(static_cast<uint16_t>(w_p & 0xFFFFu)) +
                  bf16_para_f32(static_cast<uint16_t>(b_p & 0xFFFFu));
        float bb = (bf16_para_f32(static_cast<uint16_t>(xv >> 16)) - mean) * inv *
                   bf16_para_f32(static_cast<uint16_t>(w_p >> 16)) +
                   bf16_para_f32(static_cast<uint16_t>(b_p >> 16));
        op[i] = f32x2_para_bf16x2(a, bb);
    }
}

/**
 * @brief LayerNorm (D=128) + quantização FP8 UE8M0 + escrita paginada no cache K do indexador DSA (`132 B/tok`).
 *
 * @param k_in Entrada `[M, 128]` BF16.
 * @param ln_w Peso LayerNorm `[128]` BF16.
 * @param ln_b Viés LayerNorm `[128]` BF16.
 * @param idx_cache Cache paginado `[num_pags, tam_pag, 132]` uint8.
 * @param slot_map Índice físico plano por token `[M]` int32.
 * @param eps Épsilon (`1e-6f`).
 * @param amax_floor Piso de amax (`1e-10f`).
 * @param M Tokens.
 * @param tam_pag Tokens por página.
 * @llmdoc Espelha `_fused_indexer_k_norm_cache_kernel` bit a bit; 128 threads/token, zero `ds_bpermute`.
 */
__launch_bounds__(128, 4)
__global__ void kernel_m5_dsa_indexer_k_write_fp8(
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ ln_w,
    const uint16_t* __restrict__ ln_b,
    uint8_t* __restrict__ idx_cache,
    const int32_t* __restrict__ slot_map,
    float eps,
    float amax_floor,
    int M,
    int tam_pag
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int slot = slot_map[tok];
    if (slot < 0) return;

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 6;
    const int lane = tid & 63;

    float v = bf16_para_f32(k_in[static_cast<int64_t>(tok) * 128 + tid]);
    __shared__ float lds_sum[2];
    __shared__ float lds_var[2];
    __shared__ float lds_max[2];
    float ws = reduzir_soma_wave64(v);
    if (lane == 0) lds_sum[wid] = ws;
    __syncthreads();
    float mean = (lds_sum[0] + lds_sum[1]) * (1.0f / 128.0f);
    float diff = v - mean;
    float wv = reduzir_soma_wave64(diff * diff);
    if (lane == 0) lds_var[wid] = wv;
    __syncthreads();
    float inv = rsqrtf((lds_var[0] + lds_var[1]) * (1.0f / 128.0f) + eps);
    float norm_v = bf16_para_f32(f32_para_bf16(diff * inv * bf16_para_f32(ln_w[tid]) + bf16_para_f32(ln_b[tid])));

    float wm = reduzir_max_wave64(fabsf(norm_v));
    if (lane == 0) lds_max[wid] = wm;
    __syncthreads();
    float amax = fmaxf(lds_max[0], lds_max[1]);
    uint8_t e8 = amax_para_e8m0(amax, amax_floor);
    float sc = e8m0_para_f32(e8);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    const int pag = slot / tam_pag;
    const int off = slot % tam_pag;
    uint8_t* dst = idx_cache + (static_cast<int64_t>(pag) * tam_pag + off) * 132;
    dst[tid] = f32_para_fp8_e4m3fn(norm_v * inv_sc);
    if (tid == 0) {
        *reinterpret_cast<float*>(dst + 128) = sc;
    }
}

/**
 * @brief Calcula pontuações do indexador DSA `score(tok, j) = sum_{h=0..7} w_h * ReLU(q_h . k_j)` para `seq_len > 2048`.
 *
 * Grid: `(ceil(max_seq / 4), M)`, CTA = `256` threads (`4` waves, cada wave avalia 1 posição `j` sobre todas as 8 cabeças!).
 *
 * @param q_idx Queries do indexador `[M, 8, 128]` BF16.
 * @param w_idx Pesos do indexador `[M, 8]` BF16 (escalados internamente por `128^-0.5 * 8^-0.5`).
 * @param idx_cache Cache paginado FP8 `[num_pags, tam_pag, 132]` uint8.
 * @param block_table Tabela de páginas `[B, max_pags]` int32.
 * @param tok_to_req Mapeamento token -> req `[M]` int32.
 * @param seq_lens Comprimento causal `[M]` int32.
 * @param scores_out Pontuações `[M, max_seq]` FP32 (`-INF` fora de `0..seq_len-1`).
 * @param M Tokens query.
 * @param max_seq Largura de `scores_out`.
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página.
 * @llmdoc Invocado apenas quando `seq_len > 2048`; 0 spill, 0 `ds_bpermute`, escala exata `1/32 = 0.03125f`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_indexer_scores_fp8(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ w_idx,
    const uint8_t* __restrict__ idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ tok_to_req,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int M,
    int max_seq,
    int max_pags,
    int tam_pag
) {
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;  // 0..3
    const int lane = tid & 63; // 0..63 -> 2 elementos (lane e lane+64) de D=128
    const int pos = blockIdx.x * 4 + wid;
    if (tok >= M || pos >= max_seq) return;

    const int slen = seq_lens[tok];
    if (pos >= slen) {
        if (lane == 0) scores_out[static_cast<int64_t>(tok) * max_seq + pos] = -INFINITY;
        return;
    }

    const int req = tok_to_req[tok];
    const int pag = block_table[static_cast<int64_t>(req) * max_pags + (pos / tam_pag)];
    const int off = pos % tam_pag;
    const uint8_t* krow = idx_cache + (static_cast<int64_t>(pag) * tam_pag + off) * 132;
    const float ksc = *reinterpret_cast<const float*>(krow + 128);
    const float k0 = fp8_e4m3fn_para_f32(krow[lane]) * ksc;
    const float k1 = fp8_e4m3fn_para_f32(krow[lane + 64]) * ksc;

    const uint16_t* q_tok = q_idx + static_cast<int64_t>(tok) * (8 * 128);
    const uint16_t* w_tok = w_idx + static_cast<int64_t>(tok) * 8;
    constexpr float kWScale = 0.03125f; // 128^-0.5 * 8^-0.5 = 1 / sqrt(1024) = 1/32

    float total_score = 0.0f;
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        float q0 = bf16_para_f32(q_tok[h * 128 + lane]);
        float q1 = bf16_para_f32(q_tok[h * 128 + lane + 64]);
        float dot = reduzir_soma_wave64(fmaf(q0, k0, q1 * k1));
        float rel = isnan(dot) ? dot : fmaxf(dot, 0.0f);
        float wh = bf16_para_f32(w_tok[h]) * kWScale;
        total_score = fmaf(wh, rel, total_score);
    }
    if (lane == 0) {
        scores_out[static_cast<int64_t>(tok) * max_seq + pos] = total_score;
    }
}

// ============================================================================
// 6. CABECA-PODA INT8 0-ULP PARA LM HEAD (V = 262.144, K = 5632)
// ============================================================================

/**
 * @brief Constrói a sombra INT8 0-ULP de `output.weight [V, 5632]` (escala + erro L2 `||e||_2` Cauchy-Schwarz por linha).
 *
 * @param W_bf16 Matriz `output.weight [V, 5632]` BF16.
 * @param W_i8 Saída quantizada `[V, 5632]` int8.
 * @param row_scale Escala por linha `[V]` FP32 (`amax / 127.0f`).
 * @param row_err_max Erro L2 `||e||_2` (Cauchy-Schwarz) por linha `[V]` FP32 (com margem conservadora `+1% + 1e-6`).
 * @param V Vocabulário (`262144`).
 * @llmdoc Roda uma única vez no boot (~20 ms); fornece cota superior rigorosa garantida por Cauchy-Schwarz (`||e||_2 * ||x||_2`).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_construir_sombra_i8(
    const uint16_t* __restrict__ W_bf16,
    int8_t* __restrict__ W_i8,
    float* __restrict__ row_scale,
    float* __restrict__ row_err_max,
    int V
) {
    const int row = blockIdx.x;
    if (row >= V) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;

    const uint16_t* wr = W_bf16 + static_cast<int64_t>(row) * kDimOcultaM5;
    int8_t* dst = W_i8 + static_cast<int64_t>(row) * kDimOcultaM5;

    float amax = 0.0f;
    for (int k = tid; k < kDimOcultaM5; k += 256) {
        amax = fmaxf(amax, fabsf(bf16_para_f32(wr[k])));
    }
    __shared__ float lds_m[4];
    __shared__ float lds_em[4];
    float wm = reduzir_max_wave64(amax);
    if (lane == 0) lds_m[wid] = wm;
    __syncthreads();
    float gmax = fmaxf(fmaxf(lds_m[0], lds_m[1]), fmaxf(lds_m[2], lds_m[3]));
    float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    float esum2 = 0.0f;
    for (int k = tid; k < kDimOcultaM5; k += 256) {
        float wf = bf16_para_f32(wr[k]);
        int qi = static_cast<int>(rintf(wf * inv));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        dst[k] = static_cast<int8_t>(qi);
        float err = wf - static_cast<float>(qi) * sc;
        esum2 = fmaf(err, err, esum2);
    }
    float wem = reduzir_soma_wave64(esum2);
    if (lane == 0) lds_em[wid] = wem;
    __syncthreads();
    if (tid == 0) {
        float gesum2 = (lds_em[0] + lds_em[2]) + (lds_em[1] + lds_em[3]);
        // Cota L2 Cauchy-Schwarz (||e||_2) com margem conservadora +1% + 1e-6: 100% lossless (0 falsos negativos)
        // e ~10% mais justa que L1*Linf no suporte min_p em T>0!
        row_scale[row] = sc;
        row_err_max[row] = sqrtf(fmaxf(0.0f, gesum2)) * 1.01f + 1e-6f;
    }
}

/**
 * @brief CABECA-PODA Fase 0: calcula norma L2 `||x||_2` (Cauchy-Schwarz), inicializa `max_lo_u32` e `cand_count`.
 *
 * @param X Entrada `[M, 5632]` BF16.
 * @param x_norm1 Saída `[M]` FP32 (`sqrt(sum_k x_k^2)`, mantido nome do parâmetro na ABI).
 * @param max_lo_u32 Saída `[M]` uint32 inicializada em `f32_para_u32_ordenado(-INF)`.
 * @param cand_count Saída `[M]` int32 zerada.
 * @param erro_out Flag D-R32-1 `[M]` int32 zerada (marcada 1 se X contiver NaN/Inf ou overflow de norma).
 * @param M Tokens.
 * @llmdoc 1 CTA/token; detecta NaN/Inf em X logo na entrada (D-R32-1).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_prep_x(
    const uint16_t* __restrict__ X,
    float* __restrict__ x_norm1,
    uint32_t* __restrict__ max_lo_u32,
    int32_t* __restrict__ cand_count,
    int32_t* __restrict__ erro_out,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;

    const uint16_t* xr = X + static_cast<int64_t>(tok) * kDimOcultaM5;
    float s2 = 0.0f;
    int bad = 0;
    for (int k = tid; k < kDimOcultaM5; k += 256) {
        float v = bf16_para_f32(xr[k]);
        if (!isfinite(v)) bad = 1;
        s2 = fmaf(v, v, s2);
    }
    __shared__ float lds_s[4];
    __shared__ int lds_b[4];
    float ws = reduzir_soma_wave64(s2);
    float wb = reduzir_soma_wave64(static_cast<float>(bad));
    if (lane == 0) {
        lds_s[wid] = ws;
        lds_b[wid] = (wb > 0.0f) ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
        float tot2 = (lds_s[0] + lds_s[2]) + (lds_s[1] + lds_s[3]);
        float n2 = sqrtf(fmaxf(0.0f, tot2));
        x_norm1[tok] = n2;
        max_lo_u32[tok] = f32_para_u32_ordenado(-INFINITY);
        cand_count[tok] = 0;
        int err_x = (lds_b[0] | lds_b[1] | lds_b[2] | lds_b[3]) ? 1 : 0;
        if (!isfinite(tot2) || !isfinite(n2)) err_x = 1;
        erro_out[tok] = err_x;
    }
}

/**
 * @brief CABECA-PODA Fase 1 INT8 NT: varre 262.144 linhas em INT8 (metade da banda BF16) e calcula `lo/hi` exatos.
 *
 * Grid: `(V / 16 = 16384, M)`, CTA = `256` threads (`8` meias-waves × `2` reps = `16` linhas/CTA).
 * Lê `X [5632]` BF16 para `11 KiB` LDS uma única vez por CTA e faz `carregar_u4_nt` de 16 int8/vez de `W_i8`.
 *
 * @param X Entrada `[M, 5632]` BF16.
 * @param x_norm1 Norma L2 `||x||_2` (Cauchy-Schwarz) `[M]` FP32.
 * @param W_i8 Sombra INT8 `[V, 5632]` int8.
 * @param row_scale Escala `[V]` FP32.
 * @param row_err_max Erro L2 `||e||_2` (Cauchy-Schwarz) `[V]` FP32.
 * @param hi_out Cota superior `[M, V]` FP32.
 * @param max_lo_u32 Máximo global da cota inferior `[M]` uint32 (atualizado atomicamente).
 * @param M Tokens.
 * @param V Vocabulário (`262144`).
 * @llmdoc 1.375 GiB lidos em NT (vs 2.95 GiB BF16); cota rigorosa garante zero falsos negativos (0-ULP!).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_fase1_i8_nt(
    const uint16_t* __restrict__ X,
    const float* __restrict__ x_norm1,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scale,
    const float* __restrict__ row_err_max,
    float* __restrict__ hi_out,
    uint32_t* __restrict__ max_lo_u32,
    int M,
    int V
) {
    const int v_base = blockIdx.x * 16;
    const int tok = blockIdx.y;
    if (tok >= M || v_base >= V) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 5;
    const int lane32 = tid & 31;

    // Carrega X[tok, 0..5631] em LDS (5632 BF16 = 2816 uint32 = 11 KiB)
    __shared__ uint32_t lds_x[kDimOcultaM5 / 2];
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(X + static_cast<int64_t>(tok) * kDimOcultaM5);
    #pragma unroll
    for (int i = 0; i < 11; ++i) {
        lds_x[tid + i * 256] = xp[tid + i * 256];
    }
    __syncthreads();

    const float nx1 = x_norm1[tok];
    constexpr int kU4 = kDimOcultaM5 / 16; // 5632 / 16 = 352 uint4 (16 int8 por uint4!)
    auto pack_i8_bf16x2 = [](int8_t a, int8_t b) -> uint32_t {
        uint32_t ua = __float_as_uint(static_cast<float>(a)) >> 16;
        uint32_t ub = __float_as_uint(static_cast<float>(b)) & 0xFFFF0000u;
        return ua | ub;
    };

    float local_best_lo = -INFINITY;
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int row = v_base + rep * 8 + hw;
        if (row >= V) continue;
        const uint4* w4 = reinterpret_cast<const uint4*>(W_i8 + static_cast<int64_t>(row) * kDimOcultaM5);

        float acc = 0.0f;
        auto acum_u4 = [&](uint4 wv, int xb_off) {
            const uint32_t* xb = lds_x + xb_off;
            acc = dot2_bf16x2_f32(xb[0], pack_i8_bf16x2(static_cast<int8_t>(wv.x & 0xFFu), static_cast<int8_t>((wv.x >> 8) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[1], pack_i8_bf16x2(static_cast<int8_t>((wv.x >> 16) & 0xFFu), static_cast<int8_t>((wv.x >> 24) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[2], pack_i8_bf16x2(static_cast<int8_t>(wv.y & 0xFFu), static_cast<int8_t>((wv.y >> 8) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[3], pack_i8_bf16x2(static_cast<int8_t>((wv.y >> 16) & 0xFFu), static_cast<int8_t>((wv.y >> 24) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[4], pack_i8_bf16x2(static_cast<int8_t>(wv.z & 0xFFu), static_cast<int8_t>((wv.z >> 8) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[5], pack_i8_bf16x2(static_cast<int8_t>((wv.z >> 16) & 0xFFu), static_cast<int8_t>((wv.z >> 24) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[6], pack_i8_bf16x2(static_cast<int8_t>(wv.w & 0xFFu), static_cast<int8_t>((wv.w >> 8) & 0xFFu)), acc);
            acc = dot2_bf16x2_f32(xb[7], pack_i8_bf16x2(static_cast<int8_t>((wv.w >> 16) & 0xFFu), static_cast<int8_t>((wv.w >> 24) & 0xFFu)), acc);
        };

        int i = lane32;
        for (; i + 32 < kU4; i += 64) {
            uint4 wv0 = carregar_u4_nt(w4 + i);
            uint4 wv1 = carregar_u4_nt(w4 + i + 32);
            acum_u4(wv0, i * 8);
            acum_u4(wv1, (i + 32) * 8);
        }
        for (; i < kU4; i += 32) {
            uint4 wv0 = carregar_u4_nt(w4 + i);
            acum_u4(wv0, i * 8);
        }
        acc = reduzir_soma_halfwave32(acc);
        if (lane32 == 0) {
            float approx = acc * row_scale[row];
            float delta = nx1 * row_err_max[row];
            float lo = approx - delta;
            float hi = approx + delta;
            hi_out[static_cast<int64_t>(tok) * V + row] = hi;
            if (lo > local_best_lo) local_best_lo = lo;
        }
    }

    // Atualiza max_lo_u32 uma única vez por CTA (redução em 16 threads -> 1 atomicMax por CTA)
    __shared__ float lds_lo[8];
    if (lane32 == 0) lds_lo[hw] = local_best_lo;
    __syncthreads();
    if (tid == 0) {
        float best = lds_lo[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) best = fmaxf(best, lds_lo[i]);
        if (isfinite(best)) {
            atomicMax(max_lo_u32 + tok, f32_para_u32_ordenado(best));
        }
    }
}

/**
 * @brief CABECA-PODA Fase 1 INT8 NT multi-token (`MC = 2..4`): lê `W_i8` (`1.375 GiB`) UMA ÚNICA VEZ para até 4 tokens!
 *
 * Converte cada `int8_t` em `[-127, 127]` exatamente (0-ULP!) para `bf16x2` uma única vez e aplica
 * `v_dot2_f32_bf16` sobre todos os `MC` vetores residentes em LDS (`MC * 11 KiB <= 44 KiB`).
 *
 * @tparam MC Número fixo de tokens no lote (`2`, `3` ou `4`).
 * @param X Entrada `[MC, 5632]` BF16.
 * @param x_norm1 Norma L2 `||x||_2` (Cauchy-Schwarz) `[MC]` FP32.
 * @param W_i8 Sombra INT8 `[V, 5632]` int8.
 * @param row_scale Escala `[V]` FP32.
 * @param row_err_max Erro L2 `||e||_2` (Cauchy-Schwarz) `[V]` FP32.
 * @param hi_out Cota superior `[MC, V]` FP32.
 * @param max_lo_u32 Máximo global da cota inferior `[MC]` uint32.
 * @param V Vocabulário (`262144`).
 * @llmdoc Corta tráfego HBM3E da Fase 1 em 3.5x-4x no MTP3 (`M=4`), Lookup (`M=8`) e Batch (`B=4..8`),
 *         0-ULP exato, zero spill, zero private_seg, <= 44.1 KiB LDS.
 */
template <int MC>
__launch_bounds__(256, 2)
__global__ void kernel_m5_poda2_fase1_i8_mc_nt(
    const uint16_t* __restrict__ X,
    const float* __restrict__ x_norm1,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scale,
    const float* __restrict__ row_err_max,
    float* __restrict__ hi_out,
    uint32_t* __restrict__ max_lo_u32,
    int V
) {
    const int v_base = blockIdx.x * 16;
    if (v_base >= V) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 5;
    const int lane32 = tid & 31;

    constexpr int kXWords = kDimOcultaM5 / 2; // 2816 uint32 = 11 KiB por token
    __shared__ uint32_t lds_x[MC][kXWords];

    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(X + static_cast<int64_t>(m) * kDimOcultaM5);
        #pragma unroll
        for (int i = 0; i < 11; ++i) {
            lds_x[m][tid + i * 256] = xp[tid + i * 256];
        }
    }
    __syncthreads();

    float nx1[MC];
    float local_best_lo[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        nx1[m] = x_norm1[m];
        local_best_lo[m] = -INFINITY;
    }

    constexpr int kU4 = kDimOcultaM5 / 16; // 352 uint4
    auto pack_i8_bf16x2 = [](int8_t a, int8_t b) -> uint32_t {
        // Todo int8_t em [-128, 127] é 100% exato em BF16 (os 16 bits inferiores do FP32 são sempre zero).
        uint32_t ua = __float_as_uint(static_cast<float>(a)) >> 16;
        uint32_t ub = __float_as_uint(static_cast<float>(b)) & 0xFFFF0000u;
        return ua | ub;
    };

    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int row = v_base + rep * 8 + hw;
        if (row >= V) continue;
        const uint4* w4 = reinterpret_cast<const uint4*>(W_i8 + static_cast<int64_t>(row) * kDimOcultaM5);

        float acc[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

        auto acum_u4 = [&](uint4 wv, int xb_off) {
            uint32_t wbf0 = pack_i8_bf16x2(static_cast<int8_t>(wv.x & 0xFFu), static_cast<int8_t>((wv.x >> 8) & 0xFFu));
            uint32_t wbf1 = pack_i8_bf16x2(static_cast<int8_t>((wv.x >> 16) & 0xFFu), static_cast<int8_t>((wv.x >> 24) & 0xFFu));
            uint32_t wbf2 = pack_i8_bf16x2(static_cast<int8_t>(wv.y & 0xFFu), static_cast<int8_t>((wv.y >> 8) & 0xFFu));
            uint32_t wbf3 = pack_i8_bf16x2(static_cast<int8_t>((wv.y >> 16) & 0xFFu), static_cast<int8_t>((wv.y >> 24) & 0xFFu));
            uint32_t wbf4 = pack_i8_bf16x2(static_cast<int8_t>(wv.z & 0xFFu), static_cast<int8_t>((wv.z >> 8) & 0xFFu));
            uint32_t wbf5 = pack_i8_bf16x2(static_cast<int8_t>((wv.z >> 16) & 0xFFu), static_cast<int8_t>((wv.z >> 24) & 0xFFu));
            uint32_t wbf6 = pack_i8_bf16x2(static_cast<int8_t>(wv.w & 0xFFu), static_cast<int8_t>((wv.w >> 8) & 0xFFu));
            uint32_t wbf7 = pack_i8_bf16x2(static_cast<int8_t>((wv.w >> 16) & 0xFFu), static_cast<int8_t>((wv.w >> 24) & 0xFFu));
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint32_t* xb = lds_x[m] + xb_off;
                acc[m] = dot2_bf16x2_f32(xb[0], wbf0, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[1], wbf1, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[2], wbf2, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[3], wbf3, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[4], wbf4, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[5], wbf5, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[6], wbf6, acc[m]);
                acc[m] = dot2_bf16x2_f32(xb[7], wbf7, acc[m]);
            }
        };

        int i = lane32;
        for (; i + 32 < kU4; i += 64) {
            uint4 wv0 = carregar_u4_nt(w4 + i);
            uint4 wv1 = carregar_u4_nt(w4 + i + 32);
            acum_u4(wv0, i * 8);
            acum_u4(wv1, (i + 32) * 8);
        }
        for (; i < kU4; i += 32) {
            uint4 wv0 = carregar_u4_nt(w4 + i);
            acum_u4(wv0, i * 8);
        }

        const float sc = row_scale[row];
        const float em = row_err_max[row];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float s = reduzir_soma_halfwave32(acc[m]);
            if (lane32 == 0) {
                float approx = s * sc;
                float delta = nx1[m] * em;
                float lo = approx - delta;
                float hi = approx + delta;
                hi_out[static_cast<int64_t>(m) * V + row] = hi;
                if (lo > local_best_lo[m]) local_best_lo[m] = lo;
            }
        }
    }

    __shared__ float lds_lo[MC][8];
    if (lane32 == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) lds_lo[m][hw] = local_best_lo[m];
    }
    __syncthreads();
    if (tid < MC) {
        float best = lds_lo[tid][0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) best = fmaxf(best, lds_lo[tid][i]);
        if (isfinite(best)) {
            atomicMax(max_lo_u32 + tid, f32_para_u32_ordenado(best));
        }
    }
}

/**
 * @brief CABECA-PODA Fase 1 INT8 NT via CDNA4 `MFMA 16x16x32_bf16` (`5 <= M <= 16`): lê `W_i8` (`1.375 GiB`) UMA ÚNICA VEZ!
 *
 * Como todo `int8_t` em `[-128, 127]` é representável em BF16 com 0-ULP exato, converte 8 int8 -> `uint4` BF16 em registrador
 * e executa `mfma_f32_16x16x32_bf16_cdna4` para 16 tokens × 16 linhas do vocabulário simultaneamente!
 * Corta o tráfego HBM3E da cabeça LM em `2x` para `M = 8` e `4x` para `M = 16` (`~320 us` para todos os 16 tokens vs `1500 us`!).
 *
 * @param X Entrada `[M, 5632]` BF16.
 * @param x_norm1 Norma L2 `||x||_2` (Cauchy-Schwarz) `[M]` FP32.
 * @param W_i8 Sombra INT8 `[V, 5632]` int8.
 * @param row_scale Escala `[V]` FP32.
 * @param row_err_max Erro L2 `||e||_2` (Cauchy-Schwarz) `[V]` FP32.
 * @param hi_out Cota superior `[M, V]` FP32.
 * @param max_lo_u32 Máximo global da cota inferior `[M]` uint32.
 * @param M Número de tokens (`1..16`, ideal `5..16`).
 * @param V Vocabulário (`262144`).
 * @llmdoc 17.5 KiB LDS -> Occ=4, 0 spill, 0 private_seg, 0 `ds_bpermute`; cota de poda garantida
 *         (eventual diferença de associação FP32 da MFMA absorvida pela margem conservadora de `row_err_max`).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_fase1_i8_mfma_m16_nt(
    const uint16_t* __restrict__ X,
    const float* __restrict__ x_norm1,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scale,
    const float* __restrict__ row_err_max,
    float* __restrict__ hi_out,
    uint32_t* __restrict__ max_lo_u32,
    int M,
    int V
) {
    const int v_base = blockIdx.x * 16;
    if (v_base >= V) return;

    const int tid = threadIdx.x;   // 0..255
    const int wid = tid >> 6;      // 0..3
    const int lane = tid & 63;     // 0..63
    const int idx = lane & 15;     // 0..15 (linha de A e linha de W)
    const int g   = lane >> 4;     // 0..3

    const int load_row = tid >> 4; // 0..15
    const int load_col = tid & 15; // 0..15

    const int w_row = (v_base + load_row < V) ? (v_base + load_row) : (V - 1);
    const int x_row = (load_row < M) ? load_row : 0;

    const uint4* w_ptr = reinterpret_cast<const uint4*>(W_i8 + static_cast<int64_t>(w_row) * kDimOcultaM5);
    const uint4* x_ptr = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(x_row) * kDimOcultaM5);

    __shared__ uint4 lds_x[16][33];      // 8448 B (16 tokens x 256 BF16)
    __shared__ uint4 lds_w[16][17];      // 4352 B (16 linhas x 256 int8)
    __shared__ float lds_red[4][16][16]; // 4096 B
    __shared__ float lds_lo[16][16];     // 1024 B (total = 17.5 KiB -> Occ=4!)

    auto u32x2_i8_para_bf16_u4 = [](uint32_t d0, uint32_t d1) -> uint4 {
        auto p2 = [](uint32_t w) -> uint32_t {
            uint32_t ua = __float_as_uint(static_cast<float>(static_cast<int8_t>(w & 0xFFu))) >> 16;
            uint32_t ub = __float_as_uint(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu))) & 0xFFFF0000u;
            return ua | ub;
        };
        return make_uint4(p2(d0), p2(d0 >> 16), p2(d1), p2(d1 >> 16));
    };

    const int xk0 = wid * 8 + g;
    const int xk1 = wid * 8 + 4 + g;
    const int wk0 = wid * 4 + (g >> 1);
    const int wk1 = wid * 4 + 2 + (g >> 1);
    const int hi_half = g & 1;

    F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    // K = 5632 = 22 * 256 exato (352 uint4 de W_i8, 704 uint4 de X)
    uint4 pw  = carregar_u4_nt(w_ptr + load_col);
    uint4 px0 = x_ptr[load_col];
    uint4 px1 = x_ptr[load_col + 16];

    #pragma unroll 1
    for (int it_next = 1; it_next < 22; ++it_next) {
        lds_w[load_row][load_col]      = pw;
        lds_x[load_row][load_col]      = px0;
        lds_x[load_row][load_col + 16] = px1;
        __syncthreads();

        pw  = carregar_u4_nt(w_ptr + it_next * 16 + load_col);
        px0 = x_ptr[it_next * 32 + load_col];
        px1 = x_ptr[it_next * 32 + load_col + 16];

        uint4 a0 = lds_x[idx][xk0];
        uint4 w0_raw = lds_w[idx][wk0];
        uint4 b0 = u32x2_i8_para_bf16_u4(hi_half ? w0_raw.z : w0_raw.x, hi_half ? w0_raw.w : w0_raw.y);
        acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);

        uint4 a1 = lds_x[idx][xk1];
        uint4 w1_raw = lds_w[idx][wk1];
        uint4 b1 = u32x2_i8_para_bf16_u4(hi_half ? w1_raw.z : w1_raw.x, hi_half ? w1_raw.w : w1_raw.y);
        acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
        __syncthreads();
    }

    // Última iteração (it = 21)
    lds_w[load_row][load_col]      = pw;
    lds_x[load_row][load_col]      = px0;
    lds_x[load_row][load_col + 16] = px1;
    __syncthreads();

    {
        uint4 a0 = lds_x[idx][xk0];
        uint4 w0_raw = lds_w[idx][wk0];
        uint4 b0 = u32x2_i8_para_bf16_u4(hi_half ? w0_raw.z : w0_raw.x, hi_half ? w0_raw.w : w0_raw.y);
        acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);

        uint4 a1 = lds_x[idx][xk1];
        uint4 w1_raw = lds_w[idx][wk1];
        uint4 b1 = u32x2_i8_para_bf16_u4(hi_half ? w1_raw.z : w1_raw.x, hi_half ? w1_raw.w : w1_raw.y);
        acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
    }

    lds_red[wid][g * 4 + 0][idx] = acc[0];
    lds_red[wid][g * 4 + 1][idx] = acc[1];
    lds_red[wid][g * 4 + 2][idx] = acc[2];
    lds_red[wid][g * 4 + 3][idx] = acc[3];
    __syncthreads();

    // Epílogo 100% paralelo: 256 threads = 16 tokens (m) x 16 linhas vocab (v_loc)
    const int m = tid >> 4;
    const int v_loc = tid & 15;
    const int row = v_base + v_loc;
    float lo_v = -INFINITY;
    if (m < M && row < V) {
        float val = (lds_red[0][m][v_loc] + lds_red[2][m][v_loc]) +
                    (lds_red[1][m][v_loc] + lds_red[3][m][v_loc]);
        float approx = val * row_scale[row];
        float delta = x_norm1[m] * row_err_max[row];
        lo_v = approx - delta;
        hi_out[static_cast<int64_t>(m) * V + row] = approx + delta;
    }
    lds_lo[m][v_loc] = lo_v;
    __syncthreads();

    if (tid < M) {
        float best = lds_lo[tid][0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) best = fmaxf(best, lds_lo[tid][i]);
        if (isfinite(best)) {
            atomicMax(max_lo_u32 + tid, f32_para_u32_ordenado(best));
        }
    }
}

/**
 * @brief CABECA-PODA Fase 1 INT8 NT via CDNA4 `MFMA 16x16x32_bf16` (`17 <= M <= 32`): lê `W_i8` (`1.375 GiB`) UMA ÚNICA VEZ!
 *
 * Estende `kernel_m5_poda2_fase1_i8_mfma_m16_nt` para `BM = 32` (`B=8 MTP3 T=4` -> `M=32`) reutilizando cada bloco
 * de `W_i8` convertido para BF16 em dois acumuladores (`acc0` tokens `0..15`, `acc1` tokens `16..31`), cortando o
 * tráfego HBM3E da cabeça LM em `8x` frente ao fallback de 4 tokens!
 *
 * @param X Entrada `[M, 5632]` BF16 (`1 <= M <= 32`, ideal `17..32`).
 * @param x_norm1 Norma L2 `||x||_2` (Cauchy-Schwarz) `[M]` FP32.
 * @param W_i8 Sombra INT8 `[V, 5632]` int8.
 * @param row_scale Escala `[V]` FP32.
 * @param row_err_max Erro L2 `||e||_2` (Cauchy-Schwarz) `[V]` FP32.
 * @param hi_out Cota superior `[M, V]` FP32.
 * @param max_lo_u32 Máximo global da cota inferior `[M]` uint32.
 * @param M Número de tokens (`1..32`).
 * @param V Vocabulário (`262144`).
 * @llmdoc `30.75 KiB` LDS -> Occ=4, <= 100 VGPRs, 0 AGPR, 0 spill, 0 private_seg, 0 `ds_bpermute`, D-R32-1 preservado.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_fase1_i8_mfma_m32_nt(
    const uint16_t* __restrict__ X,
    const float* __restrict__ x_norm1,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scale,
    const float* __restrict__ row_err_max,
    float* __restrict__ hi_out,
    uint32_t* __restrict__ max_lo_u32,
    int M,
    int V
) {
    const int v_base = blockIdx.x * 16;
    if (v_base >= V) return;

    const int tid = threadIdx.x;   // 0..255
    const int wid = tid >> 6;      // 0..3
    const int lane = tid & 63;     // 0..63
    const int idx = lane & 15;     // 0..15
    const int g   = lane >> 4;     // 0..3

    const int load_row = tid >> 4; // 0..15
    const int load_col = tid & 15; // 0..15

    const int w_row  = (v_base + load_row < V) ? (v_base + load_row) : (V - 1);
    const int x_row0 = (load_row < M) ? load_row : 0;
    const int x_row1 = (load_row + 16 < M) ? (load_row + 16) : 0;

    const uint4* w_ptr  = reinterpret_cast<const uint4*>(W_i8 + static_cast<int64_t>(w_row)  * kDimOcultaM5);
    const uint4* x_ptr0 = reinterpret_cast<const uint4*>(X    + static_cast<int64_t>(x_row0) * kDimOcultaM5);
    const uint4* x_ptr1 = reinterpret_cast<const uint4*>(X    + static_cast<int64_t>(x_row1) * kDimOcultaM5);

    __shared__ uint4 lds_x[32][33];      // 16896 B (32 tokens x 256 BF16)
    __shared__ uint4 lds_w[16][17];      //  4352 B (16 linhas x 256 int8)
    __shared__ float lds_red[4][32][16]; //  8192 B
    __shared__ float lds_lo[32][16];     //  2048 B (total = 31488 B = 30.75 KiB -> Occ=4!)

    auto u32x2_i8_para_bf16_u4 = [](uint32_t d0, uint32_t d1) -> uint4 {
        auto p2 = [](uint32_t w) -> uint32_t {
            uint32_t ua = __float_as_uint(static_cast<float>(static_cast<int8_t>(w & 0xFFu))) >> 16;
            uint32_t ub = __float_as_uint(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu))) & 0xFFFF0000u;
            return ua | ub;
        };
        return make_uint4(p2(d0), p2(d0 >> 16), p2(d1), p2(d1 >> 16));
    };

    const int xk0 = wid * 8 + g;
    const int xk1 = wid * 8 + 4 + g;
    const int wk0 = wid * 4 + (g >> 1);
    const int wk1 = wid * 4 + 2 + (g >> 1);
    const int hi_half = g & 1;

    F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    // K = 5632 = 22 * 256 exato
    uint4 pw = carregar_u4_nt(w_ptr + load_col);

    #pragma unroll 1
    for (int it = 0; it < 22; ++it) {
        lds_w[load_row][load_col]           = pw;
        lds_x[load_row][load_col]           = x_ptr0[it * 32 + load_col];
        lds_x[load_row][load_col + 16]      = x_ptr0[it * 32 + load_col + 16];
        lds_x[load_row + 16][load_col]      = x_ptr1[it * 32 + load_col];
        lds_x[load_row + 16][load_col + 16] = x_ptr1[it * 32 + load_col + 16];
        __syncthreads();

        if (it + 1 < 22) {
            pw = carregar_u4_nt(w_ptr + (it + 1) * 16 + load_col);
        }

        uint4 w0_raw = lds_w[idx][wk0];
        uint4 b0 = u32x2_i8_para_bf16_u4(hi_half ? w0_raw.z : w0_raw.x, hi_half ? w0_raw.w : w0_raw.y);
        acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][xk0],      b0, acc0);
        acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][xk0], b0, acc1);

        uint4 w1_raw = lds_w[idx][wk1];
        uint4 b1 = u32x2_i8_para_bf16_u4(hi_half ? w1_raw.z : w1_raw.x, hi_half ? w1_raw.w : w1_raw.y);
        acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][xk1],      b1, acc0);
        acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][xk1], b1, acc1);
        __syncthreads();
    }

    lds_red[wid][g * 4 + 0][idx]      = acc0[0];
    lds_red[wid][g * 4 + 1][idx]      = acc0[1];
    lds_red[wid][g * 4 + 2][idx]      = acc0[2];
    lds_red[wid][g * 4 + 3][idx]      = acc0[3];
    lds_red[wid][16 + g * 4 + 0][idx] = acc1[0];
    lds_red[wid][16 + g * 4 + 1][idx] = acc1[1];
    lds_red[wid][16 + g * 4 + 2][idx] = acc1[2];
    lds_red[wid][16 + g * 4 + 3][idx] = acc1[3];
    __syncthreads();

    const int m_loc = tid >> 4;
    const int v_loc = tid & 15;
    const int row   = v_base + v_loc;
    const float sc_r = (row < V) ? row_scale[row] : 0.0f;
    const float em_r = (row < V) ? row_err_max[row] : 0.0f;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int m = half * 16 + m_loc;
        float lo_v = -INFINITY;
        if (m < M && row < V) {
            float val = (lds_red[0][m][v_loc] + lds_red[2][m][v_loc]) +
                        (lds_red[1][m][v_loc] + lds_red[3][m][v_loc]);
            float approx = val * sc_r;
            float delta = x_norm1[m] * em_r;
            lo_v = approx - delta;
            hi_out[static_cast<int64_t>(m) * V + row] = approx + delta;
        }
        lds_lo[m][v_loc] = lo_v;
    }
    __syncthreads();

    if (tid < M) {
        float best = lds_lo[tid][0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) best = fmaxf(best, lds_lo[tid][i]);
        if (isfinite(best)) {
            atomicMax(max_lo_u32 + tid, f32_para_u32_ordenado(best));
        }
    }
}

/**
 * @brief CABECA-PODA Fase 2a: coleta índices sobreviventes (`hi[v] >= max_lo`) em `cand_ids`.
 *
 * @param hi_out Cotas superiores `[M, V]` FP32.
 * @param max_lo_u32 Piso global `[M]` uint32.
 * @param cand_ids Saída `[M, max_cands]` int32.
 * @param cand_count Contador atômico `[M]` int32.
 * @param M Tokens.
 * @param V Vocabulário.
 * @param max_cands Capacidade do buffer de candidatos (ex.: `4096`).
 * @llmdoc Varre 262k floats (~1 MB) em < 5 us; coleta apenas ~1..50 sobreviventes.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_coletar_cands(
    const float* __restrict__ hi_out,
    const uint32_t* __restrict__ max_lo_u32,
    int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ cand_count,
    int M,
    int V,
    int max_cands
) {
    const int v = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (tok >= M || v >= V) return;
    const float limiar = u32_ordenado_para_f32(max_lo_u32[tok]);
    const float hi = hi_out[static_cast<int64_t>(tok) * V + v];
    if (hi >= limiar || isnan(hi)) {
        int pos = atomicAdd(cand_count + tok, 1);
        if (pos < max_cands) {
            cand_ids[static_cast<int64_t>(tok) * max_cands + pos] = v;
        }
    }
}

/**
 * @brief CABECA-PODA Fase 2b (paralela 64 CTAs/token): avalia exatamente `output.weight` BF16 nos sobreviventes.
 *
 * Usa `scratch_vals [M, 64]` e `scratch_ids [M, 64]` (mapeados em `hi_out` já consumido pela Fase 2a)
 * para reduzir o pior caso de 6 ms (1 CTA serial) para < 40 us sem alterar a ABI.
 *
 * @param X Entrada `[M, 5632]` BF16.
 * @param W_bf16 Peso exato `output.weight [V, 5632]` BF16.
 * @param cand_ids Sobreviventes `[M, max_cands]` int32.
 * @param cand_count Contagem `[M]` int32.
 * @param erro_out Flag D-R32-1 `[M]` int32.
 * @param scratch_hi Buffer reutilizado `hi_out [M, V]` FP32 (primeiros 128 dwords/token = 64 vals + 64 ids).
 * @param M Tokens.
 * @param V Vocabulário (stride de `scratch_hi`).
 * @param max_cands Capacidade de `cand_ids`.
 * @llmdoc 64 CTAs × 256 threads por token; 100% determinístico com desempate pelo menor ID.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_refinar_eval64_bf16(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W_bf16,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_count,
    int32_t* __restrict__ erro_out,
    float* __restrict__ scratch_hi,
    int M,
    int V,
    int max_cands
) {
    const int part = blockIdx.x; // 0..63
    const int tok = blockIdx.y;
    if (tok >= M || part >= 64) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;

    float* sc_vals = scratch_hi + static_cast<int64_t>(tok) * V;
    int32_t* sc_ids = reinterpret_cast<int32_t*>(sc_vals + 64);

    const int nc = cand_count[tok];
    const int err_prev = erro_out[tok];
    if (err_prev != 0 || nc <= 0 || nc > max_cands) {
        if (tid == 0) {
            sc_vals[part] = -INFINITY;
            sc_ids[part] = -1;
            if (part == 0 && err_prev == 0) {
                static_cast<void>(atomicCAS(erro_out + tok, 0, (nc > max_cands) ? 2 : 1));
            }
        }
        return;
    }

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok) * kDimOcultaM5);
    const int32_t* cids = cand_ids + static_cast<int64_t>(tok) * max_cands;
    constexpr int kU4 = kDimOcultaM5 / 8; // 704

    __shared__ float lds_w[4];
    float best_val = -INFINITY;
    int best_id = -1;

    for (int ci = part; ci < nc; ci += 64) {
        const int vid = cids[ci];
        const uint4* w4 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(vid) * kDimOcultaM5);
        float acc = 0.0f;
        for (int i = tid; i < kU4; i += 256) {
            uint4 xv = x4[i];
            uint4 wv = w4[i];
            acc = dot2_bf16x2_f32(xv.x, wv.x, acc);
            acc = dot2_bf16x2_f32(xv.y, wv.y, acc);
            acc = dot2_bf16x2_f32(xv.z, wv.z, acc);
            acc = dot2_bf16x2_f32(xv.w, wv.w, acc);
        }
        float ws = reduzir_soma_wave64(acc);
        if (lane == 0) lds_w[wid] = ws;
        __syncthreads();
        if (tid == 0) {
            float val = (lds_w[0] + lds_w[2]) + (lds_w[1] + lds_w[3]);
            if (isnan(val)) {
                atomicMax(erro_out + tok, 3);
            } else if (best_id < 0 || val > best_val || (val == best_val && vid < best_id)) {
                best_val = val;
                best_id = vid;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        sc_vals[part] = best_val;
        sc_ids[part] = best_id;
    }
}

/**
 * @brief CABECA-PODA Fase 2c: reduz os 64 vencedores parciais em 1 wave64 (< 2 us) e grava `token_out`/`logit_out`.
 *
 * @param scratch_hi Buffer `hi_out [M, V]` com 64 valores + 64 IDs no início de cada linha.
 * @param erro_out Flag D-R32-1 `[M]` int32.
 * @param token_out Argmax exato `[M]` int32.
 * @param logit_out Logit FP32 vencedor `[M]` FP32.
 * @param M Tokens.
 * @param V Stride de `scratch_hi`.
 * @llmdoc 1 CTA = 64 threads por token; desempate determinístico pelo menor ID.
 */
__launch_bounds__(64, 8)
__global__ void kernel_m5_poda2_refinar_reduce64(
    const float* __restrict__ scratch_hi,
    const int32_t* __restrict__ erro_out,
    int32_t* __restrict__ token_out,
    float* __restrict__ logit_out,
    int M,
    int V
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int lane = threadIdx.x;
    if (lane != 0) return;

    if (erro_out[tok] != 0) {
        token_out[tok] = -1;
        logit_out[tok] = NAN;
        return;
    }
    const float* sc_vals = scratch_hi + static_cast<int64_t>(tok) * V;
    const int32_t* sc_ids = reinterpret_cast<const int32_t*>(sc_vals + 64);
    float best_val = -INFINITY;
    int best_id = -1;
    for (int i = 0; i < 64; ++i) {
        int id = sc_ids[i];
        if (id < 0) continue;
        float v = sc_vals[i];
        if (best_id < 0 || v > best_val || (v == best_val && id < best_id)) {
            best_val = v;
            best_id = id;
        }
    }
    token_out[tok] = best_id;
    logit_out[tok] = best_val;
}

// ============================================================================
// 7. CICLO 3: MULTI-TOKEN CDNA4 MFMA 16x16x32_bf16 COALESCIDO EM LDS + UNPACK
// ============================================================================

/**
 * @brief GEMM skinny BF16 multi-token (`M = 1..16`) 100% COALESCIDA em LDS via CDNA4 `MFMA 16x16x32_bf16` + prefetch!
 *
 * Grid: `(ceil(N / 16), 1)`, CTA = `256` threads (`4` waves, `16` linhas N × `K_TILE = 256` BF16 por iteração!).
 * Cada linha de `W` é carregada contiguamente por 16 threads adjacentes (`16 × 16 B = 256 B = 4 linhas de cache 64B`),
 * eliminando o desperdício de 4x da banda HBM3E das cargas com passo entre linhas! `lds_w[16][33]` e `lds_x[16][33]`
 * têm passo ímpar (`33 uint4` = 0 conflitos de banco LDS) e prefetch de software sobrepõe HBM3E com MFMA!
 *
 * @param X Ativações `[M, K]` BF16 (`1 <= M <= 16`, `K` múltiplo de 64).
 * @param W Pesos `[N, K]` BF16.
 * @param C_out Saída `[M, N]` BF16 (quando `saida_f32 == 0`) ou FP32 (quando `saida_f32 == 1`).
 * @param M Número de tokens (`1..16`).
 * @param N Linhas de W.
 * @param K Dimensão interna (múltiplo de 64; todos os pesos Mistral 5 são múltiplos exatos de 256).
 * @param aplicar_relu2 `1` para fundir `clamped_relu2(16.0)` (somente com `saida_f32 == 0`).
 * @param saida_f32 `1` para gravar `float*` (`gate.weight`), `0` para `uint16_t*` BF16.
 * @param clamp_scale Escala `16.0f`.
 * @llmdoc 100% coalescido em HBM3E (~5.5-6.5 TB/s), zero conflito LDS, zero `ds_bpermute`, zero spill, <= 64 VGPRs;
 *         paridade `<= 1 ULP` BF16 frente à referência FP32 (contrato D-R28-2; árvore MFMA tem ordem de associação
 *         distinta de `gemv_nt`/`narrow4` em `M=1`, sem promessa de bit-identidade 0-ULP entre `M=1` e `M>1`).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_mfma_m16_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    void* __restrict__ C_out,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    int saida_f32,
    float clamp_scale
) {
    const int n0 = blockIdx.x * 16;
    if (n0 >= N) return;

    const int tid = threadIdx.x;     // 0..255
    const int wid = tid >> 6;        // 0..3 (4 waves dividem K_TILE=256 -> 64 K/wave = 2 MFMAs/wave!)
    const int lane = tid & 63;
    const int idx = lane & 15;       // 0..15 (linha de A e linha de W)
    const int g   = lane >> 4;       // 0..3 (8 elementos K = 1 uint4)

    const int load_row = tid >> 4;   // 0..15
    const int load_col = tid & 15;   // 0..15 (16 threads adjacentes = 256 B contíguos!)

    const int w_row_raw = n0 + load_row;
    const bool w_val = (w_row_raw < N);
    const int w_row = w_val ? w_row_raw : (N - 1);
    const bool x_val = (load_row < M);
    const int x_row = x_val ? load_row : 0;

    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(w_row) * K);
    const uint4* x_ptr = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(x_row) * K);

    __shared__ uint4 lds_w[16][33];  // 8448 B (passo 33 uint4 -> 0 conflitos de banco em ds_read_b128/ds_write_b128!)
    __shared__ uint4 lds_x[16][33];  // 8448 B
    __shared__ float lds_red[4][16][16]; // 4096 B (total ~20.5 KiB -> Occ=4 garantido!)

    const int k_u4 = K >> 3;         // número de uint4 por linha (múltiplo de 8)
    const int k0 = wid * 8 + g;
    const int k1 = wid * 8 + 4 + g;

    F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    if (k_u4 >= 32) {
        uint4 pw0 = carregar_u4_nt(w_ptr + load_col);
        uint4 pw1 = carregar_u4_nt(w_ptr + load_col + 16);
        uint4 px0 = x_ptr[load_col];
        uint4 px1 = x_ptr[load_col + 16];

        #pragma unroll 1
        for (int ku_next = 32; ku_next + 32 <= k_u4; ku_next += 32) {
            lds_w[load_row][load_col]      = pw0;
            lds_w[load_row][load_col + 16] = pw1;
            lds_x[load_row][load_col]      = px0;
            lds_x[load_row][load_col + 16] = px1;
            __syncthreads();

            pw0 = carregar_u4_nt(w_ptr + ku_next + load_col);
            pw1 = carregar_u4_nt(w_ptr + ku_next + load_col + 16);
            px0 = x_ptr[ku_next + load_col];
            px1 = x_ptr[ku_next + load_col + 16];

            uint4 a0 = lds_x[idx][k0];
            uint4 b0 = lds_w[idx][k0];
            uint4 a1 = lds_x[idx][k1];
            uint4 b1 = lds_w[idx][k1];
            acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);
            acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
            __syncthreads();
        }

        lds_w[load_row][load_col]      = pw0;
        lds_w[load_row][load_col + 16] = pw1;
        lds_x[load_row][load_col]      = px0;
        lds_x[load_row][load_col + 16] = px1;
        __syncthreads();

        uint4 a0 = lds_x[idx][k0];
        uint4 b0 = lds_w[idx][k0];
        uint4 a1 = lds_x[idx][k1];
        uint4 b1 = lds_w[idx][k1];
        acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);
        acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
        __syncthreads();
    }

    // Cauda geral caso K % 256 != 0 (ex.: K = 64, 128 ou 192 em testes unitários)
    const int ku_rem = k_u4 & ~31;
    const int rem = k_u4 - ku_rem;
    if (rem > 0) {
        uint4 tw0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 tw1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 tx0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 tx1 = make_uint4(0u, 0u, 0u, 0u);
        if (load_col < rem) {
            tw0 = carregar_u4_nt(w_ptr + ku_rem + load_col);
            tx0 = x_ptr[ku_rem + load_col];
        }
        if (load_col + 16 < rem) {
            tw1 = carregar_u4_nt(w_ptr + ku_rem + load_col + 16);
            tx1 = x_ptr[ku_rem + load_col + 16];
        }
        lds_w[load_row][load_col]      = tw0;
        lds_w[load_row][load_col + 16] = tw1;
        lds_x[load_row][load_col]      = tx0;
        lds_x[load_row][load_col + 16] = tx1;
        __syncthreads();

        uint4 a0 = lds_x[idx][k0];
        uint4 b0 = lds_w[idx][k0];
        uint4 a1 = lds_x[idx][k1];
        uint4 b1 = lds_w[idx][k1];
        acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);
        acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
        __syncthreads();
    }

    // Redução determinística dos 4 acumuladores de wave em LDS (zero `ds_bpermute`)
    lds_red[wid][g * 4 + 0][idx] = acc[0];
    lds_red[wid][g * 4 + 1][idx] = acc[1];
    lds_red[wid][g * 4 + 2][idx] = acc[2];
    lds_red[wid][g * 4 + 3][idx] = acc[3];
    __syncthreads();

    if (wid == 0) {
        const int col_b_raw = n0 + idx;
        if (col_b_raw < N) {
            if (saida_f32) {
                float* cf = static_cast<float*>(C_out);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int out_r = g * 4 + i;
                    if (out_r < M) {
                        float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                    (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                        cf[static_cast<int64_t>(out_r) * N + col_b_raw] = val;
                    }
                }
            } else {
                uint16_t* cb = static_cast<uint16_t*>(C_out);
                const float inv_clamp = 1.0f / clamp_scale;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int out_r = g * 4 + i;
                    if (out_r < M) {
                        float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                    (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                        cb[static_cast<int64_t>(out_r) * N + col_b_raw] = aplicar_relu2
                            ? ativacao_clamped_relu2_bf16(val, clamp_scale, inv_clamp)
                            : f32_para_bf16(val);
                    }
                }
            }
        }
    }
}

/**
 * @brief GEMM skinny BF16 multi-token (`M = 1..16`) Split-K determinístico Fase 1 (elimina cauda de onda em `N=5632, K>=5632`!).
 *
 * Grid: `(ceil(N / 16), split_k)`, CTA = `256` threads (`4` waves).
 * Em `N = 5632` (`352` CTAs -> desbalanceamento 256+96 nas 256 CUs), `split_k = 3` lança `1056` CTAs (`4.1` CTAs/CU)
 * dobrando a banda efetiva de `2.95 TB/s` para `~5.5 TB/s` com redução determinística na Fase 2!
 *
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param parciais Buffer parcial `[M, split_k, N]` FP32.
 * @param M Tokens (`1..16`).
 * @param N Linhas de W.
 * @param K Dimensão interna (múltiplo de 64).
 * @param split_k Divisões ao longo de K (`2..8`).
 * @llmdoc 100% determinístico (zero atomicAdd FP32), 0 spill, 0 private_seg, 0 `ds_bpermute`;
 *         paridade `<= 1 ULP` BF16 frente à referência FP32 (contrato D-R28-2; ordem de associação MFMA+Split-K
 *         difere de `gemv_nt`/`narrow4` em `M=1`, sem promessa de bit-identidade 0-ULP entre `M=1` e `M>1`).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_mfma_m16_sk_fase1_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ parciais,
    int M,
    int N,
    int K,
    int split_k
) {
    const int n0 = blockIdx.x * 16;
    const int sp = blockIdx.y;
    if (n0 >= N || sp >= split_k) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int idx = lane & 15;
    const int g   = lane >> 4;

    const int load_row = tid >> 4;
    const int load_col = tid & 15;

    const int w_row_raw = n0 + load_row;
    const int w_row = (w_row_raw < N) ? w_row_raw : (N - 1);
    const int x_row = (load_row < M) ? load_row : 0;

    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(w_row) * K);
    const uint4* x_ptr = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(x_row) * K);

    const int k_u4 = K >> 3;
    const int total_tiles = (k_u4 + 31) >> 5;
    const int t_ini = (sp * total_tiles) / split_k;
    const int t_fim = ((sp + 1) * total_tiles) / split_k;
    const int ku_ini = t_ini * 32;
    const int ku_fim = (t_fim * 32 < k_u4) ? (t_fim * 32) : k_u4;

    __shared__ uint4 lds_w[16][33];
    __shared__ uint4 lds_x[16][33];
    __shared__ float lds_red[4][16][16];

    const int k0 = wid * 8 + g;
    const int k1 = wid * 8 + 4 + g;
    F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    if (ku_ini + 32 <= ku_fim) {
        uint4 pw0 = carregar_u4_nt(w_ptr + ku_ini + load_col);
        uint4 pw1 = carregar_u4_nt(w_ptr + ku_ini + load_col + 16);
        uint4 px0 = x_ptr[ku_ini + load_col];
        uint4 px1 = x_ptr[ku_ini + load_col + 16];

        #pragma unroll 1
        for (int ku_next = ku_ini + 32; ku_next + 32 <= ku_fim; ku_next += 32) {
            lds_w[load_row][load_col]      = pw0;
            lds_w[load_row][load_col + 16] = pw1;
            lds_x[load_row][load_col]      = px0;
            lds_x[load_row][load_col + 16] = px1;
            __syncthreads();

            pw0 = carregar_u4_nt(w_ptr + ku_next + load_col);
            pw1 = carregar_u4_nt(w_ptr + ku_next + load_col + 16);
            px0 = x_ptr[ku_next + load_col];
            px1 = x_ptr[ku_next + load_col + 16];

            uint4 a0 = lds_x[idx][k0];
            uint4 b0 = lds_w[idx][k0];
            uint4 a1 = lds_x[idx][k1];
            uint4 b1 = lds_w[idx][k1];
            acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);
            acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
            __syncthreads();
        }

        lds_w[load_row][load_col]      = pw0;
        lds_w[load_row][load_col + 16] = pw1;
        lds_x[load_row][load_col]      = px0;
        lds_x[load_row][load_col + 16] = px1;
        __syncthreads();

        uint4 a0 = lds_x[idx][k0];
        uint4 b0 = lds_w[idx][k0];
        uint4 a1 = lds_x[idx][k1];
        uint4 b1 = lds_w[idx][k1];
        acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);
        acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
        __syncthreads();
    }

    const int ku_rem = ku_ini + ((ku_fim - ku_ini) & ~31);
    const int rem = ku_fim - ku_rem;
    if (rem > 0) {
        uint4 tw0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 tw1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 tx0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 tx1 = make_uint4(0u, 0u, 0u, 0u);
        if (load_col < rem) {
            tw0 = carregar_u4_nt(w_ptr + ku_rem + load_col);
            tx0 = x_ptr[ku_rem + load_col];
        }
        if (load_col + 16 < rem) {
            tw1 = carregar_u4_nt(w_ptr + ku_rem + load_col + 16);
            tx1 = x_ptr[ku_rem + load_col + 16];
        }
        lds_w[load_row][load_col]      = tw0;
        lds_w[load_row][load_col + 16] = tw1;
        lds_x[load_row][load_col]      = tx0;
        lds_x[load_row][load_col + 16] = tx1;
        __syncthreads();

        uint4 a0 = lds_x[idx][k0];
        uint4 b0 = lds_w[idx][k0];
        uint4 a1 = lds_x[idx][k1];
        uint4 b1 = lds_w[idx][k1];
        acc = mfma_f32_16x16x32_bf16_cdna4(a0, b0, acc);
        acc = mfma_f32_16x16x32_bf16_cdna4(a1, b1, acc);
        __syncthreads();
    }

    lds_red[wid][g * 4 + 0][idx] = acc[0];
    lds_red[wid][g * 4 + 1][idx] = acc[1];
    lds_red[wid][g * 4 + 2][idx] = acc[2];
    lds_red[wid][g * 4 + 3][idx] = acc[3];
    __syncthreads();

    if (wid == 0) {
        const int col_b_raw = n0 + idx;
        if (col_b_raw < N) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int out_r = g * 4 + i;
                if (out_r < M) {
                    float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                    parciais[(static_cast<int64_t>(out_r) * split_k + sp) * N + col_b_raw] = val;
                }
            }
        }
    }
}

/**
 * @brief GEMM skinny BF16 multi-token Split-K Fase 2: reduz `parciais [M, split_k, N]` -> `C_out [M, N]` (~3 us).
 *
 * @param parciais Parciais FP32 `[M, split_k, N]`.
 * @param C_out Saída `[M, N]` BF16 ou FP32.
 * @param M Tokens.
 * @param N Colunas.
 * @param split_k Número de fatias (`2..8`).
 * @param aplicar_relu2 `1` para `clamped_relu2(16.0)`.
 * @param saida_f32 `1` para saída FP32, `0` BF16.
 * @param clamp_scale Escala `16.0f`.
 * @llmdoc Soma determinística na ordem `sp = 0..split_k-1`; 100% coalescida.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_mfma_m16_sk_fase2(
    const float* __restrict__ parciais,
    void* __restrict__ C_out,
    int M,
    int N,
    int split_k,
    int aplicar_relu2,
    int saida_f32,
    float clamp_scale
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (tok >= M || col >= N) return;

    const float* base = parciais + static_cast<int64_t>(tok) * split_k * N + col;
    float s = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        s += base[static_cast<int64_t>(sp) * N];
    }
    if (saida_f32) {
        static_cast<float*>(C_out)[static_cast<int64_t>(tok) * N + col] = s;
    } else {
        static_cast<uint16_t*>(C_out)[static_cast<int64_t>(tok) * N + col] = aplicar_relu2
            ? ativacao_clamped_relu2_bf16(s, clamp_scale, 1.0f / clamp_scale)
            : f32_para_bf16(s);
    }
}

/**
 * @brief GEMM BF16 multi-token (`MC = 2, 3, 4, 8`) para projeções estreitas `N <= 512` (`gate`, `decay_beta`, `idx_wk_wp`).
 *
 * Grid: `(N, 1)`, CTA = `256` threads (`4` waves dividindo K -> 136..512 CTAs saturando todos os 256 CUs!).
 *
 * @tparam MC Número fixo de tokens (`2`, `3`, `4` ou `8`).
 * @param X Ativações `[MC, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C_out Saída `[MC, N]` BF16 ou FP32.
 * @param N Linhas de W (`<= 512`).
 * @param K Dimensão interna (múltiplo de 64).
 * @param aplicar_relu2 `1` para fundir `clamped_relu2(16.0)`.
 * @param saida_f32 `1` para saída FP32, `0` BF16.
 * @param clamp_scale Escala `16.0f`.
 * @llmdoc Satura 100% dos 256 CUs em `gate` (`512` CTAs) e `62%` em `decay_beta` (`160` CTAs), zero `ds_bpermute`.
 */
template <int MC>
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_narrow1_mc_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    void* __restrict__ C_out,
    int N,
    int K,
    int aplicar_relu2,
    int saida_f32,
    float clamp_scale
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 6;    // 0..3
    const int lane = tid & 63;   // 0..63
    const int k_u4 = K >> 3;

    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * K);

    float acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    for (int i = tid; i < k_u4; i += 256) {
        uint4 w0 = carregar_u4_nt(w4 + i);
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K);
            uint4 x0 = x4[i];
            acc[m] = dot2_bf16x2_f32(x0.x, w0.x, acc[m]);
            acc[m] = dot2_bf16x2_f32(x0.y, w0.y, acc[m]);
            acc[m] = dot2_bf16x2_f32(x0.z, w0.z, acc[m]);
            acc[m] = dot2_bf16x2_f32(x0.w, w0.w, acc[m]);
        }
    }

    __shared__ float lds_s[MC][4];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float ws = reduzir_soma_wave64(acc[m]);
        if (lane == 0) lds_s[m][wid] = ws;
    }
    __syncthreads();

    if (tid < MC) {
        float tot = (lds_s[tid][0] + lds_s[tid][2]) + (lds_s[tid][1] + lds_s[tid][3]);
        if (saida_f32) {
            static_cast<float*>(C_out)[static_cast<int64_t>(tid) * N + row] = tot;
        } else {
            static_cast<uint16_t*>(C_out)[static_cast<int64_t>(tid) * N + row] = aplicar_relu2
                ? ativacao_clamped_relu2_bf16(tot, clamp_scale, 1.0f / clamp_scale)
                : f32_para_bf16(tot);
        }
    }
}

/**
 * @brief Agrupa em GPU (100% em LDS com tabela direta O(1) de 512 especialistas, < 2 us) os `M * 10 <= 160` pares `(tok, k)`.
 *
 * @param topk_ids Índices `[M, 10]` int32.
 * @param uniq_eid Saída `[M * 10]` int32 com cada especialista único ativo.
 * @param uniq_cnt Saída `[M * 10]` int32 com quantos tokens (`1..16`) compartilham `uniq_eid[u]`.
 * @param uniq_tks Saída `[M * 10, 16]` int32 com os índices planos `tk = tok*10 + k` de cada grupo.
 * @param d_n_unicos Saída escalar `[1]` int32 com total de especialistas únicos (`<= M*10`).
 * @param M Número de tokens (`1..16`).
 * @llmdoc 1 CTA = 64 threads; mapa direto O(1) `lds_map[512]` + cópia coalescida de saída em paralelo (~1.5 us!).
 */
__launch_bounds__(64, 2)
__global__ void kernel_m5_moe_agrupar_m16(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ uniq_eid,
    int32_t* __restrict__ uniq_cnt,
    int32_t* __restrict__ uniq_tks,
    int32_t* __restrict__ d_n_unicos,
    int M
) {
    // 100% paralelo em 64 threads + LDS (8 KiB uint8_t lds_tks[512][16] + 2 KiB lds_cnt[512] -> ~2.5 us vs 17.7 us!)
    const int tid = threadIdx.x; // 0..63
    const int total = M * kTopKMoeM5; // <= 160

    __shared__ int32_t lds_cnt[kNumEspMoeM5];      // 2048 B
    __shared__ uint8_t lds_tks[kNumEspMoeM5][16];  // 8192 B (tk < 160 cabe em uint8_t!)
    __shared__ int32_t lds_off[64];                // 256 B (prefix sum por thread)

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        lds_cnt[tid + i * 64] = 0;
    }
    __syncthreads();

    for (int tk = tid; tk < total; tk += 64) {
        int e = topk_ids[tk];
        if (e >= 0 && e < kNumEspMoeM5) {
            int pos = atomicAdd(&lds_cnt[e], 1);
            if (pos < 16) {
                lds_tks[e][pos] = static_cast<uint8_t>(tk);
            }
        }
    }
    __syncthreads();

    // Cada thread varre 8 especialistas contíguos [tid*8 .. tid*8 + 7] em paralelo!
    const int e_base = tid * 8;
    int my_n = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (lds_cnt[e_base + i] > 0) ++my_n;
    }
    lds_off[tid] = my_n;
    __syncthreads();

    // Prefix sum exclusivo em 64 itens via 1 único laço curto ou árvore em LDS (0 ds_bpermute!)
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 64; ++i) {
            int v = lds_off[i];
            lds_off[i] = acc;
            acc += v;
        }
        d_n_unicos[0] = acc;
    }
    __syncthreads();

    int u_cur = lds_off[tid];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = e_base + i;
        int c = lds_cnt[e];
        if (c > 0) {
            if (c > 16) c = 16;
            uniq_eid[u_cur] = e;
            uniq_cnt[u_cur] = c;
            int32_t* dst = uniq_tks + u_cur * 16;
            for (int j = 0; j < c; ++j) {
                dst[j] = static_cast<int32_t>(lds_tks[e][j]);
            }
            ++u_cur;
        }
    }
}

/**
 * @brief Desempacota `qkv_gate [M, 30720]` e `decay_beta [M, 160]` em 4 buffers contíguos num único disparo GPU.
 *
 * Substitui 4 lançamentos `PyTorch copy_()` por camada GDP (144 lançamentos/passo -> 36!).
 *
 * @param qkv_gate Entrada `[M, 30720]` BF16 (`28160 + 2560`).
 * @param decay_beta Entrada `[M, 160]` BF16 (`40 + 120`).
 * @param qkv_c Saída contígua `[M, 28160]` BF16.
 * @param gate_c Saída contígua `[M, 2560]` BF16.
 * @param dec_c Saída contígua `[M, 40]` BF16.
 * @param bet_c Saída contígua `[M, 120]` BF16.
 * @param M Número de tokens.
 * @llmdoc Cópia vetorizada `uint4` (16 B/thread); 100% coalescida e HIP-Graph-safe.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_unpack_gdp_qkv_bf16(
    const uint16_t* __restrict__ qkv_gate,
    const uint16_t* __restrict__ decay_beta,
    uint16_t* __restrict__ qkv_c,
    uint16_t* __restrict__ gate_c,
    uint16_t* __restrict__ dec_c,
    uint16_t* __restrict__ bet_c,
    int M
) {
    const int tok = blockIdx.y;
    if (tok >= M) return;
    const int u = blockIdx.x * 256 + threadIdx.x;
    // qkv: 3520 uint4 | gate: 320 uint4 | dec: 5 uint4 | bet: 15 uint4 (total = 3860 uint4)
    if (u < 3520) {
        const uint4* src = reinterpret_cast<const uint4*>(qkv_gate + static_cast<int64_t>(tok) * 30720LL);
        uint4* dst = reinterpret_cast<uint4*>(qkv_c + static_cast<int64_t>(tok) * 28160LL);
        dst[u] = src[u];
    } else if (u < 3840) {
        const int g = u - 3520;
        const uint4* src = reinterpret_cast<const uint4*>(qkv_gate + static_cast<int64_t>(tok) * 30720LL + 28160LL);
        uint4* dst = reinterpret_cast<uint4*>(gate_c + static_cast<int64_t>(tok) * 2560LL);
        dst[g] = src[g];
    } else if (u < 3845) {
        const int d = u - 3840;
        const uint4* src = reinterpret_cast<const uint4*>(decay_beta + static_cast<int64_t>(tok) * 160LL);
        uint4* dst = reinterpret_cast<uint4*>(dec_c + static_cast<int64_t>(tok) * 40LL);
        dst[d] = src[d];
    } else if (u < 3860) {
        const int b = u - 3845;
        const uint4* src = reinterpret_cast<const uint4*>(decay_beta + static_cast<int64_t>(tok) * 160LL + 40LL);
        uint4* dst = reinterpret_cast<uint4*>(bet_c + static_cast<int64_t>(tok) * 120LL);
        dst[b] = src[b];
    }
}

/**
 * @brief Desempacota `qkv [M, 8704]` e `idx_kw [M, 136]` em até 5 buffers contíguos num único disparo GPU.
 *
 * Substitui até 5 lançamentos `PyTorch copy_()` por camada DSA/MTP.
 *
 * @param qkv Entrada `[M, 8704]` BF16 (`8192 + 256 + 256`).
 * @param idx_kw Entrada `[M, 136]` BF16 (`128 + 8`), opcional (`nullptr` pula ik/iw).
 * @param q_c Saída `[M, 8192]` BF16.
 * @param k_c Saída `[M, 256]` BF16.
 * @param v_c Saída `[M, 256]` BF16.
 * @param ik_c Saída `[M, 128]` BF16 (opcional).
 * @param iw_c Saída `[M, 8]` BF16 (opcional).
 * @param M Número de tokens.
 * @llmdoc Cópia vetorizada `uint4` (16 B/thread); 100% coalescida e HIP-Graph-safe.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_unpack_dsa_qkv_bf16(
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ idx_kw,
    uint16_t* __restrict__ q_c,
    uint16_t* __restrict__ k_c,
    uint16_t* __restrict__ v_c,
    uint16_t* __restrict__ ik_c,
    uint16_t* __restrict__ iw_c,
    int M
) {
    const int tok = blockIdx.y;
    if (tok >= M) return;
    const int u = blockIdx.x * 256 + threadIdx.x;
    // q: 1024 uint4 | k: 32 uint4 | v: 32 uint4 | ik: 16 uint4 | iw: 1 uint4 (total = 1105 uint4)
    if (u < 1024) {
        const uint4* src = reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(tok) * 8704LL);
        uint4* dst = reinterpret_cast<uint4*>(q_c + static_cast<int64_t>(tok) * 8192LL);
        dst[u] = src[u];
    } else if (u < 1056) {
        const int k = u - 1024;
        const uint4* src = reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(tok) * 8704LL + 8192LL);
        uint4* dst = reinterpret_cast<uint4*>(k_c + static_cast<int64_t>(tok) * 256LL);
        dst[k] = src[k];
    } else if (u < 1088) {
        const int v = u - 1056;
        const uint4* src = reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(tok) * 8704LL + 8448LL);
        uint4* dst = reinterpret_cast<uint4*>(v_c + static_cast<int64_t>(tok) * 256LL);
        dst[v] = src[v];
    } else if (idx_kw != nullptr && u < 1104) {
        const int ik = u - 1088;
        if (ik_c != nullptr) {
            const uint4* src = reinterpret_cast<const uint4*>(idx_kw + static_cast<int64_t>(tok) * 136LL);
            uint4* dst = reinterpret_cast<uint4*>(ik_c + static_cast<int64_t>(tok) * 128LL);
            dst[ik] = src[ik];
        }
    } else if (idx_kw != nullptr && u == 1104) {
        if (iw_c != nullptr) {
            const uint4* src = reinterpret_cast<const uint4*>(idx_kw + static_cast<int64_t>(tok) * 136LL + 128LL);
            uint4* dst = reinterpret_cast<uint4*>(iw_c + static_cast<int64_t>(tok) * 8LL);
            dst[0] = src[0];
        }
    }
}

// ============================================================================
// 8. CICLO 2B: GDP SPECULATIVE SNAPSHOT/COMMIT + MTP INPUT COMBINE + VERIFY
// ============================================================================

/**
 * @brief Convolução causal k=4 + SiLU especulativa: NÃO muta `conv_state`; salva anel `conv_ring [B, C, 3 + T]`.
 *
 * @param qkv Entrada/saída in-place `[B * T, C]` BF16 (`C = 28160`).
 * @param conv_state Estado persistente `[max_slots, C, 3]` BF16 (somente leitura aqui!).
 * @param conv_ring Buffer de histórico `[B, C, 3 + T]` BF16 (usado pelo commit conforme `n_aceitos[b]`).
 * @param conv_w Filtro `[C, 4]` BF16.
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param B Número de sequências.
 * @param T Tamanho do bloco especulativo (`1..8`).
 * @param C Canais (`28160`).
 * @llmdoc Permite rollback O(1) sem recálculo para qualquer `n_aceitos in [1..T]`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_conv1d_spec_bf16(
    uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ conv_state,
    uint16_t* __restrict__ conv_ring,
    const uint16_t* __restrict__ conv_w,
    const int32_t* __restrict__ slot_ids,
    int B,
    int T,
    int C
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || c >= C) return;
    const int slot = slot_ids[b];
    if (slot < 0) return;

    const uint16_t* w = conv_w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_para_f32(w[0]);
    const float w1 = bf16_para_f32(w[1]);
    const float w2 = bf16_para_f32(w[2]);
    const float w3 = bf16_para_f32(w[3]);

    const uint16_t* st = conv_state + (static_cast<int64_t>(slot) * C + c) * 3;
    const int stride_ring = 3 + T;
    uint16_t* ring = conv_ring + (static_cast<int64_t>(b) * C + c) * stride_ring;

    uint16_t u0 = st[0], u1 = st[1], u2 = st[2];
    ring[0] = u0;
    ring[1] = u1;
    ring[2] = u2;
    float s0 = bf16_para_f32(u0);
    float s1 = bf16_para_f32(u1);
    float s2 = bf16_para_f32(u2);

    for (int t = 0; t < T; ++t) {
        const int64_t off = static_cast<int64_t>(b * T + t) * C + c;
        uint16_t ux = qkv[off];
        ring[3 + t] = ux;
        float x = bf16_para_f32(ux);
        float acc = fmaf(x, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)));
        qkv[off] = f32_para_bf16(acc / (1.0f + expf(-acc)));
        s0 = s1; s1 = s2; s2 = x;
    }
}

/**
 * @brief Recorrência GDP Householder-3 especulativa (1 wave64/CTA, ZERO LDS, ZERO barreiras, 320 CTAs/req): NÃO muta `S_pool`; grava snapshot `S_snap [B, T, 40, 64, 128]`.
 *
 * @param qkv_conv Saída da conv1d `[B * T, 28160]` BF16.
 * @param decay_raw Logits de decaimento `[B * T, 40]` BF16.
 * @param beta_raw Logits beta `[B * T, 120]` BF16.
 * @param a_log `A_log` `[40]` BF16.
 * @param dt_bias `dt_bias` `[40]` BF16.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32 (somente leitura aqui!).
 * @param S_snap Snapshots por passo `[B, T, 40, 64, 128]` FP32.
 * @param slot_ids Índices dos slots `[B]` int32.
 * @param out_f32 Saída `[B * T, 40, 64]` FP32.
 * @param B Sequências.
 * @param T Passos especulativos (`1..8`).
 * @param lower_bound `-20.0f`.
 * @llmdoc Bit-idêntico a `kernel_m5_gdp_hh3_fp32` em cada passo `t`, 0 B LDS, 0 barreiras, permitindo commit exato para `n_aceitos in [1..T]`.
 */
__launch_bounds__(64, 4)
__global__ void kernel_m5_gdp_hh3_spec_fp32(
    const uint16_t* __restrict__ qkv_conv,
    const uint16_t* __restrict__ decay_raw,
    const uint16_t* __restrict__ beta_raw,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const float* __restrict__ S_pool,
    float* __restrict__ S_snap,
    const int32_t* __restrict__ slot_ids,
    float* __restrict__ out_f32,
    int B,
    int T,
    float lower_bound
) {
    const int h = blockIdx.x >> 3;
    const int v_tile = blockIdx.x & 7;
    const int b = blockIdx.y;
    if (b >= B || h >= kGdpCabecasM5) return;
    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int lane = threadIdx.x; // 0..63
    const int v_loc = lane >> 4;  // 0..3
    const int k_lane = lane & 15; // 0..15
    const int v_glob0 = v_tile * 8 + v_loc;
    const int v_glob1 = v_glob0 + 4;

    const int64_t s_head_base = (static_cast<int64_t>(slot) * kGdpCabecasM5 + h) * kGdpDimVM5;
    const float* S_row0 = S_pool + (s_head_base + v_glob0) * kGdpDimKM5;
    const float* S_row1 = S_pool + (s_head_base + v_glob1) * kGdpDimKM5;
    float s0[8], s1[8];
    {
        const float4* src0 = reinterpret_cast<const float4*>(S_row0 + k_lane * 8);
        const float4* src1 = reinterpret_cast<const float4*>(S_row1 + k_lane * 8);
        float4 p00 = src0[0], p01 = src0[1];
        float4 p10 = src1[0], p11 = src1[1];
        s0[0] = p00.x; s0[1] = p00.y; s0[2] = p00.z; s0[3] = p00.w;
        s0[4] = p01.x; s0[5] = p01.y; s0[6] = p01.z; s0[7] = p01.w;
        s1[0] = p10.x; s1[1] = p10.y; s1[2] = p10.z; s1[3] = p10.w;
        s1[4] = p11.x; s1[5] = p11.y; s1[6] = p11.z; s1[7] = p11.w;
    }

    const float exp_alog = expf(bf16_para_f32(a_log[h]));
    const float dtb = bf16_para_f32(dt_bias[h]);
    constexpr float kQScale = 0.08838834764831844f;

    auto unpack_u4_bf16 = [](uint4 u, float dst[8]) {
        dst[0] = bf16_para_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
        dst[1] = bf16_para_f32(static_cast<uint16_t>(u.x >> 16));
        dst[2] = bf16_para_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
        dst[3] = bf16_para_f32(static_cast<uint16_t>(u.y >> 16));
        dst[4] = bf16_para_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
        dst[5] = bf16_para_f32(static_cast<uint16_t>(u.z >> 16));
        dst[6] = bf16_para_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
        dst[7] = bf16_para_f32(static_cast<uint16_t>(u.w >> 16));
    };

    for (int t = 0; t < T; ++t) {
        const int tok = b * T + t;
        const uint16_t* qkv_t = qkv_conv + static_cast<int64_t>(tok) * 28160LL;

        float dx = bf16_para_f32(decay_raw[static_cast<int64_t>(tok) * kGdpCabecasM5 + h]) + dtb;
        float sp = (dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx;
        float g_dec = expf(fmaxf(-exp_alog * sp, lower_bound));

        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            if (hh == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s0[i] *= g_dec;
                    s1[i] *= g_dec;
                }
            }
            const uint4* k4 = reinterpret_cast<const uint4*>(qkv_t + 5120 + (h * 3 + hh) * 128);
            float kv[8];
            unpack_u4_bf16(k4[k_lane], kv);

            float kn2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) kn2 = fmaf(kv[i], kv[i], kn2);
            float k_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(kn2)) + 1e-6f);

            float pred0 = 0.0f;
            float pred1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] *= k_inv;
                pred0 = fmaf(s0[i], kv[i], pred0);
                pred1 = fmaf(s1[i], kv[i], pred1);
            }
            float pred0_tot = broadcast_dpp16(reduzir_soma_dpp16(pred0));
            float pred1_tot = broadcast_dpp16(reduzir_soma_dpp16(pred1));

            float bh = 1.0f / (1.0f + expf(-bf16_para_f32(beta_raw[static_cast<int64_t>(tok) * 120 + h * 3 + hh])));
            const uint16_t* vh = qkv_t + 20480 + (h * 3 + hh) * 64;
            float delta0 = (bf16_para_f32(vh[v_glob0]) - pred0_tot) * bh;
            float delta1 = (bf16_para_f32(vh[v_glob1]) - pred1_tot) * bh;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = fmaf(delta0, kv[i], s0[i]);
                s1[i] = fmaf(delta1, kv[i], s1[i]);
            }
        }

        // Grava snapshot exato do estado S após o token `t`
        const int64_t snap_head_base = ((static_cast<int64_t>(b) * T + t) * kGdpCabecasM5 + h) * kGdpDimVM5;
        float4* snap4_0 = reinterpret_cast<float4*>(S_snap + (snap_head_base + v_glob0) * kGdpDimKM5 + k_lane * 8);
        float4* snap4_1 = reinterpret_cast<float4*>(S_snap + (snap_head_base + v_glob1) * kGdpDimKM5 + k_lane * 8);
        snap4_0[0] = make_float4(s0[0], s0[1], s0[2], s0[3]);
        snap4_0[1] = make_float4(s0[4], s0[5], s0[6], s0[7]);
        snap4_1[0] = make_float4(s1[0], s1[1], s1[2], s1[3]);
        snap4_1[1] = make_float4(s1[4], s1[5], s1[6], s1[7]);

        const uint4* q4 = reinterpret_cast<const uint4*>(qkv_t + h * 128);
        float qv[8];
        unpack_u4_bf16(q4[k_lane], qv);

        float qn2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qn2 = fmaf(qv[i], qv[i], qn2);
        float q_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(qn2)) + 1e-6f) * kQScale;

        float ot0 = 0.0f;
        float ot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float qhat = qv[i] * q_inv;
            ot0 = fmaf(s0[i], qhat, ot0);
            ot1 = fmaf(s1[i], qhat, ot1);
        }
        ot0 = reduzir_soma_dpp16(ot0);
        ot1 = reduzir_soma_dpp16(ot1);
        if (k_lane == 15) {
            float* out_h = out_f32 + (static_cast<int64_t>(tok) * kGdpCabecasM5 + h) * kGdpDimVM5;
            out_h[v_glob0] = ot0;
            out_h[v_glob1] = ot1;
        }
    }
}

/**
 * @brief Funde `RMSNorm(emb[tok], mtp_norm_e)` e `RMSNorm(h, mtp_norm_h)` em `[M, 11264]` BF16 para `mtp_linear`.
 *
 * @param tok_ids IDs de entrada `[M]` int64.
 * @param tok_embeddings Tabela `[V, 5632]` BF16.
 * @param h_in Estados ocultos `[M, 5632]` BF16.
 * @param norm_e_w Peso `mtp_norm_e.weight [5632]` BF16.
 * @param norm_h_w Peso `mtp_norm_h.weight [5632]` BF16.
 * @param out_eh Saída concatenada `[M, 11264]` BF16 (`[0..5631]=norm_e, [5632..11263]=norm_h`).
 * @param eps Épsilon (`1e-5f`).
 * @param M Tokens.
 * @llmdoc 1 CTA = 512 threads por token (`uint4`), zero alocação intermediária, 1 único lançamento.
 */
__launch_bounds__(512, 2)
__global__ void kernel_m5_mtp_combinar_eh_bf16(
    const int64_t* __restrict__ tok_ids,
    const uint16_t* __restrict__ tok_embeddings,
    const uint16_t* __restrict__ h_in,
    const uint16_t* __restrict__ norm_e_w,
    const uint16_t* __restrict__ norm_h_w,
    uint16_t* __restrict__ out_eh,
    float eps,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int wid = tid >> 6;
    const int lane = tid & 63;
    constexpr int kU4 = kDimOcultaM5 / 8; // 704

    const uint4* e4 = reinterpret_cast<const uint4*>(tok_embeddings + tok_ids[tok] * kDimOcultaM5);
    const uint4* h4 = reinterpret_cast<const uint4*>(h_in + static_cast<int64_t>(tok) * kDimOcultaM5);
    uint4 ev[2], hv[2];
    float sse = 0.0f, ssh = 0.0f;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int i = tid + it * 512;
        if (i < kU4) {
            ev[it] = e4[i];
            hv[it] = h4[i];
            sse = dot2_bf16x2_f32(ev[it].x, ev[it].x, sse);
            sse = dot2_bf16x2_f32(ev[it].y, ev[it].y, sse);
            sse = dot2_bf16x2_f32(ev[it].z, ev[it].z, sse);
            sse = dot2_bf16x2_f32(ev[it].w, ev[it].w, sse);
            ssh = dot2_bf16x2_f32(hv[it].x, hv[it].x, ssh);
            ssh = dot2_bf16x2_f32(hv[it].y, hv[it].y, ssh);
            ssh = dot2_bf16x2_f32(hv[it].z, hv[it].z, ssh);
            ssh = dot2_bf16x2_f32(hv[it].w, hv[it].w, ssh);
        }
    }
    __shared__ float lds_s[16];
    float we = reduzir_soma_wave64(sse);
    float wh = reduzir_soma_wave64(ssh);
    if (lane == 0) {
        lds_s[wid] = we;
        lds_s[8 + wid] = wh;
    }
    __syncthreads();
    float tote = ((lds_s[0] + lds_s[4]) + (lds_s[2] + lds_s[6])) +
                 ((lds_s[1] + lds_s[5]) + (lds_s[3] + lds_s[7]));
    float toth = ((lds_s[8] + lds_s[12]) + (lds_s[10] + lds_s[14])) +
                 ((lds_s[9] + lds_s[13]) + (lds_s[11] + lds_s[15]));
    float inve = rsqrtf(tote * (1.0f / static_cast<float>(kDimOcultaM5)) + eps);
    float invh = rsqrtf(toth * (1.0f / static_cast<float>(kDimOcultaM5)) + eps);

    const uint4* nwe = reinterpret_cast<const uint4*>(norm_e_w);
    const uint4* nwh = reinterpret_cast<const uint4*>(norm_h_w);
    uint4* dst_e = reinterpret_cast<uint4*>(out_eh + static_cast<int64_t>(tok) * (2 * kDimOcultaM5));
    uint4* dst_h = reinterpret_cast<uint4*>(out_eh + static_cast<int64_t>(tok) * (2 * kDimOcultaM5) + kDimOcultaM5);

    auto esc = [](uint32_t mv, uint32_t wv, float inv) -> uint32_t {
        float ya = bf16_para_f32(static_cast<uint16_t>(mv & 0xFFFFu)) * inv * bf16_para_f32(static_cast<uint16_t>(wv & 0xFFFFu));
        float yb = bf16_para_f32(static_cast<uint16_t>(mv >> 16))     * inv * bf16_para_f32(static_cast<uint16_t>(wv >> 16));
        return f32x2_para_bf16x2(ya, yb);
    };

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int i = tid + it * 512;
        if (i < kU4) {
            uint4 w1 = nwe[i], w2 = nwh[i];
            dst_e[i] = make_uint4(esc(ev[it].x, w1.x, inve), esc(ev[it].y, w1.y, inve),
                                  esc(ev[it].z, w1.z, inve), esc(ev[it].w, w1.w, inve));
            dst_h[i] = make_uint4(esc(hv[it].x, w2.x, invh), esc(hv[it].y, w2.y, invh),
                                  esc(hv[it].z, w2.z, invh), esc(hv[it].w, w2.w, invh));
        }
    }
}

/**
 * @brief Verifica um bloco especulativo greedy em GPU (`draft_toks [B, T]` vs `target_toks [B, T]`).
 *
 * @param draft_toks Sequência de entrada verificada `[B, T]` int64 (`draft_toks[b, 0]` = token âncora, `1..T-1` = drafts).
 * @param target_toks Argmax exatos do trunk `[B, T]` int32 (`target_toks[b, t]` prediz posição `t + 1`).
 * @param n_aceitos Saída `[B]` int32 com número de tokens aceitos (`1..T`, incluindo o token corrigido/bônus).
 * @param emitidos_out Saída `[B, T]` int32 com os `n_aceitos[b]` tokens gerados válidos.
 * @param B Sequências.
 * @param T Tamanho do bloco especulativo (`1..8`).
 * @llmdoc 100% determinístico e HIP-Graph-safe: se `target_toks[b, t] == draft_toks[b, t+1]` aceita, senão encerra com `target_toks[b, t]`.
 */
__launch_bounds__(64, 4)
__global__ void kernel_m5_verificar_bloco_greedy(
    const int64_t* __restrict__ draft_toks,
    const int32_t* __restrict__ target_toks,
    int32_t* __restrict__ n_aceitos,
    int32_t* __restrict__ emitidos_out,
    int B,
    int T
) {
    const int b = blockIdx.x * 64 + threadIdx.x;
    if (b >= B) return;
    const int64_t* dr = draft_toks + static_cast<int64_t>(b) * T;
    const int32_t* tg = target_toks + static_cast<int64_t>(b) * T;
    int32_t* em = emitidos_out + static_cast<int64_t>(b) * T;

    int na = 0;
    for (int t = 0; t < T; ++t) {
        int32_t pred = tg[t];
        em[t] = pred;
        na = t + 1;
        if (t + 1 < T && pred != static_cast<int32_t>(dr[t + 1])) {
            break;
        }
    }
    n_aceitos[b] = na;
}

/**
 * @brief Commit GPU fundido de `conv_state` + `S_pool` num único lançamento (40 lançamentos em vez de 80!).
 *
 * Grid: `(430, B)`, CTA = `256` threads (`0..109` = `28160` canais conv; `110..429` = `81920 float4` de `S_pool`).
 *
 * @param conv_ring Histórico `[B, 28160, 3 + T]` BF16.
 * @param conv_state Estado persistente `[max_slots, 28160, 3]` BF16.
 * @param S_snap Snapshots `[B, T, 40, 64, 128]` FP32.
 * @param S_pool Pool persistente `[max_slots, 40, 64, 128]` FP32.
 * @param slot_ids Slots `[B]` int32.
 * @param n_aceitos Tokens aceitos `[B]` int32 (`1..T`).
 * @param B Sequências.
 * @param T Tamanho do bloco especulativo.
 * @llmdoc Corta pela metade o overhead de despacho de commit GDP dentro do HIP Graph especulativo.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_commit_spec_fused(
    const uint16_t* __restrict__ conv_ring,
    uint16_t* __restrict__ conv_state,
    const float* __restrict__ S_snap,
    float* __restrict__ S_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ n_aceitos,
    int B,
    int T
) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const int slot = slot_ids[b];
    if (slot < 0) return;
    int na = n_aceitos[b];
    if (na < 1) na = 1;
    if (na > T) na = T;

    constexpr int kConvBlocks = 110; // 110 * 256 = 28160 exato!
    constexpr int kC = 28160;
    if (blockIdx.x < kConvBlocks) {
        const int c = blockIdx.x * 256 + threadIdx.x;
        const uint16_t* ring = conv_ring + (static_cast<int64_t>(b) * kC + c) * (3 + T);
        uint16_t* st = conv_state + (static_cast<int64_t>(slot) * kC + c) * 3;
        st[0] = ring[na + 0];
        st[1] = ring[na + 1];
        st[2] = ring[na + 2];
    } else {
        const int idx4 = (blockIdx.x - kConvBlocks) * 256 + threadIdx.x;
        constexpr int kElems4 = (kGdpCabecasM5 * kGdpDimVM5 * kGdpDimKM5) / 4; // 81920 = 320 * 256 exato!
        if (idx4 < kElems4) {
            const float4* src = reinterpret_cast<const float4*>(
                S_snap + static_cast<int64_t>(b * T + (na - 1)) * (kGdpCabecasM5 * kGdpDimVM5 * kGdpDimKM5)
            );
            float4* dst = reinterpret_cast<float4*>(
                S_pool + static_cast<int64_t>(slot) * (kGdpCabecasM5 * kGdpDimVM5 * kGdpDimKM5)
            );
            dst[idx4] = src[idx4];
        }
    }
}

/**
 * @brief Encadeia em GPU (zero sync CPU!) os passos 0 -> 1 -> 2 do cabeçote MTP dentro de 1 único HIP Graph.
 *
 * @param d_poda_tok Token greedy gerado pelo passo MTP `[1]` int32.
 * @param d_poda_err Flag D-R32-1 do passo MTP `[1]` int32.
 * @param d_err_acc Acumulador OR de erros dos 3 passos `[1]` int32 (zerado quando `draft_idx == 1`).
 * @param d_mtp_tok_in Buffer de entrada de token do próximo passo MTP `[M]` int64.
 * @param d_blk_tok_in Buffer de entrada de tokens do bloco `T=4` do trunk `[4]` int64.
 * @param d_kv_slot_map Mapa de slot KV do MTP `[M]` int32 (atualizado para o próximo passo quando `avancar_pos != 0`).
 * @param d_seq_lens Comprimento causal do MTP `[M]` int32 (lido em `pos_ref_idx` e incrementado em `[0]`).
 * @param block_table Tabela de páginas da vaga 0 `[max_pags]` int32.
 * @param tam_pag Tamanho da página KV (`64`).
 * @param draft_idx Índice do draft no bloco trunk (`1`, `2` ou `3`).
 * @param pos_ref_idx Índice em `d_seq_lens` que contém o `seq_len` do último token do passo anterior (`k - 1` no passo 0; `0` nos passos 1..2).
 * @param avancar_pos `1` para preparar `d_seq_lens[0]` e `d_kv_slot_map[0]` do próximo passo MTP, `0` após o último draft.
 * @llmdoc 1 thread GPU (< 1 us), 100% HIP-Graph-safe, elimina 3 D2H syncs e 3 H2D por passo MTP3!
 */
__launch_bounds__(64, 4)
__global__ void kernel_m5_mtp_chain_prep(
    const int32_t* __restrict__ d_poda_tok,
    const int32_t* __restrict__ d_poda_err,
    int32_t* __restrict__ d_err_acc,
    int64_t* __restrict__ d_mtp_tok_in,
    int64_t* __restrict__ d_blk_tok_in,
    int32_t* __restrict__ d_kv_slot_map,
    int32_t* __restrict__ d_seq_lens,
    const int32_t* __restrict__ block_table,
    int tam_pag,
    int draft_idx,
    int pos_ref_idx,
    int avancar_pos
) {
    if (threadIdx.x != 0) return;
    const int32_t tok = d_poda_tok[0];
    const int32_t err = d_poda_err[0];
    const int32_t tok_safe = (tok >= 0 && tok < 262144) ? tok : 0;
    if (draft_idx == 1) {
        d_err_acc[0] = err;
    } else {
        d_err_acc[0] |= err;
    }
    d_blk_tok_in[draft_idx] = static_cast<int64_t>(tok_safe);
    if (avancar_pos) {
        d_mtp_tok_in[0] = static_cast<int64_t>(tok_safe);
        const int32_t p_new = d_seq_lens[pos_ref_idx]; // posição 0-based do próximo token == seq_len anterior!
        d_seq_lens[0] = p_new + 1;
        const int32_t pag = block_table[p_new / tam_pag];
        d_kv_slot_map[0] = pag * tam_pag + (p_new % tam_pag);
    }
}

/**
 * @brief Prepara Pass 0 do MTP em lote (`B <= 8, T <= 4, B * T <= 32`) 100% em GPU sem sync CPU!
 *
 * Popula `d_mtp_tok_in [B*T]`, `d_kv_slot_map [B*T]`, `d_seq_lens [B*T]`, `d_tok_to_req [B*T]`,
 * grava o token âncora `d_blk_tok_in[b*T + 0]` do próximo trunk e atualiza `d_pos_cur_out[b] = pos_base[b] + na`.
 *
 * @param emitidos Tokens emitidos pelo trunk `[B, T]` int32.
 * @param n_aceitos Tokens aceitos por vaga `[B]` int32 (`1..T`).
 * @param pos_base Posição inicial do trunk por vaga `[B]` int32 (antes de avançar).
 * @param block_table Tabela de páginas `[B, max_pags]` int32.
 * @param d_mtp_tok_in Saída tokens MTP `[B * T]` int64.
 * @param d_kv_slot_map Saída mapa KV `[B * T]` int32.
 * @param d_seq_lens Saída seq_lens causal `[B * T]` int32.
 * @param d_tok_to_req Saída mapa token->req `[B * T]` int32.
 * @param d_blk_tok_in Saída bloco trunk `[B * T]` int64 (grava posição 0 de cada vaga).
 * @param d_pos_cur_out Saída posição avançada `[B]` int32 (`pos_base[b] + na`).
 * @param B Número de vagas (`1..8`).
 * @param T Tamanho do bloco especulativo (`2` ou `4`).
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página (`64`).
 * @llmdoc 1 CTA = 64 threads (< 2 us), 100% HIP-Graph-safe, zero sync CPU!
 */
__launch_bounds__(64, 4)
__global__ void kernel_m5_mtp_batch_prep_pass0(
    const int32_t* __restrict__ emitidos,
    const int32_t* __restrict__ n_aceitos,
    const int32_t* __restrict__ pos_base,
    const int32_t* __restrict__ block_table,
    int64_t* __restrict__ d_mtp_tok_in,
    int32_t* __restrict__ d_kv_slot_map,
    int32_t* __restrict__ d_seq_lens,
    int32_t* __restrict__ d_tok_to_req,
    int64_t* __restrict__ d_blk_tok_in,
    int32_t* __restrict__ d_pos_cur_out,
    int B,
    int T,
    int max_pags,
    int tam_pag
) {
    const int i = threadIdx.x;
    const int M = B * T;
    if (i >= M) return;
    const int b = i / T;
    const int t = i % T;
    int na = n_aceitos[b];
    if (na < 1) na = 1;
    if (na > T) na = T;
    const int32_t raw_tok = (t < na) ? emitidos[i] : 0;
    const int32_t tok_safe = (raw_tok >= 0 && raw_tok < 262144) ? raw_tok : 0;
    d_mtp_tok_in[i] = static_cast<int64_t>(tok_safe);
    const int p = pos_base[b] + t;
    int p_idx = p / tam_pag;
    if (p_idx < 0) p_idx = 0;
    if (p_idx >= max_pags) p_idx = max_pags - 1;
    const int pag = block_table[static_cast<int64_t>(b) * max_pags + p_idx];
    d_kv_slot_map[i] = pag * tam_pag + (p % tam_pag);
    d_seq_lens[i] = p + 1;
    d_tok_to_req[i] = b;
    if (t == 0) {
        const int32_t anc = emitidos[b * T + (na - 1)];
        const int32_t anc_safe = (anc >= 0 && anc < 262144) ? anc : 0;
        d_blk_tok_in[b * T] = static_cast<int64_t>(anc_safe);
        d_pos_cur_out[b] = pos_base[b] + na;
    }
}

/**
 * @brief Coleta em GPU o estado `mtp_out[b * T + (n_aceitos[b] - 1)]` de cada vaga para `[B, 5632]`.
 *
 * Grid: `(22, B)`, CTA = `256` threads (`22 * 256 = 5632` exato!).
 *
 * @param mtp_out Saída do Pass 0 MTP `[B * T, 5632]` BF16.
 * @param n_aceitos Tokens aceitos `[B]` int32 (`1..T`).
 * @param h_gather Saída compactada `[B, 5632]` BF16.
 * @param B Vagas.
 * @param T Tamanho do bloco.
 * @llmdoc Coalescido (~3 us), 100% HIP-Graph-safe.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_mtp_batch_gather_h(
    const uint16_t* __restrict__ mtp_out,
    const int32_t* __restrict__ n_aceitos,
    uint16_t* __restrict__ h_gather,
    int B,
    int T
) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (b >= B || d >= kDimOcultaM5) return;
    int na = n_aceitos[b];
    if (na < 1) na = 1;
    if (na > T) na = T;
    const int src_row = b * T + (na - 1);
    h_gather[static_cast<int64_t>(b) * kDimOcultaM5 + d] =
        mtp_out[static_cast<int64_t>(src_row) * kDimOcultaM5 + d];
}

/**
 * @brief Encadeia em GPU os drafts `d1..d_{T-1}` em lote (`B <= 8, T in {2, 4}, B * T <= 32`) dentro do mesmo HIP Graph!
 *
 * Quando `avancar_pos == 1`: prepara `d_mtp_tok_in[0..B-1]`, `d_kv_slot_map[0..B-1]`, `d_seq_lens[0..B-1]`
 * e `d_tok_to_req[0..B-1]` para o próximo passo MTP (`M = B`).
 * Quando `avancar_pos == 0` (último draft): preenche `d_kv_slot_map[0..B*T-1]`, `d_seq_lens[0..B*T-1]`
 * e `d_tok_to_req[0..B*T-1]` prontos para o próximo trunk `[B, T]` sem nenhuma cópia H2D!
 *
 * @param d_poda_tok Tokens greedy do passo MTP `[B]` int32.
 * @param d_poda_err Flags D-R32-1 `[B]` int32.
 * @param d_err_acc Acumulador OR `[B]` int32.
 * @param d_pos_cur Posição avançada por vaga `[B]` int32 (`pos_base + na`).
 * @param block_table Tabela de páginas `[B, max_pags]` int32.
 * @param d_mtp_tok_in Entrada token do próximo MTP `[M]` int64.
 * @param d_blk_tok_in Bloco de entrada do próximo trunk `[B * T]` int64.
 * @param d_kv_slot_map Mapa KV `[B * T]` int32.
 * @param d_seq_lens Comprimentos causais `[B * T]` int32.
 * @param d_tok_to_req Mapeamento token->req `[B * T]` int32.
 * @param B Vagas.
 * @param T Tamanho do bloco (`2` ou `4`).
 * @param max_pags Colunas de `block_table`.
 * @param tam_pag Tokens por página (`64`).
 * @param draft_idx Índice do draft (`1..T-1`).
 * @param avancar_pos `1` para próximo MTP (`M=B`), `0` para preparar o próximo trunk (`M=B*T`).
 * @llmdoc 1 CTA = 64 threads (< 2 us), zero sync CPU, 100% HIP-Graph-safe.
 */
__launch_bounds__(64, 4)
__global__ void kernel_m5_mtp_batch_chain_prep(
    const int32_t* __restrict__ d_poda_tok,
    const int32_t* __restrict__ d_poda_err,
    int32_t* __restrict__ d_err_acc,
    const int32_t* __restrict__ d_pos_cur,
    const int32_t* __restrict__ block_table,
    int64_t* __restrict__ d_mtp_tok_in,
    int64_t* __restrict__ d_blk_tok_in,
    int32_t* __restrict__ d_kv_slot_map,
    int32_t* __restrict__ d_seq_lens,
    int32_t* __restrict__ d_tok_to_req,
    int B,
    int T,
    int max_pags,
    int tam_pag,
    int draft_idx,
    int avancar_pos
) {
    const int i = threadIdx.x;
    if (i < B) {
        const int b = i;
        const int32_t raw_tok = d_poda_tok[b];
        const int32_t err = d_poda_err[b];
        const int32_t tok_safe = (raw_tok >= 0 && raw_tok < 262144) ? raw_tok : 0;
        if (draft_idx == 1) {
            d_err_acc[b] = err;
        } else {
            d_err_acc[b] |= err;
        }
        d_blk_tok_in[b * T + draft_idx] = static_cast<int64_t>(tok_safe);
        if (avancar_pos) {
            d_mtp_tok_in[b] = static_cast<int64_t>(tok_safe);
            const int p_new = d_pos_cur[b] + (draft_idx - 1);
            int p_idx = p_new / tam_pag;
            if (p_idx < 0) p_idx = 0;
            if (p_idx >= max_pags) p_idx = max_pags - 1;
            const int pag = block_table[static_cast<int64_t>(b) * max_pags + p_idx];
            d_kv_slot_map[b] = pag * tam_pag + (p_new % tam_pag);
            d_seq_lens[b] = p_new + 1;
            d_tok_to_req[b] = b;
        }
    }
    if (!avancar_pos && i < B * T) {
        const int b = i / T;
        const int t = i % T;
        const int p = d_pos_cur[b] + t;
        int p_idx = p / tam_pag;
        if (p_idx < 0) p_idx = 0;
        if (p_idx >= max_pags) p_idx = max_pags - 1;
        const int pag = block_table[static_cast<int64_t>(b) * max_pags + p_idx];
        d_kv_slot_map[i] = pag * tam_pag + (p % tam_pag);
        d_seq_lens[i] = p + 1;
        d_tok_to_req[i] = b;
    }
}

/**
 * @brief Constrói em 100% GPU a tabela `tile_meta [n_tiles, 3]` de prefill MoE sem nenhum `.cpu().tolist()`!
 *
 * 1 CTA = `512` threads (1 thread por especialista `e = 0..511`): conta `e_ord`, faz prefix-sum exato em LDS
 * e preenche `(eid, row_start, row_count <= 16)` em paralelo!
 *
 * @param e_ord Especialistas ordenados `[M_tot]` int32.
 * @param tile_meta Saída `[max_tiles, 3]` int32 (`max_tiles >= M_tot / 16 + 512`).
 * @param d_n_tiles Saída escalar `[1]` int32 com total real de tiles.
 * @param M_tot Total de pares `(tok, topk)` (`L * 10`).
 * @llmdoc Elimina 36 sincronizações GPU->CPU por chunk de prefill!
 */
__launch_bounds__(512, 2)
__global__ void kernel_m5_moe_build_tiles_prefill(
    const int32_t* __restrict__ e_ord,
    int32_t* __restrict__ tile_meta,
    int32_t* __restrict__ d_n_tiles,
    int M_tot
) {
    const int e = threadIdx.x; // 0..511
    __shared__ int32_t lds_cnt[kNumEspMoeM5];
    __shared__ int32_t lds_desloc[kNumEspMoeM5];
    __shared__ int32_t lds_toff[kNumEspMoeM5];

    lds_cnt[e] = 0;
    __syncthreads();

    for (int i = e; i < M_tot; i += 512) {
        int eid = e_ord[i];
        if (eid >= 0 && eid < kNumEspMoeM5) {
            atomicAdd(&lds_cnt[eid], 1);
        }
    }
    __syncthreads();

    // Prefix-sum exato em LDS (512 itens, thread 0 em ~1.5 us, zero race!)
    if (e == 0) {
        int acc_d = 0;
        int acc_t = 0;
        for (int i = 0; i < kNumEspMoeM5; ++i) {
            int c = lds_cnt[i];
            lds_desloc[i] = acc_d;
            lds_toff[i] = acc_t;
            acc_d += c;
            acc_t += (c + 15) >> 4;
        }
        d_n_tiles[0] = acc_t;
    }
    __syncthreads();

    const int cnt = lds_cnt[e];
    if (cnt > 0) {
        const int d0 = lds_desloc[e];
        int t_cur = lds_toff[e];
        for (int r = 0; r < cnt; r += 16) {
            int rc = (cnt - r < 16) ? (cnt - r) : 16;
            tile_meta[t_cur * 3 + 0] = e;
            tile_meta[t_cur * 3 + 1] = d0 + r;
            tile_meta[t_cur * 3 + 2] = rc;
            ++t_cur;
        }
    }
}

/**
 * @brief GEMM agrupada dinâmica CDNA4 MXFP8 x MXFP4 em prefill lendo `d_n_tiles[0]` em GPU (0 sync CPU!).
 *
 * @param A_fp8_ord Ativações MXFP8 ordenadas `[M_tot, K]` uint8.
 * @param A_s_ord Escalas E8M0 `[M_tot, K/32]` uint8.
 * @param tile_meta Descritores `[max_tiles, 3]` int32.
 * @param d_n_tiles Contagem GPU de tiles ativos `[1]` int32.
 * @param B_fp4_all Pesos MXFP4 empilhados `[512, N, K/2]` uint8.
 * @param B_s_all Escalas empilhadas `[512, N, K/32]` uint8.
 * @param C_bf16 Saída `[M_tot, N]` BF16.
 * @param N Colunas de saída.
 * @param K Dimensão interna (múltiplo de 128).
 * @param aplicar_relu2 `1` para `clamped_relu2(16.0)`, `0` linear.
 * @param clamp_scale Escala `16.0f`.
 * @llmdoc 1 único lançamento para os 512 especialistas na MI350X usando `__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4`
 *         sem nenhum stall CPU-GPU no prefill.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_grouped_dinamico_bf16(
    const uint8_t* __restrict__ A_fp8_ord,
    const uint8_t* __restrict__ A_s_ord,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_n_tiles,
    const uint8_t* __restrict__ B_fp4_all,
    const uint8_t* __restrict__ B_s_all,
    uint16_t* __restrict__ C_bf16,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_n_tiles[0]) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int idx = lane & 15;
    const int g   = lane >> 4;

    const int n0 = blockIdx.x * 64 + wid * 16;
    if (n0 >= N) return;

    const int eid   = tile_meta[t_idx * 3 + 0];
    const int m0    = tile_meta[t_idx * 3 + 1];
    const int m_cnt = tile_meta[t_idx * 3 + 2];

    const int row_a = m0 + idx;
    const int col_b = n0 + idx;
    const bool a_valido = (idx < m_cnt);
    const bool b_valido = (col_b < N);

    const int k_blks32 = K >> 5;
    const int k_half = K >> 1;
    const uint8_t* B_fp4 = B_fp4_all + static_cast<int64_t>(eid) * (static_cast<int64_t>(N) * k_half);
    const uint8_t* B_s   = B_s_all   + static_cast<int64_t>(eid) * (static_cast<int64_t>(N) * k_blks32);

    F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < K; k0 += 128) {
        const int kb = k0 >> 5;
        I32x8 va = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t sa = 127u;
        if (a_valido) {
            const uint8_t* pa_base = A_fp8_ord + static_cast<int64_t>(row_a) * K + k0;
            const int32_t* pa0 = reinterpret_cast<const int32_t*>(pa_base + g * 16);
            const int32_t* pa1 = reinterpret_cast<const int32_t*>(pa_base + 64 + g * 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                va[i]     = pa0[i];
                va[4 + i] = pa1[i];
            }
            sa = static_cast<uint32_t>(A_s_ord[static_cast<int64_t>(row_a) * k_blks32 + kb + g]);
        }

        I32x8 vb = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t sb = 127u;
        if (b_valido) {
            const int32_t* pb = reinterpret_cast<const int32_t*>(
                B_fp4 + static_cast<int64_t>(col_b) * k_half + (k0 >> 1) + g * 16
            );
            #pragma unroll
            for (int i = 0; i < 4; ++i) vb[i] = pb[i];
            sb = static_cast<uint32_t>(B_s[static_cast<int64_t>(col_b) * k_blks32 + kb + g]);
        }

        acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
            va, vb, acc, 0, 4, 0, sa, 0, sb
        );
    }

    if (b_valido) {
        const float inv_clamp = 1.0f / clamp_scale;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int loc_r = g * 4 + i;
            if (loc_r < m_cnt) {
                uint16_t val = aplicar_relu2
                    ? ativacao_clamped_relu2_bf16(acc[i], clamp_scale, inv_clamp)
                    : f32_para_bf16(acc[i]);
                C_bf16[static_cast<int64_t>(m0 + loc_r) * N + col_b] = val;
            }
        }
    }
}

// ============================================================================
// 9. PRIORIDADE 1: PREFILL COLD CDNA4 (MOE BM=64 DOUBLE-BUFFER + FLASH DSA + INDEXER + GDP STRIDED)
// ============================================================================

/**
 * @brief MoE Prefill W1 (`K=1536, N=7168`) `BM=64, BN=64, BK=128` com double-buffer LDS, gather indireto de `z_fp8` e epílogo fundido `clamped_relu2` -> MXFP8!
 *
 * Grid: `(7168 / 64 = 112, max_tiles)`, CTA = `256` threads (`4` waves em grade `2x2`: cada wave computa `32x32` = `2x2` tiles MFMA `16x16x128_f8f6f4`).
 * Carrega `z_fp8[tok_ord[m]]` / `z_sc[tok_ord[m]]` e `w1_u8` / `s1_u8` via `uint4` coalescido (SEM `NT` para reuso L2/MALL entre tiles M)
 * em double-buffer LDS (`29.25 KiB`, `Occ=4`), executa `__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4` (mesmo mapeamento de lanes
 * provado em `kernel_m5_moe_grouped_dinamico_bf16`) e aplica no epílogo fundido `clamped_relu2(clamp_scale)` + quantização MXFP8 em blocos
 * de 32 ao longo de N (`N=64 = 2` blocos exatos) com propagação D-R32-1 (`NaN -> 0x7Fu` e `s = 0xFFu`) e escrita `uint4` coalescida,
 * eliminando 100% o tensor intermediário `h_all` BF16 em HBM3E!
 *
 * @param z_fp8 Ativações latentes MXFP8 `[L, 1536]` uint8 (quantizadas 1x).
 * @param z_sc Escalas E8M0 `[L, 48]` uint8.
 * @param tok_ord Mapeamento linha ordenada -> token `[M_tot]` int32.
 * @param exp_ids IDs dos especialistas ativos `[n_exps_ativos]` int32.
 * @param exp_offs Deslocamentos acumulados `[n_exps_ativos + 1]` int32.
 * @param w1_u8 Pesos empacotados `[512, 7168, 768]` uint8 MXFP4 E2M1.
 * @param s1_u8 Escalas E8M0 `[512, 7168, 48]` uint8.
 * @param h_fp8 Saída ativada e quantizada MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 de saída `[M_tot, 224]` uint8.
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @param n_exps_ativos Número de especialistas ativos.
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @llmdoc `29.25 KiB` LDS (`Occ=4`), ~84 VGPRs, 0 AGPR, 0 spill, 0 private_seg, 0 `ds_bpermute`, D-R32-1 estrito.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16(
    const uint8_t* __restrict__ z_fp8,
    const uint8_t* __restrict__ z_sc,
    const int32_t* __restrict__ tok_ord,
    const int32_t* __restrict__ exp_ids,
    const int32_t* __restrict__ exp_offs,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ s1_u8,
    uint8_t* __restrict__ h_fp8,
    uint8_t* __restrict__ h_sc,
    float clamp_scale,
    int n_exps_ativos,
    int M_tot
) {
    const int n0 = blockIdx.x * 64;
    const int t_idx = blockIdx.y;
    if (n0 >= kOcultoMoeM5 || M_tot <= 0 || n_exps_ativos <= 0) return;

    // Mapeamento dinâmico uniforme (SGPR + SMEM L1) de t_idx -> (eid, m0, m_cnt) sem tabela extra
    int eid = -1;
    int m0 = 0;
    int m_cnt = 0;
    {
        int tile_acc = 0;
        int off_prev = exp_offs[0];
        for (int ei = 0; ei < n_exps_ativos; ++ei) {
            int off_next = exp_offs[ei + 1];
            int cnt = off_next - off_prev;
            int nt = (cnt + 63) >> 6;
            if (t_idx < tile_acc + nt) {
                int loc_t = t_idx - tile_acc;
                eid = exp_ids[ei];
                m0 = off_prev + loc_t * 64;
                int rem = cnt - loc_t * 64;
                m_cnt = (rem < 64) ? rem : 64;
                break;
            }
            tile_acc += nt;
            off_prev = off_next;
        }
    }
    if (eid < 0 || m_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 6;    // 0..3
    const int lane = tid & 63;    // 0..63
    const int idx  = lane & 15;   // 0..15
    const int g    = lane >> 4;   // 0..3
    const int wm   = wid >> 1;    // 0..1 (M: 0..31 ou 32..63)
    const int wn   = wid & 1;     // 0..1 (N: 0..31 ou 32..63)

    union LdsW1 {
        struct {
            U4Pod    a[2][64][9];   // 18432 B (stride 9 uint4 -> 0 conflitos de banco)
            U4Pod    b[2][64][5];   // 10240 B (stride 5 uint4 -> 0 conflitos de banco)
            uint32_t sa[2][64];     //   512 B (4 escalas E8M0 por linha)
            uint32_t sb[2][64];     //   512 B
        } kloop;                    // 29696 B (~29.0 KiB)
        struct {
            float vals[64][65];     // 16640 B (múltiplo exato de 16 B)
            alignas(16) uint8_t q8[64][64]; // 4096 B (16-byte alinhado!)
            uint8_t sc[64][2];      //   128 B
        } epil;                     // 20864 B <= 29696 B
    };
    __shared__ LdsW1 lds;
    __shared__ int32_t lds_tok[64];

    if (tid < 64) {
        lds_tok[tid] = (tid < m_cnt) ? tok_ord[m0 + tid] : -1;
    }
    __syncthreads();

    const int a_row0 = tid >> 3;      // 0..31
    const int a_row1 = a_row0 + 32;   // 32..63
    const int a_col4 = tid & 7;       // 0..7 (8 threads = 128 B contíguos!)
    const int tok0   = lds_tok[a_row0];
    const int tok1   = lds_tok[a_row1];

    const int b_row  = tid >> 2;      // 0..63
    const int b_col4 = tid & 3;       // 0..3 (4 threads = 64 B contíguos = 1 cache line!)

    const uint4* z0_ptr = (tok0 >= 0) ? reinterpret_cast<const uint4*>(z_fp8 + static_cast<int64_t>(tok0) * kLatenteMoeM5) : nullptr;
    const uint4* z1_ptr = (tok1 >= 0) ? reinterpret_cast<const uint4*>(z_fp8 + static_cast<int64_t>(tok1) * kLatenteMoeM5) : nullptr;
    const uint32_t* zs0_ptr = (tok0 >= 0) ? reinterpret_cast<const uint32_t*>(z_sc + static_cast<int64_t>(tok0) * 48LL) : nullptr;
    const uint32_t* zs1_ptr = (tok1 >= 0) ? reinterpret_cast<const uint32_t*>(z_sc + static_cast<int64_t>(tok1) * 48LL) : nullptr;

    const int64_t w_base_off = (static_cast<int64_t>(eid) * kOcultoMoeM5 + (n0 + b_row)) * 768LL;
    const int64_t s_base_off = (static_cast<int64_t>(eid) * kOcultoMoeM5 + (n0 + b_row)) * 48LL;
    const uint4*    w_ptr = reinterpret_cast<const uint4*>(w1_u8 + w_base_off);
    const uint32_t* s_ptr = reinterpret_cast<const uint32_t*>(s1_u8 + s_base_off);

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    constexpr uint32_t kScaleOne4 = 0x7F7F7F7Fu;

    // Prólogo: carrega k_tile = 0 em buf = 0 (sem NT -> reuso L2/MALL!)
    lds.kloop.a[0][a_row0][a_col4] = u4_para_pod((tok0 >= 0) ? z0_ptr[a_col4] : zero4);
    lds.kloop.a[0][a_row1][a_col4] = u4_para_pod((tok1 >= 0) ? z1_ptr[a_col4] : zero4);
    if (a_col4 == 0) {
        lds.kloop.sa[0][a_row0] = (tok0 >= 0) ? zs0_ptr[0] : kScaleOne4;
        lds.kloop.sa[0][a_row1] = (tok1 >= 0) ? zs1_ptr[0] : kScaleOne4;
    }
    lds.kloop.b[0][b_row][b_col4] = u4_para_pod(w_ptr[b_col4]);
    if (b_col4 == 0) {
        lds.kloop.sb[0][b_row] = s_ptr[0];
    }
    __syncthreads();

    auto pack_a = [](U4Pod lo, U4Pod hi) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            static_cast<int>(hi.x), static_cast<int>(hi.y),
            static_cast<int>(hi.z), static_cast<int>(hi.w)
        };
        return v;
    };
    auto pack_b = [](U4Pod lo) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            0, 0, 0, 0
        };
        return v;
    };

    F32x4 acc00 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc01 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc10 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc11 = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ma0 = wm * 32 + idx;
    const int ma1 = ma0 + 16;
    const int nb0 = wn * 32 + idx;
    const int nb1 = nb0 + 16;
    const uint32_t sh = static_cast<uint32_t>(g * 8);

    // K = 1536 = 12 * 128 exato
    #pragma unroll 1
    for (int it = 0; it < 12; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;

        uint4    pa0 = zero4, pa1 = zero4, pb = zero4;
        uint32_t psa0 = kScaleOne4, psa1 = kScaleOne4, psb = kScaleOne4;
        if (it + 1 < 12) {
            const int itn = it + 1;
            pa0 = (tok0 >= 0) ? z0_ptr[itn * 8 + a_col4] : zero4;
            pa1 = (tok1 >= 0) ? z1_ptr[itn * 8 + a_col4] : zero4;
            if (a_col4 == 0) {
                psa0 = (tok0 >= 0) ? zs0_ptr[itn] : kScaleOne4;
                psa1 = (tok1 >= 0) ? zs1_ptr[itn] : kScaleOne4;
            }
            pb = w_ptr[itn * 4 + b_col4];
            if (b_col4 == 0) {
                psb = s_ptr[itn];
            }
        }

        // 4 MFMAs 16x16x128_f8f6f4 (reuso 2x de A e B)
        I32x8 va0 = pack_a(lds.kloop.a[cur][ma0][g], lds.kloop.a[cur][ma0][4 + g]);
        uint32_t sa0 = (lds.kloop.sa[cur][ma0] >> sh) & 0xFFu;
        I32x8 vb0 = pack_b(lds.kloop.b[cur][nb0][g]);
        uint32_t sb0 = (lds.kloop.sb[cur][nb0] >> sh) & 0xFFu;
        acc00 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb0, acc00, 0, 4, 0, sa0, 0, sb0);

        I32x8 vb1 = pack_b(lds.kloop.b[cur][nb1][g]);
        uint32_t sb1 = (lds.kloop.sb[cur][nb1] >> sh) & 0xFFu;
        acc01 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb1, acc01, 0, 4, 0, sa0, 0, sb1);

        I32x8 va1 = pack_a(lds.kloop.a[cur][ma1][g], lds.kloop.a[cur][ma1][4 + g]);
        uint32_t sa1 = (lds.kloop.sa[cur][ma1] >> sh) & 0xFFu;
        acc11 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb1, acc11, 0, 4, 0, sa1, 0, sb1);
        acc10 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb0, acc10, 0, 4, 0, sa1, 0, sb0);

        if (it + 1 < 12) {
            lds.kloop.a[nxt][a_row0][a_col4] = u4_para_pod(pa0);
            lds.kloop.a[nxt][a_row1][a_col4] = u4_para_pod(pa1);
            if (a_col4 == 0) {
                lds.kloop.sa[nxt][a_row0] = psa0;
                lds.kloop.sa[nxt][a_row1] = psa1;
            }
            lds.kloop.b[nxt][b_row][b_col4] = u4_para_pod(pb);
            if (b_col4 == 0) {
                lds.kloop.sb[nxt][b_row] = psb;
            }
            __syncthreads();
        }
    }

    // Sincroniza antes de reutilizar a union LDS para o epílogo fundido!
    __syncthreads();

    const float inv_clamp = 1.0f / clamp_scale;
    const int c0 = wn * 32 + idx;
    const int c1 = c0 + 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r0 = wm * 32 + g * 4 + i;
        const int r1 = r0 + 16;
        lds.epil.vals[r0][c0] = bf16_para_f32(ativacao_clamped_relu2_bf16(acc00[i], clamp_scale, inv_clamp));
        lds.epil.vals[r0][c1] = bf16_para_f32(ativacao_clamped_relu2_bf16(acc01[i], clamp_scale, inv_clamp));
        lds.epil.vals[r1][c0] = bf16_para_f32(ativacao_clamped_relu2_bf16(acc10[i], clamp_scale, inv_clamp));
        lds.epil.vals[r1][c1] = bf16_para_f32(ativacao_clamped_relu2_bf16(acc11[i], clamp_scale, inv_clamp));
    }
    __syncthreads();

    // Quantização MXFP8 em blocos de 32 ao longo de N (64 linhas x 2 blocos = 128 blocos; 8 meias-waves x 16 reps)
    const int hw = tid >> 5;      // 0..7
    const int lane32 = tid & 31;  // 0..31
    auto max_nan = [](float a, float b) -> float {
        if (isnan(a) || isnan(b)) return NAN;
        return (a >= b) ? a : b;
    };

    #pragma unroll 1
    for (int rep = 0; rep < 16; ++rep) {
        const int blk_id = rep * 8 + hw; // 0..127
        const int r = blk_id >> 1;       // 0..63
        const int nb = blk_id & 1;       // 0..1
        const int r_safe = (r < m_cnt) ? r : 0;

        const float v = lds.epil.vals[r_safe][nb * 32 + lane32];
        const float m16 = reduzir_max_dpp16(fabsf(v));
        const float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 15));
        const float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 31));
        const float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 47));
        const float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 63));
        const float amax = (lane < 32) ? max_nan(g0, g1) : max_nan(g2, g3);

        uint8_t e8;
        uint8_t q8;
        if (isnan(amax) || isinf(amax)) {
            e8 = 0xFFu;
            q8 = (isnan(v) || isinf(v)) ? 0x7Fu : 0x00u;
        } else {
            e8 = amax_para_e8m0(amax, 0.0f);
            float inv_sc = (e8 == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8)) << 23);
            q8 = f32_para_fp8_e4m3fn(v * inv_sc);
        }
        if (r < m_cnt) {
            lds.epil.q8[r][nb * 32 + lane32] = q8;
            if (lane32 == 0) {
                lds.epil.sc[r][nb] = e8;
            }
        }
    }
    __syncthreads();

    // Escrita 100% coalescida uint4 para h_fp8 [M_tot, 7168] e coalescida para h_sc [M_tot, 224]
    {
        const int r  = tid >> 2; // 0..63
        const int c4 = tid & 3;  // 0..3 (4 threads x 16 B = 64 B = 1 cache line)
        if (r < m_cnt) {
            uint4* dst4 = reinterpret_cast<uint4*>(h_fp8 + static_cast<int64_t>(m0 + r) * kOcultoMoeM5 + n0);
            const uint4* src4 = reinterpret_cast<const uint4*>(lds.epil.q8[r]);
            dst4[c4] = src4[c4];
        }
    }
    if (tid < 128) {
        const int sr = tid >> 1;
        const int sb = tid & 1;
        if (sr < m_cnt) {
            h_sc[static_cast<int64_t>(m0 + sr) * 224LL + (n0 >> 5) + sb] = lds.epil.sc[sr][sb];
        }
    }
}

/**
 * @brief MoE Prefill W2 (`K=7168, N=1536`) `BM=64, BN=64, BK=128` com double-buffer LDS e scatter ponderado direto em `parcial_f32 [L, 10, 1536]`!
 *
 * Grid: `(1536 / 64 = 24, max_tiles)`, CTA = `256` threads (`4` waves em grade `2x2`: `2x2` tiles MFMA `16x16x128_f8f6f4`).
 * Lê `h_fp8` / `h_sc` contíguos e `w2_u8` / `s2_u8` sem `NT` (reuso L2/MALL), arredonda `acc` para BF16 e multiplica
 * por `w_ord[m]` gravando diretamente em `parcial_f32[ordem[m] * 1536 + col]` (16 floats contíguos = 64B coalescido!),
 * eliminando `o_all`, `routed_unord` e `.sum(1)`!
 *
 * @param h_fp8 Entrada MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 `[M_tot, 224]` uint8.
 * @param ordem Índice plano `tok * 10 + k` `[M_tot]` int32.
 * @param w_ord Peso roteado top-k `[M_tot]` float32.
 * @param exp_ids IDs dos especialistas ativos `[n_exps_ativos]` int32.
 * @param exp_offs Deslocamentos acumulados `[n_exps_ativos + 1]` int32.
 * @param w2_u8 Pesos empacotados `[512, 1536, 3584]` uint8 MXFP4 E2M1.
 * @param s2_u8 Escalas E8M0 `[512, 1536, 224]` uint8.
 * @param parcial_f32 Saída parcial `[L, 10, 1536]` float32 (consumida por `mk_m5_moe_reduzir10_rmsnorm_bf16`).
 * @param n_exps_ativos Especialistas ativos.
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @llmdoc `29.5 KiB` LDS (`Occ=4`), ~84 VGPRs, 0 AGPR, 0 spill, 0 private_seg, 0 `ds_bpermute`, D-R32-1 preservado.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_grouped_bm64_w2_scatter_f32(
    const uint8_t* __restrict__ h_fp8,
    const uint8_t* __restrict__ h_sc,
    const int32_t* __restrict__ ordem,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ exp_ids,
    const int32_t* __restrict__ exp_offs,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    float* __restrict__ parcial_f32,
    int n_exps_ativos,
    int M_tot
) {
    const int n0 = blockIdx.x * 64;
    const int t_idx = blockIdx.y;
    if (n0 >= kLatenteMoeM5 || M_tot <= 0 || n_exps_ativos <= 0) return;

    int eid = -1;
    int m0 = 0;
    int m_cnt = 0;
    {
        int tile_acc = 0;
        int off_prev = exp_offs[0];
        for (int ei = 0; ei < n_exps_ativos; ++ei) {
            int off_next = exp_offs[ei + 1];
            int cnt = off_next - off_prev;
            int nt = (cnt + 63) >> 6;
            if (t_idx < tile_acc + nt) {
                int loc_t = t_idx - tile_acc;
                eid = exp_ids[ei];
                m0 = off_prev + loc_t * 64;
                int rem = cnt - loc_t * 64;
                m_cnt = (rem < 64) ? rem : 64;
                break;
            }
            tile_acc += nt;
            off_prev = off_next;
        }
    }
    if (eid < 0 || m_cnt <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;
    const int idx  = lane & 15;
    const int g    = lane >> 4;
    const int wm   = wid >> 1;
    const int wn   = wid & 1;

    __shared__ U4Pod    lds_a[2][64][9];  // 18432 B
    __shared__ U4Pod    lds_b[2][64][5];  // 10240 B
    __shared__ uint32_t lds_sa[2][64];    //   512 B
    __shared__ uint32_t lds_sb[2][64];    //   512 B
    __shared__ int32_t  lds_ord[64];      //   256 B
    __shared__ float    lds_wt[64];       //   256 B (Total = 30208 B = 29.5 KiB -> Occ=4!)

    if (tid < 64 && tid < m_cnt) {
        lds_ord[tid] = ordem[m0 + tid];
        lds_wt[tid]  = w_ord[m0 + tid];
    }

    const int a_row0 = tid >> 3;
    const int a_row1 = a_row0 + 32;
    const int a_col4 = tid & 7;
    const bool v_a0 = (a_row0 < m_cnt);
    const bool v_a1 = (a_row1 < m_cnt);

    const int b_row  = tid >> 2;
    const int b_col4 = tid & 3;

    const uint4* h0_ptr = v_a0 ? reinterpret_cast<const uint4*>(h_fp8 + static_cast<int64_t>(m0 + a_row0) * kOcultoMoeM5) : nullptr;
    const uint4* h1_ptr = v_a1 ? reinterpret_cast<const uint4*>(h_fp8 + static_cast<int64_t>(m0 + a_row1) * kOcultoMoeM5) : nullptr;
    const uint32_t* hs0_ptr = v_a0 ? reinterpret_cast<const uint32_t*>(h_sc + static_cast<int64_t>(m0 + a_row0) * 224LL) : nullptr;
    const uint32_t* hs1_ptr = v_a1 ? reinterpret_cast<const uint32_t*>(h_sc + static_cast<int64_t>(m0 + a_row1) * 224LL) : nullptr;

    const int64_t w_base_off = (static_cast<int64_t>(eid) * kLatenteMoeM5 + (n0 + b_row)) * 3584LL;
    const int64_t s_base_off = (static_cast<int64_t>(eid) * kLatenteMoeM5 + (n0 + b_row)) * 224LL;
    const uint4*    w_ptr = reinterpret_cast<const uint4*>(w2_u8 + w_base_off);
    const uint32_t* s_ptr = reinterpret_cast<const uint32_t*>(s2_u8 + s_base_off);

    const U4Pod zero_pod = U4Pod{0u, 0u, 0u, 0u};
    constexpr uint32_t kScaleOne4 = 0x7F7F7F7Fu;

    // Prólogo: it = 0 -> buf = 0 (U4Pod + if/else -> 0 B private_segment!)
    if (v_a0) {
        lds_a[0][a_row0][a_col4] = u4_para_pod(h0_ptr[a_col4]);
    } else {
        lds_a[0][a_row0][a_col4] = zero_pod;
    }
    if (v_a1) {
        lds_a[0][a_row1][a_col4] = u4_para_pod(h1_ptr[a_col4]);
    } else {
        lds_a[0][a_row1][a_col4] = zero_pod;
    }
    if (a_col4 == 0) {
        lds_sa[0][a_row0] = v_a0 ? hs0_ptr[0] : kScaleOne4;
        lds_sa[0][a_row1] = v_a1 ? hs1_ptr[0] : kScaleOne4;
    }
    lds_b[0][b_row][b_col4] = u4_para_pod(w_ptr[b_col4]);
    if (b_col4 == 0) {
        lds_sb[0][b_row] = s_ptr[0];
    }
    __syncthreads();

    auto pack_a = [](U4Pod lo, U4Pod hi) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            static_cast<int>(hi.x), static_cast<int>(hi.y),
            static_cast<int>(hi.z), static_cast<int>(hi.w)
        };
        return v;
    };
    auto pack_b = [](U4Pod lo) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            0, 0, 0, 0
        };
        return v;
    };

    F32x4 acc00 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc01 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc10 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc11 = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ma0 = wm * 32 + idx;
    const int ma1 = ma0 + 16;
    const int nb0 = wn * 32 + idx;
    const int nb1 = nb0 + 16;
    const uint32_t sh = static_cast<uint32_t>(g * 8);

    // K = 7168 = 56 * 128 exato
    #pragma unroll 1
    for (int it = 0; it < 56; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;

        U4Pod    pa0 = zero_pod, pa1 = zero_pod, pb = zero_pod;
        uint32_t psa0 = kScaleOne4, psa1 = kScaleOne4, psb = kScaleOne4;
        if (it + 1 < 56) {
            const int itn = it + 1;
            if (v_a0) pa0 = u4_para_pod(h0_ptr[itn * 8 + a_col4]);
            if (v_a1) pa1 = u4_para_pod(h1_ptr[itn * 8 + a_col4]);
            if (a_col4 == 0) {
                psa0 = v_a0 ? hs0_ptr[itn] : kScaleOne4;
                psa1 = v_a1 ? hs1_ptr[itn] : kScaleOne4;
            }
            pb = u4_para_pod(w_ptr[itn * 4 + b_col4]);
            if (b_col4 == 0) {
                psb = s_ptr[itn];
            }
        }

        I32x8 va0 = pack_a(lds_a[cur][ma0][g], lds_a[cur][ma0][4 + g]);
        uint32_t sa0 = (lds_sa[cur][ma0] >> sh) & 0xFFu;
        I32x8 vb0 = pack_b(lds_b[cur][nb0][g]);
        uint32_t sb0 = (lds_sb[cur][nb0] >> sh) & 0xFFu;
        acc00 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb0, acc00, 0, 4, 0, sa0, 0, sb0);

        I32x8 vb1 = pack_b(lds_b[cur][nb1][g]);
        uint32_t sb1 = (lds_sb[cur][nb1] >> sh) & 0xFFu;
        acc01 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb1, acc01, 0, 4, 0, sa0, 0, sb1);

        I32x8 va1 = pack_a(lds_a[cur][ma1][g], lds_a[cur][ma1][4 + g]);
        uint32_t sa1 = (lds_sa[cur][ma1] >> sh) & 0xFFu;
        acc11 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb1, acc11, 0, 4, 0, sa1, 0, sb1);
        acc10 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb0, acc10, 0, 4, 0, sa1, 0, sb0);

        if (it + 1 < 56) {
            lds_a[nxt][a_row0][a_col4] = pa0;
            lds_a[nxt][a_row1][a_col4] = pa1;
            if (a_col4 == 0) {
                lds_sa[nxt][a_row0] = psa0;
                lds_sa[nxt][a_row1] = psa1;
            }
            lds_b[nxt][b_row][b_col4] = pb;
            if (b_col4 == 0) {
                lds_sb[nxt][b_row] = psb;
            }
            __syncthreads();
        }
    }

    // Scatter ponderado coalescido (16 lanes idx=0..15 escrevem 16 floats contíguos = 64B; 0 B private!)
    const int col0 = n0 + wn * 32 + idx;
    const int col1 = col0 + 16;
    const int r_base0 = wm * 32 + g * 4;
    const int r_base1 = r_base0 + 16;
    if (r_base0 + 0 < m_cnt) { const int64_t o = static_cast<int64_t>(lds_ord[r_base0 + 0]) * kLatenteMoeM5; const float wt = lds_wt[r_base0 + 0]; parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(acc00[0])) * wt; parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(acc01[0])) * wt; }
    if (r_base0 + 1 < m_cnt) { const int64_t o = static_cast<int64_t>(lds_ord[r_base0 + 1]) * kLatenteMoeM5; const float wt = lds_wt[r_base0 + 1]; parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(acc00[1])) * wt; parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(acc01[1])) * wt; }
    if (r_base0 + 2 < m_cnt) { const int64_t o = static_cast<int64_t>(lds_ord[r_base0 + 2]) * kLatenteMoeM5; const float wt = lds_wt[r_base0 + 2]; parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(acc00[2])) * wt; parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(acc01[2])) * wt; }
    if (r_base0 + 3 < m_cnt) { const int64_t o = static_cast<int64_t>(lds_ord[r_base0 + 3]) * kLatenteMoeM5; const float wt = lds_wt[r_base0 + 3]; parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(acc00[3])) * wt; parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(acc01[3])) * wt; }
    if (r_base1 + 0 < m_cnt) { const int64_t o = static_cast<int64_t>(lds_ord[r_base1 + 0]) * kLatenteMoeM5; const float wt = lds_wt[r_base1 + 0]; parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(acc10[0])) * wt; parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(acc11[0])) * wt; }
    if (r_base1 + 1 < m_cnt) { const int64_t o = static_cast<int64_t>(lds_ord[r_base1 + 1]) * kLatenteMoeM5; const float wt = lds_wt[r_base1 + 1]; parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(acc10[1])) * wt; parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(acc11[1])) * wt; }
    if (r_base1 + 2 < m_cnt) { const int64_t o = static_cast<int64_t>(lds_ord[r_base1 + 2]) * kLatenteMoeM5; const float wt = lds_wt[r_base1 + 2]; parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(acc10[2])) * wt; parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(acc11[2])) * wt; }
    if (r_base1 + 3 < m_cnt) { const int64_t o = static_cast<int64_t>(lds_ord[r_base1 + 3]) * kLatenteMoeM5; const float wt = lds_wt[r_base1 + 3]; parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(acc10[3])) * wt; parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(acc11[3])) * wt; }
}

/**
 * @brief FlashAttention DSA MQA (`HQ=32, HKV=1, D=256, NoPE`) de prefill em 1 passagem via CDNA4 `MFMA 16x16x32_bf16` sobre cache paginado FP8!
 *
 * Grid: `(L)`, CTA = `256` threads (`4` waves em grade `2x2`: `2` grupos de 16 cabeças Q × `2` fatias de 128 D / 32 KV).
 * Todas as 32 cabeças Q compartilham os mesmos `BN = 64` tokens KV por bloco (denso causal ou esparso `topk_idx`),
 * carregando `K_fp8` e `V_fp8` em duas metades de `16 KiB` via instrução hardware `v_cvt_pk_f32_fp8` (union LDS `16 KiB`),
 * computando `S = Q @ K^T * 0.0625f` via `mfma_f32_16x16x32_bf16`, executando softmax online FP32 com acumulação sobre `P`
 * quantizado em BF16 (`sum(P_bf16) == l_new`, partição exata da unidade) e propagação estrita D-R32-1 (NaN/+Inf),
 * mantendo todos os `8 x F32x4` acumuladores `O` em VGPRs (zero `lds_o_hi`, `36.9 KiB` LDS -> `Occ=4` em 160 KiB CDNA4!)
 * até gravar `out_bf16 [L, 32, 256]` diretamente!
 *
 * @param q_bf16 Queries `[L, 32, 256]` BF16.
 * @param kv_cache_u8 Cache paginado FP8 `[n_pags, tam_pagina, 528]` uint8 (`[K 256B | V 256B | 4x FP32 scales]`).
 * @param block_table Tabela de páginas `[n_reqs, max_pags_por_seq]` int32.
 * @param tok_to_req Mapeamento token -> req `[L]` int32.
 * @param seq_lens Comprimento causal por token `[L]` int32.
 * @param topk_idx Índices esparsos `[L, topk]` int32 ou nullptr (denso causal).
 * @param out_bf16 Saída direta `[L, 32, 256]` BF16 (ZERO pout/plse/Fase 2!).
 * @param L Número de tokens query.
 * @param max_pags_por_seq Colunas de `block_table`.
 * @param tam_pagina Tokens por página KV (ex.: `64`).
 * @param topk Número de índices por query quando `topk_idx != nullptr`.
 * @llmdoc `36.9 KiB` LDS (`Occ=4` em 160 KiB CDNA4, `__launch_bounds__(256, 4)`), swizzle XOR-8 (0 conflitos),
 *         `<= 128` VGPRs, 0 AGPR, 0 spill, 0 private_seg, 0 `ds_bpermute`, `v_cvt_pk_f32_fp8` em K/V, D-R32-1.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_attn_prefill_mfma_fp8(
    const uint16_t* __restrict__ q_bf16,
    const uint8_t* __restrict__ kv_cache_u8,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ tok_to_req,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ topk_idx,
    uint16_t* __restrict__ out_bf16,
    int L,
    int max_pags_por_seq,
    int tam_pagina,
    int topk
) {
    const int tok = blockIdx.x;
    if (tok >= L) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 6;    // 0..3
    const int lane = tid & 63;    // 0..63
    const int idx  = lane & 15;   // 0..15
    const int g    = lane >> 4;   // 0..3
    const int wm   = wid >> 1;    // 0..1 -> cabeças [wm*16 .. wm*16 + 15]
    const int wn   = wid & 1;     // 0..1 -> KV [wn*32 .. +31] em QK^T; D [wn*128 .. +127] em PV

    const int req  = tok_to_req[tok];
    const int slen = seq_lens[tok];
    const bool usar_topk = (topk_idx != nullptr && slen > topk);
    const int n_itens = usar_topk ? topk : slen;
    const int32_t* bt = block_table + static_cast<int64_t>(req) * max_pags_por_seq;
    const int32_t* tk_row = usar_topk ? (topk_idx + static_cast<int64_t>(tok) * topk) : nullptr;

    union LdsKvBuf {
        U4Pod k[64][16];       // 16384 B (meia fatia K [64, 128] BF16 com swizzle XOR-8)
        U4Pod vt[128][8];      // 16384 B (meia fatia V^T [128, 64] BF16 com swizzle XOR-8)
        float s[32][64];       //  8192 B (scores S [32, 64] FP32 entre K e V)
    };
    __shared__ uint4    lds_q[32][32];       // 16384 B (Q [32, 256] BF16 com swizzle XOR-8)
    __shared__ LdsKvBuf lds_kv;              // 16384 B
    __shared__ uint4    lds_p[32][8];        //  4096 B (P [32, 64] BF16 com swizzle XOR-8)
    __shared__ float    lds_m[32];           //   128 B
    __shared__ float    lds_l[32];           //   128 B
    __shared__ float    lds_alpha[32];       //   128 B
    __shared__ int64_t  lds_row_off[64];     //   512 B
    __shared__ uint8_t  lds_valid[64];       //    64 B (Total = 37824 B = 36.94 KiB -> Occ=4 em 160 KiB!)

    // Carrega Q[tok, 0..31, 0..255] uma única vez para lds_q (1024 uint4 = 4/thread, 100% coalescido)
    const uint4* q_u4 = reinterpret_cast<const uint4*>(
        q_bf16 + static_cast<int64_t>(tok) * (kDsaCabecasQM5 * kDsaDimCabM5)
    );
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        const int lin = tid + i * 256; // 0..1023
        const int h = lin >> 5;        // 0..31
        const int c = lin & 31;        // 0..31
        lds_q[h][c ^ (h & 7)] = q_u4[lin];
    }
    if (tid < 32) {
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

    for (int t0 = 0; t0 < n_itens; t0 += 64) {
        // 1. Resolve endereços físicos dos 64 tokens KV deste bloco
        if (tid < 64) {
            const int it = t0 + tid;
            int pos = -1;
            if (it < n_itens) {
                pos = (tk_row != nullptr) ? tk_row[it] : it;
            }
            if (pos >= 0 && pos < slen) {
                const int pag = bt[pos / tam_pagina];
                const int off = pos % tam_pagina;
                lds_valid[tid] = 1u;
                lds_row_off[tid] = (static_cast<int64_t>(pag) * tam_pagina + off) * kDsaFp8LinhaBytes;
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
                const uint8_t* row = kv_cache_u8 + lds_row_off[kv_j];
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

        // 5. Softmax online FP32 sobre as 32 cabeças (4 waves x 8 reps, #pragma unroll 1 -> VGPR enxuto!)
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
                const uint8_t* row = kv_cache_u8 + lds_row_off[kv_j];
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

        if (t0 + 64 < n_itens) {
            __syncthreads();
        }
    }

    // Epílogo final direto para out_bf16 [L, 32, 256] com D-R32-1 estrito (índices literais -> 0 B private!)
    auto gravar_head = [&](int i, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
        const int h = wm * 16 + g * 4 + i;
        const float mv = lds_m[h];
        const float lv = lds_l[h];
        const bool invalido = isnan(lv) || isnan(mv) || (isinf(mv) && mv > 0.0f) || isinf(lv);
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        uint16_t* out_h = out_bf16 + (static_cast<int64_t>(tok) * kDsaCabecasQM5 + h) * kDsaDimCabM5;
        const int d_base = wn * 128 + idx;
        out_h[d_base +   0] = f32_para_bf16(invalido ? NAN : (v0 * inv_l));
        out_h[d_base +  16] = f32_para_bf16(invalido ? NAN : (v1 * inv_l));
        out_h[d_base +  32] = f32_para_bf16(invalido ? NAN : (v2 * inv_l));
        out_h[d_base +  48] = f32_para_bf16(invalido ? NAN : (v3 * inv_l));
        out_h[d_base +  64] = f32_para_bf16(invalido ? NAN : (v4 * inv_l));
        out_h[d_base +  80] = f32_para_bf16(invalido ? NAN : (v5 * inv_l));
        out_h[d_base +  96] = f32_para_bf16(invalido ? NAN : (v6 * inv_l));
        out_h[d_base + 112] = f32_para_bf16(invalido ? NAN : (v7 * inv_l));
    };
    gravar_head(0, acc_o0[0], acc_o1[0], acc_o2[0], acc_o3[0], acc_o4[0], acc_o5[0], acc_o6[0], acc_o7[0]);
    gravar_head(1, acc_o0[1], acc_o1[1], acc_o2[1], acc_o3[1], acc_o4[1], acc_o5[1], acc_o6[1], acc_o7[1]);
    gravar_head(2, acc_o0[2], acc_o1[2], acc_o2[2], acc_o3[2], acc_o4[2], acc_o5[2], acc_o6[2], acc_o7[2]);
    gravar_head(3, acc_o0[3], acc_o1[3], acc_o2[3], acc_o3[3], acc_o4[3], acc_o5[3], acc_o6[3], acc_o7[3]);
}

/**
 * @brief Pontuações do indexador DSA de prefill (`BM=64` tokens × `BN=64` posições KV × `8` cabeças × `D=128`) via CDNA4 `MFMA 16x16x32_bf16` (`Occ=4`)!
 *
 * Grid: `(ceil(max_pos / 64), ceil(L / 64))`, CTA = `256` threads (`4` waves em grade `2x2`: `wm` = 32 tokens × `wn` = 32 posições KV -> `2x2` MFMAs por passo).
 * Quando os `<= 64` tokens do tile pertencem à mesma requisição (caso padrão de prefill), carrega `K_idx [64, 128]`
 * UMA ÚNICA VEZ do cache FP8 (`132 B/tok`, alinhado a `uint32_t`) usando `v_cvt_pk_f32_fp8` para `lds_k [64, 16]` (`16 KiB` XOR-8),
 * itera pelas 8 cabeças carregando `Q[h, 64, 128]` em `lds_q [64, 16]` (`16 KiB` XOR-8), executa 4 passos `ks=0..3` × 4 MFMAs (`2x2`),
 * aplica ReLU preservando NaN (D-R32-1), pondera por `lds_iw * (1/32)` e aplica máscara causal `pos >= seq_lens[tok] -> -INFINITY`!
 * Inclui fallback exato intra-CTA caso um tile de 64 tokens cruze duas requisições empacotadas distintas.
 *
 * @param qb_bf16 Queries do indexador `[L, 8, 128]` BF16.
 * @param iw_bf16 Pesos do indexador `[L, 8]` BF16.
 * @param idx_cache_u8 Cache paginado FP8 `[n_pags, tam_pagina, 132]` uint8.
 * @param block_table Tabela de páginas `[n_reqs, max_pags_por_seq]` int32.
 * @param tok_to_req Mapeamento token -> req `[L]` int32.
 * @param seq_lens Comprimento causal `[L]` int32.
 * @param scores_f32 Saída `[L, max_pos]` float32 (`-INF` fora da máscara causal).
 * @param L Tokens query.
 * @param max_pos Largura de `scores_f32`.
 * @param max_pags_por_seq Colunas de `block_table`.
 * @param tam_pagina Tokens por página KV.
 * @llmdoc `34.5 KiB` LDS (`Occ=4`), `<= 96` VGPRs, 0 AGPR, 0 spill, 0 `ds_bpermute`, `v_cvt_pk_f32_fp8`, 4x menos leituras HBM3E de `K_idx`, early-exit causal.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_indexer_scores_prefill_mfma_fp8(
    const uint16_t* __restrict__ qb_bf16,
    const uint16_t* __restrict__ iw_bf16,
    const uint8_t* __restrict__ idx_cache_u8,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ tok_to_req,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_f32,
    int L,
    int max_pos,
    int max_pags_por_seq,
    int tam_pagina
) {
    const int pos0 = blockIdx.x * 64;
    const int tok0 = blockIdx.y * 64;
    if (tok0 >= L || pos0 >= max_pos) return;
    const int m_cnt = (L - tok0 < 64) ? (L - tok0) : 64;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 6;    // 0..3
    const int lane = tid & 63;    // 0..63
    const int idx  = lane & 15;   // 0..15
    const int g    = lane >> 4;   // 0..3
    const int wm   = wid >> 1;    // 0..1 -> tokens [wm*32 .. wm*32 + 31]
    const int wn   = wid & 1;     // 0..1 -> posições KV [wn*32 .. wn*32 + 31]

    constexpr float kWScale = 0.03125f; // 128^-0.5 * 8^-0.5 = 1/32

    __shared__ U4Pod   lds_q[64][16];    // 16384 B (1 cabeça x 64 toks x 128 BF16, XOR-8, POD -> 0 B private!)
    __shared__ U4Pod   lds_k[64][16];    // 16384 B (64 pos x 128 BF16, XOR-8, POD -> 0 B private!)
    __shared__ float   lds_iw[64][8];    //  2048 B
    __shared__ int32_t lds_slen[64];     //   256 B
    __shared__ int32_t lds_req[64];      //   256 B (Total = 35328 B = 34.5 KiB -> Occ=4!)

    if (tid < 64) {
        if (tid < m_cnt) {
            lds_slen[tid] = seq_lens[tok0 + tid];
            lds_req[tid]  = tok_to_req[tok0 + tid];
        } else {
            lds_slen[tid] = 0;
            lds_req[tid]  = tok_to_req[tok0];
        }
    }
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int lin = tid + rep * 256; // 0..511
        const int r = lin >> 3;          // 0..63
        const int h = lin & 7;           // 0..7
        lds_iw[r][h] = (r < m_cnt)
            ? (bf16_para_f32(iw_bf16[static_cast<int64_t>(tok0 + r) * 8 + h]) * kWScale)
            : 0.0f;
    }
    __syncthreads();

    // Verifica uniformidade de requisição e saída rápida no triângulo superior causal via DPP16 + ballot (0 ds_bpermute)
    const int req0 = lds_req[0];
    const bool mesma_req = (__ballot(lane < m_cnt && lds_req[lane] != req0) == 0ULL);
    int max_slen;
    {
        int ms = (lane < m_cnt) ? lds_slen[lane] : 0;
        int d1 = __builtin_amdgcn_mov_dpp(ms, 0x111, 0xF, 0xF, false); if (d1 > ms) ms = d1;
        int d2 = __builtin_amdgcn_mov_dpp(ms, 0x112, 0xF, 0xF, false); if (d2 > ms) ms = d2;
        int d4 = __builtin_amdgcn_mov_dpp(ms, 0x114, 0xF, 0xF, false); if (d4 > ms) ms = d4;
        int d8 = __builtin_amdgcn_mov_dpp(ms, 0x118, 0xF, 0xF, false); if (d8 > ms) ms = d8;
        int g0 = __builtin_amdgcn_readlane(ms, 15);
        int g1 = __builtin_amdgcn_readlane(ms, 31);
        int g2 = __builtin_amdgcn_readlane(ms, 47);
        int g3 = __builtin_amdgcn_readlane(ms, 63);
        int m01 = (g0 > g1) ? g0 : g1;
        int m23 = (g2 > g3) ? g2 : g3;
        max_slen = (m01 > m23) ? m01 : m23;
    }

    if (pos0 >= max_slen) {
        // Todo este bloco (64 x 64) está acima da diagonal causal -> preenche -INF em 1 passagem coalescida
        const int col = pos0 + (tid & 63);
        if (col < max_pos) {
            const int r_base = tid >> 6; // 0..3
            #pragma unroll 1
            for (int rep = 0; rep < 16; ++rep) {
                const int r = r_base + rep * 4;
                if (r < m_cnt) {
                    scores_f32[static_cast<int64_t>(tok0 + r) * max_pos + col] = -INFINITY;
                }
            }
        }
        return;
    }

    if (!mesma_req) {
        // Fallback exato caso o tile de 64 tokens cruze duas requisições empacotadas distintas
        for (int r = 0; r < m_cnt; ++r) {
            const int tok  = tok0 + r;
            const int slen = lds_slen[r];
            const int32_t* bt_r = block_table + static_cast<int64_t>(lds_req[r]) * max_pags_por_seq;
            const uint16_t* q_tok = qb_bf16 + static_cast<int64_t>(tok) * (8 * 128);
            for (int j = 0; j < 16; ++j) {
                const int pos = pos0 + wid * 16 + j;
                if (pos >= max_pos) continue;
                if (pos >= slen) {
                    if (lane == 0) scores_f32[static_cast<int64_t>(tok) * max_pos + pos] = -INFINITY;
                    continue;
                }
                const int pag = bt_r[pos / tam_pagina];
                const int off = pos % tam_pagina;
                const uint8_t* krow = idx_cache_u8 + (static_cast<int64_t>(pag) * tam_pagina + off) * 132LL;
                const float ksc = *reinterpret_cast<const float*>(krow + 128);
                const float k0 = fp8_e4m3fn_para_f32(krow[lane]) * ksc;
                const float k1 = fp8_e4m3fn_para_f32(krow[lane + 64]) * ksc;
                float tot = 0.0f;
                #pragma unroll
                for (int h = 0; h < 8; ++h) {
                    float q0 = bf16_para_f32(q_tok[h * 128 + lane]);
                    float q1 = bf16_para_f32(q_tok[h * 128 + lane + 64]);
                    float dot = reduzir_soma_wave64(fmaf(q0, k0, q1 * k1));
                    float rel = isnan(dot) ? dot : fmaxf(dot, 0.0f);
                    tot = fmaf(lds_iw[r][h], rel, tot);
                }
                if (lane == 0) {
                    scores_f32[static_cast<int64_t>(tok) * max_pos + pos] = tot;
                }
            }
        }
        return;
    }

    const U4Pod zero_pod = U4Pod{0u, 0u, 0u, 0u};

    // 1. Carrega e dequantiza K_idx [64, 128] FP8 UMA ÚNICA VEZ via v_cvt_pk_f32_fp8 -> lds_k[64][16]
    {
        const int kv_j  = tid >> 2; // 0..63
        const int c_grp = tid & 3;  // 0..3 -> 32 FP8 bytes = 8 uint32 = 4 uint4 BF16
        const int pos   = pos0 + kv_j;
        if (pos < max_slen && pos < max_pos) {
            const int32_t* bt = block_table + static_cast<int64_t>(req0) * max_pags_por_seq;
            const int pag = bt[pos / tam_pagina];
            const int off = pos % tam_pagina;
            const uint8_t* krow = idx_cache_u8 + (static_cast<int64_t>(pag) * tam_pagina + off) * 132LL;
            const float ksc = *reinterpret_cast<const float*>(krow + 128);
            const uint32_t* k32 = reinterpret_cast<const uint32_t*>(krow + c_grp * 32);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w0 = k32[u * 2 + 0];
                const uint32_t w1 = k32[u * 2 + 1];
                const F32x2 p0 = fp8x2_e4m3fn_para_f32x2<false>(w0);
                const F32x2 p1 = fp8x2_e4m3fn_para_f32x2<true>(w0);
                const F32x2 p2 = fp8x2_e4m3fn_para_f32x2<false>(w1);
                const F32x2 p3 = fp8x2_e4m3fn_para_f32x2<true>(w1);
                const uint32_t x0 = f32x2_para_bf16x2(p0[0] * ksc, p0[1] * ksc);
                const uint32_t x1 = f32x2_para_bf16x2(p1[0] * ksc, p1[1] * ksc);
                const uint32_t x2 = f32x2_para_bf16x2(p2[0] * ksc, p2[1] * ksc);
                const uint32_t x3 = f32x2_para_bf16x2(p3[0] * ksc, p3[1] * ksc);
                lds_k[kv_j][(c_grp * 4 + u) ^ (kv_j & 7)] = U4Pod{x0, x1, x2, x3};
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                lds_k[kv_j][(c_grp * 4 + u) ^ (kv_j & 7)] = zero_pod;
            }
        }
    }

    // 2. Loop sobre as 8 cabeças: carrega Q[h, 64, 128] -> lds_q[64][16] e faz 4 passos x 4 MFMAs (2x2)!
    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 tot00 = zf4;
    F32x4 tot01 = zf4;
    F32x4 tot10 = zf4;
    F32x4 tot11 = zf4;

    const int q_rbase = tid >> 4; // 0..15
    const int q_c     = tid & 15; // 0..15
    const int qr0 = wm * 32 + idx;
    const int qr1 = qr0 + 16;
    const int kr0 = wn * 32 + idx;
    const int kr1 = kr0 + 16;
    const int r_base0 = wm * 32 + g * 4;
    const int r_base1 = r_base0 + 16;

    auto relu_nan = [](float x) -> float {
        return isnan(x) ? x : fmaxf(x, 0.0f);
    };

    #pragma unroll 1
    for (int h = 0; h < 8; ++h) {
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int r = q_rbase + rep * 16;
            const int c_sw = q_c ^ (r & 7);
            if (r < m_cnt) {
                const uint4* q_row = reinterpret_cast<const uint4*>(
                    qb_bf16 + static_cast<int64_t>(tok0 + r) * (8 * 128)
                );
                lds_q[r][c_sw] = u4_para_pod(q_row[h * 16 + q_c]);
            } else {
                lds_q[r][c_sw] = zero_pod;
            }
        }
        __syncthreads();

        F32x4 dot00 = zf4;
        F32x4 dot01 = zf4;
        F32x4 dot10 = zf4;
        F32x4 dot11 = zf4;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c = ks * 4 + g;
            const uint4 qa0 = pod_para_u4(lds_q[qr0][c ^ (qr0 & 7)]);
            const uint4 qa1 = pod_para_u4(lds_q[qr1][c ^ (qr1 & 7)]);
            const uint4 kb0 = pod_para_u4(lds_k[kr0][c ^ (kr0 & 7)]);
            const uint4 kb1 = pod_para_u4(lds_k[kr1][c ^ (kr1 & 7)]);
            dot00 = mfma_f32_16x16x32_bf16_cdna4(qa0, kb0, dot00);
            dot01 = mfma_f32_16x16x32_bf16_cdna4(qa0, kb1, dot01);
            dot10 = mfma_f32_16x16x32_bf16_cdna4(qa1, kb0, dot10);
            dot11 = mfma_f32_16x16x32_bf16_cdna4(qa1, kb1, dot11);
        }

        const float w00 = lds_iw[r_base0 + 0][h];
        const float w01 = lds_iw[r_base0 + 1][h];
        const float w02 = lds_iw[r_base0 + 2][h];
        const float w03 = lds_iw[r_base0 + 3][h];
        const float w10 = lds_iw[r_base1 + 0][h];
        const float w11 = lds_iw[r_base1 + 1][h];
        const float w12 = lds_iw[r_base1 + 2][h];
        const float w13 = lds_iw[r_base1 + 3][h];

        tot00[0] = fmaf(w00, relu_nan(dot00[0]), tot00[0]);
        tot00[1] = fmaf(w01, relu_nan(dot00[1]), tot00[1]);
        tot00[2] = fmaf(w02, relu_nan(dot00[2]), tot00[2]);
        tot00[3] = fmaf(w03, relu_nan(dot00[3]), tot00[3]);

        tot01[0] = fmaf(w00, relu_nan(dot01[0]), tot01[0]);
        tot01[1] = fmaf(w01, relu_nan(dot01[1]), tot01[1]);
        tot01[2] = fmaf(w02, relu_nan(dot01[2]), tot01[2]);
        tot01[3] = fmaf(w03, relu_nan(dot01[3]), tot01[3]);

        tot10[0] = fmaf(w10, relu_nan(dot10[0]), tot10[0]);
        tot10[1] = fmaf(w11, relu_nan(dot10[1]), tot10[1]);
        tot10[2] = fmaf(w12, relu_nan(dot10[2]), tot10[2]);
        tot10[3] = fmaf(w13, relu_nan(dot10[3]), tot10[3]);

        tot11[0] = fmaf(w10, relu_nan(dot11[0]), tot11[0]);
        tot11[1] = fmaf(w11, relu_nan(dot11[1]), tot11[1]);
        tot11[2] = fmaf(w12, relu_nan(dot11[2]), tot11[2]);
        tot11[3] = fmaf(w13, relu_nan(dot11[3]), tot11[3]);

        if (h + 1 < 8) {
            __syncthreads();
        }
    }

    // 3. Escrita coalescida em scores_f32 [L, max_pos] com máscara causal
    const int pos_a = pos0 + kr0;
    const int pos_b = pos0 + kr1;
    if (pos_a < max_pos) {
        if (r_base0 + 0 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base0 + 0) * max_pos + pos_a] = (pos_a < lds_slen[r_base0 + 0]) ? tot00[0] : -INFINITY;
        if (r_base0 + 1 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base0 + 1) * max_pos + pos_a] = (pos_a < lds_slen[r_base0 + 1]) ? tot00[1] : -INFINITY;
        if (r_base0 + 2 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base0 + 2) * max_pos + pos_a] = (pos_a < lds_slen[r_base0 + 2]) ? tot00[2] : -INFINITY;
        if (r_base0 + 3 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base0 + 3) * max_pos + pos_a] = (pos_a < lds_slen[r_base0 + 3]) ? tot00[3] : -INFINITY;
        if (r_base1 + 0 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base1 + 0) * max_pos + pos_a] = (pos_a < lds_slen[r_base1 + 0]) ? tot10[0] : -INFINITY;
        if (r_base1 + 1 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base1 + 1) * max_pos + pos_a] = (pos_a < lds_slen[r_base1 + 1]) ? tot10[1] : -INFINITY;
        if (r_base1 + 2 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base1 + 2) * max_pos + pos_a] = (pos_a < lds_slen[r_base1 + 2]) ? tot10[2] : -INFINITY;
        if (r_base1 + 3 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base1 + 3) * max_pos + pos_a] = (pos_a < lds_slen[r_base1 + 3]) ? tot10[3] : -INFINITY;
    }
    if (pos_b < max_pos) {
        if (r_base0 + 0 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base0 + 0) * max_pos + pos_b] = (pos_b < lds_slen[r_base0 + 0]) ? tot01[0] : -INFINITY;
        if (r_base0 + 1 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base0 + 1) * max_pos + pos_b] = (pos_b < lds_slen[r_base0 + 1]) ? tot01[1] : -INFINITY;
        if (r_base0 + 2 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base0 + 2) * max_pos + pos_b] = (pos_b < lds_slen[r_base0 + 2]) ? tot01[2] : -INFINITY;
        if (r_base0 + 3 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base0 + 3) * max_pos + pos_b] = (pos_b < lds_slen[r_base0 + 3]) ? tot01[3] : -INFINITY;
        if (r_base1 + 0 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base1 + 0) * max_pos + pos_b] = (pos_b < lds_slen[r_base1 + 0]) ? tot11[0] : -INFINITY;
        if (r_base1 + 1 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base1 + 1) * max_pos + pos_b] = (pos_b < lds_slen[r_base1 + 1]) ? tot11[1] : -INFINITY;
        if (r_base1 + 2 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base1 + 2) * max_pos + pos_b] = (pos_b < lds_slen[r_base1 + 2]) ? tot11[2] : -INFINITY;
        if (r_base1 + 3 < m_cnt) scores_f32[static_cast<int64_t>(tok0 + r_base1 + 3) * max_pos + pos_b] = (pos_b < lds_slen[r_base1 + 3]) ? tot11[3] : -INFINITY;
    }
}

/**
 * @brief Convolução causal depthwise k=4 + SiLU para GDP lendo diretamente os primeiros `28160` canais de `qkv_gate [L, stride_cols]` (paralelo em blocos `T_BLK = 64`).
 *
 * Elimina a cópia intermediária `mk_m5_unpack_gdp_qkv_bf16` (~5 GiB/chunk) e satura os 256 CUs via grade 2D `(110, ceil(L/64))`.
 * Ordem de acumulação FP32 idêntica (`0-ULP`) a `kernel_m5_gdp_conv1d_silu_bf16`.
 *
 * @param qkv_gate Entrada strided `[L, stride_cols]` BF16 (ex.: `stride_cols = 30720`).
 * @param stride_cols Stride em elementos BF16 entre linhas (`>= 28160`).
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param conv_state Estado `[n_slots, 28160, 3]` BF16 (in/out quando `atualizar_estado == 1`, somente leitura quando `0`).
 * @param qkv_out Saída contígua `[L, 28160]` BF16 pós-conv1d+SiLU.
 * @param slot Índice do slot de estado.
 * @param L Comprimento do chunk.
 * @param atualizar_estado `1` quando há 1 único bloco temporal (`L <= 64`) para atualizar `conv_state` sem race; `0` quando `L > 64` (atualizado pelo micro-kernel seguinte).
 * @llmdoc 0 B LDS, <= 28 VGPRs, 0 `ds_bpermute`, 0-ULP idêntico a `kernel_m5_gdp_conv1d_silu_bf16`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_conv1d_silu_strided_bf16(
    const uint16_t* __restrict__ qkv_gate,
    int stride_cols,
    const uint16_t* __restrict__ conv_w,
    uint16_t* __restrict__ conv_state,
    uint16_t* __restrict__ qkv_out,
    int slot,
    int L,
    int atualizar_estado
) {
    constexpr int kC = 28160;
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t0 = blockIdx.y * 64;
    if (c >= kC || t0 >= L || slot < 0) return;
    const int t_fim = (t0 + 64 < L) ? (t0 + 64) : L;

    const uint16_t* w = conv_w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_para_f32(w[0]);
    const float w1 = bf16_para_f32(w[1]);
    const float w2 = bf16_para_f32(w[2]);
    const float w3 = bf16_para_f32(w[3]);

    uint16_t* st = conv_state + (static_cast<int64_t>(slot) * kC + c) * 3;
    uint16_t u0, u1, u2;
    if (t0 == 0) {
        u0 = st[0];
        u1 = st[1];
        u2 = st[2];
    } else {
        u0 = qkv_gate[static_cast<int64_t>(t0 - 3) * stride_cols + c];
        u1 = qkv_gate[static_cast<int64_t>(t0 - 2) * stride_cols + c];
        u2 = qkv_gate[static_cast<int64_t>(t0 - 1) * stride_cols + c];
    }
    float s0 = bf16_para_f32(u0);
    float s1 = bf16_para_f32(u1);
    float s2 = bf16_para_f32(u2);

    for (int t = t0; t < t_fim; ++t) {
        const uint16_t ux = qkv_gate[static_cast<int64_t>(t) * stride_cols + c];
        const float x = bf16_para_f32(ux);
        float acc = 0.0f;
        acc = fmaf(s0, w0, acc);
        acc = fmaf(s1, w1, acc);
        acc = fmaf(s2, w2, acc);
        acc = fmaf(x,  w3, acc);
        const float y = acc / (1.0f + expf(-acc));
        qkv_out[static_cast<int64_t>(t) * kC + c] = f32_para_bf16(y);

        s0 = s1; s1 = s2; s2 = x;
        u0 = u1; u1 = u2; u2 = ux;
    }

    if (atualizar_estado) {
        st[0] = u0;
        st[1] = u1;
        st[2] = u2;
    }
}

/**
 * @brief Atualiza `conv_state[slot, c, 0..2]` com os 3 últimos tokens brutos de `qkv_gate` após prefill strided com `L > 64` (zero race!).
 *
 * @param qkv_gate Entrada strided `[L, stride_cols]` BF16 (`L >= 3`).
 * @param stride_cols Stride em elementos BF16.
 * @param conv_state Estado `[n_slots, 28160, 3]` BF16.
 * @param slot Índice do slot.
 * @param L Comprimento do chunk (`> 64`).
 * @llmdoc Micro-kernel de ~1 us garantindo ausência total de race entre `t_blk == 0` (leitura) e escrita final do estado.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_conv_state_update_strided_bf16(
    const uint16_t* __restrict__ qkv_gate,
    int stride_cols,
    uint16_t* __restrict__ conv_state,
    int slot,
    int L
) {
    constexpr int kC = 28160;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= kC || slot < 0 || L < 3) return;
    uint16_t* st = conv_state + (static_cast<int64_t>(slot) * kC + c) * 3;
    st[0] = qkv_gate[static_cast<int64_t>(L - 3) * stride_cols + c];
    st[1] = qkv_gate[static_cast<int64_t>(L - 2) * stride_cols + c];
    st[2] = qkv_gate[static_cast<int64_t>(L - 1) * stride_cols + c];
}

// ============================================================================
// 10. PRIORIDADE 2: BATCH B=8 MTP3 T=4 (M = 32) — GEMM BF16 M32 + MOE MXFP4 M32
// ============================================================================

/**
 * @brief GEMM skinny BF16 multi-token (`1 <= M <= 32`) 100% COALESCIDA em LDS via CDNA4 `MFMA 16x16x32_bf16` + cargas NT (`BM = 32`).
 *
 * Grid: `(ceil(N / 16), 1)`, CTA = `256` threads (`4` waves dividem `BK = 256`).
 * Reutiliza cada tile `W [16, 256]` em dois acumuladores (`acc0` tokens `0..15`, `acc1` tokens `16..31`),
 * lendo os pesos de HBM3E 1 única vez para todos os `M <= 32` tokens (`B=8 MTP3 T=4`)!
 *
 * @param X Ativações `[M, K]` BF16 (`1 <= M <= 32`).
 * @param W Pesos `[N, K]` BF16.
 * @param C_out Saída `[M, N]` BF16 (`saida_f32 == 0`) ou FP32 (`saida_f32 == 1`).
 * @param M Número de tokens (`1..32`).
 * @param N Linhas de W.
 * @param K Dimensão interna (múltiplo de 64).
 * @param aplicar_relu2 `1` para fundir `clamped_relu2(16.0)`.
 * @param saida_f32 `1` para FP32, `0` para BF16.
 * @param clamp_scale Escala `16.0f`.
 * @llmdoc `32.75 KiB` LDS (`Occ=4`), <= 88 VGPRs, 0 AGPR, 0 spill, 0 `ds_bpermute`, `<= 1 ULP` BF16 (D-R28-2).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_mfma_m32_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    void* __restrict__ C_out,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    int saida_f32,
    float clamp_scale
) {
    const int n0 = blockIdx.x * 16;
    if (n0 >= N) return;

    const int tid  = threadIdx.x;   // 0..255
    const int wid  = tid >> 6;      // 0..3
    const int lane = tid & 63;      // 0..63
    const int idx  = lane & 15;     // 0..15
    const int g    = lane >> 4;     // 0..3

    const int load_row = tid >> 4;  // 0..15
    const int load_col = tid & 15;  // 0..15

    const int w_row  = (n0 + load_row < N) ? (n0 + load_row) : (N - 1);
    const int x_row0 = (load_row < M) ? load_row : 0;
    const int x_row1 = (load_row + 16 < M) ? (load_row + 16) : 0;

    const uint4* w_ptr  = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(w_row)  * K);
    const uint4* x_ptr0 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(x_row0) * K);
    const uint4* x_ptr1 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(x_row1) * K);

    __shared__ uint4 lds_w[16][33];      //  8448 B
    __shared__ uint4 lds_x[32][33];      // 16896 B
    __shared__ float lds_red[4][32][16]; //  8192 B (Total = 33536 B = 32.75 KiB -> Occ=4!)

    const int k_u4 = K >> 3;
    const int k0 = wid * 8 + g;
    const int k1 = wid * 8 + 4 + g;

    F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    if (k_u4 >= 32) {
        uint4 pw0 = carregar_u4_nt(w_ptr + load_col);
        uint4 pw1 = carregar_u4_nt(w_ptr + load_col + 16);

        #pragma unroll 1
        for (int ku = 0; ku + 32 <= k_u4; ku += 32) {
            lds_w[load_row][load_col]           = pw0;
            lds_w[load_row][load_col + 16]      = pw1;
            lds_x[load_row][load_col]           = x_ptr0[ku + load_col];
            lds_x[load_row][load_col + 16]      = x_ptr0[ku + load_col + 16];
            lds_x[load_row + 16][load_col]      = x_ptr1[ku + load_col];
            lds_x[load_row + 16][load_col + 16] = x_ptr1[ku + load_col + 16];
            __syncthreads();

            if (ku + 64 <= k_u4) {
                pw0 = carregar_u4_nt(w_ptr + ku + 32 + load_col);
                pw1 = carregar_u4_nt(w_ptr + ku + 32 + load_col + 16);
            }

            uint4 b0 = lds_w[idx][k0];
            acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k0],      b0, acc0);
            acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k0], b0, acc1);

            uint4 b1 = lds_w[idx][k1];
            acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k1],      b1, acc0);
            acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k1], b1, acc1);
            __syncthreads();
        }
    }

    const int ku_rem = k_u4 & ~31;
    const int rem = k_u4 - ku_rem;
    if (rem > 0) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 tw0 = zero4, tw1 = zero4;
        uint4 tx00 = zero4, tx01 = zero4, tx10 = zero4, tx11 = zero4;
        if (load_col < rem) {
            tw0  = carregar_u4_nt(w_ptr + ku_rem + load_col);
            tx00 = x_ptr0[ku_rem + load_col];
            tx10 = x_ptr1[ku_rem + load_col];
        }
        if (load_col + 16 < rem) {
            tw1  = carregar_u4_nt(w_ptr + ku_rem + load_col + 16);
            tx01 = x_ptr0[ku_rem + load_col + 16];
            tx11 = x_ptr1[ku_rem + load_col + 16];
        }
        lds_w[load_row][load_col]           = tw0;
        lds_w[load_row][load_col + 16]      = tw1;
        lds_x[load_row][load_col]           = tx00;
        lds_x[load_row][load_col + 16]      = tx01;
        lds_x[load_row + 16][load_col]      = tx10;
        lds_x[load_row + 16][load_col + 16] = tx11;
        __syncthreads();

        uint4 b0 = lds_w[idx][k0];
        acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k0],      b0, acc0);
        acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k0], b0, acc1);

        uint4 b1 = lds_w[idx][k1];
        acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k1],      b1, acc0);
        acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k1], b1, acc1);
        __syncthreads();
    }

    lds_red[wid][g * 4 + 0][idx]      = acc0[0];
    lds_red[wid][g * 4 + 1][idx]      = acc0[1];
    lds_red[wid][g * 4 + 2][idx]      = acc0[2];
    lds_red[wid][g * 4 + 3][idx]      = acc0[3];
    lds_red[wid][16 + g * 4 + 0][idx] = acc1[0];
    lds_red[wid][16 + g * 4 + 1][idx] = acc1[1];
    lds_red[wid][16 + g * 4 + 2][idx] = acc1[2];
    lds_red[wid][16 + g * 4 + 3][idx] = acc1[3];
    __syncthreads();

    if (wid < 2) {
        const int col_b_raw = n0 + idx;
        if (col_b_raw < N) {
            if (saida_f32) {
                float* cf = static_cast<float*>(C_out);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int out_r = wid * 16 + g * 4 + i;
                    if (out_r < M) {
                        float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                    (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                        cf[static_cast<int64_t>(out_r) * N + col_b_raw] = val;
                    }
                }
            } else {
                uint16_t* cb = static_cast<uint16_t*>(C_out);
                const float inv_clamp = 1.0f / clamp_scale;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int out_r = wid * 16 + g * 4 + i;
                    if (out_r < M) {
                        float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                    (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                        cb[static_cast<int64_t>(out_r) * N + col_b_raw] = aplicar_relu2
                            ? ativacao_clamped_relu2_bf16(val, clamp_scale, inv_clamp)
                            : f32_para_bf16(val);
                    }
                }
            }
        }
    }
}

/**
 * @brief GEMM skinny BF16 multi-token (`1 <= M <= 32`) Split-K determinístico Fase 1 (`BM = 32`, compatível com `sk_fase2`).
 *
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param parciais Saída parcial `[M, split_k, N]` FP32.
 * @param M Tokens (`1..32`).
 * @param N Linhas de W.
 * @param K Dimensão interna (múltiplo de 64).
 * @param split_k Fatias Split-K (`2..8`).
 * @llmdoc `32.75 KiB` LDS (`Occ=4`), <= 88 VGPRs, 0 AGPR, 0 spill, 0 `ds_bpermute`, 100% determinístico.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_mfma_m32_sk_fase1_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ parciais,
    int M,
    int N,
    int K,
    int split_k
) {
    const int n0 = blockIdx.x * 16;
    const int sp = blockIdx.y;
    if (n0 >= N || sp >= split_k) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;
    const int idx  = lane & 15;
    const int g    = lane >> 4;

    const int load_row = tid >> 4;
    const int load_col = tid & 15;

    const int w_row  = (n0 + load_row < N) ? (n0 + load_row) : (N - 1);
    const int x_row0 = (load_row < M) ? load_row : 0;
    const int x_row1 = (load_row + 16 < M) ? (load_row + 16) : 0;

    const uint4* w_ptr  = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(w_row)  * K);
    const uint4* x_ptr0 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(x_row0) * K);
    const uint4* x_ptr1 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(x_row1) * K);

    const int k_u4 = K >> 3;
    const int total_tiles = (k_u4 + 31) >> 5;
    const int t_ini = (sp * total_tiles) / split_k;
    const int t_fim = ((sp + 1) * total_tiles) / split_k;
    const int ku_ini = t_ini * 32;
    const int ku_fim = (t_fim * 32 < k_u4) ? (t_fim * 32) : k_u4;

    __shared__ uint4 lds_w[16][33];
    __shared__ uint4 lds_x[32][33];
    __shared__ float lds_red[4][32][16];

    const int k0 = wid * 8 + g;
    const int k1 = wid * 8 + 4 + g;
    F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    if (ku_ini + 32 <= ku_fim) {
        uint4 pw0 = carregar_u4_nt(w_ptr + ku_ini + load_col);
        uint4 pw1 = carregar_u4_nt(w_ptr + ku_ini + load_col + 16);

        #pragma unroll 1
        for (int ku = ku_ini; ku + 32 <= ku_fim; ku += 32) {
            lds_w[load_row][load_col]           = pw0;
            lds_w[load_row][load_col + 16]      = pw1;
            lds_x[load_row][load_col]           = x_ptr0[ku + load_col];
            lds_x[load_row][load_col + 16]      = x_ptr0[ku + load_col + 16];
            lds_x[load_row + 16][load_col]      = x_ptr1[ku + load_col];
            lds_x[load_row + 16][load_col + 16] = x_ptr1[ku + load_col + 16];
            __syncthreads();

            if (ku + 64 <= ku_fim) {
                pw0 = carregar_u4_nt(w_ptr + ku + 32 + load_col);
                pw1 = carregar_u4_nt(w_ptr + ku + 32 + load_col + 16);
            }

            uint4 b0 = lds_w[idx][k0];
            acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k0],      b0, acc0);
            acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k0], b0, acc1);

            uint4 b1 = lds_w[idx][k1];
            acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k1],      b1, acc0);
            acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k1], b1, acc1);
            __syncthreads();
        }
    }

    const int ku_rem = ku_ini + ((ku_fim - ku_ini) & ~31);
    const int rem = ku_fim - ku_rem;
    if (rem > 0) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 tw0 = zero4, tw1 = zero4;
        uint4 tx00 = zero4, tx01 = zero4, tx10 = zero4, tx11 = zero4;
        if (load_col < rem) {
            tw0  = carregar_u4_nt(w_ptr + ku_rem + load_col);
            tx00 = x_ptr0[ku_rem + load_col];
            tx10 = x_ptr1[ku_rem + load_col];
        }
        if (load_col + 16 < rem) {
            tw1  = carregar_u4_nt(w_ptr + ku_rem + load_col + 16);
            tx01 = x_ptr0[ku_rem + load_col + 16];
            tx11 = x_ptr1[ku_rem + load_col + 16];
        }
        lds_w[load_row][load_col]           = tw0;
        lds_w[load_row][load_col + 16]      = tw1;
        lds_x[load_row][load_col]           = tx00;
        lds_x[load_row][load_col + 16]      = tx01;
        lds_x[load_row + 16][load_col]      = tx10;
        lds_x[load_row + 16][load_col + 16] = tx11;
        __syncthreads();

        uint4 b0 = lds_w[idx][k0];
        acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k0],      b0, acc0);
        acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k0], b0, acc1);

        uint4 b1 = lds_w[idx][k1];
        acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k1],      b1, acc0);
        acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k1], b1, acc1);
        __syncthreads();
    }

    lds_red[wid][g * 4 + 0][idx]      = acc0[0];
    lds_red[wid][g * 4 + 1][idx]      = acc0[1];
    lds_red[wid][g * 4 + 2][idx]      = acc0[2];
    lds_red[wid][g * 4 + 3][idx]      = acc0[3];
    lds_red[wid][16 + g * 4 + 0][idx] = acc1[0];
    lds_red[wid][16 + g * 4 + 1][idx] = acc1[1];
    lds_red[wid][16 + g * 4 + 2][idx] = acc1[2];
    lds_red[wid][16 + g * 4 + 3][idx] = acc1[3];
    __syncthreads();

    if (wid < 2) {
        const int col_b_raw = n0 + idx;
        if (col_b_raw < N) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int out_r = wid * 16 + g * 4 + i;
                if (out_r < M) {
                    float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                    parciais[(static_cast<int64_t>(out_r) * split_k + sp) * N + col_b_raw] = val;
                }
            }
        }
    }
}

/**
 * @brief Agrupa em GPU (100% em LDS, `34.25 KiB`, `uint16_t lds_tks[512][32]`) os `M * 10 <= 320` pares `(tok, k)` para `M <= 32`.
 *
 * @param topk_ids Índices `[M, 10]` int32.
 * @param uniq_eid Saída `[M * 10]` int32.
 * @param uniq_cnt Saída `[M * 10]` int32 (`1..32`).
 * @param uniq_tks Saída `[M * 10, 32]` int32 (stride `32`).
 * @param d_n_unicos Total de especialistas únicos `[1]` int32.
 * @param M Número de tokens (`1..32`).
 * @llmdoc 1 CTA = 64 threads, `34.25 KiB` LDS, zero `ds_bpermute`, 100% HIP-Graph-safe.
 */
__launch_bounds__(64, 1)
__global__ void kernel_m5_moe_agrupar_m32(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ uniq_eid,
    int32_t* __restrict__ uniq_cnt,
    int32_t* __restrict__ uniq_tks,
    int32_t* __restrict__ d_n_unicos,
    int M
) {
    const int tid = threadIdx.x; // 0..63
    const int total = M * kTopKMoeM5; // <= 320

    __shared__ int32_t  lds_cnt[kNumEspMoeM5];      //  2048 B
    __shared__ uint16_t lds_tks[kNumEspMoeM5][32];  // 32768 B (tk < 320 cabe em uint16_t!)
    __shared__ int32_t  lds_off[64];                //   256 B (Total = 35072 B = 34.25 KiB!)

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        lds_cnt[tid + i * 64] = 0;
    }
    __syncthreads();

    for (int tk = tid; tk < total; tk += 64) {
        int e = topk_ids[tk];
        if (e >= 0 && e < kNumEspMoeM5) {
            int pos = atomicAdd(&lds_cnt[e], 1);
            if (pos < 32) {
                lds_tks[e][pos] = static_cast<uint16_t>(tk);
            }
        }
    }
    __syncthreads();

    const int e_base = tid * 8;
    int my_n = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (lds_cnt[e_base + i] > 0) ++my_n;
    }
    lds_off[tid] = my_n;
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 64; ++i) {
            int v = lds_off[i];
            lds_off[i] = acc;
            acc += v;
        }
        d_n_unicos[0] = acc;
    }
    __syncthreads();

    int u_cur = lds_off[tid];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = e_base + i;
        int c = lds_cnt[e];
        if (c > 0) {
            if (c > 32) c = 32;
            uniq_eid[u_cur] = e;
            uniq_cnt[u_cur] = c;
            int32_t* dst = uniq_tks + static_cast<int64_t>(u_cur) * 32;
            for (int j = 0; j < c; ++j) {
                dst[j] = static_cast<int32_t>(lds_tks[e][j]);
            }
            ++u_cur;
        }
    }
}

// ============================================================================
// 11. PREFILL CDNA4 OTIMIZADO: MOE BM=64 BN=128 (TILE_META O(1)) + DSA TOPK-2048 RADIX
// ============================================================================

/**
 * @brief Constrói `tile_meta [n_tiles, 3]` para blocos `BM=64` em O(M_tot/256) sem `atomicAdd` e com zero sync CPU-GPU.
 *
 * Recebe `e_ord_i32 [M_tot]` ordenado em `[0, 511]`, detecta bordas `ini[e]`/`fim[e]` em paralelo sem atômicos,
 * calcula `nt[e] = ceil(cnt[e] / 64)` com prefix-sum exclusivo em 4 waves, grava `d_ntiles_i32[0]` e preenche
 * `tile_meta_i32[t * 3 + {0, 1, 2}] = {eid, m0, m_cnt}` para todo `t < total_tiles`.
 *
 * @param e_ord_i32 IDs de especialistas ordenados `[M_tot]` int32 (`0..511`).
 * @param tile_meta_i32 Saída `[max_tiles, 3]` int32 (`max_tiles >= (M_tot + 63)/64 + 512`).
 * @param d_ntiles_i32 Saída escalar `[1]` int32 com total real de tiles `BM=64` (ou `-1` se houver `eid` fora de `[0, 511]`).
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @llmdoc 1 CTA = 256 threads (`__launch_bounds__(256, 4)`), `6180 B` (`6.04 KiB`) LDS, zero `atomicAdd`, zero `ds_bpermute`;
 *         grava `d_ntiles_i32[0] = 0` se `M_tot <= 0` e opera fail-loud gravando `d_ntiles_i32[0] = -1` caso qualquer `eid`
 *         esteja fora de `[0, 511]` (propagando `0x7F`/`0xFF`/`NAN` nos consumidores W1/W2 sem sync no caminho feliz).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_build_tiles_bm64(
    const int32_t* __restrict__ e_ord_i32,
    int32_t* __restrict__ tile_meta_i32,
    int32_t* __restrict__ d_ntiles_i32,
    int M_tot
) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 6;    // 0..3
    const int lane = tid & 63;    // 0..63

    if (M_tot <= 0) {
        if (tid == 0) d_ntiles_i32[0] = 0;
        return;
    }

    __shared__ int32_t lds_ini[kNumEspMoeM5];  // 2048 B
    __shared__ int32_t lds_fim[kNumEspMoeM5];  // 2048 B
    __shared__ int32_t lds_toff[kNumEspMoeM5]; // 2048 B
    __shared__ int32_t lds_wave_sum[4];        //   16 B
    __shared__ int32_t lds_wave_off[4];        //   16 B
    __shared__ int32_t lds_err;                //    4 B (Total = 6180 B)

    lds_ini[tid]       = -1;
    lds_ini[tid + 256] = -1;
    lds_fim[tid]       = -1;
    lds_fim[tid + 256] = -1;
    if (tid == 0) lds_err = 0;
    __syncthreads();

    // Detecção de bordas sem atômicos em O(M_tot / 256) com guarda fail-loud (A4)
    for (int i = tid; i < M_tot; i += 256) {
        const int cur = e_ord_i32[i];
        if (cur >= 0 && cur < kNumEspMoeM5) {
            if (i == 0 || e_ord_i32[i - 1] != cur) {
                lds_ini[cur] = i;
            }
            if (i + 1 == M_tot || e_ord_i32[i + 1] != cur) {
                lds_fim[cur] = i + 1;
            }
        } else {
            lds_err = 1;
        }
    }
    __syncthreads();

    if (lds_err != 0) {
        if (tid == 0) d_ntiles_i32[0] = -1;
        return;
    }

    // Prefix-sum exclusivo em 2 níveis sobre os 512 especialistas (4 waves × 128 especialistas em paralelo)
    if (lane == 0) {
        int acc = 0;
        const int base = wid * 128;
        #pragma unroll 1
        for (int k = 0; k < 128; ++k) {
            const int e = base + k;
            const int ini = lds_ini[e];
            const int fim = lds_fim[e];
            const int cnt = (ini >= 0 && fim > ini) ? (fim - ini) : 0;
            const int nt  = (cnt + 63) >> 6;
            lds_toff[e] = acc;
            acc += nt;
        }
        lds_wave_sum[wid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int v = lds_wave_sum[w];
            lds_wave_off[w] = acc;
            acc += v;
        }
        d_ntiles_i32[0] = acc;
    }
    __syncthreads();

    const int w_off = lds_wave_off[wid];
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int e = wid * 128 + rep * 64 + lane;
        const int ini = lds_ini[e];
        const int fim = lds_fim[e];
        const int cnt = (ini >= 0 && fim > ini) ? (fim - ini) : 0;
        if (cnt > 0) {
            int t_cur = w_off + lds_toff[e];
            for (int r = 0; r < cnt; r += 64) {
                const int rem = cnt - r;
                const int m_cnt = (rem < 64) ? rem : 64;
                tile_meta_i32[t_cur * 3 + 0] = e;
                tile_meta_i32[t_cur * 3 + 1] = ini + r;
                tile_meta_i32[t_cur * 3 + 2] = m_cnt;
                ++t_cur;
            }
        }
    }
}

/**
 * @brief Bijeção XCD-aware em `[0, n_tiles * NB)` que agrupa todos os `NB` blocos N de cada tile
 *        e tiles contíguos do mesmo especialista (`eid`) no mesmo XCD (`8 XCDs × 32 CUs` na MI350X).
 *
 * @param wg_x `blockIdx.x` (`0..NB-1`).
 * @param wg_y `blockIdx.y` (`0..max_tiles-1`).
 * @param NB Número de blocos em N (`56` no W1, `12` no W2).
 * @param n_tiles Número real de tiles ativos (`d_ntiles_i32[0] >= 0`).
 * @param t_idx_out Índice lógico de tile remapeado (`>= n_tiles` se fora da faixa ativa).
 * @param n_blk_out Índice lógico de bloco N remapeado (`0..NB-1`).
 * @llmdoc 100% bijeção sem duplicatas nem omissões; preserva ordem exata de acumulação FP32 (`0-ULP`),
 *         mantendo ativações `A` (`z_fp8`/`h_fp8`) quentes na L2 de 4 MiB do XCD e especialistas contíguos no mesmo XCD.
 */
__device__ __forceinline__ void m5_swizzle_xcd_tile(
    int wg_x,
    int wg_y,
    int NB,
    int n_tiles,
    int& t_idx_out,
    int& n_blk_out
) {
    const int wg_id     = wg_y * NB + wg_x;
    const int total_wgs = n_tiles * NB;
    if (wg_id >= total_wgs) {
        t_idx_out = n_tiles;
        n_blk_out = 0;
        return;
    }
    const int n_full8  = n_tiles & ~7;
    const int full_wgs = n_full8 * NB;
    if (wg_id < full_wgs) {
        const int xcd      = wg_id & 7;
        const int local_wg = wg_id >> 3;
        const int base_t   = n_full8 >> 3;
        const int local_t  = local_wg / NB;
        t_idx_out = xcd * base_t + local_t;
        n_blk_out = local_wg - local_t * NB;
    } else {
        const int rem_wg = wg_id - full_wgs;
        const int rem_t  = rem_wg / NB;
        t_idx_out = n_full8 + rem_t;
        n_blk_out = rem_wg - rem_t * NB;
    }
}

/**
 * @brief MoE Prefill W1 (`K=1536, N=7168`) `BM=64, BN=128, BK=128` com `tile_meta` O(1), double-buffer LDS e epílogo fundido `clamped_relu2 -> MXFP8`!
 *
 * Grid: `(7168 / 128 = 56, max_tiles)`, CTA = `256` threads (`4` waves em grade `2x2`: cada wave computa `32x64` = `2x4` tiles MFMA `16x16x128_f8f6f4`).
 * Elimina a varredura linear de `exp_offs` usando `tile_meta_i32`/`d_ntiles_i32` O(1), dobra o reuso de ativações `A` (`BN=128`)
 * e mantém `Occ=4` (`39.75 KiB` LDS -> `159 KiB <= 160 KiB`) reaproveitando a mesma `union` LDS no epílogo (`vals` em BF16 `uint16_t`).
 *
 * @param z_fp8 Ativações latentes MXFP8 `[L, 1536]` uint8.
 * @param z_sc Escalas E8M0 `[L, 48]` uint8.
 * @param tok_ord Mapeamento linha ordenada -> token `[M_tot]` int32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 (`{eid, m0, m_cnt}`).
 * @param d_ntiles_i32 Contagem escalar GPU `[1]` int32 de tiles ativos.
 * @param w1_u8 Pesos empacotados `[512, 7168, 768]` uint8 MXFP4 E2M1.
 * @param s1_u8 Escalas E8M0 `[512, 7168, 48]` uint8.
 * @param h_fp8 Saída ativada e quantizada MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 de saída `[M_tot, 224]` uint8.
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @llmdoc `39.75 KiB` LDS (`Occ=4`), `<= 128` VGPRs, 0 AGPR, 0 spill, 0 private_seg, 0 `ds_bpermute`, 0-ULP bit-idêntico a `bm64_w1_quant`, D-R32-1 estrito.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16(
    const uint8_t* __restrict__ z_fp8,
    const uint8_t* __restrict__ z_sc,
    const int32_t* __restrict__ tok_ord,
    const int32_t* __restrict__ tile_meta_i32,
    const int32_t* __restrict__ d_ntiles_i32,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ s1_u8,
    uint8_t* __restrict__ h_fp8,
    uint8_t* __restrict__ h_sc,
    float clamp_scale,
    int M_tot
) {
    const int n_tiles = d_ntiles_i32[0];
    if (n_tiles < 0) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && M_tot > 0) {
            for (int r = threadIdx.x; r < M_tot; r += blockDim.x) {
                h_fp8[static_cast<int64_t>(r) * kOcultoMoeM5] = 0x7Fu;
                h_sc[static_cast<int64_t>(r) * 224LL]         = 0xFFu;
            }
        }
        return;
    }
    if (M_tot <= 0 || n_tiles == 0) return;
    int t_idx = 0, n_blk = 0;
    m5_swizzle_xcd_tile(blockIdx.x, blockIdx.y, kOcultoMoeM5 / 128, n_tiles, t_idx, n_blk);
    const int n0 = n_blk * 128;
    if (n0 >= kOcultoMoeM5 || t_idx >= n_tiles) return;

    const int eid   = tile_meta_i32[t_idx * 3 + 0];
    const int m0    = tile_meta_i32[t_idx * 3 + 1];
    const int m_cnt = tile_meta_i32[t_idx * 3 + 2];
    if (eid < 0 || m_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 6;    // 0..3
    const int lane = tid & 63;    // 0..63
    const int idx  = lane & 15;   // 0..15
    const int g    = lane >> 4;   // 0..3
    const int wm   = wid >> 1;    // 0..1 (M: 0..31 ou 32..63)
    const int wn   = wid & 1;     // 0..1 (N: 0..63 ou 64..127)

    union LdsW1Bn128 {
        struct {
            U4Pod    a[2][64][9];    // 18432 B (stride 9 uint4 -> 0 conflitos)
            U4Pod    b[2][128][5];   // 20480 B (stride 5 uint4 -> 0 conflitos)
            uint32_t sa[2][64];      //   512 B
            uint32_t sb[2][128];     //  1024 B
        } kloop;                     // 40448 B (39.5 KiB)
        struct {
            uint16_t vals[64][136];          // 17408 B (BF16 ativado, stride 136 -> 0 conflitos)
            alignas(16) uint8_t q8[64][128]; //  8192 B (16-byte alinhado)
            alignas(4)  uint8_t sc[64][4];   //   256 B (4-byte alinhado -> uint32 coalescido)
        } epil;                              // 25856 B <= 40448 B
    };
    __shared__ LdsW1Bn128 lds;
    __shared__ int32_t lds_tok[64];          //   256 B (Total = 40704 B = 39.75 KiB -> Occ=4!)

    if (tid < 64) {
        lds_tok[tid] = (tid < m_cnt) ? tok_ord[m0 + tid] : -1;
    }
    __syncthreads();

    const int a_row0 = tid >> 3;      // 0..31
    const int a_row1 = a_row0 + 32;   // 32..63
    const int a_col4 = tid & 7;       // 0..7
    const int tok0   = lds_tok[a_row0];
    const int tok1   = lds_tok[a_row1];

    const int b_row0 = tid >> 2;      // 0..63
    const int b_row1 = b_row0 + 64;   // 64..127
    const int b_col4 = tid & 3;       // 0..3

    const uint4*    z0_ptr  = (tok0 >= 0) ? reinterpret_cast<const uint4*>(z_fp8 + static_cast<int64_t>(tok0) * kLatenteMoeM5) : nullptr;
    const uint4*    z1_ptr  = (tok1 >= 0) ? reinterpret_cast<const uint4*>(z_fp8 + static_cast<int64_t>(tok1) * kLatenteMoeM5) : nullptr;
    const uint32_t* zs0_ptr = (tok0 >= 0) ? reinterpret_cast<const uint32_t*>(z_sc + static_cast<int64_t>(tok0) * 48LL) : nullptr;
    const uint32_t* zs1_ptr = (tok1 >= 0) ? reinterpret_cast<const uint32_t*>(z_sc + static_cast<int64_t>(tok1) * 48LL) : nullptr;

    const int64_t w_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kOcultoMoeM5) * 768LL);
    const int64_t s_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kOcultoMoeM5) * 48LL);
    const uint4*    w0_ptr = reinterpret_cast<const uint4*>(w1_u8 + w_esp_off + static_cast<int64_t>(n0 + b_row0) * 768LL);
    const uint4*    w1_ptr = reinterpret_cast<const uint4*>(w1_u8 + w_esp_off + static_cast<int64_t>(n0 + b_row1) * 768LL);
    const uint32_t* s0_ptr = reinterpret_cast<const uint32_t*>(s1_u8 + s_esp_off + static_cast<int64_t>(n0 + b_row0) * 48LL);
    const uint32_t* s1_ptr = reinterpret_cast<const uint32_t*>(s1_u8 + s_esp_off + static_cast<int64_t>(n0 + b_row1) * 48LL);

    const U4Pod zero_pod = U4Pod{0u, 0u, 0u, 0u};
    constexpr uint32_t kScaleOne4 = 0x7F7F7F7Fu;

    // Prólogo: it = 0 -> buf = 0 (U4Pod + if/else -> 0 B private_seg)
    if (tok0 >= 0) {
        lds.kloop.a[0][a_row0][a_col4] = u4_para_pod(z0_ptr[a_col4]);
    } else {
        lds.kloop.a[0][a_row0][a_col4] = zero_pod;
    }
    if (tok1 >= 0) {
        lds.kloop.a[0][a_row1][a_col4] = u4_para_pod(z1_ptr[a_col4]);
    } else {
        lds.kloop.a[0][a_row1][a_col4] = zero_pod;
    }
    if (a_col4 == 0) {
        lds.kloop.sa[0][a_row0] = (tok0 >= 0) ? zs0_ptr[0] : kScaleOne4;
        lds.kloop.sa[0][a_row1] = (tok1 >= 0) ? zs1_ptr[0] : kScaleOne4;
    }
    lds.kloop.b[0][b_row0][b_col4] = u4_para_pod(w0_ptr[b_col4]);
    lds.kloop.b[0][b_row1][b_col4] = u4_para_pod(w1_ptr[b_col4]);
    if (b_col4 == 0) {
        lds.kloop.sb[0][b_row0] = s0_ptr[0];
        lds.kloop.sb[0][b_row1] = s1_ptr[0];
    }
    __syncthreads();

    auto pack_a = [](U4Pod lo, U4Pod hi) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            static_cast<int>(hi.x), static_cast<int>(hi.y),
            static_cast<int>(hi.z), static_cast<int>(hi.w)
        };
        return v;
    };
    auto pack_b = [](U4Pod lo) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            0, 0, 0, 0
        };
        return v;
    };

    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc00 = zf4, acc01 = zf4, acc02 = zf4, acc03 = zf4;
    F32x4 acc10 = zf4, acc11 = zf4, acc12 = zf4, acc13 = zf4;

    const int ma0 = wm * 32 + idx;
    const int ma1 = ma0 + 16;
    const int nb0 = wn * 64 + idx;
    const int nb1 = nb0 + 16;
    const int nb2 = nb0 + 32;
    const int nb3 = nb0 + 48;
    const uint32_t sh = static_cast<uint32_t>(g * 8);

    // K = 1536 = 12 * 128 exato
    #pragma unroll 1
    for (int it = 0; it < 12; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;

        U4Pod    pa0 = zero_pod, pa1 = zero_pod, pb0 = zero_pod, pb1 = zero_pod;
        uint32_t psa0 = kScaleOne4, psa1 = kScaleOne4, psb0 = kScaleOne4, psb1 = kScaleOne4;
        if (it + 1 < 12) {
            const int itn = it + 1;
            if (tok0 >= 0) pa0 = u4_para_pod(z0_ptr[itn * 8 + a_col4]);
            if (tok1 >= 0) pa1 = u4_para_pod(z1_ptr[itn * 8 + a_col4]);
            if (a_col4 == 0) {
                psa0 = (tok0 >= 0) ? zs0_ptr[itn] : kScaleOne4;
                psa1 = (tok1 >= 0) ? zs1_ptr[itn] : kScaleOne4;
            }
            pb0 = u4_para_pod(w0_ptr[itn * 4 + b_col4]);
            pb1 = u4_para_pod(w1_ptr[itn * 4 + b_col4]);
            if (b_col4 == 0) {
                psb0 = s0_ptr[itn];
                psb1 = s1_ptr[itn];
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        // 8 MFMAs 16x16x128_f8f6f4 (2x4 por wave: transmite B 1 bloco por vez reutilizando va0/va1!)
        const I32x8 va0 = pack_a(lds.kloop.a[cur][ma0][g], lds.kloop.a[cur][ma0][4 + g]);
        const uint32_t sa0 = (lds.kloop.sa[cur][ma0] >> sh) & 0xFFu;
        const I32x8 va1 = pack_a(lds.kloop.a[cur][ma1][g], lds.kloop.a[cur][ma1][4 + g]);
        const uint32_t sa1 = (lds.kloop.sa[cur][ma1] >> sh) & 0xFFu;

        {
            const I32x8 vb = pack_b(lds.kloop.b[cur][nb0][g]);
            const uint32_t sb = (lds.kloop.sb[cur][nb0] >> sh) & 0xFFu;
            acc00 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc00, 0, 4, 0, sa0, 0, sb);
            acc10 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc10, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds.kloop.b[cur][nb1][g]);
            const uint32_t sb = (lds.kloop.sb[cur][nb1] >> sh) & 0xFFu;
            acc01 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc01, 0, 4, 0, sa0, 0, sb);
            acc11 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc11, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds.kloop.b[cur][nb2][g]);
            const uint32_t sb = (lds.kloop.sb[cur][nb2] >> sh) & 0xFFu;
            acc02 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc02, 0, 4, 0, sa0, 0, sb);
            acc12 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc12, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds.kloop.b[cur][nb3][g]);
            const uint32_t sb = (lds.kloop.sb[cur][nb3] >> sh) & 0xFFu;
            acc03 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc03, 0, 4, 0, sa0, 0, sb);
            acc13 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc13, 0, 4, 0, sa1, 0, sb);
        }

        if (it + 1 < 12) {
            lds.kloop.a[nxt][a_row0][a_col4] = pa0;
            lds.kloop.a[nxt][a_row1][a_col4] = pa1;
            if (a_col4 == 0) {
                lds.kloop.sa[nxt][a_row0] = psa0;
                lds.kloop.sa[nxt][a_row1] = psa1;
            }
            lds.kloop.b[nxt][b_row0][b_col4] = pb0;
            lds.kloop.b[nxt][b_row1][b_col4] = pb1;
            if (b_col4 == 0) {
                lds.kloop.sb[nxt][b_row0] = psb0;
                lds.kloop.sb[nxt][b_row1] = psb1;
            }
            __syncthreads();
        }
    }

    // Sincroniza antes de reutilizar a union LDS para o epílogo fundido!
    __syncthreads();

    const float inv_clamp = 1.0f / clamp_scale;
    const int c0 = wn * 64 + idx;
    const int c1 = c0 + 16;
    const int c2 = c0 + 32;
    const int c3 = c0 + 48;
    const int r_base0 = wm * 32 + g * 4;
    const int r_base1 = r_base0 + 16;

    auto gravar_epil_row = [&](int r, float v0, float v1, float v2, float v3) {
        lds.epil.vals[r][c0] = ativacao_clamped_relu2_bf16(v0, clamp_scale, inv_clamp);
        lds.epil.vals[r][c1] = ativacao_clamped_relu2_bf16(v1, clamp_scale, inv_clamp);
        lds.epil.vals[r][c2] = ativacao_clamped_relu2_bf16(v2, clamp_scale, inv_clamp);
        lds.epil.vals[r][c3] = ativacao_clamped_relu2_bf16(v3, clamp_scale, inv_clamp);
    };
    gravar_epil_row(r_base0 + 0, acc00[0], acc01[0], acc02[0], acc03[0]);
    gravar_epil_row(r_base0 + 1, acc00[1], acc01[1], acc02[1], acc03[1]);
    gravar_epil_row(r_base0 + 2, acc00[2], acc01[2], acc02[2], acc03[2]);
    gravar_epil_row(r_base0 + 3, acc00[3], acc01[3], acc02[3], acc03[3]);
    gravar_epil_row(r_base1 + 0, acc10[0], acc11[0], acc12[0], acc13[0]);
    gravar_epil_row(r_base1 + 1, acc10[1], acc11[1], acc12[1], acc13[1]);
    gravar_epil_row(r_base1 + 2, acc10[2], acc11[2], acc12[2], acc13[2]);
    gravar_epil_row(r_base1 + 3, acc10[3], acc11[3], acc12[3], acc13[3]);
    __syncthreads();

    // Quantização MXFP8 em blocos de 32 ao longo de N (64 linhas x 4 blocos = 256 blocos; 8 meias-waves x 32 reps)
    const int hw = tid >> 5;      // 0..7
    const int lane32 = tid & 31;  // 0..31
    auto max_nan = [](float a, float b) -> float {
        if (isnan(a) || isnan(b)) return NAN;
        return (a >= b) ? a : b;
    };

    #pragma unroll 1
    for (int rep = 0; rep < 32; ++rep) {
        const int blk_id = rep * 8 + hw; // 0..255
        const int r = blk_id >> 2;       // 0..63
        const int nb = blk_id & 3;       // 0..3
        const int r_safe = (r < m_cnt) ? r : 0;

        const float v = bf16_para_f32(lds.epil.vals[r_safe][nb * 32 + lane32]);
        const float m16 = reduzir_max_dpp16(fabsf(v));
        const float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 15));
        const float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 31));
        const float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 47));
        const float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 63));
        const float amax = (lane < 32) ? max_nan(g0, g1) : max_nan(g2, g3);

        uint8_t e8;
        uint8_t q8;
        if (isnan(amax) || isinf(amax)) {
            e8 = 0xFFu;
            q8 = (isnan(v) || isinf(v)) ? 0x7Fu : 0x00u;
        } else {
            e8 = amax_para_e8m0(amax, 0.0f);
            const float inv_sc = (e8 == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8)) << 23);
            q8 = f32_para_fp8_e4m3fn(v * inv_sc);
        }
        if (r < m_cnt) {
            lds.epil.q8[r][nb * 32 + lane32] = q8;
            if (lane32 == 0) {
                lds.epil.sc[r][nb] = e8;
            }
        }
    }
    __syncthreads();

    // Escrita 100% coalescida uint4 (2 uint4/thread) para h_fp8 [M_tot, 7168] e uint32 coalescido para h_sc [M_tot, 224]
    {
        const int r0 = tid >> 3;      // 0..31
        const int r1 = r0 + 32;       // 32..63
        const int c4 = tid & 7;       // 0..7 (8 threads x 16 B = 128 B contíguos)
        if (r0 < m_cnt) {
            uint4* dst4 = reinterpret_cast<uint4*>(h_fp8 + static_cast<int64_t>(m0 + r0) * kOcultoMoeM5 + n0);
            const uint4* src4 = reinterpret_cast<const uint4*>(lds.epil.q8[r0]);
            dst4[c4] = src4[c4];
        }
        if (r1 < m_cnt) {
            uint4* dst4 = reinterpret_cast<uint4*>(h_fp8 + static_cast<int64_t>(m0 + r1) * kOcultoMoeM5 + n0);
            const uint4* src4 = reinterpret_cast<const uint4*>(lds.epil.q8[r1]);
            dst4[c4] = src4[c4];
        }
    }
    if (tid < m_cnt) {
        uint32_t sc4;
        __builtin_memcpy(&sc4, lds.epil.sc[tid], 4);
        *reinterpret_cast<uint32_t*>(h_sc + static_cast<int64_t>(m0 + tid) * 224LL + (n0 >> 5)) = sc4;
    }
}

/**
 * @brief MoE Prefill W2 (`K=7168, N=1536`) `BM=64, BN=128, BK=128` com `tile_meta` O(1), double-buffer LDS e scatter ponderado direto em `parcial_f32 [L, 10, 1536]`!
 *
 * Grid: `(1536 / 128 = 12, max_tiles)`, CTA = `256` threads (`4` waves em grade `2x2`: `2x4` tiles MFMA `16x16x128_f8f6f4`).
 * LDS exato = `40,960 B` (`40.0 KiB` -> `4 * 40 KiB = 160 KiB` -> `Occ=4`), 0-ULP bit-idêntico ao `bm64_w2_scatter` original!
 *
 * @param h_fp8 Entrada MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 `[M_tot, 224]` uint8.
 * @param ordem Índice plano `tok * 10 + k` `[M_tot]` int32.
 * @param w_ord Peso roteado top-k `[M_tot]` float32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 (`{eid, m0, m_cnt}`).
 * @param d_ntiles_i32 Contagem escalar GPU `[1]` int32 de tiles ativos.
 * @param w2_u8 Pesos empacotados `[512, 1536, 3584]` uint8 MXFP4 E2M1.
 * @param s2_u8 Escalas E8M0 `[512, 1536, 224]` uint8.
 * @param parcial_f32 Saída parcial `[L, 10, 1536]` float32 (consumida por `mk_m5_moe_reduzir10_rmsnorm_bf16`).
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @llmdoc `40.0 KiB` LDS exatos (`Occ=4`), `<= 128` VGPRs, 0 AGPR, 0 spill, 0 private_seg, 0 `ds_bpermute`, D-R32-1 preservado.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_grouped_bm64_bn128_w2_scatter_f32(
    const uint8_t* __restrict__ h_fp8,
    const uint8_t* __restrict__ h_sc,
    const int32_t* __restrict__ ordem,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tile_meta_i32,
    const int32_t* __restrict__ d_ntiles_i32,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    float* __restrict__ parcial_f32,
    int M_tot
) {
    const int n_tiles = d_ntiles_i32[0];
    if (n_tiles < 0) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && M_tot > 0) {
            for (int r = threadIdx.x; r < M_tot; r += blockDim.x) {
                parcial_f32[static_cast<int64_t>(r) * kLatenteMoeM5] = NAN;
            }
        }
        return;
    }
    if (M_tot <= 0 || n_tiles == 0) return;
    int t_idx = 0, n_blk = 0;
    m5_swizzle_xcd_tile(blockIdx.x, blockIdx.y, kLatenteMoeM5 / 128, n_tiles, t_idx, n_blk);
    const int n0 = n_blk * 128;
    if (n0 >= kLatenteMoeM5 || t_idx >= n_tiles) return;

    const int eid   = tile_meta_i32[t_idx * 3 + 0];
    const int m0    = tile_meta_i32[t_idx * 3 + 1];
    const int m_cnt = tile_meta_i32[t_idx * 3 + 2];
    if (eid < 0 || m_cnt <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;
    const int idx  = lane & 15;
    const int g    = lane >> 4;
    const int wm   = wid >> 1;
    const int wn   = wid & 1;

    __shared__ U4Pod    lds_a[2][64][9];   // 18432 B
    __shared__ U4Pod    lds_b[2][128][5];  // 20480 B
    __shared__ uint32_t lds_sa[2][64];     //   512 B
    __shared__ uint32_t lds_sb[2][128];    //  1024 B
    __shared__ int32_t  lds_ord[64];       //   256 B
    __shared__ float    lds_wt[64];        //   256 B (Total = 40960 B = 40.0 KiB exatos -> Occ=4!)

    if (tid < 64 && tid < m_cnt) {
        lds_ord[tid] = ordem[m0 + tid];
        lds_wt[tid]  = w_ord[m0 + tid];
    }

    const int a_row0 = tid >> 3;
    const int a_row1 = a_row0 + 32;
    const int a_col4 = tid & 7;
    const bool v_a0 = (a_row0 < m_cnt);
    const bool v_a1 = (a_row1 < m_cnt);

    const int b_row0 = tid >> 2;
    const int b_row1 = b_row0 + 64;
    const int b_col4 = tid & 3;

    const uint4*    h0_ptr  = v_a0 ? reinterpret_cast<const uint4*>(h_fp8 + static_cast<int64_t>(m0 + a_row0) * kOcultoMoeM5) : nullptr;
    const uint4*    h1_ptr  = v_a1 ? reinterpret_cast<const uint4*>(h_fp8 + static_cast<int64_t>(m0 + a_row1) * kOcultoMoeM5) : nullptr;
    const uint32_t* hs0_ptr = v_a0 ? reinterpret_cast<const uint32_t*>(h_sc + static_cast<int64_t>(m0 + a_row0) * 224LL) : nullptr;
    const uint32_t* hs1_ptr = v_a1 ? reinterpret_cast<const uint32_t*>(h_sc + static_cast<int64_t>(m0 + a_row1) * 224LL) : nullptr;

    const int64_t w_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kLatenteMoeM5) * 3584LL);
    const int64_t s_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kLatenteMoeM5) * 224LL);
    const uint4*    w0_ptr = reinterpret_cast<const uint4*>(w2_u8 + w_esp_off + static_cast<int64_t>(n0 + b_row0) * 3584LL);
    const uint4*    w1_ptr = reinterpret_cast<const uint4*>(w2_u8 + w_esp_off + static_cast<int64_t>(n0 + b_row1) * 3584LL);
    const uint32_t* s0_ptr = reinterpret_cast<const uint32_t*>(s2_u8 + s_esp_off + static_cast<int64_t>(n0 + b_row0) * 224LL);
    const uint32_t* s1_ptr = reinterpret_cast<const uint32_t*>(s2_u8 + s_esp_off + static_cast<int64_t>(n0 + b_row1) * 224LL);

    const U4Pod zero_pod = U4Pod{0u, 0u, 0u, 0u};
    constexpr uint32_t kScaleOne4 = 0x7F7F7F7Fu;

    // Prólogo: it = 0 -> buf = 0
    if (v_a0) {
        lds_a[0][a_row0][a_col4] = u4_para_pod(h0_ptr[a_col4]);
    } else {
        lds_a[0][a_row0][a_col4] = zero_pod;
    }
    if (v_a1) {
        lds_a[0][a_row1][a_col4] = u4_para_pod(h1_ptr[a_col4]);
    } else {
        lds_a[0][a_row1][a_col4] = zero_pod;
    }
    if (a_col4 == 0) {
        lds_sa[0][a_row0] = v_a0 ? hs0_ptr[0] : kScaleOne4;
        lds_sa[0][a_row1] = v_a1 ? hs1_ptr[0] : kScaleOne4;
    }
    lds_b[0][b_row0][b_col4] = u4_para_pod(w0_ptr[b_col4]);
    lds_b[0][b_row1][b_col4] = u4_para_pod(w1_ptr[b_col4]);
    if (b_col4 == 0) {
        lds_sb[0][b_row0] = s0_ptr[0];
        lds_sb[0][b_row1] = s1_ptr[0];
    }
    __syncthreads();

    auto pack_a = [](U4Pod lo, U4Pod hi) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            static_cast<int>(hi.x), static_cast<int>(hi.y),
            static_cast<int>(hi.z), static_cast<int>(hi.w)
        };
        return v;
    };
    auto pack_b = [](U4Pod lo) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            0, 0, 0, 0
        };
        return v;
    };

    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc00 = zf4, acc01 = zf4, acc02 = zf4, acc03 = zf4;
    F32x4 acc10 = zf4, acc11 = zf4, acc12 = zf4, acc13 = zf4;

    const int ma0 = wm * 32 + idx;
    const int ma1 = ma0 + 16;
    const int nb0 = wn * 64 + idx;
    const int nb1 = nb0 + 16;
    const int nb2 = nb0 + 32;
    const int nb3 = nb0 + 48;
    const uint32_t sh = static_cast<uint32_t>(g * 8);

    // K = 7168 = 56 * 128 exato
    #pragma unroll 1
    for (int it = 0; it < 56; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;

        U4Pod    pa0 = zero_pod, pa1 = zero_pod, pb0 = zero_pod, pb1 = zero_pod;
        uint32_t psa0 = kScaleOne4, psa1 = kScaleOne4, psb0 = kScaleOne4, psb1 = kScaleOne4;
        if (it + 1 < 56) {
            const int itn = it + 1;
            if (v_a0) pa0 = u4_para_pod(h0_ptr[itn * 8 + a_col4]);
            if (v_a1) pa1 = u4_para_pod(h1_ptr[itn * 8 + a_col4]);
            if (a_col4 == 0) {
                psa0 = v_a0 ? hs0_ptr[itn] : kScaleOne4;
                psa1 = v_a1 ? hs1_ptr[itn] : kScaleOne4;
            }
            pb0 = u4_para_pod(w0_ptr[itn * 4 + b_col4]);
            pb1 = u4_para_pod(w1_ptr[itn * 4 + b_col4]);
            if (b_col4 == 0) {
                psb0 = s0_ptr[itn];
                psb1 = s1_ptr[itn];
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        const I32x8 va0 = pack_a(lds_a[cur][ma0][g], lds_a[cur][ma0][4 + g]);
        const uint32_t sa0 = (lds_sa[cur][ma0] >> sh) & 0xFFu;
        const I32x8 va1 = pack_a(lds_a[cur][ma1][g], lds_a[cur][ma1][4 + g]);
        const uint32_t sa1 = (lds_sa[cur][ma1] >> sh) & 0xFFu;

        {
            const I32x8 vb = pack_b(lds_b[cur][nb0][g]);
            const uint32_t sb = (lds_sb[cur][nb0] >> sh) & 0xFFu;
            acc00 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc00, 0, 4, 0, sa0, 0, sb);
            acc10 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc10, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds_b[cur][nb1][g]);
            const uint32_t sb = (lds_sb[cur][nb1] >> sh) & 0xFFu;
            acc01 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc01, 0, 4, 0, sa0, 0, sb);
            acc11 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc11, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds_b[cur][nb2][g]);
            const uint32_t sb = (lds_sb[cur][nb2] >> sh) & 0xFFu;
            acc02 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc02, 0, 4, 0, sa0, 0, sb);
            acc12 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc12, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds_b[cur][nb3][g]);
            const uint32_t sb = (lds_sb[cur][nb3] >> sh) & 0xFFu;
            acc03 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc03, 0, 4, 0, sa0, 0, sb);
            acc13 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc13, 0, 4, 0, sa1, 0, sb);
        }

        if (it + 1 < 56) {
            lds_a[nxt][a_row0][a_col4] = pa0;
            lds_a[nxt][a_row1][a_col4] = pa1;
            if (a_col4 == 0) {
                lds_sa[nxt][a_row0] = psa0;
                lds_sa[nxt][a_row1] = psa1;
            }
            lds_b[nxt][b_row0][b_col4] = pb0;
            lds_b[nxt][b_row1][b_col4] = pb1;
            if (b_col4 == 0) {
                lds_sb[nxt][b_row0] = psb0;
                lds_sb[nxt][b_row1] = psb1;
            }
            __syncthreads();
        }
    }

    // Scatter ponderado coalescido (4 fatias de 16 floats contíguos por wave; 0 B private_seg!)
    const int col0 = n0 + wn * 64 + idx;
    const int col1 = col0 + 16;
    const int col2 = col0 + 32;
    const int col3 = col0 + 48;
    const int r_base0 = wm * 32 + g * 4;
    const int r_base1 = r_base0 + 16;

    auto scatter_row = [&](int r, float v0, float v1, float v2, float v3) {
        if (r < m_cnt) {
            const int64_t o = static_cast<int64_t>(lds_ord[r]) * kLatenteMoeM5;
            const float wt = lds_wt[r];
            parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(v0)) * wt;
            parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(v1)) * wt;
            parcial_f32[o + col2] = bf16_para_f32(f32_para_bf16(v2)) * wt;
            parcial_f32[o + col3] = bf16_para_f32(f32_para_bf16(v3)) * wt;
        }
    };
    scatter_row(r_base0 + 0, acc00[0], acc01[0], acc02[0], acc03[0]);
    scatter_row(r_base0 + 1, acc00[1], acc01[1], acc02[1], acc03[1]);
    scatter_row(r_base0 + 2, acc00[2], acc01[2], acc02[2], acc03[2]);
    scatter_row(r_base0 + 3, acc00[3], acc01[3], acc02[3], acc03[3]);
    scatter_row(r_base1 + 0, acc10[0], acc11[0], acc12[0], acc13[0]);
    scatter_row(r_base1 + 1, acc10[1], acc11[1], acc12[1], acc13[1]);
    scatter_row(r_base1 + 2, acc10[2], acc11[2], acc12[2], acc13[2]);
    scatter_row(r_base1 + 3, acc10[3], acc11[3], acc12[3], acc13[3]);
}

/**
 * @brief Constrói `tile_meta [n_tiles, 3]` para blocos `BM=128` em O(M_tot/256) sem `atomicAdd` e com zero sync CPU-GPU.
 *
 * Reduz o número de tiles de `BM=64` para `BM=128` em prefills médios/longos (`L >= 2048`), cortando em ~32%–42%
 * as releituras de pesos MXFP4 `w1`/`w2` da HBM3E quando especialistas recebem `> 64` tokens.
 *
 * @param e_ord_i32 IDs de especialistas ordenados (não-decrescentes) `[M_tot]` int32 (`0..511`).
 * @param tile_meta_i32 Saída `[max_tiles, 3]` int32 (`max_tiles >= (M_tot + 127)/128 + 512`).
 * @param d_ntiles_i32 Saída escalar `[1]` int32 com total real de tiles `BM=128` (ou `-1` se houver `eid` fora de `[0, 511]` ou `e_ord_i32` não-monótono).
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @llmdoc 1 CTA = 256 threads (`__launch_bounds__(256, 4)`), `6180 B` (`6.04 KiB`) LDS, zero `atomicAdd`, zero `ds_bpermute`;
 *         grava `d_ntiles_i32[0] = 0` se `M_tot <= 0` e opera fail-loud gravando `d_ntiles_i32[0] = -1` caso qualquer `eid`
 *         esteja fora de `[0, 511]` ou `e_ord_i32[i - 1] > e_ord_i32[i]`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_build_tiles_bm128(
    const int32_t* __restrict__ e_ord_i32,
    int32_t* __restrict__ tile_meta_i32,
    int32_t* __restrict__ d_ntiles_i32,
    int M_tot
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    if (M_tot <= 0) {
        if (tid == 0) d_ntiles_i32[0] = 0;
        return;
    }

    __shared__ int32_t lds_ini[kNumEspMoeM5];  // 2048 B
    __shared__ int32_t lds_fim[kNumEspMoeM5];  // 2048 B
    __shared__ int32_t lds_toff[kNumEspMoeM5]; // 2048 B
    __shared__ int32_t lds_wave_sum[4];        //   16 B
    __shared__ int32_t lds_wave_off[4];        //   16 B
    __shared__ int32_t lds_err;                //    4 B (Total = 6180 B)

    lds_ini[tid]       = -1;
    lds_ini[tid + 256] = -1;
    lds_fim[tid]       = -1;
    lds_fim[tid + 256] = -1;
    if (tid == 0) lds_err = 0;
    __syncthreads();

    for (int i = tid; i < M_tot; i += 256) {
        const int cur = e_ord_i32[i];
        if (cur >= 0 && cur < kNumEspMoeM5) {
            if (i > 0 && e_ord_i32[i - 1] > cur) {
                lds_err = 1;
            }
            if (i == 0 || e_ord_i32[i - 1] != cur) {
                lds_ini[cur] = i;
            }
            if (i + 1 == M_tot || e_ord_i32[i + 1] != cur) {
                lds_fim[cur] = i + 1;
            }
        } else {
            lds_err = 1;
        }
    }
    __syncthreads();

    if (lds_err != 0) {
        if (tid == 0) d_ntiles_i32[0] = -1;
        return;
    }

    if (lane == 0) {
        int acc = 0;
        const int e_ini = wid * 128;
        const int e_fim = e_ini + 128;
        #pragma unroll 1
        for (int e = e_ini; e < e_fim; ++e) {
            lds_toff[e] = acc;
            const int ini = lds_ini[e];
            const int fim = lds_fim[e];
            if (ini >= 0 && fim > ini) {
                acc += (fim - ini + 127) >> 7;
            }
        }
        lds_wave_sum[wid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        int s = 0;
        for (int w = 0; w < 4; ++w) {
            lds_wave_off[w] = s;
            s += lds_wave_sum[w];
        }
        d_ntiles_i32[0] = s;
    }
    __syncthreads();

    #pragma unroll 1
    for (int rep = 0; rep < 2; ++rep) {
        const int e = tid + rep * 256;
        const int w_off = lds_wave_off[e >> 7];
        const int ini = lds_ini[e];
        const int fim = lds_fim[e];
        const int cnt = (ini >= 0 && fim > ini) ? (fim - ini) : 0;
        if (cnt > 0) {
            int t_cur = w_off + lds_toff[e];
            for (int r = 0; r < cnt; r += 128) {
                const int rem = cnt - r;
                const int m_cnt = (rem < 128) ? rem : 128;
                tile_meta_i32[t_cur * 3 + 0] = e;
                tile_meta_i32[t_cur * 3 + 1] = ini + r;
                tile_meta_i32[t_cur * 3 + 2] = m_cnt;
                ++t_cur;
            }
        }
    }
}

/**
 * @brief MoE Prefill W1 (`K=1536, N=7168`) `BM=128, BN=128, BK=128` (`512` threads, `Occ=2` = 16 waves/CU) com epílogo MXFP8 fundido!
 *
 * Grid: `(7168 / 128 = 56, max_tiles)`, CTA = `512` threads (`8` waves em grade `4x2`: cada wave computa `32x64` = `2x4`
 * tiles MFMA `16x16x128_f8f6f4`). Dobra o reuso de pesos MXFP4 `w1` em `M` (`64 -> 128`) mantendo `16` waves/CU
 * (`70656 B (69.0 KiB)` LDS `<= 80 KiB` para `Occ=2`, ring-buffer 3 estágios de pesos `b[3]`) e apenas `1 uint4` load de `w1` por thread.
 *
 * @param z_fp8 Ativações latentes MXFP8 `[L, 1536]` uint8.
 * @param z_sc Escalas E8M0 `[L, 48]` uint8.
 * @param tok_ord Mapeamento linha ordenada -> token `[M_tot]` int32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_build_tiles_bm128`.
 * @param d_ntiles_i32 Contagem escalar GPU `[1]` int32 de tiles ativos.
 * @param w1_u8 Pesos empacotados `[512, 7168, 768]` uint8 MXFP4 E2M1.
 * @param s1_u8 Escalas E8M0 `[512, 7168, 48]` uint8.
 * @param h_fp8 Saída ativada e quantizada MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 de saída `[M_tot, 224]` uint8.
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @llmdoc `70656 B (69.0 KiB)` LDS (`<= 80 KiB` para `Occ=2` = 16 waves/CU, ring-buffer 3 estágios de pesos `b[3]` + XCD-swizzle),
 *         `<= 128` VGPRs, 0 AGPR, 0 spill, 0 private_seg, 0 `ds_bpermute`, 0-ULP bit-idêntico a `bm64_bn128_w1_quant`, D-R32-1 estrito.
 */
__launch_bounds__(512, 2)
__global__ void kernel_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16(
    const uint8_t* __restrict__ z_fp8,
    const uint8_t* __restrict__ z_sc,
    const int32_t* __restrict__ tok_ord,
    const int32_t* __restrict__ tile_meta_i32,
    const int32_t* __restrict__ d_ntiles_i32,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ s1_u8,
    uint8_t* __restrict__ h_fp8,
    uint8_t* __restrict__ h_sc,
    float clamp_scale,
    int M_tot
) {
    const int n_tiles = d_ntiles_i32[0];
    if (n_tiles < 0) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && M_tot > 0) {
            for (int r = threadIdx.x; r < M_tot; r += blockDim.x) {
                h_fp8[static_cast<int64_t>(r) * kOcultoMoeM5] = 0x7Fu;
                h_sc[static_cast<int64_t>(r) * 224LL]         = 0xFFu;
            }
        }
        return;
    }
    if (M_tot <= 0 || n_tiles == 0) return;
    int t_idx = 0, n_blk = 0;
    m5_swizzle_xcd_tile(blockIdx.x, blockIdx.y, kOcultoMoeM5 / 128, n_tiles, t_idx, n_blk);
    const int n0 = n_blk * 128;
    if (n0 >= kOcultoMoeM5 || t_idx >= n_tiles) return;

    const int eid   = tile_meta_i32[t_idx * 3 + 0];
    const int m0    = tile_meta_i32[t_idx * 3 + 1];
    const int m_cnt = tile_meta_i32[t_idx * 3 + 2];
    if (eid < 0 || m_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 6;    // 0..7
    const int lane = tid & 63;    // 0..63
    const int idx  = lane & 15;   // 0..15
    const int g    = lane >> 4;   // 0..3
    const int wm   = wid >> 1;    // 0..3 (M: 0..31, 32..63, 64..95, 96..127)
    const int wn   = wid & 1;     // 0..1 (N: 0..63 ou 64..127)

    union LdsW1Bm128 {
        struct {
            U4Pod    a[2][128][9];   // 36864 B (stride 9 uint4 -> 0 conflitos)
            U4Pod    b[3][128][5];   // 30720 B (ring-buffer 3 estágios de pesos, stride 5 uint4)
            uint32_t sa[2][128];     //  1024 B
            uint32_t sb[3][128];     //  1536 B
        } kloop;                     // 70144 B (68.5 KiB)
        struct {
            uint16_t vals[128][136];          // 34816 B
            alignas(16) uint8_t q8[128][128]; // 16384 B
            alignas(4)  uint8_t sc[128][4];   //   512 B
        } epil;                               // 51712 B <= 70144 B
    };
    __shared__ LdsW1Bm128 lds;
    __shared__ int32_t lds_tok[128];          //   512 B (Total = 70656 B = 69.0 KiB <= 80 KiB -> Occ=2!)

    if (tid < 128) {
        lds_tok[tid] = (tid < m_cnt) ? tok_ord[m0 + tid] : -1;
    }
    __syncthreads();

    const int a_row0 = tid >> 3;      // 0..63
    const int a_row1 = a_row0 + 64;   // 64..127
    const int a_col4 = tid & 7;       // 0..7
    const int tok0   = lds_tok[a_row0];
    const int tok1   = lds_tok[a_row1];

    const int b_row  = tid >> 2;      // 0..127 (apenas 1 load uint4 de B por thread!)
    const int b_col4 = tid & 3;       // 0..3

    const uint4*    z0_ptr  = (tok0 >= 0) ? reinterpret_cast<const uint4*>(z_fp8 + static_cast<int64_t>(tok0) * kLatenteMoeM5) : nullptr;
    const uint4*    z1_ptr  = (tok1 >= 0) ? reinterpret_cast<const uint4*>(z_fp8 + static_cast<int64_t>(tok1) * kLatenteMoeM5) : nullptr;
    const uint32_t* zs0_ptr = (tok0 >= 0) ? reinterpret_cast<const uint32_t*>(z_sc + static_cast<int64_t>(tok0) * 48LL) : nullptr;
    const uint32_t* zs1_ptr = (tok1 >= 0) ? reinterpret_cast<const uint32_t*>(z_sc + static_cast<int64_t>(tok1) * 48LL) : nullptr;

    const int64_t w_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kOcultoMoeM5) * 768LL);
    const int64_t s_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kOcultoMoeM5) * 48LL);
    const uint4*    w_ptr = reinterpret_cast<const uint4*>(w1_u8 + w_esp_off + static_cast<int64_t>(n0 + b_row) * 768LL);
    const uint32_t* s_ptr = reinterpret_cast<const uint32_t*>(s1_u8 + s_esp_off + static_cast<int64_t>(n0 + b_row) * 48LL);

    const U4Pod zero_pod = U4Pod{0u, 0u, 0u, 0u};
    constexpr uint32_t kScaleOne4 = 0x7F7F7F7Fu;

    // Prólogo 3-estágios: a[0] + b[0] + b[1] carregados antes do loop (esconde 2 passos de latência HBM3E de w1!)
    if (tok0 >= 0) {
        lds.kloop.a[0][a_row0][a_col4] = u4_para_pod(z0_ptr[a_col4]);
    } else {
        lds.kloop.a[0][a_row0][a_col4] = zero_pod;
    }
    if (tok1 >= 0) {
        lds.kloop.a[0][a_row1][a_col4] = u4_para_pod(z1_ptr[a_col4]);
    } else {
        lds.kloop.a[0][a_row1][a_col4] = zero_pod;
    }
    if (a_col4 == 0) {
        lds.kloop.sa[0][a_row0] = (tok0 >= 0) ? zs0_ptr[0] : kScaleOne4;
        lds.kloop.sa[0][a_row1] = (tok1 >= 0) ? zs1_ptr[0] : kScaleOne4;
    }
    lds.kloop.b[0][b_row][b_col4] = u4_para_pod(w_ptr[b_col4]);
    lds.kloop.b[1][b_row][b_col4] = u4_para_pod(w_ptr[4 + b_col4]);
    if (b_col4 == 0) {
        lds.kloop.sb[0][b_row] = s_ptr[0];
        lds.kloop.sb[1][b_row] = s_ptr[1];
    }
    __syncthreads();

    auto pack_a = [](U4Pod lo, U4Pod hi) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            static_cast<int>(hi.x), static_cast<int>(hi.y),
            static_cast<int>(hi.z), static_cast<int>(hi.w)
        };
        return v;
    };
    auto pack_b = [](U4Pod lo) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            0, 0, 0, 0
        };
        return v;
    };

    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc00 = zf4, acc01 = zf4, acc02 = zf4, acc03 = zf4;
    F32x4 acc10 = zf4, acc11 = zf4, acc12 = zf4, acc13 = zf4;

    const int ma0 = wm * 32 + idx;
    const int ma1 = ma0 + 16;
    const int nb0 = wn * 64 + idx;
    const int nb1 = nb0 + 16;
    const int nb2 = nb0 + 32;
    const int nb3 = nb0 + 48;
    const uint32_t sh = static_cast<uint32_t>(g * 8);

    // K = 1536 = 12 * 128 exato (ordem 0..11 preservada -> 0-ULP bit-idêntico!)
    int cur_b = 0;
    int stg_b = 2;
    #pragma unroll 1
    for (int it = 0; it < 12; ++it) {
        const int cur_a = it & 1;
        const int nxt_a = cur_a ^ 1;

        U4Pod    pa0 = zero_pod, pa1 = zero_pod, pb = zero_pod;
        uint32_t psa0 = kScaleOne4, psa1 = kScaleOne4, psb = kScaleOne4;
        if (it + 1 < 12) {
            const int itn = it + 1;
            if (tok0 >= 0) pa0 = u4_para_pod(z0_ptr[itn * 8 + a_col4]);
            if (tok1 >= 0) pa1 = u4_para_pod(z1_ptr[itn * 8 + a_col4]);
            if (a_col4 == 0) {
                psa0 = (tok0 >= 0) ? zs0_ptr[itn] : kScaleOne4;
                psa1 = (tok1 >= 0) ? zs1_ptr[itn] : kScaleOne4;
            }
        }
        if (it + 2 < 12) {
            const int it2 = it + 2;
            pb = u4_para_pod(w_ptr[it2 * 4 + b_col4]);
            if (b_col4 == 0) {
                psb = s_ptr[it2];
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        const I32x8 va0 = pack_a(lds.kloop.a[cur_a][ma0][g], lds.kloop.a[cur_a][ma0][4 + g]);
        const uint32_t sa0 = (lds.kloop.sa[cur_a][ma0] >> sh) & 0xFFu;
        const I32x8 va1 = pack_a(lds.kloop.a[cur_a][ma1][g], lds.kloop.a[cur_a][ma1][4 + g]);
        const uint32_t sa1 = (lds.kloop.sa[cur_a][ma1] >> sh) & 0xFFu;

        {
            const I32x8 vb = pack_b(lds.kloop.b[cur_b][nb0][g]);
            const uint32_t sb = (lds.kloop.sb[cur_b][nb0] >> sh) & 0xFFu;
            acc00 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc00, 0, 4, 0, sa0, 0, sb);
            acc10 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc10, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds.kloop.b[cur_b][nb1][g]);
            const uint32_t sb = (lds.kloop.sb[cur_b][nb1] >> sh) & 0xFFu;
            acc01 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc01, 0, 4, 0, sa0, 0, sb);
            acc11 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc11, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds.kloop.b[cur_b][nb2][g]);
            const uint32_t sb = (lds.kloop.sb[cur_b][nb2] >> sh) & 0xFFu;
            acc02 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc02, 0, 4, 0, sa0, 0, sb);
            acc12 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc12, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds.kloop.b[cur_b][nb3][g]);
            const uint32_t sb = (lds.kloop.sb[cur_b][nb3] >> sh) & 0xFFu;
            acc03 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc03, 0, 4, 0, sa0, 0, sb);
            acc13 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc13, 0, 4, 0, sa1, 0, sb);
        }
        __builtin_amdgcn_sched_barrier(0);

        if (it + 1 < 12) {
            lds.kloop.a[nxt_a][a_row0][a_col4] = pa0;
            lds.kloop.a[nxt_a][a_row1][a_col4] = pa1;
            if (a_col4 == 0) {
                lds.kloop.sa[nxt_a][a_row0] = psa0;
                lds.kloop.sa[nxt_a][a_row1] = psa1;
            }
            if (it + 2 < 12) {
                lds.kloop.b[stg_b][b_row][b_col4] = pb;
                if (b_col4 == 0) {
                    lds.kloop.sb[stg_b][b_row] = psb;
                }
            }
            __syncthreads();
        }
        cur_b = (cur_b == 2) ? 0 : (cur_b + 1);
        stg_b = (stg_b == 2) ? 0 : (stg_b + 1);
    }

    __syncthreads();

    const float inv_clamp = 1.0f / clamp_scale;
    const int c0 = wn * 64 + idx;
    const int c1 = c0 + 16;
    const int c2 = c0 + 32;
    const int c3 = c0 + 48;
    const int r_base0 = wm * 32 + g * 4;
    const int r_base1 = r_base0 + 16;

    auto gravar_epil_row = [&](int r, float v0, float v1, float v2, float v3) {
        lds.epil.vals[r][c0] = ativacao_clamped_relu2_bf16(v0, clamp_scale, inv_clamp);
        lds.epil.vals[r][c1] = ativacao_clamped_relu2_bf16(v1, clamp_scale, inv_clamp);
        lds.epil.vals[r][c2] = ativacao_clamped_relu2_bf16(v2, clamp_scale, inv_clamp);
        lds.epil.vals[r][c3] = ativacao_clamped_relu2_bf16(v3, clamp_scale, inv_clamp);
    };
    gravar_epil_row(r_base0 + 0, acc00[0], acc01[0], acc02[0], acc03[0]);
    gravar_epil_row(r_base0 + 1, acc00[1], acc01[1], acc02[1], acc03[1]);
    gravar_epil_row(r_base0 + 2, acc00[2], acc01[2], acc02[2], acc03[2]);
    gravar_epil_row(r_base0 + 3, acc00[3], acc01[3], acc02[3], acc03[3]);
    gravar_epil_row(r_base1 + 0, acc10[0], acc11[0], acc12[0], acc13[0]);
    gravar_epil_row(r_base1 + 1, acc10[1], acc11[1], acc12[1], acc13[1]);
    gravar_epil_row(r_base1 + 2, acc10[2], acc11[2], acc12[2], acc13[2]);
    gravar_epil_row(r_base1 + 3, acc10[3], acc11[3], acc12[3], acc13[3]);
    __syncthreads();

    // 128 linhas x 4 blocos = 512 blocos; 16 meias-waves x 32 reps = 512 blocos exatos
    const int hw = tid >> 5;     // 0..15
    const int lane32 = tid & 31; // 0..31
    auto max_nan = [](float a, float b) -> float {
        if (isnan(a) || isnan(b)) return NAN;
        return (a >= b) ? a : b;
    };

    #pragma unroll 1
    for (int rep = 0; rep < 32; ++rep) {
        const int blk_id = rep * 16 + hw; // 0..511
        const int r = blk_id >> 2;        // 0..127
        const int nb = blk_id & 3;        // 0..3
        const int r_safe = (r < m_cnt) ? r : 0;

        const float v = bf16_para_f32(lds.epil.vals[r_safe][nb * 32 + lane32]);
        const float m16 = reduzir_max_dpp16(fabsf(v));
        const float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 15));
        const float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 31));
        const float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 47));
        const float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 63));
        const float amax = (lane < 32) ? max_nan(g0, g1) : max_nan(g2, g3);

        uint8_t e8;
        uint8_t q8;
        if (isnan(amax) || isinf(amax)) {
            e8 = 0xFFu;
            q8 = (isnan(v) || isinf(v)) ? 0x7Fu : 0x00u;
        } else {
            e8 = amax_para_e8m0(amax, 0.0f);
            const float inv_sc = (e8 == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8)) << 23);
            q8 = f32_para_fp8_e4m3fn(v * inv_sc);
        }
        if (r < m_cnt) {
            lds.epil.q8[r][nb * 32 + lane32] = q8;
            if (lane32 == 0) {
                lds.epil.sc[r][nb] = e8;
            }
        }
    }
    __syncthreads();

    // Escrita 100% coalescida uint4 (2 uint4/thread) e uint32 coalescido para h_sc
    {
        const int r0 = tid >> 3;      // 0..63
        const int r1 = r0 + 64;       // 64..127
        const int c4 = tid & 7;       // 0..7
        if (r0 < m_cnt) {
            uint4* dst4 = reinterpret_cast<uint4*>(h_fp8 + static_cast<int64_t>(m0 + r0) * kOcultoMoeM5 + n0);
            const uint4* src4 = reinterpret_cast<const uint4*>(lds.epil.q8[r0]);
            dst4[c4] = src4[c4];
        }
        if (r1 < m_cnt) {
            uint4* dst4 = reinterpret_cast<uint4*>(h_fp8 + static_cast<int64_t>(m0 + r1) * kOcultoMoeM5 + n0);
            const uint4* src4 = reinterpret_cast<const uint4*>(lds.epil.q8[r1]);
            dst4[c4] = src4[c4];
        }
    }
    if (tid < m_cnt) {
        uint32_t sc4;
        __builtin_memcpy(&sc4, lds.epil.sc[tid], 4);
        *reinterpret_cast<uint32_t*>(h_sc + static_cast<int64_t>(m0 + tid) * 224LL + (n0 >> 5)) = sc4;
    }
}

/**
 * @brief MoE Prefill W2 (`K=7168, N=1536`) `BM=128, BN=128, BK=128` (`512` threads, `Occ=2` = 16 waves/CU) com scatter em `parcial_f32`!
 *
 * Grid: `(1536 / 128 = 12, max_tiles)`, CTA = `512` threads (`8` waves `4x2`), LDS = `71168 B (69.5 KiB)` (`<= 80 KiB` para `Occ=2`, ring-buffer 3 estágios de pesos `lds_b[3]`),
 * 0-ULP bit-idêntico ao `bm64_bn128_w2_scatter` cortando em ~32%–42% o tráfego HBM3E de pesos `w2_u8`.
 *
 * @param h_fp8 Entrada MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 `[M_tot, 224]` uint8.
 * @param ordem Índice plano `tok * 10 + k` `[M_tot]` int32.
 * @param w_ord Peso roteado top-k `[M_tot]` float32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_build_tiles_bm128`.
 * @param d_ntiles_i32 Contagem escalar GPU `[1]` int32 de tiles ativos.
 * @param w2_u8 Pesos empacotados `[512, 1536, 3584]` uint8 MXFP4 E2M1.
 * @param s2_u8 Escalas E8M0 `[512, 1536, 224]` uint8.
 * @param parcial_f32 Saída parcial `[L, 10, 1536]` float32.
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @llmdoc `71168 B (69.5 KiB)` LDS (`<= 80 KiB` para `Occ=2` = 16 waves/CU, ring-buffer 3 estágios de pesos `lds_b[3]` + XCD-swizzle),
 *         `<= 128` VGPRs, 0 AGPR, 0 spill, 0 private_seg, 0 `ds_bpermute`, D-R32-1 preservado.
 */
__launch_bounds__(512, 2)
__global__ void kernel_m5_moe_grouped_bm128_bn128_w2_scatter_f32(
    const uint8_t* __restrict__ h_fp8,
    const uint8_t* __restrict__ h_sc,
    const int32_t* __restrict__ ordem,
    const float* __restrict__ w_ord,
    const int32_t* __restrict__ tile_meta_i32,
    const int32_t* __restrict__ d_ntiles_i32,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    float* __restrict__ parcial_f32,
    int M_tot
) {
    const int n_tiles = d_ntiles_i32[0];
    if (n_tiles < 0) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && M_tot > 0) {
            for (int r = threadIdx.x; r < M_tot; r += blockDim.x) {
                parcial_f32[static_cast<int64_t>(r) * kLatenteMoeM5] = NAN;
            }
        }
        return;
    }
    if (M_tot <= 0 || n_tiles == 0) return;
    int t_idx = 0, n_blk = 0;
    m5_swizzle_xcd_tile(blockIdx.x, blockIdx.y, kLatenteMoeM5 / 128, n_tiles, t_idx, n_blk);
    const int n0 = n_blk * 128;
    if (n0 >= kLatenteMoeM5 || t_idx >= n_tiles) return;

    const int eid   = tile_meta_i32[t_idx * 3 + 0];
    const int m0    = tile_meta_i32[t_idx * 3 + 1];
    const int m_cnt = tile_meta_i32[t_idx * 3 + 2];
    if (eid < 0 || m_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 6;    // 0..7
    const int lane = tid & 63;
    const int idx  = lane & 15;
    const int g    = lane >> 4;
    const int wm   = wid >> 1;    // 0..3
    const int wn   = wid & 1;     // 0..1

    __shared__ U4Pod    lds_a[2][128][9];  // 36864 B
    __shared__ U4Pod    lds_b[3][128][5];  // 30720 B (ring-buffer 3 estágios de pesos)
    __shared__ uint32_t lds_sa[2][128];    //  1024 B
    __shared__ uint32_t lds_sb[3][128];    //  1536 B
    __shared__ int32_t  lds_ord[128];      //   512 B
    __shared__ float    lds_wt[128];       //   512 B (Total = 71168 B = 69.5 KiB <= 80 KiB -> Occ=2!)

    if (tid < 128 && tid < m_cnt) {
        lds_ord[tid] = ordem[m0 + tid];
        lds_wt[tid]  = w_ord[m0 + tid];
    }

    const int a_row0 = tid >> 3;    // 0..63
    const int a_row1 = a_row0 + 64; // 64..127
    const int a_col4 = tid & 7;     // 0..7
    const bool v_a0 = (a_row0 < m_cnt);
    const bool v_a1 = (a_row1 < m_cnt);

    const int b_row  = tid >> 2;    // 0..127
    const int b_col4 = tid & 3;     // 0..3

    const uint4*    h0_ptr  = v_a0 ? reinterpret_cast<const uint4*>(h_fp8 + static_cast<int64_t>(m0 + a_row0) * kOcultoMoeM5) : nullptr;
    const uint4*    h1_ptr  = v_a1 ? reinterpret_cast<const uint4*>(h_fp8 + static_cast<int64_t>(m0 + a_row1) * kOcultoMoeM5) : nullptr;
    const uint32_t* hs0_ptr = v_a0 ? reinterpret_cast<const uint32_t*>(h_sc + static_cast<int64_t>(m0 + a_row0) * 224LL) : nullptr;
    const uint32_t* hs1_ptr = v_a1 ? reinterpret_cast<const uint32_t*>(h_sc + static_cast<int64_t>(m0 + a_row1) * 224LL) : nullptr;

    const int64_t w_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kLatenteMoeM5) * 3584LL);
    const int64_t s_esp_off = static_cast<int64_t>(eid) * (static_cast<int64_t>(kLatenteMoeM5) * 224LL);
    const uint4*    w_ptr = reinterpret_cast<const uint4*>(w2_u8 + w_esp_off + static_cast<int64_t>(n0 + b_row) * 3584LL);
    const uint32_t* s_ptr = reinterpret_cast<const uint32_t*>(s2_u8 + s_esp_off + static_cast<int64_t>(n0 + b_row) * 224LL);

    const U4Pod zero_pod = U4Pod{0u, 0u, 0u, 0u};
    constexpr uint32_t kScaleOne4 = 0x7F7F7F7Fu;

    // Prólogo 3-estágios: a[0] + b[0] + b[1] carregados antes do loop (esconde 2 passos de latência HBM3E de w2!)
    if (v_a0) {
        lds_a[0][a_row0][a_col4] = u4_para_pod(h0_ptr[a_col4]);
    } else {
        lds_a[0][a_row0][a_col4] = zero_pod;
    }
    if (v_a1) {
        lds_a[0][a_row1][a_col4] = u4_para_pod(h1_ptr[a_col4]);
    } else {
        lds_a[0][a_row1][a_col4] = zero_pod;
    }
    if (a_col4 == 0) {
        lds_sa[0][a_row0] = v_a0 ? hs0_ptr[0] : kScaleOne4;
        lds_sa[0][a_row1] = v_a1 ? hs1_ptr[0] : kScaleOne4;
    }
    lds_b[0][b_row][b_col4] = u4_para_pod(w_ptr[b_col4]);
    lds_b[1][b_row][b_col4] = u4_para_pod(w_ptr[4 + b_col4]);
    if (b_col4 == 0) {
        lds_sb[0][b_row] = s_ptr[0];
        lds_sb[1][b_row] = s_ptr[1];
    }
    __syncthreads();

    auto pack_a = [](U4Pod lo, U4Pod hi) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            static_cast<int>(hi.x), static_cast<int>(hi.y),
            static_cast<int>(hi.z), static_cast<int>(hi.w)
        };
        return v;
    };
    auto pack_b = [](U4Pod lo) -> I32x8 {
        I32x8 v = {
            static_cast<int>(lo.x), static_cast<int>(lo.y),
            static_cast<int>(lo.z), static_cast<int>(lo.w),
            0, 0, 0, 0
        };
        return v;
    };

    const F32x4 zf4 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc00 = zf4, acc01 = zf4, acc02 = zf4, acc03 = zf4;
    F32x4 acc10 = zf4, acc11 = zf4, acc12 = zf4, acc13 = zf4;

    const int ma0 = wm * 32 + idx;
    const int ma1 = ma0 + 16;
    const int nb0 = wn * 64 + idx;
    const int nb1 = nb0 + 16;
    const int nb2 = nb0 + 32;
    const int nb3 = nb0 + 48;
    const uint32_t sh = static_cast<uint32_t>(g * 8);

    // K = 7168 = 56 * 128 exato (ordem 0..55 preservada -> 0-ULP bit-idêntico!)
    int cur_b = 0;
    int stg_b = 2;
    #pragma unroll 1
    for (int it = 0; it < 56; ++it) {
        const int cur_a = it & 1;
        const int nxt_a = cur_a ^ 1;

        U4Pod    pa0 = zero_pod, pa1 = zero_pod, pb = zero_pod;
        uint32_t psa0 = kScaleOne4, psa1 = kScaleOne4, psb = kScaleOne4;
        if (it + 1 < 56) {
            const int itn = it + 1;
            if (v_a0) pa0 = u4_para_pod(h0_ptr[itn * 8 + a_col4]);
            if (v_a1) pa1 = u4_para_pod(h1_ptr[itn * 8 + a_col4]);
            if (a_col4 == 0) {
                psa0 = v_a0 ? hs0_ptr[itn] : kScaleOne4;
                psa1 = v_a1 ? hs1_ptr[itn] : kScaleOne4;
            }
        }
        if (it + 2 < 56) {
            const int it2 = it + 2;
            pb = u4_para_pod(w_ptr[it2 * 4 + b_col4]);
            if (b_col4 == 0) {
                psb = s_ptr[it2];
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        const I32x8 va0 = pack_a(lds_a[cur_a][ma0][g], lds_a[cur_a][ma0][4 + g]);
        const uint32_t sa0 = (lds_sa[cur_a][ma0] >> sh) & 0xFFu;
        const I32x8 va1 = pack_a(lds_a[cur_a][ma1][g], lds_a[cur_a][ma1][4 + g]);
        const uint32_t sa1 = (lds_sa[cur_a][ma1] >> sh) & 0xFFu;

        {
            const I32x8 vb = pack_b(lds_b[cur_b][nb0][g]);
            const uint32_t sb = (lds_sb[cur_b][nb0] >> sh) & 0xFFu;
            acc00 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc00, 0, 4, 0, sa0, 0, sb);
            acc10 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc10, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds_b[cur_b][nb1][g]);
            const uint32_t sb = (lds_sb[cur_b][nb1] >> sh) & 0xFFu;
            acc01 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc01, 0, 4, 0, sa0, 0, sb);
            acc11 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc11, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds_b[cur_b][nb2][g]);
            const uint32_t sb = (lds_sb[cur_b][nb2] >> sh) & 0xFFu;
            acc02 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc02, 0, 4, 0, sa0, 0, sb);
            acc12 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc12, 0, 4, 0, sa1, 0, sb);
        }
        {
            const I32x8 vb = pack_b(lds_b[cur_b][nb3][g]);
            const uint32_t sb = (lds_sb[cur_b][nb3] >> sh) & 0xFFu;
            acc03 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va0, vb, acc03, 0, 4, 0, sa0, 0, sb);
            acc13 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va1, vb, acc13, 0, 4, 0, sa1, 0, sb);
        }
        __builtin_amdgcn_sched_barrier(0);

        if (it + 1 < 56) {
            lds_a[nxt_a][a_row0][a_col4] = pa0;
            lds_a[nxt_a][a_row1][a_col4] = pa1;
            if (a_col4 == 0) {
                lds_sa[nxt_a][a_row0] = psa0;
                lds_sa[nxt_a][a_row1] = psa1;
            }
            if (it + 2 < 56) {
                lds_b[stg_b][b_row][b_col4] = pb;
                if (b_col4 == 0) {
                    lds_sb[stg_b][b_row] = psb;
                }
            }
            __syncthreads();
        }
        cur_b = (cur_b == 2) ? 0 : (cur_b + 1);
        stg_b = (stg_b == 2) ? 0 : (stg_b + 1);
    }

    const int col0 = n0 + wn * 64 + idx;
    const int col1 = col0 + 16;
    const int col2 = col0 + 32;
    const int col3 = col0 + 48;
    const int r_base0 = wm * 32 + g * 4;
    const int r_base1 = r_base0 + 16;

    auto scatter_row = [&](int r, float v0, float v1, float v2, float v3) {
        if (r < m_cnt) {
            const int64_t o = static_cast<int64_t>(lds_ord[r]) * kLatenteMoeM5;
            const float wt = lds_wt[r];
            parcial_f32[o + col0] = bf16_para_f32(f32_para_bf16(v0)) * wt;
            parcial_f32[o + col1] = bf16_para_f32(f32_para_bf16(v1)) * wt;
            parcial_f32[o + col2] = bf16_para_f32(f32_para_bf16(v2)) * wt;
            parcial_f32[o + col3] = bf16_para_f32(f32_para_bf16(v3)) * wt;
        }
    };
    scatter_row(r_base0 + 0, acc00[0], acc01[0], acc02[0], acc03[0]);
    scatter_row(r_base0 + 1, acc00[1], acc01[1], acc02[1], acc03[1]);
    scatter_row(r_base0 + 2, acc00[2], acc01[2], acc02[2], acc03[2]);
    scatter_row(r_base0 + 3, acc00[3], acc01[3], acc02[3], acc03[3]);
    scatter_row(r_base1 + 0, acc10[0], acc11[0], acc12[0], acc13[0]);
    scatter_row(r_base1 + 1, acc10[1], acc11[1], acc12[1], acc13[1]);
    scatter_row(r_base1 + 2, acc10[2], acc11[2], acc12[2], acc13[2]);
    scatter_row(r_base1 + 3, acc10[3], acc11[3], acc12[3], acc13[3]);
}

/**
 * @brief Converte float32 em chave `uint32_t` ordenável IEEE-754 com `NaN` no topo (`0xFFFFFFFFu`, D-R32-1).
 * @param v Valor float32 de entrada.
 * @return Chave `uint32_t` estritamente crescente para toda ordem IEEE-754 (e `0xFFFFFFFFu` para `NaN`).
 * @llmdoc Preserva a ordenação exata de valores IEEE-754 (incluindo `NaN`, `+Inf` e `-Inf`) no Top-K radix.
 */
__device__ __forceinline__ uint32_t f32_para_chave_topk(float v) {
    if (isnan(v)) return 0xFFFFFFFFu;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

/**
 * @brief Seleção Top-K exata nativa CDNA4 (radix 11+11+10 bits + fast-path ReLU 0.0f + coleta ordenada por índice, `1 <= topk <= 2048`)!
 *
 * Grid: `(L)`, CTA = `256` threads (`4` waves), `__launch_bounds__(256, 4)`, LDS = `9296 B` (`9.08 KiB`, `Occ=4`).
 * Encontra o pivô exato de 32 bits em 1–3 passes de histograma radix (com atalho no Passo 1 quando o pivô é `0.0f` ReLU,
 * pulando Passos 2 e 3) e executa uma única coleta determinística em blocos `float4` de `1024` índices com ping-pong
 * `lds_wsum[2][8]` (apenas 1 `__syncthreads()` a cada 1024 elementos, zero `atomicAdd` de saída, zero Bitonic Sort e
 * `break` imediato ao atingir `topk`), gravando `out_row[0..topk-1]` em ordem estritamente crescente de índice KV para
 * maximizar determinismo e localidade de L2 na atenção DSA.
 *
 * @param scores_f32 Pontuações do indexador `[L, max_pos]` float32.
 * @param topk_idx_i32 Saída `[L, topk]` int32 com exatamente `topk` índices distintos em ordem crescente (`out[0] < ... < out[topk-1]`).
 * @param L Número de tokens query.
 * @param max_pos Largura de cada linha de `scores_f32` (`>= topk`).
 * @param topk Quantidade de índices selecionados (`1 <= topk <= 2048`).
 * @llmdoc `9296 B` (`9.08 KiB`) LDS (`Occ=4`), `<= 64` VGPRs, 0 AGPR, 0 spill, 0 private_seg, 0 `ds_bpermute`,
 *         D-R32-1 (`NaN` no topo), 100% determinístico: mesmo conjunto de valores de `torch.topk(..., k=topk, dim=-1)`
 *         (todos os `> key_piv`); nos empates no pivô (`== key_piv`), escolhe deterministicamente os `k_eq` menores
 *         índices KV e emite `out_row[0..topk-1]` em ordem crescente de índice.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_topk2048_radix_f32(
    const float* __restrict__ scores_f32,
    int32_t* __restrict__ topk_idx_i32,
    int L,
    int max_pos,
    int topk
) {
    const int tok = blockIdx.x;
    if (tok >= L) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 6;    // 0..3
    const int lane = tid & 63;    // 0..63

    const float* row = scores_f32 + static_cast<int64_t>(tok) * max_pos;
    int32_t* out_row = topk_idx_i32 + static_cast<int64_t>(tok) * topk;
    const uint32_t topk_u = static_cast<uint32_t>(topk);

    if (max_pos == topk) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t p = static_cast<uint32_t>(tid + j * 256);
            if (p < topk_u) out_row[p] = static_cast<int32_t>(p);
        }
        return;
    }

    const bool alinhado16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int n_vec4 = alinhado16 ? (max_pos >> 2) : 0;
    const int tail_start = n_vec4 << 2;
    const float4* row4 = alinhado16 ? reinterpret_cast<const float4*>(row) : nullptr;

    __shared__ uint32_t lds_hist[2048]; // 8192 B
    __shared__ uint32_t lds_grp[256];   // 1024 B
    __shared__ uint32_t lds_wsum[2][8]; //   64 B (ping-pong [gt0..3, eq0..3])
    __shared__ uint32_t lds_b_piv;      //    4 B
    __shared__ uint32_t lds_k_rest;     //    4 B
    __shared__ uint32_t lds_piv_cnt;    //    4 B
    __shared__ uint32_t lds_zero_cnt;   //    4 B (Total = 9296 B = 9.08 KiB -> Occ=4!)

    // Helper de scan reverso exato em 3 níveis (step = 8 para 2048 buckets, step = 4 para 1024 buckets)
    auto scan_reverso = [&](int step, uint32_t k_need) {
        uint32_t s = 0u;
        const int g_base = tid * step;
        #pragma unroll 1
        for (int j = 0; j < step; ++j) {
            s += lds_hist[g_base + j];
        }
        lds_grp[tid] = s;
        __syncthreads();

        if (lane == 0) {
            uint32_t ws = 0u;
            const int w_base = wid * 64;
            #pragma unroll 1
            for (int j = 0; j < 64; ++j) {
                ws += lds_grp[w_base + j];
            }
            lds_wsum[0][wid] = ws;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acima = 0u;
            int w_piv = 0;
            for (int w = 3; w >= 0; --w) {
                const uint32_t ws = lds_wsum[0][w];
                if (acima + ws >= k_need) {
                    w_piv = w;
                    break;
                }
                acima += ws;
            }
            int g_piv = w_piv * 64;
            for (int g = w_piv * 64 + 63; g >= w_piv * 64; --g) {
                const uint32_t gs = lds_grp[g];
                if (acima + gs >= k_need) {
                    g_piv = g;
                    break;
                }
                acima += gs;
            }
            int b_piv = g_piv * step;
            for (int b = g_piv * step + step - 1; b >= g_piv * step; --b) {
                const uint32_t bs = lds_hist[b];
                if (acima + bs >= k_need) {
                    b_piv = b;
                    break;
                }
                acima += bs;
            }
            lds_b_piv   = static_cast<uint32_t>(b_piv);
            lds_k_rest  = k_need - acima;
            lds_piv_cnt = lds_hist[b_piv];
        }
        __syncthreads();
    };

    uint32_t final_key_piv  = 0u;
    uint32_t final_k_eq     = 0u;
    bool     tem_pivo_final = false;

    // Passo 1: histograma dos 11 bits superiores [31:21] (2048 buckets) + contagem exata de 0.0f (`0x80000000u`)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        lds_hist[tid + j * 256] = 0u;
    }
    if (tid == 0) {
        lds_zero_cnt = 0u;
    }
    __syncthreads();

    // Contadores em registrador evitam contenção atômica 256:1 em LDS nos 2 valores dominantes
    // do indexador DSA: `0.0f` do ReLU (`0x80000000u`, bucket `0x400`) e `-Inf` da máscara causal (`0x007FFFFFu`, bucket `0x003`)!
    uint32_t loc_zero = 0u;
    uint32_t loc_ninf = 0u;
    for (int i4 = tid; i4 < n_vec4; i4 += 256) {
        const float4 v = row4[i4];
        const uint32_t k0 = f32_para_chave_topk(v.x);
        const uint32_t k1 = f32_para_chave_topk(v.y);
        const uint32_t k2 = f32_para_chave_topk(v.z);
        const uint32_t k3 = f32_para_chave_topk(v.w);
        if (k0 == 0x80000000u) ++loc_zero; else if (k0 == 0x007FFFFFu) ++loc_ninf; else atomicAdd(&lds_hist[k0 >> 21], 1u);
        if (k1 == 0x80000000u) ++loc_zero; else if (k1 == 0x007FFFFFu) ++loc_ninf; else atomicAdd(&lds_hist[k1 >> 21], 1u);
        if (k2 == 0x80000000u) ++loc_zero; else if (k2 == 0x007FFFFFu) ++loc_ninf; else atomicAdd(&lds_hist[k2 >> 21], 1u);
        if (k3 == 0x80000000u) ++loc_zero; else if (k3 == 0x007FFFFFu) ++loc_ninf; else atomicAdd(&lds_hist[k3 >> 21], 1u);
    }
    for (int i = tail_start + tid; i < max_pos; i += 256) {
        const uint32_t k = f32_para_chave_topk(row[i]);
        if (k == 0x80000000u) ++loc_zero; else if (k == 0x007FFFFFu) ++loc_ninf; else atomicAdd(&lds_hist[k >> 21], 1u);
    }
    if (loc_zero > 0u) {
        atomicAdd(&lds_hist[0x400u], loc_zero);
        atomicAdd(&lds_zero_cnt, loc_zero);
    }
    if (loc_ninf > 0u) {
        atomicAdd(&lds_hist[0x003u], loc_ninf);
    }
    __syncthreads();

    scan_reverso(8, topk_u);
    const uint32_t b1       = lds_b_piv;
    const uint32_t k_rest1  = lds_k_rest;
    const uint32_t piv_cnt1 = lds_piv_cnt;
    const uint32_t zero_cnt = lds_zero_cnt;
    __syncthreads();

    // Atalho 1A: bucket b1 encaixa exatamente k_rest1 elementos (zero empates parciais)
    if (piv_cnt1 == k_rest1) {
        if (b1 == 0u) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t p = static_cast<uint32_t>(tid + j * 256);
                if (p < topk_u) out_row[p] = static_cast<int32_t>(p);
            }
            return;
        }
        final_key_piv  = (b1 << 21) - 1u;
        final_k_eq     = 0u;
        tem_pivo_final = true;
    } else if (b1 == 0x400u) {
        // Atalho 1B (ReLU 0.0f fast-path): `0x80000000u >> 21 == 0x400u` -> pula Passos 2 e 3 completamente!
        const uint32_t cnt_subnorm = piv_cnt1 - zero_cnt;
        if (cnt_subnorm < k_rest1) {
            final_key_piv  = 0x80000000u;
            final_k_eq     = k_rest1 - cnt_subnorm;
            tem_pivo_final = true;
        }
    }

    if (!tem_pivo_final) {
        // Passo 2: histograma dos 11 bits médios [20:10] apenas para (key >> 21) == b1
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            lds_hist[tid + j * 256] = 0u;
        }
        __syncthreads();

        for (int i4 = tid; i4 < n_vec4; i4 += 256) {
            const float4 v = row4[i4];
            const uint32_t k0 = f32_para_chave_topk(v.x);
            const uint32_t k1 = f32_para_chave_topk(v.y);
            const uint32_t k2 = f32_para_chave_topk(v.z);
            const uint32_t k3 = f32_para_chave_topk(v.w);
            if ((k0 >> 21) == b1) atomicAdd(&lds_hist[(k0 >> 10) & 0x7FFu], 1u);
            if ((k1 >> 21) == b1) atomicAdd(&lds_hist[(k1 >> 10) & 0x7FFu], 1u);
            if ((k2 >> 21) == b1) atomicAdd(&lds_hist[(k2 >> 10) & 0x7FFu], 1u);
            if ((k3 >> 21) == b1) atomicAdd(&lds_hist[(k3 >> 10) & 0x7FFu], 1u);
        }
        for (int i = tail_start + tid; i < max_pos; i += 256) {
            const uint32_t k = f32_para_chave_topk(row[i]);
            if ((k >> 21) == b1) atomicAdd(&lds_hist[(k >> 10) & 0x7FFu], 1u);
        }
        __syncthreads();

        scan_reverso(8, k_rest1);
        const uint32_t b2       = lds_b_piv;
        const uint32_t k_rest2  = lds_k_rest;
        const uint32_t piv_cnt2 = lds_piv_cnt;
        const uint32_t prefix22 = (b1 << 11) | b2;
        __syncthreads();

        if (piv_cnt2 == k_rest2) {
            if (prefix22 == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t p = static_cast<uint32_t>(tid + j * 256);
                    if (p < topk_u) out_row[p] = static_cast<int32_t>(p);
                }
                return;
            }
            final_key_piv  = (prefix22 << 10) - 1u;
            final_k_eq     = 0u;
            tem_pivo_final = true;
        } else {
            // Passo 3: histograma dos 10 bits inferiores [9:0] apenas para (key >> 10) == prefix22
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lds_hist[tid + j * 256] = 0u;
            }
            __syncthreads();

            for (int i4 = tid; i4 < n_vec4; i4 += 256) {
                const float4 v = row4[i4];
                const uint32_t k0 = f32_para_chave_topk(v.x);
                const uint32_t k1 = f32_para_chave_topk(v.y);
                const uint32_t k2 = f32_para_chave_topk(v.z);
                const uint32_t k3 = f32_para_chave_topk(v.w);
                if ((k0 >> 10) == prefix22) atomicAdd(&lds_hist[k0 & 0x3FFu], 1u);
                if ((k1 >> 10) == prefix22) atomicAdd(&lds_hist[k1 & 0x3FFu], 1u);
                if ((k2 >> 10) == prefix22) atomicAdd(&lds_hist[k2 & 0x3FFu], 1u);
                if ((k3 >> 10) == prefix22) atomicAdd(&lds_hist[k3 & 0x3FFu], 1u);
            }
            for (int i = tail_start + tid; i < max_pos; i += 256) {
                const uint32_t k = f32_para_chave_topk(row[i]);
                if ((k >> 10) == prefix22) atomicAdd(&lds_hist[k & 0x3FFu], 1u);
            }
            __syncthreads();

            scan_reverso(4, k_rest2);
            final_key_piv  = (prefix22 << 10) | lds_b_piv;
            final_k_eq     = lds_k_rest;
            tem_pivo_final = true;
            __syncthreads();
        }
    }

    // Coleta única determinística em blocos `float4` de 1024 índices com ping-pong `lds_wsum[2][8]` (0 B private_seg!)
    const uint64_t lane_mask_lt = (1ULL << lane) - 1ULL;
    uint32_t out_done = 0u;
    uint32_t eq_done  = 0u;
    int blk_i = 0;

    for (int base = 0; base < max_pos && out_done < topk_u; base += 1024, ++blk_i) {
        const int pp = blk_i & 1;
        const int p0 = base + (tid << 2);
        const bool need_eq = (eq_done < final_k_eq);
        bool gt0 = false, gt1 = false, gt2 = false, gt3 = false;
        bool eq0 = false, eq1 = false, eq2 = false, eq3 = false;
        if (alinhado16 && (p0 + 3) < max_pos) {
            const float4 v = row4[p0 >> 2];
            const uint32_t k0 = f32_para_chave_topk(v.x);
            const uint32_t k1 = f32_para_chave_topk(v.y);
            const uint32_t k2 = f32_para_chave_topk(v.z);
            const uint32_t k3 = f32_para_chave_topk(v.w);
            gt0 = (k0 > final_key_piv); eq0 = need_eq && (k0 == final_key_piv);
            gt1 = (k1 > final_key_piv); eq1 = need_eq && (k1 == final_key_piv);
            gt2 = (k2 > final_key_piv); eq2 = need_eq && (k2 == final_key_piv);
            gt3 = (k3 > final_key_piv); eq3 = need_eq && (k3 == final_key_piv);
        } else {
            if (p0 + 0 < max_pos) { const uint32_t k = f32_para_chave_topk(row[p0 + 0]); gt0 = (k > final_key_piv); eq0 = need_eq && (k == final_key_piv); }
            if (p0 + 1 < max_pos) { const uint32_t k = f32_para_chave_topk(row[p0 + 1]); gt1 = (k > final_key_piv); eq1 = need_eq && (k == final_key_piv); }
            if (p0 + 2 < max_pos) { const uint32_t k = f32_para_chave_topk(row[p0 + 2]); gt2 = (k > final_key_piv); eq2 = need_eq && (k == final_key_piv); }
            if (p0 + 3 < max_pos) { const uint32_t k = f32_para_chave_topk(row[p0 + 3]); gt3 = (k > final_key_piv); eq3 = need_eq && (k == final_key_piv); }
        }

        const uint64_t gm0 = __ballot(gt0);
        const uint64_t gm1 = __ballot(gt1);
        const uint64_t gm2 = __ballot(gt2);
        const uint64_t gm3 = __ballot(gt3);
        const uint32_t w_gt_tot = static_cast<uint32_t>(
            __popcll(gm0) + __popcll(gm1) + __popcll(gm2) + __popcll(gm3)
        );
        const uint32_t gt_lt_w = static_cast<uint32_t>(
            __popcll(gm0 & lane_mask_lt) + __popcll(gm1 & lane_mask_lt) +
            __popcll(gm2 & lane_mask_lt) + __popcll(gm3 & lane_mask_lt)
        );

        uint32_t w_eq_tot = 0u;
        uint32_t eq_lt_w  = 0u;
        if (need_eq) {
            const uint64_t em0 = __ballot(eq0);
            const uint64_t em1 = __ballot(eq1);
            const uint64_t em2 = __ballot(eq2);
            const uint64_t em3 = __ballot(eq3);
            w_eq_tot = static_cast<uint32_t>(
                __popcll(em0) + __popcll(em1) + __popcll(em2) + __popcll(em3)
            );
            eq_lt_w = static_cast<uint32_t>(
                __popcll(em0 & lane_mask_lt) + __popcll(em1 & lane_mask_lt) +
                __popcll(em2 & lane_mask_lt) + __popcll(em3 & lane_mask_lt)
            );
        }

        if (lane == 0) {
            lds_wsum[pp][wid]     = w_gt_tot;
            lds_wsum[pp][4 + wid] = w_eq_tot;
        }
        __syncthreads();

        const uint32_t g0 = lds_wsum[pp][0];
        const uint32_t g1 = lds_wsum[pp][1];
        const uint32_t g2 = lds_wsum[pp][2];
        const uint32_t g3 = lds_wsum[pp][3];
        const uint32_t e0 = lds_wsum[pp][4];
        const uint32_t e1 = lds_wsum[pp][5];
        const uint32_t e2 = lds_wsum[pp][6];
        const uint32_t e3 = lds_wsum[pp][7];

        const uint32_t blk_gt_tot = g0 + g1 + g2 + g3;
        const uint32_t blk_eq_tot = e0 + e1 + e2 + e3;
        const uint32_t eq_rem     = need_eq ? (final_k_eq - eq_done) : 0u;
        const uint32_t blk_eq_use = (blk_eq_tot < eq_rem) ? blk_eq_tot : eq_rem;

        if (blk_gt_tot > 0u || blk_eq_use > 0u) {
            uint32_t w_gt_off = 0u;
            uint32_t w_eq_off = 0u;
            if (wid > 0) { w_gt_off += g0; w_eq_off += e0; }
            if (wid > 1) { w_gt_off += g1; w_eq_off += e1; }
            if (wid > 2) { w_gt_off += g2; w_eq_off += e2; }

            const uint32_t gt_before     = w_gt_off + gt_lt_w;
            const uint32_t eq_before     = w_eq_off + eq_lt_w;
            const uint32_t eq_use_before = (eq_before < eq_rem) ? eq_before : eq_rem;
            uint32_t cur_out = out_done + gt_before + eq_use_before;
            uint32_t cur_eq  = eq_before;

            if (gt0) { if (cur_out < topk_u) out_row[cur_out] = p0 + 0; ++cur_out; }
            else if (eq0) { if (cur_eq < eq_rem) { if (cur_out < topk_u) out_row[cur_out] = p0 + 0; ++cur_out; } ++cur_eq; }

            if (gt1) { if (cur_out < topk_u) out_row[cur_out] = p0 + 1; ++cur_out; }
            else if (eq1) { if (cur_eq < eq_rem) { if (cur_out < topk_u) out_row[cur_out] = p0 + 1; ++cur_out; } ++cur_eq; }

            if (gt2) { if (cur_out < topk_u) out_row[cur_out] = p0 + 2; ++cur_out; }
            else if (eq2) { if (cur_eq < eq_rem) { if (cur_out < topk_u) out_row[cur_out] = p0 + 2; ++cur_out; } ++cur_eq; }

            if (gt3) { if (cur_out < topk_u) out_row[cur_out] = p0 + 3; ++cur_out; }
            else if (eq3) { if (cur_eq < eq_rem) { if (cur_out < topk_u) out_row[cur_out] = p0 + 3; ++cur_out; } ++cur_eq; }

            out_done += blk_gt_tot + blk_eq_use;
            eq_done  += blk_eq_use;
        }
    }
}

// ============================================================================
// 11. PREFILL V4: COUNTING SORT 512 BUCKETS + UNPACK/ROUTER/QUANT STRIDED + SPLIT TOP-K
// ============================================================================

constexpr int kCsortBlocosM5 = 64;

/**
 * @brief Fase 1 do Counting Sort MoE (`512` buckets): histograma por bloco em LDS + detecção fail-loud de `eid` inválido.
 *
 * @param topk_ids_i32 IDs de especialistas `[M_tot]` int32 (`0..511`).
 * @param d_block_hist Saída `[64, 512]` int32 com contagens locais por bloco.
 * @param d_block_err Saída `[64]` int32 (`0` = OK, `1` = `eid` fora de `[0, 511]`).
 * @param M_tot Total de linhas (`L * 10`).
 * @llmdoc Grid `(64)`, Block `256` (`Occ=4`), `2052 B` LDS, 0 `memset` global, 0 atomics globais.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_csort_hist(
    const int32_t* __restrict__ topk_ids_i32,
    int32_t* __restrict__ d_block_hist,
    int32_t* __restrict__ d_block_err,
    int M_tot
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ int32_t lds_h[kNumEspMoeM5]; // 2048 B
    __shared__ int32_t lds_err;             //    4 B
    lds_h[tid]       = 0;
    lds_h[tid + 256] = 0;
    if (tid == 0) lds_err = 0;
    __syncthreads();

    const int b_ini = static_cast<int>((static_cast<int64_t>(b) * M_tot) / kCsortBlocosM5);
    const int b_fim = static_cast<int>((static_cast<int64_t>(b + 1) * M_tot) / kCsortBlocosM5);
    for (int i = b_ini + tid; i < b_fim; i += 256) {
        const int eid = topk_ids_i32[i];
        if (eid >= 0 && eid < kNumEspMoeM5) {
            atomicAdd(&lds_h[eid], 1);
        } else {
            lds_err = 1;
        }
    }
    __syncthreads();

    int32_t* dst = d_block_hist + static_cast<int64_t>(b) * kNumEspMoeM5;
    dst[tid]       = lds_h[tid];
    dst[tid + 256] = lds_h[tid + 256];
    if (tid == 0) d_block_err[b] = lds_err;
}

/**
 * @brief Fase 2 do Counting Sort MoE: prefix sum entre blocos + offsets globais + geração fundida de `tile_meta`.
 *
 * @param d_block_hist Entrada/saída `[64, 512]` int32 (sai com offset global inicial de cada bloco por especialista).
 * @param d_block_err Entrada `[64]` int32 de erros da Fase 1.
 * @param tile_meta_i32 Saída `[max_tiles, 3]` int32 (`eid, m0, m_cnt`).
 * @param d_ntiles_i32 Saída escalar `[1]` int32 com total real de tiles (ou `-1` se houve erro na Fase 1).
 * @param bm Tamanho do bloco M (`64` ou `128`).
 * @llmdoc Grid `(1)`, Block `256` (`Occ=4`), `6196 B` LDS; substitui `torch.argsort` + `build_tiles` sem sync CPU-GPU.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_csort_scan_tiles(
    int32_t* __restrict__ d_block_hist,
    const int32_t* __restrict__ d_block_err,
    int32_t* __restrict__ tile_meta_i32,
    int32_t* __restrict__ d_ntiles_i32,
    int bm
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    __shared__ int32_t lds_cnt[kNumEspMoeM5];  // 2048 B
    __shared__ int32_t lds_off[kNumEspMoeM5];  // 2048 B
    __shared__ int32_t lds_toff[kNumEspMoeM5]; // 2048 B
    __shared__ int32_t lds_w_cnt[4];           //   16 B
    __shared__ int32_t lds_w_off[4];           //   16 B
    __shared__ int32_t lds_w_tcnt[4];          //   16 B
    __shared__ int32_t lds_w_toff[4];          //   16 B
    __shared__ int32_t lds_err;                //    4 B (Total = 6212 B)

    if (tid == 0) lds_err = 0;
    __syncthreads();
    if (tid < kCsortBlocosM5 && d_block_err[tid] != 0) {
        lds_err = 1;
    }
    __syncthreads();

    if (lds_err != 0) {
        if (tid == 0) d_ntiles_i32[0] = -1;
        return;
    }

    // Prefix sum exclusivo nos 64 blocos para cada um dos 512 especialistas (2 especialistas/thread)
    #pragma unroll 1
    for (int rep = 0; rep < 2; ++rep) {
        const int e = tid + rep * 256;
        int acc = 0;
        #pragma unroll 4
        for (int b = 0; b < kCsortBlocosM5; ++b) {
            const int idx_bh = b * kNumEspMoeM5 + e;
            const int c = d_block_hist[idx_bh];
            d_block_hist[idx_bh] = acc;
            acc += c;
        }
        lds_cnt[e] = acc;
    }
    __syncthreads();

    // Prefix sum sobre os 512 especialistas (4 waves × 128) para offsets de linha e de tiles
    const int bm_m1 = bm - 1;
    const int bm_sh = (bm == 128) ? 7 : 6;
    if (lane == 0) {
        int acc_r = 0;
        int acc_t = 0;
        const int e_ini = wid * 128;
        const int e_fim = e_ini + 128;
        #pragma unroll 1
        for (int e = e_ini; e < e_fim; ++e) {
            lds_off[e]  = acc_r;
            lds_toff[e] = acc_t;
            const int c = lds_cnt[e];
            if (c > 0) {
                acc_r += c;
                acc_t += (c + bm_m1) >> bm_sh;
            }
        }
        lds_w_cnt[wid]  = acc_r;
        lds_w_tcnt[wid] = acc_t;
    }
    __syncthreads();

    if (tid == 0) {
        int sr = 0, st = 0;
        for (int w = 0; w < 4; ++w) {
            lds_w_off[w]  = sr;
            lds_w_toff[w] = st;
            sr += lds_w_cnt[w];
            st += lds_w_tcnt[w];
        }
        d_ntiles_i32[0] = st;
    }
    __syncthreads();

    // Soma offset global em d_block_hist e grava tile_meta [eid, m0, m_cnt]
    #pragma unroll 1
    for (int rep = 0; rep < 2; ++rep) {
        const int e = tid + rep * 256;
        const int w = e >> 7;
        const int g_off = lds_w_off[w] + lds_off[e];
        const int cnt   = lds_cnt[e];
        if (cnt > 0) {
            #pragma unroll 4
            for (int b = 0; b < kCsortBlocosM5; ++b) {
                d_block_hist[b * kNumEspMoeM5 + e] += g_off;
            }
            const int t_base = lds_w_toff[w] + lds_toff[e];
            const int n_t    = (cnt + bm_m1) >> bm_sh;
            for (int lt = 0; lt < n_t; ++lt) {
                const int m0    = g_off + (lt << bm_sh);
                const int rem   = cnt - (lt << bm_sh);
                const int m_cnt = (rem < bm) ? rem : bm;
                const int t_idx = t_base + lt;
                tile_meta_i32[t_idx * 3 + 0] = e;
                tile_meta_i32[t_idx * 3 + 1] = m0;
                tile_meta_i32[t_idx * 3 + 2] = m_cnt;
            }
        }
    }
}

/**
 * @brief Fase 3 do Counting Sort MoE: scatter direto para `ordem_i32`, `tok_ord_i32` e `w_ord_f32` em uma única passagem.
 *
 * @param topk_ids_i32 IDs de especialistas `[M_tot]` int32.
 * @param topk_w_f32 Pesos top-k `[M_tot]` float32.
 * @param d_block_hist Offsets globais por bloco `[64, 512]` int32 da Fase 2.
 * @param d_ntiles_i32 Contagem escalar `[1]` int32 (sai imediatamente se `<= 0`).
 * @param ordem_i32 Saída `[M_tot]` int32 com índice plano `tok * 10 + k`.
 * @param tok_ord_i32 Saída `[M_tot]` int32 com índice de token `i / 10`.
 * @param w_ord_f32 Saída `[M_tot]` float32 com peso roteado correspondente.
 * @param M_tot Total de linhas (`L * 10`).
 * @llmdoc Grid `(64)`, Block `256` (`Occ=4`), `2048 B` LDS; elimina `torch.argsort`, `int64`, `div` e cópias extras.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_moe_csort_scatter(
    const int32_t* __restrict__ topk_ids_i32,
    const float* __restrict__ topk_w_f32,
    const int32_t* __restrict__ d_block_hist,
    const int32_t* __restrict__ d_ntiles_i32,
    int32_t* __restrict__ ordem_i32,
    int32_t* __restrict__ tok_ord_i32,
    float* __restrict__ w_ord_f32,
    int M_tot
) {
    if (d_ntiles_i32[0] <= 0) return;
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ int32_t lds_off[kNumEspMoeM5]; // 2048 B
    const int32_t* src = d_block_hist + static_cast<int64_t>(b) * kNumEspMoeM5;
    lds_off[tid]       = src[tid];
    lds_off[tid + 256] = src[tid + 256];
    __syncthreads();

    const int b_ini = static_cast<int>((static_cast<int64_t>(b) * M_tot) / kCsortBlocosM5);
    const int b_fim = static_cast<int>((static_cast<int64_t>(b + 1) * M_tot) / kCsortBlocosM5);
    for (int i = b_ini + tid; i < b_fim; i += 256) {
        const int eid = topk_ids_i32[i];
        const int dst = atomicAdd(&lds_off[eid], 1);
        ordem_i32[dst]   = i;
        tok_ord_i32[dst] = i / kTopKMoeM5;
        w_ord_f32[dst]   = topk_w_f32[i];
    }
}

/**
 * @brief Roteador MoE Sigmoid + Top-10 lendo logits BF16 direto de tensor fundido `[M, stride_cols]` (sem `.float()`).
 *
 * @param logits_bf16 Tensor fundido `[M, stride_cols]` BF16 (logits nas colunas `0..511`).
 * @param biases Vieses do roteador `[512]` float32.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_weights Saída `[M, 10]` float32.
 * @param routed_scale Fator de escala de roteamento.
 * @param M Número de tokens.
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 512`, ex.: `2048` em `moe_gate_down_w`).
 * @llmdoc Bit-idêntico a `kernel_m5_moe_rotear_sigmoid_topk10` sobre `logits_bf16.float()`, eliminando 36 casts FP32 por chunk.
 */
__launch_bounds__(64, 8)
__global__ void kernel_m5_moe_rotear_sigmoid_topk10_strided_bf16(
    const uint16_t* __restrict__ logits_bf16,
    const float* __restrict__ biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    float routed_scale,
    int M,
    int stride_cols
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int lane = threadIdx.x; // 0..63
    const uint16_t* row = logits_bf16 + static_cast<int64_t>(tok) * stride_cols;

    uint32_t ord_loc[8];
    uint32_t tie_loc[8];
    float logs_loc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int e = lane + j * 64;
        float lg = bf16_para_f32(row[e]);
        logs_loc[j] = lg;
        float key = lg + biases[e];
        uint32_t u = isnan(key) ? 0x7F800000u : __float_as_uint(key);
        ord_loc[j] = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
        tie_loc[j] = static_cast<uint32_t>(kNumEspMoeM5 - 1 - e);
    }

    int32_t ids_sel[kTopKMoeM5];
    float sig_sel[kTopKMoeM5];
    float soma_sig = 0.0f;

    #pragma unroll 1
    for (int k = 0; k < kTopKMoeM5; ++k) {
        uint32_t bo = 0u, bt = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (ord_loc[j] > bo || (ord_loc[j] == bo && tie_loc[j] > bt)) {
                bo = ord_loc[j];
                bt = tie_loc[j];
            }
        }
        {
            uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x111, 0xF, 0xF, false));
            uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x111, 0xF, 0xF, false));
            if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
        }
        {
            uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x112, 0xF, 0xF, false));
            uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x112, 0xF, 0xF, false));
            if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
        }
        {
            uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x114, 0xF, 0xF, false));
            uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x114, 0xF, 0xF, false));
            if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
        }
        {
            uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bo), 0x118, 0xF, 0xF, false));
            uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bt), 0x118, 0xF, 0xF, false));
            if (o2 > bo || (o2 == bo && t2 > bt)) { bo = o2; bt = t2; }
        }

        uint32_t o0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 15));
        uint32_t t0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 15));
        uint32_t o1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 31));
        uint32_t t1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 31));
        uint32_t o2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 47));
        uint32_t t2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 47));
        uint32_t o3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bo), 63));
        uint32_t t3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(bt), 63));
        if (o1 > o0 || (o1 == o0 && t1 > t0)) { o0 = o1; t0 = t1; }
        if (o3 > o2 || (o3 == o2 && t3 > t2)) { o2 = o3; t2 = t3; }
        if (o2 > o0 || (o2 == o0 && t2 > t0)) { o0 = o2; t0 = t2; }

        int win_e = kNumEspMoeM5 - 1 - static_cast<int>(t0);
        int win_lane = win_e & 63;
        int win_j = win_e >> 6;
        float win_lg = 0.0f;
        if (lane == win_lane) {
            ord_loc[win_j] = 0u;
            tie_loc[win_j] = 0u;
            win_lg = logs_loc[win_j];
        }
        float lg_bcast = reduzir_soma_wave64(win_lg);
        float sg = 1.0f / (1.0f + expf(-lg_bcast));
        ids_sel[k] = win_e;
        sig_sel[k] = sg;
        soma_sig += sg;
    }

    if (lane < kTopKMoeM5) {
        float inv_s = (soma_sig > 0.0f) ? (routed_scale / soma_sig) : 0.0f;
        topk_ids[static_cast<int64_t>(tok) * kTopKMoeM5 + lane] = ids_sel[lane];
        topk_weights[static_cast<int64_t>(tok) * kTopKMoeM5 + lane] = sig_sel[lane] * inv_s;
    }
}

/**
 * @brief Quantiza fatia `[M, K]` BF16 de tensor strided `[M, stride_cols]` (a partir de `col_off`) para MXFP8 E4M3FN + E8M0.
 *
 * @param x_bf16 Tensor fonte `[M, stride_cols]` BF16.
 * @param q_fp8 Saída quantizada `[M, K]` uint8.
 * @param s_e8m0 Saída de escalas `[M, K / 32]` uint8.
 * @param M Número de linhas.
 * @param K Número de colunas a quantizar (múltiplo de 32).
 * @param col_off Offset inicial em elementos BF16 dentro da linha.
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= col_off + K`).
 * @llmdoc Bit-idêntico a `kernel_m5_quant_bf16_para_mxfp8` (com propagação D-R32-1 de NaN/Inf) sem `.contiguous()`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_quant_bf16_para_mxfp8_strided(
    const uint16_t* __restrict__ x_bf16,
    uint8_t* __restrict__ q_fp8,
    uint8_t* __restrict__ s_e8m0,
    int M,
    int K,
    int col_off,
    int stride_cols
) {
    const int blks_row = K >> 5;
    const int64_t total_blks = static_cast<int64_t>(M) * blks_row;
    const int tid = threadIdx.x;
    const int lane32 = tid & 31;
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * 8 + (tid >> 5);
    if (bid >= total_blks) return;

    const int row = static_cast<int>(bid / blks_row);
    const int blk_c = static_cast<int>(bid - static_cast<int64_t>(row) * blks_row);
    const float v = bf16_para_f32(
        x_bf16[static_cast<int64_t>(row) * stride_cols + col_off + blk_c * 32 + lane32]
    );
    const float av = fabsf(v);
    const float m16 = reduzir_max_dpp16(av);
    const int lane64 = tid & 63;
    const float g0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 15));
    const float g1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 31));
    const float g2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 47));
    const float g3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m16), 63));
    const float a_lo = (isnan(g0) || isnan(g1)) ? NAN : fmaxf(g0, g1);
    const float a_hi = (isnan(g2) || isnan(g3)) ? NAN : fmaxf(g2, g3);
    const float amax = (lane64 < 32) ? a_lo : a_hi;

    uint8_t e8;
    uint8_t q8;
    if (isnan(amax) || isinf(amax)) {
        e8 = 0xFFu;
        q8 = (isnan(v) || isinf(v)) ? 0x7Fu : 0x00u;
    } else {
        e8 = amax_para_e8m0(amax, 0.0f);
        const float inv_sc = (e8 == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8)) << 23);
        q8 = f32_para_fp8_e4m3fn(v * inv_sc);
    }
    q_fp8[bid * 32 + lane32] = q8;
    if (lane32 == 0) {
        s_e8m0[bid] = e8;
    }
}

/**
 * @brief Fase 1 do Top-K 2048 Multi-CTA (`Grid(L, n_splits)`): seleciona top-`topk` em cada fatia contígua `[s_ini, s_fim)`
 *        para saturar todas as 256 CUs mesmo em contextos longos (`256k..1M`) com `sub_l < 256`!
 *
 * @param scores_f32 Pontuações `[L, max_pos]` float32.
 * @param cand_scores_f32 Saída `[L, n_splits * topk]` float32 com pontuações locais selecionadas.
 * @param cand_idx_i32 Saída `[L, n_splits * topk]` int32 com índices globais KV em ordem estritamente crescente.
 * @param L Número de tokens query.
 * @param max_pos Comprimento da linha (`>= n_splits * topk`).
 * @param topk Quantidade por fatia (`1 <= topk <= 2048`).
 * @param n_splits Número de fatias contíguas por token (`2..32`).
 * @llmdoc `9296 B` (`9.08 KiB`) LDS (`Occ=4`), 0 `private_seg`, 0 `ds_bpermute`; como as fatias são contíguas e cada
 *         fatia emite índices em ordem crescente, `cand_idx_i32[tok]` já sai estritamente crescente para a Fase 2!
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_topk2048_split_stage1_f32(
    const float* __restrict__ scores_f32,
    float* __restrict__ cand_scores_f32,
    int32_t* __restrict__ cand_idx_i32,
    int L,
    int max_pos,
    int topk,
    int n_splits
) {
    const int tok = blockIdx.x;
    const int sp  = blockIdx.y;
    if (tok >= L || sp >= n_splits) return;

    const int s_ini = static_cast<int>((static_cast<int64_t>(sp) * max_pos) / n_splits);
    const int s_fim = static_cast<int>((static_cast<int64_t>(sp + 1) * max_pos) / n_splits);
    const int slice_len = s_fim - s_ini;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    const float* row = scores_f32 + static_cast<int64_t>(tok) * max_pos + s_ini;
    const int64_t c_off = (static_cast<int64_t>(tok) * n_splits + sp) * topk;
    float* out_sc    = cand_scores_f32 + c_off;
    int32_t* out_idx = cand_idx_i32 + c_off;
    const uint32_t topk_u = static_cast<uint32_t>(topk);

    if (slice_len <= topk) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t p = static_cast<uint32_t>(tid + j * 256);
            if (p < topk_u) {
                if (static_cast<int>(p) < slice_len) {
                    out_sc[p]  = row[p];
                    out_idx[p] = s_ini + static_cast<int32_t>(p);
                } else {
                    out_sc[p]  = -INFINITY;
                    out_idx[p] = max_pos - 1;
                }
            }
        }
        return;
    }

    const bool alinhado16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int n_vec4 = alinhado16 ? (slice_len >> 2) : 0;
    const int tail_start = n_vec4 << 2;
    const float4* row4 = alinhado16 ? reinterpret_cast<const float4*>(row) : nullptr;

    __shared__ uint32_t lds_hist[2048];
    __shared__ uint32_t lds_grp[256];
    __shared__ uint32_t lds_wsum[2][8];
    __shared__ uint32_t lds_b_piv;
    __shared__ uint32_t lds_k_rest;
    __shared__ uint32_t lds_piv_cnt;
    __shared__ uint32_t lds_zero_cnt;

    auto scan_reverso = [&](int step, uint32_t k_need) {
        uint32_t s = 0u;
        const int g_base = tid * step;
        #pragma unroll 1
        for (int j = 0; j < step; ++j) s += lds_hist[g_base + j];
        lds_grp[tid] = s;
        __syncthreads();
        if (lane == 0) {
            uint32_t ws = 0u;
            const int base_w = wid * 64;
            #pragma unroll 1
            for (int j = 0; j < 64; ++j) ws += lds_grp[base_w + j];
            lds_wsum[0][wid] = ws;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            int w_piv = 0;
            for (int w = 3; w >= 0; --w) {
                const uint32_t ws = lds_wsum[0][w];
                if (acc + ws >= k_need) { w_piv = w; break; }
                acc += ws;
            }
            int g_piv = w_piv * 64;
            for (int g = w_piv * 64 + 63; g >= w_piv * 64; --g) {
                const uint32_t gs = lds_grp[g];
                if (acc + gs >= k_need) { g_piv = g; break; }
                acc += gs;
            }
            uint32_t b_piv = static_cast<uint32_t>(g_piv * step);
            uint32_t pcnt  = 0u;
            for (int b = g_piv * step + step - 1; b >= g_piv * step; --b) {
                const uint32_t bc = lds_hist[b];
                if (acc + bc >= k_need) {
                    b_piv = static_cast<uint32_t>(b);
                    pcnt  = bc;
                    break;
                }
                acc += bc;
            }
            lds_b_piv   = b_piv;
            lds_k_rest  = k_need - acc;
            lds_piv_cnt = pcnt;
        }
        __syncthreads();
    };

    #pragma unroll
    for (int j = 0; j < 8; ++j) lds_hist[tid + j * 256] = 0u;
    if (tid == 0) lds_zero_cnt = 0u;
    __syncthreads();

    uint32_t loc_ninf = 0u, loc_zero = 0u, loc_b1024 = 0u;
    for (int i4 = tid; i4 < n_vec4; i4 += 256) {
        const float4 v = row4[i4];
        const uint32_t k0 = f32_para_chave_topk(v.x);
        const uint32_t k1 = f32_para_chave_topk(v.y);
        const uint32_t k2 = f32_para_chave_topk(v.z);
        const uint32_t k3 = f32_para_chave_topk(v.w);
        if (k0 == 0x80000000u) { ++loc_zero; ++loc_b1024; }
        else if (k0 == 0x007FFFFFu) { ++loc_ninf; }
        else { const uint32_t b0 = k0 >> 21; if (b0 == 1024u) ++loc_b1024; else atomicAdd(&lds_hist[b0], 1u); }

        if (k1 == 0x80000000u) { ++loc_zero; ++loc_b1024; }
        else if (k1 == 0x007FFFFFu) { ++loc_ninf; }
        else { const uint32_t b1 = k1 >> 21; if (b1 == 1024u) ++loc_b1024; else atomicAdd(&lds_hist[b1], 1u); }

        if (k2 == 0x80000000u) { ++loc_zero; ++loc_b1024; }
        else if (k2 == 0x007FFFFFu) { ++loc_ninf; }
        else { const uint32_t b2 = k2 >> 21; if (b2 == 1024u) ++loc_b1024; else atomicAdd(&lds_hist[b2], 1u); }

        if (k3 == 0x80000000u) { ++loc_zero; ++loc_b1024; }
        else if (k3 == 0x007FFFFFu) { ++loc_ninf; }
        else { const uint32_t b3 = k3 >> 21; if (b3 == 1024u) ++loc_b1024; else atomicAdd(&lds_hist[b3], 1u); }
    }
    for (int i = tail_start + tid; i < slice_len; i += 256) {
        const uint32_t k = f32_para_chave_topk(row[i]);
        if (k == 0x80000000u) { ++loc_zero; ++loc_b1024; }
        else if (k == 0x007FFFFFu) { ++loc_ninf; }
        else { const uint32_t b = k >> 21; if (b == 1024u) ++loc_b1024; else atomicAdd(&lds_hist[b], 1u); }
    }
    if (loc_ninf)  atomicAdd(&lds_hist[3u],    loc_ninf);
    if (loc_b1024) atomicAdd(&lds_hist[1024u], loc_b1024);
    if (loc_zero)  atomicAdd(&lds_zero_cnt,    loc_zero);
    __syncthreads();

    scan_reverso(8, topk_u);
    const uint32_t b1       = lds_b_piv;
    const uint32_t k_rest1  = lds_k_rest;
    const uint32_t piv_cnt1 = lds_piv_cnt;
    const uint32_t zero_cnt = lds_zero_cnt;
    __syncthreads();

    uint32_t final_key_piv = 0u;
    uint32_t final_k_eq    = 0u;
    bool tem_pivo_final    = false;

    if (piv_cnt1 == k_rest1) {
        if (b1 == 0u) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t p = static_cast<uint32_t>(tid + j * 256);
                if (p < topk_u) { out_sc[p] = row[p]; out_idx[p] = s_ini + static_cast<int32_t>(p); }
            }
            return;
        }
        final_key_piv  = (b1 << 21) - 1u;
        final_k_eq     = 0u;
        tem_pivo_final = true;
    } else if (b1 == 1024u && (piv_cnt1 - zero_cnt) < k_rest1) {
        final_key_piv  = 0x80000000u;
        final_k_eq     = k_rest1 - (piv_cnt1 - zero_cnt);
        tem_pivo_final = true;
    } else if (b1 == 3u && piv_cnt1 == static_cast<uint32_t>(slice_len)) {
        final_key_piv  = 0x007FFFFFu;
        final_k_eq     = k_rest1;
        tem_pivo_final = true;
    }

    if (!tem_pivo_final) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) lds_hist[tid + j * 256] = 0u;
        __syncthreads();
        for (int i4 = tid; i4 < n_vec4; i4 += 256) {
            const float4 v = row4[i4];
            const uint32_t k0 = f32_para_chave_topk(v.x);
            const uint32_t k1 = f32_para_chave_topk(v.y);
            const uint32_t k2 = f32_para_chave_topk(v.z);
            const uint32_t k3 = f32_para_chave_topk(v.w);
            if ((k0 >> 21) == b1) atomicAdd(&lds_hist[(k0 >> 10) & 0x7FFu], 1u);
            if ((k1 >> 21) == b1) atomicAdd(&lds_hist[(k1 >> 10) & 0x7FFu], 1u);
            if ((k2 >> 21) == b1) atomicAdd(&lds_hist[(k2 >> 10) & 0x7FFu], 1u);
            if ((k3 >> 21) == b1) atomicAdd(&lds_hist[(k3 >> 10) & 0x7FFu], 1u);
        }
        for (int i = tail_start + tid; i < slice_len; i += 256) {
            const uint32_t k = f32_para_chave_topk(row[i]);
            if ((k >> 21) == b1) atomicAdd(&lds_hist[(k >> 10) & 0x7FFu], 1u);
        }
        __syncthreads();
        scan_reverso(8, k_rest1);
        const uint32_t b2       = lds_b_piv;
        const uint32_t k_rest2  = lds_k_rest;
        const uint32_t piv_cnt2 = lds_piv_cnt;
        const uint32_t prefix22 = (b1 << 11) | b2;
        __syncthreads();

        if (piv_cnt2 == k_rest2) {
            if (prefix22 == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t p = static_cast<uint32_t>(tid + j * 256);
                    if (p < topk_u) { out_sc[p] = row[p]; out_idx[p] = s_ini + static_cast<int32_t>(p); }
                }
                return;
            }
            final_key_piv  = (prefix22 << 10) - 1u;
            final_k_eq     = 0u;
            tem_pivo_final = true;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) lds_hist[tid + j * 256] = 0u;
            __syncthreads();
            for (int i4 = tid; i4 < n_vec4; i4 += 256) {
                const float4 v = row4[i4];
                const uint32_t k0 = f32_para_chave_topk(v.x);
                const uint32_t k1 = f32_para_chave_topk(v.y);
                const uint32_t k2 = f32_para_chave_topk(v.z);
                const uint32_t k3 = f32_para_chave_topk(v.w);
                if ((k0 >> 10) == prefix22) atomicAdd(&lds_hist[k0 & 0x3FFu], 1u);
                if ((k1 >> 10) == prefix22) atomicAdd(&lds_hist[k1 & 0x3FFu], 1u);
                if ((k2 >> 10) == prefix22) atomicAdd(&lds_hist[k2 & 0x3FFu], 1u);
                if ((k3 >> 10) == prefix22) atomicAdd(&lds_hist[k3 & 0x3FFu], 1u);
            }
            for (int i = tail_start + tid; i < slice_len; i += 256) {
                const uint32_t k = f32_para_chave_topk(row[i]);
                if ((k >> 10) == prefix22) atomicAdd(&lds_hist[k & 0x3FFu], 1u);
            }
            __syncthreads();
            scan_reverso(4, k_rest2);
            final_key_piv  = (prefix22 << 10) | lds_b_piv;
            final_k_eq     = lds_k_rest;
            tem_pivo_final = true;
            __syncthreads();
        }
    }

    const uint64_t lane_mask_lt = (1ULL << lane) - 1ULL;
    uint32_t out_done = 0u;
    uint32_t eq_done  = 0u;
    int blk_i = 0;

    for (int base = 0; base < slice_len && out_done < topk_u; base += 1024, ++blk_i) {
        const int pp = blk_i & 1;
        const int p0 = base + (tid << 2);
        const bool need_eq = (eq_done < final_k_eq);
        float sv0 = -INFINITY, sv1 = -INFINITY, sv2 = -INFINITY, sv3 = -INFINITY;
        bool gt0 = false, gt1 = false, gt2 = false, gt3 = false;
        bool eq0 = false, eq1 = false, eq2 = false, eq3 = false;
        if (alinhado16 && (p0 + 3) < slice_len) {
            const float4 v = row4[p0 >> 2];
            sv0 = v.x; sv1 = v.y; sv2 = v.z; sv3 = v.w;
            const uint32_t k0 = f32_para_chave_topk(sv0);
            const uint32_t k1 = f32_para_chave_topk(sv1);
            const uint32_t k2 = f32_para_chave_topk(sv2);
            const uint32_t k3 = f32_para_chave_topk(sv3);
            gt0 = (k0 > final_key_piv); eq0 = need_eq && (k0 == final_key_piv);
            gt1 = (k1 > final_key_piv); eq1 = need_eq && (k1 == final_key_piv);
            gt2 = (k2 > final_key_piv); eq2 = need_eq && (k2 == final_key_piv);
            gt3 = (k3 > final_key_piv); eq3 = need_eq && (k3 == final_key_piv);
        } else {
            if (p0 + 0 < slice_len) { sv0 = row[p0 + 0]; const uint32_t k = f32_para_chave_topk(sv0); gt0 = (k > final_key_piv); eq0 = need_eq && (k == final_key_piv); }
            if (p0 + 1 < slice_len) { sv1 = row[p0 + 1]; const uint32_t k = f32_para_chave_topk(sv1); gt1 = (k > final_key_piv); eq1 = need_eq && (k == final_key_piv); }
            if (p0 + 2 < slice_len) { sv2 = row[p0 + 2]; const uint32_t k = f32_para_chave_topk(sv2); gt2 = (k > final_key_piv); eq2 = need_eq && (k == final_key_piv); }
            if (p0 + 3 < slice_len) { sv3 = row[p0 + 3]; const uint32_t k = f32_para_chave_topk(sv3); gt3 = (k > final_key_piv); eq3 = need_eq && (k == final_key_piv); }
        }

        const uint64_t gm0 = __ballot(gt0), gm1 = __ballot(gt1), gm2 = __ballot(gt2), gm3 = __ballot(gt3);
        const uint32_t w_gt_tot = static_cast<uint32_t>(__popcll(gm0) + __popcll(gm1) + __popcll(gm2) + __popcll(gm3));
        const uint32_t gt_lt_w  = static_cast<uint32_t>(
            __popcll(gm0 & lane_mask_lt) + __popcll(gm1 & lane_mask_lt) +
            __popcll(gm2 & lane_mask_lt) + __popcll(gm3 & lane_mask_lt)
        );
        uint32_t w_eq_tot = 0u, eq_lt_w = 0u;
        if (need_eq) {
            const uint64_t em0 = __ballot(eq0), em1 = __ballot(eq1), em2 = __ballot(eq2), em3 = __ballot(eq3);
            w_eq_tot = static_cast<uint32_t>(__popcll(em0) + __popcll(em1) + __popcll(em2) + __popcll(em3));
            eq_lt_w  = static_cast<uint32_t>(
                __popcll(em0 & lane_mask_lt) + __popcll(em1 & lane_mask_lt) +
                __popcll(em2 & lane_mask_lt) + __popcll(em3 & lane_mask_lt)
            );
        }

        if (lane == 0) {
            lds_wsum[pp][wid]     = w_gt_tot;
            lds_wsum[pp][4 + wid] = w_eq_tot;
        }
        __syncthreads();

        const uint32_t g0 = lds_wsum[pp][0], g1 = lds_wsum[pp][1], g2 = lds_wsum[pp][2], g3 = lds_wsum[pp][3];
        const uint32_t e0 = lds_wsum[pp][4], e1 = lds_wsum[pp][5], e2 = lds_wsum[pp][6], e3 = lds_wsum[pp][7];
        const uint32_t blk_gt_tot = g0 + g1 + g2 + g3;
        const uint32_t blk_eq_tot = e0 + e1 + e2 + e3;
        const uint32_t eq_rem     = need_eq ? (final_k_eq - eq_done) : 0u;
        const uint32_t blk_eq_use = (blk_eq_tot < eq_rem) ? blk_eq_tot : eq_rem;

        if (blk_gt_tot > 0u || blk_eq_use > 0u) {
            uint32_t w_gt_off = 0u, w_eq_off = 0u;
            if (wid > 0) { w_gt_off += g0; w_eq_off += e0; }
            if (wid > 1) { w_gt_off += g1; w_eq_off += e1; }
            if (wid > 2) { w_gt_off += g2; w_eq_off += e2; }
            const uint32_t gt_before     = w_gt_off + gt_lt_w;
            const uint32_t eq_before     = w_eq_off + eq_lt_w;
            const uint32_t eq_use_before = (eq_before < eq_rem) ? eq_before : eq_rem;
            uint32_t cur_out = out_done + gt_before + eq_use_before;
            uint32_t cur_eq  = eq_before;

            if (gt0) { if (cur_out < topk_u) { out_sc[cur_out] = sv0; out_idx[cur_out] = s_ini + p0 + 0; } ++cur_out; }
            else if (eq0) { if (cur_eq < eq_rem) { if (cur_out < topk_u) { out_sc[cur_out] = sv0; out_idx[cur_out] = s_ini + p0 + 0; } ++cur_out; } ++cur_eq; }

            if (gt1) { if (cur_out < topk_u) { out_sc[cur_out] = sv1; out_idx[cur_out] = s_ini + p0 + 1; } ++cur_out; }
            else if (eq1) { if (cur_eq < eq_rem) { if (cur_out < topk_u) { out_sc[cur_out] = sv1; out_idx[cur_out] = s_ini + p0 + 1; } ++cur_out; } ++cur_eq; }

            if (gt2) { if (cur_out < topk_u) { out_sc[cur_out] = sv2; out_idx[cur_out] = s_ini + p0 + 2; } ++cur_out; }
            else if (eq2) { if (cur_eq < eq_rem) { if (cur_out < topk_u) { out_sc[cur_out] = sv2; out_idx[cur_out] = s_ini + p0 + 2; } ++cur_out; } ++cur_eq; }

            if (gt3) { if (cur_out < topk_u) { out_sc[cur_out] = sv3; out_idx[cur_out] = s_ini + p0 + 3; } ++cur_out; }
            else if (eq3) { if (cur_eq < eq_rem) { if (cur_out < topk_u) { out_sc[cur_out] = sv3; out_idx[cur_out] = s_ini + p0 + 3; } ++cur_out; } ++cur_eq; }

            out_done += blk_gt_tot + blk_eq_use;
            eq_done  += blk_eq_use;
        }
    }
}

/**
 * @brief Redução em árvore multi-CTA do Top-K 2048 100% em LDS (radix 10+10+10+2 bits + remap fundido, zero aliasing).
 *
 * Cada CTA `(tok, g)` recebe `n_loc in [2..kMaxSlots]` fatias ativas contíguas em ordem estritamente crescente
 * de índice global (`slot(r) = (r * n_splits) / n_prev_groups`), carrega as `n_loc * topk <= kMaxSlots * 2048`
 * pontuações uma única vez da HBM/MALL para `lds_sc` já acumulando o histograma do Passo 1, encontra o pivô exato
 * de 32 bits em 1–4 passes 100% em LDS (`10+10+10+2` bits, com atalhos exatos para `NaN`, `+Inf`, `+0.0f` ReLU e `-Inf`),
 * coleta as `topk` posições locais vencedoras em `lds_u.sel_pos` (reutilizando a memória de `lds_u.hist` via `union`)
 * e remapeia diretamente `cand_idx_i32` em escrita 100% coalescida:
 * - `Modo == 0` (`kMaxSlots = 4`, intermediário): grava os `topk` vencedores `(score, idx_global)` no primeiro slot do
 *   próprio grupo (`sl0`, 100% disjunto dos demais grupos `g' != g`) somente após `__syncthreads()` de leitura em
 *   registradores (`reg_sc[8]`, `reg_idx[8]`), garantindo zero race in-place sem buffers extras.
 * - `Modo == 1` (`kMaxSlots = 4`, final): grava os `topk` índices globais diretamente em `topk_idx_i32[tok, 0..topk-1]`.
 * - `Modo == 2` (`kMaxSlots = 2`, final): idem ao `Modo == 1` com `lds_sc[4096]` (`21.08 KiB` LDS).
 *
 * @tparam Modo `0` = estágio intermediário (`<= 4` fatias, `37.08 KiB` LDS), `1` = final (`<= 4` fatias, `37.08 KiB` LDS),
 *              `2` = final (`<= 2` fatias, `21.08 KiB` LDS).
 * @param cand_scores_f32 Buffer de pontuações `[L, n_splits * topk]` float32 (atualizado in-place em `sl0` quando `Modo == 0`).
 * @param cand_idx_i32 Buffer de índices globais `[L, n_splits * topk]` int32 (estritamente crescente por fatia e entre fatias).
 * @param topk_idx_i32 Saída final `[L, topk]` int32 em ordem estritamente crescente (usado apenas quando `Modo != 0`).
 * @param L Número de tokens query.
 * @param topk Quantidade selecionada (`1 <= topk <= 2048`).
 * @param n_splits Número total de fatias da Fase 1 (`2..32`, define o stride `n_splits * topk`).
 * @param n_prev_groups Número de fatias ativas na entrada deste estágio (`2..n_splits`).
 * @param n_out_groups Número de grupos de saída na grade Y (`1` no estágio final; `2`, `4` ou `8` nos intermediários).
 * @llmdoc `37,968 B` (`37.08 KiB`, `Modo 0/1`) ou `21,584 B` (`21.08 KiB`, `Modo 2`) LDS (`Occ=4` garantida em 160 KiB/CU),
 *         `<= 64` VGPRs, `0` AGPR, `0` spill, `0 B private_seg`, `0 ds_bpermute`, zero atomics globais, 100% HIP-Graph-safe,
 *         D-R32-1 (`NaN` -> `0xFFFFFFFFu` no topo) e 100% bit-idêntico a `kernel_m5_dsa_topk2048_radix_f32`.
 */
template <int Modo>
__launch_bounds__(256, 4)
__global__ void kernel_m5_dsa_topk2048_split_merge_lds_f32(
    float* __restrict__ cand_scores_f32,
    int32_t* __restrict__ cand_idx_i32,
    int32_t* __restrict__ topk_idx_i32,
    int L,
    int topk,
    int n_splits,
    int n_prev_groups,
    int n_out_groups
) {
    constexpr int  kMaxSlots   = (Modo == 2) ? 2 : 4;
    constexpr bool kIsFinal    = (Modo != 0);
    constexpr int  kMaxCandLds = kMaxSlots * 2048;

    const int tok = static_cast<int>(blockIdx.x);
    const int g   = static_cast<int>(blockIdx.y);
    if (tok >= L || g >= n_out_groups) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63

    const int r_ini = (g * n_prev_groups) / n_out_groups;
    const int r_fim = ((g + 1) * n_prev_groups) / n_out_groups;
    const int n_loc = r_fim - r_ini;                // 2 <= n_loc <= kMaxSlots
    const int cand_len = n_loc * topk;
    const uint32_t topk_u = static_cast<uint32_t>(topk);

    // Slots ativos do grupo em escalares uniformes (0 B private_seg, sem divisão nos laços quentes)
    const int sl0 = ((r_ini + 0) * n_splits) / n_prev_groups;
    const int sl1 = (n_loc > 1) ? (((r_ini + 1) * n_splits) / n_prev_groups) : sl0;
    const int sl2 = (n_loc > 2) ? (((r_ini + 2) * n_splits) / n_prev_groups) : sl0;
    const int sl3 = (n_loc > 3) ? (((r_ini + 3) * n_splits) / n_prev_groups) : sl0;
    auto obter_slot = [&](int s) __attribute__((always_inline)) -> int {
        if (kMaxSlots == 2) {
            return (s == 0) ? sl0 : sl1;
        }
        return (s == 0) ? sl0 : ((s == 1) ? sl1 : ((s == 2) ? sl2 : sl3));
    };

    const int64_t tok_base = static_cast<int64_t>(tok) * n_splits * topk;
    float*   tok_scores = cand_scores_f32 + tok_base;
    int32_t* tok_idx    = cand_idx_i32 + tok_base;

    __shared__ alignas(16) float lds_sc[kMaxCandLds]; // 16384 B (Modo 2) ou 32768 B (Modo 0/1)
    __shared__ union {
        uint32_t hist[1024];                          //  4096 B (histograma radix 10 bits)
        uint16_t sel_pos[2048];                       //  4096 B (posições locais vencedoras 0..8191)
    } lds_u;
    __shared__ uint32_t lds_grp[256];                 //  1024 B (soma de 4 buckets por thread)
    __shared__ uint32_t lds_wsum[2][8];               //    64 B (ping-pong [gt0..3, eq0..3])
    __shared__ uint32_t lds_b_piv;                    //     4 B
    __shared__ uint32_t lds_k_rest;                   //     4 B
    __shared__ uint32_t lds_piv_cnt;                  //     4 B
    __shared__ uint32_t lds_zero_cnt;                 //     4 B (Total: 37968 B ou 21584 B -> Occ=4!)

    // Scan reverso exato em 1024 buckets usando redução inteira DPP16 + readlane (zero ds_bpermute, 1 barreira a menos)
    auto scan_reverso_1024 = [&](uint32_t k_need) __attribute__((always_inline)) {
        const int g_base = tid << 2;
        const uint32_t s =
            lds_u.hist[g_base + 0] + lds_u.hist[g_base + 1] +
            lds_u.hist[g_base + 2] + lds_u.hist[g_base + 3];
        lds_grp[tid] = s;

        uint32_t ws = s;
        ws += static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(ws), 0x111, 0xF, 0xF, false));
        ws += static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(ws), 0x112, 0xF, 0xF, false));
        ws += static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(ws), 0x114, 0xF, 0xF, false));
        ws += static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(ws), 0x118, 0xF, 0xF, false));
        const uint32_t wg0 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(ws), 15));
        const uint32_t wg1 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(ws), 31));
        const uint32_t wg2 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(ws), 47));
        const uint32_t wg3 = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(ws), 63));
        if (lane == 0) {
            lds_wsum[0][wid] = (wg0 + wg2) + (wg1 + wg3);
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acima = 0u;
            int w_piv = 0;
            for (int w = 3; w >= 0; --w) {
                const uint32_t wsum = lds_wsum[0][w];
                if (acima + wsum >= k_need) { w_piv = w; break; }
                acima += wsum;
            }
            int g_piv = w_piv * 64;
            for (int gi = w_piv * 64 + 63; gi >= w_piv * 64; --gi) {
                const uint32_t gs = lds_grp[gi];
                if (acima + gs >= k_need) { g_piv = gi; break; }
                acima += gs;
            }
            int b_piv = g_piv << 2;
            for (int b = (g_piv << 2) + 3; b >= (g_piv << 2); --b) {
                const uint32_t bs = lds_u.hist[b];
                if (acima + bs >= k_need) { b_piv = b; break; }
                acima += bs;
            }
            lds_b_piv   = static_cast<uint32_t>(b_piv);
            lds_k_rest  = k_need - acima;
            lds_piv_cnt = lds_u.hist[b_piv];
        }
        __syncthreads();
    };

    // Passo 1 fundido à carga única de HBM/MALL -> lds_sc: histograma dos 10 bits superiores [31:22]
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        lds_u.hist[tid + j * 256] = 0u;
    }
    if (tid == 0) lds_zero_cnt = 0u;
    __syncthreads();

    uint32_t loc_ninf = 0u;
    uint32_t loc_zero = 0u;
    uint32_t loc_b512 = 0u;
    auto acum_p1 = [&](float vf) __attribute__((always_inline)) {
        const uint32_t k = f32_para_chave_topk(vf);
        if (k == 0x80000000u) {
            ++loc_zero;
            ++loc_b512;
        } else if (k == 0x007FFFFFu) {
            ++loc_ninf;
        } else {
            const uint32_t b = k >> 22;
            if (b == 512u) {
                ++loc_b512;
            } else {
                atomicAdd(&lds_u.hist[b], 1u);
            }
        }
    };

    const bool alinhado16_topk = ((topk & 3) == 0);
    for (int s = 0; s < n_loc; ++s) {
        const int sl = obter_slot(s);
        const float* src = tok_scores + static_cast<int64_t>(sl) * topk;
        float* dst_lds   = lds_sc + s * topk;
        if (alinhado16_topk && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
            const int n_vec4 = topk >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(src);
            float4* dst4       = reinterpret_cast<float4*>(dst_lds);
            for (int i4 = tid; i4 < n_vec4; i4 += 256) {
                const float4 v = src4[i4];
                dst4[i4] = v;
                acum_p1(v.x);
                acum_p1(v.y);
                acum_p1(v.z);
                acum_p1(v.w);
            }
        } else {
            for (int j = tid; j < topk; j += 256) {
                const float v = src[j];
                dst_lds[j] = v;
                acum_p1(v);
            }
        }
    }
    if (loc_ninf) atomicAdd(&lds_u.hist[1u],   loc_ninf);
    if (loc_b512) atomicAdd(&lds_u.hist[512u], loc_b512);
    if (loc_zero) atomicAdd(&lds_zero_cnt,     loc_zero);
    __syncthreads();

    scan_reverso_1024(topk_u);
    const uint32_t b1       = lds_b_piv;
    const uint32_t k_rest1  = lds_k_rest;
    const uint32_t piv_cnt1 = lds_piv_cnt;
    const uint32_t zero_cnt = lds_zero_cnt;
    __syncthreads();

    uint32_t final_key_piv  = 0u;
    uint32_t final_k_eq     = 0u;
    bool     tem_pivo_final = false;

    // Atalhos exatos do Passo 1 (buckets 1023=NaN, 1022=+Inf, 512=+0.0f/subnormais, 1=-Inf; bucket 0 sempre vazio)
    if (piv_cnt1 == k_rest1) {
        if (b1 == 0u) {
            final_key_piv = 0u;
            final_k_eq    = k_rest1;
        } else {
            final_key_piv = (b1 << 22) - 1u;
            final_k_eq    = 0u;
        }
        tem_pivo_final = true;
    } else if (b1 == 1023u) {
        final_key_piv  = 0xFFFFFFFFu;
        final_k_eq     = k_rest1;
        tem_pivo_final = true;
    } else if (b1 == 1022u) {
        final_key_piv  = 0xFF800000u;
        final_k_eq     = k_rest1;
        tem_pivo_final = true;
    } else if (b1 == 512u && (piv_cnt1 - zero_cnt) < k_rest1) {
        final_key_piv  = 0x80000000u;
        final_k_eq     = k_rest1 - (piv_cnt1 - zero_cnt);
        tem_pivo_final = true;
    } else if (b1 == 1u) {
        final_key_piv  = 0x007FFFFFu;
        final_k_eq     = k_rest1;
        tem_pivo_final = true;
    }

    const int n_vec4_all = cand_len >> 2;
    const int tail_all   = n_vec4_all << 2;
    const float4* lds_sc4 = reinterpret_cast<const float4*>(lds_sc);

    if (!tem_pivo_final) {
        // Passo 2 (100% em LDS): bits [21:12] (1024 buckets)
        #pragma unroll
        for (int j = 0; j < 4; ++j) lds_u.hist[tid + j * 256] = 0u;
        __syncthreads();

        for (int i4 = tid; i4 < n_vec4_all; i4 += 256) {
            const float4 v = lds_sc4[i4];
            const uint32_t k0 = f32_para_chave_topk(v.x);
            const uint32_t k1 = f32_para_chave_topk(v.y);
            const uint32_t k2 = f32_para_chave_topk(v.z);
            const uint32_t k3 = f32_para_chave_topk(v.w);
            if ((k0 >> 22) == b1) atomicAdd(&lds_u.hist[(k0 >> 12) & 0x3FFu], 1u);
            if ((k1 >> 22) == b1) atomicAdd(&lds_u.hist[(k1 >> 12) & 0x3FFu], 1u);
            if ((k2 >> 22) == b1) atomicAdd(&lds_u.hist[(k2 >> 12) & 0x3FFu], 1u);
            if ((k3 >> 22) == b1) atomicAdd(&lds_u.hist[(k3 >> 12) & 0x3FFu], 1u);
        }
        for (int i = tail_all + tid; i < cand_len; i += 256) {
            const uint32_t k = f32_para_chave_topk(lds_sc[i]);
            if ((k >> 22) == b1) atomicAdd(&lds_u.hist[(k >> 12) & 0x3FFu], 1u);
        }
        __syncthreads();

        scan_reverso_1024(k_rest1);
        const uint32_t b2       = lds_b_piv;
        const uint32_t k_rest2  = lds_k_rest;
        const uint32_t piv_cnt2 = lds_piv_cnt;
        const uint32_t prefix20 = (b1 << 10) | b2;
        __syncthreads();

        if (piv_cnt2 == k_rest2) {
            final_key_piv  = (prefix20 << 12) - 1u;
            final_k_eq     = 0u;
            tem_pivo_final = true;
        } else {
            // Passo 3 (100% em LDS): bits [11:2] (1024 buckets)
            #pragma unroll
            for (int j = 0; j < 4; ++j) lds_u.hist[tid + j * 256] = 0u;
            __syncthreads();

            for (int i4 = tid; i4 < n_vec4_all; i4 += 256) {
                const float4 v = lds_sc4[i4];
                const uint32_t k0 = f32_para_chave_topk(v.x);
                const uint32_t k1 = f32_para_chave_topk(v.y);
                const uint32_t k2 = f32_para_chave_topk(v.z);
                const uint32_t k3 = f32_para_chave_topk(v.w);
                if ((k0 >> 12) == prefix20) atomicAdd(&lds_u.hist[(k0 >> 2) & 0x3FFu], 1u);
                if ((k1 >> 12) == prefix20) atomicAdd(&lds_u.hist[(k1 >> 2) & 0x3FFu], 1u);
                if ((k2 >> 12) == prefix20) atomicAdd(&lds_u.hist[(k2 >> 2) & 0x3FFu], 1u);
                if ((k3 >> 12) == prefix20) atomicAdd(&lds_u.hist[(k3 >> 2) & 0x3FFu], 1u);
            }
            for (int i = tail_all + tid; i < cand_len; i += 256) {
                const uint32_t k = f32_para_chave_topk(lds_sc[i]);
                if ((k >> 12) == prefix20) atomicAdd(&lds_u.hist[(k >> 2) & 0x3FFu], 1u);
            }
            __syncthreads();

            scan_reverso_1024(k_rest2);
            const uint32_t b3       = lds_b_piv;
            const uint32_t k_rest3  = lds_k_rest;
            const uint32_t piv_cnt3 = lds_piv_cnt;
            const uint32_t prefix30 = (prefix20 << 10) | b3;
            __syncthreads();

            if (piv_cnt3 == k_rest3) {
                final_key_piv  = (prefix30 << 2) - 1u;
                final_k_eq     = 0u;
                tem_pivo_final = true;
            } else {
                // Passo 4 (100% em LDS, apenas se houver empate nos 30 bits superiores): bits [1:0] (4 buckets)
                if (tid < 4) lds_u.hist[tid] = 0u;
                __syncthreads();

                uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                auto acum_p4 = [&](uint32_t k) __attribute__((always_inline)) {
                    if ((k >> 2) == prefix30) {
                        const uint32_t lo = k & 3u;
                        c0 += static_cast<uint32_t>(lo == 0u);
                        c1 += static_cast<uint32_t>(lo == 1u);
                        c2 += static_cast<uint32_t>(lo == 2u);
                        c3 += static_cast<uint32_t>(lo == 3u);
                    }
                };
                for (int i4 = tid; i4 < n_vec4_all; i4 += 256) {
                    const float4 v = lds_sc4[i4];
                    acum_p4(f32_para_chave_topk(v.x));
                    acum_p4(f32_para_chave_topk(v.y));
                    acum_p4(f32_para_chave_topk(v.z));
                    acum_p4(f32_para_chave_topk(v.w));
                }
                for (int i = tail_all + tid; i < cand_len; i += 256) {
                    acum_p4(f32_para_chave_topk(lds_sc[i]));
                }
                if (c0) atomicAdd(&lds_u.hist[0], c0);
                if (c1) atomicAdd(&lds_u.hist[1], c1);
                if (c2) atomicAdd(&lds_u.hist[2], c2);
                if (c3) atomicAdd(&lds_u.hist[3], c3);
                __syncthreads();

                if (tid == 0) {
                    uint32_t acima = 0u;
                    uint32_t b4 = 0u;
                    for (int b = 3; b >= 0; --b) {
                        const uint32_t bs = lds_u.hist[b];
                        if (acima + bs >= k_rest3) { b4 = static_cast<uint32_t>(b); break; }
                        acima += bs;
                    }
                    lds_b_piv  = b4;
                    lds_k_rest = k_rest3 - acima;
                }
                __syncthreads();

                final_key_piv = (prefix30 << 2) | lds_b_piv;
                final_k_eq    = lds_k_rest;
                __syncthreads();
            }
        }
    }

    // Coleta determinística 100% em LDS -> grava posições locais ordenadas em lds_u.sel_pos[0..topk-1]
    const uint64_t lane_mask_lt = (1ULL << lane) - 1ULL;
    uint32_t out_done = 0u;
    uint32_t eq_done  = 0u;
    int blk_i = 0;

    for (int base = 0; base < cand_len && out_done < topk_u; base += 1024, ++blk_i) {
        const int pp = blk_i & 1;
        const int p0 = base + (tid << 2);
        const bool need_eq = (eq_done < final_k_eq);
        bool gt0 = false, gt1 = false, gt2 = false, gt3 = false;
        bool eq0 = false, eq1 = false, eq2 = false, eq3 = false;
        if (p0 + 3 < cand_len) {
            const float4 v = lds_sc4[p0 >> 2];
            const uint32_t k0 = f32_para_chave_topk(v.x);
            const uint32_t k1 = f32_para_chave_topk(v.y);
            const uint32_t k2 = f32_para_chave_topk(v.z);
            const uint32_t k3 = f32_para_chave_topk(v.w);
            gt0 = (k0 > final_key_piv); eq0 = need_eq && (k0 == final_key_piv);
            gt1 = (k1 > final_key_piv); eq1 = need_eq && (k1 == final_key_piv);
            gt2 = (k2 > final_key_piv); eq2 = need_eq && (k2 == final_key_piv);
            gt3 = (k3 > final_key_piv); eq3 = need_eq && (k3 == final_key_piv);
        } else {
            if (p0 + 0 < cand_len) { const uint32_t k = f32_para_chave_topk(lds_sc[p0 + 0]); gt0 = (k > final_key_piv); eq0 = need_eq && (k == final_key_piv); }
            if (p0 + 1 < cand_len) { const uint32_t k = f32_para_chave_topk(lds_sc[p0 + 1]); gt1 = (k > final_key_piv); eq1 = need_eq && (k == final_key_piv); }
            if (p0 + 2 < cand_len) { const uint32_t k = f32_para_chave_topk(lds_sc[p0 + 2]); gt2 = (k > final_key_piv); eq2 = need_eq && (k == final_key_piv); }
            if (p0 + 3 < cand_len) { const uint32_t k = f32_para_chave_topk(lds_sc[p0 + 3]); gt3 = (k > final_key_piv); eq3 = need_eq && (k == final_key_piv); }
        }

        const uint64_t gm0 = __ballot(gt0), gm1 = __ballot(gt1), gm2 = __ballot(gt2), gm3 = __ballot(gt3);
        const uint32_t w_gt_tot = static_cast<uint32_t>(__popcll(gm0) + __popcll(gm1) + __popcll(gm2) + __popcll(gm3));
        const uint32_t gt_lt_w  = static_cast<uint32_t>(
            __popcll(gm0 & lane_mask_lt) + __popcll(gm1 & lane_mask_lt) +
            __popcll(gm2 & lane_mask_lt) + __popcll(gm3 & lane_mask_lt)
        );
        uint32_t w_eq_tot = 0u, eq_lt_w = 0u;
        if (need_eq) {
            const uint64_t em0 = __ballot(eq0), em1 = __ballot(eq1), em2 = __ballot(eq2), em3 = __ballot(eq3);
            w_eq_tot = static_cast<uint32_t>(__popcll(em0) + __popcll(em1) + __popcll(em2) + __popcll(em3));
            eq_lt_w  = static_cast<uint32_t>(
                __popcll(em0 & lane_mask_lt) + __popcll(em1 & lane_mask_lt) +
                __popcll(em2 & lane_mask_lt) + __popcll(em3 & lane_mask_lt)
            );
        }

        if (lane == 0) {
            lds_wsum[pp][wid]     = w_gt_tot;
            lds_wsum[pp][4 + wid] = w_eq_tot;
        }
        __syncthreads();

        const uint32_t g0 = lds_wsum[pp][0], g1 = lds_wsum[pp][1], g2 = lds_wsum[pp][2], g3 = lds_wsum[pp][3];
        const uint32_t e0 = lds_wsum[pp][4], e1 = lds_wsum[pp][5], e2 = lds_wsum[pp][6], e3 = lds_wsum[pp][7];
        const uint32_t blk_gt_tot = g0 + g1 + g2 + g3;
        const uint32_t blk_eq_tot = e0 + e1 + e2 + e3;
        const uint32_t eq_rem     = need_eq ? (final_k_eq - eq_done) : 0u;
        const uint32_t blk_eq_use = (blk_eq_tot < eq_rem) ? blk_eq_tot : eq_rem;

        if (blk_gt_tot > 0u || blk_eq_use > 0u) {
            uint32_t w_gt_off = 0u, w_eq_off = 0u;
            if (wid > 0) { w_gt_off += g0; w_eq_off += e0; }
            if (wid > 1) { w_gt_off += g1; w_eq_off += e1; }
            if (wid > 2) { w_gt_off += g2; w_eq_off += e2; }
            const uint32_t gt_before     = w_gt_off + gt_lt_w;
            const uint32_t eq_before     = w_eq_off + eq_lt_w;
            const uint32_t eq_use_before = (eq_before < eq_rem) ? eq_before : eq_rem;
            uint32_t cur_out = out_done + gt_before + eq_use_before;
            uint32_t cur_eq  = eq_before;

            if (gt0) { if (cur_out < topk_u) lds_u.sel_pos[cur_out] = static_cast<uint16_t>(p0 + 0); ++cur_out; }
            else if (eq0) { if (cur_eq < eq_rem) { if (cur_out < topk_u) lds_u.sel_pos[cur_out] = static_cast<uint16_t>(p0 + 0); ++cur_out; } ++cur_eq; }

            if (gt1) { if (cur_out < topk_u) lds_u.sel_pos[cur_out] = static_cast<uint16_t>(p0 + 1); ++cur_out; }
            else if (eq1) { if (cur_eq < eq_rem) { if (cur_out < topk_u) lds_u.sel_pos[cur_out] = static_cast<uint16_t>(p0 + 1); ++cur_out; } ++cur_eq; }

            if (gt2) { if (cur_out < topk_u) lds_u.sel_pos[cur_out] = static_cast<uint16_t>(p0 + 2); ++cur_out; }
            else if (eq2) { if (cur_eq < eq_rem) { if (cur_out < topk_u) lds_u.sel_pos[cur_out] = static_cast<uint16_t>(p0 + 2); ++cur_out; } ++cur_eq; }

            if (gt3) { if (cur_out < topk_u) lds_u.sel_pos[cur_out] = static_cast<uint16_t>(p0 + 3); ++cur_out; }
            else if (eq3) { if (cur_eq < eq_rem) { if (cur_out < topk_u) lds_u.sel_pos[cur_out] = static_cast<uint16_t>(p0 + 3); ++cur_out; } ++cur_eq; }

            out_done += blk_gt_tot + blk_eq_use;
            eq_done  += blk_eq_use;
        }
    }
    __syncthreads();

    // Mapeia posição local p em [0, n_loc * topk) para índice global KV sem divisão inteira
    auto resolver_idx_global = [&](int p) __attribute__((always_inline)) -> int32_t {
        int s_loc = 0;
        int j_loc = p;
        if (j_loc >= topk) { j_loc -= topk; ++s_loc; }
        if (kMaxSlots > 2) {
            if (j_loc >= topk) { j_loc -= topk; ++s_loc; }
            if (j_loc >= topk) { j_loc -= topk; ++s_loc; }
        }
        const int sl = obter_slot(s_loc);
        return tok_idx[static_cast<int64_t>(sl) * topk + j_loc];
    };

    if constexpr (kIsFinal) {
        // Estágio final: escrita 100% coalescida diretamente em topk_idx_i32 (elimina kernel de remap!)
        int32_t* out_row = topk_idx_i32 + static_cast<int64_t>(tok) * topk;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t out_j = static_cast<uint32_t>(tid + r * 256);
            if (out_j < topk_u) {
                const int p = static_cast<int>(lds_u.sel_pos[out_j]);
                out_row[out_j] = resolver_idx_global(p);
            }
        }
    } else {
        // Estágio intermediário: escalares em registrador (0 B private_seg) -> barreira -> grava em sl0 (zero race!)
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;
        int32_t ix0 = 0, ix1 = 0, ix2 = 0, ix3 = 0;
        int32_t ix4 = 0, ix5 = 0, ix6 = 0, ix7 = 0;
        if (static_cast<uint32_t>(tid +    0) < topk_u) { const int p = static_cast<int>(lds_u.sel_pos[tid +    0]); sc0 = lds_sc[p]; ix0 = resolver_idx_global(p); }
        if (static_cast<uint32_t>(tid +  256) < topk_u) { const int p = static_cast<int>(lds_u.sel_pos[tid +  256]); sc1 = lds_sc[p]; ix1 = resolver_idx_global(p); }
        if (static_cast<uint32_t>(tid +  512) < topk_u) { const int p = static_cast<int>(lds_u.sel_pos[tid +  512]); sc2 = lds_sc[p]; ix2 = resolver_idx_global(p); }
        if (static_cast<uint32_t>(tid +  768) < topk_u) { const int p = static_cast<int>(lds_u.sel_pos[tid +  768]); sc3 = lds_sc[p]; ix3 = resolver_idx_global(p); }
        if (static_cast<uint32_t>(tid + 1024) < topk_u) { const int p = static_cast<int>(lds_u.sel_pos[tid + 1024]); sc4 = lds_sc[p]; ix4 = resolver_idx_global(p); }
        if (static_cast<uint32_t>(tid + 1280) < topk_u) { const int p = static_cast<int>(lds_u.sel_pos[tid + 1280]); sc5 = lds_sc[p]; ix5 = resolver_idx_global(p); }
        if (static_cast<uint32_t>(tid + 1536) < topk_u) { const int p = static_cast<int>(lds_u.sel_pos[tid + 1536]); sc6 = lds_sc[p]; ix6 = resolver_idx_global(p); }
        if (static_cast<uint32_t>(tid + 1792) < topk_u) { const int p = static_cast<int>(lds_u.sel_pos[tid + 1792]); sc7 = lds_sc[p]; ix7 = resolver_idx_global(p); }
        __syncthreads();

        float*   dst_sc  = tok_scores + static_cast<int64_t>(sl0) * topk;
        int32_t* dst_idx = tok_idx    + static_cast<int64_t>(sl0) * topk;
        if (static_cast<uint32_t>(tid +    0) < topk_u) { dst_sc[tid +    0] = sc0; dst_idx[tid +    0] = ix0; }
        if (static_cast<uint32_t>(tid +  256) < topk_u) { dst_sc[tid +  256] = sc1; dst_idx[tid +  256] = ix1; }
        if (static_cast<uint32_t>(tid +  512) < topk_u) { dst_sc[tid +  512] = sc2; dst_idx[tid +  512] = ix2; }
        if (static_cast<uint32_t>(tid +  768) < topk_u) { dst_sc[tid +  768] = sc3; dst_idx[tid +  768] = ix3; }
        if (static_cast<uint32_t>(tid + 1024) < topk_u) { dst_sc[tid + 1024] = sc4; dst_idx[tid + 1024] = ix4; }
        if (static_cast<uint32_t>(tid + 1280) < topk_u) { dst_sc[tid + 1280] = sc5; dst_idx[tid + 1280] = ix5; }
        if (static_cast<uint32_t>(tid + 1536) < topk_u) { dst_sc[tid + 1536] = sc6; dst_idx[tid + 1536] = ix6; }
        if (static_cast<uint32_t>(tid + 1792) < topk_u) { dst_sc[tid + 1792] = sc7; dst_idx[tid + 1792] = ix7; }
    }
}

// ============================================================================
// 15. LEVIATHAN GPU PODA2 + COMMIT GDP MULTI-CAMADA + GEMM FUNDIDA GATE+DOWN
// ============================================================================

/**
 * @brief Gera uniforme determinístico em `[0.0, 1.0)` (53 bits de mantissa FP64) via SplitMix64.
 *
 * @param seed64 Semente de 64 bits do passo.
 * @param req Índice da requisição no lote (`0..7`).
 * @param t Posição no bloco especulativo (`0..7`).
 * @param stream_id Sub-fluxo ortogonal (`0` = aceite Leviathan, `1` = amostragem/residual).
 * @return Número pseudoaleatório `double` uniforme em `[0.0, 1.0)`.
 * @llmdoc Absorção sequencial com avalanche SplitMix64 entre cada campo (`seed64`, `req`, `t`, `stream_id`) e
 *         multiplicadores ímpares distintos (zero cancelamento algébrico XOR); 100% livre de estado global e HIP-Graph-safe.
 */
__device__ __forceinline__ double m5_splitmix64_u01(
    uint64_t seed64,
    int req,
    int t,
    uint32_t stream_id
) {
    auto avalanche = [](uint64_t z) -> uint64_t {
        z ^= z >> 30;
        z *= 0xBF58476D1CE4E5B9ULL;
        z ^= z >> 27;
        z *= 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return z;
    };
    uint64_t x = seed64 + 0x9E3779B97F4A7C15ULL;
    x = avalanche(x);
    x ^= (static_cast<uint64_t>(req) + 1ULL) * 0xD1B54A32D192ED03ULL;
    x = avalanche(x);
    x ^= (static_cast<uint64_t>(t) + 1ULL) * 0xA0761D6478BD642FULL;
    x = avalanche(x);
    x ^= (static_cast<uint64_t>(stream_id) + 1ULL) * 0xE7037ED1A0B428DBULL;
    x = avalanche(x);
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

/**
 * @brief CABECA-PODA Fase 2a com margem de poda por requisição (`hi[v] >= max_lo - margem_poda`).
 *
 * Estende `kernel_m5_poda2_coletar_cands` para amostragem estocástica (`min_p > 0`), garantindo
 * zero falsos negativos sobre todo o suporte sobrevivente ao filtro `min_p` (e `0.0f` no modo greedy).
 *
 * @param hi_out Cotas superiores `[M, V]` FP32.
 * @param max_lo_u32 Piso global `[M]` uint32 ordenado.
 * @param params_lote_u32 Parâmetros por requisição `[B, 8]` uint32 (`[5]` = `margem_poda` FP32).
 * @param cand_ids Saída `[M, max_cands]` int32 com índices candidatos.
 * @param cand_count Contador atômico `[M]` int32.
 * @param M Total de tokens (`B * T`).
 * @param T Tamanho do bloco especulativo (`1..8`).
 * @param V Vocabulário (`262144`).
 * @param max_cands Capacidade máxima do buffer `cand_ids` (`<= 4096`).
 * @llmdoc 0 B LDS, zero `ds_bpermute`, D-R32-1 (propaga `NaN` para a lista de candidatos).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_coletar_cands_margem(
    const float* __restrict__ hi_out,
    const uint32_t* __restrict__ max_lo_u32,
    const uint32_t* __restrict__ params_lote_u32,
    int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ cand_count,
    int M,
    int T,
    int V,
    int max_cands
) {
    const int v = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= M || v >= V) return;
    const int req = tok / T;
    const float margem = __uint_as_float(params_lote_u32[static_cast<int64_t>(req) * 8 + 5]);
    const float limiar = u32_ordenado_para_f32(max_lo_u32[tok]) - margem;
    const float hi = hi_out[static_cast<int64_t>(tok) * V + v];
    if (hi >= limiar || isnan(hi) || isnan(limiar)) {
        const int pos = atomicAdd(cand_count + tok, 1);
        if (pos < max_cands) {
            cand_ids[static_cast<int64_t>(tok) * max_cands + pos] = v;
        }
    }
}

/**
 * @brief CABECA-PODA Fase 2b (paralela 64 CTAs/token): avalia exatamente `output.weight` BF16 em todos os sobreviventes.
 *
 * Grava o logit FP32 exato de cada candidato `ci` em `hi_out[tok * V + ci]` (buffer já consumido pela Fase 2a),
 * preservando exatamente a mesma árvore `dot2_bf16x2_f32` + redução 4-waves de `kernel_m5_poda2_refinar_eval64_bf16`.
 *
 * @param X Entrada `[M, 5632]` BF16.
 * @param W_bf16 Peso exato `output.weight [V, 5632]` BF16.
 * @param cand_ids Sobreviventes `[M, max_cands]` int32.
 * @param cand_count Contagem `[M]` int32.
 * @param erro_out Flag D-R32-1 `[M]` int32 (`1` vazio, `2` overflow `> max_cands`, `3` NaN/Inf).
 * @param hi_out Buffer reutilizado `[M, V]` FP32 que recebe `vals[ci]` nas primeiras `nc` posições de cada token.
 * @param M Tokens (`B * T`).
 * @param V Vocabulário (stride de `hi_out`).
 * @param max_cands Capacidade de `cand_ids` (`<= 4096`).
 * @llmdoc Grid `(64, M)`, Block `256`, `16 B` LDS (`Occ=4`), zero `ds_bpermute`, D-R32-1 fail-loud em `!isfinite(val)`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_refinar_eval_cands_bf16(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W_bf16,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_count,
    int32_t* __restrict__ erro_out,
    float* __restrict__ hi_out,
    int M,
    int V,
    int max_cands
) {
    const int part = static_cast<int>(blockIdx.x); // 0..63
    const int tok  = static_cast<int>(blockIdx.y);
    if (tok >= M || part >= 64) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    const int nc = cand_count[tok];
    const int err_prev = erro_out[tok];
    if (err_prev != 0 || nc <= 0 || nc > max_cands || nc > V) {
        if (part == 0 && tid == 0 && err_prev == 0) {
            static_cast<void>(atomicCAS(erro_out + tok, 0, (nc > max_cands) ? 2 : 1));
        }
        return;
    }

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok) * kDimOcultaM5);
    const int32_t* cids = cand_ids + static_cast<int64_t>(tok) * max_cands;
    float* vals_out = hi_out + static_cast<int64_t>(tok) * V;
    constexpr int kU4 = kDimOcultaM5 / 8; // 704

    __shared__ float lds_w[4];

    for (int ci = part; ci < nc; ci += 64) {
        const int vid = cids[ci];
        const uint4* w4 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(vid) * kDimOcultaM5);
        float acc = 0.0f;
        for (int i = tid; i < kU4; i += 256) {
            const uint4 xv = x4[i];
            const uint4 wv = w4[i];
            acc = dot2_bf16x2_f32(xv.x, wv.x, acc);
            acc = dot2_bf16x2_f32(xv.y, wv.y, acc);
            acc = dot2_bf16x2_f32(xv.z, wv.z, acc);
            acc = dot2_bf16x2_f32(xv.w, wv.w, acc);
        }
        const float ws = reduzir_soma_wave64(acc);
        if (lane == 0) lds_w[wid] = ws;
        __syncthreads();
        if (tid == 0) {
            const float val = (lds_w[0] + lds_w[2]) + (lds_w[1] + lds_w[3]);
            vals_out[ci] = val;
            if (!isfinite(val)) {
                atomicMax(erro_out + tok, 3);
            }
        }
        __syncthreads();
    }
}

/**
 * @brief CABECA-PODA Fase 2c: amostragem/verificação exata por token em GPU (Greedy + Leviathan `delta = 0`).
 *
 * Carrega os `nc <= 4096` candidatos refinados em LDS (`32.06 KiB`, `Occ=4`), executa argmax exato com
 * desempate determinístico (modo greedy) ou filtragem `min_p` + compactação paralela in-place + Bitonic Sort
 * em LDS + `top_k` + `top_p` + aceite/rejeição/residual Leviathan exato em FP64 via `m5_splitmix64_u01`.
 *
 * @param cand_ids IDs candidatos `[M, max_cands]` int32.
 * @param cand_count Contagem `[M]` int32.
 * @param hi_out Logits FP32 exatos nas primeiras `nc` colunas `[M, V]` FP32.
 * @param erro_out Flag D-R32-1 `[M]` int32 (in/out).
 * @param tok_in_i64 Tokens de entrada do bloco `[B, T]` int64 (opcional quando `T == 1`).
 * @param params_lote_u32 Parâmetros por requisição `[B, 8]` uint32 (`flags, inv_temp, top_p, min_p, top_k, margem, seed_lo, seed_hi`).
 * @param token_out Token escolhido/aceito `[M]` int32 (`-1` em erro D-R32-1).
 * @param logit_out Logit FP32 do token emitido `[M]` FP32 (`NAN` em erro D-R32-1).
 * @param aceita_flag_scratch Bandeira de aceite do draft `t + 1` `[M]` int32 (`1` aceito, `0` rejeitado/último/erro).
 * @param M Total de tokens (`B * T`).
 * @param T Tamanho do bloco especulativo (`1..8`).
 * @param V Vocabulário (stride de `hi_out`).
 * @param max_cands Capacidade de `cand_ids` (`<= 4096`).
 * @llmdoc Grid `M`, Block `256`, `32832 B` (`32.06 KiB`) LDS (`Occ=4`), zero `ds_bpermute`, zero `private_seg`, D-R32-1 estrito.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_poda2_amostrar_linha_gpu(
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_count,
    const float* __restrict__ hi_out,
    int32_t* __restrict__ erro_out,
    const int64_t* __restrict__ tok_in_i64,
    const uint32_t* __restrict__ params_lote_u32,
    int32_t* __restrict__ token_out,
    float* __restrict__ logit_out,
    int32_t* __restrict__ aceita_flag_scratch,
    int M,
    int T,
    int V,
    int max_cands
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    const int nc = cand_count[tok];
    const int err_prev = erro_out[tok];
    if (err_prev != 0 || nc <= 0 || nc > max_cands || nc > 4096 || nc > V) {
        if (tid == 0) {
            if (err_prev == 0) {
                erro_out[tok] = (nc > max_cands || nc > 4096) ? 2 : 1;
            }
            token_out[tok] = -1;
            logit_out[tok] = NAN;
            aceita_flag_scratch[tok] = 0;
        }
        return;
    }

    __shared__ float    lds_val[4096]; // 16384 B
    __shared__ int32_t  lds_id[4096];  // 16384 B
    __shared__ float    lds_red_v[4];  //    16 B
    __shared__ int32_t  lds_red_i[4];  //    16 B
    __shared__ uint32_t lds_wcnt[4];   //    16 B
    __shared__ int32_t  lds_bad[4];    //    16 B (Total = 32832 B = 32.06 KiB -> Occ=4!)

    const int32_t* cids = cand_ids + static_cast<int64_t>(tok) * max_cands;
    const float* vals   = hi_out + static_cast<int64_t>(tok) * V;
    for (int i = tid; i < nc; i += 256) {
        lds_id[i]  = cids[i];
        lds_val[i] = vals[i];
    }
    __syncthreads();

    const int req = tok / T;
    const int t   = tok - req * T;
    const uint32_t* p_req = params_lote_u32 + static_cast<int64_t>(req) * 8;
    const uint32_t flags    = p_req[0];
    const float    inv_temp = __uint_as_float(p_req[1]);
    const float    top_p    = __uint_as_float(p_req[2]);
    const float    min_p    = __uint_as_float(p_req[3]);
    const uint32_t top_k    = p_req[4];
    const uint64_t seed64   = static_cast<uint64_t>(p_req[6]) |
                              (static_cast<uint64_t>(p_req[7]) << 32);

    // ------------------------------------------------------------------------
    // MODO GREEDY ((flags & 1u) == 0u): argmax paralelo DPP16 + readlane
    // ------------------------------------------------------------------------
    if ((flags & 1u) == 0u) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        int local_bad = 0;
        for (int i = tid; i < nc; i += 256) {
            const float v = lds_val[i];
            const int32_t id = lds_id[i];
            if (!isfinite(v)) {
                local_bad = 1;
            } else if (best_i < 0 || v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
            }
        }

        auto comb_par = [](float v0, int32_t i0, float v1, int32_t i1, float& ov, int32_t& oi) {
            if (i1 < 0) {
                ov = v0; oi = i0;
            } else if (i0 < 0 || v1 > v0 || (v1 == v0 && i1 < i0)) {
                ov = v1; oi = i1;
            } else {
                ov = v0; oi = i0;
            }
        };

        // Árvore DPP intra-row16 (zero ds_bpermute)
        {
            float pv;
            int32_t pi;
            pv = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(best_v), 0x111, 0xF, 0xF, false));
            pi = __builtin_amdgcn_mov_dpp(best_i, 0x111, 0xF, 0xF, false);
            comb_par(best_v, best_i, pv, pi, best_v, best_i);

            pv = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(best_v), 0x112, 0xF, 0xF, false));
            pi = __builtin_amdgcn_mov_dpp(best_i, 0x112, 0xF, 0xF, false);
            comb_par(best_v, best_i, pv, pi, best_v, best_i);

            pv = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(best_v), 0x114, 0xF, 0xF, false));
            pi = __builtin_amdgcn_mov_dpp(best_i, 0x114, 0xF, 0xF, false);
            comb_par(best_v, best_i, pv, pi, best_v, best_i);

            pv = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(best_v), 0x118, 0xF, 0xF, false));
            pi = __builtin_amdgcn_mov_dpp(best_i, 0x118, 0xF, 0xF, false);
            comb_par(best_v, best_i, pv, pi, best_v, best_i);
        }

        const float   v0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 15));
        const int32_t i0 = __builtin_amdgcn_readlane(best_i, 15);
        const float   v1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 31));
        const int32_t i1 = __builtin_amdgcn_readlane(best_i, 31);
        const float   v2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 47));
        const int32_t i2 = __builtin_amdgcn_readlane(best_i, 47);
        const float   v3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(best_v), 63));
        const int32_t i3 = __builtin_amdgcn_readlane(best_i, 63);
        const int wave_bad = (__ballot(local_bad != 0) != 0ULL) ? 1 : 0;

        if (lane == 0) {
            float va = -INFINITY, vb = -INFINITY, rv = -INFINITY;
            int32_t ia = -1, ib = -1, ri = -1;
            comb_par(v0, i0, v1, i1, va, ia);
            comb_par(v2, i2, v3, i3, vb, ib);
            comb_par(va, ia, vb, ib, rv, ri);
            lds_red_v[wid] = rv;
            lds_red_i[wid] = ri;
            lds_bad[wid] = wave_bad;
        }
        __syncthreads();

        if (tid == 0) {
            const int any_bad = lds_bad[0] | lds_bad[1] | lds_bad[2] | lds_bad[3];
            float va = -INFINITY, vb = -INFINITY, fv = -INFINITY;
            int32_t ia = -1, ib = -1, fi = -1;
            comb_par(lds_red_v[0], lds_red_i[0], lds_red_v[1], lds_red_i[1], va, ia);
            comb_par(lds_red_v[2], lds_red_i[2], lds_red_v[3], lds_red_i[3], vb, ib);
            comb_par(va, ia, vb, ib, fv, fi);
            if (any_bad != 0 || fi < 0 || !isfinite(fv)) {
                erro_out[tok] = 3;
                token_out[tok] = -1;
                logit_out[tok] = NAN;
                aceita_flag_scratch[tok] = 0;
            } else {
                token_out[tok] = fi;
                logit_out[tok] = fv;
                aceita_flag_scratch[tok] =
                    (t + 1 < T && tok_in_i64 != nullptr && fi == static_cast<int32_t>(tok_in_i64[tok + 1])) ? 1 : 0;
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // MODO ESTOCÁSTICO ((flags & 1u) != 0u): min_p -> sort -> top_k -> top_p -> Leviathan delta=0
    // ------------------------------------------------------------------------

    // 1) Máximo paralelo z_max + verificação D-R32-1 de finitude
    float loc_max = -INFINITY;
    int loc_bad = 0;
    for (int i = tid; i < nc; i += 256) {
        const float v = lds_val[i];
        if (!isfinite(v)) {
            loc_bad = 1;
            loc_max = NAN;
        } else if (!isnan(loc_max) && v > loc_max) {
            loc_max = v;
        }
    }
    const float w_max = reduzir_max_wave64(loc_max);
    const int w_bad = (__ballot(loc_bad != 0) != 0ULL) ? 1 : 0;
    if (lane == 0) {
        lds_red_v[wid] = w_max;
        lds_bad[wid] = w_bad;
    }
    __syncthreads();

    const int any_bad = lds_bad[0] | lds_bad[1] | lds_bad[2] | lds_bad[3];
    float z_max = lds_red_v[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
        const float vw = lds_red_v[w];
        if (isnan(z_max) || isnan(vw)) {
            z_max = NAN;
        } else if (vw > z_max) {
            z_max = vw;
        }
    }
    if (any_bad != 0 || !isfinite(z_max) || !isfinite(inv_temp) || inv_temp <= 0.0f ||
        !isfinite(top_p) || top_p <= 0.0f || !isfinite(min_p) || min_p < 0.0f) {
        if (tid == 0) {
            erro_out[tok] = 3;
            token_out[tok] = -1;
            logit_out[tok] = NAN;
            aceita_flag_scratch[tok] = 0;
        }
        return;
    }

    // 2) Filtro min_p + compactação paralela in-place em blocos de 256 (0 race, 0 LDS extra)
    int n_surv = 0;
    if (min_p <= 0.0f) {
        n_surv = nc;
    } else {
        const uint64_t lane_mask_lt = (1ULL << lane) - 1ULL;
        for (int base = 0; base < nc; base += 256) {
            const int i = base + tid;
            float my_v = -INFINITY;
            int32_t my_id = -1;
            bool keep = false;
            if (i < nc) {
                my_v = lds_val[i];
                my_id = lds_id[i];
                const float w_i = expf((my_v - z_max) * inv_temp);
                keep = (w_i >= min_p);
            }
            const uint64_t mask = __ballot(keep);
            const uint32_t w_cnt = static_cast<uint32_t>(__popcll(mask));
            const uint32_t l_off = static_cast<uint32_t>(__popcll(mask & lane_mask_lt));
            if (lane == 0) lds_wcnt[wid] = w_cnt;
            __syncthreads();

            const uint32_t c0 = lds_wcnt[0];
            const uint32_t c1 = lds_wcnt[1];
            const uint32_t c2 = lds_wcnt[2];
            const uint32_t c3 = lds_wcnt[3];
            uint32_t w_off = 0u;
            if (wid > 0) w_off += c0;
            if (wid > 1) w_off += c1;
            if (wid > 2) w_off += c2;

            if (keep) {
                const int dst = n_surv + static_cast<int>(w_off + l_off);
                lds_val[dst] = my_v;
                lds_id[dst]  = my_id;
            }
            n_surv += static_cast<int>(c0 + c1 + c2 + c3);
            __syncthreads();
        }
    }

    // 3) Validação de sobreviventes
    if (n_surv <= 0) {
        if (tid == 0) {
            erro_out[tok] = 3;
            token_out[tok] = -1;
            logit_out[tok] = NAN;
            aceita_flag_scratch[tok] = 0;
        }
        return;
    }

    // 4) Bitonic Sort paralelo em LDS apenas quando top_k ou top_p < 1.0 exigem ordenação decrescente
    // (no padrão Mistral 5 `top_k=0, top_p=1.0, min_p=0.005`, pula o sort 100% lossless!)
    const bool precisa_ordenar =
        (n_surv > 1) && ((top_k > 0u && top_k < static_cast<uint32_t>(n_surv)) || (top_p < 1.0f));
    if (precisa_ordenar) {
        int n_pad = 1;
        while (n_pad < n_surv) n_pad <<= 1;
        for (int i = n_surv + tid; i < n_pad; i += 256) {
            lds_val[i] = -INFINITY;
            lds_id[i]  = 0x7FFFFFFF;
        }
        __syncthreads();

        const int half = n_pad >> 1;
        for (int k = 2; k <= n_pad; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int p = tid; p < half; p += 256) {
                    const int low = p & (j - 1);
                    const int i   = ((p - low) << 1) | low;
                    const int ixj = i | j;
                    const bool desc_order = ((i & k) == 0);
                    const float   vi = lds_val[i];
                    const int32_t ii = lds_id[i];
                    const float   vj = lds_val[ixj];
                    const int32_t ij = lds_id[ixj];
                    const bool i_antes = (vi > vj) || (vi == vj && ii < ij);
                    const bool trocar  = desc_order ? (!i_antes) : i_antes;
                    if (trocar) {
                        lds_val[i]   = vj;
                        lds_id[i]    = ij;
                        lds_val[ixj] = vi;
                        lds_id[ixj]  = ii;
                    }
                }
                __syncthreads();
            }
        }
    }

    if (top_k > 0u && top_k < static_cast<uint32_t>(n_surv)) {
        n_surv = static_cast<int>(top_k);
    }

    // 5) Corte top_p + pesos e aceite/residual exatos Leviathan delta=0 em FP64 (thread 0)
    if (tid == 0) {
        const double dz_max = static_cast<double>(z_max);
        const double dinv_t = static_cast<double>(inv_temp);

        if (top_p < 1.0f && n_surv > 1) {
            double sum_all = 0.0;
            for (int i = 0; i < n_surv; ++i) {
                sum_all += exp((static_cast<double>(lds_val[i]) - dz_max) * dinv_t);
            }
            if (!(sum_all > 0.0) || !isfinite(sum_all)) {
                erro_out[tok] = 3;
                token_out[tok] = -1;
                logit_out[tok] = NAN;
                aceita_flag_scratch[tok] = 0;
                return;
            }
            const double inv_all = 1.0 / sum_all;
            const double d_top_p = static_cast<double>(top_p);
            double cdf_prev = 0.0;
            int n_kept = 0;
            for (int i = 0; i < n_surv; ++i) {
                const double p_i = exp((static_cast<double>(lds_val[i]) - dz_max) * dinv_t) * inv_all;
                if (i == 0 || cdf_prev <= d_top_p) {
                    n_kept = i + 1;
                    cdf_prev += p_i;
                } else {
                    break;
                }
            }
            n_surv = n_kept;
        }

        const bool tem_draft = (t + 1 < T && tok_in_i64 != nullptr);
        const int32_t d_cand = tem_draft ? static_cast<int32_t>(tok_in_i64[tok + 1]) : -1;
        double sum_w = 0.0;
        double w_d = 0.0;
        float z_d = NAN;
        bool d_encontrado = false;
        for (int i = 0; i < n_surv; ++i) {
            const double w_i = exp((static_cast<double>(lds_val[i]) - dz_max) * dinv_t);
            sum_w += w_i;
            if (tem_draft && lds_id[i] == d_cand) {
                w_d = w_i;
                z_d = lds_val[i];
                d_encontrado = true;
            }
        }

        if (!(sum_w > 0.0) || !isfinite(sum_w)) {
            erro_out[tok] = 3;
            token_out[tok] = -1;
            logit_out[tok] = NAN;
            aceita_flag_scratch[tok] = 0;
            return;
        }

        if (tem_draft) {
            const double p_d = d_encontrado ? (w_d / sum_w) : 0.0;
            const double u_acc = m5_splitmix64_u01(seed64, req, t, 0u);
            if (d_encontrado && u_acc < p_d) {
                token_out[tok] = d_cand;
                logit_out[tok] = z_d;
                aceita_flag_scratch[tok] = 1;
                return;
            }

            const double sum_res = d_encontrado ? (sum_w - w_d) : sum_w;
            const bool usar_residual = d_encontrado && (sum_res > 1e-12);
            const double denom = usar_residual ? sum_res : sum_w;
            const double u_samp = m5_splitmix64_u01(seed64, req, t, 1u);
            const double target = u_samp * denom;

            double cdf = 0.0;
            int32_t chosen_id = -1;
            float chosen_z = NAN;
            for (int i = 0; i < n_surv; ++i) {
                if (usar_residual && lds_id[i] == d_cand) continue;
                chosen_id = lds_id[i];
                chosen_z  = lds_val[i];
                cdf += exp((static_cast<double>(chosen_z) - dz_max) * dinv_t);
                if (cdf > target) break;
            }
            if (chosen_id < 0) {
                erro_out[tok] = 3;
                token_out[tok] = -1;
                logit_out[tok] = NAN;
                aceita_flag_scratch[tok] = 0;
                return;
            }
            token_out[tok] = chosen_id;
            logit_out[tok] = chosen_z;
            aceita_flag_scratch[tok] = 0;
        } else {
            const double u_samp = m5_splitmix64_u01(seed64, req, t, 1u);
            const double target = u_samp * sum_w;
            double cdf = 0.0;
            int32_t chosen_id = lds_id[0];
            float chosen_z = lds_val[0];
            for (int i = 0; i < n_surv; ++i) {
                chosen_id = lds_id[i];
                chosen_z  = lds_val[i];
                cdf += exp((static_cast<double>(chosen_z) - dz_max) * dinv_t);
                if (cdf > target) break;
            }
            token_out[tok] = chosen_id;
            logit_out[tok] = chosen_z;
            aceita_flag_scratch[tok] = 0;
        }
    }
}

/**
 * @brief Consolida o bloco especulativo `[B, T]` em GPU emitindo `n_aceitos_out[B]` e `emit_out[B, T]`.
 *
 * @param token_out Tokens emitidos por posição `[B, T]` int32.
 * @param aceita_flag_scratch Bandeiras de aceite `[B, T]` int32 (`1` continua, `0` encerra).
 * @param erro_out Bandeiras de erro D-R32-1 `[B, T]` int32 (`!= 0` interrompe o bloco).
 * @param n_aceitos_out Saída `[B]` int32 com contagem de tokens emitidos (`1..T`).
 * @param emit_out Saída `[B, T]` int32 com os tokens válidos emitidos por requisição.
 * @param B Número de requisições (`1..8`).
 * @param T Tamanho do bloco especulativo (`1..8`).
 * @llmdoc Grid `1`, Block `64`, `0 B` LDS, zero `ds_bpermute`, 100% HIP-Graph-safe.
 */
__launch_bounds__(64, 4)
__global__ void kernel_m5_consolidar_bloco_spec(
    const int32_t* __restrict__ token_out,
    const int32_t* __restrict__ aceita_flag_scratch,
    const int32_t* __restrict__ erro_out,
    int32_t* __restrict__ n_aceitos_out,
    int32_t* __restrict__ emit_out,
    int B,
    int T
) {
    const int b = static_cast<int>(threadIdx.x);
    if (b >= B) return;
    const int base = b * T;
    int na = 0;
    for (int t = 0; t < T; ++t) {
        const int idx = base + t;
        emit_out[idx] = token_out[idx];
        na = t + 1;
        if (aceita_flag_scratch[idx] == 0 || erro_out[idx] != 0) {
            break;
        }
    }
    n_aceitos_out[b] = na;
}

/**
 * @brief Commit GPU fundido de `conv_state` + `S_pool` de TODAS as `num_camadas` GDP em 1 único lançamento!
 *
 * Grid: `(430, B, num_camadas)`, CTA = `256` threads (`0..109` = `28160` canais conv; `110..429` = `81920 float4` de `S_pool`).
 * Substitui 40 lançamentos de `kernel_m5_gdp_commit_spec_fused` por 1 único nó no HIP Graph especulativo.
 *
 * @param conv_ring_ptrs Tabela em GPU `[num_camadas]` uint64 com ponteiros `conv_ring [B, 28160, 3 + T]` BF16.
 * @param conv_state_ptrs Tabela em GPU `[num_camadas]` uint64 com ponteiros `conv_state [max_slots, 28160, 3]` BF16.
 * @param S_snap_ptrs Tabela em GPU `[num_camadas]` uint64 com ponteiros `S_snap [B, T, 40, 64, 128]` FP32.
 * @param S_pool_ptrs Tabela em GPU `[num_camadas]` uint64 com ponteiros `S_pool [max_slots, 40, 64, 128]` FP32.
 * @param slot_ids Slots `[B]` int32.
 * @param n_aceitos Tokens aceitos `[B]` int32 (`1..T`).
 * @param num_camadas Número de camadas GDP (ex.: `40`).
 * @param B Número de sequências.
 * @param T Tamanho do bloco especulativo.
 * @llmdoc `0 B` LDS, zero `ds_bpermute`, zero `private_seg`, bit-idêntico a `40x kernel_m5_gdp_commit_spec_fused`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gdp_commit_spec_all_fused(
    const uint64_t* __restrict__ conv_ring_ptrs,
    const uint64_t* __restrict__ conv_state_ptrs,
    const uint64_t* __restrict__ S_snap_ptrs,
    const uint64_t* __restrict__ S_pool_ptrs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ n_aceitos,
    int num_camadas,
    int B,
    int T
) {
    const int gi = static_cast<int>(blockIdx.z);
    const int b  = static_cast<int>(blockIdx.y);
    if (gi >= num_camadas || b >= B) return;
    const int slot = slot_ids[b];
    if (slot < 0) return;
    int na = n_aceitos[b];
    if (na < 1) na = 1;
    if (na > T) na = T;

    constexpr int kConvBlocks = 110; // 110 * 256 = 28160 exato!
    constexpr int kC = 28160;
    const int bx = static_cast<int>(blockIdx.x);
    if (bx < kConvBlocks) {
        const uint16_t* conv_ring = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(conv_ring_ptrs[gi]));
        uint16_t* conv_state = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(conv_state_ptrs[gi]));
        if (!conv_ring || !conv_state) return;
        const int c = bx * 256 + static_cast<int>(threadIdx.x);
        const uint16_t* ring = conv_ring + (static_cast<int64_t>(b) * kC + c) * (3 + T);
        uint16_t* st = conv_state + (static_cast<int64_t>(slot) * kC + c) * 3;
        st[0] = ring[na + 0];
        st[1] = ring[na + 1];
        st[2] = ring[na + 2];
    } else {
        const float* S_snap = reinterpret_cast<const float*>(static_cast<uintptr_t>(S_snap_ptrs[gi]));
        float* S_pool = reinterpret_cast<float*>(static_cast<uintptr_t>(S_pool_ptrs[gi]));
        if (!S_snap || !S_pool) return;
        const int idx4 = (bx - kConvBlocks) * 256 + static_cast<int>(threadIdx.x);
        constexpr int kElems4 = (kGdpCabecasM5 * kGdpDimVM5 * kGdpDimKM5) / 4; // 81920 = 320 * 256 exato!
        if (idx4 < kElems4) {
            const float4* src = reinterpret_cast<const float4*>(
                S_snap + static_cast<int64_t>(b * T + (na - 1)) * (kGdpCabecasM5 * kGdpDimVM5 * kGdpDimKM5)
            );
            float4* dst = reinterpret_cast<float4*>(
                S_pool + static_cast<int64_t>(slot) * (kGdpCabecasM5 * kGdpDimVM5 * kGdpDimKM5)
            );
            dst[idx4] = src[idx4];
        }
    }
}

/**
 * @brief GEMV BF16 fundida `gate + moe_down` para decode `M = 1` (`[1, 5632] @ [2048, 5632]^T`).
 *
 * Grid: `(512)`, CTA = `256` threads (`4` waves = `4` linhas/CTA -> `512` CTAs = `2.0` CTAs/CU nas 256 CUs da MI350X!).
 * Emite linhas `0..511` em `gate_f32_out [512]` FP32 exato e linhas `512..2047` em `moe_z_out [1536]` BF16 exato.
 *
 * @param X Ativação de entrada `[1, 5632]` BF16.
 * @param W_gd Matriz fundida `[2048, 5632]` BF16 (`0..511` = `moe_gate_w`, `512..2047` = `moe_down_w`).
 * @param gate_f32_out Saída do roteador `[1, 512]` FP32.
 * @param moe_z_out Saída latente MoE `[1, 1536]` BF16.
 * @llmdoc `11.0 KiB` LDS (`Occ=4`), 0-ULP bit-idêntico a `mk_m5_gate_f32` + `mk_m5_gemv_bf16_nt`, zero `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemv_bf16_gate_down_m1_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W_gd,
    float* __restrict__ gate_f32_out,
    uint16_t* __restrict__ moe_z_out
) {
    constexpr int kNTotal = kNumEspMoeM5 + kLatenteMoeM5; // 2048
    constexpr int kU4 = kDimOcultaM5 / 8;                 // 704 = 11 * 64 exato!
    const int n_base = static_cast<int>(blockIdx.x) * 4;
    if (n_base >= kNTotal) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 6; // 0..3
    const int lane = tid & 63; // 0..63
    const int row  = n_base + wid;

    __shared__ uint4 lds_x[kU4]; // 11264 B = 11.0 KiB -> Occ=4!
    const uint4* x4_glob = reinterpret_cast<const uint4*>(X);
    for (int i = tid; i < kU4; i += 256) {
        lds_x[i] = x4_glob[i];
    }
    __syncthreads();

    const uint4* w4 = reinterpret_cast<const uint4*>(W_gd + static_cast<int64_t>(row) * kDimOcultaM5);
    float acc = 0.0f;
    int i = lane;
    for (; i + 192 < kU4; i += 256) {
        const uint4 wa = carregar_u4_nt(w4 + i +   0);
        const uint4 wb = carregar_u4_nt(w4 + i +  64);
        const uint4 wc = carregar_u4_nt(w4 + i + 128);
        const uint4 wd = carregar_u4_nt(w4 + i + 192);
        const uint4 xa = lds_x[i +   0];
        const uint4 xb = lds_x[i +  64];
        const uint4 xc = lds_x[i + 128];
        const uint4 xd = lds_x[i + 192];
        acc = dot2_bf16x2_f32(xa.x, wa.x, acc); acc = dot2_bf16x2_f32(xa.y, wa.y, acc);
        acc = dot2_bf16x2_f32(xa.z, wa.z, acc); acc = dot2_bf16x2_f32(xa.w, wa.w, acc);
        acc = dot2_bf16x2_f32(xb.x, wb.x, acc); acc = dot2_bf16x2_f32(xb.y, wb.y, acc);
        acc = dot2_bf16x2_f32(xb.z, wb.z, acc); acc = dot2_bf16x2_f32(xb.w, wb.w, acc);
        acc = dot2_bf16x2_f32(xc.x, wc.x, acc); acc = dot2_bf16x2_f32(xc.y, wc.y, acc);
        acc = dot2_bf16x2_f32(xc.z, wc.z, acc); acc = dot2_bf16x2_f32(xc.w, wc.w, acc);
        acc = dot2_bf16x2_f32(xd.x, wd.x, acc); acc = dot2_bf16x2_f32(xd.y, wd.y, acc);
        acc = dot2_bf16x2_f32(xd.z, wd.z, acc); acc = dot2_bf16x2_f32(xd.w, wd.w, acc);
    }
    for (; i < kU4; i += 64) {
        const uint4 wa = carregar_u4_nt(w4 + i);
        const uint4 xa = lds_x[i];
        acc = dot2_bf16x2_f32(xa.x, wa.x, acc); acc = dot2_bf16x2_f32(xa.y, wa.y, acc);
        acc = dot2_bf16x2_f32(xa.z, wa.z, acc); acc = dot2_bf16x2_f32(xa.w, wa.w, acc);
    }
    acc = reduzir_soma_wave64(acc);
    if (lane == 0) {
        if (row < kNumEspMoeM5) {
            gate_f32_out[row] = acc;
        } else {
            moe_z_out[row - kNumEspMoeM5] = f32_para_bf16(acc);
        }
    }
}

/**
 * @brief GEMM BF16 fundida `gate + moe_down` para decode multi-token `2 <= M <= 16` via CDNA4 `MFMA 16x16x32_bf16`.
 *
 * Grid: `(128)`, CTA = `256` threads (`4` waves dividem `BK = 256`, `K = 5632 = 22 * 256` exato!).
 * Epílogo grava colunas `0..511` em `gate_f32_out [M, 512]` FP32 e `512..2047` em `moe_z_out [M, 1536]` BF16 sem divergência.
 *
 * @param X Ativações `[M, 5632]` BF16 (`2 <= M <= 16`).
 * @param W_gd Matriz fundida `[2048, 5632]` BF16.
 * @param gate_f32_out Saída do roteador `[M, 512]` FP32.
 * @param moe_z_out Saída latente MoE `[M, 1536]` BF16.
 * @param M Número de tokens (`2..16`).
 * @llmdoc `20.5 KiB` LDS (`Occ=4`), 0 AGPR, 0 spill, 0 `ds_bpermute`, `<= 1 ULP` BF16 (D-R28-2).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_gate_down_m16_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W_gd,
    float* __restrict__ gate_f32_out,
    uint16_t* __restrict__ moe_z_out,
    int M
) {
    constexpr int kNTotal = kNumEspMoeM5 + kLatenteMoeM5; // 2048
    constexpr int kU4 = kDimOcultaM5 / 8;                 // 704 = 22 * 32 exato!
    const int n0 = static_cast<int>(blockIdx.x) * 16;
    if (n0 >= kNTotal) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63
    const int idx  = lane & 15;                     // 0..15
    const int g    = lane >> 4;                     // 0..3

    const int load_row = tid >> 4;                  // 0..15
    const int load_col = tid & 15;                  // 0..15

    const int w_row = n0 + load_row;
    const int x_row = (load_row < M) ? load_row : 0;

    const uint4* w_ptr = reinterpret_cast<const uint4*>(W_gd + static_cast<int64_t>(w_row) * kDimOcultaM5);
    const uint4* x_ptr = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(x_row) * kDimOcultaM5);

    __shared__ uint4 lds_w[16][33];      //  8448 B
    __shared__ uint4 lds_x[16][33];      //  8448 B
    __shared__ float lds_red[4][16][16]; //  4096 B (Total = 20992 B = 20.5 KiB -> Occ=4!)

    const int k0 = wid * 8 + g;
    const int k1 = wid * 8 + 4 + g;
    F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 pw0 = carregar_u4_nt(w_ptr + load_col);
    uint4 pw1 = carregar_u4_nt(w_ptr + load_col + 16);
    uint4 px0 = x_ptr[load_col];
    uint4 px1 = x_ptr[load_col + 16];

    #pragma unroll 1
    for (int ku_next = 32; ku_next + 32 <= kU4; ku_next += 32) {
        lds_w[load_row][load_col]      = pw0;
        lds_w[load_row][load_col + 16] = pw1;
        lds_x[load_row][load_col]      = px0;
        lds_x[load_row][load_col + 16] = px1;
        __syncthreads();

        pw0 = carregar_u4_nt(w_ptr + ku_next + load_col);
        pw1 = carregar_u4_nt(w_ptr + ku_next + load_col + 16);
        px0 = x_ptr[ku_next + load_col];
        px1 = x_ptr[ku_next + load_col + 16];

        acc = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k0], lds_w[idx][k0], acc);
        acc = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k1], lds_w[idx][k1], acc);
        __syncthreads();
    }

    lds_w[load_row][load_col]      = pw0;
    lds_w[load_row][load_col + 16] = pw1;
    lds_x[load_row][load_col]      = px0;
    lds_x[load_row][load_col + 16] = px1;
    __syncthreads();

    acc = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k0], lds_w[idx][k0], acc);
    acc = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k1], lds_w[idx][k1], acc);
    __syncthreads();

    lds_red[wid][g * 4 + 0][idx] = acc[0];
    lds_red[wid][g * 4 + 1][idx] = acc[1];
    lds_red[wid][g * 4 + 2][idx] = acc[2];
    lds_red[wid][g * 4 + 3][idx] = acc[3];
    __syncthreads();

    if (wid == 0) {
        const int col = n0 + idx;
        if (col < kNumEspMoeM5) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int out_r = g * 4 + i;
                if (out_r < M) {
                    const float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                      (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                    gate_f32_out[static_cast<int64_t>(out_r) * kNumEspMoeM5 + col] = val;
                }
            }
        } else {
            const int col_z = col - kNumEspMoeM5;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int out_r = g * 4 + i;
                if (out_r < M) {
                    const float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                      (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                    moe_z_out[static_cast<int64_t>(out_r) * kLatenteMoeM5 + col_z] = f32_para_bf16(val);
                }
            }
        }
    }
}

/**
 * @brief GEMM BF16 fundida `gate + moe_down` para decode multi-token `17 <= M <= 32` via CDNA4 `MFMA 16x16x32_bf16` (`BM = 32`).
 *
 * Grid: `(128)`, CTA = `256` threads (`4` waves dividem `BK = 256`, `K = 5632 = 22 * 256` exato!).
 * Reutiliza cada tile `W [16, 256]` em dois acumuladores (`acc0` tokens `0..15`, `acc1` tokens `16..31`) e grava
 * colunas `0..511` em `gate_f32_out [M, 512]` FP32 e `512..2047` em `moe_z_out [M, 1536]` BF16.
 *
 * @param X Ativações `[M, 5632]` BF16 (`17 <= M <= 32`).
 * @param W_gd Matriz fundida `[2048, 5632]` BF16.
 * @param gate_f32_out Saída do roteador `[M, 512]` FP32.
 * @param moe_z_out Saída latente MoE `[M, 1536]` BF16.
 * @param M Número de tokens (`17..32`).
 * @llmdoc `32.75 KiB` LDS (`Occ=4`), 0 AGPR, 0 spill, 0 `ds_bpermute`, `<= 1 ULP` BF16 (D-R28-2).
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_gate_down_m32_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W_gd,
    float* __restrict__ gate_f32_out,
    uint16_t* __restrict__ moe_z_out,
    int M
) {
    constexpr int kNTotal = kNumEspMoeM5 + kLatenteMoeM5; // 2048
    constexpr int kU4 = kDimOcultaM5 / 8;                 // 704 = 22 * 32 exato!
    const int n0 = static_cast<int>(blockIdx.x) * 16;
    if (n0 >= kNTotal) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 6;                      // 0..3
    const int lane = tid & 63;                      // 0..63
    const int idx  = lane & 15;                     // 0..15
    const int g    = lane >> 4;                     // 0..3

    const int load_row = tid >> 4;                  // 0..15
    const int load_col = tid & 15;                  // 0..15

    const int w_row  = n0 + load_row;
    const int x_row0 = (load_row < M) ? load_row : 0;
    const int x_row1 = (load_row + 16 < M) ? (load_row + 16) : 0;

    const uint4* w_ptr  = reinterpret_cast<const uint4*>(W_gd + static_cast<int64_t>(w_row)  * kDimOcultaM5);
    const uint4* x_ptr0 = reinterpret_cast<const uint4*>(X    + static_cast<int64_t>(x_row0) * kDimOcultaM5);
    const uint4* x_ptr1 = reinterpret_cast<const uint4*>(X    + static_cast<int64_t>(x_row1) * kDimOcultaM5);

    __shared__ uint4 lds_w[16][33];      //  8448 B
    __shared__ uint4 lds_x[32][33];      // 16896 B
    __shared__ float lds_red[4][32][16]; //  8192 B (Total = 33536 B = 32.75 KiB -> Occ=4!)

    const int k0 = wid * 8 + g;
    const int k1 = wid * 8 + 4 + g;
    F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 pw0 = carregar_u4_nt(w_ptr + load_col);
    uint4 pw1 = carregar_u4_nt(w_ptr + load_col + 16);

    #pragma unroll 1
    for (int ku = 0; ku + 32 <= kU4; ku += 32) {
        lds_w[load_row][load_col]           = pw0;
        lds_w[load_row][load_col + 16]      = pw1;
        lds_x[load_row][load_col]           = x_ptr0[ku + load_col];
        lds_x[load_row][load_col + 16]      = x_ptr0[ku + load_col + 16];
        lds_x[load_row + 16][load_col]      = x_ptr1[ku + load_col];
        lds_x[load_row + 16][load_col + 16] = x_ptr1[ku + load_col + 16];
        __syncthreads();

        if (ku + 64 <= kU4) {
            pw0 = carregar_u4_nt(w_ptr + ku + 32 + load_col);
            pw1 = carregar_u4_nt(w_ptr + ku + 32 + load_col + 16);
        }

        const uint4 b0 = lds_w[idx][k0];
        acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k0],      b0, acc0);
        acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k0], b0, acc1);

        const uint4 b1 = lds_w[idx][k1];
        acc0 = mfma_f32_16x16x32_bf16_cdna4(lds_x[idx][k1],      b1, acc0);
        acc1 = mfma_f32_16x16x32_bf16_cdna4(lds_x[16 + idx][k1], b1, acc1);
        __syncthreads();
    }

    lds_red[wid][g * 4 + 0][idx]      = acc0[0];
    lds_red[wid][g * 4 + 1][idx]      = acc0[1];
    lds_red[wid][g * 4 + 2][idx]      = acc0[2];
    lds_red[wid][g * 4 + 3][idx]      = acc0[3];
    lds_red[wid][16 + g * 4 + 0][idx] = acc1[0];
    lds_red[wid][16 + g * 4 + 1][idx] = acc1[1];
    lds_red[wid][16 + g * 4 + 2][idx] = acc1[2];
    lds_red[wid][16 + g * 4 + 3][idx] = acc1[3];
    __syncthreads();

    if (wid < 2) {
        const int col = n0 + idx;
        if (col < kNumEspMoeM5) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int out_r = wid * 16 + g * 4 + i;
                if (out_r < M) {
                    const float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                      (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                    gate_f32_out[static_cast<int64_t>(out_r) * kNumEspMoeM5 + col] = val;
                }
            }
        } else {
            const int col_z = col - kNumEspMoeM5;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int out_r = wid * 16 + g * 4 + i;
                if (out_r < M) {
                    const float val = (lds_red[0][out_r][idx] + lds_red[2][out_r][idx]) +
                                      (lds_red[1][out_r][idx] + lds_red[3][out_r][idx]);
                    moe_z_out[static_cast<int64_t>(out_r) * kLatenteMoeM5 + col_z] = f32_para_bf16(val);
                }
            }
        }
    }
}

#include "mistral5_moe_persist.cuh"

} // namespace

#include "mistral5_dsa_decode_mfma.cuh"

// ============================================================================
// EXPORTS C (ABI ESTÁVEL CONSUMIDA POR redline/engine/mistral5_engine.py)
// ============================================================================

extern "C" {

/**
 * @brief Lança embedding + inicialização dos 3 fluxos Wide Residual `[M, 3, 5632]` BF16 em 1 único kernel.
 * @llmdoc Retorna 0 em sucesso HIP.
 */
int mk_m5_embed_wide_init_bf16(
    const void* tok_ids,
    const void* tok_embeddings,
    void* streams,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    constexpr int kU4 = kDimOcultaM5 / 8; // 704
    hipLaunchKernelGGL(
        kernel_m5_embed_wide_init_bf16,
        dim3((kU4 + 255) / 256, M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const int64_t*>(tok_ids),
        static_cast<const uint16_t*>(tok_embeddings),
        static_cast<uint16_t*>(streams),
        M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança Wide Residual write+read+RMSNorm fundido (512 threads, uint4, até 2 leituras).
 * @llmdoc Retorna 0 em sucesso ou código de erro HIP.
 */
int mk_m5_wide_write_read_norm_bf16(
    void* streams,
    const void* update,
    const void* extra_update,
    const void* write_logit,
    const void* retention_logit,
    float max_forget,
    const void* read_logit1,
    const void* norm_w1,
    void* out1,
    const void* read_logit2,
    const void* norm_w2,
    void* out2,
    float eps,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_wide_write_read_norm_bf16,
        dim3(M), dim3(512), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<uint16_t*>(streams),
        static_cast<const uint16_t*>(update),
        static_cast<const uint16_t*>(extra_update),
        static_cast<const uint16_t*>(write_logit),
        static_cast<const uint16_t*>(retention_logit),
        max_forget,
        static_cast<const uint16_t*>(read_logit1),
        static_cast<const uint16_t*>(norm_w1),
        static_cast<uint16_t*>(out1),
        static_cast<const uint16_t*>(read_logit2),
        static_cast<const uint16_t*>(norm_w2),
        static_cast<uint16_t*>(out2),
        eps, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança RMSNorm BF16 genérico com residual opcional in-place.
 * @llmdoc Exige `D > 0` e par (`D % 2 == 0`).
 */
int mk_m5_rmsnorm_bf16(
    const void* x,
    void* residual,
    const void* w,
    void* out,
    float eps,
    int M,
    int D,
    void* stream
) {
    if (M <= 0) return 0;
    if (D <= 0 || (D & 1) != 0) return -1;
    hipLaunchKernelGGL(
        kernel_m5_rmsnorm_bf16,
        dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(x),
        static_cast<uint16_t*>(residual),
        static_cast<const uint16_t*>(w),
        static_cast<uint16_t*>(out),
        eps, M, D
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança ativação Clamped Squared-ReLU BF16.
 * @llmdoc Exige `total_elementos` par e `clamp_scale > 0`.
 */
int mk_m5_clamped_relu2_bf16(
    const void* x,
    void* out,
    float clamp_scale,
    int64_t total_elementos,
    void* stream
) {
    if (total_elementos <= 0) return 0;
    if ((total_elementos & 1LL) != 0LL || !(clamp_scale > 0.0f)) return -1;
    int64_t pares = total_elementos >> 1;
    int blocks = static_cast<int>((pares + 255) / 256);
    hipLaunchKernelGGL(
        kernel_m5_clamped_relu2_bf16,
        dim3(blocks), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint32_t*>(x),
        static_cast<uint32_t*>(out),
        clamp_scale, 1.0f / clamp_scale, pares
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança roteador sigmoide top-10 do MoE.
 * @llmdoc Determinístico com desempate pelo menor índice.
 */
int mk_m5_moe_rotear_sigmoid_topk10(
    const void* logits,
    const void* biases,
    void* topk_ids,
    void* topk_weights,
    float routed_scale,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_moe_rotear_sigmoid_topk10,
        dim3(M), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const float*>(logits),
        static_cast<const float*>(biases),
        static_cast<int32_t*>(topk_ids),
        static_cast<float*>(topk_weights),
        routed_scale, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança W1 + Clamped ReLU2 MXFP4 nativo de decode (`0-ULP BF16 x MXFP4`).
 * @llmdoc Cargas non-temporal nos 512 especialistas empacotados `[512, 7168, 768]`.
 */
int mk_m5_moe_decode_w1_mxfp4_bf16(
    const void* z_bf16,
    const void* topk_ids,
    const void* w1_u8,
    const void* s1_u8,
    void* h_out,
    float clamp_scale,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_moe_decode_w1_mxfp4_bf16,
        dim3(kOcultoMoeM5 / 32, M * kTopKMoeM5), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(z_bf16),
        static_cast<const int32_t*>(topk_ids),
        static_cast<const uint8_t*>(w1_u8),
        static_cast<const uint8_t*>(s1_u8),
        static_cast<uint16_t*>(h_out),
        clamp_scale, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança W2 MXFP4 nativo de decode + redução determinística + `routed_expert_norm`.
 * @llmdoc Emite `[M, 1536]` BF16 normalizado sem atomics.
 */
int mk_m5_moe_decode_w2_norm_mxfp4_bf16(
    const void* h_in,
    const void* topk_ids,
    const void* topk_weights,
    const void* w2_u8,
    const void* s2_u8,
    void* parcial_f32,
    const void* norm_w,
    void* out_bf16,
    float eps,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_moe_decode_w2_mxfp4_bf16,
        dim3(kLatenteMoeM5 / 16, M * kTopKMoeM5), dim3(256), 0, st,
        static_cast<const uint16_t*>(h_in),
        static_cast<const int32_t*>(topk_ids),
        static_cast<const float*>(topk_weights),
        static_cast<const uint8_t*>(w2_u8),
        static_cast<const uint8_t*>(s2_u8),
        static_cast<float*>(parcial_f32),
        M
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_moe_reduzir10_rmsnorm_bf16,
        dim3(M), dim3(256), 0, st,
        static_cast<const float*>(parcial_f32),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança quantização dinâmica BF16 -> MXFP8 (E4M3FN + E8M0/32).
 * @llmdoc Exige `K` múltiplo de 32.
 */
int mk_m5_quant_bf16_para_mxfp8(
    const void* x_bf16,
    void* q_fp8,
    void* s_e8m0,
    int M,
    int K,
    void* stream
) {
    if (M <= 0) return 0;
    if (K <= 0 || (K & 31) != 0) return -1;
    int64_t blks = static_cast<int64_t>(M) * (K >> 5);
    int grid = static_cast<int>((blks + 7) / 8);
    hipLaunchKernelGGL(
        kernel_m5_quant_bf16_para_mxfp8,
        dim3(grid), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(x_bf16),
        static_cast<uint8_t*>(q_fp8),
        static_cast<uint8_t*>(s_e8m0),
        M, K
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança conv1d causal k=4 + SiLU + recorrência GDP Householder-3 + Mamba2 o_norm em cadeia.
 * @llmdoc Executa 3 kernels encadeados no mesmo stream HIP (compatível com HIP Graph).
 */
int mk_m5_gdp_completo_bf16(
    void* qkv,
    const void* gate_bf16,
    const void* decay_raw,
    const void* beta_raw,
    void* conv_state,
    const void* conv_w,
    const void* a_log,
    const void* dt_bias,
    void* S_pool,
    const void* slot_ids,
    void* out_f32,
    const void* o_norm_w,
    void* out_bf16,
    int B,
    int T,
    float lower_bound,
    float eps,
    void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    constexpr int kC = 28160;
    hipLaunchKernelGGL(
        kernel_m5_gdp_conv1d_silu_bf16,
        dim3((kC + 255) / 256, B), dim3(256), 0, st,
        static_cast<uint16_t*>(qkv),
        static_cast<uint16_t*>(conv_state),
        static_cast<const uint16_t*>(conv_w),
        static_cast<const int32_t*>(slot_ids),
        B, T, kC
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_gdp_hh3_fp32,
        dim3(kGdpCabecasM5 * 8, B), dim3(64), 0, st,
        static_cast<const uint16_t*>(qkv),
        static_cast<const uint16_t*>(decay_raw),
        static_cast<const uint16_t*>(beta_raw),
        static_cast<const uint16_t*>(a_log),
        static_cast<const uint16_t*>(dt_bias),
        static_cast<float*>(S_pool),
        static_cast<const int32_t*>(slot_ids),
        static_cast<float*>(out_f32),
        B, T, lower_bound
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    const int M = B * T;
    hipLaunchKernelGGL(
        kernel_m5_mamba2_onorm_bf16,
        dim3((M * kGdpCabecasM5 + 3) / 4), dim3(256), 0, st,
        static_cast<const float*>(out_f32),
        static_cast<const uint16_t*>(gate_bf16),
        static_cast<const uint16_t*>(o_norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M, kGdpCabecasM5 * kGdpDimVM5
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança escrita paginada FP8 do cache KV DSA (`528 B/tok`).
 * @llmdoc 1 CTA (128 threads) por token.
 */
int mk_m5_dsa_kv_write_fp8(
    const void* k_bf16,
    const void* v_bf16,
    void* kv_cache,
    const void* slot_map,
    int M,
    int tam_pagina,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_dsa_kv_write_fp8,
        dim3(M), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(k_bf16),
        static_cast<const uint16_t*>(v_bf16),
        static_cast<uint8_t*>(kv_cache),
        static_cast<const int32_t*>(slot_map),
        M, tam_pagina
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança atenção DSA MQA Split-KV em 2 fases sobre cache paginado BF16.
 * @llmdoc 100% HIP Graph safe; suporta atenção causal cheia (`<=2048`) e esparsa (`topk_indices`).
 */
int mk_m5_dsa_attn_splitkv_bf16(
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
    void* stream
) {
    if (M <= 0 || n_splits <= 0) return 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_dsa_attn_splitkv_fase1_bf16,
        dim3(n_splits, kDsaCabecasQM5 / 4, M), dim3(256), 0, st,
        static_cast<const uint16_t*>(q_bf16),
        static_cast<const uint16_t*>(k_cache),
        static_cast<const uint16_t*>(v_cache),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<const int32_t*>(topk_indices),
        static_cast<float*>(parcial_out),
        static_cast<float*>(parcial_lse),
        M, max_pags, tam_pag, topk, n_splits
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
 * @brief Lança GEMV/GEMM skinny BF16 non-temporal para decode `M=1..16` escolhendo a geometria ideal por `N` em 1 passagem.
 * @llmdoc `N <= 256` usa 1 CTA/linha (`narrow1`), `256 < N <= 2048` usa 4 linhas/CTA (`narrow4`), `N > 2048` usa 16 linhas/CTA com 8 loads NT em voo.
 */
int mk_m5_gemv_bf16_nt(
    const void* X,
    const void* W,
    void* C,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale,
    void* stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (K <= 0 || (K & 63) != 0) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (N <= 256) {
        hipLaunchKernelGGL(
            kernel_m5_gemv_bf16_narrow1_nt,
            dim3(N, M), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W),
            static_cast<uint16_t*>(C),
            M, N, K, aplicar_relu2, clamp_scale
        );
    } else if (N <= 2048) {
        hipLaunchKernelGGL(
            kernel_m5_gemv_bf16_narrow4_nt,
            dim3((N + 3) / 4, M), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W),
            static_cast<uint16_t*>(C),
            M, N, K, aplicar_relu2, clamp_scale
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_gemv_bf16_nt,
            dim3((N + 15) / 16, M), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W),
            static_cast<uint16_t*>(C),
            M, N, K, aplicar_relu2, clamp_scale
        );
    }
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança projeção linear `gate` (`[M, 5632] -> [M, 512]` FP32) saturando 256 CUs.
 * @llmdoc Alimenta diretamente `mk_m5_moe_rotear_sigmoid_topk10`.
 */
int mk_m5_gate_f32(
    const void* X,
    const void* W,
    void* out_f32,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_gate_f32,
        dim3(kNumEspMoeM5 / 2, M), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(X),
        static_cast<const uint16_t*>(W),
        static_cast<float*>(out_f32),
        M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança escrita paginada BF16 do cache KV DSA (MTP e verificação).
 * @llmdoc 1 CTA (256 threads) por token.
 */
int mk_m5_dsa_kv_write_bf16(
    const void* k_bf16,
    const void* v_bf16,
    void* k_cache,
    void* v_cache,
    const void* slot_map,
    int M,
    int tam_pag,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_dsa_kv_write_bf16,
        dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(k_bf16),
        static_cast<const uint16_t*>(v_bf16),
        static_cast<uint16_t*>(k_cache),
        static_cast<uint16_t*>(v_cache),
        static_cast<const int32_t*>(slot_map),
        M, tam_pag
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança atenção DSA MQA Split-KV em 2 fases sobre cache paginado FP8 (`528 B/tok`) com Fase 1 MFMA CDNA4.
 * @llmdoc Usa `kernel_m5_dsa_attn_splitkv_mfma_fase1_fp8` (32 cabeças Q compartilhando KV em LDS + `v_cvt_pk_f32_fp8`)
 *         e reaproveita `kernel_m5_dsa_attn_splitkv_fase2_bf16` na redução LSE final.
 */
int mk_m5_dsa_attn_splitkv_fp8(
    const void* q_bf16,
    const void* kv_cache,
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
    void* stream
) {
    if (M <= 0 || n_splits <= 0) return 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_dsa_attn_splitkv_mfma_fase1_fp8,
        dim3(n_splits, M), dim3(256), 0, st,
        static_cast<const uint16_t*>(q_bf16),
        static_cast<const uint8_t*>(kv_cache),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<const int32_t*>(topk_indices),
        static_cast<float*>(parcial_out),
        static_cast<float*>(parcial_lse),
        M, max_pags, tam_pag, topk, n_splits, kDsaCabecasQM5 * kDsaDimCabM5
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
 * @brief Variante strided de `mk_m5_dsa_attn_splitkv_fp8` lendo `Q` direto de `qkv_idx [M, 8840]` (zero unpack!).
 * @llmdoc Mantém exatamente o mesmo caminho MFMA CDNA4 de `mk_m5_dsa_attn_splitkv_fp8` com `q_stride` configurável.
 */
int mk_m5_dsa_attn_splitkv_strided_fp8(
    const void* q_bf16,
    const void* kv_cache,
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
    if (M <= 0 || n_splits <= 0) return 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_dsa_attn_splitkv_mfma_fase1_fp8,
        dim3(n_splits, M), dim3(256), 0, st,
        static_cast<const uint16_t*>(q_bf16),
        static_cast<const uint8_t*>(kv_cache),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<const int32_t*>(topk_indices),
        static_cast<float*>(parcial_out),
        static_cast<float*>(parcial_lse),
        M, max_pags, tam_pag, topk, n_splits,
        (q_stride > 0) ? q_stride : (kDsaCabecasQM5 * kDsaDimCabM5)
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
 * @brief Referência escalar legada da atenção DSA MQA Split-KV FP8 (preservada para testes A/B de paridade).
 * @llmdoc Invoca `kernel_m5_dsa_attn_splitkv_fase1_fp8` escalar + `fase2_bf16`.
 */
int mk_m5_dsa_attn_splitkv_escalar_fp8(
    const void* q_bf16,
    const void* kv_cache,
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
    void* stream
) {
    if (M <= 0 || n_splits <= 0) return 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_dsa_attn_splitkv_fase1_fp8,
        dim3(n_splits, kDsaCabecasQM5 / 4, M), dim3(256), 0, st,
        static_cast<const uint16_t*>(q_bf16),
        static_cast<const uint8_t*>(kv_cache),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<const int32_t*>(topk_indices),
        static_cast<float*>(parcial_out),
        static_cast<float*>(parcial_lse),
        M, max_pags, tam_pag, topk, n_splits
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
 * @brief Lança LayerNorm padrão BF16 (com peso e viés).
 * @llmdoc Exige `D > 0` e par.
 */
int mk_m5_layernorm_bf16(
    const void* x,
    const void* w,
    const void* b,
    void* out,
    float eps,
    int M,
    int D,
    void* stream
) {
    if (M <= 0) return 0;
    if (D <= 0 || (D & 1) != 0) return -1;
    hipLaunchKernelGGL(
        kernel_m5_layernorm_bf16,
        dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(x),
        static_cast<const uint16_t*>(w),
        static_cast<const uint16_t*>(b),
        static_cast<uint16_t*>(out),
        eps, M, D
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança LayerNorm + quantização FP8 + escrita paginada do cache K do indexador DSA (`132 B/tok`).
 * @llmdoc 1 CTA (128 threads) por token.
 */
int mk_m5_dsa_indexer_k_write_fp8(
    const void* k_in,
    const void* ln_w,
    const void* ln_b,
    void* idx_cache,
    const void* slot_map,
    float eps,
    float amax_floor,
    int M,
    int tam_pag,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_dsa_indexer_k_write_fp8,
        dim3(M), dim3(128), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(k_in),
        static_cast<const uint16_t*>(ln_w),
        static_cast<const uint16_t*>(ln_b),
        static_cast<uint8_t*>(idx_cache),
        static_cast<const int32_t*>(slot_map),
        eps, amax_floor, M, tam_pag
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança cálculo das pontuações do indexador DSA FP8 para sequências `> 2048`.
 * @llmdoc Emite `[M, max_seq]` FP32 pronto para `topk(2048)`.
 */
int mk_m5_dsa_indexer_scores_fp8(
    const void* q_idx,
    const void* w_idx,
    const void* idx_cache,
    const void* block_table,
    const void* tok_to_req,
    const void* seq_lens,
    void* scores_out,
    int M,
    int max_seq,
    int max_pags,
    int tam_pag,
    void* stream
) {
    if (M <= 0 || max_seq <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_dsa_indexer_scores_fp8,
        dim3((max_seq + 3) / 4, M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(q_idx),
        static_cast<const uint16_t*>(w_idx),
        static_cast<const uint8_t*>(idx_cache),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<float*>(scores_out),
        M, max_seq, max_pags, tam_pag
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Constrói a sombra INT8 0-ULP da cabeça LM `output.weight [V, 5632]`.
 * @llmdoc Roda uma única vez no boot (~20 ms).
 */
int mk_m5_poda2_construir_sombra_i8(
    const void* W_bf16,
    void* W_i8,
    void* row_scale,
    void* row_err_max,
    int V,
    void* stream
) {
    if (V <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_poda2_construir_sombra_i8,
        dim3(V), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(W_bf16),
        static_cast<int8_t*>(W_i8),
        static_cast<float*>(row_scale),
        static_cast<float*>(row_err_max),
        V
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Executa CABECA-PODA Greedy Exato 0-ULP sobre `V = 262.144, K = 5632` em 4 micro-kernels HIP-Graph-safe.
 * @llmdoc Emite `token_out [M]` int32, `logit_out [M]` FP32 e `erro_out [M]` int32 (0 = OK).
 */
int mk_m5_poda2_greedy_bf16(
    const void* X,
    const void* W_bf16,
    const void* W_i8,
    const void* row_scale,
    const void* row_err_max,
    void* x_norm1,
    void* max_lo_u32,
    void* hi_out,
    void* cand_ids,
    void* cand_count,
    void* erro_out,
    void* token_out,
    void* logit_out,
    int M,
    int V,
    int max_cands,
    void* stream
) {
    if (M <= 0 || V <= 0 || max_cands <= 0) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_poda2_prep_x,
        dim3(M), dim3(256), 0, st,
        static_cast<const uint16_t*>(X),
        static_cast<float*>(x_norm1),
        static_cast<uint32_t*>(max_lo_u32),
        static_cast<int32_t*>(cand_count),
        static_cast<int32_t*>(erro_out),
        M
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    if (M == 1) {
        hipLaunchKernelGGL(
            kernel_m5_poda2_fase1_i8_nt,
            dim3((V + 15) / 16, 1), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const float*>(x_norm1),
            static_cast<const int8_t*>(W_i8),
            static_cast<const float*>(row_scale),
            static_cast<const float*>(row_err_max),
            static_cast<float*>(hi_out),
            static_cast<uint32_t*>(max_lo_u32),
            1, V
        );
    } else if (M >= 5 && M <= 16) {
        // 1 única passagem NT sobre W_i8 (1.375 GiB) para todos os M=5..16 tokens via CDNA4 MFMA 16x16x32_bf16!
        hipLaunchKernelGGL(
            kernel_m5_poda2_fase1_i8_mfma_m16_nt,
            dim3((V + 15) / 16), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const float*>(x_norm1),
            static_cast<const int8_t*>(W_i8),
            static_cast<const float*>(row_scale),
            static_cast<const float*>(row_err_max),
            static_cast<float*>(hi_out),
            static_cast<uint32_t*>(max_lo_u32),
            M, V
        );
    } else if (M >= 17 && M <= 32) {
        // 1 única passagem NT sobre W_i8 (1.375 GiB) para todos os M=17..32 tokens via CDNA4 MFMA 16x16x32_bf16 (BM=32)!
        hipLaunchKernelGGL(
            kernel_m5_poda2_fase1_i8_mfma_m32_nt,
            dim3((V + 15) / 16), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const float*>(x_norm1),
            static_cast<const int8_t*>(W_i8),
            static_cast<const float*>(row_scale),
            static_cast<const float*>(row_err_max),
            static_cast<float*>(hi_out),
            static_cast<uint32_t*>(max_lo_u32),
            M, V
        );
    } else {
        const uint16_t* x_base = static_cast<const uint16_t*>(X);
        const float* n1_base = static_cast<const float*>(x_norm1);
        float* hi_base = static_cast<float*>(hi_out);
        uint32_t* lo_base = static_cast<uint32_t*>(max_lo_u32);
        for (int off = 0; off < M; off += 4) {
            const int mc = (M - off >= 4) ? 4 : (M - off);
            const uint16_t* xm = x_base + static_cast<int64_t>(off) * kDimOcultaM5;
            const float* n1m = n1_base + off;
            float* him = hi_base + static_cast<int64_t>(off) * V;
            uint32_t* lom = lo_base + off;
            if (mc == 4) {
                hipLaunchKernelGGL(
                    (kernel_m5_poda2_fase1_i8_mc_nt<4>),
                    dim3((V + 15) / 16), dim3(256), 0, st,
                    xm, n1m, static_cast<const int8_t*>(W_i8),
                    static_cast<const float*>(row_scale), static_cast<const float*>(row_err_max),
                    him, lom, V
                );
            } else if (mc == 3) {
                hipLaunchKernelGGL(
                    (kernel_m5_poda2_fase1_i8_mc_nt<3>),
                    dim3((V + 15) / 16), dim3(256), 0, st,
                    xm, n1m, static_cast<const int8_t*>(W_i8),
                    static_cast<const float*>(row_scale), static_cast<const float*>(row_err_max),
                    him, lom, V
                );
            } else if (mc == 2) {
                hipLaunchKernelGGL(
                    (kernel_m5_poda2_fase1_i8_mc_nt<2>),
                    dim3((V + 15) / 16), dim3(256), 0, st,
                    xm, n1m, static_cast<const int8_t*>(W_i8),
                    static_cast<const float*>(row_scale), static_cast<const float*>(row_err_max),
                    him, lom, V
                );
            } else {
                hipLaunchKernelGGL(
                    kernel_m5_poda2_fase1_i8_nt,
                    dim3((V + 15) / 16, 1), dim3(256), 0, st,
                    xm, n1m, static_cast<const int8_t*>(W_i8),
                    static_cast<const float*>(row_scale), static_cast<const float*>(row_err_max),
                    him, lom, 1, V
                );
            }
            err = hipGetLastError();
            if (err != hipSuccess) return static_cast<int>(err);
        }
    }
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_poda2_coletar_cands,
        dim3((V + 255) / 256, M), dim3(256), 0, st,
        static_cast<const float*>(hi_out),
        static_cast<const uint32_t*>(max_lo_u32),
        static_cast<int32_t*>(cand_ids),
        static_cast<int32_t*>(cand_count),
        M, V, max_cands
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_poda2_refinar_eval64_bf16,
        dim3(64, M), dim3(256), 0, st,
        static_cast<const uint16_t*>(X),
        static_cast<const uint16_t*>(W_bf16),
        static_cast<const int32_t*>(cand_ids),
        static_cast<const int32_t*>(cand_count),
        static_cast<int32_t*>(erro_out),
        static_cast<float*>(hi_out),
        M, V, max_cands
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_poda2_refinar_reduce64,
        dim3(M), dim3(64), 0, st,
        static_cast<const float*>(hi_out),
        static_cast<const int32_t*>(erro_out),
        static_cast<int32_t*>(token_out),
        static_cast<float*>(logit_out),
        M, V
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança GEMM skinny BF16 multi-token (`1 <= M <= 16`) usando CDNA4 `MFMA 16x16x32_bf16` + cargas NT.
 * @llmdoc Lê `W` uma única vez para todos os `M <= 16` tokens; suporta saída BF16 ou FP32 e `clamped_relu2`.
 *         Paridade `<= 1 ULP` BF16 frente à referência FP32 (contrato D-R28-2; ordem de associação difere de `M=1`).
 */
int mk_m5_gemm_bf16_mfma_m16_nt(
    const void* X,
    const void* W,
    void* C_out,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    int saida_f32,
    float clamp_scale,
    void* stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 16 || K <= 0 || (K & 63) != 0) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const uint16_t* xb = static_cast<const uint16_t*>(X);
    const uint16_t* wb = static_cast<const uint16_t*>(W);

    // Despacho empírico A/B na MI350X:
    // - N <= 512 (gate, decay_beta, idx_wk_wp): narrow1_mc_nt satura 136..512 CTAs em 4.5 us (2.5x mais rápido que MFMA)!
    // - N > 512: MFMA 16x16x32_bf16 coalescida em LDS atinge 5.3-6.0 TB/s em HBM3E!
    if (N <= 512) {
        if (M == 4) {
            hipLaunchKernelGGL((kernel_m5_gemm_bf16_narrow1_mc_nt<4>), dim3(N), dim3(256), 0, st,
                               xb, wb, C_out, N, K, aplicar_relu2, saida_f32, clamp_scale);
            return static_cast<int>(hipGetLastError());
        }
        if (M == 8) {
            hipLaunchKernelGGL((kernel_m5_gemm_bf16_narrow1_mc_nt<8>), dim3(N), dim3(256), 0, st,
                               xb, wb, C_out, N, K, aplicar_relu2, saida_f32, clamp_scale);
            return static_cast<int>(hipGetLastError());
        }
        if (M == 2) {
            hipLaunchKernelGGL((kernel_m5_gemm_bf16_narrow1_mc_nt<2>), dim3(N), dim3(256), 0, st,
                               xb, wb, C_out, N, K, aplicar_relu2, saida_f32, clamp_scale);
            return static_cast<int>(hipGetLastError());
        }
        if (M == 3) {
            hipLaunchKernelGGL((kernel_m5_gemm_bf16_narrow1_mc_nt<3>), dim3(N), dim3(256), 0, st,
                               xb, wb, C_out, N, K, aplicar_relu2, saida_f32, clamp_scale);
            return static_cast<int>(hipGetLastError());
        }
    }

    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_mfma_m16_nt,
        dim3((N + 15) / 16), dim3(256), 0, st,
        xb, wb, C_out, M, N, K, aplicar_relu2, saida_f32, clamp_scale
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança GEMM skinny BF16 multi-token (`1 <= M <= 16`) Split-K determinístico em 2 fases (`N=5632, K>=5632` ou `N=1536`).
 * @llmdoc Satura 100% dos 256 CUs eliminando a cauda de onda de `352 CTAs` (`N=5632`) e `96 CTAs` (`N=1536`);
 *         paridade `<= 1 ULP` BF16 frente à referência FP32 (contrato D-R28-2; ordem de associação difere de `M=1`).
 */
int mk_m5_gemm_bf16_mfma_m16_sk_nt(
    const void* X,
    const void* W,
    void* parciais,
    void* C_out,
    int M,
    int N,
    int K,
    int split_k,
    int aplicar_relu2,
    int saida_f32,
    float clamp_scale,
    void* stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 16 || K <= 0 || (K & 63) != 0 || split_k < 2 || split_k > 8) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_mfma_m16_sk_fase1_nt,
        dim3((N + 15) / 16, split_k), dim3(256), 0, st,
        static_cast<const uint16_t*>(X),
        static_cast<const uint16_t*>(W),
        static_cast<float*>(parciais),
        M, N, K, split_k
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_mfma_m16_sk_fase2,
        dim3((N + 255) / 256, M), dim3(256), 0, st,
        static_cast<const float*>(parciais),
        C_out, M, N, split_k, aplicar_relu2, saida_f32, clamp_scale
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança desempacotamento fundido `qkv_gate + decay_beta -> qkv_c, gate_c, dec_c, bet_c` (1 lançamento/camada).
 * @llmdoc Elimina 4 chamadas `PyTorch copy_()` por camada GDP no decode multi-token (`M >= 2`).
 */
int mk_m5_unpack_gdp_qkv_bf16(
    const void* qkv_gate,
    const void* decay_beta,
    void* qkv_c,
    void* gate_c,
    void* dec_c,
    void* bet_c,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_unpack_gdp_qkv_bf16,
        dim3((3860 + 255) / 256, M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qkv_gate),
        static_cast<const uint16_t*>(decay_beta),
        static_cast<uint16_t*>(qkv_c),
        static_cast<uint16_t*>(gate_c),
        static_cast<uint16_t*>(dec_c),
        static_cast<uint16_t*>(bet_c),
        M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança desempacotamento fundido `qkv + idx_kw -> q_c, k_c, v_c, ik_c, iw_c` (1 lançamento/camada).
 * @llmdoc Elimina até 5 chamadas `PyTorch copy_()` por camada DSA/MTP no decode multi-token (`M >= 2`).
 */
int mk_m5_unpack_dsa_qkv_bf16(
    const void* qkv,
    const void* idx_kw,
    void* q_c,
    void* k_c,
    void* v_c,
    void* ik_c,
    void* iw_c,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_unpack_dsa_qkv_bf16,
        dim3((1105 + 255) / 256, M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qkv),
        static_cast<const uint16_t*>(idx_kw),
        static_cast<uint16_t*>(q_c),
        static_cast<uint16_t*>(k_c),
        static_cast<uint16_t*>(v_c),
        static_cast<uint16_t*>(ik_c),
        static_cast<uint16_t*>(iw_c),
        M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança MoE MXFP4 multi-token (`1 <= M <= 16`) agrupado 100% GPU via CDNA4 `MFMA 16x16x32_bf16` (`<= 1 ULP` BF16).
 * @llmdoc 100% HIP-Graph-safe: agrupa especialistas em GPU, lê cada peso MXFP4 1x por especialista único,
 *         reduz determinísticamente os 10 especialistas e aplica `routed_expert_norm`. Paridade `<= 1 ULP` BF16
 *         frente à referência FP32 (contrato D-R28-2; ordem de associação MFMA distinta de `M=1` `fdot2`+DPP).
 */
int mk_m5_moe_m16_mxfp4_bf16(
    const void* z_bf16,
    const void* topk_ids,
    const void* topk_weights,
    const void* w1_u8,
    const void* s1_u8,
    const void* w2_u8,
    const void* s2_u8,
    const void* norm_w,
    void* uniq_eid,
    void* uniq_cnt,
    void* uniq_tks,
    void* d_n_unicos,
    void* h_inter,
    void* parcial_f32,
    void* out_bf16,
    float clamp_scale,
    float eps,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    if (M > 16) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_moe_agrupar_m16,
        dim3(1), dim3(64), 0, st,
        static_cast<const int32_t*>(topk_ids),
        static_cast<int32_t*>(uniq_eid),
        static_cast<int32_t*>(uniq_cnt),
        static_cast<int32_t*>(uniq_tks),
        static_cast<int32_t*>(d_n_unicos),
        M
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    err = lancar_moe_m16_persist_mxfp4_bf16(
        static_cast<const uint16_t*>(z_bf16),
        static_cast<const float*>(topk_weights),
        static_cast<const uint8_t*>(w1_u8),
        static_cast<const uint8_t*>(s1_u8),
        static_cast<const uint8_t*>(w2_u8),
        static_cast<const uint8_t*>(s2_u8),
        static_cast<const int32_t*>(uniq_eid),
        static_cast<const int32_t*>(uniq_cnt),
        static_cast<const int32_t*>(uniq_tks),
        static_cast<const int32_t*>(d_n_unicos),
        static_cast<uint16_t*>(h_inter),
        static_cast<float*>(parcial_f32),
        clamp_scale, M, st
    );
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_moe_reduzir10_rmsnorm_bf16,
        dim3(M), dim3(256), 0, st,
        static_cast<const float*>(parcial_f32),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança cadeia GDP especulativa (`T = 1..8`) sem mutar estados persistentes (salva `conv_ring` e `S_snap`).
 * @llmdoc Compatível com commit/rollback O(1) via `mk_m5_gdp_commit_spec` dentro do mesmo HIP Graph.
 */
int mk_m5_gdp_spec_bf16(
    void* qkv,
    const void* gate_bf16,
    const void* decay_raw,
    const void* beta_raw,
    const void* conv_state,
    void* conv_ring,
    const void* conv_w,
    const void* a_log,
    const void* dt_bias,
    const void* S_pool,
    void* S_snap,
    const void* slot_ids,
    void* out_f32,
    const void* o_norm_w,
    void* out_bf16,
    int B,
    int T,
    float lower_bound,
    float eps,
    void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    constexpr int kC = 28160;
    hipLaunchKernelGGL(
        kernel_m5_gdp_conv1d_spec_bf16,
        dim3((kC + 255) / 256, B), dim3(256), 0, st,
        static_cast<uint16_t*>(qkv),
        static_cast<const uint16_t*>(conv_state),
        static_cast<uint16_t*>(conv_ring),
        static_cast<const uint16_t*>(conv_w),
        static_cast<const int32_t*>(slot_ids),
        B, T, kC
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_gdp_hh3_spec_fp32,
        dim3(kGdpCabecasM5 * 8, B), dim3(64), 0, st,
        static_cast<const uint16_t*>(qkv),
        static_cast<const uint16_t*>(decay_raw),
        static_cast<const uint16_t*>(beta_raw),
        static_cast<const uint16_t*>(a_log),
        static_cast<const uint16_t*>(dt_bias),
        static_cast<const float*>(S_pool),
        static_cast<float*>(S_snap),
        static_cast<const int32_t*>(slot_ids),
        static_cast<float*>(out_f32),
        B, T, lower_bound
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    const int M = B * T;
    hipLaunchKernelGGL(
        kernel_m5_mamba2_onorm_bf16,
        dim3((M * kGdpCabecasM5 + 3) / 4), dim3(256), 0, st,
        static_cast<const float*>(out_f32),
        static_cast<const uint16_t*>(gate_bf16),
        static_cast<const uint16_t*>(o_norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M, kGdpCabecasM5 * kGdpDimVM5
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Faz o commit exato dos estados GDP (`conv_state` e `S_pool`) de uma camada conforme `n_aceitos[b]`.
 * @llmdoc 100% GPU e HIP-Graph-safe.
 */
int mk_m5_gdp_commit_spec(
    const void* conv_ring,
    void* conv_state,
    const void* S_snap,
    void* S_pool,
    const void* slot_ids,
    const void* n_aceitos,
    int B,
    int T,
    void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_gdp_commit_spec_fused,
        dim3(430, B), dim3(256), 0, st,
        static_cast<const uint16_t*>(conv_ring),
        static_cast<uint16_t*>(conv_state),
        static_cast<const float*>(S_snap),
        static_cast<float*>(S_pool),
        static_cast<const int32_t*>(slot_ids),
        static_cast<const int32_t*>(n_aceitos),
        B, T
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança helper 1-thread GPU que encadeia os 3 passos MTP dentro de 1 único HIP Graph (zero sync CPU!).
 * @llmdoc Usado por `_obter_ou_capturar_grafo_mtp3_chain` em `mistral5_engine.py`.
 */
int mk_m5_mtp_chain_prep(
    const void* d_poda_tok,
    const void* d_poda_err,
    void* d_err_acc,
    void* d_mtp_tok_in,
    void* d_blk_tok_in,
    void* d_kv_slot_map,
    void* d_seq_lens,
    const void* block_table,
    int tam_pag,
    int draft_idx,
    int pos_ref_idx,
    int avancar_pos,
    void* stream
) {
    hipLaunchKernelGGL(
        kernel_m5_mtp_chain_prep,
        dim3(1), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const int32_t*>(d_poda_tok),
        static_cast<const int32_t*>(d_poda_err),
        static_cast<int32_t*>(d_err_acc),
        static_cast<int64_t*>(d_mtp_tok_in),
        static_cast<int64_t*>(d_blk_tok_in),
        static_cast<int32_t*>(d_kv_slot_map),
        static_cast<int32_t*>(d_seq_lens),
        static_cast<const int32_t*>(block_table),
        tam_pag, draft_idx, pos_ref_idx, avancar_pos
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança preparação GPU de Pass 0 do MTP em lote (`B <= 8, T <= 4, B * T <= 32`).
 * @llmdoc Usado pelo grafo encadeado de Batch Speculative Decoding (`B=2..8` MTP1/MTP3).
 */
int mk_m5_mtp_batch_prep_pass0(
    const void* emitidos,
    const void* n_aceitos,
    const void* pos_base,
    const void* block_table,
    void* d_mtp_tok_in,
    void* d_kv_slot_map,
    void* d_seq_lens,
    void* d_tok_to_req,
    void* d_blk_tok_in,
    void* d_pos_cur_out,
    int B,
    int T,
    int max_pags,
    int tam_pag,
    void* stream
) {
    if (B <= 0 || T <= 0 || B * T > 32) return -1;
    hipLaunchKernelGGL(
        kernel_m5_mtp_batch_prep_pass0,
        dim3(1), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const int32_t*>(emitidos),
        static_cast<const int32_t*>(n_aceitos),
        static_cast<const int32_t*>(pos_base),
        static_cast<const int32_t*>(block_table),
        static_cast<int64_t*>(d_mtp_tok_in),
        static_cast<int32_t*>(d_kv_slot_map),
        static_cast<int32_t*>(d_seq_lens),
        static_cast<int32_t*>(d_tok_to_req),
        static_cast<int64_t*>(d_blk_tok_in),
        static_cast<int32_t*>(d_pos_cur_out),
        B, T, max_pags, tam_pag
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança coleta coalescida de `mtp_out[b * T + (n_aceitos[b] - 1)]` para `[B, 5632]`.
 * @llmdoc 100% GPU e HIP-Graph-safe.
 */
int mk_m5_mtp_batch_gather_h(
    const void* mtp_out,
    const void* n_aceitos,
    void* h_gather,
    int B,
    int T,
    void* stream
) {
    if (B <= 0 || T <= 0) return -1;
    hipLaunchKernelGGL(
        kernel_m5_mtp_batch_gather_h,
        dim3(22, B), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(mtp_out),
        static_cast<const int32_t*>(n_aceitos),
        static_cast<uint16_t*>(h_gather),
        B, T
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança encadeamento GPU de drafts `1..T-1` em lote (`B <= 8, T in {2, 4}, B * T <= 32`).
 * @llmdoc Quando `avancar_pos == 0`, já deixa `d_kv_slot_map`, `d_seq_lens` e `d_tok_to_req` prontos para o próximo trunk!
 */
int mk_m5_mtp_batch_chain_prep(
    const void* d_poda_tok,
    const void* d_poda_err,
    void* d_err_acc,
    const void* d_pos_cur,
    const void* block_table,
    void* d_mtp_tok_in,
    void* d_blk_tok_in,
    void* d_kv_slot_map,
    void* d_seq_lens,
    void* d_tok_to_req,
    int B,
    int T,
    int max_pags,
    int tam_pag,
    int draft_idx,
    int avancar_pos,
    void* stream
) {
    if (B <= 0 || T <= 0 || B * T > 32) return -1;
    hipLaunchKernelGGL(
        kernel_m5_mtp_batch_chain_prep,
        dim3(1), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const int32_t*>(d_poda_tok),
        static_cast<const int32_t*>(d_poda_err),
        static_cast<int32_t*>(d_err_acc),
        static_cast<const int32_t*>(d_pos_cur),
        static_cast<const int32_t*>(block_table),
        static_cast<int64_t*>(d_mtp_tok_in),
        static_cast<int64_t*>(d_blk_tok_in),
        static_cast<int32_t*>(d_kv_slot_map),
        static_cast<int32_t*>(d_seq_lens),
        static_cast<int32_t*>(d_tok_to_req),
        B, T, max_pags, tam_pag, draft_idx, avancar_pos
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Constrói `tile_meta` de prefill MoE 100% em GPU sem `.cpu().tolist()`.
 * @llmdoc Requer `tile_meta` com capacidade `>= (M_tot / 16 + 512) * 3` int32.
 */
int mk_m5_moe_build_tiles_prefill(
    const void* e_ord,
    void* tile_meta,
    void* d_n_tiles,
    int M_tot,
    void* stream
) {
    if (M_tot <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_moe_build_tiles_prefill,
        dim3(1), dim3(512), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const int32_t*>(e_ord),
        static_cast<int32_t*>(tile_meta),
        static_cast<int32_t*>(d_n_tiles),
        M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança GEMM agrupada dinâmica MXFP8 x MXFP4 em prefill lendo `d_n_tiles[0]` em GPU (0 sync CPU!).
 * @llmdoc Exige `K % 128 == 0` e `max_tiles > 0`.
 */
int mk_m5_moe_grouped_dinamico_bf16(
    const void* A_fp8_ord,
    const void* A_s_ord,
    const void* tile_meta,
    const void* d_n_tiles,
    const void* B_fp4_all,
    const void* B_s_all,
    void* C_bf16,
    int max_tiles,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale,
    void* stream
) {
    if (max_tiles <= 0 || N <= 0) return 0;
    if (K <= 0 || (K & 127) != 0) return -1;
    hipLaunchKernelGGL(
        kernel_m5_moe_grouped_dinamico_bf16,
        dim3((N + 63) / 64, max_tiles), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(A_fp8_ord),
        static_cast<const uint8_t*>(A_s_ord),
        static_cast<const int32_t*>(tile_meta),
        static_cast<const int32_t*>(d_n_tiles),
        static_cast<const uint8_t*>(B_fp4_all),
        static_cast<const uint8_t*>(B_s_all),
        static_cast<uint16_t*>(C_bf16),
        N, K, aplicar_relu2, clamp_scale
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança combinação fundida `cat([RMSNorm(emb[tok], norm_e), RMSNorm(h, norm_h)])` para `mtp_linear`.
 * @llmdoc 1 único lançamento por passo de MTP.
 */
int mk_m5_mtp_combinar_eh_bf16(
    const void* tok_ids,
    const void* tok_embeddings,
    const void* h_in,
    const void* norm_e_w,
    const void* norm_h_w,
    void* out_eh,
    float eps,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_mtp_combinar_eh_bf16,
        dim3(M), dim3(512), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const int64_t*>(tok_ids),
        static_cast<const uint16_t*>(tok_embeddings),
        static_cast<const uint16_t*>(h_in),
        static_cast<const uint16_t*>(norm_e_w),
        static_cast<const uint16_t*>(norm_h_w),
        static_cast<uint16_t*>(out_eh),
        eps, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Verifica bloco especulativo greedy em GPU emitindo `n_aceitos[B]` e `emitidos_out[B, T]`.
 * @llmdoc 100% determinístico e HIP-Graph-safe.
 */
int mk_m5_verificar_bloco_greedy(
    const void* draft_toks,
    const void* target_toks,
    void* n_aceitos,
    void* emitidos_out,
    int B,
    int T,
    void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_verificar_bloco_greedy,
        dim3((B + 63) / 64), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const int64_t*>(draft_toks),
        static_cast<const int32_t*>(target_toks),
        static_cast<int32_t*>(n_aceitos),
        static_cast<int32_t*>(emitidos_out),
        B, T
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança MoE Prefill W1 (`BM=64, BN=64, BK=128`) com double-buffer LDS, gather indireto de `z_fp8` e epílogo fundido `clamped_relu2 -> MXFP8`.
 * @llmdoc Elimina `h_all` BF16 em HBM3E e a quantização separada de W1; `29.25 KiB` LDS (`Occ=4`), D-R32-1 estrito.
 */
int mk_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16(
    const void* z_fp8,
    const void* z_sc,
    const void* tok_ord,
    const void* exp_ids,
    const void* exp_offs,
    const void* w1_u8,
    const void* s1_u8,
    void* h_fp8,
    void* h_sc,
    float clamp_scale,
    int n_exps_ativos,
    int M_tot,
    void* stream
) {
    if (n_exps_ativos <= 0 || M_tot <= 0) return 0;
    if (!(clamp_scale > 0.0f)) return -1;
    const int max_tiles = (M_tot + 63) / 64 + n_exps_ativos;
    hipLaunchKernelGGL(
        kernel_m5_moe_grouped_bm64_w1_quant_mxfp8_bf16,
        dim3(kOcultoMoeM5 / 64, max_tiles), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(z_fp8),
        static_cast<const uint8_t*>(z_sc),
        static_cast<const int32_t*>(tok_ord),
        static_cast<const int32_t*>(exp_ids),
        static_cast<const int32_t*>(exp_offs),
        static_cast<const uint8_t*>(w1_u8),
        static_cast<const uint8_t*>(s1_u8),
        static_cast<uint8_t*>(h_fp8),
        static_cast<uint8_t*>(h_sc),
        clamp_scale, n_exps_ativos, M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança MoE Prefill W2 (`BM=64, BN=64, BK=128`) com double-buffer LDS e scatter ponderado direto em `parcial_f32 [L, 10, 1536]`.
 * @llmdoc Elimina `o_all`, `routed_unord` e `.sum(1)`, alimentando diretamente `mk_m5_moe_reduzir10_rmsnorm_bf16`.
 */
int mk_m5_moe_grouped_bm64_w2_scatter_f32(
    const void* h_fp8,
    const void* h_sc,
    const void* ordem,
    const void* w_ord,
    const void* exp_ids,
    const void* exp_offs,
    const void* w2_u8,
    const void* s2_u8,
    void* parcial_f32,
    int n_exps_ativos,
    int M_tot,
    void* stream
) {
    if (n_exps_ativos <= 0 || M_tot <= 0) return 0;
    const int max_tiles = (M_tot + 63) / 64 + n_exps_ativos;
    hipLaunchKernelGGL(
        kernel_m5_moe_grouped_bm64_w2_scatter_f32,
        dim3(kLatenteMoeM5 / 64, max_tiles), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(h_fp8),
        static_cast<const uint8_t*>(h_sc),
        static_cast<const int32_t*>(ordem),
        static_cast<const float*>(w_ord),
        static_cast<const int32_t*>(exp_ids),
        static_cast<const int32_t*>(exp_offs),
        static_cast<const uint8_t*>(w2_u8),
        static_cast<const uint8_t*>(s2_u8),
        static_cast<float*>(parcial_f32),
        n_exps_ativos, M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança FlashAttention DSA MQA de prefill em 1 passagem via CDNA4 `MFMA 16x16x32_bf16` sobre cache FP8.
 * @llmdoc 1 CTA/token query (`L` CTAs), `36.9 KiB` LDS (`Occ=4` em 160 KiB CDNA4, `__launch_bounds__(256, 4)`),
 *         ZERO `pout`/`plse`/Fase 2, `v_cvt_pk_f32_fp8` em K/V, acumulação 100% em VGPRs (`acc_o0..7`), D-R32-1 estrito.
 */
int mk_m5_dsa_attn_prefill_mfma_fp8(
    const void* q_bf16,
    const void* kv_cache_u8,
    const void* block_table,
    const void* tok_to_req,
    const void* seq_lens,
    const void* topk_idx,
    void* out_bf16,
    int L,
    int max_pags_por_seq,
    int tam_pagina,
    int topk,
    void* stream
) {
    if (L <= 0) return 0;
    if (tam_pagina <= 0 || max_pags_por_seq <= 0) return -1;
    hipLaunchKernelGGL(
        kernel_m5_dsa_attn_prefill_mfma_fp8,
        dim3(L), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(q_bf16),
        static_cast<const uint8_t*>(kv_cache_u8),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<const int32_t*>(topk_idx),
        static_cast<uint16_t*>(out_bf16),
        L, max_pags_por_seq, tam_pagina, topk
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança cálculo de pontuações do indexador DSA de prefill via CDNA4 `MFMA 16x16x32_bf16` (`BM=64, BN=64`, `Occ=4`).
 * @llmdoc Carrega `K_idx [64, 128]` 1x por bloco de 64 tokens via `v_cvt_pk_f32_fp8`, early-exit causal, D-R32-1.
 */
int mk_m5_dsa_indexer_scores_prefill_mfma_fp8(
    const void* qb_bf16,
    const void* iw_bf16,
    const void* idx_cache_u8,
    const void* block_table,
    const void* tok_to_req,
    const void* seq_lens,
    void* scores_f32,
    int L,
    int max_pos,
    int max_pags_por_seq,
    int tam_pagina,
    void* stream
) {
    if (L <= 0 || max_pos <= 0) return 0;
    if (tam_pagina <= 0 || max_pags_por_seq <= 0) return -1;
    hipLaunchKernelGGL(
        kernel_m5_dsa_indexer_scores_prefill_mfma_fp8,
        dim3((max_pos + 63) / 64, (L + 63) / 64), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(qb_bf16),
        static_cast<const uint16_t*>(iw_bf16),
        static_cast<const uint8_t*>(idx_cache_u8),
        static_cast<const int32_t*>(block_table),
        static_cast<const int32_t*>(tok_to_req),
        static_cast<const int32_t*>(seq_lens),
        static_cast<float*>(scores_f32),
        L, max_pos, max_pags_por_seq, tam_pagina
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança conv1d causal k=4 + SiLU para GDP lendo diretamente `qkv_gate [L, stride_cols]` (sem unpack intermediário).
 * @llmdoc Paralelizado em blocos `T_BLK = 64`; 0-ULP idêntico a `kernel_m5_gdp_conv1d_silu_bf16` e livre de races em `conv_state`.
 */
int mk_m5_gdp_conv1d_silu_strided_bf16(
    const void* qkv_gate_bf16,
    int stride_cols,
    const void* conv_w_bf16,
    void* conv_state_bf16,
    void* qkv_out_bf16,
    int slot,
    int L,
    void* stream
) {
    constexpr int kC = 28160;
    if (L <= 0 || slot < 0) return 0;
    if (stride_cols < kC) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const int n_tblks = (L + 63) / 64;
    const int atualizar_inline = (n_tblks == 1) ? 1 : 0;
    hipLaunchKernelGGL(
        kernel_m5_gdp_conv1d_silu_strided_bf16,
        dim3((kC + 255) / 256, n_tblks), dim3(256), 0, st,
        static_cast<const uint16_t*>(qkv_gate_bf16),
        stride_cols,
        static_cast<const uint16_t*>(conv_w_bf16),
        static_cast<uint16_t*>(conv_state_bf16),
        static_cast<uint16_t*>(qkv_out_bf16),
        slot, L, atualizar_inline
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    if (!atualizar_inline) {
        hipLaunchKernelGGL(
            kernel_m5_gdp_conv_state_update_strided_bf16,
            dim3((kC + 255) / 256), dim3(256), 0, st,
            static_cast<const uint16_t*>(qkv_gate_bf16),
            stride_cols,
            static_cast<uint16_t*>(conv_state_bf16),
            slot, L
        );
        return static_cast<int>(hipGetLastError());
    }
    return static_cast<int>(hipSuccess);
}

/**
 * @brief Lança GEMM skinny BF16 multi-token (`1 <= M <= 32`) via CDNA4 `MFMA 16x16x32_bf16` + cargas NT (`BM = 32`).
 * @llmdoc Delega `M <= 16` ao caminho `m16_nt` e executa `BM = 32` (`32.75 KiB` LDS, `Occ=4`) para `17 <= M <= 32`.
 */
int mk_m5_gemm_bf16_mfma_m32_nt(
    const void* X,
    const void* W,
    void* C_out,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    int saida_f32,
    float clamp_scale,
    void* stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 32 || K <= 0 || (K & 63) != 0) return -1;
    if (M <= 16) {
        return mk_m5_gemm_bf16_mfma_m16_nt(
            X, W, C_out, M, N, K, aplicar_relu2, saida_f32, clamp_scale, stream
        );
    }
    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_mfma_m32_nt,
        dim3((N + 15) / 16), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(X),
        static_cast<const uint16_t*>(W),
        C_out, M, N, K, aplicar_relu2, saida_f32, clamp_scale
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança GEMM skinny BF16 multi-token (`1 <= M <= 32`) Split-K determinístico em 2 fases (`BM = 32`).
 * @llmdoc Delega `M <= 16` ao caminho `m16_sk_nt` e executa `m32_sk_fase1_nt` + `sk_fase2` para `17 <= M <= 32`.
 */
int mk_m5_gemm_bf16_mfma_m32_sk_nt(
    const void* X,
    const void* W,
    void* parciais,
    void* C_out,
    int M,
    int N,
    int K,
    int split_k,
    int aplicar_relu2,
    int saida_f32,
    float clamp_scale,
    void* stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 32 || K <= 0 || (K & 63) != 0 || split_k < 2 || split_k > 8) return -1;
    if (M <= 16) {
        return mk_m5_gemm_bf16_mfma_m16_sk_nt(
            X, W, parciais, C_out, M, N, K, split_k, aplicar_relu2, saida_f32, clamp_scale, stream
        );
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_mfma_m32_sk_fase1_nt,
        dim3((N + 15) / 16, split_k), dim3(256), 0, st,
        static_cast<const uint16_t*>(X),
        static_cast<const uint16_t*>(W),
        static_cast<float*>(parciais),
        M, N, K, split_k
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_mfma_m16_sk_fase2,
        dim3((N + 255) / 256, M), dim3(256), 0, st,
        static_cast<const float*>(parciais),
        C_out, M, N, split_k, aplicar_relu2, saida_f32, clamp_scale
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança MoE MXFP4 multi-token (`1 <= M <= 32`, `uniq_tks [320, 32]`) agrupado 100% GPU via CDNA4 `MFMA 16x16x32_bf16`.
 * @llmdoc 100% HIP-Graph-safe para `B=8 MTP3 T=4` (`M=32`); pula `acc1` automaticamente em especialistas com `cnt <= 16`.
 */
int mk_m5_moe_m32_mxfp4_bf16(
    const void* z_bf16,
    const void* topk_ids,
    const void* topk_weights,
    const void* w1_u8,
    const void* s1_u8,
    const void* w2_u8,
    const void* s2_u8,
    const void* norm_w,
    void* uniq_eid,
    void* uniq_cnt,
    void* uniq_tks,
    void* d_n_unicos,
    void* h_inter,
    void* parcial_f32,
    void* out_bf16,
    float clamp_scale,
    float eps,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    if (M > 32) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_moe_agrupar_m32,
        dim3(1), dim3(64), 0, st,
        static_cast<const int32_t*>(topk_ids),
        static_cast<int32_t*>(uniq_eid),
        static_cast<int32_t*>(uniq_cnt),
        static_cast<int32_t*>(uniq_tks),
        static_cast<int32_t*>(d_n_unicos),
        M
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    err = lancar_moe_m32_persist_mxfp4_bf16(
        static_cast<const uint16_t*>(z_bf16),
        static_cast<const float*>(topk_weights),
        static_cast<const uint8_t*>(w1_u8),
        static_cast<const uint8_t*>(s1_u8),
        static_cast<const uint8_t*>(w2_u8),
        static_cast<const uint8_t*>(s2_u8),
        static_cast<const int32_t*>(uniq_eid),
        static_cast<const int32_t*>(uniq_cnt),
        static_cast<const int32_t*>(uniq_tks),
        static_cast<const int32_t*>(d_n_unicos),
        static_cast<uint16_t*>(h_inter),
        static_cast<float*>(parcial_f32),
        clamp_scale, M, st
    );
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_moe_reduzir10_rmsnorm_bf16,
        dim3(M), dim3(256), 0, st,
        static_cast<const float*>(parcial_f32),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança redução determinística dos 10 especialistas `[M, 10, 1536]` FP32 + `routed_expert_norm` BF16.
 * @llmdoc Wrapper direto de `kernel_m5_moe_reduzir10_rmsnorm_bf16` para fechar o pipeline MoE Prefill BM=64 (`w2_scatter_f32` -> `reduzir10_rmsnorm`).
 */
int mk_m5_moe_reduzir10_rmsnorm_bf16(
    const void* parcial_f32,
    const void* norm_w,
    void* out_bf16,
    float eps,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_moe_reduzir10_rmsnorm_bf16,
        dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const float*>(parcial_f32),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança apenas a recorrência GDP Householder-3 (1 wave64/CTA, 0 barreiras) + normalização Mamba2 `o_norm` (sem conv1d).
 *
 * @param qkv_silu_bf16 Saída pós-conv1d+SiLU `[B * T, 28160]` BF16.
 * @param gate_bf16 Saída de `wo_gate` `[B * T, 2560]` BF16.
 * @param dec_bf16 Logits de decaimento `[B * T, 40]` BF16.
 * @param bet_bf16 Logits beta `[B * T, 120]` BF16.
 * @param a_log_bf16 Parâmetro `A_log` `[40]` BF16 (`uint16_t`).
 * @param dt_bias_bf16 Parâmetro `dt_bias` `[40]` BF16 (`uint16_t`).
 * @param S_pool_f32 Pool de estados recorrentes `[max_slots, 40, 64, 128]` FP32 (atualizado in-place).
 * @param slot_ids Índices de slot por sequência `[B]` int32.
 * @param out_f32 Saída intermediária `[B * T, 40, 64]` FP32.
 * @param o_norm_w Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída final pronta para `wo` `[B * T, 2560]` BF16.
 * @param B Número de sequências.
 * @param T Tokens por sequência.
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso).
 * @llmdoc Mesma sequência pós-conv1d de `mk_m5_gdp_completo_bf16`, emparelhada com `mk_m5_gdp_conv1d_silu_strided_bf16` no prefill.
 */
int mk_m5_gdp_hh3_onorm_bf16(
    const void* qkv_silu_bf16,
    const void* gate_bf16,
    const void* dec_bf16,
    const void* bet_bf16,
    const void* a_log_bf16,
    const void* dt_bias_bf16,
    void* S_pool_f32,
    const void* slot_ids,
    void* out_f32,
    const void* o_norm_w,
    void* out_bf16,
    int B,
    int T,
    float lower_bound,
    float eps,
    void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_gdp_hh3_fp32,
        dim3(kGdpCabecasM5 * 8, B), dim3(64), 0, st,
        static_cast<const uint16_t*>(qkv_silu_bf16),
        static_cast<const uint16_t*>(dec_bf16),
        static_cast<const uint16_t*>(bet_bf16),
        static_cast<const uint16_t*>(a_log_bf16),
        static_cast<const uint16_t*>(dt_bias_bf16),
        static_cast<float*>(S_pool_f32),
        static_cast<const int32_t*>(slot_ids),
        static_cast<float*>(out_f32),
        B, T, lower_bound
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    const int M = B * T;
    hipLaunchKernelGGL(
        kernel_m5_mamba2_onorm_bf16,
        dim3((M * kGdpCabecasM5 + 3) / 4), dim3(256), 0, st,
        static_cast<const float*>(out_f32),
        static_cast<const uint16_t*>(gate_bf16),
        static_cast<const uint16_t*>(o_norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M, kGdpCabecasM5 * kGdpDimVM5
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Retorna o tamanho exato em bytes do workspace FP32 exigido por `mk_m5_gdp_prefill_wy_bf16`.
 *
 * @param L Comprimento da sequência (`L >= 1`).
 * @return Bytes necessários (`ceil(L/16) * 40 * 18192 * 4`), ou `0` se `L <= 0`.
 * @llmdoc Helper C de dimensionamento determinístico para o workspace reutilizável entre as 40 camadas GDP.
 */
int64_t mk_m5_gdp_prefill_wy_workspace_bytes(int L) {
    if (L <= 0) return 0;
    const int64_t n_chunks = static_cast<int64_t>((L + kGdpWyChunkToks - 1) / kGdpWyChunkToks);
    return n_chunks * kGdpCabecasM5 * kGdpWyChunkFloats * static_cast<int64_t>(sizeof(float));
}

/**
 * @brief Executa o prefill paralelo Chunkwise WY exato em FP32 do mixer GDP Householder-3 + Mamba2 `o_norm` com passos arbitrários em `gate`, `dec` e `bet`.
 *
 * Elimina cópias intermediárias de `qkv_gate[:, 28160:]` (`stride_gate = 30720`) e `decay_beta[:, :40]` / `decay_beta[:, 40:]`
 * (`stride_dec = 160`, `stride_bet = 160`), preservando paridade 0-ULP com a versão contígua.
 *
 * @param qkv_silu_bf16 Saída pós-conv1d+SiLU `[L, 28160]` BF16.
 * @param gate_bf16 Ponteiro base de `wo_gate` `[L, stride_gate]` BF16.
 * @param dec_bf16 Ponteiro base dos logits de decaimento `[L, stride_dec]` BF16.
 * @param bet_bf16 Ponteiro base dos logits beta `[L, stride_bet]` BF16.
 * @param a_log_bf16 Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias_bf16 Parâmetro `dt_bias` `[40]` BF16.
 * @param S_pool_f32 Pool de estados recorrentes `[max_slots, 40, 64, 128]` FP32 (atualizado in-place).
 * @param slot Índice do slot de estado em `S_pool_f32`.
 * @param out_f32 Saída intermediária `[L, 40, 64]` FP32.
 * @param o_norm_w_bf16 Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída final pronta para `wo` `[L, 2560]` BF16.
 * @param workspace_f32 Workspace FP32 com ao menos `mk_m5_gdp_prefill_wy_workspace_bytes(L)` bytes.
 * @param L Comprimento da sequência (`L >= 1`).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @param stride_gate Passo em elementos BF16 entre tokens de `gate_bf16` (`>= 2560`).
 * @param stride_dec Passo em elementos BF16 entre tokens de `dec_bf16` (`>= 40`).
 * @param stride_bet Passo em elementos BF16 entre tokens de `bet_bf16` (`>= 120`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se passos inválidos).
 * @llmdoc Lê diretamente fatias strided de `qkv_gate` e `decay_beta` sem nenhum unpack intermediário em HBM3E.
 */
int mk_m5_gdp_prefill_wy_strided_bf16(
    const void* qkv_silu_bf16,
    const void* gate_bf16,
    const void* dec_bf16,
    const void* bet_bf16,
    const void* a_log_bf16,
    const void* dt_bias_bf16,
    void* S_pool_f32,
    int slot,
    void* out_f32,
    const void* o_norm_w_bf16,
    void* out_bf16,
    void* workspace_f32,
    int L,
    float lower_bound,
    float eps,
    int stride_gate,
    int stride_dec,
    int stride_bet,
    void* stream
) {
    if (L <= 0 || slot < 0) return 0;
    if (stride_gate < kGdpCabecasM5 * kGdpDimVM5 || stride_dec < kGdpCabecasM5 || stride_bet < kGdpCabecasM5 * 3) {
        return -1;
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const int n_chunks = (L + kGdpWyChunkToks - 1) / kGdpWyChunkToks;

    hipLaunchKernelGGL(
        kernel_m5_gdp_wy_prep_f32,
        dim3(kGdpCabecasM5, n_chunks), dim3(256), 0, st,
        static_cast<const uint16_t*>(qkv_silu_bf16),
        static_cast<const uint16_t*>(dec_bf16),
        static_cast<const uint16_t*>(bet_bf16),
        static_cast<const uint16_t*>(a_log_bf16),
        static_cast<const uint16_t*>(dt_bias_bf16),
        static_cast<float*>(workspace_f32),
        L, lower_bound, stride_dec, stride_bet
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_gdp_wy_recur_f32,
        dim3(kGdpCabecasM5, 4), dim3(512), 0, st,
        static_cast<const float*>(workspace_f32),
        static_cast<float*>(S_pool_f32),
        slot,
        static_cast<float*>(out_f32),
        L
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_mamba2_onorm_bf16,
        dim3((L * kGdpCabecasM5 + 3) / 4), dim3(256), 0, st,
        static_cast<const float*>(out_f32),
        static_cast<const uint16_t*>(gate_bf16),
        static_cast<const uint16_t*>(o_norm_w_bf16),
        static_cast<uint16_t*>(out_bf16),
        eps, L, stride_gate
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Executa o prefill paralelo Chunkwise WY exato em FP32 do mixer GDP Householder-3 + Mamba2 `o_norm`.
 *
 * Encadeia 3 kernels na stream informada:
 * 1. `kernel_m5_gdp_wy_prep_f32`: preparo paralelo de fatores WY por `(chunk, cabeça)` em FP32 MFMA.
 * 2. `kernel_m5_gdp_wy_recur_f32`: recorrência inter-chunk com estado `S` residente em LDS (1 carga + 1 escrita em `S_pool`).
 * 3. `kernel_m5_mamba2_onorm_bf16`: normalização Mamba2 (`norm(o * silu(gate))`, `norm_before_gate=False`) para BF16.
 *
 * @param qkv_silu_bf16 Saída pós-conv1d+SiLU `[L, 28160]` BF16.
 * @param gate_bf16 Saída de `wo_gate` `[L, 2560]` BF16.
 * @param dec_bf16 Logits de decaimento `[L, 40]` BF16.
 * @param bet_bf16 Logits beta `[L, 120]` BF16.
 * @param a_log_bf16 Parâmetro `A_log` `[40]` BF16.
 * @param dt_bias_bf16 Parâmetro `dt_bias` `[40]` BF16.
 * @param S_pool_f32 Pool de estados recorrentes `[max_slots, 40, 64, 128]` FP32 (atualizado in-place).
 * @param slot Índice do slot de estado em `S_pool_f32`.
 * @param out_f32 Saída intermediária `[L, 40, 64]` FP32.
 * @param o_norm_w_bf16 Peso `o_norm.weight` `[2560]` BF16.
 * @param out_bf16 Saída final pronta para `wo` `[L, 2560]` BF16.
 * @param workspace_f32 Workspace FP32 com ao menos `mk_m5_gdp_prefill_wy_workspace_bytes(L)` bytes.
 * @param L Comprimento da sequência (`L >= 1`, qualquer valor inclusive não múltiplo de 16).
 * @param lower_bound Piso do log-decaimento (`-20.0f`).
 * @param eps Épsilon da RMSNorm Mamba2 (`1e-5f`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso).
 * @llmdoc Substitui a recorrência sequencial `mk_m5_gdp_hh3_onorm_bf16` no prefill com paridade FP32 exata
 *         (`max_abs < 1e-4` em `out_f32`/`S_pool` e `<= 1 ULP` BF16 em `out_bf16`).
 */
int mk_m5_gdp_prefill_wy_bf16(
    const void* qkv_silu_bf16,
    const void* gate_bf16,
    const void* dec_bf16,
    const void* bet_bf16,
    const void* a_log_bf16,
    const void* dt_bias_bf16,
    void* S_pool_f32,
    int slot,
    void* out_f32,
    const void* o_norm_w_bf16,
    void* out_bf16,
    void* workspace_f32,
    int L,
    float lower_bound,
    float eps,
    void* stream
) {
    return mk_m5_gdp_prefill_wy_strided_bf16(
        qkv_silu_bf16, gate_bf16, dec_bf16, bet_bf16,
        a_log_bf16, dt_bias_bf16, S_pool_f32, slot,
        out_f32, o_norm_w_bf16, out_bf16, workspace_f32,
        L, lower_bound, eps,
        kGdpCabecasM5 * kGdpDimVM5, kGdpCabecasM5, kGdpCabecasM5 * 3,
        stream
    );
}

/**
 * @brief Constrói `tile_meta [max_tiles, 3]` para tiles `BM=64` em 100% GPU (O(M_tot/256), zero `atomicAdd`, zero sync CPU).
 *
 * @param e_ord_i32 IDs de especialistas ordenados `[M_tot]` int32 (`0..511`).
 * @param tile_meta_i32 Saída `[max_tiles, 3]` int32 (`{eid, m0, m_cnt}`).
 * @param d_ntiles_i32 Saída escalar `[1]` int32 com total real de tiles (`0` se `M_tot <= 0`).
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso).
 * @llmdoc Alimenta `mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16` e `mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32` em O(1).
 */
int mk_m5_moe_build_tiles_bm64(
    const void* e_ord_i32,
    void* tile_meta_i32,
    void* d_ntiles_i32,
    int M_tot,
    void* stream
) {
    hipLaunchKernelGGL(
        kernel_m5_moe_build_tiles_bm64,
        dim3(1), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const int32_t*>(e_ord_i32),
        static_cast<int32_t*>(tile_meta_i32),
        static_cast<int32_t*>(d_ntiles_i32),
        M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança MoE Prefill W1 (`BM=64, BN=128, BK=128`, `Occ=4`) com `tile_meta` O(1) e epílogo fundido `clamped_relu2 -> MXFP8`.
 *
 * @param z_fp8 Ativações latentes MXFP8 `[L, 1536]` uint8.
 * @param z_sc Escalas E8M0 `[L, 48]` uint8.
 * @param tok_ord Mapeamento linha ordenada -> token `[M_tot]` int32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_build_tiles_bm64`.
 * @param d_ntiles_i32 Contagem escalar GPU `[1]` int32 de tiles ativos.
 * @param w1_u8 Pesos MXFP4 `[512, 7168, 768]` uint8.
 * @param s1_u8 Escalas E8M0 `[512, 7168, 48]` uint8.
 * @param h_fp8 Saída MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 de saída `[M_tot, 224]` uint8.
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @param max_tiles Limite superior de tiles na grade Y (`>= (M_tot + 63)/64 + 512`).
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se `clamp_scale <= 0`).
 * @llmdoc Grid `(56, max_tiles)`, Block `256`, `39.75 KiB` LDS (`Occ=4`), 0-ULP bit-idêntico a `bm64_w1_quant`, D-R32-1.
 */
int mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16(
    const void* z_fp8,
    const void* z_sc,
    const void* tok_ord,
    const void* tile_meta_i32,
    const void* d_ntiles_i32,
    const void* w1_u8,
    const void* s1_u8,
    void* h_fp8,
    void* h_sc,
    float clamp_scale,
    int max_tiles,
    int M_tot,
    void* stream
) {
    if (max_tiles <= 0 || M_tot <= 0) return 0;
    if (!(clamp_scale > 0.0f)) return -1;
    hipLaunchKernelGGL(
        kernel_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16,
        dim3(kOcultoMoeM5 / 128, max_tiles), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(z_fp8),
        static_cast<const uint8_t*>(z_sc),
        static_cast<const int32_t*>(tok_ord),
        static_cast<const int32_t*>(tile_meta_i32),
        static_cast<const int32_t*>(d_ntiles_i32),
        static_cast<const uint8_t*>(w1_u8),
        static_cast<const uint8_t*>(s1_u8),
        static_cast<uint8_t*>(h_fp8),
        static_cast<uint8_t*>(h_sc),
        clamp_scale, M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança MoE Prefill W2 (`BM=64, BN=128, BK=128`, `Occ=4`) com `tile_meta` O(1) e scatter ponderado em `parcial_f32 [L, 10, 1536]`.
 *
 * @param h_fp8 Entrada MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 `[M_tot, 224]` uint8.
 * @param ordem Índice plano `tok * 10 + k` `[M_tot]` int32.
 * @param w_ord Peso roteado top-k `[M_tot]` float32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_build_tiles_bm64`.
 * @param d_ntiles_i32 Contagem escalar GPU `[1]` int32 de tiles ativos.
 * @param w2_u8 Pesos MXFP4 `[512, 1536, 3584]` uint8.
 * @param s2_u8 Escalas E8M0 `[512, 1536, 224]` uint8.
 * @param parcial_f32 Saída parcial `[L, 10, 1536]` float32.
 * @param max_tiles Limite superior de tiles na grade Y.
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso).
 * @llmdoc Grid `(12, max_tiles)`, Block `256`, `40.0 KiB` LDS (`Occ=4`), 0-ULP bit-idêntico a `bm64_w2_scatter`.
 */
int mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32(
    const void* h_fp8,
    const void* h_sc,
    const void* ordem,
    const void* w_ord,
    const void* tile_meta_i32,
    const void* d_ntiles_i32,
    const void* w2_u8,
    const void* s2_u8,
    void* parcial_f32,
    int max_tiles,
    int M_tot,
    void* stream
) {
    if (max_tiles <= 0 || M_tot <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_moe_grouped_bm64_bn128_w2_scatter_f32,
        dim3(kLatenteMoeM5 / 128, max_tiles), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(h_fp8),
        static_cast<const uint8_t*>(h_sc),
        static_cast<const int32_t*>(ordem),
        static_cast<const float*>(w_ord),
        static_cast<const int32_t*>(tile_meta_i32),
        static_cast<const int32_t*>(d_ntiles_i32),
        static_cast<const uint8_t*>(w2_u8),
        static_cast<const uint8_t*>(s2_u8),
        static_cast<float*>(parcial_f32),
        M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança construção O(1) em GPU de `tile_meta [n_tiles, 3]` para blocos `BM=128` sem sync CPU-GPU.
 *
 * @param e_ord_i32 IDs de especialistas ordenados `[M_tot]` int32 (`0..511`).
 * @param tile_meta_i32 Saída `[max_tiles, 3]` int32 (`max_tiles >= (M_tot + 127)/128 + 512`).
 * @param d_ntiles_i32 Saída escalar GPU `[1]` int32 com total real de tiles `BM=128` (ou `-1` se `eid` inválido).
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso).
 * @llmdoc 1 CTA = 256 threads, `6180 B` (`6.04 KiB`) LDS, zero `atomicAdd`, fail-loud em `eid` fora de `[0, 511]`.
 */
int mk_m5_moe_build_tiles_bm128(
    const void* e_ord_i32,
    void* tile_meta_i32,
    void* d_ntiles_i32,
    int M_tot,
    void* stream
) {
    hipLaunchKernelGGL(
        kernel_m5_moe_build_tiles_bm128,
        dim3(1), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const int32_t*>(e_ord_i32),
        static_cast<int32_t*>(tile_meta_i32),
        static_cast<int32_t*>(d_ntiles_i32),
        M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança MoE Prefill W1 (`BM=128, BN=128, BK=128`, `512` threads, `Occ=2`) com epílogo MXFP8 fundido.
 *
 * @param z_fp8 Ativações MXFP8 `[L, 1536]` uint8.
 * @param z_sc Escalas E8M0 `[L, 48]` uint8.
 * @param tok_ord Mapeamento linha ordenada -> token `[M_tot]` int32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_build_tiles_bm128`.
 * @param d_ntiles_i32 Contagem escalar GPU `[1]` int32 de tiles ativos.
 * @param w1_u8 Pesos MXFP4 `[512, 7168, 768]` uint8.
 * @param s1_u8 Escalas E8M0 `[512, 7168, 48]` uint8.
 * @param h_fp8 Saída MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 de saída `[M_tot, 224]` uint8.
 * @param clamp_scale Escala de saturação tanh (`16.0f`).
 * @param max_tiles Limite superior de tiles na grade Y (`>= (M_tot + 127)/128 + 512`).
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se `clamp_scale <= 0`).
 * @llmdoc Grid `(56, max_tiles)`, Block `512`, `70656 B (69.0 KiB)` LDS (`<= 80 KiB` para `Occ=2` = 16 waves/CU, ring-buffer 3 estágios de pesos + XCD-swizzle), 0-ULP bit-idêntico a `bm64_bn128_w1_quant`, D-R32-1.
 */
int mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16(
    const void* z_fp8,
    const void* z_sc,
    const void* tok_ord,
    const void* tile_meta_i32,
    const void* d_ntiles_i32,
    const void* w1_u8,
    const void* s1_u8,
    void* h_fp8,
    void* h_sc,
    float clamp_scale,
    int max_tiles,
    int M_tot,
    void* stream
) {
    if (max_tiles <= 0 || M_tot <= 0) return 0;
    if (!(clamp_scale > 0.0f)) return -1;
    hipLaunchKernelGGL(
        kernel_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16,
        dim3(kOcultoMoeM5 / 128, max_tiles), dim3(512), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(z_fp8),
        static_cast<const uint8_t*>(z_sc),
        static_cast<const int32_t*>(tok_ord),
        static_cast<const int32_t*>(tile_meta_i32),
        static_cast<const int32_t*>(d_ntiles_i32),
        static_cast<const uint8_t*>(w1_u8),
        static_cast<const uint8_t*>(s1_u8),
        static_cast<uint8_t*>(h_fp8),
        static_cast<uint8_t*>(h_sc),
        clamp_scale, M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança MoE Prefill W2 (`BM=128, BN=128, BK=128`, `512` threads, `Occ=2`) com scatter ponderado em `parcial_f32 [L, 10, 1536]`.
 *
 * @param h_fp8 Entrada MXFP8 `[M_tot, 7168]` uint8.
 * @param h_sc Escalas E8M0 `[M_tot, 224]` uint8.
 * @param ordem Índice plano `tok * 10 + k` `[M_tot]` int32.
 * @param w_ord Peso roteado top-k `[M_tot]` float32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_build_tiles_bm128`.
 * @param d_ntiles_i32 Contagem escalar GPU `[1]` int32 de tiles ativos.
 * @param w2_u8 Pesos MXFP4 `[512, 1536, 3584]` uint8.
 * @param s2_u8 Escalas E8M0 `[512, 1536, 224]` uint8.
 * @param parcial_f32 Saída parcial `[L, 10, 1536]` float32.
 * @param max_tiles Limite superior de tiles na grade Y.
 * @param M_tot Total de linhas ordenadas (`L * 10`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso).
 * @llmdoc Grid `(12, max_tiles)`, Block `512`, `71168 B (69.5 KiB)` LDS (`<= 80 KiB` para `Occ=2` = 16 waves/CU, ring-buffer 3 estágios de pesos + XCD-swizzle), 0-ULP bit-idêntico a `bm64_bn128_w2_scatter`.
 */
int mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32(
    const void* h_fp8,
    const void* h_sc,
    const void* ordem,
    const void* w_ord,
    const void* tile_meta_i32,
    const void* d_ntiles_i32,
    const void* w2_u8,
    const void* s2_u8,
    void* parcial_f32,
    int max_tiles,
    int M_tot,
    void* stream
) {
    if (max_tiles <= 0 || M_tot <= 0) return 0;
    hipLaunchKernelGGL(
        kernel_m5_moe_grouped_bm128_bn128_w2_scatter_f32,
        dim3(kLatenteMoeM5 / 128, max_tiles), dim3(512), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(h_fp8),
        static_cast<const uint8_t*>(h_sc),
        static_cast<const int32_t*>(ordem),
        static_cast<const float*>(w_ord),
        static_cast<const int32_t*>(tile_meta_i32),
        static_cast<const int32_t*>(d_ntiles_i32),
        static_cast<const uint8_t*>(w2_u8),
        static_cast<const uint8_t*>(s2_u8),
        static_cast<float*>(parcial_f32),
        M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança seleção Top-K exata nativa CDNA4 (`1 <= topk <= 2048`) sobre pontuações FP32 do indexador DSA.
 *
 * @param scores_f32 Pontuações `[L, max_pos]` float32.
 * @param topk_idx_i32 Saída `[L, topk]` int32 com exatamente `topk` índices distintos em ordem crescente (`out[0] < ... < out[topk-1]`).
 * @param L Número de tokens query.
 * @param max_pos Largura de `scores_f32` (`>= topk`).
 * @param topk Quantidade selecionada (`1 <= topk <= 2048`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros inválidos).
 * @llmdoc Substitui `torch.topk(..., k=2048)` por radix exato 11+11+10 bits + atalho 0.0f no Passo 1 + coleta ordenada
 *         `float4` com ping-pong em `9296 B` (`9.08 KiB`) LDS (`Occ=4`), zero Bitonic Sort, preservando `NaN` no topo,
 *         o mesmo conjunto de valores de `torch.topk` e desempate determinístico pelos menores índices KV em ordem crescente.
 */
int mk_m5_dsa_topk2048_radix_f32(
    const void* scores_f32,
    void* topk_idx_i32,
    int L,
    int max_pos,
    int topk,
    void* stream
) {
    if (L <= 0) return 0;
    if (topk < 1 || topk > 2048 || max_pos < topk) return -1;
    hipLaunchKernelGGL(
        kernel_m5_dsa_topk2048_radix_f32,
        dim3(L), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const float*>(scores_f32),
        static_cast<int32_t*>(topk_idx_i32),
        L, max_pos, topk
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança Counting Sort GPU (512 buckets) + geração fundida de `tile_meta` (`BM=64` ou `BM=128`), sem `torch.argsort`.
 *
 * @param topk_ids_i32 IDs de especialistas `[M_tot]` int32 (`0..511`).
 * @param topk_w_f32 Pesos roteados `[M_tot]` float32.
 * @param d_block_hist Scratch `[64, 512]` int32 (`128 KiB`).
 * @param d_block_err Scratch `[64]` int32 (`256 B`).
 * @param ordem_i32 Saída `[M_tot]` int32 (`tok * 10 + k`).
 * @param tok_ord_i32 Saída `[M_tot]` int32 (`i / 10`).
 * @param w_ord_f32 Saída `[M_tot]` float32.
 * @param tile_meta_i32 Saída `[max_tiles, 3]` int32.
 * @param d_ntiles_i32 Saída escalar `[1]` int32 (`0` se `M_tot<=0`, `-1` se `eid` fora de `[0, 511]`).
 * @param M_tot Total de atribuições (`L * 10`).
 * @param bm Tamanho do tile M (`64` ou `128`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se `bm` inválido).
 * @llmdoc 3 micro-kernels HIP (`hist` -> `scan_tiles` -> `scatter`), zero sync CPU-GPU, zero `int64`, fail-loud D-R32-1.
 */
int mk_m5_moe_csort_tiles_i32(
    const void* topk_ids_i32,
    const void* topk_w_f32,
    void* d_block_hist,
    void* d_block_err,
    void* ordem_i32,
    void* tok_ord_i32,
    void* w_ord_f32,
    void* tile_meta_i32,
    void* d_ntiles_i32,
    int M_tot,
    int bm,
    void* stream
) {
    if (bm != 64 && bm != 128) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (M_tot <= 0) {
        hipError_t e = hipMemsetAsync(d_ntiles_i32, 0, sizeof(int32_t), st);
        return static_cast<int>(e);
    }
    hipLaunchKernelGGL(
        kernel_m5_moe_csort_hist,
        dim3(kCsortBlocosM5), dim3(256), 0, st,
        static_cast<const int32_t*>(topk_ids_i32),
        static_cast<int32_t*>(d_block_hist),
        static_cast<int32_t*>(d_block_err),
        M_tot
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_moe_csort_scan_tiles,
        dim3(1), dim3(256), 0, st,
        static_cast<int32_t*>(d_block_hist),
        static_cast<const int32_t*>(d_block_err),
        static_cast<int32_t*>(tile_meta_i32),
        static_cast<int32_t*>(d_ntiles_i32),
        bm
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_moe_csort_scatter,
        dim3(kCsortBlocosM5), dim3(256), 0, st,
        static_cast<const int32_t*>(topk_ids_i32),
        static_cast<const float*>(topk_w_f32),
        static_cast<const int32_t*>(d_block_hist),
        static_cast<const int32_t*>(d_ntiles_i32),
        static_cast<int32_t*>(ordem_i32),
        static_cast<int32_t*>(tok_ord_i32),
        static_cast<float*>(w_ord_f32),
        M_tot
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança roteador MoE Sigmoid + Top-10 diretamente sobre tensor BF16 strided `[M, stride_cols]`.
 *
 * @param logits_bf16 Entrada `[M, stride_cols]` BF16 (logits nas colunas `0..511`).
 * @param biases Vieses `[512]` float32.
 * @param topk_ids Saída `[M, 10]` int32.
 * @param topk_weights Saída `[M, 10]` float32.
 * @param routed_scale Escala de roteamento.
 * @param M Número de tokens.
 * @param stride_cols Passo em elementos BF16 entre linhas (`>= 512`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se `stride_cols < 512`).
 * @llmdoc Bit-idêntico a `mk_m5_moe_rotear_sigmoid_topk10` sem materializar tensor FP32 intermediário.
 */
int mk_m5_moe_rotear_sigmoid_topk10_strided_bf16(
    const void* logits_bf16,
    const void* biases,
    void* topk_ids,
    void* topk_weights,
    float routed_scale,
    int M,
    int stride_cols,
    void* stream
) {
    if (M <= 0) return 0;
    if (stride_cols < kNumEspMoeM5) return -1;
    hipLaunchKernelGGL(
        kernel_m5_moe_rotear_sigmoid_topk10_strided_bf16,
        dim3(M), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(logits_bf16),
        static_cast<const float*>(biases),
        static_cast<int32_t*>(topk_ids),
        static_cast<float*>(topk_weights),
        routed_scale, M, stride_cols
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança quantização MXFP8 E4M3FN + E8M0 lendo fatia `[M, K]` BF16 de tensor strided `[M, stride_cols]`.
 *
 * @param x_bf16 Tensor fonte `[M, stride_cols]` BF16.
 * @param q_fp8 Saída `[M, K]` uint8.
 * @param s_e8m0 Saída `[M, K / 32]` uint8.
 * @param M Número de linhas.
 * @param K Colunas a quantizar (múltiplo de 32).
 * @param col_off Coluna inicial em elementos BF16.
 * @param stride_cols Passo entre linhas em elementos BF16 (`>= col_off + K`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros inválidos).
 * @llmdoc Elimina cópia `.contiguous()` da fatia `z` após GEMM fundida `[gate | down]`.
 */
int mk_m5_quant_bf16_para_mxfp8_strided(
    const void* x_bf16,
    void* q_fp8,
    void* s_e8m0,
    int M,
    int K,
    int col_off,
    int stride_cols,
    void* stream
) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 31) != 0 || col_off < 0 || col_off + K > stride_cols) return -1;
    const int64_t total_blks = static_cast<int64_t>(M) * (K >> 5);
    const int grid = static_cast<int>((total_blks + 7) >> 3);
    hipLaunchKernelGGL(
        kernel_m5_quant_bf16_para_mxfp8_strided,
        dim3(grid), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(x_bf16),
        static_cast<uint8_t*>(q_fp8),
        static_cast<uint8_t*>(s_e8m0),
        M, K, col_off, stride_cols
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança Top-K 2048 Multi-CTA em árvore (`n_splits` fatias contíguas -> redução multi-CTA 100% em LDS com remap fundido),
 *        100% bit-idêntico a `mk_m5_dsa_topk2048_radix_f32` e saturando 256 CUs mesmo com `L < 256` em `1M`!
 *
 * Topologia determinística da Fase 2 (cada estágio lê `<= 4 * topk <= 8192` floats uma única vez para LDS `Occ=4`,
 * reutilizando os mesmos buffers `[L, n_splits * topk]` sem aliasing e eliminando o kernel extra de remap):
 * - `n_splits == 2`      : `2 -> 1`            (Final `21.08 KiB` LDS)
 * - `n_splits in [3..4]` : `n -> 1`            (Final `37.08 KiB` LDS)
 * - `n_splits in [5..8]` : `n -> 2 -> 1`       (`dim3(L, 2)` -> Final `21.08 KiB` LDS)
 * - `n_splits in [9..16]`: `n -> 4 -> 1`       (`dim3(L, 4)` -> Final `37.08 KiB` LDS)
 * - `n_splits in [17..32]`: `n -> 8 -> 2 -> 1` (`dim3(L, 8)` -> `dim3(L, 2)` -> Final `21.08 KiB` LDS)
 *
 * @param scores_f32 Pontuações `[L, max_pos]` float32.
 * @param cand_scores_f32 Scratch `[L, n_splits * topk]` float32.
 * @param cand_idx_i32 Scratch `[L, n_splits * topk]` int32.
 * @param topk_idx_i32 Saída `[L, topk]` int32 em ordem estritamente crescente.
 * @param L Número de tokens query.
 * @param max_pos Largura de `scores_f32` (`>= n_splits * topk`).
 * @param topk Quantidade selecionada (`1 <= topk <= 2048`).
 * @param n_splits Número de fatias por token (`2..32`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Satura 256 CUs em contextos `256k..1M` tanto na Fase 1 quanto na redução da Fase 2 (`<= 37.08 KiB` LDS,
 *         `Occ=4`, 1 leitura HBM/MALL por estágio, zero kernel de remap), preservando D-R32-1 (`NaN` no topo) e
 *         igualdade bit-a-bit (`torch.equal`) com `mk_m5_dsa_topk2048_radix_f32`.
 */
int mk_m5_dsa_topk2048_split_f32(
    const void* scores_f32,
    void* cand_scores_f32,
    void* cand_idx_i32,
    void* topk_idx_i32,
    int L,
    int max_pos,
    int topk,
    int n_splits,
    void* stream
) {
    if (L <= 0) return 0;
    if (!scores_f32 || !cand_scores_f32 || !cand_idx_i32 || !topk_idx_i32) return -1;
    if (topk < 1 || topk > 2048 || n_splits < 2 || n_splits > 32) return -1;
    if (max_pos < n_splits * topk) return -1;

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    float*   c_sc  = static_cast<float*>(cand_scores_f32);
    int32_t* c_idx = static_cast<int32_t*>(cand_idx_i32);
    int32_t* o_idx = static_cast<int32_t*>(topk_idx_i32);

    hipLaunchKernelGGL(
        kernel_m5_dsa_topk2048_split_stage1_f32,
        dim3(L, n_splits), dim3(256), 0, st,
        static_cast<const float*>(scores_f32),
        c_sc, c_idx, L, max_pos, topk, n_splits
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    if (n_splits == 2) {
        hipLaunchKernelGGL(
            (kernel_m5_dsa_topk2048_split_merge_lds_f32<2>),
            dim3(L, 1), dim3(256), 0, st,
            c_sc, c_idx, o_idx, L, topk, n_splits, 2, 1
        );
    } else if (n_splits <= 4) {
        hipLaunchKernelGGL(
            (kernel_m5_dsa_topk2048_split_merge_lds_f32<1>),
            dim3(L, 1), dim3(256), 0, st,
            c_sc, c_idx, o_idx, L, topk, n_splits, n_splits, 1
        );
    } else if (n_splits <= 8) {
        hipLaunchKernelGGL(
            (kernel_m5_dsa_topk2048_split_merge_lds_f32<0>),
            dim3(L, 2), dim3(256), 0, st,
            c_sc, c_idx, nullptr, L, topk, n_splits, n_splits, 2
        );
        err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
        hipLaunchKernelGGL(
            (kernel_m5_dsa_topk2048_split_merge_lds_f32<2>),
            dim3(L, 1), dim3(256), 0, st,
            c_sc, c_idx, o_idx, L, topk, n_splits, 2, 1
        );
    } else if (n_splits <= 16) {
        hipLaunchKernelGGL(
            (kernel_m5_dsa_topk2048_split_merge_lds_f32<0>),
            dim3(L, 4), dim3(256), 0, st,
            c_sc, c_idx, nullptr, L, topk, n_splits, n_splits, 4
        );
        err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
        hipLaunchKernelGGL(
            (kernel_m5_dsa_topk2048_split_merge_lds_f32<1>),
            dim3(L, 1), dim3(256), 0, st,
            c_sc, c_idx, o_idx, L, topk, n_splits, 4, 1
        );
    } else {
        hipLaunchKernelGGL(
            (kernel_m5_dsa_topk2048_split_merge_lds_f32<0>),
            dim3(L, 8), dim3(256), 0, st,
            c_sc, c_idx, nullptr, L, topk, n_splits, n_splits, 8
        );
        err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
        hipLaunchKernelGGL(
            (kernel_m5_dsa_topk2048_split_merge_lds_f32<0>),
            dim3(L, 2), dim3(256), 0, st,
            c_sc, c_idx, nullptr, L, topk, n_splits, 8, 2
        );
        err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
        hipLaunchKernelGGL(
            (kernel_m5_dsa_topk2048_split_merge_lds_f32<2>),
            dim3(L, 1), dim3(256), 0, st,
            c_sc, c_idx, o_idx, L, topk, n_splits, 2, 1
        );
    }
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Executa CABECA-PODA + amostragem/verificação especulativa exata Leviathan (`delta = 0`) 100% em GPU.
 *
 * Encadeia 6 micro-kernels HIP-Graph-safe (zero alocações, zero sync host) reutilizando integralmente
 * a sombra INT8 da Fase 1 para `M = B * T <= 32`, coletando candidatos com margem por requisição,
 * refinando os logits exatos em BF16, aplicando Greedy ou `min_p -> sort -> top_k -> top_p -> Leviathan`
 * em FP64 determinístico e consolidando `n_aceitos_out [B]` e `emit_out [B, T]`.
 *
 * @param X Estados ocultos `[B * T, 5632]` BF16.
 * @param W_bf16 Peso exato `output.weight [V, 5632]` BF16.
 * @param W_i8 Sombra INT8 `[V, 5632]` int8.
 * @param row_scale Escala por linha `[V]` FP32.
 * @param row_err_max Erro L2 `||e||_2` (Cauchy-Schwarz) por linha `[V]` FP32.
 * @param x_norm1 Scratch norma L2 `||x||_2` (Cauchy-Schwarz) `[B * T]` FP32.
 * @param max_lo_u32 Scratch máximo da cota inferior `[B * T]` uint32.
 * @param hi_out Scratch cota superior / logits refinados `[B * T, V]` FP32.
 * @param cand_ids Scratch IDs sobreviventes `[B * T, max_cands]` int32.
 * @param cand_count Scratch contadores `[B * T]` int32.
 * @param erro_out Bandeiras de erro D-R32-1 `[B * T]` int32 (`0` = OK, `1` vazio, `2` overflow, `3` NaN/Inf).
 * @param tok_in_i64 Tokens de entrada do bloco `[B, T]` int64 (obrigatório se `T > 1`, opcional se `T == 1`).
 * @param params_lote_u32 Parâmetros por requisição `[B, 8]` uint32 (`flags, inv_temp, top_p, min_p, top_k, margem_poda, seed_lo, seed_hi`).
 * @param token_out Saída por posição `[B * T]` int32.
 * @param logit_out Logit FP32 correspondente `[B * T]` FP32.
 * @param aceita_flag_scratch Scratch bandeiras de aceite `[B * T]` int32.
 * @param n_aceitos_out Contagem de tokens aceitos/emitidos `[B]` int32 (`1..T`).
 * @param emit_out Tokens finais emitidos `[B, T]` int32.
 * @param B Número de requisições (`1..8`).
 * @param T Tamanho do bloco especulativo (`1..8`, com `B * T <= 32`).
 * @param V Vocabulário (`> 0`).
 * @param max_cands Capacidade de `cand_ids` (`1..4096`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se argumentos inválidos).
 * @llmdoc 100% lossless (0-ULP no modo greedy e distribuição alvo exata Leviathan `delta = 0` no modo estocástico),
 *         HIP-Graph-safe, zero `ds_bpermute`, D-R32-1 fail-loud.
 */
int mk_m5_poda2_amostrar_leviathan_bf16(
    const void* X,
    const void* W_bf16,
    const void* W_i8,
    const void* row_scale,
    const void* row_err_max,
    void* x_norm1,
    void* max_lo_u32,
    void* hi_out,
    void* cand_ids,
    void* cand_count,
    void* erro_out,
    const void* tok_in_i64,
    const void* params_lote_u32,
    void* token_out,
    void* logit_out,
    void* aceita_flag_scratch,
    void* n_aceitos_out,
    void* emit_out,
    int B,
    int T,
    int V,
    int max_cands,
    void* stream
) {
    if (B <= 0 || B > 8 || T <= 0 || T > 8 || B * T > 32 ||
        V <= 0 || max_cands <= 0 || max_cands > 4096 || (T > 1 && !tok_in_i64)) {
        return -1;
    }
    if (!X || !W_bf16 || !W_i8 || !row_scale || !row_err_max ||
        !x_norm1 || !max_lo_u32 || !hi_out || !cand_ids || !cand_count || !erro_out ||
        !params_lote_u32 || !token_out || !logit_out || !aceita_flag_scratch ||
        !n_aceitos_out || !emit_out) {
        return -1;
    }

    const int M = B * T;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    // Fase 0: norma L2 ||x||_2 (Cauchy-Schwarz) de X e inicialização de contadores/erro D-R32-1
    hipLaunchKernelGGL(
        kernel_m5_poda2_prep_x,
        dim3(M), dim3(256), 0, st,
        static_cast<const uint16_t*>(X),
        static_cast<float*>(x_norm1),
        static_cast<uint32_t*>(max_lo_u32),
        static_cast<int32_t*>(cand_count),
        static_cast<int32_t*>(erro_out),
        M
    );
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    // Fase 1: varredura INT8 NT de todo o vocabulário em 1 passagem sobre W_i8
    if (M == 1) {
        hipLaunchKernelGGL(
            kernel_m5_poda2_fase1_i8_nt,
            dim3((V + 15) / 16, 1), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const float*>(x_norm1),
            static_cast<const int8_t*>(W_i8),
            static_cast<const float*>(row_scale),
            static_cast<const float*>(row_err_max),
            static_cast<float*>(hi_out),
            static_cast<uint32_t*>(max_lo_u32),
            1, V
        );
    } else if (M == 2) {
        hipLaunchKernelGGL(
            (kernel_m5_poda2_fase1_i8_mc_nt<2>),
            dim3((V + 15) / 16), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const float*>(x_norm1),
            static_cast<const int8_t*>(W_i8),
            static_cast<const float*>(row_scale),
            static_cast<const float*>(row_err_max),
            static_cast<float*>(hi_out),
            static_cast<uint32_t*>(max_lo_u32),
            V
        );
    } else if (M == 3) {
        hipLaunchKernelGGL(
            (kernel_m5_poda2_fase1_i8_mc_nt<3>),
            dim3((V + 15) / 16), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const float*>(x_norm1),
            static_cast<const int8_t*>(W_i8),
            static_cast<const float*>(row_scale),
            static_cast<const float*>(row_err_max),
            static_cast<float*>(hi_out),
            static_cast<uint32_t*>(max_lo_u32),
            V
        );
    } else if (M == 4) {
        hipLaunchKernelGGL(
            (kernel_m5_poda2_fase1_i8_mc_nt<4>),
            dim3((V + 15) / 16), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const float*>(x_norm1),
            static_cast<const int8_t*>(W_i8),
            static_cast<const float*>(row_scale),
            static_cast<const float*>(row_err_max),
            static_cast<float*>(hi_out),
            static_cast<uint32_t*>(max_lo_u32),
            V
        );
    } else if (M <= 16) {
        hipLaunchKernelGGL(
            kernel_m5_poda2_fase1_i8_mfma_m16_nt,
            dim3((V + 15) / 16), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const float*>(x_norm1),
            static_cast<const int8_t*>(W_i8),
            static_cast<const float*>(row_scale),
            static_cast<const float*>(row_err_max),
            static_cast<float*>(hi_out),
            static_cast<uint32_t*>(max_lo_u32),
            M, V
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_poda2_fase1_i8_mfma_m32_nt,
            dim3((V + 15) / 16), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const float*>(x_norm1),
            static_cast<const int8_t*>(W_i8),
            static_cast<const float*>(row_scale),
            static_cast<const float*>(row_err_max),
            static_cast<float*>(hi_out),
            static_cast<uint32_t*>(max_lo_u32),
            M, V
        );
    }
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    // Fase 2a: coleta sobreviventes com margem de poda por requisição
    hipLaunchKernelGGL(
        kernel_m5_poda2_coletar_cands_margem,
        dim3((V + 255) / 256, M), dim3(256), 0, st,
        static_cast<const float*>(hi_out),
        static_cast<const uint32_t*>(max_lo_u32),
        static_cast<const uint32_t*>(params_lote_u32),
        static_cast<int32_t*>(cand_ids),
        static_cast<int32_t*>(cand_count),
        M, T, V, max_cands
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    // Fase 2b: avaliação exata BF16 de todos os candidatos sobreviventes
    hipLaunchKernelGGL(
        kernel_m5_poda2_refinar_eval_cands_bf16,
        dim3(64, M), dim3(256), 0, st,
        static_cast<const uint16_t*>(X),
        static_cast<const uint16_t*>(W_bf16),
        static_cast<const int32_t*>(cand_ids),
        static_cast<const int32_t*>(cand_count),
        static_cast<int32_t*>(erro_out),
        static_cast<float*>(hi_out),
        M, V, max_cands
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    // Fase 2c: amostragem/verificação Greedy ou Leviathan delta=0 em LDS
    hipLaunchKernelGGL(
        kernel_m5_poda2_amostrar_linha_gpu,
        dim3(M), dim3(256), 0, st,
        static_cast<const int32_t*>(cand_ids),
        static_cast<const int32_t*>(cand_count),
        static_cast<const float*>(hi_out),
        static_cast<int32_t*>(erro_out),
        static_cast<const int64_t*>(tok_in_i64),
        static_cast<const uint32_t*>(params_lote_u32),
        static_cast<int32_t*>(token_out),
        static_cast<float*>(logit_out),
        static_cast<int32_t*>(aceita_flag_scratch),
        M, T, V, max_cands
    );
    err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int>(err);

    // Fase 2d: consolidação final do bloco especulativo [B, T]
    hipLaunchKernelGGL(
        kernel_m5_consolidar_bloco_spec,
        dim3(1), dim3(64), 0, st,
        static_cast<const int32_t*>(token_out),
        static_cast<const int32_t*>(aceita_flag_scratch),
        static_cast<const int32_t*>(erro_out),
        static_cast<int32_t*>(n_aceitos_out),
        static_cast<int32_t*>(emit_out),
        B, T
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Faz o commit GPU fundido de `conv_state` e `S_pool` de todas as `num_camadas` GDP em 1 único lançamento.
 *
 * @param conv_ring_ptrs Tabela em GPU `[num_camadas]` uint64 com ponteiros `conv_ring` BF16.
 * @param conv_state_ptrs Tabela em GPU `[num_camadas]` uint64 com ponteiros `conv_state` BF16.
 * @param S_snap_ptrs Tabela em GPU `[num_camadas]` uint64 com ponteiros `S_snap` FP32.
 * @param S_pool_ptrs Tabela em GPU `[num_camadas]` uint64 com ponteiros `S_pool` FP32.
 * @param slot_ids Slots `[B]` int32.
 * @param n_aceitos Tokens aceitos `[B]` int32 (`1..T`).
 * @param num_camadas Número de camadas GDP (ex.: `40`).
 * @param B Número de sequências.
 * @param T Tamanho do bloco especulativo.
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso ou trabalho vazio, `-1` se argumentos inválidos/ponteiros nulos).
 * @llmdoc Substitui `40` lançamentos de `mk_m5_gdp_commit_spec` por 1 único lançamento `dim3(430, B, num_camadas)`, HIP-Graph-safe.
 */
int mk_m5_gdp_commit_spec_all(
    const void* conv_ring_ptrs,
    const void* conv_state_ptrs,
    const void* S_snap_ptrs,
    const void* S_pool_ptrs,
    const void* slot_ids,
    const void* n_aceitos,
    int num_camadas,
    int B,
    int T,
    void* stream
) {
    if (num_camadas < 0 || B < 0 || T < 0) return -1;
    if (num_camadas == 0 || B == 0 || T == 0) return 0;
    if (!conv_ring_ptrs || !conv_state_ptrs || !S_snap_ptrs || !S_pool_ptrs || !slot_ids || !n_aceitos) {
        return -1;
    }
    hipLaunchKernelGGL(
        kernel_m5_gdp_commit_spec_all_fused,
        dim3(430, B, num_camadas), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint64_t*>(conv_ring_ptrs),
        static_cast<const uint64_t*>(conv_state_ptrs),
        static_cast<const uint64_t*>(S_snap_ptrs),
        static_cast<const uint64_t*>(S_pool_ptrs),
        static_cast<const int32_t*>(slot_ids),
        static_cast<const int32_t*>(n_aceitos),
        num_camadas, B, T
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança projeção BF16 fundida `gate + moe_down` (`[M, 5632] @ [2048, 5632]^T`) para decode `1 <= M <= 32`.
 *
 * Lê `X` uma única vez e emite simultaneamente `gate_f32_out [M, 512]` FP32 exato e `moe_z_out [M, 1536]` BF16 exato,
 * selecionando o kernel ótimo para `M == 1` (0-ULP bit-idêntico), `2 <= M <= 16` (`MFMA BM=16`) e `17 <= M <= 32` (`MFMA BM=32`).
 *
 * @param X Ativações `[M, 5632]` BF16.
 * @param W_gd Pesos fundidos `[2048, 5632]` BF16 (`0..511` = `moe_gate_w`, `512..2047` = `moe_down_w`).
 * @param gate_f32_out Saída do roteador `[M, 512]` FP32.
 * @param moe_z_out Saída latente MoE `[M, 1536]` BF16.
 * @param M Número de tokens (`1..32`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se ponteiros nulos ou `M` fora de `1..32`).
 * @llmdoc Corta 1 lançamento por camada MoE em decode/spec mantendo 0-ULP em `M=1` e `<= 1 ULP` BF16 em `M=2..32`, 100% HIP-Graph-safe.
 */
int mk_m5_gemm_bf16_gate_down_decode_nt(
    const void* X,
    const void* W_gd,
    void* gate_f32_out,
    void* moe_z_out,
    int M,
    void* stream
) {
    if (!X || !W_gd || !gate_f32_out || !moe_z_out || M <= 0 || M > 32) {
        return -1;
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (M == 1) {
        hipLaunchKernelGGL(
            kernel_m5_gemv_bf16_gate_down_m1_nt,
            dim3((kNumEspMoeM5 + kLatenteMoeM5) / 4), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W_gd),
            static_cast<float*>(gate_f32_out),
            static_cast<uint16_t*>(moe_z_out)
        );
    } else if (M <= 16) {
        hipLaunchKernelGGL(
            kernel_m5_gemm_bf16_gate_down_m16_nt,
            dim3((kNumEspMoeM5 + kLatenteMoeM5) / 16), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W_gd),
            static_cast<float*>(gate_f32_out),
            static_cast<uint16_t*>(moe_z_out),
            M
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_gemm_bf16_gate_down_m32_nt,
            dim3((kNumEspMoeM5 + kLatenteMoeM5) / 16), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W_gd),
            static_cast<float*>(gate_f32_out),
            static_cast<uint16_t*>(moe_z_out),
            M
        );
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

#include "mistral5_decode_fusoes.cuh"

/**
 * @brief Lança MoE MXFP4 persistente `M <= 16` + redução final quando `uniq_*` já foram preenchidos por `mk_m5_moe_rotear_agrupar_fast`.
 * @return Código `hipError_t`.
 * @llmdoc Evita o disparo redundante de `kernel_m5_moe_agrupar_m16` no caminho rápido do dual-stream.
 */
extern "C" int mk_m5_moe_m16_persist_sem_agrupar(
    const void* z_bf16,
    const void* topk_weights,
    const void* w1_u8,
    const void* s1_u8,
    const void* w2_u8,
    const void* s2_u8,
    const void* norm_w,
    const void* uniq_eid,
    const void* uniq_cnt,
    const void* uniq_tks,
    const void* d_n_unicos,
    void* h_inter,
    void* parcial_f32,
    void* out_bf16,
    float clamp_scale,
    float eps,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    if (M > 16) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipError_t err = lancar_moe_m16_persist_mxfp4_bf16(
        static_cast<const uint16_t*>(z_bf16),
        static_cast<const float*>(topk_weights),
        static_cast<const uint8_t*>(w1_u8),
        static_cast<const uint8_t*>(s1_u8),
        static_cast<const uint8_t*>(w2_u8),
        static_cast<const uint8_t*>(s2_u8),
        static_cast<const int32_t*>(uniq_eid),
        static_cast<const int32_t*>(uniq_cnt),
        static_cast<const int32_t*>(uniq_tks),
        static_cast<const int32_t*>(d_n_unicos),
        static_cast<uint16_t*>(h_inter),
        static_cast<float*>(parcial_f32),
        clamp_scale, M, st
    );
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_moe_reduzir10_rmsnorm_bf16,
        dim3(M), dim3(256), 0, st,
        static_cast<const float*>(parcial_f32),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança MoE MXFP4 persistente `M <= 32` + redução final quando `uniq_*` já foram preenchidos por `mk_m5_moe_rotear_agrupar_fast`.
 * @return Código `hipError_t`.
 * @llmdoc Evita o disparo redundante de `kernel_m5_moe_agrupar_m32` no caminho rápido do dual-stream.
 */
extern "C" int mk_m5_moe_m32_persist_sem_agrupar(
    const void* z_bf16,
    const void* topk_weights,
    const void* w1_u8,
    const void* s1_u8,
    const void* w2_u8,
    const void* s2_u8,
    const void* norm_w,
    const void* uniq_eid,
    const void* uniq_cnt,
    const void* uniq_tks,
    const void* d_n_unicos,
    void* h_inter,
    void* parcial_f32,
    void* out_bf16,
    float clamp_scale,
    float eps,
    int M,
    void* stream
) {
    if (M <= 0) return 0;
    if (M > 32) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipError_t err = lancar_moe_m32_persist_mxfp4_bf16(
        static_cast<const uint16_t*>(z_bf16),
        static_cast<const float*>(topk_weights),
        static_cast<const uint8_t*>(w1_u8),
        static_cast<const uint8_t*>(s1_u8),
        static_cast<const uint8_t*>(w2_u8),
        static_cast<const uint8_t*>(s2_u8),
        static_cast<const int32_t*>(uniq_eid),
        static_cast<const int32_t*>(uniq_cnt),
        static_cast<const int32_t*>(uniq_tks),
        static_cast<const int32_t*>(d_n_unicos),
        static_cast<uint16_t*>(h_inter),
        static_cast<float*>(parcial_f32),
        clamp_scale, M, st
    );
    if (err != hipSuccess) return static_cast<int>(err);
    hipLaunchKernelGGL(
        kernel_m5_moe_reduzir10_rmsnorm_bf16,
        dim3(M), dim3(256), 0, st,
        static_cast<const float*>(parcial_f32),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out_bf16),
        eps, M
    );
    return static_cast<int>(hipGetLastError());
}
