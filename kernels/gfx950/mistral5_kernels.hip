/**
 * @file mistral5_kernels.hip
 * @brief Kernels nativos CDNA4 (gfx950 / AMD Instinct MI350X) 100% lossless para Mistral 5 Flash MXFP4 (422B-A24B).
 *
 * Responsabilidades:
 * - Wide Residual 3 fluxos (escrita + leitura + RMSNorm fundida em 1 passagem, até 2 leituras simultâneas).
 * - Ativação Clamped Squared-ReLU (`relu((16 * tanh(x / 16))_bf16)^2`) bit-exata.
 * - MoE Latente MXFP4 nativo (512 especialistas, top-10, latente 1536, oculto 7168):
 *   - Roteador sigmoide normalizado com viés em espaço de logit + escala 3.16 (`mk_m5_moe_rotear_rapido_w256`, `mk_m5_moe_rotear_agrupar_fast` e, no prefill, `mk_m5_moe_rotear_sigmoid_topk10_strided_bf16`).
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

#include <type_traits>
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
 * @brief Grava `float` diretamente no MALL coerente (`sc1`, escopo de agente) sem alojar na L2 privada do XCD nem exigir `buffer_wbl2`.
 *
 * @param end Ponteiro global alinhado a 4 bytes.
 * @param val Valor `float` a publicar entre XCDs.
 * @llmdoc Compila para `global_store_dword ... sc1` em `gfx950`; combinar com `m5_aguardar_vmcnt0()` (que aguarda confirmação de escrita no MALL) antes do incremento atômico do contador.
 */
__device__ __forceinline__ void m5_armazenar_f32_mall(float* end, float val) {
    __hip_atomic_store(
        reinterpret_cast<uint32_t*>(end),
        __float_as_uint(val),
        __ATOMIC_RELAXED,
        __HIP_MEMORY_SCOPE_AGENT
    );
}

/**
 * @brief Lê `float` diretamente do MALL coerente (`sc1`, escopo de agente), contornando a L2 privada do XCD sem `buffer_inv`.
 *
 * @param end Ponteiro global alinhado a 4 bytes.
 * @return Valor `float` comprometido no MALL.
 * @llmdoc Compila para `global_load_dword ... sc1` em `gfx950`.
 */
__device__ __forceinline__ float m5_carregar_f32_mall(const float* end) {
    return __uint_as_float(
        __hip_atomic_load(
            reinterpret_cast<const uint32_t*>(end),
            __ATOMIC_RELAXED,
            __HIP_MEMORY_SCOPE_AGENT
        )
    );
}

/**
 * @brief Grava `int32_t` diretamente no MALL coerente (`sc1`, escopo de agente) sem `buffer_wbl2`.
 *
 * @param end Ponteiro global alinhado a 4 bytes.
 * @param val Valor `int32_t` a publicar entre XCDs.
 * @llmdoc Compila para `global_store_dword ... sc1` em `gfx950`.
 */
__device__ __forceinline__ void m5_armazenar_i32_mall(int32_t* end, int32_t val) {
    __hip_atomic_store(
        reinterpret_cast<uint32_t*>(end),
        static_cast<uint32_t>(val),
        __ATOMIC_RELAXED,
        __HIP_MEMORY_SCOPE_AGENT
    );
}

/**
 * @brief Lê `int32_t` diretamente do MALL coerente (`sc1`, escopo de agente) sem `buffer_inv`.
 *
 * @param end Ponteiro global alinhado a 4 bytes.
 * @return Valor `int32_t` comprometido no MALL.
 * @llmdoc Compila para `global_load_dword ... sc1` em `gfx950`.
 */
__device__ __forceinline__ int32_t m5_carregar_i32_mall(const int32_t* end) {
    return static_cast<int32_t>(
        __hip_atomic_load(
            reinterpret_cast<const uint32_t*>(end),
            __ATOMIC_RELAXED,
            __HIP_MEMORY_SCOPE_AGENT
        )
    );
}

/**
 * @brief Aguarda confirmação de escrita no MALL para todas as operações `sc1` emitidas pela wave64 corrente (`s_waitcnt vmcnt(0)`).
 *
 * @llmdoc Substitui `buffer_wbl2` (varredura de 4 MiB de L2 por CTA) quando tanto as escritas produtoras quanto as leituras consumidoras contornam as L2 privadas dos 8 XCDs via `sc1`.
 */
__device__ __forceinline__ void m5_aguardar_vmcnt0() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

/**
 * @brief MFMA nativa CDNA4 (`gfx950`) BF16 `16x16x32` (8 BF16/lane em 1 `uint4`).
 * @param a_u4 8 elementos BF16 de A[row, k0+g*8..+7].
 * @param b_u4 8 elementos BF16 de B[col, k0+g*8..+7].
 * @param acc Acumulador `F32x4` (`row_out = g*4 + i`, `col_out = idx`).
 * @return Novo acumulador `F32x4`.
 * @llmdoc Usa `__builtin_amdgcn_mfma_f32_16x16x32_bf16` (0 AGPR).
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
    return __builtin_bit_cast(uint16_t, static_cast<__bf16>(f));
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
 * @brief Escrita global non-temporal de 16 bytes (4 floats alinhados a 16 B) para blindar o MALL de 256 MiB.
 * @param ptr Ponteiro alinhado a 16 bytes em memória global.
 * @param v0 Primeiro float32.
 * @param v1 Segundo float32.
 * @param v2 Terceiro float32.
 * @param v3 Quarto float32.
 * @llmdoc Evita write-allocate em snapshots especulativos (`S_snap`, 210–839 MiB/passo) preservando pesos/ativações no MALL.
 */
__device__ __forceinline__ void armazenar_f4_nt(float* ptr, float v0, float v1, float v2, float v3) {
    const F32x4 fv = {v0, v1, v2, v3};
    __builtin_nontemporal_store(fv, reinterpret_cast<F32x4*>(ptr));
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
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int x = __float_as_int(v);
        const int o = (e == 0) ? __builtin_amdgcn_mov_dpp(x, 0x111, 0xF, 0xF, false)
                    : (e == 1) ? __builtin_amdgcn_mov_dpp(x, 0x112, 0xF, 0xF, false)
                    : (e == 2) ? __builtin_amdgcn_mov_dpp(x, 0x114, 0xF, 0xF, false)
                               : __builtin_amdgcn_mov_dpp(x, 0x118, 0xF, 0xF, false);
        v = __builtin_elementwise_maximum(v, __int_as_float(o));
    }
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
    return static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v, -448.0f), 448.0f), 0.0f, 0u, false));
}

/**
 * @brief Decodifica 1 par de bytes OCP FP8 E4M3FN empacotados em `packed_u32` para `F32x2` via hardware CDNA4 (`v_cvt_pk_f32_fp8`).
 * @tparam WordSel `false` extrai bytes `[0, 1]` (bits 0..15); `true` extrai bytes `[2, 3]` (bits 16..31).
 * @param packed_u32 Palavra de 32 bits contendo 4 bytes OCP FP8 E4M3FN.
 * @return Par `F32x2` exato nos 256 valores OCP E4M3FN (`0x7F`/`0xFF` -> NaN).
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

/** @brief Destino dos fluxos que `kernel_m5_wide_write_read_norm_bf16` atualiza. */
enum DestinoFluxosM5 : int { kFluxosNoLugar = 0, kFluxosEmOutro = 1, kFluxosSemGravar = 2 };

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
 * @param streams_saida Fluxos atualizados `[M, 3, 5632]` BF16, só com `DESTINO = kFluxosEmOutro`.
 * @tparam ESCRITA Atualiza os fluxos antes de ler.
 * @tparam EXTRA Soma `extra_update` à atualização (só com `ESCRITA`).
 * @tparam LEITURA2 Produz a 2ª leitura.
 * @tparam COM_LN Grava também a LayerNorm de `out1` em `ln_out` (entrada do indexador DSA).
 * @tparam DESTINO Onde ficam os fluxos atualizados: `kFluxosNoLugar`, `kFluxosEmOutro` (`streams_saida`) ou `kFluxosSemGravar`.
 * @llmdoc Um workgroup de 512 threads por token. Todas as cargas (logits, fluxos, atualizações e pesos das normas) saem
 *         juntas, antes de qualquer espera. Cada onda calcula os fatores e os espalha com `readlane`; só a soma dos
 *         quadrados passa por LDS e barreira. O laço cobre `5632 / 8 = 704` `uint4` em duas partes por thread.
 */
template <bool ESCRITA, bool EXTRA, bool LEITURA2, bool COM_LN, int DESTINO = kFluxosNoLugar>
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
    const uint16_t* __restrict__ ln_w,
    const uint16_t* __restrict__ ln_b,
    uint16_t* __restrict__ ln_out,
    float ln_eps,
    uint16_t* __restrict__ streams_saida
) {
    constexpr int kU4 = kDimOcultaM5 / 8; // 704 uint4: a thread cuida de `tid` e, se `tid < 192`, de `512 + tid`
    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * kDimOcultaM5;
    const bool tem1 = (tid < kU4 - 512);
    const int idx[2] = {tid, 512 + (tem1 ? tid : 0)};
    const int l3 = (lane < 2) ? lane : 2;

    __shared__ float lds_ss[16];
    __shared__ union {
        uint4 u4[COM_LN ? kDimOcultaM5 / 8 : 1];
        uint32_t u32[COM_LN ? kDimOcultaM5 / 2 : 4];
    } lds_ln;

    // Todas as cargas saem juntas: nenhuma depende de outra, então o kernel paga uma ida à memória, e não nove.
    const uint16_t lg_w  = ESCRITA ? write_logit[l3] : uint16_t(0);
    const uint16_t lg_r  = ESCRITA ? retention_logit[l3] : uint16_t(0);
    const uint16_t lg_l1 = read_logit1[l3];
    const uint16_t lg_l2 = LEITURA2 ? read_logit2[l3] : uint16_t(0);
    uint4* st = reinterpret_cast<uint4*>(streams + base * 3);
    uint4* st_saida = (DESTINO == kFluxosEmOutro) ? reinterpret_cast<uint4*>(streams_saida + base * 3) : st;
    const uint4* up_p = reinterpret_cast<const uint4*>(update + base);
    const uint4* ex_p = reinterpret_cast<const uint4*>(extra_update + base);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 q[2][3], qu[2], qe[2], w1[2], w2[2], lw[2], lb[2];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        q[it][0] = st[idx[it]];
        q[it][1] = st[idx[it] + kU4];
        q[it][2] = st[idx[it] + 2 * kU4];
        qu[it] = ESCRITA ? up_p[idx[it]] : zero4;
        qe[it] = EXTRA ? ex_p[idx[it]] : zero4;
        w1[it] = reinterpret_cast<const uint4*>(norm_w1)[idx[it]];
        w2[it] = LEITURA2 ? reinterpret_cast<const uint4*>(norm_w2)[idx[it]] : zero4;
        lw[it] = COM_LN ? reinterpret_cast<const uint4*>(ln_w)[idx[it]] : zero4;
        lb[it] = COM_LN ? reinterpret_cast<const uint4*>(ln_b)[idx[it]] : zero4;
    }
    __builtin_amdgcn_sched_barrier(0);

    auto espalhar = [](float v, int l) -> float {
        return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l));
    };
    float fw[3] = {}, fr[3] = {}, f1[3], f2[3] = {};
    {
        const float vw = ESCRITA ? bf16_para_f32(f32_para_bf16(2.0f / (1.0f + expf(-bf16_para_f32(lg_w))))) : 0.0f;
        const float vr = ESCRITA ? bf16_para_f32(f32_para_bf16(1.0f - max_forget / (1.0f + expf(bf16_para_f32(lg_r))))) : 0.0f;
        const float v1 = bf16_para_f32(f32_para_bf16(1.0f / (1.0f + expf(-bf16_para_f32(lg_l1)))));
        const float v2 = LEITURA2 ? bf16_para_f32(f32_para_bf16(1.0f / (1.0f + expf(-bf16_para_f32(lg_l2))))) : 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            fw[s] = espalhar(vw, s);
            fr[s] = espalhar(vr, s);
            f1[s] = espalhar(v1, s);
            f2[s] = espalhar(v2, s);
        }
    }

    float ss1 = 0.0f, ss2 = 0.0f;
    uint32_t m1[2][4], m2[2][4];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t up[4] = {qu[it].x, qu[it].y, qu[it].z, qu[it].w};
        const uint32_t ex[4] = {qe[it].x, qe[it].y, qe[it].z, qe[it].w};
        uint32_t p[3][4];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            p[s][0] = q[it][s].x; p[s][1] = q[it][s].y; p[s][2] = q[it][s].z; p[s][3] = q[it][s].w;
        }
        const bool vale = (it == 0) || tem1;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float xa[3], xb[3];
            float ua = bf16_para_f32(static_cast<uint16_t>(up[c] & 0xFFFFu));
            float ub = bf16_para_f32(static_cast<uint16_t>(up[c] >> 16));
            if constexpr (EXTRA) {
                ua = bf16_para_f32(f32_para_bf16(ua + bf16_para_f32(static_cast<uint16_t>(ex[c] & 0xFFFFu))));
                ub = bf16_para_f32(f32_para_bf16(ub + bf16_para_f32(static_cast<uint16_t>(ex[c] >> 16))));
            }
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                xa[s] = bf16_para_f32(static_cast<uint16_t>(p[s][c] & 0xFFFFu));
                xb[s] = bf16_para_f32(static_cast<uint16_t>(p[s][c] >> 16));
                if constexpr (ESCRITA) {
                    const uint16_t na = f32_para_bf16(fmaf(ua, fw[s], xa[s] * fr[s]));
                    const uint16_t nb = f32_para_bf16(fmaf(ub, fw[s], xb[s] * fr[s]));
                    p[s][c] = static_cast<uint32_t>(na) | (static_cast<uint32_t>(nb) << 16);
                    xa[s] = bf16_para_f32(na);
                    xb[s] = bf16_para_f32(nb);
                }
            }
            const uint32_t b1 = static_cast<uint32_t>(f32_para_bf16(fmaf(f1[2], xa[2], fmaf(f1[1], xa[1], f1[0] * xa[0])))) |
                                (static_cast<uint32_t>(f32_para_bf16(fmaf(f1[2], xb[2], fmaf(f1[1], xb[1], f1[0] * xb[0])))) << 16);
            m1[it][c] = b1;
            ss1 = vale ? dot2_bf16x2_f32(b1, b1, ss1) : ss1;
            if constexpr (LEITURA2) {
                const uint32_t b2 = static_cast<uint32_t>(f32_para_bf16(fmaf(f2[2], xa[2], fmaf(f2[1], xa[1], f2[0] * xa[0])))) |
                                    (static_cast<uint32_t>(f32_para_bf16(fmaf(f2[2], xb[2], fmaf(f2[1], xb[1], f2[0] * xb[0])))) << 16);
                m2[it][c] = b2;
                ss2 = vale ? dot2_bf16x2_f32(b2, b2, ss2) : ss2;
            }
        }
        if constexpr (ESCRITA && DESTINO != kFluxosSemGravar) {
            if (vale) {
                #pragma unroll
                for (int s = 0; s < 3; ++s) st_saida[idx[it] + s * kU4] = make_uint4(p[s][0], p[s][1], p[s][2], p[s][3]);
            }
        }
    }

    const float w1_sum = reduzir_soma_wave64(ss1);
    const float w2_sum = LEITURA2 ? reduzir_soma_wave64(ss2) : 0.0f;
    if (lane == 0) {
        lds_ss[wid] = w1_sum;
        lds_ss[8 + wid] = w2_sum;
    }
    __syncthreads();

    auto inverso = [&](int b) -> float {
        const float tot = ((lds_ss[b + 0] + lds_ss[b + 4]) + (lds_ss[b + 2] + lds_ss[b + 6])) +
                          ((lds_ss[b + 1] + lds_ss[b + 5]) + (lds_ss[b + 3] + lds_ss[b + 7]));
        return rsqrtf(tot * (1.0f / static_cast<float>(kDimOcultaM5)) + eps);
    };
    auto escalar = [](const uint32_t (&m)[4], uint4 w, float inv) -> uint4 {
        auto par = [inv](uint32_t mv, uint32_t wv) -> uint32_t {
            const float ya = bf16_para_f32(static_cast<uint16_t>(mv & 0xFFFFu)) * inv * bf16_para_f32(static_cast<uint16_t>(wv & 0xFFFFu));
            const float yb = bf16_para_f32(static_cast<uint16_t>(mv >> 16))     * inv * bf16_para_f32(static_cast<uint16_t>(wv >> 16));
            return f32x2_para_bf16x2(ya, yb);
        };
        return make_uint4(par(m[0], w.x), par(m[1], w.y), par(m[2], w.z), par(m[3], w.w));
    };
    const float inv1 = inverso(0);
    const float inv2 = LEITURA2 ? inverso(8) : 0.0f;
    uint4* o1_p = reinterpret_cast<uint4*>(out1 + base);
    uint4* o2_p = reinterpret_cast<uint4*>(out2 + base);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        if (it == 0 || tem1) {
            const uint4 r1 = escalar(m1[it], w1[it], inv1);
            o1_p[idx[it]] = r1;
            if constexpr (COM_LN) lds_ln.u4[idx[it]] = r1;
            if constexpr (LEITURA2) o2_p[idx[it]] = escalar(m2[it], w2[it], inv2);
        }
    }

    if constexpr (COM_LN) {
        // LayerNorm de `out1` com a mesma partição e ordem de soma de `kernel_m5_layernorm_bf16` (256 threads, 0-ULP).
        constexpr int kPares = kDimOcultaM5 / 2;
        __shared__ float lds_soma[4];
        __shared__ float lds_var[4];
        __syncthreads();
        if (tid < 256) {
            float soma = 0.0f;
            #pragma unroll
            for (int i = tid; i < kPares; i += 256) {
                const uint32_t v = lds_ln.u32[i];
                soma += bf16_para_f32(static_cast<uint16_t>(v & 0xFFFFu)) + bf16_para_f32(static_cast<uint16_t>(v >> 16));
            }
            const float ws = reduzir_soma_wave64(soma);
            if (lane == 0) lds_soma[wid] = ws;
        }
        __syncthreads();
        const float mean = ((lds_soma[0] + lds_soma[2]) + (lds_soma[1] + lds_soma[3])) / static_cast<float>(kDimOcultaM5);
        if (tid < 256) {
            float var = 0.0f;
            #pragma unroll
            for (int i = tid; i < kPares; i += 256) {
                const uint32_t v = lds_ln.u32[i];
                const float da = bf16_para_f32(static_cast<uint16_t>(v & 0xFFFFu)) - mean;
                const float db = bf16_para_f32(static_cast<uint16_t>(v >> 16)) - mean;
                var = fmaf(da, da, fmaf(db, db, var));
            }
            const float wv = reduzir_soma_wave64(var);
            if (lane == 0) lds_var[wid] = wv;
        }
        __syncthreads();
        const float inv = rsqrtf(((lds_var[0] + lds_var[2]) + (lds_var[1] + lds_var[3])) / static_cast<float>(kDimOcultaM5) + ln_eps);
        auto ln_par = [&](uint32_t v, uint32_t pw, uint32_t pb) -> uint32_t {
            const float a = (bf16_para_f32(static_cast<uint16_t>(v & 0xFFFFu)) - mean) * inv *
                            bf16_para_f32(static_cast<uint16_t>(pw & 0xFFFFu)) + bf16_para_f32(static_cast<uint16_t>(pb & 0xFFFFu));
            const float b = (bf16_para_f32(static_cast<uint16_t>(v >> 16)) - mean) * inv *
                            bf16_para_f32(static_cast<uint16_t>(pw >> 16)) + bf16_para_f32(static_cast<uint16_t>(pb >> 16));
            return f32x2_para_bf16x2(a, b);
        };
        uint4* lo_p = reinterpret_cast<uint4*>(ln_out + base);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            if (it == 0 || tem1) {
                const uint4 v = lds_ln.u4[idx[it]];
                lo_p[idx[it]] = make_uint4(ln_par(v.x, lw[it].x, lb[it].x), ln_par(v.y, lw[it].y, lb[it].y),
                                           ln_par(v.z, lw[it].z, lb[it].z), ln_par(v.w, lw[it].w, lb[it].w));
            }
        }
    }
}

/** @brief Núcleo de `kernel_m5_wide_write_read_norm_bf16` para os ponteiros presentes na chamada. */
template <bool COM_LN>
static auto* escolher_wide_write_read_norm(bool escrita, bool extra, bool leitura2) {
    return extra ? (leitura2 ? kernel_m5_wide_write_read_norm_bf16<true, true, true, COM_LN> : kernel_m5_wide_write_read_norm_bf16<true, true, false, COM_LN>)
         : escrita ? (leitura2 ? kernel_m5_wide_write_read_norm_bf16<true, false, true, COM_LN> : kernel_m5_wide_write_read_norm_bf16<true, false, false, COM_LN>)
                   : (leitura2 ? kernel_m5_wide_write_read_norm_bf16<false, false, true, COM_LN> : kernel_m5_wide_write_read_norm_bf16<false, false, false, COM_LN>);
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

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(tok) * D);
    uint32_t* rp = (residual != nullptr) ? reinterpret_cast<uint32_t*>(residual + static_cast<int64_t>(tok) * D) : nullptr;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(tok) * D);

    __shared__ float lds_ss[4];

    if (D == kDimOcultaM5) {
        uint32_t xv[11], rv[11], wv[11], sv[11];
        #pragma unroll
        for (int s = 0; s < 11; ++s) {
            const int i = s * 256 + tid;
            xv[s] = xp[i];
            rv[s] = (rp != nullptr) ? rp[i] : 0u;
            wv[s] = wp[i];
        }
        __builtin_amdgcn_sched_barrier(0);

        float ss = 0.0f;
        #pragma unroll
        for (int s = 0; s < 11; ++s) {
            float a = bf16_para_f32(static_cast<uint16_t>(xv[s] & 0xFFFFu));
            float b = bf16_para_f32(static_cast<uint16_t>(xv[s] >> 16));
            if (rp != nullptr) {
                a = bf16_para_f32(f32_para_bf16(a + bf16_para_f32(static_cast<uint16_t>(rv[s] & 0xFFFFu))));
                b = bf16_para_f32(f32_para_bf16(b + bf16_para_f32(static_cast<uint16_t>(rv[s] >> 16))));
                const uint32_t pk = f32x2_para_bf16x2(a, b);
                rp[s * 256 + tid] = pk;
                sv[s] = pk;
            } else {
                sv[s] = xv[s];
            }
            ss = fmaf(a, a, fmaf(b, b, ss));
        }

        const float wsum = reduzir_soma_wave64(ss);
        if (lane == 0) lds_ss[wid] = wsum;
        __syncthreads();
        const float tot = (lds_ss[0] + lds_ss[2]) + (lds_ss[1] + lds_ss[3]);
        const float inv = rsqrtf(tot / static_cast<float>(kDimOcultaM5) + eps);

        #pragma unroll
        for (int s = 0; s < 11; ++s) {
            const float ya = bf16_para_f32(static_cast<uint16_t>(sv[s] & 0xFFFFu)) * inv *
                             bf16_para_f32(static_cast<uint16_t>(wv[s] & 0xFFFFu));
            const float yb = bf16_para_f32(static_cast<uint16_t>(sv[s] >> 16)) * inv *
                             bf16_para_f32(static_cast<uint16_t>(wv[s] >> 16));
            op[s * 256 + tid] = f32x2_para_bf16x2(ya, yb);
        }
        return;
    }

    const int pares = D >> 1;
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
 * @brief Soma dupla BF16 (`bf16(x1 + x2)`) + residual opcional in-place + RMSNorm BF16 em uma única passagem (`0-ULP`).
 *
 * Elimina kernels PyTorch eager `at::native::vectorized_elementwise_kernel` (`ffn_out.add_(sh_out)`) na camada MTP
 * (`B=1` e `B>1`, dentro e fora de HIP Graph), preservando os exatos pontos de arredondamento RTNE BF16 de
 * `bf16(bf16(x1 + x2) + residual)` e a árvore fixa de soma `reduzir_soma_wave64`.
 *
 * @param x1 Primeira parcela `[M, D]` BF16 (ex.: `ffn_out` do MoE roteado).
 * @param x2 Segunda parcela `[M, D]` BF16 (ex.: `sh_out` do especialista compartilhado).
 * @param residual Residual opcional `[M, D]` BF16 (atualizado in-place quando não-nulo).
 * @param w Peso RMSNorm `[D]` BF16.
 * @param out Saída normalizada `[M, D]` BF16.
 * @param eps Épsilon da RMSNorm.
 * @param M Número de tokens (`M >= 1`).
 * @param D Dimensão oculta par (`5632` usa caminho rápido 1-pass em registradores; demais dimensões pares usam laço genérico).
 * @llmdoc `256` threads (`4` waves, `Occ=4`), `60` VGPRs (`<= 128`), `0` AGPR, `0` spill, `0` `private_seg`, `0` `ds_bpermute`.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_add2_rmsnorm_bf16(
    const uint16_t* __restrict__ x1,
    const uint16_t* __restrict__ x2,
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

    const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(x1 + static_cast<int64_t>(tok) * D);
    const uint32_t* xp2 = reinterpret_cast<const uint32_t*>(x2 + static_cast<int64_t>(tok) * D);
    uint32_t* rp = (residual != nullptr) ? reinterpret_cast<uint32_t*>(residual + static_cast<int64_t>(tok) * D) : nullptr;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(tok) * D);

    __shared__ float lds_ss[4];

    if (D == kDimOcultaM5) {
        uint32_t v1[11], v2[11], rv[11], wv[11], sv[11];
        #pragma unroll
        for (int s = 0; s < 11; ++s) {
            const int i = s * 256 + tid;
            v1[s] = xp1[i];
            v2[s] = xp2[i];
            rv[s] = (rp != nullptr) ? rp[i] : 0u;
            wv[s] = wp[i];
        }
        __builtin_amdgcn_sched_barrier(0);

        float ss = 0.0f;
        #pragma unroll
        for (int s = 0; s < 11; ++s) {
            float a = bf16_para_f32(f32_para_bf16(
                bf16_para_f32(static_cast<uint16_t>(v1[s] & 0xFFFFu)) +
                bf16_para_f32(static_cast<uint16_t>(v2[s] & 0xFFFFu))
            ));
            float b = bf16_para_f32(f32_para_bf16(
                bf16_para_f32(static_cast<uint16_t>(v1[s] >> 16)) +
                bf16_para_f32(static_cast<uint16_t>(v2[s] >> 16))
            ));
            if (rp != nullptr) {
                a = bf16_para_f32(f32_para_bf16(a + bf16_para_f32(static_cast<uint16_t>(rv[s] & 0xFFFFu))));
                b = bf16_para_f32(f32_para_bf16(b + bf16_para_f32(static_cast<uint16_t>(rv[s] >> 16))));
                const uint32_t pk = f32x2_para_bf16x2(a, b);
                rp[s * 256 + tid] = pk;
                sv[s] = pk;
            } else {
                sv[s] = f32x2_para_bf16x2(a, b);
            }
            ss = fmaf(a, a, fmaf(b, b, ss));
        }

        const float wsum = reduzir_soma_wave64(ss);
        if (lane == 0) lds_ss[wid] = wsum;
        __syncthreads();
        const float tot = (lds_ss[0] + lds_ss[2]) + (lds_ss[1] + lds_ss[3]);
        const float inv = rsqrtf(tot / static_cast<float>(kDimOcultaM5) + eps);

        #pragma unroll
        for (int s = 0; s < 11; ++s) {
            const float ya = bf16_para_f32(static_cast<uint16_t>(sv[s] & 0xFFFFu)) * inv *
                             bf16_para_f32(static_cast<uint16_t>(wv[s] & 0xFFFFu));
            const float yb = bf16_para_f32(static_cast<uint16_t>(sv[s] >> 16)) * inv *
                             bf16_para_f32(static_cast<uint16_t>(wv[s] >> 16));
            op[s * 256 + tid] = f32x2_para_bf16x2(ya, yb);
        }
        return;
    }

    const int pares = D >> 1;
    float ss = 0.0f;
    for (int i = tid; i < pares; i += 256) {
        const uint32_t x1v = xp1[i];
        const uint32_t x2v = xp2[i];
        float a = bf16_para_f32(f32_para_bf16(
            bf16_para_f32(static_cast<uint16_t>(x1v & 0xFFFFu)) +
            bf16_para_f32(static_cast<uint16_t>(x2v & 0xFFFFu))
        ));
        float b = bf16_para_f32(f32_para_bf16(
            bf16_para_f32(static_cast<uint16_t>(x1v >> 16)) +
            bf16_para_f32(static_cast<uint16_t>(x2v >> 16))
        ));
        if (rp != nullptr) {
            const uint32_t rvv = rp[i];
            a = bf16_para_f32(f32_para_bf16(a + bf16_para_f32(static_cast<uint16_t>(rvv & 0xFFFFu))));
            b = bf16_para_f32(f32_para_bf16(b + bf16_para_f32(static_cast<uint16_t>(rvv >> 16))));
            rp[i] = f32x2_para_bf16x2(a, b);
        }
        ss = fmaf(a, a, fmaf(b, b, ss));
    }

    const float wsum = reduzir_soma_wave64(ss);
    if (lane == 0) lds_ss[wid] = wsum;
    __syncthreads();
    const float tot = (lds_ss[0] + lds_ss[2]) + (lds_ss[1] + lds_ss[3]);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);

    for (int i = tid; i < pares; i += 256) {
        float sa, sb;
        if (rp != nullptr) {
            const uint32_t sv = rp[i];
            sa = bf16_para_f32(static_cast<uint16_t>(sv & 0xFFFFu));
            sb = bf16_para_f32(static_cast<uint16_t>(sv >> 16));
        } else {
            const uint32_t x1v = xp1[i];
            const uint32_t x2v = xp2[i];
            sa = bf16_para_f32(f32_para_bf16(
                bf16_para_f32(static_cast<uint16_t>(x1v & 0xFFFFu)) +
                bf16_para_f32(static_cast<uint16_t>(x2v & 0xFFFFu))
            ));
            sb = bf16_para_f32(f32_para_bf16(
                bf16_para_f32(static_cast<uint16_t>(x1v >> 16)) +
                bf16_para_f32(static_cast<uint16_t>(x2v >> 16))
            ));
        }
        const uint32_t wv = wp[i];
        const float ya = sa * inv * bf16_para_f32(static_cast<uint16_t>(wv & 0xFFFFu));
        const float yb = sb * inv * bf16_para_f32(static_cast<uint16_t>(wv >> 16));
        op[i] = f32x2_para_bf16x2(ya, yb);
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

// ============================================================================
// 3. GATED DELTAPRODUCT (GDP): CONV1D K=4 + HOUSEHOLDER-3 + MAMBA2 ONORM
// ============================================================================

/**
 * @brief Recorrência Gated DeltaProduct (Householder-3) em FP32 com estado `S` 100% em registradores, 1 wave64/CTA, ZERO LDS e ZERO barreiras!
 *
 * Grid: `(40 * 8 = 320, B)` — 8 CTAs por cabeça (`v_tile = 0..7`, cada CTA possui 8 linhas V × 128 cols K = 1024 floats!).
 * CTA = `64` threads (`1` única wave64: `4` grupos × `16` threads/linha -> cada thread mantém `2` linhas V × `8` floats de `S[v, k]` em VGPRs!).
 * Elimina 100% das `2 * T` barreiras `__syncthreads()` e 100% da LDS (leituras `uint4` de `q`/`k` direto do cache L1/MALL),
 * reutiliza `q`, `k`, `k_norm`, `q_norm`, `g_dec` e `beta` em 2 linhas V simultâneas e satura todos os 256 CUs mesmo em `B=1` (`320` CTAs)!
 *
 * @param qkv_conv Saída da conv1d `[B * T, stride_qkv]` BF16 (`q[5120] | k[15360] | v[7680]`).
 * @param stride_qkv Passo em elementos BF16 entre tokens de `qkv_conv` (`28160` no prefill, `30880` no decode).
 * @param decay_raw Logits de decaimento `[B * T, stride_db]` BF16 (40 colunas).
 * @param beta_raw Logits beta `[B * T, stride_db]` BF16 (120 colunas = `[40, 3]`).
 * @param stride_db Passo em elementos BF16 entre tokens de `decay_raw` e `beta_raw` (`160` no prefill, `30880` no decode).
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
    int stride_qkv,
    const uint16_t* __restrict__ decay_raw,
    const uint16_t* __restrict__ beta_raw,
    int stride_db,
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
        const uint16_t* qkv_t = qkv_conv + static_cast<int64_t>(tok) * stride_qkv;

        // Decaimento do token (aplicado apenas em hh == 0)
        float dx = bf16_para_f32(decay_raw[static_cast<int64_t>(tok) * stride_db + h]) + dtb;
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

            float bh_log = bf16_para_f32(beta_raw[static_cast<int64_t>(tok) * stride_db + h * 3 + hh]);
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
static constexpr int kGdpWySubLoteToks = 1024;                                              // Sub-lote <= 1024 tokens: ws = 177.7 MiB < 256 MiB MALL!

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

    // LDS total = 24,768 + 9,408 + 4,352 + 768 = 39,296 B <= 40,960 B -> 4 CTAs/CU (16 waves/CU)!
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

    constexpr float kLog2E = 1.4426950408889634f;
    auto exp_fast_f32 = [](float x) -> float {
        return exp2f(x * kLog2E);
    };

    // 1. Prólogo pipelined 2x2: dispara decay, beta, Q e K0 juntos (<= 124 VGPRs, 46 SGPRs, 0 spill, Occ=4!)
    uint16_t alog_u = 0u, dtb_u = 0u, dec_u = 0u, bet_u = 0u;
    if (wave == 0 && lane < B_c) {
        alog_u = a_log[h];
        dtb_u  = dt_bias[h];
        dec_u  = decay_raw[static_cast<int64_t>(t_start + lane) * stride_dec + h];
    }
    if (wave == 1 && lane < M_c) {
        const int t_loc = lane / 3;
        const int hh = lane - t_loc * 3;
        bet_u = beta_raw[static_cast<int64_t>(t_start + t_loc) * stride_bet + h * 3 + hh];
    }
    uint4 q_raw  = make_uint4(0u, 0u, 0u, 0u);
    uint4 k_raw0 = make_uint4(0u, 0u, 0u, 0u);
    const uint16_t* qkv_t_grp = (grp16 < B_c)
        ? (qkv_conv + static_cast<int64_t>(t_start + grp16) * 28160LL)
        : nullptr;
    if (qkv_t_grp != nullptr) {
        q_raw  = carregar_u4_nt(reinterpret_cast<const uint4*>(qkv_t_grp + h * 128) + k_lane);
        k_raw0 = carregar_u4_nt(reinterpret_cast<const uint4*>(qkv_t_grp + 5120 + (h * 3 + 0) * 128) + k_lane);
    }

    // 1.1 Wave 0: G, expG e expG_end via readlane 0-ULP (zero barreira intra-wave); Wave 1: beta em paralelo!
    if (wave == 0) {
        float lg = 0.0f;
        if (lane < B_c) {
            const float exp_alog = expf(bf16_para_f32(alog_u));
            const float dx = bf16_para_f32(dec_u) + bf16_para_f32(dtb_u);
            const float sp = (dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx;
            lg = fmaxf(-exp_alog * sp, lower_bound);
        }
        float acc_tot = 0.0f;
        float gt = 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float vt = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(lg), t));
            acc_tot += vt;
            if (t == lane) gt = acc_tot;
        }
        if (lane == 0) {
            ws_slot[kGdpWyOffGEnd] = expf(acc_tot);
        }
        if (lane < 16) {
            const bool ativo = (lane < B_c);
            const float eg  = ativo ? exp_fast_f32(gt) : 0.0f;
            const float ege = ativo ? exp_fast_f32(acc_tot - gt) : 0.0f;
            lds_G[lane * 3 + 0] = gt;
            lds_G[lane * 3 + 1] = gt;
            lds_G[lane * 3 + 2] = gt;
            lds_expG[lane * 3 + 0] = eg;
            lds_expG[lane * 3 + 1] = eg;
            lds_expG[lane * 3 + 2] = eg;
            lds_expG_end[lane * 3 + 0] = ege;
            lds_expG_end[lane * 3 + 1] = ege;
            lds_expG_end[lane * 3 + 2] = ege;
        }
    } else if (wave == 1) {
        if (lane < 48) {
            float b_val = 0.0f;
            if (lane < M_c) {
                b_val = 1.0f / (1.0f + expf(-bf16_para_f32(bet_u)));
            }
            lds_beta[lane] = b_val;
        }
    }

    // 1.2 Dispara K1 e K2 enquanto normaliza Q_hat e K0 (DPP16 bit-exato, latência HBM oculta)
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

    if (qkv_t_grp != nullptr) {
        uint4 k_raw1 = carregar_u4_nt(reinterpret_cast<const uint4*>(qkv_t_grp + 5120 + (h * 3 + 1) * 128) + k_lane);
        uint4 k_raw2 = carregar_u4_nt(reinterpret_cast<const uint4*>(qkv_t_grp + 5120 + (h * 3 + 2) * 128) + k_lane);

        float v0[8], v1[8];
        unpack_u4_bf16(q_raw, v0);
        unpack_u4_bf16(k_raw0, v1);
        float n0 = 0.0f, n1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            n0 = fmaf(v0[i], v0[i], n0);
            n1 = fmaf(v1[i], v1[i], n1);
        }
        const float q_inv  = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(n0)) + 1e-6f) * kQScale;
        const float k0_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(n1)) + 1e-6f);
        const int c_off = k_lane * 8;
        const int m0 = grp16 * 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            lds_qa.q[grp16][c_off + i]  = v0[i] * q_inv;
            lds_kv.k[m0 + 0][c_off + i] = v1[i] * k0_inv;
        }

        unpack_u4_bf16(k_raw1, v0);
        unpack_u4_bf16(k_raw2, v1);
        n0 = 0.0f;
        n1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            n0 = fmaf(v0[i], v0[i], n0);
            n1 = fmaf(v1[i], v1[i], n1);
        }
        const float k1_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(n0)) + 1e-6f);
        const float k2_inv = rsqrtf(broadcast_dpp16(reduzir_soma_dpp16(n1)) + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            lds_kv.k[m0 + 1][c_off + i] = v0[i] * k1_inv;
            lds_kv.k[m0 + 2][c_off + i] = v1[i] * k2_inv;
        }
    } else {
        const int c_off = k_lane * 8;
        const int m0 = grp16 * 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            lds_qa.q[grp16][c_off + i]     = 0.0f;
            lds_kv.k[m0 + 0][c_off + i]    = 0.0f;
            lds_kv.k[m0 + 1][c_off + i]    = 0.0f;
            lds_kv.k[m0 + 2][c_off + i]    = 0.0f;
        }
    }
    __syncthreads();

    // Fase A: Q_intra nas waves 0..2 (2 acumuladores intercalados) + Q_dec branchless na wave 3
    if (wave < 3) {
        const int bj = wave;
        const int c_base = bj * 16;
        F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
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
            const float val = (t < B_c && j <= 3 * t + 2)
                ? (exp_fast_f32(lds_G[3 * t + 2] - g_j) * acc[reg])
                : 0.0f;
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
        // Branchless: lds_expG[3*off16+2] e lds_qa.q[off16] já são +0.0f para off16 >= B_c
        float4* ws_qdec4 = reinterpret_cast<float4*>(ws_slot + kGdpWyOffWQ + 3 * 32 * 64);
        const float eg_q = lds_expG[3 * off16 + 2];
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            const int k0 = kp * 16 + grupo;
            ws_qdec4[kp * 64 + lane] = make_float4(
                lds_qa.q[off16][k0 +  0] * eg_q,
                lds_qa.q[off16][k0 +  4] * eg_q,
                lds_qa.q[off16][k0 +  8] * eg_q,
                lds_qa.q[off16][k0 + 12] * eg_q
            );
        }
    }
    __syncthreads();

    // Fase B: Triângulo inferior de (I + A) em lds_qa.a (waves 0..2) + K_end branchless na wave 3
    auto calc_A_bloco = [&](int bi, int bj) {
        const int r_base = bi * 16;
        const int c_base = bj * 16;
        F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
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
        float ege_jp[3][4];
        #pragma unroll
        for (int jp = 0; jp < 3; ++jp) {
            const int m0 = jp * 16 + grupo;
            ege_jp[jp][0] = lds_expG_end[m0 +  0];
            ege_jp[jp][1] = lds_expG_end[m0 +  4];
            ege_jp[jp][2] = lds_expG_end[m0 +  8];
            ege_jp[jp][3] = lds_expG_end[m0 + 12];
        }
        #pragma unroll 2
        for (int kt = 0; kt < 8; ++kt) {
            const int c_col = kt * 16 + off16;
            #pragma unroll
            for (int jp = 0; jp < 3; ++jp) {
                const int m0 = jp * 16 + grupo;
                ws_kend4[(kt * 3 + jp) * 64 + lane] = make_float4(
                    lds_kv.k[m0 +  0][c_col] * ege_jp[jp][0],
                    lds_kv.k[m0 +  4][c_col] * ege_jp[jp][1],
                    lds_kv.k[m0 +  8][c_col] * ege_jp[jp][2],
                    lds_kv.k[m0 + 12][c_col] * ege_jp[jp][3]
                );
            }
        }
    }
    __syncthreads();

    // Dispara prefetch de V [48, 64] antes da inversão triangular (máxima janela de overlap HBM)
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

    // Fase C: Escala lds_kv.k branchless + Estágio 1 de inversão triangular 16x16 mantendo t_col em VGPRs (0-ULP)
    {
        const int r_ld = tid >> 5;   // 0..7
        const int c4 = tid & 31;     // 0..31
        #pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int m = step * 8 + r_ld;
            const float e_dec = lds_expG[m];
            lds_kv.k[m][c4 * 4 + 0] *= e_dec;
            lds_kv.k[m][c4 * 4 + 1] *= e_dec;
            lds_kv.k[m][c4 * 4 + 2] *= e_dec;
            lds_kv.k[m][c4 * 4 + 3] *= e_dec;
        }
    }

    if (wave < 3 && grupo == 0) {
        const int b0 = wave * 16;
        const int j_loc = off16;
        float t_col[16];
        #pragma unroll
        for (int i_loc = 1; i_loc < 16; ++i_loc) {
            float acc = 0.0f;
            if (j_loc < i_loc) {
                acc = lds_qa.a[b0 + i_loc][b0 + j_loc];
                #pragma unroll
                for (int p = 1; p < i_loc; ++p) {
                    if (j_loc < p) {
                        acc = fmaf(lds_qa.a[b0 + i_loc][b0 + p], t_col[p], acc);
                    }
                }
                t_col[i_loc] = -acc;
            }
        }
        #pragma unroll
        for (int i_loc = 1; i_loc < 16; ++i_loc) {
            if (j_loc < i_loc) {
                lds_qa.a[b0 + j_loc][b0 + i_loc] = t_col[i_loc];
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
        finalizar_bloco_T(br, bc, wave, mfma_L_Tdiag(br, bc, F32x4{0.0f, 0.0f, 0.0f, 0.0f}));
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

    // Materializa T = (I + A)^{-1} @ diag(beta) em 2 rajadas branchless (zera i < j, eliminando laços separados de diagonal!)
    float tv[12];
    float b_j = 0.0f;
    if (lane < 48) {
        b_j = lds_beta[lane];
        #pragma unroll
        for (int r_step = 0; r_step < 12; ++r_step) {
            tv[r_step] = lds_qa.a[lane][r_step * 4 + wave];
        }
    }
    __syncthreads();
    if (lane < 48) {
        #pragma unroll
        for (int r_step = 0; r_step < 12; ++r_step) {
            const int i = r_step * 4 + wave;
            const float base = (i > lane) ? tv[r_step] : ((i == lane) ? 1.0f : 0.0f);
            lds_qa.a[i][lane] = base * b_j;
        }
    }
    __syncthreads();

    // Fase D: W_chunk [3 br, 8 k-packs, 64 lanes] float4 = T @ K_dec via MFMA FP32 (2 colunas bc intercaladas)
    float4* ws_wq4 = reinterpret_cast<float4*>(ws_slot + kGdpWyOffWQ);
    {
        const int bc0 = wave * 2 + 0;
        const int bc1 = wave * 2 + 1;
        const int c_base0 = bc0 * 16;
        const int c_base1 = bc1 * 16;
        #pragma unroll 1
        for (int br = 0; br < 3; ++br) {
            const int r_base = br * 16;
            F32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
            F32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k0 = 0; k0 < r_base + 16; k0 += 4) {
                const float a  = lds_qa.a[r_base + off16][k0 + grupo];
                const float b0 = lds_kv.k[k0 + grupo][c_base0 + off16];
                const float b1 = lds_kv.k[k0 + grupo][c_base1 + off16];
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
        #pragma unroll 1
        for (int br = 0; br < 3; ++br) {
            const int r_base = br * 16;
            F32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k0 = 0; k0 < r_base + 16; k0 += 4) {
                const float a = lds_qa.a[r_base + off16][k0 + grupo];
                const float b = lds_kv.v[k0 + grupo][c_base + off16];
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
 * Cada CTA `(h, vt)` com 512 threads (8 waves simétricas = 2 waves/SIMD para esconder latência HBM/LDS/MFMA)
 * mantém em LDS a fatia `S_sub^T [128, 16]` (lida 1x no prólogo, gravada 1x no epílogo):
 * - Passo 1 (split-K em 2 metades de 64): 8 waves = 4 blocos de linha (`W[0..47], Q_dec[0..15]`) × 2 metades K
 *   -> 16 MFMAs/wave com 2 acumuladores independentes intercalados.
 * - Passo 2+3: cada uma das 8 waves atualiza 1 bloco K de 16 de `S_sub^T` (12 MFMAs), enquanto apenas a wave 6
 *   pré-carrega `Q_intra`, computa `O_chunk` e emite `out_f32` em escrita `float4` coalescida via LDS.
 *
 * @param workspace_f32 Workspace produzido por `kernel_m5_gdp_wy_prep_f32` `[40, n_chunks, 18192]` FP32.
 * @param S_pool Pool de estados recorrentes `[max_slots, 40, 64, 128]` FP32 (atualizado in-place).
 * @param slot Índice do slot de estado em `S_pool`.
 * @param out_f32 Saída bruta `[L, 40, 64]` FP32 (consumida por `kernel_m5_mamba2_onorm_bf16`).
 * @param L Comprimento da sequência (`L >= 1`).
 * @llmdoc Grid `(40, 4)` (40 % 8 == 0 -> 4 `vt` da mesma cabeça no mesmo XCD/L2), Block `512` (8 waves = 2 waves/SIMD),
 *         `16.3 KiB` LDS, 88 VGPRs (`<= 128`), 30 SGPRs, 0 AGPR, 0 spill, 0 `private_seg`, 0 `ds_bpermute`.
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

    // Prefetch contínuo de 1 iteração inteira; apenas wave 6 carrega Q_intra (evita 21 cargas VMEM inúteis/chunk)
    const float* ws_c = workspace_f32 + (static_cast<int64_t>(h) * n_chunks) * kGdpWyChunkFloats;
    const int wq_off = kGdpWyOffWQ / 4 + (row_blk * 8 + k_half * 4) * 64 + lane;
    const int ke_off = kGdpWyOffKEnd / 4 + wave * 3 * 64 + lane;
    const int qi_off = kGdpWyOffQIntra / 4 + lane;
    const int u_off  = kGdpWyOffU / 4 + (vt * 3 + row_blk) * 64 + lane;
    const bool usa_u = (k_half == 0) && (row_blk < 3);

    float4 wq[4], ke[3], qi[3];
    float4 u_cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto pedir_wq = [&](int i) { wq[i] = reinterpret_cast<const float4*>(ws_c)[wq_off + i * 64]; };
    auto pedir_u = [&]() {
        if (usa_u) u_cur = reinterpret_cast<const float4*>(ws_c)[u_off];
    };
    auto pedir_ke = [&](int i) { ke[i] = reinterpret_cast<const float4*>(ws_c)[ke_off + i * 64]; };
    auto pedir_qi = [&](int i) { qi[i] = reinterpret_cast<const float4*>(ws_c)[qi_off + i * 64]; };
    #pragma unroll
    for (int i = 0; i < 4; ++i) pedir_wq(i);
    pedir_u();
    #pragma unroll
    for (int i = 0; i < 3; ++i) pedir_ke(i);
    if (wave == 6) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) pedir_qi(i);
    }
    float g_end = ws_c[kGdpWyOffGEnd];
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
        if (c + 1 < n_chunks) ws_c += kGdpWyChunkFloats;

        // Passo 1: 16 MFMAs com 2 acumuladores intercalados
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
        mfma_dual(wq[0], k_base_half +  0, wq[2], k_base_half + 32);
        mfma_dual(wq[1], k_base_half + 16, wq[3], k_base_half + 48);
        #pragma unroll
        for (int i = 0; i < 4; ++i) pedir_wq(i);
        F32x4 acc_half = acc0 + acc1;

        if (k_half == 1) {
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                lds_wq_half[row_blk][4 * grupo + reg][off16] = acc_half[reg];
            }
        }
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
        pedir_u();
        __syncthreads();

        // Passo 2+3: 12 MFMAs/wave de S; wave 6 intercala 12 MFMAs de O_chunk + escrita float4 coalescida
        F32x4 acc_s = {0.0f, 0.0f, 0.0f, 0.0f};
        if (wave == 6) {
            F32x4 acc_o = acc_half;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                const float4 k4 = ke[i], q4 = qi[i];
                const int jb = i * 16;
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
                pedir_qi(i);
            }
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                lds_wq_half[3][4 * grupo + reg][off16] = acc_o[reg];
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            const int t_sub = lane >> 2;
            const int v4 = (lane & 3) * 4;
            const int tok = c * kGdpWyChunkToks + t_sub;
            if (tok < L) {
                float4* dst4 = reinterpret_cast<float4*>(
                    out_f32 + (static_cast<int64_t>(tok) * kGdpCabecasM5 + h) * kGdpDimVM5 + v_base + v4
                );
                *dst4 = make_float4(
                    lds_wq_half[3][t_sub][v4 + 0],
                    lds_wq_half[3][t_sub][v4 + 1],
                    lds_wq_half[3][t_sub][v4 + 2],
                    lds_wq_half[3][t_sub][v4 + 3]
                );
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                const float4 k4 = ke[i];
                const int jb = i * 16;
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.x, lds_unew[jb +  0 + grupo][off16], acc_s, 0, 0, 0);
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.y, lds_unew[jb +  4 + grupo][off16], acc_s, 0, 0, 0);
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.z, lds_unew[jb +  8 + grupo][off16], acc_s, 0, 0, 0);
                acc_s = __builtin_amdgcn_mfma_f32_16x16x4f32(k4.w, lds_unew[jb + 12 + grupo][off16], acc_s, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int i = 0; i < 3; ++i) pedir_ke(i);

        const int dk0 = wave * 16;
        #pragma unroll
        for (int reg = 0; reg < 4; ++reg) {
            const float sn = fmaf(s_reg[reg], g_end, acc_s[reg]);
            s_reg[reg] = sn;
            lds_S[dk0 + 4 * grupo + reg][off16] = sn;
        }
        g_end = ws_c[kGdpWyOffGEnd];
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
    int n_splits,
    int q_stride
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

    const uint16_t* qh = q_bf16 + static_cast<int64_t>(tok) * q_stride + h * kDsaDimCabM5;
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
 * @brief GEMV BF16 para decode `M = 1` com `N > 2048`: anel de dois passos de peso em voo por wave.
 *
 * Grid: `ceil(N / 8)`, CTA = `256` threads (`8` meias-waves, uma linha de `W` por meia-wave).
 * Cada passo soma 256 colunas por linha e pede o passo seguinte logo depois de consumir o anterior, sem esperar a rajada inteira.
 * `X` é pedido de uma vez e fica na LDS quando `K <= 8192`; acima disso cada passo lê o seu trecho junto com o peso.
 *
 * @param X Ativação `[K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C Saída `[N]` BF16.
 * @param N Linhas de W.
 * @param K Dimensão interna (múltiplo de 512).
 * @param aplicar_relu2 `1` para aplicar `clamped_relu2` no epílogo, `0` para saída linear.
 * @param clamp_scale Escala do `clamped_relu2`.
 * @llmdoc Mesma ordem de soma por linha da versão em rajada (bit a bit igual); laço sem desvio interno e sem `vmcnt(0)`.
 */
template <bool kXNaLds>
__device__ __forceinline__ void corpo_gemv_bf16_nt(
    const int bx,
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale
) {
    const int n_base = bx * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 5;      // 0..7
    const int lane32 = tid & 31;  // 0..31
    const int k_u4 = K >> 3;
    const int passos = K >> 8;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);

    __shared__ uint4 lds_x[kXNaLds ? 1024 : 1]; // até 8192 BF16 = 16 KiB
    uint4 px[4];
    if constexpr (kXNaLds) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (tid + q * 256 < k_u4) px[q] = x4[tid + q * 256];
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    struct Passo {
        uint4 w;
        uint4 x;
    };
    const int linha = n_base + hw;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(min(linha, N - 1)) * K) + lane32;
    float acc = 0.0f;
    const auto pedir = [&](Passo& p, int j) __attribute__((always_inline)) {
        if constexpr (!kXNaLds) p.x = x4[lane32 + j * 32];
        p.w = carregar_u4_nt(w4 + j * 32);
        __builtin_amdgcn_sched_barrier(0);
    };
    const auto somar = [&](const Passo& p, int j) __attribute__((always_inline)) {
        uint4 x;
        if constexpr (kXNaLds) x = lds_x[lane32 + j * 32];
        else x = p.x;
        acc = dot2_bf16x2_f32(x.x, p.w.x, acc);
        acc = dot2_bf16x2_f32(x.y, p.w.y, acc);
        acc = dot2_bf16x2_f32(x.z, p.w.z, acc);
        acc = dot2_bf16x2_f32(x.w, p.w.w, acc);
        asm volatile("" : "+v"(acc)); // impede que as somas afundem e estendam a vida dos pesos
    };

    Passo p0, p1;
    pedir(p0, 0);
    pedir(p1, 1);
    if constexpr (kXNaLds) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (tid + q * 256 < k_u4) {
                uint4& destino = lds_x[tid + q * 256];
                destino.x = px[q].x;
                destino.y = px[q].y;
                destino.z = px[q].z;
                destino.w = px[q].w;
            }
        }
        __syncthreads();
    }
    #pragma unroll 1
    for (int j = 2; j < passos; j += 2) {
        somar(p0, j - 2);
        pedir(p0, j);
        somar(p1, j - 1);
        pedir(p1, j + 1);
    }
    somar(p0, passos - 2);
    somar(p1, passos - 1);

    const float inv_clamp = 1.0f / clamp_scale;
    const float s = reduzir_soma_halfwave32(acc);
    if (lane32 == 0 && linha < N) {
        C[linha] = aplicar_relu2 ? ativacao_clamped_relu2_bf16(s, clamp_scale, inv_clamp) : f32_para_bf16(s);
    }
}

template <bool kXNaLds>
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemv_bf16_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale
) {
    corpo_gemv_bf16_nt<kXNaLds>(static_cast<int>(blockIdx.x), X, W, C, N, K, aplicar_relu2, clamp_scale);
}

/**
 * @brief GEMV `BF16 -> FP32` não temporal `0-ULP` com a exata ordem associativa de `kernel_m5_poda2_refinar_eval_cands_bf16`.
 *
 * @tparam kXNaLds Quando `true` (`K <= 8192`), carrega `X` uma vez em `16 KiB` de LDS (`Occ = 4`).
 * @param X Entrada `[1, K]` BF16.
 * @param W Matriz de pesos `[N, K]` BF16 lida via `carregar_u4_nt` sem poluir o MALL de `256 MiB`.
 * @param C Saída `[N]` FP32 exata (sem arredondamento intermediário a BF16).
 * @param N Número de linhas de `W` (`262144` na cabeça LM).
 * @param K Dimensão interna (múltiplo de `8`).
 * @llmdoc `1` CTA (`256` threads) por linha com `dot2_bf16x2_f32` + `reduzir_soma_wave64` + `(lds_w[0]+lds_w[2])+(lds_w[1]+lds_w[3])`,
 *         reproduzindo bit a bit (`0-ULP`) o logit FP32 calculado por `kernel_m5_poda2_refinar_eval_cands_bf16`.
 */
template <bool kXNaLds>
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemv_bf16_f32_poda2_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ C,
    int N,
    int K
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;
    const int k_u4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    __shared__ uint4 lds_x[kXNaLds ? 1024 : 1];
    __shared__ float lds_w[4];
    if constexpr (kXNaLds) {
        for (int i = tid; i < k_u4; i += 256) {
            lds_x[i] = x4[i];
        }
        __syncthreads();
    }
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * K);
    float acc = 0.0f;
    for (int i = tid; i < k_u4; i += 256) {
        const uint4 xv = kXNaLds ? lds_x[i] : x4[i];
        const uint4 wv = carregar_u4_nt(w4 + i);
        acc = dot2_bf16x2_f32(xv.x, wv.x, acc);
        acc = dot2_bf16x2_f32(xv.y, wv.y, acc);
        acc = dot2_bf16x2_f32(xv.z, wv.z, acc);
        acc = dot2_bf16x2_f32(xv.w, wv.w, acc);
    }
    const float ws = reduzir_soma_wave64(acc);
    if (lane == 0) {
        lds_w[wid] = ws;
    }
    __syncthreads();
    if (tid == 0) {
        C[row] = (lds_w[0] + lds_w[2]) + (lds_w[1] + lds_w[3]);
    }
}

/**
 * @brief GEMM skinny `BF16 -> FP32` não temporal `0-ULP` (`4` linhas de `W` × `1..kMCap` linhas de `X` por CTA).
 *
 * @tparam kMCap Capacidade de linhas de `X` acumuladas em registradores num único passe (`4`, `8` ou `16`).
 * @param X Entrada `[M, K]` BF16 (`<= 180 KiB` em `M <= 16`, residente em L1/L2 e reutilizada `4x` em registradores).
 * @param W Matriz de pesos `[N, K]` BF16 lida uma única vez via `carregar_u4_nt` sem poluir o MALL de `256 MiB`.
 * @param C Saída `[M, N]` FP32 exata (sem arredondamento intermediário a BF16).
 * @param M Número de linhas ativas de `X` (`1 <= M <= kMCap`).
 * @param N Número de linhas de `W` (`262144` na cabeça LM; aceita `N` arbitrário com guarda de cauda).
 * @param K Dimensão interna (múltiplo de `8`).
 * @llmdoc `1` CTA (`256` threads, `Occ = 4`, `<= 1 KiB` LDS, `<= 128` VGPRs, `0` spill, `0 ds_bpermute`) processa `4` linhas
 *         de `W` simultaneamente (`Grid = ceil(N / 4)`), cortando em `4x` a releitura L1 de `X` e preservando para cada par `(r, m)`
 *         a exata árvore `dot2_bf16x2_f32` + `reduzir_soma_wave64` + `(lds_w[0]+lds_w[2])+(lds_w[1]+lds_w[3])` (`0-ULP` bit-exato).
 */
template <int kMCap>
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_f32_poda2_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ C,
    int M,
    int N,
    int K
) {
    static_assert(kMCap == 4 || kMCap == 8 || kMCap == 16, "invalid kMCap");
    constexpr int kNRows = 4;
    const int row_base = static_cast<int>(blockIdx.x) * kNRows;
    if (row_base >= N) return;
    const int n_rows = (N - row_base < kNRows) ? (N - row_base) : kNRows;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;
    const int k_u4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4_base = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row_base) * K);
    __shared__ float lds_w[kNRows][kMCap][4];

    float acc[kNRows][kMCap];
    #pragma unroll
    for (int r = 0; r < kNRows; ++r) {
        #pragma unroll
        for (int m = 0; m < kMCap; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    if (n_rows == kNRows) {
        for (int i = tid; i < k_u4; i += 256) {
            const uint4* wp = w4_base + i;
            asm volatile("" : "+v"(wp));
            uint4 wv[kNRows];
            #pragma unroll
            for (int r = 0; r < kNRows; ++r) {
                wv[r] = carregar_u4_nt(wp);
                wp += k_u4;
            }
            const uint4* xp = x4 + i;
            asm volatile("" : "+v"(xp));
            #pragma unroll
            for (int m = 0; m < kMCap; ++m) {
                if (m < M) {
                    const uint4 xv = *xp;
                    #pragma unroll
                    for (int r = 0; r < kNRows; ++r) {
                        acc[r][m] = dot2_bf16x2_f32(xv.x, wv[r].x, acc[r][m]);
                        acc[r][m] = dot2_bf16x2_f32(xv.y, wv[r].y, acc[r][m]);
                        acc[r][m] = dot2_bf16x2_f32(xv.z, wv[r].z, acc[r][m]);
                        acc[r][m] = dot2_bf16x2_f32(xv.w, wv[r].w, acc[r][m]);
                    }
                }
                xp += k_u4;
            }
        }
    } else {
        for (int i = tid; i < k_u4; i += 256) {
            const uint4* wp = w4_base + i;
            asm volatile("" : "+v"(wp));
            uint4 wv[kNRows];
            #pragma unroll
            for (int r = 0; r < kNRows; ++r) {
                wv[r] = (r < n_rows) ? carregar_u4_nt(wp) : make_uint4(0u, 0u, 0u, 0u);
                wp += k_u4;
            }
            const uint4* xp = x4 + i;
            asm volatile("" : "+v"(xp));
            #pragma unroll
            for (int m = 0; m < kMCap; ++m) {
                if (m < M) {
                    const uint4 xv = *xp;
                    #pragma unroll
                    for (int r = 0; r < kNRows; ++r) {
                        acc[r][m] = dot2_bf16x2_f32(xv.x, wv[r].x, acc[r][m]);
                        acc[r][m] = dot2_bf16x2_f32(xv.y, wv[r].y, acc[r][m]);
                        acc[r][m] = dot2_bf16x2_f32(xv.z, wv[r].z, acc[r][m]);
                        acc[r][m] = dot2_bf16x2_f32(xv.w, wv[r].w, acc[r][m]);
                    }
                }
                xp += k_u4;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < kNRows; ++r) {
        if (r < n_rows) {
            #pragma unroll
            for (int m = 0; m < kMCap; ++m) {
                if (m < M) {
                    const float ws = reduzir_soma_wave64(acc[r][m]);
                    if (lane == 0) {
                        lds_w[r][m][wid] = ws;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid < kNRows * kMCap) {
        const int r = tid / kMCap;
        const int m = tid % kMCap;
        if (r < n_rows && m < M) {
            C[static_cast<int64_t>(m) * N + (row_base + r)] =
                (lds_w[r][m][0] + lds_w[r][m][2]) + (lds_w[r][m][1] + lds_w[r][m][3]);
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
__device__ __forceinline__ void corpo_gemv_bf16_narrow4_nt(
    const int bx,
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    int N,
    int K
) {
    const int n_base = bx * 4;
    if (n_base >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 6;    // 0..3
    const int lane = tid & 63;   // 0..63
    const int row = n_base + wid;

    const int k_u4 = K >> 3;
    const uint4* x4_glob = reinterpret_cast<const uint4*>(X);
    __shared__ uint4 lds_x[1024];
    for (int i = tid; i < k_u4; i += 256) lds_x[i] = x4_glob[i];
    __syncthreads();
    if (row >= N) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * K);

    float acc = 0.0f;
    int i = lane;
    for (; i + 192 < k_u4; i += 256) {
        uint4 wa = carregar_u4_nt(w4 + i +   0);
        uint4 wb = carregar_u4_nt(w4 + i +  64);
        uint4 wc = carregar_u4_nt(w4 + i + 128);
        uint4 wd = carregar_u4_nt(w4 + i + 192);
        uint4 xa = lds_x[i +   0];
        uint4 xb = lds_x[i +  64];
        uint4 xc = lds_x[i + 128];
        uint4 xd = lds_x[i + 192];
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
        uint4 xa = lds_x[i];
        acc = dot2_bf16x2_f32(xa.x, wa.x, acc); acc = dot2_bf16x2_f32(xa.y, wa.y, acc);
        acc = dot2_bf16x2_f32(xa.z, wa.z, acc); acc = dot2_bf16x2_f32(xa.w, wa.w, acc);
    }
    acc = reduzir_soma_wave64(acc);
    if (lane == 0) {
        C[row] = f32_para_bf16(acc);
    }
}

__launch_bounds__(256, 4)
__global__ void kernel_m5_gemv_bf16_narrow4_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    int N,
    int K
) {
    corpo_gemv_bf16_narrow4_nt(static_cast<int>(blockIdx.x), X, W, C, N, K);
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
    uint32_t bad_loc = 0u;
    for (int k = tid; k < kDimOcultaM5; k += 256) {
        const float wf = bf16_para_f32(__builtin_nontemporal_load(wr + k));
        if (!isfinite(wf)) {
            bad_loc = 1u;
        } else {
            amax = fmaxf(amax, fabsf(wf));
        }
    }
    __shared__ float lds_m[4];
    __shared__ float lds_em[4];
    __shared__ uint32_t lds_bad[4];
    const uint32_t bad_wave = (__ballot(bad_loc != 0u) != 0ULL) ? 1u : 0u;
    float wm = reduzir_max_wave64(amax);
    if (lane == 0) {
        lds_m[wid] = wm;
        lds_bad[wid] = bad_wave;
    }
    __syncthreads();
    const bool linha_invalida = ((lds_bad[0] | lds_bad[1] | lds_bad[2] | lds_bad[3]) != 0u);
    float gmax = fmaxf(fmaxf(lds_m[0], lds_m[1]), fmaxf(lds_m[2], lds_m[3]));
    float sc = (!linha_invalida && isfinite(gmax) && gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
    float inv = (sc > 0.0f && isfinite(1.0f / sc)) ? (1.0f / sc) : 0.0f;

    float esum2 = 0.0f;
    for (int k = tid; k < kDimOcultaM5; k += 256) {
        float wf = bf16_para_f32(__builtin_nontemporal_load(wr + k));
        int qi = 0;
        if (!linha_invalida && isfinite(wf)) {
            const float qf = rintf(wf * inv);
            qi = (qf >= 127.0f) ? 127 : ((qf <= -127.0f) ? -127 : static_cast<int>(qf));
            float err = wf - static_cast<float>(qi) * sc;
            esum2 = fmaf(err, err, esum2);
        }
        dst[k] = static_cast<int8_t>(qi);
    }
    float wem = reduzir_soma_wave64(esum2);
    if (lane == 0) lds_em[wid] = wem;
    __syncthreads();
    if (tid == 0) {
        float gesum2 = (lds_em[0] + lds_em[2]) + (lds_em[1] + lds_em[3]);
        // D-R32-1 fail-loud: qualquer peso não finito na linha marca `row_scale` e `row_err_max` como `NAN`,
        // forçando coleta na Fase 1 (`hi = NAN`) e erro 3 no refino BF16 (ou `err_out = 1` no draft 1-estágio).
        if (linha_invalida || !isfinite(gesum2)) {
            row_scale[row] = NAN;
            row_err_max[row] = NAN;
        } else {
            row_scale[row] = sc;
            row_err_max[row] = sqrtf(fmaxf(0.0f, gesum2)) * 1.01f + 1e-6f;
        }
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

// ============================================================================
// 7. CICLO 3: MULTI-TOKEN CDNA4 MFMA 16x16x32_bf16 COALESCIDO EM LDS + UNPACK
// ============================================================================

/**
 * @brief GEMM BF16 de decode multi-token (`M <= BM`) via `MFMA 16x16x32_bf16`, com ladrilho `(16 * NT) x (256 * KT)`.
 *
 * Grid: `(ceil(N / (16 * NT)), split_k)`, CTA = `256 * NT` threads. Cada wave cuida de 16 linhas de `W` e de 64 colunas
 * de cada 256, na mesma ordem para todo `NT` e `KT`: a saída é bit a bit igual entre geometrias com o mesmo `split_k`.
 * `X` é lido uma vez por ladrilho e só nas linhas `< M`; com `NT = 4` são quatro vezes menos releituras de `X` no L2.
 *
 * @tparam NT Blocos de 16 linhas de `W` por CTA (`1`, `2` ou `4`).
 * @tparam KT Ladrilhos de 256 colunas por volta (`1` ou `2`).
 * @tparam BM Máximo de tokens (`16` ou `32`).
 * @param X Ativações `[M, K]` BF16.
 * @param W Pesos `[N, K]` BF16.
 * @param C_out `[M, N]` BF16 (`split_k == 1`) ou parciais `[M, split_k, N]` FP32 (`split_k > 1`).
 * @param M Número de tokens.
 * @param N Linhas de W.
 * @param K Dimensão interna (múltiplo de 256).
 * @param split_k Fatias em K (`1` = saída final em uma passagem).
 * @param aplicar_relu2 `1` para fundir `clamped_relu2(16.0)` (só com `split_k == 1`).
 * @param clamp_scale Escala `16.0f`.
 * @llmdoc LDS de redução divide espaço com a de pesos; zero `ds_bpermute`, zero spill; `<= 1 ULP` BF16 (D-R28-2).
 */
template <int NT, int KT, int BM>
__launch_bounds__(NT * 256)
__global__ void kernel_m5_gemm_bf16_mfma_nt(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    void* __restrict__ C_out,
    int M,
    int N,
    int K,
    int split_k,
    int aplicar_relu2,
    float clamp_scale
) {
    constexpr int kBN = NT * 16;
    constexpr int kThreads = NT * 256;
    constexpr int kLinhasX = BM * KT;                                    // linhas de 256 BF16 de X por volta
    constexpr int kXPorThread = (kLinhasX * 32 + kThreads - 1) / kThreads;
    const int n0 = static_cast<int>(blockIdx.x) * kBN;
    const int sp = blockIdx.y;
    if (n0 >= N || sp >= split_k) return;

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int nt = wave >> 2;
    const int wid = wave & 3;
    const int idx = lane & 15;
    const int g = lane >> 4;
    const int w_lin = tid >> 4;
    const int w_col = tid & 15;    // 16 threads adjacentes = 256 B contíguos de W
    const int x_col = tid & 31;
    const int w_row = (n0 + w_lin < N) ? (n0 + w_lin) : (N - 1);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(w_row) * K) + w_col;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(X) + x_col;
    const int k_u4 = K >> 3;
    const int ladrilhos = K >> 8;
    const int t_ini = (sp * ladrilhos) / split_k;
    const int t_fim = ((sp + 1) * ladrilhos) / split_k;

    __shared__ uint4 lds_x[KT][BM][33];  // passo 33 -> 0 conflitos de banco
    __shared__ union {
        uint4 w[KT][kBN][33];
        float red[NT][4][BM][16];
    } lds;

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pw[KT][2], px[kXPorThread];
    #pragma unroll
    for (int kk = 0; kk < KT; ++kk) pw[kk][0] = pw[kk][1] = zero4;
    #pragma unroll
    for (int q = 0; q < kXPorThread; ++q) px[q] = zero4;
    auto carregar = [&](int t) {
        #pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
            if (t + kk < t_fim) {
                pw[kk][0] = carregar_u4_nt(w_ptr + (t + kk) * 32);
                pw[kk][1] = carregar_u4_nt(w_ptr + (t + kk) * 32 + 16);
            }
        }
        #pragma unroll
        for (int q = 0; q < kXPorThread; ++q) {
            const int lin = (tid >> 5) + q * (kThreads / 32);
            const int kk = lin / BM;
            const int tok = lin % BM;
            if (lin < kLinhasX && tok < M && t + kk < t_fim) {
                px[q] = x_ptr[static_cast<int64_t>(tok) * k_u4 + (t + kk) * 32];
            }
        }
    };

    const int k0 = wid * 8 + g;
    const int k1 = k0 + 4;
    F32x4 acc[BM / 16];
    #pragma unroll
    for (int h = 0; h < BM / 16; ++h) acc[h] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

    carregar(t_ini);
    #pragma unroll 1
    for (int t = t_ini; t < t_fim; t += KT) {
        #pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
            lds.w[kk][w_lin][w_col] = pw[kk][0];
            lds.w[kk][w_lin][w_col + 16] = pw[kk][1];
        }
        #pragma unroll
        for (int q = 0; q < kXPorThread; ++q) {
            const int lin = (tid >> 5) + q * (kThreads / 32);
            if (lin < kLinhasX) lds_x[lin / BM][lin % BM][x_col] = px[q];
        }
        __syncthreads();
        if (t + KT < t_fim) carregar(t + KT);
        #pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
            if (t + kk < t_fim) {
                const uint4 b0 = lds.w[kk][nt * 16 + idx][k0];
                const uint4 b1 = lds.w[kk][nt * 16 + idx][k1];
                #pragma unroll
                for (int h = 0; h < BM / 16; ++h) {
                    acc[h] = mfma_f32_16x16x32_bf16_cdna4(lds_x[kk][h * 16 + idx][k0], b0, acc[h]);
                    acc[h] = mfma_f32_16x16x32_bf16_cdna4(lds_x[kk][h * 16 + idx][k1], b1, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    // Redução determinística das 4 waves de cada bloco de linhas
    #pragma unroll
    for (int h = 0; h < BM / 16; ++h) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) lds.red[nt][wid][h * 16 + g * 4 + i][idx] = acc[h][i];
    }
    __syncthreads();

    const int v = tid % kBN;
    const int col = n0 + v;
    if (col >= N) return;
    #pragma unroll
    for (int h = 0; h < BM / 16; ++h) {
        const int m = tid / kBN + h * 16;
        if (m < M) {
            const auto& r = lds.red[v >> 4];
            const float s = (r[0][m][v & 15] + r[2][m][v & 15]) + (r[1][m][v & 15] + r[3][m][v & 15]);
            const int64_t destino = (static_cast<int64_t>(m) * split_k + sp) * N + col;
            if (split_k > 1) {
                static_cast<float*>(C_out)[destino] = s;
            } else {
                static_cast<uint16_t*>(C_out)[destino] = aplicar_relu2
                    ? ativacao_clamped_relu2_bf16(s, clamp_scale, 1.0f / clamp_scale)
                    : f32_para_bf16(s);
            }
        }
    }
}

/**
 * @brief GEMM skinny BF16 multi-token Split-K Fase 2: reduz `parciais [M, split_k, N]` -> `C_out [M, N]` (~3 us).
 *
 * @param parciais Parciais FP32 `[M, split_k, N]`.
 * @param C_out Saída `[M, N]` BF16.
 * @param M Tokens.
 * @param N Colunas.
 * @param split_k Número de fatias (`2..8`).
 * @llmdoc Soma determinística na ordem `sp = 0..split_k-1`; 100% coalescida.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_gemm_bf16_mfma_m16_sk_fase2(
    const float* __restrict__ parciais,
    uint16_t* __restrict__ C_out,
    int M,
    int N,
    int split_k
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (tok >= M || col >= N) return;

    const float* base = parciais + static_cast<int64_t>(tok) * split_k * N + col;
    float s = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        s += base[static_cast<int64_t>(sp) * N];
    }
    C_out[static_cast<int64_t>(tok) * N + col] = f32_para_bf16(s);
}

// ============================================================================
// 8. CICLO 2B: GDP SPECULATIVE SNAPSHOT/COMMIT + MTP INPUT COMBINE + VERIFY
// ============================================================================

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

// ============================================================================
// 9. PRIORIDADE 1: PREFILL COLD CDNA4 (MOE BM=64 DOUBLE-BUFFER + FLASH DSA + INDEXER + GDP STRIDED)
// ============================================================================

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
    int topk,
    int q_stride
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
        q_bf16 + static_cast<int64_t>(tok) * q_stride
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
 * Os `<= 64` tokens do tile pertencem sempre à mesma requisição (1 vaga por chunk de prefill): carrega `K_idx [64, 128]`
 * UMA ÚNICA VEZ do cache FP8 (`132 B/tok`, alinhado a `uint32_t`) usando `v_cvt_pk_f32_fp8` para `lds_k [64, 16]` (`16 KiB` XOR-8),
 * itera pelas 8 cabeças carregando `Q[h, 64, 128]` em `lds_q [64, 16]` (`16 KiB` XOR-8), executa 4 passos `ks=0..3` × 4 MFMAs (`2x2`),
 * aplica ReLU preservando NaN (D-R32-1), pondera por `lds_iw * (1/32)` e aplica máscara causal `pos >= seq_lens[tok] -> -INFINITY`!
 *
 * @param qb_bf16 Queries do indexador `[L, 8, 128]` BF16.
 * @param iw_bf16 Pesos do indexador `[L, iw_stride]` BF16 (8 primeiras colunas).
 * @param idx_cache_u8 Cache paginado FP8 `[n_pags, tam_pagina, 132]` uint8.
 * @param block_table Tabela de páginas `[n_reqs, max_pags_por_seq]` int32.
 * @param tok_to_req Mapeamento token -> req `[L]` int32.
 * @param seq_lens Comprimento causal `[L]` int32.
 * @param scores_f32 Saída `[L, max_pos]` float32 (`-INF` fora da máscara causal).
 * @param L Tokens query.
 * @param max_pos Largura de `scores_f32`.
 * @param max_pags_por_seq Colunas de `block_table`.
 * @param tam_pagina Tokens por página KV.
 * @llmdoc `34.25 KiB` LDS (`Occ=4`), `<= 96` VGPRs, 0 AGPR, 0 spill, 0 `ds_bpermute`, `v_cvt_pk_f32_fp8`, 4x menos leituras HBM3E de `K_idx`, early-exit causal.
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
    int tam_pagina,
    int iw_stride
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
    __shared__ int32_t lds_slen[64];     //   256 B (Total = 35072 B = 34.25 KiB -> Occ=4!)

    if (tid < 64) {
        lds_slen[tid] = (tid < m_cnt) ? seq_lens[tok0 + tid] : 0;
    }
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int lin = tid + rep * 256; // 0..511
        const int r = lin >> 3;          // 0..63
        const int h = lin & 7;           // 0..7
        lds_iw[r][h] = (r < m_cnt)
            ? (bf16_para_f32(iw_bf16[static_cast<int64_t>(tok0 + r) * iw_stride + h]) * kWScale)
            : 0.0f;
    }
    __syncthreads();

    // Saída rápida no triângulo superior causal via DPP16 (0 ds_bpermute); o tile inteiro é de uma requisição
    const int req0 = tok_to_req[tok0];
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
 * Lê a projeção sem cópia intermediária e satura os 256 CUs via grade 2D `(110, ceil(L/64))`.
 *
 * @param qkv_gate Entrada strided `[L, stride_cols]` BF16 (ex.: `stride_cols = 30720`).
 * @param stride_cols Stride em elementos BF16 entre linhas (`>= 28160`).
 * @param conv_w Filtro `[28160, 4]` BF16.
 * @param conv_state Estado `[n_slots, 28160, 3]` BF16 (in/out quando `atualizar_estado == 1`, somente leitura quando `0`).
 * @param qkv_out Saída contígua `[L, 28160]` BF16 pós-conv1d+SiLU.
 * @param slot Índice do slot de estado.
 * @param L Comprimento do chunk.
 * @param atualizar_estado `1` quando há 1 único bloco temporal (`L <= 64`) para atualizar `conv_state` sem race; `0` quando `L > 64` (atualizado pelo micro-kernel seguinte).
 * @llmdoc 0 B LDS, <= 28 VGPRs, 0 `ds_bpermute`.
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

// ============================================================================
// 11. PREFILL CDNA4 OTIMIZADO: MOE BM=64 BN=128 (TILE_META O(1)) + DSA TOPK-2048 RADIX
// ============================================================================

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
 * @brief MoE Prefill W1 (`K=1536, N=7168`) `BM=128, BN=128, BK=128` (`512` threads, `Occ=2` = 16 waves/CU) com epílogo MXFP8 fundido!
 *
 * Grid: `(7168 / 128 = 56, max_tiles)`, CTA = `512` threads (`8` waves em grade `4x2`: cada wave computa `32x64` = `2x4`
 * tiles MFMA `16x16x128_f8f6f4`). Dobra o reuso de pesos MXFP4 `w1` em `M` (`64 -> 128`) mantendo `16` waves/CU
 * (`70656 B (69.0 KiB)` LDS `<= 80 KiB` para `Occ=2`, ring-buffer 3 estágios de pesos `b[3]`) e apenas `1 uint4` load de `w1` por thread.
 *
 * @param z_fp8 Ativações latentes MXFP8 `[L, 1536]` uint8.
 * @param z_sc Escalas E8M0 `[L, 48]` uint8.
 * @param tok_ord Mapeamento linha ordenada -> token `[M_tot]` int32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_csort_tiles_i32`.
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
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_csort_tiles_i32`.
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
 * @llmdoc Lê os logits BF16 direto da projeção fundida, sem tensor FP32 intermediário.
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
 * @brief Quantiza fatia `[M, 1536]` BF16 de tensor strided `[M, stride_cols]` (a partir de `col_off`) para MXFP8 E4M3FN + E8M0.
 *
 * Grid: `(M)`, CTA = `256` threads = uma linha. Cada grupo de 16 lanes cuida de um bloco MX de 32 (um par por lane), e as
 * três rodadas de 16 blocos são lidas juntas.
 *
 * @param x_bf16 Tensor fonte `[M, stride_cols]` BF16 (`col_off` e `stride_cols` pares).
 * @param q_fp8 Saída quantizada `[M, 1536]` uint8.
 * @param s_e8m0 Saída de escalas `[M, 48]` uint8.
 * @param col_off Offset inicial em elementos BF16 dentro da linha.
 * @param stride_cols Passo em elementos BF16 entre linhas.
 * @llmdoc Bloco com NaN ou Inf (D-R32-1): escala `0xFF`, `0x7F` nos elementos não finitos e `0` nos demais.
 */
__launch_bounds__(256, 4)
__global__ void kernel_m5_quant_bf16_para_mxfp8_strided(
    const uint16_t* __restrict__ x_bf16,
    uint8_t* __restrict__ q_fp8,
    uint8_t* __restrict__ s_e8m0,
    int col_off,
    int stride_cols
) {
    constexpr int kBlocos = kLatenteMoeM5 / 32;  // 48
    constexpr int kRodadas = kBlocos / 16;       // 3
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(x_bf16 + static_cast<int64_t>(row) * stride_cols + col_off) + tid;
    uint16_t* q_dst = reinterpret_cast<uint16_t*>(q_fp8 + static_cast<int64_t>(row) * kLatenteMoeM5) + tid;
    uint8_t* s_dst = s_e8m0 + static_cast<int64_t>(row) * kBlocos + (tid >> 4);

    uint32_t x[kRodadas];
    #pragma unroll
    for (int r = 0; r < kRodadas; ++r) x[r] = src[r * 256];

    #pragma unroll
    for (int r = 0; r < kRodadas; ++r) {
        // Para BF16 sem sinal, a ordem inteira é a ordem dos valores, com Inf e NaN acima de todos os finitos.
        const uint32_t a0 = x[r] & 0x7FFFu;
        const uint32_t a1 = (x[r] >> 16) & 0x7FFFu;
        uint32_t m = (a0 > a1) ? a0 : a1;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t o = (e == 0) ? __builtin_amdgcn_mov_dpp(m, 0xB1, 0xF, 0xF, false)
                             : (e == 1) ? __builtin_amdgcn_mov_dpp(m, 0x4E, 0xF, 0xF, false)
                             : (e == 2) ? __builtin_amdgcn_mov_dpp(m, 0x141, 0xF, 0xF, false)
                                        : __builtin_amdgcn_mov_dpp(m, 0x140, 0xF, 0xF, false);
            m = (o > m) ? o : m;
        }
        const bool finito = m < 0x7F80u;
        const uint32_t e8 = finito ? amax_para_e8m0(__uint_as_float(m << 16), 0.0f) : 0xFFu;
        const float inv_sc = (e8 == 0u) ? 0.0f : __uint_as_float((254u - e8) << 23);
        const uint32_t q = finito
            ? __builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float(x[r] << 16) * inv_sc, __uint_as_float(x[r] & 0xFFFF0000u) * inv_sc, 0u, false)
            : ((a0 >= 0x7F80u ? 0x7Fu : 0u) | (a1 >= 0x7F80u ? 0x7F00u : 0u));
        q_dst[r * 256] = static_cast<uint16_t>(q);
        if ((tid & 15) == 0) s_dst[r * 16] = static_cast<uint8_t>(e8);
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
 * A margem (`-T * log(min_p)`) cobre a amostragem estocástica com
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
 * com árvore `dot2_bf16x2_f32` + redução de 4 waves.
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
            const uint4 wv = carregar_u4_nt(w4 + i);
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
 * Consolida as 40 camadas em 1 único nó no HIP Graph especulativo.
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
 * @llmdoc `0 B` LDS, zero `ds_bpermute`, zero `private_seg`.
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
 * @llmdoc `11.0 KiB` LDS (`Occ=4`), mesma ordem de soma de `kernel_m5_gemv_bf16_narrow4_nt`, zero `ds_bpermute`.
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
 * @brief Lança a Fase 1 INT8 da CABECA-PODA2 com a geometria certa para `M` (1 passagem sobre `W_i8`).
 * @return Código `hipError_t`.
 * @llmdoc `M == 1`: GEMV; `2..4`: multi-coluna; `5..16`: MFMA `BM=16`; `17..32`: MFMA `BM=32`.
 */
inline hipError_t lancar_poda2_fase1(
    const uint16_t* X,
    const float* x_norm1,
    const int8_t* W_i8,
    const float* row_scale,
    const float* row_err_max,
    float* hi_out,
    uint32_t* max_lo_u32,
    int M,
    int V,
    hipStream_t st
) {
    const dim3 grid((V + 15) / 16);
    if (M == 1) {
        hipLaunchKernelGGL(kernel_m5_poda2_fase1_i8_nt, grid, dim3(256), 0, st,
                           X, x_norm1, W_i8, row_scale, row_err_max, hi_out, max_lo_u32, 1, V);
    } else if (M == 2) {
        hipLaunchKernelGGL((kernel_m5_poda2_fase1_i8_mc_nt<2>), grid, dim3(256), 0, st,
                           X, x_norm1, W_i8, row_scale, row_err_max, hi_out, max_lo_u32, V);
    } else if (M == 3) {
        hipLaunchKernelGGL((kernel_m5_poda2_fase1_i8_mc_nt<3>), grid, dim3(256), 0, st,
                           X, x_norm1, W_i8, row_scale, row_err_max, hi_out, max_lo_u32, V);
    } else if (M == 4) {
        hipLaunchKernelGGL((kernel_m5_poda2_fase1_i8_mc_nt<4>), grid, dim3(256), 0, st,
                           X, x_norm1, W_i8, row_scale, row_err_max, hi_out, max_lo_u32, V);
    } else if (M <= 16) {
        hipLaunchKernelGGL(kernel_m5_poda2_fase1_i8_mfma_m16_nt, grid, dim3(256), 0, st,
                           X, x_norm1, W_i8, row_scale, row_err_max, hi_out, max_lo_u32, M, V);
    } else {
        hipLaunchKernelGGL(kernel_m5_poda2_fase1_i8_mfma_m32_nt, grid, dim3(256), 0, st,
                           X, x_norm1, W_i8, row_scale, row_err_max, hi_out, max_lo_u32, M, V);
    }
    return hipGetLastError();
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
    if (extra_update != nullptr && update == nullptr) return -1;
    hipLaunchKernelGGL(
        escolher_wide_write_read_norm<false>(update != nullptr, extra_update != nullptr, out2 != nullptr),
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
        eps, nullptr, nullptr, nullptr, 0.0f, nullptr
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Igual a `mk_m5_wide_write_read_norm_bf16`, gravando também a LayerNorm de `out1` usada pelo indexador DSA.
 * @llmdoc Tira do caminho crítico o nó `kernel_m5_layernorm_bf16` do decode (`0-ULP`).
 */
int mk_m5_wide_write_read_norm_ln_bf16(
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
    const void* ln_w,
    const void* ln_b,
    void* ln_out,
    float ln_eps,
    void* stream
) {
    if (M <= 0) return 0;
    if (extra_update != nullptr && update == nullptr) return -1;
    hipLaunchKernelGGL(
        escolher_wide_write_read_norm<true>(update != nullptr, extra_update != nullptr, out2 != nullptr),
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
        eps, static_cast<const uint16_t*>(ln_w), static_cast<const uint16_t*>(ln_b), static_cast<uint16_t*>(ln_out), ln_eps, nullptr
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Abertura de um ramo do bloco com MoE: aplica a escrita pendente nos 3 fluxos e produz só a leitura desse ramo.
 *
 * @param streams Fluxos antes da escrita `[M, 3, 5632]` BF16; nunca são alterados.
 * @param streams_saida Onde gravar os fluxos atualizados, em outro buffer, ou nullptr para só calcular a leitura.
 * @param out Leitura normalizada `[M, 5632]` BF16.
 * @param ln_out LayerNorm de `out` para o indexador DSA, ou nullptr.
 * @llmdoc O ramo do mixer e o do MoE abrem ao mesmo tempo, cada um na sua fila, sem um kernel comum antes da bifurcação. Os
 *         dois refazem a mesma escrita com as mesmas operações, e só o do mixer a grava. `0-ULP` contra a versão de duas leituras.
 */
int mk_m5_wide_abrir_ramo_bf16(
    const void* streams,
    void* streams_saida,
    const void* update,
    const void* extra_update,
    const void* write_logit,
    const void* retention_logit,
    float max_forget,
    const void* read_logit,
    const void* norm_w,
    void* out,
    float eps,
    int M,
    const void* ln_w,
    const void* ln_b,
    void* ln_out,
    float ln_eps,
    void* stream
) {
    if (M <= 0) return 0;
    if (update == nullptr || streams == streams_saida || (streams_saida == nullptr && ln_out != nullptr)) return -1;
    auto* nucleo = (streams_saida == nullptr)
        ? (extra_update ? kernel_m5_wide_write_read_norm_bf16<true, true, false, false, kFluxosSemGravar>
                        : kernel_m5_wide_write_read_norm_bf16<true, false, false, false, kFluxosSemGravar>)
        : (ln_out != nullptr)
        ? (extra_update ? kernel_m5_wide_write_read_norm_bf16<true, true, false, true, kFluxosEmOutro>
                        : kernel_m5_wide_write_read_norm_bf16<true, false, false, true, kFluxosEmOutro>)
        : (extra_update ? kernel_m5_wide_write_read_norm_bf16<true, true, false, false, kFluxosEmOutro>
                        : kernel_m5_wide_write_read_norm_bf16<true, false, false, false, kFluxosEmOutro>);
    hipLaunchKernelGGL(
        nucleo,
        dim3(M), dim3(512), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<uint16_t*>(const_cast<void*>(streams)),
        static_cast<const uint16_t*>(update),
        static_cast<const uint16_t*>(extra_update),
        static_cast<const uint16_t*>(write_logit),
        static_cast<const uint16_t*>(retention_logit),
        max_forget,
        static_cast<const uint16_t*>(read_logit),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out),
        nullptr, nullptr, nullptr,
        eps, static_cast<const uint16_t*>(ln_w), static_cast<const uint16_t*>(ln_b), static_cast<uint16_t*>(ln_out), ln_eps,
        static_cast<uint16_t*>(streams_saida)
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
 * @brief Lança soma dupla BF16 (`bf16(x1 + x2)`) + residual opcional in-place + RMSNorm BF16 fundidos (`0-ULP`).
 *
 * @param x1 Primeira parcela `[M, D]` BF16.
 * @param x2 Segunda parcela `[M, D]` BF16.
 * @param residual Residual opcional `[M, D]` BF16 (atualizado in-place quando não-nulo).
 * @param w Peso RMSNorm `[D]` BF16.
 * @param out Saída normalizada `[M, D]` BF16.
 * @param eps Épsilon da RMSNorm.
 * @param M Número de tokens (`M <= 0` retorna `0` sem lançar).
 * @param D Dimensão par (`D > 0` e `D % 2 == 0`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se `D` inválido).
 * @llmdoc Elimina 100% dos kernels PyTorch eager `vectorized_elementwise_kernel` na cadeia MTP de decode.
 */
int mk_m5_add2_rmsnorm_bf16(
    const void* x1,
    const void* x2,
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
        kernel_m5_add2_rmsnorm_bf16,
        dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(x1),
        static_cast<const uint16_t*>(x2),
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
    int q_stride,
    void* stream
) {
    if (M <= 0 || n_splits <= 0) return 0;
    if (q_stride < kDsaCabecasQM5 * kDsaDimCabM5) return -1;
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
 * @brief Lança GEMV BF16 não temporal para decode `M = 1`, com a geometria escolhida por `N`.
 * @llmdoc `N <= 2048` usa 4 linhas/CTA (`narrow4`, saída linear, `K <= 8192`); `N > 2048` exige `K` múltiplo de 512 e usa 8 linhas/CTA com anel de dois passos.
 */
int mk_m5_gemv_bf16_nt(
    const void* X,
    const void* W,
    void* C,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale,
    void* stream
) {
    if (N <= 0) return 0;
    if (K <= 0 || (K & 255) != 0) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (N <= 2048) {
        if (K > 8192 || aplicar_relu2) return -1;
        hipLaunchKernelGGL(
            kernel_m5_gemv_bf16_narrow4_nt,
            dim3((N + 3) / 4), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W),
            static_cast<uint16_t*>(C),
            N, K
        );
    } else {
        if ((K & 511) != 0) return -1;
        const auto lancar = [&](auto kernel) {
            hipLaunchKernelGGL(
                kernel,
                dim3((N + 7) / 8), dim3(256), 0, st,
                static_cast<const uint16_t*>(X),
                static_cast<const uint16_t*>(W),
                static_cast<uint16_t*>(C),
                N, K, aplicar_relu2, clamp_scale
            );
        };
        if (K <= 8192) lancar(kernel_m5_gemv_bf16_nt<true>);
        else lancar(kernel_m5_gemv_bf16_nt<false>);
    }
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança GEMV `BF16 -> FP32` não temporal `0-ULP` frente ao refino da PODA2 (`M = 1`, `K` múltiplo de `8`).
 *
 * @param X Vetor oculto `[1, K]` BF16 alinhado a 16 B.
 * @param W Matriz `[N, K]` BF16 alinhada a 16 B (lida com `carregar_u4_nt`).
 * @param C_f32 Destino `[N]` FP32 exato.
 * @param N Número de linhas de `W`.
 * @param K Dimensão interna (múltiplo de `8`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Preserva o acumulador FP32 exato (`0-ULP` contra `kernel_m5_poda2_refinar_eval_cands_bf16`) no reparo de `err == 2` e no fallback `T = 1`.
 */
int mk_m5_gemv_bf16_f32_nt(
    const void* X,
    const void* W,
    void* C_f32,
    int N,
    int K,
    void* stream
) {
    if (N < 0) return -1;
    if (N == 0) return 0;
    if (!X || !W || !C_f32 || K <= 0 || (K & 7) != 0) return -1;
    if (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 15u) != 0u) return -1;
    if ((reinterpret_cast<uintptr_t>(C_f32) & 3u) != 0u) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (K <= 8192) {
        hipLaunchKernelGGL(
            kernel_m5_gemv_bf16_f32_poda2_nt<true>,
            dim3(static_cast<unsigned int>(N)), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W),
            static_cast<float*>(C_f32),
            N, K
        );
    } else {
        hipLaunchKernelGGL(
            kernel_m5_gemv_bf16_f32_poda2_nt<false>,
            dim3(static_cast<unsigned int>(N)), dim3(256), 0, st,
            static_cast<const uint16_t*>(X),
            static_cast<const uint16_t*>(W),
            static_cast<float*>(C_f32),
            N, K
        );
    }
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança GEMM skinny `BF16 -> FP32` não temporal `0-ULP` frente à PODA2 (`M >= 1`, `1` passada sobre `W` até `M = 16`).
 *
 * @param X Matriz oculta `[M, K]` BF16 contígua alinhada a 16 B.
 * @param W Matriz `[N, K]` BF16 contígua alinhada a 16 B (lida 1 única vez por fatia de até 16 linhas via `carregar_u4_nt`).
 * @param C_f32 Destino `[M, N]` FP32 exato.
 * @param M Número de linhas de `X` (`M >= 0`; `1 <= M <= 16` resolvido em 1 único lançamento).
 * @param N Número de linhas de `W`.
 * @param K Dimensão interna (múltiplo de `8`).
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se parâmetros/ponteiros inválidos).
 * @llmdoc Evita reler os `2,95 GB` de `output_weight` `M` vezes nos caminhos densos (`presence_penalty != 0`,
 *         `min_p == 0`, controle de saída e `usar_poda2=False`), preservando `0-ULP` bit-exato frente à PODA2.
 */
int mk_m5_gemm_bf16_f32_nt(
    const void* X,
    const void* W,
    void* C_f32,
    int M,
    int N,
    int K,
    void* stream
) {
    if (M < 0 || N < 0) return -1;
    if (M == 0 || N == 0) return 0;
    if (!X || !W || !C_f32 || K <= 0 || (K & 7) != 0) return -1;
    if (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 15u) != 0u) return -1;
    if ((reinterpret_cast<uintptr_t>(C_f32) & 3u) != 0u) return -1;
    if (M == 1) {
        return mk_m5_gemv_bf16_f32_nt(X, W, C_f32, N, K, stream);
    }
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const uint16_t* x_ptr = static_cast<const uint16_t*>(X);
    const uint16_t* w_ptr = static_cast<const uint16_t*>(W);
    float* c_ptr = static_cast<float*>(C_f32);
    const unsigned int gx = static_cast<unsigned int>((static_cast<int64_t>(N) + 3) / 4);
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int m_cur = (M - m0 < 16) ? (M - m0) : 16;
        const uint16_t* x_sub = x_ptr + static_cast<int64_t>(m0) * K;
        float* c_sub = c_ptr + static_cast<int64_t>(m0) * N;
        if (m_cur == 1) {
            const int rc1 = mk_m5_gemv_bf16_f32_nt(x_sub, w_ptr, c_sub, N, K, stream);
            if (rc1 != 0) return rc1;
            continue;
        } else if (m_cur <= 4) {
            hipLaunchKernelGGL(
                kernel_m5_gemm_bf16_f32_poda2_nt<4>,
                dim3(gx), dim3(256), 0, st,
                x_sub, w_ptr, c_sub, m_cur, N, K
            );
        } else if (m_cur <= 8) {
            hipLaunchKernelGGL(
                kernel_m5_gemm_bf16_f32_poda2_nt<8>,
                dim3(gx), dim3(256), 0, st,
                x_sub, w_ptr, c_sub, m_cur, N, K
            );
        } else {
            hipLaunchKernelGGL(
                kernel_m5_gemm_bf16_f32_poda2_nt<16>,
                dim3(gx), dim3(256), 0, st,
                x_sub, w_ptr, c_sub, m_cur, N, K
            );
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
    }
    return 0;
}

/**
 * @brief Lança atenção DSA MQA Split-KV em 2 fases sobre cache paginado FP8 (`528 B/tok`), lendo `Q` direto de `qkv_idx [M, 8840]`.
 * @llmdoc Fase 1 MFMA (32 cabeças Q compartilhando KV em LDS + `v_cvt_pk_f32_fp8`) e redução LSE em `kernel_m5_dsa_attn_splitkv_fase2_bf16`.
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
    if (q_stride < kDsaCabecasQM5 * kDsaDimCabM5) return -1;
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
 * @brief Escolhe a geometria da GEMM BF16 de decode por `N`, `M` e `split_k` (medida na MI350X) e a lança.
 * @llmdoc `N >= 16384` usa 32 ou 64 linhas por CTA (menos releitura de `X`); `N` menor usa dois ladrilhos de K por volta.
 */
static int m5_lancar_gemm_bf16(
    const void* X, const void* W, void* C_out, int M, int N, int K, int split_k, int aplicar_relu2, float clamp_scale, hipStream_t st
) {
    const auto lancar = [&](auto kernel, int nt) {
        hipLaunchKernelGGL(
            kernel, dim3((N + 16 * nt - 1) / (16 * nt), split_k), dim3(256 * nt), 0, st,
            static_cast<const uint16_t*>(X), static_cast<const uint16_t*>(W), C_out, M, N, K, split_k, aplicar_relu2, clamp_scale
        );
        return static_cast<int>(hipGetLastError());
    };
    const bool longa = (split_k == 1 && N >= 16384);
    if (M > 16) {
        return longa ? lancar(kernel_m5_gemm_bf16_mfma_nt<4, 1, 32>, 4) : lancar(kernel_m5_gemm_bf16_mfma_nt<1, 1, 32>, 1);
    }
    if (longa) return (N >= 24576) ? lancar(kernel_m5_gemm_bf16_mfma_nt<4, 1, 16>, 4) : lancar(kernel_m5_gemm_bf16_mfma_nt<2, 1, 16>, 2);
    if (split_k == 1 && (N <= 8192 || M <= 8)) return lancar(kernel_m5_gemm_bf16_mfma_nt<1, 2, 16>, 1);
    return lancar(kernel_m5_gemm_bf16_mfma_nt<1, 1, 16>, 1);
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
    float clamp_scale,
    void* stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 16 || K <= 0 || (K & 255) != 0) return -1;
    return m5_lancar_gemm_bf16(X, W, C_out, M, N, K, 1, aplicar_relu2, clamp_scale, reinterpret_cast<hipStream_t>(stream));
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
    void* stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 16 || K <= 0 || (K & 255) != 0 || split_k < 2 || split_k > 8) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const int err = m5_lancar_gemm_bf16(X, W, parciais, M, N, K, split_k, 0, 0.0f, st);
    if (err != 0) return err;
    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_mfma_m16_sk_fase2,
        dim3((N + 255) / 256, M), dim3(256), 0, st,
        static_cast<const float*>(parciais),
        static_cast<uint16_t*>(C_out),
        M, N, split_k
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
    int q_stride,
    void* stream
) {
    if (L <= 0) return 0;
    if (tam_pagina <= 0 || max_pags_por_seq <= 0 || q_stride < kDsaCabecasQM5 * kDsaDimCabM5) return -1;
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
        L, max_pags_por_seq, tam_pagina, topk, q_stride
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
    int iw_stride,
    void* stream
) {
    if (L <= 0 || max_pos <= 0) return 0;
    if (tam_pagina <= 0 || max_pags_por_seq <= 0 || iw_stride < 8) return -1;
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
        L, max_pos, max_pags_por_seq, tam_pagina, iw_stride
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Lança conv1d causal k=4 + SiLU para GDP lendo diretamente `qkv_gate [L, stride_cols]` (sem unpack intermediário).
 * @llmdoc Paralelizado em blocos `T_BLK = 64`; livre de races em `conv_state`.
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
 * @llmdoc Atende `17 <= M <= 32`.
 */
int mk_m5_gemm_bf16_mfma_m32_nt(
    const void* X,
    const void* W,
    void* C_out,
    int M,
    int N,
    int K,
    int aplicar_relu2,
    float clamp_scale,
    void* stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M <= 16 || M > 32 || K <= 0 || (K & 255) != 0) return -1;
    return m5_lancar_gemm_bf16(X, W, C_out, M, N, K, 1, aplicar_relu2, clamp_scale, reinterpret_cast<hipStream_t>(stream));
}

/**
 * @brief Lança GEMM skinny BF16 multi-token (`1 <= M <= 32`) Split-K determinístico em 2 fases (`BM = 32`).
 * @llmdoc Atende `17 <= M <= 32`: parciais FP32 por fatia de K e soma em ordem fixa.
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
    void* stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M <= 16 || M > 32 || K <= 0 || (K & 255) != 0 || split_k < 2 || split_k > 8) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const int err = m5_lancar_gemm_bf16(X, W, parciais, M, N, K, split_k, 0, 0.0f, st);
    if (err != 0) return err;
    hipLaunchKernelGGL(
        kernel_m5_gemm_bf16_mfma_m16_sk_fase2,
        dim3((N + 255) / 256, M), dim3(256), 0, st,
        static_cast<const float*>(parciais),
        static_cast<uint16_t*>(C_out),
        M, N, split_k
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
 * @llmdoc Rota do prefill para segmentos `L < 64`, depois de `mk_m5_gdp_conv1d_silu_strided_bf16`; lê `gate`, `dec` e `bet` direto das projeções.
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
    int stride_gate,
    int stride_db,
    void* stream
) {
    if (B <= 0 || T <= 0) return 0;
    if (stride_gate < kGdpCabecasM5 * kGdpDimVM5 || stride_db < kGdpCabecasM5 * 3) return -1;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        kernel_m5_gdp_hh3_fp32,
        dim3(kGdpCabecasM5 * 8, B), dim3(64), 0, st,
        static_cast<const uint16_t*>(qkv_silu_bf16), 28160,
        static_cast<const uint16_t*>(dec_bf16),
        static_cast<const uint16_t*>(bet_bf16), stride_db,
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
        eps, M, stride_gate
    );
    return static_cast<int>(hipGetLastError());
}

/**
 * @brief Retorna o tamanho exato em bytes do workspace FP32 exigido por `mk_m5_gdp_prefill_wy_strided_bf16`.
 *
 * @param L Comprimento da sequência (`L >= 1`).
 * @return Bytes necessários (`ceil(L/16) * 40 * 18192 * 4`), ou `0` se `L <= 0`.
 * @llmdoc Helper C de dimensionamento determinístico para o workspace reutilizável entre as 40 camadas GDP.
 */
int64_t mk_m5_gdp_prefill_wy_workspace_bytes(int L) {
    if (L <= 0) return 0;
    const int l_ef = (L < kGdpWySubLoteToks) ? L : kGdpWySubLoteToks;
    const int64_t n_chunks = static_cast<int64_t>((l_ef + kGdpWyChunkToks - 1) / kGdpWyChunkToks);
    return n_chunks * kGdpCabecasM5 * kGdpWyChunkFloats * static_cast<int64_t>(sizeof(float));
}

/**
 * @brief Executa o prefill paralelo Chunkwise WY exato em FP32 do mixer GDP Householder-3 + Mamba2 `o_norm` com passos arbitrários em `gate`, `dec` e `bet`.
 *
 * Divide `prep + recur` em janelas de `kGdpWySubLoteToks = 1024` tokens para manter o workspace inteiro residente no
 * Infinity Cache / MALL de `256 MiB` (`177,7 MiB` vs `1.421 MiB` em `L=8192`, liberando `1,21 GiB` de HBM3E na arena
 * de prefill) com paridade `0-ULP` bit-exata.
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
 * @llmdoc Lê diretamente fatias strided de `qkv_gate_db` sem nenhum unpack intermediário em HBM3E.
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
    for (int t0 = 0; t0 < L; t0 += kGdpWySubLoteToks) {
        const int l_sub = (L - t0 < kGdpWySubLoteToks) ? (L - t0) : kGdpWySubLoteToks;
        const int n_chunks = (l_sub + kGdpWyChunkToks - 1) / kGdpWyChunkToks;
        const uint16_t* qkv_p = static_cast<const uint16_t*>(qkv_silu_bf16) + static_cast<int64_t>(t0) * 28160LL;
        const uint16_t* dec_p = static_cast<const uint16_t*>(dec_bf16) + static_cast<int64_t>(t0) * stride_dec;
        const uint16_t* bet_p = static_cast<const uint16_t*>(bet_bf16) + static_cast<int64_t>(t0) * stride_bet;
        float* of_p = static_cast<float*>(out_f32) + static_cast<int64_t>(t0) * (kGdpCabecasM5 * kGdpDimVM5);

        hipLaunchKernelGGL(
            kernel_m5_gdp_wy_prep_f32,
            dim3(kGdpCabecasM5, n_chunks), dim3(256), 0, st,
            qkv_p, dec_p, bet_p,
            static_cast<const uint16_t*>(a_log_bf16),
            static_cast<const uint16_t*>(dt_bias_bf16),
            static_cast<float*>(workspace_f32),
            l_sub, lower_bound, stride_dec, stride_bet
        );
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
        hipLaunchKernelGGL(
            kernel_m5_gdp_wy_recur_f32,
            dim3(kGdpCabecasM5, 4), dim3(512), 0, st,
            static_cast<const float*>(workspace_f32),
            static_cast<float*>(S_pool_f32),
            slot, of_p, l_sub
        );
        err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int>(err);
    }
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
 * @brief Lança MoE Prefill W1 (`BM=64, BN=128, BK=128`, `Occ=4`) com `tile_meta` O(1) e epílogo fundido `clamped_relu2 -> MXFP8`.
 *
 * @param z_fp8 Ativações latentes MXFP8 `[L, 1536]` uint8.
 * @param z_sc Escalas E8M0 `[L, 48]` uint8.
 * @param tok_ord Mapeamento linha ordenada -> token `[M_tot]` int32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_csort_tiles_i32`.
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
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_csort_tiles_i32`.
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
 * @brief Lança MoE Prefill W1 (`BM=128, BN=128, BK=128`, `512` threads, `Occ=2`) com epílogo MXFP8 fundido.
 *
 * @param z_fp8 Ativações MXFP8 `[L, 1536]` uint8.
 * @param z_sc Escalas E8M0 `[L, 48]` uint8.
 * @param tok_ord Mapeamento linha ordenada -> token `[M_tot]` int32.
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_csort_tiles_i32`.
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
 * @param tile_meta_i32 Descritores `[max_tiles, 3]` int32 gerados por `mk_m5_moe_csort_tiles_i32`.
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
 * @llmdoc Lê os logits BF16 direto da projeção fundida, sem tensor FP32 intermediário.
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
    if (K != kLatenteMoeM5 || col_off < 0 || ((col_off | stride_cols) & 1) != 0 || col_off + K > stride_cols) return -1;
    hipLaunchKernelGGL(
        kernel_m5_quant_bf16_para_mxfp8_strided,
        dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(x_bf16),
        static_cast<uint8_t*>(q_fp8),
        static_cast<uint8_t*>(s_e8m0),
        col_off, stride_cols
    );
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
    err = lancar_poda2_fase1(
        static_cast<const uint16_t*>(X),
        static_cast<const float*>(x_norm1),
        static_cast<const int8_t*>(W_i8),
        static_cast<const float*>(row_scale),
        static_cast<const float*>(row_err_max),
        static_cast<float*>(hi_out),
        static_cast<uint32_t*>(max_lo_u32),
        M, V, st
    );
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
 * @llmdoc 1 único lançamento `dim3(430, B, num_camadas)`, HIP-Graph-safe.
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
 * @brief Lança a projeção fundida `gate + moe_down` (`[5632] @ [2048, 5632]^T`) para decode `M = 1`.
 *
 * @param X Ativações `[1, 5632]` BF16.
 * @param W_gd Pesos fundidos `[2048, 5632]` BF16 (`0..511` = `moe_gate_w`, `512..2047` = `moe_down_w`).
 * @param gate_f32_out Saída do roteador `[1, 512]` FP32.
 * @param moe_z_out Saída latente MoE `[1, 1536]` BF16.
 * @param stream Stream HIP (`hipStream_t`).
 * @return Código `hipError_t` (`0` = sucesso, `-1` se ponteiros nulos).
 * @llmdoc Para `2 <= M <= 32` a rota é `mk_m5_gemm_bf16_gate_down_sk_decode_nt`.
 */
int mk_m5_gemv_bf16_gate_down_nt(
    const void* X,
    const void* W_gd,
    void* gate_f32_out,
    void* moe_z_out,
    void* stream
) {
    if (!X || !W_gd || !gate_f32_out || !moe_z_out) return -1;
    hipLaunchKernelGGL(
        kernel_m5_gemv_bf16_gate_down_m1_nt,
        dim3((kNumEspMoeM5 + kLatenteMoeM5) / 4), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint16_t*>(X),
        static_cast<const uint16_t*>(W_gd),
        static_cast<float*>(gate_f32_out),
        static_cast<uint16_t*>(moe_z_out)
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

#include "mistral5_decode_fusoes.cuh"
#include "mistral5_dsa_prologo.cuh"
#include "mistral5_dsa_topk.cuh"

/**
 * @brief Lança MoE MXFP4 persistente `M <= 16` + redução final quando `uniq_*` já foram preenchidos por `mk_m5_moe_rotear_agrupar_fast`.
 * @return Código `hipError_t`.
 * @llmdoc W1 e W2 persistentes `BN = 64` seguidos da soma das 10 parcelas com RMSNorm.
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
 * @llmdoc W1 e W2 persistentes `BN = 64` seguidos da soma das 10 parcelas com RMSNorm.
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

#include "mistral5_gemm_decode.cuh"
