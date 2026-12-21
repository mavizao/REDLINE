/**
 * Kernels HIP nativos CDNA3 (`gfx942`, ROCm 10.2) para o rascunho paralelo **DFlash2**
 * (`Qwen4-35B-A3B` e `Qwen3.8-Flash-Next`), 100% capturáveis em HIP Graph e 100% lossless (`δ = 0`).
 *
 * Responsabilidades:
 * 1. Extração direta dos taps das 5 camadas alvo para `taps_cat [N, 5*H]` sem cópia intermediária:
 *    - `mk_dflash2_extrair_hc_mean_bf16`: média FP32 dos 4 ramos HC (`[N, 4*H]` -> fatia `col_offset`),
 *      com suporte geral `hc_ramos in [1..8]`;
 *    - `mk_dflash2_copiar_tap_bf16`: cópia vetorizada `uint4` de `mixed_a [N, H]` na fatia `col_offset`.
 * 2. Normalização `Qwen3RMSNorm` vetorizada (`mk_dflash2_rmsnorm_bf16`, acumulação FP32, `H=2048` e `2560`).
 * 3. Convolução dinâmica causal agrupada `GroupedDynamicCausalConv` (`k=2, g=16`, `T in [2..8]`):
 *    - `mk_dflash2_conv_pre_bf16`: pré-subcamada estritamente causal dentro de cada bloco `T`;
 *    - `mk_dflash2_conv_pos_add_rmsnorm_bf16`: pós-subcamada fundida com soma residual in-place e próximo
 *      `RMSNorm` numa única passada HBM3 (`norm_peso == nullptr` grava apenas `residual`).
 * 4. Cache KV circular SWA-2048 (`[B_max, W=2048, n_kv, 128]`) e atenção GQA 100% HIP Graph:
 *    - `mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16`: `k_norm` + RoPE NeoX + scatter circular `(pos % W)`
 *      lendo `pos_ctx_dev`, `n_acc_dev`, `slot_ids_dev` na GPU (inclui modo `prefill_n` quando `n_acc > W`);
 *    - `mk_dflash2_qkv_norm_rope_dev_bf16`: separa `qkv`, aplica `q_norm`/`k_norm` + RoPE NeoX lendo
 *      `pos_bloco_dev[b] + (t % T)` em 1 kernel;
 *    - `mk_dflash2_attn_swa_dev_bf16`: atenção GQA direta sobre o cache circular SWA-2048 + bloco de ruído
 *      sem unwrap nem `torch.cat`, com softmax online FP32 e flag `is_causal` (`1` Qwen4, `0` Flash-Next);
 *    - `mk_dflash2_attn_swa_splitkv_dev_bf16` (ABI v5): atenção GQA agrupada por cabeça KV com MFMA `16×16×16`
 *      BF16 + Split-KV em 2 fases (lê `K/V` 1× por grupo `gqa×T` em vez de `32×..64×`, software-pipelined `uint4`,
 *      redução L2 em Fase 2, máscara SWA-2048 `(pos_q - pos_k) < W` e propagação exata de `NaN`).
 * 5. MLP SwiGLU vetorizado (`mk_dflash2_swiglu_bf16`, `silu(gate) * up`, sem `rcpf`).
 * 6. Seleção exata Top-16 e caminhada do `CandidateSelector`:
 *    - `mk_dflash2_topk16_bf16`: Top-16 exato sobre `logits [M, V]` em 1 passada vetorizada `uint4`,
 *      desempate determinístico por menor índice de token, detecção fail-loud de NaN/Inf em `erro_out`;
 *    - `mk_dflash2_seletor_walk_dev`: 1 CTA por vaga `b`, caminhada `pos = 0..gamma-1` (`rank=256, top_k=16`),
 *      greedy ou amostragem por CDF FP32, gravando `ids_bloco_out [B, T]` e `q_probs_out [B, gamma, 16]`.
 * 7. Preparo de entrada do bloco em HIP Graph (`mk_dflash2_preparar_entrada_bloco_dev`):
 *    monta `[ancora_dev[b], mask_id, ..., mask_id]` e faz gather vetorizado de `embed_tokens` sem H2D.
 * 8. GEMM skinny BF16 MFMA `16×16×16` nativo (`mk_dflash2_gemm_skinny_bf16`, `1 <= M <= 64`):
 *    substitui os `torch.mm` rocBLAS skinny (`w_fc`, `w_kv_ctx`, `w_conv_*`, `w_qkv`, `w_o`, `w_down`,
 *    `w_hidden_proj`) com Split-K intra-CTA, swizzle XOR 0-conflito, leituras NT streaming (`carregar_u4_nt`)
 *    nos pesos `W` (preservando ativações e cache SWA-2048 no MALL de 256 MiB) e `swizzle_xcd8_linear`.
 * 9. MLP fundido `gate_up + SwiGLU` (`mk_dflash2_gemm_gate_up_swiglu_bf16`, `1 <= M <= 64`):
 *    calcula `silu(A @ W_gate^T) * (A @ W_up^T)` em 1 único lançamento sem materializar `gate_up [M, 2*I]` na HBM3.
 * 10. Cabeça de vocabulário fundida `lm_head + Top-16` (`mk_dflash2_lm_head_topk16_bf16`, `1 <= M <= 64`):
 *     2 estágios leves com MFMA `16×16×16` NT streaming (`__builtin_nontemporal_load` exclusivo em `peso_lm_head`
 *     de 1+ GB para não poluir L2 de `oculto_mascaras`), Split-K=4 `K_TILE=256` balanceado, escalonamento de K
 *     contra aliasing de bancos HBM3 e redução Top-16 exata sem materializar `logits [M, V]` na HBM3.
 * 11. Verificação especulativa 100% GPU + HIP Graph (`mk_dflash2_verificar_bloco_dev`, `δ = 0` exato):
 *     Greedy (`torch.argmax` exato com `NaN > +Inf > finitos > -Inf` e menor índice no empate), Leviathan `δ = 0`
 *     (`modo_verif = 0`) e Block Verification Sun et al. Algoritmo 2 `δ = 0` (`modo_verif = 1`), com histograma
 *     BF16 exato de 65.536 baldes, `top_k`/`min_p`/`top_p` em FP64 com prefix-max monotônico pós-scan (0 race),
 *     amostragem residual sem cancelamento e atualização direta de `pos_ctx`/`pos_bloco`/`n_acc` sem sync de host.
 * 12. Aceleração Ciclo 7D (ABI v4, 100% lossless, podada de `topk16_poda2`):
 *     - `mk_dflash2_verificar_greedy_dev`: verificação greedy 1-CTA (`< 5 µs`) consumindo `alvos_argmax`
 *       produzido por `lm_head_poda2` do modelo alvo (substitui logits completos + Fases 1..3 em `T = 0.0`);
 *     - `mk_dflash2_empacotar_d2h_dev`: empacota as 5 saídas D2H em 1 buffer contíguo (5 -> 1 `copyBuffer`).
 *
 * 13. CABECA-PODA INT8 exata Top-16 (`mk_dflash2_lm_head_poda2_topk16_bf16`, ABI v6, `1 <= M <= 16`, 100% lossless):
 *     Reutiliza `lm_head.poda.{q8,escala,cota}` (`K=2560` Flash-Next empacotado NT 1 KB/wave) e `_lm_head_poda2`
 *     (`K=2048` Qwen4 row-major INT8) já residentes na HBM3 com ZERO VRAM de pesos extra e 100% capturável em HIP Graph:
 *     - Fase 1 (`fn_l8/fn_l16` e `q4_l8/q4_l16`): lê `w_q8` 1× em NT (`2×` menos HBM3), calcula cota superior por tile
 *       (`tile_sup`) e mantém os 16 maiores limites inferiores distintos por bloco (`blk_ltop16`);
 *     - Fase 2 (`fase2_filtrar`): encontra o 16º maior limite inferior global `tau_16`, aplica a mesma transformação
 *       monotônica (`output_multiplier > 0`, `softcap >= 0`) para preservar 100% empates e saturações, e compacta tiles
 *       sobreviventes em `cand_tiles`/`cand_cnt` via varredura DPP sem `atomicAdd`;
 *     - Fase 3 (`fase3_refinar_bf16`): refina SOMENTE os tiles candidatos em BF16 exato (`Grid=(n_split, M)`, lendo
 *       `cand_cnt[m]` em device memory -> zero D2H) e finaliza na `kernel_dflash2_lm_head_topk16_fase2` existente.
 *
 * @package megakernel.native.gfx942
 * @llmdoc Compilado com `hipcc -O3 -shared -fPIC --offload-arch=gfx942 -Wall -Wextra -std=c++17` gerando
 *         `dflash2_mi300.so` (ABI v6, 21 símbolos `extern "C"`, preservando 100% dos símbolos de `v1..v6`).
 *         Zero ATOM, zero aiter, zero SHA gate, zero macros `#if MK_*`, zero `ds_bpermute` global,
 *         zero spill VGPR/SGPR, zero `private_seg`, `max_vgpr <= 128` em todos os kernels, 100% das
 *         entradas C protegidas por `try/catch` com validação fail-loud em CPU.
 */

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr uint32_t kDFlash2AbiVersao = 6u;
constexpr int kDFlash2MinT = 2;
constexpr int kDFlash2MaxT = 8;
constexpr int kDFlash2MaxBVerif = 64;
constexpr int kDFlash2HeadDim = 128;
constexpr int kDFlash2ConvGrupo = 16;
constexpr int kDFlash2SeletorRank = 256;
constexpr int kDFlash2SeletorTopK = 16;
constexpr uint32_t kDFlash2MaxHFuso = 4096u;
constexpr int kDFlash2MaxMSkinny = 64;
constexpr int kDFlash2MaxMPoda2 = 16;
constexpr uint32_t kDFlash2MaxBlksLmHead = 304u;
constexpr uint32_t kDFlash2MaxSplitsAttn = 32u;

#if defined(__clang__)
using F32x4 = float __attribute__((ext_vector_type(4)));
using BF16x4 = short __attribute__((ext_vector_type(4)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
#else
using F32x4 = float __attribute__((vector_size(16)));
using BF16x4 = short __attribute__((vector_size(8)));
#endif

// @llmdoc Bijeção linear XCD-8 para distribuir blocos contíguos nos 8 XCDs da MI300X (`gfx942`) maximizando reuso L2.
__device__ __forceinline__ uint32_t swizzle_xcd8_linear(uint32_t wg_id, uint32_t total) {
    const uint32_t xcd = wg_id & 7u;
    const uint32_t slot = wg_id >> 3;
    const uint32_t base = total >> 3;
    const uint32_t rem = total & 7u;
    return xcd * base + ((xcd < rem) ? xcd : rem) + slot;
}

// @llmdoc Leitura streaming não-temporal de 128 bits (`uint4`) em HBM3 para evitar poluição de L2/L3 em `logits`.
__device__ __forceinline__ uint4 carregar_u4_nt(const uint4* ptr) {
#if defined(__clang__)
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *ptr;
#endif
}

// @llmdoc Converte BF16 (`uint16_t`) para FP32 exato por deslocamento de 16 bits.
__device__ __forceinline__ float bf16_para_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

// @llmdoc Converte FP32 para BF16 com arredondamento IEEE round-to-nearest-even (RNE) preservando NaN canônico.
__device__ __forceinline__ uint16_t f32_para_bf16_rne(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return uint16_t(bits >> 16);
}

// @llmdoc Empacota dois BF16 em uma palavra `uint32_t` (elemento par nos 16 bits baixos).
__device__ __forceinline__ uint32_t empacotar_bf16x2(uint16_t b0, uint16_t b1) {
    return uint32_t(b0) | (uint32_t(b1) << 16);
}

// @llmdoc Sigmoid/SiLU exatos em FP32 sem `rcpf` (`x / (1 + exp(-x))`).
__device__ __forceinline__ float silu_f32_exato(float x) {
    return x / (1.0f + expf(-x));
}

// @llmdoc Máximo FP32 com propagação explícita de `NaN` para softmax online sem descarte silencioso.
__device__ __forceinline__ float fmax_propagar_nan_f32(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

// @llmdoc Controles DPP nativos CDNA3 (`gfx942`): borboletas intra-linha de 16 lanes sem `ds_bpermute`.
constexpr int kDppXor1 = 0xB1;         // quad_perm:[1,0,3,2]
constexpr int kDppXor2 = 0x4E;         // quad_perm:[2,3,0,1]
constexpr int kDppMeioEspelho = 0x141; // row_half_mirror (parceiro xor 4 após xor 1,2)
constexpr int kDppEspelho = 0x140;     // row_mirror (parceiro xor 8 após xor 1,2,4)

// @llmdoc Move `uint32_t` entre lanes na mesma linha DPP de 16 via `__builtin_amdgcn_mov_dpp`.
template <int CTRL>
__device__ __forceinline__ uint32_t dpp_mover_u32(uint32_t v) {
    return uint32_t(__builtin_amdgcn_mov_dpp(int(v), CTRL, 0xF, 0xF, false));
}

// @llmdoc Move `float` entre lanes na mesma linha DPP de 16 via `__builtin_amdgcn_mov_dpp`.
template <int CTRL>
__device__ __forceinline__ float dpp_mover_f32(float v) {
    return __uint_as_float(dpp_mover_u32<CTRL>(__float_as_uint(v)));
}

// @llmdoc Lê `uint32_t` de lane fixo da wave64 para SGPR via `v_readlane_b32` (0 `ds_bpermute`).
__device__ __forceinline__ uint32_t ler_lane_u32(uint32_t v, int lane_src) {
    return uint32_t(__builtin_amdgcn_readlane(int(v), lane_src));
}

// @llmdoc Lê `float` de lane fixo da wave64 para SGPR via `v_readlane_b32` (0 `ds_bpermute`).
__device__ __forceinline__ float ler_lane_f32(float v, int lane_src) {
    return __uint_as_float(ler_lane_u32(__float_as_uint(v), lane_src));
}

// @llmdoc Redução de soma FP32 em uma linha DPP de 16 lanes (0 `ds_bpermute`, 0 LDS).
__device__ __forceinline__ float reduzir_soma_linha16(float v) {
    v += dpp_mover_f32<kDppXor1>(v);
    v += dpp_mover_f32<kDppXor2>(v);
    v += dpp_mover_f32<kDppMeioEspelho>(v);
    v += dpp_mover_f32<kDppEspelho>(v);
    return v;
}

// @llmdoc Redução de máximo FP32 com propagação explícita de `NaN` em linha DPP de 16 lanes (0 `ds_bpermute`).
__device__ __forceinline__ float reduzir_max_nan_linha16(float v) {
    v = fmax_propagar_nan_f32(v, dpp_mover_f32<kDppXor1>(v));
    v = fmax_propagar_nan_f32(v, dpp_mover_f32<kDppXor2>(v));
    v = fmax_propagar_nan_f32(v, dpp_mover_f32<kDppMeioEspelho>(v));
    v = fmax_propagar_nan_f32(v, dpp_mover_f32<kDppEspelho>(v));
    return v;
}

// @llmdoc Redução OR bit-a-bit `uint32_t` em linha DPP de 16 lanes (0 `ds_bpermute`, 0 LDS).
__device__ __forceinline__ uint32_t reduzir_or_linha16(uint32_t v) {
    v |= dpp_mover_u32<kDppXor1>(v);
    v |= dpp_mover_u32<kDppXor2>(v);
    v |= dpp_mover_u32<kDppMeioEspelho>(v);
    v |= dpp_mover_u32<kDppEspelho>(v);
    return v;
}

// @llmdoc Redução de soma FP32 em wave64 completa via DPP + `v_readlane_b32` (0 `ds_bpermute`).
__device__ __forceinline__ float reduzir_soma_wave64(float v) {
    v = reduzir_soma_linha16(v);
    const float r0 = ler_lane_f32(v, 0);
    const float r1 = ler_lane_f32(v, 16);
    const float r2 = ler_lane_f32(v, 32);
    const float r3 = ler_lane_f32(v, 48);
    return (r0 + r1) + (r2 + r3);
}

// @llmdoc Redução de máximo `uint64_t` em wave64 via DPP sobre palavras hi/lo + `v_readlane_b32` (0 `ds_bpermute`).
__device__ __forceinline__ uint64_t reduzir_max_u64_wave64(uint64_t v) {
    auto combinar_ctrl = [](uint64_t cur, uint32_t o_hi, uint32_t o_lo) -> uint64_t {
        const uint64_t outro = (uint64_t(o_hi) << 32) | uint64_t(o_lo);
        return (outro > cur) ? outro : cur;
    };
    v = combinar_ctrl(v, dpp_mover_u32<kDppXor1>(uint32_t(v >> 32)), dpp_mover_u32<kDppXor1>(uint32_t(v)));
    v = combinar_ctrl(v, dpp_mover_u32<kDppXor2>(uint32_t(v >> 32)), dpp_mover_u32<kDppXor2>(uint32_t(v)));
    v = combinar_ctrl(
        v,
        dpp_mover_u32<kDppMeioEspelho>(uint32_t(v >> 32)),
        dpp_mover_u32<kDppMeioEspelho>(uint32_t(v))
    );
    v = combinar_ctrl(
        v,
        dpp_mover_u32<kDppEspelho>(uint32_t(v >> 32)),
        dpp_mover_u32<kDppEspelho>(uint32_t(v))
    );
    const uint32_t hi = uint32_t(v >> 32);
    const uint32_t lo = uint32_t(v);
    const uint64_t r0 = (uint64_t(ler_lane_u32(hi, 0)) << 32) | uint64_t(ler_lane_u32(lo, 0));
    const uint64_t r1 = (uint64_t(ler_lane_u32(hi, 16)) << 32) | uint64_t(ler_lane_u32(lo, 16));
    const uint64_t r2 = (uint64_t(ler_lane_u32(hi, 32)) << 32) | uint64_t(ler_lane_u32(lo, 32));
    const uint64_t r3 = (uint64_t(ler_lane_u32(hi, 48)) << 32) | uint64_t(ler_lane_u32(lo, 48));
    const uint64_t m01 = (r0 > r1) ? r0 : r1;
    const uint64_t m23 = (r2 > r3) ? r2 : r3;
    return (m01 > m23) ? m01 : m23;
}

// @llmdoc Mapeia BF16 para chave inteira `uint16_t` estritamente crescente (`-0.0 == +0.0`), detectando NaN/Inf.
__device__ __forceinline__ uint16_t bf16_para_chave_ord(uint16_t raw, uint32_t& tem_nao_finito) {
    const uint16_t abs_bits = uint16_t(raw & 0x7fffu);
    if (abs_bits >= 0x7f80u) {
        tem_nao_finito = 1u;
        if (abs_bits > 0x7f80u) {
            return 0x0001u;  // NaN fica abaixo dos finitos, mas acima do sentinela vazio 0x0000
        }
    }
    if (raw == 0x8000u) raw = 0x0000u;
    return (raw & 0x8000u) ? uint16_t(~raw) : uint16_t(raw ^ 0x8000u);
}

// @llmdoc Inversa exata de `bf16_para_chave_ord` para reconstruir BF16 original a partir da chave sem reler HBM3.
__device__ __forceinline__ uint16_t chave_ord_para_bf16(uint16_t ord) {
    if (ord == 0x0001u) return 0x7fc0u;
    return (ord & 0x8000u) ? uint16_t(ord ^ 0x8000u) : uint16_t(~ord);
}

// @llmdoc Insere candidato `chave` em heap/vetor ordenado decrescente de 16 chaves em registradores (0 spill).
__device__ __forceinline__ void inserir_top16_reg(uint64_t (&top)[16], uint64_t chave) {
    if (chave <= top[15]) return;
    top[15] = chave;
    #pragma unroll
    for (int k = 15; k > 0; --k) {
        if (top[k] > top[k - 1]) {
            const uint64_t tmp = top[k - 1];
            top[k - 1] = top[k];
            top[k] = tmp;
        }
    }
}

// @llmdoc Acumula soma de quadrados FP32 dos 8 elementos BF16 contidos em um `uint4`.
__device__ __forceinline__ float soma_quad_u4_bf16(uint4 v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x0 = bf16_para_f32(uint16_t(w[j]));
        const float x1 = bf16_para_f32(uint16_t(w[j] >> 16));
        acc = fmaf(x0, x0, acc);
        acc = fmaf(x1, x1, acc);
    }
    return acc;
}

// @llmdoc Aplica `Qwen3RMSNorm` (`(x * inv_rms) -> BF16 * peso -> BF16`) em 8 elementos empacotados em `uint4`.
__device__ __forceinline__ uint4 aplicar_rmsnorm_u4_bf16(uint4 vx, uint4 vw, float inv_rms) {
    const uint32_t ax[4] = {vx.x, vx.y, vx.z, vx.w};
    const uint32_t aw[4] = {vw.x, vw.y, vw.z, vw.w};
    uint32_t ao[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x0 = bf16_para_f32(uint16_t(ax[j]));
        const float x1 = bf16_para_f32(uint16_t(ax[j] >> 16));
        const float n0 = bf16_para_f32(f32_para_bf16_rne(x0 * inv_rms));
        const float n1 = bf16_para_f32(f32_para_bf16_rne(x1 * inv_rms));
        const float w0 = bf16_para_f32(uint16_t(aw[j]));
        const float w1 = bf16_para_f32(uint16_t(aw[j] >> 16));
        ao[j] = empacotar_bf16x2(f32_para_bf16_rne(n0 * w0), f32_para_bf16_rne(n1 * w1));
    }
    return make_uint4(ao[0], ao[1], ao[2], ao[3]);
}

// @llmdoc Aplica `k_norm`/`q_norm` (RMSNorm FP32 sobre `head_dim=128`) + RoPE NeoX em 1 wave64 (pares `lane, lane+64`).
__device__ __forceinline__ void aplicar_norm_rope_wave64(
    uint16_t raw0,
    uint16_t raw1,
    uint16_t w0_bf,
    uint16_t w1_bf,
    float eps,
    float passo_log2,
    int64_t pos,
    uint32_t lane,
    uint16_t& out0,
    uint16_t& out1
) {
    const float x0 = bf16_para_f32(raw0);
    const float x1 = bf16_para_f32(raw1);
    const float soma_quad = reduzir_soma_wave64(fmaf(x0, x0, x1 * x1));
    const float inv_rms = rsqrtf(soma_quad * (1.0f / 128.0f) + eps);

    const float n0 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(x0 * inv_rms)) * bf16_para_f32(w0_bf)));
    const float n1 = bf16_para_f32(f32_para_bf16_rne(bf16_para_f32(f32_para_bf16_rne(x1 * inv_rms)) * bf16_para_f32(w1_bf)));

    const float inv_freq = exp2f(passo_log2 * float(2u * lane));
    const float angulo = float(pos) * inv_freq;
    float s = 0.0f;
    float c = 1.0f;
    sincosf(angulo, &s, &c);

    const float r0 = fmaf(n0, c, -(n1 * s));
    const float r1 = fmaf(n1, c, n0 * s);
    out0 = f32_para_bf16_rne(r0);
    out1 = f32_para_bf16_rne(r1);
}

// =================================================================================================
// (a) Extração de taps alvo: `hc_mean` (4 ramos Flash-Next) e cópia direta (`mixed_a` Qwen4)
// =================================================================================================

// @llmdoc Reduz `entrada_hc [N, 4*H]` pela média FP32 dos 4 ramos HC direto na fatia `col_offset` de `taps_cat`.
__global__ void kernel_dflash2_extrair_hc_mean4_bf16(
    const uint16_t* __restrict__ entrada_hc,
    uint16_t* __restrict__ taps_cat,
    uint32_t H,
    uint32_t col_offset,
    uint32_t stride_saida
) {
    const uint32_t n = blockIdx.x;
    const uint32_t n_u4 = H >> 3;
    const uint4* base_in = reinterpret_cast<const uint4*>(entrada_hc + size_t(n) * 4u * size_t(H));
    uint4* base_out = reinterpret_cast<uint4*>(taps_cat + size_t(n) * size_t(stride_saida) + size_t(col_offset));

    for (uint32_t v = threadIdx.x; v < n_u4; v += blockDim.x) {
        const uint4 r0 = base_in[v + 0u * n_u4];
        const uint4 r1 = base_in[v + 1u * n_u4];
        const uint4 r2 = base_in[v + 2u * n_u4];
        const uint4 r3 = base_in[v + 3u * n_u4];
        const uint32_t a0[4] = {r0.x, r0.y, r0.z, r0.w};
        const uint32_t a1[4] = {r1.x, r1.y, r1.z, r1.w};
        const uint32_t a2[4] = {r2.x, r2.y, r2.z, r2.w};
        const uint32_t a3[4] = {r3.x, r3.y, r3.z, r3.w};
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float s0 = (bf16_para_f32(uint16_t(a0[j])) + bf16_para_f32(uint16_t(a1[j]))) +
                             (bf16_para_f32(uint16_t(a2[j])) + bf16_para_f32(uint16_t(a3[j])));
            const float s1 = (bf16_para_f32(uint16_t(a0[j] >> 16)) + bf16_para_f32(uint16_t(a1[j] >> 16))) +
                             (bf16_para_f32(uint16_t(a2[j] >> 16)) + bf16_para_f32(uint16_t(a3[j] >> 16)));
            ao[j] = empacotar_bf16x2(f32_para_bf16_rne(s0 * 0.25f), f32_para_bf16_rne(s1 * 0.25f));
        }
        base_out[v] = make_uint4(ao[0], ao[1], ao[2], ao[3]);
    }
}

// @llmdoc Caminho geral `hc_ramos in [1..8]` (para `hc_ramos==1` faz cópia direta `uint4` sem conversão).
__global__ void kernel_dflash2_extrair_hc_geral_bf16(
    const uint16_t* __restrict__ entrada_hc,
    uint16_t* __restrict__ taps_cat,
    uint32_t H,
    uint32_t hc_ramos,
    uint32_t col_offset,
    uint32_t stride_saida
) {
    const uint32_t n = blockIdx.x;
    const uint32_t n_u4 = H >> 3;
    const uint4* base_in = reinterpret_cast<const uint4*>(entrada_hc + size_t(n) * size_t(hc_ramos) * size_t(H));
    uint4* base_out = reinterpret_cast<uint4*>(taps_cat + size_t(n) * size_t(stride_saida) + size_t(col_offset));

    if (hc_ramos == 1u) {
        for (uint32_t v = threadIdx.x; v < n_u4; v += blockDim.x) {
            base_out[v] = base_in[v];
        }
        return;
    }

    const float inv_ramos = 1.0f / float(hc_ramos);
    for (uint32_t v = threadIdx.x; v < n_u4; v += blockDim.x) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t r = 0u; r < hc_ramos; ++r) {
            const uint4 vr = base_in[v + r * n_u4];
            const uint32_t ar[4] = {vr.x, vr.y, vr.z, vr.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc0[j] += bf16_para_f32(uint16_t(ar[j]));
                acc1[j] += bf16_para_f32(uint16_t(ar[j] >> 16));
            }
        }
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ao[j] = empacotar_bf16x2(f32_para_bf16_rne(acc0[j] * inv_ramos), f32_para_bf16_rne(acc1[j] * inv_ramos));
        }
        base_out[v] = make_uint4(ao[0], ao[1], ao[2], ao[3]);
    }
}

// =================================================================================================
// (b) `Qwen3RMSNorm` BF16 vetorizado (`uint4`, acumulação FP32, `H=2048` / `2560` em 1 leitura)
// =================================================================================================

// @llmdoc Executa `Qwen3RMSNorm` BF16 com redução DPP + 4 floats em LDS (1 passagem HBM3 para `H <= 4096`).
__global__ void kernel_dflash2_rmsnorm_bf16(
    const uint16_t* __restrict__ entrada,
    const uint16_t* __restrict__ peso,
    uint16_t* __restrict__ saida,
    uint32_t H,
    float eps
) {
    __shared__ float s_soma[4];
    const uint32_t linha = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t n_u4 = H >> 3;

    const uint4* ptr_in = reinterpret_cast<const uint4*>(entrada + size_t(linha) * size_t(H));
    const uint4* ptr_w = reinterpret_cast<const uint4*>(peso);
    uint4* ptr_out = reinterpret_cast<uint4*>(saida + size_t(linha) * size_t(H));

    if (H <= kDFlash2MaxHFuso) {
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
        float sq = 0.0f;
        if (tid < n_u4) {
            x0 = ptr_in[tid];
            sq += soma_quad_u4_bf16(x0);
        }
        if (tid + 256u < n_u4) {
            x1 = ptr_in[tid + 256u];
            sq += soma_quad_u4_bf16(x1);
        }
        const float sw = reduzir_soma_wave64(sq);
        if (lane == 0u) s_soma[wave_id] = sw;
        __syncthreads();
        const float soma_total = (s_soma[0] + s_soma[1]) + (s_soma[2] + s_soma[3]);
        const float inv_rms = rsqrtf(soma_total / float(H) + eps);
        if (tid < n_u4) {
            ptr_out[tid] = aplicar_rmsnorm_u4_bf16(x0, ptr_w[tid], inv_rms);
        }
        if (tid + 256u < n_u4) {
            ptr_out[tid + 256u] = aplicar_rmsnorm_u4_bf16(x1, ptr_w[tid + 256u], inv_rms);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t v = tid; v < n_u4; v += 256u) {
        sq += soma_quad_u4_bf16(ptr_in[v]);
    }
    const float sw = reduzir_soma_wave64(sq);
    if (lane == 0u) s_soma[wave_id] = sw;
    __syncthreads();
    const float soma_total = (s_soma[0] + s_soma[1]) + (s_soma[2] + s_soma[3]);
    const float inv_rms = rsqrtf(soma_total / float(H) + eps);
    for (uint32_t v = tid; v < n_u4; v += 256u) {
        ptr_out[v] = aplicar_rmsnorm_u4_bf16(ptr_in[v], ptr_w[v], inv_rms);
    }
}

// =================================================================================================
// (c) `GroupedDynamicCausalConv` pré-subcamada (`k=2, g=16`, estritamente dentro do bloco `T`)
// =================================================================================================

// @llmdoc Calcula 8 canais da convolução 2-tap agrupada `y[t] = (b0+d0)*x[t] + (t%T>=1 ? (b1+d1)*x[t-1] : 0)`.
__device__ __forceinline__ uint4 conv2_u4_bf16(
    uint4 vx0,
    uint4 vb0,
    float d0,
    bool tem_ant,
    uint4 vx1,
    uint4 vb1,
    float d1
) {
    const uint32_t ax0[4] = {vx0.x, vx0.y, vx0.z, vx0.w};
    const uint32_t ab0[4] = {vb0.x, vb0.y, vb0.z, vb0.w};
    const uint32_t ax1[4] = {vx1.x, vx1.y, vx1.z, vx1.w};
    const uint32_t ab1[4] = {vb1.x, vb1.y, vb1.z, vb1.w};
    uint32_t ao[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x0_lo = bf16_para_f32(uint16_t(ax0[j]));
        const float x0_hi = bf16_para_f32(uint16_t(ax0[j] >> 16));
        const float k0_lo = bf16_para_f32(uint16_t(ab0[j])) + d0;
        const float k0_hi = bf16_para_f32(uint16_t(ab0[j] >> 16)) + d0;
        float y_lo = k0_lo * x0_lo;
        float y_hi = k0_hi * x0_hi;
        if (tem_ant) {
            const float x1_lo = bf16_para_f32(uint16_t(ax1[j]));
            const float x1_hi = bf16_para_f32(uint16_t(ax1[j] >> 16));
            const float k1_lo = bf16_para_f32(uint16_t(ab1[j])) + d1;
            const float k1_hi = bf16_para_f32(uint16_t(ab1[j] >> 16)) + d1;
            y_lo = fmaf(k1_lo, x1_lo, y_lo);
            y_hi = fmaf(k1_hi, x1_hi, y_hi);
        }
        ao[j] = empacotar_bf16x2(f32_para_bf16_rne(y_lo), f32_para_bf16_rne(y_hi));
    }
    return make_uint4(ao[0], ao[1], ao[2], ao[3]);
}

// @llmdoc Convolução dinâmica causal agrupada pré-subcamada (lado 0 de `proj_din`, nunca cruza borda de bloco `T`).
__global__ void kernel_dflash2_conv_pre_bf16(
    const uint16_t* __restrict__ oculto,
    const uint16_t* __restrict__ proj_din,
    const uint16_t* __restrict__ base_pre,
    uint16_t* __restrict__ saida,
    uint32_t T,
    uint32_t H
) {
    const uint32_t linha = blockIdx.x;
    const uint32_t t_local = linha % T;
    const bool tem_ant = (t_local >= 1u);
    const uint32_t n_u4 = H >> 3;
    const uint32_t grupos = H >> 4;

    const uint4* x_cur = reinterpret_cast<const uint4*>(oculto + size_t(linha) * size_t(H));
    const uint4* x_ant = tem_ant ? reinterpret_cast<const uint4*>(oculto + size_t(linha - 1u) * size_t(H)) : x_cur;
    const uint4* b0_ptr = reinterpret_cast<const uint4*>(base_pre);
    const uint4* b1_ptr = reinterpret_cast<const uint4*>(base_pre + size_t(H));
    const uint16_t* din_row = proj_din + size_t(linha) * size_t(4u * grupos);
    uint4* out_ptr = reinterpret_cast<uint4*>(saida + size_t(linha) * size_t(H));

    for (uint32_t v = threadIdx.x; v < n_u4; v += blockDim.x) {
        const uint32_t grp = v >> 1;
        const float d0 = bf16_para_f32(din_row[0u * grupos + grp]);
        const float d1 = tem_ant ? bf16_para_f32(din_row[1u * grupos + grp]) : 0.0f;
        const uint4 vx0 = x_cur[v];
        const uint4 vx1 = tem_ant ? x_ant[v] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 vb0 = b0_ptr[v];
        const uint4 vb1 = tem_ant ? b1_ptr[v] : make_uint4(0u, 0u, 0u, 0u);
        out_ptr[v] = conv2_u4_bf16(vx0, vb0, d0, tem_ant, vx1, vb1, d1);
    }
}

// =================================================================================================
// (d) Pós-conv (`lado 1`) + soma residual in-place + `RMSNorm` opcional em 1 passada HBM3
// =================================================================================================

// @llmdoc Soma elemento a elemento dois `uint4` de BF16 em FP32->BF16 e devolve resultado empacotado.
__device__ __forceinline__ uint4 somar_u4_bf16(uint4 a, uint4 b) {
    const uint32_t aa[4] = {a.x, a.y, a.z, a.w};
    const uint32_t ab[4] = {b.x, b.y, b.z, b.w};
    uint32_t ao[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float s0 = bf16_para_f32(uint16_t(aa[j])) + bf16_para_f32(uint16_t(ab[j]));
        const float s1 = bf16_para_f32(uint16_t(aa[j] >> 16)) + bf16_para_f32(uint16_t(ab[j] >> 16));
        ao[j] = empacotar_bf16x2(f32_para_bf16_rne(s0), f32_para_bf16_rne(s1));
    }
    return make_uint4(ao[0], ao[1], ao[2], ao[3]);
}

// @llmdoc Funde pós-conv (`lado 1` de `proj_din`, `base_kernel[1]`), soma em `residual` in-place e `RMSNorm` opcional.
__global__ void kernel_dflash2_conv_pos_add_rmsnorm_bf16(
    const uint16_t* __restrict__ oculto_sub,
    const uint16_t* __restrict__ proj_din,
    const uint16_t* __restrict__ base_pos,
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ norm_peso,
    uint16_t* __restrict__ normed_out,
    uint32_t T,
    uint32_t H,
    float eps
) {
    __shared__ float s_soma[4];
    const uint32_t linha = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t t_local = linha % T;
    const bool tem_ant = (t_local >= 1u);
    const uint32_t n_u4 = H >> 3;
    const uint32_t grupos = H >> 4;

    const uint4* x_cur = reinterpret_cast<const uint4*>(oculto_sub + size_t(linha) * size_t(H));
    const uint4* x_ant = tem_ant ? reinterpret_cast<const uint4*>(oculto_sub + size_t(linha - 1u) * size_t(H)) : x_cur;
    const uint4* b0_ptr = reinterpret_cast<const uint4*>(base_pos);
    const uint4* b1_ptr = reinterpret_cast<const uint4*>(base_pos + size_t(H));
    const uint16_t* din_row = proj_din + size_t(linha) * size_t(4u * grupos);
    uint4* res_ptr = reinterpret_cast<uint4*>(residual + size_t(linha) * size_t(H));

    auto calcular_res_u4 = [&](uint32_t v) -> uint4 {
        const uint32_t grp = v >> 1;
        const float d0 = bf16_para_f32(din_row[2u * grupos + grp]);
        const float d1 = tem_ant ? bf16_para_f32(din_row[3u * grupos + grp]) : 0.0f;
        const uint4 vx0 = x_cur[v];
        const uint4 vx1 = tem_ant ? x_ant[v] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 vb0 = b0_ptr[v];
        const uint4 vb1 = tem_ant ? b1_ptr[v] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 y_conv = conv2_u4_bf16(vx0, vb0, d0, tem_ant, vx1, vb1, d1);
        return somar_u4_bf16(res_ptr[v], y_conv);
    };

    if (norm_peso == nullptr) {
        for (uint32_t v = tid; v < n_u4; v += 256u) {
            res_ptr[v] = calcular_res_u4(v);
        }
        return;
    }

    const uint4* w_ptr = reinterpret_cast<const uint4*>(norm_peso);
    uint4* norm_ptr = reinterpret_cast<uint4*>(normed_out + size_t(linha) * size_t(H));

    if (H <= kDFlash2MaxHFuso) {
        uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
        float sq = 0.0f;
        if (tid < n_u4) {
            r0 = calcular_res_u4(tid);
            res_ptr[tid] = r0;
            sq += soma_quad_u4_bf16(r0);
        }
        if (tid + 256u < n_u4) {
            r1 = calcular_res_u4(tid + 256u);
            res_ptr[tid + 256u] = r1;
            sq += soma_quad_u4_bf16(r1);
        }
        const float sw = reduzir_soma_wave64(sq);
        if (lane == 0u) s_soma[wave_id] = sw;
        __syncthreads();
        const float soma_total = (s_soma[0] + s_soma[1]) + (s_soma[2] + s_soma[3]);
        const float inv_rms = rsqrtf(soma_total / float(H) + eps);
        if (tid < n_u4) {
            norm_ptr[tid] = aplicar_rmsnorm_u4_bf16(r0, w_ptr[tid], inv_rms);
        }
        if (tid + 256u < n_u4) {
            norm_ptr[tid + 256u] = aplicar_rmsnorm_u4_bf16(r1, w_ptr[tid + 256u], inv_rms);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t v = tid; v < n_u4; v += 256u) {
        const uint4 rv = calcular_res_u4(v);
        res_ptr[v] = rv;
        sq += soma_quad_u4_bf16(rv);
    }
    const float sw = reduzir_soma_wave64(sq);
    if (lane == 0u) s_soma[wave_id] = sw;
    __syncthreads();
    const float soma_total = (s_soma[0] + s_soma[1]) + (s_soma[2] + s_soma[3]);
    const float inv_rms = rsqrtf(soma_total / float(H) + eps);
    for (uint32_t v = tid; v < n_u4; v += 256u) {
        norm_ptr[v] = aplicar_rmsnorm_u4_bf16(res_ptr[v], w_ptr[v], inv_rms);
    }
}

// =================================================================================================
// (e) Atualização incremental do cache KV circular SWA-2048 (`k_norm` + RoPE NeoX + scatter `(pos % W)`)
// =================================================================================================

// @llmdoc 1 wave64 por `(t_idx, h_kv, b)`: aplica `k_norm` + RoPE NeoX em `pos = pos_ctx_dev[b] + t_rel` e grava em `(pos % W)`.
__global__ void kernel_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
    const uint16_t* __restrict__ kv_proj,
    const uint16_t* __restrict__ k_norm_peso,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ pos_ctx_dev,
    const int32_t* __restrict__ n_acc_dev,
    const int32_t* __restrict__ slot_ids_dev,
    uint32_t B_max,
    uint32_t T_max,
    uint32_t W,
    uint32_t n_kv,
    float eps,
    float passo_log2
) {
    const uint32_t t_idx = blockIdx.x;
    const uint32_t h_kv = blockIdx.y;
    const uint32_t b = blockIdx.z;
    const uint32_t lane = threadIdx.x;

    const int32_t slot_b = slot_ids_dev[b];
    if (slot_b < 0 || uint32_t(slot_b) >= B_max) return;

    const int32_t n_acc_raw = n_acc_dev[b];
    if (n_acc_raw <= 0) return;
    const uint32_t n_ef = (uint32_t(n_acc_raw) > T_max) ? T_max : uint32_t(n_acc_raw);
    const uint32_t descarte = (n_ef > W) ? (n_ef - W) : 0u;
    const uint32_t t_rel = descarte + t_idx;
    if (t_rel >= n_ef) return;

    const int64_t pos = int64_t(pos_ctx_dev[b]) + int64_t(t_rel);
    if (pos < 0) return;
    const uint32_t slot_fis = uint32_t(pos % int64_t(W));

    const size_t linha = size_t(b) * size_t(T_max) + size_t(t_rel);
    const size_t stride_kv = size_t(2u * n_kv) * 128u;
    const uint16_t* k_in = kv_proj + linha * stride_kv + size_t(h_kv) * 128u;
    const uint16_t* v_in = kv_proj + linha * stride_kv + size_t(n_kv + h_kv) * 128u;

    uint16_t kr0 = 0u;
    uint16_t kr1 = 0u;
    aplicar_norm_rope_wave64(
        k_in[lane],
        k_in[lane + 64u],
        k_norm_peso[lane],
        k_norm_peso[lane + 64u],
        eps,
        passo_log2,
        pos,
        lane,
        kr0,
        kr1
    );

    const size_t dst = ((size_t(slot_b) * size_t(W) + size_t(slot_fis)) * size_t(n_kv) + size_t(h_kv)) * 128u;
    k_cache[dst + lane] = kr0;
    k_cache[dst + lane + 64u] = kr1;
    v_cache[dst + lane] = v_in[lane];
    v_cache[dst + lane + 64u] = v_in[lane + 64u];
}

// =================================================================================================
// (f) QKV split + `q_norm`/`k_norm` + RoPE NeoX (`pos_bloco_dev[b] + (t % T)`) em 1 kernel
// =================================================================================================

// @llmdoc 1 wave64 por `(head_idx, t, b)`: separa `q_out`, `k_ruido`, `v_ruido` aplicando `q_norm`/`k_norm` + RoPE.
__global__ void kernel_dflash2_qkv_norm_rope_dev_bf16(
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ q_norm_peso,
    const uint16_t* __restrict__ k_norm_peso,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_ruido,
    uint16_t* __restrict__ v_ruido,
    const int32_t* __restrict__ pos_bloco_dev,
    uint32_t T,
    uint32_t n_q,
    uint32_t n_kv,
    float eps,
    float passo_log2
) {
    const uint32_t head_idx = blockIdx.x;
    const uint32_t t_local = blockIdx.y;
    const uint32_t b = blockIdx.z;
    const uint32_t lane = threadIdx.x;

    const size_t linha = size_t(b) * size_t(T) + size_t(t_local);
    const size_t stride_qkv = size_t(n_q + 2u * n_kv) * 128u;
    const uint16_t* src = qkv + linha * stride_qkv + size_t(head_idx) * 128u;

    const int64_t pos = int64_t(pos_bloco_dev[b]) + int64_t(t_local % T);
    if (head_idx < n_q) {
        uint16_t o0 = 0u;
        uint16_t o1 = 0u;
        aplicar_norm_rope_wave64(
            src[lane],
            src[lane + 64u],
            q_norm_peso[lane],
            q_norm_peso[lane + 64u],
            eps,
            passo_log2,
            pos,
            lane,
            o0,
            o1
        );
        const size_t dst = (linha * size_t(n_q) + size_t(head_idx)) * 128u;
        q_out[dst + lane] = o0;
        q_out[dst + lane + 64u] = o1;
        return;
    }

    if (head_idx < n_q + n_kv) {
        const uint32_t h_kv = head_idx - n_q;
        uint16_t o0 = 0u;
        uint16_t o1 = 0u;
        aplicar_norm_rope_wave64(
            src[lane],
            src[lane + 64u],
            k_norm_peso[lane],
            k_norm_peso[lane + 64u],
            eps,
            passo_log2,
            pos,
            lane,
            o0,
            o1
        );
        const size_t dst = (linha * size_t(n_kv) + size_t(h_kv)) * 128u;
        k_ruido[dst + lane] = o0;
        k_ruido[dst + lane + 64u] = o1;
        return;
    }

    const uint32_t h_kv = head_idx - n_q - n_kv;
    const size_t dst = (linha * size_t(n_kv) + size_t(h_kv)) * 128u;
    v_ruido[dst + lane] = src[lane];
    v_ruido[dst + lane + 64u] = src[lane + 64u];
}

// =================================================================================================
// (g) Atenção GQA direta sobre cache KV circular SWA-2048 + bloco de ruído (0 unwrap, 0 `torch.cat`)
// =================================================================================================

// @llmdoc 1 CTA (`Block=256`, 4 waves) por `(h_q, tq, b)`: online softmax FP32 com redução DPP + fusão 4-wave em LDS.
__global__ void kernel_dflash2_attn_swa_dev_bf16(
    const uint16_t* __restrict__ q_in,
    const uint16_t* __restrict__ k_ruido,
    const uint16_t* __restrict__ v_ruido,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ saida,
    const int32_t* __restrict__ pos_bloco_dev,
    const int32_t* __restrict__ slot_ids_dev,
    uint32_t B_max,
    uint32_t T,
    uint32_t W,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t is_causal,
    float escala
) {
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o0[4][64];
    __shared__ float s_o1[4][64];

    const uint32_t h_q = blockIdx.x;
    const uint32_t tq = blockIdx.y;
    const uint32_t b = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6;
    const uint32_t lane = tid & 63u;

    const size_t linha_q = size_t(b) * size_t(T) + size_t(tq);
    const size_t off_q = (linha_q * size_t(n_q) + size_t(h_q)) * 128u;

    const int32_t slot_b = slot_ids_dev[b];
    const int64_t pos_bloco = int64_t(pos_bloco_dev[b]);
    if (slot_b < 0 || uint32_t(slot_b) >= B_max || pos_bloco < 0) {
        if (wave_id == 0u) {
            saida[off_q + lane] = 0u;
            saida[off_q + lane + 64u] = 0u;
        }
        return;
    }

    const uint32_t gqa = n_q / n_kv;
    const uint32_t h_kv = h_q / gqa;
    const float q0 = bf16_para_f32(q_in[off_q + lane]) * escala;
    const float q1 = bf16_para_f32(q_in[off_q + lane + 64u]) * escala;

    // Intervalo exato de contexto visível sob janela deslizante SWA `W`: `(pos_q - pos_k) < W`.
    const int64_t pos_q = pos_bloco + int64_t(tq);
    const int64_t pos_ctx_ini = (pos_bloco > int64_t(W)) ? (pos_bloco - int64_t(W)) : 0;
    const int64_t pos_swa_min = (pos_q - int64_t(W) + 1 > 0) ? (pos_q - int64_t(W) + 1) : 0;
    const int64_t pos_vis_ini = (pos_swa_min > pos_ctx_ini) ? pos_swa_min : pos_ctx_ini;
    const int32_t n_ctx_vis = (pos_bloco > pos_vis_ini) ? int32_t(pos_bloco - pos_vis_ini) : 0;
    const int32_t n_ruido_vis = (is_causal != 0u) ? int32_t(tq + 1u) : int32_t(T);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    auto acumular_kv = [&](const uint16_t* k_ptr, const uint16_t* v_ptr) {
        const float k0 = bf16_para_f32(k_ptr[lane]);
        const float k1 = bf16_para_f32(k_ptr[lane + 64u]);
        const float score = reduzir_soma_wave64(fmaf(q0, k0, q1 * k1));
        const float m_novo = fmax_propagar_nan_f32(m_val, score);
        const float alpha = (l_val == 0.0f) ? 0.0f : expf(m_val - m_novo);
        const float beta = expf(score - m_novo);
        const float v0 = bf16_para_f32(v_ptr[lane]);
        const float v1 = bf16_para_f32(v_ptr[lane + 64u]);
        l_val = fmaf(l_val, alpha, beta);
        o0 = fmaf(beta, v0, o0 * alpha);
        o1 = fmaf(beta, v1, o1 * alpha);
        m_val = m_novo;
    };

    const size_t base_slot = size_t(slot_b) * size_t(W);
    for (int32_t i = int32_t(wave_id); i < n_ctx_vis; i += 4) {
        const int64_t pos_k = pos_vis_ini + int64_t(i);
        const uint32_t slot_fis = uint32_t(pos_k % int64_t(W));
        const size_t off_kv = ((base_slot + size_t(slot_fis)) * size_t(n_kv) + size_t(h_kv)) * 128u;
        acumular_kv(k_cache + off_kv, v_cache + off_kv);
    }

    const size_t base_ruido_b = size_t(b) * size_t(T);
    for (int32_t tk = int32_t(wave_id); tk < n_ruido_vis; tk += 4) {
        const size_t off_r = ((base_ruido_b + size_t(tk)) * size_t(n_kv) + size_t(h_kv)) * 128u;
        acumular_kv(k_ruido + off_r, v_ruido + off_r);
    }

    if (lane == 0u) {
        s_m[wave_id] = m_val;
        s_l[wave_id] = l_val;
    }
    s_o0[wave_id][lane] = o0;
    s_o1[wave_id][lane] = o1;
    __syncthreads();

    if (wave_id == 0u) {
        float m_glob = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] != 0.0f || isnan(s_m[w])) {
                m_glob = fmax_propagar_nan_f32(m_glob, s_m[w]);
            }
        }
        float l_glob = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float lw = s_l[w];
            if (lw != 0.0f || isnan(s_m[w])) {
                const float fator = expf(s_m[w] - m_glob);
                l_glob = fmaf(lw, fator, l_glob);
                acc0 = fmaf(s_o0[w][lane], fator, acc0);
                acc1 = fmaf(s_o1[w][lane], fator, acc1);
            }
        }
        const float inv_l = (l_glob != 0.0f || isnan(l_glob)) ? (1.0f / l_glob) : 0.0f;
        saida[off_q + lane] = f32_para_bf16_rne(acc0 * inv_l);
        saida[off_q + lane + 64u] = f32_para_bf16_rne(acc1 * inv_l);
    }
}

// =================================================================================================
// (g2) Atenção GQA agrupada MFMA `16×16×16` BF16 + Split-KV em 2 fases sobre cache SWA-2048 (ABI v5)
// =================================================================================================

// @llmdoc Fase 1 Split-KV GQA MFMA `16×16×16` BF16 (`Block=256`, 4 waves = 2×M × 2×KV, 0 `ds_bpermute`):
//         agrupa até 32 linhas de query `(gqa × T)` por `(b, h_kv)` lendo `K/V` 1× via `uint4` com
//         software-pipelining, máscara exata SWA-2048 `(pos_q - pos_k) < W` e causal/bidirecional.
//         Quando `n_splits == 1`, grava diretamente em `saida` BF16 pulando a Fase 2.
__global__ __launch_bounds__(256, 2) void kernel_dflash2_attn_swa_splitkv_fase1_bf16(
    const uint16_t* __restrict__ q_in,
    const uint16_t* __restrict__ k_ruido,
    const uint16_t* __restrict__ v_ruido,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ saida,
    float* __restrict__ split_o,
    float* __restrict__ split_ml,
    const int32_t* __restrict__ pos_bloco_dev,
    const int32_t* __restrict__ slot_ids_dev,
    uint32_t B_max,
    uint32_t T,
    uint32_t W,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t is_causal,
    uint32_t n_splits,
    float escala
) {
    __shared__ uint64_t s_q[2][16][33];  // 8.448 B (0 conflito, reduz 16 VGPRs mantendo Q residente)
    __shared__ union {
        struct {
            uint64_t k[2][16][33];   // 8.448 B (0 conflito em leitura/escrita)
            uint16_t v[2][128][16];  // 8.192 B (swizzle XOR 2 níveis, 0 conflito em leitura)
        } kv;                        // 16.640 B
        struct {
            float o[2][16][128];     // 16.384 B
            float m[2][16];          //    128 B
            float l[2][16];          //    128 B
        } ep;                        // 16.640 B
    } lds;
    __shared__ uint16_t s_p[4][16][20];  // 2.560 B (stride 40 B -> 0 conflito em ds_read_b64)

    const uint32_t m_blk = blockIdx.x;
    const uint32_t split_id = blockIdx.y;
    const uint32_t bh_kv = blockIdx.z;
    const uint32_t b = bh_kv / n_kv;
    const uint32_t h_kv = bh_kv - b * n_kv;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6;
    const uint32_t wave_m = wave_id & 1u;  // 0: linhas 0..15, 1: linhas 16..31
    const uint32_t wave_k = wave_id >> 1;  // 0: tiles pares, 1: tiles ímpares
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;      // 0..3
    const uint32_t off16 = lane & 15u;     // 0..15

    const uint32_t gqa = n_q / n_kv;
    const uint32_t M_Q = gqa * T;
    const uint32_t m_base_wave = m_blk * 32u + wave_m * 16u;

    const int32_t slot_b = slot_ids_dev[b];
    const int64_t pos_bloco = int64_t(pos_bloco_dev[b]);

    auto emitir_vazio = [&]() {
        if (wave_k != 0u) return;
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t r_q = m_base_wave + (grupo << 2) + reg;
            if (r_q < M_Q) {
                const uint32_t tq = r_q / gqa;
                const uint32_t h_q = h_kv * gqa + (r_q - tq * gqa);
                const size_t base_q = (size_t(b) * size_t(T) + size_t(tq)) * size_t(n_q) + size_t(h_q);
                if (n_splits == 1u) {
                    uint16_t* dst_q = saida + base_q * 128u;
                    #pragma unroll
                    for (uint32_t dt = 0u; dt < 8u; ++dt) {
                        dst_q[dt * 16u + off16] = 0u;
                    }
                } else if (off16 == 0u) {
                    const size_t base_s = (base_q * size_t(n_splits) + size_t(split_id)) * 2u;
                    split_ml[base_s + 0u] = -INFINITY;
                    split_ml[base_s + 1u] = 0.0f;
                }
            }
        }
    };

    if (slot_b < 0 || uint32_t(slot_b) >= B_max || pos_bloco < 0) {
        emitir_vazio();
        return;
    }

    // União exata das posições de contexto visíveis por qualquer `tq in [0, T)` sob SWA `W`: `(pos_q - pos_k) < W`.
    const int64_t pos_union_ini = (pos_bloco - int64_t(W) + 1 > 0) ? (pos_bloco - int64_t(W) + 1) : 0;
    const int32_t n_ctx_union = (pos_bloco > pos_union_ini) ? int32_t(pos_bloco - pos_union_ini) : 0;
    const int32_t n_keys_tot = n_ctx_union + int32_t(T);
    const uint32_t n_tiles_k = uint32_t((n_keys_tot + 15) >> 4);
    const uint32_t tile_ini = (n_tiles_k * split_id) / n_splits;
    const uint32_t tile_fim = (n_tiles_k * (split_id + 1u)) / n_splits;
    const uint32_t n_loc = tile_fim - tile_ini;
    if (n_loc == 0u) {
        emitir_vazio();
        return;
    }

    // Pré-carrega `Q` [32, 128] BF16 exato em `s_q[2][16][33]` (0 conflito, 1× por CTA).
    // Mapeamento cooperativo 100% coalescido: 256 threads carregam 32 linhas × 16 `uint4` (`2× uint4`/thread).
    {
        const uint32_t q_d_u4 = tid & 15u;
        const uint32_t q_r0 = tid >> 4;       // 0..15 (`wave_m = 0`)
        const uint32_t q_r1 = q_r0 + 16u;     // 16..31 (`wave_m = 1`)
        const uint32_t r_glob0 = m_blk * 32u + q_r0;
        const uint32_t r_glob1 = m_blk * 32u + q_r1;
        uint4 vq0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 vq1 = make_uint4(0u, 0u, 0u, 0u);
        if (r_glob0 < M_Q) {
            const uint32_t tq0 = r_glob0 / gqa;
            const uint32_t hq0 = h_kv * gqa + (r_glob0 - tq0 * gqa);
            const size_t off0 = ((size_t(b) * size_t(T) + size_t(tq0)) * size_t(n_q) + size_t(hq0)) * 128u;
            vq0 = reinterpret_cast<const uint4*>(q_in + off0)[q_d_u4];
        }
        if (r_glob1 < M_Q) {
            const uint32_t tq1 = r_glob1 / gqa;
            const uint32_t hq1 = h_kv * gqa + (r_glob1 - tq1 * gqa);
            const size_t off1 = ((size_t(b) * size_t(T) + size_t(tq1)) * size_t(n_q) + size_t(hq1)) * 128u;
            vq1 = reinterpret_cast<const uint4*>(q_in + off1)[q_d_u4];
        }
        s_q[0][q_r0][q_d_u4 * 2u + 0u] = uint64_t(vq0.x) | (uint64_t(vq0.y) << 32);
        s_q[0][q_r0][q_d_u4 * 2u + 1u] = uint64_t(vq0.z) | (uint64_t(vq0.w) << 32);
        s_q[1][q_r0][q_d_u4 * 2u + 0u] = uint64_t(vq1.x) | (uint64_t(vq1.y) << 32);
        s_q[1][q_r0][q_d_u4 * 2u + 1u] = uint64_t(vq1.z) | (uint64_t(vq1.w) << 32);
    }

    // Metadados compactos das 4 linhas de query desta lane (`grupo*4 + reg`), economizando 6 VGPRs.
    uint32_t r_val_mask = 0u;
    uint32_t tq_pack = 0u;
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t r_q = m_base_wave + (grupo << 2) + reg;
        if (r_q < M_Q) {
            r_val_mask |= (1u << reg);
            tq_pack |= ((r_q / gqa) & 15u) << (reg << 2);
        }
    }

    F32x4 acc_o[8];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        acc_o[dt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_val[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t slot_union_ini = uint32_t(pos_union_ini % int64_t(W));
    const size_t base_slot = size_t(slot_b) * size_t(W);
    const size_t base_ruido_b = size_t(b) * size_t(T);

    // Mapeamento cooperativo 100% coalescido: 128 threads por `wave_k` carregam 16 chaves × 128 BF16 (`2× uint4`/thread).
    const uint32_t local_tid = (wave_m << 6) | lane;
    const uint32_t k_r0 = local_tid >> 4;   // 0..7
    const uint32_t k_r1 = k_r0 + 8u;        // 8..15
    const uint32_t d_u4 = local_tid & 15u;  // 0..15 -> 128 BF16 = 256 B contíguos por 16 lanes

    auto carregar_kv_linha = [&](int32_t k_idx, uint4& k_out, uint4& v_out) {
        if (k_idx < n_keys_tot) {
            if (k_idx < n_ctx_union) {
                uint32_t slot_fis = slot_union_ini + uint32_t(k_idx);
                if (slot_fis >= W) slot_fis -= W;
                const size_t off = ((base_slot + size_t(slot_fis)) * size_t(n_kv) + size_t(h_kv)) * 128u;
                k_out = reinterpret_cast<const uint4*>(k_cache + off)[d_u4];
                v_out = reinterpret_cast<const uint4*>(v_cache + off)[d_u4];
            } else {
                const int32_t tk = k_idx - n_ctx_union;
                const size_t off = ((base_ruido_b + size_t(tk)) * size_t(n_kv) + size_t(h_kv)) * 128u;
                k_out = reinterpret_cast<const uint4*>(k_ruido + off)[d_u4];
                v_out = reinterpret_cast<const uint4*>(v_ruido + off)[d_u4];
            }
        } else {
            k_out = make_uint4(0u, 0u, 0u, 0u);
            v_out = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto carregar_kv_tile = [&](uint32_t tile_id, uint4 (&k_dst)[2], uint4 (&v_dst)[2]) {
        if (tile_id < tile_fim) {
            const int32_t k_base = int32_t(tile_id << 4);
            carregar_kv_linha(k_base + int32_t(k_r0), k_dst[0], v_dst[0]);
            carregar_kv_linha(k_base + int32_t(k_r1), k_dst[1], v_dst[1]);
        } else {
            k_dst[0] = make_uint4(0u, 0u, 0u, 0u);
            k_dst[1] = make_uint4(0u, 0u, 0u, 0u);
            v_dst[0] = make_uint4(0u, 0u, 0u, 0u);
            v_dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto gravar_v_lds = [&](uint32_t kr, const uint4& vv) {
        const uint32_t d_base = d_u4 << 3;
        const uint32_t ws[4] = {vv.x, vv.y, vv.z, vv.w};
        const uint32_t k_grp = kr >> 2;
        const uint32_t k_in = kr & 3u;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t d0 = d_base + (j << 1);
            const uint32_t d1 = d0 + 1u;
            const uint32_t sw0 = ((k_grp ^ ((d0 >> 2) & 3u) ^ ((d0 >> 4) & 3u)) << 2) | k_in;
            const uint32_t sw1 = ((k_grp ^ ((d1 >> 2) & 3u) ^ ((d1 >> 4) & 3u)) << 2) | k_in;
            lds.kv.v[wave_k][d0][sw0] = uint16_t(ws[j]);
            lds.kv.v[wave_k][d1][sw1] = uint16_t(ws[j] >> 16);
        }
    };

    uint4 k_buf[2];
    uint4 v_buf[2];
    carregar_kv_tile(tile_ini + wave_k, k_buf, v_buf);

    #pragma unroll 1
    for (uint32_t s = 0u; s < n_loc; s += 2u) {
        // Grava o tile atual em LDS (`s_k` + `s_v` transposto com swizzle XOR 2 níveis).
        lds.kv.k[wave_k][k_r0][d_u4 * 2u + 0u] = uint64_t(k_buf[0].x) | (uint64_t(k_buf[0].y) << 32);
        lds.kv.k[wave_k][k_r0][d_u4 * 2u + 1u] = uint64_t(k_buf[0].z) | (uint64_t(k_buf[0].w) << 32);
        lds.kv.k[wave_k][k_r1][d_u4 * 2u + 0u] = uint64_t(k_buf[1].x) | (uint64_t(k_buf[1].y) << 32);
        lds.kv.k[wave_k][k_r1][d_u4 * 2u + 1u] = uint64_t(k_buf[1].z) | (uint64_t(k_buf[1].w) << 32);
        gravar_v_lds(k_r0, v_buf[0]);
        gravar_v_lds(k_r1, v_buf[1]);
        __syncthreads();

        // Prefetch do próximo par de tiles em registradores sobreposto às 16 MFMAs.
        const bool tem_prox = (s + 2u < n_loc);
        if (tem_prox) {
            carregar_kv_tile(tile_ini + s + 2u + wave_k, k_buf, v_buf);
        }
        asm volatile("" ::: "memory");

        if ((s + wave_k < n_loc) && (m_base_wave < M_Q)) {
            const int32_t k_tile_base = int32_t((tile_ini + s + wave_k) << 4);

            // 1) `S = Q @ K^T` [16, 16] em FP32 via 8 MFMAs `16×16×16` BF16 (leituras 0-conflito em `s_q` e `s_k`).
            F32x4 acc_s = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t col_d = (dt << 2) + grupo;
                const BF16x4 a_q = __builtin_bit_cast(BF16x4, s_q[wave_m][off16][col_d]);
                const BF16x4 b_k = __builtin_bit_cast(BF16x4, lds.kv.k[wave_k][off16][col_d]);
                acc_s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_q, b_k, acc_s, 0, 0, 0);
            }

            // 2) Escala FP32 + máscara SWA-2048/causal exata + softmax online DPP (0 LDS, NaN-safe).
            const int32_t k_idx = k_tile_base + int32_t(off16);
            const bool k_ok = (k_idx < n_keys_tot);
            const bool k_eh_ctx = k_ok && (k_idx < n_ctx_union);
            const int64_t pos_k_ctx = pos_union_ini + int64_t(k_idx);
            const int32_t tk_ruido = k_idx - n_ctx_union;

            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                const bool rv = ((r_val_mask >> reg) & 1u) != 0u;
                const uint32_t tq_r = (tq_pack >> (reg << 2)) & 15u;
                bool vis = false;
                if (rv && k_ok) {
                    if (k_eh_ctx) {
                        const int64_t pos_q = pos_bloco + int64_t(tq_r);
                        vis = ((pos_q - pos_k_ctx) < int64_t(W));
                    } else {
                        vis = (is_causal == 0u) || (tk_ruido <= int32_t(tq_r));
                    }
                }
                const float score = vis ? (acc_s[reg] * escala) : -INFINITY;
                const uint32_t tem_vis = reduzir_or_linha16(vis ? 1u : 0u);
                uint16_t p_bf16 = 0u;
                if (tem_vis != 0u) {
                    const float m_tile = reduzir_max_nan_linha16(score);
                    const float m_novo = fmax_propagar_nan_f32(m_val[reg], m_tile);
                    const float alpha = (l_val[reg] == 0.0f) ? 0.0f : expf(m_val[reg] - m_novo);
                    const float p_val = vis ? expf(score - m_novo) : 0.0f;
                    const float l_tile = reduzir_soma_linha16(p_val);
                    l_val[reg] = fmaf(l_val[reg], alpha, l_tile);
                    m_val[reg] = m_novo;
                    p_bf16 = f32_para_bf16_rne(p_val);
                    #pragma unroll
                    for (uint32_t dt = 0u; dt < 8u; ++dt) {
                        acc_o[dt][reg] *= alpha;
                    }
                }
                s_p[wave_id][(grupo << 2) + reg][off16] = p_bf16;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();

            // 3) `O += P @ V` [16, 128] em FP32 via 8 MFMAs `16×16×16` BF16 (0 conflito em `s_p` e `s_v`).
            const BF16x4 a_p = *reinterpret_cast<const BF16x4*>(&s_p[wave_id][off16][grupo << 2]);
            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t d = (dt << 4) + off16;
                const uint32_t k_sw_grp = grupo ^ ((d >> 2) & 3u) ^ ((d >> 4) & 3u);
                const BF16x4 b_v = *reinterpret_cast<const BF16x4*>(&lds.kv.v[wave_k][d][k_sw_grp << 2]);
                acc_o[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_p, b_v, acc_o[dt], 0, 0, 0);
            }
        }

        if (tem_prox) {
            __syncthreads();
        }
    }

    // Epílogo: funde `wave_k = 0` e `wave_k = 1` via união `lds.ep` (0 LDS extra).
    __syncthreads();
    if (wave_k == 1u && m_base_wave < M_Q) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t row16 = (grupo << 2) + reg;
            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                lds.ep.o[wave_m][row16][(dt << 4) + off16] = acc_o[dt][reg];
            }
            if (off16 == 0u) {
                lds.ep.m[wave_m][row16] = m_val[reg];
                lds.ep.l[wave_m][row16] = l_val[reg];
            }
        }
    }
    __syncthreads();

    if (wave_k == 0u && m_base_wave < M_Q) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t row16 = (grupo << 2) + reg;
            const uint32_t r_q = m_base_wave + row16;
            if (r_q >= M_Q) continue;

            const uint32_t tq = r_q / gqa;
            const uint32_t h_q = h_kv * gqa + (r_q - tq * gqa);
            const size_t base_q = (size_t(b) * size_t(T) + size_t(tq)) * size_t(n_q) + size_t(h_q);

            const float ma = m_val[reg];
            const float la = l_val[reg];
            const float mb = lds.ep.m[wave_m][row16];
            const float lb = lds.ep.l[wave_m][row16];
            const bool a_at = (la != 0.0f || isnan(ma));
            const bool b_at = (lb != 0.0f || isnan(mb));

            float m_tot = -INFINITY;
            float l_tot = 0.0f;
            float fa = 0.0f;
            float fb = 0.0f;
            if (a_at && b_at) {
                m_tot = fmax_propagar_nan_f32(ma, mb);
                fa = expf(ma - m_tot);
                fb = expf(mb - m_tot);
                l_tot = fmaf(la, fa, lb * fb);
            } else if (a_at) {
                m_tot = ma;
                l_tot = la;
                fa = 1.0f;
            } else if (b_at) {
                m_tot = mb;
                l_tot = lb;
                fb = 1.0f;
            }

            if (n_splits == 1u) {
                const float inv_l = (l_tot != 0.0f || isnan(l_tot)) ? (1.0f / l_tot) : 0.0f;
                uint16_t* dst_q = saida + base_q * 128u;
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    const uint32_t d = (dt << 4) + off16;
                    const float oa = a_at ? (acc_o[dt][reg] * fa) : 0.0f;
                    const float ob = b_at ? (lds.ep.o[wave_m][row16][d] * fb) : 0.0f;
                    dst_q[d] = f32_para_bf16_rne((oa + ob) * inv_l);
                }
            } else {
                const size_t base_s = base_q * size_t(n_splits) + size_t(split_id);
                if (off16 == 0u) {
                    split_ml[base_s * 2u + 0u] = m_tot;
                    split_ml[base_s * 2u + 1u] = l_tot;
                }
                if (a_at || b_at) {
                    float* dst_o = split_o + base_s * 128u;
                    #pragma unroll
                    for (uint32_t dt = 0u; dt < 8u; ++dt) {
                        const uint32_t d = (dt << 4) + off16;
                        const float oa = a_at ? (acc_o[dt][reg] * fa) : 0.0f;
                        const float ob = b_at ? (lds.ep.o[wave_m][row16][d] * fb) : 0.0f;
                        dst_o[d] = oa + ob;
                    }
                }
            }
        }
    }
}

// @llmdoc Fase 2 Split-KV (`Grid=(n_q, T, B)`, `Block=64`, 1 wave64 por `(h_q, tq, b)`): reduz até
//         `kDFlash2MaxSplitsAttn = 32` parciais `(O, m, l)` residentes em L2 via DPP e grava `saida` BF16.
__global__ __launch_bounds__(64, 4) void kernel_dflash2_attn_swa_splitkv_fase2_bf16(
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    uint16_t* __restrict__ saida,
    uint32_t T,
    uint32_t n_q,
    uint32_t n_splits
) {
    __shared__ float s_fator[kDFlash2MaxSplitsAttn];

    const uint32_t h_q = blockIdx.x;
    const uint32_t tq = blockIdx.y;
    const uint32_t b = blockIdx.z;
    const uint32_t lane = threadIdx.x;

    const size_t base_q = (size_t(b) * size_t(T) + size_t(tq)) * size_t(n_q) + size_t(h_q);
    const float* ml_ptr = split_ml + base_q * size_t(n_splits) * 2u;

    float m_s = -INFINITY;
    float l_s = 0.0f;
    bool ativo = false;
    if (lane < n_splits) {
        m_s = ml_ptr[lane * 2u + 0u];
        l_s = ml_ptr[lane * 2u + 1u];
        ativo = (l_s != 0.0f || isnan(m_s));
    }

    const float m_cand = ativo ? m_s : -INFINITY;
    const float m16 = reduzir_max_nan_linha16(m_cand);
    const float m_glob = fmax_propagar_nan_f32(ler_lane_f32(m16, 0), ler_lane_f32(m16, 16));

    const float fator = ativo ? expf(m_s - m_glob) : 0.0f;
    const float l_contrib = ativo ? (l_s * fator) : 0.0f;
    const float l16 = reduzir_soma_linha16(l_contrib);
    const float l_glob = ler_lane_f32(l16, 0) + ler_lane_f32(l16, 16);

    if (lane < n_splits) {
        s_fator[lane] = fator;
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const float* o_base = split_o + base_q * size_t(n_splits) * 128u;
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float fs = s_fator[s];
        if (fs != 0.0f || isnan(fs)) {
            const float* o_ptr = o_base + size_t(s) * 128u;
            acc0 = fmaf(o_ptr[lane], fs, acc0);
            acc1 = fmaf(o_ptr[lane + 64u], fs, acc1);
        }
    }

    const float inv_l = (l_glob != 0.0f || isnan(l_glob)) ? (1.0f / l_glob) : 0.0f;
    uint16_t* dst = saida + base_q * 128u;
    dst[lane] = f32_para_bf16_rne(acc0 * inv_l);
    dst[lane + 64u] = f32_para_bf16_rne(acc1 * inv_l);
}

// =================================================================================================
// (h) MLP SwiGLU vetorizado (`silu(gate) * up`, sem `rcpf`)
// =================================================================================================

// @llmdoc Funde `silu(gate) * up` sobre `gate_up [N, 2*I]` BF16 -> `saida [N, I]` BF16 com loads/stores `uint4`.
__global__ void kernel_dflash2_swiglu_bf16(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ saida,
    uint32_t I
) {
    const uint32_t n = blockIdx.x;
    const uint32_t n_u4 = I >> 3;
    const uint32_t v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= n_u4) return;

    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up + size_t(n) * size_t(2u * I));
    const uint4* u_ptr = g_ptr + n_u4;
    uint4* out_ptr = reinterpret_cast<uint4*>(saida + size_t(n) * size_t(I));

    const uint4 vg = g_ptr[v];
    const uint4 vu = u_ptr[v];
    const uint32_t ag[4] = {vg.x, vg.y, vg.z, vg.w};
    const uint32_t au[4] = {vu.x, vu.y, vu.z, vu.w};
    uint32_t ao[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g0 = bf16_para_f32(uint16_t(ag[j]));
        const float g1 = bf16_para_f32(uint16_t(ag[j] >> 16));
        const float u0 = bf16_para_f32(uint16_t(au[j]));
        const float u1 = bf16_para_f32(uint16_t(au[j] >> 16));
        ao[j] = empacotar_bf16x2(
            f32_para_bf16_rne(silu_f32_exato(g0) * u0),
            f32_para_bf16_rne(silu_f32_exato(g1) * u1)
        );
    }
    out_ptr[v] = make_uint4(ao[0], ao[1], ao[2], ao[3]);
}

// =================================================================================================
// (i) Top-16 exato em 1 passada (`uint4` + registradores + LDS, 0 `ds_bpermute`, desempate por menor índice)
// =================================================================================================

// @llmdoc 1 CTA (`Block=512`, 8 waves) por linha `m`: extrai top-16 exato de `logits [M, V]` BF16 sem `ds_bpermute`.
__global__ void kernel_dflash2_topk16_bf16(
    const uint16_t* __restrict__ logits,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_vals,
    int32_t* __restrict__ erro_out,
    uint32_t V
) {
    __shared__ uint64_t s_wave_top[8][16];
    __shared__ uint32_t s_wave_err[8];

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6;
    const uint32_t lane = tid & 63u;

    const uint16_t* linha = logits + size_t(m) * size_t(V);
    uint64_t top[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) top[k] = 0ull;
    uint32_t tem_nao_finito = 0u;

    const bool alinhado_u4 = ((V & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(linha) & 15u) == 0u);
    if (alinhado_u4) {
        const uint32_t n_u4 = V >> 3;
        const uint4* ptr_u4 = reinterpret_cast<const uint4*>(linha);
        for (uint32_t v = tid; v < n_u4; v += 512u) {
            const uint4 bloco = carregar_u4_nt(ptr_u4 + v);
            const uint32_t ws[4] = {bloco.x, bloco.y, bloco.z, bloco.w};
            const uint32_t base_idx = v << 3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t b0 = uint16_t(ws[j]);
                const uint16_t b1 = uint16_t(ws[j] >> 16);
                const uint16_t o0 = bf16_para_chave_ord(b0, tem_nao_finito);
                const uint16_t o1 = bf16_para_chave_ord(b1, tem_nao_finito);
                const uint64_t c0 = (uint64_t(o0) << 32) | uint64_t(0xffffffffu - (base_idx + uint32_t(2 * j)));
                const uint64_t c1 = (uint64_t(o1) << 32) | uint64_t(0xffffffffu - (base_idx + uint32_t(2 * j + 1)));
                inserir_top16_reg(top, c0);
                inserir_top16_reg(top, c1);
            }
        }
    } else {
        for (uint32_t idx = tid; idx < V; idx += 512u) {
            const uint16_t o = bf16_para_chave_ord(linha[idx], tem_nao_finito);
            const uint64_t c = (uint64_t(o) << 32) | uint64_t(0xffffffffu - idx);
            inserir_top16_reg(top, c);
        }
    }

    // Estágio 1: extrai top-16 exato de cada wave64 via `reduzir_max_u64_wave64` (DPP, 0 `ds_bpermute`).
    for (int r = 0; r < 16; ++r) {
        const uint64_t melhor = reduzir_max_u64_wave64(top[0]);
        if (lane == 0u) {
            s_wave_top[wave_id][r] = melhor;
        }
        if (melhor != 0ull && top[0] == melhor) {
            #pragma unroll
            for (int k = 0; k < 15; ++k) top[k] = top[k + 1];
            top[15] = 0ull;
        }
    }

    const uint64_t masc_erro = __ballot(tem_nao_finito != 0u);
    if (lane == 0u) {
        s_wave_err[wave_id] = (masc_erro != 0ull) ? 1u : 0u;
    }
    __syncthreads();

    // Estágio 2: Wave 0 reduz os 128 candidatos (`8 waves * 16`) -> top-16 final exato em ordem decrescente.
    if (wave_id == 0u) {
        uint64_t a = s_wave_top[lane >> 4][lane & 15u];
        uint64_t b = s_wave_top[4u + (lane >> 4)][lane & 15u];
        for (int r = 0; r < 16; ++r) {
            const uint64_t cand = (a > b) ? a : b;
            const uint64_t melhor = reduzir_max_u64_wave64(cand);
            if (lane == 0u) {
                int32_t tok_id = r;
                float val_f32 = -INFINITY;
                if (melhor != 0ull) {
                    const uint32_t idx = 0xffffffffu - uint32_t(melhor);
                    tok_id = int32_t(idx);
                    val_f32 = bf16_para_f32(linha[idx]);
                }
                cand_ids[size_t(m) * 16u + size_t(r)] = tok_id;
                cand_vals[size_t(m) * 16u + size_t(r)] = val_f32;
            }
            if (melhor != 0ull) {
                if (a == melhor) {
                    a = 0ull;
                } else if (b == melhor) {
                    b = 0ull;
                }
            }
        }
        if (lane == 0u && erro_out != nullptr) {
            uint32_t algum_erro = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) algum_erro |= s_wave_err[w];
            if (algum_erro != 0u) {
                atomicOr(erro_out, 1);
            }
        }
    }
}

// =================================================================================================
// (j) Caminhada do `CandidateSelector` (`rank=256, top_k=16, gamma=T-1<=7`, 1 CTA por vaga `b`)
// =================================================================================================

// @llmdoc 1 CTA (`Block=256` = 16 candidatos × 16 lanes DPP) por vaga `b`: pontua top-16 e caminha `gamma` passos.
__global__ void kernel_dflash2_seletor_walk_dev(
    const int32_t* __restrict__ ids_ancora_dev,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const uint16_t* __restrict__ h_proj,
    const uint16_t* __restrict__ predecessor_codebook,
    const uint16_t* __restrict__ successor_codebook,
    const float* __restrict__ temps_dev,
    const float* __restrict__ uniforms_dev,
    const int32_t* __restrict__ greedy_mask_dev,
    int32_t* __restrict__ ids_bloco_out,
    float* __restrict__ q_probs_out,
    uint32_t T,
    uint32_t V
) {
    __shared__ float s_porta[256];
    __shared__ int32_t s_cand_id[16];
    __shared__ float s_cand_val[16];
    __shared__ float s_escore[16];
    __shared__ int32_t s_pred;

    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t cand_c = tid >> 4;   // 0..15 (16 candidatos em paralelo)
    const uint32_t lane16 = tid & 15u;  // 0..15 (16 lanes = 1 linha DPP CDNA3)
    const uint32_t gamma = T - 1u;

    const float temp = temps_dev[b];
    const bool modo_greedy = (greedy_mask_dev[b] != 0) || !(temp > 0.0f);

    if (tid == 0u) {
        const int32_t ancora = ids_ancora_dev[b];
        s_pred = ancora;
        ids_bloco_out[size_t(b) * size_t(T)] = ancora;
    }
    __syncthreads();

    for (uint32_t pos = 0u; pos < gamma; ++pos) {
        const size_t passo_idx = size_t(b) * size_t(gamma) + size_t(pos);
        const int32_t pred_atual = s_pred;
        const bool pred_valido = (pred_atual >= 0 && uint32_t(pred_atual) < V);

        const float ep = pred_valido
            ? bf16_para_f32(predecessor_codebook[size_t(pred_atual) * 256u + size_t(tid)])
            : 0.0f;
        const float hp = bf16_para_f32(h_proj[passo_idx * 256u + size_t(tid)]);
        s_porta[tid] = bf16_para_f32(f32_para_bf16_rne(ep * hp));

        if (tid < 16u) {
            s_cand_id[tid] = cand_ids[passo_idx * 16u + size_t(tid)];
            s_cand_val[tid] = cand_vals[passo_idx * 16u + size_t(tid)];
        }
        __syncthreads();

        // Cada linha DPP de 16 lanes avalia 1 candidato (`16 elementos/lane = 2 uint4` -> `256` dims).
        const int32_t tok_c = s_cand_id[cand_c];
        float dot_parc = 0.0f;
        if (tok_c >= 0 && uint32_t(tok_c) < V) {
            const uint4* suc_u4 = reinterpret_cast<const uint4*>(
                successor_codebook + size_t(tok_c) * 256u + size_t(lane16) * 16u
            );
            const uint4 u0 = suc_u4[0];
            const uint4 u1 = suc_u4[1];
            const uint32_t w0[4] = {u0.x, u0.y, u0.z, u0.w};
            const uint32_t w1[4] = {u1.x, u1.y, u1.z, u1.w};
            const uint32_t r_base = lane16 * 16u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot_parc = fmaf(s_porta[r_base + uint32_t(2 * j)], bf16_para_f32(uint16_t(w0[j])), dot_parc);
                dot_parc = fmaf(s_porta[r_base + uint32_t(2 * j + 1)], bf16_para_f32(uint16_t(w0[j] >> 16)), dot_parc);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot_parc = fmaf(s_porta[r_base + 8u + uint32_t(2 * j)], bf16_para_f32(uint16_t(w1[j])), dot_parc);
                dot_parc = fmaf(s_porta[r_base + 8u + uint32_t(2 * j + 1)], bf16_para_f32(uint16_t(w1[j] >> 16)), dot_parc);
            }
        }

        const float dot_total = reduzir_soma_linha16(dot_parc);
        if (lane16 == 0u) {
            s_escore[cand_c] = s_cand_val[cand_c] + dot_total;
        }
        __syncthreads();

        if (tid == 0u) {
            float* q_dst = q_probs_out + passo_idx * 16u;
            int escolhido = 0;
            if (modo_greedy) {
                float melhor_v = s_escore[0];
                escolhido = 0;
                #pragma unroll
                for (int k = 1; k < 16; ++k) {
                    if (s_escore[k] > melhor_v) {
                        melhor_v = s_escore[k];
                        escolhido = k;
                    }
                }
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    q_dst[k] = (k == escolhido) ? 1.0f : 0.0f;
                }
            } else {
                const float inv_t = 1.0f / temp;
                float max_s = s_escore[0] * inv_t;
                #pragma unroll
                for (int k = 1; k < 16; ++k) {
                    max_s = fmax_propagar_nan_f32(max_s, s_escore[k] * inv_t);
                }
                float pesos[16];
                float soma_w = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    pesos[k] = expf(s_escore[k] * inv_t - max_s);
                    soma_w += pesos[k];
                }
                const float inv_soma = (soma_w > 0.0f) ? (1.0f / soma_w) : (1.0f / 16.0f);
                const float u_raw = uniforms_dev[passo_idx];
                const float u = fminf(fmaxf(u_raw, 0.0f), 0.99999994f);
                float cdf = 0.0f;
                bool achou = false;
                int ultimo_pos = 0;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float pk = (soma_w > 0.0f) ? (pesos[k] * inv_soma) : inv_soma;
                    q_dst[k] = pk;
                    if (pk > 0.0f) ultimo_pos = k;
                    cdf += pk;
                    if (!achou && u < cdf) {
                        escolhido = k;
                        achou = true;
                    }
                }
                if (!achou) escolhido = ultimo_pos;
            }
            const int32_t tok_escolhido = s_cand_id[escolhido];
            s_pred = tok_escolhido;
            ids_bloco_out[size_t(b) * size_t(T) + 1u + size_t(pos)] = tok_escolhido;
        }
        __syncthreads();
    }
}

// =================================================================================================
// (k) Preparo de entrada do bloco `[ancora_dev[b], mask_id, ...]` + gather `embed_tokens` (0 H2D)
// =================================================================================================

// @llmdoc Monta `ids_entrada_out [B*T]` e faz gather vetorizado `uint4` de `embed_tokens [V, H]` para `oculto_out`.
__global__ void kernel_dflash2_preparar_entrada_bloco_dev(
    const int32_t* __restrict__ ids_ancora_dev,
    const uint16_t* __restrict__ embed_tokens,
    int32_t* __restrict__ ids_entrada_out,
    uint16_t* __restrict__ oculto_out,
    uint32_t T,
    uint32_t H,
    uint32_t V,
    int32_t mask_token_id,
    float escala_emb
) {
    const uint32_t linha = blockIdx.x;
    const uint32_t b = linha / T;
    const uint32_t t_local = linha % T;
    const int32_t tok_id = (t_local == 0u) ? ids_ancora_dev[b] : mask_token_id;
    if (threadIdx.x == 0u) {
        ids_entrada_out[linha] = tok_id;
    }

    const uint32_t n_u4 = H >> 3;
    uint4* dst = reinterpret_cast<uint4*>(oculto_out + size_t(linha) * size_t(H));
    if (tok_id < 0 || uint32_t(tok_id) >= V) {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t v = threadIdx.x; v < n_u4; v += blockDim.x) {
            dst[v] = zero;
        }
        return;
    }

    const uint4* src = reinterpret_cast<const uint4*>(embed_tokens + size_t(tok_id) * size_t(H));
    if (escala_emb == 1.0f) {
        for (uint32_t v = threadIdx.x; v < n_u4; v += blockDim.x) {
            dst[v] = src[v];
        }
        return;
    }

    for (uint32_t v = threadIdx.x; v < n_u4; v += blockDim.x) {
        const uint4 vr = src[v];
        const uint32_t ar[4] = {vr.x, vr.y, vr.z, vr.w};
        uint32_t ao[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_para_f32(uint16_t(ar[j])) * escala_emb;
            const float x1 = bf16_para_f32(uint16_t(ar[j] >> 16)) * escala_emb;
            ao[j] = empacotar_bf16x2(f32_para_bf16_rne(x0), f32_para_bf16_rne(x1));
        }
        dst[v] = make_uint4(ao[0], ao[1], ao[2], ao[3]);
    }
}

// =================================================================================================
// (l) GEMM skinny BF16 MFMA `16×16×16` nativo para `1 <= M <= 64` (0 rocBLAS skinny, 0 spill)
// =================================================================================================

// @llmdoc GEMM skinny `M == 1` (`Grid = ceil(N / 4)`, `Block = 256`, 1 wave64/coluna, redução DPP 0 `ds_bpermute`).
__global__ __launch_bounds__(256, 4) void kernel_dflash2_gemm_m1_bf16(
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

    const uint32_t n_u4 = K >> 3;
    const uint4* ptr_a = reinterpret_cast<const uint4*>(A);
    const uint4* ptr_w = reinterpret_cast<const uint4*>(W + uint64_t(n) * K);

    float acc = 0.0f;
    for (uint32_t v = lane; v < n_u4; v += 64u) {
        const uint4 va = ptr_a[v];
        const uint4 vw = carregar_u4_nt(&ptr_w[v]);
        const uint32_t aa[4] = {va.x, va.y, va.z, va.w};
        const uint32_t aw[4] = {vw.x, vw.y, vw.z, vw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc = fmaf(bf16_para_f32(uint16_t(aa[j])), bf16_para_f32(uint16_t(aw[j])), acc);
            acc = fmaf(bf16_para_f32(uint16_t(aa[j] >> 16)), bf16_para_f32(uint16_t(aw[j] >> 16)), acc);
        }
    }
    const float tot = reduzir_soma_wave64(acc);
    if (lane == 0u) {
        C[n] = f32_para_bf16_rne(tot);
    }
}

// @llmdoc GEMM skinny MFMA Split-K=16 (`2 <= M <= 32`, `N <= 3072`, `K % 512 == 0`): `Block = 1024`,
//         `K_TILE = 512`, `swizzle_xcd8_linear`, leitura cacheada em MALL com ping-pong, XOR swizzle 0-conflito, 0 spill.
template <uint32_t M_BLKS>
__global__ __launch_bounds__(1024, 1) void kernel_dflash2_gemm_sk16_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    static_assert(M_BLKS == 1u || M_BLKS == 2u, "M_BLKS deve ser 1 ou 2");
    constexpr uint32_t L_MAX = M_BLKS * 16u;
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t U64_STRIDE = 128u;

    const uint32_t n_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 16u;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_MAX][64];
                uint64_t u64[L_MAX][U64_STRIDE];
            } a;
            union {
                uint4 u4[16][64];
                uint64_t u64[16][U64_STRIDE];
            } w;
        } tiles;
        float red[16][L_MAX][16];
    } lds;

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = wave_s;
    const uint32_t col_u4 = lane;
    const uint32_t col_u4_sw = col_u4 ^ (row_sub & 15u);
    const bool trocar_u64 = (row_sub >= 8u);
    const uint32_t wave_u64_base = wave_s * 8u;
    const uint32_t n_ktiles = K >> 9;

    const uint4* a_ptr[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        const uint32_t l_raw = (mt << 4) + row_sub;
        const uint32_t l_safe = (l_raw < M) ? l_raw : 0u;
        a_ptr[mt] = reinterpret_cast<const uint4*>(A + uint64_t(l_safe) * K) + col_u4;
    }
    const uint32_t n_glob_r = n_base + row_sub;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + uint64_t(n_glob_r < N ? n_glob_r : 0u) * K) + col_u4;

    uint4 reg_a[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        reg_a[mt] = a_ptr[mt][0];
    }
    asm volatile("" ::: "memory");
    uint4 w_a = carregar_u4_nt(&w_ptr[0]);
    uint4 w_b = (n_ktiles > 1u) ? carregar_u4_nt(&w_ptr[64u]) : make_uint4(0u, 0u, 0u, 0u);

    auto executar_tile = [&](const uint4& w_cur, uint32_t k_a_next, bool tem_a_next,
                             uint4& w_pref, uint32_t k_w_pref, bool tem_w_pref) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            const uint32_t l = (mt << 4) + row_sub;
            const uint4 av = trocar_u64
                ? make_uint4(reg_a[mt].z, reg_a[mt].w, reg_a[mt].x, reg_a[mt].y)
                : reg_a[mt];
            lds.tiles.a.u4[l][col_u4_sw] = av;
        }
        const uint4 wv = trocar_u64
            ? make_uint4(w_cur.z, w_cur.w, w_cur.x, w_cur.y)
            : w_cur;
        lds.tiles.w.u4[row_sub][col_u4_sw] = wv;
        __syncthreads();

        if (tem_a_next) {
            const uint32_t u4_off = k_a_next >> 3;
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                reg_a[mt] = a_ptr[mt][u4_off];
            }
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            w_pref = carregar_u4_nt(&w_ptr[k_w_pref >> 3]);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1u) ^ (off16 >> 3));
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_sw]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[(mt << 4) + off16][u64_sw]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

    if (n_ktiles == 4u) {
        executar_tile(w_a, 1u * K_TILE, true,  w_a, 2u * K_TILE, true);
        executar_tile(w_b, 2u * K_TILE, true,  w_b, 3u * K_TILE, true);
        executar_tile(w_a, 3u * K_TILE, true,  w_a, 0u,          false);
        executar_tile(w_b, 0u,          false, w_b, 0u,          false);
    } else if (n_ktiles == 5u) {
        executar_tile(w_a, 1u * K_TILE, true,  w_a, 2u * K_TILE, true);
        executar_tile(w_b, 2u * K_TILE, true,  w_b, 3u * K_TILE, true);
        executar_tile(w_a, 3u * K_TILE, true,  w_a, 4u * K_TILE, true);
        executar_tile(w_b, 4u * K_TILE, true,  w_b, 0u,          false);
        executar_tile(w_a, 0u,          false, w_a, 0u,          false);
    } else {
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_ktiles; kt += 2u) {
            executar_tile(w_a, (kt + 1u) * K_TILE, true,
                          w_a, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles));
            executar_tile(w_b, (kt + 2u) * K_TILE, (kt + 2u < n_ktiles),
                          w_b, (kt + 3u) * K_TILE, (kt + 3u < n_ktiles));
        }
        if ((n_ktiles & 1u) != 0u) {
            executar_tile(w_a, 0u, false, w_a, 0u, false);
        }
    }

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l_loc = (mt << 4) + (grupo << 2) + reg;
            lds.red[wave_s][l_loc][off16] = acc[mt][reg];
        }
    }
    __syncthreads();

    if (tid < M * 16u) {
        const uint32_t l_loc = tid >> 4;
        const uint32_t n_loc = tid & 15u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; w += 4u) {
                tot += (lds.red[w + 0u][l_loc][n_loc] + lds.red[w + 1u][l_loc][n_loc]) +
                       (lds.red[w + 2u][l_loc][n_loc] + lds.red[w + 3u][l_loc][n_loc]);
            }
            C[uint64_t(l_loc) * N + n_glob] = f32_para_bf16_rne(tot);
        }
    }
}

// @llmdoc GEMM skinny MFMA Split-K=8 (`2 <= M <= 16`, `N > 3072`, `K % 512 == 0`): `Block = 512`,
//         `Occ = 3` (`L_CAP=4`) ou `Occ = 2` (`L_CAP=8/16`), 1 onda sem tail wave em `N = 6144`.
template <uint32_t L_CAP>
__global__ __launch_bounds__(512, (L_CAP == 4u) ? 3 : 2) void kernel_dflash2_gemm_sk8_k512_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    static_assert(L_CAP == 4u || L_CAP == 8u || L_CAP == 16u, "L_CAP deve ser 4, 8 ou 16");
    constexpr uint32_t K_TILE = 512u;
    constexpr uint32_t U64_STRIDE = 128u;
    constexpr uint32_t A_LOADS = (L_CAP == 16u) ? 2u : 1u;

    const uint32_t n_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 16u;
    if (n_base >= N) return;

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
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K) + col_u4;
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K) + col_u4;

    const uint32_t a_safe0 = (wave_s < M) ? wave_s : 0u;
    const uint4* a_ptr0 = reinterpret_cast<const uint4*>(A + uint64_t(a_safe0) * K) + col_u4;
    const uint32_t a_safe1 = (wave_s + 8u < M) ? (wave_s + 8u) : 0u;
    const uint4* a_ptr1 = reinterpret_cast<const uint4*>(A + uint64_t(a_safe1) * K) + col_u4;

    auto carregar_a = [&](uint32_t k_off, uint4 (&dst)[A_LOADS]) {
        const uint32_t u4_off = k_off >> 3;
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) dst[0] = a_ptr0[u4_off];
        } else if constexpr (A_LOADS == 1u) {
            dst[0] = a_ptr0[u4_off];
        } else {
            dst[0] = a_ptr0[u4_off];
            dst[1] = a_ptr1[u4_off];
        }
    };

    auto carregar_w = [&](uint32_t k_off, uint4 (&dst)[2]) {
        const uint32_t u4_off = k_off >> 3;
        dst[0] = carregar_u4_nt(&w_ptr0[u4_off]);
        dst[1] = carregar_u4_nt(&w_ptr1[u4_off]);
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
        lds.tiles.w.u4[wave_s][col_u4_sw] = w_cur[0];
        lds.tiles.w.u4[wave_s + 8u][col_u4_sw] = make_uint4(w_cur[1].z, w_cur[1].w, w_cur[1].x, w_cur[1].y);
        if constexpr (L_CAP == 4u) {
            if (wave_s < 4u) lds.tiles.a.u4[wave_s][col_u4_sw] = reg_a[0];
        } else {
            lds.tiles.a.u4[wave_s][col_u4_sw] = reg_a[0];
            if constexpr (A_LOADS == 2u) {
                lds.tiles.a.u4[wave_s + 8u][col_u4_sw] =
                    make_uint4(reg_a[1].z, reg_a[1].w, reg_a[1].x, reg_a[1].y);
            }
        }
        __syncthreads();

        if (tem_a_next) carregar_a(k_a_next, reg_a);
        asm volatile("" ::: "memory");
        if (tem_w_pref) carregar_w(k_w_pref, w_pref);

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const uint32_t u64_w = (((col_u64 >> 1) ^ off16_sw7) << 1) | ((col_u64 & 1u) ^ off16_hi);
            const uint32_t u64_a = (((col_u64 >> 1) ^ a_row_sw7) << 1) | ((col_u64 & 1u) ^ a_row_hi);
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_w]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[a_row][u64_a]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
        }
        __syncthreads();
    };

    carregar_a(0u, reg_a);
    asm volatile("" ::: "memory");
    carregar_w(0u, w_a);
    if (n_ktiles > 1u) carregar_w(K_TILE, w_b);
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

    if constexpr (L_CAP == 4u) {
        if (grupo == 0u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) lds.red[wave_s][reg][off16] = acc[reg];
        }
    } else if constexpr (L_CAP == 8u) {
        if (grupo < 2u) {
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) lds.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
        }
    } else {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) lds.red[wave_s][(grupo << 2) + reg][off16] = acc[reg];
    }
    __syncthreads();

    if (tid < M * 16u) {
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

// @llmdoc GEMM skinny MFMA Split-K=8 para `33 <= M <= 64`, `N <= 3072`, `K % 256 == 0`:
//         `Block = 512`, `N_COLS = 16`, `K_TILE = 256`, `LDS = 40 KiB`, 1 passagem em `W` (0 spill).
__global__ __launch_bounds__(512, 1) void kernel_dflash2_gemm_sk8_k256_m64_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t U64_STRIDE = 64u;

    const uint32_t n_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 16u;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[64][32];
                uint64_t u64[64][U64_STRIDE];
            } a;
            union {
                uint4 u4[16][32];
                uint64_t u64[16][U64_STRIDE];
            } w;
        } tiles;
        float red[8][64][16];
    } lds;

    F32x4 acc[4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = tid >> 5;   // 0..15
    const uint32_t col_u4 = tid & 31u;   // 0..31 -> 256 BF16
    const uint32_t col_u4_sw = col_u4 ^ row_sub;
    const bool trocar_u64_s = (__builtin_amdgcn_readfirstlane(int(row_sub >= 8u)) != 0);
    const uint32_t wk_u64_base = wave_s * 8u;
    const uint32_t n_ktiles = K >> 8;

    const uint4* a_ptr[4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        const uint32_t l_raw = (mt << 4) + row_sub;
        const uint32_t l_safe = (l_raw < M) ? l_raw : 0u;
        a_ptr[mt] = reinterpret_cast<const uint4*>(A + uint64_t(l_safe) * K) + col_u4;
    }
    const uint32_t n_glob_r = n_base + row_sub;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + uint64_t(n_glob_r < N ? n_glob_r : 0u) * K) + col_u4;

    uint4 reg_a[4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) reg_a[mt] = a_ptr[mt][0];
    asm volatile("" ::: "memory");
    uint4 w_a = carregar_u4_nt(&w_ptr[0]);
    uint4 w_b = (n_ktiles > 1u) ? carregar_u4_nt(&w_ptr[32u]) : make_uint4(0u, 0u, 0u, 0u);

    auto executar_passo = [&](const uint4& w_cur, uint32_t k_a_next, bool tem_a_next,
                              uint4& w_pref, uint32_t k_w_pref, bool tem_w_pref) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < 4u; ++mt) {
            const uint4 av = trocar_u64_s
                ? make_uint4(reg_a[mt].z, reg_a[mt].w, reg_a[mt].x, reg_a[mt].y)
                : reg_a[mt];
            lds.tiles.a.u4[(mt << 4) + row_sub][col_u4_sw] = av;
        }
        const uint4 wv = trocar_u64_s
            ? make_uint4(w_cur.z, w_cur.w, w_cur.x, w_cur.y)
            : w_cur;
        lds.tiles.w.u4[row_sub][col_u4_sw] = wv;
        __syncthreads();

        if (tem_a_next) {
            const uint32_t u4_off = k_a_next >> 3;
            #pragma unroll
            for (uint32_t mt = 0u; mt < 4u; ++mt) reg_a[mt] = a_ptr[mt][u4_off];
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            w_pref = carregar_u4_nt(&w_ptr[k_w_pref >> 3]);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wk_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1u) ^ (off16 >> 3));
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[off16][u64_sw]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < 4u; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[(mt << 4) + off16][u64_sw]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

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

    #pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            lds.red[wave_s][(mt << 4) + (grupo << 2) + reg][off16] = acc[mt][reg];
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < M * 16u; idx += 512u) {
        const uint32_t l_loc = idx >> 4;
        const uint32_t n_loc = idx & 15u;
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

// @llmdoc GEMM skinny MFMA `N_COLS = 32` (`Split-K = 4 × Split-N = 2`, `K_TILE = 256`) para `17 <= M <= 64`,
//         `N > 3072`, `K % 256 == 0`: `M_BLKS = 2` (`Occ = 2`, `32 KiB`) ou `M_BLKS = 4` (`Occ = 1`, `48 KiB`), 0 spill.
template <uint32_t M_BLKS>
__global__ __launch_bounds__(512, (M_BLKS == 2u) ? 2 : 1) void kernel_dflash2_gemm_sk4n2_k256_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    static_assert(M_BLKS == 2u || M_BLKS == 4u, "M_BLKS deve ser 2 ou 4");
    constexpr uint32_t L_MAX = M_BLKS * 16u;
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t U64_STRIDE = 64u;

    const uint32_t n_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 32u;
    if (n_base >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t w_n = wave_s >> 2;
    const uint32_t w_k = wave_s & 3u;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_MAX][32];
                uint64_t u64[L_MAX][U64_STRIDE];
            } a;
            union {
                uint4 u4[32][32];
                uint64_t u64[32][U64_STRIDE];
            } w;
        } tiles;
        float red[4][L_MAX][32];
    } lds;

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = tid >> 5;
    const uint32_t col_u4 = tid & 31u;
    const uint32_t col_u4_sw = col_u4 ^ row_sub;
    const bool trocar_u64_s = (__builtin_amdgcn_readfirstlane(int(row_sub >= 8u)) != 0);
    const uint32_t wk_u64_base = w_k * 16u;
    const uint32_t wn_row_base = w_n * 16u;
    const uint32_t n_ktiles = K >> 8;

    const uint4* a_ptr[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        const uint32_t l_raw = (mt << 4) + row_sub;
        const uint32_t l_safe = (l_raw < M) ? l_raw : 0u;
        a_ptr[mt] = reinterpret_cast<const uint4*>(A + uint64_t(l_safe) * K) + col_u4;
    }
    const uint32_t n_glob0 = n_base + row_sub;
    const uint32_t n_glob1 = n_base + 16u + row_sub;
    const uint4* w_ptr0 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob0 < N ? n_glob0 : 0u) * K) + col_u4;
    const uint4* w_ptr1 = reinterpret_cast<const uint4*>(W + uint64_t(n_glob1 < N ? n_glob1 : 0u) * K) + col_u4;

    uint4 reg_a[M_BLKS];
    uint4 w_a[2];
    uint4 w_b[2];

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) reg_a[mt] = a_ptr[mt][0];
    asm volatile("" ::: "memory");
    w_a[0] = carregar_u4_nt(&w_ptr0[0]);
    w_a[1] = carregar_u4_nt(&w_ptr1[0]);
    if (n_ktiles > 1u) {
        w_b[0] = carregar_u4_nt(&w_ptr0[32u]);
        w_b[1] = carregar_u4_nt(&w_ptr1[32u]);
    }

    auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t k_a_next, bool tem_a_next,
                              uint4 (&w_pref)[2], uint32_t k_w_pref, bool tem_w_pref) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            const uint4 av = trocar_u64_s
                ? make_uint4(reg_a[mt].z, reg_a[mt].w, reg_a[mt].x, reg_a[mt].y)
                : reg_a[mt];
            lds.tiles.a.u4[(mt << 4) + row_sub][col_u4_sw] = av;
        }
        const uint4 w0v = trocar_u64_s ? make_uint4(w_cur[0].z, w_cur[0].w, w_cur[0].x, w_cur[0].y) : w_cur[0];
        const uint4 w1v = trocar_u64_s ? make_uint4(w_cur[1].z, w_cur[1].w, w_cur[1].x, w_cur[1].y) : w_cur[1];
        lds.tiles.w.u4[row_sub][col_u4_sw] = w0v;
        lds.tiles.w.u4[row_sub + 16u][col_u4_sw] = w1v;
        __syncthreads();

        if (tem_a_next) {
            const uint32_t u4_off = k_a_next >> 3;
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) reg_a[mt] = a_ptr[mt][u4_off];
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            const uint32_t u4_off = k_w_pref >> 3;
            w_pref[0] = carregar_u4_nt(&w_ptr0[u4_off]);
            w_pref[1] = carregar_u4_nt(&w_ptr1[u4_off]);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_u64 = wk_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1u) ^ (off16 >> 3));
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[wn_row_base + off16][u64_sw]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[(mt << 4) + off16][u64_sw]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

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

    const uint32_t col_out = wn_row_base + off16;
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            lds.red[w_k][(mt << 4) + (grupo << 2) + reg][col_out] = acc[mt][reg];
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < M * 32u; idx += 512u) {
        const uint32_t l_loc = idx >> 5;
        const uint32_t n_loc = idx & 31u;
        const uint32_t n_glob = n_base + n_loc;
        if (n_glob < N) {
            const float s = (lds.red[0][l_loc][n_loc] + lds.red[1][l_loc][n_loc]) +
                            (lds.red[2][l_loc][n_loc] + lds.red[3][l_loc][n_loc]);
            C[uint64_t(l_loc) * N + n_glob] = f32_para_bf16_rne(s);
        }
    }
}

// @llmdoc Fallback MFMA genérico para qualquer `2 <= M <= 64`, `N >= 1`, `K >= 16, K % 16 == 0`
//         (`Grid = (ceil(N/16), ceil(M/16))`, `Block = 256`, `Occ = 4`, 0 spill, 0 acesso OOB).
__global__ __launch_bounds__(256, 4) void kernel_dflash2_gemm_mfma_fallback_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t U64_STRIDE = 33u;

    const uint32_t n_base = blockIdx.x * 16u;
    const uint32_t m_base = blockIdx.y * 16u;
    if (n_base >= N || m_base >= M) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            uint64_t a[16][U64_STRIDE];
            uint64_t w[16][U64_STRIDE];
        } tiles;
        float red[4][16][16];
    } lds;

    F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t row_sub = tid >> 4;   // 0..15
    const uint32_t col_u4 = tid & 15u;   // 0..15 -> 128 BF16
    const uint32_t l_glob = m_base + row_sub;
    const uint32_t n_glob_r = n_base + row_sub;
    const uint32_t wave_u64_base = wave * 8u;

    for (uint32_t k_base = 0u; k_base < K; k_base += K_TILE) {
        const uint32_t k_elem = k_base + col_u4 * 8u;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        uint4 vw = make_uint4(0u, 0u, 0u, 0u);
        if (k_elem + 8u <= K) {
            if (l_glob < M) {
                va = *reinterpret_cast<const uint4*>(A + uint64_t(l_glob) * K + k_elem);
            }
            if (n_glob_r < N) {
                // Regra CDNA3 grid_m > 1 (`m_base = blockIdx.y * 16`): leitura temporal preserva reuso inter-CTA em L2/MALL.
                vw = *reinterpret_cast<const uint4*>(W + uint64_t(n_glob_r) * K + k_elem);
            }
        }
        lds.tiles.a[row_sub][col_u4 * 2u + 0u] = uint64_t(va.x) | (uint64_t(va.y) << 32);
        lds.tiles.a[row_sub][col_u4 * 2u + 1u] = uint64_t(va.z) | (uint64_t(va.w) << 32);
        lds.tiles.w[row_sub][col_u4 * 2u + 0u] = uint64_t(vw.x) | (uint64_t(vw.y) << 32);
        lds.tiles.w[row_sub][col_u4 * 2u + 1u] = uint64_t(vw.z) | (uint64_t(vw.w) << 32);
        __syncthreads();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w[off16][col_u64]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a[off16][col_u64]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        lds.red[wave][(grupo << 2) + reg][off16] = acc[reg];
    }
    __syncthreads();

    const uint32_t l_loc = tid >> 4;
    const uint32_t n_loc = tid & 15u;
    const uint32_t l_out = m_base + l_loc;
    const uint32_t n_out = n_base + n_loc;
    if (l_out < M && n_out < N) {
        const float s = (lds.red[0][l_loc][n_loc] + lds.red[1][l_loc][n_loc]) +
                        (lds.red[2][l_loc][n_loc] + lds.red[3][l_loc][n_loc]);
        C[uint64_t(l_out) * N + n_out] = f32_para_bf16_rne(s);
    }
}

// =================================================================================================
// (m) MLP fundido `gate_up + SwiGLU` em 1 lançamento (0 materialização de `gate_up [M, 2*I]` na HBM3)
// =================================================================================================

// @llmdoc Funde `W_gate_up` + `SwiGLU` para `1 <= M <= 32`, `I % 16 == 0`, `K % 256 == 0`:
//         `Grid = I/16` (`384/480 <= 608` slots = 1 onda cheia!), `Block = 512` (`4 SK × 2 (gate,up)`), `Occ = 2`, 0 spill.
template <uint32_t M_BLKS>
__global__ __launch_bounds__(512, 2) void kernel_dflash2_gate_up_swiglu_sk4_k256_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W_gate_up,
    uint16_t* __restrict__ saida,
    uint32_t M,
    uint32_t I,
    uint32_t K
) {
    static_assert(M_BLKS == 1u || M_BLKS == 2u, "M_BLKS deve ser 1 ou 2");
    constexpr uint32_t L_MAX = M_BLKS * 16u;
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t U64_STRIDE = 64u;

    const uint32_t i_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 16u;
    if (i_base >= I) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t w_parte = wave_s >> 2;  // 0 = gate, 1 = up
    const uint32_t w_k = wave_s & 3u;      // 0..3 -> Split-K=4
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[L_MAX][32];
                uint64_t u64[L_MAX][U64_STRIDE];
            } a;
            union {
                uint4 u4[32][32];
                uint64_t u64[32][U64_STRIDE];
            } w;
        } tiles;
        float red[4][L_MAX][32];
    } lds;

    F32x4 acc[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = tid >> 5;   // 0..15
    const uint32_t col_u4 = tid & 31u;   // 0..31 -> 256 BF16
    const uint32_t col_u4_sw = col_u4 ^ row_sub;
    const bool trocar_u64_s = (__builtin_amdgcn_readfirstlane(int(row_sub >= 8u)) != 0);
    const uint32_t wk_u64_base = w_k * 16u;
    const uint32_t wp_row_base = w_parte * 16u;
    const uint32_t n_ktiles = K >> 8;

    const uint4* a_ptr[M_BLKS];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        const uint32_t l_raw = (mt << 4) + row_sub;
        const uint32_t l_safe = (l_raw < M) ? l_raw : 0u;
        a_ptr[mt] = reinterpret_cast<const uint4*>(A + uint64_t(l_safe) * K) + col_u4;
    }
    const uint32_t i_row = i_base + row_sub;
    const uint4* wg_ptr = reinterpret_cast<const uint4*>(W_gate_up + uint64_t(i_row) * K) + col_u4;
    const uint4* wu_ptr = reinterpret_cast<const uint4*>(W_gate_up + uint64_t(I + i_row) * K) + col_u4;

    uint4 reg_a[M_BLKS];
    uint4 w_a[2];
    uint4 w_b[2];

    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) reg_a[mt] = a_ptr[mt][0];
    asm volatile("" ::: "memory");
    w_a[0] = carregar_u4_nt(&wg_ptr[0]);
    w_a[1] = carregar_u4_nt(&wu_ptr[0]);
    if (n_ktiles > 1u) {
        w_b[0] = carregar_u4_nt(&wg_ptr[32u]);
        w_b[1] = carregar_u4_nt(&wu_ptr[32u]);
    }

    auto executar_passo = [&](const uint4 (&w_cur)[2], uint32_t k_a_next, bool tem_a_next,
                              uint4 (&w_pref)[2], uint32_t k_w_pref, bool tem_w_pref) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
            const uint4 av = trocar_u64_s
                ? make_uint4(reg_a[mt].z, reg_a[mt].w, reg_a[mt].x, reg_a[mt].y)
                : reg_a[mt];
            lds.tiles.a.u4[(mt << 4) + row_sub][col_u4_sw] = av;
        }
        const uint4 wgv = trocar_u64_s ? make_uint4(w_cur[0].z, w_cur[0].w, w_cur[0].x, w_cur[0].y) : w_cur[0];
        const uint4 wuv = trocar_u64_s ? make_uint4(w_cur[1].z, w_cur[1].w, w_cur[1].x, w_cur[1].y) : w_cur[1];
        lds.tiles.w.u4[row_sub][col_u4_sw] = wgv;
        lds.tiles.w.u4[row_sub + 16u][col_u4_sw] = wuv;
        __syncthreads();

        if (tem_a_next) {
            const uint32_t u4_off = k_a_next >> 3;
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) reg_a[mt] = a_ptr[mt][u4_off];
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            const uint32_t u4_off = k_w_pref >> 3;
            w_pref[0] = carregar_u4_nt(&wg_ptr[u4_off]);
            w_pref[1] = carregar_u4_nt(&wu_ptr[u4_off]);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_u64 = wk_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1u) ^ (off16 >> 3));
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[wp_row_base + off16][u64_sw]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[(mt << 4) + off16][u64_sw]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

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

    const uint32_t col_red = wp_row_base + off16;
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_BLKS; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            lds.red[w_k][(mt << 4) + (grupo << 2) + reg][col_red] = acc[mt][reg];
        }
    }
    __syncthreads();

    if (tid < M * 16u) {
        const uint32_t l_loc = tid >> 4;
        const uint32_t i_loc = tid & 15u;
        const float g_tot = (lds.red[0][l_loc][i_loc] + lds.red[1][l_loc][i_loc]) +
                            (lds.red[2][l_loc][i_loc] + lds.red[3][l_loc][i_loc]);
        const float u_tot = (lds.red[0][l_loc][16u + i_loc] + lds.red[1][l_loc][16u + i_loc]) +
                            (lds.red[2][l_loc][16u + i_loc] + lds.red[3][l_loc][16u + i_loc]);
        const float g_bf = bf16_para_f32(f32_para_bf16_rne(g_tot));
        const float u_bf = bf16_para_f32(f32_para_bf16_rne(u_tot));
        saida[uint64_t(l_loc) * I + (i_base + i_loc)] = f32_para_bf16_rne(silu_f32_exato(g_bf) * u_bf);
    }
}

// @llmdoc Funde `W_gate_up` + `SwiGLU` para `33 <= M <= 64`, `I % 16 == 0`, `K % 128 == 0`:
//         `Block = 512`, `K_TILE = 128`, `LDS = 32 KiB`, `Occ = 2` (`608 slots` = 1 onda cheia!), 0 spill.
__global__ __launch_bounds__(512, 2) void kernel_dflash2_gate_up_swiglu_sk4_k128_m64_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W_gate_up,
    uint16_t* __restrict__ saida,
    uint32_t M,
    uint32_t I,
    uint32_t K
) {
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t U64_STRIDE = 32u;

    const uint32_t i_base = swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 16u;
    if (i_base >= I) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t w_parte = wave_s >> 2;
    const uint32_t w_k = wave_s & 3u;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            union {
                uint4 u4[64][16];
                uint64_t u64[64][U64_STRIDE];
            } a;
            union {
                uint4 u4[32][16];
                uint64_t u64[32][U64_STRIDE];
            } w;
        } tiles;
        float red[4][64][32];
    } lds;

    F32x4 acc[4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        acc[mt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t row_sub = tid >> 4;        // 0..31
    const uint32_t col_u4 = tid & 15u;        // 0..15 -> 128 BF16
    const uint32_t col_u4_sw = col_u4 ^ (row_sub & 15u);
    const bool trocar_u64 = ((row_sub & 8u) != 0u);
    const uint32_t wk_u64_base = w_k * 8u;
    const uint32_t wp_row_base = w_parte * 16u;
    const uint32_t n_ktiles = K >> 7;

    const uint32_t l_safe0 = (row_sub < M) ? row_sub : 0u;
    const uint32_t l_safe1 = (row_sub + 32u < M) ? (row_sub + 32u) : 0u;
    const uint4* a_ptr0 = reinterpret_cast<const uint4*>(A + uint64_t(l_safe0) * K) + col_u4;
    const uint4* a_ptr1 = reinterpret_cast<const uint4*>(A + uint64_t(l_safe1) * K) + col_u4;

    const uint32_t w_row_glob = (row_sub < 16u) ? (i_base + row_sub) : (I + i_base + (row_sub - 16u));
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W_gate_up + uint64_t(w_row_glob) * K) + col_u4;

    uint4 reg_a0 = a_ptr0[0];
    uint4 reg_a1 = a_ptr1[0];
    asm volatile("" ::: "memory");
    uint4 w_a = carregar_u4_nt(&w_ptr[0]);
    uint4 w_b = (n_ktiles > 1u) ? carregar_u4_nt(&w_ptr[16u]) : make_uint4(0u, 0u, 0u, 0u);

    auto executar_passo = [&](const uint4& w_cur, uint32_t k_a_next, bool tem_a_next,
                              uint4& w_pref, uint32_t k_w_pref, bool tem_w_pref) {
        const uint4 a0v = trocar_u64 ? make_uint4(reg_a0.z, reg_a0.w, reg_a0.x, reg_a0.y) : reg_a0;
        const uint4 a1v = trocar_u64 ? make_uint4(reg_a1.z, reg_a1.w, reg_a1.x, reg_a1.y) : reg_a1;
        const uint4 wv = trocar_u64 ? make_uint4(w_cur.z, w_cur.w, w_cur.x, w_cur.y) : w_cur;
        lds.tiles.a.u4[row_sub][col_u4_sw] = a0v;
        lds.tiles.a.u4[row_sub + 32u][col_u4_sw] = a1v;
        lds.tiles.w.u4[row_sub][col_u4_sw] = wv;
        __syncthreads();

        if (tem_a_next) {
            const uint32_t u4_off = k_a_next >> 3;
            reg_a0 = a_ptr0[u4_off];
            reg_a1 = a_ptr1[u4_off];
        }
        asm volatile("" ::: "memory");
        if (tem_w_pref) {
            w_pref = carregar_u4_nt(&w_ptr[k_w_pref >> 3]);
        }

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wk_u64_base + (mk << 2) + grupo;
            const uint32_t u64_sw = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1u) ^ (off16 >> 3));
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.tiles.w.u64[wp_row_base + off16][u64_sw]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < 4u; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a.u64[(mt << 4) + off16][u64_sw]);
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    };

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

    const uint32_t col_red = wp_row_base + off16;
    #pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            lds.red[w_k][(mt << 4) + (grupo << 2) + reg][col_red] = acc[mt][reg];
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < M * 16u; idx += 512u) {
        const uint32_t l_loc = idx >> 4;
        const uint32_t i_loc = idx & 15u;
        const float g_tot = (lds.red[0][l_loc][i_loc] + lds.red[1][l_loc][i_loc]) +
                            (lds.red[2][l_loc][i_loc] + lds.red[3][l_loc][i_loc]);
        const float u_tot = (lds.red[0][l_loc][16u + i_loc] + lds.red[1][l_loc][16u + i_loc]) +
                            (lds.red[2][l_loc][16u + i_loc] + lds.red[3][l_loc][16u + i_loc]);
        const float g_bf = bf16_para_f32(f32_para_bf16_rne(g_tot));
        const float u_bf = bf16_para_f32(f32_para_bf16_rne(u_tot));
        saida[uint64_t(l_loc) * I + (i_base + i_loc)] = f32_para_bf16_rne(silu_f32_exato(g_bf) * u_bf);
    }
}

// @llmdoc Fallback fundido `gate_up + SwiGLU` para qualquer `1 <= M <= 64`, `I % 16 == 0`, `K >= 16, K % 16 == 0`.
__global__ __launch_bounds__(256, 4) void kernel_dflash2_gate_up_swiglu_fallback_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W_gate_up,
    uint16_t* __restrict__ saida,
    uint32_t M,
    uint32_t I,
    uint32_t K
) {
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t U64_STRIDE = 33u;

    const uint32_t i_base = blockIdx.x * 16u;
    const uint32_t m_base = blockIdx.y * 16u;
    if (i_base >= I || m_base >= M) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ union {
        struct {
            uint64_t a[16][U64_STRIDE];
            uint64_t wg[16][U64_STRIDE];
            uint64_t wu[16][U64_STRIDE];
        } tiles;
        float red[4][16][32];
    } lds;

    F32x4 acc_g = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    F32x4 acc_u = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t row_sub = tid >> 4;
    const uint32_t col_u4 = tid & 15u;
    const uint32_t l_glob = m_base + row_sub;
    const uint32_t i_row = i_base + row_sub;
    const uint32_t wave_u64_base = wave * 8u;

    for (uint32_t k_base = 0u; k_base < K; k_base += K_TILE) {
        const uint32_t k_elem = k_base + col_u4 * 8u;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        uint4 vg = make_uint4(0u, 0u, 0u, 0u);
        uint4 vu = make_uint4(0u, 0u, 0u, 0u);
        if (k_elem + 8u <= K) {
            if (l_glob < M) {
                va = *reinterpret_cast<const uint4*>(A + uint64_t(l_glob) * K + k_elem);
            }
            // Regra CDNA3 grid_m > 1 (`m_base = blockIdx.y * 16`): leitura temporal preserva reuso inter-CTA em L2/MALL.
            vg = *reinterpret_cast<const uint4*>(W_gate_up + uint64_t(i_row) * K + k_elem);
            vu = *reinterpret_cast<const uint4*>(W_gate_up + uint64_t(I + i_row) * K + k_elem);
        }
        lds.tiles.a[row_sub][col_u4 * 2u + 0u] = uint64_t(va.x) | (uint64_t(va.y) << 32);
        lds.tiles.a[row_sub][col_u4 * 2u + 1u] = uint64_t(va.z) | (uint64_t(va.w) << 32);
        lds.tiles.wg[row_sub][col_u4 * 2u + 0u] = uint64_t(vg.x) | (uint64_t(vg.y) << 32);
        lds.tiles.wg[row_sub][col_u4 * 2u + 1u] = uint64_t(vg.z) | (uint64_t(vg.w) << 32);
        lds.tiles.wu[row_sub][col_u4 * 2u + 0u] = uint64_t(vu.x) | (uint64_t(vu.y) << 32);
        lds.tiles.wu[row_sub][col_u4 * 2u + 1u] = uint64_t(vu.z) | (uint64_t(vu.w) << 32);
        __syncthreads();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 2u; ++mk) {
            const uint32_t col_u64 = wave_u64_base + (mk << 2) + grupo;
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds.tiles.a[off16][col_u64]);
            const BF16x4 bw_g = __builtin_bit_cast(BF16x4, lds.tiles.wg[off16][col_u64]);
            const BF16x4 bw_u = __builtin_bit_cast(BF16x4, lds.tiles.wu[off16][col_u64]);
            acc_g = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, bw_g, acc_g, 0, 0, 0);
            acc_u = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, bw_u, acc_u, 0, 0, 0);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l_loc = (grupo << 2) + reg;
        lds.red[wave][l_loc][off16] = acc_g[reg];
        lds.red[wave][l_loc][16u + off16] = acc_u[reg];
    }
    __syncthreads();

    const uint32_t l_loc = tid >> 4;
    const uint32_t i_loc = tid & 15u;
    const uint32_t l_out = m_base + l_loc;
    if (l_out < M) {
        const float g_tot = (lds.red[0][l_loc][i_loc] + lds.red[1][l_loc][i_loc]) +
                            (lds.red[2][l_loc][i_loc] + lds.red[3][l_loc][i_loc]);
        const float u_tot = (lds.red[0][l_loc][16u + i_loc] + lds.red[1][l_loc][16u + i_loc]) +
                            (lds.red[2][l_loc][16u + i_loc] + lds.red[3][l_loc][16u + i_loc]);
        const float g_bf = bf16_para_f32(f32_para_bf16_rne(g_tot));
        const float u_bf = bf16_para_f32(f32_para_bf16_rne(u_tot));
        saida[uint64_t(l_out) * I + (i_base + i_loc)] = f32_para_bf16_rne(silu_f32_exato(g_bf) * u_bf);
    }
}

// =================================================================================================
// (n) `lm_head + Top-16` fundido em 2 estágios leves (0 `buf.logits` na HBM3, 0 `ds_bpermute`, 0 spill)
// =================================================================================================

// @llmdoc Estágio 1 `lm_head + Top-16`: `Grid = n_blks <= 304` (1 CTA/CU), `Block = 1024` (16 waves),
//         MFMA `16×16×16` NT streaming, `output_multiplier` + `softcap` em registradores, extrai Top-16 exato
//         por bloco de vocabulário gravando apenas `[M, n_blks, 16]` chaves `uint64_t` (~100 KB–2,5 MB em L2).
template <uint32_t M_TILES>
__global__ __launch_bounds__(1024, 1) void kernel_dflash2_lm_head_topk16_fase1_bf16(
    const uint16_t* __restrict__ oculto,
    const uint16_t* __restrict__ peso_lm_head,
    uint64_t* __restrict__ workspace_chaves,
    uint32_t* __restrict__ workspace_erro_blks,
    uint32_t M,
    uint32_t V,
    uint32_t K,
    uint32_t n_blks,
    float output_multiplier,
    float softcap,
    float inv_softcap
) {
    static_assert(M_TILES == 1u || M_TILES == 2u || M_TILES == 4u, "M_TILES deve ser 1, 2 ou 4");
    constexpr uint32_t L_MAX = M_TILES * 16u;
    constexpr uint32_t GRP_NT = (M_TILES == 1u) ? 4u : ((M_TILES == 2u) ? 2u : 1u);
    constexpr uint32_t K_TILE = (M_TILES == 4u) ? 64u : 128u;
    constexpr uint32_t X_U64 = K_TILE >> 2;
    constexpr uint32_t GRP_TOKS = 16u * GRP_NT * 16u;
    constexpr uint32_t ELEMS_PER_LANE = GRP_TOKS >> 6;  // 16, 8 ou 4

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint64_t lds_x[2][L_MAX][X_U64];
    __shared__ union {
        uint64_t w[16][16][16];
        uint16_t logits[L_MAX][GRP_TOKS];
    } lds;
    __shared__ uint64_t lds_cta_top[L_MAX][16];
    __shared__ uint32_t lds_err_wave[16];

    if (tid < L_MAX * 16u) {
        lds_cta_top[tid >> 4][tid & 15u] = 0ull;
    }
    if (tid < 16u) {
        lds_err_wave[tid] = 0u;
    }

    const uint32_t n_tiles_tot = (V + 15u) >> 4;
    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles_tot) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles_tot) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t max_wave_tiles = (cta_n_tiles + 15u) >> 4;
    const uint32_t n_grps = (max_wave_tiles + GRP_NT - 1u) / GRP_NT;

    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / 16u;

    constexpr uint32_t X_U4_PER_ROW = K_TILE >> 3;  // 16 (K_TILE=128) ou 8 (K_TILE=64)
    constexpr uint32_t X_THREADS = L_MAX * X_U4_PER_ROW;
    const bool ativa_x = (tid < X_THREADS);
    const uint32_t x_l = (K_TILE == 128u) ? (tid >> 4) : (tid >> 3);
    const uint32_t x_u4 = tid & (X_U4_PER_ROW - 1u);
    const uint32_t x_safe_l = (x_l < M) ? x_l : 0u;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(oculto + uint64_t(x_safe_l) * K) + x_u4;
    const uint32_t x_c0_sw = (x_u4 * 2u) ^ (x_l & 15u);

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t wc0 = w_c_u4 * 2u;
    const uint32_t w_lds_c0 = wc0 ^ r0;
    const uint32_t w_lds_c1 = wc0 ^ r1;
    const uint32_t n_ktiles = K / K_TILE;
    const uint32_t k_stagger = (bid & 7u) < n_ktiles ? (bid & 7u) : 0u;

    auto gravar_x_lds = [&](uint32_t buf_x, const uint4& rx) {
        if (ativa_x) {
            lds_x[buf_x][x_l][x_c0_sw] = uint64_t(rx.x) | (uint64_t(rx.y) << 32);
            lds_x[buf_x][x_l][x_c0_sw ^ 1u] = uint64_t(rx.z) | (uint64_t(rx.w) << 32);
        }
    };

    auto carregar_w64 = [&](uint32_t tile_id, uint32_t k_off, uint4 (&dst)[2]) {
        if (tile_id < w_tile_fim) {
            const uint32_t v_row0 = tile_id * 16u + r0;
            const uint32_t v_row1 = tile_id * 16u + r1;
            const uint32_t sv0 = (v_row0 < V) ? v_row0 : 0u;
            const uint32_t sv1 = (v_row1 < V) ? v_row1 : 0u;
            const uint32_t u4_off = (k_off >> 3) + w_c_u4;
            dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(peso_lm_head + uint64_t(sv0) * K) + u4_off);
            dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(peso_lm_head + uint64_t(sv1) * K) + u4_off);
        } else {
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto executar_sub64 = [&](const uint4 (&w_cur)[2], uint32_t buf_x, uint32_t k_sub_u64, F32x4 (&acc_nt)[M_TILES]) {
        lds.w[wave_s][r0][w_lds_c0] = uint64_t(w_cur[0].x) | (uint64_t(w_cur[0].y) << 32);
        lds.w[wave_s][r0][w_lds_c0 ^ 1u] = uint64_t(w_cur[0].z) | (uint64_t(w_cur[0].w) << 32);
        lds.w[wave_s][r1][w_lds_c1] = uint64_t(w_cur[1].x) | (uint64_t(w_cur[1].y) << 32);
        lds.w[wave_s][r1][w_lds_c1 ^ 1u] = uint64_t(w_cur[1].z) | (uint64_t(w_cur[1].w) << 32);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const uint32_t col_x = k_sub_u64 + col_w;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w[wave_s][off16][col_w ^ off16]);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_x[buf_x][(mt << 4) + off16][col_x ^ off16]);
                acc_nt[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc_nt[mt], 0, 0, 0);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    uint32_t wave_erro = 0u;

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
        uint32_t kt_eff = k_stagger;

        uint4 w_a[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        uint4 w_b[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        if (ativa_x) {
            gravar_x_lds(0u, x_ptr[kt_eff * X_U4_PER_ROW]);
        }
        carregar_w64(tile_grp_base, kt_eff * K_TILE, w_a);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const uint32_t cur_buf = kt & 1u;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const uint32_t k_base = kt_eff * K_TILE;
            const bool tem_nxt_k = (kt + 1u < n_ktiles);
            uint32_t kt_nxt = kt_eff + 1u;
            if (kt_nxt == n_ktiles) kt_nxt = 0u;

            uint4 reg_x = make_uint4(0u, 0u, 0u, 0u);
            if (ativa_x && tem_nxt_k) {
                reg_x = x_ptr[kt_nxt * X_U4_PER_ROW];
            }

            if constexpr (K_TILE == 128u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
                    const uint32_t tile_cur = tile_grp_base + nt;
                    carregar_w64(tile_cur, k_base + 64u, w_b);
                    executar_sub64(w_a, cur_buf, 0u, acc[nt]);
                    if (nt == 0u && tem_nxt_k) {
                        gravar_x_lds(nxt_buf, reg_x);
                    }
                    if (nt + 1u < GRP_NT) {
                        carregar_w64(tile_grp_base + nt + 1u, k_base, w_a);
                    } else if (tem_nxt_k) {
                        carregar_w64(tile_grp_base, kt_nxt * K_TILE, w_a);
                    }
                    executar_sub64(w_b, cur_buf, 16u, acc[nt]);
                }
            } else {
                if (tem_nxt_k) {
                    carregar_w64(tile_grp_base, kt_nxt * K_TILE, w_b);
                }
                executar_sub64(w_a, cur_buf, 0u, acc[0]);
                if (tem_nxt_k) {
                    gravar_x_lds(nxt_buf, reg_x);
                    w_a[0] = w_b[0];
                    w_a[1] = w_b[1];
                }
            }

            kt_eff = kt_nxt;
            if (tem_nxt_k) __syncthreads();
        }

        // Libera `lds.w` antes de gravar os logits BF16 na união `lds.logits`.
        __syncthreads();

        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            const uint32_t tile_id = tile_grp_base + nt;
            const uint32_t v_id = tile_id * 16u + off16;
            const uint32_t tok_loc = (wave_s * GRP_NT + nt) * 16u + off16;
            const bool tok_ok = (tile_id < w_tile_fim) && (v_id < V);
            #pragma unroll
            for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (mt << 4) + (grupo << 2) + reg;
                    if (l < M) {
                        lds.logits[l][tok_loc] = tok_ok ? f32_para_bf16_rne(acc[nt][mt][reg]) : 0u;
                    }
                }
            }
        }
        __syncthreads();

        // Pós-transformação opcional (`output_multiplier != 1` ou `softcap > 0`) em 1 única instância de `tanhf`.
        if (output_multiplier != 1.0f || softcap > 0.0f) {
            const uint32_t total_elems = M * GRP_TOKS;
            for (uint32_t idx = tid; idx < total_elems; idx += 1024u) {
                const uint32_t l = idx / GRP_TOKS;
                const uint32_t tl = idx - l * GRP_TOKS;
                uint16_t raw = lds.logits[l][tl];
                if (output_multiplier != 1.0f) {
                    raw = f32_para_bf16_rne(bf16_para_f32(raw) * output_multiplier);
                }
                if (softcap > 0.0f) {
                    const float x = bf16_para_f32(raw);
                    const float q = bf16_para_f32(f32_para_bf16_rne(x * inv_softcap));
                    const float t = bf16_para_f32(f32_para_bf16_rne(tanhf(q)));
                    raw = f32_para_bf16_rne(t * softcap);
                }
                lds.logits[l][tl] = raw;
            }
            __syncthreads();
        }

        // Cada wave `wave_s` reduz suas `M_TILES` linhas (`l = mt*16 + wave_s`) para Top-16 exato sem `ds_bpermute`.
        constexpr uint32_t W_SRC_SHIFT = (M_TILES == 1u) ? 6u : ((M_TILES == 2u) ? 5u : 4u);
        uint32_t tem_nao_finito = 0u;
        #pragma unroll 1
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            const uint32_t l = (mt << 4) + wave_s;
            if (l < M) {
                uint32_t mascara_usado = 0u;
                uint64_t cur_chave = 0ull;
                uint32_t cur_bit = 0u;
                uint64_t meu_vencedor = 0ull;
                bool precisa_scan = true;

                // 1 única cópia do corpo de scan (`r = 0..15`, primeiro passo marca NaN/Inf) -> 0 SGPR spill!
                #pragma unroll 1
                for (uint32_t r = 0u; r < 16u; ++r) {
                    if (precisa_scan) {
                        uint64_t best_c = 0ull;
                        uint32_t best_b = 0u;
                        const bool marcar_erro = (r == 0u);
                        #pragma unroll 1
                        for (uint32_t e = 0u; e < ELEMS_PER_LANE; ++e) {
                            if ((mascara_usado & (1u << e)) == 0u) {
                                const uint32_t tok_loc = lane + (e << 6);
                                const uint32_t w_src = tok_loc >> W_SRC_SHIFT;
                                const uint32_t nt_src = (tok_loc >> 4) & (GRP_NT - 1u);
                                const uint32_t col_src = tok_loc & 15u;
                                const uint32_t ws_ini = cta_tile_ini + ((cta_n_tiles * w_src) >> 4);
                                const uint32_t ws_fim = cta_tile_ini + ((cta_n_tiles * (w_src + 1u)) >> 4);
                                const uint32_t tid_src = ws_ini + grp_idx * GRP_NT + nt_src;
                                const uint32_t v_id = (tid_src << 4) + col_src;
                                if (tid_src < ws_fim && v_id < V) {
                                    uint32_t err_tmp = 0u;
                                    const uint16_t ord = bf16_para_chave_ord(lds.logits[l][tok_loc], err_tmp);
                                    if (marcar_erro) tem_nao_finito |= err_tmp;
                                    const uint64_t c = (uint64_t(ord) << 32) | uint64_t(0xffffffffu - v_id);
                                    if (c > best_c) {
                                        best_c = c;
                                        best_b = e;
                                    }
                                }
                            }
                        }
                        if (grp_idx > 0u && lane < 16u && (mascara_usado & (1u << 16)) == 0u) {
                            const uint64_t prev_c = lds_cta_top[l][lane];
                            if (prev_c > best_c) {
                                best_c = prev_c;
                                best_b = 16u;
                            }
                        }
                        cur_chave = best_c;
                        cur_bit = best_b;
                        precisa_scan = false;
                    }

                    const uint64_t melhor = reduzir_max_u64_wave64(cur_chave);
                    if (lane == r) {
                        meu_vencedor = melhor;
                    }
                    if (melhor != 0ull && cur_chave == melhor) {
                        mascara_usado |= (1u << cur_bit);
                        precisa_scan = true;
                    }
                }
                if (lane < 16u) {
                    lds_cta_top[l][lane] = meu_vencedor;
                }
            }
        }
        const uint64_t masc_err = __ballot(tem_nao_finito != 0u);
        if (lane == 0u && masc_err != 0ull) {
            wave_erro = 1u;
        }
    }

    if (lane == 0u) {
        lds_err_wave[wave_s] = wave_erro;
    }
    __syncthreads();

    if (tid < M * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t r = tid & 15u;
        workspace_chaves[(size_t(l) * size_t(n_blks) + size_t(bid)) * 16u + size_t(r)] = lds_cta_top[l][r];
    }
    if (tid == 0u) {
        uint32_t err_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) err_tot |= lds_err_wave[w];
        workspace_erro_blks[bid] = err_tot;
    }
}

// @llmdoc Estágio 1 rápido `lm_head + Top-16` para `1 <= M <= 16` e `K % 256 == 0` (`Qwen4 K=2048`, `Flash K=2560`):
//         Split-K = 4 em 4 quads de 4 waves (`98,1%` de balanceamento nos 51 tiles/CTA vs `79,7%`), double-buffer
//         em `lds_x` (`K_TILE = 256`) + ping-pong `w_a/w_b`, `__builtin_nontemporal_load` exclusivo em `peso_lm_head`
//         com guarda `tile_id < q_tile_fim` (0 leitura morta), escalonamento de K por bloco contra aliasing 4 KiB
//         e redução Top-16 com 4 elementos/lane (`<= 128 VGPRs`, 0 spill, 0 `ds_bpermute`).
__global__ __launch_bounds__(1024, 1) void kernel_dflash2_lm_head_topk16_fase1_sk4_k256_bf16(
    const uint16_t* __restrict__ oculto,
    const uint16_t* __restrict__ peso_lm_head,
    uint64_t* __restrict__ workspace_chaves,
    uint32_t* __restrict__ workspace_erro_blks,
    uint32_t M,
    uint32_t V,
    uint32_t K,
    uint32_t n_blks,
    float output_multiplier,
    float softcap,
    float inv_softcap
) {
    constexpr uint32_t GRP_NT = 4u;
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t X_U64 = 64u;
    constexpr uint32_t X_U4_PER_ROW = 32u;
    constexpr uint32_t GRP_TOKS = 256u;

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t q_id = wave_s >> 2;
    const uint32_t wk = wave_s & 3u;
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint64_t lds_x[2][16][X_U64];
    __shared__ union {
        uint64_t w[16][16][16];
        struct {
            float red[4][4][16][16];
            uint16_t logits[16][GRP_TOKS];
        } ep;
    } lds;
    __shared__ uint64_t lds_cta_top[16][16];
    __shared__ uint32_t lds_err_wave[16];

    if (tid < 256u) {
        lds_cta_top[tid >> 4][tid & 15u] = 0ull;
    }
    if (tid < 16u) {
        lds_err_wave[tid] = 0u;
    }

    const uint32_t n_tiles_tot = (V + 15u) >> 4;
    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles_tot) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles_tot) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t max_q_tiles = (cta_n_tiles + 3u) >> 2;
    const uint32_t n_grps = (max_q_tiles + GRP_NT - 1u) / GRP_NT;

    const uint32_t q_tile_ini = cta_tile_ini + ((cta_n_tiles * q_id) >> 2);
    const uint32_t q_tile_fim = cta_tile_ini + ((cta_n_tiles * (q_id + 1u)) >> 2);

    const bool ativa_x = (tid < 512u);
    const uint32_t x_l = tid >> 5;
    const uint32_t x_u4 = tid & 31u;
    const uint32_t x_safe_l = (x_l < M) ? x_l : 0u;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(oculto + uint64_t(x_safe_l) * K) + x_u4;
    const uint32_t x_c0_sw = (x_u4 * 2u) ^ (x_l & 15u);

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t wc0 = w_c_u4 * 2u;
    const uint32_t w_lds_c0 = wc0 ^ r0;
    const uint32_t w_lds_c1 = wc0 ^ r1;
    const uint32_t wk_k_off = wk * 64u;
    const uint32_t wk_x_u64 = wk * 16u;
    const uint32_t n_ktiles = K >> 8;
    const uint32_t k_stagger = ((bid & 7u) < n_ktiles) ? (bid & 7u) : 0u;

    auto gravar_x_lds = [&](uint32_t buf_x, const uint4& rx) {
        if (ativa_x) {
            lds_x[buf_x][x_l][x_c0_sw] = uint64_t(rx.x) | (uint64_t(rx.y) << 32);
            lds_x[buf_x][x_l][x_c0_sw ^ 1u] = uint64_t(rx.z) | (uint64_t(rx.w) << 32);
        }
    };

    auto carregar_w64 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[2]) {
        if (tile_id < q_tile_fim) {
            const uint32_t v_row0 = (tile_id << 4) + r0;
            const uint32_t v_row1 = (tile_id << 4) + r1;
            const uint32_t sv0 = (v_row0 < V) ? v_row0 : 0u;
            const uint32_t sv1 = (v_row1 < V) ? v_row1 : 0u;
            const uint32_t u4_off = ((k_base + wk_k_off) >> 3) + w_c_u4;
            dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(peso_lm_head + uint64_t(sv0) * K) + u4_off);
            dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(peso_lm_head + uint64_t(sv1) * K) + u4_off);
        }
    };

    auto executar_sub64 = [&](uint32_t tile_id, const uint4 (&w_cur)[2], uint32_t buf_x, F32x4& acc_nt) {
        if (tile_id >= q_tile_fim) return;
        lds.w[wave_s][r0][w_lds_c0] = uint64_t(w_cur[0].x) | (uint64_t(w_cur[0].y) << 32);
        lds.w[wave_s][r0][w_lds_c0 ^ 1u] = uint64_t(w_cur[0].z) | (uint64_t(w_cur[0].w) << 32);
        lds.w[wave_s][r1][w_lds_c1] = uint64_t(w_cur[1].x) | (uint64_t(w_cur[1].y) << 32);
        lds.w[wave_s][r1][w_lds_c1 ^ 1u] = uint64_t(w_cur[1].z) | (uint64_t(w_cur[1].w) << 32);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const uint32_t col_x = wk_x_u64 + col_w;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w[wave_s][off16][col_w ^ off16]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_x[buf_x][off16][col_x ^ off16]);
            acc_nt = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc_nt, 0, 0, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    uint32_t wave_erro = 0u;

    #pragma unroll 1
    for (uint32_t grp_idx = 0u; grp_idx < n_grps; ++grp_idx) {
        if (grp_idx > 0u) __syncthreads();

        const uint32_t rem_q = max_q_tiles - grp_idx * GRP_NT;
        const uint32_t grp_nt_ef = (rem_q < GRP_NT) ? rem_q : GRP_NT;
        const uint32_t tile_grp_base = q_tile_ini + grp_idx * GRP_NT;
        uint32_t kt_eff = k_stagger;

        F32x4 acc0 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc1 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc2 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 acc3 = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

        uint4 w_a[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        uint4 w_b[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        if (ativa_x) {
            gravar_x_lds(0u, x_ptr[kt_eff * X_U4_PER_ROW]);
        }
        carregar_w64(tile_grp_base, kt_eff * K_TILE, w_a);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const uint32_t cur_buf = kt & 1u;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const uint32_t k_base = kt_eff * K_TILE;
            const bool tem_nxt_k = (kt + 1u < n_ktiles);
            uint32_t kt_nxt = kt_eff + 1u;
            if (kt_nxt == n_ktiles) kt_nxt = 0u;

            uint4 reg_x = make_uint4(0u, 0u, 0u, 0u);
            if (ativa_x && tem_nxt_k) {
                reg_x = x_ptr[kt_nxt * X_U4_PER_ROW];
            }

            if (grp_nt_ef > 1u) {
                carregar_w64(tile_grp_base + 1u, k_base, w_b);
            } else if (tem_nxt_k) {
                carregar_w64(tile_grp_base + 0u, kt_nxt * K_TILE, w_b);
            }
            executar_sub64(tile_grp_base + 0u, w_a, cur_buf, acc0);
            if (tem_nxt_k) gravar_x_lds(nxt_buf, reg_x);

            if (grp_nt_ef > 1u) {
                if (grp_nt_ef > 2u) {
                    carregar_w64(tile_grp_base + 2u, k_base, w_a);
                } else if (tem_nxt_k) {
                    carregar_w64(tile_grp_base + 0u, kt_nxt * K_TILE, w_a);
                }
                executar_sub64(tile_grp_base + 1u, w_b, cur_buf, acc1);
            } else if (tem_nxt_k) {
                w_a[0] = w_b[0];
                w_a[1] = w_b[1];
            }

            if (grp_nt_ef > 2u) {
                if (grp_nt_ef > 3u) {
                    carregar_w64(tile_grp_base + 3u, k_base, w_b);
                } else if (tem_nxt_k) {
                    carregar_w64(tile_grp_base + 0u, kt_nxt * K_TILE, w_b);
                }
                executar_sub64(tile_grp_base + 2u, w_a, cur_buf, acc2);
                if (grp_nt_ef > 3u) {
                    if (tem_nxt_k) carregar_w64(tile_grp_base + 0u, kt_nxt * K_TILE, w_a);
                    executar_sub64(tile_grp_base + 3u, w_b, cur_buf, acc3);
                } else if (tem_nxt_k) {
                    w_a[0] = w_b[0];
                    w_a[1] = w_b[1];
                }
            }

            kt_eff = kt_nxt;
            if (tem_nxt_k) __syncthreads();
        }

        // Redução Split-K=4 sem indexação dinâmica de `acc` (0 private_seg, 0 VGPR spill!).
        __syncthreads();
        auto reduzir_nt_lds = [&](uint32_t nt_idx, const F32x4& acc_nt) {
            if (nt_idx >= grp_nt_ef) return;
            #pragma unroll
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                lds.ep.red[q_id][wk][(grupo << 2) + reg][off16] = acc_nt[reg];
            }
            __syncthreads();

            if (tid < M * 64u) {
                const uint32_t l = tid >> 6;
                const uint32_t q_r = (tid >> 4) & 3u;
                const uint32_t c_r = tid & 15u;
                const uint32_t qs_ini = cta_tile_ini + ((cta_n_tiles * q_r) >> 2);
                const uint32_t qs_fim = cta_tile_ini + ((cta_n_tiles * (q_r + 1u)) >> 2);
                const uint32_t tile_id = qs_ini + grp_idx * GRP_NT + nt_idx;
                const uint32_t v_id = (tile_id << 4) + c_r;
                const uint32_t tok_loc = ((q_r * GRP_NT + nt_idx) << 4) + c_r;
                const bool tok_ok = (tile_id < qs_fim) && (v_id < V);
                if (tok_ok) {
                    const float s = (lds.ep.red[q_r][0][l][c_r] + lds.ep.red[q_r][1][l][c_r]) +
                                    (lds.ep.red[q_r][2][l][c_r] + lds.ep.red[q_r][3][l][c_r]);
                    lds.ep.logits[l][tok_loc] = f32_para_bf16_rne(s);
                } else {
                    lds.ep.logits[l][tok_loc] = 0u;
                }
            }
            __syncthreads();
        };
        reduzir_nt_lds(0u, acc0);
        reduzir_nt_lds(1u, acc1);
        reduzir_nt_lds(2u, acc2);
        reduzir_nt_lds(3u, acc3);

        if (output_multiplier != 1.0f || softcap > 0.0f) {
            const uint32_t total_elems = M * GRP_TOKS;
            for (uint32_t idx = tid; idx < total_elems; idx += 1024u) {
                const uint32_t l = idx >> 8;
                const uint32_t tl = idx & 255u;
                if (((tl >> 4) & 3u) < grp_nt_ef) {
                    uint16_t raw = lds.ep.logits[l][tl];
                    if (output_multiplier != 1.0f) {
                        raw = f32_para_bf16_rne(bf16_para_f32(raw) * output_multiplier);
                    }
                    if (softcap > 0.0f) {
                        const float x = bf16_para_f32(raw);
                        const float q = bf16_para_f32(f32_para_bf16_rne(x * inv_softcap));
                        const float t = bf16_para_f32(f32_para_bf16_rne(tanhf(q)));
                        raw = f32_para_bf16_rne(t * softcap);
                    }
                    lds.ep.logits[l][tl] = raw;
                }
            }
            __syncthreads();
        }

        // Redução Top-16 exata: apenas 4 elementos/lane (`e = q_src in 0..3`, `nt_src = grupo`, `col_src = off16`).
        uint32_t tem_nao_finito = 0u;
        if (wave_s < M) {
            const uint32_t l = wave_s;
            uint32_t mascara_usado = 0u;
            uint64_t cur_chave = 0ull;
            uint32_t cur_bit = 0u;
            uint64_t meu_vencedor = 0ull;
            bool precisa_scan = true;

            #pragma unroll 1
            for (uint32_t r = 0u; r < 16u; ++r) {
                if (precisa_scan) {
                    uint64_t best_c = 0ull;
                    uint32_t best_b = 0u;
                    const bool marcar_erro = (r == 0u);
                    if (grupo < grp_nt_ef) {
                        #pragma unroll
                        for (uint32_t e = 0u; e < 4u; ++e) {
                            if ((mascara_usado & (1u << e)) == 0u) {
                                const uint32_t tok_loc = lane + (e << 6);
                                const uint32_t qs_ini = cta_tile_ini + ((cta_n_tiles * e) >> 2);
                                const uint32_t qs_fim = cta_tile_ini + ((cta_n_tiles * (e + 1u)) >> 2);
                                const uint32_t tid_src = qs_ini + grp_idx * GRP_NT + grupo;
                                const uint32_t v_id = (tid_src << 4) + off16;
                                if (tid_src < qs_fim && v_id < V) {
                                    uint32_t err_tmp = 0u;
                                    const uint16_t ord = bf16_para_chave_ord(lds.ep.logits[l][tok_loc], err_tmp);
                                    if (marcar_erro) tem_nao_finito |= err_tmp;
                                    const uint64_t c = (uint64_t(ord) << 32) | uint64_t(0xffffffffu - v_id);
                                    if (c > best_c) {
                                        best_c = c;
                                        best_b = e;
                                    }
                                }
                            }
                        }
                    }
                    if (grp_idx > 0u && lane < 16u && (mascara_usado & (1u << 4)) == 0u) {
                        const uint64_t prev_c = lds_cta_top[l][lane];
                        if (prev_c > best_c) {
                            best_c = prev_c;
                            best_b = 4u;
                        }
                    }
                    cur_chave = best_c;
                    cur_bit = best_b;
                    precisa_scan = false;
                }

                const uint64_t melhor = reduzir_max_u64_wave64(cur_chave);
                if (lane == r) {
                    meu_vencedor = melhor;
                }
                if (melhor != 0ull && cur_chave == melhor) {
                    mascara_usado |= (1u << cur_bit);
                    precisa_scan = true;
                }
            }
            if (lane < 16u) {
                lds_cta_top[l][lane] = meu_vencedor;
            }
        }
        const uint64_t masc_err = __ballot(tem_nao_finito != 0u);
        if (lane == 0u && masc_err != 0ull) {
            wave_erro = 1u;
        }
    }

    if (lane == 0u) {
        lds_err_wave[wave_s] = wave_erro;
    }
    __syncthreads();

    if (tid < M * 16u) {
        const uint32_t l = tid >> 4;
        const uint32_t r = tid & 15u;
        workspace_chaves[(size_t(l) * size_t(n_blks) + size_t(bid)) * 16u + size_t(r)] = lds_cta_top[l][r];
    }
    if (tid == 0u) {
        uint32_t err_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) err_tot |= lds_err_wave[w];
        workspace_erro_blks[bid] = err_tot;
    }
}

// @llmdoc Estágio 2 `lm_head + Top-16`: `Grid = M`, `Block = 512`, reduz `n_blks * 16` (`<= 4864`) chaves
//         da L2 para Top-16 final exato (`cand_ids`, `cand_vals`) e grava `*erro_out` sem `atomicOr` nem `zero_()`.
__global__ __launch_bounds__(512, 2) void kernel_dflash2_lm_head_topk16_fase2(
    const uint64_t* __restrict__ workspace_chaves,
    const uint32_t* __restrict__ workspace_erro_blks,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_vals,
    int32_t* __restrict__ erro_out,
    uint32_t n_blks
) {
    __shared__ uint64_t s_wave_top[8][16];

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6;
    const uint32_t lane = tid & 63u;

    const uint32_t total_cands = n_blks * 16u;
    const uint64_t* base_m = workspace_chaves + size_t(m) * size_t(total_cands);

    uint64_t top[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) top[k] = 0ull;

    for (uint32_t idx = tid; idx < total_cands; idx += 512u) {
        const uint64_t c = base_m[idx];
        if (c != 0ull) {
            inserir_top16_reg(top, c);
        }
    }

    for (int r = 0; r < 16; ++r) {
        const uint64_t melhor = reduzir_max_u64_wave64(top[0]);
        if (lane == 0u) {
            s_wave_top[wave_id][r] = melhor;
        }
        if (melhor != 0ull && top[0] == melhor) {
            #pragma unroll
            for (int k = 0; k < 15; ++k) top[k] = top[k + 1];
            top[15] = 0ull;
        }
    }
    __syncthreads();

    if (wave_id == 0u) {
        uint64_t a = s_wave_top[lane >> 4][lane & 15u];
        uint64_t b = s_wave_top[4u + (lane >> 4)][lane & 15u];
        for (int r = 0; r < 16; ++r) {
            const uint64_t cand = (a > b) ? a : b;
            const uint64_t melhor = reduzir_max_u64_wave64(cand);
            if (lane == 0u) {
                int32_t tok_id = r;
                float val_f32 = -INFINITY;
                if (melhor != 0ull) {
                    const uint32_t idx = 0xffffffffu - uint32_t(melhor);
                    const uint16_t ord = uint16_t(melhor >> 32);
                    tok_id = int32_t(idx);
                    val_f32 = bf16_para_f32(chave_ord_para_bf16(ord));
                }
                cand_ids[size_t(m) * 16u + size_t(r)] = tok_id;
                cand_vals[size_t(m) * 16u + size_t(r)] = val_f32;
            }
            if (melhor != 0ull) {
                if (a == melhor) {
                    a = 0ull;
                } else if (b == melhor) {
                    b = 0ull;
                }
            }
        }
        if (m == 0u && erro_out != nullptr) {
            uint32_t err_loc = 0u;
            for (uint32_t b_idx = lane; b_idx < n_blks; b_idx += 64u) {
                err_loc |= workspace_erro_blks[b_idx];
            }
            const uint64_t masc = __ballot(err_loc != 0u);
            if (lane == 0u) {
                *erro_out = (masc != 0ull) ? 1 : 0;
            }
        }
    }
}

// =================================================================================================
// (o) Verificação especulativa 100% GPU + HIP Graph (`Greedy`, `Leviathan δ=0`, `Block Verif δ=0`)
// =================================================================================================

// @llmdoc Chave `uint64_t` idêntica ao `torch.argmax`: `NaN > +Inf > finitos > -Inf`, `-0.0 == +0.0`, menor índice vence.
__device__ __forceinline__ uint64_t bf16_para_chave_greedy(uint16_t raw, uint32_t idx) {
    uint32_t ord = 0u;
    if ((raw & 0x7fffu) > 0x7f80u) {
        ord = 0x10000u;  // NaN vence +Inf e todos os finitos
    } else {
        if (raw == 0x8000u) raw = 0x0000u;
        ord = (raw & 0x8000u) ? uint32_t(uint16_t(~raw)) : uint32_t(uint16_t(raw ^ 0x8000u));
    }
    return (uint64_t(ord) << 32) | uint64_t(0xffffffffu - idx);
}

// @llmdoc Mapeia BF16 para índice de balde `0..65535` crescente (`-Inf=0x007f`, finitos `0x0080..0xff7f`), sinalizando NaN/+Inf.
__device__ __forceinline__ uint16_t bf16_para_ord_amostragem(uint16_t raw, uint32_t& tem_nan_ou_pinf) {
    if ((raw & 0x7fffu) > 0x7f80u || raw == 0x7f80u) {
        tem_nan_ou_pinf = 1u;
        return 0xff80u;
    }
    if (raw == 0x8000u) raw = 0x0000u;
    return (raw & 0x8000u) ? uint16_t(~raw) : uint16_t(raw ^ 0x8000u);
}

// Janelas quentes de histograma 16-bit BF16 em LDS (`5.120` bins = `20 KiB`, 0 contenção de atômicas L2):
// - Positiva: `[0xBA00, 0xC3FF]` (`2.560` bins, `+2^-11` até `+510.0`) -> `lds_hist[0..2559]`
// - Negativa: `[0x3C00, 0x45FF]` (`2.560` bins, `-510.0` até `-2^-11`) -> `lds_hist[2560..5119]`
// - Outliers (`< 0,01%` dos logits): `atomicAdd` direto em `hist_row[ord]` global (100% bit-exato).
constexpr uint32_t kOrdPosIni = 0xBA00u;
constexpr uint32_t kOrdPosFim = 0xC3FFu;
constexpr uint32_t kOrdNegIni = 0x3C00u;
constexpr uint32_t kOrdNegFim = 0x45FFu;
constexpr uint32_t kTamJanelaLds = 2560u;
constexpr uint32_t kOrdNegIniU4 = kOrdNegIni >> 2;  // 3840
constexpr uint32_t kOrdPosIniU4 = kOrdPosIni >> 2;  // 11904
constexpr uint32_t kTamJanelaU4 = kTamJanelaLds >> 2;  // 640
static_assert(kOrdPosFim - kOrdPosIni + 1u == kTamJanelaLds, "Janela positiva LDS deve ter 2560 bins");
static_assert(kOrdNegFim - kOrdNegIni + 1u == kTamJanelaLds, "Janela negativa LDS deve ter 2560 bins");
static_assert((kOrdPosIni & 3u) == 0u && (kOrdNegIni & 3u) == 0u && (kTamJanelaLds & 3u) == 0u,
              "Janelas LDS devem ser alinhadas a uint4 (16 bytes)");

// @llmdoc Acumula um logit BF16 no histograma duplo em LDS (1 único `ds_add_u32` sem divergência entre positivos/negativos)
//         ou em `hist_row` global (<0,01% outliers finitos `ord in [0x0080, 0xff7f]`), ignorando `-Inf` (`0xFF80u -> ord=0x007fu`,
//         excluído por `ord >= 0x0080u` em todas as reduções e emitido em massa por `CABECA-PODA Top-K`), atualizando
//         `max_ord_loc` e sinalizando NaN/+Inf em `tem_nan_ou_pinf`.
__device__ __forceinline__ void acumular_ord_hist_lds_ou_l2_dflash2(
    uint16_t raw,
    uint32_t* __restrict__ lds_hist,
    uint32_t* __restrict__ hist_row,
    uint32_t& tem_nan_ou_pinf,
    uint32_t& max_ord_loc
) {
    if (raw == 0xFF80u) return;
    const uint32_t ord = uint32_t(bf16_para_ord_amostragem(raw, tem_nan_ou_pinf));
    if (ord > max_ord_loc) max_ord_loc = ord;
    const uint32_t off_pos = ord - kOrdPosIni;
    const uint32_t off_neg = ord - kOrdNegIni;
    const bool em_pos = (off_pos < kTamJanelaLds);
    const bool em_neg = (off_neg < kTamJanelaLds);
    if (em_pos || em_neg) {
        const uint32_t idx_lds = em_pos ? off_pos : (kTamJanelaLds + off_neg);
        atomicAdd(&lds_hist[idx_lds], 1u);
    } else if (ord >= 0x0080u && ord < 0xff80u) {
        atomicAdd(&hist_row[ord], 1u);
    }
}

// @llmdoc Desempacota 8 logits BF16 de um load `uint4` (128-bit) acumulando no histograma duplo em LDS / L2,
//         com fast-skip `0-ULP` quando os 8 logits do pacote foram podados para `-Inf` (`0xFF80FF80u`).
//         Laço compacto `#pragma unroll 1` mantém `sgpr_spill = 0`, `vgpr_spill = 0` e `vgpr <= 64` (`Occ >= 2`).
__device__ __forceinline__ void processar_u4_hist_lds_dflash2(
    uint4 pack,
    uint32_t* __restrict__ lds_hist,
    uint32_t* __restrict__ hist_row,
    uint32_t& tem_nan_ou_pinf,
    uint32_t& max_ord_loc
) {
    if (((pack.x ^ 0xFF80FF80u) | (pack.y ^ 0xFF80FF80u) | (pack.z ^ 0xFF80FF80u) | (pack.w ^ 0xFF80FF80u)) == 0u) {
        return;
    }
    #pragma unroll 1
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t w = (p == 0u) ? pack.x : ((p == 1u) ? pack.y : ((p == 2u) ? pack.z : pack.w));
        acumular_ord_hist_lds_ou_l2_dflash2(uint16_t(w & 0xFFFFu), lds_hist, hist_row, tem_nan_ou_pinf, max_ord_loc);
        acumular_ord_hist_lds_ou_l2_dflash2(uint16_t(w >> 16),      lds_hist, hist_row, tem_nan_ou_pinf, max_ord_loc);
    }
}

// @llmdoc Máscara de 8 bits (100% branchless) indicando quais dos 8 BF16 em `pack` casam exatamente com o balde `ord_alvo`
//         (tratando `-0.0 == +0.0` via `mask_zero = (ord_alvo == 0x8000u) ? 0x7FFFu : 0xFFFFu`).
__device__ __forceinline__ uint32_t mascara_match_u4_ord_dflash2(
    uint4 pack,
    uint16_t bits_win,
    uint16_t mask_zero
) {
    const uint32_t bw = uint32_t(bits_win);
    const uint32_t mz = uint32_t(mask_zero);
    const uint32_t m0 = uint32_t(((pack.x & 0xFFFFu) & mz) == bw);
    const uint32_t m1 = uint32_t(((pack.x >> 16)     & mz) == bw);
    const uint32_t m2 = uint32_t(((pack.y & 0xFFFFu) & mz) == bw);
    const uint32_t m3 = uint32_t(((pack.y >> 16)     & mz) == bw);
    const uint32_t m4 = uint32_t(((pack.z & 0xFFFFu) & mz) == bw);
    const uint32_t m5 = uint32_t(((pack.z >> 16)     & mz) == bw);
    const uint32_t m6 = uint32_t(((pack.w & 0xFFFFu) & mz) == bw);
    const uint32_t m7 = uint32_t(((pack.w >> 16)     & mz) == bw);
    return m0 | (m1 << 1) | (m2 << 2) | (m3 << 3) | (m4 << 4) | (m5 << 5) | (m6 << 6) | (m7 << 7);
}

// @llmdoc Retorna o índice `j in [0, 7]` do `alvo_local`-ésimo bit ligado (0-indexed, ordem crescente) em `mask8`.
__device__ __forceinline__ uint32_t selecionar_indice_bit_mask8_dflash2(uint32_t mask8, uint32_t alvo_local) {
    uint32_t m = mask8;
    while (alvo_local > 0u) {
        m &= (m - 1u);
        --alvo_local;
    }
    return uint32_t(__ffs(int(m)) - 1);
}

// @llmdoc Varredura de soma inclusiva `uint32_t` em wave64 via `update_dpp` (`row_shr:1/2/4/8`) + `readlane` (0 `ds_bpermute`).
__device__ __forceinline__ uint32_t varredura_inclusiva_wave64_u32(uint32_t v, uint32_t lane) {
    v += __builtin_amdgcn_update_dpp(0u, v, 0x111, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x112, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x114, 0xF, 0xF, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x118, 0xF, 0xF, true);
    const uint32_t s0 = uint32_t(__builtin_amdgcn_readlane(int(v), 15));
    const uint32_t s1 = uint32_t(__builtin_amdgcn_readlane(int(v), 31));
    const uint32_t s2 = uint32_t(__builtin_amdgcn_readlane(int(v), 47));
    const uint32_t linha = lane >> 4;
    const uint32_t soma_ant = ((linha >= 1u) ? s0 : 0u) + ((linha >= 2u) ? s1 : 0u) + ((linha >= 3u) ? s2 : 0u);
    return v + soma_ant;
}

// @llmdoc Inversa de `bf16_para_ord_amostragem` para valor `float` exato do balde `ord in [0x0080..0xff7f]`.
__device__ __forceinline__ float ord_amostragem_para_f32(uint32_t ord) {
    const uint16_t raw = (ord & 0x8000u) ? uint16_t(ord ^ 0x8000u) : uint16_t(~ord);
    return bf16_para_f32(raw);
}

// @llmdoc Clampa uniforme FP32 em `[0.0, 1.0 - 2^-24]` em FP64 (NaN/negativo -> 0.0).
__device__ __forceinline__ double clamp_uniforme_f64(float u_raw) {
    if (isnan(u_raw) || u_raw <= 0.0f) return 0.0;
    if (u_raw >= 0.99999994f) return 0.9999999403953552;
    return double(u_raw);
}

// @llmdoc Prefix-sum inteiro `uint32_t` exato em 1024 threads via DPP + 16 words LDS (`0 ds_bpermute`, 0 `s_cnt[1024]`).
__device__ __forceinline__ void scan_u32_dpp_1024(
    uint32_t val,
    uint32_t* s_wave,
    uint32_t tid,
    uint32_t& excl_out,
    uint32_t& incl_out,
    uint32_t& total_out
) {
    const uint32_t wave = tid >> 6;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;
    const uint32_t w_incl = varredura_inclusiva_wave64_u32(val, lane);
    if (lane == 63u) s_wave[wave] = w_incl;
    __syncthreads();

    uint32_t wave_pref = 0u;
    uint32_t tot = 0u;
    #pragma unroll 1
    for (uint32_t w = 0u; w < 16u; ++w) {
        const uint32_t cw = s_wave[w];
        if (w < wave_s) wave_pref += cw;
        tot += cw;
    }
    __syncthreads();
    incl_out = wave_pref + w_incl;
    excl_out = incl_out - val;
    total_out = tot;
}

// @llmdoc Prefix-sum FP64 em 1024 threads com **prefix-max monotônico pós-scan** (`m[t] = max_{i<=t} incl[i]` via
//         Hillis-Steele `fmax` de 6 passos intra-wave + 4 inter-wave), garantindo `m[0] <= ... <= m[1023]` em todos
//         os bits IEEE-754 e partição `[excl, incl)` 100% disjunta e livre de corrida.
__device__ __forceinline__ void scan_f64_monotonico_1024(
    double val,
    double* s_scan,
    double* s_wave,
    uint32_t tid,
    double& excl_out,
    double& incl_out,
    double& total_out
) {
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const double v_pos = (val > 0.0) ? val : 0.0;
    s_scan[tid] = v_pos;
    __syncthreads();

    double cur = v_pos;
    #pragma unroll 1
    for (uint32_t d = 1u; d < 64u; d <<= 1) {
        const double prev = (lane >= d) ? s_scan[tid - d] : 0.0;
        __syncthreads();
        cur += prev;
        s_scan[tid] = cur;
        __syncthreads();
    }
    if (lane == 63u) s_wave[wave] = cur;
    __syncthreads();

    #pragma unroll 1
    for (uint32_t d = 1u; d < 16u; d <<= 1) {
        const double prev = (tid < 16u && tid >= d) ? s_wave[tid - d] : 0.0;
        __syncthreads();
        if (tid < 16u) s_wave[tid] += prev;
        __syncthreads();
    }

    if (wave > 0u) {
        cur += s_wave[wave - 1u];
        s_scan[tid] = cur;
    }
    __syncthreads();

    // Prefix-max monotônico pós-scan (`m[t] = max_{i<=t} incl[i]`) em FP64:
    #pragma unroll 1
    for (uint32_t d = 1u; d < 64u; d <<= 1) {
        const double prev = (lane >= d) ? s_scan[tid - d] : cur;
        __syncthreads();
        cur = fmax(cur, prev);
        s_scan[tid] = cur;
        __syncthreads();
    }
    if (lane == 63u) s_wave[wave] = cur;
    __syncthreads();

    #pragma unroll 1
    for (uint32_t d = 1u; d < 16u; d <<= 1) {
        const double prev = (tid < 16u && tid >= d) ? s_wave[tid - d] : 0.0;
        __syncthreads();
        if (tid < 16u) s_wave[tid] = fmax(s_wave[tid], prev);
        __syncthreads();
    }

    if (wave > 0u) {
        cur = fmax(cur, s_wave[wave - 1u]);
        s_scan[tid] = cur;
    }
    __syncthreads();

    incl_out = s_scan[tid];
    excl_out = (tid > 0u) ? s_scan[tid - 1u] : 0.0;
    total_out = s_scan[1023u];
    // Barreira pós-leitura elimina corrida WAR em `s_scan` entre chamadas consecutivas no laço de chunks (achado 7644a689 #2).
    __syncthreads();
}

// @llmdoc Localiza o índice global do `rank_alvo`-ésimo token em `row_logits[0..V-1]` pertencente ao balde `ord_alvo`
//         via varredura coalescida `uint4` (8 BF16/load, chunks de 8.192 tokens com ping-pong `s_wave_c[2][16]` e
//         early-exit uniforme, 0 `ds_bpermute`, 0 `s_cnt[1024]`).
__device__ __forceinline__ int32_t localizar_token_no_bin_1024(
    const uint16_t* __restrict__ row_logits,
    uint32_t V,
    uint32_t ord_alvo,
    uint32_t rank_alvo,
    uint32_t (*s_wave_c)[16],
    uint64_t* s_u64,
    int32_t* s_tok_out,
    uint32_t tid
) {
    const uint32_t wave = tid >> 6;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(wave)));
    const uint32_t lane = tid & 63u;
    const uint16_t bits_win = (ord_alvo & 0x8000u) ? uint16_t(ord_alvo ^ 0x8000u) : uint16_t(~ord_alvo);
    const uint16_t mask_zero = (ord_alvo == 0x8000u) ? 0x7FFFu : 0xFFFFu;

    if (tid == 0u) *s_tok_out = -1;
    __syncthreads();

    if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
        const uint32_t n_u4 = V >> 3;
        const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
        uint32_t acc_antes = 0u;
        bool achou = false;
        uint32_t ping = 0u;
        int32_t meu_ult_v = -1;

        for (uint32_t base_u4 = 0u; base_u4 < n_u4; base_u4 += 1024u) {
            const uint32_t idx_u4 = base_u4 + tid;
            uint32_t mask8 = 0u;
            if (idx_u4 < n_u4) {
                mask8 = mascara_match_u4_ord_dflash2(row_u4[idx_u4], bits_win, mask_zero);
                if (mask8 != 0u) {
                    meu_ult_v = int32_t((idx_u4 << 3) + (31u - uint32_t(__clz(mask8))));
                }
            }
            const uint32_t c_loc = __popc(mask8);
            const uint32_t m_incl = varredura_inclusiva_wave64_u32(c_loc, lane);
            if (lane == 63u) s_wave_c[ping][wave] = m_incl;
            __syncthreads();

            uint32_t wave_pref = 0u;
            uint32_t chunk_tot = 0u;
            #pragma unroll 1
            for (uint32_t w = 0u; w < 16u; ++w) {
                const uint32_t cw = s_wave_c[ping][w];
                if (w < wave_s) wave_pref += cw;
                chunk_tot += cw;
            }
            if (acc_antes + chunk_tot > rank_alvo) {
                const uint32_t pref_t = acc_antes + wave_pref + (m_incl - c_loc);
                if (c_loc > 0u && pref_t <= rank_alvo && pref_t + c_loc > rank_alvo) {
                    const uint32_t j_bit = selecionar_indice_bit_mask8_dflash2(mask8, rank_alvo - pref_t);
                    *s_tok_out = int32_t((idx_u4 << 3) + j_bit);
                }
                achou = true;
                break;
            }
            acc_antes += chunk_tot;
            ping ^= 1u;
        }
        __syncthreads();

        if (!achou) {
            const uint32_t tail_ini = n_u4 << 3;
            if (tid == 0u) {
                uint32_t acc_t = acc_antes;
                for (uint32_t v = tail_ini; v < V; ++v) {
                    if (uint16_t(row_logits[v] & mask_zero) == bits_win) {
                        meu_ult_v = int32_t(v);
                        if (acc_t == rank_alvo) {
                            *s_tok_out = int32_t(v);
                            break;
                        }
                        ++acc_t;
                    }
                }
            }
            __syncthreads();
            if (*s_tok_out < 0) {
                const uint64_t chave_v = (meu_ult_v >= 0) ? uint64_t(uint32_t(meu_ult_v) + 1u) : 0ull;
                const uint64_t wmax = reduzir_max_u64_wave64(chave_v);
                if (lane == 0u) s_u64[wave] = wmax;
                __syncthreads();
                if (wave == 0u) {
                    const uint64_t wb = (lane < 16u) ? s_u64[lane] : 0ull;
                    const uint64_t gmax = reduzir_max_u64_wave64(wb);
                    if (lane == 0u) {
                        *s_tok_out = (gmax > 0ull) ? int32_t(gmax - 1ull) : 0;
                    }
                }
                __syncthreads();
            }
        }
        const int32_t tok_ret = *s_tok_out;
        __syncthreads();
        return tok_ret;
    }

    // Fallback escalar para ponteiros `row_logits` desalinhados a 16 bytes (ex.: testes com `V` ímpar).
    const uint32_t c_ini = uint32_t((uint64_t(V) * tid) >> 10);
    const uint32_t c_fim = uint32_t((uint64_t(V) * (tid + 1u)) >> 10);
    uint32_t my_hits = 0u;
    for (uint32_t v = c_ini; v < c_fim; ++v) {
        if (uint16_t(row_logits[v] & mask_zero) == bits_win) {
            ++my_hits;
        }
    }
    uint32_t excl = 0u;
    uint32_t incl = 0u;
    uint32_t tot = 0u;
    scan_u32_dpp_1024(my_hits, s_wave_c[0], tid, excl, incl, tot);

    if (tid == 0u) *s_tok_out = 0;
    __syncthreads();

    const uint32_t rank_ef = (tot > 0u && rank_alvo >= tot) ? (tot - 1u) : rank_alvo;
    if (excl <= rank_ef && rank_ef < incl) {
        uint32_t loc = rank_ef - excl;
        for (uint32_t v = c_ini; v < c_fim; ++v) {
            if (uint16_t(row_logits[v] & mask_zero) == bits_win) {
                if (loc == 0u) {
                    *s_tok_out = int32_t(v);
                    break;
                }
                --loc;
            }
        }
    }
    __syncthreads();
    const int32_t tok_ret = *s_tok_out;
    __syncthreads();
    return tok_ret;
}

// @llmdoc Amostra 1 token exato da distribuição residual `norm(max(0, escala * p_target - q_t))` em FP64
//         sem subtração de baldes (0 cancelamento catastrófico), 100% determinístico e livre de corrida.
__device__ __forceinline__ int32_t amostrar_residuo_exato_1024(
    const uint16_t* __restrict__ row_logits,
    const uint32_t* __restrict__ hist_row,
    const int32_t* __restrict__ cand_ids_pos,
    const float* __restrict__ q_probs_pos,
    uint32_t V,
    uint32_t K,
    uint32_t max_ord,
    uint32_t ord_corte,
    uint32_t keep_corte,
    uint32_t v_limite_corte,
    double x_max,
    double inv_temp,
    double inv_W_tot,
    double escala,
    double u_sample,
    int32_t tok_fallback,
    double* s_scan,
    double* s_wave_f64,
    uint64_t* s_u64,
    int32_t* s_cid,
    uint32_t* s_cord,
    double* s_cq,
    uint32_t* s_meta_u32,
    double* s_meta_f64,
    int32_t* s_tok_out,
    uint32_t tid
) {
    // 1) Deduplica os `<= 16` candidatos sobreviventes em LDS (thread 0, 0 array local).
    // Barreira defensiva garante que nenhum thread ainda leia `*s_tok_out` de chamada anterior (achado 7644a689 #3).
    __syncthreads();
    if (tid == 0u) {
        uint32_t n_u = 0u;
        uint32_t dummy_err = 0u;
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t cid = cand_ids_pos[k];
            const float qf = q_probs_pos[k];
            if (cid < 0 || uint32_t(cid) >= V || !(qf > 0.0f) || isnan(qf)) continue;
            const uint32_t ord_c = uint32_t(bf16_para_ord_amostragem(row_logits[cid], dummy_err));
            const bool sobrevive = (ord_c > ord_corte) || (ord_c == ord_corte && uint32_t(cid) <= v_limite_corte);
            if (!sobrevive) continue;

            uint32_t pos_ex = n_u;
            for (uint32_t j = 0u; j < n_u; ++j) {
                if (s_cid[j] == cid) {
                    pos_ex = j;
                    break;
                }
            }
            if (pos_ex < n_u) {
                s_cq[pos_ex] += double(qf);
            } else {
                s_cid[n_u] = cid;
                s_cord[n_u] = ord_c;
                s_cq[n_u] = double(qf);
                ++n_u;
            }
        }
        s_meta_u32[0] = n_u;
        s_meta_u32[1] = max_ord;
        s_meta_f64[0] = 0.0;
        *s_tok_out = -1;
    }
    __syncthreads();

    const uint32_t n_cand = s_meta_u32[0];
    const uint32_t r_ini = tid * 64u;
    const uint32_t ord_hi = 65535u - r_ini;
    const uint32_t ord_lo = ord_hi - 63u;

    // Pré-filtro rápido: quantos candidatos caem no intervalo `[ord_lo, ord_hi]` desta thread?
    bool tem_cand_faixa = false;
    for (uint32_t m = 0u; m < n_cand; ++m) {
        const uint32_t co = s_cord[m];
        if (co >= ord_lo && co <= ord_hi) {
            tem_cand_faixa = true;
            break;
        }
    }

    // 2) Peso residual por balde (descendente `ord_hi..ord_lo`) SEM subtração: `c_nao_cand * p_elem + sum_res_cands`.
    double blk_w_res = 0.0;
    if (ord_hi >= ord_corte && ord_lo <= max_ord) {
        for (uint32_t off = 0u; off < 64u; ++off) {
            const uint32_t ord = ord_hi - off;
            if (ord > max_ord || ord < ord_corte) continue;
            const uint32_t cnt_raw = hist_row[ord];
            if (cnt_raw == 0u) continue;
            const uint32_t c_eff = (ord == ord_corte && keep_corte < cnt_raw) ? keep_corte : cnt_raw;
            if (c_eff == 0u) continue;

            const double p_elem = escala * exp((double(ord_amostragem_para_f32(ord)) - x_max) * inv_temp) * inv_W_tot;
            if (!tem_cand_faixa) {
                blk_w_res += double(c_eff) * p_elem;
            } else {
                uint32_t n_in = 0u;
                double sum_res = 0.0;
                for (uint32_t m = 0u; m < n_cand; ++m) {
                    if (s_cord[m] == ord) {
                        ++n_in;
                        const double d = p_elem - s_cq[m];
                        if (d > 0.0) sum_res += d;
                    }
                }
                const uint32_t c_nao = (c_eff > n_in) ? (c_eff - n_in) : 0u;
                blk_w_res += double(c_nao) * p_elem + sum_res;
            }
        }
    }

    double excl_r = 0.0;
    double incl_r = 0.0;
    double W_res = 0.0;
    scan_f64_monotonico_1024(blk_w_res, s_scan, s_wave_f64, tid, excl_r, incl_r, W_res);

    if (!(W_res > 0.0)) {
        return tok_fallback;
    }

    const double alvo_r = u_sample * W_res;
    if (excl_r <= alvo_r && alvo_r < incl_r) {
        double acc = excl_r;
        uint32_t ult_ord = max_ord;
        double ult_alvo = 0.0;
        bool achou = false;
        for (uint32_t off = 0u; off < 64u; ++off) {
            const uint32_t ord = ord_hi - off;
            if (ord > max_ord || ord < ord_corte) continue;
            const uint32_t cnt_raw = hist_row[ord];
            if (cnt_raw == 0u) continue;
            const uint32_t c_eff = (ord == ord_corte && keep_corte < cnt_raw) ? keep_corte : cnt_raw;
            if (c_eff == 0u) continue;

            const double p_elem = escala * exp((double(ord_amostragem_para_f32(ord)) - x_max) * inv_temp) * inv_W_tot;
            uint32_t n_in = 0u;
            double sum_res = 0.0;
            if (tem_cand_faixa) {
                for (uint32_t m = 0u; m < n_cand; ++m) {
                    if (s_cord[m] == ord) {
                        ++n_in;
                        const double d = p_elem - s_cq[m];
                        if (d > 0.0) sum_res += d;
                    }
                }
            }
            const uint32_t c_nao = (c_eff > n_in) ? (c_eff - n_in) : 0u;
            const double w_b = double(c_nao) * p_elem + sum_res;
            if (w_b > 0.0) {
                ult_ord = ord;
                ult_alvo = fmax(alvo_r - acc, 0.0);
                if (acc + w_b > alvo_r) {
                    s_meta_u32[1] = ord;
                    s_meta_f64[0] = fmax(alvo_r - acc, 0.0);
                    achou = true;
                    break;
                }
                acc += w_b;
            }
        }
        if (!achou) {
            s_meta_u32[1] = ult_ord;
            s_meta_f64[0] = ult_alvo;
        }
    }
    __syncthreads();

    // 3) Varre `[0, V_lim)` via cargas `uint4` coalescidas (chunks de 8.192 tokens + early-exit uniforme)
    //    somando peso residual exato apenas dos tokens no balde `ord_res`.
    const uint32_t ord_res = s_meta_u32[1];
    const double alvo_bin = s_meta_f64[0];
    const uint32_t V_lim = (ord_res == ord_corte && v_limite_corte < V) ? (v_limite_corte + 1u) : V;
    const double p_res_elem = escala * exp((double(ord_amostragem_para_f32(ord_res)) - x_max) * inv_temp) * inv_W_tot;
    const uint16_t bits_res = (ord_res & 0x8000u) ? uint16_t(ord_res ^ 0x8000u) : uint16_t(~ord_res);
    const uint16_t mask_zero_res = (ord_res == 0x8000u) ? 0x7FFFu : 0xFFFFu;

    bool tem_cand_em_ord_res = false;
    for (uint32_t m = 0u; m < n_cand; ++m) {
        if (s_cord[m] == ord_res && uint32_t(s_cid[m]) < V_lim) {
            tem_cand_em_ord_res = true;
            break;
        }
    }

    auto peso_tok_res = [&](uint32_t v) -> double {
        if (!tem_cand_em_ord_res) return p_res_elem;
        for (uint32_t m = 0u; m < n_cand; ++m) {
            if (s_cid[m] == int32_t(v)) {
                return fmax(p_res_elem - s_cq[m], 0.0);
            }
        }
        return p_res_elem;
    };

    if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
        const uint32_t wave = tid >> 6;
        const uint32_t lane = tid & 63u;
        const uint32_t n_u4 = V_lim >> 3;
        const uint4* __restrict__ row_u4 = reinterpret_cast<const uint4*>(row_logits);
        double acc_w = 0.0;
        bool achou = false;
        int32_t meu_ult_v = -1;

        for (uint32_t base_u4 = 0u; base_u4 < n_u4; base_u4 += 1024u) {
            const uint32_t idx_u4 = base_u4 + tid;
            uint32_t mask8 = 0u;
            double my_w = 0.0;
            if (idx_u4 < n_u4) {
                mask8 = mascara_match_u4_ord_dflash2(row_u4[idx_u4], bits_res, mask_zero_res);
                if (mask8 != 0u) {
                    const uint32_t v_base = idx_u4 << 3;
                    if (!tem_cand_em_ord_res) {
                        my_w = double(__popc(mask8)) * p_res_elem;
                        if (p_res_elem > 0.0) {
                            meu_ult_v = int32_t(v_base + (31u - uint32_t(__clz(mask8))));
                        }
                    } else {
                        uint32_t mm = mask8;
                        while (mm != 0u) {
                            const uint32_t j = uint32_t(__ffs(int(mm)) - 1);
                            mm &= (mm - 1u);
                            const double wt = peso_tok_res(v_base + j);
                            if (wt > 0.0) {
                                my_w += wt;
                                meu_ult_v = int32_t(v_base + j);
                            }
                        }
                    }
                }
            }

            double excl_c = 0.0;
            double incl_c = 0.0;
            double chunk_tot = 0.0;
            scan_f64_monotonico_1024(my_w, s_scan, s_wave_f64, tid, excl_c, incl_c, chunk_tot);

            if (chunk_tot > 0.0 && acc_w + chunk_tot > alvo_bin) {
                const double alvo_chunk = fmin(fmax(alvo_bin - acc_w, 0.0), nextafter(chunk_tot, 0.0));
                if (excl_c <= alvo_chunk && alvo_chunk < incl_c && mask8 != 0u) {
                    const uint32_t v_base = idx_u4 << 3;
                    double acc_loc = excl_c;
                    int32_t ult_loc = -1;
                    uint32_t mm = mask8;
                    while (mm != 0u) {
                        const uint32_t j = uint32_t(__ffs(int(mm)) - 1);
                        mm &= (mm - 1u);
                        const double wt = peso_tok_res(v_base + j);
                        if (wt > 0.0) {
                            ult_loc = int32_t(v_base + j);
                            acc_loc += wt;
                            if (acc_loc > alvo_chunk) {
                                *s_tok_out = int32_t(v_base + j);
                                break;
                            }
                        }
                    }
                    if (*s_tok_out < 0 && ult_loc >= 0) {
                        *s_tok_out = ult_loc;
                    }
                }
                achou = true;
                break;
            }
            acc_w += chunk_tot;
        }
        __syncthreads();

        if (!achou) {
            const uint32_t tail_ini = n_u4 << 3;
            if (tid == 0u) {
                double acc_t = acc_w;
                for (uint32_t v = tail_ini; v < V_lim; ++v) {
                    if (uint16_t(row_logits[v] & mask_zero_res) == bits_res) {
                        const double wt = peso_tok_res(v);
                        if (wt > 0.0) {
                            meu_ult_v = int32_t(v);
                            acc_t += wt;
                            if (acc_t > alvo_bin) {
                                *s_tok_out = int32_t(v);
                                break;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (*s_tok_out < 0) {
            const uint64_t chave_v = (meu_ult_v >= 0) ? uint64_t(uint32_t(meu_ult_v) + 1u) : 0ull;
            const uint64_t wmax = reduzir_max_u64_wave64(chave_v);
            if (lane == 0u) s_u64[wave] = wmax;
            __syncthreads();
            if (wave == 0u) {
                const uint64_t wb = (lane < 16u) ? s_u64[lane] : 0ull;
                const uint64_t gmax = reduzir_max_u64_wave64(wb);
                if (lane == 0u) {
                    *s_tok_out = (gmax > 0ull) ? int32_t(gmax - 1ull) : tok_fallback;
                }
            }
            __syncthreads();
        }
        const int32_t tok_ret = *s_tok_out;
        __syncthreads();
        return tok_ret;
    }

    // Fallback escalar para ponteiros `row_logits` desalinhados a 16 bytes.
    const uint32_t c_ini = uint32_t((uint64_t(V_lim) * tid) >> 10);
    const uint32_t c_fim = uint32_t((uint64_t(V_lim) * (tid + 1u)) >> 10);
    double my_w = 0.0;
    for (uint32_t v = c_ini; v < c_fim; ++v) {
        if (uint16_t(row_logits[v] & mask_zero_res) == bits_res) {
            my_w += peso_tok_res(v);
        }
    }

    double excl_c = 0.0;
    double incl_c = 0.0;
    double tot_c = 0.0;
    scan_f64_monotonico_1024(my_w, s_scan, s_wave_f64, tid, excl_c, incl_c, tot_c);

    if (!(tot_c > 0.0)) {
        return tok_fallback;
    }
    const double alvo_c = (alvo_bin < tot_c) ? alvo_bin : (tot_c * 0.999999999999999);
    if (excl_c <= alvo_c && alvo_c < incl_c) {
        double acc = excl_c;
        int32_t ult_v = -1;
        for (uint32_t v = c_ini; v < c_fim; ++v) {
            if (uint16_t(row_logits[v] & mask_zero_res) == bits_res) {
                const double wt = peso_tok_res(v);
                if (wt > 0.0) {
                    ult_v = int32_t(v);
                    acc += wt;
                    if (acc > alvo_c) {
                        *s_tok_out = int32_t(v);
                        break;
                    }
                }
            }
        }
        if (*s_tok_out < 0 && ult_v >= 0) {
            *s_tok_out = ult_v;
        }
    }
    __syncthreads();
    const int32_t tok_ret = (*s_tok_out >= 0) ? *s_tok_out : tok_fallback;
    __syncthreads();
    return tok_ret;
}

// @llmdoc Fase 1 de `mk_dflash2_verificar_bloco_dev`: `Grid = B * T`, `Block = 1024` (1 WG por linha `(b, t)`).
//         Greedy: argmax vetorizado `uint4` idêntico ao `torch.argmax` sem histograma. Estocástico (`temp > 0`):
//         histograma duplo BF16 em LDS (`5.120` bins em `0xBA00..0xC3FF` + `0x3C00..0x45FF` via `union` com `lds.scan`,
//         `LDS <= 24 KiB` / `Occ >= 2`, 1 único `ds_add_u32` sem divergência, flush direto `uint4` sem atomic para
//         `hist_bf16_scratch`), detecção fail-loud NaN/+Inf, `top_k`/`min_p`/`top_p` em FP64 com prefix-max monotônico,
//         busca vetorizada `uint4` coalescida de `tok_bonus`/`v_limite_corte` e cálculo exato de `p_target`.
__global__ __launch_bounds__(1024, 1) void kernel_dflash2_verificar_bloco_fase1_bf16(
    const uint16_t* __restrict__ logits_alvo_bf16,
    const int32_t* __restrict__ ids_bloco_draft,
    const int32_t* __restrict__ cand_ids_draft,
    const float* __restrict__ temps_dev,
    const float* __restrict__ top_p_dev,
    const int32_t* __restrict__ top_k_dev,
    const float* __restrict__ min_p_dev,
    const int32_t* __restrict__ greedy_mask_dev,
    const float* __restrict__ uniforms_verif_dev,
    uint32_t* __restrict__ hist_bf16_scratch,
    float* __restrict__ aux_p_cand_scratch,
    int32_t* __restrict__ aux_tok_scratch,
    float* __restrict__ aux_p_draft_scratch,
    uint32_t T,
    uint32_t V,
    uint32_t K
) {
    alignas(16) __shared__ union {
        uint32_t hist[5120];
        double scan[1024];
    } lds;
    __shared__ double s_wave_f64[16];
    __shared__ uint32_t s_wave_c[2][16];
    __shared__ uint64_t s_u64[16];
    __shared__ uint32_t s_err_w[16];
    __shared__ uint32_t s_max_w[16];
    __shared__ uint32_t s_meta_u32[8];
    __shared__ double s_meta_f64[4];
    __shared__ int32_t s_tok_out;

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t b = row / T;
    const uint32_t t = row - b * T;

    // Inicialização explícita de `aux_tok_scratch[row, 0..3]` com `-1` na entrada do kernel.
    if (tid < 4u) {
        aux_tok_scratch[size_t(row) * 4u + size_t(tid)] = -1;
    }

    const uint16_t* row_logits = logits_alvo_bf16 + size_t(row) * size_t(V);
    const float temp_f = temps_dev[b];
    const bool greedy = (greedy_mask_dev[b] != 0) || (!isnan(temp_f) && temp_f <= 0.0f);

    if (greedy) {
        uint64_t best = 0ull;
        const bool alinhado_u4 = ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u);
        const uint32_t n_u4 = alinhado_u4 ? (V >> 3) : 0u;
        const uint4* ptr_u4 = reinterpret_cast<const uint4*>(row_logits);
        for (uint32_t vi = tid; vi < n_u4; vi += 1024u) {
            const uint4 blk = ptr_u4[vi];
            const uint32_t base_v = vi << 3;
            const uint32_t ws[4] = {blk.x, blk.y, blk.z, blk.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint64_t c0 = bf16_para_chave_greedy(uint16_t(ws[j]), base_v + 2u * j);
                if (c0 > best) best = c0;
                const uint64_t c1 = bf16_para_chave_greedy(uint16_t(ws[j] >> 16), base_v + 2u * j + 1u);
                if (c1 > best) best = c1;
            }
        }
        const uint32_t tail_ini = n_u4 << 3;
        for (uint32_t v = tail_ini + tid; v < V; v += 1024u) {
            const uint64_t c = bf16_para_chave_greedy(row_logits[v], v);
            if (c > best) best = c;
        }
        const uint64_t wbest = reduzir_max_u64_wave64(best);
        if (lane == 0u) s_u64[wave] = wbest;
        __syncthreads();
        if (wave == 0u) {
            const uint64_t wb = (lane < 16u) ? s_u64[lane] : 0ull;
            const uint64_t gbest = reduzir_max_u64_wave64(wb);
            if (lane == 0u) {
                aux_tok_scratch[size_t(row) * 4u + 0u] = int32_t(0xffffffffu - uint32_t(gbest));
                aux_tok_scratch[size_t(row) * 4u + 2u] = 0;
            }
        }
        return;
    }

    // Caminho estocástico (`temp > 0`): valida finitude de hiperparâmetros de amostragem.
    const float top_p_f = top_p_dev[b];
    const int32_t top_k_raw = top_k_dev[b];
    const float min_p_f = min_p_dev[b];
    if (!isfinite(temp_f) || !(temp_f > 0.0f) || !isfinite(top_p_f) || !isfinite(min_p_f)) {
        if (tid == 0u) {
            aux_tok_scratch[size_t(row) * 4u + 2u] = 1;
            aux_p_draft_scratch[row] = 0.0f;
        }
        if (tid < K) aux_p_cand_scratch[size_t(row) * size_t(K) + size_t(tid)] = 0.0f;
        return;
    }

    // 1) Passada 0: zera histograma duplo em LDS (`5.120` bins) e `hist_u4` global APENAS fora das 2 janelas LDS.
    #pragma unroll
    for (uint32_t i = 0u; i < 5u; ++i) {
        lds.hist[i * 1024u + tid] = 0u;
    }
    uint32_t* hist_row = hist_bf16_scratch + size_t(row) * 65536u;
    uint4* hist_u4 = reinterpret_cast<uint4*>(hist_row);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t q = i * 1024u + tid;
        if (!(((q - kOrdNegIniU4) < kTamJanelaU4) || ((q - kOrdPosIniU4) < kTamJanelaU4))) {
            hist_u4[q] = z4;
        }
    }
    __syncthreads();

    // 2) Passada 1: histograma duplo em LDS via cargas `uint4` (8 BF16/load) + NaN/+Inf + `max_ord`.
    uint32_t tem_nan_ou_pinf = 0u;
    uint32_t max_ord_loc = 0u;
    if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
        const uint32_t n_u4 = V >> 3;
        const uint4* __restrict__ ptr_u4 = reinterpret_cast<const uint4*>(row_logits);
        for (uint32_t vi = tid; vi < n_u4; vi += 1024u) {
            processar_u4_hist_lds_dflash2(ptr_u4[vi], lds.hist, hist_row, tem_nan_ou_pinf, max_ord_loc);
        }
        const uint32_t tail_v = (n_u4 << 3) + tid;
        if (tail_v < V) {
            acumular_ord_hist_lds_ou_l2_dflash2(
                row_logits[tail_v], lds.hist, hist_row, tem_nan_ou_pinf, max_ord_loc
            );
        }
    } else {
        for (uint32_t v = tid; v < V; v += 1024u) {
            acumular_ord_hist_lds_ou_l2_dflash2(
                row_logits[v], lds.hist, hist_row, tem_nan_ou_pinf, max_ord_loc
            );
        }
    }

    const uint64_t masc_err_w = __ballot(tem_nan_ou_pinf != 0u);
    const uint64_t max_w64 = reduzir_max_u64_wave64(uint64_t(max_ord_loc));
    if (lane == 0u) {
        s_err_w[wave] = (masc_err_w != 0ull) ? 1u : 0u;
        s_max_w[wave] = uint32_t(max_w64);
    }
    __syncthreads();

    // Flush direto `uint4` (sem atomic!) das duas janelas LDS -> `hist_row` global em paralelo com redução.
    if (tid < kTamJanelaU4) {
        const uint4* lds_hist_u4 = reinterpret_cast<const uint4*>(lds.hist);
        hist_u4[kOrdPosIniU4 + tid] = lds_hist_u4[tid];
        hist_u4[kOrdNegIniU4 + tid] = lds_hist_u4[kTamJanelaU4 + tid];
    }
    if (tid == 0u) {
        uint32_t err_tot = 0u;
        uint32_t max_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) {
            err_tot |= s_err_w[w];
            if (s_max_w[w] > max_tot) max_tot = s_max_w[w];
        }
        s_meta_u32[2] = err_tot;
        s_meta_u32[3] = max_tot;
    }
    __syncthreads();

    const uint32_t err_tot = s_meta_u32[2];
    const uint32_t max_ord = s_meta_u32[3];
    if (err_tot != 0u || max_ord < 0x0080u || max_ord >= 0xff80u) {
        if (tid == 0u) {
            aux_tok_scratch[size_t(row) * 4u + 2u] = 1;
            aux_p_draft_scratch[row] = 0.0f;
        }
        if (tid < K) aux_p_cand_scratch[size_t(row) * size_t(K) + size_t(tid)] = 0.0f;
        return;
    }

    // 3) `top_k` exato em ordem decrescente de `ord` (`ord_hi..ord_lo`, 64 baldes/thread) + `ord_minp` exato.
    const uint32_t r_ini = tid * 64u;
    const uint32_t ord_hi = 65535u - r_ini;
    const uint32_t ord_lo = ord_hi - 63u;
    uint32_t blk_cnt = 0u;
    if (ord_hi >= 0x0080u && ord_lo <= max_ord) {
        #pragma unroll 1
        for (uint32_t off = 0u; off < 64u; ++off) {
            const uint32_t ord = ord_hi - off;
            if (ord <= max_ord && ord >= 0x0080u) {
                blk_cnt += hist_row[ord];
            }
        }
    }
    uint32_t excl_cnt = 0u;
    uint32_t incl_cnt = 0u;
    uint32_t n_fin_tot = 0u;
    scan_u32_dpp_1024(blk_cnt, s_wave_c[0], tid, excl_cnt, incl_cnt, n_fin_tot);

    const uint32_t top_k_ef = (top_k_raw > 0 && uint32_t(top_k_raw) < n_fin_tot) ? uint32_t(top_k_raw) : 0u;
    if (tid == 0u) {
        const double x_max0 = double(ord_amostragem_para_f32(max_ord));
        const double inv_t0 = 1.0 / double(temp_f);
        const double mp0 = (min_p_f > 0.0f) ? double(min_p_f) : 0.0;
        uint32_t ord_mp = 0x0080u;
        if (mp0 >= 1.0) {
            ord_mp = max_ord;
        } else if (mp0 > 0.0) {
            uint32_t lo = 0x0080u;
            uint32_t hi = max_ord;
            #pragma unroll 1
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                const double we = exp((double(ord_amostragem_para_f32(mid)) - x_max0) * inv_t0);
                if (we >= mp0) {
                    hi = mid;
                } else {
                    lo = mid + 1u;
                }
            }
            ord_mp = lo;
        }
        s_meta_u32[0] = ord_mp;       // ord_minp exato
        s_meta_u32[4] = 0x0080u;      // ord_topk
        s_meta_u32[5] = 0xffffffffu;  // keep_topk
    }
    __syncthreads();

    if (top_k_ef > 0u && excl_cnt < top_k_ef && top_k_ef <= incl_cnt) {
        uint32_t acc = excl_cnt;
        #pragma unroll 1
        for (uint32_t off = 0u; off < 64u; ++off) {
            const uint32_t ord = ord_hi - off;
            const uint32_t c = (ord <= max_ord && ord >= 0x0080u) ? hist_row[ord] : 0u;
            if (c > 0u) {
                if (acc + c >= top_k_ef) {
                    s_meta_u32[4] = ord;
                    s_meta_u32[5] = top_k_ef - acc;
                    break;
                }
                acc += c;
            }
        }
    }
    __syncthreads();

    const uint32_t ord_minp = s_meta_u32[0];
    const uint32_t ord_topk = s_meta_u32[4];
    const uint32_t keep_topk = s_meta_u32[5];
    const uint32_t ord_lo_pre = (ord_topk > ord_minp) ? ord_topk : ord_minp;
    const double x_max = double(ord_amostragem_para_f32(max_ord));
    const double inv_temp = 1.0 / double(temp_f);
    const double top_p_ef = fmin(fmax(double(top_p_f), 0.0), 1.0);

    // 4) Softmax FP64 sobre baldes sobreviventes a `top_k` + `min_p` (`ord in [ord_lo_pre..max_ord]`).
    double blk_w = 0.0;
    uint32_t min_ord_loc = 0x10000u;
    if (ord_hi >= ord_lo_pre && ord_lo <= max_ord) {
        #pragma unroll 1
        for (uint32_t off = 0u; off < 64u; ++off) {
            const uint32_t ord = ord_hi - off;
            const uint32_t cnt_raw = (ord <= max_ord && ord >= ord_lo_pre) ? hist_row[ord] : 0u;
            if (cnt_raw > 0u) {
                const uint32_t c_eff = (ord == ord_topk && keep_topk < cnt_raw) ? keep_topk : cnt_raw;
                const double we = exp((double(ord_amostragem_para_f32(ord)) - x_max) * inv_temp);
                blk_w += double(c_eff) * we;
                min_ord_loc = ord;
            }
        }
    }

    double excl_w = 0.0;
    double incl_w = 0.0;
    double Z_pre = 0.0;
    scan_f64_monotonico_1024(blk_w, lds.scan, s_wave_f64, tid, excl_w, incl_w, Z_pre);

    // Encontra menor `ord` sobrevivente pré-`top_p` (caso `top_p == 1.0`).
    const uint64_t inv_min_ord = (min_ord_loc <= 0xffffu) ? uint64_t(0xffffu - min_ord_loc + 1u) : 0ull;
    const uint64_t max_inv_w = reduzir_max_u64_wave64(inv_min_ord);
    if (lane == 0u) s_u64[wave] = max_inv_w;
    __syncthreads();
    if (wave == 0u) {
        const uint64_t wb = (lane < 16u) ? s_u64[lane] : 0ull;
        const uint64_t gmax_inv = reduzir_max_u64_wave64(wb);
        if (lane == 0u) {
            const uint32_t ord_min_pre = (gmax_inv > 0ull) ? uint32_t(0xffffu - uint32_t(gmax_inv - 1ull)) : max_ord;
            const uint32_t cnt_min = hist_row[ord_min_pre];
            s_meta_u32[6] = ord_min_pre;
            s_meta_u32[7] = (ord_min_pre == ord_topk && keep_topk < cnt_min) ? keep_topk : cnt_min;
            s_meta_f64[1] = Z_pre;
        }
    }
    __syncthreads();

    // 5) Corte `top_p` exato em FP64 (`cumsum - p < top_p`, preservando ao menos 1 token em `max_ord`).
    if (top_p_ef < 1.0) {
        if (top_p_ef <= 0.0) {
            if (tid == 0u) {
                s_meta_u32[6] = max_ord;
                s_meta_u32[7] = 1u;
                s_meta_f64[1] = 1.0;
            }
        } else {
            const double alvo_topp = top_p_ef * Z_pre;
            if (excl_w < alvo_topp && alvo_topp <= incl_w) {
                double acc = excl_w;
                #pragma unroll 1
                for (uint32_t off = 0u; off < 64u; ++off) {
                    const uint32_t ord = ord_hi - off;
                    const uint32_t cnt_raw = (ord <= max_ord && ord >= ord_lo_pre) ? hist_row[ord] : 0u;
                    if (cnt_raw > 0u) {
                        const uint32_t c_eff = (ord == ord_topk && keep_topk < cnt_raw) ? keep_topk : cnt_raw;
                        const double we = exp((double(ord_amostragem_para_f32(ord)) - x_max) * inv_temp);
                        const double wb = double(c_eff) * we;
                        if (acc + wb >= alvo_topp) {
                            uint32_t k_bin = (we > 0.0) ? uint32_t(ceil((alvo_topp - acc) / we)) : c_eff;
                            if (k_bin > c_eff) k_bin = c_eff;
                            while (k_bin > 0u && acc + double(k_bin - 1u) * we >= alvo_topp) --k_bin;
                            while (k_bin < c_eff && acc + double(k_bin) * we < alvo_topp) ++k_bin;
                            if (k_bin == 0u) k_bin = 1u;
                            s_meta_u32[6] = ord;
                            s_meta_u32[7] = k_bin;
                            s_meta_f64[1] = acc + double(k_bin) * we;
                            break;
                        }
                        acc += wb;
                    }
                }
            }
        }
        __syncthreads();
    }

    const uint32_t ord_corte = s_meta_u32[6];
    const uint32_t keep_corte = s_meta_u32[7];
    const double W_tot = fmax(s_meta_f64[1], 1.0);
    const double inv_W_tot = 1.0 / W_tot;

    // 6) Determina bin e rank de `tok_bonus` usando `lds.scan` (monotônico preservado em LDS!).
    const double u_sample = clamp_uniforme_f64(uniforms_verif_dev[size_t(b) * size_t(2u * T) + size_t(T - 1u + t)]);
    const double alvo_b = u_sample * W_tot;
    const double eff_incl = fmin(lds.scan[tid], W_tot);
    const double eff_excl = (tid > 0u) ? fmin(lds.scan[tid - 1u], W_tot) : 0.0;
    if (tid == 0u) {
        s_meta_u32[0] = max_ord;
        s_meta_u32[1] = 0u;
    }
    __syncthreads();

    if (eff_excl <= alvo_b && alvo_b < eff_incl) {
        double acc = eff_excl;
        uint32_t ult_ord = max_ord;
        uint32_t ult_rank = 0u;
        bool achou = false;
        #pragma unroll 1
        for (uint32_t off = 0u; off < 64u; ++off) {
            const uint32_t ord = ord_hi - off;
            const uint32_t cnt_raw = (ord <= max_ord && ord >= ord_corte) ? hist_row[ord] : 0u;
            if (cnt_raw > 0u) {
                const uint32_t c_eff = (ord == ord_corte && keep_corte < cnt_raw) ? keep_corte : cnt_raw;
                const double we = exp((double(ord_amostragem_para_f32(ord)) - x_max) * inv_temp);
                const double wb = double(c_eff) * we;
                if (wb > 0.0) {
                    ult_ord = ord;
                    ult_rank = c_eff - 1u;
                    if (acc + wb > alvo_b) {
                        uint32_t rk = (we > 0.0) ? uint32_t(floor((alvo_b - acc) / we)) : 0u;
                        if (rk >= c_eff) rk = c_eff - 1u;
                        s_meta_u32[0] = ord;
                        s_meta_u32[1] = rk;
                        achou = true;
                        break;
                    }
                    acc += wb;
                }
            }
        }
        if (!achou) {
            s_meta_u32[0] = ult_ord;
            s_meta_u32[1] = ult_rank;
        }
    }
    __syncthreads();

    // 7) Busca vetorizada `uint4` coalescida (`tok_bonus` + opcional `v_limite_corte`, 1 instância com laço 1..2)!
    const bool precisa_vlim = (keep_corte < hist_row[ord_corte]);
    const uint32_t n_passos_loc = precisa_vlim ? 2u : 1u;
    int32_t tok_bonus = 0;
    uint32_t v_limite_corte = V;
    #pragma unroll 1
    for (uint32_t passo = 0u; passo < n_passos_loc; ++passo) {
        const uint32_t ord_q = (passo == 0u) ? s_meta_u32[0] : ord_corte;
        const uint32_t rank_q = (passo == 0u) ? s_meta_u32[1] : (keep_corte - 1u);
        const int32_t tok_res_q = localizar_token_no_bin_1024(
            row_logits, V, ord_q, rank_q, s_wave_c, s_u64, &s_tok_out, tid
        );
        if (passo == 0u) {
            tok_bonus = tok_res_q;
        } else {
            v_limite_corte = uint32_t(tok_res_q);
        }
    }

    if (tid == 0u) {
        aux_tok_scratch[size_t(row) * 4u + 0u] = tok_bonus;
        aux_tok_scratch[size_t(row) * 4u + 2u] = 0;
        aux_tok_scratch[size_t(row) * 4u + 3u] = int32_t((max_ord << 16) | (ord_corte & 0xffffu));
        // Preserva `W_tot` IEEE-754 FP64 bit-exato nos slots não-finitos `hist_row[1..2]` (`ord < 0x0080u`) para Fase 3 (A1, 0-ULP).
        const uint64_t w_tot_bits = __builtin_bit_cast(uint64_t, W_tot);
        hist_row[1u] = uint32_t(w_tot_bits & 0xffffffffull);
        hist_row[2u] = uint32_t(w_tot_bits >> 32u);
    }

    if (t + 1u < T) {
        const size_t pos_draft = size_t(b) * size_t(T - 1u) + size_t(t);
        const int32_t* cids_pos = cand_ids_draft + pos_draft * size_t(K);

        auto avaliar_p_tok = [&](int32_t tok) -> float {
            if (tok < 0 || uint32_t(tok) >= V) return 0.0f;
            uint32_t dummy_e = 0u;
            const uint32_t ord = uint32_t(bf16_para_ord_amostragem(row_logits[tok], dummy_e));
            if (ord < ord_corte) return 0.0f;
            if (ord == ord_corte && uint32_t(tok) > v_limite_corte) return 0.0f;
            const double we = exp((double(ord_amostragem_para_f32(ord)) - x_max) * inv_temp);
            return float(we * inv_W_tot);
        };

        if (tid < K) {
            aux_p_cand_scratch[size_t(row) * size_t(K) + size_t(tid)] = avaliar_p_tok(cids_pos[tid]);
        }
        if (tid == 0u) {
            const int32_t d_tok = ids_bloco_draft[size_t(b) * size_t(T) + size_t(t + 1u)];
            aux_p_draft_scratch[row] = avaliar_p_tok(d_tok);
            aux_tok_scratch[size_t(row) * 4u + 1u] = int32_t(keep_corte);
        }
    }
}

// @llmdoc Fase 2 de `mk_dflash2_verificar_bloco_dev`: `Grid = 1`, `Block = 64` (`< 5 µs`, `0-ULP` FP64 bit-exato).
//         Pré-carrega cooperativamente em LDS pelas 64 lanes os vetores da janela `b_base..b_base+3` (`~10 KiB` LDS,
//         `Occ = 4`, `0 ds_bpermute`), pré-computa em paralelo (`4 × 16` sub-lanes) a deduplicação e soma `q_sum` de
//         candidatos (`O(K^2) -> O(K)` em LDS preservando a ordem ascendente exata `j = k..K-1` e `k = 0..K-1` em FP64),
//         executa Greedy, Leviathan (`modo_verif=0`) ou Block Verification Sun et al. Alg. 2 (`modo_verif=1`),
//         trata fail-loud de NaN/+Inf em vagas `temp > 0` e atualiza posições para o próximo passo DFlash2.
__global__ __launch_bounds__(64, 1) void kernel_dflash2_verificar_bloco_fase2(
    const int32_t* __restrict__ ids_bloco_draft,
    const int32_t* __restrict__ cand_ids_draft,
    const float* __restrict__ q_probs_draft,
    const float* __restrict__ temps_dev,
    const int32_t* __restrict__ greedy_mask_dev,
    const float* __restrict__ uniforms_verif_dev,
    const int32_t* __restrict__ pos_bloco_atual_dev,
    const float* __restrict__ aux_p_cand_scratch,
    const int32_t* __restrict__ aux_tok_scratch,
    float* __restrict__ aux_p_draft_scratch,
    int32_t* __restrict__ tokens_aceitos_out,
    int32_t* __restrict__ num_aceitos_out,
    int32_t* __restrict__ ids_ancora_prox_out,
    int32_t* __restrict__ pos_ctx_prox_out,
    int32_t* __restrict__ pos_bloco_prox_out,
    int32_t* __restrict__ n_acc_prox_out,
    int32_t* __restrict__ erro_out,
    uint32_t B,
    uint32_t T,
    uint32_t K,
    uint32_t modo_verif
) {
    constexpr uint32_t kChunkB = 4u;
    __shared__ int32_t s_ids_bloco[kChunkB][kDFlash2MaxT];
    __shared__ int32_t s_cand_ids[kChunkB][kDFlash2MaxT - 1][kDFlash2SeletorTopK];
    __shared__ float s_q_probs[kChunkB][kDFlash2MaxT - 1][kDFlash2SeletorTopK];
    __shared__ float s_p_cand[kChunkB][kDFlash2MaxT - 1][kDFlash2SeletorTopK];
    __shared__ float s_p_draft[kChunkB][kDFlash2MaxT];
    __shared__ int32_t s_tok_scratch[kChunkB][kDFlash2MaxT][4];
    __shared__ float s_uniforms[kChunkB][2 * kDFlash2MaxT];
    __shared__ double s_q_unique[kChunkB][kDFlash2MaxT - 1][kDFlash2SeletorTopK];
    __shared__ float s_temps[kChunkB];
    __shared__ int32_t s_greedy[kChunkB];
    __shared__ int32_t s_pos_atual[kChunkB];

    const uint32_t lane = threadIdx.x;
    const uint32_t sub = lane >> 4;   // 0..3 (1 sub-grupo de 16 lanes por vaga do chunk)
    const uint32_t kl = lane & 15u;   // 0..15 (1 lane por candidato k < K)
    const uint32_t gamma = T - 1u;
    const bool tem_pos = (pos_bloco_atual_dev != nullptr);
    uint32_t slot_erro = 0u;

    for (uint32_t b_base = 0u; b_base < B; b_base += kChunkB) {
        const uint32_t b_chunk = ((B - b_base) < kChunkB) ? (B - b_base) : kChunkB;
        const uint32_t n_bt = b_chunk * T;
        const uint32_t n_bt4 = n_bt * 4u;
        const uint32_t n_b2t = b_chunk * 2u * T;
        const uint32_t gk = gamma * K;
        const uint32_t n_bgk = b_chunk * gk;

        if (lane < b_chunk) {
            const uint32_t b_glob = b_base + lane;
            s_temps[lane] = temps_dev[b_glob];
            s_greedy[lane] = greedy_mask_dev[b_glob];
            s_pos_atual[lane] = tem_pos ? pos_bloco_atual_dev[b_glob] : 0;
        }
        if (lane < n_bt) {
            const uint32_t sb = lane / T;
            const uint32_t t = lane - sb * T;
            const size_t idx_glob = size_t(b_base) * size_t(T) + size_t(lane);
            s_ids_bloco[sb][t] = ids_bloco_draft[idx_glob];
            s_p_draft[sb][t] = aux_p_draft_scratch[idx_glob];
        }
        if (lane < n_b2t) {
            const uint32_t two_t = 2u * T;
            const uint32_t sb = lane / two_t;
            const uint32_t u = lane - sb * two_t;
            s_uniforms[sb][u] = uniforms_verif_dev[size_t(b_base) * size_t(two_t) + size_t(lane)];
        }
        for (uint32_t idx = lane; idx < n_bt4; idx += 64u) {
            const uint32_t c = idx & 3u;
            const uint32_t r = idx >> 2;
            const uint32_t sb = r / T;
            const uint32_t t = r - sb * T;
            s_tok_scratch[sb][t][c] = aux_tok_scratch[size_t(b_base) * size_t(T * 4u) + size_t(idx)];
        }
        const size_t base_bgk = size_t(b_base) * size_t(gk);
        for (uint32_t idx = lane; idx < n_bgk; idx += 64u) {
            const uint32_t sb = idx / gk;
            const uint32_t rem = idx - sb * gk;
            const uint32_t g = rem / K;
            const uint32_t k = rem - g * K;
            s_cand_ids[sb][g][k] = cand_ids_draft[base_bgk + size_t(idx)];
            s_q_probs[sb][g][k] = q_probs_draft[base_bgk + size_t(idx)];
            s_p_cand[sb][g][k] = aux_p_cand_scratch[(size_t(b_base + sb) * size_t(T) + size_t(g)) * size_t(K) + size_t(k)];
        }
        __syncthreads();

        if (modo_verif != 0u) {
            if (sub < b_chunk && kl < K) {
                for (uint32_t g = 1u; g < gamma; ++g) {
                    const int32_t cid = s_cand_ids[sub][g][kl];
                    bool duplicado = false;
                    for (uint32_t j = 0u; j < kl; ++j) {
                        if (s_cand_ids[sub][g][j] == cid) {
                            duplicado = true;
                            break;
                        }
                    }
                    if (duplicado) {
                        s_q_unique[sub][g][kl] = -1.0;
                    } else {
                        double q_sum = 0.0;
                        for (uint32_t j = kl; j < K; ++j) {
                            if (s_cand_ids[sub][g][j] == cid) {
                                const float qf = s_q_probs[sub][g][j];
                                if (qf > 0.0f) q_sum += double(qf);
                            }
                        }
                        s_q_unique[sub][g][kl] = q_sum;
                    }
                }
            }
            __syncthreads();
        }

        if (lane < b_chunk) {
            const uint32_t sb = lane;
            const uint32_t b = b_base + sb;
            const int32_t pos_atual = s_pos_atual[sb];
            const float temp_f = s_temps[sb];
            const bool greedy = (s_greedy[sb] != 0) || (!isnan(temp_f) && temp_f <= 0.0f);
            int32_t* out_toks = tokens_aceitos_out + size_t(b) * size_t(T);

            if (greedy) {
                uint32_t tau = 0u;
                for (uint32_t t = 0u; t < gamma; ++t) {
                    const int32_t argm = s_tok_scratch[sb][t][0];
                    const int32_t d_t = s_ids_bloco[sb][t + 1u];
                    if (argm == d_t) {
                        out_toks[t] = d_t;
                        tau = t + 1u;
                    } else {
                        break;
                    }
                }
                const int32_t tok_final = s_tok_scratch[sb][tau][0];
                out_toks[tau] = tok_final;
                for (uint32_t t = tau + 1u; t < T; ++t) out_toks[t] = -1;
                const int32_t n_acc = int32_t(tau + 1u);
                num_aceitos_out[b] = n_acc;
                ids_ancora_prox_out[b] = tok_final;
                aux_p_draft_scratch[size_t(b) * size_t(T) + size_t(gamma)] = -1.0f;
                if (tem_pos) {
                    pos_ctx_prox_out[b] = pos_atual;
                    pos_bloco_prox_out[b] = pos_atual + n_acc;
                    n_acc_prox_out[b] = n_acc;
                }
            } else {
                uint32_t tem_erro_seq = 0u;
                for (uint32_t t = 0u; t < T; ++t) {
                    if (s_tok_scratch[sb][t][2] != 0) {
                        tem_erro_seq = 1u;
                        break;
                    }
                }

                if (tem_erro_seq != 0u) {
                    slot_erro = 1u;
                    for (uint32_t t = 0u; t < T; ++t) out_toks[t] = -1;
                    num_aceitos_out[b] = 0;
                    ids_ancora_prox_out[b] = -1;
                    aux_p_draft_scratch[size_t(b) * size_t(T) + size_t(gamma)] = -1.0f;
                    if (tem_pos) {
                        pos_ctx_prox_out[b] = pos_atual;
                        pos_bloco_prox_out[b] = pos_atual;
                        n_acc_prox_out[b] = 0;
                    }
                } else if (modo_verif == 0u) {
                    // Leviathan et al. (2023) `δ = 0`: em rejeição (`tau < gamma`), sinaliza `escala = 1.0f` para Fase 3.
                    uint32_t tau = 0u;
                    for (uint32_t t = 0u; t < gamma; ++t) {
                        const int32_t d_t = s_ids_bloco[sb][t + 1u];
                        const double p_d = double(s_p_draft[sb][t]);
                        double q_d = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            if (s_cand_ids[sb][t][k] == d_t) {
                                const float qf = s_q_probs[sb][t][k];
                                if (qf > 0.0f) q_d += double(qf);
                            }
                        }
                        const double u_t = clamp_uniforme_f64(s_uniforms[sb][t]);
                        const bool aceito = (q_d > 0.0) ? (u_t * q_d < p_d) : (p_d > 0.0);
                        if (aceito) {
                            out_toks[t] = d_t;
                            tau = t + 1u;
                        } else {
                            break;
                        }
                    }
                    const int32_t tok_bonus_tau = s_tok_scratch[sb][tau][0];
                    out_toks[tau] = tok_bonus_tau;
                    for (uint32_t t = tau + 1u; t < T; ++t) out_toks[t] = -1;
                    const int32_t n_acc = int32_t(tau + 1u);
                    num_aceitos_out[b] = n_acc;
                    ids_ancora_prox_out[b] = tok_bonus_tau;
                    aux_p_draft_scratch[size_t(b) * size_t(T) + size_t(gamma)] = (tau == gamma) ? -1.0f : 1.0f;
                    if (tem_pos) {
                        pos_ctx_prox_out[b] = pos_atual;
                        pos_bloco_prox_out[b] = pos_atual + n_acc;
                        n_acc_prox_out[b] = n_acc;
                    }
                } else {
                    // Block Verification Sun et al. (2024) Algoritmo 2 `δ = 0` exato em FP64.
                    uint32_t tau = 0u;
                    double rho_prev = 1.0;
                    double rho_tau = 1.0;
                    for (uint32_t i = 1u; i <= gamma; ++i) {
                        const uint32_t g_prev = i - 1u;
                        const int32_t d_prev = s_ids_bloco[sb][i];
                        const double p_val = double(s_p_draft[sb][g_prev]);
                        double q_val = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            if (s_cand_ids[sb][g_prev][k] == d_prev) {
                                const float qf = s_q_probs[sb][g_prev][k];
                                if (qf > 0.0f) q_val += double(qf);
                            }
                        }
                        const double rho_i = (q_val > 0.0)
                            ? fmin(rho_prev * (p_val / q_val), 1.0)
                            : ((rho_prev * p_val > 0.0) ? 1.0 : 0.0);

                        double h_i = rho_i;
                        if (i < gamma) {
                            double overlap = 0.0;
                            for (uint32_t k = 0u; k < K; ++k) {
                                const double q_sum = s_q_unique[sb][i][k];
                                if (q_sum < 0.0) continue;
                                const double p_c = double(s_p_cand[sb][i][k]);
                                overlap += fmin(rho_i * p_c, q_sum);
                            }
                            const double s_i = fmax(rho_i - overlap, 0.0);
                            const double denom = s_i + (1.0 - rho_i);
                            h_i = (denom > 0.0) ? (s_i / denom) : 0.0;
                        }

                        const double eta_i = clamp_uniforme_f64(s_uniforms[sb][g_prev]);
                        if (eta_i < h_i) {
                            tau = i;
                            rho_tau = rho_i;
                        }
                        rho_prev = rho_i;
                    }

                    for (uint32_t t = 0u; t < tau; ++t) {
                        out_toks[t] = s_ids_bloco[sb][t + 1u];
                    }
                    for (uint32_t t = tau + 1u; t < T; ++t) out_toks[t] = -1;
                    const int32_t n_acc = int32_t(tau + 1u);
                    num_aceitos_out[b] = n_acc;
                    if (tem_pos) {
                        pos_ctx_prox_out[b] = pos_atual;
                        pos_bloco_prox_out[b] = pos_atual + n_acc;
                        n_acc_prox_out[b] = n_acc;
                    }

                    if (tau == gamma) {
                        const int32_t tok_bonus = s_tok_scratch[sb][gamma][0];
                        out_toks[tau] = tok_bonus;
                        ids_ancora_prox_out[b] = tok_bonus;
                        aux_p_draft_scratch[size_t(b) * size_t(T) + size_t(gamma)] = -1.0f;
                    } else {
                        // Sinaliza `rho_tau >= 0` para a Fase 3 (`Grid = B`) amostrar `norm(max(0, rho_tau * p - q))`.
                        const int32_t tok_tau = s_tok_scratch[sb][tau][0];
                        out_toks[tau] = tok_tau;
                        ids_ancora_prox_out[b] = tok_tau;
                        aux_p_draft_scratch[size_t(b) * size_t(T) + size_t(gamma)] = float(rho_tau);
                    }
                }
            }
        }

        if (b_base + kChunkB < B) {
            __syncthreads();
        }
    }

    const uint64_t masc_erro = __ballot(slot_erro != 0u);
    if (lane == 0u) {
        *erro_out = (masc_erro != 0ull) ? 1 : 0;
    }
}

// @llmdoc Fase 3 ultra-leve (`Grid = B`, `Block = 1024`, só `1..8` WGs) para `modo_verif == 1` (Block Verification):
//         amostra o único token residual `norm(max(0, rho_tau * p_target - q_tau))` na posição vencedora `tau < T - 1`
//         reaproveitando `hist_bf16_scratch[b*T + tau]` ainda quente na L2 (`~20 µs`, `δ = 0` exato).
__global__ __launch_bounds__(1024, 1) void kernel_dflash2_verificar_bloco_fase3_residuo_bf16(
    const uint16_t* __restrict__ logits_alvo_bf16,
    const int32_t* __restrict__ cand_ids_draft,
    const float* __restrict__ q_probs_draft,
    const float* __restrict__ temps_dev,
    const float* __restrict__ min_p_dev,
    const float* __restrict__ uniforms_verif_dev,
    const uint32_t* __restrict__ hist_bf16_scratch,
    const int32_t* __restrict__ aux_tok_scratch,
    const float* __restrict__ aux_p_draft_scratch,
    const int32_t* __restrict__ num_aceitos_out,
    int32_t* __restrict__ tokens_aceitos_out,
    int32_t* __restrict__ ids_ancora_prox_out,
    uint32_t T,
    uint32_t V,
    uint32_t K
) {
    __shared__ double s_scan[1024];
    __shared__ double s_wave_f64[16];
    __shared__ uint32_t s_wave_c[2][16];
    __shared__ uint64_t s_u64[16];
    __shared__ int32_t s_cid[16];
    __shared__ uint32_t s_cord[16];
    __shared__ double s_cq[16];
    __shared__ uint32_t s_meta_u32[4];
    __shared__ double s_meta_f64[2];
    __shared__ int32_t s_tok_out;

    const uint32_t b = blockIdx.x;
    const uint32_t gamma = T - 1u;
    const float rho_f = aux_p_draft_scratch[size_t(b) * size_t(T) + size_t(gamma)];
    if (rho_f < 0.0f) return;

    const int32_t n_acc = num_aceitos_out[b];
    if (n_acc <= 0 || uint32_t(n_acc) > gamma) return;
    const uint32_t tau = uint32_t(n_acc - 1);
    const uint32_t row = b * T + tau;
    const uint32_t tid = threadIdx.x;

    const int32_t tok_fallback = aux_tok_scratch[size_t(row) * 4u + 0u];
    const uint32_t keep_corte = uint32_t(aux_tok_scratch[size_t(row) * 4u + 1u]);
    const uint32_t packed_ord = uint32_t(aux_tok_scratch[size_t(row) * 4u + 3u]);
    const uint32_t max_ord = packed_ord >> 16;
    const uint32_t ord_corte = packed_ord & 0xffffu;

    const uint16_t* row_logits = logits_alvo_bf16 + size_t(row) * size_t(V);
    const uint32_t* hist_row = hist_bf16_scratch + size_t(row) * 65536u;
    const double x_max = double(ord_amostragem_para_f32(max_ord));
    const double inv_temp = 1.0 / double(temps_dev[b]);
    (void)min_p_dev;

    // Reaproveita `W_tot` IEEE-754 FP64 bit-idêntico ao calculado pela Fase 1 (`0-ULP`, δ = 0 estrito, A1).
    const uint64_t w_tot_bits = uint64_t(hist_row[1u]) | (uint64_t(hist_row[2u]) << 32u);
    const double W_tot = fmax(__builtin_bit_cast(double, w_tot_bits), 1.0);
    const double inv_W_tot = 1.0 / W_tot;

    uint32_t v_limite_corte = V;
    if (keep_corte < hist_row[ord_corte]) {
        const int32_t vl = localizar_token_no_bin_1024(
            row_logits, V, ord_corte, keep_corte - 1u, s_wave_c, s_u64, &s_tok_out, tid
        );
        v_limite_corte = uint32_t(vl);
    }

    const size_t pos_d = size_t(b) * size_t(gamma) + size_t(tau);
    const double u_sample = clamp_uniforme_f64(
        uniforms_verif_dev[size_t(b) * size_t(2u * T) + size_t(gamma + tau)]
    );
    const int32_t tok_res = amostrar_residuo_exato_1024(
        row_logits, hist_row,
        cand_ids_draft + pos_d * size_t(K),
        q_probs_draft + pos_d * size_t(K),
        V, K, max_ord, ord_corte, keep_corte, v_limite_corte,
        x_max, inv_temp, inv_W_tot, double(rho_f), u_sample, tok_fallback,
        s_scan, s_wave_f64, s_u64, s_cid, s_cord, s_cq, s_meta_u32, s_meta_f64, &s_tok_out, tid
    );

    if (tid == 0u) {
        tokens_aceitos_out[size_t(b) * size_t(T) + size_t(tau)] = tok_res;
        ids_ancora_prox_out[b] = tok_res;
    }
}

// =================================================================================================
// 12. Aceleração Ciclo 7D (ABI v4): Verificador Greedy 1-CTA e Empacotamento D2H (5 -> 1 copyBuffer)
// =================================================================================================

// @llmdoc Verificador greedy 1-CTA (`Grid=1, Block=64`, `< 5 µs`): consome `alvos_argmax_dev [B, T]` produzido por
//         `lm_head_poda2` do target (0 leitura de logits BF16), com paridade 100% bit-exata ao ramo greedy de
//         `kernel_dflash2_verificar_bloco_fase2` e fail-loud em IDs fora de `[0, V)`.
__global__ __launch_bounds__(64, 1) void kernel_dflash2_verificar_greedy_dev(
    const int32_t* __restrict__ alvos_argmax_dev,
    const int32_t* __restrict__ ids_bloco_draft,
    const int32_t* __restrict__ pos_bloco_atual_dev,
    int32_t* __restrict__ tokens_aceitos_out,
    int32_t* __restrict__ num_aceitos_out,
    int32_t* __restrict__ ids_ancora_prox_out,
    int32_t* __restrict__ pos_ctx_prox_out,
    int32_t* __restrict__ pos_bloco_prox_out,
    int32_t* __restrict__ n_acc_prox_out,
    int32_t* __restrict__ erro_out,
    uint32_t B,
    uint32_t T,
    uint32_t V
) {
    const uint32_t lane = threadIdx.x;
    uint32_t slot_erro = 0u;

    if (lane < B) {
        const uint32_t b = lane;
        const uint32_t gamma = T - 1u;
        const bool tem_pos = (pos_bloco_atual_dev != nullptr);
        const int32_t pos_atual = tem_pos ? pos_bloco_atual_dev[b] : 0;
        const size_t base_bt = size_t(b) * size_t(T);
        int32_t* out_toks = tokens_aceitos_out + base_bt;

        bool invalido = false;
        for (uint32_t t = 0u; t < T; ++t) {
            const int32_t id_t = alvos_argmax_dev[base_bt + size_t(t)];
            if (id_t < 0 || uint32_t(id_t) >= V) {
                invalido = true;
                break;
            }
        }

        if (invalido) {
            slot_erro = 1u;
            for (uint32_t t = 0u; t < T; ++t) out_toks[t] = -1;
            num_aceitos_out[b] = 0;
            ids_ancora_prox_out[b] = -1;
            if (tem_pos) {
                pos_ctx_prox_out[b] = pos_atual;
                pos_bloco_prox_out[b] = pos_atual;
                n_acc_prox_out[b] = 0;
            }
        } else {
            uint32_t tau = 0u;
            for (uint32_t t = 0u; t < gamma; ++t) {
                const int32_t argm = alvos_argmax_dev[base_bt + size_t(t)];
                const int32_t d_t = ids_bloco_draft[base_bt + size_t(t + 1u)];
                if (argm == d_t) {
                    out_toks[t] = d_t;
                    tau = t + 1u;
                } else {
                    break;
                }
            }
            const int32_t tok_final = alvos_argmax_dev[base_bt + size_t(tau)];
            out_toks[tau] = tok_final;
            for (uint32_t t = tau + 1u; t < T; ++t) out_toks[t] = -1;
            const int32_t n_acc = int32_t(tau + 1u);
            num_aceitos_out[b] = n_acc;
            ids_ancora_prox_out[b] = tok_final;
            if (tem_pos) {
                pos_ctx_prox_out[b] = pos_atual;
                pos_bloco_prox_out[b] = pos_atual + n_acc;
                n_acc_prox_out[b] = n_acc;
            }
        }
    }

    const uint64_t masc_erro = __ballot(slot_erro != 0u);
    if (lane == 0u) {
        *erro_out = (masc_erro != 0ull) ? 1 : 0;
    }
}

// @llmdoc Empacota as 5 saídas D2H do Mega-Grafo DFlash2 em 1 buffer contíguo `int32 [2*B*T + B + 2]`
//         (`Grid=1, Block=256`, `< 4 µs`), substituindo 5 dispatches `__amd_rocclr_copyBuffer` D2H por 1 único!
__global__ __launch_bounds__(256, 1) void kernel_dflash2_empacotar_d2h_dev(
    const int32_t* __restrict__ tokens_aceitos,
    const int32_t* __restrict__ num_aceitos,
    const int32_t* __restrict__ erro_verif,
    const int32_t* __restrict__ ids_bloco_out,
    const int32_t* __restrict__ erro_topk,
    int32_t* __restrict__ pacote_out,
    uint32_t B,
    uint32_t T
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n_bt = B * T;
    if (tid < n_bt) {
        pacote_out[tid] = tokens_aceitos[tid];
        pacote_out[n_bt + tid] = ids_bloco_out[tid];
    }
    if (tid < B) {
        pacote_out[2u * n_bt + tid] = num_aceitos[tid];
    }
    if (tid == 0u) {
        pacote_out[2u * n_bt + B] = erro_verif[0];
        pacote_out[2u * n_bt + B + 1u] = erro_topk[0];
    }
}

// =================================================================================================
// (p) CABECA-PODA (`poda2` INT8 exata Top-16, `1 <= M <= 16`, `K=2560` Flash-Next e `K=2048` Qwen4)
// =================================================================================================

constexpr uint32_t kPoda2FnK = 2560u;
constexpr uint32_t kPoda2FnBytesTile = 16u * kPoda2FnK;      // 40.960 B empacotados por tile de 16 linhas
constexpr uint32_t kPoda2FnJanelas = kPoda2FnK / 128u;       // 20 janelas de K=128
constexpr uint32_t kPoda2Q4K = 2048u;
constexpr float kPoda2EscalaNorma = 1.0009765625f;           // 1 + 2^-10
constexpr float kPoda2LimiteNorma = 1.152921504606847e18f;   // 2^60
constexpr float kPoda2EpsAbs = 9.5367431640625e-7f;          // 2^-20
constexpr float kPoda2Piso = 7.888609052210118e-31f;         // 2^-100
constexpr float kPoda2Folga = 1.0000152587890625f;           // 1 + 2^-16
constexpr float kPoda2MaxFinitoBf16 = 3.0e38f;               // Margem segura abaixo de 3.3895e38 (max finito BF16)

// @llmdoc Converte 4 `int8_t` empacotados em `uint32_t` para `BF16x4` bit-exato para MFMA `16x16x16bf16_1k`.
__device__ __forceinline__ BF16x4 i8x4_para_bf16x4_mfma(uint32_t d) {
    const float f0 = float(int32_t(d << 24) >> 24);
    const float f1 = float(int32_t(d << 16) >> 24);
    const float f2 = float(int32_t(d << 8) >> 24);
    const float f3 = float(int32_t(d) >> 24);
    const uint32_t lo = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
    const uint32_t hi = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xffff0000u);
    return __builtin_bit_cast(BF16x4, make_uint2(lo, hi));
}

// @llmdoc Converte 4 `int8_t` empacotados em `uint32_t` para `uint64_t` contendo 4 BF16 bit-exatos.
__device__ __forceinline__ uint64_t i8x4_para_bf16x4_u64(uint32_t d) {
    return __builtin_bit_cast(uint64_t, i8x4_para_bf16x4_mfma(d));
}

// @llmdoc Produto escalar FP32 exato de 8 pares BF16 empacotados em `uint4` (Fase 3 `poda2` BF16).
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

// @llmdoc Mapeamento bijetivo estritamente crescente de `float` finito IEEE 754 para `uint32_t`.
__device__ __forceinline__ uint32_t f32_para_ord_u32(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

// @llmdoc Inversa exata de `f32_para_ord_u32`.
__device__ __forceinline__ float ord_u32_para_f32(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return __uint_as_float(ord ^ mask);
}

// @llmdoc Aplica pós-processamento exato (`output_multiplier`, `softcap`) em BF16 idêntico ao caminho denso.
__device__ __forceinline__ uint16_t aplicar_pos_lm_head_bf16(
    uint16_t raw,
    float output_multiplier,
    float softcap,
    float inv_softcap
) {
    if (output_multiplier != 1.0f) {
        raw = f32_para_bf16_rne(bf16_para_f32(raw) * output_multiplier);
    }
    if (softcap > 0.0f) {
        const float x = bf16_para_f32(raw);
        const float q = bf16_para_f32(f32_para_bf16_rne(x * inv_softcap));
        const float t = bf16_para_f32(f32_para_bf16_rne(tanhf(q)));
        raw = f32_para_bf16_rne(t * softcap);
    }
    return raw;
}

// @llmdoc Extrai os 16 maiores valores finitos de um vetor LDS de `64 * N_PER_LANE` (`128` ou `256`) floats
//         usando chaves 64-bit únicas `(ord_f32 << 32) | (idx + 1)` e `reduzir_max_u64_wave64` DPP (0 `ds_bpermute`).
template <uint32_t N_PER_LANE>
__device__ __forceinline__ void extrair_top16_lds_wave64(
    const float* __restrict__ src,
    uint32_t lane,
    float* __restrict__ dst16
) {
    static_assert(N_PER_LANE == 2u || N_PER_LANE == 4u, "N_PER_LANE deve ser 2 ou 4");
    uint64_t chaves[N_PER_LANE];
    #pragma unroll
    for (uint32_t e = 0u; e < N_PER_LANE; ++e) {
        const uint32_t idx = lane + (e << 6);
        const float v = src[idx];
        chaves[e] = isfinite(v)
            ? ((uint64_t(f32_para_ord_u32(v)) << 32) | uint64_t(idx + 1u))
            : 0ull;
    }
    uint32_t usado = 0u;
    uint64_t meu_venc = 0ull;
    #pragma unroll 1
    for (uint32_t r = 0u; r < 16u; ++r) {
        uint64_t best_c = 0ull;
        uint32_t best_e = 0u;
        #pragma unroll
        for (uint32_t e = 0u; e < N_PER_LANE; ++e) {
            if ((usado & (1u << e)) == 0u && chaves[e] > best_c) {
                best_c = chaves[e];
                best_e = e;
            }
        }
        const uint64_t melhor = reduzir_max_u64_wave64(best_c);
        if (lane == r) {
            meu_venc = melhor;
        }
        if (melhor != 0ull && best_c == melhor) {
            usado |= (1u << best_e);
        }
    }
    if (lane < 16u) {
        dst16[lane] = (meu_venc != 0ull) ? ord_u32_para_f32(uint32_t(meu_venc >> 32)) : -INFINITY;
    }
}

// @llmdoc Fase 1 CABECA-PODA Top-16 Flash-Next (`K=2560`, `layout_q8=1` empacotado NT 1 KB/wave, `1 <= M <= 8`):
//         `Grid = n_blks <= 304`, `Block = 1024`, `lds.f1.x[8][321]` residente (`40,2 KiB`), 0 `__syncthreads()`
//         no laço de tiles, ping-pong `q_a`/`q_b` NT + prefetch cross-tile + epílogo Top-16 de limites inferiores
//         distintos por CTA via `union` em LDS (`<= 128` VGPRs, 0 spill, 0 `ds_bpermute`).
__global__ __launch_bounds__(1024, 1) void kernel_dflash2_lm_head_poda2_fn_l8_fase1_i8(
    const uint16_t* __restrict__ oculto,
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_ltop16,
    uint32_t M,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t cap_tiles,
    uint32_t n_blks,
    float output_multiplier
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));  // 0..15 (SGPR)
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;   // 0..3
    const uint32_t off16 = lane & 15u;  // 0..15

    alignas(16) __shared__ union {
        struct {
            uint4 x[8][321];            // 8 * 321 * 16 B = 41.088 B (0 conflito LDS)
            float sq[8][2];             // 64 B (2 waves/token)
        } f1;
        float top_inf[8][256];          // 8.192 B (epílogo Top-16 de 16 waves * 16 lanes)
    } lds;

    // 1. Carrega `oculto [0..M-1, 0..2559]` em `lds.f1.x` e acumula `sq` em paralelo (2 waves/token).
    {
        const uint32_t tok_l = wave_s >> 1;
        const uint32_t sub_w = wave_s & 1u;
        const uint32_t idx_base = sub_w * 64u + lane;
        if (tok_l < M) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(oculto + uint64_t(tok_l) * kPoda2FnK);
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t idx = it * 128u + idx_base;
                if (idx < 320u) {
                    const uint4 px = x_u4[idx];
                    lds.f1.x[tok_l][idx] = px;
                    sq += soma_quad_u4_bf16(px);
                }
            }
            sq = reduzir_soma_wave64(sq);
            if (lane == 0u) lds.f1.sq[tok_l][sub_w] = sq;
        } else {
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t idx = it * 128u + idx_base;
                if (idx < 320u) {
                    lds.f1.x[tok_l][idx] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (lane == 0u) lds.f1.sq[tok_l][sub_w] = 0.0f;
        }
    }
    __syncthreads();

    // 1 único `sqrtf` paralelo nas lanes `0..M-1` + broadcast via `ler_lane_f32`.
    float n_norm_lane = 0.0f;
    if (lane < M) {
        const float soma_sq = lds.f1.sq[lane][0] + lds.f1.sq[lane][1];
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

    const uint64_t total_waves = uint64_t(n_blks) * 16u;
    const uint64_t g_wave = uint64_t(bid) * 16u + wave_s;
    const uint32_t t_ini = uint32_t((uint64_t(n_tiles) * g_wave) / total_waves);
    const uint32_t t_fim = uint32_t((uint64_t(n_tiles) * (g_wave + 1u)) / total_waves);

    float best_inf[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const uint32_t a_row = off16 & 7u;

    auto carregar_jan = [&](const uint8_t* qt_ptr, uint32_t jan, uint4 (&dst)[2]) {
        const uint32_t off_b = jan * 2048u;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(qt_ptr + off_b) + lane);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(qt_ptr + off_b + 1024u) + lane);
    };

    auto executar_jan = [&](const uint4 (&q_par)[2], uint32_t jan, F32x4& acc) {
        const uint32_t x_jan = jan * 16u + grupo;
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint4 x0 = lds.f1.x[a_row][x_jan + h * 4u];
            const uint4 x1 = lds.f1.x[a_row][x_jan + 8u + h * 4u];
            const uint4 p = q_par[h];
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x0.x, x0.y)), i8x4_para_bf16x4_mfma(p.x), acc, 0, 0, 0
            );
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x0.z, x0.w)), i8x4_para_bf16x4_mfma(p.y), acc, 0, 0, 0
            );
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x1.x, x1.y)), i8x4_para_bf16x4_mfma(p.z), acc, 0, 0, 0
            );
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(BF16x4, make_uint2(x1.z, x1.w)), i8x4_para_bf16x4_mfma(p.w), acc, 0, 0, 0
            );
        }
    };

    if (t_ini < t_fim) {
        uint4 q_a[2];
        uint4 q_b[2];
        carregar_jan(w_q8 + uint64_t(t_ini) * kPoda2FnBytesTile, 0u, q_a);

        #pragma unroll 1
        for (uint32_t t_id = t_ini; t_id < t_fim; ++t_id) {
            const uint8_t* qt = w_q8 + uint64_t(t_id) * kPoda2FnBytesTile;
            F32x4 acc = F32x4{0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (uint32_t jan = 0u; jan < kPoda2FnJanelas - 2u; jan += 2u) {
                carregar_jan(qt, jan + 1u, q_b);
                executar_jan(q_a, jan, acc);
                carregar_jan(qt, jan + 2u, q_a);
                executar_jan(q_b, jan + 1u, acc);
            }

            const uint32_t v_id = (t_id << 4) | off16;
            const float esc_v = (grupo < 2u && v_id < V) ? w_escala[v_id] : 0.0f;
            const float cota_v = (grupo < 2u && v_id < V) ? w_cota[v_id] : 0.0f;
            asm volatile("" ::: "memory");

            carregar_jan(qt, kPoda2FnJanelas - 1u, q_b);
            executar_jan(q_a, kPoda2FnJanelas - 2u, acc);
            if (t_id + 1u < t_fim) {
                carregar_jan(w_q8 + uint64_t(t_id + 1u) * kPoda2FnBytesTile, 0u, q_a);
            }
            executar_jan(q_b, kPoda2FnJanelas - 1u, acc);

            if (grupo < 2u) {
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (grupo << 2) + reg;
                    if (l < M) {
                        const float n_l = n_norm[reg];
                        float sup_v = -INFINITY;
                        if (v_id < V) {
                            const float a_est = acc[reg] * esc_v;
                            const float b_err =
                                fmaf(cota_v, n_l, fmaf(kPoda2EpsAbs, fabsf(a_est), kPoda2Piso)) * kPoda2Folga;
                            const float inf_v = a_est - b_err;
                            const float s_raw = a_est + b_err;
                            const bool ok_fin =
                                isfinite(n_l) && isfinite(a_est) && isfinite(b_err) &&
                                isfinite(inf_v) && isfinite(s_raw) &&
                                (fabsf(inf_v) <= kPoda2MaxFinitoBf16) &&
                                (fabsf(s_raw) <= kPoda2MaxFinitoBf16) &&
                                (fabsf(inf_v * output_multiplier) <= kPoda2MaxFinitoBf16) &&
                                (fabsf(s_raw * output_multiplier) <= kPoda2MaxFinitoBf16);
                            if (ok_fin) {
                                best_inf[reg] = fmaxf(best_inf[reg], inf_v);
                                sup_v = s_raw;
                            } else {
                                sup_v = NAN;
                            }
                        }
                        const float sup_t = reduzir_max_nan_linha16(sup_v);
                        if (off16 == 0u) {
                            tile_sup[uint64_t(l) * cap_tiles + t_id] = sup_t;
                        }
                    }
                }
            }
        }
    }

    // Reutiliza `lds` como `lds.top_inf[8][256]` para extrair os 16 maiores `best_inf` distintos do CTA.
    __syncthreads();
    if (grupo < 2u) {
        #pragma unroll
        for (uint32_t reg = 0u; reg < 4u; ++reg) {
            const uint32_t l = (grupo << 2) + reg;
            if (l < M) {
                lds.top_inf[l][wave_s * 16u + off16] = best_inf[reg];
            }
        }
    }
    __syncthreads();

    if (wave_s < M) {
        extrair_top16_lds_wave64<4u>(
            lds.top_inf[wave_s],
            lane,
            blk_ltop16 + (uint64_t(wave_s) * n_blks + bid) * 16u
        );
    }
}

// @llmdoc Fase 1 CABECA-PODA Top-16 Flash-Next (`K=2560`, `layout_q8=1` empacotado, `9 <= M <= 16`):
//         `Grid = n_blks <= 304`, `Block = 1024`, `lds.x[2][16][32]` double-buffer com swizzle XOR 1-way
//         (`16 KiB`), ping-pong `q_a`/`q_b` NT incondicional + prefetch `reg_x`, hoist `w_escala`/`w_cota`
//         e epílogo Top-16 em `lds.top_inf[16][256]` (`<= 128` VGPRs, 0 spill, 0 `ds_bpermute`).
__global__ __launch_bounds__(1024, 1) void kernel_dflash2_lm_head_poda2_fn_l16_fase1_i8(
    const uint16_t* __restrict__ oculto,
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_ltop16,
    uint32_t M,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t cap_tiles,
    uint32_t n_blks,
    float output_multiplier
) {
    constexpr uint32_t L_MAX = 16u;
    constexpr uint32_t GRP_NT = 4u;
    constexpr uint32_t kPoda2ParesJan = kPoda2FnJanelas / 2u;  // 10 pares de K=256

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;
    const uint32_t row_swz = off16 & 7u;

    __shared__ float lds_sq[L_MAX];
    __shared__ float lds_norm[L_MAX];
    alignas(16) __shared__ union {
        uint4 x[2][L_MAX][32];          // 16.384 B (swizzle XOR `col ^ (row & 7u)`)
        float top_inf[L_MAX][256];      // 16.384 B (epílogo Top-16 de 16 waves * 16 lanes)
    } lds;

    // 1. Norma L2 em paralelo nas 16 waves.
    if (wave_s < M) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(oculto + uint64_t(wave_s) * kPoda2FnK);
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 5u; ++it) {
            sq += soma_quad_u4_bf16(x_u4[it * 64u + lane]);
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) lds_sq[wave_s] = sq;
    }

    float best_inf[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t max_wave_tiles = (cta_n_tiles + 15u) >> 4;
    const uint32_t n_grps = (max_wave_tiles + GRP_NT - 1u) / GRP_NT;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / 16u;

    const uint32_t x_l = tid >> 5;
    const uint32_t x_col_u4 = tid & 31u;
    const uint32_t x_col_swz = x_col_u4 ^ (x_l & 7u);

    auto carregar_x_reg = [&](uint32_t k_base) -> uint4 {
        return (tid < L_MAX * 32u && x_l < M)
            ? reinterpret_cast<const uint4*>(oculto + uint64_t(x_l) * kPoda2FnK + k_base)[x_col_u4]
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto gravar_x_lds = [&](uint32_t buf_idx, const uint4& rx) {
        if (tid < L_MAX * 32u) {
            lds.x[buf_idx][x_l][x_col_swz] = rx;
        }
    };

    auto carregar_q8_nt = [&](uint32_t tile_id, uint32_t jan, uint32_t h) -> uint4 {
        const uint32_t safe_t = (tile_id < w_tile_fim) ? tile_id : 0u;
        return carregar_u4_nt(
            reinterpret_cast<const uint4*>(
                w_q8 + uint64_t(safe_t) * kPoda2FnBytesTile + (jan * 2u + h) * 1024u
            ) + lane
        );
    };

    auto executar_q8 = [&](const uint4& p, uint32_t cur_x, uint32_t x_sub_base, uint32_t h, F32x4& acc_nt) {
        const uint32_t c0 = (x_sub_base + h * 4u + grupo) ^ row_swz;
        const uint32_t c1 = (x_sub_base + 8u + h * 4u + grupo) ^ row_swz;
        const uint4 x0 = lds.x[cur_x][off16][c0];
        acc_nt = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            __builtin_bit_cast(BF16x4, make_uint2(x0.x, x0.y)), i8x4_para_bf16x4_mfma(p.x), acc_nt, 0, 0, 0
        );
        acc_nt = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            __builtin_bit_cast(BF16x4, make_uint2(x0.z, x0.w)), i8x4_para_bf16x4_mfma(p.y), acc_nt, 0, 0, 0
        );
        const uint4 x1 = lds.x[cur_x][off16][c1];
        acc_nt = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            __builtin_bit_cast(BF16x4, make_uint2(x1.x, x1.y)), i8x4_para_bf16x4_mfma(p.z), acc_nt, 0, 0, 0
        );
        acc_nt = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            __builtin_bit_cast(BF16x4, make_uint2(x1.z, x1.w)), i8x4_para_bf16x4_mfma(p.w), acc_nt, 0, 0, 0
        );
    };

    __syncthreads();
    if (wave_s == 0u && lane < M) {
        float nv = sqrtf(lds_sq[lane] + kPoda2Piso) * kPoda2EscalaNorma;
        if (!isfinite(nv) || nv > kPoda2LimiteNorma) nv = INFINITY;
        lds_norm[lane] = nv;
    }

    #pragma unroll 1
    for (uint32_t grp_idx = 0u; grp_idx < n_grps; ++grp_idx) {
        if (grp_idx > 0u) __syncthreads();

        F32x4 acc[GRP_NT];
        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            acc[nt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }

        const uint32_t tile_grp_base = w_tile_ini + grp_idx * GRP_NT;
        const uint4 rx0 = carregar_x_reg(0u);
        asm volatile("" ::: "memory");
        uint4 q_a = carregar_q8_nt(tile_grp_base, 0u, 0u);
        uint4 q_b;
        gravar_x_lds(0u, rx0);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t par = 0u; par < kPoda2ParesJan; ++par) {
            const uint32_t cur_x = par & 1u;
            const uint32_t nxt_x = cur_x ^ 1u;
            const uint32_t jan0 = par << 1;
            const bool tem_prox_par = (par + 1u < kPoda2ParesJan);
            uint4 reg_x = make_uint4(0u, 0u, 0u, 0u);
            if (tem_prox_par) {
                reg_x = carregar_x_reg((par + 1u) * 256u);
            }
            asm volatile("" ::: "memory");

            #pragma unroll
            for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
                q_b = carregar_q8_nt(tile_grp_base + nt, jan0, 1u);
                executar_q8(q_a, cur_x, 0u, 0u, acc[nt]);
                if (nt + 1u < GRP_NT) {
                    q_a = carregar_q8_nt(tile_grp_base + nt + 1u, jan0, 0u);
                } else {
                    q_a = carregar_q8_nt(tile_grp_base, jan0 + 1u, 0u);
                }
                executar_q8(q_b, cur_x, 0u, 1u, acc[nt]);
            }

            if (tem_prox_par) {
                gravar_x_lds(nxt_x, reg_x);
            }

            #pragma unroll
            for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
                q_b = carregar_q8_nt(tile_grp_base + nt, jan0 + 1u, 1u);
                executar_q8(q_a, cur_x, 16u, 0u, acc[nt]);
                if (nt + 1u < GRP_NT) {
                    q_a = carregar_q8_nt(tile_grp_base + nt + 1u, jan0 + 1u, 0u);
                } else if (tem_prox_par) {
                    q_a = carregar_q8_nt(tile_grp_base, jan0 + 2u, 0u);
                }
                executar_q8(q_b, cur_x, 16u, 1u, acc[nt]);
            }

            if (tem_prox_par) __syncthreads();
        }

        float esc_g[GRP_NT];
        float cota_g[GRP_NT];
        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            const uint32_t t_id = tile_grp_base + nt;
            const uint32_t v_id = (t_id << 4) | off16;
            const bool ok_v = (t_id < w_tile_fim && v_id < V);
            esc_g[nt] = ok_v ? w_escala[v_id] : 0.0f;
            cota_g[nt] = ok_v ? w_cota[v_id] : 0.0f;
        }
        asm volatile("" ::: "memory");

        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            const uint32_t t_id = tile_grp_base + nt;
            if (t_id < w_tile_fim) {
                const uint32_t v_id = (t_id << 4) | off16;
                const float esc_v = esc_g[nt];
                const float cota_v = cota_g[nt];
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (grupo << 2) + reg;
                    if (l < M) {
                        const float n_l = lds_norm[l];
                        float sup_v = -INFINITY;
                        if (v_id < V) {
                            const float a_est = acc[nt][reg] * esc_v;
                            const float b_err =
                                fmaf(cota_v, n_l, fmaf(kPoda2EpsAbs, fabsf(a_est), kPoda2Piso)) * kPoda2Folga;
                            const float inf_v = a_est - b_err;
                            const float s_raw = a_est + b_err;
                            const bool ok_fin =
                                isfinite(n_l) && isfinite(a_est) && isfinite(b_err) &&
                                isfinite(inf_v) && isfinite(s_raw) &&
                                (fabsf(inf_v) <= kPoda2MaxFinitoBf16) &&
                                (fabsf(s_raw) <= kPoda2MaxFinitoBf16) &&
                                (fabsf(inf_v * output_multiplier) <= kPoda2MaxFinitoBf16) &&
                                (fabsf(s_raw * output_multiplier) <= kPoda2MaxFinitoBf16);
                            if (ok_fin) {
                                best_inf[reg] = fmaxf(best_inf[reg], inf_v);
                                sup_v = s_raw;
                            } else {
                                sup_v = NAN;
                            }
                        }
                        const float sup_t = reduzir_max_nan_linha16(sup_v);
                        if (off16 == 0u) {
                            tile_sup[uint64_t(l) * cap_tiles + t_id] = sup_t;
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l = (grupo << 2) + reg;
        if (l < M) {
            lds.top_inf[l][wave_s * 16u + off16] = best_inf[reg];
        }
    }
    __syncthreads();

    if (wave_s < M) {
        extrair_top16_lds_wave64<4u>(
            lds.top_inf[wave_s],
            lane,
            blk_ltop16 + (uint64_t(wave_s) * n_blks + bid) * 16u
        );
    }
}

// @llmdoc Fase 1 CABECA-PODA Top-16 Qwen4 (`K=2048`, `layout_q8=0` row-major `int8 [V, 2048]`, `1 <= M <= 8`):
//         `Grid = n_blks <= 304`, `Block = 1024`, `lds_x[8][512]` residente (`32 KiB`) + `lds_u.w[16][16][32]`
//         INT8 em `union` (`32 KiB`, total `64 KiB` exatos), ping-pong `w_a`/`w_b` NT, lote 2×4 de `ds_read`,
//         e epílogo Top-16 em `lds_u.top_inf[8][256]` (`<= 128` VGPRs, 0 spill, 0 `ds_bpermute`).
__global__ __launch_bounds__(1024, 1) void kernel_dflash2_lm_head_poda2_q4_l8_fase1_i8(
    const uint16_t* __restrict__ oculto,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_ltop16,
    uint32_t M,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t cap_tiles,
    uint32_t n_blks,
    float output_multiplier
) {
    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ uint64_t lds_x[8][512];  // 32.768 B (swizzle XOR, carregado 1 única vez)
    alignas(16) __shared__ union {
        uint32_t w[16][16][32];         // 32.768 B (2 KiB INT8 privado/wave -> todo K=128)
        float sq[8][2];                 //     64 B
        float top_inf[8][256];          //  8.192 B (epílogo Top-16) -> total 65.536 B
    } lds_u;

    // 1. Carga única de `oculto[8][2048]` + norma L2 fundida.
    {
        const uint32_t l = tid >> 7;
        const uint32_t sub_w = (tid >> 6) & 1u;
        const uint32_t x_u4_0 = tid & 127u;
        const uint32_t x_u4_1 = x_u4_0 + 128u;
        uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 rx1 = make_uint4(0u, 0u, 0u, 0u);
        if (l < M) {
            const uint4* mx_row = reinterpret_cast<const uint4*>(oculto + uint64_t(l) * kPoda2Q4K);
            rx0 = mx_row[x_u4_0];
            rx1 = mx_row[x_u4_1];
        }
        const uint32_t c0 = x_u4_0 * 2u;
        const uint32_t c1 = x_u4_1 * 2u;
        lds_x[l][c0 ^ l] = uint64_t(rx0.x) | (uint64_t(rx0.y) << 32);
        lds_x[l][(c0 + 1u) ^ l] = uint64_t(rx0.z) | (uint64_t(rx0.w) << 32);
        lds_x[l][c1 ^ l] = uint64_t(rx1.x) | (uint64_t(rx1.y) << 32);
        lds_x[l][(c1 + 1u) ^ l] = uint64_t(rx1.z) | (uint64_t(rx1.w) << 32);

        float sq = soma_quad_u4_bf16(rx0) + soma_quad_u4_bf16(rx1);
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) lds_u.sq[l][sub_w] = sq;
    }
    __syncthreads();

    float n_norm_lane = 0.0f;
    if (lane < M) {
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
    __syncthreads();  // Libera `lds_u.sq` antes do uso de `lds_u.w`.

    float best_inf[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / 16u;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / 16u;

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t w_c_swz = (w_c_u4 ^ r0) * 4u;
    const uint32_t off16_lo = off16 & 7u;
    const uint32_t sub_r = grupo ^ ((off16 >> 3) << 1);
    const uint32_t a_row = off16 & 7u;

    auto carregar_k128 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[2]) {
        const uint32_t v_row0 = tile_id * 16u + r0;
        const uint32_t v_row1 = tile_id * 16u + r1;
        const uint32_t safe_v0 = (v_row0 < V) ? v_row0 : 0u;
        const uint32_t safe_v1 = (v_row1 < V) ? v_row1 : 0u;
        const uint32_t u4_off = (k_base >> 4) + w_c_u4;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v0) * kPoda2Q4K) + u4_off);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v1) * kPoda2Q4K) + u4_off);
    };

    auto executar_k128 = [&](const uint4& q0, const uint4& q1, uint32_t k_u64_base, F32x4& acc) {
        *reinterpret_cast<uint4*>(&lds_u.w[wave_s][r0][w_c_swz]) = q0;
        *reinterpret_cast<uint4*>(&lds_u.w[wave_s][r1][w_c_swz]) = make_uint4(q1.z, q1.w, q1.x, q1.y);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        uint32_t qw0[4];
        uint64_t ax0[4];
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_x = k_u64_base + (mk << 2) + grupo;
            qw0[mk] = lds_u.w[wave_s][off16][((mk ^ off16_lo) << 2) | sub_r];
            ax0[mk] = lds_x[a_row][col_x ^ a_row];
        }
        uint32_t qw1[4];
        uint64_t ax1[4];
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_x = k_u64_base + ((mk + 4u) << 2) + grupo;
            qw1[mk] = lds_u.w[wave_s][off16][(((mk + 4u) ^ off16_lo) << 2) | sub_r];
            ax1[mk] = lds_x[a_row][col_x ^ a_row];
        }
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const BF16x4 b_w = i8x4_para_bf16x4_mfma(qw0[mk]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, ax0[mk]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
        }
        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const BF16x4 b_w = i8x4_para_bf16x4_mfma(qw1[mk]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, ax1[mk]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc, 0, 0, 0);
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
                executar_k128(w_a[0], w_a[1], kt * 32u, acc);
                carregar_k128(tile_id, (kt + 2u) * 128u, w_a);
                executar_k128(w_b[0], w_b[1], (kt + 1u) * 32u, acc);
            }

            carregar_k128(tile_id, 15u * 128u, w_b);
            executar_k128(w_a[0], w_a[1], 14u * 32u, acc);
            if (tile_id + 1u < w_tile_fim) {
                carregar_k128(tile_id + 1u, 0u, w_a);
            }
            executar_k128(w_b[0], w_b[1], 15u * 32u, acc);

            if (grupo < 2u) {
                const uint32_t v_id = tile_id * 16u + off16;
                const float esc_v = (v_id < V) ? w_escala[v_id] : 0.0f;
                const float cota_v = (v_id < V) ? w_cota[v_id] : 0.0f;
                #pragma unroll
                for (uint32_t reg = 0u; reg < 4u; ++reg) {
                    const uint32_t l = (grupo << 2) + reg;
                    if (l < M) {
                        const float nl = n_norm[reg];
                        float sup_v = -INFINITY;
                        if (v_id < V) {
                            const float a_est = acc[reg] * esc_v;
                            const float b_err =
                                fmaf(cota_v, nl, fmaf(kPoda2EpsAbs, fabsf(a_est), kPoda2Piso)) * kPoda2Folga;
                            const float inf_v = a_est - b_err;
                            const float s_raw = a_est + b_err;
                            const bool ok_fin =
                                isfinite(nl) && isfinite(a_est) && isfinite(b_err) &&
                                isfinite(inf_v) && isfinite(s_raw) &&
                                (fabsf(inf_v) <= kPoda2MaxFinitoBf16) &&
                                (fabsf(s_raw) <= kPoda2MaxFinitoBf16) &&
                                (fabsf(inf_v * output_multiplier) <= kPoda2MaxFinitoBf16) &&
                                (fabsf(s_raw * output_multiplier) <= kPoda2MaxFinitoBf16);
                            if (ok_fin) {
                                best_inf[reg] = fmaxf(best_inf[reg], inf_v);
                                sup_v = s_raw;
                            } else {
                                sup_v = NAN;
                            }
                        }
                        const float sup_t = reduzir_max_nan_linha16(sup_v);
                        if (off16 == 0u && tile_id < n_tiles) {
                            tile_sup[uint64_t(l) * cap_tiles + tile_id] = sup_t;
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
            if (l < M) {
                lds_u.top_inf[l][wave_s * 16u + off16] = best_inf[reg];
            }
        }
    }
    __syncthreads();

    if (wave_s < M) {
        extrair_top16_lds_wave64<4u>(
            lds_u.top_inf[wave_s],
            lane,
            blk_ltop16 + (uint64_t(wave_s) * n_blks + bid) * 16u
        );
    }
}

// @llmdoc Fase 1 CABECA-PODA Top-16 Qwen4 (`K=2048`, `layout_q8=0` row-major `int8 [V, 2048]`, `9 <= M <= 16`):
//         `Grid = n_blks <= 304`, `Block = 512` (8 waves/CTA), `lds_x[2][16][32]` double-buffer (`8 KiB`) +
//         `lds.w[8][16][16]` em `union` (`16 KiB`), ping-pong `w_a`/`w_b` NT e epílogo Top-16 em
//         `lds.top_inf[16][128]` (`<= 128` VGPRs, 0 spill, 0 `ds_bpermute`).
__global__ __launch_bounds__(512, 1) void kernel_dflash2_lm_head_poda2_q4_l16_fase1_i8(
    const uint16_t* __restrict__ oculto,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_escala,
    const float* __restrict__ w_cota,
    float* __restrict__ tile_sup,
    float* __restrict__ blk_ltop16,
    uint32_t M,
    uint32_t V,
    uint32_t n_tiles,
    uint32_t cap_tiles,
    uint32_t n_blks,
    float output_multiplier
) {
    constexpr uint32_t L_MAX = 16u;
    constexpr uint32_t NW = 8u;
    constexpr uint32_t GRP_NT = 4u;

    const uint32_t bid = blockIdx.x;
    if (bid >= n_blks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_s = uint32_t(__builtin_amdgcn_readfirstlane(int(tid >> 6)));
    const uint32_t lane = tid & 63u;
    const uint32_t grupo = lane >> 4;
    const uint32_t off16 = lane & 15u;

    __shared__ float lds_norm[L_MAX];
    __shared__ uint64_t lds_x[2][L_MAX][32];  // 8.192 B
    __shared__ union {
        uint64_t w[NW][16][16];               // 16.384 B
        float top_inf[L_MAX][NW * 16u];       //  8.192 B (epílogo Top-16)
    } lds;

    for (uint32_t l = wave_s; l < M; l += NW) {
        const uint4* mx_u4 = reinterpret_cast<const uint4*>(oculto + uint64_t(l) * kPoda2Q4K);
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            sq += soma_quad_u4_bf16(mx_u4[it * 64u + lane]);
        }
        sq = reduzir_soma_wave64(sq);
        if (lane == 0u) {
            float nv = sqrtf(sq + kPoda2Piso) * kPoda2EscalaNorma;
            if (!isfinite(nv) || nv > kPoda2LimiteNorma) nv = INFINITY;
            lds_norm[l] = nv;
        }
    }
    __syncthreads();

    float best_inf[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};

    const uint32_t cta_tile_ini = uint32_t((uint64_t(n_tiles) * bid) / n_blks);
    const uint32_t cta_tile_fim = uint32_t((uint64_t(n_tiles) * (bid + 1u)) / n_blks);
    const uint32_t cta_n_tiles = cta_tile_fim - cta_tile_ini;
    const uint32_t max_wave_tiles = (cta_n_tiles + NW - 1u) / NW;
    const uint32_t n_grps = (max_wave_tiles + GRP_NT - 1u) / GRP_NT;
    const uint32_t w_tile_ini = cta_tile_ini + (cta_n_tiles * wave_s) / NW;
    const uint32_t w_tile_fim = cta_tile_ini + (cta_n_tiles * (wave_s + 1u)) / NW;

    const bool ativa_x = (tid < L_MAX * 16u);
    const uint32_t x_l = tid >> 4;
    const uint32_t x_u4 = tid & 15u;
    const uint32_t x_safe_l = (x_l < M) ? x_l : 0u;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(oculto + uint64_t(x_safe_l) * kPoda2Q4K) + x_u4;
    const uint32_t x_lds_idx0 = (x_l << 5) | ((x_u4 * 2u) ^ (x_l & 15u));

    const uint32_t w_r_sub = lane >> 3;
    const uint32_t w_c_u4 = lane & 7u;
    const uint32_t r0 = w_r_sub;
    const uint32_t r1 = w_r_sub + 8u;
    const uint32_t c_half = (w_c_u4 & 3u) * 4u;

    auto gravar_x_lds = [&](uint32_t buf_x, const uint4& rx) {
        if (ativa_x) {
            uint64_t* base_x = &lds_x[buf_x][0][0];
            base_x[x_lds_idx0] = uint64_t(rx.x) | (uint64_t(rx.y) << 32);
            base_x[x_lds_idx0 ^ 1u] = uint64_t(rx.z) | (uint64_t(rx.w) << 32);
        }
    };

    auto carregar_k128 = [&](uint32_t tile_id, uint32_t k_base, uint4 (&dst)[2]) {
        const bool tile_ok = (tile_id < w_tile_fim);
        const uint32_t v_row0 = tile_id * 16u + r0;
        const uint32_t v_row1 = tile_id * 16u + r1;
        const uint32_t safe_v0 = (tile_ok && v_row0 < V) ? v_row0 : 0u;
        const uint32_t safe_v1 = (tile_ok && v_row1 < V) ? v_row1 : 0u;
        const uint32_t u4_off = (k_base >> 4) + w_c_u4;
        dst[0] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v0) * kPoda2Q4K) + u4_off);
        dst[1] = carregar_u4_nt(reinterpret_cast<const uint4*>(w_q8 + uint64_t(safe_v1) * kPoda2Q4K) + u4_off);
    };

    auto executar_k128 = [&](const uint4& q0, const uint4& q1, uint32_t buf_x, F32x4& acc_nt) {
        if (w_c_u4 < 4u) {
            lds.w[wave_s][r0][(c_half + 0u) ^ r0] = i8x4_para_bf16x4_u64(q0.x);
            lds.w[wave_s][r0][(c_half + 1u) ^ r0] = i8x4_para_bf16x4_u64(q0.y);
            lds.w[wave_s][r0][(c_half + 2u) ^ r0] = i8x4_para_bf16x4_u64(q0.z);
            lds.w[wave_s][r0][(c_half + 3u) ^ r0] = i8x4_para_bf16x4_u64(q0.w);
            lds.w[wave_s][r1][(c_half + 0u) ^ r1] = i8x4_para_bf16x4_u64(q1.x);
            lds.w[wave_s][r1][(c_half + 1u) ^ r1] = i8x4_para_bf16x4_u64(q1.y);
            lds.w[wave_s][r1][(c_half + 2u) ^ r1] = i8x4_para_bf16x4_u64(q1.z);
            lds.w[wave_s][r1][(c_half + 3u) ^ r1] = i8x4_para_bf16x4_u64(q1.w);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w[wave_s][off16][col_w ^ off16]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_x[buf_x][off16][col_w ^ off16]);
            acc_nt = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc_nt, 0, 0, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        if (w_c_u4 >= 4u) {
            lds.w[wave_s][r0][(c_half + 0u) ^ r0] = i8x4_para_bf16x4_u64(q0.x);
            lds.w[wave_s][r0][(c_half + 1u) ^ r0] = i8x4_para_bf16x4_u64(q0.y);
            lds.w[wave_s][r0][(c_half + 2u) ^ r0] = i8x4_para_bf16x4_u64(q0.z);
            lds.w[wave_s][r0][(c_half + 3u) ^ r0] = i8x4_para_bf16x4_u64(q0.w);
            lds.w[wave_s][r1][(c_half + 0u) ^ r1] = i8x4_para_bf16x4_u64(q1.x);
            lds.w[wave_s][r1][(c_half + 1u) ^ r1] = i8x4_para_bf16x4_u64(q1.y);
            lds.w[wave_s][r1][(c_half + 2u) ^ r1] = i8x4_para_bf16x4_u64(q1.z);
            lds.w[wave_s][r1][(c_half + 3u) ^ r1] = i8x4_para_bf16x4_u64(q1.w);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t mk = 0u; mk < 4u; ++mk) {
            const uint32_t col_w = (mk << 2) + grupo;
            const uint32_t col_x = 16u + col_w;
            const BF16x4 b_w = __builtin_bit_cast(BF16x4, lds.w[wave_s][off16][col_w ^ off16]);
            const BF16x4 a_x = __builtin_bit_cast(BF16x4, lds_x[buf_x][off16][col_x ^ off16]);
            acc_nt = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_w, acc_nt, 0, 0, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
    };

    #pragma unroll 1
    for (uint32_t grp_idx = 0u; grp_idx < n_grps; ++grp_idx) {
        if (grp_idx > 0u) __syncthreads();

        F32x4 acc[GRP_NT];
        #pragma unroll
        for (uint32_t nt = 0u; nt < GRP_NT; ++nt) {
            acc[nt] = F32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }

        const uint32_t tile_grp_base = w_tile_ini + grp_idx * GRP_NT;
        if (ativa_x) {
            gravar_x_lds(0u, x_ptr[0]);
        }
        uint4 w_a[2];
        uint4 w_b[2];
        carregar_k128(tile_grp_base, 0u, w_a);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < 16u; ++kt) {
            const uint32_t cur_buf = kt & 1u;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const uint32_t k_base = kt * 128u;
            const uint32_t kt_nxt = (kt + 1u < 16u) ? (kt + 1u) : 0u;

            uint4 reg_x = make_uint4(0u, 0u, 0u, 0u);
            if (ativa_x) {
                reg_x = x_ptr[kt_nxt * 16u];
            }

            carregar_k128(tile_grp_base + 1u, k_base, w_b);
            executar_k128(w_a[0], w_a[1], cur_buf, acc[0]);
            gravar_x_lds(nxt_buf, reg_x);

            carregar_k128(tile_grp_base + 2u, k_base, w_a);
            executar_k128(w_b[0], w_b[1], cur_buf, acc[1]);

            carregar_k128(tile_grp_base + 3u, k_base, w_b);
            executar_k128(w_a[0], w_a[1], cur_buf, acc[2]);

            carregar_k128(tile_grp_base, kt_nxt * 128u, w_a);
            executar_k128(w_b[0], w_b[1], cur_buf, acc[3]);

            if (kt + 1u < 16u) {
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
            for (uint32_t reg = 0u; reg < 4u; ++reg) {
                const uint32_t l = (grupo << 2) + reg;
                if (l < M) {
                    const float n_l = lds_norm[l];
                    float sup_v = -INFINITY;
                    if (v_id < V) {
                        const float a_est = acc[nt][reg] * esc_v;
                        const float b_err =
                            fmaf(cota_v, n_l, fmaf(kPoda2EpsAbs, fabsf(a_est), kPoda2Piso)) * kPoda2Folga;
                        const float inf_v = a_est - b_err;
                        const float s_raw = a_est + b_err;
                        const bool ok_fin =
                            isfinite(n_l) && isfinite(a_est) && isfinite(b_err) &&
                            isfinite(inf_v) && isfinite(s_raw) &&
                            (fabsf(inf_v) <= kPoda2MaxFinitoBf16) &&
                            (fabsf(s_raw) <= kPoda2MaxFinitoBf16) &&
                            (fabsf(inf_v * output_multiplier) <= kPoda2MaxFinitoBf16) &&
                            (fabsf(s_raw * output_multiplier) <= kPoda2MaxFinitoBf16);
                        if (ok_fin) {
                            best_inf[reg] = fmaxf(best_inf[reg], inf_v);
                            sup_v = s_raw;
                        } else {
                            sup_v = NAN;
                        }
                    }
                    const float sup_t = reduzir_max_nan_linha16(sup_v);
                    if (off16 == 0u) {
                        tile_sup[uint64_t(l) * cap_tiles + t_id] = sup_t;
                    }
                }
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (uint32_t reg = 0u; reg < 4u; ++reg) {
        const uint32_t l = (grupo << 2) + reg;
        if (l < M) {
            lds.top_inf[l][wave_s * 16u + off16] = best_inf[reg];
        }
    }
    __syncthreads();

    for (uint32_t l = wave_s; l < M; l += NW) {
        extrair_top16_lds_wave64<2u>(
            lds.top_inf[l],
            lane,
            blk_ltop16 + (uint64_t(l) * n_blks + bid) * 16u
        );
    }
}

// @llmdoc Fase 2 CABECA-PODA Top-16: encontra o 16º maior limite inferior global `tau_16` em `blk_ltop16`
//         (`<= 4.864` floats/linha), aplica a transformação monotônica (`output_multiplier`, `softcap`) em BF16
//         e compacta tiles candidatos (`ord_sup >= ord_tau` ou não-finito) via `float4` + varredura DPP
//         (ZERO `atomicAdd`, ZERO `ds_bpermute`, `Grid = M`, `Block = 512`, `Occ = 2`, 0 spill).
__global__ __launch_bounds__(512, 2) void kernel_dflash2_lm_head_poda2_topk16_fase2_filtrar(
    const float* __restrict__ tile_sup,
    const float* __restrict__ blk_ltop16,
    int32_t* __restrict__ cand_tiles,
    int32_t* __restrict__ cand_cnt,
    uint32_t* __restrict__ workspace_erro_blks,
    uint32_t M,
    uint32_t n_tiles,
    uint32_t cap_tiles,
    uint32_t n_blks,
    uint32_t n_split,
    float output_multiplier,
    float softcap,
    float inv_softcap
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..7
    const uint32_t lane = tid & 63u;

    // Zera os `n_split` slots de erro para a Fase 3 (0 `hipMemsetAsync`, 0 data race).
    if (tok == 0u && tid < n_split) {
        workspace_erro_blks[tid] = 0u;
    }

    __shared__ uint64_t s_wave_top[8][16];
    __shared__ uint64_t s_tau_chave;
    __shared__ uint32_t s_wcnt[8];

    const uint32_t total_inf = n_blks * 16u;
    const float* row_ltop = blk_ltop16 + uint64_t(tok) * total_inf;
    const float* row_sup = tile_sup + uint64_t(tok) * cap_tiles;
    int32_t* row_cand = cand_tiles + uint64_t(tok) * cap_tiles;

    // 1. Encontra o 16º maior limite inferior global exato `tau_16` dentre `n_blks * 16` candidatos distintos.
    uint64_t top[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) top[k] = 0ull;

    for (uint32_t idx = tid; idx < total_inf; idx += 512u) {
        const float v = row_ltop[idx];
        if (isfinite(v)) {
            const uint64_t c = (uint64_t(f32_para_ord_u32(v)) << 32) | uint64_t(idx + 1u);
            inserir_top16_reg(top, c);
        }
    }

    #pragma unroll 1
    for (int r = 0; r < 16; ++r) {
        const uint64_t melhor = reduzir_max_u64_wave64(top[0]);
        if (lane == 0u) {
            s_wave_top[wave][r] = melhor;
        }
        if (melhor != 0ull && top[0] == melhor) {
            #pragma unroll
            for (int k = 0; k < 15; ++k) top[k] = top[k + 1];
            top[15] = 0ull;
        }
    }
    __syncthreads();

    if (wave == 0u) {
        uint64_t a = s_wave_top[lane >> 4][lane & 15u];
        uint64_t b = s_wave_top[4u + (lane >> 4)][lane & 15u];
        uint64_t tau_16_chave = 0ull;
        #pragma unroll 1
        for (int r = 0; r < 16; ++r) {
            const uint64_t cand = (a > b) ? a : b;
            const uint64_t melhor = reduzir_max_u64_wave64(cand);
            if (r == 15) {
                tau_16_chave = melhor;
            }
            if (melhor != 0ull) {
                if (a == melhor) {
                    a = 0ull;
                } else if (b == melhor) {
                    b = 0ull;
                }
            }
        }
        if (lane == 0u) {
            s_tau_chave = tau_16_chave;
        }
    }
    __syncthreads();

    const uint64_t tau_chave = s_tau_chave;
    bool manter_todos = (tau_chave == 0ull);
    uint16_t ord_tau = 0u;
    if (!manter_todos) {
        const float tau_16 = ord_u32_para_f32(uint32_t(tau_chave >> 32));
        if (!isfinite(tau_16)) {
            manter_todos = true;
        } else {
            uint32_t err_tau = 0u;
            const uint16_t raw_tau = aplicar_pos_lm_head_bf16(
                f32_para_bf16_rne(tau_16), output_multiplier, softcap, inv_softcap
            );
            ord_tau = bf16_para_chave_ord(raw_tau, err_tau);
            if (err_tau != 0u) {
                manter_todos = true;
            }
        }
    }

    // 2. Varre `tile_sup` em `float4` (`2048` tiles/iter) e compacta tiles sobreviventes em ordem crescente.
    const bool alinhado_f4 =
        ((reinterpret_cast<uintptr_t>(row_sup) & 15u) == 0u) && ((n_tiles & 3u) == 0u);
    uint32_t out_so_far = 0u;

    auto testar_sup = [&](float sup) -> bool {
        if (manter_todos || !isfinite(sup)) return true;
        uint32_t err_s = 0u;
        const uint16_t raw_s = aplicar_pos_lm_head_bf16(
            f32_para_bf16_rne(sup), output_multiplier, softcap, inv_softcap
        );
        const uint16_t ord_s = bf16_para_chave_ord(raw_s, err_s);
        return (err_s != 0u) || (ord_s >= ord_tau);
    };

    #pragma unroll 1
    for (uint32_t t_base = 0u; t_base < n_tiles; t_base += 2048u) {
        const uint32_t t0 = t_base + (tid << 2);
        bool e0 = false;
        bool e1 = false;
        bool e2 = false;
        bool e3 = false;
        if (alinhado_f4 && (t0 + 3u < n_tiles)) {
            const float4 s4 = reinterpret_cast<const float4*>(row_sup)[t0 >> 2];
            e0 = testar_sup(s4.x);
            e1 = testar_sup(s4.y);
            e2 = testar_sup(s4.z);
            e3 = testar_sup(s4.w);
        } else if (t0 < n_tiles) {
            e0 = testar_sup(row_sup[t0]);
            if (t0 + 1u < n_tiles) e1 = testar_sup(row_sup[t0 + 1u]);
            if (t0 + 2u < n_tiles) e2 = testar_sup(row_sup[t0 + 2u]);
            if (t0 + 3u < n_tiles) e3 = testar_sup(row_sup[t0 + 3u]);
        }
        const uint32_t cnt_th = uint32_t(e0) + uint32_t(e1) + uint32_t(e2) + uint32_t(e3);
        const uint32_t w_inc = varredura_inclusiva_wave64_u32(cnt_th, lane);
        const uint32_t w_exc = w_inc - cnt_th;
        if (lane == 63u) s_wcnt[wave] = w_inc;
        __syncthreads();

        uint32_t off_w = 0u;
        uint32_t blk_tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t wc = s_wcnt[w];
            if (w < wave) off_w += wc;
            blk_tot += wc;
        }
        if (blk_tot != 0u && cnt_th != 0u) {
            uint32_t dst = out_so_far + off_w + w_exc;
            if (e0) row_cand[dst++] = int32_t(t0 + 0u);
            if (e1) row_cand[dst++] = int32_t(t0 + 1u);
            if (e2) row_cand[dst++] = int32_t(t0 + 2u);
            if (e3) row_cand[dst++] = int32_t(t0 + 3u);
        }
        out_so_far += blk_tot;
        if (t_base + 2048u < n_tiles) __syncthreads();
    }

    if (tid == 0u) {
        cand_cnt[tok] = int32_t(out_so_far);
    }
}

// @llmdoc Fase 3 CABECA-PODA Top-16: refina SOMENTE os `cand_cnt[m]` tiles sobreviventes em BF16 exato
//         (`Grid = (n_split, M)`, `Block = 256`, `Occ = 4`, 100% capturável em HIP Graph lendo `cand_cnt[m]`
//         na GPU sem D2H), `x_reg[K_DIM/512]` em VGPRs, `carregar_u4_nt` em `peso_lm_head`, Top-16 em LDS
//         `s_wave_top[4][16]` (`<= 48` VGPRs, 0 spill) e saída direta em `workspace_chaves`/`workspace_erro_blks`.
//         Precisão numérica (`D-R28-4`): a redução FP32 da Fase 3 (`fmaf` em `dot_u4_bf16_acc` + DPP
//         `reduzir_soma_wave64`) pode diferir em até 1 ULP na fronteira BF16 em relação ao caminho denso
//         MFMA Split-K=4; isso afeta apenas o rascunho especulativo (verificado em silício MI300X com
//         736/736 IDs idênticos e `max_d=0.00000` em `M=1..16`), mantendo `δ=0` do target preservado integralmente.
template <uint32_t K_DIM>
__global__ __launch_bounds__(256, 4) void kernel_dflash2_lm_head_poda2_topk16_fase3_refinar_bf16(
    const uint16_t* __restrict__ oculto,
    const uint16_t* __restrict__ peso_lm_head,
    const int32_t* __restrict__ cand_tiles,
    const int32_t* __restrict__ cand_cnt,
    uint64_t* __restrict__ workspace_chaves,
    uint32_t* __restrict__ workspace_erro_blks,
    uint32_t M,
    uint32_t V,
    uint32_t cap_tiles,
    uint32_t n_split,
    float output_multiplier,
    float softcap,
    float inv_softcap
) {
    static_assert(K_DIM == kPoda2Q4K || K_DIM == kPoda2FnK, "K_DIM deve ser 2048 ou 2560");
    constexpr uint32_t ITERS = K_DIM / 512u;  // 4 (`2048`) ou 5 (`2560`)

    const uint32_t split = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (split >= n_split || m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;  // 0..3
    const uint32_t lane = tid & 63u;

    __shared__ uint64_t s_wave_top[4][16];
    __shared__ uint32_t s_wave_err[4];

    if (tid < 64u) {
        s_wave_top[tid >> 4][tid & 15u] = 0ull;
    }
    if (tid < 4u) {
        s_wave_err[tid] = 0u;
    }
    __syncthreads();

    const uint4* mx_u4 = reinterpret_cast<const uint4*>(oculto + uint64_t(m) * K_DIM);
    uint4 x_reg[ITERS];
    #pragma unroll
    for (uint32_t it = 0u; it < ITERS; ++it) {
        x_reg[it] = mx_u4[it * 64u + lane];
    }

    const uint32_t n_cand_raw = uint32_t(cand_cnt[m]);
    const uint32_t n_cand = (n_cand_raw <= cap_tiles) ? n_cand_raw : cap_tiles;
    const int32_t* row_cand = cand_tiles + uint64_t(m) * cap_tiles;
    const uint32_t total_linhas = n_cand << 4;
    const uint32_t stride_linhas = n_split << 2;

    uint64_t min_top16 = 0ull;
    uint32_t wave_err = 0u;

    #pragma unroll 1
    for (uint32_t idx = (split << 2) + wave; idx < total_linhas; idx += stride_linhas) {
        const uint32_t t_id = uint32_t(row_cand[idx >> 4]);
        const uint32_t v = (t_id << 4) | (idx & 15u);
        if (v >= V) continue;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(peso_lm_head + uint64_t(v) * K_DIM);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < ITERS; ++it) {
            acc = dot_u4_bf16_acc(x_reg[it], carregar_u4_nt(w_u4 + it * 64u + lane), acc);
        }
        acc = reduzir_soma_wave64(acc);
        if (lane == 0u) {
            const uint16_t raw = aplicar_pos_lm_head_bf16(
                f32_para_bf16_rne(acc), output_multiplier, softcap, inv_softcap
            );
            uint32_t err_tmp = 0u;
            const uint16_t ord = bf16_para_chave_ord(raw, err_tmp);
            wave_err |= err_tmp;
            const uint64_t chave = (uint64_t(ord) << 32) | uint64_t(0xffffffffu - v);
            if (chave > min_top16) {
                uint64_t* dst = s_wave_top[wave];
                dst[15] = chave;
                #pragma unroll
                for (int k = 15; k > 0; --k) {
                    if (dst[k] > dst[k - 1]) {
                        const uint64_t tmp = dst[k - 1];
                        dst[k - 1] = dst[k];
                        dst[k] = tmp;
                    }
                }
                min_top16 = dst[15];
            }
        }
    }

    if (lane == 0u) {
        s_wave_err[wave] = wave_err;
    }
    __syncthreads();

    if (wave == 0u) {
        uint64_t meu = s_wave_top[lane >> 4][lane & 15u];
        uint64_t venc = 0ull;
        #pragma unroll 1
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint64_t melhor = reduzir_max_u64_wave64(meu);
            if (lane == r) venc = melhor;
            if (melhor != 0ull && meu == melhor) meu = 0ull;
        }
        if (lane < 16u) {
            workspace_chaves[(size_t(m) * size_t(n_split) + size_t(split)) * 16u + size_t(lane)] = venc;
        }
        if (lane == 0u) {
            const uint32_t err_tot = s_wave_err[0] | s_wave_err[1] | s_wave_err[2] | s_wave_err[3];
            if (err_tot != 0u) {
                atomicOr(&workspace_erro_blks[split], 1u);
            }
        }
    }
}

}  // namespace

// =================================================================================================
// ABI C v4 (`extern "C"`) com validação fail-loud anterior a qualquer chamada HIP
// =================================================================================================

extern "C" uint32_t mk_dflash2_abi_versao() {
    return kDFlash2AbiVersao;
}

extern "C" int mk_dflash2_extrair_hc_mean_bf16(
    const uint16_t* entrada_hc,
    uint16_t* taps_cat,
    int N,
    int H,
    int hc_ramos,
    int col_offset,
    int stride_saida,
    void* stream_ptr
) {
    try {
        if (!entrada_hc || !taps_cat || N <= 0 || H <= 0 || (H % 16) != 0 ||
            hc_ramos < 1 || hc_ramos > 8 || col_offset < 0 || (col_offset % 8) != 0 ||
            stride_saida < col_offset + H || (stride_saida % 8) != 0) {
            return -1;
        }
        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
        if (hc_ramos == 4) {
            hipLaunchKernelGGL(
                kernel_dflash2_extrair_hc_mean4_bf16,
                dim3(uint32_t(N)), dim3(256u), 0, stream,
                entrada_hc, taps_cat, uint32_t(H), uint32_t(col_offset), uint32_t(stride_saida)
            );
        } else {
            hipLaunchKernelGGL(
                kernel_dflash2_extrair_hc_geral_bf16,
                dim3(uint32_t(N)), dim3(256u), 0, stream,
                entrada_hc, taps_cat, uint32_t(H), uint32_t(hc_ramos), uint32_t(col_offset), uint32_t(stride_saida)
            );
        }
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_copiar_tap_bf16(
    const uint16_t* entrada_tap,
    uint16_t* taps_cat,
    int N,
    int H,
    int col_offset,
    int stride_saida,
    void* stream_ptr
) {
    return mk_dflash2_extrair_hc_mean_bf16(
        entrada_tap, taps_cat, N, H, 1, col_offset, stride_saida, stream_ptr
    );
}

extern "C" int mk_dflash2_rmsnorm_bf16(
    const uint16_t* entrada,
    const uint16_t* peso,
    uint16_t* saida,
    int N,
    int H,
    float eps,
    void* stream_ptr
) {
    try {
        if (!entrada || !peso || !saida || N <= 0 || H <= 0 || (H % 16) != 0 ||
            !(eps > 0.0f) || !std::isfinite(eps)) {
            return -1;
        }
        hipLaunchKernelGGL(
            kernel_dflash2_rmsnorm_bf16,
            dim3(uint32_t(N)), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            entrada, peso, saida, uint32_t(H), eps
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_conv_pre_bf16(
    const uint16_t* oculto,
    const uint16_t* proj_din,
    const uint16_t* base_pre,
    uint16_t* saida,
    int B,
    int T,
    int H,
    void* stream_ptr
) {
    try {
        if (!oculto || !proj_din || !base_pre || !saida || oculto == saida ||
            B <= 0 || T < kDFlash2MinT || T > kDFlash2MaxT || H <= 0 || (H % kDFlash2ConvGrupo) != 0) {
            return -1;
        }
        hipLaunchKernelGGL(
            kernel_dflash2_conv_pre_bf16,
            dim3(uint32_t(B) * uint32_t(T)), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            oculto, proj_din, base_pre, saida, uint32_t(T), uint32_t(H)
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_conv_pos_add_rmsnorm_bf16(
    const uint16_t* oculto_sub,
    const uint16_t* proj_din,
    const uint16_t* base_pos,
    uint16_t* residual,
    const uint16_t* norm_peso,
    uint16_t* normed_out,
    int B,
    int T,
    int H,
    float eps,
    void* stream_ptr
) {
    try {
        if (!oculto_sub || !proj_din || !base_pos || !residual || oculto_sub == residual ||
            B <= 0 || T < kDFlash2MinT || T > kDFlash2MaxT || H <= 0 || (H % kDFlash2ConvGrupo) != 0) {
            return -1;
        }
        if (norm_peso != nullptr && (!normed_out || oculto_sub == normed_out || !(eps > 0.0f) || !std::isfinite(eps))) {
            return -1;
        }
        hipLaunchKernelGGL(
            kernel_dflash2_conv_pos_add_rmsnorm_bf16,
            dim3(uint32_t(B) * uint32_t(T)), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            oculto_sub, proj_din, base_pos, residual, norm_peso, normed_out,
            uint32_t(T), uint32_t(H), eps
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
    const uint16_t* kv_proj,
    const uint16_t* k_norm_peso,
    uint16_t* k_cache,
    uint16_t* v_cache,
    const int32_t* pos_ctx_dev,
    const int32_t* n_acc_dev,
    const int32_t* slot_ids_dev,
    int B,
    int B_max,
    int T_max,
    int W,
    int n_kv,
    int head_dim,
    float eps,
    float rope_theta,
    void* stream_ptr
) {
    try {
        if (!kv_proj || !k_norm_peso || !k_cache || !v_cache ||
            !pos_ctx_dev || !n_acc_dev || !slot_ids_dev ||
            B <= 0 || B_max < B || T_max <= 0 || W <= 0 || n_kv <= 0 || head_dim != kDFlash2HeadDim ||
            !(eps > 0.0f) || !std::isfinite(eps) || !(rope_theta > 0.0f) || !std::isfinite(rope_theta)) {
            return -1;
        }
        const float passo_log2 = float(-std::log2(double(rope_theta)) / 128.0);
        const uint32_t grid_t = uint32_t(T_max < W ? T_max : W);
        hipLaunchKernelGGL(
            kernel_dflash2_kv_ctx_norm_rope_scatter_dev_bf16,
            dim3(grid_t, uint32_t(n_kv), uint32_t(B)), dim3(64u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            kv_proj, k_norm_peso, k_cache, v_cache, pos_ctx_dev, n_acc_dev, slot_ids_dev,
            uint32_t(B_max), uint32_t(T_max), uint32_t(W), uint32_t(n_kv), eps, passo_log2
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_qkv_norm_rope_dev_bf16(
    const uint16_t* qkv,
    const uint16_t* q_norm_peso,
    const uint16_t* k_norm_peso,
    uint16_t* q_out,
    uint16_t* k_ruido,
    uint16_t* v_ruido,
    const int32_t* pos_bloco_dev,
    int B,
    int T,
    int n_q,
    int n_kv,
    int head_dim,
    float eps,
    float rope_theta,
    void* stream_ptr
) {
    try {
        if (!qkv || !q_norm_peso || !k_norm_peso || !q_out || !k_ruido || !v_ruido || !pos_bloco_dev ||
            B <= 0 || T < kDFlash2MinT || T > kDFlash2MaxT ||
            n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0 || head_dim != kDFlash2HeadDim ||
            !(eps > 0.0f) || !std::isfinite(eps) || !(rope_theta > 0.0f) || !std::isfinite(rope_theta)) {
            return -1;
        }
        const float passo_log2 = float(-std::log2(double(rope_theta)) / 128.0);
        hipLaunchKernelGGL(
            kernel_dflash2_qkv_norm_rope_dev_bf16,
            dim3(uint32_t(n_q + 2 * n_kv), uint32_t(T), uint32_t(B)), dim3(64u), 0,
            reinterpret_cast<hipStream_t>(stream_ptr),
            qkv, q_norm_peso, k_norm_peso, q_out, k_ruido, v_ruido, pos_bloco_dev,
            uint32_t(T), uint32_t(n_q), uint32_t(n_kv), eps, passo_log2
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_attn_swa_dev_bf16(
    const uint16_t* q_in,
    const uint16_t* k_ruido,
    const uint16_t* v_ruido,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    uint16_t* saida,
    const int32_t* pos_bloco_dev,
    const int32_t* slot_ids_dev,
    int B,
    int B_max,
    int T,
    int W,
    int n_q,
    int n_kv,
    int head_dim,
    int is_causal,
    float escala,
    void* stream_ptr
) {
    try {
        if (!q_in || !k_ruido || !v_ruido || !k_cache || !v_cache || !saida ||
            !pos_bloco_dev || !slot_ids_dev ||
            B <= 0 || B_max < B || T < kDFlash2MinT || T > kDFlash2MaxT || W <= 0 ||
            n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0 || head_dim != kDFlash2HeadDim ||
            (is_causal != 0 && is_causal != 1) || !(escala > 0.0f) || !std::isfinite(escala)) {
            return -1;
        }
        hipLaunchKernelGGL(
            kernel_dflash2_attn_swa_dev_bf16,
            dim3(uint32_t(n_q), uint32_t(T), uint32_t(B)), dim3(256u), 0,
            reinterpret_cast<hipStream_t>(stream_ptr),
            q_in, k_ruido, v_ruido, k_cache, v_cache, saida, pos_bloco_dev, slot_ids_dev,
            uint32_t(B_max), uint32_t(T), uint32_t(W), uint32_t(n_q), uint32_t(n_kv),
            uint32_t(is_causal), escala
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_attn_swa_splitkv_dev_bf16(
    const uint16_t* q_in,
    const uint16_t* k_ruido,
    const uint16_t* v_ruido,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    uint16_t* saida,
    float* split_o_scratch,
    float* split_ml_scratch,
    const int32_t* pos_bloco_dev,
    const int32_t* slot_ids_dev,
    int B,
    int B_max,
    int T,
    int W,
    int n_q,
    int n_kv,
    int head_dim,
    int is_causal,
    int max_splits,
    float escala,
    void* stream_ptr
) {
    try {
        if (!q_in || !k_ruido || !v_ruido || !k_cache || !v_cache || !saida ||
            !split_o_scratch || !split_ml_scratch || !pos_bloco_dev || !slot_ids_dev ||
            saida == q_in || saida == k_ruido || saida == v_ruido ||
            saida == k_cache || saida == v_cache || split_o_scratch == split_ml_scratch ||
            B <= 0 || B_max < B || T < kDFlash2MinT || T > kDFlash2MaxT || W <= 0 ||
            n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0 || head_dim != kDFlash2HeadDim ||
            (is_causal != 0 && is_causal != 1) ||
            max_splits < 1 || max_splits > int(kDFlash2MaxSplitsAttn) ||
            !(escala > 0.0f) || !std::isfinite(escala)) {
            return -1;
        }
        const uint32_t uB = uint32_t(B);
        const uint32_t uT = uint32_t(T);
        const uint32_t uW = uint32_t(W);
        const uint32_t uNq = uint32_t(n_q);
        const uint32_t uNkv = uint32_t(n_kv);
        const uint32_t gqa = uNq / uNkv;
        const uint32_t m_q = gqa * uT;
        const uint32_t n_m_blks = (m_q + 31u) >> 5;
        const uint32_t base_ctas = n_m_blks * uB * uNkv;
        uint32_t n_splits = (256u + base_ctas - 1u) / base_ctas;
        if (n_splits < 1u) n_splits = 1u;
        const uint32_t n_tiles_max = (uW + uT + 15u) >> 4;
        if (n_splits > n_tiles_max) n_splits = n_tiles_max;
        if (n_splits > uint32_t(max_splits)) n_splits = uint32_t(max_splits);

        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
        hipLaunchKernelGGL(
            kernel_dflash2_attn_swa_splitkv_fase1_bf16,
            dim3(n_m_blks, n_splits, uB * uNkv), dim3(256u), 0, stream,
            q_in, k_ruido, v_ruido, k_cache, v_cache, saida, split_o_scratch, split_ml_scratch,
            pos_bloco_dev, slot_ids_dev,
            uint32_t(B_max), uT, uW, uNq, uNkv, uint32_t(is_causal), n_splits, escala
        );
        const hipError_t err1 = hipGetLastError();
        if (err1 != hipSuccess) return int(err1);

        if (n_splits > 1u) {
            hipLaunchKernelGGL(
                kernel_dflash2_attn_swa_splitkv_fase2_bf16,
                dim3(uNq, uT, uB), dim3(64u), 0, stream,
                split_o_scratch, split_ml_scratch, saida, uT, uNq, n_splits
            );
        }
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_swiglu_bf16(
    const uint16_t* gate_up,
    uint16_t* saida,
    int N,
    int I,
    void* stream_ptr
) {
    try {
        if (!gate_up || !saida || N <= 0 || I <= 0 || (I % 16) != 0) {
            return -1;
        }
        const uint32_t n_u4 = uint32_t(I) >> 3;
        const uint32_t blocos_i = (n_u4 + 255u) / 256u;
        hipLaunchKernelGGL(
            kernel_dflash2_swiglu_bf16,
            dim3(uint32_t(N), blocos_i), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            gate_up, saida, uint32_t(I)
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_topk16_bf16(
    const uint16_t* logits,
    int32_t* cand_ids,
    float* cand_vals,
    int32_t* erro_out,
    int M,
    int V,
    void* stream_ptr
) {
    try {
        if (!logits || !cand_ids || !cand_vals || M <= 0 || V < kDFlash2SeletorTopK) {
            return -1;
        }
        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
        if (erro_out != nullptr) {
            const hipError_t err_ms = hipMemsetAsync(erro_out, 0, sizeof(int32_t), stream);
            if (err_ms != hipSuccess) return int(err_ms);
        }
        hipLaunchKernelGGL(
            kernel_dflash2_topk16_bf16,
            dim3(uint32_t(M)), dim3(512u), 0, stream,
            logits, cand_ids, cand_vals, erro_out, uint32_t(V)
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_seletor_walk_dev(
    const int32_t* ids_ancora_dev,
    const int32_t* cand_ids,
    const float* cand_vals,
    const uint16_t* h_proj,
    const uint16_t* predecessor_codebook,
    const uint16_t* successor_codebook,
    const float* temps_dev,
    const float* uniforms_dev,
    const int32_t* greedy_mask_dev,
    int32_t* ids_bloco_out,
    float* q_probs_out,
    int B,
    int T,
    int V,
    int rank,
    int top_k,
    void* stream_ptr
) {
    try {
        if (!ids_ancora_dev || !cand_ids || !cand_vals || !h_proj ||
            !predecessor_codebook || !successor_codebook ||
            !temps_dev || !uniforms_dev || !greedy_mask_dev ||
            !ids_bloco_out || !q_probs_out ||
            B <= 0 || T < kDFlash2MinT || T > kDFlash2MaxT ||
            V < kDFlash2SeletorTopK || rank != kDFlash2SeletorRank || top_k != kDFlash2SeletorTopK) {
            return -1;
        }
        hipLaunchKernelGGL(
            kernel_dflash2_seletor_walk_dev,
            dim3(uint32_t(B)), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            ids_ancora_dev, cand_ids, cand_vals, h_proj,
            predecessor_codebook, successor_codebook,
            temps_dev, uniforms_dev, greedy_mask_dev,
            ids_bloco_out, q_probs_out, uint32_t(T), uint32_t(V)
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_preparar_entrada_bloco_dev(
    const int32_t* ids_ancora_dev,
    const uint16_t* embed_tokens,
    int32_t* ids_entrada_out,
    uint16_t* oculto_out,
    int B,
    int T,
    int H,
    int V,
    int mask_token_id,
    float escala_emb,
    void* stream_ptr
) {
    try {
        if (!ids_ancora_dev || !embed_tokens || !ids_entrada_out || !oculto_out ||
            B <= 0 || T < kDFlash2MinT || T > kDFlash2MaxT ||
            H <= 0 || (H % 16) != 0 || V <= 0 || mask_token_id < 0 || mask_token_id >= V ||
            !(escala_emb > 0.0f) || !std::isfinite(escala_emb)) {
            return -1;
        }
        hipLaunchKernelGGL(
            kernel_dflash2_preparar_entrada_bloco_dev,
            dim3(uint32_t(B) * uint32_t(T)), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            ids_ancora_dev, embed_tokens, ids_entrada_out, oculto_out,
            uint32_t(T), uint32_t(H), uint32_t(V), int32_t(mask_token_id), escala_emb
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_gemm_skinny_bf16(
    const uint16_t* A,
    const uint16_t* W,
    uint16_t* C,
    int M,
    int N,
    int K,
    void* stream_ptr
) {
    try {
        if (!A || !W || !C || A == C || W == C ||
            M <= 0 || M > kDFlash2MaxMSkinny || N <= 0 || K < 16 || (K % 16) != 0) {
            return -1;
        }
        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
        const uint32_t uM = uint32_t(M);
        const uint32_t uN = uint32_t(N);
        const uint32_t uK = uint32_t(K);

        if (uM == 1u) {
            const uint32_t gx4 = (uN + 3u) >> 2;
            hipLaunchKernelGGL(
                kernel_dflash2_gemm_m1_bf16,
                dim3(gx4), dim3(256u), 0, stream,
                A, W, C, uN, uK
            );
            return int(hipGetLastError());
        }

        const uint32_t gx16 = (uN + 15u) >> 4;
        if (uM <= 32u && uN <= 3072u && (uK & 511u) == 0u) {
            if (uM <= 16u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_dflash2_gemm_sk16_bf16<1u>),
                    dim3(gx16), dim3(1024u), 0, stream,
                    A, W, C, uM, uN, uK
                );
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_dflash2_gemm_sk16_bf16<2u>),
                    dim3(gx16), dim3(1024u), 0, stream,
                    A, W, C, uM, uN, uK
                );
            }
            return int(hipGetLastError());
        }

        if (uM <= 16u && uN > 3072u && (uK & 511u) == 0u) {
            if (uM <= 4u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_dflash2_gemm_sk8_k512_bf16<4u>),
                    dim3(gx16), dim3(512u), 0, stream,
                    A, W, C, uM, uN, uK
                );
            } else if (uM <= 8u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_dflash2_gemm_sk8_k512_bf16<8u>),
                    dim3(gx16), dim3(512u), 0, stream,
                    A, W, C, uM, uN, uK
                );
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_dflash2_gemm_sk8_k512_bf16<16u>),
                    dim3(gx16), dim3(512u), 0, stream,
                    A, W, C, uM, uN, uK
                );
            }
            return int(hipGetLastError());
        }

        if (uM > 32u && uN <= 3072u && (uK & 255u) == 0u) {
            hipLaunchKernelGGL(
                kernel_dflash2_gemm_sk8_k256_m64_bf16,
                dim3(gx16), dim3(512u), 0, stream,
                A, W, C, uM, uN, uK
            );
            return int(hipGetLastError());
        }

        if (uN > 3072u && (uK & 255u) == 0u) {
            const uint32_t gx32 = (uN + 31u) >> 5;
            if (uM <= 32u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_dflash2_gemm_sk4n2_k256_bf16<2u>),
                    dim3(gx32), dim3(512u), 0, stream,
                    A, W, C, uM, uN, uK
                );
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_dflash2_gemm_sk4n2_k256_bf16<4u>),
                    dim3(gx32), dim3(512u), 0, stream,
                    A, W, C, uM, uN, uK
                );
            }
            return int(hipGetLastError());
        }

        const uint32_t gy16 = (uM + 15u) >> 4;
        hipLaunchKernelGGL(
            kernel_dflash2_gemm_mfma_fallback_bf16,
            dim3(gx16, gy16), dim3(256u), 0, stream,
            A, W, C, uM, uN, uK
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_gemm_gate_up_swiglu_bf16(
    const uint16_t* A,
    const uint16_t* W_gate_up,
    uint16_t* saida,
    int M,
    int I,
    int K,
    void* stream_ptr
) {
    try {
        if (!A || !W_gate_up || !saida || A == saida || W_gate_up == saida ||
            M <= 0 || M > kDFlash2MaxMSkinny || I < 16 || (I % 16) != 0 || K < 16 || (K % 16) != 0) {
            return -1;
        }
        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
        const uint32_t uM = uint32_t(M);
        const uint32_t uI = uint32_t(I);
        const uint32_t uK = uint32_t(K);
        const uint32_t gi16 = uI >> 4;

        if (uM <= 32u && (uK & 255u) == 0u) {
            if (uM <= 16u) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_dflash2_gate_up_swiglu_sk4_k256_bf16<1u>),
                    dim3(gi16), dim3(512u), 0, stream,
                    A, W_gate_up, saida, uM, uI, uK
                );
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kernel_dflash2_gate_up_swiglu_sk4_k256_bf16<2u>),
                    dim3(gi16), dim3(512u), 0, stream,
                    A, W_gate_up, saida, uM, uI, uK
                );
            }
            return int(hipGetLastError());
        }

        if (uM > 32u && (uK & 127u) == 0u) {
            hipLaunchKernelGGL(
                kernel_dflash2_gate_up_swiglu_sk4_k128_m64_bf16,
                dim3(gi16), dim3(512u), 0, stream,
                A, W_gate_up, saida, uM, uI, uK
            );
            return int(hipGetLastError());
        }

        const uint32_t gy16 = (uM + 15u) >> 4;
        hipLaunchKernelGGL(
            kernel_dflash2_gate_up_swiglu_fallback_bf16,
            dim3(gi16, gy16), dim3(256u), 0, stream,
            A, W_gate_up, saida, uM, uI, uK
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_lm_head_topk16_bf16(
    const uint16_t* oculto,
    const uint16_t* peso_lm_head,
    uint64_t* workspace_chaves,
    uint32_t* workspace_erro_blks,
    int32_t* cand_ids,
    float* cand_vals,
    int32_t* erro_out,
    int M,
    int V,
    int K,
    int max_blks,
    float output_multiplier,
    float softcap,
    void* stream_ptr
) {
    try {
        if (!oculto || !peso_lm_head || !workspace_chaves || !workspace_erro_blks ||
            !cand_ids || !cand_vals ||
            M <= 0 || M > kDFlash2MaxMSkinny || V < kDFlash2SeletorTopK ||
            K < 64 || (K % 64) != 0 ||
            !std::isfinite(output_multiplier) || !std::isfinite(softcap) || softcap < 0.0f) {
            return -1;
        }
        const uint32_t uM = uint32_t(M);
        const uint32_t uV = uint32_t(V);
        const uint32_t uK = uint32_t(K);
        const uint32_t n_tiles_tot = (uV + 15u) >> 4;
        const uint32_t n_blks = (n_tiles_tot < kDFlash2MaxBlksLmHead) ? n_tiles_tot : kDFlash2MaxBlksLmHead;
        if (max_blks < int(n_blks)) {
            return -1;
        }

        const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

        if (uM <= 16u && (uK & 255u) == 0u) {
            hipLaunchKernelGGL(
                kernel_dflash2_lm_head_topk16_fase1_sk4_k256_bf16,
                dim3(n_blks), dim3(1024u), 0, stream,
                oculto, peso_lm_head, workspace_chaves, workspace_erro_blks,
                uM, uV, uK, n_blks, output_multiplier, softcap, inv_softcap
            );
        } else if (uM <= 16u && (uK & 127u) == 0u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_dflash2_lm_head_topk16_fase1_bf16<1u>),
                dim3(n_blks), dim3(1024u), 0, stream,
                oculto, peso_lm_head, workspace_chaves, workspace_erro_blks,
                uM, uV, uK, n_blks, output_multiplier, softcap, inv_softcap
            );
        } else if (uM <= 32u && (uK & 127u) == 0u) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_dflash2_lm_head_topk16_fase1_bf16<2u>),
                dim3(n_blks), dim3(1024u), 0, stream,
                oculto, peso_lm_head, workspace_chaves, workspace_erro_blks,
                uM, uV, uK, n_blks, output_multiplier, softcap, inv_softcap
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_dflash2_lm_head_topk16_fase1_bf16<4u>),
                dim3(n_blks), dim3(1024u), 0, stream,
                oculto, peso_lm_head, workspace_chaves, workspace_erro_blks,
                uM, uV, uK, n_blks, output_multiplier, softcap, inv_softcap
            );
        }
        const hipError_t err1 = hipGetLastError();
        if (err1 != hipSuccess) {
            return int(err1);
        }

        hipLaunchKernelGGL(
            kernel_dflash2_lm_head_topk16_fase2,
            dim3(uM), dim3(512u), 0, stream,
            workspace_chaves, workspace_erro_blks, cand_ids, cand_vals, erro_out, n_blks
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_verificar_bloco_dev(
    const uint16_t* logits_alvo_bf16,
    const int32_t* ids_bloco_draft,
    const int32_t* cand_ids_draft,
    const float* q_probs_draft,
    const float* temps_dev,
    const float* top_p_dev,
    const int32_t* top_k_dev,
    const float* min_p_dev,
    const int32_t* greedy_mask_dev,
    const float* uniforms_verif_dev,
    const int32_t* pos_bloco_atual_dev,
    uint32_t* hist_bf16_scratch,
    float* aux_p_cand_scratch,
    int32_t* aux_tok_scratch,
    float* aux_p_draft_scratch,
    int32_t* tokens_aceitos_out,
    int32_t* num_aceitos_out,
    int32_t* ids_ancora_prox_out,
    int32_t* pos_ctx_prox_out,
    int32_t* pos_bloco_prox_out,
    int32_t* n_acc_prox_out,
    int32_t* erro_out,
    int B,
    int T,
    int V,
    int K,
    int modo_verif,
    void* stream_ptr
) {
    try {
        if (!logits_alvo_bf16 || !ids_bloco_draft || !cand_ids_draft || !q_probs_draft ||
            !temps_dev || !top_p_dev || !top_k_dev || !min_p_dev || !greedy_mask_dev ||
            !uniforms_verif_dev || !hist_bf16_scratch || !aux_p_cand_scratch ||
            !aux_tok_scratch || !aux_p_draft_scratch || !tokens_aceitos_out ||
            !num_aceitos_out || !ids_ancora_prox_out || !erro_out) {
            return -1;
        }
        const bool tem_pos = (pos_bloco_atual_dev != nullptr);
        if ((pos_ctx_prox_out != nullptr) != tem_pos ||
            (pos_bloco_prox_out != nullptr) != tem_pos ||
            (n_acc_prox_out != nullptr) != tem_pos) {
            return -1;
        }
        if ((reinterpret_cast<uintptr_t>(hist_bf16_scratch) & 15u) != 0u) {
            return -1;
        }
        if (B <= 0 || B > kDFlash2MaxBVerif || T < kDFlash2MinT || T > kDFlash2MaxT ||
            V <= 0 || K <= 0 || K > kDFlash2SeletorTopK ||
            (modo_verif != 0 && modo_verif != 1)) {
            return -1;
        }
        if (tokens_aceitos_out == ids_bloco_draft ||
            num_aceitos_out == ids_ancora_prox_out ||
            num_aceitos_out == erro_out ||
            ids_ancora_prox_out == erro_out) {
            return -1;
        }
        if (tem_pos && (pos_ctx_prox_out == pos_bloco_prox_out ||
                        pos_ctx_prox_out == n_acc_prox_out ||
                        pos_bloco_prox_out == n_acc_prox_out ||
                        pos_ctx_prox_out == erro_out ||
                        pos_bloco_prox_out == erro_out ||
                        n_acc_prox_out == erro_out)) {
            return -1;
        }

        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
        const uint32_t uB = uint32_t(B);
        const uint32_t uT = uint32_t(T);
        const uint32_t uV = uint32_t(V);
        const uint32_t uK = uint32_t(K);
        const uint32_t uModo = uint32_t(modo_verif);

        hipLaunchKernelGGL(
            kernel_dflash2_verificar_bloco_fase1_bf16,
            dim3(uB * uT), dim3(1024u), 0, stream,
            logits_alvo_bf16, ids_bloco_draft, cand_ids_draft,
            temps_dev, top_p_dev, top_k_dev, min_p_dev, greedy_mask_dev, uniforms_verif_dev,
            hist_bf16_scratch, aux_p_cand_scratch, aux_tok_scratch, aux_p_draft_scratch,
            uT, uV, uK
        );
        const hipError_t err1 = hipGetLastError();
        if (err1 != hipSuccess) return int(err1);

        hipLaunchKernelGGL(
            kernel_dflash2_verificar_bloco_fase2,
            dim3(1u), dim3(64u), 0, stream,
            ids_bloco_draft, cand_ids_draft, q_probs_draft,
            temps_dev, greedy_mask_dev, uniforms_verif_dev, pos_bloco_atual_dev,
            aux_p_cand_scratch, aux_tok_scratch, aux_p_draft_scratch,
            tokens_aceitos_out, num_aceitos_out, ids_ancora_prox_out,
            pos_ctx_prox_out, pos_bloco_prox_out, n_acc_prox_out, erro_out,
            uB, uT, uK, uModo
        );
        const hipError_t err2 = hipGetLastError();
        if (err2 != hipSuccess) return int(err2);

        // Fase 3 (`Grid = B`, `1..8` WGs): amostra o único resíduo necessário em ambos os modos (escala=1.0 ou rho_tau).
        hipLaunchKernelGGL(
            kernel_dflash2_verificar_bloco_fase3_residuo_bf16,
            dim3(uB), dim3(1024u), 0, stream,
            logits_alvo_bf16, cand_ids_draft, q_probs_draft,
            temps_dev, min_p_dev, uniforms_verif_dev,
            hist_bf16_scratch, aux_tok_scratch, aux_p_draft_scratch,
            num_aceitos_out, tokens_aceitos_out, ids_ancora_prox_out,
            uT, uV, uK
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_verificar_greedy_dev(
    const int32_t* alvos_argmax_dev,
    const int32_t* ids_bloco_draft,
    const int32_t* pos_bloco_atual_dev,
    int32_t* tokens_aceitos_out,
    int32_t* num_aceitos_out,
    int32_t* ids_ancora_prox_out,
    int32_t* pos_ctx_prox_out,
    int32_t* pos_bloco_prox_out,
    int32_t* n_acc_prox_out,
    int32_t* erro_out,
    int B,
    int T,
    int V,
    void* stream_ptr
) {
    try {
        if (!alvos_argmax_dev || !ids_bloco_draft || !tokens_aceitos_out ||
            !num_aceitos_out || !ids_ancora_prox_out || !erro_out) {
            return -1;
        }
        const bool tem_pos = (pos_bloco_atual_dev != nullptr);
        if ((pos_ctx_prox_out != nullptr) != tem_pos ||
            (pos_bloco_prox_out != nullptr) != tem_pos ||
            (n_acc_prox_out != nullptr) != tem_pos) {
            return -1;
        }
        if (B <= 0 || B > kDFlash2MaxBVerif || T < kDFlash2MinT || T > kDFlash2MaxT || V <= 0) {
            return -1;
        }
        if (tokens_aceitos_out == ids_bloco_draft ||
            tokens_aceitos_out == alvos_argmax_dev ||
            num_aceitos_out == ids_ancora_prox_out ||
            num_aceitos_out == erro_out ||
            ids_ancora_prox_out == erro_out) {
            return -1;
        }
        if (tem_pos && (pos_ctx_prox_out == pos_bloco_prox_out ||
                        pos_ctx_prox_out == n_acc_prox_out ||
                        pos_bloco_prox_out == n_acc_prox_out ||
                        pos_ctx_prox_out == erro_out ||
                        pos_bloco_prox_out == erro_out ||
                        n_acc_prox_out == erro_out)) {
            return -1;
        }

        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
        hipLaunchKernelGGL(
            kernel_dflash2_verificar_greedy_dev,
            dim3(1u), dim3(64u), 0, stream,
            alvos_argmax_dev, ids_bloco_draft, pos_bloco_atual_dev,
            tokens_aceitos_out, num_aceitos_out, ids_ancora_prox_out,
            pos_ctx_prox_out, pos_bloco_prox_out, n_acc_prox_out, erro_out,
            uint32_t(B), uint32_t(T), uint32_t(V)
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_dflash2_empacotar_d2h_dev(
    const int32_t* tokens_aceitos,
    const int32_t* num_aceitos,
    const int32_t* erro_verif,
    const int32_t* ids_bloco_out,
    const int32_t* erro_topk,
    int32_t* pacote_out,
    int B,
    int T,
    void* stream_ptr
) {
    try {
        if (!tokens_aceitos || !num_aceitos || !erro_verif || !ids_bloco_out || !erro_topk || !pacote_out) {
            return -1;
        }
        if (B <= 0 || B > 8 || T < kDFlash2MinT || T > kDFlash2MaxT) {
            return -1;
        }
        if (pacote_out == tokens_aceitos || pacote_out == num_aceitos ||
            pacote_out == erro_verif || pacote_out == ids_bloco_out || pacote_out == erro_topk) {
            return -1;
        }
        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
        hipLaunchKernelGGL(
            kernel_dflash2_empacotar_d2h_dev,
            dim3(1u), dim3(256u), 0, stream,
            tokens_aceitos, num_aceitos, erro_verif, ids_bloco_out, erro_topk, pacote_out,
            uint32_t(B), uint32_t(T)
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}

// @llmdoc Entrada C ABI v6 da CABECA-PODA Top-16 (`poda2`, pipeline 4 fases 100% HIP-Graph-safe sem D2H):
//         Fase 1 (INT8 NT + cotas rigorosas), Fase 2 (limiar `tau_16` + compactação DPP), Fase 3 (refino BF16
//         apenas nos tiles candidatos via `kernel_dflash2_lm_head_poda2_topk16_fase3_refinar_bf16`) e Fase 4
//         (finalização Top-16). Faz fallback automático para `mk_dflash2_lm_head_topk16_bf16` quando `poda2`
//         não se aplica (`w_q8/w_escala/w_cota` nulos, `M > 16`, `output_multiplier <= 0` ou layout incompatível).
//         Precisão numérica (`D-R28-4`): a redução FP32 da Fase 3 (`fmaf` + DPP) pode diferir em até 1 ULP na
//         fronteira BF16 em relação ao caminho denso MFMA Split-K=4; isso afeta apenas o rascunho especulativo
//         (verificado em silício MI300X com 736/736 IDs idênticos e `max_d=0.00000` em `M=1..16`), com `δ=0`
//         do modelo alvo preservado integralmente.
extern "C" int mk_dflash2_lm_head_poda2_topk16_bf16(
    const uint16_t* oculto,
    const uint16_t* peso_lm_head,
    const void* w_q8,
    const float* w_escala,
    const float* w_cota,
    float* tile_sup_scratch,
    float* blk_ltop16_scratch,
    int32_t* cand_tiles_scratch,
    int32_t* cand_cnt_scratch,
    uint64_t* workspace_chaves,
    uint32_t* workspace_erro_blks,
    int32_t* cand_ids,
    float* cand_vals,
    int32_t* erro_out,
    int M,
    int V,
    int K,
    int max_blks,
    int cap_tiles,
    int layout_q8,
    float output_multiplier,
    float softcap,
    void* stream_ptr
) {
    try {
        if (!oculto || !peso_lm_head || !workspace_chaves || !workspace_erro_blks ||
            !cand_ids || !cand_vals ||
            M <= 0 || M > kDFlash2MaxMSkinny || V < kDFlash2SeletorTopK ||
            K < 64 || (K % 64) != 0 ||
            (layout_q8 != 0 && layout_q8 != 1) ||
            !std::isfinite(output_multiplier) || !std::isfinite(softcap) || softcap < 0.0f) {
            return -1;
        }

        const bool layout_fn_ok = (K == int(kPoda2FnK)) && (layout_q8 == 1) && ((V % 16) == 0);
        const bool layout_q4_ok = (K == int(kPoda2Q4K)) && (layout_q8 == 0);
        const bool pode_poda2 =
            (w_q8 != nullptr) && (w_escala != nullptr) && (w_cota != nullptr) &&
            (M <= kDFlash2MaxMPoda2) && (output_multiplier > 0.0f) &&
            (layout_fn_ok || layout_q4_ok);

        if (!pode_poda2) {
            return mk_dflash2_lm_head_topk16_bf16(
                oculto, peso_lm_head, workspace_chaves, workspace_erro_blks,
                cand_ids, cand_vals, erro_out, M, V, K, max_blks,
                output_multiplier, softcap, stream_ptr
            );
        }

        const uint32_t uM = uint32_t(M);
        const uint32_t uV = uint32_t(V);
        const uint32_t n_tiles = (uV + 15u) >> 4;
        const uint32_t n_blks = (n_tiles < kDFlash2MaxBlksLmHead) ? n_tiles : kDFlash2MaxBlksLmHead;
        if (!tile_sup_scratch || !blk_ltop16_scratch || !cand_tiles_scratch || !cand_cnt_scratch ||
            max_blks < int(n_blks) || cap_tiles < int(n_tiles)) {
            return -1;
        }

        const uint32_t uCapTiles = uint32_t(cap_tiles);
        const uint32_t n_split_alvo = (uM <= 8u) ? 32u : 16u;
        const uint32_t n_split = (n_split_alvo < uint32_t(max_blks)) ? n_split_alvo : uint32_t(max_blks);
        const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

        // Fase 1: leitura INT8 NT + cota superior por tile + Top-16 limites inferiores distintos por bloco.
        if (layout_fn_ok) {
            const uint8_t* q8_fn = reinterpret_cast<const uint8_t*>(w_q8);
            if (uM <= 8u) {
                hipLaunchKernelGGL(
                    kernel_dflash2_lm_head_poda2_fn_l8_fase1_i8,
                    dim3(n_blks), dim3(1024u), 0, stream,
                    oculto, q8_fn, w_escala, w_cota, tile_sup_scratch, blk_ltop16_scratch,
                    uM, uV, n_tiles, uCapTiles, n_blks, output_multiplier
                );
            } else {
                hipLaunchKernelGGL(
                    kernel_dflash2_lm_head_poda2_fn_l16_fase1_i8,
                    dim3(n_blks), dim3(1024u), 0, stream,
                    oculto, q8_fn, w_escala, w_cota, tile_sup_scratch, blk_ltop16_scratch,
                    uM, uV, n_tiles, uCapTiles, n_blks, output_multiplier
                );
            }
        } else {
            const int8_t* q8_q4 = reinterpret_cast<const int8_t*>(w_q8);
            if (uM <= 8u) {
                hipLaunchKernelGGL(
                    kernel_dflash2_lm_head_poda2_q4_l8_fase1_i8,
                    dim3(n_blks), dim3(1024u), 0, stream,
                    oculto, q8_q4, w_escala, w_cota, tile_sup_scratch, blk_ltop16_scratch,
                    uM, uV, n_tiles, uCapTiles, n_blks, output_multiplier
                );
            } else {
                hipLaunchKernelGGL(
                    kernel_dflash2_lm_head_poda2_q4_l16_fase1_i8,
                    dim3(n_blks), dim3(512u), 0, stream,
                    oculto, q8_q4, w_escala, w_cota, tile_sup_scratch, blk_ltop16_scratch,
                    uM, uV, n_tiles, uCapTiles, n_blks, output_multiplier
                );
            }
        }
        const hipError_t err1 = hipGetLastError();
        if (err1 != hipSuccess) return int(err1);

        // Fase 2: seleciona 16º maior `tau_16` exato, compacta tiles sobreviventes e zera `workspace_erro_blks`.
        hipLaunchKernelGGL(
            kernel_dflash2_lm_head_poda2_topk16_fase2_filtrar,
            dim3(uM), dim3(512u), 0, stream,
            tile_sup_scratch, blk_ltop16_scratch, cand_tiles_scratch, cand_cnt_scratch,
            workspace_erro_blks, uM, n_tiles, uCapTiles, n_blks, n_split,
            output_multiplier, softcap, inv_softcap
        );
        const hipError_t err2 = hipGetLastError();
        if (err2 != hipSuccess) return int(err2);

        // Fase 3: refina somente os tiles candidatos em BF16 exato (lendo `cand_cnt[m]` na GPU -> HIP Graph safe).
        if (layout_fn_ok) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_dflash2_lm_head_poda2_topk16_fase3_refinar_bf16<kPoda2FnK>),
                dim3(n_split, uM), dim3(256u), 0, stream,
                oculto, peso_lm_head, cand_tiles_scratch, cand_cnt_scratch,
                workspace_chaves, workspace_erro_blks, uM, uV, uCapTiles, n_split,
                output_multiplier, softcap, inv_softcap
            );
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_dflash2_lm_head_poda2_topk16_fase3_refinar_bf16<kPoda2Q4K>),
                dim3(n_split, uM), dim3(256u), 0, stream,
                oculto, peso_lm_head, cand_tiles_scratch, cand_cnt_scratch,
                workspace_chaves, workspace_erro_blks, uM, uV, uCapTiles, n_split,
                output_multiplier, softcap, inv_softcap
            );
        }
        const hipError_t err3 = hipGetLastError();
        if (err3 != hipSuccess) return int(err3);

        // Fase 4: finalização Top-16 exata reusando `kernel_dflash2_lm_head_topk16_fase2`.
        hipLaunchKernelGGL(
            kernel_dflash2_lm_head_topk16_fase2,
            dim3(uM), dim3(512u), 0, stream,
            workspace_chaves, workspace_erro_blks, cand_ids, cand_vals, erro_out, n_split
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}
