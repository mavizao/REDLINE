/**
 * Lookup de sufixos entre conversas e passo GDN curto do Qwen4 na MI350X (`gfx950`):
 * 1. índice de sufixos compartilhado entre conversas, protegido por `std::shared_mutex`, sobre `suffix_lookup.h`, com anel
 *    de tamanho configurável (`max_tokens_anel`) e consultas por contexto de até 16 propostas;
 * 2. `mk_gdn_passo_t8_bf16_q4`: recorrência DeltaNet para `L = 1..8` (`HV=32, HK=16, D=128`), usada nas caudas curtas do
 *    prefill do Qwen4 (0 spill, 0 `ds_bpermute`).
 *
 * @package megakernel.native.gfx950
 * @llmdoc Todos os `extern "C"` são protegidos por `try/catch`.
 */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <unordered_set>
#include <vector>

#include "suffix_lookup.h"

namespace {

using namespace megakernel::lookup;

constexpr uint32_t kSpecAbiVersao = 1u;
constexpr uint32_t kAnelPadraoTokens = 1u << 20;  // 1 Mi tokens (~8 MiB anel/espelho + até ~56 MiB em 1 Mi trigramas distintos)
constexpr uint32_t kAnelMinTokens = 1024u;
constexpr uint32_t kAnelMaxTokens = 0x3fffffffu;  // Teto estrito < INT32_MAX/2 para índices int32_t sem overflow
constexpr int64_t kVocabPadrao = int64_t(std::numeric_limits<int32_t>::max());

// =================================================================================================
// 1. ÍNDICE DE SUFIXOS COMPARTILHADO MULTI-CONVERSA THREAD-SAFE (`std::shared_mutex`)
// =================================================================================================

/**
 * Chave exata de trigrama `(a, b, c)` para contagem precisa de trigramas distintos no anel.
 *
 * @llmdoc Evita subcontagem por colisão de hash na tabela `cabeca_ext` de tamanho fixo `TAB_CAP`.
 */
struct TrigramaExato {
    int32_t a;
    int32_t b;
    int32_t c;
    bool operator==(const TrigramaExato& o) const noexcept {
        return a == o.a && b == o.b && c == o.c;
    }
};

/**
 * Função de hash de 64 bits para `TrigramaExato`.
 *
 * @llmdoc Combina os três IDs de token com constantes multiplicativas de espalhamento para uso em `std::unordered_set`.
 */
struct TrigramaExatoHash {
    size_t operator()(const TrigramaExato& k) const noexcept {
        uint64_t h = uint64_t(uint32_t(k.a)) * 0x9e3779b185ebca87ull;
        h ^= uint64_t(uint32_t(k.b)) * 0xc2b2ae3d27d4eb4full + (h << 6) + (h >> 2);
        h ^= uint64_t(uint32_t(k.c)) * 0x165667b19e3779f9ull + (h << 6) + (h >> 2);
        return size_t(h);
    }
};

/**
 * Pool compartilhado thread-safe de sufixos multi-conversa com teto de memória configurável.
 *
 * @llmdoc Encapsula `IndiceLookupSufixo` sob `std::shared_mutex` (múltiplos leitores concorrentes, escritor exclusivo)
 *         e mantém espelho O(1) de buckets de trigrama + conjunto exato `trigramas_unicos` para consultas com contexto
 *         externo e telemetria precisa de `trigramas_indexados`.
 */
struct IndiceLookupCompartilhado {
    static constexpr int32_t SENTINELA_CONVERSA = -1;
    mutable std::shared_mutex mtx;
    IndiceLookupSufixo indice;
    std::vector<int32_t> cabeca_ext;
    std::vector<int32_t> prev_ext;
    std::unordered_set<TrigramaExato, TrigramaExatoHash> trigramas_unicos;
    uint32_t max_tokens_anel = kAnelPadraoTokens;
    uint64_t ultimo_id_conversa = 0u;
    uint64_t tokens_ativos = 0u;
    uint64_t trigramas_indexados = 0u;
    std::atomic<uint64_t> consultas{0};
    std::atomic<uint64_t> hits{0};

    explicit IndiceLookupCompartilhado(uint32_t limite_anel)
        : cabeca_ext(IndiceLookupSufixo::TAB_CAP, -1),
          max_tokens_anel(limite_anel == 0u ? kAnelPadraoTokens : std::max(limite_anel, kAnelMinTokens)) {
        if (limite_anel > kAnelMaxTokens) {
            throw std::invalid_argument("max_tokens_anel exceeds kAnelMaxTokens");
        }
        indice.reservar(std::min<size_t>(max_tokens_anel, 65536u));
        prev_ext.reserve(std::min<size_t>(max_tokens_anel, 65536u));
    }

    void reconstruir_espelho_locked() {
        std::fill(cabeca_ext.begin(), cabeca_ext.end(), -1);
        std::unordered_set<TrigramaExato, TrigramaExatoHash>().swap(trigramas_unicos);
        const auto& toks = indice.tokens();
        prev_ext.resize(toks.size());
        trigramas_unicos.reserve(toks.size());
        tokens_ativos = 0u;
        for (size_t i = 0; i < toks.size(); ++i) {
            if (toks[i] >= 0) {
                ++tokens_ativos;
            }
            if (i >= 2u && toks[i] >= 0 && toks[i - 1u] >= 0 && toks[i - 2u] >= 0) {
                const uint32_t b = IndiceLookupSufixo::hash_trigrama(toks[i - 2u], toks[i - 1u], toks[i]);
                trigramas_unicos.insert(TrigramaExato{toks[i - 2u], toks[i - 1u], toks[i]});
                prev_ext[i] = cabeca_ext[b];
                cabeca_ext[b] = int32_t(i);
            } else {
                prev_ext[i] = -1;
            }
        }
        trigramas_indexados = uint64_t(trigramas_unicos.size());
    }

    void adicionar_lote_locked(const int32_t* tokens, size_t n, uint64_t id_conversa = 0u, bool gerenciar_sentinela = true) {
        if (!tokens || n == 0u) return;
        // Quando `gerenciar_sentinela == true` (`mk_lookup_compartilhado_adicionar_lote_conversa`), insere sentinela
        // `-1` na mudança de conversa (ou `id_conversa == 0`) e atualiza `ultimo_id_conversa`.
        // Quando `gerenciar_sentinela == false` (`mk_lookup_compartilhado_adicionar_lote`, usado para fatias
        // contíguas 2..N de prompts longos), anexa sem inserir sentinela nem zerar `ultimo_id_conversa` (A9).
        const bool precisa_sentinela =
            gerenciar_sentinela && (indice.tamanho() > 0u) && (id_conversa == 0u || id_conversa != ultimo_id_conversa);
        if (gerenciar_sentinela) {
            ultimo_id_conversa = id_conversa;
        }

        std::vector<int32_t> lote_buf;
        const int32_t* ptr_ef = tokens;
        size_t n_ef = n;
        if (precisa_sentinela) {
            lote_buf.reserve(n + 1u);
            lote_buf.push_back(SENTINELA_CONVERSA);
            lote_buf.insert(lote_buf.end(), tokens, tokens + n);
            ptr_ef = lote_buf.data();
            n_ef = lote_buf.size();
        }

        const size_t cap = size_t(max_tokens_anel);
        if (n_ef >= cap) {
            indice.atribuir(ptr_ef + (n_ef - cap), cap);
            reconstruir_espelho_locked();
            return;
        }
        if (indice.tamanho() + n_ef > cap) {
            // Compactação amortizada O(1): preserva a metade mais recente dentro do orçamento do anel.
            const auto& antigos = indice.tokens();
            const size_t max_manter = std::min(cap - n_ef, cap / 2u);
            const size_t manter = std::min(antigos.size(), max_manter);
            std::vector<int32_t> compacto;
            compacto.reserve(manter + n_ef);
            if (manter > 0u) {
                compacto.insert(compacto.end(), antigos.end() - std::ptrdiff_t(manter), antigos.end());
            }
            compacto.insert(compacto.end(), ptr_ef, ptr_ef + n_ef);
            indice.atribuir(compacto.data(), compacto.size());
            reconstruir_espelho_locked();
            return;
        }
        const size_t ini = indice.tamanho();
        indice.adicionar_bloco(ptr_ef, n_ef);
        const auto& toks = indice.tokens();
        prev_ext.resize(toks.size(), -1);
        for (size_t i = ini; i < toks.size(); ++i) {
            if (toks[i] >= 0) {
                ++tokens_ativos;
            }
            if (i >= 2u && toks[i] >= 0 && toks[i - 1u] >= 0 && toks[i - 2u] >= 0) {
                const uint32_t b = IndiceLookupSufixo::hash_trigrama(toks[i - 2u], toks[i - 1u], toks[i]);
                trigramas_unicos.insert(TrigramaExato{toks[i - 2u], toks[i - 1u], toks[i]});
                prev_ext[i] = cabeca_ext[b];
                cabeca_ext[b] = int32_t(i);
            } else {
                prev_ext[i] = -1;
            }
        }
        trigramas_indexados = uint64_t(trigramas_unicos.size());
    }

    void limpar_locked() {
        indice.limpar();
        std::fill(cabeca_ext.begin(), cabeca_ext.end(), -1);
        prev_ext.clear();
        std::unordered_set<TrigramaExato, TrigramaExatoHash>().swap(trigramas_unicos);
        ultimo_id_conversa = 0u;
        tokens_ativos = 0u;
        trigramas_indexados = 0u;
    }

    ResultadoLookupDraft consultar_contexto_locked(const int32_t* contexto,
                                                   int32_t n_ctx,
                                                   int32_t k_desejado,
                                                   int32_t min_ngram,
                                                   int32_t max_ngram,
                                                   int64_t vocab) const {
        ResultadoLookupDraft r{};
        if (!contexto || n_ctx <= 0 || k_desejado < 1 || k_desejado > LOOKUP_MAX_PROPOSTAS || vocab <= 0) return r;
        if (min_ngram < 2) min_ngram = 2;
        if (max_ngram < min_ngram) return r;
        if (max_ngram > LOOKUP_MAX_NGRAM) max_ngram = LOOKUP_MAX_NGRAM;
        const auto& toks = indice.tokens();
        const int64_t L = int64_t(toks.size());
        if (L < int64_t(min_ngram) || n_ctx < min_ngram) return r;

        const int32_t ancora = contexto[n_ctx - 1];
        if (ancora < 0) return r;
        int32_t melhor_n = 0;
        int32_t melhor_qtd = 0;
        int64_t melhor_pos = -1;
        std::array<int32_t, LOOKUP_MAX_PROPOSTAS> melhor_props{};
        int32_t cadeia = 0;
        int32_t saltos = 0;

        if (max_ngram >= 3 && n_ctx >= 3) {
            const int32_t t_m1 = contexto[n_ctx - 2];
            const int32_t t_m2 = contexto[n_ctx - 3];
            if (t_m1 < 0 || t_m2 < 0) return r;
            const uint32_t b = IndiceLookupSufixo::hash_trigrama(t_m2, t_m1, ancora);
            const int32_t pos_min = std::max<int32_t>(2, min_ngram - 1);
            int32_t pos = cabeca_ext[b];
            while (pos >= pos_min && cadeia < IndiceLookupSufixo::MAX_CADEIA &&
                   saltos < IndiceLookupSufixo::MAX_SALTOS_BUCKET) {
                ++saltos;
                if (toks[size_t(pos)] == ancora && toks[size_t(pos - 1)] == t_m1 &&
                    toks[size_t(pos - 2)] == t_m2) {
                    ++cadeia;
                    int32_t n = 3;
                    const int32_t lim_d = int32_t(std::min<int64_t>(
                        int64_t(max_ngram),
                        std::min<int64_t>(int64_t(pos) + 1, int64_t(n_ctx))));
                    while (n < lim_d && toks[size_t(pos - n)] >= 0 && toks[size_t(pos - n)] == contexto[n_ctx - 1 - n]) {
                        ++n;
                    }
                    if (n >= min_ngram && n <= max_ngram && n > melhor_n) {
                        std::array<int32_t, LOOKUP_MAX_PROPOSTAS> props_cand{};
                        int32_t qtd_cand = 0;
                        if (extrair_propostas_lookup(toks, ancora, pos, k_desejado, vocab, props_cand, false, &qtd_cand)) {
                            melhor_n = n;
                            melhor_qtd = qtd_cand;
                            melhor_pos = pos;
                            melhor_props = props_cand;
                            if (melhor_n >= max_ngram && melhor_qtd == k_desejado) break;
                        }
                    }
                }
                pos = prev_ext[size_t(pos)];
            }
        }

        if (melhor_pos < 0 && min_ngram == 2 && n_ctx >= 2) {
            const int32_t t_m1 = contexto[n_ctx - 2];
            if (t_m1 >= 0) {
                const int64_t ini_bigrama = std::max<int64_t>(1, L - 4096);
                for (int64_t i = L - 1; i >= ini_bigrama; --i) {
                    if (toks[size_t(i)] == ancora && toks[size_t(i - 1)] == t_m1) {
                        std::array<int32_t, LOOKUP_MAX_PROPOSTAS> props_cand{};
                        int32_t qtd_cand = 0;
                        if (extrair_propostas_lookup(toks, ancora, i, k_desejado, vocab, props_cand, false, &qtd_cand)) {
                            melhor_n = 2;
                            melhor_qtd = qtd_cand;
                            melhor_pos = i;
                            melhor_props = props_cand;
                            break;
                        }
                    }
                }
            }
        }

        r.passos_cadeia = cadeia;
        r.passos_saltos = saltos;
        if (melhor_pos < 0 || melhor_n < min_ngram || melhor_n > max_ngram || melhor_qtd <= 0) return r;
        r.encontrou = true;
        r.tamanho_ngram = melhor_n;
        r.posicao_match = int32_t(melhor_pos);
        r.quantidade = melhor_qtd;
        r.propostas = melhor_props;
        return r;
    }

};

// =================================================================================================
// 2. HELPERS DE DISPOSITIVO BF16 / REDUÇÃO WAVE64 (`gfx950`)
// =================================================================================================

__device__ __forceinline__ float bf16_para_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_para_bf16_rne(float x) {
    return __builtin_bit_cast(uint16_t, static_cast<__bf16>(x));
}

template <uint32_t L>
struct ArvoreFluxoSpec {
    float pendente[L];
    float total;
    __device__ __forceinline__ void empurrar(uint32_t k, float v) {
        #pragma unroll
        for (uint32_t nivel = 0; nivel < L; ++nivel) {
            if (!((k >> nivel) & 1u)) {
                pendente[nivel] = v;
                return;
            }
            v = somar_f32_isolado_spec(pendente[nivel], v);
        }
        total = v;
    }
};

template <int D>
__device__ __forceinline__ float dpp_row_ror_f32_spec(float x) {
    static_assert(D > 0 && D < 16, "DPP row_ror shift must be in 1..15");
    const int bits = __builtin_bit_cast(int, x);
    const int rot = __builtin_amdgcn_mov_dpp(bits, 0x120 + D, 0xf, 0xf, false);
    return __builtin_bit_cast(float, rot);
}

__device__ __forceinline__ float reduzir_soma_16_spec(float v) {
    v += dpp_row_ror_f32_spec<8>(v);
    v += dpp_row_ror_f32_spec<4>(v);
    v += dpp_row_ror_f32_spec<2>(v);
    v += dpp_row_ror_f32_spec<1>(v);
    return v;
}

/**
 * Redução soma FP32 em wave64 via DPP puro + `readlane` (`0 ds_bpermute`, `0 LDS`, `0 s_waitcnt lgkmcnt`),
 * 100% bit-idêntica (`0-ULP`) à árvore `(g0 + g2) + (g1 + g3)` de `prefill.hip:reduzir_soma_wave64`.
 *
 * @param v Valor FP32 do lane corrente (`0..63`).
 * @return Soma dos 64 lanes replicada uniformemente na wave.
 * @llmdoc A ordem da soma é parte do resultado de `mk_gdn_passo_t8_bf16_q4` (`gated_out_bf16` e `estado_S`).
 */
__device__ __forceinline__ float reduzir_soma_wave64(float v) {
    v = reduzir_soma_16_spec(v);
    const float g0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
    const float g1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
    const float g2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 32));
    const float g3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 48));
    return (g0 + g2) + (g1 + g3);
}

// =================================================================================================
// 3. KERNEL HIP: GDN PASSO GENERALIZADO `L = 1..8` PARA QWEN4 (`HV=32, HK=16, D=128`, 0 SPILL)
// =================================================================================================

/**
 * Executa `L` passos sequenciais (`1 <= L <= 8`) da recorrência DeltaNet no Qwen4 (`HV=32, HK=16, D=128`).
 *
 * @llmdoc Mantém `S[128, 128]` inteiro em 64 VGPRs/thread (100% SROA via `#pragma unroll`, 0 spill) e ~2,6 KiB de LDS.
 *         Quando `s_snaps_opt != nullptr`, grava `s_snaps_opt[t, h, :, :]` (`t = 0..L-1`) para rollback exato no
 *         `T=8` Lookup `K=7`.
 */
__global__ __launch_bounds__(256, 1) void kernel_gdn_passo_t8_bf16_q4(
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

    // A base de cada linha é igual em todo o workgroup (SGPR) e o deslocamento da lane tem 32 bits: com o índice de 64 bits, o LLVM
    // guardava um endereço por linha até a gravação final e passava de 256 VGPRs.
    char* s_hbm = reinterpret_cast<char*>(estado_S + uint64_t(h) * 16384u);
    const uint32_t off_s = (dk_base * 128u + dv) * 4u;
    float s_reg[64];
    #pragma unroll
    for (uint32_t i = 0; i < 64u; ++i) {
        s_reg[i] = *reinterpret_cast<const float*>(s_hbm + i * 512u + off_s);
    }

    #pragma unroll 1
    for (uint32_t t = 0; t < L; ++t) {
        const uint16_t* row_conv = conv_out + uint64_t(t) * 8192u;
        const uint16_t* row_qkvzba = qkvzba + uint64_t(t) * 12352u;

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

        if (s_snaps_opt != nullptr) {
            char* snap_h = reinterpret_cast<char*>(s_snaps_opt + (uint64_t(t) * 32u + h) * 16384u);
            #pragma unroll
            for (uint32_t i = 0; i < 64u; ++i) {
                *reinterpret_cast<float*>(snap_h + i * 512u + off_s) = s_reg[i];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t i = 0; i < 64u; ++i) {
        *reinterpret_cast<float*>(s_hbm + i * 512u + off_s) = s_reg[i];
    }
}

// =================================================================================================
// 4. KERNEL HIP: GDN TREE SPECULATIVE `M <= 16` STRAHLER DFS (`HV=32` Qwen4 / `HV=48` Flash-Next)
// =================================================================================================

// =================================================================================================
// 5. KERNEL HIP: ATENÇÃO QSA TREE SPECULATIVE `M <= 16` (`GQA=8` Qwen4 / `GQA=12` Flash-Next)
// =================================================================================================

}  // namespace

// =================================================================================================
// ABI C EXPORTADA (`extern "C"`, 100% PROTEGIDA POR `try/catch`)
// =================================================================================================

extern "C" uint32_t mk_spec_abi_versao() {
    try {
        return kSpecAbiVersao;
    } catch (...) {
        return 0u;
    }
}

// -------------------------------------------------------------------------------------------------
// A. Índice de Sufixos Compartilhado Multi-Conversa Thread-Safe
// -------------------------------------------------------------------------------------------------

extern "C" void* mk_lookup_compartilhado_criar(uint32_t max_tokens_anel) {
    try {
        if (max_tokens_anel > kAnelMaxTokens) return nullptr;
        return new IndiceLookupCompartilhado(max_tokens_anel);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void mk_lookup_compartilhado_destruir(void* handle) {
    try {
        delete static_cast<IndiceLookupCompartilhado*>(handle);
    } catch (...) {
    }
}

extern "C" void mk_lookup_compartilhado_limpar(void* handle) {
    try {
        if (!handle) return;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        std::unique_lock<std::shared_mutex> lk(pool->mtx);
        pool->limpar_locked();
    } catch (...) {
    }
}

extern "C" int mk_lookup_compartilhado_estatisticas_anel(
    void* handle,
    uint64_t* out_tokens_ativos,
    uint64_t* out_trigramas_indexados,
    uint64_t* out_consultas,
    uint64_t* out_hits
) {
    try {
        if (out_tokens_ativos) *out_tokens_ativos = 0u;
        if (out_trigramas_indexados) *out_trigramas_indexados = 0u;
        if (out_consultas) *out_consultas = 0u;
        if (out_hits) *out_hits = 0u;
        if (!handle) return -1;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        std::shared_lock<std::shared_mutex> lk(pool->mtx);
        if (out_tokens_ativos) *out_tokens_ativos = pool->tokens_ativos;
        if (out_trigramas_indexados) *out_trigramas_indexados = pool->trigramas_indexados;
        if (out_consultas) *out_consultas = pool->consultas.load(std::memory_order_relaxed);
        if (out_hits) *out_hits = pool->hits.load(std::memory_order_relaxed);
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_lookup_compartilhado_adicionar_lote(void* handle, const int32_t* tokens, int n) {
    try {
        if (!handle || (!tokens && n > 0) || n < 0) return -1;
        if (n == 0) return 0;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        std::unique_lock<std::shared_mutex> lk(pool->mtx);
        pool->adicionar_lote_locked(tokens, size_t(n), 0u, /*gerenciar_sentinela=*/false);
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_lookup_compartilhado_adicionar_lote_conversa(
    void* handle, uint64_t id_conversa, const int32_t* tokens, int n
) {
    try {
        if (!handle || (!tokens && n > 0) || n < 0) return -1;
        if (n == 0) return 0;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        std::unique_lock<std::shared_mutex> lk(pool->mtx);
        pool->adicionar_lote_locked(tokens, size_t(n), id_conversa, /*gerenciar_sentinela=*/true);
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_lookup_compartilhado_consultar_contexto_k(
    void* handle,
    const int32_t* contexto,
    int n_ctx,
    int max_k,
    int min_ngram,
    int max_ngram,
    int32_t* out_props,
    int32_t* out_ngram_len
) {
    try {
        if (out_ngram_len) *out_ngram_len = 0;
        if (!handle || !contexto || n_ctx <= 0 || !out_props || max_k <= 0) return 0;
        if (max_k > LOOKUP_MAX_PROPOSTAS) max_k = LOOKUP_MAX_PROPOSTAS;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        pool->consultas.fetch_add(1u, std::memory_order_relaxed);
        std::shared_lock<std::shared_mutex> lk(pool->mtx);
        const auto res = pool->consultar_contexto_locked(contexto, n_ctx, max_k, min_ngram, max_ngram, kVocabPadrao);
        if (out_ngram_len) *out_ngram_len = res.tamanho_ngram;
        if (!res.encontrou || res.quantidade <= 0) return 0;
        pool->hits.fetch_add(1u, std::memory_order_relaxed);
        for (int i = 0; i < res.quantidade; ++i) out_props[i] = res.propostas[size_t(i)];
        return res.quantidade;
    } catch (...) {
        if (out_ngram_len) *out_ngram_len = 0;
        return 0;
    }
}

// -------------------------------------------------------------------------------------------------
// B. Passo GDN `L = 1..8` do Qwen4
// -------------------------------------------------------------------------------------------------

extern "C" int mk_gdn_passo_t8_bf16_q4(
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
    try {
        if (!conv_out || !qkvzba || !a_log_bf16 || !dt_bias_bf16 || !w_norm_bf16 ||
            !estado_S || !gated_out_bf16 || L < 1 || L > 8) {
            return -1;
        }
        hipLaunchKernelGGL(
            kernel_gdn_passo_t8_bf16_q4,
            dim3(32u), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
            conv_out, qkvzba, a_log_bf16, dt_bias_bf16, w_norm_bf16,
            estado_S, s_snaps_opt, gated_out_bf16, uint32_t(L)
        );
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}
