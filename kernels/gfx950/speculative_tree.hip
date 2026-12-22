/**
 * Biblioteca HIP dedicada para especulação sem perda na MI350X (`gfx950`, CDNA4, 256 CUs, 160 KiB LDS/CU, 288 GiB HBM3E):
 * 1. Índice de Sufixos Compartilhado Multi-Conversa Thread-Safe (`std::shared_mutex`) sobre `suffix_lookup.h`,
 *    com limite de memória/anel configurável (`max_tokens_anel`), consultas `K <= 15` (ex.: `T=8`, `K=7`) e
 *    consultas multi-ramo (`<= 4` ramos) tanto pela cauda do índice quanto por contexto externo multi-conversa;
 * 2. Planejador e verificador greedy Tree Speculative `M = 16` sobre `speculative_tree.h`
 *    (`DescritorArvoreMI300` + ordenação Strahler DFS com `prof_pilha_max <= 2` sem spill);
 * 3. Kernels HIP `gfx950` com 0 spill de VGPR/SGPR e retenção temporal estrita no MALL (256 MiB) para estados
 *    recorrentes GDN, cache KV paginado e ativações intra-árvore (nenhum peso de streaming grande reside neste módulo):
 *    - `mk_gdn_passo_t8_bf16_q4`: recorrência DeltaNet `L = 1..8` (`HV=32, HK=16, D=128`) com `s_snaps_opt` para
 *      rollback exato no Qwen4 `T=8` Lookup `K=7` (`0 ds_bpermute`);
 *    - `mk_gdn_arvore_m16_bf16`: percurso Strahler DFS `N <= 16` sobre `S_in` somente-leitura usando 2 slots de
 *      checkpoint `s_pilha[2, HV, 128, 128]`, gravando `out_gated[N, HV*128]` BF16 e `s_nos[N, HV, 128, 128]` FP32
 *      (`HV=32, HK=16` Qwen4 e `HV=48, HK=16` Flash-Next, `0 ds_bpermute`);
 *    - `mk_qsa_arvore_m16_bf16`: atenção QSA para `N <= 16` nós (`GQA=8` Qwen4 e `GQA=12` Flash-Next, `HKV=2, D=256`)
 *      sobre KV cache paginado persistente (`0..pos_raiz-1`, denso ou esparso via `top_g`) MAIS ancestrais
 *      intra-árvore filtrados exatamente por `(anc_mask[u] >> a) & 1u`, com online softmax FP32 (`scale = 1/16`).
 *
 * @package megakernel.native.gfx950
 * @llmdoc Compilado com `hipcc -O3 -shared -fPIC --offload-arch=gfx950`. Zero macros experimentais `MK_*`,
 *         zero SHA gate, todos os `extern "C"` protegidos por `try/catch`, distribuição 100% exata (δ = 0).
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

#include "speculative_tree.h"
#include "suffix_lookup.h"

namespace {

using namespace megakernel::mi300::spec;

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

    ResultadoLookupMultiRamo consultar_contexto_multi_ramo_locked(const int32_t* contexto,
                                                                  int32_t n_ctx,
                                                                  int32_t k_desejado,
                                                                  int32_t min_ngram,
                                                                  int32_t max_ngram,
                                                                  int64_t vocab,
                                                                  int32_t max_ramos) const {
        ResultadoLookupMultiRamo saida{};
        if (!contexto || n_ctx < 3 || k_desejado < 1 || k_desejado > LOOKUP_MAX_PROPOSTAS ||
            vocab <= 0 || max_ramos < 1) {
            return saida;
        }
        if (max_ramos > LOOKUP_MAX_RAMOS) max_ramos = LOOKUP_MAX_RAMOS;
        if (min_ngram < 3) min_ngram = 3;
        if (max_ngram < min_ngram) max_ngram = min_ngram;
        if (max_ngram > LOOKUP_MAX_NGRAM) max_ngram = LOOKUP_MAX_NGRAM;
        const auto& toks = indice.tokens();
        const int64_t L = int64_t(toks.size());
        if (L < int64_t(min_ngram) || n_ctx < min_ngram) return saida;

        const int32_t ancora = contexto[n_ctx - 1];
        const int32_t t_m1 = contexto[n_ctx - 2];
        const int32_t t_m2 = contexto[n_ctx - 3];
        if (ancora < 0 || t_m1 < 0 || t_m2 < 0) return saida;
        const uint32_t b = IndiceLookupSufixo::hash_trigrama(t_m2, t_m1, ancora);
        const int32_t pos_min = std::max<int32_t>(2, min_ngram - 1);

        std::array<RamoLookupDraft, size_t(IndiceLookupSufixo::MAX_CADEIA)> cands{};
        int32_t n_cands = 0;

        int32_t pos = cabeca_ext[b];
        int32_t cadeia = 0;
        int32_t saltos = 0;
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
                if (n >= min_ngram) {
                    std::array<int32_t, LOOKUP_MAX_PROPOSTAS> props{};
                    int32_t qtd_p = 0;
                    for (int32_t j = 0; j < k_desejado && (pos + 1 + j) < L; ++j) {
                        const int32_t tk = toks[size_t(pos + 1 + j)];
                        if (tk < 0 || int64_t(tk) >= vocab) break;
                        props[size_t(qtd_p++)] = tk;
                    }
                    if (qtd_p > 0) {
                        int32_t existente = -1;
                        for (int32_t c = 0; c < n_cands; ++c) {
                            if (cands[size_t(c)].quantidade != qtd_p) continue;
                            bool igual = true;
                            for (int32_t j = 0; j < qtd_p; ++j) {
                                if (cands[size_t(c)].propostas[size_t(j)] != props[size_t(j)]) {
                                    igual = false;
                                    break;
                                }
                            }
                            if (igual) {
                                existente = c;
                                break;
                            }
                        }
                        if (existente >= 0) {
                            auto& dst = cands[size_t(existente)];
                            if (n > dst.tamanho_ngram || (n == dst.tamanho_ngram && pos > dst.posicao_match)) {
                                dst.tamanho_ngram = n;
                                dst.posicao_match = pos;
                            }
                        } else if (n_cands < IndiceLookupSufixo::MAX_CADEIA) {
                            auto& dst = cands[size_t(n_cands++)];
                            dst.tamanho_ngram = n;
                            dst.posicao_match = pos;
                            dst.quantidade = qtd_p;
                            dst.propostas = props;
                        }
                    }
                }
            }
            pos = prev_ext[size_t(pos)];
        }

        std::sort(cands.begin(), cands.begin() + n_cands, [](const RamoLookupDraft& a, const RamoLookupDraft& b) {
            if (a.tamanho_ngram != b.tamanho_ngram) return a.tamanho_ngram > b.tamanho_ngram;
            return a.posicao_match > b.posicao_match;
        });

        const int32_t entregar = std::min(n_cands, max_ramos);
        saida.quantidade_ramos = entregar;
        for (int32_t i = 0; i < entregar; ++i) {
            saida.ramos[size_t(i)] = cands[size_t(i)];
        }
        return saida;
    }
};

// =================================================================================================
// 2. HELPERS DE DISPOSITIVO BF16 / REDUÇÃO WAVE64 (`gfx950`)
// =================================================================================================

__device__ __forceinline__ float bf16_para_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_para_bf16_rne(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float arredondar_bf16_spec(float x) {
    uint32_t bits = __float_as_uint(x);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return __uint_as_float(bits & 0xffff0000u);
}

__device__ __forceinline__ float rne_bf16_triton_spec(float x) {
    return (x != x) ? __uint_as_float(0x7fff0000u) : arredondar_bf16_spec(x);
}

__device__ __forceinline__ uint16_t gdn_rne_spec(float x) {
    return (x != x) ? uint16_t(0x7fffu) : uint16_t(__float_as_uint(arredondar_bf16_spec(x)) >> 16);
}

__device__ __forceinline__ float mul_f32_isolado_spec(float x, float y) {
#pragma clang fp contract(off)
    return x * y;
}

__device__ __forceinline__ float somar_f32_isolado_spec(float x, float y) {
#pragma clang fp contract(off)
    return x + y;
}

__device__ __forceinline__ uint32_t indice_bitreverso_5_spec(uint32_t k) {
    return __builtin_bitreverse32(k) >> 27u;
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

template <uint32_t SHIFT>
__device__ __forceinline__ float gate_dpp_row_shr_spec(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), int(0x110u + SHIFT), 0xF, 0xF, true));
}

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
 * @return Soma dos 64 lanes replicada uniformemente na wave com a mesma associatividade de `kernel_gdn_passo_t_bf16_q4`.
 * @llmdoc Garante paridade bit-exata `0-ULP` tanto em `gated_out_bf16` quanto em `estado_S` entre `mk_gdn_passo_t_bf16_q4`
 *         (`L <= 4`) e `mk_gdn_passo_t8_bf16_q4` (`L = 5..8`).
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

    float* s_hbm = estado_S + uint64_t(h) * 16384u;
    float s_reg[64];
    #pragma unroll
    for (uint32_t i = 0; i < 64u; ++i) {
        s_reg[i] = s_hbm[uint64_t(dk_base + i) * 128u + dv];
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
            float* snap_h = s_snaps_opt + (uint64_t(t) * 32u + h) * 16384u;
            #pragma unroll
            for (uint32_t i = 0; i < 64u; ++i) {
                snap_h[uint64_t(dk_base + i) * 128u + dv] = s_reg[i];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t i = 0; i < 64u; ++i) {
        s_hbm[uint64_t(dk_base + i) * 128u + dv] = s_reg[i];
    }
}

// =================================================================================================
// 4. KERNEL HIP: GDN TREE SPECULATIVE `M <= 16` STRAHLER DFS (`HV=32` Qwen4 / `HV=48` Flash-Next)
// =================================================================================================

/**
 * Executa o percurso Strahler DFS (`ordem_dfs[16]`, `acao_dfs[16]`) da recorrência DeltaNet sobre uma árvore de
 * `N <= 16` nós sem mutar `s_in[HV, 128, 128]`.
 *
 * @tparam HV quantidade de cabeças V (`32` Qwen4, `48` Flash-Next)
 * @tparam HK quantidade de cabeças Q/K (`16`)
 * @llmdoc Utiliza apenas 64 VGPRs/thread para `S[128, 128]` (`s_reg[16][4]` na ordem bit-reversa exata de
 *         `ArvoreFluxo<5>`) + 2 slots de checkpoint em `s_pilha[2, HV, 128, 128]` (0 spill de VGPR). Reproduz
 *         bit a bit (δ = 0) a aritmética canônica do decode GDN: norma L2 Q/K DPP exata, predição/core em
 *         `ArvoreFluxo<5>` com `mul_f32_isolado`/`somar_f32_isolado`, e RMSNorm+gate DPP com
 *         `rsqf`/`rne_bf16_triton`/`__fdiv_rn`. Grava `out_gated[N, HV*128]` BF16 e `s_nos[N, HV, 128, 128]` FP32.
 */
template <uint32_t HV, uint32_t HK>
__global__ __launch_bounds__(256, 1) void kernel_gdn_arvore_m16_bf16(
    const uint16_t* __restrict__ conv_out,
    const uint16_t* __restrict__ qkvzba,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ w_norm_bf16,
    const float* __restrict__ s_in,
    float* __restrict__ s_pilha,
    float* __restrict__ s_nos,
    uint16_t* __restrict__ out_gated,
    const uint8_t* __restrict__ ordem_dfs,
    const uint8_t* __restrict__ acao_dfs,
    uint32_t N
) {
    static_assert(HV % HK == 0u, "HV must be a multiple of HK");
    constexpr uint32_t V_POR_QK = HV / HK;
    constexpr uint32_t QK_DIM = HK * 128u;           // 2048
    constexpr uint32_t V_OFF = 2u * QK_DIM;          // 4096
    constexpr uint32_t C_CONV = V_OFF + HV * 128u;   // 8192 (Qwen4) ou 10240 (Flash-Next)
    constexpr uint32_t Z_OFF = C_CONV;
    constexpr uint32_t B_OFF = Z_OFF + HV * 128u;    // 12288 ou 16384
    constexpr uint32_t A_OFF = B_OFF + HV;           // 12320 ou 16432
    constexpr uint32_t QZBA_STRIDE = A_OFF + HV;     // 12352 ou 16480

    const uint32_t h = blockIdx.x;
    if (h >= HV) return;
    const uint32_t hk = h / V_POR_QK;
    const uint32_t tid = threadIdx.x;
    const uint32_t dv = tid & 127u;
    const uint32_t half = tid >> 7;        // 0 = folhas k=0..15, 1 = folhas k=16..31 da ArvoreFluxo<5>
    const uint32_t wave = tid >> 6;        // 0..3
    const uint32_t lane = tid & 63u;       // 0..63
    const uint32_t primeiro_k = (dv % 64u) < 24u ? 0u : 32u;
    const uint32_t fi = primeiro_k / 32u;
    const uint32_t se = 1u - fi;

    __shared__ float lds_q[128];
    __shared__ float lds_k[128];
    __shared__ float lds_v[128];
    __shared__ float lds_pred[128];
    __shared__ float lds_core[128];
    __shared__ uint16_t lds_core_bf16[128];
    __shared__ float lds_decay;
    __shared__ float lds_beta;
    __shared__ uint8_t lds_ordem[ARVORE_MAX_NOS];
    __shared__ uint8_t lds_acao[ARVORE_MAX_NOS];
    __shared__ uint32_t lds_plano_invalido;

    if (tid < uint32_t(ARVORE_MAX_NOS)) {
        lds_ordem[tid] = (tid < N) ? ordem_dfs[tid] : 0u;
        lds_acao[tid] = (tid < N) ? acao_dfs[tid] : 0u;
    }
    __syncthreads();

    if (tid == 0u) {
        bool ok = (N >= 1u && N <= uint32_t(ARVORE_MAX_NOS) && lds_ordem[0] == 0u);
        uint32_t vistos = 0u;
        uint8_t topo_s = 0u;
        for (uint32_t p = 0u; ok && p < N; ++p) {
            const uint32_t u_p = uint32_t(lds_ordem[p]);
            if (u_p >= N || ((vistos >> u_p) & 1u) != 0u) {
                ok = false;
                break;
            }
            vistos |= (1u << u_p);
            const uint8_t ac = lds_acao[p];
            const uint8_t ent_p = dfs_acao_entrada(ac);
            const uint8_t slot_ent_p = dfs_slot_entrada(ac);
            const uint8_t sai_p = dfs_acao_saida(ac);
            const uint8_t slot_sai_p = dfs_slot_saida(ac);
            if (p == 0u) {
                if (ent_p != DFS_ENT_NENHUMA || slot_ent_p != 0u) ok = false;
            } else if (ent_p == DFS_ENT_NENHUMA) {
                if (slot_ent_p != 0u) ok = false;
            } else if (ent_p == DFS_ENT_PEEK || ent_p == DFS_ENT_POP) {
                if (topo_s == 0u || slot_ent_p != uint8_t(topo_s - 1u) ||
                    slot_ent_p >= uint8_t(ARVORE_LDS_SLOTS) || s_pilha == nullptr) {
                    ok = false;
                } else if (ent_p == DFS_ENT_POP) {
                    --topo_s;
                }
            } else {
                ok = false;
            }
            if (!ok) break;
            if (sai_p == DFS_SAI_NENHUMA) {
                if (slot_sai_p != 0u) ok = false;
            } else if (sai_p == DFS_SAI_PUSH) {
                if (slot_sai_p != topo_s || slot_sai_p >= uint8_t(ARVORE_LDS_SLOTS) || s_pilha == nullptr) {
                    ok = false;
                } else {
                    ++topo_s;
                }
            } else {
                ok = false;
            }
        }
        if (topo_s != 0u || vistos != ((1u << N) - 1u)) ok = false;
        lds_plano_invalido = ok ? 0u : 1u;
    }
    __syncthreads();
    if (lds_plano_invalido != 0u) {
        if (half == 0u) {
            for (uint32_t u_err = 0u; u_err < N; ++u_err) {
                out_gated[(uint64_t(u_err) * HV + h) * 128u + dv] = 0x7FC0u;
            }
        }
        if (s_nos != nullptr) {
            for (uint32_t u_err = 0u; u_err < N; ++u_err) {
                float* dst_err = s_nos + (uint64_t(u_err) * HV + h) * 16384u;
                for (uint32_t r_err = half * 64u; r_err < (half + 1u) * 64u; ++r_err) {
                    dst_err[uint64_t(r_err) * 128u + dv] = __builtin_nanf("");
                }
            }
        }
        return;
    }

    const float alog = bf16_para_f32(a_log_bf16[h]);
    const float dtb = bf16_para_f32(dt_bias_bf16[h]);
    uint16_t wr_gate[2] = {0u, 0u};
    if (wave == 0u) {
        wr_gate[0] = w_norm_bf16[2u * lane];
        wr_gate[1] = w_norm_bf16[2u * lane + 1u];
    }

    // 1. Carrega S_in[h, r + 32*m, dv] em 64 VGPRs na ordem bit-reversa de ArvoreFluxo<5> (nunca muta S_in!).
    const float* s_init = s_in + uint64_t(h) * 16384u;
    float s_reg[16][4];
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t r = indice_bitreverso_5_spec(half * 16u + j);
        #pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) {
            s_reg[j][m] = s_init[uint64_t(r + 32u * m) * 128u + dv];
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t passo = 0; passo < N; ++passo) {
        const uint32_t u = uint32_t(lds_ordem[passo]);
        if (u >= N) break;
        const uint8_t acao = lds_acao[passo];
        const uint8_t ent = dfs_acao_entrada(acao);
        const uint8_t slot_ent = dfs_slot_entrada(acao);
        const uint8_t sai = dfs_acao_saida(acao);
        const uint8_t slot_sai = dfs_slot_saida(acao);

        // 2. Restauração opcional da pilha de checkpoints Strahler (PEEK ou POP, 2 slots).
        if ((ent == DFS_ENT_PEEK || ent == DFS_ENT_POP) && slot_ent < uint8_t(ARVORE_LDS_SLOTS) &&
            s_pilha != nullptr) {
            const float* src_slot = s_pilha + (uint64_t(slot_ent) * HV + h) * 16384u;
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t r = indice_bitreverso_5_spec(half * 16u + j);
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    s_reg[j][m] = src_slot[uint64_t(r + 32u * m) * 128u + dv];
                }
            }
        }

        const uint16_t* row_conv = conv_out + uint64_t(u) * C_CONV;
        const uint16_t* row_qkvzba = qkvzba + uint64_t(u) * QZBA_STRIDE;

        // 3. Norma L2 Q/K literal de `norma_qk_p4` (`gdn_conv_epilogo_p4.h:309-325`): wave 0 = Q, wave 1 = K.
        if (half == 0u) {
            lds_v[dv] = bf16_para_f32(row_conv[V_OFF + uint64_t(h) * 128u + dv]);
            const uint32_t base_qk = (wave == 0u) ? (uint32_t(hk) * 128u) : (QK_DIM + uint32_t(hk) * 128u);
            const float x0 = bf16_para_f32(row_conv[base_qk + 2u * lane]);
            const float x1 = bf16_para_f32(row_conv[base_qk + 2u * lane + 1u]);
            const float p0 = mul_f32_isolado_spec(x0, x0);
            const float p1 = mul_f32_isolado_spec(x1, x1);
            float soma = somar_f32_isolado_spec(p0, p1);
            soma = somar_f32_isolado_spec(
                soma, __builtin_bit_cast(float, __hip_move_dpp(__builtin_bit_cast(int, soma), 280, 15, 15, true))
            );
            soma = somar_f32_isolado_spec(
                soma, __builtin_bit_cast(float, __hip_move_dpp(__builtin_bit_cast(int, soma), 276, 15, 15, true))
            );
            soma = somar_f32_isolado_spec(
                soma, __builtin_bit_cast(float, __hip_move_dpp(__builtin_bit_cast(int, soma), 274, 15, 15, true))
            );
            soma = somar_f32_isolado_spec(
                soma, __builtin_bit_cast(float, __hip_move_dpp(__builtin_bit_cast(int, soma), 273, 15, 15, true))
            );
            soma = somar_f32_isolado_spec(
                soma, __builtin_bit_cast(float, __hip_move_dpp(__builtin_bit_cast(int, soma), 322, 10, 15, true))
            );
            soma = somar_f32_isolado_spec(
                soma, __builtin_bit_cast(float, __hip_move_dpp(__builtin_bit_cast(int, soma), 323, 15, 15, true))
            );
            const float soma_63 = __builtin_bit_cast(
                float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, soma), 63)
            );
            const float divisor = __builtin_amdgcn_sqrtf(soma_63 + 1e-6f);
            if (wave == 0u) {
                lds_q[2u * lane] = mul_f32_isolado_spec(__fdiv_rn(x0, divisor), 0x1.6a09e6p-4f);
                lds_q[2u * lane + 1u] = mul_f32_isolado_spec(__fdiv_rn(x1, divisor), 0x1.6a09e6p-4f);
            } else {
                lds_k[2u * lane] = __fdiv_rn(x0, divisor);
                lds_k[2u * lane + 1u] = __fdiv_rn(x1, divisor);
            }
        }
        if (tid == 0u) {
            const float b_raw = bf16_para_f32(row_qkvzba[B_OFF + h]);
            const float a_raw = bf16_para_f32(row_qkvzba[A_OFF + h]);
            constexpr float kLog2E = 0x1.715476p+0f;
            const float x_sp = a_raw + dtb;
            float sp;
            if (x_sp > 20.0f) {
                sp = x_sp;
            } else {
                // Literal de `operacoes.h:2497-2503` (log2 ISA + recomposição hi/lo de ln2 com FMA).
                const float base2 = __builtin_amdgcn_logf(1.0f + exp2f(x_sp * kLog2E));
                const float hi = __builtin_bit_cast(float, 0x3f317217u);
                const float lo = __builtin_bit_cast(float, 0x3377d1cfu);
                const float produto = mul_f32_isolado_spec(base2, hi);
                float resto = fmaf(base2, hi, -produto);
                resto = fmaf(base2, lo, resto);
                sp = fmaf(base2, hi, resto);
            }
            const float gb = (0.0f - exp2f(alog * kLog2E)) * sp;
            lds_decay = exp2f(gb * kLog2E);
            lds_beta = arredondar_bf16_spec(__fdiv_rn(1.0f, 1.0f + exp2f((0.0f - b_raw) * kLog2E)));
        }
        __syncthreads();

        const float dec = lds_decay;
        const float beta = lds_beta;

        // 4. Decaimento + predição DeltaNet em `ArvoreFluxo<5>` exata (`gdn_fatias_p3.h:135-154`):
        //    `half == 0` reduz as folhas `0..15` (`ArvoreFluxoSpec<4>`), `half == 1` reduz `16..31`,
        //    e o nó raiz `somar_f32_isolado_spec(L, R)` fecha exatamente a árvore binária de 32 folhas.
        ArvoreFluxoSpec<4> arvore_pred;
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t r = indice_bitreverso_5_spec(half * 16u + j);
            const float d_fi = mul_f32_isolado_spec(fi ? s_reg[j][1] : s_reg[j][0], dec);
            const float primeiro = mul_f32_isolado_spec(d_fi, lds_k[r + primeiro_k]);
            const float d_se = mul_f32_isolado_spec(fi ? s_reg[j][0] : s_reg[j][1], dec);
            if (fi) {
                s_reg[j][1] = d_fi;
                s_reg[j][0] = d_se;
            } else {
                s_reg[j][0] = d_fi;
                s_reg[j][1] = d_se;
            }
            float parcial = fmaf(d_se, lds_k[r + 32u * se], primeiro);
            #pragma unroll
            for (uint32_t m = 2u; m < 4u; ++m) {
                const float decaido = mul_f32_isolado_spec(s_reg[j][m], dec);
                s_reg[j][m] = decaido;
                parcial = fmaf(decaido, lds_k[r + 32u * m], parcial);
            }
            arvore_pred.empurrar(j, parcial);
        }
        if (half == 1u) {
            lds_pred[dv] = arvore_pred.total;
        }
        __syncthreads();

        if (half == 0u) {
            const float pred = somar_f32_isolado_spec(arvore_pred.total, lds_pred[dv]);
            lds_pred[dv] = (lds_v[dv] - pred) * beta;
        }
        __syncthreads();

        const float delta = lds_pred[dv];

        // 5. Atualização DeltaNet + leitura `core` em `ArvoreFluxo<5>` exata (`gdn_fatias_p3.h:155-169`).
        ArvoreFluxoSpec<4> arvore_core;
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t r = indice_bitreverso_5_spec(half * 16u + j);
            float parcial = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const float novo = fmaf(lds_k[r + 32u * m], delta, s_reg[j][m]);
                s_reg[j][m] = novo;
                parcial = m ? fmaf(novo, lds_q[r + 32u * m], parcial)
                            : mul_f32_isolado_spec(novo, lds_q[r + 32u * m]);
            }
            arvore_core.empurrar(j, parcial);
        }
        if (half == 1u) {
            lds_core[dv] = arvore_core.total;
        }
        __syncthreads();

        if (half == 0u) {
            lds_core_bf16[dv] = gdn_rne_spec(somar_f32_isolado_spec(arvore_core.total, lds_core[dv]));
        }
        __syncthreads();

        // 6. RMSNorm + gate sigmoid(z) literal de `executar_gdn_gate_p3_miudos` (`gdn_fatias_p3.h:395-417`).
        if (wave == 0u) {
            const float x0 = bf16_para_f32(lds_core_bf16[2u * lane]);
            const float x1 = bf16_para_f32(lds_core_bf16[2u * lane + 1u]);
            float parcial = __fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1));
            {
                const float anterior = gate_dpp_row_shr_spec<8>(parcial);
                if ((lane % 16u) >= 8u) parcial = __fadd_rn(anterior, parcial);
            }
            {
                const float anterior = gate_dpp_row_shr_spec<4>(parcial);
                if ((lane % 16u) >= 4u) parcial = __fadd_rn(anterior, parcial);
            }
            {
                const float anterior = gate_dpp_row_shr_spec<2>(parcial);
                if ((lane % 16u) >= 2u) parcial = __fadd_rn(anterior, parcial);
            }
            {
                const float anterior = gate_dpp_row_shr_spec<1>(parcial);
                if ((lane % 16u) >= 1u) parcial = __fadd_rn(anterior, parcial);
            }
            const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(parcial), 15));
            const float r1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(parcial), 31));
            const float r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(parcial), 47));
            const float r3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(parcial), 63));
            const float total = __fadd_rn(__fadd_rn(r0, r1), __fadd_rn(r2, r3));
            const float inversa = __builtin_amdgcn_rsqf(
                __fadd_rn(__fmul_rn(total, 0.0078125f), __uint_as_float(0x358637bdu))
            );
            uint16_t* dst_gate = out_gated + (uint64_t(u) * HV + h) * 128u;
            #pragma unroll
            for (uint32_t jj = 0u; jj < 2u; ++jj) {
                const uint32_t i = 2u * lane + jj;
                const float normalizado = rne_bf16_triton_spec(__fmul_rn(inversa, jj ? x1 : x0));
                const float affine = rne_bf16_triton_spec(__fmul_rn(normalizado, bf16_para_f32(wr_gate[jj])));
                const float z_val = bf16_para_f32(row_qkvzba[Z_OFF + uint64_t(h) * 128u + i]);
                const float e = exp2f(__fmul_rn(__fsub_rn(0.0f, z_val), 0x1.715476p+0f));
                const float valor = __fmul_rn(__fdiv_rn(1.0f, __fadd_rn(e, 1.0f)), affine);
                dst_gate[i] = gdn_rne_spec(valor);
            }
        }

        // 7. Snapshot do estado pós-nó `s_nos[u, h, :, :]` para commit exato do vencedor.
        if (s_nos != nullptr) {
            float* dst_no = s_nos + (uint64_t(u) * HV + h) * 16384u;
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t r = indice_bitreverso_5_spec(half * 16u + j);
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    dst_no[uint64_t(r + 32u * m) * 128u + dv] = s_reg[j][m];
                }
            }
        }

        // 8. Empilhamento opcional do estado S(u) (PUSH para ramificação com >= 2 filhos).
        if (sai == DFS_SAI_PUSH && slot_sai < uint8_t(ARVORE_LDS_SLOTS) && s_pilha != nullptr) {
            float* dst_slot = s_pilha + (uint64_t(slot_sai) * HV + h) * 16384u;
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t r = indice_bitreverso_5_spec(half * 16u + j);
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    dst_slot[uint64_t(r + 32u * m) * 128u + dv] = s_reg[j][m];
                }
            }
        }
        __syncthreads();
    }
}

// =================================================================================================
// 5. KERNEL HIP: ATENÇÃO QSA TREE SPECULATIVE `M <= 16` (`GQA=8` Qwen4 / `GQA=12` Flash-Next)
// =================================================================================================

/**
 * Atenção QSA exata para `N <= 16` nós de árvore (`HKV=2, D=256`, `scale = 1/16`):
 * - Fase 1: atende ao KV cache persistente paginado `0..pos_raiz-1` (denso quando `k_top == 0 || top_g == nullptr`,
 *   ou esparso via `top_g[N, k_top]` + cauda não comprimida `0..3` quando `k_top > 0`);
 * - Fase 2: atende aos nós ancestrais intra-árvore `a in 0..N-1` filtrados exatamente por `(anc_mask[u] >> a) & 1u`;
 * - Fase 3: normalização final FP32 e escrita coalescida `attn_out[N, HQ, 256]` BF16.
 *
 * @tparam GQA cabeças Q por cabeça KV (`8` para Qwen4 `HQ=16`, `12` para Flash-Next `HQ=24`)
 * @llmdoc Online softmax FP32 com ~1,1 KiB de LDS e ~50 VGPRs/thread (0 spill). Não altera o KV cache persistente.
 */
template <uint32_t GQA>
__global__ __launch_bounds__(256, 2) void kernel_qsa_arvore_m16_bf16(
    const uint16_t* __restrict__ q_arvore,
    const uint16_t* __restrict__ k_arvore,
    const uint16_t* __restrict__ v_arvore,
    const uint16_t* __restrict__ anc_mask,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ paginas_slot,
    const int64_t* __restrict__ top_g,
    uint16_t* __restrict__ attn_out,
    uint32_t N,
    uint32_t pos_raiz,
    uint32_t k_top,
    int64_t pagina_base
) {
    const uint32_t u = blockIdx.x;
    const uint32_t hkv = blockIdx.y;
    if (u >= N || hkv >= 2u) return;

    const uint32_t tid = threadIdx.x;  // 0..255 -> dimensão d = tid
    const uint32_t wave = tid >> 6;    // 0..3
    const uint32_t lane = tid & 63u;   // 0..63
    constexpr uint32_t HQ = GQA * 2u;

    float q_reg[GQA];
    float acc[GQA];
    const uint64_t base_q = (uint64_t(u) * HQ + uint64_t(hkv) * GQA) * 256u + tid;
    #pragma unroll
    for (uint32_t g = 0; g < GQA; ++g) {
        q_reg[g] = bf16_para_f32(q_arvore[base_q + uint64_t(g) * 256u]) * 0.0625f;  // 1 / sqrt(256) = 1/16
        acc[g] = 0.0f;
    }

    __shared__ float lds_red[GQA][4][4];
    __shared__ float lds_m[GQA];
    __shared__ float lds_l[GQA];
    __shared__ float lds_scale[GQA];
    __shared__ float lds_p[GQA][4];

    if (tid < GQA) {
        lds_m[tid] = -1e30f;
        lds_l[tid] = 0.0f;
    }
    __syncthreads();

    const uint64_t off_hkv_d = uint64_t(hkv) * 256u + tid;

    auto acumular_tile4 = [&](const float (&k_t)[4], const float (&v_t)[4], uint32_t mascara_ativa) {
        #pragma unroll
        for (uint32_t g = 0; g < GQA; ++g) {
            #pragma unroll
            for (uint32_t tk = 0; tk < 4u; ++tk) {
                const float parcial = reduzir_soma_wave64(q_reg[g] * k_t[tk]);
                if (lane == 0u) lds_red[g][tk][wave] = parcial;
            }
        }
        __syncthreads();

        if (tid < GQA) {
            const uint32_t g = tid;
            const bool a0 = (mascara_ativa & 1u) != 0u;
            const bool a1 = (mascara_ativa & 2u) != 0u;
            const bool a2 = (mascara_ativa & 4u) != 0u;
            const bool a3 = (mascara_ativa & 8u) != 0u;
            const float s0 = a0 ? (lds_red[g][0][0] + lds_red[g][0][1] + lds_red[g][0][2] + lds_red[g][0][3]) : -1e30f;
            const float s1 = a1 ? (lds_red[g][1][0] + lds_red[g][1][1] + lds_red[g][1][2] + lds_red[g][1][3]) : -1e30f;
            const float s2 = a2 ? (lds_red[g][2][0] + lds_red[g][2][1] + lds_red[g][2][2] + lds_red[g][2][3]) : -1e30f;
            const float s3 = a3 ? (lds_red[g][3][0] + lds_red[g][3][1] + lds_red[g][3][2] + lds_red[g][3][3]) : -1e30f;
            const float m_tile = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            const float m_old = lds_m[g];
            const float m_new = fmaxf(m_old, m_tile);
            const float rescale = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
            const float p0 = a0 ? expf(s0 - m_new) : 0.0f;
            const float p1 = a1 ? expf(s1 - m_new) : 0.0f;
            const float p2 = a2 ? expf(s2 - m_new) : 0.0f;
            const float p3 = a3 ? expf(s3 - m_new) : 0.0f;
            lds_m[g] = m_new;
            lds_l[g] = fmaf(lds_l[g], rescale, (p0 + p1) + (p2 + p3));
            lds_scale[g] = rescale;
            lds_p[g][0] = p0;
            lds_p[g][1] = p1;
            lds_p[g][2] = p2;
            lds_p[g][3] = p3;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t g = 0; g < GQA; ++g) {
            float a = acc[g] * lds_scale[g];
            a = fmaf(lds_p[g][0], v_t[0], a);
            a = fmaf(lds_p[g][1], v_t[1], a);
            a = fmaf(lds_p[g][2], v_t[2], a);
            a = fmaf(lds_p[g][3], v_t[3], a);
            acc[g] = a;
        }
    };

    // 1. Prefixo persistente paginado `0 .. pos_raiz - 1` (denso ou esparso + cauda não comprimida).
    __shared__ uint32_t lds_dup_topg;
    if (pos_raiz > 0u) {
        const uint32_t max_g_valido = pos_raiz >> 2;
        const uint32_t cauda_ini = max_g_valido << 2;
        const uint32_t cauda_len = pos_raiz - cauda_ini;  // 0..3
        const bool esparso = (k_top > 0u) && (top_g != nullptr);
        const uint32_t num_iters = esparso ? k_top : max_g_valido;
        const int64_t* top_u = esparso ? (top_g + uint64_t(u) * k_top) : nullptr;

        #pragma unroll 1
        for (uint32_t it = 0; it < num_iters; ++it) {
            const int64_t g_id = esparso ? top_u[it] : int64_t(it);
            if (g_id < 0 || uint64_t(g_id) >= uint64_t(max_g_valido)) continue;
            if (esparso && it > 0u) {
                if (tid == 0u) lds_dup_topg = 0u;
                __syncthreads();
                for (uint32_t prev = tid; prev < it; prev += 256u) {
                    if (top_u[prev] == g_id) {
                        atomicOr(&lds_dup_topg, 1u);
                        break;
                    }
                }
                __syncthreads();
                const bool eh_dup = (lds_dup_topg != 0u);
                __syncthreads();
                if (eh_dup) continue;
            }

            const uint64_t p_log = uint64_t(g_id) >> 2;
            const uint64_t p_fis = (paginas_slot != nullptr)
                                       ? uint64_t(paginas_slot[p_log])
                                       : (uint64_t(pagina_base) + p_log);
            const uint64_t slot0 = (p_fis << 4) + ((uint64_t(g_id) & 3u) << 2);

            float k_t[4];
            float v_t[4];
            #pragma unroll
            for (uint32_t tk = 0; tk < 4u; ++tk) {
                const uint64_t off_kv = (slot0 + tk) * 512u + off_hkv_d;
                k_t[tk] = bf16_para_f32(k_cache[off_kv]);
                v_t[tk] = bf16_para_f32(v_cache[off_kv]);
            }
            acumular_tile4(k_t, v_t, 0xfu);
        }

        if (cauda_len > 0u) {
            const uint64_t p_log = uint64_t(max_g_valido) >> 2;
            const uint64_t p_fis = (paginas_slot != nullptr)
                                       ? uint64_t(paginas_slot[p_log])
                                       : (uint64_t(pagina_base) + p_log);
            const uint64_t slot0 = (p_fis << 4) + ((uint64_t(max_g_valido) & 3u) << 2);

            float k_t[4];
            float v_t[4];
            #pragma unroll
            for (uint32_t tk = 0; tk < 4u; ++tk) {
                if (tk < cauda_len) {
                    const uint64_t off_kv = (slot0 + tk) * 512u + off_hkv_d;
                    k_t[tk] = bf16_para_f32(k_cache[off_kv]);
                    v_t[tk] = bf16_para_f32(v_cache[off_kv]);
                } else {
                    k_t[tk] = 0.0f;
                    v_t[tk] = 0.0f;
                }
            }
            const uint32_t masc_cauda = (1u << cauda_len) - 1u;
            acumular_tile4(k_t, v_t, masc_cauda);
        }
    }

    // 2. Nós ancestrais intra-árvore `a in 0..N-1` filtrados exatamente por `(anc_mask[u] >> a) & 1u`.
    const uint16_t mask_u = anc_mask[u];
    #pragma unroll 1
    for (uint32_t a0 = 0; a0 < N; a0 += 4u) {
        const uint32_t lim_bloco = (N - a0 < 4u) ? (N - a0) : 4u;
        const uint32_t masc_lim = (1u << lim_bloco) - 1u;
        const uint32_t sub = (uint32_t(mask_u) >> a0) & masc_lim;
        if (sub == 0u) continue;

        float k_t[4];
        float v_t[4];
        #pragma unroll
        for (uint32_t tk = 0; tk < 4u; ++tk) {
            if (((sub >> tk) & 1u) != 0u) {
                const uint64_t off_arv = uint64_t(a0 + tk) * 512u + off_hkv_d;
                k_t[tk] = bf16_para_f32(k_arvore[off_arv]);
                v_t[tk] = bf16_para_f32(v_arvore[off_arv]);
            } else {
                k_t[tk] = 0.0f;
                v_t[tk] = 0.0f;
            }
        }
        acumular_tile4(k_t, v_t, sub);
    }

    // 3. Normalização final e escrita coalescida `attn_out [N, HQ, 256]` BF16.
    #pragma unroll
    for (uint32_t g = 0; g < GQA; ++g) {
        const float lg = lds_l[g];
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        attn_out[base_q + uint64_t(g) * 256u] = f32_para_bf16_rne(acc[g] * inv_l);
    }
}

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

extern "C" int mk_lookup_compartilhado_consultar_k(
    void* handle,
    int32_t tok_ancora,
    int max_k,
    int min_ngram,
    int max_ngram,
    int32_t* out_props,
    int32_t* out_ngram_len
) {
    try {
        if (out_ngram_len) *out_ngram_len = 0;
        if (!handle || !out_props || max_k <= 0) return 0;
        if (max_k > LOOKUP_MAX_PROPOSTAS) max_k = LOOKUP_MAX_PROPOSTAS;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        pool->consultas.fetch_add(1u, std::memory_order_relaxed);
        std::shared_lock<std::shared_mutex> lk(pool->mtx);
        const auto res = pool->indice.consultar(tok_ancora, max_k, min_ngram, max_ngram, kVocabPadrao);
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

extern "C" int mk_lookup_compartilhado_consultar_multi_ramo(
    void* handle,
    int32_t tok_ancora,
    int max_ramos,
    int max_prof,
    int min_ngram,
    int32_t* out_num_ramos,
    int32_t* out_comprimentos,
    int32_t* out_tokens
) {
    try {
        if (out_num_ramos) *out_num_ramos = 0;
        if (!handle || !out_comprimentos || !out_tokens || max_ramos <= 0 || max_prof <= 0) return -1;
        const int stride_prof = max_prof;
        const int lim_prof = std::min(max_prof, LOOKUP_MAX_PROPOSTAS);
        if (max_ramos > LOOKUP_MAX_RAMOS) max_ramos = LOOKUP_MAX_RAMOS;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        pool->consultas.fetch_add(1u, std::memory_order_relaxed);
        std::shared_lock<std::shared_mutex> lk(pool->mtx);
        const auto res = pool->indice.consultar_multi_ramo(
            tok_ancora, lim_prof, min_ngram, LOOKUP_MAX_NGRAM, kVocabPadrao, max_ramos
        );
        if (out_num_ramos) *out_num_ramos = res.quantidade_ramos;
        if (res.quantidade_ramos > 0) {
            pool->hits.fetch_add(1u, std::memory_order_relaxed);
        }
        for (int r = 0; r < res.quantidade_ramos; ++r) {
            const auto& ramo = res.ramos[size_t(r)];
            const int len = std::min(ramo.quantidade, lim_prof);
            out_comprimentos[r] = len;
            for (int j = 0; j < len; ++j) {
                out_tokens[r * stride_prof + j] = ramo.propostas[size_t(j)];
            }
        }
        return res.quantidade_ramos;
    } catch (...) {
        if (out_num_ramos) *out_num_ramos = 0;
        return -1;
    }
}

extern "C" int mk_lookup_compartilhado_consultar_contexto_multi_ramo(
    void* handle,
    const int32_t* contexto,
    int n_ctx,
    int max_ramos,
    int max_prof,
    int min_ngram,
    int32_t* out_num_ramos,
    int32_t* out_comprimentos,
    int32_t* out_tokens
) {
    try {
        if (out_num_ramos) *out_num_ramos = 0;
        if (!handle || !contexto || n_ctx <= 0 || !out_comprimentos || !out_tokens || max_ramos <= 0 || max_prof <= 0) {
            return -1;
        }
        const int stride_prof = max_prof;
        const int lim_prof = std::min(max_prof, LOOKUP_MAX_PROPOSTAS);
        if (max_ramos > LOOKUP_MAX_RAMOS) max_ramos = LOOKUP_MAX_RAMOS;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        pool->consultas.fetch_add(1u, std::memory_order_relaxed);
        std::shared_lock<std::shared_mutex> lk(pool->mtx);
        const auto res = pool->consultar_contexto_multi_ramo_locked(
            contexto, n_ctx, lim_prof, min_ngram, LOOKUP_MAX_NGRAM, kVocabPadrao, max_ramos
        );
        if (out_num_ramos) *out_num_ramos = res.quantidade_ramos;
        if (res.quantidade_ramos > 0) {
            pool->hits.fetch_add(1u, std::memory_order_relaxed);
        }
        for (int r = 0; r < res.quantidade_ramos; ++r) {
            const auto& ramo = res.ramos[size_t(r)];
            const int len = std::min(ramo.quantidade, lim_prof);
            out_comprimentos[r] = len;
            for (int j = 0; j < len; ++j) {
                out_tokens[r * stride_prof + j] = ramo.propostas[size_t(j)];
            }
        }
        return res.quantidade_ramos;
    } catch (...) {
        if (out_num_ramos) *out_num_ramos = 0;
        return -1;
    }
}

extern "C" int mk_lookup_compartilhado_consultar_contexto_multi_ramo_ng(
    void* handle,
    const int32_t* contexto,
    int n_ctx,
    int max_ramos,
    int max_prof,
    int min_ngram,
    int max_ngram,
    int32_t* out_num_ramos,
    int32_t* out_comprimentos,
    int32_t* out_ngrams,
    int32_t* out_tokens
) {
    try {
        if (out_num_ramos) *out_num_ramos = 0;
        if (!handle || !contexto || n_ctx <= 0 || !out_comprimentos || !out_ngrams || !out_tokens ||
            max_ramos <= 0 || max_prof <= 0) {
            return -1;
        }
        const int stride_prof = max_prof;
        const int lim_prof = std::min(max_prof, LOOKUP_MAX_PROPOSTAS);
        if (max_ramos > LOOKUP_MAX_RAMOS) max_ramos = LOOKUP_MAX_RAMOS;
        const int max_ng_ef = (max_ngram >= min_ngram) ? std::min(max_ngram, LOOKUP_MAX_NGRAM) : LOOKUP_MAX_NGRAM;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        pool->consultas.fetch_add(1u, std::memory_order_relaxed);
        std::shared_lock<std::shared_mutex> lk(pool->mtx);
        const auto res = pool->consultar_contexto_multi_ramo_locked(
            contexto, n_ctx, lim_prof, min_ngram, max_ng_ef, kVocabPadrao, max_ramos
        );
        if (out_num_ramos) *out_num_ramos = res.quantidade_ramos;
        if (res.quantidade_ramos > 0) {
            pool->hits.fetch_add(1u, std::memory_order_relaxed);
        }
        for (int r = 0; r < res.quantidade_ramos; ++r) {
            const auto& ramo = res.ramos[size_t(r)];
            const int len = std::min(ramo.quantidade, lim_prof);
            out_comprimentos[r] = len;
            out_ngrams[r] = ramo.tamanho_ngram;
            for (int j = 0; j < len; ++j) {
                out_tokens[r * stride_prof + j] = ramo.propostas[size_t(j)];
            }
        }
        return res.quantidade_ramos;
    } catch (...) {
        if (out_num_ramos) *out_num_ramos = 0;
        return -1;
    }
}

extern "C" int mk_lookup_compartilhado_estatisticas(
    void* handle,
    uint64_t* out_tokens_indexados,
    uint64_t* out_consultas,
    uint64_t* out_hits
) {
    try {
        if (!handle) return -1;
        auto* pool = static_cast<IndiceLookupCompartilhado*>(handle);
        std::shared_lock<std::shared_mutex> lk(pool->mtx);
        if (out_tokens_indexados) *out_tokens_indexados = uint64_t(pool->indice.tamanho());
        if (out_consultas) *out_consultas = pool->consultas.load(std::memory_order_relaxed);
        if (out_hits) *out_hits = pool->hits.load(std::memory_order_relaxed);
        return 0;
    } catch (...) {
        return -1;
    }
}

// -------------------------------------------------------------------------------------------------
// B. Planejador + Verificador Tree Speculative `M = 16` (`arvore_especulativa_mi300.h`)
// -------------------------------------------------------------------------------------------------

extern "C" int mk_arvore_montar_e_planejar(
    int32_t tok_ancora,
    int32_t pos_raiz,
    const int8_t* pai_in,
    const int32_t* tokens_in,
    int32_t num_nos_in,
    const int32_t* lookup_tokens,
    const int32_t* lookup_comprimentos,
    int32_t lookup_num_ramos,
    int32_t lookup_max_prof,
    int64_t vocab,
    int32_t max_nos,
    int32_t* out_num_nos,
    int32_t* out_tokens,
    int8_t* out_pai,
    int32_t* out_pos,
    uint16_t* out_anc_mask,
    int8_t* out_anc_conv,
    int8_t* out_anc_ple,
    uint8_t* out_ordem_dfs,
    uint8_t* out_acao_dfs,
    uint8_t* out_prof_pilha_max
) {
#ifdef __HIP_DEVICE_COMPILE__
    (void)tok_ancora; (void)pos_raiz; (void)pai_in; (void)tokens_in; (void)num_nos_in;
    (void)lookup_tokens; (void)lookup_comprimentos; (void)lookup_num_ramos; (void)lookup_max_prof;
    (void)vocab; (void)max_nos; (void)out_num_nos; (void)out_tokens; (void)out_pai; (void)out_pos;
    (void)out_anc_mask; (void)out_anc_conv; (void)out_anc_ple; (void)out_ordem_dfs;
    (void)out_acao_dfs; (void)out_prof_pilha_max;
    return -1;
#else
    try {
        if (pos_raiz < 0) return -1;
        const int64_t vocab_ef = (vocab > 0) ? vocab : kVocabPadrao;
        if (tok_ancora < 0 || int64_t(tok_ancora) >= vocab_ef) return -1;
        const uint32_t lim_nos = (max_nos <= 0 || max_nos > ARVORE_MAX_NOS)
                                     ? uint32_t(ARVORE_MAX_NOS)
                                     : uint32_t(max_nos);

        ResultadoLookupMultiRamo lookup{};
        if (lookup_tokens && lookup_comprimentos && lookup_num_ramos > 0 && lookup_max_prof > 0) {
            const int32_t nr = std::min(lookup_num_ramos, LOOKUP_MAX_RAMOS);
            const int32_t mp = std::min(lookup_max_prof, LOOKUP_MAX_PROPOSTAS);
            for (int32_t r = 0; r < nr; ++r) {
                const int32_t len = std::min(lookup_comprimentos[r], mp);
                if (len <= 0) continue;
                auto& dst = lookup.ramos[size_t(lookup.quantidade_ramos++)];
                dst.quantidade = len;
                dst.tamanho_ngram = 3;
                dst.posicao_match = r;
                for (int32_t j = 0; j < len; ++j) {
                    dst.propostas[size_t(j)] = lookup_tokens[r * lookup_max_prof + j];
                }
            }
        }

        DescritorArvoreMI300 desc{};
        PlanoDfsArvoreMI300 plano{};

        // Convenção ABI de `tokens_in`:
        // - `pai_in != nullptr`: topologia explícita (`tokens_in[0]` = raiz, sobrescrita por `tok_ancora`);
        // - `pai_in == nullptr`: `tokens_in[0..num_nos_in-1]` são os drafts filhos da raiz `tok_ancora` (`draft_mtp`).
        if (pai_in != nullptr && tokens_in != nullptr && num_nos_in > 0) {
            if (num_nos_in > int32_t(lim_nos)) return -1;
            int8_t pais[ARVORE_MAX_NOS]{};
            int32_t toks[ARVORE_MAX_NOS]{};
            uint32_t n = uint32_t(num_nos_in);
            for (uint32_t i = 0; i < n; ++i) {
                pais[i] = pai_in[i];
                toks[i] = tokens_in[i];
            }
            pais[0] = -1;
            toks[0] = tok_ancora;

            // Mescla ramos de lookup na árvore explícita preservando prof_pilha_max <= 2 e num_nos <= lim_nos.
            for (int32_t r = 0; r < lookup.quantidade_ramos; ++r) {
                const auto& ramo = lookup.ramos[size_t(r)];
                int8_t pais_bkp[ARVORE_MAX_NOS]{};
                int32_t toks_bkp[ARVORE_MAX_NOS]{};
                std::memcpy(pais_bkp, pais, sizeof(pais));
                std::memcpy(toks_bkp, toks, sizeof(toks));
                const uint32_t n_bkp = n;

                int32_t atual = 0;
                for (int32_t j = 0; j < ramo.quantidade; ++j) {
                    const int32_t tk = ramo.propostas[size_t(j)];
                    if (tk < 0 || int64_t(tk) >= vocab_ef) break;
                    int32_t existente = -1;
                    for (uint32_t v = uint32_t(atual + 1); v < n; ++v) {
                        if (int32_t(pais[v]) == atual && toks[v] == tk) {
                            existente = int32_t(v);
                            break;
                        }
                    }
                    if (existente >= 0) {
                        atual = existente;
                        continue;
                    }
                    if (n >= lim_nos) break;
                    pais[n] = int8_t(atual);
                    toks[n] = tk;
                    atual = int32_t(n);
                    ++n;
                }
                if (n != n_bkp) {
                    const auto p_teste = planejar_dfs_arvore(pais, n);
                    if (!p_teste.valido || p_teste.prof_pilha_max > uint8_t(ARVORE_LDS_SLOTS)) {
                        std::memcpy(pais, pais_bkp, sizeof(pais));
                        std::memcpy(toks, toks_bkp, sizeof(toks));
                        n = n_bkp;
                    }
                }
            }

            bool ok_desc = false;
            desc = montar_descritor_arvore(pais, toks, n, pos_raiz, &ok_desc);
            if (!ok_desc) return -1;
            plano = planejar_dfs_arvore(pais, n);
            validar_plano_gdn_arvore(desc, plano, /*tem_spill=*/false);
        } else {
            const auto construida = construir_arvore_hibrida_mtp_lookup(
                tok_ancora, pos_raiz, tokens_in, num_nos_in, lookup, vocab_ef, lim_nos,
                /*exigir_pilha_sem_spill=*/true
            );
            if (!construida.valida) return -1;
            desc = construida.desc;
            plano = construida.plano;
            validar_plano_gdn_arvore(desc, plano, /*tem_spill=*/false);
        }

        if (out_num_nos) *out_num_nos = int32_t(desc.num_nos);
        if (out_prof_pilha_max) *out_prof_pilha_max = plano.prof_pilha_max;
        for (int i = 0; i < ARVORE_MAX_NOS; ++i) {
            if (out_tokens) out_tokens[i] = desc.tokens[i];
            if (out_pai) out_pai[i] = desc.pai[i];
            if (out_pos) out_pos[i] = desc.pos[i];
            if (out_anc_mask) out_anc_mask[i] = desc.anc_mask[i];
            if (out_anc_conv) {
                out_anc_conv[i * 3 + 0] = desc.anc_conv[i][0];
                out_anc_conv[i * 3 + 1] = desc.anc_conv[i][1];
                out_anc_conv[i * 3 + 2] = desc.anc_conv[i][2];
            }
            if (out_anc_ple) {
                out_anc_ple[i * 3 + 0] = desc.anc_ple[i][0];
                out_anc_ple[i * 3 + 1] = desc.anc_ple[i][1];
                out_anc_ple[i * 3 + 2] = desc.anc_ple[i][2];
            }
            if (out_ordem_dfs) out_ordem_dfs[i] = plano.ordem_dfs[i];
            if (out_acao_dfs) out_acao_dfs[i] = plano.acao_dfs[i];
        }
        return 0;
    } catch (...) {
        return -2;
    }
#endif
}

extern "C" int mk_arvore_verificar_greedy(
    const int8_t* pai,
    const int32_t* tokens,
    int32_t num_nos,
    int32_t pos_raiz,
    const int32_t* argmax,
    int32_t limite_n,
    int32_t* out_caminho_vencedor,
    int32_t* out_comprimento_caminho,
    int32_t* out_tokens_aceitos,
    int32_t* out_num_aceitos,
    int32_t* out_token_bonus
) {
    try {
        if (!pai || !tokens || !argmax || num_nos <= 0 || num_nos > ARVORE_MAX_NOS || pos_raiz < 0) {
            return -1;
        }
        bool ok_desc = false;
        const auto desc = montar_descritor_arvore(pai, tokens, uint32_t(num_nos), pos_raiz, &ok_desc);
        if (!ok_desc) return -1;
        const int32_t lim = (limite_n <= 0) ? num_nos : limite_n;
        const auto res = verificar_arvore_greedy(desc, argmax, lim);
        if (out_comprimento_caminho) *out_comprimento_caminho = res.tokens_aceitos;
        if (out_num_aceitos) *out_num_aceitos = res.tokens_aceitos;
        if (out_token_bonus) *out_token_bonus = res.token_bonus;
        for (int i = 0; i < ARVORE_MAX_NOS; ++i) {
            if (out_caminho_vencedor) out_caminho_vencedor[i] = (i < res.tokens_aceitos) ? res.caminho_vencedor[i] : -1;
            if (out_tokens_aceitos) out_tokens_aceitos[i] = (i < res.tokens_aceitos) ? res.tokens_gerados[i] : -1;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

// -------------------------------------------------------------------------------------------------
// C. Kernels HIP `gfx950` (0 spill, 0 ds_bpermute) para `T = 8` e Tree Speculative `M = 16`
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

extern "C" int mk_gdn_arvore_m16_bf16(
    const uint16_t* conv_out,
    const uint16_t* qkvzba,
    const uint16_t* a_log_bf16,
    const uint16_t* dt_bias_bf16,
    const uint16_t* w_norm_bf16,
    const float* s_in,
    float* s_pilha,
    float* s_nos,
    uint16_t* out_gated,
    const uint8_t* ordem_dfs,
    const uint8_t* acao_dfs,
    int N,
    int HV,
    void* stream_ptr
) {
    try {
        if (!conv_out || !qkvzba || !a_log_bf16 || !dt_bias_bf16 || !w_norm_bf16 ||
            !s_in || !out_gated || !ordem_dfs || !acao_dfs || N < 1 || N > ARVORE_MAX_NOS) {
            return -1;
        }
        if (N > 1 && !s_pilha) return -1;
        if (HV == 32) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_gdn_arvore_m16_bf16<32u, 16u>),
                dim3(32u), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
                conv_out, qkvzba, a_log_bf16, dt_bias_bf16, w_norm_bf16,
                s_in, s_pilha, s_nos, out_gated, ordem_dfs, acao_dfs, uint32_t(N)
            );
            return int(hipGetLastError());
        }
        if (HV == 48) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_gdn_arvore_m16_bf16<48u, 16u>),
                dim3(48u), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
                conv_out, qkvzba, a_log_bf16, dt_bias_bf16, w_norm_bf16,
                s_in, s_pilha, s_nos, out_gated, ordem_dfs, acao_dfs, uint32_t(N)
            );
            return int(hipGetLastError());
        }
        return -1;
    } catch (...) {
        return -1;
    }
}

extern "C" int mk_qsa_arvore_m16_bf16(
    const uint16_t* q_arvore,
    const uint16_t* k_arvore,
    const uint16_t* v_arvore,
    const uint16_t* anc_mask,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const int64_t* paginas_slot,
    const int64_t* top_g,
    uint16_t* attn_out,
    int N,
    int pos_raiz,
    int k_top,
    int HQ,
    int64_t pagina_base,
    void* stream_ptr
) {
    try {
        if (!q_arvore || !k_arvore || !v_arvore || !anc_mask || !attn_out ||
            N < 1 || N > ARVORE_MAX_NOS || pos_raiz < 0 || k_top < 0 ||
            (pos_raiz > 0 && (!k_cache || !v_cache)) || (k_top > 0 && !top_g)) {
            return -1;
        }
        // Fail-loud (A4): acima do orçamento QSA (2048 + cauda 3 = 2051), exigir seleção esparsa `top_g`
        // para impedir divergência silenciosa contra o forward esparso do modelo alvo.
        if (pos_raiz > 2051 && (k_top <= 0 || !top_g)) {
            return -2;
        }
        if (HQ == 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_qsa_arvore_m16_bf16<8u>),
                dim3(uint32_t(N), 2u), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
                q_arvore, k_arvore, v_arvore, anc_mask, k_cache, v_cache, paginas_slot, top_g, attn_out,
                uint32_t(N), uint32_t(pos_raiz), uint32_t(k_top), pagina_base
            );
            return int(hipGetLastError());
        }
        if (HQ == 24) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kernel_qsa_arvore_m16_bf16<12u>),
                dim3(uint32_t(N), 2u), dim3(256u), 0, reinterpret_cast<hipStream_t>(stream_ptr),
                q_arvore, k_arvore, v_arvore, anc_mask, k_cache, v_cache, paginas_slot, top_g, attn_out,
                uint32_t(N), uint32_t(pos_raiz), uint32_t(k_top), pagina_base
            );
            return int(hipGetLastError());
        }
        return -1;
    } catch (...) {
        return -1;
    }
}
