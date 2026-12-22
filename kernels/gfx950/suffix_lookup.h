/**
 * Prompt/Suffix Lookup O(1) em CPU (< 0,1 ms em contexto 262k) para especulação determinística na MI300X (`gfx942`).
 *
 * Responsabilidades:
 * - manter `IndiceLookupSufixo`, índice hash aberto fixo (`TAB_CAP = 1 << 18`) por trigrama com lista encadeada
 *   reversa `prev_[i]`, cobrindo todo o contexto com inserção O(1) amortizada (crescimento geométrico),
 *   `truncar()` O(removidos) e `limpar()`;
 * - consultar em O(1) estrito até `MAX_CADEIA = 32` ocorrências recentes do trigrama final e até
 *   `MAX_SALTOS_BUCKET = 128` saltos de colisão no bucket, estendendo o casamento até `max_ngram` (até 16) e
 *   extraindo até `LOOKUP_MAX_PROPOSTAS = 16` propostas com suporte a repetição periódica e validação `[0, vocab)`;
 * - fornecer `consultar_multi_ramo()` devolvendo até `LOOKUP_MAX_RAMOS = 4` continuações distintas ordenadas por
 *   `(tamanho_ngram desc, posicao_match desc)`, garantindo `ramos[0] == consultar()` para alimentar a construção
 *   de árvores especulativas M = 16 na MI300X;
 * - preservar `buscar_lookup_ngram()` (oráculo linear O(L) sobre todo o histórico) para validação de paridade.
 *
 * @package megakernel.native.gfx942
 * @llmdoc Puro C++17 em CPU, sem dependência de Win32 nem de `apu-target`. Todas as propostas são validadas pelo
 *   modelo alvo no verify M = 16 da MI300X, preservando distribuição 100% exata (δ = 0).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace megakernel::mi300::spec {

/** Quantidade máxima de propostas devolvidas pelo Prompt Lookup (suporta árvores e janelas até M = 16). */
inline constexpr int32_t LOOKUP_MAX_PROPOSTAS = 16;

/** Quantidade máxima de ramos distintos devolvidos por `consultar_multi_ramo()`. */
inline constexpr int32_t LOOKUP_MAX_RAMOS = 4;

/** Comprimento máximo padrão de casamento de sufixo suportado pelo índice. */
inline constexpr int32_t LOOKUP_MAX_NGRAM = 16;

/**
 * Resultado de uma consulta simples de Prompt Lookup N-gram sobre o histórico da requisição.
 *
 * @llmdoc Quando `encontrou == false`, `quantidade == 0`, `tamanho_ngram == 0` e `posicao_match == -1`.
 */
struct ResultadoLookupDraft {
    bool encontrou = false;                                  ///< verdadeiro quando achou casamento válido >= min_ngram
    int32_t tamanho_ngram = 0;                               ///< comprimento N do casamento encontrado
    int32_t posicao_match = -1;                              ///< índice no histórico onde termina o N-gram casado
    int32_t quantidade = 0;                                  ///< quantidade de propostas válidas (`0..16`)
    std::array<int32_t, LOOKUP_MAX_PROPOSTAS> propostas{};   ///< tokens propostos em ordem
    int32_t passos_cadeia = 0;                               ///< ocorrências de trigrama examinadas (`<= MAX_CADEIA`)
    int32_t passos_saltos = 0;                               ///< saltos de bucket percorridos (`<= MAX_SALTOS_BUCKET`)
};

/**
 * Um ramo candidato retornado na consulta multi-ramo para árvores híbridas MTP + Lookup na MI300X.
 *
 * @llmdoc Todos os `quantidade` tokens de `propostas` já passaram pela validação estrita `[0, vocab)`.
 */
struct RamoLookupDraft {
    int32_t tamanho_ngram = 0;                               ///< comprimento N do casamento deste ramo
    int32_t posicao_match = -1;                              ///< índice mais recente no histórico com esta continuação
    int32_t quantidade = 0;                                  ///< quantidade de propostas válidas (`1..16`)
    std::array<int32_t, LOOKUP_MAX_PROPOSTAS> propostas{};   ///< continuação de tokens deste ramo
};

/**
 * Resultado multi-ramo com até 4 continuações distintas ordenadas por `(tamanho_ngram desc, posicao_match desc)`.
 *
 * @llmdoc Quando `quantidade_ramos > 0` e `min_ngram >= 3`, `ramos[0]` coincide exatamente com `consultar()`.
 */
struct ResultadoLookupMultiRamo {
    int32_t quantidade_ramos = 0;                            ///< quantidade de ramos distintos encontrados (`0..4`)
    std::array<RamoLookupDraft, LOOKUP_MAX_RAMOS> ramos{};   ///< ramos ordenados por prioridade
};

/**
 * Extrai `k_desejado` tokens de continuação após `pos_match` em `tokens[0..L-1]` + `ancora` (suporte periódico).
 *
 * @param tokens histórico comprometido `[0, L)`
 * @param ancora token âncora na posição `L`
 * @param pos_match índice no histórico onde termina o casamento (`0 <= pos_match < L`)
 * @param k_desejado quantidade de tokens a extrair (`1..LOOKUP_MAX_PROPOSTAS`)
 * @param vocab tamanho do vocabulário para validação estrita `[0, vocab)`
 * @param destino vetor de saída das propostas
 * @param permitir_extensao_periodica quando verdadeiro (auto-histórico onde `ancora` reside na posição `L`),
 *   estende `pos_match + 1 + j >= L` usando `ancora` e o próprio prefixo recém-extraído; quando falso (consulta
 *   por contexto externo), exige todos os `k_desejado` tokens dentro de `[0, L)`
 * @return bool verdadeiro se todos os `k_desejado` tokens são válidos no vocabulário `[0, vocab)`
 * @llmdoc Quando `permitir_extensao_periodica=true` e `pos_match + 1 + j` ultrapassa `L`, lê a âncora (em `L`)
 *   e o próprio prefixo recém-extraído (acima de `L`), reproduzindo fielmente padrões periódicos de repetição.
 */
inline bool extrair_propostas_lookup(const std::vector<int32_t>& tokens,
                                     int32_t ancora,
                                     int64_t pos_match,
                                     int32_t k_desejado,
                                     int64_t vocab,
                                     std::array<int32_t, LOOKUP_MAX_PROPOSTAS>& destino,
                                     bool permitir_extensao_periodica = true,
                                     int32_t* quantidade_out = nullptr) noexcept {
    if (quantidade_out) *quantidade_out = 0;
    const int64_t L = int64_t(tokens.size());
    if (pos_match < 0 || pos_match >= L || k_desejado < 1 || k_desejado > LOOKUP_MAX_PROPOSTAS || vocab <= 0) {
        return false;
    }
    if (!quantidade_out && !permitir_extensao_periodica && (pos_match + int64_t(k_desejado)) >= L) {
        return false;
    }
    destino.fill(0);
    int32_t qtd = 0;
    for (int32_t j = 0; j < k_desejado; ++j) {
        const int64_t idx = pos_match + 1 + j;
        if (!permitir_extensao_periodica && idx >= L) break;
        int32_t tk = -1;
        if (idx < L) {
            tk = tokens[size_t(idx)];
        } else if (idx == L) {
            tk = ancora;
        } else {
            tk = destino[size_t(idx - L - 1)];
        }
        if (tk < 0) {
            // Fronteira de sentinela entre conversas: trunca preservando o prefixo válido quando `quantidade_out != nullptr`.
            if (quantidade_out) break;
            return false;
        }
        if (int64_t(tk) >= vocab) return false;
        destino[size_t(qtd++)] = tk;
    }
    if (quantidade_out) {
        *quantidade_out = qtd;
        return qtd > 0;
    }
    return qtd == k_desejado;
}

/**
 * Busca linear reversa O(L) do casamento de sufixo mais longo e mais recente em todo o histórico (oráculo exato).
 *
 * @param historico tokens comprometidos `[0, L)`, anteriores à âncora atual
 * @param ancora token âncora na posição `L`
 * @param k_desejado quantidade de propostas desejadas (`1..LOOKUP_MAX_PROPOSTAS`)
 * @param min_ngram tamanho mínimo do N-gram para aceitar o casamento
 * @param max_ngram tamanho máximo do N-gram verificado (ex.: 8 ou 16)
 * @param vocab tamanho do vocabulário para validação estrita dos IDs em `[0, vocab)`
 * @return ResultadoLookupDraft propostas extraídas ou `encontrou = false` quando sem casamento suficiente
 * @llmdoc Varre todo o histórico `[min_ngram - 1, L - 1]` de trás para frente sem corte fixo de janela. Prefere o
 *   maior N-gram em `[min_ngram, max_ngram]` com todas as `k_desejado` propostas válidas em `[0, vocab)` e, em
 *   empate, o casamento mais recente; para ao atingir `max_ngram` com propostas válidas.
 */
inline ResultadoLookupDraft buscar_lookup_ngram(const std::vector<int32_t>& historico,
                                                int32_t ancora,
                                                int32_t k_desejado,
                                                int32_t min_ngram,
                                                int32_t max_ngram,
                                                int64_t vocab) {
    ResultadoLookupDraft r{};
    if (k_desejado < 1 || k_desejado > LOOKUP_MAX_PROPOSTAS || vocab <= 0) return r;
    if (min_ngram < 2) min_ngram = 2;
    if (max_ngram < min_ngram) max_ngram = min_ngram;
    const int64_t L = int64_t(historico.size());
    if (L < int64_t(min_ngram)) return r;

    auto token_seq = [&](int64_t idx) -> int32_t {
        return (idx == L) ? ancora : historico[size_t(idx)];
    };

    int32_t melhor_n = 0;
    int64_t melhor_pos = -1;
    std::array<int32_t, LOOKUP_MAX_PROPOSTAS> melhor_props{};

    const int64_t ini_busca = int64_t(min_ngram - 1);
    for (int64_t i = L - 1; i >= ini_busca; --i) {
        if (historico[size_t(i)] != ancora) continue;
        int32_t n = 1;
        const int32_t limite_d = int32_t(std::min<int64_t>(int64_t(max_ngram), i + 1));
        while (n < limite_d && historico[size_t(i - n)] == token_seq(L - n)) {
            ++n;
        }
        if (n >= min_ngram && n > melhor_n) {
            std::array<int32_t, LOOKUP_MAX_PROPOSTAS> props_cand{};
            if (extrair_propostas_lookup(historico, ancora, i, k_desejado, vocab, props_cand)) {
                melhor_n = n;
                melhor_pos = i;
                melhor_props = props_cand;
                if (melhor_n >= max_ngram) break;
            }
        }
    }

    if (melhor_pos < 0 || melhor_n < min_ngram) return r;
    r.encontrou = true;
    r.tamanho_ngram = melhor_n;
    r.posicao_match = int32_t(melhor_pos);
    r.quantidade = k_desejado;
    r.propostas = melhor_props;
    return r;
}

/**
 * Índice hash O(1) de sufixos por trigrama cobrindo contextos extensos (262k+) com rollback exato.
 *
 * Responsabilidades:
 * - indexar cada trigrama `(t[i-2], t[i-1], t[i])` em tabela aberta fixa `TAB_CAP = 1 << 18` com encadeamento
 *   reverso `prev_[i]`, permitindo inserção amortizada O(1), `truncar(novo_tamanho)` O(removidos) e `limpar()`;
 * - atender consultas simples (`consultar`) e multi-ramo (`consultar_multi_ramo`, até 4 ramos distintos) em O(1)
 *   percorrendo no máximo `MAX_CADEIA = 32` ocorrências recentes do trigrama final e `MAX_SALTOS_BUCKET = 128`.
 *
 * @package megakernel.native.gfx942
 * @llmdoc A tabela `cabeca_` (1 MiB) reside no heap para não pressionar a pilha. Como `prev_[i]` encadeia índices
 *   estritamente decrescentes no bucket, `truncar()` restaura o topo do bucket em ordem reversa sem reconstruir o índice.
 */
class IndiceLookupSufixo {
public:
    /** Capacidade fixa da tabela hash de trigramas (262.144 buckets, potência de 2). */
    static constexpr uint32_t TAB_CAP = 1u << 18;
    /** Máscara de indexação da tabela hash. */
    static constexpr uint32_t TAB_MASCARA = TAB_CAP - 1u;
    /** Limite de ocorrências recentes do trigrama examinadas por consulta (garante O(1) < 0,1 ms). */
    static constexpr int32_t MAX_CADEIA = 32;
    /** Limite de saltos no bucket para manter O(1) estrito mesmo sob colisões de hash. */
    static constexpr int32_t MAX_SALTOS_BUCKET = 128;
    /** Limite superior de tokens removidos para preferir `truncar` O(removidos) / `clonar_ate` sobre reconstrução. */
    static constexpr size_t LIMITE_TRUNCAR_RAPIDO = 65536u;

    /**
     * Inicializa o índice vazio com tabela de cabeças de bucket preenchida em -1.
     *
     * @llmdoc Custo único na construção da vaga; reutilizado entre requisições via `limpar()`.
     */
    IndiceLookupSufixo() : cabeca_(TAB_CAP, -1) {}

    /**
     * Reserva capacidade nos vetores de tokens e encadeamento reverso para evitar realocações.
     *
     * @param capacidade quantidade esperada de tokens no contexto
     * @return void
     */
    void reservar(size_t capacidade) {
        tokens_.reserve(capacidade);
        prev_.reserve(capacidade);
    }

    /**
     * Insere um único token no final do histórico e indexa o trigrama recém-formado em O(1) amortizado.
     *
     * @param token ID do token comprometido
     * @return void
     * @llmdoc Para `idx < 2` não há trigrama ainda e `prev_[idx]` recebe -1; a partir de `idx >= 2`, o índice `idx`
     *   torna-se a nova cabeça do bucket do trigrama `(t[idx-2], t[idx-1], t[idx])`.
     */
    void adicionar(int32_t token) {
        const int32_t idx = int32_t(tokens_.size());
        tokens_.push_back(token);
        if (idx >= 2) {
            const uint32_t b = hash_trigrama(tokens_[size_t(idx - 2)], tokens_[size_t(idx - 1)], token);
            prev_.push_back(cabeca_[b]);
            cabeca_[b] = idx;
        } else {
            prev_.push_back(-1);
        }
    }

    /**
     * Insere uma sequência contígua de tokens `int32_t` no final do histórico com crescimento geométrico O(L).
     *
     * @param dados ponteiro para os tokens (pode ser nulo se `n == 0`)
     * @param n quantidade de tokens
     * @return void
     * @llmdoc Usa `garantir_capacidade()` (dobramento geométrico a partir de 4096) em vez de reserva exata por bloco.
     */
    void adicionar_bloco(const int32_t* dados, size_t n) {
        if (!n || !dados) return;
        garantir_capacidade(tokens_.size() + n);
        for (size_t i = 0; i < n; ++i) adicionar(dados[i]);
    }

    /**
     * Insere uma sequência de tokens `int64_t` (validados na faixa `int32_t`) no final do histórico em O(L).
     *
     * @param dados vetor de tokens do protocolo/prompt
     * @return void
     * @throws std::out_of_range se qualquer token estiver fora de `[INT32_MIN, INT32_MAX]` (sem truncamento silencioso)
     * @llmdoc Valida toda a faixa antes de inserir para preservar atomicidade; usa `garantir_capacidade()` para
     *   manter crescimento geométrico de `tokens_` e `prev_`.
     */
    void adicionar_bloco(const std::vector<int64_t>& dados) {
        if (dados.empty()) return;
        constexpr int64_t MIN_I32 = int64_t(std::numeric_limits<int32_t>::min());
        constexpr int64_t MAX_I32 = int64_t(std::numeric_limits<int32_t>::max());
        for (const int64_t t : dados) {
            if (t < MIN_I32 || t > MAX_I32) {
                throw std::out_of_range("adicionar_bloco: int64_t token outside the int32_t range");
            }
        }
        garantir_capacidade(tokens_.size() + dados.size());
        for (const int64_t t : dados) adicionar(int32_t(t));
    }

    /**
     * Substitui todo o conteúdo do índice pelos `n` tokens fornecidos (ex.: retomada de prefixo Radix).
     *
     * @param dados ponteiro para os tokens do prefixo
     * @param n quantidade de tokens
     * @return void
     * @llmdoc Limpa o estado anterior e reconstrói os buckets em passagem única O(n).
     */
    void atribuir(const int32_t* dados, size_t n) {
        limpar();
        adicionar_bloco(dados, n);
    }

    /**
     * Desfaz as inserções acima de `novo_tamanho` em O(`tamanho() - novo_tamanho`) mantendo os buckets exatos.
     *
     * @param novo_tamanho novo comprimento desejado do histórico
     * @return void
     * @llmdoc Percorre de trás para frente restaurando `cabeca_[b] = prev_[idx]` com fidelidade absoluta.
     */
    void truncar(size_t novo_tamanho) noexcept {
        if (novo_tamanho >= tokens_.size()) return;
        for (size_t i = tokens_.size(); i > novo_tamanho; --i) {
            const size_t idx = i - 1;
            if (idx >= 2) {
                const uint32_t b = hash_trigrama(tokens_[idx - 2], tokens_[idx - 1], tokens_[idx]);
                cabeca_[b] = prev_[idx];
            }
        }
        tokens_.resize(novo_tamanho);
        prev_.resize(novo_tamanho);
    }

    /**
     * Trunca o índice em `O(tamanho() - limite)` somente se `[0, limite)` coincidir bit-a-bit com `esperado`.
     *
     * @param esperado ponteiro para os `limite` tokens esperados do prefixo restaurado
     * @param limite comprimento alvo após o corte (`0` esvazia o índice)
     * @return bool verdadeiro se o corte rápido validado por `memcmp` foi aplicado; falso se requer reconstrução
     * @llmdoc Elimina a reconstrução `O(L)` (`~28 ms` em 130k tokens) em rollbacks in-place de `ckpt_prompt` e
     *   `ckpt_multi`, mantendo garantia `0-ULP` de identidade exata da tabela `cabeca_` e `prev_`.
     */
    bool truncar_se_prefixo(const int32_t* esperado, size_t limite) noexcept {
        if (limite == 0u) {
            limpar();
            return true;
        }
        if (!esperado || tokens_.size() < limite) return false;
        if ((tokens_.size() - limite) > LIMITE_TRUNCAR_RAPIDO) return false;
        if (std::memcmp(tokens_.data(), esperado, limite * sizeof(int32_t)) != 0) return false;
        truncar(limite);
        return true;
    }

    /**
     * Clona o estado hash de `origem` em `memcpy` contíguo e trunca até `limite` após validar `esperado` por `memcmp`.
     *
     * @param origem índice fonte (ex.: vaga origem de Fork H2H CoW) contendo `[0, limite)` como prefixo exato
     * @param esperado ponteiro para os `limite` tokens esperados do checkpoint clonado
     * @param limite comprimento exato do prefixo clonado
     * @return bool verdadeiro se o clone rápido (`~0,12 ms` em 130k tokens) concluiu; falso se requer `atribuir`
     * @llmdoc Substitui `130k` inserções hash escalares (`~28 ms` por fork sob `_trava_gpu`) por cópia vetorial de
     *   `cabeca_` (`1 MiB`) + `tokens_`/`prev_` + `truncar(limite)` em `O(origem.tamanho() - limite)`, 100% bit-exato.
     */
    bool clonar_ate(const IndiceLookupSufixo& origem, const int32_t* esperado, size_t limite) {
        if (this == &origem) return truncar_se_prefixo(esperado, limite);
        if (limite == 0u) {
            limpar();
            return true;
        }
        if (!esperado || origem.tokens_.size() < limite) return false;
        if ((origem.tokens_.size() - limite) > LIMITE_TRUNCAR_RAPIDO) return false;
        if (std::memcmp(origem.tokens_.data(), esperado, limite * sizeof(int32_t)) != 0) return false;
        std::vector<int32_t> novos_tokens(origem.tokens_);
        std::vector<int32_t> novo_prev(origem.prev_);
        cabeca_ = origem.cabeca_;
        tokens_ = std::move(novos_tokens);
        prev_ = std::move(novo_prev);
        truncar(limite);
        return true;
    }

    /**
     * Esvazia completamente o índice para uma nova requisição.
     *
     * @return void
     * @llmdoc Usa `truncar(0)` quando a população é menor que `TAB_CAP / 4` (evita varrer 1 MiB em requisições curtas).
     */
    void limpar() noexcept {
        if (tokens_.size() < size_t(TAB_CAP / 4u)) {
            truncar(0);
            return;
        }
        std::fill(cabeca_.begin(), cabeca_.end(), -1);
        tokens_.clear();
        prev_.clear();
    }

    /**
     * Retorna a quantidade atual de tokens indexados no histórico.
     *
     * @return size_t comprimento `L` do histórico
     */
    size_t tamanho() const noexcept { return tokens_.size(); }

    /**
     * Indica se o histórico indexado está vazio.
     *
     * @return bool verdadeiro quando `tamanho() == 0`
     */
    bool vazio() const noexcept { return tokens_.empty(); }

    /**
     * Acesso somente leitura ao vetor interno de tokens comprometidos.
     *
     * @return const std::vector<int32_t>& histórico completo `[0, L)`
     */
    const std::vector<int32_t>& tokens() const noexcept { return tokens_; }

    /**
     * Consulta O(1) acotada do casamento de sufixo mais longo e mais recente nas últimas `MAX_CADEIA` ocorrências.
     *
     * @param ancora token âncora na posição `L`
     * @param k_desejado quantidade de propostas desejadas (`1..LOOKUP_MAX_PROPOSTAS`)
     * @param min_ngram tamanho mínimo do N-gram aceito (`>= 2`, recomendado `>= 3`)
     * @param max_ngram tamanho máximo do N-gram verificado (até `16`)
     * @param vocab tamanho do vocabulário para validação estrita dos IDs `[0, vocab)`
     * @return ResultadoLookupDraft melhor casamento válido encontrado ou `encontrou = false`
     * @llmdoc Contrato acotado O(1) (`< 0,1 ms` em 32k–262k): percorre no máximo `MAX_CADEIA = 32` ocorrências do
     *   trigrama e `MAX_SALTOS_BUCKET = 128` saltos, descartando candidatos fora de `[0, vocab)` durante a escolha
     *   para manter paridade exata com `consultar_multi_ramo().ramos[0]`.
     */
    ResultadoLookupDraft consultar(int32_t ancora,
                                   int32_t k_desejado,
                                   int32_t min_ngram,
                                   int32_t max_ngram,
                                   int64_t vocab) const {
        ResultadoLookupDraft r{};
        if (k_desejado < 1 || k_desejado > LOOKUP_MAX_PROPOSTAS || vocab <= 0) return r;
        if (min_ngram < 2) min_ngram = 2;
        if (max_ngram < min_ngram) return r;
        const int64_t L = int64_t(tokens_.size());
        if (L < int64_t(min_ngram)) return r;

        int32_t melhor_n = 0;
        int32_t melhor_qtd = 0;
        int64_t melhor_pos = -1;
        std::array<int32_t, LOOKUP_MAX_PROPOSTAS> melhor_props{};
        int32_t cadeia = 0;
        int32_t saltos = 0;

        // Só utiliza o índice de trigrama (n >= 3) quando max_ngram >= 3; com max_ngram == 2 vai direto ao bigrama.
        if (max_ngram >= 3 && L >= 2) {
            const int32_t t_m1 = tokens_[size_t(L - 1)];
            const int32_t t_m2 = tokens_[size_t(L - 2)];
            if (ancora >= 0 && t_m1 >= 0 && t_m2 >= 0) {
                const uint32_t b = hash_trigrama(t_m2, t_m1, ancora);
                const int32_t pos_min = std::max<int32_t>(2, min_ngram - 1);
                int32_t pos = cabeca_[b];
                while (pos >= pos_min && cadeia < MAX_CADEIA && saltos < MAX_SALTOS_BUCKET) {
                    ++saltos;
                    if (tokens_[size_t(pos)] == ancora && tokens_[size_t(pos - 1)] == t_m1 &&
                        tokens_[size_t(pos - 2)] == t_m2) {
                        ++cadeia;
                        int32_t n = 3;
                        const int32_t lim_d = int32_t(std::min<int64_t>(int64_t(max_ngram), int64_t(pos) + 1));
                        while (n < lim_d && tokens_[size_t(pos - n)] >= 0 &&
                               tokens_[size_t(pos - n)] == tokens_[size_t(L - n)]) {
                            ++n;
                        }
                        if (n >= min_ngram && n <= max_ngram && n > melhor_n) {
                            std::array<int32_t, LOOKUP_MAX_PROPOSTAS> props_cand{};
                            int32_t qtd_cand = 0;
                            if (extrair_propostas_lookup(tokens_, ancora, pos, k_desejado, vocab, props_cand, true, &qtd_cand)) {
                                melhor_n = n;
                                melhor_qtd = qtd_cand;
                                melhor_pos = pos;
                                melhor_props = props_cand;
                                if (melhor_n >= max_ngram && melhor_qtd == k_desejado) break;
                            }
                        }
                    }
                    pos = prev_[size_t(pos)];
                }
            }
        }

        // Suporte de compatibilidade para min_ngram == 2 (direto quando max_ngram == 2 ou fallback sem trigrama).
        if (melhor_pos < 0 && min_ngram == 2) {
            const int32_t t_m1 = tokens_[size_t(L - 1)];
            if (ancora >= 0 && t_m1 >= 0) {
                const int64_t ini_bigrama = std::max<int64_t>(1, L - 4096);
                for (int64_t i = L - 1; i >= ini_bigrama; --i) {
                    if (tokens_[size_t(i)] == ancora && tokens_[size_t(i - 1)] == t_m1) {
                        std::array<int32_t, LOOKUP_MAX_PROPOSTAS> props_cand{};
                        int32_t qtd_cand = 0;
                        if (extrair_propostas_lookup(tokens_, ancora, i, k_desejado, vocab, props_cand, true, &qtd_cand)) {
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

    /**
     * Consulta multi-ramo O(1) devolvendo até `max_ramos` (<= 4) continuações distintas para árvores MTP + Lookup.
     *
     * @param ancora token âncora na posição `L`
     * @param k_desejado comprimento de cada continuação (`1..LOOKUP_MAX_PROPOSTAS`)
     * @param min_ngram tamanho mínimo do N-gram aceito (`>= 3`, ajustado para 3 se menor)
     * @param max_ngram tamanho máximo do N-gram verificado (até `16`)
     * @param vocab tamanho do vocabulário para validação estrita dos IDs `[0, vocab)`
     * @param max_ramos teto de ramos distintos desejados (`1..LOOKUP_MAX_RAMOS`, padrão 4)
     * @return ResultadoLookupMultiRamo ramos distintos ordenados por `(tamanho_ngram desc, posicao_match desc)`
     * @llmdoc Percorre até `MAX_CADEIA = 32` ocorrências recentes do trigrama final e `MAX_SALTOS_BUCKET = 128`
     *   saltos, deduplicando continuações idênticas e preservando `ramos[0]` idêntico ao retorno de `consultar()`.
     */
    ResultadoLookupMultiRamo consultar_multi_ramo(int32_t ancora,
                                                  int32_t k_desejado,
                                                  int32_t min_ngram,
                                                  int32_t max_ngram,
                                                  int64_t vocab,
                                                  int32_t max_ramos = LOOKUP_MAX_RAMOS) const {
        ResultadoLookupMultiRamo saida{};
        if (k_desejado < 1 || k_desejado > LOOKUP_MAX_PROPOSTAS || vocab <= 0 || max_ramos < 1) return saida;
        if (max_ramos > LOOKUP_MAX_RAMOS) max_ramos = LOOKUP_MAX_RAMOS;
        if (min_ngram < 3) min_ngram = 3;
        if (max_ngram < min_ngram) max_ngram = min_ngram;
        const int64_t L = int64_t(tokens_.size());
        if (L < int64_t(min_ngram)) return saida;

        const int32_t t_m1 = tokens_[size_t(L - 1)];
        const int32_t t_m2 = tokens_[size_t(L - 2)];
        if (ancora < 0 || t_m1 < 0 || t_m2 < 0) return saida;
        const uint32_t b = hash_trigrama(t_m2, t_m1, ancora);
        const int32_t pos_min = std::max<int32_t>(2, min_ngram - 1);

        std::array<RamoLookupDraft, size_t(MAX_CADEIA)> cands{};
        int32_t n_cands = 0;

        int32_t pos = cabeca_[b];
        int32_t cadeia = 0;
        int32_t saltos = 0;
        while (pos >= pos_min && cadeia < MAX_CADEIA && saltos < MAX_SALTOS_BUCKET) {
            ++saltos;
            if (tokens_[size_t(pos)] == ancora && tokens_[size_t(pos - 1)] == t_m1 &&
                tokens_[size_t(pos - 2)] == t_m2) {
                ++cadeia;
                int32_t n = 3;
                const int32_t lim_d = int32_t(std::min<int64_t>(int64_t(max_ngram), int64_t(pos) + 1));
                while (n < lim_d && tokens_[size_t(pos - n)] >= 0 &&
                       tokens_[size_t(pos - n)] == tokens_[size_t(L - n)]) {
                    ++n;
                }
                if (n >= min_ngram) {
                    std::array<int32_t, LOOKUP_MAX_PROPOSTAS> props{};
                    int32_t qtd_cand = 0;
                    if (extrair_propostas_lookup(tokens_, ancora, pos, k_desejado, vocab, props, true, &qtd_cand)) {
                        int32_t existente = -1;
                        for (int32_t c = 0; c < n_cands; ++c) {
                            if (cands[size_t(c)].quantidade != qtd_cand) continue;
                            bool igual = true;
                            for (int32_t j = 0; j < qtd_cand; ++j) {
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
                        } else if (n_cands < MAX_CADEIA) {
                            auto& dst = cands[size_t(n_cands++)];
                            dst.tamanho_ngram = n;
                            dst.posicao_match = pos;
                            dst.quantidade = qtd_cand;
                            dst.propostas = props;
                        }
                    }
                }
            }
            pos = prev_[size_t(pos)];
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

    /**
     * Hash determinístico de trigrama com mistura 64 bits (SplitMix) projetado em `[0, TAB_CAP)`.
     *
     * @param a token em `i - 2`
     * @param b token em `i - 1`
     * @param c token em `i`
     * @return uint32_t índice de bucket em `[0, TAB_CAP)`
     * @llmdoc Exposto publicamente para permitir testes determinísticos de saturação de colisões de bucket.
     */
    static inline uint32_t hash_trigrama(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t h = uint64_t(uint32_t(a)) * 0x9e3779b97f4a7c15ull;
        h ^= uint64_t(uint32_t(b)) * 0xbf58476d1ce4e5b9ull;
        h ^= uint64_t(uint32_t(c)) * 0x94d049bb133111ebull;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        h ^= h >> 31;
        return uint32_t(h) & TAB_MASCARA;
    }

private:
    /**
     * Garante capacidade mínima com crescimento geométrico (`>= 4096`, dobrando a capacidade atual) para O(L).
     *
     * @param necessario quantidade mínima de elementos após a inserção em lote
     * @return void
     * @llmdoc Evita realocações O(L^2) quando o prompt chega fatiado em blocos de 2048 tokens.
     */
    void garantir_capacidade(size_t necessario) {
        const size_t cap = tokens_.capacity();
        if (cap >= necessario) return;
        const size_t dobrada = cap ? (cap * 2u) : size_t(4096u);
        reservar(std::max(necessario, dobrada));
    }

    std::vector<int32_t> tokens_;
    std::vector<int32_t> prev_;
    std::vector<int32_t> cabeca_;
};

}  // namespace megakernel::mi300::spec
