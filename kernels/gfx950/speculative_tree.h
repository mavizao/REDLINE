/**
 * Tree Speculative Decoding M = 16 (distribuição 100% exata, δ = 0) para o motor MI350X (`gfx950`, CDNA4).
 *
 * Responsabilidades:
 * - definir `DescritorArvoreMI300` (`N <= 16`, topologia, posições, máscara causal `uint16_t anc_mask[16]`,
 *   ancestrais `anc_conv[16][3]` para conv1d GDN, `anc_ple[16][3]` para PLE dilatada 3 e mapa `anc_prof[16][16]`);
 * - planejar deterministicamente o percurso DFS da árvore via `planejar_dfs_arvore` (ordenação Strahler com filho
 *   mais pesado por último in-place), gerando `ordem_dfs[16]` e `acao_dfs[16]` com pilha de checkpoints de estado
 *   `S` da GDN (`prof_pilha_max <= 2` em LDS sem spill, até 3 com spill explícito) e guardas fail-loud para spill;
 * - construir árvores multi-ramo híbridas MTP + Prompt Lookup (`construir_arvore_hibrida_mtp_lookup`, deduplicando
 *   prefixos comuns com `prof_pilha_max <= 2`);
 * - executar a verificação greedy (`verificar_arvore_greedy`), além do contrato CPU de execução DFS + máscara causal
 *   + rollback/publicação GDN e KV.
 *
 * @package megakernel.native.gfx950
 * @llmdoc Código compartilhado host+device (`__host__ __device__` sob `__HIPCC__`, puro C++17 no host CPU) sem
 *   nenhuma dependência de `apu-target` nem de macros experimentais. Nenhum ramo rejeitado altera os estados
 *   persistentes GDN/KV antes da publicação do caminho vencedor (δ = 0).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "model_dimensions.h"

#ifndef __HIP_DEVICE_COMPILE__
#include <stdexcept>
#include <string>
#include <vector>
#include "suffix_lookup.h"
#endif

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define ARVORE_MI300_HD __host__ __device__ inline
#else
#define ARVORE_MI300_HD inline
#endif

namespace megakernel::mi300::spec {

/** Quantidade máxima de nós verificados simultaneamente na árvore especulativa M = 16. */
inline constexpr int32_t ARVORE_MAX_NOS = 16;

/** Quantidade de slots de checkpoint `S` residentes em LDS (sem spill): garante `prof_pilha_max <= 2`. */
inline constexpr int32_t ARVORE_LDS_SLOTS = 2;

/** Profundidade máxima absoluta suportada na pilha DFS (2 slots LDS + 1 slot de spill explícito). */
inline constexpr int32_t ARVORE_MAX_PILHA = 3;

/** Quantidade máxima permitida de nós com ramificação (`>= 2` filhos) em uma árvore de 16 nós. */
inline constexpr int32_t ARVORE_MAX_RAMIFICACOES = 7;

/** Tamanho do anel circular da convolução causal 1D da GDN. */
inline constexpr int32_t ARVORE_GDN_ANEL = MI300_GDN_ANEL_CONV;

/** Janela histórica BF16 mantida pela convolução dilatada 3 da PLE. */
inline constexpr int32_t ARVORE_PLE_JANELA_HIST = MI300_PLE_JANELA_HIST;

/** Ações de entrada (antes de processar o nó DFS) sobre a pilha de checkpoints de estado `S` da GDN. */
enum AcaoEntradaDfs : uint8_t {
    DFS_ENT_NENHUMA = 0u,  ///< `S` já contém o estado do pai (raiz ou transição in-place)
    DFS_ENT_PEEK = 1u,     ///< restaura `S` do topo da pilha sem desempilhar (irmão intermediário)
    DFS_ENT_POP = 2u,      ///< restaura `S` do topo da pilha e libera o slot (último filho in-place)
};

/** Ações de saída (após processar o nó DFS) sobre a pilha de checkpoints de estado `S` da GDN. */
enum AcaoSaidaDfs : uint8_t {
    DFS_SAI_NENHUMA = 0u,  ///< nó folha ou com filho único (sem empilhamento)
    DFS_SAI_PUSH = 1u,     ///< salva `S(u)` no slot da pilha para restauração pelos irmãos seguintes
};

/**
 * Codifica as ações de entrada e saída de um passo DFS em um único byte compacto.
 *
 * @param ent ação de entrada (`DFS_ENT_*`)
 * @param slot_ent slot `0..2` lido quando `ent != DFS_ENT_NENHUMA`
 * @param sai ação de saída (`DFS_SAI_*`)
 * @param slot_sai slot `0..2` gravado quando `sai == DFS_SAI_PUSH`
 * @return uint8_t byte compactado
 * @llmdoc Leiaute de bits: `[1:0] = ent`, `[3:2] = slot_ent`, `[5:4] = sai`, `[7:6] = slot_sai`.
 */
ARVORE_MI300_HD constexpr uint8_t codificar_acao_dfs(uint8_t ent,
                                                     uint8_t slot_ent,
                                                     uint8_t sai,
                                                     uint8_t slot_sai) noexcept {
    return uint8_t((ent & 3u) | ((slot_ent & 3u) << 2) | ((sai & 3u) << 4) | ((slot_sai & 3u) << 6));
}

/**
 * Extrai a ação de entrada (`DFS_ENT_*`) de um byte de ação DFS.
 * @param a ação compactada
 * @return uint8_t código `DFS_ENT_*`
 */
ARVORE_MI300_HD constexpr uint8_t dfs_acao_entrada(uint8_t a) noexcept { return uint8_t(a & 3u); }

/**
 * Extrai o índice de slot da pilha lido na entrada (`0..2`) de um byte de ação DFS.
 * @param a ação compactada
 * @return uint8_t índice do slot de entrada
 */
ARVORE_MI300_HD constexpr uint8_t dfs_slot_entrada(uint8_t a) noexcept { return uint8_t((a >> 2) & 3u); }

/**
 * Extrai a ação de saída (`DFS_SAI_*`) de um byte de ação DFS.
 * @param a ação compactada
 * @return uint8_t código `DFS_SAI_*`
 */
ARVORE_MI300_HD constexpr uint8_t dfs_acao_saida(uint8_t a) noexcept { return uint8_t((a >> 4) & 3u); }

/**
 * Extrai o índice de slot da pilha gravado na saída (`0..2`) de um byte de ação DFS.
 * @param a ação compactada
 * @return uint8_t índice do slot de saída
 */
ARVORE_MI300_HD constexpr uint8_t dfs_slot_saida(uint8_t a) noexcept { return uint8_t((a >> 6) & 3u); }

/**
 * Descritor topológico completo de uma árvore especulativa de até 16 nós (`N <= 16`) no MI350X (`gfx950`).
 *
 * @llmdoc Pré-computa em O(N^2) a máscara causal `uint16_t anc_mask[u]`, os índices de convolução causal da GDN
 *   (`anc_conv[u][3]`, distâncias 3, 2, 1), da PLE dilatada 3 (`anc_ple[u][3]`, distâncias 9, 6, 3) e a tabela de
 *   ancestrais por profundidade (`anc_prof[u][d]`). Estrutura trivialmente copiável para HBM3 em um único bloco.
 */
struct DescritorArvoreMI300 {
    uint32_t num_nos = 0u;                                 ///< quantidade de nós ativos (`1..16`)
    int32_t pos_raiz = 0;                                  ///< posição lógica da raiz `u = 0` na sequência
    int32_t tokens[ARVORE_MAX_NOS]{};                      ///< ID do token em cada nó (`tokens[0]` = âncora)
    int8_t pai[ARVORE_MAX_NOS]{};                          ///< pai de cada nó (`pai[0] = -1`, `0 <= pai[u] < u`)
    uint8_t profundidade[ARVORE_MAX_NOS]{};                ///< profundidade de cada nó (`profundidade[0] = 0`)
    int32_t pos[ARVORE_MAX_NOS]{};                         ///< posição lógica (`pos_raiz + profundidade[u]`)
    uint16_t anc_mask[ARVORE_MAX_NOS]{};                   ///< bit `a` ligado sse `a` é ancestral de `u` (inclui `u`)
    int8_t anc_conv[ARVORE_MAX_NOS][3]{};                  ///< ancestrais a distância `{3, 2, 1}` para conv1d GDN
    int8_t anc_ple[ARVORE_MAX_NOS][3]{};                   ///< ancestrais a distância `{9, 6, 3}` para PLE dilatada 3
    int8_t anc_prof[ARVORE_MAX_NOS][ARVORE_MAX_NOS]{};     ///< ancestral de `u` na profundidade `d` (`-1` se ausente)
};

/**
 * Plano determinístico de percurso DFS para a recorrência GDN com pilha limitada de checkpoints `S`.
 *
 * @llmdoc Gerado por `planejar_dfs_arvore` usando ordenação Strahler (filho mais pesado por último in-place),
 *   garantindo `prof_pilha_max <= 3` para qualquer árvore de `N <= 16` e `prof_pilha_max <= 2` para todas as árvores
 *   que cabem na pilha LDS de 2 slots sem spill.
 */
struct PlanoDfsArvoreMI300 {
    bool valido = false;                       ///< verdadeiro se a topologia e o orçamento de pilha são válidos
    uint32_t num_nos = 0u;                     ///< quantidade de nós no plano (`1..16`)
    uint8_t ordem_dfs[ARVORE_MAX_NOS]{};       ///< sequência de visita dos nós `0..num_nos-1`
    uint8_t acao_dfs[ARVORE_MAX_NOS]{};        ///< ações entrada/saída compactadas por passo DFS
    uint8_t prof_pilha_max = 0u;               ///< pico máximo de slots ocupados na pilha (`0..3`)
    uint8_t ramificacoes = 0u;                 ///< quantidade de nós internos com `>= 2` filhos (`<= 7`)
    uint8_t num_folhas = 0u;                   ///< quantidade de folhas da árvore
};

/**
 * Resultado da verificação gulosa exata sobre a árvore especulativa (distribuição 100% δ = 0).
 *
 * @llmdoc O caminho vencedor sempre inicia na raiz (`caminho_vencedor[0] = 0`) e possui `1 <= tokens_aceitos <= limite_n`.
 */
struct ResultadoVerifyArvoreMI300 {
    int32_t caminho_vencedor[ARVORE_MAX_NOS]{};  ///< índices dos nós aceitos `[0..tokens_aceitos-1]`
    int32_t tokens_gerados[ARVORE_MAX_NOS]{};    ///< `argmax[caminho_vencedor[j]]` para `j = 0..tokens_aceitos-1`
    int32_t tokens_aceitos = 0;                  ///< quantidade de tokens aceitos (`1..limite_n`)
    int32_t token_bonus = -1;                    ///< `argmax` do último nó aceito (próxima âncora)
};

/**
 * Consulta pela máscara causal `uint16_t` se o nó `a` é ancestral de `u` (inclusive `a == u`).
 *
 * @param desc descritor da árvore
 * @param a candidato a ancestral (`0..num_nos-1`)
 * @param u nó consultado (`0..num_nos-1`)
 * @return bool verdadeiro se o bit `a` está ligado em `desc.anc_mask[u]`
 */
ARVORE_MI300_HD constexpr bool eh_ancestral_arvore(const DescritorArvoreMI300& desc,
                                                   uint32_t a,
                                                   uint32_t u) noexcept {
    if (a >= desc.num_nos || u >= desc.num_nos) return false;
    return ((desc.anc_mask[u] >> a) & uint16_t(1u)) != 0u;
}

/**
 * Constrói e valida um `DescritorArvoreMI300` completo a partir do vetor de pais e dos tokens da árvore.
 *
 * @param pai vetor de pais `[n]` com `pai[0] == -1` e `0 <= pai[u] < u` para `u > 0`
 * @param tokens vetor de IDs de tokens `[n]` (`tokens[0]` = âncora na raiz)
 * @param n quantidade de nós (`1 <= n <= 16`)
 * @param pos_raiz posição lógica da raiz na sequência (`>= 0`)
 * @param valido saída opcional que recebe verdadeiro se a entrada respeita integralmente o contrato
 * @return DescritorArvoreMI300 descritor preenchido (ou `num_nos = 0` se inválido)
 * @llmdoc Pré-computa em O(N^2) `profundidade`, `pos`, `anc_mask`, `anc_prof`, `anc_conv[u][3]` e `anc_ple[u][3]`.
 */
ARVORE_MI300_HD DescritorArvoreMI300 montar_descritor_arvore(const int8_t* pai,
                                                             const int32_t* tokens,
                                                             uint32_t n,
                                                             int32_t pos_raiz,
                                                             bool* valido = nullptr) noexcept {
    DescritorArvoreMI300 d{};
    if (valido) *valido = false;
    if (!pai || !tokens || n == 0u || n > uint32_t(ARVORE_MAX_NOS) || pos_raiz < 0) return d;
    if (pai[0] != -1) return d;
    for (uint32_t u = 1u; u < n; ++u) {
        if (pai[u] < 0 || uint32_t(pai[u]) >= u) return d;
    }

    d.num_nos = n;
    d.pos_raiz = pos_raiz;
    for (uint32_t u = 0u; u < uint32_t(ARVORE_MAX_NOS); ++u) {
        d.pai[u] = -1;
        for (uint32_t k = 0u; k < uint32_t(ARVORE_MAX_NOS); ++k) d.anc_prof[u][k] = -1;
    }

    for (uint32_t u = 0u; u < n; ++u) {
        d.tokens[u] = tokens[u];
        d.pai[u] = pai[u];
        if (u == 0u) {
            d.profundidade[0] = 0u;
            d.anc_mask[0] = uint16_t(1u);
            d.anc_prof[0][0] = 0;
        } else {
            const uint32_t p = uint32_t(pai[u]);
            const uint8_t prof = uint8_t(d.profundidade[p] + 1u);
            d.profundidade[u] = prof;
            d.anc_mask[u] = uint16_t(d.anc_mask[p] | (uint16_t(1u) << u));
            for (uint8_t k = 0u; k < prof; ++k) d.anc_prof[u][k] = d.anc_prof[p][k];
            d.anc_prof[u][prof] = int8_t(u);
        }
        d.pos[u] = pos_raiz + int32_t(d.profundidade[u]);

        const int32_t prof_i = int32_t(d.profundidade[u]);
        // Ancestrais para conv1d GDN (distâncias 3, 2, 1): < 0 aponta histórico da raiz no anel.
        for (int32_t k = 0; k < 3; ++k) {
            const int32_t dist = 3 - k;
            d.anc_conv[u][k] = (prof_i >= dist) ? d.anc_prof[u][prof_i - dist] : int8_t(prof_i - dist);
        }
        // Ancestrais para PLE dilatada 3 (distâncias 9, 6, 3): < 0 aponta histórico da raiz.
        for (int32_t k = 0; k < 3; ++k) {
            const int32_t dist = (3 - k) * 3;
            d.anc_ple[u][k] = (prof_i >= dist) ? d.anc_prof[u][prof_i - dist] : int8_t(prof_i - dist);
        }
    }

    if (valido) *valido = true;
    return d;
}

/**
 * Espaço de trabalho explícito para `planejar_dfs_arvore_inplace` (pode residir em LDS `__shared__` na GPU para
 * garantir 0 `private_seg` e 0 VGPR spill em kernels `gfx950`).
 *
 * @llmdoc Elimina alocação em pilha privada por thread durante o planejamento Strahler DFS em device.
 */
struct WorkspacePlanoDfsArvoreMI300 {
    uint8_t filhos[ARVORE_MAX_NOS][ARVORE_MAX_NOS];
    uint8_t n_filhos[ARVORE_MAX_NOS];
    uint8_t tam_sub[ARVORE_MAX_NOS];
    uint8_t need[ARVORE_MAX_NOS];
    uint8_t pilha_nos[ARVORE_MAX_NOS];
    uint8_t pilha_idx[ARVORE_MAX_NOS];
    uint8_t ordem[ARVORE_MAX_NOS];
    uint8_t pilha_s_dono[ARVORE_MAX_NOS];
};

/**
 * Planejador determinístico de percurso DFS Strahler operando in-place sobre `ws` e `plano` (0 `alloca` em device).
 *
 * @param pai vetor de pais `[n]` (`pai[0] == -1`, `0 <= pai[u] < u`)
 * @param n quantidade de nós (`1 <= n <= 16`)
 * @param ws espaço de trabalho explícito (ex.: em LDS `__shared__` na GPU ou stack no host)
 * @param plano saída preenchida (`plano.valido = true` sse `prof_pilha_max <= 3` e `ramificacoes <= 7`)
 * @return void
 * @llmdoc Ordena os filhos de cada nó por `(need asc, tam_sub asc, indice asc)` para visitar o filho mais pesado por
 *   último in-place (após `DFS_ENT_POP`), minimizando o pico de slots ocupados na pilha de estados `S` da GDN.
 */
ARVORE_MI300_HD void planejar_dfs_arvore_inplace(const int8_t* pai,
                                                 uint32_t n,
                                                 WorkspacePlanoDfsArvoreMI300& ws,
                                                 PlanoDfsArvoreMI300& plano) noexcept {
    plano.valido = false;
    plano.num_nos = 0u;
    plano.prof_pilha_max = 0u;
    plano.ramificacoes = 0u;
    plano.num_folhas = 0u;
    for (uint32_t i = 0u; i < uint32_t(ARVORE_MAX_NOS); ++i) {
        plano.ordem_dfs[i] = 0u;
        plano.acao_dfs[i] = 0u;
        ws.n_filhos[i] = 0u;
    }

    if (!pai || n == 0u || n > uint32_t(ARVORE_MAX_NOS)) return;
    if (pai[0] != -1) return;
    for (uint32_t u = 1u; u < n; ++u) {
        if (pai[u] < 0 || uint32_t(pai[u]) >= u) return;
    }

    for (uint32_t u = 1u; u < n; ++u) {
        const uint8_t p = uint8_t(pai[u]);
        ws.filhos[p][ws.n_filhos[p]++] = uint8_t(u);
    }

    uint8_t ramificacoes = 0u;
    uint8_t num_folhas = 0u;

    for (int32_t ui = int32_t(n) - 1; ui >= 0; --ui) {
        const uint8_t u = uint8_t(ui);
        const uint8_t k = ws.n_filhos[u];
        ws.tam_sub[u] = 1u;
        if (k == 0u) {
            ws.need[u] = 0u;
            ++num_folhas;
            continue;
        }
        for (uint8_t i = 0u; i < k; ++i) {
            ws.tam_sub[u] = uint8_t(ws.tam_sub[u] + ws.tam_sub[ws.filhos[u][i]]);
        }
        if (k == 1u) {
            ws.need[u] = ws.need[ws.filhos[u][0]];
            continue;
        }
        ++ramificacoes;
        for (uint8_t i = 1u; i < k; ++i) {
            const uint8_t chave = ws.filhos[u][i];
            int32_t j = int32_t(i) - 1;
            while (j >= 0) {
                const uint8_t cj = ws.filhos[u][j];
                const bool maior = (ws.need[cj] > ws.need[chave]) ||
                                   (ws.need[cj] == ws.need[chave] && ws.tam_sub[cj] > ws.tam_sub[chave]) ||
                                   (ws.need[cj] == ws.need[chave] && ws.tam_sub[cj] == ws.tam_sub[chave] && cj > chave);
                if (!maior) break;
                ws.filhos[u][j + 1] = cj;
                --j;
            }
            ws.filhos[u][j + 1] = chave;
        }
        uint8_t pico = ws.need[ws.filhos[u][k - 1u]];
        for (uint8_t i = 0u; i + 1u < k; ++i) {
            const uint8_t cand = uint8_t(1u + ws.need[ws.filhos[u][i]]);
            if (cand > pico) pico = cand;
        }
        ws.need[u] = pico;
    }

    if (ramificacoes > uint8_t(ARVORE_MAX_RAMIFICACOES)) return;

    int32_t topo_rec = 1;
    uint32_t out_pos = 0u;

    ws.pilha_nos[0] = 0u;
    ws.pilha_idx[0] = 0u;
    ws.ordem[out_pos++] = 0u;

    while (topo_rec > 0) {
        const uint8_t u = ws.pilha_nos[topo_rec - 1];
        const uint8_t idx = ws.pilha_idx[topo_rec - 1];
        if (idx < ws.n_filhos[u]) {
            const uint8_t c = ws.filhos[u][idx];
            ws.pilha_idx[topo_rec - 1] = uint8_t(idx + 1u);
            ws.ordem[out_pos++] = c;
            ws.pilha_nos[topo_rec] = c;
            ws.pilha_idx[topo_rec] = 0u;
            ++topo_rec;
        } else {
            --topo_rec;
        }
    }

    if (out_pos != n) return;

    uint8_t topo_s = 0u;
    uint8_t pico_s = 0u;

    for (uint32_t passo = 0u; passo < n; ++passo) {
        const uint8_t u = ws.ordem[passo];
        uint8_t ent = DFS_ENT_NENHUMA;
        uint8_t slot_ent = 0u;

        if (passo > 0u) {
            const uint8_t p = uint8_t(pai[u]);
            if (p != ws.ordem[passo - 1u]) {
                if (topo_s == 0u || ws.pilha_s_dono[topo_s - 1u] != p) return;
                const bool eh_ultimo = (ws.filhos[p][ws.n_filhos[p] - 1u] == u);
                slot_ent = uint8_t(topo_s - 1u);
                if (eh_ultimo) {
                    ent = DFS_ENT_POP;
                    --topo_s;
                } else {
                    ent = DFS_ENT_PEEK;
                }
            }
        }

        uint8_t sai = DFS_SAI_NENHUMA;
        uint8_t slot_sai = 0u;
        if (ws.n_filhos[u] >= 2u) {
            if (topo_s >= uint8_t(ARVORE_MAX_PILHA)) return;
            sai = DFS_SAI_PUSH;
            slot_sai = topo_s;
            ws.pilha_s_dono[topo_s++] = u;
            if (topo_s > pico_s) pico_s = topo_s;
        }

        plano.ordem_dfs[passo] = u;
        plano.acao_dfs[passo] = codificar_acao_dfs(ent, slot_ent, sai, slot_sai);
    }

    if (topo_s != 0u || pico_s > uint8_t(ARVORE_MAX_PILHA)) {
        for (uint32_t i = 0u; i < uint32_t(ARVORE_MAX_NOS); ++i) {
            plano.ordem_dfs[i] = 0u;
            plano.acao_dfs[i] = 0u;
        }
        return;
    }

    plano.valido = true;
    plano.num_nos = n;
    plano.prof_pilha_max = pico_s;
    plano.ramificacoes = ramificacoes;
    plano.num_folhas = num_folhas;
}

/**
 * Planejador determinístico de percurso DFS com minimização ótima da pilha de checkpoints (número de Strahler).
 *
 * @param pai vetor de pais `[n]` (`pai[0] == -1`, `0 <= pai[u] < u`)
 * @param n quantidade de nós (`1 <= n <= 16`)
 * @return PlanoDfsArvoreMI300 plano DFS completo com `valido = true` somente se `prof_pilha_max <= 3` e
 *   `ramificacoes <= 7`
 * @llmdoc Ordena os filhos de cada nó por `(need asc, tam_sub asc, indice asc)` para visitar o filho mais pesado por
 *   último in-place (após `DFS_ENT_POP`), minimizando o pico de slots ocupados na pilha de estados `S` da GDN.
 */
ARVORE_MI300_HD PlanoDfsArvoreMI300 planejar_dfs_arvore(const int8_t* pai, uint32_t n) noexcept {
    WorkspacePlanoDfsArvoreMI300 ws{};
    PlanoDfsArvoreMI300 plano{};
    planejar_dfs_arvore_inplace(pai, n, ws, plano);
    return plano;
}

/**
 * Verifica gulosamente a árvore especulativa a partir da raiz `u = 0` casando `argmax[u]` com filhos diretos.
 *
 * @param desc descritor da árvore (`1 <= num_nos <= 16`)
 * @param argmax vetor `[num_nos]` com o argmax exato produzido pelo modelo alvo em cada nó
 * @param limite_n máximo de tokens a comprometer neste passo (`1..ARVORE_MAX_NOS`)
 * @return ResultadoVerifyArvoreMI300 caminho vencedor, tokens gerados, `tokens_aceitos` e `token_bonus`
 * @llmdoc Distribuição 100% exata (δ = 0): aceita o filho `v` de `u` somente quando `tokens[v] == argmax[u]`;
 *   interrompe em folha, rejeição ou `limite_n`, preservando `token_bonus = argmax[ultimo_aceito]`.
 */
ARVORE_MI300_HD ResultadoVerifyArvoreMI300 verificar_arvore_greedy(const DescritorArvoreMI300& desc,
                                                                   const int32_t* argmax,
                                                                   int32_t limite_n = ARVORE_MAX_NOS) noexcept {
    ResultadoVerifyArvoreMI300 res{};
    if (!argmax || desc.num_nos == 0u || desc.num_nos > uint32_t(ARVORE_MAX_NOS)) return res;
    if (limite_n < 1) limite_n = 1;
    if (limite_n > int32_t(desc.num_nos)) limite_n = int32_t(desc.num_nos);

    int32_t u = 0;
    res.caminho_vencedor[0] = 0;
    res.tokens_gerados[0] = argmax[0];
    res.tokens_aceitos = 1;
    res.token_bonus = argmax[0];

    while (res.tokens_aceitos < limite_n) {
        const int32_t alvo = argmax[u];
        int32_t proximo = -1;
        for (uint32_t v = uint32_t(u + 1); v < desc.num_nos; ++v) {
            if (int32_t(desc.pai[v]) == u && desc.tokens[v] == alvo) {
                proximo = int32_t(v);
                break;
            }
        }
        if (proximo < 0) break;
        res.caminho_vencedor[res.tokens_aceitos] = proximo;
        res.tokens_gerados[res.tokens_aceitos] = argmax[proximo];
        ++res.tokens_aceitos;
        res.token_bonus = argmax[proximo];
        u = proximo;
    }
    return res;
}

#ifndef __HIP_DEVICE_COMPILE__

/**
 * Par validado contendo o descritor topológico e o plano DFS prontos para o verify M = 16 na MI350X (`gfx950`).
 *
 * @llmdoc Produzido por `construir_arvore_hibrida_mtp_lookup` no host.
 */
struct ArvoreConstruidaMI300 {
    DescritorArvoreMI300 desc{};
    PlanoDfsArvoreMI300 plano{};
    bool valida = false;
};

/**
 * Valida fail-loud no HOST o descritor, o plano DFS e o orçamento da pilha de checkpoints GDN (`prof_pilha_max <= 2`
 * sem spill, ou até 3 com buffer de spill explícito).
 *
 * @param desc descritor da árvore (`1 <= num_nos <= 16`)
 * @param plano plano DFS produzido por `planejar_dfs_arvore`
 * @param tem_spill verdadeiro se há buffer explícito de spill para o slot 2
 * @return void
 * @throws std::runtime_error se o plano for inválido, divergir de `desc.num_nos`, estourar `ARVORE_MAX_PILHA` ou
 *   exigir slot `>= 2` sem spill
 * @llmdoc Garantia fail-loud de segurança da pilha GDN antes de qualquer execução CPU ou lançamento de kernel HIP.
 */
inline void validar_plano_gdn_arvore(const DescritorArvoreMI300& desc,
                                     const PlanoDfsArvoreMI300& plano,
                                     bool tem_spill) {
    if (desc.num_nos == 0u || desc.num_nos > uint32_t(ARVORE_MAX_NOS)) {
        throw std::runtime_error("MI300 tree with num_nos outside [1, 16]: " + std::to_string(desc.num_nos));
    }
    if (!plano.valido || plano.num_nos != desc.num_nos) {
        throw std::runtime_error("invalid DFS plan or num_nos differs from the descriptor in the MI300 tree");
    }
    if (plano.prof_pilha_max > uint8_t(ARVORE_MAX_PILHA)) {
        throw std::runtime_error("absolute DFS stack overflow in the MI300 tree: prof_pilha_max=" +
                                 std::to_string(plano.prof_pilha_max));
    }
    if (plano.prof_pilha_max > uint8_t(ARVORE_LDS_SLOTS) && !tem_spill) {
        throw std::runtime_error("DFS plan requires spill (prof_pilha_max > 2) without a spill buffer in the MI300 tree");
    }
    for (uint32_t passo = 0u; passo < plano.num_nos; ++passo) {
        const uint8_t acao = plano.acao_dfs[passo];
        const uint8_t ent = dfs_acao_entrada(acao);
        const uint8_t slot_ent = dfs_slot_entrada(acao);
        const uint8_t sai = dfs_acao_saida(acao);
        const uint8_t slot_sai = dfs_slot_saida(acao);
        if (ent == DFS_ENT_PEEK || ent == DFS_ENT_POP) {
            if (slot_ent >= uint8_t(ARVORE_MAX_PILHA)) {
                throw std::runtime_error("input slot overflow in the DFS stack of the MI300 tree");
            }
            if (slot_ent >= uint8_t(ARVORE_LDS_SLOTS) && !tem_spill) {
                throw std::runtime_error("DFS PEEK/POP action on spill slot (>= 2) without a spill buffer");
            }
        }
        if (sai == DFS_SAI_PUSH) {
            if (slot_sai >= uint8_t(ARVORE_MAX_PILHA)) {
                throw std::runtime_error("output slot overflow in the DFS stack of the MI300 tree");
            }
            if (slot_sai >= uint8_t(ARVORE_LDS_SLOTS) && !tem_spill) {
                throw std::runtime_error("DFS PUSH action on spill slot (>= 2) without a spill buffer");
            }
        }
    }
}

/**
 * Valida fail-loud o controle ReplaySSM da GDN (`ini, w, modo, p, cap, tokens_aceitos`) evitando sobrescrita silenciosa.
 *
 * @param ini início dos registros vivos no anel ReplaySSM (`0 <= ini < cap`)
 * @param w registros vivos antes do passo (`0 <= w <= cap`)
 * @param modo modo ReplaySSM (`0` acumular, `1` dobrar `w` antigos, `2` dobrar `w` + aceitos)
 * @param p ponteiro do anel conv1d (`0 <= p < 8`)
 * @param cap capacidade do anel ReplaySSM (`> 0`)
 * @param tokens_aceitos tokens a publicar (`0..cap`)
 * @return void
 * @throws std::runtime_error em parâmetros fora de faixa ou estouro `w + tokens_aceitos > cap` em `modo == 0`
 */
inline void validar_controle_gdn_arvore(int32_t ini,
                                        int32_t w,
                                        int32_t modo,
                                        int32_t p,
                                        int32_t cap,
                                        int32_t tokens_aceitos = 0) {
    if (cap <= 0 || ini < 0 || ini >= cap || w < 0 || w > cap || p < 0 || p >= ARVORE_GDN_ANEL) {
        throw std::runtime_error("MI300 tree GDN control outside valid ranges");
    }
    if (modo < 0 || modo > 2) {
        throw std::runtime_error("invalid ReplaySSM mode in the MI300 tree (expected 0, 1 or 2)");
    }
    if (tokens_aceitos < 0 || tokens_aceitos > ARVORE_MAX_NOS || tokens_aceitos > cap) {
        throw std::runtime_error("tokens_aceitos exceeds the MI300 tree capacity");
    }
    if (modo == 0 && w + tokens_aceitos > cap) {
        throw std::runtime_error("ReplaySSM cap overflow in modo=0 in the MI300 tree");
    }
}

/**
 * Constrói uma árvore especulativa multi-ramo (até `max_nos <= 16`) mesclando draft MTP e `consultar_multi_ramo`.
 *
 * @param token_ancora token âncora colocado na raiz `u = 0` (validado em `[0, vocab)`)
 * @param pos_raiz posição lógica da raiz na sequência (`>= 0`)
 * @param draft_mtp ponteiro opcional para sequência principal de tokens do draft MTP (pode ser `nullptr` se `n_draft == 0`)
 * @param n_draft quantidade de tokens do draft MTP (`0..15`)
 * @param lookup resultado multi-ramo devolvido por `IndiceLookupSufixo::consultar_multi_ramo`
 * @param vocab tamanho do vocabulário para validação estrita `[0, vocab)`
 * @param max_nos teto de nós da árvore (`1..ARVORE_MAX_NOS`, padrão `16`)
 * @param exigir_pilha_sem_spill quando verdadeiro, só admite nós/ramos que preservem `prof_pilha_max <= 2`
 * @return ArvoreConstruidaMI300 descritor + plano DFS validados (ou `valida = false` se âncora/parâmetros inválidos)
 * @llmdoc Dedup exata de prefixos compartilhados (nunca cria dois filhos com o mesmo token sob o mesmo pai). A cadeia
 *   MTP principal entra primeiro para priorizar o ramo mais provável, seguida pelos ramos do Prompt Lookup em ordem de
 *   prioridade, mantendo ordenação topológica estrita `pai[u] < u`.
 */
inline ArvoreConstruidaMI300 construir_arvore_hibrida_mtp_lookup(int32_t token_ancora,
                                                                 int32_t pos_raiz,
                                                                 const int32_t* draft_mtp,
                                                                 int32_t n_draft,
                                                                 const ResultadoLookupMultiRamo& lookup,
                                                                 int64_t vocab,
                                                                 uint32_t max_nos = uint32_t(ARVORE_MAX_NOS),
                                                                 bool exigir_pilha_sem_spill = true) {
    ArvoreConstruidaMI300 saida{};
    if (pos_raiz < 0 || vocab <= 0 || token_ancora < 0 || int64_t(token_ancora) >= vocab) return saida;
    if (max_nos == 0u) return saida;
    if (max_nos > uint32_t(ARVORE_MAX_NOS)) max_nos = uint32_t(ARVORE_MAX_NOS);

    int8_t pais[ARVORE_MAX_NOS]{};
    int32_t toks[ARVORE_MAX_NOS]{};
    pais[0] = -1;
    toks[0] = token_ancora;
    uint32_t n = 1u;

    auto tentar_inserir_sequencia = [&](const int32_t* seq, int32_t len) {
        if (!seq || len <= 0) return;
        // Snapshot para rollback caso um ramo exceda prof_pilha_max <= 2 quando exigir_pilha_sem_spill == true.
        int8_t pais_backup[ARVORE_MAX_NOS]{};
        int32_t toks_backup[ARVORE_MAX_NOS]{};
        std::memcpy(pais_backup, pais, sizeof(pais));
        std::memcpy(toks_backup, toks, sizeof(toks));
        const uint32_t n_backup = n;

        int32_t atual = 0;
        for (int32_t i = 0; i < len; ++i) {
            const int32_t tk = seq[i];
            if (tk < 0 || int64_t(tk) >= vocab) break;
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
            if (n >= max_nos) break;
            pais[n] = int8_t(atual);
            toks[n] = tk;
            atual = int32_t(n);
            ++n;
        }

        if (n != n_backup) {
            const PlanoDfsArvoreMI300 p_teste = planejar_dfs_arvore(pais, n);
            const bool excedeu_pilha = exigir_pilha_sem_spill && (p_teste.prof_pilha_max > uint8_t(ARVORE_LDS_SLOTS));
            if (!p_teste.valido || excedeu_pilha) {
                std::memcpy(pais, pais_backup, sizeof(pais));
                std::memcpy(toks, toks_backup, sizeof(toks));
                n = n_backup;
            }
        }
    };

    if (draft_mtp && n_draft > 0) {
        tentar_inserir_sequencia(draft_mtp, n_draft);
    }
    const int32_t nr = std::min(lookup.quantidade_ramos, LOOKUP_MAX_RAMOS);
    for (int32_t r = 0; r < nr; ++r) {
        const auto& ramo = lookup.ramos[size_t(r)];
        tentar_inserir_sequencia(ramo.propostas.data(), ramo.quantidade);
    }

    bool ok_desc = false;
    saida.desc = montar_descritor_arvore(pais, toks, n, pos_raiz, &ok_desc);
    saida.plano = planejar_dfs_arvore(pais, n);
    saida.valida = ok_desc && saida.plano.valido &&
                   (!exigir_pilha_sem_spill || saida.plano.prof_pilha_max <= uint8_t(ARVORE_LDS_SLOTS));
    return saida;
}

// ===== Contrato executável de referência CPU: GDN DFS + Atenção com máscara causal + rollback exato =====

/**
 * Convolução causal curta de 1 canal da GDN com ativação SiLU (espelho exato CPU).
 *
 * @param h0 amostra em `t - 3`
 * @param h1 amostra em `t - 2`
 * @param h2 amostra em `t - 1`
 * @param wc pesos da convolução `[4]`
 * @param novo amostra em `t`
 * @return float `silu(h0*w0 + h1*w1 + h2*w2 + novo*w3)`
 */
inline float gdn_conv4_silu_cpu(float h0, float h1, float h2, const float (&wc)[4], float novo) noexcept {
    float s = h0 * wc[0];
    s = std::fma(h1, wc[1], s);
    s = std::fma(h2, wc[2], s);
    s = std::fma(novo, wc[3], s);
    const float sig = 1.0f / (1.0f + std::exp(-s));
    return s * sig;
}

/**
 * Estado persistente de uma cabeça/bloco GDN para validação CPU de rollback exato em árvore.
 *
 * @llmdoc Representa a matriz de estado `S[dim_k][dim_v]` FP32 e o anel circular `[canais_conv][8]` + ponteiro `p`.
 */
struct EstadoGdnMI300 {
    int32_t dim_k = 0;
    int32_t dim_v = 0;
    int32_t p_anel = 0;
    std::vector<float> matriz_s;   ///< `[dim_k * dim_v]`
    std::vector<float> anel_conv;  ///< `[(2 * dim_k + dim_v) * ARVORE_GDN_ANEL]`

    /**
     * Inicializa o estado GDN zerado para dimensões `(dk, dv)`.
     * @param dk dimensão de chave/consulta
     * @param dv dimensão de valor
     * @return EstadoGdnMI300 estado pronto para uso
     */
    static EstadoGdnMI300 criar(int32_t dk, int32_t dv) {
        EstadoGdnMI300 e{};
        e.dim_k = dk;
        e.dim_v = dv;
        e.p_anel = 0;
        e.matriz_s.assign(size_t(dk) * size_t(dv), 0.0f);
        e.anel_conv.assign(size_t(2 * dk + dv) * size_t(ARVORE_GDN_ANEL), 0.0f);
        return e;
    }

    /**
     * Compara igualdade bit a bit (FP32 exato via `std::memcmp`) contra outro estado GDN.
     * @param outro estado comparado
     * @return bool verdadeiro se dimensões, ponteiro de anel, `matriz_s` e `anel_conv` têm bits idênticos
     */
    bool igual_bit_a_bit(const EstadoGdnMI300& outro) const noexcept {
        if (dim_k != outro.dim_k || dim_v != outro.dim_v || p_anel != outro.p_anel) return false;
        if (matriz_s.size() != outro.matriz_s.size() || anel_conv.size() != outro.anel_conv.size()) return false;
        const bool s_eq =
            matriz_s.empty() || std::memcmp(matriz_s.data(), outro.matriz_s.data(), matriz_s.size() * sizeof(float)) == 0;
        const bool a_eq = anel_conv.empty() ||
                          std::memcmp(anel_conv.data(), outro.anel_conv.data(), anel_conv.size() * sizeof(float)) == 0;
        return s_eq && a_eq;
    }
};

/**
 * Entradas brutas de um nó (antes da conv1d causal) para o passo GDN de referência em CPU.
 *
 * @llmdoc `raw_qkv` contém `[raw_q (dim_k), raw_k (dim_k), raw_v (dim_v)]`, seguido dos escalares `decai` e `beta`.
 */
struct EntradaGdnNoMI300 {
    std::vector<float> raw_qkv;  ///< `[2 * dim_k + dim_v]`
    float decai = 1.0f;          ///< fator de decaimento `exp(g)`
    float beta = 0.5f;           ///< taxa de atualização delta
};

/**
 * Saídas e Tree-Log gravados durante a passagem DFS em árvore da GDN (sem mutar o estado persistente).
 *
 * @llmdoc Contém os registros especulativos por nó necessários para `publicar_gdn_caminho_vencedor` aplicar o
 *   commit/rollback exato do caminho aceito.
 */
struct LogGdnArvoreMI300 {
    std::vector<std::vector<float>> y_no;         ///< `[num_nos][dim_v]`
    std::vector<std::vector<float>> k_no;         ///< `[num_nos][dim_k]`
    std::vector<std::vector<float>> erro_no;      ///< `[num_nos][dim_v]`
    std::vector<float> decai_no;                  ///< `[num_nos]`
    std::vector<std::vector<float>> conv_raw_no;  ///< `[num_nos][2 * dim_k + dim_v]`
};

/**
 * Executa um passo linear (1 token) da recorrência GDN atualizando `estado` in-place (oráculo de referência).
 *
 * @param estado estado GDN persistente atualizado in-place
 * @param entrada entradas brutas do token atual
 * @param pesos_conv pesos da conv1d `[2 * dim_k + dim_v][4]`
 * @param y_saida vetor de saída `[dim_v]`
 * @return void
 * @llmdoc Ordem aritmética idêntica à execução em árvore DFS: conv1d -> erro delta -> atualização `S` -> leitura `y`.
 */
inline void executar_gdn_passo_linear(EstadoGdnMI300& estado,
                                      const EntradaGdnNoMI300& entrada,
                                      const std::vector<std::array<float, 4>>& pesos_conv,
                                      std::vector<float>& y_saida) {
    const int32_t dk = estado.dim_k;
    const int32_t dv = estado.dim_v;
    const int32_t canais = 2 * dk + dv;
    const int32_t p = estado.p_anel;

    std::vector<float> conv_out(size_t(canais), 0.0f);
    for (int32_t c = 0; c < canais; ++c) {
        float* anel = estado.anel_conv.data() + size_t(c) * size_t(ARVORE_GDN_ANEL);
        const float h0 = anel[(p + 0) & (ARVORE_GDN_ANEL - 1)];
        const float h1 = anel[(p + 1) & (ARVORE_GDN_ANEL - 1)];
        const float h2 = anel[(p + 2) & (ARVORE_GDN_ANEL - 1)];
        const float raw = entrada.raw_qkv[size_t(c)];
        const float (&wc)[4] = reinterpret_cast<const float (&)[4]>(pesos_conv[size_t(c)][0]);
        conv_out[size_t(c)] = gdn_conv4_silu_cpu(h0, h1, h2, wc, raw);
        anel[(p + 3) & (ARVORE_GDN_ANEL - 1)] = raw;
    }
    estado.p_anel = (p + 1) & (ARVORE_GDN_ANEL - 1);

    const float* q = conv_out.data();
    const float* k = conv_out.data() + dk;
    const float* v = conv_out.data() + 2 * dk;
    const float decai = entrada.decai;
    const float beta = entrada.beta;

    std::vector<float> erro(size_t(dv), 0.0f);
    for (int32_t j = 0; j < dv; ++j) {
        float pred = 0.0f;
        for (int32_t i = 0; i < dk; ++i) {
            pred = std::fma(estado.matriz_s[size_t(i) * size_t(dv) + size_t(j)], k[i], pred);
        }
        erro[size_t(j)] = (v[j] - decai * pred) * beta;
    }

    for (int32_t i = 0; i < dk; ++i) {
        const float ki = k[i];
        for (int32_t j = 0; j < dv; ++j) {
            const size_t idx = size_t(i) * size_t(dv) + size_t(j);
            float s = estado.matriz_s[idx] * decai;
            s = std::fma(ki, erro[size_t(j)], s);
            estado.matriz_s[idx] = s;
        }
    }

    y_saida.assign(size_t(dv), 0.0f);
    for (int32_t j = 0; j < dv; ++j) {
        float acc = 0.0f;
        for (int32_t i = 0; i < dk; ++i) {
            acc = std::fma(estado.matriz_s[size_t(i) * size_t(dv) + size_t(j)], q[i], acc);
        }
        y_saida[size_t(j)] = acc;
    }
}

/**
 * Executa a recorrência GDN sobre toda a árvore seguindo o plano DFS com pilha explícita de checkpoints `S`
 * (sem alterar `estado_persistente`).
 *
 * @param desc descritor da árvore (`1..16` nós)
 * @param plano plano DFS produzido por `planejar_dfs_arvore`
 * @param estado_persistente estado GDN na entrada da raiz (somente leitura)
 * @param entradas entradas brutas por nó `[num_nos]`
 * @param pesos_conv pesos da conv1d `[2 * dim_k + dim_v][4]`
 * @param permitir_spill quando falso, falha fail-loud se `plano.prof_pilha_max > 2`
 * @return LogGdnArvoreMI300 saídas `y_no` e Tree-Log `(k, erro, decai, conv_raw)` de cada nó
 * @throws std::runtime_error se o plano for inválido, exigir spill sem permissão ou dimensões divergirem
 * @llmdoc Usa exatamente `ARVORE_LDS_SLOTS = 2` slots na pilha principal (e um 3º slot explícito quando `permitir_spill`
 *   está ligado), atuando como oráculo funcional FP32 da topologia/pilha Strahler DFS (com FMA linear `S·k` em FP32;
 *   o kernel GPU `kernel_gdn_arvore_m16_bf16` aplica `decai` antes da predição na ordem bit-reversa `ArvoreFluxo<5>`
 *   com Q/K normalizados e `beta` em BF16, portanto a paridade numérica entre CPU e GPU é aproximada por ULPs, não 0-ULP).
 */
inline LogGdnArvoreMI300 executar_gdn_arvore_dfs(const DescritorArvoreMI300& desc,
                                                 const PlanoDfsArvoreMI300& plano,
                                                 const EstadoGdnMI300& estado_persistente,
                                                 const std::vector<EntradaGdnNoMI300>& entradas,
                                                 const std::vector<std::array<float, 4>>& pesos_conv,
                                                 bool permitir_spill = false) {
    validar_plano_gdn_arvore(desc, plano, permitir_spill);
    if (entradas.size() != size_t(desc.num_nos)) {
        throw std::runtime_error("number of GDN entries differs from desc.num_nos");
    }

    const int32_t dk = estado_persistente.dim_k;
    const int32_t dv = estado_persistente.dim_v;
    const int32_t canais = 2 * dk + dv;
    const int32_t p = estado_persistente.p_anel;
    const uint32_t n = desc.num_nos;

    LogGdnArvoreMI300 log{};
    log.y_no.resize(n);
    log.k_no.resize(n);
    log.erro_no.resize(n);
    log.decai_no.assign(n, 0.0f);
    log.conv_raw_no.resize(n);

    // 1. Convolução causal em árvore usando estritamente desc.anc_conv[u][0..2] (somente leitura do anel persistente).
    std::vector<std::vector<float>> conv_no(n, std::vector<float>(size_t(canais), 0.0f));
    for (uint32_t u = 0u; u < n; ++u) {
        log.conv_raw_no[u] = entradas[u].raw_qkv;
    }
    for (uint32_t u = 0u; u < n; ++u) {
        const int32_t a0 = int32_t(desc.anc_conv[u][0]);
        const int32_t a1 = int32_t(desc.anc_conv[u][1]);
        const int32_t a2 = int32_t(desc.anc_conv[u][2]);
        for (int32_t c = 0; c < canais; ++c) {
            const float* anel = estado_persistente.anel_conv.data() + size_t(c) * size_t(ARVORE_GDN_ANEL);
            const float h0 = anel[(p + 0) & (ARVORE_GDN_ANEL - 1)];
            const float h1 = anel[(p + 1) & (ARVORE_GDN_ANEL - 1)];
            const float h2 = anel[(p + 2) & (ARVORE_GDN_ANEL - 1)];
            const float p0 = (a0 == -3) ? h0 : (a0 == -2) ? h1 : (a0 == -1) ? h2 : log.conv_raw_no[size_t(a0)][size_t(c)];
            const float p1 = (a1 == -3) ? h0 : (a1 == -2) ? h1 : (a1 == -1) ? h2 : log.conv_raw_no[size_t(a1)][size_t(c)];
            const float p2 = (a2 == -3) ? h0 : (a2 == -2) ? h1 : (a2 == -1) ? h2 : log.conv_raw_no[size_t(a2)][size_t(c)];
            const float (&wc)[4] = reinterpret_cast<const float (&)[4]>(pesos_conv[size_t(c)][0]);
            conv_no[u][size_t(c)] = gdn_conv4_silu_cpu(p0, p1, p2, wc, log.conv_raw_no[u][size_t(c)]);
        }
    }

    // 2. Percurso DFS sobre S com pilha de checkpoints (2 slots LDS + 1 slot spill opcional).
    const size_t total_slots = permitir_spill ? size_t(ARVORE_MAX_PILHA) : size_t(ARVORE_LDS_SLOTS);
    std::vector<std::vector<float>> pilha_s(total_slots, std::vector<float>(estado_persistente.matriz_s.size(), 0.0f));
    std::vector<float> s_atual = estado_persistente.matriz_s;

    for (uint32_t passo = 0u; passo < n; ++passo) {
        const uint32_t u = uint32_t(plano.ordem_dfs[passo]);
        const uint8_t acao = plano.acao_dfs[passo];
        const uint8_t ent = dfs_acao_entrada(acao);
        const uint8_t slot_ent = dfs_slot_entrada(acao);
        const uint8_t sai = dfs_acao_saida(acao);
        const uint8_t slot_sai = dfs_slot_saida(acao);

        if (ent == DFS_ENT_PEEK || ent == DFS_ENT_POP) {
            if (size_t(slot_ent) >= total_slots) {
                throw std::runtime_error("DFS input slot outside the allocated stack bounds");
            }
            s_atual = pilha_s[size_t(slot_ent)];
        }

        const float* q = conv_no[u].data();
        const float* k = conv_no[u].data() + dk;
        const float* v = conv_no[u].data() + 2 * dk;
        const float decai = entradas[u].decai;
        const float beta = entradas[u].beta;

        log.k_no[u].assign(k, k + dk);
        log.erro_no[u].assign(size_t(dv), 0.0f);
        log.decai_no[u] = decai;

        for (int32_t j = 0; j < dv; ++j) {
            float pred = 0.0f;
            for (int32_t i = 0; i < dk; ++i) {
                pred = std::fma(s_atual[size_t(i) * size_t(dv) + size_t(j)], k[i], pred);
            }
            log.erro_no[u][size_t(j)] = (v[j] - decai * pred) * beta;
        }

        for (int32_t i = 0; i < dk; ++i) {
            const float ki = k[i];
            for (int32_t j = 0; j < dv; ++j) {
                const size_t idx = size_t(i) * size_t(dv) + size_t(j);
                float s = s_atual[idx] * decai;
                s = std::fma(ki, log.erro_no[u][size_t(j)], s);
                s_atual[idx] = s;
            }
        }

        log.y_no[u].assign(size_t(dv), 0.0f);
        for (int32_t j = 0; j < dv; ++j) {
            float acc = 0.0f;
            for (int32_t i = 0; i < dk; ++i) {
                acc = std::fma(s_atual[size_t(i) * size_t(dv) + size_t(j)], q[i], acc);
            }
            log.y_no[u][size_t(j)] = acc;
        }

        if (sai == DFS_SAI_PUSH) {
            if (size_t(slot_sai) >= total_slots) {
                throw std::runtime_error("DFS output slot outside the allocated stack bounds");
            }
            pilha_s[size_t(slot_sai)] = s_atual;
        }
    }

    return log;
}

/**
 * Publica (commit/rollback exato) apenas o caminho vencedor no estado persistente da GDN.
 *
 * @param verify resultado da verificação gulosa
 * @param log Tree-Log produzido por `executar_gdn_arvore_dfs`
 * @param estado_persistente estado persistente da GDN atualizado in-place apenas com o caminho aceito
 * @return void
 * @llmdoc Todos os ramos rejeitados são descartados sem jamais tocar `estado_persistente`. Ao fim, `estado_persistente`
 *   fica bit a bit idêntico ao obtido executando `executar_gdn_passo_linear` apenas nos `tokens_aceitos` nós vencedores.
 */
inline void publicar_gdn_caminho_vencedor(const ResultadoVerifyArvoreMI300& verify,
                                          const LogGdnArvoreMI300& log,
                                          EstadoGdnMI300& estado_persistente) {
    const int32_t n_aceitos = verify.tokens_aceitos;
    if (n_aceitos <= 0) return;

    const int32_t dk = estado_persistente.dim_k;
    const int32_t dv = estado_persistente.dim_v;
    const int32_t canais = 2 * dk + dv;
    const int32_t p = estado_persistente.p_anel;

    // 1. Grava no anel conv1d apenas os frames brutos do caminho vencedor.
    for (int32_t passo = 0; passo < n_aceitos; ++passo) {
        const size_t u = size_t(verify.caminho_vencedor[passo]);
        const int32_t slot = (p + 3 + passo) & (ARVORE_GDN_ANEL - 1);
        for (int32_t c = 0; c < canais; ++c) {
            estado_persistente.anel_conv[size_t(c) * size_t(ARVORE_GDN_ANEL) + size_t(slot)] =
                log.conv_raw_no[u][size_t(c)];
        }
    }
    estado_persistente.p_anel = (p + n_aceitos) & (ARVORE_GDN_ANEL - 1);

    // 2. Dobra na matriz S persistente apenas os registros (decai, k, erro) do caminho vencedor.
    for (int32_t passo = 0; passo < n_aceitos; ++passo) {
        const size_t u = size_t(verify.caminho_vencedor[passo]);
        const float decai = log.decai_no[u];
        const auto& k = log.k_no[u];
        const auto& erro = log.erro_no[u];
        for (int32_t i = 0; i < dk; ++i) {
            const float ki = k[size_t(i)];
            for (int32_t j = 0; j < dv; ++j) {
                const size_t idx = size_t(i) * size_t(dv) + size_t(j);
                float s = estado_persistente.matriz_s[idx] * decai;
                s = std::fma(ki, erro[size_t(j)], s);
                estado_persistente.matriz_s[idx] = s;
            }
        }
    }
}

/**
 * Cache KV persistente linear de referência em CPU para validação exata da máscara causal de árvore e rollback KV.
 *
 * @llmdoc Mantém vetores `k` e `v` FP32 `[capacidade][dim]` e o comprimento comprometido `comprimento`.
 */
struct CacheKvMI300 {
    int32_t dim = 0;
    int32_t capacidade = 0;
    int32_t comprimento = 0;
    std::vector<float> k;  ///< `[capacidade * dim]`
    std::vector<float> v;  ///< `[capacidade * dim]`

    /**
     * Inicializa um cache KV vazio com capacidade para `cap` tokens de dimensão `d`.
     * @param d dimensão da cabeça
     * @param cap capacidade máxima em tokens
     * @return CacheKvMI300 cache inicializado
     */
    static CacheKvMI300 criar(int32_t d, int32_t cap) {
        CacheKvMI300 c{};
        c.dim = d;
        c.capacidade = cap;
        c.comprimento = 0;
        c.k.assign(size_t(cap) * size_t(d), 0.0f);
        c.v.assign(size_t(cap) * size_t(d), 0.0f);
        return c;
    }

    /**
     * Compara igualdade bit a bit da região comprometida `[0, comprimento)` contra outro cache KV.
     * @param outro cache comparado
     * @return bool verdadeiro se `dim`, `comprimento` e todos os elementos comprometidos de `k` e `v` têm bits iguais
     */
    bool igual_comprometido_bit_a_bit(const CacheKvMI300& outro) const noexcept {
        if (dim != outro.dim || comprimento != outro.comprimento) return false;
        const size_t n_elems = size_t(comprimento) * size_t(dim);
        if (n_elems == 0u) return true;
        return std::memcmp(k.data(), outro.k.data(), n_elems * sizeof(float)) == 0 &&
               std::memcmp(v.data(), outro.v.data(), n_elems * sizeof(float)) == 0;
    }
};

/**
 * Executa 1 passo linear de atenção causal (oráculo de referência), acrescentando `(k_tok, v_tok)` ao cache KV.
 *
 * @param cache cache KV persistente atualizado in-place na posição `cache.comprimento`
 * @param q_tok vetor consulta `[dim]`
 * @param k_tok vetor chave `[dim]`
 * @param v_tok vetor valor `[dim]`
 * @param saida saída da atenção `[dim]`
 * @return void
 */
inline void executar_atencao_passo_linear(CacheKvMI300& cache,
                                          const std::vector<float>& q_tok,
                                          const std::vector<float>& k_tok,
                                          const std::vector<float>& v_tok,
                                          std::vector<float>& saida) {
    const int32_t d = cache.dim;
    if (cache.comprimento >= cache.capacidade) {
        throw std::runtime_error("linear KV cache exceeded capacity");
    }
    const int32_t pos = cache.comprimento;
    std::memcpy(cache.k.data() + size_t(pos) * size_t(d), k_tok.data(), size_t(d) * sizeof(float));
    std::memcpy(cache.v.data() + size_t(pos) * size_t(d), v_tok.data(), size_t(d) * sizeof(float));
    cache.comprimento = pos + 1;

    const float escala = 1.0f / std::sqrt(float(d));
    std::vector<float> escores(size_t(cache.comprimento), 0.0f);
    float max_e = -1e30f;
    for (int32_t t = 0; t < cache.comprimento; ++t) {
        float dot = 0.0f;
        const float* kt = cache.k.data() + size_t(t) * size_t(d);
        for (int32_t i = 0; i < d; ++i) dot = std::fma(q_tok[size_t(i)], kt[i], dot);
        const float e = dot * escala;
        escores[size_t(t)] = e;
        if (e > max_e) max_e = e;
    }

    float soma_w = 0.0f;
    for (float& e : escores) {
        e = std::exp(e - max_e);
        soma_w += e;
    }

    saida.assign(size_t(d), 0.0f);
    for (int32_t t = 0; t < cache.comprimento; ++t) {
        const float w = escores[size_t(t)] / soma_w;
        const float* vt = cache.v.data() + size_t(t) * size_t(d);
        for (int32_t i = 0; i < d; ++i) {
            saida[size_t(i)] = std::fma(w, vt[i], saida[size_t(i)]);
        }
    }
}

/**
 * Executa atenção causal em árvore usando estritamente a máscara causal `uint16_t desc.anc_mask[u]` sem tocar o
 * cache KV persistente.
 *
 * @param desc descritor da árvore (`pos_raiz == cache_persistente.comprimento`)
 * @param cache_persistente cache KV comprometido `[0, pos_raiz)` (somente leitura)
 * @param q_nos consultas `[num_nos][dim]`
 * @param k_nos chaves especulativas `[num_nos][dim]`
 * @param v_nos valores especulativos `[num_nos][dim]`
 * @return std::vector<std::vector<float>> saídas `[num_nos][dim]`
 * @llmdoc Para cada nó `u`, o conjunto de posições atendidas é exatamente `[0, pos_raiz)` unido aos ancestrais `a` em
 *   ordem crescente de profundidade tais que `(desc.anc_mask[u] >> a) & 1`, garantindo igualdade bit a bit contra o
 *   oráculo linear em qualquer ramo da árvore.
 */
inline std::vector<std::vector<float>> executar_atencao_arvore_mascara(const DescritorArvoreMI300& desc,
                                                                       const CacheKvMI300& cache_persistente,
                                                                       const std::vector<std::vector<float>>& q_nos,
                                                                       const std::vector<std::vector<float>>& k_nos,
                                                                       const std::vector<std::vector<float>>& v_nos) {
    if (desc.pos_raiz != cache_persistente.comprimento) {
        throw std::runtime_error("tree pos_raiz differs from the committed KV cache length");
    }
    const int32_t d = cache_persistente.dim;
    const float escala = 1.0f / std::sqrt(float(d));
    const uint32_t n = desc.num_nos;
    std::vector<std::vector<float>> saidas(n);

    for (uint32_t u = 0u; u < n; ++u) {
        // Coleta ancestrais em ordem de profundidade validando contra desc.anc_mask[u].
        uint32_t ancestrais[ARVORE_MAX_NOS]{};
        uint32_t n_anc = 0u;
        const uint32_t prof = uint32_t(desc.profundidade[u]);
        for (uint32_t p = 0u; p <= prof; ++p) {
            const uint32_t a = uint32_t(desc.anc_prof[u][p]);
            if (!eh_ancestral_arvore(desc, a, u)) {
                throw std::runtime_error("inconsistency between anc_prof and anc_mask in the MI300 tree");
            }
            ancestrais[n_anc++] = a;
        }

        const int32_t total_t = cache_persistente.comprimento + int32_t(n_anc);
        std::vector<float> escores(size_t(total_t), 0.0f);
        float max_e = -1e30f;

        for (int32_t t = 0; t < cache_persistente.comprimento; ++t) {
            float dot = 0.0f;
            const float* kt = cache_persistente.k.data() + size_t(t) * size_t(d);
            for (int32_t i = 0; i < d; ++i) dot = std::fma(q_nos[u][size_t(i)], kt[i], dot);
            const float e = dot * escala;
            escores[size_t(t)] = e;
            if (e > max_e) max_e = e;
        }
        for (uint32_t j = 0u; j < n_anc; ++j) {
            const uint32_t a = ancestrais[j];
            float dot = 0.0f;
            for (int32_t i = 0; i < d; ++i) dot = std::fma(q_nos[u][size_t(i)], k_nos[a][size_t(i)], dot);
            const float e = dot * escala;
            escores[size_t(cache_persistente.comprimento) + size_t(j)] = e;
            if (e > max_e) max_e = e;
        }

        float soma_w = 0.0f;
        for (float& e : escores) {
            e = std::exp(e - max_e);
            soma_w += e;
        }

        saidas[u].assign(size_t(d), 0.0f);
        for (int32_t t = 0; t < cache_persistente.comprimento; ++t) {
            const float w = escores[size_t(t)] / soma_w;
            const float* vt = cache_persistente.v.data() + size_t(t) * size_t(d);
            for (int32_t i = 0; i < d; ++i) saidas[u][size_t(i)] = std::fma(w, vt[i], saidas[u][size_t(i)]);
        }
        for (uint32_t j = 0u; j < n_anc; ++j) {
            const uint32_t a = ancestrais[j];
            const float w = escores[size_t(cache_persistente.comprimento) + size_t(j)] / soma_w;
            for (int32_t i = 0; i < d; ++i) {
                saidas[u][size_t(i)] = std::fma(w, v_nos[a][size_t(i)], saidas[u][size_t(i)]);
            }
        }
    }
    return saidas;
}

/**
 * Publica (commit/rollback exato) no cache KV persistente apenas os nós do caminho vencedor.
 *
 * @param desc descritor da árvore
 * @param verify resultado da verificação gulosa
 * @param k_nos chaves especulativas `[num_nos][dim]`
 * @param v_nos valores especulativos `[num_nos][dim]`
 * @param cache_persistente cache KV persistente atualizado in-place apenas com os `tokens_aceitos` nós aceitos
 * @return void
 * @throws std::invalid_argument se `desc.pos_raiz != cache_persistente.comprimento`
 * @throws std::runtime_error se `pos_raiz + tokens_aceitos > capacidade`
 */
inline void publicar_kv_caminho_vencedor(const DescritorArvoreMI300& desc,
                                         const ResultadoVerifyArvoreMI300& verify,
                                         const std::vector<std::vector<float>>& k_nos,
                                         const std::vector<std::vector<float>>& v_nos,
                                         CacheKvMI300& cache_persistente) {
    if (desc.pos_raiz != cache_persistente.comprimento) {
        throw std::invalid_argument(
            "publicar_kv_caminho_vencedor: tree pos_raiz differs from the committed KV cache length");
    }
    if (verify.tokens_aceitos <= 0) return;
    if (desc.pos_raiz + verify.tokens_aceitos > cache_persistente.capacidade) {
        throw std::runtime_error("publicar_kv_caminho_vencedor exceeded the KV cache capacity");
    }
    const int32_t d = cache_persistente.dim;
    for (int32_t j = 0; j < verify.tokens_aceitos; ++j) {
        const size_t u = size_t(verify.caminho_vencedor[j]);
        const int32_t pos = desc.pos_raiz + j;
        std::memcpy(cache_persistente.k.data() + size_t(pos) * size_t(d), k_nos[u].data(), size_t(d) * sizeof(float));
        std::memcpy(cache_persistente.v.data() + size_t(pos) * size_t(d), v_nos[u].data(), size_t(d) * sizeof(float));
    }
    cache_persistente.comprimento = desc.pos_raiz + verify.tokens_aceitos;
}

#endif  // !__HIP_DEVICE_COMPILE__

}  // namespace megakernel::mi300::spec

#undef ARVORE_MI300_HD
