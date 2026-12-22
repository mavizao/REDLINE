/**
 * Dimensões arquiteturais unificadas dos modelos suportados no alvo MI350X (`gfx950`, CDNA4, 256 CUs, 160 KiB LDS/CU, 288 GiB HBM3E).
 *
 * Responsabilidades:
 * - centralizar em um único cabeçalho as dimensões exatas de `Qwen3.8-Flash-Next` (`ModeloIdMI300::QWEN38_FLASH_NEXT`)
 *   e `Qwen4-35B-A3B` (`ModeloIdMI300::QWEN4_35B_A3B`), espelhando fielmente os checkpoints oficiais;
 * - fornecer todas as dimensões derivadas (camadas GDN/QSA, larguras de projeção, grupos OCP FP8 block128 `ng_h`/`ng_i`,
 *   ladrilhos MFMA 16x16 e tamanhos exatos de estados recorrentes GDN/PLE e caches KV/QSA);
 * - oferecer validadores `constexpr` de invariantes estruturais e de alinhamento MFMA/FP8 verificados em tempo de
 *   compilação e em tempo de execução (compatível com host C++17 e device HIP).
 *
 * @package megakernel.native.gfx950
 * @llmdoc Sem macros de variante e sem dependência de `apu-target`: permite selecionar e validar ambos os modelos
 *   suportados em tempo de compilação (`constexpr`) ou de execução via `ModeloIdMI300` na CDNA4 (`gfx950`).
 */
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define MI300_DIM_HD __host__ __device__
#else
#define MI300_DIM_HD
#endif

namespace megakernel::mi300 {

/** Identificador numérico dos modelos arquiteturais suportados no motor MI350X (`gfx950`). */
enum class ModeloIdMI300 : uint32_t {
    QWEN38_FLASH_NEXT = 1u,  ///< Qwen3.8-Flash-Next (`qwen4_exp`, 48 camadas, H=2560, E=512, top-10)
    QWEN4_35B_A3B = 2u,      ///< Qwen4-35B-A3B (`qwen4_moe`, 40 camadas, H=2048, E=256, top-8)
};

/** Tamanho de ladrilho MFMA básico no CDNA4 (`gfx950`) para operações BF16/FP8 (16x16). */
inline constexpr int32_t MI300_LADRILHO_MFMA = 16;

/** Tamanho de grupo de quantização OCP FP8 E4M3FN block128 utilizado nas projeções da MI350X (`gfx950`). */
inline constexpr int32_t MI300_GRUPO_FP8 = 128;

/** Comprimento do anel circular da convolução causal da GDN (potência de 2 >= 4). */
inline constexpr int32_t MI300_GDN_ANEL_CONV = 8;

/** Janela histórica BF16 mantida por canal na convolução dilatada 3 da PLE. */
inline constexpr int32_t MI300_PLE_JANELA_HIST = 9;

/** Capacidade física nominal de HBM3E de uma GPU AMD Instinct MI350X (288 GiB em bytes). */
inline constexpr uint64_t MI350X_HBM3E_NOMINAL_BYTES = 288ull << 30;

/** Teto usável seguro de HBM3E na MI350X (~287 GiB), abaixo dos ~287,69 GiB expostos pelo KFD/firmware. */
inline constexpr uint64_t MI350X_HBM3E_USAVEL_MAX_BYTES = 287ull << 30;

/** Capacidade física nominal de HBM3 da MI300X preservada por compatibilidade de símbolo (192 GiB). */
inline constexpr uint64_t MI300X_HBM3_NOMINAL_BYTES = 192ull << 30;

/** Teto usável seguro de HBM3 da MI300X preservado por compatibilidade de símbolo (191 GiB). */
inline constexpr uint64_t MI300X_HBM3_USAVEL_MAX_BYTES = 191ull << 30;

/** Alias de compatibilidade para a capacidade nominal física de HBM3 na MI300X (192 GiB). */
inline constexpr uint64_t MI300X_HBM3_CAPACIDADE_BYTES = MI300X_HBM3_NOMINAL_BYTES;

/**
 * Conjunto completo de dimensões base, derivadas e validadores de um modelo no alvo MI350X (`gfx950`).
 *
 * @llmdoc Estrutura literal `constexpr` compartilhável entre host e device. Todos os campos base correspondem
 *   exatamente às chaves `text_config` dos checkpoints oficiais `Qwen3.8-Flash-Next` e `Qwen4-35B-A3B`.
 */
struct DimensoesModeloMI300 {
    ModeloIdMI300 id = ModeloIdMI300::QWEN38_FLASH_NEXT;  ///< identificador do modelo
    const char* nome = "";                                ///< nome legível do modelo

    // Tronco e arquitetura híbrida
    int32_t oculto = 0;                 ///< `hidden_size` (H)
    int32_t camadas = 0;                ///< `num_hidden_layers` (L)
    int32_t intervalo_atencao = 0;      ///< `full_attention_interval` (QSA nos índices 3, 7, ...)

    // Gated DeltaNet (GDN)
    int32_t gdn_cabecas_qk = 0;         ///< `linear_num_key_heads` (HK)
    int32_t gdn_cabecas_v = 0;          ///< `linear_num_value_heads` (HV)
    int32_t gdn_dim_cabeca = 0;         ///< `linear_key_head_dim` e `linear_value_head_dim` (DV)
    int32_t gdn_conv = 0;               ///< `linear_conv_kernel_dim`

    // Atenção esparsa completa (QSA) e indexador
    int32_t atencao_cabecas_q = 0;      ///< `num_attention_heads` (HQ)
    int32_t atencao_cabecas_kv = 0;     ///< `num_key_value_heads` (HKV)
    int32_t atencao_dim_cabeca = 0;     ///< `head_dim` (DK)
    int32_t rope_dim = 0;               ///< dimensões parciais rotacionadas pelo RoPE
    int32_t indexador_cabecas = 0;      ///< `indexer_n_heads`
    int32_t indexador_cabecas_kv = 0;   ///< `indexer_kv_heads`
    int32_t indexador_dim_cabeca = 0;   ///< `indexer_head_dim`
    int32_t indexador_compressao = 0;   ///< `indexer_compress_ratio`
    int32_t indexador_orcamento = 0;    ///< `indexer_budget`

    // Mixture-of-Experts (MoE)
    int32_t experts = 0;                ///< `num_experts` (E)
    int32_t topk = 0;                   ///< `num_experts_per_tok` (TOPK)
    int32_t moe_intermediario = 0;      ///< `moe_intermediate_size` (I)
    int32_t shared_intermediario = 0;   ///< `shared_expert_intermediate_size` (I_SHARED)

    // Hyper-Connections (HC)
    int32_t hc_ramos = 0;               ///< `hc_count`
    int32_t hc_posto = 0;               ///< `hc_lowrank`

    // PLE e tabela Engram
    int32_t ple_dim = 0;                ///< `ple_embed_dim`
    int32_t ple_conv = 0;               ///< `ple_conv_kernel_size`
    int32_t engram_ordem = 0;           ///< `ngram_size`
    int32_t engram_cabecas_por_ordem = 0;   ///< `heads_per_ngram`
    int32_t engram_base = 0;                ///< `ngram_vocab_size_base`
    int32_t engram_divisor_vocabulario = 0; ///< `make_ngram_vocab_size_divisible_by`
    int32_t engram_partes = 0;              ///< `split_ngram_parts`

    // Vocabulário, contexto e MTP
    int32_t vocabulario = 0;            ///< `vocab_size`
    int32_t contexto_nativo = 0;        ///< `max_position_embeddings`
    int32_t mtp_camadas = 0;            ///< `mtp_num_hidden_layers`

    // ---- Derivadas de camadas ----

    /**
     * Quantidade de blocos de atenção completa QSA no tronco (`camadas / intervalo_atencao`).
     * @return int32_t número de camadas QSA (12 no Flash-Next, 10 no Qwen4)
     * @llmdoc Camadas QSA ocupam os índices `intervalo_atencao - 1, 2*intervalo_atencao - 1, ...`.
     */
    MI300_DIM_HD constexpr int32_t blocos_qsa() const noexcept {
        return (intervalo_atencao > 0) ? (camadas / intervalo_atencao) : 0;
    }

    /**
     * Quantidade de blocos recorrentes GDN no tronco (`camadas - blocos_qsa()`).
     * @return int32_t número de camadas GDN (36 no Flash-Next, 30 no Qwen4)
     * @llmdoc Complemento das camadas QSA dentro do tronco principal.
     */
    MI300_DIM_HD constexpr int32_t blocos_gdn() const noexcept {
        return camadas - blocos_qsa();
    }

    /**
     * Índice lógico da camada MTP após o tronco (`camadas`).
     * @return int32_t índice da camada MTP
     * @llmdoc Alinhado a `dimensoes_modelo::CAMADA_MTP`.
     */
    MI300_DIM_HD constexpr int32_t camada_mtp() const noexcept {
        return camadas;
    }

    /**
     * Informa se o índice de camada do tronco corresponde a uma camada de atenção completa QSA.
     * @param camada índice da camada em `[0, camadas)`
     * @return bool verdadeiro para camadas QSA (3, 7, ..., L-1), falso caso contrário
     * @llmdoc Retorna falso fora de faixa para evitar acesso indevido.
     */
    MI300_DIM_HD constexpr bool eh_camada_qsa(int32_t camada) const noexcept {
        return camada >= 0 && camada < camadas && intervalo_atencao > 0 &&
               ((camada + 1) % intervalo_atencao) == 0;
    }

    // ---- Derivadas de Hyper-Connections ----

    /**
     * Largura total do estado das hyper-connections (`hc_ramos * oculto`).
     * @return int32_t largura HC em elementos
     */
    MI300_DIM_HD constexpr int32_t hc_largura() const noexcept { return hc_ramos * oculto; }

    /**
     * Quantidade de linhas da projeção baixa das hyper-connections (`hc_posto + hc_ramos`).
     * @return int32_t linhas da projeção baixa HC
     */
    MI300_DIM_HD constexpr int32_t hc_linhas_baixo() const noexcept { return hc_posto + hc_ramos; }

    // ---- Derivadas da GDN ----

    /**
     * Largura total de Q e de K na GDN (`gdn_cabecas_qk * gdn_dim_cabeca`).
     * @return int32_t elementos em Q ou K da GDN
     */
    MI300_DIM_HD constexpr int32_t gdn_dim_qk() const noexcept { return gdn_cabecas_qk * gdn_dim_cabeca; }

    /**
     * Largura total de V na GDN (`gdn_cabecas_v * gdn_dim_cabeca`), eixo K do `out_proj`.
     * @return int32_t elementos em V da GDN
     */
    MI300_DIM_HD constexpr int32_t gdn_dim_v() const noexcept { return gdn_cabecas_v * gdn_dim_cabeca; }

    /**
     * Canais da convolução causal da GDN (`2 * gdn_dim_qk() + gdn_dim_v()`).
     * @return int32_t canais de Q, K e V empilhados
     */
    MI300_DIM_HD constexpr int32_t gdn_canais_conv() const noexcept { return 2 * gdn_dim_qk() + gdn_dim_v(); }

    /**
     * Primeira linha das portas no `in_proj` da GDN, logo após `z` (`gdn_canais_conv() + gdn_dim_v()`).
     * @return int32_t deslocamento das portas da GDN
     */
    MI300_DIM_HD constexpr int32_t gdn_linha_portas() const noexcept { return gdn_canais_conv() + gdn_dim_v(); }

    /**
     * Linhas totais do `in_proj` da GDN (`q, k, v, z` e duas portas por cabeça V).
     * @return int32_t linhas de saída do `in_proj` da GDN
     */
    MI300_DIM_HD constexpr int32_t gdn_linhas_entrada() const noexcept {
        return gdn_linha_portas() + 2 * gdn_cabecas_v;
    }

    /**
     * Fator de repetição de cabeças V por cabeça QK na GDN (`gdn_cabecas_v / gdn_cabecas_qk`).
     * @return int32_t cabeças V por cabeça QK
     */
    MI300_DIM_HD constexpr int32_t gdn_v_por_qk() const noexcept {
        return (gdn_cabecas_qk > 0) ? (gdn_cabecas_v / gdn_cabecas_qk) : 0;
    }

    // ---- Derivadas da Atenção QSA ----

    /**
     * Largura total de saída da atenção completa (`atencao_cabecas_q * atencao_dim_cabeca`), eixo K do `o_proj`.
     * @return int32_t largura de saída QSA
     */
    MI300_DIM_HD constexpr int32_t atencao_dim() const noexcept { return atencao_cabecas_q * atencao_dim_cabeca; }

    /**
     * Largura de K (e de V) da atenção completa (`atencao_cabecas_kv * atencao_dim_cabeca`).
     * @return int32_t largura de K ou V por token
     */
    MI300_DIM_HD constexpr int32_t atencao_dim_kv() const noexcept {
        return atencao_cabecas_kv * atencao_dim_cabeca;
    }

    /**
     * Linhas de Q com porta de saída no início da entrada da atenção (`2 * atencao_dim()`).
     * @return int32_t linhas Q + porta
     */
    MI300_DIM_HD constexpr int32_t atencao_linhas_q_porta() const noexcept { return 2 * atencao_dim(); }

    /**
     * Deslocamento de V na entrada fundida da atenção completa.
     * @return int32_t deslocamento de V
     */
    MI300_DIM_HD constexpr int32_t atencao_deslocamento_v() const noexcept {
        return atencao_linhas_q_porta() + atencao_dim_kv();
    }

    /**
     * Deslocamento das projeções do indexador na entrada fundida da atenção completa.
     * @return int32_t deslocamento do indexador
     */
    MI300_DIM_HD constexpr int32_t atencao_deslocamento_indexador() const noexcept {
        return atencao_deslocamento_v() + atencao_dim_kv();
    }

    /**
     * Linhas totais do `index_qk_proj` da QSA (`(indexador_cabecas + indexador_cabecas_kv) * indexador_dim_cabeca`).
     * @return int32_t linhas do indexador
     */
    MI300_DIM_HD constexpr int32_t indexador_linhas() const noexcept {
        return (indexador_cabecas + indexador_cabecas_kv) * indexador_dim_cabeca;
    }

    /**
     * Linhas totais da entrada da atenção completa (`q+porta, k, v, indexador`).
     * @return int32_t linhas de entrada da QSA
     */
    MI300_DIM_HD constexpr int32_t atencao_linhas_entrada() const noexcept {
        return atencao_deslocamento_indexador() + indexador_linhas();
    }

    /**
     * Razão GQA de cabeças Q por cabeça KV (`atencao_cabecas_q / atencao_cabecas_kv`).
     * @return int32_t razão GQA
     */
    MI300_DIM_HD constexpr int32_t atencao_q_por_kv() const noexcept {
        return (atencao_cabecas_kv > 0) ? (atencao_cabecas_q / atencao_cabecas_kv) : 0;
    }

    // ---- Derivadas do MoE, Misturador e Engram ----

    /**
     * Índice do expert compartilhado logo após os experts roteados (`experts`).
     * @return int32_t índice do expert compartilhado
     */
    MI300_DIM_HD constexpr int32_t moe_indice_compartilhado() const noexcept { return experts; }

    /**
     * Linhas totais do roteador fundido com `shared_expert_gate` (`experts + 1`).
     * @return int32_t linhas do roteador
     */
    MI300_DIM_HD constexpr int32_t moe_linhas_roteador() const noexcept { return experts + 1; }

    /**
     * Parcelas por token somadas na saída do MoE (`topk + 1`).
     * @return int32_t parcelas do MoE por token
     */
    MI300_DIM_HD constexpr int32_t moe_parcelas() const noexcept { return topk + 1; }

    /**
     * Largura comum da saída do misturador de tokens (`atencao_dim() == gdn_dim_v()`).
     * @return int32_t largura da saída do misturador
     */
    MI300_DIM_HD constexpr int32_t saida_misturador() const noexcept { return atencao_dim(); }

    /**
     * Linhas do banco comum de projeção de entrada (`gdn_linhas_entrada()`).
     * @return int32_t linhas do banco de entrada
     */
    MI300_DIM_HD constexpr int32_t projecao_entrada_linhas() const noexcept { return gdn_linhas_entrada(); }

    /**
     * Quantidade total de cabeças da tabela Engram (`(engram_ordem - 1) * engram_cabecas_por_ordem`).
     * @return int32_t cabeças Engram
     */
    MI300_DIM_HD constexpr int32_t engram_cabecas() const noexcept {
        return (engram_ordem - 1) * engram_cabecas_por_ordem;
    }

    /**
     * Largura de cada cabeça Engram (`ple_dim / engram_cabecas()`).
     * @return int32_t elementos por cabeça Engram
     */
    MI300_DIM_HD constexpr int32_t engram_largura() const noexcept {
        const int32_t cab = engram_cabecas();
        return (cab > 0) ? (ple_dim / cab) : 0;
    }

    // ---- Blocos MFMA e FP8 block128 na MI350X (`gfx950`) ----

    /**
     * Quantidade de blocos FP8 de 128 elementos ao longo da dimensão oculta `H` (`oculto / 128`).
     * @return int32_t número de grupos `NG_H` (20 no Flash-Next, 16 no Qwen4)
     */
    MI300_DIM_HD constexpr int32_t ng_h() const noexcept { return oculto / MI300_GRUPO_FP8; }

    /**
     * Quantidade de blocos FP8 de 128 elementos ao longo do intermediário MoE `I` (`moe_intermediario / 128`).
     * @return int32_t número de grupos `NG_I` (5 no Flash-Next, 4 no Qwen4)
     */
    MI300_DIM_HD constexpr int32_t ng_i() const noexcept { return moe_intermediario / MI300_GRUPO_FP8; }

    /**
     * Quantidade de ladrilhos MFMA 16 na dimensão oculta `H` (`oculto / 16`).
     * @return int32_t ladrilhos MFMA em H
     */
    MI300_DIM_HD constexpr int32_t ladrilhos_mfma_h() const noexcept { return oculto / MI300_LADRILHO_MFMA; }

    /**
     * Quantidade de ladrilhos MFMA 16 no intermediário MoE `I` (`moe_intermediario / 16`).
     * @return int32_t ladrilhos MFMA em I
     */
    MI300_DIM_HD constexpr int32_t ladrilhos_mfma_i() const noexcept {
        return moe_intermediario / MI300_LADRILHO_MFMA;
    }

    // ---- Dimensionamento de estados GDN, PLE e KV/QSA em HBM3 ----

    /**
     * Tamanho em bytes da matriz de estado recorrente `S` FP32 de uma camada GDN.
     * @return uint64_t bytes de `[gdn_cabecas_v][gdn_dim_cabeca][gdn_dim_cabeca]` em FP32
     */
    MI300_DIM_HD constexpr uint64_t bytes_matriz_s_gdn_por_camada() const noexcept {
        return uint64_t(gdn_cabecas_v) * uint64_t(gdn_dim_cabeca) * uint64_t(gdn_dim_cabeca) * sizeof(float);
    }

    /**
     * Tamanho em bytes do anel circular FP32 da convolução causal de uma camada GDN.
     * @return uint64_t bytes de `[gdn_canais_conv()][MI300_GDN_ANEL_CONV]` em FP32
     */
    MI300_DIM_HD constexpr uint64_t bytes_anel_conv_gdn_por_camada() const noexcept {
        return uint64_t(gdn_canais_conv()) * uint64_t(MI300_GDN_ANEL_CONV) * sizeof(float);
    }

    /**
     * Tamanho total em bytes do estado persistente de uma camada GDN (matriz `S` + anel conv1d).
     * @return uint64_t bytes por camada GDN
     */
    MI300_DIM_HD constexpr uint64_t bytes_estado_gdn_por_camada() const noexcept {
        return bytes_matriz_s_gdn_por_camada() + bytes_anel_conv_gdn_por_camada();
    }

    /**
     * Tamanho total em bytes do estado GDN somado em todas as camadas GDN do tronco.
     * @return uint64_t bytes totais de estado GDN por vaga/prefixo
     */
    MI300_DIM_HD constexpr uint64_t bytes_estado_gdn_total() const noexcept {
        return uint64_t(blocos_gdn()) * bytes_estado_gdn_por_camada();
    }

    /**
     * Tamanho em bytes do histórico BF16 da convolução dilatada 3 da PLE (`[hc_largura()][9]`).
     * @return uint64_t bytes do estado PLE por vaga/prefixo
     */
    MI300_DIM_HD constexpr uint64_t bytes_estado_ple() const noexcept {
        return uint64_t(hc_largura()) * uint64_t(MI300_PLE_JANELA_HIST) * sizeof(uint16_t);
    }

    /**
     * Tamanho em bytes do par `K + V` BF16 por token em uma camada QSA (sem o indexador).
     * @return uint64_t bytes de `K` e `V` BF16 por token por camada QSA
     */
    MI300_DIM_HD constexpr uint64_t bytes_kv_puro_por_token_camada_qsa() const noexcept {
        return 2ull * uint64_t(atencao_dim_kv()) * sizeof(uint16_t);
    }

    /**
     * Tamanho em bytes do cache completo de atenção (K, V, `raw_key` e `compressed_key` amortizado) por bloco de
     * `tokens_bloco` tokens em uma única camada QSA.
     *
     * @param tokens_bloco quantidade de tokens do bloco (múltiplo positivo de `indexador_compressao`)
     * @return uint64_t bytes por camada QSA para o bloco (ou 0 se `tokens_bloco <= 0`)
     * @llmdoc Inclui `k_cache`, `v_cache`, `raw_key_cache` e `compressed_key_cache` em BF16 (2 bytes/elemento).
     */
    MI300_DIM_HD constexpr uint64_t bytes_kv_bloco_por_camada_qsa(int32_t tokens_bloco) const noexcept {
        if (tokens_bloco <= 0 || indexador_compressao <= 0) return 0ull;
        const uint64_t kv = uint64_t(tokens_bloco) * bytes_kv_puro_por_token_camada_qsa();
        const uint64_t raw = uint64_t(tokens_bloco) * uint64_t(indexador_dim_cabeca) * sizeof(uint16_t);
        const uint64_t grupos = uint64_t(tokens_bloco) / uint64_t(indexador_compressao);
        const uint64_t comp = grupos * uint64_t(indexador_dim_cabeca) * sizeof(uint16_t);
        return kv + raw + comp;
    }

    /**
     * Tamanho total em bytes de um bloco de `tokens_bloco` tokens somando todas as camadas QSA do tronco e o MTP.
     *
     * @param tokens_bloco quantidade de tokens do bloco (ex.: 2048)
     * @param incluir_mtp quando verdadeiro, inclui as `mtp_camadas` camadas de atenção do draft MTP
     * @return uint64_t bytes totais de cache KV+indexador para o bloco
     */
    MI300_DIM_HD constexpr uint64_t bytes_kv_bloco_total(int32_t tokens_bloco, bool incluir_mtp = true) const noexcept {
        const int32_t total_camadas = blocos_qsa() + (incluir_mtp ? mtp_camadas : 0);
        return uint64_t(total_camadas) * bytes_kv_bloco_por_camada_qsa(tokens_bloco);
    }

    // ---- Validador constexpr de invariantes arquiteturais e MFMA ----

    /**
     * Valida integralmente todas as invariantes arquiteturais, divisibilidades exatas e alinhamentos MFMA/FP8 da MI350X.
     *
     * @return bool verdadeiro se todas as invariantes são satisfeitas
     * @llmdoc Executável em `static_assert` e em validação de inicialização em runtime; recusa qualquer configuração
     *   incompatível com MFMA 16x16, quantização FP8 block128 ou contratos GDN/QSA/Engram.
     */
    MI300_DIM_HD constexpr bool validar_invariantes() const noexcept {
        if (oculto <= 0 || camadas <= 0 || intervalo_atencao <= 0) return false;
        if (gdn_cabecas_qk <= 0 || gdn_cabecas_v <= 0 || gdn_dim_cabeca <= 0 || gdn_conv <= 0) return false;
        if (atencao_cabecas_q <= 0 || atencao_cabecas_kv <= 0 || atencao_dim_cabeca <= 0 || rope_dim <= 0) return false;
        if (indexador_cabecas <= 0 || indexador_cabecas_kv <= 0 || indexador_dim_cabeca <= 0 ||
            indexador_compressao <= 0 || indexador_orcamento <= 0) {
            return false;
        }
        if (experts <= 0 || topk <= 0 || topk > experts || moe_intermediario <= 0 || shared_intermediario <= 0) {
            return false;
        }
        if (hc_ramos <= 0 || hc_posto <= 0) return false;
        if (ple_dim <= 0 || ple_conv <= 0 || engram_ordem < 2 || engram_cabecas_por_ordem <= 0 ||
            engram_base <= 0 || engram_divisor_vocabulario <= 0 || engram_partes <= 0) {
            return false;
        }
        if (vocabulario <= 0 || contexto_nativo <= 0 || mtp_camadas < 0) return false;

        // Divisibilidades estruturais (mesmas de native/apu-target/dimensoes_modelo.h)
        if ((camadas % intervalo_atencao) != 0) return false;
        if ((gdn_cabecas_v % gdn_cabecas_qk) != 0) return false;
        if ((atencao_cabecas_q % atencao_cabecas_kv) != 0) return false;
        if (gdn_dim_v() != atencao_dim()) return false;
        if (gdn_linhas_entrada() < atencao_linhas_entrada()) return false;
        if (engram_cabecas() <= 0 || (ple_dim % engram_cabecas()) != 0) return false;
        if ((indexador_orcamento % indexador_compressao) != 0) return false;
        if (moe_intermediario != shared_intermediario) return false;
        if (rope_dim > atencao_dim_cabeca || (rope_dim % MI300_LADRILHO_MFMA) != 0) return false;

        // Alinhamentos MFMA 16x16 e blocos FP8 de 128 elementos para CDNA4 (`gfx950`)
        if ((oculto % MI300_GRUPO_FP8) != 0) return false;
        if ((moe_intermediario % MI300_GRUPO_FP8) != 0) return false;
        if ((shared_intermediario % MI300_GRUPO_FP8) != 0) return false;
        if ((gdn_dim_cabeca % MI300_GRUPO_FP8) != 0) return false;
        if ((atencao_dim_cabeca % MI300_GRUPO_FP8) != 0) return false;
        if ((indexador_dim_cabeca % MI300_GRUPO_FP8) != 0) return false;
        if ((gdn_dim_qk() % MI300_GRUPO_FP8) != 0) return false;
        if ((gdn_dim_v() % MI300_GRUPO_FP8) != 0) return false;
        if ((vocabulario % MI300_GRUPO_FP8) != 0) return false;
        if ((hc_posto % MI300_LADRILHO_MFMA) != 0) return false;
        if ((ple_dim % MI300_GRUPO_FP8) != 0) return false;
        if ((contexto_nativo % 2048) != 0) return false;
        // A convolução causal da GDN exige exatamente 4 taps (alinhado a `gdn_conv4_silu_cpu` e `anc_conv[u][3]`).
        if (gdn_conv != 4) return false;

        return true;
    }
};

/**
 * Dimensões exatas do modelo `Qwen3.8-Flash-Next` (`qwen4_exp`) no alvo MI350X (`gfx950`).
 *
 * @llmdoc Valores conferidos exatamente contra `native/apu-target/modelos/qwen3_8_flash_next.h` (checkpoint Quark).
 */
inline constexpr DimensoesModeloMI300 DIMENSOES_QWEN38_FLASH_NEXT = {
    ModeloIdMI300::QWEN38_FLASH_NEXT,
    "Qwen3.8-Flash-Next",
    /*oculto=*/2560,
    /*camadas=*/48,
    /*intervalo_atencao=*/4,
    /*gdn_cabecas_qk=*/16,
    /*gdn_cabecas_v=*/48,
    /*gdn_dim_cabeca=*/128,
    /*gdn_conv=*/4,
    /*atencao_cabecas_q=*/24,
    /*atencao_cabecas_kv=*/2,
    /*atencao_dim_cabeca=*/256,
    /*rope_dim=*/64,
    /*indexador_cabecas=*/4,
    /*indexador_cabecas_kv=*/1,
    /*indexador_dim_cabeca=*/128,
    /*indexador_compressao=*/4,
    /*indexador_orcamento=*/2048,
    /*experts=*/512,
    /*topk=*/10,
    /*moe_intermediario=*/640,
    /*shared_intermediario=*/640,
    /*hc_ramos=*/4,
    /*hc_posto=*/320,
    /*ple_dim=*/2560,
    /*ple_conv=*/4,
    /*engram_ordem=*/3,
    /*engram_cabecas_por_ordem=*/8,
    /*engram_base=*/20000000,
    /*engram_divisor_vocabulario=*/128,
    /*engram_partes=*/128,
    /*vocabulario=*/248320,
    /*contexto_nativo=*/262144,
    /*mtp_camadas=*/1,
};

/**
 * Dimensões exatas do modelo `Qwen4-35B-A3B` (`qwen4_moe`) no alvo MI350X (`gfx950`).
 *
 * @llmdoc Valores conferidos exatamente contra `native/apu-target/modelos/qwen4_35b_a3b.h` (checkpoint oficial).
 */
inline constexpr DimensoesModeloMI300 DIMENSOES_QWEN4_35B_A3B = {
    ModeloIdMI300::QWEN4_35B_A3B,
    "Qwen4-35B-A3B",
    /*oculto=*/2048,
    /*camadas=*/40,
    /*intervalo_atencao=*/4,
    /*gdn_cabecas_qk=*/16,
    /*gdn_cabecas_v=*/32,
    /*gdn_dim_cabeca=*/128,
    /*gdn_conv=*/4,
    /*atencao_cabecas_q=*/16,
    /*atencao_cabecas_kv=*/2,
    /*atencao_dim_cabeca=*/256,
    /*rope_dim=*/64,
    /*indexador_cabecas=*/4,
    /*indexador_cabecas_kv=*/1,
    /*indexador_dim_cabeca=*/128,
    /*indexador_compressao=*/4,
    /*indexador_orcamento=*/2048,
    /*experts=*/256,
    /*topk=*/8,
    /*moe_intermediario=*/512,
    /*shared_intermediario=*/512,
    /*hc_ramos=*/4,
    /*hc_posto=*/256,
    /*ple_dim=*/2048,
    /*ple_conv=*/4,
    /*engram_ordem=*/3,
    /*engram_cabecas_por_ordem=*/8,
    /*engram_base=*/10000000,
    /*engram_divisor_vocabulario=*/512,
    /*engram_partes=*/128,
    /*vocabulario=*/248320,
    /*contexto_nativo=*/1048576,
    /*mtp_camadas=*/1,
};

// Verificação estática de coerência em tempo de compilação para os dois modelos reais.
static_assert(DIMENSOES_QWEN38_FLASH_NEXT.validar_invariantes(),
              "Qwen3.8-Flash-Next must satisfy all architectural and MFMA invariants of the MI350X");
static_assert(DIMENSOES_QWEN4_35B_A3B.validar_invariantes(),
              "Qwen4-35B-A3B must satisfy all architectural and MFMA invariants of the MI350X");
static_assert(DIMENSOES_QWEN38_FLASH_NEXT.blocos_gdn() == 36 && DIMENSOES_QWEN38_FLASH_NEXT.blocos_qsa() == 12,
              "Qwen3.8-Flash-Next has 36 GDN blocks and 12 QSA blocks");
static_assert(DIMENSOES_QWEN4_35B_A3B.blocos_gdn() == 30 && DIMENSOES_QWEN4_35B_A3B.blocos_qsa() == 10,
              "Qwen4-35B-A3B has 30 GDN blocks and 10 QSA blocks");
static_assert(DIMENSOES_QWEN38_FLASH_NEXT.ng_h() == 20 && DIMENSOES_QWEN38_FLASH_NEXT.ng_i() == 5,
              "Qwen3.8-Flash-Next has NG_H=20 and NG_I=5");
static_assert(DIMENSOES_QWEN4_35B_A3B.ng_h() == 16 && DIMENSOES_QWEN4_35B_A3B.ng_i() == 4,
              "Qwen4-35B-A3B has NG_H=16 and NG_I=4");

/**
 * Indica se um identificador numérico corresponde a um modelo suportado na MI350X (`gfx950`).
 *
 * @param id identificador do modelo (`ModeloIdMI300`)
 * @return bool verdadeiro se `id` for `QWEN38_FLASH_NEXT` ou `QWEN4_35B_A3B`
 */
MI300_DIM_HD constexpr bool modelo_suportado(ModeloIdMI300 id) noexcept {
    return id == ModeloIdMI300::QWEN38_FLASH_NEXT || id == ModeloIdMI300::QWEN4_35B_A3B;
}

/**
 * Consulta as dimensões `constexpr` a partir do identificador fortemente tipado `ModeloIdMI300`.
 *
 * @param id identificador do modelo suportado
 * @return const DimensoesModeloMI300* ponteiro para a tabela estática ou `nullptr` se `id` for desconhecido
 * @llmdoc Retorna `nullptr` em ID desconhecido para permitir tratamento fail-loud tanto no host quanto no device.
 */
MI300_DIM_HD constexpr const DimensoesModeloMI300* consultar_dimensoes_modelo(ModeloIdMI300 id) noexcept {
    switch (id) {
        case ModeloIdMI300::QWEN38_FLASH_NEXT:
            return &DIMENSOES_QWEN38_FLASH_NEXT;
        case ModeloIdMI300::QWEN4_35B_A3B:
            return &DIMENSOES_QWEN4_35B_A3B;
    }
    return nullptr;
}

/**
 * Consulta segura por inteiro bruto (`1` = Flash-Next, `2` = Qwen4-35B-A3B), copiando para `destino`.
 *
 * @param id_bruto código inteiro vindo de manifesto ou protocolo
 * @param destino estrutura de saída preenchida quando o código é válido
 * @return bool verdadeiro se o modelo é suportado; falso caso contrário (fail-loud no chamador)
 */
MI300_DIM_HD constexpr bool obter_dimensoes_por_codigo(uint32_t id_bruto, DimensoesModeloMI300& destino) noexcept {
    if (id_bruto == static_cast<uint32_t>(ModeloIdMI300::QWEN38_FLASH_NEXT)) {
        destino = DIMENSOES_QWEN38_FLASH_NEXT;
        return true;
    }
    if (id_bruto == static_cast<uint32_t>(ModeloIdMI300::QWEN4_35B_A3B)) {
        destino = DIMENSOES_QWEN4_35B_A3B;
        return true;
    }
    return false;
}

}  // namespace megakernel::mi300

#undef MI300_DIM_HD
