#!/usr/bin/env python3
"""Auditoria estática da política Non-Temporal dos kernels HIP, para proteger o MALL de `256 MiB`.

Responsabilidades:
- Ler os kernels `__global__` dos `.hip` e classificar os parâmetros ponteiro em pesos de streaming, pesos compactos,
  ativações, estados e metadados.
- Exigir leitura `NT` (`__builtin_nontemporal_load` / `carregar_*_nt`) no peso que um único CTA lê (`grid_m == 1`).
- Acusar `NT` em peso de GEMM 2D que vários CTAs compartilham (`grid_m > 1`) e em ativação produtor->consumidor.

@package redline.tools.mall_audit
@llmdoc Análise estática de texto, sem GPU nem compilação, cobrindo `kernels/gfx942/` (CDNA3) e `kernels/gfx950/`
        (CDNA4, incluindo Mistral 5 e headers locais `.cuh` incluídos pelas unidades `.hip`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from collections.abc import Mapping, Sequence, Set as AbstractSet
from typing import Any

_FUNCOES_LOAD_NT_PADRAO: frozenset[str] = frozenset(
    {
        "__builtin_nontemporal_load",
        "carregar_u4_nt",
        "carregar_u8_nt",
        "carregar_f4_nt",
        "carregar_f4_mall_nt",
        "carregar_ll_nt",
        "carregar_u2_nt",
        "carregar_u32_nt",
    }
)
_FUNCOES_STORE_NT_PADRAO: frozenset[str] = frozenset(
    {
        "__builtin_nontemporal_store",
        "armazenar_f4_nt",
        "armazenar_u4_nt",
        "gravar_f4_mall_nt",
    }
)

# Kernels genéricos multi-L BF16 de fallback (não despachados no caminho quente de decode `grid_m=1` quando
# as variantes especializadas `sk4*`/`sk8*`/`sk16*`/`1pass` estão ativas) que mantêm leitura temporal L2.
_KERNELS_FALLBACK_TEMPORAL_PERMITIDOS: frozenset[str] = frozenset(
    {
        "kernel_fn_gemm_skinny_l1_bf16",
        "kernel_fn_gemm_skinny_mfma_bf16",
        "kernel_fn_gemm_skinny_duplo_mfma_bf16",
        "kernel_q4_gemm_skinny_l1_bf16",
        "kernel_q4_gemm_skinny_mfma_bf16",
        "kernel_q4_gemm_skinny_duplo_mfma_bf16",
    }
)

# Kernels de prefill longo (`L=8192..16384`) com dead-input streaming 1-para-1 validado em silício (Ciclo 8B / v19 / M5 WY),
# onde o buffer efêmero (`160–440 MiB > MALL 256 MiB`) é lido por 1 único CTA no ponto de morte e a saída viva é
# gravada 100% temporalmente no MALL. Qualquer ativação fora deste conjunto ou com escrita NT dispara ERRO GRAVE.
_DEAD_INPUTS_PREFILL_PERMITIDOS: dict[str, frozenset[str]] = {
    "kernel_hc_mix_bf16": frozenset({"normed", "up"}),
    "kernel_gdn_wy_prep_inv_attn_bf16": frozenset({"kk_bf16", "qk_bf16"}),
    "kernel_gdn_preparar_chunks_bf16": frozenset({"conv_out"}),
    "kernel_gdn_escalar_wy_bf16": frozenset({"q_in", "k_in", "v_in"}),
    "kernel_gdn_conv1d_silu_bf16_vec8": frozenset({"qkvzba"}),
    "kernel_gdn_gate_rmsnorm_bf16": frozenset({"core_bf16", "qkvzba"}),
    "kernel_m5_gdp_wy_prep_f32": frozenset({"qkv_conv"}),
}


@dataclass
class ViolacaoMALL:
    """Representa uma violação grave de política de cache L2/MALL CDNA3 detectada estaticamente em um kernel HIP.

    @llmdoc Usada para sinalizar regressões tipo `P9.3` (`NT` em ativações produtor->consumidor) ou bypass indevido de
            L2/MALL em GEMMs 2D tiled com `grid_m > 1`.
    """

    arquivo: str
    kernel: str
    linha: int
    codigo: str
    parametro: str
    mensagem: str


@dataclass
class AuditoriaKernelMALL:
    """Resultado estático detalhado da auditoria de acessos temporais vs non-temporais de um kernel `__global__`.

    @llmdoc Consolida a classificação de todos os parâmetros ponteiro, a geometria `grid_m` inferida e os loads/stores NT.
    """

    arquivo: str
    nome: str
    linha: int
    pesos_streaming: list[str] = field(default_factory=list)
    pesos_compactos_l2: list[str] = field(default_factory=list)
    ativacoes: list[str] = field(default_factory=list)
    estados: list[str] = field(default_factory=list)
    metadados: list[str] = field(default_factory=list)
    loads_nt_em: list[str] = field(default_factory=list)
    stores_nt_em: list[str] = field(default_factory=list)
    reuso_peso_inter_cta: bool = False
    regime_mall: str = "TEMPORAL_PADRAO"


def _remover_comentarios_preservando_linhas(codigo_cpp: str) -> str:
    """Remove comentários `/* ... */` e `// ...` preservando todas as quebras de linha `\n`.

    @param codigo_cpp Código-fonte C++/HIP original.
    @return Código-fonte sem comentários com numeração de linhas 100% idêntica ao original.
    @llmdoc Substitui blocos multi-linha pelo mesmo número de `\n` para manter diagnósticos de linha exatos.
    """
    sem_bloco = re.sub(
        r"/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n"),
        codigo_cpp,
        flags=re.S,
    )
    return re.sub(r"//[^\n]*", "", sem_bloco)


def _encontrar_fechamento_balanceado(texto: str, pos_abertura: int, abre: str, fecha: str) -> int:
    """Encontra o índice do delimitador de fechamento correspondente a `texto[pos_abertura] == abre`.

    @param texto String de código já limpa de comentários.
    @param pos_abertura Índice exato onde ocorre o caractere `abre`.
    @param abre Caractere de abertura (`'('` ou `'{'`).
    @param fecha Caractere de fechamento (`')'` ou `'}'`).
    @return Índice do caractere `fecha` correspondente, ou `-1` se desbalanceado.
    @llmdoc Suporta expressões aninhadas arbitrárias (como ternários dentro de `__launch_bounds__(...)`).
    """
    prof = 0
    for idx in range(pos_abertura, len(texto)):
        ch = texto[idx]
        if ch == abre:
            prof += 1
        elif ch == fecha:
            prof -= 1
            if prof == 0:
                return idx
    return -1


def _mascarar_literais_string_preservando_linhas(codigo_sem_comentarios: str) -> str:
    """Substitui o interior de literais de string/char C++ por espaços preservando quebras de linha e posições.

    @param codigo_sem_comentarios Código C++/HIP já limpo de comentários.
    @return Código com conteúdo de `"..."` e `'...'` neutralizado para evitar falsos casamentos léxicos.
    @llmdoc Garante que menções a `__global__` dentro de strings não interfiram na extração fail-loud.
    """
    return re.sub(
        r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
        lambda m: m.group(0)[0] + (" " * max(0, len(m.group(0)) - 2)) + m.group(0)[-1],
        codigo_sem_comentarios,
    )


def _extrair_kernels_globais_hip(codigo_limpo: str) -> list[tuple[str, int, list[tuple[str, str]], str]]:
    """Extrai todos os kernels `__global__` (`nome`, `linha`, `[(tipo_decl, nome_param)]`, `corpo`) de um fonte `.hip`.

    @param codigo_limpo Código C++/HIP sem comentários (com quebras de linha preservadas).
    @return Lista de tuplas `(nome_kernel, linha_1based, parametros, corpo_kernel)`.
    @throws ValueError Se qualquer ocorrência real de `__global__` com corpo não puder ser interpretada (fail-loud).
    @llmdoc Faz parsing estrutural balanceado de `__launch_bounds__(...)`, qualificadores (`static`, `inline`,
            `__forceinline__`, `__attribute__((...))`), lista de parâmetros `(...)` e corpo `{...}`.
    """
    codigo_scan = _mascarar_literais_string_preservando_linhas(codigo_limpo)
    kernels: list[tuple[str, int, list[tuple[str, str]], str]] = []
    padrao_global = re.compile(r"\b__global__\b")
    pos_busca = 0
    while True:
        m = padrao_global.search(codigo_scan, pos_busca)
        if m is None:
            break
        linha = codigo_scan.count("\n", 0, m.start()) + 1
        # Ignora diretivas de pré-processador `#define ... __global__ ...` na mesma linha lógica.
        ini_linha = codigo_scan.rfind("\n", 0, m.start()) + 1
        if re.match(r"\s*#\s*define\b", codigo_scan[ini_linha : m.start()]):
            pos_busca = m.end()
            continue
        cursor = m.end()

        # Avança sobre `__launch_bounds__(...)`, `__attribute__((...))` ou qualificadores válidos antes de `void`.
        while cursor < len(codigo_scan):
            resto = codigo_scan[cursor:]
            m_esp = re.match(r"\s+", resto)
            if m_esp:
                cursor += m_esp.end()
                continue
            m_qual = re.match(r"(?:static|inline|__inline__|__forceinline__)\b", resto)
            if m_qual:
                cursor += m_qual.end()
                continue
            if resto.startswith(("__launch_bounds__", "__attribute__")):
                p_abre = codigo_scan.find("(", cursor)
                if p_abre < 0:
                    raise ValueError(f"Malformed attribute after __global__ at line {linha}")
                p_fecha = _encontrar_fechamento_balanceado(codigo_scan, p_abre, "(", ")")
                if p_fecha < 0:
                    raise ValueError(f"Unbalanced attribute parentheses after __global__ at line {linha}")
                cursor = p_fecha + 1
                continue
            break

        m_nome = re.match(r"void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", codigo_scan[cursor:])
        if m_nome is None:
            trecho = codigo_limpo[m.start() : min(len(codigo_limpo), cursor + 64)].strip()
            raise ValueError(f"Unparsed __global__ kernel declaration at line {linha}: {trecho!r}")

        nome_kernel = m_nome.group(1)
        pos_abre_par = cursor + m_nome.end() - 1
        pos_fecha_par = _encontrar_fechamento_balanceado(codigo_scan, pos_abre_par, "(", ")")
        if pos_fecha_par < 0:
            raise ValueError(f"Unbalanced parameter list in __global__ kernel {nome_kernel} at line {linha}")

        texto_params = codigo_limpo[pos_abre_par + 1 : pos_fecha_par]
        pos_abre_corpo = codigo_scan.find("{", pos_fecha_par + 1)
        pos_ponto_virg = codigo_scan.find(";", pos_fecha_par + 1)
        # Ignora apenas protótipos explícitos terminados em `;` antes de `{`.
        if 0 <= pos_ponto_virg and (pos_abre_corpo < 0 or pos_ponto_virg < pos_abre_corpo):
            pos_busca = pos_ponto_virg + 1
            continue
        if pos_abre_corpo < 0:
            raise ValueError(f"Missing body '{{' in __global__ kernel {nome_kernel} at line {linha}")

        pos_fecha_corpo = _encontrar_fechamento_balanceado(codigo_scan, pos_abre_corpo, "{", "}")
        if pos_fecha_corpo < 0:
            raise ValueError(f"Unbalanced body '{{...}}' in __global__ kernel {nome_kernel} at line {linha}")

        parametros = _parsear_parametros_cpp(texto_params)
        corpo = codigo_limpo[pos_abre_corpo : pos_fecha_corpo + 1]
        kernels.append((nome_kernel, linha, parametros, corpo))
        pos_busca = pos_fecha_corpo + 1

    return kernels


def _parsear_parametros_cpp(texto_params: str) -> list[tuple[str, str]]:
    """Separa a lista de argumentos de um kernel C++/HIP em pares `(declaracao_tipo, nome_identificador)`.

    @param texto_params Substring interna aos parênteses `(...)` da assinatura do kernel.
    @return Lista de tuplas `(declaracao_completa, nome_parametro)`.
    @llmdoc Respeita vírgulas internas a templates `<A, B>` na assinatura.
    """
    partes: list[str] = []
    prof_ang = 0
    ini = 0
    for i, ch in enumerate(texto_params):
        if ch == "<":
            prof_ang += 1
        elif ch == ">":
            prof_ang = max(0, prof_ang - 1)
        elif ch == "," and prof_ang == 0:
            partes.append(texto_params[ini:i].strip())
            ini = i + 1
    ultimo = texto_params[ini:].strip()
    if ultimo:
        partes.append(ultimo)

    resultado: list[tuple[str, str]] = []
    for decl in partes:
        if not decl or decl == "void":
            continue
        decl_sem_default = decl.split("=", 1)[0].strip()
        m_id = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*$", decl_sem_default)
        if m_id:
            resultado.append((decl_sem_default, m_id.group(1)))
    return resultado


def _eh_parametro_ponteiro(decl_tipo: str) -> bool:
    """Indica se a declaração C++/HIP de um parâmetro corresponde a um ponteiro de memória global.

    @param decl_tipo Declaração completa do parâmetro (ex.: `'const uint16_t* __restrict__ x'`).
    @return `True` se for ponteiro (`*` ou `PtrGlobal*`).
    @llmdoc Reconhece tanto ponteiros brutos `T*` quanto typedefs `PtrGlobal<T>` / `PtrGlobalConst<T>`.
    """
    return "*" in decl_tipo or "PtrGlobal" in decl_tipo


def _classificar_ponteiro_kernel_hip(nome_kernel: str, decl_tipo: str, nome_param: str) -> str:
    """Classifica um parâmetro ponteiro de kernel HIP nas categorias de auditoria do MALL de `256 MiB`.

    @param nome_kernel Nome da função `__global__`.
    @param decl_tipo Declaração C++ completa do parâmetro (usada para distinguir `const` input vs output mutável).
    @param nome_param Identificador do parâmetro.
    @return Uma entre `'peso_streaming'`, `'peso_compacto_l2'`, `'ativacao'`, `'estado'`, `'metadados'`.
    @llmdoc Distingue matrizes grandes de pesos (`w_down`, `w13_banco`, `w_lm`, `peso_lm_head`, `tabela_ple_dev`,
            `codebook`, `out_proj`) de pesos 1D/conv1d compactos residentes em L1/L2 (`w_norm`, `w_conv`), estados
            persistentes (`k_cache`, `v_cache`, `estado_S`, `s_snaps`), metadados (`tok_ord`, `w_ord`, escalas `s13`)
            e ativações temporais produtor->consumidor (`x`, `mixed`, `norm`, `inter`, `out`, `residuo`, `taps`, `qkv`).
    """
    p = nome_param.lower()
    k = nome_kernel.lower()
    eh_const = "const " in f" {decl_tipo} " or "PtrGlobalConst" in decl_tipo

    # 1. Estados persistentes (KV cache, SSM/GDN/GDP state S, conv history, rollback snapshots, replay rings).
    padroes_estado = (
        "k_cache",
        "v_cache",
        "kv_cache",
        "idx_cache",
        "raw_key_cache",
        "comp_key_cache",
        "comp_cache",
        "comp_all",
        "estado_s",
        "s_pool",
        "s_snap",
        "s_snaps",
        "s_pilha",
        "s_nos",
        "s_ptrs",
        "s_base_ptrs",
        "s_slot_ptrs",
        "conv_ptrs",
        "conv_state",
        "conv_ring",
        "conv_pool",
        "conv_slot",
        "hist_in",
        "hist_out",
        "ple_conv",
        "ple_ngram",
        "replay",
        "presenca",
        "presence",
        "freq_tokens",
    )
    eh_s_gdn_exato = p in ("s_in", "s_out", "s_base") or p.startswith(("s_in_", "s_out_"))
    if (
        eh_s_gdn_exato
        or any(tok in p for tok in padroes_estado)
        or (("rollback" in k or "espalhar_estados" in k) and p in ("src", "dst", "s_base"))
    ):
        return "estado"

    # 2. Metadados, índices, contadores, tabelas RoPE/LUT pequenas e escalas de quantização FP8/INT8/MXFP4.
    if p in ("w_ord", "w_ord_f32", "s_u8", "topk_w", "topk_w_f32", "topk_weights", "pesos"):
        return "metadados"
    padroes_meta = (
        "pos_",
        "ids",
        "tok_ord",
        "ordem_e",
        "tarefas_",
        "n_tarefas",
        "n_ativos",
        "cnts",
        "sk_cnt",
        "onorm_cnt",
        "tile_meta",
        "d_ntiles",
        "e_unicos",
        "n_unicos",
        "uniq_",
        "contagens",
        "inicios",
        "paginas_slot",
        "tab_pag",
        "block_table",
        "slot_map",
        "tok_to_req",
        "seq_lens",
        "params_lote",
        "cos_",
        "sin_",
        "lut_",
        "mult_i64",
        "sizes_i64",
        "offs_i64",
        "s13_banco",
        "s2_banco",
        "s_banco",
        "s1_u8",
        "s2_u8",
        "z_sc",
        "h_sc",
        "s_mixed",
        "s_inter",
        "sa_ord",
        "escala",
        "scale",
        "row_err",
        "w_err_l2",
        "erro_out",
        "err_out",
        "d_err_acc",
        "d_poda_err",
        "d_block_err",
        "cota",
        "anc_mask",
        "pai",
        "prof",
        "aceitos",
        "rng",
        "semente",
        "temp",
        "top_k",
        "top_p",
        "top_g",
        "topk_",
        "cand_",
        "n_cand",
        "sobreviventes",
        "d2h",
        "saida_d2h",
        "contagem",
        "mascara",
        "alvo",
        "offsets",
        "tamanhos",
        "slots",
        "roteamento",
    )
    if any(tok in p for tok in padroes_meta):
        return "metadados"

    # Ponteiros `int32_t*` / `int64_t*` / `uint32_t*` / `uint64_t*` de índices ou tabelas de ponteiros de slot.
    if re.search(r"\b(?:u?int(?:32|64)_t|long\s+long)\b", decl_tipo) and not any(
        w in p for w in ("w_", "w1_", "w2_", "peso", "lm_head", "tabela_ple", "codebook")
    ):
        return "metadados"

    # 3. Exceções algorítmicas (GDN WY `w_all`/`u_all`, fatia de ativação `w_idx` do indexador DSA e parciais Split-K).
    if (
        ("gdn_wy_interchunk" in k and p in ("w_all", "u_all"))
        or p == "w_idx"
        or p.startswith(("parcial_", "splitk_parc"))
        or p == "parciais"
    ):
        return "ativacao"

    # 4. Pesos 1D / conv1d / Hyper-Connection / Wide Residual compactos (`<= 80 KiB`) residentes em L1/L2.
    if (
        (
            "norm" in p
            and (
                p.startswith(("w_", "peso"))
                or p.endswith(("_w", "_w1", "_w2", "_w_bf16"))
                or p in ("w", "g_norm", "rms_w")
            )
        )
        or p
        in (
            "w_conv",
            "conv_w",
            "conv_w_bf16",
            "w_k_ln",
            "ln_w",
            "ln_b",
            "a_log",
            "a_log_bf16",
            "dt_bias",
            "dt_bias_bf16",
            "bias",
            "biases",
            "write_logit",
            "retention_logit",
            "read_logit",
            "read_logit1",
            "read_logit2",
        )
        or ("norm" in k and p in ("w", "b"))
        or ("hc_" in k and p in ("w_down", "w_up", "w_inject"))
    ):
        return "peso_compacto_l2"

    # 5. Pesos de streaming (matrizes 2D/3D grandes, MXFP4/BF16, codebooks, tabelas PLE/embedding e sombras INT8/INT4 PODA-2).
    if eh_const:
        eh_peso_explicito = (
            p.startswith(("w_", "w1_", "w2_", "peso_"))
            or p in ("w", "w1", "w2", "w13", "peso", "qt_ptr", "q8_ptr")
            or any(
                chave in p
                for chave in (
                    "lm_head",
                    "tabela_ple",
                    "codebook",
                    "w13_banco",
                    "w2_banco",
                    "w_banco",
                    "out_proj",
                    "w_qkv",
                    "peso_qkv",
                    "w_gate_up",
                    "peso_gate_up",
                    "w_down",
                    "peso_down",
                    "embed_weight",
                    "tabela_embed",
                    "embed_tab",
                    "tok_embeddings",
                )
            )
        )
        if eh_peso_explicito:
            return "peso_streaming"

    # 6. Demais ponteiros (incluindo `x`, `mixed`, `normed`, `inter`, `out`, `residuo`, `taps`, `qkv`, `qkvzba`,
    #    `sh_down_bf16`, `parcial_down`, `sh_gu`, `scores`, `attn_out`, `gated_out`) são ativações produtor->consumidor.
    return "ativacao"


def _remover_indices_colchetes_cpp(expr: str) -> str:
    """Substitui o conteúdo interno de subscritos `[...]` por `[]` preservando o identificador base do ponteiro.

    @param expr Expressão C++/HIP sem comentários.
    @return Expressão onde cada `[indice]` (inclusive aninhado até 4 níveis) foi reduzido a `[]`.
    @llmdoc Impede que variáveis escalares usadas apenas como índice (`ptr_w[v]`, `out[idx]`) sejam confundidas com o
            ponteiro base da operação non-temporal.
    """
    atual = expr
    for _ in range(4):
        novo = re.sub(r"\[[^\[\]]*\]", "[]", atual)
        if novo == atual:
            break
        atual = novo
    return atual


def _extrair_identificadores_livres_cpp(expr: str) -> list[str]:
    """Extrai identificadores C++/HIP livres, ignorando acessos a campos de struct/vetor (`.x`, `->y`).

    @param expr Expressão C++/HIP sem comentários.
    @return Lista de identificadores que não são precedidos por `.` nem `->`.
    @llmdoc Elimina falsos-positivos entre parâmetros de kernel (`x`, `y`, `w`) e membros built-in (`blockIdx.x`,
            `threadIdx.x`, `va.x`, `lds.pais`).
    """
    return re.findall(r"(?<!\.)(?<!->)\b[A-Za-z_][A-Za-z0-9_]*\b", expr)


def _dividir_argumentos_topo_cpp(trecho_args: str) -> list[str]:
    """Divide uma lista de argumentos C++ nas vírgulas de nível zero, respeitando `()`, `[]`, `{}` e `<>` de casts.

    @param trecho_args Substring interna aos parênteses de uma chamada `fn(...)`.
    @return Lista dos argumentos de topo na ordem posicional.
    @llmdoc Trata templates/casts `reinterpret_cast<const uint4*>(ptr)` sem quebrar em vírgulas internas.
    """
    args_lista: list[str] = []
    prof_par = 0
    prof_ang = 0
    ini_a = 0
    for idx_c, ch_a in enumerate(trecho_args):
        if ch_a in "([{":
            prof_par += 1
        elif ch_a in ")]}":
            prof_par = max(0, prof_par - 1)
        elif ch_a == "<" and prof_par == 0:
            prof_ang += 1
        elif ch_a == ">" and prof_par == 0 and prof_ang > 0:
            prof_ang -= 1
        elif ch_a == "," and prof_par == 0 and prof_ang == 0:
            args_lista.append(trecho_args[ini_a:idx_c])
            ini_a = idx_c + 1
    ultimo = trecho_args[ini_a:]
    if ultimo.strip() or args_lista:
        args_lista.append(ultimo)
    return args_lista


def _normalizar_mapa_helpers_nt(
    helpers: Mapping[str, set[int] | None] | AbstractSet[str],
    *,
    eh_store: bool,
) -> dict[str, set[int] | None]:
    """Normaliza especificação de helpers Non-Temporal para um dicionário `nome_funcao -> indices_arg_ponteiro`.

    @param helpers Mapeamento `nome -> conjunto_de_indices` (ou `None` = qualquer arg) ou conjunto legado de nomes.
    @param eh_store `True` para helpers de escrita NT (`__builtin_nontemporal_store` usa índice `1`, demais `{0}`).
    @return Dicionário normalizado `dict[str, set[int] | None]`.
    @llmdoc Preserva retrocompatibilidade com chamadas que passem `frozenset[str]` enquanto permite rastrear a posição
            exata do argumento ponteiro em wrappers customizados como `gravar_nt(valor, ptr)` (`{1}`).
    """
    if isinstance(helpers, Mapping):
        return {str(k): (None if v is None else set(v)) for k, v in helpers.items()}
    if eh_store:
        return {
            str(fn): ({1} if fn == "__builtin_nontemporal_store" else {0})
            for fn in helpers
        }
    return {str(fn): None for fn in helpers}


def _mapear_uso_nt_por_parametro(
    corpo_kernel: str,
    nomes_ponteiros: Sequence[str],
    helpers_load_nt: Mapping[str, set[int] | None] | AbstractSet[str],
    helpers_store_nt: Mapping[str, set[int] | None] | AbstractSet[str],
    *,
    tipos_ponteiro_extras: AbstractSet[str] = frozenset(),
    indices_tpl_bool_nt: Mapping[str, int] = {},
) -> tuple[list[str], list[str]]:
    """Rastreia estaticamente quais parâmetros ponteiro do kernel sofrem loads ou stores non-temporais.

    @param corpo_kernel Corpo `{ ... }` do kernel `__global__` (ou função `__device__`) sem comentários.
    @param nomes_ponteiros Lista de nomes dos parâmetros ponteiro a rastrear.
    @param helpers_load_nt Mapa `funcao -> indices_arg_ponteiro` (ou conjunto) de helpers que emitem load NT.
    @param helpers_store_nt Mapa `funcao -> indices_arg_ponteiro` (ou conjunto) de helpers que emitem store NT.
    @param tipos_ponteiro_extras Identificadores de tipos template que representam ponteiros no escopo atual.
    @return Tupla `(parametros_com_load_nt, parametros_com_store_nt)`.
    @llmdoc Propaga estritamente aliases locais de ponteiros (`const uint4* w_u4 = reinterpret_cast<...>(w + ...);`,
            `PtrGlobal<...>`, `auto p = w + ...`), ignorando variáveis escalares/vetoriais por valor, campos `.x`/`->y`
            e operadores relacionais `==`/`!=`/`<=`/`>=`, além de rastrear parâmetros ponteiro de lambdas locais e
            respeitar a posição exata do argumento ponteiro em cada helper `__device__`.
    """
    if not nomes_ponteiros:
        return [], []

    mapa_loads = _normalizar_mapa_helpers_nt(helpers_load_nt, eh_store=False)
    mapa_stores = _normalizar_mapa_helpers_nt(helpers_store_nt, eh_store=True)

    # Grafo de derivação estritamente entre variáveis PONTEIRO (`var_ptr_local -> {param_raiz}`).
    origens: dict[str, set[str]] = {p: {p} for p in nomes_ponteiros}
    sentencas = re.split(r"[;{}]", corpo_kernel)
    padrao_atrib = re.compile(
        r"^\s*([^=]*?)\b([A-Za-z_][A-Za-z0-9_]*)\s*(?<![=!<>+\-*/%&|^])=(?!=)\s*(.+)$",
        flags=re.S,
    )
    for _ in range(4):
        mudou = False
        for sent in sentencas:
            m_at = padrao_atrib.match(sent)
            if m_at is None:
                continue
            prefixo_lhs = m_at.group(1).strip()
            var_dst = m_at.group(2)
            expr_rhs = m_at.group(3).strip()

            # Evita confundir retorno por valor de `carregar_*_nt(...)` ou lambda `[&](...)` com alias de ponteiro.
            if expr_rhs.startswith("[") or any(
                re.search(rf"\b{re.escape(fn)}(?:\s*<[^;{{}}()]*>)?\s*\(", expr_rhs) for fn in mapa_loads
            ):
                continue
            # Ignora escritas em elemento/membro/desreferência no LHS (`arr[i] = ...`, `*p = ...`, `s.x = ...`).
            if prefixo_lhs.endswith(("]", ".", "->", "*")) and not any(
                kw in prefixo_lhs for kw in ("const", "uint", "int", "float", "double", "void", "char", "auto", "PtrGlobal")
            ) and not any(
                re.search(rf"\b{re.escape(tp)}\b", prefixo_lhs) for tp in tipos_ponteiro_extras
            ):
                continue

            if not prefixo_lhs:
                # Reatribuição simples `p = p + step;`: só propaga se `var_dst` já era um ponteiro rastreado.
                eh_lhs_ponteiro = var_dst in origens
            elif (
                "*" in prefixo_lhs
                or "PtrGlobal" in prefixo_lhs
                or any(re.search(rf"\b{re.escape(tp)}\b", prefixo_lhs) for tp in tipos_ponteiro_extras)
            ):
                eh_lhs_ponteiro = True
            elif re.search(r"\bauto\b", prefixo_lhs) and "&" not in prefixo_lhs:
                # `auto p = w + off;` é ponteiro somente se o RHS não for desreferência `*...` nem leitura `arr[i]`.
                rhs_sem_idx = _remover_indices_colchetes_cpp(expr_rhs)
                eh_desref_valor = expr_rhs.startswith("*") or bool(
                    re.search(r"(?<!&)\b[A-Za-z_][A-Za-z0-9_]*\s*\[\]", rhs_sem_idx)
                )
                eh_lhs_ponteiro = not eh_desref_valor
            else:
                # Declaração escalar/vetorial por valor (`const uint32_t idx`, `const uint4 va`, `float acc`, etc.).
                eh_lhs_ponteiro = False

            if not eh_lhs_ponteiro:
                continue

            rhs_limpo = _remover_indices_colchetes_cpp(expr_rhs)
            raizes: set[str] = set()
            for tok in _extrair_identificadores_livres_cpp(rhs_limpo):
                if tok in origens:
                    raizes.update(origens[tok])
            if raizes:
                atual = origens.setdefault(var_dst, set())
                if not raizes.issubset(atual):
                    atual.update(raizes)
                    mudou = True
        if not mudou:
            break

    # Rastreia parâmetros ponteiro de lambdas locais (`auto fn_lam = [&](const uint8_t* p_lam, uint4 (&dst)[2]) { ... }`)
    # usando parênteses balanceados (suporta referências a arrays `(&dst)[2]`) que sofrem load/store NT no corpo da lambda.
    lambdas_indices_load_nt: dict[str, set[int] | None] = {}
    lambdas_indices_store_nt: dict[str, set[int] | None] = {}
    padrao_ini_lambda = re.compile(r"\bauto\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\[[^\]]*\]\s*\(")
    for m_lam in padrao_ini_lambda.finditer(corpo_kernel):
        nome_lam = m_lam.group(1)
        pos_abre_par = m_lam.end() - 1
        pos_fecha_par = _encontrar_fechamento_balanceado(corpo_kernel, pos_abre_par, "(", ")")
        if pos_fecha_par < 0:
            continue
        params_lam = _parsear_parametros_cpp(corpo_kernel[pos_abre_par + 1 : pos_fecha_par])
        if not params_lam:
            continue
        m_abre_corpo = re.match(
            r"\s*(?:mutable\b\s*)?(?:noexcept\b\s*)?(?:->\s*[^;{]+)?\{",
            corpo_kernel[pos_fecha_par + 1 :],
        )
        if m_abre_corpo is None:
            continue
        pos_abre = pos_fecha_par + 1 + m_abre_corpo.end() - 1
        pos_fecha = _encontrar_fechamento_balanceado(corpo_kernel, pos_abre, "{", "}")
        if pos_fecha < 0:
            continue
        corpo_lam = corpo_kernel[pos_abre : pos_fecha + 1]
        ptrs_lam = [nome_p for decl_t, nome_p in params_lam if _eh_parametro_ponteiro(decl_t)]
        if not ptrs_lam:
            continue
        ld_lam, st_lam = _mapear_uso_nt_por_parametro(
            corpo_lam,
            ptrs_lam,
            mapa_loads,
            mapa_stores,
            tipos_ponteiro_extras=tipos_ponteiro_extras,
        )
        if ld_lam:
            lambdas_indices_load_nt[nome_lam] = {
                idx_p for idx_p, (_, nome_p) in enumerate(params_lam) if nome_p in ld_lam
            }
        if st_lam:
            lambdas_indices_store_nt[nome_lam] = {
                idx_p for idx_p, (_, nome_p) in enumerate(params_lam) if nome_p in st_lam
            }

    def _coletar_origens_em_trecho(trecho: str) -> set[str]:
        limpo = _remover_indices_colchetes_cpp(trecho)
        achados: set[str] = set()
        for tok in _extrair_identificadores_livres_cpp(limpo):
            if tok in origens:
                achados.update(origens[tok])
        return achados

    def _coletar_argumentos_por_mapa(mapa_fn: Mapping[str, set[int] | None]) -> set[str]:
        atingidos: set[str] = set()
        for fn, indices_arg_alvo in mapa_fn.items():
            idx_tpl_nt = indices_tpl_bool_nt.get(fn)
            for m_ch in re.finditer(rf"\b{re.escape(fn)}(?:\s*<([^;{{}}()]*)>)?\s*\(", corpo_kernel):
                args_tpl_str = m_ch.group(1)
                if idx_tpl_nt is not None and args_tpl_str is not None:
                    args_tpl = [a.strip() for a in _dividir_argumentos_topo_cpp(args_tpl_str)]
                    if 0 <= idx_tpl_nt < len(args_tpl) and args_tpl[idx_tpl_nt] == "false":
                        continue
                p_abre = m_ch.end() - 1
                p_fecha = _encontrar_fechamento_balanceado(corpo_kernel, p_abre, "(", ")")
                if p_fecha < 0:
                    continue
                trecho_args = corpo_kernel[p_abre + 1 : p_fecha]
                if indices_arg_alvo is None:
                    atingidos |= _coletar_origens_em_trecho(trecho_args)
                else:
                    args_lista = _dividir_argumentos_topo_cpp(trecho_args)
                    for idx_alvo in indices_arg_alvo:
                        if 0 <= idx_alvo < len(args_lista):
                            atingidos |= _coletar_origens_em_trecho(args_lista[idx_alvo])
        return atingidos

    loads_set = _coletar_argumentos_por_mapa(mapa_loads)
    if lambdas_indices_load_nt:
        loads_set |= _coletar_argumentos_por_mapa(lambdas_indices_load_nt)

    stores_set = _coletar_argumentos_por_mapa(mapa_stores)
    if lambdas_indices_store_nt:
        stores_set |= _coletar_argumentos_por_mapa(lambdas_indices_store_nt)

    loads_ordenados = [p for p in nomes_ponteiros if p in loads_set]
    stores_ordenados = [p for p in nomes_ponteiros if p in stores_set]
    return loads_ordenados, stores_ordenados


def _detectar_reuso_inter_cta_peso_gemm2d(nome_kernel: str, corpo_kernel: str, pesos_streaming: Sequence[str]) -> bool:
    """Identifica se um kernel com pesos de streaming é um GEMM 2D tiled (`grid_m > 1`) onde múltiplos CTAs leem o mesmo peso.

    @param nome_kernel Nome do kernel `__global__`.
    @param corpo_kernel Corpo `{ ... }` do kernel sem comentários.
    @param pesos_streaming Lista de parâmetros classificados como `peso_streaming`.
    @return `True` quando múltiplos CTAs (`blockIdx.y`/`z` -> `m_tile` / `bloco_linha`) compartilham o mesmo tile de peso via L2/MALL.
    @llmdoc Em CDNA3 (`gfx942`), GEMMs 2D de prefill (`moe_grouped_*` `BM=64` com `tar_idx = blockIdx.y`, ou GEMMs 2D
            com tile `M >= 16` distribuído em `blockIdx.y`/`z`, inclusive atribuído em variável intermediária e
            multiplicado por `16..256`/`BM`/`TILE_M` linhas adiante) reutilizam o mesmo peso entre CTAs no L2/MALL;
            aplicar `NT` ali destruiria o reuso inter-CTA no MALL de `256 MiB`. Kernels Split-K/Split-N de decode
            (`sk4`, `sk8`, `sk16`, `poda2_fase`, `skinny` onde `blockIdx.y` indexa fatias disjuntas de `K` ou `L <= 32`)
            não compartilham o mesmo byte de peso ou operam em regime `L <= 32`.
    """
    if not pesos_streaming:
        return False
    k = nome_kernel.lower()
    if "moe_grouped_" in k or "_splitl_" in k:
        return True
    if "fase3_refinar" in k or "refinar_argmax" in k:
        return False

    padrao_nomes_m = (
        r"\b(?:m_blk|tile_m|m_tile|cta_m|grid_m|bloco_m|bloco_linha|row_blk|row_tile|m_block|bm_idx|tar_idx|l_base|m_base)\b"
    )
    padrao_macros_tile_m = r"\b(?:BM|TILE_M|M_TILE|BLOCK_M|kTileM|TILE_LINHAS)\b"
    padrao_fator_tile = rf"(?:\b(?:16|32|64|128|256)u?\b|{padrao_macros_tile_m})"

    # 1. Variável explicitamente nomeada como bloco/tile de linhas M derivada de blockIdx.y/z (antes de qualquer filtro por nome).
    if re.search(rf"{padrao_nomes_m}\s*=\s*[^;]*\bblockIdx\.[yz]\b", corpo_kernel, flags=re.S):
        return True
    # 2. Multiplicação direta de blockIdx.y/z por macro explícita de tile M (`BM`, `TILE_M`, etc.).
    if re.search(
        rf"\bblockIdx\.[yz]\b\s*\*\s*{padrao_macros_tile_m}|{padrao_macros_tile_m}\s*\*\s*\bblockIdx\.[yz]\b",
        corpo_kernel,
        flags=re.S,
    ):
        return True

    # 3. Propagação multi-hop desde `blockIdx.[xyz]` / `swizzle_xcd8_linear` até variáveis de tile M:
    #    cobre tanto `var = blockIdx.y; ... var * 64u` quanto `wg_lin = blockIdx.y * gx + blockIdx.x -> swz -> m_tile = swz / gx; m0 = m_tile * 64u`
    #    e `swz = swizzle_xcd8_linear(blockIdx.x, ...); l_half = swz & 1u; l_base = l_half * 16u` (`out_proj_1pass_l32`).
    tokens_eixo_nao_m = (
        "k_",
        "_k",
        "kb",
        "kt",
        "sk",
        "sp",
        "split",
        "n_blk",
        "n0",
        "r0",
        "r1",
        "sub_n",
        "n_sub",
        "nb",
        "col",
        "c0",
        "head",
        "h_idx",
        "hkv",
        "slot",
        "batch",
        "expert",
        "eid",
        "b_idx",
        "g_i",
        "g_h",
        "tid_bloco",
        "wave",
        "lane",
        "tid",
    )
    vars_grid: set[str] = {"blockIdx.x", "blockIdx.y", "blockIdx.z"}
    vars_grid_y: set[str] = {"blockIdx.y", "blockIdx.z"}
    sentencas_g = re.split(r"[;{}]", corpo_kernel)
    padrao_atrib_g = re.compile(r"^\s*[^=]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*(?<![=!<>+\-*/%&|^])=(?!=)\s*(.+)$", flags=re.S)
    for _ in range(3):
        mudou_g = False
        for sent_g in sentencas_g:
            m_g = padrao_atrib_g.match(sent_g)
            if m_g is None:
                continue
            lhs_g = m_g.group(1)
            # Remove subscritos `arr[idx]` para não propagar coordenadas de grid através de leituras de memória (`cand_cnt[tok]`).
            rhs_g = _remover_indices_colchetes_cpp(m_g.group(2))
            if any(re.search(rf"\b{re.escape(vg)}\b", rhs_g) for vg in vars_grid):
                if lhs_g not in vars_grid:
                    vars_grid.add(lhs_g)
                    mudou_g = True
            if any(re.search(rf"\b{re.escape(vgy)}\b", rhs_g) for vgy in vars_grid_y):
                if lhs_g not in vars_grid_y:
                    vars_grid_y.add(lhs_g)
                    mudou_g = True
        if not mudou_g:
            break

    # 3a. Se uma variável explicitamente nomeada `m_blk`/`m_tile`/`l_base`/... deriva do grid (inclusive pós-swizzle)
    #     e particiona linhas (`/` ou `&` ou `* 16..256`), há reuso inter-CTA do mesmo peso!
    for vg in vars_grid:
        if vg.startswith("blockIdx."):
            continue
        if re.fullmatch(padrao_nomes_m, vg):
            vg_esc = re.escape(vg)
            # Confirma que `l_base`/`m_tile` vem de partição multi-CTA (`* 16..256`, `<< 4..8`, `/` ou `blockIdx.y/z`).
            if vg in vars_grid_y or re.search(
                rf"\b{vg_esc}\b\s*=\s*[^;]*(?:\*\s*{padrao_fator_tile}|<<\s*[4-8]u?\b|/)",
                corpo_kernel,
                flags=re.S,
            ) or re.search(
                rf"\b{vg_esc}\b\s*(?:\*\s*{padrao_fator_tile}|<<\s*[4-8]u?\b)",
                corpo_kernel,
                flags=re.S,
            ):
                return True

    # 3b. Variável derivada de `blockIdx.y/z` (1 ou 2 saltos, inclusive pós-swizzle `wg_lin -> swz -> blk`),
    #     desde que não seja eixo K/N/batch/head nem o próprio `wg_id`/`wg_lin`/`swz` linearizado, multiplicada por tile `16..256`/`BM`.
    nomes_linearizados = {"wg_id", "wg_lin", "lin", "swz", "swz_id"}
    for vgy in vars_grid_y:
        if vgy.startswith("blockIdx.") or vgy.lower() in nomes_linearizados:
            continue
        v_low = vgy.lower()
        if v_low.endswith("_n") or any(tok in v_low for tok in tokens_eixo_nao_m):
            continue
        v_esc = re.escape(vgy)
        if re.search(
            rf"\b{v_esc}\b\s*(?:\*\s*{padrao_fator_tile}|<<\s*[4-8]u?\b)|{padrao_fator_tile}\s*\*\s*\b{v_esc}\b",
            corpo_kernel,
            flags=re.S,
        ):
            return True

    # 4. Multiplicação literal direta `blockIdx.y * 64u` (quando o kernel não é Split-K onde `blockIdx.y` fatia K).
    eh_splitk_nome = any(
        tag in k for tag in ("_sk2", "_sk4", "_sk8", "_sk16", "splitk", "split_k", "poda2_fase", "hc_norm_down_", "hc_up_mix_")
    )
    if not eh_splitk_nome and (
        re.search(rf"\bblockIdx\.[yz]\b\s*(?:\*\s*{padrao_fator_tile}|<<\s*[4-8]u?\b)", corpo_kernel, flags=re.S)
        or re.search(rf"{padrao_fator_tile}\s*\*\s*\bblockIdx\.[yz]\b", corpo_kernel, flags=re.S)
    ):
        return True
    return False


def _coletar_codigos_includes_locais_hip(
    codigo_limpo: str,
    pasta_base: Path | None,
    visitados: set[Path] | None = None,
) -> list[str]:
    """Lê recursivamente headers locais `#include "..."` relativos a `pasta_base`, sem comentários.

    @param codigo_limpo Código C++/HIP sem comentários.
    @param pasta_base Diretório do arquivo `.hip` (ou do header pai) para resolver includes relativos.
    @param visitados Conjunto de caminhos reais já visitados (evita ciclos de `#include`).
    @return Lista de conteúdos limpos dos headers locais encontrados.
    @llmdoc Garante que wrappers `__device__` Non-Temporal declarados em headers `.h`/`.hpp`/`.cuh` sejam auditados.
    """
    if pasta_base is None:
        return []
    if visitados is None:
        visitados = set()
    conteudos: list[str] = []
    for m_inc in re.finditer(r'^\s*#\s*include\s*"([^"]+)"', codigo_limpo, flags=re.M):
        rel = m_inc.group(1).strip()
        cand = (pasta_base / rel).resolve()
        if not cand.is_file() or cand in visitados:
            continue
        visitados.add(cand)
        limpo_inc = _remover_comentarios_preservando_linhas(cand.read_text(encoding="utf-8"))
        conteudos.extend(_coletar_codigos_includes_locais_hip(limpo_inc, cand.parent, visitados))
        conteudos.append(limpo_inc)
    return conteudos


def _extrair_funcoes_device_hip(
    codigo_limpo: str,
) -> list[tuple[str, list[tuple[str, str]], set[str], int | None, str]]:
    """Extrai todas as funções `__device__` (não-`__global__`) com assinatura completa, tipos template e corpo `{ ... }`.

    @param codigo_limpo Código C++/HIP sem comentários.
    @return Lista de tuplas `(nome_funcao, parametros, tipos_template, idx_param_bool_nt, corpo)`.
    @llmdoc Aceita qualquer combinação/ordem de qualificadores (`__device__`, `__host__`, `static`, `inline`,
            `__forceinline__`, `constexpr`, `__attribute__((...))`), tipos de retorno compostos (`const uint4`,
            `unsigned int`, templates, ponteiros/referências) e `template<typename T, bool NT>`.
    """
    palavras_reservadas = {
        "if",
        "for",
        "while",
        "switch",
        "return",
        "sizeof",
        "alignas",
        "decltype",
        "__attribute__",
        "__launch_bounds__",
    }
    funcoes: list[tuple[str, list[tuple[str, str]], set[str], int | None, str]] = []
    pos_busca = 0
    for m_dev in re.finditer(r"\b__device__\b", codigo_limpo):
        if m_dev.start() < pos_busca:
            continue
        # Procura cláusula `template<...>` imediatamente anterior à declaração atual.
        ini_ctx = max(0, codigo_limpo.rfind(";", 0, m_dev.start()), codigo_limpo.rfind("}", 0, m_dev.start()))
        prefixo_decl = codigo_limpo[ini_ctx : m_dev.start()]
        if re.search(r"\b__global__\b", prefixo_decl):
            continue
        tipos_tpl: set[str] = set()
        idx_bool_nt: int | None = None
        for m_tpl in re.finditer(r"\btemplate\s*<([^>]*)>", prefixo_decl):
            tipos_tpl.update(re.findall(r"\b(?:typename|class)\s+([A-Za-z_][A-Za-z0-9_]*)", m_tpl.group(1)))
            for idx_tp, parte_tp in enumerate(_dividir_argumentos_topo_cpp(m_tpl.group(1))):
                decl_tp = parte_tp.split("=", 1)[0].strip()
                if re.fullmatch(r"bool\s+NT", decl_tp):
                    idx_bool_nt = idx_tp

        # Avança até o `(` da lista de parâmetros da função, pulando `__attribute__((...))` e `<...>`.
        cursor = m_dev.end()
        prof_ang = 0
        p_abre_par = -1
        while cursor < len(codigo_limpo):
            if prof_ang == 0 and codigo_limpo[cursor:].startswith(("__attribute__", "__launch_bounds__")):
                p_a = codigo_limpo.find("(", cursor)
                if p_a < 0:
                    break
                p_f = _encontrar_fechamento_balanceado(codigo_limpo, p_a, "(", ")")
                if p_f < 0:
                    break
                cursor = p_f + 1
                continue
            ch = codigo_limpo[cursor]
            if ch in ";{}=":
                break
            if ch == "<":
                prof_ang += 1
            elif ch == ">" and prof_ang > 0:
                prof_ang -= 1
            elif ch == "(" and prof_ang == 0:
                p_abre_par = cursor
                break
            cursor += 1

        if p_abre_par < 0:
            continue
        cabecalho_fn = codigo_limpo[m_dev.end() : p_abre_par]
        if re.search(r"\b__global__\b", cabecalho_fn):
            continue
        m_nome = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", cabecalho_fn)
        if m_nome is None:
            continue
        nome_fn = m_nome.group(1)
        if nome_fn in palavras_reservadas:
            continue

        p_fecha_par = _encontrar_fechamento_balanceado(codigo_limpo, p_abre_par, "(", ")")
        if p_fecha_par < 0:
            continue
        p_abre_c = codigo_limpo.find("{", p_fecha_par + 1)
        p_pv = codigo_limpo.find(";", p_fecha_par + 1)
        if p_abre_c < 0 or (0 <= p_pv < p_abre_c):
            continue
        p_fecha_c = _encontrar_fechamento_balanceado(codigo_limpo, p_abre_c, "{", "}")
        if p_fecha_c < 0:
            continue

        params_fn = _parsear_parametros_cpp(codigo_limpo[p_abre_par + 1 : p_fecha_par])
        corpo_fn = codigo_limpo[p_abre_c : p_fecha_c + 1]
        funcoes.append((nome_fn, params_fn, tipos_tpl, idx_bool_nt, corpo_fn))
        pos_busca = p_fecha_c + 1
    return funcoes


def _descobrir_helpers_nt_arquivo(
    codigo_limpo: str,
    pasta_base: Path | None = None,
) -> tuple[dict[str, set[int] | None], dict[str, set[int] | None], dict[str, int]]:
    """Descobre transitivamente funções `__device__` (no `.hip` e em `#include "..."`) que emitem load/store NT.

    @param codigo_limpo Código C++/HIP sem comentários.
    @param pasta_base Diretório opcional do arquivo `.hip` para resolver `#include "..."` locais.
    @return Tupla `(mapa_helpers_load_nt, mapa_helpers_store_nt, mapa_idx_tpl_bool_nt)`.
    @llmdoc Resolve transitividade em ponto fixo (ex.: `ld_nt -> ler_bloco -> carregar_u4_nt`) e determina a posição
            exata do argumento ponteiro na assinatura do wrapper (ex.: `gravar_nt(valor, ptr)` -> `{1}`,
            `armazenar_f4_nt(ptr, valor)` -> `{0}`), além do índice de parâmetro template `bool NT` quando presente.
    """
    mapa_loads: dict[str, set[int] | None] = {fn: {0} for fn in _FUNCOES_LOAD_NT_PADRAO}
    mapa_stores: dict[str, set[int] | None] = {
        fn: ({1} if fn == "__builtin_nontemporal_store" else {0})
        for fn in _FUNCOES_STORE_NT_PADRAO
    }
    mapa_idx_tpl_nt: dict[str, int] = {}

    unidades = _coletar_codigos_includes_locais_hip(codigo_limpo, pasta_base) + [codigo_limpo]
    funcoes_device: list[tuple[str, list[tuple[str, str]], set[str], int | None, str]] = []
    for unid in unidades:
        funcoes_device.extend(_extrair_funcoes_device_hip(unid))

    if not funcoes_device:
        return mapa_loads, mapa_stores, mapa_idx_tpl_nt

    for nome_fn, _params_fn, _tipos_tpl, idx_bool_nt, _corpo_fn in funcoes_device:
        if idx_bool_nt is not None:
            mapa_idx_tpl_nt[nome_fn] = idx_bool_nt

    for _ in range(8):
        mudou = False
        for nome_fn, params_fn, tipos_tpl, _idx_bool_nt, corpo_fn in funcoes_device:
            if not params_fn:
                continue
            ptrs_fn: list[str] = []
            mapa_idx_param: dict[str, int] = {}
            for idx_p, (decl_t, nome_p) in enumerate(params_fn):
                eh_tpl_ptr = bool(tipos_tpl) and any(
                    re.search(rf"\b{re.escape(tp)}\b", decl_t) for tp in tipos_tpl
                )
                if _eh_parametro_ponteiro(decl_t) or eh_tpl_ptr:
                    ptrs_fn.append(nome_p)
                    mapa_idx_param[nome_p] = idx_p
            if not ptrs_fn:
                continue

            ld_params, st_params = _mapear_uso_nt_por_parametro(
                corpo_fn,
                ptrs_fn,
                mapa_loads,
                mapa_stores,
                tipos_ponteiro_extras=tipos_tpl,
                indices_tpl_bool_nt=mapa_idx_tpl_nt,
            )
            if ld_params:
                novos_idxs_ld = {mapa_idx_param[p] for p in ld_params}
                atuais_ld = mapa_loads.get(nome_fn)
                if atuais_ld is not None or nome_fn not in mapa_loads:
                    unidos_ld = set(atuais_ld or set()) | novos_idxs_ld
                    if unidos_ld != atuais_ld:
                        mapa_loads[nome_fn] = unidos_ld
                        mudou = True
            if st_params:
                novos_idxs_st = {mapa_idx_param[p] for p in st_params}
                atuais_st = mapa_stores.get(nome_fn)
                if atuais_st is not None or nome_fn not in mapa_stores:
                    unidos_st = set(atuais_st or set()) | novos_idxs_st
                    if unidos_st != atuais_st:
                        mapa_stores[nome_fn] = unidos_st
                        mudou = True
        if not mudou:
            break

    return mapa_loads, mapa_stores, mapa_idx_tpl_nt


def auditar_kernels_hip_mall(diretorio_ou_arquivos: str | Path | Sequence[str | Path]) -> dict[str, Any]:
    """Audita estaticamente todos os kernels `__global__` dos arquivos `.hip` quanto à política Non-Temporal do MALL (`256 MiB`).

    @param diretorio_ou_arquivos Diretório contendo `.hip` (ex.: `kernels/gfx942`) ou sequência de caminhos `.hip`.
    @return Dicionário com contagem de arquivos/kernels, lista de `violacoes_graves`, cobertura `NT` em pesos de
            streaming `grid_m == 1`, kernels `grid_m > 1` protegidos contra `NT`, e detalhes por kernel.
    @throws FileNotFoundError Se o diretório ou arquivo informado não existir.
    @llmdoc Regras físicas CDNA3 (`gfx942`) aplicadas:
            1. **ERRO GRAVE (`VIOLACAO_NT_STORE_ATIVACAO`)**: `__builtin_nontemporal_store` / `armazenar_*_nt` em
               qualquer ativação produtor->consumidor (`x`, `mixed`, `norm`, `inter`, `out`, `residuo`, `taps`, etc.);
            2. **ERRO GRAVE (`VIOLACAO_NT_LOAD_ATIVACAO`)**: `__builtin_nontemporal_load` / `carregar_*_nt` em
               ativações intermediárias produtor->consumidor (exceto tensor terminal `logits` 1-CTA em `topk16` e os
               6 dead-inputs efêmeros `> 256 MiB` de prefill longo `L=16384` com saída 100% temporal);
            3. **ERRO GRAVE (`VIOLACAO_NT_PESO_REUSO_INTER_CTA`)**: `__builtin_nontemporal_load` / `carregar_*_nt` em
               pesos de GEMMs 2D tiled onde `grid_m > 1` CTAs compartilham o mesmo tile de peso via L2/MALL.
    """
    if isinstance(diretorio_ou_arquivos, (str, Path)):
        alvo = Path(diretorio_ou_arquivos)
        if not alvo.exists():
            raise FileNotFoundError(f"HIP path not found: {alvo}")
        arquivos_hip = sorted(alvo.glob("*.hip")) if alvo.is_dir() else [alvo]
    else:
        arquivos_hip = []
        for item in diretorio_ou_arquivos:
            p = Path(item)
            if not p.exists():
                raise FileNotFoundError(f"HIP path not found: {p}")
            if p.is_dir():
                arquivos_hip.extend(sorted(p.glob("*.hip")))
            else:
                arquivos_hip.append(p)

    if not arquivos_hip:
        raise ValueError(f"No .hip file found for MALL audit in: {diretorio_ou_arquivos}")
    for arq_chk in arquivos_hip:
        if arq_chk.suffix != ".hip":
            raise ValueError(f"Invalid file for HIP audit (expected .hip suffix): {arq_chk}")

    violacoes: list[ViolacaoMALL] = []
    relatorios_kernels: list[AuditoriaKernelMALL] = []
    contagem_por_arquivo: dict[str, dict[str, int]] = {}

    kernels_peso_streaming_nt = 0
    kernels_peso_reuso_inter_cta_protegidos = 0
    kernels_peso_draft_compacto_mall = 0

    tem_nomes_duplicados = len({p.name for p in arquivos_hip}) < len(arquivos_hip)

    for arq_hip in arquivos_hip:
        nome_base = arq_hip.name
        nome_arq = f"{arq_hip.parent.name}/{nome_base}" if tem_nomes_duplicados else nome_base
        eh_prefill = nome_base in ("prefill.hip", "mistral5_kernels.hip")
        eh_draft_compacto = nome_base == "dflash2_draft.hip"
        codigo_bruto = arq_hip.read_text(encoding="utf-8")
        codigo_limpo = _remover_comentarios_preservando_linhas(codigo_bruto)
        helpers_load_nt, helpers_store_nt, mapa_idx_tpl_nt = _descobrir_helpers_nt_arquivo(
            codigo_limpo, arq_hip.parent
        )
        kernels_extraidos: list[tuple[str, int, list[tuple[str, str]], str]] = []
        for cod_inc in _coletar_codigos_includes_locais_hip(codigo_limpo, arq_hip.parent):
            kernels_extraidos.extend(_extrair_kernels_globais_hip(cod_inc))
        kernels_extraidos.extend(_extrair_kernels_globais_hip(codigo_limpo))
        if not kernels_extraidos:
            raise ValueError(f"No __global__ kernel extracted from HIP file: {arq_hip}")

        stats_arq = {
            "kernels_total": len(kernels_extraidos),
            "kernels_with_streaming_weight_nt": 0,
            "kernels_gemm2d_l2_mall_reuse": 0,
            "severe_violations": 0,
        }

        for nome_k, linha_k, params_k, corpo_k in kernels_extraidos:
            pesos_stream: list[str] = []
            pesos_l2: list[str] = []
            ativacoes: list[str] = []
            estados: list[str] = []
            estados_mutaveis: set[str] = set()
            metadados: list[str] = []
            nomes_ptrs: list[str] = []

            for decl_t, nome_p in params_k:
                if not _eh_parametro_ponteiro(decl_t):
                    continue
                nomes_ptrs.append(nome_p)
                eh_const_p = "const " in f" {decl_t} " or "PtrGlobalConst" in decl_t
                cat = _classificar_ponteiro_kernel_hip(nome_k, decl_t, nome_p)
                if cat == "peso_streaming":
                    pesos_stream.append(nome_p)
                elif cat == "peso_compacto_l2":
                    pesos_l2.append(nome_p)
                elif cat == "ativacao":
                    ativacoes.append(nome_p)
                elif cat == "estado":
                    estados.append(nome_p)
                    if not eh_const_p:
                        estados_mutaveis.add(nome_p)
                else:
                    metadados.append(nome_p)

            loads_nt, stores_nt = _mapear_uso_nt_por_parametro(
                corpo_k,
                nomes_ptrs,
                helpers_load_nt,
                helpers_store_nt,
                indices_tpl_bool_nt=mapa_idx_tpl_nt,
            )
            reuso_inter_cta = _detectar_reuso_inter_cta_peso_gemm2d(nome_k, corpo_k, pesos_stream)
            eh_kernel_1pass = "1pass" in nome_k.lower()

            # 1. Verificação de ERRO GRAVE: Non-Temporal Store em ativações produtor->consumidor (Regressão P9.3!).
            for p_st in stores_nt:
                if p_st in ativacoes:
                    if eh_kernel_1pass and p_st.lower().startswith(("parcial_", "splitk_parc")) and (p_st in loads_nt):
                        continue
                    violacoes.append(
                        ViolacaoMALL(
                            arquivo=nome_arq,
                            kernel=nome_k,
                            linha=linha_k,
                            codigo="VIOLACAO_NT_STORE_ATIVACAO",
                            parametro=p_st,
                            mensagem=(
                                f"SEVERE ERROR (P9.3): __builtin_nontemporal_store applied to "
                                f"intermediate activation '{p_st}' in {nome_k}, forcing an HBM3 miss in the next consumer."
                            ),
                        )
                    )
                    stats_arq["severe_violations"] += 1

            # 2. Verificação de ERRO GRAVE: Non-Temporal Load em ativações intermediárias produtor->consumidor.
            dead_inputs_ok = _DEAD_INPUTS_PREFILL_PERMITIDOS.get(nome_k, frozenset()) if eh_prefill else frozenset()
            for p_ld in loads_nt:
                if p_ld in ativacoes:
                    eh_logits_terminal_1cta = ("topk16" in nome_k.lower()) and ("logits" in p_ld.lower())
                    eh_parcial_1pass = (
                        eh_kernel_1pass
                        and p_ld.lower().startswith(("parcial_", "splitk_parc"))
                        and (p_ld in stores_nt)
                    )
                    if p_ld in dead_inputs_ok or eh_logits_terminal_1cta or eh_parcial_1pass:
                        continue
                    violacoes.append(
                        ViolacaoMALL(
                            arquivo=nome_arq,
                            kernel=nome_k,
                            linha=linha_k,
                            codigo="VIOLACAO_NT_LOAD_ATIVACAO",
                            parametro=p_ld,
                            mensagem=(
                                f"SEVERE ERROR (P9.3): __builtin_nontemporal_load applied to "
                                f"producer->consumer activation '{p_ld}' in {nome_k}, destroying L2/MALL locality."
                            ),
                        )
                    )
                    stats_arq["severe_violations"] += 1

            # 2b. Política estrita para `estados`, `pesos_compactos_l2` e `metadados` (A15):
            # - Snapshots especulativos obrigatórios (`S_snap` / `s_snap` / `s_snaps` mutáveis não-`_opt`/`_ptrs`/`_all`)
            #   DEVEM usar escrita non-temporal (`stores_nt`) para não despejar 210–839 MiB/passo no MALL de 256 MiB;
            # - Estados quentes residentes no MALL (`k_cache`, `v_cache`, `kv_cache`, `raw_key_cache`, `s_pool`,
            #   `conv_*`, `ple_*`, `hist_*`, `presenca*`) PROÍBEM qualquer load/store non-temporal;
            # - Pesos 1D compactos residentes em L1/L2 (`w_norm`, `conv_w`, `a_log`, `dt_bias`, `bias`) PROÍBEM NT
            #   (apenas projeções 2D HC `w_down`/`w_up`/`w_inject` admitem load NT, nunca store NT);
            # - Metadados PROÍBEM escrita non-temporal (`stores_nt`).
            k_low = nome_k.lower()
            for p_est in estados:
                p_est_low = p_est.lower()
                eh_snap_obrigatorio = (
                    p_est in estados_mutaveis
                    and p_est_low.startswith("s_snap")
                    and not p_est_low.endswith(("_opt", "_ptrs", "_all"))
                )
                if eh_snap_obrigatorio and p_est not in stores_nt:
                    violacoes.append(
                        ViolacaoMALL(
                            arquivo=nome_arq,
                            kernel=nome_k,
                            linha=linha_k,
                            codigo="VIOLACAO_ESTADO_SNAP_SEM_NT",
                            parametro=p_est,
                            mensagem=(
                                f"SEVERE ERROR (MALL 256 MiB): write-once speculative snapshot '{p_est}' in "
                                f"{nome_k} lacks non-temporal store (armazenar_f4_nt / __builtin_nontemporal_store)."
                            ),
                        )
                    )
                    stats_arq["severe_violations"] += 1
                eh_estado_streaming_permitido = (
                    p_est_low in ("s_in", "s_out", "s_base", "estado_s", "s_snap", "s_snaps")
                    or p_est_low.startswith(
                        (
                            "s_in_",
                            "s_out_",
                            "s_ptrs",
                            "gdn_s_",
                            "s_slot_ptrs",
                            "s_base_ptrs",
                            "s_snap",
                            "replay",
                            "gdn_replay",
                            "comp_cache",
                            "comp_key_cache",
                            "comp_all",
                        )
                    )
                    or (("rollback" in k_low or "espalhar_estados" in k_low) and p_est_low in ("src", "dst", "s_base"))
                )
                if not eh_estado_streaming_permitido and ((p_est in loads_nt) or (p_est in stores_nt)):
                    violacoes.append(
                        ViolacaoMALL(
                            arquivo=nome_arq,
                            kernel=nome_k,
                            linha=linha_k,
                            codigo="VIOLACAO_NT_ESTADO_QUENTE",
                            parametro=p_est,
                            mensagem=(
                                f"SEVERE ERROR (MALL 256 MiB): non-temporal access applied to hot cache/state "
                                f"'{p_est}' in {nome_k}, bypassing L2/MALL locality."
                            ),
                        )
                    )
                    stats_arq["severe_violations"] += 1

            for p_l2 in pesos_l2:
                eh_hc_2d_load_ok = ("hc_" in k_low) and (p_l2.lower() in ("w_down", "w_up", "w_inject"))
                if (p_l2 in stores_nt) or ((p_l2 in loads_nt) and not eh_hc_2d_load_ok):
                    violacoes.append(
                        ViolacaoMALL(
                            arquivo=nome_arq,
                            kernel=nome_k,
                            linha=linha_k,
                            codigo="VIOLACAO_NT_PESO_COMPACTO_L2",
                            parametro=p_l2,
                            mensagem=(
                                f"SEVERE ERROR (L1/L2): non-temporal access applied to compact L1/L2 weight "
                                f"'{p_l2}' in {nome_k}."
                            ),
                        )
                    )
                    stats_arq["severe_violations"] += 1

            for p_meta in metadados:
                if p_meta in stores_nt:
                    violacoes.append(
                        ViolacaoMALL(
                            arquivo=nome_arq,
                            kernel=nome_k,
                            linha=linha_k,
                            codigo="VIOLACAO_NT_STORE_METADADOS",
                            parametro=p_meta,
                            mensagem=(
                                f"SEVERE ERROR (L2/MALL): non-temporal store applied to metadata '{p_meta}' "
                                f"in {nome_k}."
                            ),
                        )
                    )
                    stats_arq["severe_violations"] += 1

            # 3. Verificação de ERRO GRAVE: Non-Temporal Load em pesos de GEMM 2D com reuso inter-CTA (`grid_m > 1`).
            if reuso_inter_cta:
                pesos_nt_indevidos = [p for p in pesos_stream if p in loads_nt]
                if pesos_nt_indevidos:
                    for p_w in pesos_nt_indevidos:
                        violacoes.append(
                            ViolacaoMALL(
                                arquivo=nome_arq,
                                kernel=nome_k,
                                linha=linha_k,
                                codigo="VIOLACAO_NT_PESO_REUSO_INTER_CTA",
                                parametro=p_w,
                                mensagem=(
                                    f"SEVERE ERROR (CDNA3 grid_m > 1): non-temporal load applied to weight '{p_w}' "
                                    f"in tiled 2D GEMM {nome_k}, destroying inter-CTA reuse in the 256 MiB L2/MALL."
                                ),
                            )
                        )
                        stats_arq["severe_violations"] += 1
                    regime = "VIOLACAO_GEMM2D_NT"
                else:
                    kernels_peso_reuso_inter_cta_protegidos += 1
                    stats_arq["kernels_gemm2d_l2_mall_reuse"] += 1
                    regime = "TEMPORAL_REUSO_INTER_CTA_OK"
            elif pesos_stream:
                eh_gather_esparso = any(
                    tag in nome_k.lower()
                    for tag in ("embed", "combinar_eh", "ple_hash_gather", "seletor_walk", "fallback")
                )
                if all(p in loads_nt for p in pesos_stream):
                    kernels_peso_streaming_nt += 1
                    stats_arq["kernels_with_streaming_weight_nt"] += 1
                    regime = "STREAMING_PESO_NT_OK"
                elif eh_draft_compacto or eh_gather_esparso:
                    if any(p in loads_nt for p in pesos_stream):
                        kernels_peso_streaming_nt += 1
                        stats_arq["kernels_with_streaming_weight_nt"] += 1
                        regime = "STREAMING_PESO_NT_OK"
                    else:
                        kernels_peso_draft_compacto_mall += 1
                        regime = "RESIDENTE_MALL_OU_FALLBACK_OK"
                elif nome_k in _KERNELS_FALLBACK_TEMPORAL_PERMITIDOS:
                    kernels_peso_draft_compacto_mall += 1
                    regime = "PESO_TEMPORAL_FALLBACK_PERMITIDO"
                else:
                    faltando_nt = [p for p in pesos_stream if p not in loads_nt]
                    for p_miss in faltando_nt:
                        violacoes.append(
                            ViolacaoMALL(
                                arquivo=nome_arq,
                                kernel=nome_k,
                                linha=linha_k,
                                codigo="VIOLACAO_PESO_STREAMING_SEM_NT",
                                parametro=p_miss,
                                mensagem=(
                                    f"SEVERE ERROR (MALL 256 MiB): streaming weight '{p_miss}' in grid_m == 1 kernel "
                                    f"{nome_k} read without __builtin_nontemporal_load / carregar_*_nt, polluting the MALL."
                                ),
                            )
                        )
                        stats_arq["severe_violations"] += 1
                    regime = "VIOLACAO_PESO_STREAMING_SEM_NT"
            elif any(p in dead_inputs_ok for p in loads_nt):
                regime = "DEAD_INPUT_STREAMING_PREFILL_OK"
            elif any(p in estados for p in (set(loads_nt) | set(stores_nt))):
                regime = "ESTADO_STREAMING_NT_OK"
            else:
                regime = "TEMPORAL_ATIVACOES_OK"

            relatorios_kernels.append(
                AuditoriaKernelMALL(
                    arquivo=nome_arq,
                    nome=nome_k,
                    linha=linha_k,
                    pesos_streaming=pesos_stream,
                    pesos_compactos_l2=pesos_l2,
                    ativacoes=ativacoes,
                    estados=estados,
                    metadados=metadados,
                    loads_nt_em=loads_nt,
                    stores_nt_em=stores_nt,
                    reuso_peso_inter_cta=reuso_inter_cta,
                    regime_mall=regime,
                )
            )

        contagem_por_arquivo[nome_arq] = stats_arq

    return {
        "audited_hip_files": len(arquivos_hip),
        "total_global_kernels": len(relatorios_kernels),
        "total_severe_violations": len(violacoes),
        "passed_without_violations": len(violacoes) == 0,
        "kernels_weight_streaming_nt": kernels_peso_streaming_nt,
        "kernels_gemm2d_inter_cta_reuse_protected": kernels_peso_reuso_inter_cta_protegidos,
        "kernels_weight_resident_mall_or_fallback": kernels_peso_draft_compacto_mall,
        "per_file": contagem_por_arquivo,
        "severe_violations": [
            {
                "file": v.arquivo,
                "kernel": v.kernel,
                "line": v.linha,
                "code": v.codigo,
                "parameter": v.parametro,
                "message": v.mensagem,
            }
            for v in violacoes
        ],
        "kernels": [
            {
                "file": rk.arquivo,
                "name": rk.nome,
                "line": rk.linha,
                "streaming_weights": rk.pesos_streaming,
                "compact_l2_weights": rk.pesos_compactos_l2,
                "activations": rk.ativacoes,
                "states": rk.estados,
                "metadata": rk.metadados,
                "loads_nt_in": rk.loads_nt_em,
                "stores_nt_in": rk.stores_nt_em,
                "inter_cta_weight_reuse": rk.reuso_peso_inter_cta,
                "mall_regime": rk.regime_mall,
            }
            for rk in relatorios_kernels
        ],
    }


# =================================================================================================
# FORMATAÇÃO DE RELATÓRIO MARKDOWN E INTERFACE DE LINHA DE COMANDO (`main`)
# =================================================================================================


def formatar_relatorio_markdown(resultado_mall: Mapping[str, Any]) -> str:
    """Gera o relatório da auditoria em Markdown.

    @param resultado_mall Dicionário retornado por `auditar_kernels_hip_mall`.
    @return Tabela por arquivo e, se houver, a lista de violações.
    @llmdoc É o que `main` imprime.
    """
    linhas: list[str] = []
    status_str = "PASSED (`0` violations)" if resultado_mall["passed_without_violations"] else "FAILED"
    linhas.append(f"# REDLINE Static `Non-Temporal` MALL Audit (`256 MiB`) — {status_str}")
    linhas.append("")
    linhas.append("| `.hip` File | `__global__` Kernels | `NT` Weight Streaming (`grid_m=1`) | 2D GEMM `grid_m>1` (Temporal L2/MALL) | Severe Violations (`P9.3`) |")
    linhas.append("| :--- | ---: | ---: | ---: | ---: |")
    for arq, st in resultado_mall["per_file"].items():
        linhas.append(
            f"| `{arq}` | {st['kernels_total']} | {st['kernels_with_streaming_weight_nt']} | "
            f"{st['kernels_gemm2d_l2_mall_reuse']} | {st['severe_violations']} |"
        )
    linhas.append(
        f"| **TOTAL** | **{resultado_mall['total_global_kernels']}** | "
        f"**{resultado_mall['kernels_weight_streaming_nt']}** | "
        f"**{resultado_mall['kernels_gemm2d_inter_cta_reuse_protected']}** | "
        f"**{resultado_mall['total_severe_violations']}** |"
    )
    linhas.append("")
    if resultado_mall["severe_violations"]:
        linhas.append("### Severe Violations Detected")
        for v in resultado_mall["severe_violations"]:
            linhas.append(f"- `{v['file']}:{v['line']}` (`{v['kernel']}`, `{v['code']}`): {v['message']}")
        linhas.append("")

    return "\n".join(linhas)


def _obter_diretorios_hip_padrao() -> tuple[Path, Path]:
    """Resolve os diretórios padrão `kernels/gfx942` e `kernels/gfx950` do repositório REDLINE.

    @return Par `(dir_gfx942, dir_gfx950)` apontando para as duas árvores de kernels HIP.
    @llmdoc Usa caminhos relativos ao diretório atual quando presentes, ou relativos à raiz do pacote `redline`.
    """
    raiz_repo = Path(__file__).resolve().parents[2]
    rel_942 = Path("kernels/gfx942")
    rel_950 = Path("kernels/gfx950")
    if rel_942.exists() and rel_950.exists():
        return (rel_942, rel_950)
    return (raiz_repo / "kernels" / "gfx942", raiz_repo / "kernels" / "gfx950")


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada CLI `python3 -m redline.tools.mall_audit`.

    @param argv Lista opcional de argumentos CLI (usa `sys.argv[1:]` quando `None`).
    @return `0` sem violações graves; `1` se houver alguma.
    @throws FileNotFoundError Se `--hip-dir` não existir.
    @throws ValueError Se `--hip-dir` não tiver `.hip` com kernels `__global__`.
    @llmdoc Quando `--hip-dir` é omitido, audita conjuntamente `kernels/gfx942` e `kernels/gfx950`.
    """
    parser = argparse.ArgumentParser(description="REDLINE static audit of the Non-Temporal shield of the 256 MiB MALL.")
    parser.add_argument(
        "--hip-dir",
        type=Path,
        action="append",
        default=None,
        help="Directory (or .hip file) containing HIP kernels to audit (may be repeated; defaults to kernels/gfx942 + kernels/gfx950).",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save the full report as JSON.")
    args = parser.parse_args(argv)

    alvos_hip: Path | Sequence[Path]
    if args.hip_dir is None:
        alvos_hip = _obter_diretorios_hip_padrao()
    elif len(args.hip_dir) == 1:
        alvos_hip = args.hip_dir[0]
    else:
        alvos_hip = args.hip_dir

    resultado = auditar_kernels_hip_mall(alvos_hip)
    print(formatar_relatorio_markdown(resultado))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if resultado["passed_without_violations"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
