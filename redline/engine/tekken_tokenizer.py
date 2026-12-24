"""Tokenizador Tekken v15 (`tekken.json`) nativo para Mistral 5 Flash no REDLINE.

Responsabilidades:
- Carregar `tekken.json` (262.144 tokens: 1.000 tokens de controle/especiais `0..999` e 261.144
  tokens BPE em nível de bytes `1000..262143`) diretamente sobre `tiktoken.Encoding`, sem
  dependência de `mistral_common` ou `transformers`.
- Codificar (`encode`) e decodificar (`decode`) texto UTF-8 preservando tokens especiais/controle
  e decodificação incremental segura para streaming UTF-8.
- Formatar prompts de conversa (`apply_chat_template` / `formatar_chat_ids`) segundo o protocolo
  Mistral v15 (`<s>`, `[SYSTEM_PROMPT]`, `[MODEL_SETTINGS]`, `[AVAILABLE_TOOLS]`, `[INST]`,
  `[/INST]`, `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[TOOL_RESULTS]`, `</s>`), com as imagens do usuário e dos resultados
  de ferramenta em linhas de `[IMG]` separadas por `[IMG_BREAK]` e encerradas por `[IMG_END]`.

@package redline.engine.tekken_tokenizer
@llmdoc Implementação autocontida e determinística do tokenizador Tekken v15 (`n4-v6`) para
        Mistral 5 Flash MXFP4, compatível com a interface de tokenizador do REDLINE.
"""

from __future__ import annotations

import base64
import json
import re
import secrets
from collections import deque
from pathlib import Path
from typing import Any

import tiktoken

from redline.engine.mistral_imagem import tokens_imagem_mistral

_RE_PREFIXO_TOOL_FUNC = re.compile(r"^<tool_call>\s*<function=([^>\n]+)>\s*$")
_RE_MARCADORES_MISTRAL_TOOL = re.compile(r"(\[TOOL_CALLS\]|\[CALL_ID\]|\[ARGS\])")
_ALFABETO_CALL_ID_TEKKEN = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_MAPA_ESFORCO_TEKKEN: dict[str, str | None] = {
    "": None,
    "none": None,
    "off": None,
    "false": None,
    "0": None,
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}


def gerar_call_id_tekken() -> str:
    """Gera um `call_id` canônico Tekken v15 único de 9 caracteres alfanuméricos (`[A-Za-z0-9]{9}`).

    @return String aleatória criptograficamente segura de 9 caracteres base62.
    @llmdoc Usado como fallback quando o modelo emite `[TOOL_CALLS]nome[ARGS]` sem `[CALL_ID]`, evitando
            colisões entre turnos ou requisições (`A3`/`A6`).
    """
    return "".join(secrets.choice(_ALFABETO_CALL_ID_TEKKEN) for _ in range(9))


def normalizar_esforco_raciocinio(
    reasoning_effort: str | None,
    *,
    enable_thinking: bool | None = None,
    prefixo_forcado: str = "",
) -> str | None:
    """Resolve e valida `reasoning_effort` no vocabulário oficial Tekken v15 (`None`, `low`, `high`, `max`).

    @param reasoning_effort Valor bruto vindo do pedido (`none`, `low`, `medium`, `high`, `xhigh`, `max` ou None).
    @param enable_thinking Flag booleana explícita (`False` tem precedência absoluta sobre `reasoning_effort`).
    @param prefixo_forcado Prefixo de resposta forçado; quando presente, desliga raciocínio (`None`).
    @return `'low'`, `'high'`, `'max'` ou `None` (que omite `[MODEL_SETTINGS]`, equivalente a `ModelSettings.none()`).
    @throws ValueError Se `reasoning_effort` contiver um valor desconhecido.
    @llmdoc Alinhado 1:1 ao `model_settings_builder` do checkpoint (`values: ["low", "high", "max"]`,
            `accepts_none: true`) e ao `InstructTokenizerV15` do `mistral-common`: nunca emite `"none"` dentro
            de `[MODEL_SETTINGS]` e garante precedência de `enable_thinking is False` (A29/A58).
    """
    if prefixo_forcado:
        return None
    if enable_thinking is False:
        return None
    if reasoning_effort is not None:
        ef = str(reasoning_effort).strip().lower()
        if ef not in _MAPA_ESFORCO_TEKKEN:
            raise ValueError(
                f"Unsupported reasoning_effort for Tekken v15: {reasoning_effort!r} "
                "(expected one of: none, low, medium, high, xhigh, max)"
            )
        return _MAPA_ESFORCO_TEKKEN[ef]
    return "high" if enable_thinking is True else None


ID_UNK_TEKKEN = 0
ID_BOS_TEKKEN = 1
ID_EOS_TEKKEN = 2
ID_INST_TEKKEN = 3
ID_FIM_INST_TEKKEN = 4
ID_FERRAMENTAS_TEKKEN = 5
ID_FIM_FERRAMENTAS_TEKKEN = 6
ID_RESULTADO_FERR_TEKKEN = 7
ID_FIM_RESULTADO_FERR_TEKKEN = 8
ID_CHAMADA_FERR_TEKKEN = 9
ID_PAD_TEKKEN = 11
ID_PREFIXO_TEKKEN = 14
ID_SUFIXO_TEKKEN = 16
ID_SISTEMA_TEKKEN = 17
ID_FIM_SISTEMA_TEKKEN = 18
ID_ARGS_TEKKEN = 32
ID_CALL_ID_TEKKEN = 33
ID_PENSAR_TEKKEN = 34
ID_FIM_PENSAR_TEKKEN = 35
ID_CONFIG_MODELO_TEKKEN = 36
ID_FIM_CONFIG_MODELO_TEKKEN = 37

# Esquema que o `mistral-common` escreve no prompt quando o pedido aceita qualquer JSON.
ESQUEMA_JSON_LIVRE_TEKKEN: dict[str, Any] = {"anyOf": [{"type": "object"}, {"type": "array"}]}


def esquema_configuracao_modelo(formato_resposta: dict[str, Any]) -> dict[str, Any]:
    """Converte `formato_resposta` do pedido no campo `json_schema` de `[MODEL_SETTINGS]`.

    @param formato_resposta `{"tipo": "json_object"}` ou `{"tipo": "json_schema", "esquema": {...}}`.
    @return Esquema JSON a serializar, com a ordem das propriedades como o cliente mandou.
    @throws ValueError Se o tipo for desconhecido ou o esquema não for um objeto.
    @llmdoc Segue `ResponseFormat.get_schema(model_settings)` do `mistral-common`.
    """
    tipo = formato_resposta.get("tipo") if isinstance(formato_resposta, dict) else None
    if tipo == "json_object":
        return ESQUEMA_JSON_LIVRE_TEKKEN
    if tipo != "json_schema":
        raise ValueError("response_format type must be json_object or json_schema")
    esquema = formato_resposta.get("esquema")
    if not isinstance(esquema, dict):
        raise ValueError("response_format schema must be an object")
    return esquema


class TokenizadorTekkenV15:
    """Tokenizador byte-level BPE Tekken v15 (`tekken.json`) para Mistral 5 Flash.

    @llmdoc Mantém os mesmos métodos principais esperados pelo runtime e servidor REDLINE
            (`encode`, `decode`, `apply_chat_template`, `eos_token_id`, `bos_token_id`,
            `pad_token_id`, `vocab_size`).
    """

    def __init__(self, caminho_tekken: str | Path) -> None:
        """Carrega o arquivo `tekken.json` e inicializa o codificador `tiktoken`.

        @param caminho_tekken Caminho para `tekken.json` ou diretório do checkpoint que o contém.
        @throws FileNotFoundError Se `tekken.json` não existir no caminho informado.
        @throws ValueError Se o JSON estiver malformado ou fora do contrato Tekken v15.
        @llmdoc Desloca os ranks BPE de `tiktoken` (`0..V_bpe-1`) pelo número de tokens especiais
                (`num_especiais`, padrão `1000`) ao codificar/decodificar.
        """
        caminho = Path(caminho_tekken)
        if caminho.is_dir():
            caminho = caminho / "tekken.json"
        if not caminho.is_file():
            raise FileNotFoundError(f"Tekken v15 file not found: {caminho}")

        dados = json.loads(caminho.read_text(encoding="utf-8"))
        cfg = dados.get("config")
        if not isinstance(cfg, dict) or "pattern" not in cfg:
            raise ValueError(f"Invalid tekken.json config section in {caminho}")

        self.caminho_arquivo = caminho
        self.versao = str(cfg.get("version") or "v15")
        self.vocab_size = int(cfg.get("default_vocab_size") or cfg.get("num_vocab_tokens") or 262144)
        self.num_especiais = int(cfg.get("default_num_special_tokens") or 1000)

        especiais_lista = dados.get("special_tokens") or []
        self._especial_por_id: dict[int, str] = {}
        self._especial_por_str: dict[str, int] = {}
        self._controle_ids: set[int] = set()
        for item in especiais_lista:
            rank = int(item["rank"])
            texto = str(item["token_str"])
            self._especial_por_id[rank] = texto
            self._especial_por_str[texto] = rank
            if bool(item.get("is_control", True)):
                self._controle_ids.add(rank)

        vocab_lista = dados.get("vocab") or []
        num_bpe = self.vocab_size - self.num_especiais
        ranks_bpe: dict[bytes, int] = {}
        for item in vocab_lista[:num_bpe]:
            r = int(item["rank"])
            raw = base64.b64decode(item["token_bytes"])
            ranks_bpe[raw] = r

        if len(ranks_bpe) != num_bpe:
            raise ValueError(
                f"Tekken v15 vocab mismatch: expected {num_bpe} BPE entries, got {len(ranks_bpe)}"
            )

        self._enc = tiktoken.Encoding(
            name=f"tekken_{self.versao}",
            pat_str=str(cfg["pattern"]),
            mergeable_ranks=ranks_bpe,
            special_tokens={},
        )

        self.unk_token_id = self._especial_por_str.get("<unk>", ID_UNK_TEKKEN)
        self.bos_token_id = self._especial_por_str.get("<s>", ID_BOS_TEKKEN)
        self.eos_token_id = self._especial_por_str.get("</s>", ID_EOS_TEKKEN)
        self.pad_token_id = self._especial_por_str.get("<pad>", ID_PAD_TEKKEN)
        self.id_pensar_abre = self._especial_por_str.get("[THINK]", ID_PENSAR_TEKKEN)
        self.id_pensar_fecha = self._especial_por_str.get("[/THINK]", ID_FIM_PENSAR_TEKKEN)
        self.id_tool_calls = self._especial_por_str.get("[TOOL_CALLS]", ID_CHAMADA_FERR_TEKKEN)
        self.id_call_id = self._especial_por_str.get("[CALL_ID]", ID_CALL_ID_TEKKEN)
        self.id_args = self._especial_por_str.get("[ARGS]", ID_ARGS_TEKKEN)
        self.config_modelo_padrao = dados.get("model_settings_builder") or {}

    def encode(self, texto: str, add_special_tokens: bool = False) -> list[int]:
        """Codifica uma string UTF-8 em IDs de tokens Tekken v15.

        @param texto String de entrada em UTF-8.
        @param add_special_tokens Quando True, prefixa `<s>` (`bos_token_id`).
        @return Lista de inteiros no intervalo `[0, vocab_size - 1]`.
        @llmdoc Usa `encode_ordinary` de `tiktoken` e soma `num_especiais` (`1000`) a cada rank BPE.
        """
        if not texto:
            return [self.bos_token_id] if add_special_tokens else []
        desloc = self.num_especiais
        ids = [r + desloc for r in self._enc.encode_ordinary(texto)]
        if add_special_tokens:
            return [self.bos_token_id, *ids]
        return ids

    def decode(self, ids: list[int] | tuple[int, ...], skip_special_tokens: bool = False) -> str:
        """Decodifica uma sequência de IDs Tekken v15 para texto UTF-8.

        @param ids Sequência de IDs de tokens.
        @param skip_special_tokens Quando True, omite tokens de controle (`is_control=True`).
        @return String decodificada (erros UTF-8 parciais substituídos por U+FFFD).
        @llmdoc Agrupa blocos contíguos de tokens BPE (`>= num_especiais`) para preservar sequências
                multi-byte UTF-8 sem corromper acentos ou emojis divididos entre tokens.
        """
        if not ids:
            return ""
        partes: list[str] = []
        acum_bpe: list[int] = []
        desloc = self.num_especiais

        def _descarregar_bpe() -> None:
            if acum_bpe:
                partes.append(self._enc.decode_bytes(acum_bpe).decode("utf-8", errors="replace"))
                acum_bpe.clear()

        for tid_bruto in ids:
            tid = int(tid_bruto)
            if tid >= desloc:
                acum_bpe.append(tid - desloc)
            else:
                _descarregar_bpe()
                if skip_special_tokens and tid in self._controle_ids:
                    continue
                s = self._especial_por_id.get(tid)
                if s is not None:
                    partes.append(s)
        _descarregar_bpe()
        return "".join(partes)

    def decodificar_bytes(self, ids: list[int] | tuple[int, ...], skip_special_tokens: bool = False) -> bytes:
        """Decodifica uma sequência de IDs Tekken v15 para `bytes` brutos (seguro para streaming incremental).

        @param ids Sequência de IDs de tokens.
        @param skip_special_tokens Quando True, omite tokens de controle.
        @return Sequência de bytes UTF-8 bruta (preservando prefixos multi-byte incompletos).
        @llmdoc Usado pelo motor de streaming para acumular bytes pendentes entre tokens sem emitir U+FFFD.
        """
        if not ids:
            return b""
        saida = bytearray()
        acum_bpe: list[int] = []
        desloc = self.num_especiais

        def _descarregar() -> None:
            if acum_bpe:
                saida.extend(self._enc.decode_bytes(acum_bpe))
                acum_bpe.clear()

        for tid_bruto in ids:
            tid = int(tid_bruto)
            if tid >= desloc:
                acum_bpe.append(tid - desloc)
            else:
                _descarregar()
                if skip_special_tokens and tid in self._controle_ids:
                    continue
                s = self._especial_por_id.get(tid)
                if s is not None:
                    saida.extend(s.encode("utf-8"))
        _descarregar()
        return bytes(saida)

    def codificar_prefixo_forcado(self, prefixo_forcado: str) -> list[int]:
        """Converte `prefixo_forcado` (protocolo `tools.py` ou marcadores Mistral) em IDs Tekken v15.

        @param prefixo_forcado Prefixo de resposta forçada (`<tool_call>\\n`, `<tool_call>\\n<function=NOME>\\n`,
               marcadores `[TOOL_CALLS]`/`[CALL_ID]`/`[ARGS]` ou texto simples).
        @return Lista de IDs de tokens Tekken v15 a anexar após o fechamento do prompt do assistente.
        @llmdoc Traduz os prefixos `<tool_call>` gerados por `llm_http_server.tools` para os tokens
                nativos de controle Tekken v15 (`[TOOL_CALLS]`, `[ARGS]`).
        """
        if not prefixo_forcado:
            return []
        limpo = prefixo_forcado.strip()
        m_fn = _RE_PREFIXO_TOOL_FUNC.match(limpo)
        if m_fn is not None:
            nome = m_fn.group(1).strip()
            return [self.id_tool_calls, *self.encode(nome, add_special_tokens=False), self.id_args]
        if limpo == "<tool_call>":
            return [self.id_tool_calls]

        if any(m in prefixo_forcado for m in ("[TOOL_CALLS]", "[CALL_ID]", "[ARGS]")):
            mapa_tok = {
                "[TOOL_CALLS]": self.id_tool_calls,
                "[CALL_ID]": self.id_call_id,
                "[ARGS]": self.id_args,
            }
            out: list[int] = []
            for parte in _RE_MARCADORES_MISTRAL_TOOL.split(prefixo_forcado):
                if not parte:
                    continue
                tid = mapa_tok.get(parte)
                if tid is not None:
                    out.append(tid)
                else:
                    out.extend(self.encode(parte, add_special_tokens=False))
            return out
        return self.encode(prefixo_forcado, add_special_tokens=False)

    def codificar_preenchimento_meio(self, prefixo: str, sufixo: str) -> list[int]:
        """Monta o prompt de preenchimento do meio: `<s>[SUFFIX]` sufixo `[PREFIX]` prefixo.

        @param prefixo Texto antes do trecho a preencher.
        @param sufixo Texto depois do trecho a preencher.
        @return IDs do prompt; o modelo continua a partir do fim de `prefixo`.
        @llmdoc Igual a `encode_fim` do `mistral-common`, que não escreve `[MIDDLE]`. O caractere `☺` antes do sufixo
                também é de lá: ele ocupa dois tokens, descartados em seguida, e muda como o começo do sufixo é dividido.
        """
        ids_sufixo = self.encode("☺" + sufixo)[2:] if sufixo else []
        return [
            self.bos_token_id,
            self._especial_por_str.get("[SUFFIX]", ID_SUFIXO_TEKKEN),
            *ids_sufixo,
            self._especial_por_str.get("[PREFIX]", ID_PREFIXO_TEKKEN),
            *self.encode(prefixo),
        ]

    def formatar_chat_ids(
        self,
        mensagens: list[dict[str, Any]],
        *,
        sistema: str | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        prefixo_forcado: str = "",
        formato_resposta: dict[str, Any] | None = None,
        grades_midias: list[list[tuple[int, int]]] | None = None,
    ) -> list[int]:
        """Formata lista de mensagens de chat em IDs Tekken v15 prontos para o Mistral 5 Flash.

        @param mensagens Lista de dicionários com chaves `role`/`papel`, `content`/`conteudo`,
               `chamadas`/`tool_calls` e `id_chamada`/`tool_call_id`.
        @param sistema Prompt de sistema opcional vindo do campo `sistema` da requisição IPC.
        @param enable_thinking Quando True, habilita raciocínio (`reasoning_effort` padrão `'high'`);
               quando False, força `'none'` mesmo se `reasoning_effort` estiver presente.
        @param reasoning_effort Esforço explícito (`'none'`, `'low'`, `'medium'`, `'high'`, `'xhigh'`, `'max'` ou None).
        @param tools Lista opcional de definições de ferramentas no formato OpenAI.
        @param add_generation_prompt Quando True, encerra pronto para a resposta do assistente.
        @param prefixo_forcado Prefixo de resposta forçada (desliga raciocínio e injeta tokens de ferramenta/texto).
        @param formato_resposta Formato JSON pedido (`{"tipo", "esquema"}`), escrito em `[MODEL_SETTINGS]`, ou None.
        @param grades_midias Uma lista de grades `(linhas, colunas)` por mídia do pedido, na ordem das partes `image` e
               `pdf` das mensagens: uma grade por imagem ou por página. None num pedido só de texto.
        @return Lista de IDs Tekken v15 iniciada por `<s>`.
        @throws ValueError Se `reasoning_effort` ou `formato_resposta` for inválido, se houver mídia fora das mensagens do
                usuário e dos resultados de ferramenta, ou se as partes de mídia não casarem com `grades_midias`.
        @llmdoc O raciocínio das respostas anteriores (`raciocinio`) entra em todos os turnos, como no `mistral-common`.
                Suporta papéis em português (`sistema`, `usuario`, `assistente`, `ferramenta`), inglês
                (`system`, `developer`, `user`, `assistant`, `tool`) e o esquema IPC REDLINE (`chamadas`/`id_chamada`).
        """
        ids: list[int] = [self.bos_token_id]

        esforco_efetivo = normalizar_esforco_raciocinio(
            reasoning_effort,
            enable_thinking=enable_thinking,
            prefixo_forcado=prefixo_forcado,
        )

        sistema_partes: list[str] = []
        if sistema:
            sistema_partes.append(str(sistema))
        outras_msgs: list[dict[str, Any]] = []
        viu_nao_sistema = False
        fila_grades = deque(grades_midias or ())
        for msg in mensagens:
            papel = str(msg.get("role") or msg.get("papel") or "").strip().lower()
            conteudo = msg.get("content")
            if conteudo is None:
                conteudo = msg.get("conteudo")
            texto = self._extrair_texto(conteudo)
            if papel in ("system", "sistema", "developer") and not viu_nao_sistema:
                if texto:
                    sistema_partes.append(texto)
            else:
                viu_nao_sistema = True
                outras_msgs.append({"papel": papel, "texto": texto, "bruta": msg})
            if self._tem_midia(conteudo):
                if papel not in ("user", "usuario", "tool", "ferramenta"):
                    raise ValueError(f"Images are only accepted in user messages and tool results, not in {papel!r} messages")
                outras_msgs[-1]["ids"] = self._codificar_com_midias(
                    conteudo, fila_grades, do_usuario=papel in ("user", "usuario")
                )
        if fila_grades:
            raise ValueError("The request has more media items than image or pdf parts in its messages")

        id_sys = self._especial_por_str.get("[SYSTEM_PROMPT]", ID_SISTEMA_TEKKEN)
        id_fim_sys = self._especial_por_str.get("[/SYSTEM_PROMPT]", ID_FIM_SISTEMA_TEKKEN)
        if sistema_partes:
            ids.append(id_sys)
            ids.extend(self.encode("\n\n".join(sistema_partes), add_special_tokens=False))
            ids.append(id_fim_sys)

        # Ordem oficial `InstructTokenizerV15` (herda de V13): `[AVAILABLE_TOOLS]` seguido de
        # `[MODEL_SETTINGS]` (omitido quando `ModelSettings.none()`), serializados com `json.dumps`
        # padrão (`ensure_ascii=False`) imediatamente antes do primeiro `[INST]`.
        blocos_tools_settings: list[int] = []
        if tools:
            ferr_json = json.dumps(tools, ensure_ascii=False)
            blocos_tools_settings.append(self._especial_por_str.get("[AVAILABLE_TOOLS]", ID_FERRAMENTAS_TEKKEN))
            blocos_tools_settings.extend(self.encode(ferr_json, add_special_tokens=False))
            blocos_tools_settings.append(self._especial_por_str.get("[/AVAILABLE_TOOLS]", ID_FIM_FERRAMENTAS_TEKKEN))
        config_modelo: dict[str, Any] = {}  # chaves em ordem alfabética, como o oficial
        if formato_resposta is not None and not prefixo_forcado:  # a chamada forçada não segue o formato da resposta
            esquema = esquema_configuracao_modelo(formato_resposta)
            if "json_schema" in self.config_modelo_padrao:
                config_modelo["json_schema"] = esquema
                if enable_thinking is None and reasoning_effort is None:
                    esforco_efetivo = "high"  # padrão que o oficial escreve quando o pedido não diz o esforço
        if esforco_efetivo is not None:
            config_modelo["reasoning_effort"] = esforco_efetivo
        if config_modelo:
            config_json = json.dumps(config_modelo, ensure_ascii=False)
            blocos_tools_settings.append(self._especial_por_str.get("[MODEL_SETTINGS]", ID_CONFIG_MODELO_TEKKEN))
            blocos_tools_settings.extend(self.encode(config_json, add_special_tokens=False))
            blocos_tools_settings.append(self._especial_por_str.get("[/MODEL_SETTINGS]", ID_FIM_CONFIG_MODELO_TEKKEN))

        id_inst = self._especial_por_str.get("[INST]", ID_INST_TEKKEN)
        id_fim_inst = self._especial_por_str.get("[/INST]", ID_FIM_INST_TEKKEN)
        id_tool_res = self._especial_por_str.get("[TOOL_RESULTS]", ID_RESULTADO_FERR_TEKKEN)
        id_fim_tool_res = self._especial_por_str.get("[/TOOL_RESULTS]", ID_FIM_RESULTADO_FERR_TEKKEN)
        id_tool_calls = self.id_tool_calls
        id_args = self.id_args

        emitiu_tools_settings = False
        tem_usuario = any(item["papel"] in ("user", "usuario") for item in outras_msgs)
        if not tem_usuario and blocos_tools_settings:
            ids.extend(blocos_tools_settings)
            emitiu_tools_settings = True

        for item in outras_msgs:
            papel = item["papel"]
            texto = item["texto"]
            bruta = item["bruta"]
            if papel in ("system", "sistema", "developer"):
                # A5: preserva mensagens system/developer tardias na posição cronológica sem invalidar o prefixo Radix.
                if texto:
                    ids.append(id_sys)
                    ids.extend(self.encode(texto, add_special_tokens=False))
                    ids.append(id_fim_sys)
            elif papel in ("user", "usuario"):
                if not emitiu_tools_settings and blocos_tools_settings:
                    ids.extend(blocos_tools_settings)
                    emitiu_tools_settings = True
                ids.append(id_inst)
                if "ids" in item:
                    ids.extend(item["ids"])
                elif texto:
                    ids.extend(self.encode(texto, add_special_tokens=False))
                ids.append(id_fim_inst)
            elif papel in ("assistant", "assistente"):
                raciocinio = str(bruta.get("reasoning_content") or bruta.get("raciocinio") or "")
                if raciocinio:
                    ids.append(self.id_pensar_abre)
                    ids.extend(self.encode(raciocinio, add_special_tokens=False))
                    ids.append(self.id_pensar_fecha)
                if texto:
                    ids.extend(self.encode(texto, add_special_tokens=False))
                chamadas = bruta.get("chamadas") or bruta.get("tool_calls") or []
                for ch in chamadas:
                    if not isinstance(ch, dict):
                        continue
                    fn = ch.get("function") if isinstance(ch.get("function"), dict) else None
                    nome = str((fn or {}).get("name") or ch.get("nome") or ch.get("name") or "")
                    if fn is not None and "arguments" in fn:
                        args_raw = fn.get("arguments")
                    elif "argumentos" in ch:
                        args_raw = ch.get("argumentos")
                    else:
                        args_raw = ch.get("arguments")
                    if isinstance(args_raw, str):
                        try:
                            args_str = json.dumps(json.loads(args_raw), ensure_ascii=False)
                        except (ValueError, TypeError):
                            args_str = args_raw
                    else:
                        args_str = json.dumps(args_raw if args_raw is not None else {}, ensure_ascii=False)
                    # Protocolo oficial `InstructTokenizerV13`/`V15`: sem `[CALL_ID]` em `[TOOL_CALLS]`.
                    ids.append(id_tool_calls)
                    ids.extend(self.encode(nome, add_special_tokens=False))
                    ids.append(id_args)
                    ids.extend(self.encode(args_str, add_special_tokens=False))
                ids.append(self.eos_token_id)
            elif papel in ("tool", "ferramenta"):
                # Protocolo oficial `InstructTokenizerV13`/`V15`: sem `[CALL_ID]` nem `[TOOL_CONTENT]`.
                ids.append(id_tool_res)
                if "ids" in item:
                    ids.extend(item["ids"])
                elif texto:
                    ids.extend(self.encode(texto, add_special_tokens=False))
                ids.append(id_fim_tool_res)

        if add_generation_prompt:
            if prefixo_forcado:
                ids.extend(self.codificar_prefixo_forcado(prefixo_forcado))
            elif esforco_efetivo is None and (enable_thinking is False or reasoning_effort is not None):
                # Mistral 5 Flash é always-reasoning (default High quando sem [MODEL_SETTINGS]):
                # para qualquer desligamento explícito (`enable_thinking=False` ou `reasoning_effort`
                # normalizado para `None`, ex.: "none"/"off"/"false"/"0"/""), anexar [THINK][/THINK]
                # vazio após [/INST] força 0 tokens de pensamento sem quebrar [TOOL_CALLS] nem invalidar o Radix.
                ids.append(self.id_pensar_abre)
                ids.append(self.id_pensar_fecha)
        return ids

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        sistema: str | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        prefixo_forcado: str = "",
        **_kwargs: Any,
    ) -> list[int] | str:
        """Interface compatível com `apply_chat_template` usada pelos adaptadores do REDLINE.

        @param messages Lista de mensagens de conversa.
        @param tokenize Quando True, devolve `list[int]`; quando False, devolve string decodificada.
        @param add_generation_prompt Quando True, prepara o prompt para geração do assistente.
        @param sistema Prompt de sistema opcional.
        @param enable_thinking Liga/desliga o modo de raciocínio (`False` vence `reasoning_effort`).
        @param reasoning_effort Esforço de raciocínio explícito (`none`, `low`, `medium`, `high`, `xhigh`, `max`).
        @param tools Ferramentas opcionais.
        @param prefixo_forcado Prefixo opcional de saída forçada.
        @return Lista de IDs (`tokenize=True`) ou texto formatado (`tokenize=False`).
        @llmdoc Garante paridade de assinatura com o `PreTrainedTokenizerFast` usado nos modelos Qwen.
        """
        ids = self.formatar_chat_ids(
            messages,
            sistema=sistema,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            prefixo_forcado=prefixo_forcado,
        )
        if tokenize:
            return ids
        return self.decode(ids, skip_special_tokens=False)

    @staticmethod
    def _tem_midia(conteudo: Any) -> bool:
        """Diz se o conteúdo de uma mensagem tem parte de mídia.

        @param conteudo Texto ou lista de partes.
        @return True quando há parte `image`, `pdf` ou `video`.
        """
        return isinstance(conteudo, list) and any(
            isinstance(p, dict) and p.get("type") in ("image", "pdf", "video") for p in conteudo
        )

    def _codificar_com_midias(
        self, partes: list[Any], fila_grades: deque[list[tuple[int, int]]], *, do_usuario: bool
    ) -> list[int]:
        """Codifica uma mensagem com texto e imagens na sequência oficial do `mistral-common`.

        @param partes Partes `{"type": "text", "text"}`, `{"type": "image"}` e `{"type": "pdf"}`.
        @param fila_grades Grades das mídias do pedido; as desta mensagem saem da fila.
        @param do_usuario True na mensagem do usuário, False no resultado de ferramenta.
        @return IDs do conteúdo, sem os delimitadores da mensagem.
        @throws ValueError Se a parte for vídeo ou não houver mídia para ela.
        @llmdoc Textos vizinhos são juntados antes de codificar. Como no oficial (`_maybe_put_image_first`), numa mensagem do
                usuário só com textos e uma imagem no fim, a imagem vai para o começo. Nos outros casos cada imagem fica
                onde aparece.
        """
        trechos: list[tuple[str, list[int]]] = []
        textos: list[str] = []

        def fechar_texto() -> None:
            if any(textos):
                trechos.append(("text", self.encode("".join(textos))))
            textos.clear()

        for parte in partes:
            tipo = parte.get("type") if isinstance(parte, dict) else "text"
            if tipo not in ("image", "pdf", "video"):
                textos.append(self._extrair_texto([parte]))
                continue
            if tipo == "video":
                raise ValueError("Mistral5-Flash-422B does not support video input")
            if not fila_grades:
                raise ValueError("A message has an image or pdf part without the matching media item")
            fechar_texto()
            trechos.append((tipo, [t for grade in fila_grades.popleft() for t in tokens_imagem_mistral(*grade)]))
        fechar_texto()
        if do_usuario and [tipo for tipo, _ in trechos] == ["text", "image"]:
            trechos.reverse()
        return [t for _, ids in trechos for t in ids]

    @staticmethod
    def _extrair_texto(conteudo: Any) -> str:
        """Extrai texto plano de campos de conteúdo em string ou lista multimodal.

        @param conteudo String, lista de blocos `{type: 'text', text: ...}` ou None.
        @return Texto concatenado.
        @llmdoc Suporta payloads OpenAI/Anthropic com blocos de texto estruturados.
        """
        if conteudo is None:
            return ""
        if isinstance(conteudo, str):
            return conteudo
        if isinstance(conteudo, list):
            partes: list[str] = []
            for bl in conteudo:
                if isinstance(bl, str):
                    partes.append(bl)
                elif isinstance(bl, dict) and bl.get("type") == "text":
                    partes.append(str(bl.get("text") or ""))
            return "".join(partes)
        return str(conteudo)
