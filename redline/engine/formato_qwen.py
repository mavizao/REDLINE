"""Codificação da conversa em tokens para o Qwen4-35B-A3B e o Qwen3.8-Flash-Next, igual à referência oficial de cada um.

Responsabilidades:
- Traduzir as mensagens do worker (`papel`, `conteudo`, `chamadas`, `id_chamada`, `raciocinio`) ou do contrato HTTP
  (`role`, `content`, `tool_calls`, `tool_call_id`, `thinking`) para uma forma única e casar cada parte de mídia com `midias`.
- Qwen4 (`CodificadorQwen4`): montar os mesmos trechos de `encoding_qwen4.py`, cada um tokenizado sozinho sobre
  `tiktoken.model`, com tokens de controle só no que o protocolo escreve.
- Flash-Next (`CodificadorFlashNext`): executar o `chat_template.jinja` do checkpoint e tokenizar com o `tokenizer.json`
  dele; marcador de controle escrito pelo usuário vira texto comum, sem mudar nenhum caractere.
- Servir à geração (motores) e à contagem (adaptador HTTP) pelo mesmo código, sem importar torch nem transformers.

@package redline.engine
@llmdoc Um trecho já tokenizado volta de um cache LRU por conteúdo, então o custo de um turno novo é só o do texto novo.
"""

from __future__ import annotations

import array
import hashlib
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

from redline.engine.tokenizacao import aceita_partes, codificar_em_partes

_MARCADOR_VISAO_IMAGEM = "<|vision_start|><|image_pad|><|vision_end|>"
_MARCADOR_VISAO_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
_ABRE_CHAMADA = "<tool_call>\n"
_TOKENS_ESPECIAIS_CONTROLE_BASE: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
)
"""Tokens `248044..248076`, os mesmos nos dois modelos, na ordem dos ids."""
_VOCABULARIO_QWEN = 248320

_MAPA_PAPEL = {
    "usuario": "user",
    "assistente": "assistant",
    "sistema": "system",
    "ferramenta": "tool",
    "user": "user",
    "assistant": "assistant",
    "system": "system",
    "developer": "system",
    "tool": "tool",
}
_TIPOS_PARTE_IMAGEM = ("image", "image_url", "input_image", "pdf", "document")
_TIPOS_PARTE_VIDEO = ("video", "video_url")

_CACHE_SEG_TOK_SEPARADOR = "<|im_start|>"
_CACHE_SEG_TOK_MAX_ENTRADAS = 4096
_CACHE_SEG_TOK_MAX_TOKENS = 2_000_000
_CACHE_SEG_TOK_MIN_CARACTERES = 256


class ErroFormatoConversa(ValueError):
    """Conversa ou opção de template que o formato oficial do modelo recusa.

    @llmdoc `pedido_invalido` e `evento` são lidos por `worker_daemon.py`, que responde erro do cliente (HTTP 400) em vez de
            falha do motor.
    """

    pedido_invalido = True

    def evento(self) -> dict[str, Any]:
        """@return Evento `erro` do protocolo do worker, com a mensagem limpa."""
        return {"tipo": "erro", "mensagem": str(self), "pedido_invalido": True}


# =================================================================================================
# MENSAGENS: FORMA ÚNICA PARA OS DOIS MODELOS
# =================================================================================================


def _fila_marcadores_midias(midias: list[dict[str, Any]] | None) -> list[str]:
    """Deriva a sequência ordenada de tipos visuais (`image`/`video`) dos itens reais em `midias`.

    @param midias Lista opcional de mídias validadas (`imagem`/`pdf`/`video`).
    @return Fila ordenada de `"image"` e `"video"`.
    @llmdoc Um PDF ocupa um só marcador de imagem; `prefill.py` o expande em uma imagem por página. Tipo desconhecido fica
            fora da fila, e `preparar_entrada_multimodal` o recusa com a mensagem própria.
    """
    fila: list[str] = []
    for item in midias or ():
        tipo = str(item.get("tipo") or "").strip().lower() if isinstance(item, dict) else ""
        if tipo in ("imagem", "image", "pdf"):
            fila.append("image")
        elif tipo == "video":
            fila.append("video")
    return fila


def _tipo_visual_da_parte(parte: dict[str, Any]) -> str | None:
    """Diz se uma parte de conteúdo é imagem ou vídeo.

    @param parte Parte `{"type": ...}` do worker ou `{"type": "media", "media": objeto com `tipo`}` do contrato HTTP.
    @return `"image"`, `"video"` ou None quando a parte não é visual.
    """
    tipo = str(parte.get("type") or "").strip().lower()
    if tipo == "media":
        tipo = str(getattr(parte.get("media"), "tipo", "")).strip().lower()
    if tipo in _TIPOS_PARTE_IMAGEM:
        return "image"
    return "video" if tipo in _TIPOS_PARTE_VIDEO else None


def _partes_conteudo(bruto: Any, papel: str, fila: list[str]) -> list[dict[str, Any]]:
    """Converte o conteúdo de uma mensagem em partes `text`, `image` e `video`, consumindo a fila de mídias.

    @param bruto Valor de `conteudo`/`content` (texto, lista de partes ou None).
    @param papel Papel já normalizado.
    @param fila Fila mutável dos tipos visuais ainda não colocados, na ordem de `midias`.
    @return Lista de partes; o texto fica exatamente como veio.
    @throws ErroFormatoConversa Parte de tipo desconhecido, ou mídia fora de `user`/`tool` ou sem item em `midias`.
    @llmdoc Num texto solto (`str`) o marcador visual só vale enquanto houver mídia daquele tipo na vez; em partes, o
            texto nunca consome a fila.
    """
    if bruto is None:
        return []
    aceita_midia = papel in ("user", "tool")
    partes: list[dict[str, Any]] = []
    if isinstance(bruto, list):
        for parte in bruto:
            if isinstance(parte, str):
                partes.append({"type": "text", "text": parte})
                continue
            tipo = parte.get("type") if isinstance(parte, dict) else None
            if tipo in ("text", "refusal"):
                partes.append({"type": "text", "text": str(parte.get(tipo) or "")})
                continue
            visual = _tipo_visual_da_parte(parte) if isinstance(parte, dict) else None
            if visual is None:
                raise ErroFormatoConversa(f"unsupported content part type: {tipo!r}")
            if not aceita_midia:
                raise ErroFormatoConversa(f"{papel} messages cannot contain images or videos")
            if not fila or fila[0] != visual:
                raise ErroFormatoConversa(f"{visual} content part does not match the media sent with the request")
            partes.append({"type": fila.pop(0)})
        return partes

    texto = bruto if isinstance(bruto, str) else json.dumps(bruto, ensure_ascii=False)
    pos = 0
    while aceita_midia and fila:
        marcador = _MARCADOR_VISAO_IMAGEM if fila[0] == "image" else _MARCADOR_VISAO_VIDEO
        idx = texto.find(marcador, pos)
        if idx < 0:
            break
        if idx > pos:
            partes.append({"type": "text", "text": texto[pos:idx]})
        partes.append({"type": fila.pop(0)})
        pos = idx + len(marcador)
    if pos < len(texto):
        partes.append({"type": "text", "text": texto[pos:]})
    return partes


def _argumentos_da_chamada(argumentos: Any) -> dict[str, Any]:
    """Lê os argumentos de uma chamada do histórico como objeto.

    @param argumentos Objeto, texto JSON de um objeto, texto vazio ou None.
    @return Dicionário na ordem em que os argumentos vieram.
    @throws ErroFormatoConversa Se não for um objeto JSON.
    """
    if isinstance(argumentos, str) and argumentos.strip():
        try:
            argumentos = json.loads(argumentos)
        except json.JSONDecodeError as erro:
            raise ErroFormatoConversa(f"tool call arguments are not valid JSON: {erro}") from erro
    if argumentos is None or argumentos == "":
        return {}
    if not isinstance(argumentos, dict):
        raise ErroFormatoConversa("tool call arguments must be a JSON object")
    return argumentos


def _normalizar_mensagens(
    mensagens: list[dict[str, Any]], sistema: str, midias: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Traduz as mensagens do worker ou do contrato HTTP para a forma OpenAI com conteúdo em partes.

    @param mensagens Mensagens em ordem cronológica.
    @param sistema Prompt de sistema; quando não vazio, vira a primeira mensagem.
    @param midias Mídias reais do pedido, na ordem das mensagens.
    @return Lista de `{"role", "content": [partes], "reasoning_content"?, "tool_calls"?, "tool_call_id"?}`.
    @throws ErroFormatoConversa Papel desconhecido, raciocínio que não é texto, ou mídia sem lugar na conversa.
    @llmdoc Não altera a entrada. `raciocinio` só existe em mensagem do assistente.
    """
    fila = _fila_marcadores_midias(midias)
    saida: list[dict[str, Any]] = []
    if sistema:
        saida.append({"role": "system", "content": [{"type": "text", "text": sistema}]})
    for m in mensagens:
        papel_bruto = m.get("papel") or m.get("role") or "user"
        papel = _MAPA_PAPEL.get(str(papel_bruto))
        if papel is None:
            raise ErroFormatoConversa(f"unsupported message role: {papel_bruto!r}")
        item: dict[str, Any] = {
            "role": papel,
            "content": _partes_conteudo(m["conteudo"] if "conteudo" in m else m.get("content"), papel, fila),
        }
        if papel == "assistant":
            raciocinio = next(
                (m[c] for c in ("raciocinio", "thinking", "reasoning_content") if m.get(c) is not None), None
            )
            if raciocinio is not None:
                if not isinstance(raciocinio, str):
                    raise ErroFormatoConversa("assistant thinking must be a string")
                item["reasoning_content"] = raciocinio
        chamadas = m.get("chamadas") or m.get("tool_calls")
        if chamadas:
            item["tool_calls"] = []
            for c in chamadas:
                funcao = c["function"] if isinstance(c.get("function"), dict) else c
                item["tool_calls"].append(
                    {
                        "id": c.get("id"),
                        "type": "function",
                        "function": {
                            "name": str(funcao["nome"] if "nome" in funcao else funcao["name"]),
                            "arguments": _argumentos_da_chamada(
                                funcao["argumentos"] if "argumentos" in funcao else funcao.get("arguments")
                            ),
                        },
                    }
                )
        if papel == "tool":
            id_chamada = m["id_chamada"] if "id_chamada" in m else m.get("tool_call_id")
            if id_chamada is not None:
                item["tool_call_id"] = id_chamada
        saida.append(item)
    if fila:
        raise ErroFormatoConversa(f"{len(fila)} media item(s) have no matching content part in the messages")
    return saida


def _opcao_booleana(variaveis: dict[str, Any], nome: str) -> bool | None:
    """Lê uma opção booleana do template.

    @param variaveis `variaveis_template` do pedido.
    @param nome Nome da opção.
    @return Valor, ou None quando ausente ou nula.
    @throws ErroFormatoConversa Se o valor não for booleano.
    """
    valor = variaveis.get(nome)
    if valor is not None and not isinstance(valor, bool):
        raise ErroFormatoConversa(f"{nome} must be true or false, got {valor!r}")
    return valor


# =================================================================================================
# CACHE DE TRECHOS TOKENIZADOS
# =================================================================================================


class _CacheIdsTrechos:
    """Cache LRU, seguro entre threads, dos ids de cada trecho de texto já tokenizado.

    @llmdoc A chave é o BLAKE2b do texto, então nenhum texto fica retido; os ids ficam em `array('I')` (4 bytes por token,
            no máximo cerca de 8 MiB).
    """

    def __init__(self) -> None:
        self._trava = threading.Lock()
        self._cache: OrderedDict[tuple[bytes, int, bool], array.array] = OrderedDict()
        self._total_tokens: int = 0

    def obter(self, texto: str, gerar: Callable[[], list[int]], *, literal: bool = False) -> Iterable[int]:
        """Devolve os ids de `texto`, tokenizando só na primeira vez.

        @param texto Trecho a tokenizar.
        @param gerar Função que tokeniza o trecho.
        @param literal True quando `texto` traz a sentinela de texto literal; separa a chave da de um texto igual do usuário.
        @return Sequência de ids.
        """
        chave = (hashlib.blake2b(texto.encode("utf-8", "surrogatepass"), digest_size=24).digest(), len(texto), literal)
        with self._trava:
            guardado = self._cache.get(chave)
            if guardado is not None:
                self._cache.move_to_end(chave)
                return guardado
        ids = gerar()
        if ids and len(ids) <= (_CACHE_SEG_TOK_MAX_TOKENS // 4):
            try:
                novo = array.array("I", ids)
            except OverflowError:
                return ids
            with self._trava:
                if chave not in self._cache:
                    self._cache[chave] = novo
                    self._total_tokens += len(novo)
                while len(self._cache) > _CACHE_SEG_TOK_MAX_ENTRADAS or self._total_tokens > _CACHE_SEG_TOK_MAX_TOKENS:
                    _, removido = self._cache.popitem(last=False)
                    self._total_tokens -= len(removido)
        return ids


class _CacheTokenizacaoSegmentosImStart(_CacheIdsTrechos):
    """Tokeniza um prompt renderizado por template, com cache por mensagem (`<|im_start|>`).

    @llmdoc `<|im_start|>` é um `AddedToken` literal (`lstrip`, `rstrip`, `single_word` e `normalized` falsos), barreira
            incondicional do pré-tokenizador: cada mensagem é independente das demais. Um autoteste único confirma isso
            antes de ligar o cache.
    """

    def __init__(self, tokenizador: Any) -> None:
        super().__init__()
        self._ativo: bool = self._verificar_seguranca(tokenizador)

    @staticmethod
    def _verificar_seguranca(tokenizador: Any) -> bool:
        try:
            vocab = tokenizador.get_vocab() if hasattr(tokenizador, "get_vocab") else None
            if not isinstance(vocab, dict):
                return False
            tid = vocab.get(_CACHE_SEG_TOK_SEPARADOR)
            if tid is None:
                return False
            added = getattr(tokenizador, "added_tokens_decoder", None)
            if not isinstance(added, dict):
                return False
            at = added.get(tid)
            if at is None:
                return False
            if (
                str(getattr(at, "content", "")) != _CACHE_SEG_TOK_SEPARADOR
                or bool(getattr(at, "lstrip", False))
                or bool(getattr(at, "rstrip", False))
                or bool(getattr(at, "single_word", False))
                or bool(getattr(at, "normalized", False))
            ):
                return False
            # Autoteste único (< 0,2 ms) comprovando aditividade bit-exata na fronteira <|im_start|>.
            p0 = "abc \n"
            p1 = f"{_CACHE_SEG_TOK_SEPARADOR}user\nhello world!<|im_end|>\n"
            p2 = f"{_CACHE_SEG_TOK_SEPARADOR}assistant\n"
            inteiro = list(tokenizador.encode(p0 + p1 + p2, add_special_tokens=False))
            partes = (
                list(tokenizador.encode(p0, add_special_tokens=False))
                + list(tokenizador.encode(p1, add_special_tokens=False))
                + list(tokenizador.encode(p2, add_special_tokens=False))
            )
            return inteiro == partes
        except Exception:
            return False

    def codificar(self, tokenizador: Any, texto: str, sentinela: str = "") -> list[int]:
        """Codifica o prompt renderizado, com cache por mensagem quando seguro e vantajoso.

        @param tokenizador Tokenizador com `.encode(..., add_special_tokens=False)`.
        @param texto Texto devolvido por `apply_chat_template`.
        @param sentinela Caractere que `_formatar_prompt_ids_sanitizado` pôs depois de cada `<` vindo do pedido; vazio quando
               nenhum marcador de controle aparece no texto do pedido.
        @return Lista de ids, igual a `tokenizador.encode(texto)` quando não há sentinela.
        @llmdoc Em textos curtos (menos de 1024 caracteres) ou com até uma mensagem, tokeniza direto.
        """
        if not self._ativo or len(texto) < 1024 or texto.count(_CACHE_SEG_TOK_SEPARADOR) < 2:
            return list(_codificar_trecho(tokenizador, texto, sentinela))
        saida: list[int] = []
        for idx, parte in enumerate(texto.split(_CACHE_SEG_TOK_SEPARADOR)):
            seg = parte if idx == 0 else (_CACHE_SEG_TOK_SEPARADOR + parte)
            if not seg:
                continue
            literal = False
            if sentinela and sentinela in seg:
                limpo = seg.replace(sentinela, "")
                controle = _regex_tokens(_coletar_tokens_controle(tokenizador))
                literal = len(controle.findall(limpo)) != len(controle.findall(seg))
                seg = seg if literal else limpo
            saida.extend(
                self.obter(
                    seg,
                    lambda s=seg, lit=literal: _codificar_trecho(tokenizador, s, sentinela if lit else ""),
                    literal=literal,
                )
            )
        return saida


def _obter_cache_seg_tokenizador(tokenizador: Any) -> _CacheTokenizacaoSegmentosImStart | None:
    """Obtém ou inicializa o `_CacheTokenizacaoSegmentosImStart` anexado à instância do tokenizador.

    @param tokenizador Instância do tokenizador.
    @return Cache pronto ou `None` se o objeto não permitir atributos.
    """
    cache = getattr(tokenizador, "_redline_cache_seg_im_start", None)
    if cache is not None:
        return cache
    cache = _CacheTokenizacaoSegmentosImStart(tokenizador)
    try:
        setattr(tokenizador, "_redline_cache_seg_im_start", cache)
    except AttributeError:
        return None
    return cache


# =================================================================================================
# QWEN3.8-FLASH-NEXT: TEMPLATE OFICIAL EM JINJA
# =================================================================================================


def _coletar_tokens_controle(tokenizador: Any) -> tuple[str, ...]:
    """Coleta os tokens que o tokenizador reconhece inteiros dentro de um texto.

    @param tokenizador Tokenizador do modelo.
    @return Tupla sem repetição, do mais longo para o mais curto.
    @llmdoc Une a lista oficial dos dois modelos aos tokens acrescentados que o próprio tokenizador declarar.
    """
    conjunto: set[str] = set(_TOKENS_ESPECIAIS_CONTROLE_BASE)
    acrescentados = getattr(tokenizador, "added_tokens_decoder", None)
    if isinstance(acrescentados, dict):
        conjunto.update(str(getattr(tok, "content", tok)) for tok in acrescentados.values())
    return tuple(sorted(conjunto, key=lambda tok: (-len(tok), tok)))


@lru_cache(maxsize=8)
def _regex_tokens(tokens: tuple[str, ...]) -> re.Pattern[str]:
    """Compila a expressão que acha qualquer um dos tokens.

    @param tokens Tokens, do mais longo para o mais curto.
    @return Expressão com o token inteiro no grupo 1.
    """
    return re.compile("(" + "|".join(map(re.escape, tokens)) + ")")


def _codificar_trecho(tokenizador: Any, texto: str, sentinela: str) -> list[int]:
    """Tokeniza um trecho renderizado; o que traz a sentinela vira texto comum.

    @param tokenizador Tokenizador com `encode` e, quando há sentinela, `codificar_literal`.
    @param texto Trecho do prompt renderizado.
    @param sentinela Caractere que marca cada `<` vindo do pedido, ou vazio.
    @return Lista de ids.
    @llmdoc Entre dois tokens de controle do template o texto é tokenizado de uma vez, como faz o tokenizador oficial; a
            única diferença é que ali nenhum marcador é reconhecido.
    """
    if not sentinela or sentinela not in texto:
        return tokenizador.encode(texto, add_special_tokens=False)
    ids: list[int] = []
    for idx, pedaco in enumerate(_regex_tokens(_coletar_tokens_controle(tokenizador)).split(texto)):
        if not pedaco:
            continue
        if idx % 2 or sentinela not in pedaco:
            ids.extend(tokenizador.encode(pedaco, add_special_tokens=False))
        else:
            ids.extend(tokenizador.codificar_literal(pedaco.replace(sentinela, "")))
    return ids


def _textos_de(valor: Any) -> Iterator[str]:
    """Percorre todos os textos de uma estrutura, inclusive as chaves dos dicionários.

    @param valor Texto, dicionário, lista ou escalar.
    @return Iterador de textos.
    """
    if isinstance(valor, str):
        yield valor
    elif isinstance(valor, dict):
        for chave, item in valor.items():
            yield from _textos_de(chave)
            yield from _textos_de(item)
    elif isinstance(valor, (list, tuple)):
        for item in valor:
            yield from _textos_de(item)


def _marcar_estrutura(valor: Any, sentinela: str) -> Any:
    """Copia uma estrutura pondo a sentinela depois de cada `<` dos textos e das chaves.

    @param valor Texto, dicionário, lista ou escalar.
    @param sentinela Caractere que não aparece em nenhum texto do pedido.
    @return Cópia marcada; a entrada não muda.
    """
    if isinstance(valor, str):
        return valor.replace("<", "<" + sentinela)
    if isinstance(valor, dict):
        return {_marcar_estrutura(k, sentinela): _marcar_estrutura(v, sentinela) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_marcar_estrutura(item, sentinela) for item in valor]
    return valor


def _sentinela_para(textos: list[str], tokens_controle: tuple[str, ...]) -> str:
    """Escolhe a sentinela de texto literal, ou diz que ela não é necessária.

    @param textos Todos os textos que vieram do pedido.
    @param tokens_controle Tokens que o tokenizador reconhece.
    @return Texto vazio quando nenhum marcador pode surgir do pedido; senão um não caractere Unicode ausente dos textos.
    @throws ErroFormatoConversa Se o pedido usa todos os 32 não caracteres candidatos.
    @llmdoc `<|im_end|` no fim de um nome também conta, porque o template escreve `>` logo depois do nome.
    """
    regex = _regex_tokens(tokens_controle)
    if not any("<" in t and (regex.search(t) or (t + ">").endswith(tokens_controle)) for t in textos):
        return ""
    for codigo in range(0xFDD0, 0xFDF0):
        candidato = chr(codigo)
        if not any(candidato in t for t in textos):
            return candidato
    raise ErroFormatoConversa("message text uses every Unicode noncharacter reserved for control-token escaping")


def _chat_com_system_tardio_em_user(chat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Converte mensagens `system` em índice `> 0` para `user` envolto em `<system-reminder>` sem mutar `chat`.

    @param chat Lista de mensagens ChatML prontas para `apply_chat_template`.
    @return Nova lista onde apenas entradas com índice `> 0` e `role == 'system'` viram `role == 'user'` com
            `<system-reminder>\\n...\\n</system-reminder>`.
    @llmdoc O template do `Qwen3.8-Flash-Next` recusa `system` fora da posição 0 e não define outro lugar para ela; esta
            forma preserva a ordem cronológica e o prefixo do cache KV sem alterar o bloco `system` inicial.
    """
    saida: list[dict[str, Any]] = []
    for idx, item in enumerate(chat):
        if idx > 0 and item.get("role") == "system":
            conteudo = str(item.get("content") or "")
            novo_item = dict(item)
            novo_item["role"] = "user"
            novo_item["content"] = f"<system-reminder>\n{conteudo}\n</system-reminder>"
            saida.append(novo_item)
        else:
            saida.append(item)
    return saida


def _template_suporta_system_tardio(tokenizador: Any) -> bool:
    """Sonda uma única vez (e memoriza no tokenizador) se `apply_chat_template` aceita `system` em índice `> 0`.

    @param tokenizador Tokenizador do motor com `apply_chat_template`.
    @return True quando o template renderiza `role='system'` após mensagens de conversa; False quando recusa
            (ex.: `Qwen3.8-Flash-Next`).
    @llmdoc Usa sonda determinística mínima (2 vs 5 mensagens curtas, < 0,2 ms uma única vez por instância), sem depender do
            texto da exceção de um pedido real. Se nem a sonda base renderizar, retorna True sem memorizar para que a
            chamada real falhe alto com a exceção original.
    """
    cache = getattr(tokenizador, "_redline_suporta_system_tardio", None)
    if isinstance(cache, bool):
        return cache
    sonda_base = [
        {"role": "system", "content": "s0"},
        {"role": "user", "content": "u1"},
    ]
    sonda_tardia = [
        {"role": "system", "content": "s0"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "s2"},
        {"role": "user", "content": "u2"},
    ]
    try:
        tokenizador.apply_chat_template(sonda_base, tokenize=False, add_generation_prompt=True)
    except Exception:
        return True
    try:
        tokenizador.apply_chat_template(sonda_tardia, tokenize=False, add_generation_prompt=True)
        suporta = True
    except Exception:
        suporta = False
    try:
        setattr(tokenizador, "_redline_suporta_system_tardio", suporta)
    except Exception:
        pass
    return suporta


def _conteudo_para_template(partes: list[dict[str, Any]]) -> Any:
    """Junta as partes de texto vizinhas para o template em jinja.

    @param partes Partes `text`, `image` e `video`.
    @return Texto único quando não há mídia; senão lista de partes, com os textos vizinhos unidos.
    @llmdoc O template concatena as partes, então unir antes não muda o prompt e impede que dois textos formem, na emenda,
            um marcador que nenhum deles tem.
    """
    if not any(p["type"] != "text" for p in partes):
        return "".join(p["text"] for p in partes)
    saida: list[dict[str, Any]] = []
    for parte in partes:
        if parte["type"] == "text" and saida and saida[-1]["type"] == "text":
            saida[-1] = {"type": "text", "text": saida[-1]["text"] + parte["text"]}
        else:
            saida.append(parte)
    return saida


def _formatar_prompt_ids_sanitizado(
    tokenizador: Any,
    mensagens: list[dict[str, Any]],
    *,
    sistema: str = "",
    ferramentas: list[Any] | None = None,
    variaveis_template: dict[str, Any] | None = None,
    prefixo_forcado: str = "",
    midias: list[dict[str, Any]] | None = None,
) -> list[int]:
    """Renderiza a conversa pelo `chat_template` do checkpoint e devolve os ids do prompt.

    @param tokenizador Objeto com `apply_chat_template`, `encode` e `codificar_literal` (`CodificadorFlashNext`).
    @param mensagens Lista de mensagens `{papel, conteudo, ...}` do contrato HTTP/IPC.
    @param sistema Prompt de sistema opcional.
    @param ferramentas Lista opcional de definições de ferramentas.
    @param variaveis_template `enable_thinking`, `reasoning_effort`, `preserve_thinking` e `add_vision_id`.
    @param prefixo_forcado Início da resposta imposto pelo servidor (`<tool_call>\\n...`), que desliga o raciocínio.
    @param midias Lista opcional de mídias reais, na ordem das partes visuais das mensagens.
    @return Lista de ids inteiros prontos para prefill.
    @throws ErroFormatoConversa Conversa ou opção que o template recusa.
    @llmdoc O texto do pedido nunca vira token de controle e chega ao modelo sem nenhum caractere a mais: quando ele traz um
            marcador, cada `<` do pedido recebe uma sentinela que sai antes da tokenização. Sem marcador, o caminho é o
            oficial, sem custo extra. Sem `enable_thinking` nem `reasoning_effort`, o raciocínio fica desligado (convenção do
            worker). Uma mensagem `system` tardia recusada pelo template vai como `<system-reminder>` em `user`.
    """
    chat: list[dict[str, Any]] = [
        dict(item, content=_conteudo_para_template(item["content"]))
        for item in _normalizar_mensagens(mensagens, sistema, midias)
    ]
    abre_chamada = _ABRE_CHAMADA if prefixo_forcado.startswith(_ABRE_CHAMADA) else ""
    resto_prefixo = prefixo_forcado[len(abre_chamada) :]

    sentinela = _sentinela_para(
        [t for item in chat for chave in item if chave != "role" for t in _textos_de(item[chave])]
        + list(_textos_de(ferramentas))
        + [resto_prefixo],
        _coletar_tokens_controle(tokenizador),
    )
    if sentinela:
        chat = [
            {k: v if k == "role" else _marcar_estrutura(v, sentinela) for k, v in item.items()} for item in chat
        ]
        ferramentas = _marcar_estrutura(ferramentas, sentinela)
        resto_prefixo = _marcar_estrutura(resto_prefixo, sentinela)

    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    variaveis = variaveis_template or {}
    pensar = _opcao_booleana(variaveis, "enable_thinking")
    esforco = variaveis.get("reasoning_effort")
    if pensar is None:
        pensar = "reasoning_effort" in variaveis
    kwargs["enable_thinking"] = pensar and not prefixo_forcado
    if kwargs["enable_thinking"] and esforco is not None:
        kwargs["reasoning_effort"] = str(esforco)
    for nome in ("preserve_thinking", "add_vision_id"):
        valor = _opcao_booleana(variaveis, nome)
        if valor is not None:
            kwargs[nome] = valor
    if ferramentas:
        kwargs["tools"] = ferramentas

    tem_system_tardio = any(item["role"] == "system" for item in chat[1:])
    if tem_system_tardio and not _template_suporta_system_tardio(tokenizador):
        if not any(item["role"] == "user" for item in chat):
            raise ErroFormatoConversa(
                "No user query found in messages (late system message cannot substitute a user turn)."
            )
        chat = _chat_com_system_tardio_em_user(chat)
    texto = tokenizador.apply_chat_template(chat, **kwargs) + abre_chamada + resto_prefixo

    cache_seg = _obter_cache_seg_tokenizador(tokenizador)
    if cache_seg is not None:
        return cache_seg.codificar(tokenizador, texto, sentinela)
    return list(_codificar_trecho(tokenizador, texto, sentinela))


def _compilar_template(fonte: str) -> Any:
    """Compila um `chat_template.jinja` com o mesmo ambiente do `apply_chat_template` do transformers.

    @param fonte Texto do template.
    @return Template do jinja2 pronto para `render`.
    @llmdoc Mesmas opções, filtro `tojson` (sem escape de HTML nem de Unicode), `raise_exception` e bloco `generation`; assim
            o processo HTTP renderiza sem carregar transformers e torch.
    """
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class _BlocoGeracao(jinja2.ext.Extension):
        """Aceita `{% generation %}...{% endgeneration %}`, que só marca a resposta e não muda o texto."""

        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            linha = next(parser.stream).lineno
            corpo = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return jinja2.nodes.CallBlock(self.call_method("_renderizar"), [], [], corpo).set_lineno(linha)

        def _renderizar(self, caller: Any) -> str:
            return caller()

    def _recusar(mensagem: str) -> None:
        raise jinja2.exceptions.TemplateError(mensagem)

    ambiente = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[_BlocoGeracao, jinja2.ext.loopcontrols]
    )
    ambiente.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )
    ambiente.globals["raise_exception"] = _recusar
    return ambiente.from_string(fonte)


class CodificadorFlashNext:
    """Codifica conversas do Qwen3.8-Flash-Next pelo `chat_template.jinja` e pelo `tokenizer.json` do checkpoint.

    @llmdoc Uma instância serve a várias threads.
    """

    def __init__(self, pasta: Path) -> None:
        """Carrega o tokenizador e compila o template.

        @param pasta Pasta do checkpoint.
        @throws FileNotFoundError Se faltar `tokenizer.json` ou `chat_template.jinja`.
        """
        from tokenizers import Tokenizer

        for nome in ("tokenizer.json", "chat_template.jinja"):
            if not (pasta / nome).is_file():
                raise FileNotFoundError(f"Qwen3.8-Flash-Next conversation format needs {pasta / nome}")
        self._tok = Tokenizer.from_file(str(pasta / "tokenizer.json"))
        self._tok.no_truncation()
        self._tok.no_padding()
        self.added_tokens_decoder: dict[int, Any] = self._tok.get_added_tokens_decoder()
        self._literal = Tokenizer(self._tok.model)
        self._literal.normalizer = self._tok.normalizer
        self._literal.pre_tokenizer = self._tok.pre_tokenizer
        self._em_partes = aceita_partes(self._tok) and aceita_partes(self._literal)
        self._template = _compilar_template((pasta / "chat_template.jinja").read_text(encoding="utf-8"))

    def get_vocab(self) -> dict[str, int]:
        """@return Vocabulário completo, com os tokens acrescentados."""
        return self._tok.get_vocab()

    def encode(self, texto: str, *, add_special_tokens: bool = False) -> list[int]:
        """Tokeniza reconhecendo os tokens de controle escritos no texto.

        @param texto Texto a tokenizar.
        @param add_special_tokens Repassado ao tokenizador.
        @return Lista de ids.
        @llmdoc Texto longo é codificado em partes paralelas, com os mesmos ids.
        """
        if self._em_partes and not add_special_tokens:
            return codificar_em_partes(self._tok, texto)
        return self._tok.encode(texto, add_special_tokens=add_special_tokens).ids

    def codificar_literal(self, texto: str) -> list[int]:
        """Tokeniza como texto comum; nenhum marcador vira token de controle.

        @param texto Texto a tokenizar.
        @return Lista de ids.
        """
        if self._em_partes:
            return codificar_em_partes(self._literal, texto)
        return self._literal.encode(texto, add_special_tokens=False).ids

    def apply_chat_template(self, chat: list[dict[str, Any]], *, tokenize: bool = False, **variaveis: Any) -> str:
        """Renderiza a conversa pelo template oficial.

        @param chat Mensagens no formato OpenAI.
        @param tokenize Só `False` é aceito; a tokenização é de `_formatar_prompt_ids_sanitizado`.
        @param variaveis Variáveis do template (`tools`, `add_generation_prompt`, `enable_thinking`...).
        @return Texto do prompt.
        @throws ErroFormatoConversa Se o template recusar a conversa ou uma opção.
        """
        from jinja2.exceptions import TemplateError

        if tokenize:
            raise ValueError("CodificadorFlashNext.apply_chat_template only renders text")
        try:
            return self._template.render(messages=chat, **variaveis)
        except TemplateError as erro:
            raise ErroFormatoConversa(str(erro)) from erro

    def codificar(self, texto: str) -> list[int]:
        """Tokeniza um texto cru, com os tokens de controle que ele escrever.

        @param texto Texto completo do prompt.
        @return Lista de ids.
        """
        return self.encode(texto)

    def formatar(self, mensagens: list[dict[str, Any]], **opcoes: Any) -> list[int]:
        """Converte a conversa em ids.

        @param mensagens Mensagens do worker ou do contrato HTTP.
        @param opcoes As mesmas de `_formatar_prompt_ids_sanitizado`.
        @return Lista de ids do prompt.
        @throws ErroFormatoConversa Conversa ou opção que o template recusa.
        """
        return _formatar_prompt_ids_sanitizado(self, mensagens, **opcoes)

    def contar_tokens(
        self,
        mensagens: list[dict[str, Any]],
        sistema: str = "",
        ferramentas: list[Any] | None = None,
        escolha_ferramenta: dict[str, Any] | None = None,
        variaveis_template: dict[str, Any] | None = None,
    ) -> int:
        """Conta os tokens do prompt pelo mesmo código da geração. Ver `_contar_tokens`."""
        return _contar_tokens(self, mensagens, sistema, ferramentas, escolha_ferramenta, variaveis_template)


# =================================================================================================
# QWEN4-35B-A3B: CODIFICAÇÃO OFICIAL POR TRECHOS
# =================================================================================================


def _ordenar_resultados_ferramentas(mensagens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Põe cada sequência de resultados de ferramenta na ordem das chamadas do assistente.

    @param mensagens Mensagens de `_normalizar_mensagens`.
    @return Nova lista; uma sequência com algum id ausente ou desconhecido fica como veio.
    @llmdoc Regra de `Qwen4ChatEncoder._reorder_tool_results`: ids repetidos valem pela primeira ocorrência e uma mensagem
            de outro papel separa sequências sem esquecer as chamadas.
    """
    saida: list[dict[str, Any]] = []
    posicoes: dict[str, int] = {}
    sequencia: list[dict[str, Any]] = []

    def _descarregar() -> None:
        ids = [str(m["tool_call_id"]) if "tool_call_id" in m else None for m in sequencia]
        if all(i in posicoes for i in ids):
            saida.extend(m for _, m in sorted(zip(ids, sequencia), key=lambda par: posicoes[par[0]]))
        else:
            saida.extend(sequencia)
        sequencia.clear()

    for m in mensagens:
        if m["role"] == "tool":
            sequencia.append(m)
            continue
        _descarregar()
        if m["role"] == "assistant":
            posicoes = {}
            for posicao, chamada in enumerate(m.get("tool_calls") or ()):
                if chamada["id"] is not None:
                    posicoes.setdefault(str(chamada["id"]), posicao)
        saida.append(m)
    _descarregar()
    return saida


def ordenar_midias_qwen4(
    mensagens: list[dict[str, Any]], midias: list[dict[str, Any]] | None
) -> list[dict[str, Any]] | None:
    """Põe `midias` na ordem em que os marcadores visuais saem no prompt do Qwen4.

    @param mensagens Mensagens do worker.
    @param midias Mídias na ordem das mensagens.
    @return A mesma lista, ou outra com as mídias dos resultados de ferramenta na ordem das chamadas.
    @throws ErroFormatoConversa Se alguma mídia não casar com as mensagens.
    @llmdoc O formato oficial reordena resultados de ferramenta; sem isto, a imagem de um resultado entraria no lugar da de
            outro. Os itens que a fila visual ignora ficam no fim, para `preparar_entrada_multimodal` recusar.
    """
    if not midias or len(midias) < 2:
        return midias
    normalizadas = _normalizar_mensagens(mensagens, "", midias)
    visuais = [item for item in midias if _fila_marcadores_midias([item])]
    proxima = iter(visuais)
    for m in normalizadas:
        m["midias"] = [next(proxima) for parte in m["content"] if parte["type"] != "text"]
    ordenadas = [item for m in _ordenar_resultados_ferramentas(normalizadas) for item in m["midias"]]
    return ordenadas + [item for item in midias if not _fila_marcadores_midias([item])]


class CodificadorQwen4:
    """Codifica conversas do Qwen4-35B-A3B exatamente como `encoding_qwen4.py` e `tokenization_qwen4.py`.

    @llmdoc Só o texto fixo do protocolo gera token de controle. Cada trecho é tokenizado sozinho, como na referência, e por
            isso o cache é por trecho. Uma instância serve a várias threads.
    """

    ESFORCOS = ("xhigh", "high", "low", "off")
    _PADRAO = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(self, pasta: Path) -> None:
        """Carrega o vocabulário oficial.

        @param pasta Pasta do checkpoint, com `tiktoken.model`.
        @throws FileNotFoundError Se faltar `tiktoken.model`.
        @throws ValueError Se o vocabulário não tiver os 248044 tokens que o modelo espera.
        """
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        arquivo = pasta / "tiktoken.model"
        if not arquivo.is_file():
            raise FileNotFoundError(f"Qwen4 conversation format needs {arquivo}")
        postos = load_tiktoken_bpe(str(arquivo))
        if len(postos) != 248044:
            raise ValueError(f"unexpected Qwen4 vocabulary size in {arquivo}: {len(postos)} (expected 248044)")
        especiais = {f"<|reserved_token_{i}|>": i for i in range(len(postos), _VOCABULARIO_QWEN)}
        for i, tok in enumerate(_TOKENS_ESPECIAIS_CONTROLE_BASE, start=len(postos)):
            del especiais[f"<|reserved_token_{i}|>"]
            especiais[tok] = i
        self._enc = tiktoken.Encoding(
            name="qwen4", pat_str=self._PADRAO, mergeable_ranks=postos, special_tokens=especiais
        )
        self._arquivo_reserva = pasta / "tokenizer-compat" / "tokenizer.json"
        self._reserva: Any = None
        self._cache = _CacheIdsTrechos()
        self._fixos: dict[str, list[int]] = {}

    def _tokenizador_reserva(self) -> Any:
        """Carrega, só quando preciso, o tokenizador de `tokenizer-compat`.

        @return `tokenizers.Tokenizer` com o mesmo vocabulário.
        @throws ErroFormatoConversa Se o arquivo não existir.
        @llmdoc O tiktoken recusa sequências de centenas de milhares de espaços ("Max stack size exceeded"); o `tokenizers` as
                aceita e dá os mesmos ids.
        """
        if self._reserva is None:
            from tokenizers import Tokenizer

            if not self._arquivo_reserva.is_file():
                raise ErroFormatoConversa("message text has a whitespace run too long for the Qwen4 tokenizer")
            self._reserva = Tokenizer.from_file(str(self._arquivo_reserva))
        return self._reserva

    def codificar_literal(self, texto: str) -> list[int]:
        """Tokeniza como texto comum; nenhum marcador vira token de controle.

        @param texto Texto a tokenizar.
        @return Lista de ids.
        """
        try:
            return self._enc.encode(texto, disallowed_special=())
        except ValueError:
            from tokenizers import Tokenizer

            completo = self._tokenizador_reserva()
            literal = Tokenizer(completo.model)
            literal.pre_tokenizer = completo.pre_tokenizer
            return literal.encode(texto, add_special_tokens=False).ids

    def codificar(self, texto: str) -> list[int]:
        """Tokeniza um texto cru, com os tokens de controle que ele escrever.

        @param texto Texto completo do prompt.
        @return Lista de ids.
        """
        try:
            return self._enc.encode(texto, allowed_special="all")
        except ValueError:
            return self._tokenizador_reserva().encode(texto, add_special_tokens=False).ids

    def _fixo(self, saida: list[int], texto: str) -> None:
        """Acrescenta a `saida` os ids de um texto fixo do protocolo, com os tokens de controle.

        @param saida Lista de ids do prompt.
        @param texto Um dos poucos textos constantes do formato.
        @return None
        """
        ids = self._fixos.get(texto)
        if ids is None:
            ids = self._fixos[texto] = self.codificar(texto)
        saida.extend(ids)

    def _dado(self, saida: list[int], texto: str) -> None:
        """Acrescenta a `saida` os ids de um texto do pedido, sem tokens de controle.

        @param saida Lista de ids do prompt.
        @param texto Texto do pedido.
        @return None
        """
        if len(texto) < _CACHE_SEG_TOK_MIN_CARACTERES:
            saida.extend(self.codificar_literal(texto))
        else:
            saida.extend(self._cache.obter(texto, lambda: self.codificar_literal(texto)))

    def _esforco(self, variaveis: dict[str, Any], prefixo_forcado: str) -> str:
        """Resolve o nível de raciocínio pelas regras oficiais.

        @param variaveis `variaveis_template` do pedido.
        @param prefixo_forcado Início imposto da resposta; quando existe, o raciocínio fica `off`.
        @return Um de `ESFORCOS`.
        @throws ErroFormatoConversa Nível desconhecido ou em conflito com `enable_thinking`.
        @llmdoc Sem `enable_thinking` nem `reasoning_effort` o worker não raciocina; com raciocínio ligado e sem nível, vale
                `high`, o padrão oficial.
        """
        pensar = _opcao_booleana(variaveis, "enable_thinking")
        esforco = variaveis.get("reasoning_effort")
        if prefixo_forcado:
            return "off"
        if esforco is not None and esforco not in self.ESFORCOS:
            raise ErroFormatoConversa(
                f"unsupported reasoning_effort {esforco!r} for Qwen4; supported levels are xhigh, high (default), low and off"
            )
        if pensar is None:
            return esforco or ("high" if "reasoning_effort" in variaveis else "off")
        if esforco is not None and pensar == (esforco == "off"):
            raise ErroFormatoConversa(
                f"conflicting thinking settings: enable_thinking={str(pensar).lower()} with reasoning_effort={esforco}"
            )
        return esforco or ("high" if pensar else "off")

    def formatar(
        self,
        mensagens: list[dict[str, Any]],
        *,
        sistema: str = "",
        ferramentas: list[Any] | None = None,
        variaveis_template: dict[str, Any] | None = None,
        prefixo_forcado: str = "",
        midias: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Converte a conversa em ids no formato oficial do Qwen4.

        @param mensagens Mensagens do worker ou do contrato HTTP.
        @param sistema Prompt de sistema opcional; vai em um bloco `system` próprio, depois do bloco do nível de raciocínio.
        @param ferramentas Definições de ferramentas; vão no primeiro bloco `system`.
        @param variaveis_template `enable_thinking`, `reasoning_effort` e `preserve_thinking`.
        @param prefixo_forcado Início da resposta imposto pelo servidor (`<tool_call>\\n<function=NOME>\\n`).
        @param midias Mídias reais, na ordem das mensagens. O prompt pode trazê-las em outra ordem: ver `ordenar_midias_qwen4`.
        @return Lista de ids do prompt, com um marcador por mídia.
        @throws ErroFormatoConversa Conversa ou opção que o formato recusa.
        @llmdoc Com `preserve_thinking: false`, só as respostas depois da última mensagem do usuário mantêm o raciocínio.
                `add_vision_id` não existe neste formato e é recusado.
        """
        variaveis = variaveis_template or {}
        esforco = self._esforco(variaveis, prefixo_forcado)
        if _opcao_booleana(variaveis, "add_vision_id"):
            raise ErroFormatoConversa("add_vision_id is not supported by Qwen4")
        chat = _normalizar_mensagens(mensagens, sistema, midias)
        if _opcao_booleana(variaveis, "preserve_thinking") is False:
            ultimo_user = max((i for i, m in enumerate(chat) if m["role"] == "user"), default=-1)
            for m in chat[: max(ultimo_user, 0)]:
                m.pop("reasoning_content", None)

        ids: list[int] = []
        self._fixo(ids, "<|im_start|>system\n")
        self._dado(ids, f"Reasoning effort is set to {esforco}.")
        if ferramentas:
            self._fixo(ids, "\n\n")
            self._bloco_ferramentas(ids, ferramentas)
        self._fixo(ids, "<|im_end|>\n")
        for m in _ordenar_resultados_ferramentas(chat):
            self._mensagem(ids, m)
        self._fixo(ids, "<|im_start|>assistant\n")
        self._fixo(ids, "<think>")
        if esforco == "off":
            self._fixo(ids, "</think>")
        if prefixo_forcado.startswith(_ABRE_CHAMADA):
            self._fixo(ids, _ABRE_CHAMADA)
            prefixo_forcado = prefixo_forcado[len(_ABRE_CHAMADA) :]
        self._dado(ids, prefixo_forcado)
        return ids

    def _bloco_ferramentas(self, ids: list[int], ferramentas: list[Any]) -> None:
        """Escreve as definições de ferramentas e o formato de chamada.

        @param ids Lista de ids do prompt.
        @param ferramentas Definições `{"type": "function", "function": {...}}` ou só o conteúdo de `function`.
        @return None
        @throws ErroFormatoConversa Se uma definição não for um objeto.
        """
        self._fixo(
            ids,
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        )
        for ferramenta in ferramentas:
            if not isinstance(ferramenta, dict):
                raise ErroFormatoConversa(f"unsupported tool spec: {ferramenta!r}")
            if ferramenta.get("type") != "function" or "function" not in ferramenta:
                ferramenta = {"type": "function", "function": ferramenta.get("function", ferramenta)}
            self._dado(ids, json.dumps(ferramenta, ensure_ascii=False))
            self._fixo(ids, "\n")
        self._fixo(ids, "</tools>\n\nIf you choose to call a function, use exactly this format:\n")
        self._fixo(ids, _ABRE_CHAMADA)
        self._dado(
            ids,
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        )
        self._fixo(ids, "</tool_call>")

    def _mensagem(self, ids: list[int], m: dict[str, Any]) -> None:
        """Escreve uma mensagem da conversa.

        @param ids Lista de ids do prompt.
        @param m Mensagem de `_normalizar_mensagens`.
        @return None
        @llmdoc No assistente, espaços nas pontas do raciocínio e do conteúdo saem, para o turno dar sempre os mesmos ids; o
                corpo de cada chamada é um trecho só, porque separá-lo mudaria as emendas do BPE.
        """
        papel = m["role"]
        partes = m["content"]
        self._fixo(ids, f"<|im_start|>{papel}\n")
        if papel != "assistant":
            for parte in partes:
                if parte["type"] == "text":
                    self._dado(ids, parte["text"])
                else:
                    self._fixo(ids, _MARCADOR_VISAO_IMAGEM if parte["type"] == "image" else _MARCADOR_VISAO_VIDEO)
            self._fixo(ids, "\n<|im_end|>\n" if papel == "tool" else "<|im_end|>\n")
            return

        self._fixo(ids, "<think>")
        self._dado(ids, m.get("reasoning_content", "").strip())
        self._fixo(ids, "</think>")
        textos = [parte["text"] for parte in partes]
        while textos and not textos[0].strip():
            textos.pop(0)
        while textos and not textos[-1].strip():
            textos.pop()
        if textos:
            textos[0] = textos[0].lstrip()
            textos[-1] = textos[-1].rstrip()
        for texto in textos:
            self._dado(ids, texto)
        for chamada in m.get("tool_calls", ()):
            corpo = [f"<function={chamada['function']['name']}>\n"]
            for nome, valor in chamada["function"]["arguments"].items():
                texto_valor = valor if isinstance(valor, str) else json.dumps(valor, ensure_ascii=False)
                corpo.append(f"<parameter={nome}>\n{texto_valor}\n</parameter>\n")
            corpo.append("</function>\n")
            self._fixo(ids, _ABRE_CHAMADA)
            self._dado(ids, "".join(corpo))
            self._fixo(ids, "</tool_call>")
        self._fixo(ids, "<|im_end|>")
        self._fixo(ids, "\n")

    def contar_tokens(
        self,
        mensagens: list[dict[str, Any]],
        sistema: str = "",
        ferramentas: list[Any] | None = None,
        escolha_ferramenta: dict[str, Any] | None = None,
        variaveis_template: dict[str, Any] | None = None,
    ) -> int:
        """Conta os tokens do prompt pelo mesmo código da geração. Ver `_contar_tokens`."""
        return _contar_tokens(self, mensagens, sistema, ferramentas, escolha_ferramenta, variaveis_template)


# =================================================================================================
# USO PELO MOTOR E PELO ADAPTADOR HTTP
# =================================================================================================


def _contar_tokens(
    codificador: CodificadorQwen4 | CodificadorFlashNext,
    mensagens: list[dict[str, Any]],
    sistema: str,
    ferramentas: list[Any] | None,
    escolha_ferramenta: dict[str, Any] | None,
    variaveis_template: dict[str, Any] | None,
) -> int:
    """Conta os tokens do prompt formatando-o com o codificador da geração.

    @param codificador Codificador do modelo.
    @param mensagens Mensagens do contrato HTTP ou do worker; cada parte de mídia conta só os três tokens do marcador.
    @param sistema Prompt de sistema.
    @param ferramentas Ferramentas do pedido.
    @param escolha_ferramenta `tool_choice` do contrato, de onde sai o prefixo forçado.
    @param variaveis_template Opções efetivas do template.
    @return Número de tokens do prompt.
    @throws ErroFormatoConversa Conversa ou opção que o formato recusa.
    """
    prefixo = ""
    if escolha_ferramenta is not None:
        from llm_http_server.tools import prepare_tools

        prefixo = prepare_tools({"tools": ferramentas, "tool_choice": escolha_ferramenta}).prefix
    midias: list[dict[str, Any]] = []
    for m in mensagens:
        conteudo = m["conteudo"] if "conteudo" in m else m.get("content")
        for parte in conteudo if isinstance(conteudo, list) else ():
            visual = _tipo_visual_da_parte(parte) if isinstance(parte, dict) else None
            if visual is not None:
                midias.append({"tipo": visual})
    if midias:
        # Como na geração: num pedido com mídia, um marcador escrito no texto do usuário é texto e não toma o lugar dela.
        emendadas = []
        for m in mensagens:
            campo = "conteudo" if "conteudo" in m else "content"
            if isinstance(m.get(campo), str) and _MAPA_PAPEL.get(str(m.get("papel") or m.get("role"))) in ("user", "tool"):
                m = {**m, campo: [{"type": "text", "text": m[campo]}]}
            emendadas.append(m)
        mensagens = emendadas
    return len(
        codificador.formatar(
            mensagens,
            sistema=sistema,
            ferramentas=ferramentas,
            variaveis_template=variaveis_template,
            prefixo_forcado=prefixo,
            midias=midias,
        )
    )


def abrir_codificador_qwen(caminho: str | Path) -> CodificadorQwen4 | CodificadorFlashNext | None:
    """Abre o codificador do checkpoint Qwen em `caminho`.

    @param caminho Pasta do checkpoint, ou um arquivo dela (`tokenizer.json`, inclusive o de `tokenizer-compat/`).
    @return Codificador do modelo, ou None quando a pasta não é de um dos dois Qwen.
    @throws FileNotFoundError Se a pasta for de um Qwen e faltar um arquivo do formato.
    @llmdoc O `model_type` do `config.json` decide: `qwen4_moe` é o Qwen4-35B-A3B e `qwen4_exp`, o Qwen3.8-Flash-Next.
    """
    pasta = Path(caminho)
    if not pasta.is_dir():
        pasta = pasta.parent
    if pasta.name == "tokenizer-compat":
        pasta = pasta.parent
    config = pasta / "config.json"
    if not config.is_file():
        return None
    tipo = json.loads(config.read_text(encoding="utf-8")).get("model_type")
    if tipo == "qwen4_moe":
        return CodificadorQwen4(pasta)
    if tipo == "qwen4_exp":
        return CodificadorFlashNext(pasta)
    return None
