"""Conferência e tradução do formato de resposta (`json_object` e `json_schema`) em gramática.

Módulo leve, sem `torch`: o processo HTTP o usa para recusar com erro 400 antes de a resposta abrir, e o motor o usa em
`controle_saida.py` para montar a máscara. Como a função é a mesma, os dois aceitam e recusam os mesmos esquemas.

@package redline.engine.formato_resposta
@llmdoc A `llguidance` recusa a palavra-chave que não sabe garantir. As opções que afrouxariam essa recusa ficam fixas aqui, e
        o `x-guidance` de um pedido, que as mudaria, é descartado. O que ela aceita sem garantir por inteiro é completado ou
        recusado em `_fechar_lacunas`.
"""

from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from typing import Any
from urllib.parse import unquote

from llguidance import LLMatcher, LLParserLimits

GRAMATICAS_GUARDADAS = 128
_OPCOES_FIXAS = {
    "lenient": False,
    "coerce_one_of": False,
    "whitespace_flexible": True,
    # Com limite: sem ele, o modelo que não quer escrever JSON gasta `max_tokens` inteiro em espaços.
    "whitespace_pattern": r"[\x20\x0A\x0D\x09]{1,128}",
    "item_separator": ",",
    "key_separator": ":",
    # Sem `\u`: a biblioteca não reconhece "\u0061" como a chave "a", e o valor escaparia da regra do campo.
    "json_allowed_escapes": '"\\bfnrt',
    "json_allow_general_unicode_escapes": False,
}
_ESQUEMA_OBJETO_LIVRE = {"type": "object"}

_ANO = r"(000[1-9]|00[1-9][0-9]|0[1-9][0-9]{2}|[1-9][0-9]{3})"
_ANO_BISSEXTO = r"([0-9]{2}(0[48]|[2468][048]|[13579][26])|(0[48]|[2468][048]|[13579][26])00)"
_DATA = (
    rf"({_ANO}-((0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])|(0[469]|11)-(0[1-9]|[12][0-9]|30)|02-(0[1-9]|1[0-9]|2[0-8]))"
    rf"|{_ANO_BISSEXTO}-02-29)"
)
_HORA = r"([01][0-9]|2[0-3]):[0-5][0-9]"
_HORARIO = rf"{_HORA}:[0-5][0-9](\.[0-9]{{1,9}})?(Z|[+-]{_HORA})"
_RE_CONTROLE_ESCAPADO = re.compile(r"(?<!\\)(?:\\\\)*\\u00")
_RE_PADRAO_COM_CONTROLE = re.compile(r"[\x00-\x1f]|\\(?:x[01]|x\{|u00[01]|u\{|c|0)")
_SEM_CONTROLE = {"pattern": r"^[^\x00-\x07\x0B\x0E-\x1F]*$"}
_REFORCO_FORMATO: dict[str, dict[str, Any]] = {
    "date": {"pattern": f"^{_DATA}$"},
    "time": {"pattern": rf"^{_HORARIO}$"},
    "date-time": {"pattern": rf"^{_DATA}T{_HORARIO}$"},
    "hostname": {"maxLength": 253},
}
_CHAVES_COM_ESQUEMA = ("items", "additionalItems", "additionalProperties")
_CHAVES_COM_LISTA = ("items", "prefixItems", "anyOf", "allOf", "oneOf")
_CHAVES_COM_MAPA = ("properties", "patternProperties", "$defs", "definitions")
# Ponteiro (parte depois de `#`) que só passa pelas posições acima: o alvo dele também foi conferido.
_RE_PONTEIRO_CONFERIDO = re.compile(
    rf"(?:/(?:{'|'.join(_CHAVES_COM_ESQUEMA)})"
    rf"|/(?:{'|'.join(_CHAVES_COM_LISTA)})/[0-9]+"
    rf"|/(?:{'|'.join(map(re.escape, _CHAVES_COM_MAPA))})/[^/]*)*",
    re.DOTALL,
)

_gramaticas: OrderedDict[str, str] = OrderedDict()
_trava = threading.Lock()


class ErroPedidoControle(ValueError):
    """Pedido com valor inválido ou com esquema que não dá para garantir por inteiro.

    @llmdoc `pedido_invalido` faz o worker devolver a falha como erro 400 do cliente, sem marcar o motor como defeituoso.
    """

    pedido_invalido = True


def limites_gramatica() -> LLParserLimits:
    """Limites de tamanho e de trabalho da gramática, iguais na conferência e na geração.

    @return Limites da biblioteca, com as mensagens de erro sem o conteúdo do esquema.
    """
    return LLParserLimits(verbose_errors=False)


def _fechar_lacunas(esquema: Any) -> Any:
    """Completa, em todo o esquema, as regras que a biblioteca só garante em parte, e recusa as que não dá para completar.

    @param esquema Esquema ou subesquema.
    @return Cópia com o reforço (o original não muda).
    @throws ErroPedidoControle Regra que não dá para garantir.
    @llmdoc Sem isto sairiam datas que não existem (29 de fevereiro fora de ano bissexto), segundo 60 e nome de máquina acima de
            253 caracteres. O reforço entra por `allOf`, para conviver com `pattern` e `maxLength` do próprio pedido.
            `minProperties` é recusado quando uma chave livre repetida bastaria para a contagem, porque quem lê o JSON fica com
            uma só. Só percorre as posições em que o JSON Schema guarda subesquemas, então um campo chamado `format` não é
            confundido. `$ref` para fora dessas posições (`#/components/x`) é recusado, porque o alvo ficaria sem o reforço.
    """
    if not isinstance(esquema, dict):
        return esquema
    novo = dict(esquema)
    referencia = novo.get("$ref")
    if isinstance(referencia, str):
        ponteiro = unquote(referencia.partition("#")[2])
        if ponteiro.startswith("/") and not _RE_PONTEIRO_CONFERIDO.fullmatch(ponteiro):
            raise ErroPedidoControle(
                f"response_format: unsupported JSON schema: $ref {referencia!r} must point to a schema inside $defs or definitions"
            )
    for chave in _CHAVES_COM_ESQUEMA:
        if isinstance(novo.get(chave), dict):
            novo[chave] = _fechar_lacunas(novo[chave])
    for chave in _CHAVES_COM_LISTA:
        if isinstance(novo.get(chave), list):
            novo[chave] = [_fechar_lacunas(e) for e in novo[chave]]
    for chave in _CHAVES_COM_MAPA:
        if isinstance(novo.get(chave), dict):
            novo[chave] = {nome: _fechar_lacunas(e) for nome, e in novo[chave].items()}
    fixos = json.dumps([novo.get("const"), novo.get("enum")], ensure_ascii=False)
    if _RE_CONTROLE_ESCAPADO.search(fixos):
        raise ErroPedidoControle("response_format: unsupported JSON schema: control character inside const or enum")
    minimo, exigidos = novo.get("minProperties"), novo.get("required")
    garantidas = len({str(e) for e in exigidos}) if isinstance(exigidos, list) else 0
    if isinstance(minimo, (int, float)) and minimo > garantidas + 1:
        raise ErroPedidoControle(
            f"response_format: unsupported JSON schema: minProperties above {garantidas + 1} needs that many required properties"
        )
    formato, padrao = novo.get("format"), novo.get("pattern")
    reforco = _REFORCO_FORMATO.get(formato) if isinstance(formato, str) else None
    if reforco is None and isinstance(padrao, str) and _RE_PADRAO_COM_CONTROLE.search(padrao):
        reforco = _SEM_CONTROLE  # o padrão que só casa com caractere de controle vira recusa aqui, e não erro no meio da resposta
    if reforco is not None:
        if any(chave in novo for chave in reforco):
            outros = novo.get("allOf", [])
            novo["allOf"] = [*outros, reforco] if isinstance(outros, list) else outros
        else:
            novo.update(reforco)
    return novo


def traduzir_esquema(esquema: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Traduz um esquema em gramática, com as lacunas da biblioteca fechadas.

    @param esquema Esquema JSON do pedido, já conferido como objeto JSON.
    @return Esquema reforçado, com as opções fixas em `x-guidance` (serve para `%json` numa gramática maior), e a gramática.
    @throws ErroPedidoControle Esquema malformado, impossível de satisfazer ou com recurso que não dá para garantir.
    @llmdoc Não guarda o resultado: quem chama guarda.
    """
    try:
        limpo = _fechar_lacunas({c: valor for c, valor in esquema.items() if c != "x-guidance"})
        gramatica = LLMatcher.grammar_from_json_schema(json.dumps(limpo, ensure_ascii=False), overrides=_OPCOES_FIXAS)
        com_erro, mensagens = LLMatcher.validate_grammar_with_warnings(gramatica, limits=limites_gramatica())
    except ErroPedidoControle:
        raise
    except RecursionError as erro:
        raise ErroPedidoControle("response_format: unsupported JSON schema: nested too deeply") from erro
    except ValueError as erro:
        raise ErroPedidoControle(f"response_format: unsupported JSON schema: {erro}") from erro
    if com_erro or mensagens:
        raise ErroPedidoControle(f"response_format: unsupported JSON schema: {'; '.join(mensagens)}")
    return {**limpo, "x-guidance": _OPCOES_FIXAS}, gramatica


def conferir_formato_resposta(formato: dict[str, Any] | None) -> str | None:
    """Confere o `formato_resposta` do protocolo do worker e devolve a gramática que o garante.

    @param formato `{"tipo": "json_object"}`, `{"tipo": "json_schema", "esquema": {...}}`, `{"tipo": "text"}` ou None.
    @return Gramática serializada, ou None quando a resposta é texto livre.
    @throws ErroPedidoControle (`ValueError`) Tipo desconhecido, esquema malformado, impossível de satisfazer ou com recurso
            que não dá para garantir por inteiro. A mensagem é em inglês e pode ir ao cliente.
    @llmdoc Guarda o resultado por esquema. A ordem das chaves faz parte da identidade, porque a resposta sai na ordem de
            `properties`.
    """
    if formato is None:
        return None
    if not isinstance(formato, dict):
        raise ErroPedidoControle("response_format must be an object")
    tipo = formato.get("tipo")
    if tipo == "text":
        return None
    if tipo == "json_object":
        esquema: Any = _ESQUEMA_OBJETO_LIVRE
    elif tipo == "json_schema":
        esquema = formato.get("esquema")
        if not isinstance(esquema, dict):
            raise ErroPedidoControle("response_format: the JSON schema must be an object")
    else:
        raise ErroPedidoControle(f"response_format: unsupported type {tipo!r}")

    try:
        chave = json.dumps(esquema, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as erro:
        raise ErroPedidoControle(f"response_format: the JSON schema is not valid JSON: {erro}") from erro
    with _trava:
        pronta = _gramaticas.get(chave)
        if pronta is not None:
            _gramaticas.move_to_end(chave)
            return pronta

    _, gramatica = traduzir_esquema(esquema)
    with _trava:
        _gramaticas[chave] = gramatica
        while len(_gramaticas) > GRAMATICAS_GUARDADAS:
            _gramaticas.popitem(last=False)
    return gramatica
