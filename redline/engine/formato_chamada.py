"""Gramática das chamadas de ferramenta, para o pedido que tem formato JSON e ferramentas ao mesmo tempo.

Aberta a chamada, a resposta só pode ser uma chamada na forma oficial do modelo, com o nome de uma ferramenta do pedido e os
argumentos no esquema dela. Módulo leve, sem `torch`.

Formas oficiais, depois do token que abre a chamada:
- Qwen: `\\n<function=NOME>\\n`, um bloco `<parameter=ARG>\\nVALOR\\n</parameter>\\n` por argumento, `</function>\\n` e o token que
  fecha.
- Mistral: `NOME`, o token `[ARGS]` e um objeto JSON.

@package redline.engine.formato_chamada
@llmdoc A referência do que é uma chamada válida é o interpretador do servidor (`llm_http_server.tools`): o valor de cada
        `<parameter>` é julgado por `convert_value`, a mesma função que o lê depois. Esquema de ferramenta que a gramática não
        garante por inteiro não recusa o pedido: aquele argumento fica garantido só pelos valores de `enum` ou pelo tipo, que é o
        que o interpretador exige.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from llguidance import LLMatcher

from redline.engine.formato_resposta import ErroPedidoControle, traduzir_esquema

_FECHA_PARAMETRO = "</parameter>"
_FECHA_CHAMADA = "</tool_call>"
_MARCAS = (_FECHA_PARAMETRO, _FECHA_CHAMADA)
_JSON_LIVRE = "redline_json_livre"  # nome da definição de um valor JSON qualquer sem as marcas
# Texto cru até o primeiro `</parameter>`, sem `</tool_call>` escrito no meio: o interpretador corta nos dois.
_TERMINAL_TEXTO = (
    r"TEXTO: /(?s:.*)<\/parameter>/ & ~/(?s:.*)<\/parameter>(?s:.+)/ & ~/(?s:.*)<\/tool_call>(?s:.*)/"
)
_TERMINAL_NOME = r"NOME_LIVRE: /[^\s<>]+/"
_RE_NOME_PARAMETRO = re.compile(r"[^\s<>](?:[^\n<>]*[^\s<>])?")
_AMOSTRAS_DE_TIPO = {"integer": "1", "number": "1.5", "boolean": "true", "object": "{}", "array": "[]", "null": "null"}
_TEXTO_QUALQUER = "x y"  # não é JSON: só é aceito onde o esquema aceita texto


def _converter(texto: str, esquema: Any) -> Any:
    """Lê o texto de um argumento como o servidor o lerá.

    @param texto Valor como o modelo o escreveria.
    @param esquema Esquema do argumento.
    @return Valor convertido.
    @throws ValueError Valor que o esquema não aceita.
    @llmdoc Importação tardia, como em `formato_qwen`: o pacote do servidor só é preciso quando há ferramentas.
    """
    from llm_http_server.tools import convert_value

    return convert_value(texto, esquema)


def _resolver(esquema: Any, raiz: dict[str, Any]) -> Any:
    """Põe no lugar os `$ref` de uma união, com a mesma função que o interpretador usa antes de ler o valor."""
    from llm_http_server.tools import resolve_union

    return resolve_union(esquema, raiz)


def _padrao_sem_marcas(marcas: tuple[str, ...]) -> str:
    """Expressão regular dos textos que não contêm nenhuma das marcas.

    @param marcas Textos proibidos; em cada um, `<` só aparece no começo.
    @return Expressão ancorada, sem olhar adiante, que a biblioteca não aceita.
    @llmdoc Corta o texto em cada `<` e diz, letra a letra, como o trecho seguinte pode fugir das marcas.
    """

    def trecho(restos: list[str]) -> str:
        por_letra: dict[str, list[str]] = {}
        for resto in restos:
            por_letra.setdefault(resto[0], []).append(resto[1:])
        saidas = [f"[^<{''.join(por_letra)}][^<]*"]
        saidas += [letra + trecho(seguintes) for letra, seguintes in por_letra.items() if "" not in seguintes]
        return f"({'|'.join(saidas)})?"

    return f"^[^<]*(<{trecho([marca[1:] for marca in marcas])})*$"


def _sem_marcas(esquema: Any) -> Any:
    """Restringe um esquema para que nenhum texto do valor, nem nome de campo, contenha as marcas da chamada Qwen.

    @param esquema Esquema ou subesquema de um valor JSON.
    @return Esquema que só aceita valores do original, sem as marcas.
    @throws ErroPedidoControle Esquema em que não dá para garantir isso.
    @llmdoc O interpretador corta o argumento na primeira marca, mesmo dentro de um texto JSON. O objeto que lista `properties`
            fica só com elas, porque um nome livre poderia conter a marca. O valor sem esquema vira `_JSON_LIVRE`.
    """
    if esquema is True or esquema == {}:
        return {"$ref": f"#/$defs/{_JSON_LIVRE}"}
    if not isinstance(esquema, dict):
        return esquema
    novo = dict(esquema)
    if "const" in novo or isinstance(novo.get("enum"), list):
        fixos = [f for f in _valores_fixos(novo) or [] if not any(m in json.dumps(f, ensure_ascii=False) for m in _MARCAS)]
        novo.pop("const", None)
        return {**novo, "enum": fixos}
    if "patternProperties" in novo or len(novo.get("allOf") or ()) > 1:
        raise ErroPedidoControle("tools: free property names cannot be guaranteed")
    composto = False
    for chave in ("anyOf", "oneOf", "allOf", "prefixItems"):
        if isinstance(novo.get(chave), list):
            composto = composto or chave != "prefixItems"
            novo[chave] = [_sem_marcas(e) for e in novo[chave]]
    for chave in ("$defs", "definitions"):
        if isinstance(novo.get(chave), dict):
            novo[chave] = {nome: _sem_marcas(e) for nome, e in novo[chave].items()}
    composto = composto or "$ref" in novo
    tipos = novo.get("type")
    tipos = [tipos] if isinstance(tipos, str) else tipos

    def pode(tipo: str, *chaves: str) -> bool:
        return tipo in tipos if isinstance(tipos, list) else not composto or any(c in novo for c in chaves)

    if pode("object", "properties", "additionalProperties", "required"):
        extra = novo.pop("additionalProperties", True)
        campos = dict(novo["properties"]) if isinstance(novo.get("properties"), dict) else {}
        if extra is not False and isinstance(novo.get("required"), list):
            campos.update({nome: extra for nome in novo["required"] if isinstance(nome, str) and nome not in campos})
        if any(marca in nome for nome in campos for marca in _MARCAS):
            raise ErroPedidoControle("tools: a property name contains a mark of the call format")
        novo["additionalProperties"] = False
        if campos:
            novo["properties"] = {nome: _sem_marcas(e) for nome, e in campos.items()}
        elif extra is not False:
            novo["patternProperties"] = {_PADRAO_SEM_MARCAS: _sem_marcas(extra)}
    if pode("array", "items", "prefixItems"):
        itens = novo.get("items", True)
        novo["items"] = [_sem_marcas(e) for e in itens] if isinstance(itens, list) else _sem_marcas(itens)
        if isinstance(itens, list):
            novo["additionalItems"] = _sem_marcas(novo.get("additionalItems", True))
    if pode("string", "pattern", "minLength", "maxLength", "format"):
        if "pattern" in novo or "format" in novo:
            novo["allOf"] = [*novo.get("allOf", []), {"pattern": _PADRAO_SEM_MARCAS}]
        else:
            novo["pattern"] = _PADRAO_SEM_MARCAS
    return novo


def _valor_sem_marcas(esquema: dict[str, Any]) -> dict[str, Any]:
    """Aplica `_sem_marcas` ao esquema de um argumento e junta a definição do valor livre."""
    livre = {"$ref": f"#/$defs/{_JSON_LIVRE}"}
    novo = _sem_marcas(esquema)
    definicao = {
        "patternProperties": {_PADRAO_SEM_MARCAS: livre},
        "additionalProperties": False,
        "items": livre,
        "pattern": _PADRAO_SEM_MARCAS,
    }
    return {**novo, "$defs": {**novo.get("$defs", {}), _JSON_LIVRE: definicao}}


def _aceita(texto: str, esquema: Any) -> bool:
    """Diz se o interpretador do servidor aceita o texto como valor do argumento."""
    try:
        _converter(texto, esquema)
    except ValueError:
        return False
    return True


def _aceita_texto_livre(esquema: Any) -> bool:
    """Diz se o argumento recebe texto cru, e não JSON."""
    return _aceita(_TEXTO_QUALQUER, esquema)


def _tipos_json(esquema: Any) -> list[str]:
    """Tipos JSON, fora texto, que o interpretador aceita para o argumento."""
    tipos = []
    for tipo, amostra in _AMOSTRAS_DE_TIPO.items():
        try:
            if not isinstance(_converter(amostra, esquema), str):
                tipos.append(tipo)
        except ValueError:
            continue
    return [t for t in tipos if t != "integer" or "number" not in tipos]


def _valores_fixos(esquema: Any) -> list[Any] | None:
    """Valores de `const` ou `enum`, ou None quando o esquema não os limita."""
    if not isinstance(esquema, dict):
        return None
    if "const" in esquema:
        return [esquema["const"]]
    return esquema["enum"] if isinstance(esquema.get("enum"), list) else None


def _candidatos(esquema: Any, definicoes: dict[str, Any], simples: bool) -> Iterator[dict[str, Any]]:
    """Esquemas a tentar para um valor JSON, do mais exato ao mais frouxo.

    @param esquema Esquema do argumento.
    @param definicoes `$defs` e `definitions` da ferramenta, para os `$ref`.
    @param simples True pula o esquema inteiro.
    @return Esquemas, na ordem de preferência.
    """
    if isinstance(esquema, dict) and not simples:
        yield {**definicoes, **esquema}
    fixos = _valores_fixos(esquema)
    if fixos:
        yield {"enum": fixos}
    tipos = _tipos_json(esquema)
    if _aceita_texto_livre(esquema):
        tipos.append("string")
    if isinstance(esquema, dict) and any(c in esquema for c in ("type", "anyOf", "oneOf")) and tipos:
        yield {"type": tipos}
    yield {}


def _esquema_garantido(
    esquema: Any, definicoes: dict[str, Any], simples: bool, proibir_marcas: bool = False
) -> dict[str, Any]:
    """Devolve o primeiro dos `_candidatos` que a gramática garante, já reforçado.

    @param esquema Esquema do argumento.
    @param definicoes `$defs` e `definitions` da ferramenta.
    @param simples Ver `_candidatos`.
    @param proibir_marcas True na forma dos Qwen, em que as marcas da chamada não podem aparecer dentro do valor.
    @return Esquema pronto para `%json`.
    """
    for candidato in _candidatos(esquema, definicoes, simples):
        try:
            return traduzir_esquema(_valor_sem_marcas(candidato) if proibir_marcas else candidato)[0]
        except ErroPedidoControle:
            continue
    raise AssertionError("the empty schema is always supported")


def _ler_parametros(parametros: Any) -> tuple[dict[str, Any], set[str], Any, dict[str, Any]]:
    """Separa o esquema de argumentos de uma ferramenta.

    @param parametros `parameters` da ferramenta, ou None.
    @return `(propriedades, exigidas, extra, definicoes)`. `extra` é o esquema dos argumentos fora de `properties`, `True` quando
            valem com qualquer valor e `False` quando não são aceitos.
    @llmdoc Segue o interpretador: sem `additionalProperties`, quem lista `properties` só aceita as listadas. Argumento exigido e
            não listado entra na lista com o esquema de `extra`. Propriedade com esquema `false` sai.
    """
    parametros = parametros if isinstance(parametros, dict) else {}
    propriedades = parametros.get("properties")
    listadas = isinstance(propriedades, dict)
    propriedades = {n: _resolver(e, parametros) for n, e in propriedades.items() if e is not False} if listadas else {}
    extra = parametros.get("additionalProperties", not listadas)
    extra = _resolver(extra, parametros) if isinstance(extra, (bool, dict)) else False
    exigidas = parametros.get("required")
    exigidas = {e for e in exigidas if isinstance(e, str)} if isinstance(exigidas, list) else set()
    if extra is not False:
        propriedades.update({n: extra for n in sorted(exigidas) if n not in propriedades})
    definicoes = {c: parametros[c] for c in ("$defs", "definitions") if isinstance(parametros.get(c), dict)}
    return propriedades, exigidas & propriedades.keys(), extra, definicoes


class _Escritor:
    """Junta as regras Lark de uma gramática de chamada."""

    def __init__(self, simples: bool) -> None:
        """@param simples True garante só valores fixos e tipos, para o conjunto de ferramentas que passa dos limites."""
        self.simples = simples
        self.regras: list[str] = []

    def regra(self, corpo: str) -> str:
        """Acrescenta uma regra e devolve o nome dela."""
        nome = f"r{len(self.regras)}"
        self.regras.append(f"{nome}: {corpo}")
        return nome

    def json(self, esquema: dict[str, Any]) -> str:
        """Acrescenta a regra de um valor JSON e devolve o nome dela."""
        return self.regra("%json " + json.dumps(esquema, ensure_ascii=False))

    def valor_qwen(self, esquema: Any, definicoes: dict[str, Any]) -> str:
        """Regra do valor de um `<parameter>`, até o `</parameter>` que o fecha.

        @param esquema Esquema do argumento.
        @param definicoes `$defs` e `definitions` da ferramenta.
        @return Trecho Lark.
        @llmdoc Texto sai cru e o resto sai em JSON, como o template escreve. De um argumento de texto são garantidos `enum` e
                `const`; `pattern`, `format` e tamanho não, e o interpretador também não os confere.
        """
        fecho = _literal(f"\n{_FECHA_PARAMETRO}")
        fixos = _valores_fixos(esquema)
        if fixos is not None:
            textos = [f if isinstance(f, str) else json.dumps(f, ensure_ascii=False) for f in fixos]
            textos = [t for t in dict.fromkeys(textos) if _FECHA_PARAMETRO not in t and _FECHA_CHAMADA not in t and _aceita(t, esquema)]
            if textos:
                return f"({' | '.join(_literal(t) + ' ' + fecho if t else fecho for t in textos)})"
        if _aceita_texto_livre(esquema) or not (fixos or _tipos_json(esquema)):
            return "TEXTO"
        return f"{self.json(_esquema_garantido(esquema, definicoes, self.simples, proibir_marcas=True))} {fecho}"

    def corpo_qwen(self, nome: str, parametros: Any) -> str:
        """Regra de uma chamada Qwen, do nome da função ao fim do último argumento.

        @param nome Nome da ferramenta.
        @param parametros Esquema de argumentos, ou None.
        @return Nome da regra.
        @llmdoc Os argumentos saem na ordem de `properties`, como no JSON garantido, e cada um no máximo uma vez. Só a ferramenta que
                não lista nenhum recebe nomes livres; ali um nome repetido não é barrado.
        """
        propriedades, exigidas, extra, definicoes = _ler_parametros(parametros)
        partes = [_literal(f"{nome}>\n")]
        for argumento, esquema in propriedades.items():
            if not _RE_NOME_PARAMETRO.fullmatch(argumento):
                continue
            inicio = _literal(f"<parameter={argumento}>\n")
            regra = self.regra(f'{inicio} {self.valor_qwen(esquema, definicoes)} "\\n"')
            partes.append(regra if argumento in exigidas else f"{regra}?")
        if not propriedades and extra is not False:
            livre = self.regra(f'"<parameter=" NOME_LIVRE ">\\n" {self.valor_qwen(extra, definicoes)} "\\n"')
            partes.append(f"{livre}*")
        return self.regra(" ".join(partes))

    def corpo_mistral(self, nome: str, parametros: Any, id_args: int) -> str:
        """Regra de uma chamada Mistral, do nome ao fim do JSON.

        @param nome Nome da ferramenta.
        @param parametros Esquema de argumentos, ou None.
        @param id_args Id de `[ARGS]`.
        @return Nome da regra.
        """
        inteiro = {**(parametros if isinstance(parametros, dict) else {}), "type": "object"}
        if isinstance(inteiro.get("properties"), dict):
            inteiro.setdefault("additionalProperties", False)
        esquema = None
        if not self.simples:
            try:
                esquema = traduzir_esquema(inteiro)[0]
            except ErroPedidoControle:
                pass
        if esquema is None:
            propriedades, exigidas, extra, definicoes = _ler_parametros(parametros)
            garantidas = {n: _esquema_garantido(e, definicoes, self.simples) for n, e in propriedades.items()}
            definidas: dict[str, Any] = {}
            for argumento in garantidas.values():
                argumento.pop("x-guidance")
                definidas.update({c: argumento.pop(c) for c in ("$defs", "definitions") if c in argumento})
            if isinstance(extra, dict):
                extra = _esquema_garantido(extra, {}, True)
                extra.pop("x-guidance")
            esquema = traduzir_esquema(
                {
                    **definidas,
                    "type": "object",
                    "properties": garantidas,
                    "required": sorted(exigidas),
                    "additionalProperties": extra,
                }
            )[0]
        return self.regra(f"{_literal(nome)} <[{id_args}]> {self.json(esquema)}")


def _literal(texto: str) -> str:
    """Escreve um texto como literal Lark."""
    return json.dumps(texto, ensure_ascii=False)


_PADRAO_SEM_MARCAS = _padrao_sem_marcas(_MARCAS)


def gramatica_chamada(
    ferramentas: Any, *, id_abre: int, id_fecha: int | None, id_args: int | None, simples: bool = False
) -> str | None:
    """Monta a gramática do que vem depois do token que abre a chamada.

    @param ferramentas Ferramentas do pedido: `{"type": "function", "function": {...}}` ou só o conteúdo de `function`.
    @param id_abre Id que abre a chamada; repetido, abre outra na mesma resposta.
    @param id_fecha Id que fecha a chamada (Qwen), ou None.
    @param id_args Id de `[ARGS]` (Mistral), ou None. Um dos dois tem de existir.
    @param simples True garante dos argumentos só os valores fixos e os tipos.
    @return Gramática serializada, ou None quando nenhuma ferramenta tem nome.
    @throws ErroPedidoControle Ferramentas que não são JSON.
    @llmdoc Depois de uma chamada completa, a resposta pode acabar ou abrir outra; uma quebra de linha entre elas é aceita, como no
            template do Flash.
    """
    escritor = _Escritor(simples)
    funcoes = []
    try:
        for ferramenta in ferramentas or ():
            funcao = ferramenta.get("function", ferramenta) if isinstance(ferramenta, dict) else None
            nome = funcao.get("name") if isinstance(funcao, dict) else None
            if not isinstance(nome, str) or not nome:
                continue
            parametros = funcao.get("parameters")
            if id_args is not None:
                funcoes.append(escritor.corpo_mistral(nome, parametros, id_args))
            else:
                funcoes.append(escritor.corpo_qwen(nome, parametros))
    except (TypeError, RecursionError) as erro:
        raise ErroPedidoControle(f"tools: invalid tool definition: {erro}") from erro
    if not funcoes:
        return None
    if id_args is not None:
        chamada = f"({' | '.join(funcoes)})"
    else:
        chamada = f'"\\n<function=" ({" | ".join(funcoes)}) "</function>\\n" <[{id_fecha}]>'
    linhas = [
        f'start: chamada ("\\n"? <[{id_abre}]> chamada)* "\\n"?',
        f"chamada: {chamada}",
        *escritor.regras,
        _TERMINAL_TEXTO,
        _TERMINAL_NOME,
    ]
    return LLMatcher.grammar_from_lark("\n".join(linhas) + "\n")
