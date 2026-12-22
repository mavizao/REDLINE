"""Chamada de ferramentas (tool use) do servidor HTTP do redline, compartilhada pelos motores e pelas duas APIs.

Responsabilidades:
- Montar e validar a lista `ferramentas` do pedido na forma que o chat template do checkpoint consome
  (`{"type": "function", "function": {"name", "description", "parameters"}}`) e a `escolha_ferramenta`, calculando o
  prefixo que força o começo da resposta quando a chamada é obrigatória ou de uma ferramenta específica.
- Validar o histórico estruturado: `chamadas` só em mensagens do assistente e cada mensagem `tool` associada, pelo
  `id_chamada`, a uma chamada ainda sem resultado da última mensagem do assistente que fez chamadas.
- Interpretar em fluxo o texto gerado (`InterpretadorChamadas`): o texto antes de `<tool_call>` sai normalmente; a
  partir da abertura o trecho fica retido até `</tool_call>` e então vira chamada estruturada, com cada
  `<parameter=...>` convertido pelo tipo do schema da ferramenta. Chamada malformada volta como texto, com o motivo
  registrado. Com `chamada_unica` (pedido de no máximo uma chamada), só a primeira chamada sai; as demais são
  descartadas, com o motivo registrado.
- Envolver os eventos de qualquer motor (`interpretar_eventos`): separa antes o raciocínio
  (`raciocinio.separar_raciocinio`), troca os eventos `texto` da resposta pelos eventos `texto` e `chamada` do
  interpretador e ajusta o evento `fim` (motivo `chamada` e `diagnostico_ferramentas`).
- Serializar os argumentos de uma chamada para as APIs (`serializar_argumentos`) sem nunca emitir `NaN` ou
  `Infinity`, que não são JSON válido.

Diagnóstico: os motivos de queda para texto e de descarte vão ao Registro de métricas, por isso citam só o motivo, o
nome da ferramenta e o nome do parâmetro (encurtados a `TAMANHO_MAX_NOME`), nunca o valor gerado pelo modelo.

Formato da chamada gerada (o que o chat template ensina ao modelo)::

    <tool_call>
    <function=NOME>
    <parameter=ARG>
    VALOR
    </parameter>
    </function>
    </tool_call>

O template renderiza o valor de um argumento string como o próprio texto e os demais com `tojson`; por isso a volta
é: tipo `string` (ou schema sem tipo) fica texto, e `integer`, `number`, `boolean`, `object`, `array` e `null` são
lidos como JSON e conferidos contra o tipo pedido. Sem `type`, os tipos vêm dos valores de `enum` ou `const` (ou da
união de `anyOf`/`oneOf`); com `enum` ou `const`, o valor convertido tem de pertencer a eles. Número não finito
(`NaN`, `Infinity`, `-Infinity` ou estouro como `1e999`), mesmo dentro de objeto ou lista, não é JSON válido e não
conta como valor lido.

Raciocínio: quando o prompt termina com `<think>` aberto, o texto gerado começa dentro do raciocínio; o envoltório o
separa primeiro, pela regra única de `motor/raciocinio.py` (a mesma do caminho sem ferramentas), e o interpretador só
recebe a resposta depois de `</think>`, para não confundir uma menção no raciocínio com chamada. Os eventos
`raciocinio` passam intactos.

@package redline.server.backend
@llmdoc Módulo único de tool use: validação de ferramentas, escolha e histórico, prefixo forçado, conversão de
        valores pelo schema, interpretação incremental de `<tool_call>` com queda para texto, chamada única e o
        envoltório de eventos usado por MotorSimulado e MotorReal. Os tradutores Anthropic e OpenAI usam as
        validações e a serialização daqui.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass
from typing import Any, Iterator

from .reasoning import separar_raciocinio, sufixo_parcial

ABERTURA_CHAMADA = "<tool_call>"
FECHAMENTO_CHAMADA = "</tool_call>"
ABERTURA_PARAMETRO = "<parameter="
FECHAMENTO_PARAMETRO = "</parameter>"
TIPOS_ESCOLHA = ("auto", "obrigatoria", "especifica")
TIPOS_JSON = ("integer", "number", "boolean", "object", "array", "null")
TAMANHO_MAX_NOME = 64

_RE_NOME = re.compile(r"[^\s<>]+")
_RE_FUNCAO = re.compile(r"<function=([^>\n]+)>(.*)</function>", re.DOTALL)


class ErroInterpretacao(ValueError):
    """Trecho gerado entre `<tool_call>` e `</tool_call>` que não vira chamada estruturada.

    @llmdoc Levantado por `interpretar_chamada` e `converter_valor`; o interpretador o captura e devolve o trecho
            como texto, guardando a mensagem em `diagnosticos`. A mensagem vai ao Registro: nunca leva o valor
            gerado, só o motivo e nomes (de função e de parâmetro) passados por `_nome_curto`.
    """


@dataclass(frozen=True)
class PreparoFerramentas:
    """Ferramentas de um pedido já validadas.

    @llmdoc `ferramentas` vai ao template como `tools` (None quando o pedido não tem ferramentas); `esquemas` mapeia
            nome → schema `parameters` (None quando a ferramenta não declara parâmetros); `prefixo` é o texto que
            força o começo da resposta do assistente (vazio na escolha automática); `chamada_unica` limita a
            resposta a uma chamada (as demais são descartadas pelo interpretador).
    """

    ferramentas: list | None
    esquemas: dict
    prefixo: str
    chamada_unica: bool


def _nome_curto(nome: str) -> str:
    """Nome de função ou de parâmetro pronto para ir a um diagnóstico.

    @param nome nome como o modelo escreveu.
    @return str o nome entre aspas (`repr`), cortado em `TAMANHO_MAX_NOME` caracteres com `…` no fim.
    @llmdoc O diagnóstico vai ao Registro; um nome inventado pelo modelo pode ser longo, então é encurtado.
    """
    if len(nome) > TAMANHO_MAX_NOME:
        nome = nome[:TAMANHO_MAX_NOME] + "…"
    return repr(nome)


def serializar_argumentos(argumentos: dict) -> str:
    """Serializa os argumentos de uma chamada como texto JSON para as APIs.

    @param argumentos argumentos convertidos de um evento `chamada`.
    @return str JSON do objeto (UTF-8 sem escapes, como o resto das respostas).
    @throws ValueError argumento com número não finito (`NaN`, `Infinity`), que não é JSON válido.
    @llmdoc `converter_valor` já recusa não finitos; aqui `allow_nan=False` garante que um não finito nunca saia
            calado numa resposta. Usado pelos tradutores Anthropic e OpenAI.
    """
    return json.dumps(argumentos, ensure_ascii=False, allow_nan=False)


def ferramenta_template(nome: Any, descricao: Any, parametros: Any) -> dict:
    """Monta uma ferramenta na forma que o chat template consome.

    @param nome nome da função.
    @param descricao descrição da função, ou None quando não há.
    @param parametros JSON Schema dos argumentos, ou None quando não há.
    @return dict `{"type": "function", "function": {"name", "description"?, "parameters"?}}`.
    @llmdoc Só monta; a validação é de `validar_ferramentas`. Campos None ficam fora, porque o template serializa a
            ferramenta inteira com `tojson` e um `null` apareceria no prompt.
    """
    funcao = {"name": nome}
    if descricao is not None:
        funcao["description"] = descricao
    if parametros is not None:
        funcao["parameters"] = parametros
    return {"type": "function", "function": funcao}


def validar_ferramentas(ferramentas: Any) -> dict:
    """Confere a lista de ferramentas do pedido e devolve o schema de cada uma.

    @param ferramentas lista na forma de `ferramenta_template`.
    @return dict nome → schema `parameters` (dict) ou None.
    @throws ValueError lista vazia ou que não é lista, item fora da forma, nome inválido ou repetido, descrição que não
            é texto ou `parameters` que não é objeto.
    @llmdoc O nome não pode ter espaço, `<` nem `>`, porque iria dentro de `<function=NOME>` e quebraria a leitura.
    """
    if not isinstance(ferramentas, list) or not ferramentas:
        raise ValueError("the tool list must be a non-empty list")
    esquemas = {}
    for indice, ferramenta in enumerate(ferramentas):
        funcao = ferramenta.get("function") if isinstance(ferramenta, dict) and ferramenta.get("type") == "function" else None
        if not isinstance(funcao, dict):
            raise ValueError(f"tool {indice}: expected {{\"type\": \"function\", \"function\": {{...}}}}")
        nome = funcao.get("name")
        if not isinstance(nome, str) or not _RE_NOME.fullmatch(nome):
            raise ValueError(f"tool {indice}: name must be a non-empty string without spaces, '<' or '>'")
        if nome in esquemas:
            raise ValueError(f"tool {indice}: duplicate name: {nome}")
        if funcao.get("description") is not None and not isinstance(funcao["description"], str):
            raise ValueError(f"tool {indice}: description must be a string")
        parametros = funcao.get("parameters")
        if parametros is not None and not isinstance(parametros, dict):
            raise ValueError(f"tool {indice}: parameters must be a JSON Schema object")
        esquemas[nome] = parametros
    return esquemas


def _prefixo_forcado(escolha: Any, esquemas: dict) -> str:
    """Texto que força o começo da resposta conforme a escolha de ferramenta.

    @param escolha `{"tipo": "auto"|"obrigatoria"|"especifica", "nome"?}`.
    @param esquemas nomes das ferramentas válidas.
    @return str vazio (auto), `<tool_call>\\n` (obrigatória) ou `<tool_call>\\n<function=NOME>\\n` (específica).
    @throws ValueError escolha fora da forma ou ferramenta específica que não está na lista.
    @llmdoc É o mesmo começo que o template escreve ao re-renderizar uma chamada do histórico.
    """
    if not isinstance(escolha, dict) or escolha.get("tipo") not in TIPOS_ESCOLHA:
        raise ValueError(f"the tool choice must be {{\"tipo\": {' | '.join(TIPOS_ESCOLHA)}}}")
    if escolha["tipo"] == "auto":
        return ""
    if escolha["tipo"] == "obrigatoria":
        return ABERTURA_CHAMADA + "\n"
    nome = escolha.get("nome")
    if nome not in esquemas:
        raise ValueError(f"tool choice: the tool {nome!r} is not in the tool list")
    return f"{ABERTURA_CHAMADA}\n<function={nome}>\n"


def preparar_ferramentas(pedido: dict) -> PreparoFerramentas:
    """Valida `ferramentas` e `escolha_ferramenta` de um pedido.

    @param pedido dict do contrato do motor.
    @return PreparoFerramentas pronto para o template e para o interpretador.
    @throws ValueError ferramentas inválidas, escolha inválida, escolha que exige chamada sem ferramentas ou
            `chamada_unica` que não é booleano.
    @llmdoc `escolha_ferramenta` ausente ou None é a escolha automática e `chamada_unica` ausente é falso (contrato em
            motor/base.py). Usado pelos motores (na geração e na contagem de tokens) e, para recusar cedo com 400,
            pelos tradutores.
    """
    ferramentas = pedido.get("ferramentas")
    escolha = pedido.get("escolha_ferramenta")
    if escolha is None:
        escolha = {"tipo": "auto"}
    chamada_unica = pedido.get("chamada_unica", False)
    if not isinstance(chamada_unica, bool):
        raise ValueError("the single-call flag must be a boolean")
    if ferramentas is None:
        if escolha != {"tipo": "auto"}:
            raise ValueError("a tool choice other than auto requires the tool list")
        return PreparoFerramentas(None, {}, "", chamada_unica)
    esquemas = validar_ferramentas(ferramentas)
    return PreparoFerramentas(ferramentas, esquemas, _prefixo_forcado(escolha, esquemas), chamada_unica)


def validar_historico(mensagens: list[dict]) -> None:
    """Confere as chamadas do assistente e a associação das mensagens `tool` por ID.

    @param mensagens lista do contrato (`papel`, `conteudo`, `chamadas`?, `id_chamada`?).
    @return None
    @throws ValueError chamadas fora do assistente ou malformadas (ID vazio ou repetido, nome inválido, argumentos
            que não são objeto) e mensagem `tool` sem `id_chamada` ou com ID que não pertence à última mensagem do
            assistente com chamadas (ou cujo resultado já veio).
    @llmdoc Mesma regra das APIs Anthropic e OpenAI: cada resultado responde a uma chamada pendente do turno
            anterior do assistente. Uma mensagem do assistente sem chamadas encerra as pendências.
    """
    pendentes: set[str] = set()
    for indice, mensagem in enumerate(mensagens):
        papel = mensagem.get("papel")
        chamadas = mensagem.get("chamadas")
        if chamadas is not None:
            if papel != "assistant":
                raise ValueError(f"message {indice}: only assistant messages carry tool calls")
            if not isinstance(chamadas, list) or not chamadas:
                raise ValueError(f"message {indice}: tool calls must be a non-empty list")
            ids = set()
            for posicao, chamada in enumerate(chamadas):
                onde = f"message {indice}, tool call {posicao}"
                if not isinstance(chamada, dict):
                    raise ValueError(f"{onde}: must be an object")
                if not isinstance(chamada.get("id"), str) or not chamada["id"] or chamada["id"] in ids:
                    raise ValueError(f"{onde}: id must be a non-empty string, unique in the message")
                if not isinstance(chamada.get("nome"), str) or not _RE_NOME.fullmatch(chamada["nome"]):
                    raise ValueError(f"{onde}: name must be a non-empty string without spaces, '<' or '>'")
                if not isinstance(chamada.get("argumentos"), dict):
                    raise ValueError(f"{onde}: arguments must be an object")
                ids.add(chamada["id"])
            pendentes = ids
        elif papel == "assistant":
            pendentes = set()
        if papel == "tool":
            id_chamada = mensagem.get("id_chamada")
            if not isinstance(id_chamada, str) or id_chamada not in pendentes:
                raise ValueError(f"message {indice}: tool call id {id_chamada!r} does not match a pending call of "
                                 "the last assistant message")
            pendentes.discard(id_chamada)


def _tipo_do_valor(valor: Any) -> str:
    """Tipo JSON Schema de um valor JSON decodificado.

    @param valor valor de `enum` ou `const` de um schema.
    @return str um de `TIPOS_JSON` ou `string`.
    @throws ValueError valor que não vem de JSON (o schema chegou por JSON, então isso é quebra de contrato).
    @llmdoc Booleano é testado antes de inteiro (em Python, bool é subclasse de int).
    """
    if valor is None:
        return "null"
    if isinstance(valor, bool):
        return "boolean"
    if isinstance(valor, int):
        return "integer"
    if isinstance(valor, float):
        return "number"
    if isinstance(valor, str):
        return "string"
    if isinstance(valor, dict):
        return "object"
    if isinstance(valor, list):
        return "array"
    raise ValueError(f"enum/const value outside JSON: {type(valor).__name__}")


def _valores_permitidos(esquema: Any) -> list | None:
    """Valores que o schema permite por `const` ou `enum`.

    @param esquema schema do parâmetro (dict) ou None.
    @return list | None `[const]`, a lista `enum`, ou None quando o schema não restringe os valores.
    @llmdoc `const` vence `enum` quando os dois aparecem (o valor tem de ser o `const` de qualquer jeito).
    """
    if not isinstance(esquema, dict):
        return None
    if "const" in esquema:
        return [esquema["const"]]
    if isinstance(esquema.get("enum"), list):
        return esquema["enum"]
    return None


def _tipos_do_esquema(esquema: Any) -> list[str]:
    """Tipos JSON Schema aceitos por um schema de parâmetro.

    @param esquema schema do parâmetro (dict) ou None.
    @return list[str] tipos de `type` (texto ou lista); sem `type`, os tipos dos valores de `const`/`enum` ou, sem
            eles, a união dos tipos de `anyOf`/`oneOf`.
    @throws ErroInterpretacao `anyOf`/`oneOf` presente que não é lista (schema malformado vindo do cliente).
    @llmdoc Lista vazia significa schema sem tipo declarado: o valor fica texto. O erro sobe como ErroInterpretacao,
            que o interpretador transforma em texto com diagnóstico, nunca como TypeError solto no gerador.
    """
    if not isinstance(esquema, dict):
        return []
    tipo = esquema.get("type")
    if isinstance(tipo, str):
        return [tipo]
    if isinstance(tipo, list):
        return [item for item in tipo if isinstance(item, str)]
    tipos: list[str] = []
    permitidos = _valores_permitidos(esquema)
    if permitidos is not None:
        for valor in permitidos:
            if _tipo_do_valor(valor) not in tipos:
                tipos.append(_tipo_do_valor(valor))
        return tipos
    for chave in ("anyOf", "oneOf"):
        subesquemas = esquema.get(chave)
        if subesquemas is None:
            continue
        if not isinstance(subesquemas, list):
            raise ErroInterpretacao(f"schema `{chave}` is not a list")
        for subesquema in subesquemas:
            tipos.extend(item for item in _tipos_do_esquema(subesquema) if item not in tipos)
    return tipos


def _finito(valor: Any) -> bool:
    """Diz se um valor JSON decodificado não tem número não finito, em qualquer nível.

    @param valor valor vindo de `json.loads`.
    @return bool falso se algum número (mesmo dentro de objeto ou lista) for `NaN` ou infinito.
    @llmdoc `json.loads` aceita `NaN`, `Infinity` e `-Infinity` e transforma `1e999` em infinito; nada disso é JSON
            válido na saída das APIs.
    """
    if isinstance(valor, float):
        return math.isfinite(valor)
    if isinstance(valor, dict):
        return all(_finito(item) for item in valor.values())
    if isinstance(valor, list):
        return all(_finito(item) for item in valor)
    return True


def _igual_json(valor: Any, permitido: Any) -> bool:
    """Igualdade de valores JSON para conferir `enum` e `const`.

    @param valor valor convertido.
    @param permitido item de `enum` ou o `const`.
    @return bool
    @llmdoc Booleano não é igual a número (em Python, `True == 1`); `1` e `1.0` são iguais, como no JSON Schema.
    """
    return valor == permitido and isinstance(valor, bool) == isinstance(permitido, bool)


def _tem_tipo(valor: Any, tipo: str) -> bool:
    """Diz se um valor JSON decodificado é do tipo JSON Schema dado.

    @param valor valor vindo de `json.loads`.
    @param tipo um de `TIPOS_JSON`.
    @return bool
    @llmdoc Booleano não conta como inteiro nem número (em Python, bool é subclasse de int).
    """
    if tipo == "integer":
        return isinstance(valor, int) and not isinstance(valor, bool)
    if tipo == "number":
        return isinstance(valor, (int, float)) and not isinstance(valor, bool)
    if tipo == "boolean":
        return isinstance(valor, bool)
    if tipo == "object":
        return isinstance(valor, dict)
    if tipo == "array":
        return isinstance(valor, list)
    return tipo == "null" and valor is None


def converter_valor(texto: str, esquema: Any) -> Any:
    """Converte o texto de um `<parameter=...>` pelo tipo do schema.

    @param texto valor como o modelo escreveu (sem as quebras de linha que o formato põe em volta).
    @param esquema schema do parâmetro, ou None.
    @return Any texto (tipo `string` ou sem tipo) ou o valor JSON do tipo pedido.
    @throws ErroInterpretacao valor que não é JSON finito do tipo pedido (e o schema não aceita texto), valor fora
            de `enum`/`const` ou tipo desconhecido. A mensagem nunca cita o valor.
    @llmdoc Com união de tipos (`["integer", "string"]`), tenta os tipos JSON e cai para texto se `string` for aceito;
            com `enum`/`const`, vale o primeiro candidato (JSON, depois texto) que pertencer a eles.
    """
    tipos = _tipos_do_esquema(esquema)
    nao_texto = [tipo for tipo in tipos if tipo != "string"]
    desconhecidos = [tipo for tipo in nao_texto if tipo not in TIPOS_JSON]
    if desconhecidos:
        raise ErroInterpretacao(f"unknown schema type: {', '.join(desconhecidos)}")
    candidatos = []
    motivo = f"value is not {' or '.join(nao_texto)}"
    if nao_texto:
        try:
            valor = json.loads(texto)
        except ValueError:
            # JSONDecodeError e o ValueError do limite de dígitos de inteiro (CPython ≥ 3.11) caem no mesmo motivo.
            pass
        else:
            if not _finito(valor):
                motivo = "value with a non-finite number (NaN or Infinity)"
            elif any(_tem_tipo(valor, tipo) for tipo in nao_texto):
                candidatos.append(valor)
    if not nao_texto or "string" in tipos:
        candidatos.append(texto)
    if not candidatos:
        raise ErroInterpretacao(motivo)
    permitidos = _valores_permitidos(esquema)
    for candidato in candidatos:
        if permitidos is None or any(_igual_json(candidato, item) for item in permitidos):
            return candidato
    raise ErroInterpretacao("value outside the schema enum/const")


def interpretar_chamada(trecho: str, esquemas: dict) -> tuple[str, dict]:
    """Interpreta um trecho completo `<tool_call>...</tool_call>`.

    @param trecho texto que começa em `<tool_call>` e termina em `</tool_call>`.
    @param esquemas nome → schema `parameters` das ferramentas do pedido.
    @return tuple (nome da função, argumentos convertidos).
    @throws ErroInterpretacao bloco `<function=...>` ausente ou com texto fora dos parâmetros, função desconhecida,
            parâmetro sem fechamento, sem nome, repetido ou fora do schema, ou valor que não converte (a mensagem
            cita a função e o parâmetro, nunca o valor).
    @llmdoc O formato põe uma quebra de linha antes e depois de cada valor; só essas duas são retiradas. Parâmetro fora
            de `properties` só é aceito se o schema não declara `properties` ou declara `additionalProperties`.
            Parâmetro obrigatório ausente não é conferido aqui: o cliente valida a entrada da ferramenta.
    """
    interno = trecho[len(ABERTURA_CHAMADA):len(trecho) - len(FECHAMENTO_CHAMADA)].strip()
    casado = _RE_FUNCAO.fullmatch(interno)
    if casado is None:
        raise ErroInterpretacao("<function=...>...</function> block missing or surrounded by text")
    nome = casado.group(1).strip()
    if nome not in esquemas:
        raise ErroInterpretacao(f"unknown function: {_nome_curto(nome)}")
    esquema = esquemas[nome] or {}
    propriedades = esquema.get("properties")
    adicionais = esquema.get("additionalProperties", False)
    corpo = casado.group(2)
    argumentos: dict = {}
    posicao = 0
    while True:
        while posicao < len(corpo) and corpo[posicao].isspace():
            posicao += 1
        if posicao == len(corpo):
            return nome, argumentos
        if not corpo.startswith(ABERTURA_PARAMETRO, posicao):
            raise ErroInterpretacao(f"text outside <parameter=...> in function {_nome_curto(nome)}")
        fim_nome = corpo.find(">", posicao)
        if fim_nome < 0:
            raise ErroInterpretacao(f"<parameter= without '>' in function {_nome_curto(nome)}")
        parametro = corpo[posicao + len(ABERTURA_PARAMETRO):fim_nome].strip()
        if not parametro or "\n" in parametro:
            raise ErroInterpretacao(f"parameter without a valid name in function {_nome_curto(nome)}")
        fim_valor = corpo.find(FECHAMENTO_PARAMETRO, fim_nome + 1)
        onde = f"parameter {_nome_curto(parametro)} of function {_nome_curto(nome)}"
        if fim_valor < 0:
            raise ErroInterpretacao(f"{onde} without </parameter>")
        if parametro in argumentos:
            raise ErroInterpretacao(f"{onde} repeated")
        if isinstance(propriedades, dict) and parametro in propriedades:
            esquema_parametro = propriedades[parametro]
        elif not isinstance(propriedades, dict) or adicionais is True:
            esquema_parametro = None
        elif isinstance(adicionais, dict):
            esquema_parametro = adicionais
        else:
            raise ErroInterpretacao(f"{onde} outside the schema")
        valor = corpo[fim_nome + 1:fim_valor]
        if valor.startswith("\n"):
            valor = valor[1:]
        if valor.endswith("\n"):
            valor = valor[:-1]
        try:
            argumentos[parametro] = converter_valor(valor, esquema_parametro)
        except ErroInterpretacao as erro:
            raise ErroInterpretacao(f"{onde}: {erro}") from erro
        posicao = fim_valor + len(FECHAMENTO_PARAMETRO)


class InterpretadorChamadas:
    """Interpretação incremental da resposta gerada (já sem o raciocínio) em texto e chamadas de ferramenta.

    @llmdoc Dois modos: `texto` (repassa até `<tool_call>`, retendo um
            começo parcial da tag e os espaços do fim) e `chamada` (retém até `</tool_call>`). Os espaços entre o
            texto e uma chamada e entre chamadas são descartados, como o template faz ao re-renderizar
            (`content|trim`), e também os do fim da resposta depois de uma chamada. Exceção: o texto que vem depois
            de uma ou mais chamadas, quando já saiu texto antes delas, começa com os espaços que o modelo gerou
            logo antes dele, para que quem junta os deltas (o `content` da OpenAI) não cole os dois trechos.
    """

    def __init__(self, esquemas: dict, prefixo: str = "", chamada_unica: bool = False) -> None:
        """Prepara o interpretador.

        @param esquemas nome → schema `parameters` das ferramentas do pedido (não vazio).
        @param prefixo texto que já está no fim do prompt e abre a resposta (chamada forçada); é tratado como o
               começo do texto gerado, sem ser entregue enquanto vira chamada.
        @param chamada_unica verdadeiro quando o pedido aceita no máximo uma chamada: as chamadas válidas depois da
               primeira são descartadas, com o motivo em `diagnosticos`.
        @return None
        @throws ValueError sem ferramentas.
        @llmdoc `chamadas` conta as chamadas emitidas e `diagnosticos` guarda o motivo de cada queda para texto ou
                descarte.
        """
        if not esquemas:
            raise ValueError("call interpreter requires at least one tool")
        self.esquemas = esquemas
        self.chamada_unica = chamada_unica
        self.chamadas = 0
        self.diagnosticos: list[str] = []
        self._buffer = prefixo
        self._prefixo_inicial = prefixo
        self._modo = "texto"
        self._apos_chamada = False
        self._houve_texto = False
        self._espacos_antes = ""

    def aceitar_chamada_nativa(self, evento: dict) -> list[dict]:
        """Valida e encaminha uma chamada nativa emitida pelo motor (ex.: Mistral 5 `[TOOL_CALLS]`).

        @param evento Evento `{"tipo": "chamada", "id", "nome", "argumentos"}` vindo do motor.
        @return list[dict] Lista contendo a chamada validada, um evento `texto` de fallback em caso de
                função desconhecida/argumentos fora do schema, ou vazia se descartada por `chamada_unica`.
        @llmdoc Descarta o prefixo ChatML `<tool_call>...` eventualmente semeado para chamada forçada
                quando o motor já entregou a chamada nativa estruturada (evitando texto espúrio em
                `concluir()`), valida nome e chaves/tipos contra `self.esquemas` e impõe `chamada_unica`.
        """
        eventos: list[dict] = []
        if self._prefixo_inicial and self._buffer == self._prefixo_inicial:
            self._buffer = ""
            self._prefixo_inicial = ""
            self._modo = "texto"
        elif self._buffer:
            self._entregar(eventos, self._buffer.rstrip())
            self._buffer = ""
            self._modo = "texto"

        nome = str(evento.get("nome") or "").strip()
        args_brutos = evento.get("argumentos")
        call_id = str(evento.get("id") or "") or uuid.uuid4().hex[:24]

        def _fallback_texto(motivo: str) -> list[dict]:
            self.diagnosticos.append(motivo)
            try:
                args_str = json.dumps(args_brutos, ensure_ascii=False) if args_brutos is not None else ""
            except (TypeError, ValueError):
                args_str = str(args_brutos)
            bruto = f"{nome}({args_str})" if nome else args_str
            self._entregar(eventos, bruto)
            return eventos

        if nome not in self.esquemas:
            return _fallback_texto(f"unknown function: {_nome_curto(nome)}")
        if not isinstance(args_brutos, dict) or not _finito(args_brutos):
            return _fallback_texto(f"invalid arguments for function {_nome_curto(nome)}")

        esquema = self.esquemas[nome] or {}
        propriedades = esquema.get("properties")
        adicionais = esquema.get("additionalProperties", False)
        argumentos: dict = {}
        for parametro, valor in args_brutos.items():
            if not isinstance(parametro, str) or not parametro.strip():
                return _fallback_texto(f"invalid parameter name in function {_nome_curto(nome)}")
            onde = f"parameter {_nome_curto(parametro)} of function {_nome_curto(nome)}"
            if isinstance(propriedades, dict) and parametro in propriedades:
                esquema_parametro = propriedades[parametro]
            elif not isinstance(propriedades, dict) or adicionais is True:
                esquema_parametro = None
            elif isinstance(adicionais, dict):
                esquema_parametro = adicionais
            else:
                return _fallback_texto(f"{onde} outside the schema")
            if isinstance(esquema_parametro, dict):
                try:
                    tipos = _tipos_do_esquema(esquema_parametro)
                except ErroInterpretacao as erro:
                    return _fallback_texto(f"{onde}: {erro}")
                if tipos and not any(_tem_tipo(valor, tipo) for tipo in tipos):
                    if isinstance(valor, str):
                        try:
                            valor = converter_valor(valor, esquema_parametro)
                        except ErroInterpretacao as erro:
                            return _fallback_texto(f"{onde}: {erro}")
                    else:
                        return _fallback_texto(f"{onde}: value type outside schema")
                try:
                    permitidos = _valores_permitidos(esquema_parametro)
                except ErroInterpretacao as erro:
                    return _fallback_texto(f"{onde}: {erro}")
                if permitidos is not None and not any(_igual_json(valor, item) for item in permitidos):
                    return _fallback_texto(f"{onde}: value outside the schema enum/const")
            argumentos[parametro] = valor

        self._apos_chamada = True
        if self.chamada_unica and self.chamadas:
            self.diagnosticos.append(
                f"call to function {_nome_curto(nome)} discarded: the request accepts at most one call"
            )
            return eventos
        self.chamadas += 1
        eventos.append({"tipo": "chamada", "id": call_id, "nome": nome, "argumentos": argumentos})
        return eventos

    def alimentar(self, delta: str) -> list[dict]:
        """Acrescenta um pedaço de texto gerado.

        @param delta texto novo.
        @return list[dict] eventos `texto` e `chamada` liberados por este pedaço.
        @llmdoc Pode não liberar nada enquanto o fim do texto puder ser começo de tag ou estiver dentro de chamada.
        """
        self._buffer += delta
        return self._processar(final=False)

    def concluir(self) -> list[dict]:
        """Fecha a interpretação no fim da geração.

        @return list[dict] eventos restantes; chamada sem `</tool_call>` volta como texto com diagnóstico.
        @llmdoc Depois de alguma chamada, espaços finais são descartados; sem chamada, o texto sai inteiro.
        """
        return self._processar(final=True)

    def _entregar(self, eventos: list[dict], texto: str) -> None:
        """Acrescenta um evento `texto`, tirando os espaços iniciais logo depois de uma chamada que abriu a resposta.

        @param eventos lista de saída.
        @param texto texto a entregar.
        @return None
        @llmdoc Texto vazio não gera evento. Depois de chamada, os espaços iniciais só ficam quando já saiu texto
                antes (eles separam os dois trechos); sem texto antes, não há o que separar. Os espaços logo depois
                de `</think>` já caíram no separador de raciocínio.
        """
        if self._apos_chamada and not self._houve_texto:
            texto = texto.lstrip()
        if texto:
            self._apos_chamada = False
            self._houve_texto = True
            eventos.append({"tipo": "texto", "delta": texto})

    def _cair_para_texto(self, eventos: list[dict], trecho: str, motivo: str) -> None:
        """Devolve como texto um trecho de chamada que não pôde ser interpretado.

        @param eventos lista de saída.
        @param trecho trecho retido (desde `<tool_call>`).
        @param motivo descrição da falha.
        @return None
        @llmdoc O motivo vai para `diagnosticos`, que o envoltório põe no evento `fim`. Os espaços que precediam a
                tag voltam junto, para o texto sair igual ao gerado.
        """
        self.diagnosticos.append(motivo)
        self._entregar(eventos, self._espacos_antes + trecho)

    def _processar(self, final: bool) -> list[dict]:
        """Avança a máquina de modos sobre o texto retido.

        @param final verdadeiro no fim da geração (nada mais fica retido).
        @return list[dict] eventos liberados.
        @llmdoc Cada volta do laço consome uma tag completa ou libera o que é seguro e para. Chamada válida descartada
                por `chamada_unica` some do texto como uma chamada emitida (inclusive para os espaços em volta).
        """
        eventos: list[dict] = []
        while self._buffer:
            if self._modo == "texto":
                posicao = self._buffer.find(ABERTURA_CHAMADA)
                if posicao >= 0:
                    antes = self._buffer[:posicao].rstrip()
                    self._espacos_antes = self._buffer[len(antes):posicao]
                    self._entregar(eventos, antes)
                    self._buffer = self._buffer[posicao:]
                    self._modo = "chamada"
                    continue
                if final:
                    self._entregar(eventos, self._buffer.rstrip() if self.chamadas else self._buffer)
                    self._buffer = ""
                    break
                seguro = self._buffer[:len(self._buffer) - sufixo_parcial(self._buffer, ABERTURA_CHAMADA)].rstrip()
                self._entregar(eventos, seguro)
                self._buffer = self._buffer[len(seguro):]
                break
            posicao = self._buffer.find(FECHAMENTO_CHAMADA)
            if posicao < 0:
                if final:
                    self._cair_para_texto(eventos, self._buffer, "call without </tool_call> at the end of generation")
                    self._buffer = ""
                break
            corte = posicao + len(FECHAMENTO_CHAMADA)
            trecho, self._buffer = self._buffer[:corte], self._buffer[corte:]
            self._modo = "texto"
            try:
                nome, argumentos = interpretar_chamada(trecho, self.esquemas)
            except ErroInterpretacao as erro:
                self._cair_para_texto(eventos, trecho, str(erro))
                continue
            self._apos_chamada = True
            if self.chamada_unica and self.chamadas:
                self.diagnosticos.append(f"call to function {_nome_curto(nome)} discarded: the request accepts at "
                                         "most one call")
                continue
            eventos.append({"tipo": "chamada", "id": uuid.uuid4().hex[:24], "nome": nome, "argumentos": argumentos})
            self.chamadas += 1
        return eventos


def interpretar_eventos(eventos: Iterator[dict], preparo: PreparoFerramentas,
                        raciocinio_aberto: bool) -> Iterator[dict]:
    """Envolve os eventos de um motor: separa o raciocínio e interpreta as chamadas de ferramenta na resposta.

    @param eventos gerador de eventos do contrato (texto cru do modelo nos eventos `texto`, sem `chamada`).
    @param preparo ferramentas do pedido já validadas.
    @param raciocinio_aberto verdadeiro quando o prompt termina com `<think>` aberto.
    @return Iterator[dict] os eventos de `raciocinio.separar_raciocinio`, com os `texto` da resposta trocados pelos
            eventos do interpretador (`texto` e `chamada`) e o `fim` com motivo `chamada` (quando houve chamada e a
            geração não parou por `max_tokens`) e `diagnostico_ferramentas` (lista de motivos de queda para texto e
            de descarte por `chamada_unica`, só quando houve algum).
    @throws ValueError prefixo forçado junto com raciocínio aberto (a chamada forçada desliga o raciocínio no
            template), levantado no primeiro `next()`.
    @llmdoc Sem ferramentas, só separa o raciocínio. Fechar este gerador fecha o do motor (o motor real depende
            disso para concluir o protocolo com o residente).
    """
    if preparo.prefixo and raciocinio_aberto:
        eventos.close()
        raise ValueError("forced call requires reasoning closed in the prompt")
    eventos = separar_raciocinio(eventos, raciocinio_aberto)
    if not preparo.esquemas:
        yield from eventos
        return
    interpretador = InterpretadorChamadas(preparo.esquemas, preparo.prefixo, preparo.chamada_unica)
    try:
        for evento in eventos:
            tipo = evento.get("tipo")
            if tipo == "texto":
                yield from interpretador.alimentar(evento["delta"])
            elif tipo == "chamada":
                yield from interpretador.aceitar_chamada_nativa(evento)
            elif tipo == "fim":
                yield from interpretador.concluir()
                fim = dict(evento)
                if interpretador.chamadas and fim["motivo"] != "max_tokens":
                    fim["motivo"] = "chamada"
                elif not interpretador.chamadas and fim.get("motivo") == "chamada":
                    fim["motivo"] = "fim_turno"
                if interpretador.diagnosticos:
                    fim["diagnostico_ferramentas"] = list(interpretador.diagnosticos)
                yield fim
            else:
                yield evento
    finally:
        eventos.close()
