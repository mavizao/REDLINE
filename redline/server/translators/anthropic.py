"""Tradutor da API Anthropic Messages para o motor local do servidor redline.

Responsabilidades:
- Registrar `POST /v1/messages` e `POST /v1/messages/count_tokens` no roteador do núcleo.
- Converter o corpo da API Anthropic (`system`, `messages`, `max_tokens`, `temperature`,
  `stop_sequences`, `stream`, `metadata`, `tools`, `tool_choice`, `thinking`) no `pedido` do motor.
- Devolver a resposta no formato Anthropic, fora de fluxo (JSON) ou em fluxo (SSE com
  `message_start`, `content_block_start`, `ping`, `content_block_delta`, `content_block_stop`,
  `message_delta` e `message_stop`).
- Responder erros no formato `{"type": "error", "error": {"type", "message"}}`.

Ferramentas (tool use):
- `tools` (ferramentas próprias, com `name`, `description` e `input_schema`) vira `ferramentas` do pedido, na forma
  do chat template (`{"type": "function", "function": {"name", "description", "parameters"}}`). Ferramentas de
  servidor da Anthropic (`type` diferente de `custom`, como `web_search_...` ou `bash_...`) são recusadas com 400.
- `tool_choice`: `auto` (ou ausente, ou nulo) passa as ferramentas; `none` não as passa ao template (mas `tools`
  continua validado, 400 se malformado); `any` vira escolha obrigatória e `tool` vira escolha específica (o motor
  força o começo da resposta com `<tool_call>`). Ferramenta específica que não está em `tools` é 400.
  `disable_parallel_tool_use: true` vira `chamada_unica`: só o primeiro `tool_use` sai, as demais chamadas são
  descartadas e o descarte vai ao `diagnostico_ferramentas` do Registro; `stop_reason` continua `tool_use`.
- Histórico estruturado: blocos `tool_use` do assistente viram `chamadas` da mensagem do assistente; cada
  `tool_result` vira uma mensagem `tool` com `id_chamada`, na ordem dos blocos (texto do usuário depois de
  resultados vira mensagem `user` seguinte). `tool_result` com `is_error` leva o prefixo `PREFIXO_ERRO_FERRAMENTA`,
  porque o template não tem campo de erro. A associação por ID é conferida (400 se não casar).
- Resposta: cada evento `chamada` do motor vira bloco `tool_use` (`id` = `toolu_` + ID do motor, `name`, `input`);
  `stop_reason` é `tool_use` quando o motor termina com motivo `chamada`. Em fluxo, o bloco sai como
  `content_block_start` (com `input: {}`), um `content_block_delta` `input_json_delta` com o JSON inteiro em
  `partial_json` e `content_block_stop`, com índices crescentes junto com os blocos de texto. Os argumentos passam
  por `serializar_argumentos` (sem `NaN` nem `Infinity`) nos dois modos; um não finito vira erro `api_error`.
  Texto gerado depois de chamadas, quando já houve texto antes, vira um bloco `text` que começa com os espaços que
  o modelo gerou antes dele.
- Blocos `thinking` e `redacted_thinking` do histórico são descartados (o template não os re-renderiza).
- Mensagens com `role` `system` dentro de `messages` anteriores à primeira mensagem de conversa (`user`/`assistant`)
  têm seus textos concatenados ao campo `system` inicial; mensagens `system` tardias (após o início da conversa, como
  o contexto do ambiente ou avisos no meio da sessão do Claude Code) permanecem em ordem cronológica em `mensagens`
  com `papel="system"` quando têm texto não vazio, evitando alterar o bloco `system` inicial e invalidar o cache de
  prefixo KV em conversas longas.
- Blocos `tool_addition` dessas mensagens (mudança de ferramentas no meio da conversa, betas
  `mid-conversation-tool-changes-2026-07-01` e `inline-tools-2026-09-15`) entram na lista de ferramentas do pedido,
  depois das de `tools` e na ordem em que aparecem em `messages`: `tool_definition` acrescenta a definição (a mesma
  definição repetida não muda nada; outra definição com o mesmo nome é 400) e `tool_reference` precisa nomear uma
  ferramenta de `tools`, que já está no prompt porque o motor não aplica `defer_loading`. `tool_removal` e as
  referências MCP são recusados com 400. Como o template põe as ferramentas no começo do prompt de sistema, a
  ferramenta nova muda o começo do prompt e o motor só reaproveita o prefixo até o fim das ferramentas anteriores.
- Blocos `image` (inclusive dentro de `tool_result`) e `document` são aceitos condicionalmente quando
  `motor_suporta_multimodal` é verdadeiro (apenas dados inline em `base64` ou `text`, com bloqueio SSRF fail-closed
  de `source.type == "url"`, recusa de áudio e sanitização de marcadores visuais em texto não confiável); em motores
  texto-only (`motor_suporta_multimodal` falso), continuam recusados com 400 `invalid_request_error`.

Cabeçalhos `anthropic-version`, `anthropic-beta`, `x-api-key` e `authorization` são aceitos e
ignorados. Qualquer nome de modelo é atendido pelo motor local e ecoado na resposta, menos o id aposentado `redline`,
recusado com 404 `not_found_error` (como a API oficial responde a modelo inexistente) e a lista dos ids válidos
(`catalogo_modelos.recusa_modelo_legado`).
As mensagens de erro devolvidas ao cliente são em inglês (superfície pública REDLINE).

Raciocínio: quando o prompt abre `<think>`, o motor separa o raciocínio do modelo (o que vem antes de `</think>`) em
eventos `raciocinio`, com ou sem ferramentas, que viram um bloco `thinking` (`signature` vazio, porque o motor local
não assina) antes dos blocos `text` e `tool_use`; em fluxo, `content_block_start` com o bloco `thinking` e deltas
`thinking_delta`. Com o raciocínio desligado (`enable_thinking` falso no servidor ou no pedido, ou chamada forçada),
não há bloco `thinking`. O campo `thinking` do corpo decide por pedido (`converter_raciocinio`): `{"type":
"disabled"}` vira `enable_thinking` falso (o template fecha o bloco vazio e o modelo não gera raciocínio); `enabled`
(com `budget_tokens` inteiro de pelo menos 1024, só validado) e `adaptive` viram `enable_thinking` verdadeiro e são
recusados com 400 junto com `tool_choice` `any` ou `tool`; ausente, vale o padrão do servidor (`raciocinio_padrao`
do motor, desligado por padrão: o template fecha o bloco vazio e não há bloco `thinking`).
`count_tokens` conta com o mesmo `thinking`, para casar com o prompt da geração.

Recusa antes da geração: o pedido convertido passa por `motor.conferir_pedido` antes de abrir a resposta; a recusa
(`PedidoInvalido`, como prompt mais `max_tokens` acima do contexto) sai como 400 `invalid_request_error` em JSON,
também com `stream: true`. A recusa que o motor só pode dar depois do início (`recusa_motor`) chega como evento
`error` do fluxo, com o mesmo tipo.

Em fluxo, eventos `fase` do motor (leitura do prompt) geram `ping` adicionais, para manter a conexão viva durante
prefill longo; como o `ping` depende de evento do motor e o `message_start` só sai depois da vez na fila, o fluxo
inteiro passa também por `nucleo.manter_vivo.intercalar_manter_vivo`, que manda o comentário SSE a cada silêncio de
INTERVALO_MANTER_VIVO_S (o perfil de 1.048.576 tokens do Qwen4 tem TTFT de cerca de 27 minutos). Cada bloco de conteúdo abre quando o primeiro delta dele chega (o `thinking` antes do `text`), e um
bloco `text` vazio sai quando não há conteúdo nenhum; assim não fica bloco de texto vazio antes de um `tool_use`.

@package redline.server.translators
@llmdoc Tradutor Anthropic: valida o corpo, converte blocos de texto, ferramentas e (quando
        `motor_suporta_multimodal` é verdadeiro) blocos `image` e `document` inline em `midias` (recusando 400 em
        motores texto-only, em fontes `url` por proteção SSRF e em áudio), confere o pedido no motor antes de
        responder, mapeia o motivo de fim (fim_turno→end_turn, max_tokens→max_tokens, parada→stop_sequence,
        chamada→tool_use) e emite JSON ou SSE com blocos `thinking`, `text` e `tool_use`.
"""

from __future__ import annotations

import base64
import binascii
import inspect
import json
import math
import re
import uuid
from typing import Any, Iterator

from ..backend.base import (
    LIMITE_MIDIA_ITEM_BYTES,
    LIMITE_MIDIA_TOTAL_BYTES,
    MARCADOR_IMAGEM,
    MIMES_IMAGEM_ACEITOS,
    MIMES_PDF_ACEITOS,
    PRESENCE_PENALTY_MAX,
    PRESENCE_PENALTY_MIN,
    PRESENCE_PENALTY_PADRAO_NON_THINKING,
    TEMPERATURA_PADRAO_NON_THINKING,
    TOP_K_PADRAO_NON_THINKING,
    TOP_P_PADRAO_NON_THINKING,
    PedidoInvalido,
    motor_raciocinio_padrao,
    motor_suporta_multimodal,
    numero_finito_ou_none,
    padroes_amostragem_modo,
    sanitizar_marcadores_visao,
)
from ..backend.tools import (ferramenta_template, preparar_ferramentas, serializar_argumentos, validar_ferramentas,
                                 validar_historico)
from ..core.attachments import ErroAnexo, extrair_texto_pdf_ou_sinalizar_escaneado, sanitizar_nome_arquivo
from ..core.model_catalog import id_modelo_ativo, recusa_modelo_legado
from ..core.queue import ErroTrocaModeloEmAndamento
from ..core.keepalive import intercalar_manter_vivo

MOTIVOS = {"fim_turno": "end_turn", "max_tokens": "max_tokens", "parada": "stop_sequence", "chamada": "tool_use"}
"""Mapeamento do motivo de fim do motor para o `stop_reason` da Anthropic."""

STATUS_ERRO = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}
"""Status HTTP de cada tipo de erro Anthropic."""

TEMPERATURA_PADRAO = TEMPERATURA_PADRAO_NON_THINKING
"""Temperatura padrão do servidor (`0.7`, modo Non-thinking com raciocínio desligado por padrão; Thinking usa `1.0`)."""

TOP_P_PADRAO = TOP_P_PADRAO_NON_THINKING
"""Nucleus sampling (`top_p`) padrão do servidor (`0.80`, Non-thinking; Thinking usa `0.95`)."""

TOP_K_PADRAO = TOP_K_PADRAO_NON_THINKING
"""Filtro `top_k` padrão oficial Qwen (`20`) quando omitido (`0` = desabilitado)."""

PRESENCE_PENALTY_PADRAO = PRESENCE_PENALTY_PADRAO_NON_THINKING
"""Penalidade de presença padrão do servidor (`1.5`, Non-thinking; Thinking usa `0.0`)."""

PREFIXO_ID_FERRAMENTA = "toolu_"
"""Prefixo do `id` dos blocos `tool_use` emitidos (o motor gera a parte hexadecimal)."""

PREFIXO_ERRO_FERRAMENTA = "[tool error]\n"
"""Prefixo do conteúdo de um `tool_result` com `is_error`, já que o template não tem campo de erro."""

ESCOLHAS = {"auto": None, "any": {"tipo": "obrigatoria"}}
"""`tool_choice.type` da Anthropic → `escolha_ferramenta` do motor (None = automática; `tool` e `none` à parte)."""

BLOCOS_DE_DELTA = {"texto": "text", "raciocinio": "thinking"}
"""Evento de delta do motor → tipo do bloco Anthropic (o nome do campo do conteúdo é o próprio tipo)."""

DELTAS_SSE = {"text": "text_delta", "thinking": "thinking_delta"}
"""Tipo do bloco Anthropic → tipo do `delta` do `content_block_delta` em fluxo."""


class ErroAnthropic(Exception):
    """Erro que vira resposta no formato de erro da API Anthropic.

    @llmdoc Carrega o `type` Anthropic do erro e a mensagem legível; o status HTTP sai de STATUS_ERRO.
    """

    def __init__(self, tipo: str, mensagem: str) -> None:
        """Guarda o tipo e a mensagem do erro.

        @param tipo Tipo Anthropic do erro (chave de STATUS_ERRO).
        @param mensagem Texto legível do erro.
        @return None
        @throws ValueError Se o tipo não existir em STATUS_ERRO.
        @llmdoc Construtor simples; o tipo precisa existir em STATUS_ERRO.
        """
        super().__init__(mensagem)
        if tipo not in STATUS_ERRO:
            raise ValueError(f"unknown Anthropic error type: {tipo}")
        self.tipo = tipo
        self.mensagem = mensagem


def registrar_rotas(rotas: Any) -> None:
    """Registra as rotas da API Anthropic no roteador do núcleo.

    @param rotas Objeto ou módulo com `registrar(metodo, caminho, funcao)`.
    @return None
    @llmdoc Ponto de entrada do tradutor pedido pelo contrato do servidor.
    """
    rotas.registrar("POST", "/v1/messages", tratar_mensagens)
    rotas.registrar("POST", "/v1/messages/count_tokens", tratar_contagem)


def resposta_erro(tipo: str, mensagem: str) -> dict:
    """Monta a resposta JSON de erro no formato Anthropic.

    @param tipo Tipo Anthropic do erro.
    @param mensagem Texto legível do erro.
    @return dict Resposta do contrato do núcleo (`status`, `cabecalhos`, `json`).
    @llmdoc Usada por todas as rotas para erros fora de fluxo.
    """
    return {
        "status": STATUS_ERRO[tipo],
        "cabecalhos": {"Content-Type": "application/json"},
        "json": {"type": "error", "error": {"type": tipo, "message": mensagem}},
    }


def _bloco_sse(evento: str, dados: dict) -> str:
    """Formata um bloco SSE completo, terminado em linha vazia.

    @param evento Nome do evento SSE.
    @param dados Objeto serializado em `data`.
    @return str Bloco `event:`/`data:` pronto para o núcleo enviar.
    @llmdoc O núcleo espera cada item do iterador já como bloco SSE completo.
    """
    return f"event: {evento}\ndata: {json.dumps(dados, ensure_ascii=False)}\n\n"


def _tipo_do_bloco(bloco: Any, onde: str) -> Any:
    """Confere que o bloco é objeto e devolve o `type` dele.

    @param bloco Bloco de conteúdo Anthropic.
    @param onde Caminho do campo, para a mensagem de erro.
    @return Any Valor de `type`.
    @throws ErroAnthropic Se o bloco não for objeto.
    @llmdoc Primeiro passo de toda leitura de bloco.
    """
    if not isinstance(bloco, dict):
        raise ErroAnthropic("invalid_request_error", f"{onde}: block must be an object")
    return bloco.get("type")


def _texto_do_bloco_text(bloco: dict, onde: str) -> str:
    """Lê o texto de um bloco `text`.

    @param bloco Bloco `text`.
    @param onde Caminho do campo, para a mensagem de erro.
    @return str Texto do bloco.
    @throws ErroAnthropic Se faltar o campo `text` em texto.
    @llmdoc Usado em `system`, nas mensagens e dentro de `tool_result`.
    """
    if not isinstance(bloco.get("text"), str):
        raise ErroAnthropic("invalid_request_error", f"{onde}: text block without a text field")
    return sanitizar_marcadores_visao(bloco["text"])


def _recusar_bloco(tipo: Any, onde: str) -> None:
    """Recusa um bloco que o motor não lê.

    @param tipo `type` do bloco.
    @param onde Caminho do campo, para a mensagem de erro.
    @return None (nunca retorna).
    @throws ErroAnthropic Sempre: mensagem clara para áudio, `image`/`document` em motor texto-only ou tipo desconhecido.
    @llmdoc Ponto único da recusa de blocos.
    """
    if tipo in ("audio", "input_audio"):
        raise ErroAnthropic(
            "invalid_request_error",
            f"{onde}: audio inputs are not supported by this model",
        )
    if tipo in ("image", "document"):
        raise ErroAnthropic(
            "invalid_request_error",
            f"{onde}: '{tipo}' blocks are not supported; the local engine only reads text",
        )
    raise ErroAnthropic("invalid_request_error", f"{onde}: unsupported block type: {tipo}")


def _decodificar_midia_base64(
    dados_b64: Any,
    onde: str,
    controle_bytes: list[int],
    *,
    somar_total: bool = True,
) -> tuple[str, bytes]:
    """Valida e decodifica base64 inline de mídia respeitando limites por item (24 MiB) e total (42 MiB).

    @param dados_b64 Campo `source.data` em base64.
    @param onde Caminho do campo para a mensagem de erro.
    @param controle_bytes Lista `[total_bytes]` compartilhada no pedido.
    @param somar_total Se True, contabiliza os bytes imediatamente no limite total.
    @return Tupla `(b64_normalizado, bytes_decodificados)`.
    @throws ErroAnthropic 400 `invalid_request_error` para base64 inválido, vazio ou acima dos limites.
    @llmdoc Fail-closed antes e depois da decodificação base64.
    """
    if not isinstance(dados_b64, str) or not dados_b64.strip():
        raise ErroAnthropic("invalid_request_error", f"{onde}: required non-empty base64 string")
    b64_limpo = re.sub(r"\s+", "", dados_b64)
    limite_item_mib = LIMITE_MIDIA_ITEM_BYTES // (1024 * 1024)
    limite_total_mib = LIMITE_MIDIA_TOTAL_BYTES // (1024 * 1024)
    limite_b64 = ((LIMITE_MIDIA_ITEM_BYTES + 2) // 3) * 4 + 16
    if len(b64_limpo) > limite_b64:
        raise ErroAnthropic("invalid_request_error", f"{onde}: media item exceeds the {limite_item_mib} MiB limit")
    try:
        bruto = base64.b64decode(b64_limpo, validate=True)
    except (binascii.Error, ValueError) as erro:
        raise ErroAnthropic("invalid_request_error", f"{onde}: invalid base64 payload: {erro}") from erro
    if not bruto:
        raise ErroAnthropic("invalid_request_error", f"{onde}: base64 payload decoded to empty data")
    if len(bruto) > LIMITE_MIDIA_ITEM_BYTES:
        raise ErroAnthropic("invalid_request_error", f"{onde}: media item exceeds the {limite_item_mib} MiB limit")
    if somar_total:
        if controle_bytes[0] + len(bruto) > LIMITE_MIDIA_TOTAL_BYTES:
            raise ErroAnthropic("invalid_request_error", f"{onde}: total media size exceeds the {limite_total_mib} MiB limit")
        controle_bytes[0] += len(bruto)
    return b64_limpo, bruto


def _traduzir_bloco_imagem(bloco: dict, onde: str, midias: list[dict], controle_bytes: list[int]) -> str:
    """Converte um bloco Anthropic `image` (`source.type == 'base64'`) em marcador visual + item em `midias`.

    @param bloco Bloco `image` da API Anthropic.
    @param onde Caminho do campo para mensagens de erro.
    @param midias Lista acumuladora de mídias do pedido.
    @param controle_bytes Acumulador `[total_bytes]` do pedido.
    @return Marcador `MARCADOR_IMAGEM` para inserção na posição exata do bloco.
    @throws ErroAnthropic 400 para `source.type == 'url'` (SSRF fail-closed), MIME não aceito ou base64 inválido.
    @llmdoc Rejeita fontes `url` sem nunca fazer requisição de rede.
    """
    fonte = bloco.get("source")
    if not isinstance(fonte, dict):
        raise ErroAnthropic("invalid_request_error", f"{onde}.source: required field (object)")
    tipo_fonte = fonte.get("type")
    if tipo_fonte == "url":
        raise ErroAnthropic(
            "invalid_request_error",
            f"{onde}: URL image sources are not accepted for security (SSRF protection); use base64 inline data",
        )
    if tipo_fonte != "base64":
        raise ErroAnthropic("invalid_request_error", f"{onde}.source.type: expected 'base64'")
    mime_bruto = fonte.get("media_type")
    if not isinstance(mime_bruto, str) or not mime_bruto.strip():
        raise ErroAnthropic("invalid_request_error", f"{onde}.source.media_type: required field")
    mime = "image/jpeg" if mime_bruto.strip().lower() == "image/jpg" else mime_bruto.strip().lower()
    if mime.startswith("audio/"):
        raise ErroAnthropic("invalid_request_error", f"{onde}: audio inputs are not supported by this model")
    if mime not in MIMES_IMAGEM_ACEITOS:
        raise ErroAnthropic(
            "invalid_request_error",
            f"{onde}.source.media_type: unsupported media_type '{mime}'; accepted: {', '.join(MIMES_IMAGEM_ACEITOS)}",
        )
    b64_limpo, _ = _decodificar_midia_base64(fonte.get("data"), f"{onde}.source.data", controle_bytes)
    midias.append({"tipo": "imagem", "mime": mime, "dados_b64": b64_limpo})
    return MARCADOR_IMAGEM


def _traduzir_bloco_referencia_ferramenta(bloco: dict, onde: str) -> str:
    """Converte um bloco Anthropic `tool_reference` dentro de `tool_result` em texto sanitizado.

    @param bloco Bloco `{"type": "tool_reference", "tool_name": "..."}` (ou `"name"`).
    @param onde Caminho do campo para mensagens de erro.
    @return Marcador textual `[tool_reference: <nome>]` sanitizado contra marcadores visuais reservados.
    @throws ErroAnthropic 400 `invalid_request_error` se o nome da ferramenta faltar ou não for texto não vazio.
    @llmdoc Compatível com o protocolo `ToolSearch` / `advanced-tool-use` do Claude Code: o motor local já inclui
            todas as ferramentas declaradas em `tools` (inclusive `defer_loading: true`) no prompt de sistema,
            portanto a referência no `tool_result` precisa apenas preservar o nome da ferramenta carregada.
    """
    nome_bruto = bloco.get("tool_name")
    if nome_bruto is None:
        nome_bruto = bloco.get("name")
    if not isinstance(nome_bruto, str) or not nome_bruto.strip():
        raise ErroAnthropic("invalid_request_error", f"{onde}: tool_reference block requires a non-empty tool_name")
    nome_limpo = sanitizar_marcadores_visao(nome_bruto.strip())
    return f"[tool_reference: {nome_limpo}]"


def _traduzir_bloco_resultado_busca(bloco: dict, onde: str) -> str:
    """Converte um bloco Anthropic `search_result` inline (usado em `user` e `tool_result`) em texto sanitizado.

    @param bloco Bloco `{"type": "search_result", "source"?, "title"?, "content": [...]}`.
    @param onde Caminho do campo para mensagens de erro.
    @return Texto formatado com cabeçalho opcional (`title`/`source`) e conteúdo textual sanitizado.
    @throws ErroAnthropic 400 `invalid_request_error` se `content` não for texto/lista válida de blocos `text` ou se
            `title`/`source` vierem com tipo não textual.
    @llmdoc Nunca executa busca externa nem requisições de rede: serializa apenas os dados inline já fornecidos.
    """
    titulo = bloco.get("title")
    if titulo is not None and not isinstance(titulo, str):
        raise ErroAnthropic("invalid_request_error", f"{onde}.title: must be a string")
    fonte = bloco.get("source")
    if fonte is not None and not isinstance(fonte, str):
        raise ErroAnthropic("invalid_request_error", f"{onde}.source: must be a string")
    conteudo = bloco.get("content")
    if conteudo is None:
        corpo_texto = ""
    elif isinstance(conteudo, str):
        corpo_texto = sanitizar_marcadores_visao(conteudo)
    elif isinstance(conteudo, list):
        partes_busca: list[str] = []
        for subbloco in conteudo:
            subtipo = _tipo_do_bloco(subbloco, f"{onde}.content")
            if subtipo == "text":
                partes_busca.append(_texto_do_bloco_text(subbloco, f"{onde}.content"))
            else:
                _recusar_bloco(subtipo, f"{onde}.content")
        corpo_texto = "\n".join(partes_busca)
    else:
        raise ErroAnthropic("invalid_request_error", f"{onde}.content: expected text or a list of blocks")
    cabecalho_partes: list[str] = []
    if titulo and titulo.strip():
        cabecalho_partes.append(sanitizar_marcadores_visao(titulo.strip()))
    if fonte and fonte.strip():
        cabecalho_partes.append(f"({sanitizar_marcadores_visao(fonte.strip())})")
    if cabecalho_partes:
        cabecalho = f"[Search Result: {' '.join(cabecalho_partes)}]"
        return f"{cabecalho}\n{corpo_texto}" if corpo_texto else cabecalho
    return corpo_texto


def _traduzir_bloco_documento(bloco: dict, onde: str, midias: list[dict], controle_bytes: list[int]) -> str:
    """Converte um bloco Anthropic `document` (`source.type` `base64` PDF, `text` ou `content`).

    @param bloco Bloco `document` da API Anthropic.
    @param onde Caminho do campo para mensagens de erro.
    @param midias Lista acumuladora de mídias do pedido.
    @param controle_bytes Acumulador `[total_bytes]` do pedido.
    @return Texto extraído (ou `source.data` de texto / `source.content` inline) ou `MARCADOR_IMAGEM` para PDF escaneado sem texto.
    @throws ErroAnthropic 400 para `source.type == 'url'` (SSRF fail-closed), PDF inválido/protegido ou excesso de tamanho.
    @llmdoc Usa `anexos.extrair_texto_pdf_ou_sinalizar_escaneado`; PDF escaneado vira item `tipo='pdf'` em `midias`.
            Em `source.type == 'content'`, aceita string ou lista de blocos `text`/`image` inline sem SSRF.
    """
    fonte = bloco.get("source")
    if not isinstance(fonte, dict):
        raise ErroAnthropic("invalid_request_error", f"{onde}.source: required field (object)")
    titulo_bruto = bloco.get("title")
    titulo: str | None = None
    if titulo_bruto is not None:
        if not isinstance(titulo_bruto, str):
            raise ErroAnthropic("invalid_request_error", f"{onde}.title: must be a string")
        if titulo_bruto.strip():
            try:
                titulo = sanitizar_nome_arquivo(titulo_bruto)
            except ErroAnexo as erro:
                raise ErroAnthropic("invalid_request_error", f"{onde}.title: {erro.mensagem}") from erro
    tipo_fonte = fonte.get("type")
    if tipo_fonte == "url":
        raise ErroAnthropic(
            "invalid_request_error",
            f"{onde}: URL document sources are not accepted for security (SSRF protection); use base64 or text inline data",
        )
    if tipo_fonte == "text":
        texto_doc = fonte.get("data")
        if not isinstance(texto_doc, str):
            raise ErroAnthropic("invalid_request_error", f"{onde}.source.data: text document requires a string")
        texto_limpo = sanitizar_marcadores_visao(texto_doc)
        return sanitizar_marcadores_visao(f"[Document: {titulo}]\n{texto_limpo}") if titulo else texto_limpo
    if tipo_fonte == "content":
        conteudo_doc = fonte.get("content")
        if isinstance(conteudo_doc, str):
            texto_conteudo = sanitizar_marcadores_visao(conteudo_doc)
        elif isinstance(conteudo_doc, list):
            partes_doc: list[str] = []
            for subbloco in conteudo_doc:
                subtipo = _tipo_do_bloco(subbloco, f"{onde}.source.content")
                if subtipo == "text":
                    partes_doc.append(_texto_do_bloco_text(subbloco, f"{onde}.source.content"))
                elif subtipo == "image":
                    partes_doc.append(_traduzir_bloco_imagem(subbloco, f"{onde}.source.content", midias, controle_bytes))
                else:
                    _recusar_bloco(subtipo, f"{onde}.source.content")
            texto_conteudo = "\n".join(partes_doc)
        else:
            raise ErroAnthropic(
                "invalid_request_error",
                f"{onde}.source.content: content document requires a string or a list of blocks",
            )
        return sanitizar_marcadores_visao(f"[Document: {titulo}]\n") + texto_conteudo if titulo else texto_conteudo
    if tipo_fonte != "base64":
        raise ErroAnthropic("invalid_request_error", f"{onde}.source.type: expected 'base64', 'text' or 'content'")
    mime_bruto = fonte.get("media_type")
    if not isinstance(mime_bruto, str) or not mime_bruto.strip():
        raise ErroAnthropic("invalid_request_error", f"{onde}.source.media_type: required field")
    mime = mime_bruto.strip().lower()
    if mime.startswith("audio/"):
        raise ErroAnthropic("invalid_request_error", f"{onde}: audio inputs are not supported by this model")
    if mime not in MIMES_PDF_ACEITOS:
        raise ErroAnthropic(
            "invalid_request_error",
            f"{onde}.source.media_type: unsupported media_type '{mime}'; accepted: {', '.join(MIMES_PDF_ACEITOS)}",
        )
    b64_limpo, bruto = _decodificar_midia_base64(
        fonte.get("data"), f"{onde}.source.data", controle_bytes, somar_total=False
    )
    try:
        texto_pdf, _paginas, escaneado = extrair_texto_pdf_ou_sinalizar_escaneado(bruto)
    except ErroAnexo as erro:
        raise ErroAnthropic("invalid_request_error", f"{onde}: {erro.mensagem}") from erro
    if not escaneado and texto_pdf is not None:
        texto_limpo = sanitizar_marcadores_visao(texto_pdf)
        return sanitizar_marcadores_visao(f"[Document: {titulo}]\n{texto_limpo}") if titulo else texto_limpo
    limite_total_mib = LIMITE_MIDIA_TOTAL_BYTES // (1024 * 1024)
    if controle_bytes[0] + len(bruto) > LIMITE_MIDIA_TOTAL_BYTES:
        raise ErroAnthropic("invalid_request_error", f"{onde}: total media size exceeds the {limite_total_mib} MiB limit")
    controle_bytes[0] += len(bruto)
    item: dict[str, Any] = {"tipo": "pdf", "mime": mime, "dados_b64": b64_limpo}
    if titulo:
        item["nome"] = titulo
    midias.append(item)
    return MARCADOR_IMAGEM


def _texto_de_blocos_texto(
    conteudo: Any,
    onde: str,
    *,
    aceitar_midia: bool = False,
    aceitar_referencia_ferramenta: bool = False,
    aceitar_resultado_busca: bool = False,
    midias: list[dict] | None = None,
    controle_bytes: list[int] | None = None,
) -> str:
    """Extrai texto (e blocos de `tool_result`, incluindo mídia, `tool_reference` e `search_result`) de string ou lista.

    @param conteudo String ou lista de blocos.
    @param onde Nome do campo, para a mensagem de erro.
    @param aceitar_midia Se True, aceita blocos `image` e `document` (usado em `tool_result` em motor multimodal).
    @param aceitar_referencia_ferramenta Se True, aceita blocos `tool_reference` (`ToolSearch` em `tool_result`).
    @param aceitar_resultado_busca Se True, aceita blocos `search_result` inline (em `tool_result`).
    @param midias Lista acumuladora de mídias do pedido.
    @param controle_bytes Acumulador `[total_bytes]` do pedido.
    @return str Texto concatenado (com marcadores posicionais para imagens/PDFs visuais).
    @throws ErroAnthropic Se houver bloco recusado, URL remota (SSRF) ou formato inválido.
    @llmdoc Blocos são unidos por linha nova; `system` chama com todas as flags extras falsas para aceitar apenas `text`.
    """
    if conteudo is None:
        return ""
    if isinstance(conteudo, str):
        return sanitizar_marcadores_visao(conteudo)
    if not isinstance(conteudo, list):
        raise ErroAnthropic("invalid_request_error", f"{onde}: expected text or a list of blocks")
    if midias is None:
        midias = []
    if controle_bytes is None:
        controle_bytes = [0]
    partes = []
    for bloco in conteudo:
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            partes.append(_texto_do_bloco_text(bloco, onde))
        elif tipo == "image" and aceitar_midia:
            partes.append(_traduzir_bloco_imagem(bloco, onde, midias, controle_bytes))
        elif tipo == "document" and aceitar_midia:
            partes.append(_traduzir_bloco_documento(bloco, onde, midias, controle_bytes))
        elif tipo == "tool_reference" and aceitar_referencia_ferramenta:
            partes.append(_traduzir_bloco_referencia_ferramenta(bloco, onde))
        elif tipo == "search_result" and aceitar_resultado_busca:
            partes.append(_traduzir_bloco_resultado_busca(bloco, onde))
        else:
            _recusar_bloco(tipo, onde)
    return "\n".join(partes)


def _conteudo_mensagem_sistema(conteudo: Any, onde: str) -> tuple[str, list[tuple[str, dict]]]:
    """Separa o texto e as adições de ferramenta de uma mensagem `system` de `messages`.

    @param conteudo Valor de `content` da mensagem (string ou lista de blocos).
    @param onde Caminho do campo, para a mensagem de erro.
    @return tuple[str, list[tuple[str, dict]]] Texto dos blocos `text`, unidos por linha nova, e cada bloco
            `tool_addition` como par (caminho do bloco, objeto `tool`), na ordem dos blocos.
    @throws ErroAnthropic Conteúdo que não é texto nem lista, `tool_addition` sem `tool` objeto, `tool_removal` ou
            qualquer outro tipo de bloco.
    @llmdoc `tool_removal` é recusado porque o motor só tem uma lista de ferramentas, no começo do prompt, e não sabe
            retirar uma ferramenta a partir de um ponto da conversa; o Claude Code não mandou esse bloco em nenhum
            transcrito conferido. O objeto `tool` é lido por `_juntar_adicoes`.
    """
    if isinstance(conteudo, str):
        return sanitizar_marcadores_visao(conteudo), []
    if not isinstance(conteudo, list):
        raise ErroAnthropic("invalid_request_error", f"{onde}: expected text or a list of blocks")
    textos, adicoes = [], []
    for posicao, bloco in enumerate(conteudo):
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            textos.append(_texto_do_bloco_text(bloco, onde))
        elif tipo == "tool_addition":
            if not isinstance(bloco.get("tool"), dict):
                raise ErroAnthropic("invalid_request_error", f"{onde}.{posicao}.tool: required field (object)")
            adicoes.append((f"{onde}.{posicao}", bloco["tool"]))
        elif tipo == "tool_removal":
            raise ErroAnthropic("invalid_request_error",
                                f"{onde}.{posicao}: tool_removal is not supported; the local engine cannot remove a "
                                "tool mid-conversation")
        else:
            _recusar_bloco(tipo, onde)
    return "\n".join(textos), adicoes


def _sanitizar_valor_json(valor: Any) -> Any:
    """Sanitiza recursivamente todas as strings de uma estrutura JSON contra marcadores visuais reservados.

    @param valor Estrutura JSON arbitrária (`str`, `list`, `dict` ou valor escalar).
    @return Nova estrutura com todas as strings sanitizadas por `sanitizar_marcadores_visao`, sem mutar a entrada.
    @llmdoc Protege `tools[].input_schema` e `tool_use.input` no histórico contra injeção de marcadores visuais.
    """
    if isinstance(valor, str):
        return sanitizar_marcadores_visao(valor)
    if isinstance(valor, list):
        return [_sanitizar_valor_json(item) for item in valor]
    if isinstance(valor, dict):
        return {
            (sanitizar_marcadores_visao(chave) if isinstance(chave, str) else chave): _sanitizar_valor_json(item)
            for chave, item in valor.items()
        }
    return valor


def _mensagem_assistente(blocos: list, indice: int) -> dict:
    """Converte os blocos de uma mensagem do assistente.

    @param blocos Lista `content` da mensagem.
    @param indice Índice da mensagem, para a mensagem de erro.
    @return dict `{"papel": "assistant", "conteudo"}` com `chamadas` quando houver blocos `tool_use`.
    @throws ErroAnthropic Bloco recusado ou `tool_use` sem `id`, `name` ou `input` objeto.
    @llmdoc Textos são unidos por linha nova; o template põe as chamadas depois do texto. `thinking` é descartado.
            `tool_use.input` passa por `_sanitizar_valor_json` sem mutar o payload original.
    """
    onde = f"messages.{indice}.content"
    textos, chamadas = [], []
    for bloco in blocos:
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            textos.append(_texto_do_bloco_text(bloco, onde))
        elif tipo == "tool_use":
            if not isinstance(bloco.get("input"), dict):
                raise ErroAnthropic("invalid_request_error", f"{onde}: tool_use block needs an object input")
            nome_tool = bloco.get("name")
            if isinstance(nome_tool, str):
                nome_tool = sanitizar_marcadores_visao(nome_tool)
            chamadas.append({
                "id": bloco.get("id"),
                "nome": nome_tool,
                "argumentos": _sanitizar_valor_json(bloco["input"]),
            })
        elif tipo == "compaction":
            resumo = bloco.get("content")
            if resumo is not None:
                if not isinstance(resumo, str):
                    raise ErroAnthropic("invalid_request_error", f"{onde}: compaction block content must be a string or null")
                if resumo:
                    textos.append(sanitizar_marcadores_visao(resumo))
        elif tipo not in ("thinking", "redacted_thinking"):
            _recusar_bloco(tipo, onde)
    mensagem = {"papel": "assistant", "conteudo": "\n".join(textos)}
    if chamadas:
        mensagem["chamadas"] = chamadas
    return mensagem


def _mensagens_usuario(
    blocos: list,
    indice: int,
    *,
    aceitar_midia: bool = False,
    midias: list[dict] | None = None,
    controle_bytes: list[int] | None = None,
) -> list[dict]:
    """Converte os blocos de uma mensagem do usuário em mensagens `tool` e `user`, na ordem dos blocos.

    @param blocos Lista `content` da mensagem.
    @param indice Índice da mensagem, para a mensagem de erro.
    @param aceitar_midia Se True, aceita blocos `image` e `document` (inclusive dentro de `tool_result`).
    @param midias Lista acumuladora de mídias do pedido, preenchida na ordem dos blocos.
    @param controle_bytes Acumulador `[total_bytes]` do pedido.
    @return list[dict] Uma mensagem `tool` por `tool_result` e uma `user` por trecho de blocos seguidos.
    @throws ErroAnthropic Bloco recusado, URL remota (SSRF) ou payload inválido.
    @llmdoc Mensagem sem nenhum bloco vira uma mensagem `user` vazia, como antes da chamada de ferramentas.
    """
    onde = f"messages.{indice}.content"
    if midias is None:
        midias = []
    if controle_bytes is None:
        controle_bytes = [0]
    saida, textos = [], []
    for bloco in blocos:
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            textos.append(_texto_do_bloco_text(bloco, onde))
        elif tipo == "image" and aceitar_midia:
            textos.append(_traduzir_bloco_imagem(bloco, onde, midias, controle_bytes))
        elif tipo == "document" and aceitar_midia:
            textos.append(_traduzir_bloco_documento(bloco, onde, midias, controle_bytes))
        elif tipo == "search_result":
            textos.append(_traduzir_bloco_resultado_busca(bloco, onde))
        elif tipo == "tool_result":
            if textos:
                saida.append({"papel": "user", "conteudo": "\n".join(textos)})
                textos = []
            resultado = _texto_de_blocos_texto(
                bloco.get("content"),
                f"{onde}.tool_result",
                aceitar_midia=aceitar_midia,
                aceitar_referencia_ferramenta=True,
                aceitar_resultado_busca=True,
                midias=midias,
                controle_bytes=controle_bytes,
            )
            if bloco.get("is_error"):
                resultado = PREFIXO_ERRO_FERRAMENTA + resultado
            saida.append({"papel": "tool", "conteudo": resultado, "id_chamada": bloco.get("tool_use_id")})
        else:
            _recusar_bloco(tipo, onde)
    if textos or not saida:
        saida.append({"papel": "user", "conteudo": "\n".join(textos)})
    return saida


def converter_mensagens(
    mensagens: Any,
    *,
    aceitar_midia: bool = False,
    midias: list[dict] | None = None,
) -> tuple[list[dict], list[str], list[tuple[str, dict]]]:
    """Converte `messages` da Anthropic na lista `mensagens` do motor e separa as mensagens de sistema.

    @param mensagens Valor do campo `messages` do corpo.
    @param aceitar_midia Se True, aceita blocos `image` e `document` em mensagens `user` (e `tool_result`).
    @param midias Lista opcional onde anexos multimodais aceitos são acumulados na ordem exata dos marcadores.
    @return tuple[list[dict], list[str], list[tuple[str, dict]]] Mensagens do contrato do motor (`system` tardias em
            ordem cronológica, `user`, `assistant` com `chamadas`, `tool` com `id_chamada`); na ordem em que vieram, os
            textos das mensagens `system` iniciais (anteriores à primeira mensagem `user`/`assistant`); e os blocos
            `tool_addition` das mensagens `system` como pares (caminho do bloco, objeto `tool`).
    @throws ErroAnthropic Se a lista for vazia, sem nenhuma mensagem `user` ou `assistant`, um papel for inválido, um
            bloco for recusado (numa mensagem `system`, tudo o que não é `text` nem `tool_addition`) ou um
            `tool_result` não corresponder a um `tool_use` pendente.
    @llmdoc Papéis aceitos: user, assistant e system. Mensagens `system` anteriores à primeira mensagem de conversa
            (`not convertidas`) têm seus textos acumulados em `textos_sistema` para `sistema_do_pedido`; mensagens
            `system` tardias (após a primeira `user`/`assistant`) permanecem em ordem cronológica em `convertidas`
            com `papel="system"` quando têm texto não vazio, evitando alterar o bloco `system` inicial e invalidar o
            cache de prefixo KV em conversas longas. As adições de ferramenta (`tool_addition`) de qualquer mensagem
            `system` saem em `adicoes` para `converter_ferramentas`. A associação por ID é a de
            `ferramentas.validar_historico`.
    """
    if not isinstance(mensagens, list) or not mensagens:
        raise ErroAnthropic("invalid_request_error", "messages: must be a non-empty list")
    convertidas = []
    textos_sistema = []
    adicoes = []
    lista_midias = midias if midias is not None else []
    controle_bytes = [0]
    for indice, mensagem in enumerate(mensagens):
        if not isinstance(mensagem, dict):
            raise ErroAnthropic("invalid_request_error", f"messages.{indice}: must be an object")
        papel = mensagem.get("role")
        if papel == "system":
            texto, adicoes_da_mensagem = _conteudo_mensagem_sistema(mensagem.get("content"),
                                                                    f"messages.{indice}.content")
            adicoes.extend(adicoes_da_mensagem)
            if not convertidas:
                textos_sistema.append(texto)
            elif texto.strip():
                convertidas.append({"papel": "system", "conteudo": texto})
            continue
        if papel not in ("user", "assistant"):
            raise ErroAnthropic("invalid_request_error",
                                f"messages.{indice}.role: use 'user', 'assistant' or 'system'")
        conteudo = mensagem.get("content")
        if isinstance(conteudo, str):
            convertidas.append({"papel": papel, "conteudo": sanitizar_marcadores_visao(conteudo)})
        elif isinstance(conteudo, list):
            if papel == "assistant":
                convertidas.append(_mensagem_assistente(conteudo, indice))
            else:
                convertidas.extend(
                    _mensagens_usuario(
                        conteudo,
                        indice,
                        aceitar_midia=aceitar_midia,
                        midias=lista_midias,
                        controle_bytes=controle_bytes,
                    )
                )
        else:
            raise ErroAnthropic("invalid_request_error", f"messages.{indice}.content: expected text or a list of blocks")
    try:
        validar_historico(convertidas)
    except ValueError as erro:
        raise ErroAnthropic("invalid_request_error", f"messages: {erro}") from erro
    if not convertidas:
        raise ErroAnthropic("invalid_request_error", "messages: needs at least one 'user' or 'assistant' message")
    return convertidas, textos_sistema, adicoes


def sistema_do_pedido(corpo: dict, textos_sistema: list[str]) -> str:
    """Monta o prompt de sistema inicial com o campo `system` e as mensagens `system` anteriores à conversa.

    @param corpo Corpo JSON da requisição.
    @param textos_sistema Textos das mensagens `system` iniciais (anteriores à primeira mensagem `user`/`assistant`),
            na ordem de `messages` (de `converter_mensagens`).
    @return str O `system` do corpo seguido de cada texto de mensagem `system` inicial, separados por linha em branco;
            partes vazias saem.
    @throws ErroAnthropic Se `system` tiver formato inválido ou bloco que não seja `text`.
    @llmdoc Usado na geração e no `count_tokens`, para a contagem casar com o prompt gerado. Mensagens `system`
            tardias não entram aqui (permanecem em ordem cronológica em `mensagens`).
    """
    partes = [_texto_de_blocos_texto(corpo.get("system"), "system"), *textos_sistema]
    return "\n\n".join(parte for parte in partes if parte.strip())


def _ferramenta_do_corpo(ferramenta: Any, onde: str) -> dict:
    """Converte uma definição de ferramenta Anthropic (item de `tools` ou `definition` de `tool_addition`).

    @param ferramenta Definição com `name`, `description` e `input_schema`.
    @param onde Caminho do campo, para a mensagem de erro.
    @return dict Ferramenta na forma de `ferramenta_template`.
    @throws ErroAnthropic Definição que não é objeto, ferramenta de servidor (`type` diferente de `custom`) ou
            `input_schema` ausente.
    @llmdoc Campos que não mudam o prompt (`cache_control`, `defer_loading`, `eager_input_streaming`) ficam de fora;
            nome e descrição são validados depois por `preparar_ferramentas`.
    """
    tipo = _tipo_do_bloco(ferramenta, onde)
    if tipo not in (None, "custom"):
        raise ErroAnthropic("invalid_request_error",
                            f"{onde}: '{tipo}' tools (run by Anthropic) are not supported")
    if not isinstance(ferramenta.get("input_schema"), dict):
        raise ErroAnthropic("invalid_request_error", f"{onde}.input_schema: required field (object)")
    nome_tool = ferramenta.get("name")
    desc_tool = ferramenta.get("description")
    return ferramenta_template(
        sanitizar_marcadores_visao(nome_tool) if isinstance(nome_tool, str) else nome_tool,
        sanitizar_marcadores_visao(desc_tool) if isinstance(desc_tool, str) else desc_tool,
        _sanitizar_valor_json(ferramenta["input_schema"]),
    )


def _json_canonico(valor: Any) -> str:
    """Serializa um valor JSON numa forma única, para comparar definições respeitando o tipo.

    @param valor Valor JSON (a ferramenta na forma de `ferramenta_template`).
    @return str JSON com chaves ordenadas e sem escape de não ASCII.
    @llmdoc A comparação direta por `==` do Python confunde `true` com `1` e `false` com `0` (e `1` com `1.0`); a
            serialização distingue esses tipos, como o template, que serializa a ferramenta com `tojson`.
    """
    return json.dumps(valor, sort_keys=True, ensure_ascii=False)


def _juntar_adicoes(lista: list[dict], declaradas: set, adicoes: list[tuple[str, dict]]) -> None:
    """Acrescenta à lista de ferramentas as adições das mensagens `system`, na ordem de `messages`.

    @param lista Ferramentas de `tools` já convertidas (alterada no lugar).
    @param declaradas Nomes declarados em `tools`.
    @param adicoes Pares (caminho do bloco, objeto `tool`) de `converter_mensagens`.
    @return None
    @throws ErroAnthropic `tool_reference` com nome fora de `tools`, `tool.type` que não é `tool_reference` nem
            `tool_definition`, definição inválida ou definição diferente para um nome que já está na lista.
    @llmdoc Semântica da API (`tools` nunca muda; a adição vale dali em diante) reduzida ao que o template tem: uma
            lista única de ferramentas no começo do prompt. `tool_reference` só confirma que o nome está em `tools`
            (o motor já põe no prompt todas as de `tools`, inclusive as `defer_loading`). `tool_definition` com nome
            novo entra no fim da lista; com a mesma definição de uma ferramenta já presente, não muda nada (a API diz
            que reenviar a mesma definição é inócuo, e o Claude Code já mandou a mesma ferramenta em `tools` e num
            `tool_addition` do mesmo pedido); com outra definição, é 400, porque o motor não troca a definição a
            partir de um ponto da conversa. A comparação é na forma do template, a que chega ao prompt,
            serializada por `_json_canonico` para `true` e `1` não passarem por iguais.
    """
    por_nome = {ferramenta["function"]["name"]: ferramenta for ferramenta in lista
                if isinstance(ferramenta["function"].get("name"), str)}
    for onde, ferramenta in adicoes:
        tipo = ferramenta.get("type")
        if tipo == "tool_reference":
            nome = ferramenta.get("name")
            if isinstance(nome, str):
                nome = sanitizar_marcadores_visao(nome)
            if not isinstance(nome, str) or nome not in declaradas:
                raise ErroAnthropic("invalid_request_error",
                                    f"{onde}.tool.name: tool_reference must name a tool declared in tools: "
                                    f"{nome!r}")
            continue
        if tipo != "tool_definition":
            raise ErroAnthropic("invalid_request_error",
                                f"{onde}.tool.type: use 'tool_reference' or 'tool_definition' (got {tipo!r})")
        nova = _ferramenta_do_corpo(ferramenta.get("definition"), f"{onde}.tool.definition")
        try:
            validar_ferramentas([nova])
        except ValueError as erro:
            raise ErroAnthropic("invalid_request_error", f"{onde}.tool.definition: {erro}") from erro
        nome = nova["function"]["name"]
        existente = por_nome.get(nome)
        if existente is None:
            lista.append(nova)
            por_nome[nome] = nova
        elif _json_canonico(existente) != _json_canonico(nova):
            raise ErroAnthropic("invalid_request_error",
                                f"{onde}.tool.definition: tool {nome!r} already exists with a different definition; "
                                "the local engine cannot replace a definition mid-conversation")


def converter_ferramentas(corpo: dict, adicoes: list[tuple[str, dict]]) -> dict:
    """Converte `tools`, as adições das mensagens `system` e `tool_choice` nos campos `ferramentas`,
    `escolha_ferramenta` e `chamada_unica` do pedido.

    @param corpo Corpo JSON da requisição.
    @param adicoes Blocos `tool_addition` de `converter_mensagens`, como pares (caminho do bloco, objeto `tool`).
    @return dict Campos a acrescentar ao pedido (vazio sem ferramentas ou com `tool_choice` `none`).
    @throws ErroAnthropic `tools` malformado, ferramenta de servidor, adição inválida (`_juntar_adicoes`),
            `tool_choice` inválido (inclusive `disable_parallel_tool_use` que não é booleano), escolha que exige
            ferramentas sem nenhuma ferramenta ou ferramenta específica fora da lista.
    @llmdoc Lista `tools` vazia equivale a não mandar ferramentas e `tool_choice` nulo equivale a `auto`. A lista do
            pedido é `tools` seguida das ferramentas novas das adições, na ordem de `messages`. Ela é validada
            sempre, inclusive com `none`, pela mesma `preparar_ferramentas` do motor, para o erro sair como 400 antes
            de chamar o motor; só depois o `none` descarta as ferramentas. `disable_parallel_tool_use` verdadeiro
            vira `chamada_unica`.
    """
    ferramentas = corpo.get("tools")
    if ferramentas is not None and not isinstance(ferramentas, list):
        raise ErroAnthropic("invalid_request_error", "tools: must be a list")
    lista = [_ferramenta_do_corpo(ferramenta, f"tools.{indice}") for indice, ferramenta in enumerate(ferramentas or [])]
    declaradas = {ferramenta["function"]["name"] for ferramenta in lista
                  if isinstance(ferramenta["function"].get("name"), str)}
    _juntar_adicoes(lista, declaradas, adicoes)
    escolha_bruta = corpo.get("tool_choice")
    if escolha_bruta is None:
        escolha_bruta = {"type": "auto"}
    if not isinstance(escolha_bruta, dict) or escolha_bruta.get("type") not in ("auto", "any", "tool", "none"):
        raise ErroAnthropic("invalid_request_error", "tool_choice: type must be auto, any, tool or none")
    sem_paralelas = escolha_bruta.get("disable_parallel_tool_use", False)
    if not isinstance(sem_paralelas, bool):
        raise ErroAnthropic("invalid_request_error", "tool_choice.disable_parallel_tool_use: must be a boolean")
    campos = {}
    if lista:
        campos["ferramentas"] = lista
    try:
        preparar_ferramentas(campos)
    except ValueError as erro:
        raise ErroAnthropic("invalid_request_error", f"tools: {erro}") from erro
    if escolha_bruta["type"] == "none":
        return {}
    if escolha_bruta["type"] == "tool":
        nome_esc = escolha_bruta.get("name")
        if isinstance(nome_esc, str):
            nome_esc = sanitizar_marcadores_visao(nome_esc)
        escolha = {"tipo": "especifica", "nome": nome_esc}
    else:
        escolha = ESCOLHAS[escolha_bruta["type"]]
    if escolha is not None:
        campos["escolha_ferramenta"] = escolha
    if lista and sem_paralelas:
        campos["chamada_unica"] = True
    try:
        preparar_ferramentas(campos)
    except ValueError as erro:
        raise ErroAnthropic("invalid_request_error", f"tool_choice: {erro}") from erro
    return campos


def converter_raciocinio(thinking: Any, forcada: bool) -> dict:
    """Traduz o campo `thinking` do corpo nas variáveis do chat template do pedido.

    @param thinking Valor do campo `thinking` do corpo (objeto com `type`), ou None quando ausente.
    @param forcada verdadeiro quando o pedido força a chamada (`tool_choice` `any` ou `tool`).
    @return dict `{"variaveis_template": {"enable_thinking": bool}}`, ou vazio quando o corpo não traz `thinking`
            (mantém o padrão do servidor).
    @throws ErroAnthropic `thinking` que não é objeto, `type` fora de `disabled`/`enabled`/`adaptive`, `enabled` sem
            `budget_tokens` inteiro de pelo menos 1024, ou raciocínio ligado junto com chamada forçada.
    @llmdoc O template do checkpoint só tem a chave `enable_thinking` (falso fecha `<think>` vazio no prompt de
            geração); não há orçamento de tokens no template, então `budget_tokens` é só validado como na API
            oficial e não muda o prompt. `adaptive` (o modelo decide) liga o raciocínio explicitamente
            (`enable_thinking: True`). A chamada
            forçada já desliga o raciocínio no motor (`raciocinio_aberto` falso), por isso `enabled` e `adaptive` com
            ela são recusados, como a API oficial e como o `chat_completions` da OpenAI deste servidor fazem; com
            `disabled` ela é aceita.
    """
    if thinking is None:
        return {}
    if not isinstance(thinking, dict):
        raise ErroAnthropic("invalid_request_error", "thinking: must be an object with a type field")
    tipo = thinking.get("type")
    if tipo == "disabled":
        return {"variaveis_template": {"enable_thinking": False}}
    if tipo not in ("enabled", "adaptive"):
        raise ErroAnthropic("invalid_request_error", "thinking.type: use 'enabled', 'disabled' or 'adaptive'")
    if tipo == "enabled":
        orcamento = thinking.get("budget_tokens")
        if isinstance(orcamento, bool) or not isinstance(orcamento, int) or orcamento < 1024:
            raise ErroAnthropic("invalid_request_error",
                                "thinking.budget_tokens: must be an integer greater than or equal to 1024")
    if forcada:
        raise ErroAnthropic("invalid_request_error",
                            "thinking: tool_choice any or tool forces the tool call and turns thinking off; "
                            "use thinking disabled or tool_choice auto")
    return {"variaveis_template": {"enable_thinking": True}}


def _modelo_do_corpo(corpo: dict) -> str:
    """Lê e confere o campo `model` do corpo.

    @param corpo Corpo JSON da requisição, já conferido como objeto.
    @return str Nome do modelo pedido, que a resposta ecoa.
    @throws ErroAnthropic `invalid_request_error` (400) quando `model` falta ou não é texto; `not_found_error` (404)
            quando é o id aposentado `redline`.
    @llmdoc Usado por `/v1/messages` e por `/v1/messages/count_tokens`, para as duas rotas recusarem o id antigo com
            a mesma mensagem (`recusa_modelo_legado`, com os ids válidos).
    """
    modelo = corpo.get("model")
    if not isinstance(modelo, str) or not modelo:
        raise ErroAnthropic("invalid_request_error", "model: required field")
    recusa = recusa_modelo_legado(modelo)
    if recusa is not None:
        raise ErroAnthropic("not_found_error", recusa)
    return modelo


def converter_corpo(
    corpo: Any,
    *,
    aceitar_midia: bool = False,
    raciocinio_padrao: bool = False,
    modelo_ativo: str | None = None,
) -> dict:
    """Valida o corpo de `POST /v1/messages` e monta o `pedido` do motor.

    @param corpo Corpo JSON já decodificado pelo núcleo.
    @param aceitar_midia Se True, aceita blocos `image` e `document` e inclui `midias` no pedido quando não vazio.
    @param raciocinio_padrao Modo padrão do motor quando o cliente omite `thinking` (`True` = Thinking;
           `False` = Non-thinking), garantindo coerência com `Motor._raciocinio_aberto`.
    @param modelo_ativo Identificador do modelo ativo no motor (ex.: `Mistral5-Flash-422B` ou `Qwen4-35B-A3B`) para
           resolver defaults de amostragem por família de modelo sem alterar Qwen.
    @return dict Pedido no formato do contrato do motor (com `ferramentas`, `escolha_ferramenta`,
            `variaveis_template`, `min_p` e `midias` quando houver).
    @throws ErroAnthropic Se faltar campo obrigatório, algum valor for inválido ou `model` for o id aposentado `redline`.
    @llmdoc `metadata` e campos desconhecidos são aceitos e ignorados. As mensagens são convertidas antes das
            ferramentas, porque os blocos `tool_addition` das mensagens `system` entram na lista de ferramentas.
            `thinking` vira `variaveis_template` por `converter_raciocinio`, que precisa saber se as ferramentas forçam
            a chamada; os defaults de `temperature`/`top_p`/`top_k`/`min_p`/`presence_penalty` seguem o modo e o
            modelo ativo (Mistral 5 usa `T=1.0, top_p=1.0, top_k=0, min_p=0.005, presence_penalty=0.0`).
    """
    if not isinstance(corpo, dict):
        raise ErroAnthropic("invalid_request_error", "request body must be a JSON object")
    modelo = _modelo_do_corpo(corpo)
    max_tokens = corpo.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ErroAnthropic("invalid_request_error", "max_tokens: must be an integer greater than zero")
    midias: list[dict] = []
    mensagens, textos_sistema, adicoes = converter_mensagens(
        corpo.get("messages"), aceitar_midia=aceitar_midia, midias=midias
    )
    ferramentas = converter_ferramentas(corpo, adicoes)
    raciocinio = converter_raciocinio(corpo.get("thinking"), "escolha_ferramenta" in ferramentas)
    vars_tpl = raciocinio.get("variaveis_template") or {}
    if "escolha_ferramenta" in ferramentas or vars_tpl.get("enable_thinking") is False:
        raciocinio_ativo = False
    elif vars_tpl.get("enable_thinking") is True or "reasoning_effort" in vars_tpl:
        raciocinio_ativo = True
    else:
        raciocinio_ativo = bool(raciocinio_padrao)

    modelo_amostragem = modelo_ativo or modelo
    faltam_padroes = any(
        corpo.get(c) is None for c in ("temperature", "top_p", "top_k", "min_p", "presence_penalty")
    )
    padroes: dict[str, Any] = {}
    if faltam_padroes:
        try:
            padroes = padroes_amostragem_modo(raciocinio_ativo, modelo=modelo_amostragem)
        except ValueError as erro:
            raise ErroAnthropic("api_error", str(erro)) from erro

    temp_bruta = padroes["temperatura"] if corpo.get("temperature") is None else corpo["temperature"]
    temperatura = numero_finito_ou_none(temp_bruta)
    if temperatura is None or not 0 <= temperatura <= 1:
        raise ErroAnthropic("invalid_request_error", "temperature: must be a number between 0 and 1")
    top_p_bruto = padroes["top_p"] if corpo.get("top_p") is None else corpo["top_p"]
    top_p = numero_finito_ou_none(top_p_bruto)
    if top_p is None or not 0 <= top_p <= 1:
        raise ErroAnthropic("invalid_request_error", "top_p: must be a number between 0 and 1")
    top_k = padroes["top_k"] if corpo.get("top_k") is None else corpo["top_k"]
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ErroAnthropic("invalid_request_error", "top_k: must be an integer greater than or equal to zero")
    min_p_bruto = padroes.get("min_p", 0.0) if corpo.get("min_p") is None else corpo["min_p"]
    min_p = numero_finito_ou_none(min_p_bruto)
    if min_p is None or not 0 <= min_p <= 1:
        raise ErroAnthropic("invalid_request_error", "min_p: must be a number between 0 and 1")
    pp_bruto = padroes["presence_penalty"] if corpo.get("presence_penalty") is None else corpo["presence_penalty"]
    presence_penalty = numero_finito_ou_none(pp_bruto)
    if presence_penalty is None or not PRESENCE_PENALTY_MIN <= presence_penalty <= PRESENCE_PENALTY_MAX:
        raise ErroAnthropic("invalid_request_error", "presence_penalty: must be a number between -2 and 2")
    parar = corpo.get("stop_sequences") or []
    if not isinstance(parar, list) or not all(isinstance(item, str) for item in parar):
        raise ErroAnthropic("invalid_request_error", "stop_sequences: must be a list of strings")
    pedido = {
        "id": "msg_" + uuid.uuid4().hex[:24],
        "sistema": sistema_do_pedido(corpo, textos_sistema),
        "mensagens": mensagens,
        "max_tokens": max_tokens,
        "temperatura": float(temperatura),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "presence_penalty": 0.0 if float(presence_penalty) == 0.0 else float(presence_penalty),
        "parar": parar,
        "modelo": modelo,
        **ferramentas,
        **raciocinio,
    }
    if float(min_p) > 0.0 or corpo.get("min_p") is not None:
        pedido["min_p"] = 0.0 if float(min_p) == 0.0 else float(min_p)
    if midias:
        pedido["midias"] = midias
    return pedido


def _sequencia_parada(evento_fim: dict, parar: list[str]) -> str | None:
    """Descobre qual sequência de parada encerrou a geração.

    @param evento_fim Evento `fim` do motor.
    @param parar Lista `stop_sequences` do pedido.
    @return str|None Sequência casada, ou None quando o motivo não é `parada` ou não dá para saber.
    @llmdoc Usa `sequencia_parada` do evento se o motor informar; com uma única sequência, é ela.
    """
    if evento_fim.get("motivo") != "parada":
        return None
    informada = evento_fim.get("sequencia_parada")
    if isinstance(informada, str):
        return informada
    if len(parar) == 1:
        return parar[0]
    return None


def _uso(inicio: dict, tokens_saida: int) -> dict:
    """Monta o objeto `usage` da Anthropic a partir do evento `inicio`.

    @param inicio Evento `inicio` do motor.
    @param tokens_saida Tokens gerados até agora.
    @return dict `input_tokens` (prompt novo), `output_tokens` e `cache_read_input_tokens`.
    @llmdoc Na semântica Anthropic, `input_tokens` exclui os tokens lidos do cache.
    """
    prompt = int(inicio.get("tokens_prompt", 0))
    reaproveitados = int(inicio.get("tokens_reaproveitados", 0))
    return {
        "input_tokens": prompt - reaproveitados,
        "output_tokens": tokens_saida,
        "cache_read_input_tokens": reaproveitados,
    }


def _classe_erro(evento: dict) -> str:
    """Classe de erro Anthropic de um evento `erro` do motor.

    @param evento Evento `erro` do contrato.
    @return str `invalid_request_error` (400) com `pedido_invalido` (incluindo `contexto_excedido`,
            `saida_excedida`, `recusa_motor` e `conteudo_invalido`), `overloaded_error` (529) com
            `troca_modelo` (fila reservada para troca de modelo ou de perfil), `api_error` nos demais.
    @llmdoc Vale antes e depois do `inicio`: a recusa limpa do motor (`recusa_motor`) e recusas de payload
            (`conteudo_invalido`) chegam sempre como 400 `invalid_request_error`, nunca 500. A troca usa
            `overloaded_error`, o tipo da API Anthropic para indisponibilidade passageira que o cliente repete.
    """
    if evento.get("pedido_invalido") is True:
        return "invalid_request_error"
    return "overloaded_error" if evento.get("troca_modelo") is True else "api_error"


def conferir_no_motor(motor: Any, pedido: dict) -> None:
    """Confere o pedido no motor antes de abrir a resposta.

    @param motor Motor do contrato (`conferir_pedido`).
    @param pedido Pedido já convertido.
    @return None quando o pedido cabe no motor.
    @throws ErroAnthropic `invalid_request_error` (400) para `PedidoInvalido` ou `ValueError`, com a mesma mensagem do
            evento `erro` que `gerar` daria; `overloaded_error` (529) com a fila reservada para troca de modelo ou de
            perfil; `api_error` para qualquer outra falha da conferência.
    @llmdoc Chamada fora e dentro de fluxo, antes do 200: é o que faz a recusa por contexto ou entrada inválida sair
            como 400 JSON também com `stream: true`.
    """
    try:
        motor.conferir_pedido(pedido)
    except PedidoInvalido as recusa:
        evento = recusa.evento()
        raise ErroAnthropic(_classe_erro(evento), f"engine: {evento['mensagem']}") from recusa
    except ErroTrocaModeloEmAndamento as troca:
        raise ErroAnthropic("overloaded_error", f"engine: {troca}") from troca
    except ValueError as erro:
        raise ErroAnthropic("invalid_request_error", f"engine: {erro}") from erro
    except Exception as erro:
        raise ErroAnthropic("api_error", f"engine: {type(erro).__name__}: {erro}") from erro


def _primeiro_evento(eventos: Iterator[dict]) -> dict:
    """Lê o evento `inicio` que abre a geração do motor.

    @param eventos Iterador devolvido por `motor.gerar`.
    @return dict Evento `inicio`.
    @throws ErroAnthropic Se o motor devolver erro ou encerrar sem `inicio`; `invalid_request_error` (400) quando o
        erro vem com `pedido_invalido` (recusa do motor antes de abrir a troca), `api_error` nos demais.
    @llmdoc O `inicio` é necessário antes de `message_start`, que já leva `input_tokens`.
    """
    for evento in eventos:
        tipo = evento.get("tipo")
        if tipo == "inicio":
            return evento
        if tipo == "erro":
            raise ErroAnthropic(_classe_erro(evento), f"engine: {evento.get('mensagem', 'error without a message')}")
        if tipo == "fase":
            continue
        raise ErroAnthropic("api_error", f"engine: unexpected event before the start: {tipo}")
    raise ErroAnthropic("api_error", "engine: ended without a start event")


def _mensagem_base(pedido: dict, conteudo: list, uso: dict) -> dict:
    """Monta o objeto `message` comum ao fluxo e à resposta JSON.

    @param pedido Pedido enviado ao motor (traz `id` e `modelo`).
    @param conteudo Lista de blocos de conteúdo.
    @param uso Objeto `usage`.
    @return dict Mensagem Anthropic com `stop_reason` e `stop_sequence` nulos.
    @llmdoc O modelo ecoado é o nome pedido pelo cliente.
    """
    return {
        "id": pedido["id"],
        "type": "message",
        "role": "assistant",
        "model": pedido["modelo"],
        "content": conteudo,
        "stop_reason": None,
        "stop_sequence": None,
        "usage": uso,
    }


def _motivo_anthropic(evento_fim: dict) -> str:
    """Traduz o motivo do evento `fim` para o `stop_reason`.

    @param evento_fim Evento `fim` do motor.
    @return str `stop_reason` da Anthropic.
    @throws ErroAnthropic Motivo desconhecido.
    @llmdoc Usado pela resposta JSON e pelo fluxo.
    """
    motivo = evento_fim.get("motivo")
    if motivo not in MOTIVOS:
        raise ErroAnthropic("api_error", f"engine: unknown finish reason: {motivo}")
    return MOTIVOS[motivo]


def _bloco_tool_use(evento: dict, entrada: dict) -> dict:
    """Monta o bloco `tool_use` de um evento `chamada` do motor.

    @param evento Evento `chamada` (`id`, `nome`, `argumentos`).
    @param entrada Valor de `input` (os argumentos na resposta JSON; `{}` no `content_block_start` do fluxo).
    @return dict Bloco `{"type": "tool_use", "id", "name", "input"}`.
    @llmdoc O `id` é `toolu_` mais o ID hexadecimal do motor.
    """
    return {"type": "tool_use", "id": PREFIXO_ID_FERRAMENTA + evento["id"], "name": evento["nome"], "input": entrada}


def _bloco_vazio(tipo_bloco: str) -> dict:
    """Monta um bloco `text` ou `thinking` vazio.

    @param tipo_bloco `text` ou `thinking` (valores de BLOCOS_DE_DELTA).
    @return dict `{"type": "text", "text": ""}` ou `{"type": "thinking", "thinking": "", "signature": ""}`.
    @llmdoc O motor local não assina o raciocínio, por isso `signature` vai vazio; os blocos `thinking` que o cliente
            devolver no histórico são descartados na conversão das mensagens.
    """
    if tipo_bloco == "thinking":
        return {"type": "thinking", "thinking": "", "signature": ""}
    return {"type": "text", "text": ""}


def tratar_mensagens(contexto: dict) -> dict:
    """Atende `POST /v1/messages`, em fluxo ou fora de fluxo.

    @param contexto Contexto do núcleo (`corpo`, `cabecalhos`, `consulta`, `motor`, `registro`).
    @return dict Resposta JSON ou SSE no contrato do núcleo.
    @llmdoc Cabeçalhos de versão, beta e autenticação são ignorados; erros saem no formato Anthropic. O pedido é
            conferido no motor (`conferir_no_motor`) antes de escolher entre JSON e SSE. Em fluxo, o comentário SSE
            de `intercalar_manter_vivo` cobre os silêncios que o `ping` não cobre: a espera na fila do núcleo antes do
            `message_start` e uma linha de prefill mais longa que o intervalo.
    """
    motor = contexto["motor"]
    aceita_midia = motor_suporta_multimodal(motor)
    raciocinio_padrao = motor_raciocinio_padrao(motor)
    try:
        try:
            modelo_ativo = id_modelo_ativo(motor)
        except Exception as erro:
            raise ErroAnthropic("api_error", f"Engine failure: {erro}") from erro
        pedido = converter_corpo(
            contexto.get("corpo"),
            aceitar_midia=aceita_midia,
            raciocinio_padrao=raciocinio_padrao,
            modelo_ativo=modelo_ativo,
        )
        conferir_no_motor(motor, pedido)
    except ErroAnthropic as erro:
        return resposta_erro(erro.tipo, erro.mensagem)
    if contexto["corpo"].get("stream") is True:
        return {
            "status": 200,
            "cabecalhos": {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            "sse": intercalar_manter_vivo(gerar_fluxo(motor, pedido)),
        }
    try:
        return {"status": 200, "cabecalhos": {"Content-Type": "application/json"}, "json": gerar_resposta(motor, pedido)}
    except ErroAnthropic as erro:
        return resposta_erro(erro.tipo, erro.mensagem)


def gerar_resposta(motor: Any, pedido: dict) -> dict:
    """Consome o motor inteiro e devolve a mensagem Anthropic fora de fluxo.

    @param motor Motor do contrato (`gerar`).
    @param pedido Pedido já convertido.
    @return dict Mensagem completa com `content` (blocos `thinking`, `text` e `tool_use` na ordem), `stop_reason`,
            `stop_sequence` e `usage`.
    @throws ErroAnthropic Se o motor emitir erro, lançar exceção ou não terminar com `fim`, ou se os argumentos de
            uma chamada tiverem número não finito (`serializar_argumentos`).
    @llmdoc Deltas seguidos do mesmo tipo formam um bloco: `raciocinio` vira `thinking` e `texto` vira `text`; cada
            `chamada` fecha o bloco aberto e abre um `tool_use`. Sem conteúdo nenhum, a resposta traz um único
            bloco `text` vazio.
    """
    try:
        eventos = iter(motor.gerar(pedido))
        inicio = _primeiro_evento(eventos)
        conteudo = []
        for evento in eventos:
            tipo = evento.get("tipo")
            if tipo in BLOCOS_DE_DELTA:
                delta = evento.get("delta", "")
                if not delta:
                    continue
                tipo_bloco = BLOCOS_DE_DELTA[tipo]
                if conteudo and conteudo[-1]["type"] == tipo_bloco:
                    conteudo[-1][tipo_bloco] += delta
                else:
                    conteudo.append(_bloco_vazio(tipo_bloco) | {tipo_bloco: delta})
            elif tipo == "chamada":
                # O núcleo serializa o `input` sem `allow_nan=False`; a conferência fica aqui, como no fluxo.
                serializar_argumentos(evento["argumentos"])
                conteudo.append(_bloco_tool_use(evento, evento["argumentos"]))
            elif tipo == "fim":
                motivo = _motivo_anthropic(evento)
                mensagem = _mensagem_base(pedido, conteudo or [_bloco_vazio("text")],
                                          _uso(inicio, int(evento.get("tokens_saida", 0))))
                mensagem["stop_reason"] = motivo
                mensagem["stop_sequence"] = _sequencia_parada(evento, pedido["parar"])
                return mensagem
            elif tipo == "erro":
                raise ErroAnthropic(_classe_erro(evento), f"engine: {evento.get('mensagem', 'error without a message')}")
    except ErroAnthropic:
        raise
    except Exception as erro:
        raise ErroAnthropic("api_error", f"engine: {type(erro).__name__}: {erro}") from erro
    raise ErroAnthropic("api_error", "engine: ended without an end event")


def gerar_fluxo(motor: Any, pedido: dict) -> Iterator[str]:
    """Produz os blocos SSE da API Anthropic a partir dos eventos do motor.

    @param motor Motor do contrato (`gerar`).
    @param pedido Pedido já convertido.
    @return Iterator[str] Blocos SSE: message_start, ping, blocos de conteúdo (content_block_start,
            content_block_delta*, content_block_stop) com índices crescentes, message_delta e message_stop; ou um
            evento `error` em falha.
    @llmdoc Gerador preguiçoso: o motor só é chamado quando o núcleo começa a enviar. Falha do motor depois do 200
            (inclusive a recusa `recusa_motor`) vira `event: error` no formato Anthropic e encerra o fluxo. Cada bloco
            (`thinking` para os eventos `raciocinio`, `text` para os eventos `texto`) abre no primeiro delta dele e
            fecha quando chega delta de outro tipo ou uma chamada. Sem conteúdo nenhum, sai um bloco de texto vazio
            antes do `message_delta`.
    """
    try:
        eventos = iter(motor.gerar(pedido))
        inicio = _primeiro_evento(eventos)
        mensagem = _mensagem_base(pedido, [], _uso(inicio, 0))
        yield _bloco_sse("message_start", {"type": "message_start", "message": mensagem})
        indice, aberto = -1, None
        yield _bloco_sse("ping", {"type": "ping"})
        for evento in eventos:
            tipo = evento.get("tipo")
            if tipo == "fase":
                yield _bloco_sse("ping", {"type": "ping"})
            elif tipo in BLOCOS_DE_DELTA:
                delta = evento.get("delta", "")
                if not delta:
                    continue
                tipo_bloco = BLOCOS_DE_DELTA[tipo]
                if aberto != tipo_bloco:
                    if aberto is not None:
                        yield _bloco_sse("content_block_stop", {"type": "content_block_stop", "index": indice})
                    indice, aberto = indice + 1, tipo_bloco
                    yield _bloco_sse("content_block_start", {
                        "type": "content_block_start", "index": indice, "content_block": _bloco_vazio(tipo_bloco),
                    })
                yield _bloco_sse("content_block_delta", {
                    "type": "content_block_delta", "index": indice,
                    "delta": {"type": DELTAS_SSE[tipo_bloco], tipo_bloco: delta},
                })
            elif tipo == "chamada":
                argumentos_json = serializar_argumentos(evento["argumentos"])
                if aberto is not None:
                    yield _bloco_sse("content_block_stop", {"type": "content_block_stop", "index": indice})
                    aberto = None
                indice += 1
                yield _bloco_sse("content_block_start", {
                    "type": "content_block_start", "index": indice, "content_block": _bloco_tool_use(evento, {}),
                })
                yield _bloco_sse("content_block_delta", {
                    "type": "content_block_delta", "index": indice,
                    "delta": {"type": "input_json_delta", "partial_json": argumentos_json},
                })
                yield _bloco_sse("content_block_stop", {"type": "content_block_stop", "index": indice})
            elif tipo == "fim":
                motivo = _motivo_anthropic(evento)
                if indice < 0:
                    indice, aberto = 0, "text"
                    yield _bloco_sse("content_block_start", {
                        "type": "content_block_start", "index": 0, "content_block": _bloco_vazio("text"),
                    })
                if aberto is not None:
                    yield _bloco_sse("content_block_stop", {"type": "content_block_stop", "index": indice})
                yield _bloco_sse("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": motivo, "stop_sequence": _sequencia_parada(evento, pedido["parar"])},
                    "usage": {"output_tokens": int(evento.get("tokens_saida", 0))},
                })
                yield _bloco_sse("message_stop", {"type": "message_stop"})
                return
            elif tipo == "erro":
                raise ErroAnthropic(_classe_erro(evento), f"engine: {evento.get('mensagem', 'error without a message')}")
        raise ErroAnthropic("api_error", "engine: ended without an end event")
    except ErroAnthropic as erro:
        yield _bloco_sse("error", {"type": "error", "error": {"type": erro.tipo, "message": erro.mensagem}})
    except Exception as erro:
        yield _bloco_sse("error", {"type": "error", "error": {
            "type": "api_error", "message": f"engine: {type(erro).__name__}: {erro}",
        }})


def _aceita_parametro_midias(fn: Any) -> bool:
    """Verifica via `inspect.signature` se `fn` aceita o parâmetro nomeado `midias` ou `**kwargs`.

    @param fn Callable (`contar_tokens`) a inspecionar.
    @return True se `midias` puder ser passado como argumento nomeado, False caso contrário.
    @llmdoc Substitui `except TypeError` genérico para nunca silenciar `TypeError` interno durante a contagem.
    """
    try:
        parametros = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if "midias" in parametros:
        return parametros["midias"].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parametros.values())


def _contar_tokens_motor(
    motor: Any,
    mensagens: list[dict],
    sistema: str,
    ferramentas: list | None,
    escolha_ferramenta: dict | None,
    variaveis_template: dict | None,
    midias: list[dict] | None,
) -> int:
    """Invoca `contar_tokens` do motor repassando `midias` quando presentes e aceitas pela assinatura.

    @param motor Motor ou `FilaMultiplexada` configurada no contexto.
    @param mensagens Mensagens convertidas do pedido.
    @param sistema Prompt de sistema montado.
    @param ferramentas Lista de ferramentas ou None.
    @param escolha_ferramenta Escolha de ferramentas ou None.
    @param variaveis_template Variáveis do chat template ou None.
    @param midias Lista opcional de mídias multimodais do pedido.
    @return Contagem inteira de tokens (incluindo estimativa visual para `midias` quando o motor suporta).
    @llmdoc Quando `motor` é `FilaMultiplexada`, encaminha `midias` diretamente ao motor interno (sem ocupar vaga).
            Inspeciona `inspect.signature(fn).parameters` antes de passar `midias=midias`, deixando qualquer
            `TypeError` interno falhar alto.
    """
    if midias:
        alvo = motor
        interno = getattr(motor, "_motor", None)
        if interno is not None and not isinstance(getattr(motor, "suporta_multimodal", None), bool):
            alvo = interno
        fn = alvo.contar_tokens
        if _aceita_parametro_midias(fn):
            return int(
                fn(
                    mensagens,
                    sistema,
                    ferramentas,
                    escolha_ferramenta,
                    variaveis_template,
                    midias=midias,
                )
            )
    return int(
        motor.contar_tokens(
            mensagens,
            sistema,
            ferramentas,
            escolha_ferramenta,
            variaveis_template,
        )
    )


def tratar_contagem(contexto: dict) -> dict:
    """Atende `POST /v1/messages/count_tokens`.

    @param contexto Contexto do núcleo (`corpo`, `motor`...).
    @return dict Resposta JSON `{"input_tokens": n}` ou erro Anthropic.
    @llmdoc Converte `system`, `messages` (inclusive os blocos `tool_addition` das mensagens `system` e anexos
            multimodais quando suportados), `tools`, `tool_choice` e `thinking` como em `/v1/messages` e usa
            `motor.contar_tokens` incluindo a estimativa visual para `midias`.
    """
    corpo = contexto.get("corpo")
    aceita_midia = motor_suporta_multimodal(contexto.get("motor"))
    try:
        if not isinstance(corpo, dict):
            raise ErroAnthropic("invalid_request_error", "request body must be a JSON object")
        _modelo_do_corpo(corpo)
        midias: list[dict] = []
        mensagens, textos_sistema, adicoes = converter_mensagens(
            corpo.get("messages"), aceitar_midia=aceita_midia, midias=midias
        )
        sistema = sistema_do_pedido(corpo, textos_sistema)
        campos = converter_ferramentas(corpo, adicoes)
        raciocinio = converter_raciocinio(corpo.get("thinking"), "escolha_ferramenta" in campos)
        total = _contar_tokens_motor(
            contexto["motor"],
            mensagens,
            sistema,
            campos.get("ferramentas"),
            campos.get("escolha_ferramenta"),
            raciocinio.get("variaveis_template"),
            midias or None,
        )
    except ErroAnthropic as erro:
        return resposta_erro(erro.tipo, erro.mensagem)
    except PedidoInvalido as recusa:
        evento = recusa.evento()
        return resposta_erro(_classe_erro(evento), f"engine: {evento['mensagem']}")
    except ValueError as erro:
        return resposta_erro("invalid_request_error", f"engine: {erro}")
    except Exception as erro:
        return resposta_erro("api_error", f"engine: {type(erro).__name__}: {erro}")
    return {"status": 200, "cabecalhos": {"Content-Type": "application/json"}, "json": {"input_tokens": total}}
