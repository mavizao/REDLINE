"""Tradutor da API OpenAI para o motor do servidor redline.

Converte os pedidos HTTP no formato da API OpenAI (Chat Completions e Completions
legado) para o pedido interno do motor descrito em `CONTRATO.md` e converte os
eventos do motor de volta para as respostas e os chunks SSE da OpenAI.

Responsabilidades:
- `POST /v1/chat/completions`: valida o corpo, traduz `messages` (papéis
  `system`, `developer`, `user`, `assistant` e `tool`; conteúdo em string ou em
  lista de partes de texto), valida `reasoning_effort` (vocabulário da OpenAI;
  `none` desliga o raciocínio), `enable_thinking` e `chat_template_kwargs` do
  checkpoint, e devolve `chat.completion` ou o fluxo de
  `chat.completion.chunk` terminado em `data: [DONE]`;
- `POST /v1/completions`: Completions legado, só com `prompt` de texto;
- `GET /v1/models`: lista os modelos Qwen reais (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`) com indicação do modelo ativo;
- `GET /health`: estado resumido do motor;
- erros sempre no formato `{"error": {"message", "type", "param", "code"}}`.

Chamada de função (tool use):
- `tools` (cada item `{"type": "function", "function": {"name", "description",
  "parameters"}}`) vira `ferramentas` do pedido, na forma do chat template (o
  campo `strict` é aceito e ignorado);
- `tool_choice`: `auto` (ou ausente) passa as ferramentas; `none` não as passa
  ao template (mas `tools` continua validado, 400 se malformado); `required`
  vira escolha obrigatória e `{"type": "function", "function": {"name"}}` vira
  escolha específica (o motor força o começo da resposta com `<tool_call>` e
  desliga o raciocínio; por isso `enable_thinking` verdadeiro ou
  `reasoning_effort` diferente de `none` junto com escolha forçada são 400).
  Função nomeada fora de
  `tools` é 400;
- `parallel_tool_calls: false` vira `chamada_unica`: só a primeira chamada sai
  em `tool_calls`, as demais são descartadas e o descarte vai ao
  `diagnostico_ferramentas` do Registro; `finish_reason` continua `tool_calls`;
- histórico: `tool_calls` do assistente (com `function.arguments` em string
  JSON de objeto) viram `chamadas` estruturadas, e cada mensagem `tool` vira
  mensagem `tool` do motor com `id_chamada` = `tool_call_id`, conferida contra as
  chamadas pendentes (400 se não casar);
- resposta: eventos `chamada` do motor viram `message.tool_calls` (`id` =
  `call_` + ID do motor, `type: function`, `function.name`, `function.arguments`
  em string JSON), `finish_reason` é `tool_calls` e `content` é nulo quando não
  houve texto; em fluxo, cada chamada sai em `delta.tool_calls` com `index`,
  `id`, `type` e `function.name` (com `arguments` vazio) e depois os
  `function.arguments`. Os argumentos passam por `serializar_argumentos` (sem
  `NaN` nem `Infinity`); um não finito vira erro 500. O `content` (e a soma dos
  deltas em fluxo) é a junção dos trechos de texto: o texto gerado depois de
  chamadas, quando já houve texto antes, chega do motor começando com os
  espaços que o modelo gerou antes dele, então os trechos não ficam colados.

Raciocínio: quando o prompt abre `<think>`, o motor separa o raciocínio do
modelo (o que vem antes de `</think>`) em eventos `raciocinio`, com ou sem
ferramentas, que saem em `message.reasoning_content` (ausente quando não houve
raciocínio) e, em fluxo, em `delta.reasoning_content`; nunca entram em
`content`. No Completions legado, saem em `choices[0].reasoning_content`, fora
de `text`.

Conexão viva em fluxo: os dois fluxos (chat e legado) passam por `nucleo.manter_vivo.intercalar_manter_vivo`, que
manda o comentário SSE padrão (`: keep-alive`) a cada silêncio de INTERVALO_MANTER_VIVO_S: a espera na fila, o
preparo da troca e o prefill (cerca de 27 minutos no perfil de 1.048.576 tokens do Qwen4) não deixam a conexão muda.
O comentário não é chunk: clientes da API OpenAI o descartam.

Recusa antes da geração: o pedido montado passa por `motor.conferir_pedido`
antes de abrir a resposta; a recusa (`PedidoInvalido`) sai como 400
`invalid_request_error` em JSON, também com `stream: true`, com o `code` de
`_CODIGO_RECUSA`. A recusa que o motor só pode dar depois do início
(`recusa_motor`) chega como bloco `{"error": ...}` do fluxo, sem `[DONE]`. Com a
fila reservada para uma troca de modelo ou de perfil, o pedido recebe 503
`model_switch_in_progress`.

Campos aceitos e ignorados de propósito: `user` e `seed` (o pedido do motor não
tem campo para eles), `stream_options` fora de fluxo, `model` (qualquer nome é
servido pelo modelo ativo, cujo id real volta em `model` da resposta; só o id
aposentado `redline` é recusado com 404 `model_not_found` e a lista dos ids válidos, por
`catalogo_modelos.recusa_modelo_legado`). Campos desconhecidos também são
ignorados, como faz a API oficial com campos opcionais. As mensagens de erro
devolvidas ao cliente são em inglês (superfície pública REDLINE), e as métricas
do motor saem na extensão `x_redline.metrics` do último chunk de uso, com as chaves em inglês.

@package redline.server.translators
@llmdoc Tradutor OpenAI: Chat Completions (com e sem fluxo), Completions legado,
    lista de modelos e saúde, sobre a interface `Motor.gerar` do contrato fixo.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
import time
import uuid
from typing import Any, Iterator

from ..backend.base import (
    LIMITE_MIDIA_ITEM_BYTES,
    LIMITE_MIDIA_TOTAL_BYTES,
    MARCADOR_IMAGEM,
    MARCADOR_VIDEO,
    MIMES_IMAGEM_ACEITOS,
    MIMES_PDF_ACEITOS,
    MIMES_VIDEO_ACEITOS,
    MODELO_PADRAO,
    PRESENCE_PENALTY_MAX,
    PRESENCE_PENALTY_MIN,
    PRESENCE_PENALTY_PADRAO_NON_THINKING,
    TEMPERATURA_PADRAO_NON_THINKING,
    TOP_K_PADRAO_NON_THINKING,
    TOP_P_PADRAO_NON_THINKING,
    PedidoInvalido,
    modelo_eh_mistral,
    motor_raciocinio_padrao,
    motor_suporta_multimodal,
    numero_finito_ou_none,
    padroes_amostragem_modo,
    sanitizar_marcadores_visao,
    valor_publico_en,
)
from ..backend.tools import ferramenta_template, preparar_ferramentas, serializar_argumentos, validar_historico
from ..core.attachments import ErroAnexo, extrair_texto_pdf_ou_sinalizar_escaneado, sanitizar_nome_arquivo
from ..core.model_catalog import ControladorTrocaModelo, id_modelo_ativo, motor_saudavel, recusa_modelo_legado
from ..core.queue import ErroTrocaModeloEmAndamento
from ..core.keepalive import intercalar_manter_vivo
from ..metrics.registry import nome_metrica_en

MODELO = MODELO_PADRAO
"""Identificador padrão de fallback quando o motor não expõe nome próprio."""

TEMPERATURA_PADRAO = TEMPERATURA_PADRAO_NON_THINKING
"""Temperatura padrão do servidor (`0.7`, modo Non-thinking com raciocínio desligado por padrão; Thinking usa `1.0`)."""

TOP_P_PADRAO = TOP_P_PADRAO_NON_THINKING
"""Nucleus sampling (`top_p`) padrão do servidor (`0.80`, Non-thinking; Thinking usa `0.95`)."""

TOP_K_PADRAO = TOP_K_PADRAO_NON_THINKING
"""Filtro `top_k` padrão oficial Qwen (`20`) quando omitido (`0` = desabilitado)."""

PRESENCE_PENALTY_PADRAO = PRESENCE_PENALTY_PADRAO_NON_THINKING
"""Penalidade de presença padrão do servidor (`1.5`, Non-thinking; Thinking usa `0.0`)."""

MAX_PARADAS = 4
"""Número máximo de sequências em `stop`, igual ao da API OpenAI."""

_MOTIVO_FIM = {"fim_turno": "stop", "parada": "stop", "max_tokens": "length", "chamada": "tool_calls"}
"""Tradução de `motivo` do evento `fim` do motor para `finish_reason` da OpenAI."""

_CODIGO_RECUSA = {
    "contexto_excedido": "context_length_exceeded",
    "saida_excedida": "invalid_value",
    "recusa_motor": "engine_refused_request",
    "conteudo_invalido": "invalid_value",
}
"""Tradução de `recusa` do evento `erro` com `pedido_invalido` para o `code` do erro 400 da OpenAI."""

PREFIXO_ID_CHAMADA = "call_"
"""Prefixo do `id` das `tool_calls` emitidas (o motor gera a parte hexadecimal)."""

_PAPEIS_ACEITOS = ("system", "developer", "user", "assistant", "tool")

ESFORCOS_OPENAI = {"none": None, "minimal": "low", "low": "low", "medium": "medium", "high": "xhigh",
                   "xhigh": "xhigh", "max": "xhigh"}
"""`reasoning_effort` da API OpenAI → esforço canônico do template Qwen (`xhigh`, `medium`, `low`); None = desligado.

Os três níveis canônicos do servidor para Qwen são `low`, `medium` e `xhigh`. `minimal` cai em `low`, `high`/`max`
caem em `xhigh` e `none` desliga o raciocínio.
"""

ESFORCOS_OPENAI_MISTRAL = {"none": None, "minimal": "low", "low": "low", "medium": "high", "high": "high",
                           "xhigh": "max", "max": "max"}
"""`reasoning_effort` da API OpenAI → esforço nativo Tekken V15 (`low`, `high`, `max`); None = desligado.

Preserva o nível nativo `high` do Mistral 5 sem escalá-lo para `max`, e traduz `medium` → `high` e `xhigh` → `max`.
"""

ESFORCOS_TEMPLATE_MISTRAL = {"low": "low", "high": "high", "max": "max"}
"""Valores crus aceitos em `chat_template_kwargs.reasoning_effort` no template Tekken V15 do Mistral 5."""

CHAVES_KWARGS_TEMPLATE = ("enable_thinking", "reasoning_effort")
"""Chaves aceitas em `chat_template_kwargs` (convenção do vLLM e do SGLang), com os valores crus do template."""


class ErroOpenAI(Exception):
    """Erro de requisição que vira uma resposta no formato de erro da OpenAI.

    @llmdoc Exceção interna levantada durante a validação ou a geração; o
        manipulador da rota a converte em `{"error": {...}}` com o status dado.
    """

    def __init__(self, status: int, mensagem: str, tipo: str = "invalid_request_error",
                 codigo: str | None = None, parametro: str | None = None) -> None:
        """Guarda os dados do erro.

        @param status Status HTTP da resposta (400, 404, 500, 503 ...).
        @param mensagem Texto legível do erro, em inglês.
        @param tipo Valor do campo `type` (`invalid_request_error`, `server_error` ...).
        @param codigo Valor do campo `code`, ou None.
        @param parametro Nome do parâmetro culpado (campo `param`), ou None.
        @return None
        @llmdoc Construtor simples; não valida nada.
        """
        super().__init__(mensagem)
        self.status = status
        self.mensagem = mensagem
        self.tipo = tipo
        self.codigo = codigo
        self.parametro = parametro

    def corpo(self) -> dict:
        """Monta o corpo JSON do erro no formato da OpenAI.

        @return Dicionário `{"error": {"message", "type", "param", "code"}}`.
        @llmdoc Usado tanto na resposta JSON quanto no evento SSE de erro.
        """
        return {"error": {"message": self.mensagem, "type": self.tipo,
                          "param": self.parametro, "code": self.codigo}}


def _resposta_erro(erro: ErroOpenAI) -> dict:
    """Converte um `ErroOpenAI` em `Resposta` do núcleo.

    @param erro Erro a converter.
    @return `{"status", "cabecalhos", "json"}` com o corpo de erro.
    @llmdoc Ponto único de saída de erro das rotas JSON.
    """
    return {"status": erro.status, "cabecalhos": {}, "json": erro.corpo()}


def _bloco_sse(dados: Any) -> str:
    """Formata um bloco SSE `data:` completo, terminado em linha vazia.

    @param dados Objeto serializável em JSON ou a string literal `[DONE]`.
    @return Bloco SSE pronto para o núcleo escrever.
    @llmdoc Segue o formato da OpenAI: só linhas `data:`, sem `event:`.
    """
    texto = dados if isinstance(dados, str) else json.dumps(dados, ensure_ascii=False)
    return f"data: {texto}\n\n"


def _exigir_corpo(contexto: dict) -> dict:
    """Obtém o corpo JSON da requisição e exige que seja um objeto.

    @param contexto Contexto da rota (`corpo`, `motor` ...).
    @return O corpo como dicionário.
    @throws ErroOpenAI 400 quando o corpo falta ou não é um objeto JSON; 404 `model_not_found` com `param` nulo (a
        forma que a API oficial devolve para modelo inexistente) quando `model` é o id aposentado `redline`, com os ids
        válidos na mensagem.
    @llmdoc Primeira validação de toda rota POST; a recusa do id antigo vale para Chat Completions e Completions.
    """
    corpo = contexto.get("corpo")
    if not isinstance(corpo, dict):
        raise ErroOpenAI(400, "The request body must be a JSON object.", codigo="invalid_body")
    recusa = recusa_modelo_legado(corpo.get("model"))
    if recusa is not None:
        raise ErroOpenAI(404, recusa, codigo="model_not_found")
    return corpo


_ESQUEMAS_URL_BLOQUEADOS = ("http://", "https://", "file://", "ftp://")


def _decodificar_midia_base64(
    dados_b64: Any,
    caminho: str,
    controle_bytes: list[int],
    *,
    somar_total: bool = True,
) -> tuple[str, bytes]:
    """Valida e decodifica base64 inline de mídia respeitando os limites por item e totais.

    @param dados_b64 Texto base64 sem prefixo `data:`.
    @param caminho Caminho do parâmetro para a mensagem de erro.
    @param controle_bytes Lista de 1 inteiro acumulando o total de bytes de mídia do pedido.
    @param somar_total Se True, contabiliza o item imediatamente no limite total de 42 MiB.
    @return Tupla `(b64_normalizado, bytes_decodificados)`.
    @throws ErroOpenAI 400 para base64 ausente, inválido, vazio ou acima dos limites de tamanho.
    @llmdoc Verifica o tamanho antes e depois da decodificação para impedir abuso de memória no servidor HTTP.
    """
    if not isinstance(dados_b64, str) or not dados_b64.strip():
        raise ErroOpenAI(400, f"`{caminho}`: base64 data must be a non-empty string.",
                         codigo="invalid_value", parametro=caminho)
    b64_limpo = re.sub(r"\s+", "", dados_b64)
    limite_item_mib = LIMITE_MIDIA_ITEM_BYTES // (1024 * 1024)
    limite_total_mib = LIMITE_MIDIA_TOTAL_BYTES // (1024 * 1024)
    limite_b64 = ((LIMITE_MIDIA_ITEM_BYTES + 2) // 3) * 4 + 16
    if len(b64_limpo) > limite_b64:
        raise ErroOpenAI(400, f"`{caminho}`: media item exceeds the {limite_item_mib} MiB limit.",
                         codigo="invalid_value", parametro=caminho)
    try:
        bruto = base64.b64decode(b64_limpo, validate=True)
    except (binascii.Error, ValueError) as erro:
        raise ErroOpenAI(400, f"`{caminho}`: invalid base64 payload: {erro}",
                         codigo="invalid_value", parametro=caminho) from erro
    if not bruto:
        raise ErroOpenAI(400, f"`{caminho}`: base64 payload decoded to empty data.",
                         codigo="invalid_value", parametro=caminho)
    if len(bruto) > LIMITE_MIDIA_ITEM_BYTES:
        raise ErroOpenAI(400, f"`{caminho}`: media item exceeds the {limite_item_mib} MiB limit.",
                         codigo="invalid_value", parametro=caminho)
    if somar_total:
        if controle_bytes[0] + len(bruto) > LIMITE_MIDIA_TOTAL_BYTES:
            raise ErroOpenAI(400, f"`{caminho}`: total media size exceeds the {limite_total_mib} MiB limit.",
                             codigo="invalid_value", parametro=caminho)
        controle_bytes[0] += len(bruto)
    return b64_limpo, bruto


def _interpretar_data_uri(
    url: Any,
    mimes_aceitos: tuple[str, ...],
    caminho: str,
    controle_bytes: list[int],
    *,
    somar_total: bool = True,
) -> tuple[str, str, bytes]:
    """Valida um data URI `data:<mime>;base64,...` bloqueando URLs remotas ou locais (SSRF fail-closed).

    @param url Valor recebido no campo de URL/data URI.
    @param mimes_aceitos Tupla de tipos MIME permitidos para o bloco.
    @param caminho Caminho do parâmetro para a mensagem de erro.
    @param controle_bytes Acumulador de bytes de mídia do pedido.
    @param somar_total Se True, soma imediatamente ao orçamento total de 42 MiB.
    @return Tupla `(mime_normalizado, b64_normalizado, bytes_decodificados)`.
    @throws ErroOpenAI 400 para URL remota/arquivo (SSRF), áudio, MIME não suportado ou base64 inválido.
    @llmdoc Nunca realiza requisições HTTP ou leitura de arquivos locais a partir de URLs enviadas pelo cliente.
    """
    if not isinstance(url, str) or not url.strip():
        raise ErroOpenAI(400, f"`{caminho}`: expected a non-empty `data:<mime>;base64,...` URI.",
                         codigo="invalid_value", parametro=caminho)
    texto = url.strip()
    texto_min = texto.lower()
    if texto_min.startswith(_ESQUEMAS_URL_BLOQUEADOS) or not texto_min.startswith("data:"):
        raise ErroOpenAI(
            400,
            f"`{caminho}`: remote or file URLs are not accepted for security; only inline "
            "`data:<mime>;base64,...` URIs are supported.",
            codigo="invalid_value",
            parametro=caminho,
        )
    corpo_uri = texto[5:]
    if "," not in corpo_uri:
        raise ErroOpenAI(400, f"`{caminho}`: malformed data URI; expected `data:<mime>;base64,<data>`.",
                         codigo="invalid_value", parametro=caminho)
    cabecalho, carga = corpo_uri.split(",", 1)
    partes_cab = [p.strip().lower() for p in cabecalho.split(";") if p.strip()]
    if len(partes_cab) < 2 or partes_cab[-1] != "base64":
        raise ErroOpenAI(400, f"`{caminho}`: data URI must be base64-encoded (`data:<mime>;base64,<data>`).",
                         codigo="invalid_value", parametro=caminho)
    mime = "image/jpeg" if partes_cab[0] == "image/jpg" else partes_cab[0]
    if mime.startswith("audio/"):
        raise ErroOpenAI(400, f"`{caminho}`: audio inputs are not supported by this model.",
                         codigo="unsupported_content", parametro=caminho)
    if mime not in mimes_aceitos:
        raise ErroOpenAI(
            400,
            f"`{caminho}`: MIME type `{mime}` is not supported; accepted: {', '.join(mimes_aceitos)}.",
            codigo="unsupported_content",
            parametro=caminho,
        )
    b64_limpo, bruto = _decodificar_midia_base64(carga, caminho, controle_bytes, somar_total=somar_total)
    return mime, b64_limpo, bruto


def _traduzir_parte_pdf(
    parte: dict,
    caminho: str,
    midias: list[dict],
    controle_bytes: list[int],
) -> str:
    """Processa parte `file` ou `input_file` com PDF base64: extrai texto ou anexa como mídia visual.

    @param parte Objeto de parte OpenAI (`file` ou `input_file`).
    @param caminho Caminho do parâmetro para mensagens de erro.
    @param midias Lista acumuladora de mídias do pedido.
    @param controle_bytes Acumulador de bytes de mídia do pedido.
    @return Texto extraído do PDF ou `MARCADOR_IMAGEM` quando o PDF é escaneado sem texto.
    @throws ErroOpenAI 400 para URL remota (SSRF), MIME inválido, PDF corrompido/criptografado ou excesso de tamanho.
    @llmdoc Usa `anexos.extrair_texto_pdf_ou_sinalizar_escaneado`; só contabiliza na carga visual quando escaneado.
    """
    arq = parte.get("file") if isinstance(parte.get("file"), dict) else parte
    if arq.get("file_url") is not None or arq.get("url") is not None:
        raise ErroOpenAI(
            400,
            f"`{caminho}`: remote or file URLs are not accepted for security; provide inline base64 `file_data`.",
            codigo="invalid_value",
            parametro=caminho,
        )
    nome_bruto = arq.get("filename")
    nome: str | None = None
    if nome_bruto is not None:
        if not isinstance(nome_bruto, str):
            raise ErroOpenAI(400, f"`{caminho}`: `filename` must be a string.",
                             codigo="invalid_type", parametro=caminho)
        if nome_bruto.strip():
            try:
                nome = sanitizar_nome_arquivo(nome_bruto)
            except ErroAnexo as erro:
                raise ErroOpenAI(400, f"`{caminho}`: {erro.mensagem}",
                                 codigo="invalid_value", parametro=caminho) from erro
    dados_arq = arq.get("file_data")
    if not isinstance(dados_arq, str) or not dados_arq.strip():
        raise ErroOpenAI(400, f"`{caminho}`: `{parte.get('type')}` requires inline base64 `file_data`.",
                         codigo="invalid_value", parametro=caminho)
    dados_strip = dados_arq.strip()
    if dados_strip.lower().startswith(_ESQUEMAS_URL_BLOQUEADOS):
        raise ErroOpenAI(
            400,
            f"`{caminho}`: remote or file URLs are not accepted for security; only inline base64 `file_data` is supported.",
            codigo="invalid_value",
            parametro=caminho,
        )
    if dados_strip.lower().startswith("data:"):
        mime, b64_limpo, bruto = _interpretar_data_uri(
            dados_strip, MIMES_PDF_ACEITOS, caminho, controle_bytes, somar_total=False
        )
    else:
        mime_bruto = str(arq.get("mime_type") or arq.get("media_type") or "application/pdf").strip().lower()
        if mime_bruto.startswith("audio/"):
            raise ErroOpenAI(400, f"`{caminho}`: audio inputs are not supported by this model.",
                             codigo="unsupported_content", parametro=caminho)
        if mime_bruto not in MIMES_PDF_ACEITOS:
            raise ErroOpenAI(
                400,
                f"`{caminho}`: MIME type `{mime_bruto}` is not supported; accepted: {', '.join(MIMES_PDF_ACEITOS)}.",
                codigo="unsupported_content",
                parametro=caminho,
            )
        b64_limpo, bruto = _decodificar_midia_base64(dados_strip, caminho, controle_bytes, somar_total=False)
        mime = mime_bruto
    try:
        texto_pdf, _paginas, escaneado = extrair_texto_pdf_ou_sinalizar_escaneado(bruto)
    except ErroAnexo as erro:
        raise ErroOpenAI(400, f"`{caminho}`: {erro.mensagem}", codigo="invalid_value", parametro=caminho) from erro
    if not escaneado and texto_pdf is not None:
        texto_limpo = sanitizar_marcadores_visao(texto_pdf)
        return sanitizar_marcadores_visao(f"[PDF: {nome}]\n{texto_limpo}") if nome else texto_limpo
    limite_total_mib = LIMITE_MIDIA_TOTAL_BYTES // (1024 * 1024)
    if controle_bytes[0] + len(bruto) > LIMITE_MIDIA_TOTAL_BYTES:
        raise ErroOpenAI(400, f"`{caminho}`: total media size exceeds the {limite_total_mib} MiB limit.",
                         codigo="invalid_value", parametro=caminho)
    controle_bytes[0] += len(bruto)
    item: dict[str, Any] = {"tipo": "pdf", "mime": mime, "dados_b64": b64_limpo}
    if nome:
        item["nome"] = nome
    midias.append(item)
    return MARCADOR_IMAGEM


def _texto_do_conteudo(
    conteudo: Any,
    parametro: str,
    aceitar_nulo: bool = False,
    *,
    aceitar_midia: bool = False,
    midias: list[dict] | None = None,
    controle_bytes: list[int] | None = None,
) -> str:
    """Extrai o texto (e marcadores multimodais quando suportado) de um `content` da OpenAI.

    @param conteudo Valor de `content` (string ou lista de partes).
    @param parametro Caminho do parâmetro para a mensagem de erro (ex.: `messages[2].content`).
    @param aceitar_nulo Se True, `None` vale como texto vazio (assistente com `tool_calls`).
    @param aceitar_midia Se True, aceita `image_url`, `input_image`, `video_url`, `video`, `file` e `input_file`.
    @param midias Lista acumuladora onde itens visuais aceitos são anexados na ordem exata de aparição.
    @param controle_bytes Lista `[total_bytes]` compartilhada para limitar o total de mídia do pedido.
    @return Texto concatenado das partes (com marcadores `<|vision_start|>...<|vision_end|>` nas posições exatas).
    @throws ErroOpenAI 400 para áudio, URL remota (SSRF), mídia em motor texto-only ou formato inválido.
    @llmdoc Partes `text` e `refusal` viram texto; quando `aceitar_midia` é falso (ex.: APU texto-only ou
        mensagem `system`), qualquer parte multimodal é recusada com 400 preservando a compatibilidade.
    """
    if conteudo is None and aceitar_nulo:
        return ""
    if isinstance(conteudo, str):
        return sanitizar_marcadores_visao(conteudo)
    if not isinstance(conteudo, list):
        raise ErroOpenAI(400, f"`{parametro}` must be a string or a list of content parts.",
                         codigo="invalid_type", parametro=parametro)
    if midias is None:
        midias = []
    if controle_bytes is None:
        controle_bytes = [0]
    pedacos: list[str] = []
    for indice, parte in enumerate(conteudo):
        caminho = f"{parametro}[{indice}]"
        if not isinstance(parte, dict):
            raise ErroOpenAI(400, f"`{caminho}` must be an object with `type`.",
                             codigo="invalid_type", parametro=caminho)
        tipo = parte.get("type")
        if tipo == "text":
            texto = parte.get("text")
            if not isinstance(texto, str):
                raise ErroOpenAI(400, f"`{caminho}` must carry its text as a string.",
                                 codigo="invalid_type", parametro=caminho)
            pedacos.append(sanitizar_marcadores_visao(texto))
        elif tipo == "refusal":
            texto = parte.get("refusal")
            if not isinstance(texto, str):
                raise ErroOpenAI(400, f"`{caminho}` must carry its text as a string.",
                                 codigo="invalid_type", parametro=caminho)
            pedacos.append(sanitizar_marcadores_visao(texto))
        elif tipo in ("input_audio", "audio"):
            raise ErroOpenAI(400, f"`{caminho}`: audio inputs are not supported by this model.",
                             codigo="unsupported_content", parametro=caminho)
        elif tipo in ("image_url", "input_image", "image"):
            if not aceitar_midia:
                raise ErroOpenAI(400, f"`{caminho}`: images are not supported; the local model only accepts text.",
                                 codigo="unsupported_content", parametro=caminho)
            if tipo == "image_url":
                img = parte.get("image_url")
                url = img.get("url") if isinstance(img, dict) else img
                mime, b64_limpo, _ = _interpretar_data_uri(url, MIMES_IMAGEM_ACEITOS, caminho, controle_bytes)
            elif tipo == "input_image":
                if parte.get("image_url") is not None:
                    img = parte["image_url"]
                    url = img.get("url") if isinstance(img, dict) else img
                    mime, b64_limpo, _ = _interpretar_data_uri(url, MIMES_IMAGEM_ACEITOS, caminho, controle_bytes)
                elif parte.get("b64_json") is not None:
                    bruto_b64 = parte["b64_json"]
                    if isinstance(bruto_b64, str) and bruto_b64.strip().lower().startswith(_ESQUEMAS_URL_BLOQUEADOS):
                        raise ErroOpenAI(
                            400,
                            f"`{caminho}`: remote or file URLs are not accepted for security; only inline base64 data is supported.",
                            codigo="invalid_value",
                            parametro=caminho,
                        )
                    if isinstance(bruto_b64, str) and bruto_b64.strip().lower().startswith("data:"):
                        mime, b64_limpo, _ = _interpretar_data_uri(bruto_b64, MIMES_IMAGEM_ACEITOS, caminho, controle_bytes)
                    else:
                        mime_bruto = str(parte.get("mime_type") or parte.get("media_type") or "image/png").strip().lower()
                        mime = "image/jpeg" if mime_bruto == "image/jpg" else mime_bruto
                        if mime.startswith("audio/"):
                            raise ErroOpenAI(400, f"`{caminho}`: audio inputs are not supported by this model.",
                                             codigo="unsupported_content", parametro=caminho)
                        if mime not in MIMES_IMAGEM_ACEITOS:
                            raise ErroOpenAI(
                                400,
                                f"`{caminho}`: MIME type `{mime}` is not supported; accepted: {', '.join(MIMES_IMAGEM_ACEITOS)}.",
                                codigo="unsupported_content",
                                parametro=caminho,
                            )
                        b64_limpo, _ = _decodificar_midia_base64(bruto_b64, caminho, controle_bytes)
                else:
                    raise ErroOpenAI(400, f"`{caminho}`: `input_image` requires `image_url` or `b64_json`.",
                                     codigo="invalid_value", parametro=caminho)
            else:
                raise ErroOpenAI(400, f"`{caminho}`: use `image_url` or `input_image` for images.",
                                 codigo="invalid_value", parametro=caminho)
            midias.append({"tipo": "imagem", "mime": mime, "dados_b64": b64_limpo})
            pedacos.append(MARCADOR_IMAGEM)
        elif tipo in ("video_url", "video"):
            if not aceitar_midia:
                raise ErroOpenAI(400, f"`{caminho}`: `{tipo}` content is not supported; the local model only accepts text.",
                                 codigo="unsupported_content", parametro=caminho)
            vid = parte.get("video_url") if parte.get("video_url") is not None else parte.get("video")
            url = vid.get("url") if isinstance(vid, dict) else vid
            mime, b64_limpo, _ = _interpretar_data_uri(url, MIMES_VIDEO_ACEITOS, caminho, controle_bytes)
            midias.append({"tipo": "video", "mime": mime, "dados_b64": b64_limpo})
            pedacos.append(MARCADOR_VIDEO)
        elif tipo in ("file", "input_file"):
            if not aceitar_midia:
                raise ErroOpenAI(400, f"`{caminho}`: `{tipo}` content is not supported; the local model only accepts text.",
                                 codigo="unsupported_content", parametro=caminho)
            pedacos.append(_traduzir_parte_pdf(parte, caminho, midias, controle_bytes))
        else:
            raise ErroOpenAI(400, f"`{caminho}`: unknown part type `{tipo}`.",
                             codigo="invalid_value", parametro=caminho)
    return "".join(pedacos)


def _sanitizar_valor_json(valor: Any) -> Any:
    """Sanitiza recursivamente todas as strings de uma estrutura JSON contra marcadores visuais reservados.

    @param valor Estrutura JSON arbitrária (`str`, `list`, `dict` ou valor escalar).
    @return Nova estrutura com todas as strings sanitizadas por `sanitizar_marcadores_visao`, sem mutar a entrada.
    @llmdoc Protege `tools[].function.parameters` e `tool_calls[].function.arguments` contra injeção de marcadores.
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


def _chamadas_estruturadas(chamadas: Any, parametro: str) -> list[dict]:
    """Converte `tool_calls` de uma mensagem do assistente nas `chamadas` do motor.

    @param chamadas Valor de `tool_calls`.
    @param parametro Caminho do parâmetro para a mensagem de erro.
    @return Lista `[{"id", "nome", "argumentos": dict}]`, na ordem recebida.
    @throws ErroOpenAI 400 quando `tool_calls` não é lista de objetos com `function`, ou quando
        `function.arguments` não é string JSON de um objeto.
    @llmdoc `arguments` vazio vale como objeto vazio e passa por `_sanitizar_valor_json` sem mutar o payload original.
        ID e nome são conferidos por `validar_historico` em `_traduzir_mensagens`.
    """
    if not isinstance(chamadas, list):
        raise ErroOpenAI(400, f"`{parametro}` must be a list.", codigo="invalid_type", parametro=parametro)
    saida = []
    for indice, chamada in enumerate(chamadas):
        caminho = f"{parametro}[{indice}]"
        if not isinstance(chamada, dict) or not isinstance(chamada.get("function"), dict):
            raise ErroOpenAI(400, f"`{caminho}` must be an object with `function`.",
                             codigo="invalid_type", parametro=caminho)
        funcao = chamada["function"]
        argumentos = funcao.get("arguments")
        try:
            argumentos = json.loads(argumentos) if argumentos else {}
        except (TypeError, json.JSONDecodeError):
            argumentos = None
        if not isinstance(argumentos, dict):
            raise ErroOpenAI(400, f"`{caminho}.function.arguments` must be a JSON string of an object.",
                             codigo="invalid_value", parametro=f"{caminho}.function.arguments")
        nome_func = funcao.get("name")
        if isinstance(nome_func, str):
            nome_func = sanitizar_marcadores_visao(nome_func)
        saida.append({"id": chamada.get("id"), "nome": nome_func, "argumentos": _sanitizar_valor_json(argumentos)})
    return saida


def _traduzir_mensagens(mensagens: Any, *, aceitar_midia: bool = False) -> tuple[str, list[dict], list[dict]]:
    """Traduz `messages` da OpenAI para `sistema`, `mensagens` e `midias` do motor.

    @param mensagens Valor de `messages`.
    @param aceitar_midia Se True, aceita partes multimodais em mensagens `user` e `tool`.
    @return Tupla `(sistema, mensagens, midias)` no contrato do motor (assistente com `chamadas`, `tool` com
        `id_chamada`, `midias` na mesma ordem dos marcadores inseridos no texto).
    @throws ErroOpenAI 400 para lista vazia, papel desconhecido, conteúdo inválido ou mensagem `tool` que não
        responde a uma chamada pendente.
    @llmdoc `system` e `developer` anteriores à primeira mensagem de conversa vão para `sistema` (unidos por linha em
        branco, sempre texto puro); `system` e `developer` tardios (após o início da conversa) permanecem em ordem
        cronológica em `saida` com `papel="system"` quando não vazios, sem alterar o bloco `system` inicial nem
        invalidar o cache de prefixo KV. Mensagens `user` seguidas são unidas, e assistentes seguidos também
        (somando as chamadas); mensagens `tool` e `system` tardias nunca são unidas.
    """
    if not isinstance(mensagens, list) or not mensagens:
        raise ErroOpenAI(400, "`messages` must be a non-empty list.", codigo="invalid_value", parametro="messages")
    sistema: list[str] = []
    saida: list[dict] = []
    midias: list[dict] = []
    controle_bytes = [0]
    for indice, mensagem in enumerate(mensagens):
        caminho = f"messages[{indice}]"
        if not isinstance(mensagem, dict):
            raise ErroOpenAI(400, f"`{caminho}` must be an object.", codigo="invalid_type", parametro=caminho)
        papel = mensagem.get("role")
        if papel not in _PAPEIS_ACEITOS:
            raise ErroOpenAI(400, f"Invalid `{caminho}.role`: `{papel}`. Accepted: {', '.join(_PAPEIS_ACEITOS)}.",
                             codigo="invalid_value", parametro=f"{caminho}.role")
        if papel in ("system", "developer"):
            texto_sys = _texto_do_conteudo(mensagem.get("content"), f"{caminho}.content", aceitar_midia=False)
            if not saida:
                sistema.append(texto_sys)
            elif texto_sys.strip():
                saida.append({"papel": "system", "conteudo": texto_sys})
            continue
        convertida = {"papel": papel}
        if papel == "assistant":
            convertida["conteudo"] = _texto_do_conteudo(
                mensagem.get("content"), f"{caminho}.content", aceitar_nulo=True, aceitar_midia=False
            )
            if mensagem.get("tool_calls"):
                convertida["chamadas"] = _chamadas_estruturadas(mensagem["tool_calls"], f"{caminho}.tool_calls")
        elif papel == "tool":
            convertida["conteudo"] = _texto_do_conteudo(
                mensagem.get("content"),
                f"{caminho}.content",
                aceitar_midia=aceitar_midia,
                midias=midias,
                controle_bytes=controle_bytes,
            )
            convertida["id_chamada"] = mensagem.get("tool_call_id")
        else:
            convertida["conteudo"] = _texto_do_conteudo(
                mensagem.get("content"),
                f"{caminho}.content",
                aceitar_midia=aceitar_midia,
                midias=midias,
                controle_bytes=controle_bytes,
            )
        anterior = saida[-1] if saida else None
        if anterior is not None and papel != "tool" and anterior["papel"] == papel:
            anterior["conteudo"] += "\n\n" + convertida["conteudo"]
            if convertida.get("chamadas"):
                anterior["chamadas"] = anterior.get("chamadas", []) + convertida["chamadas"]
        else:
            saida.append(convertida)
    if not saida:
        raise ErroOpenAI(400, "`messages` needs at least one `user`, `assistant` or `tool` message.",
                         codigo="invalid_value", parametro="messages")
    try:
        validar_historico(saida)
    except ValueError as erro:
        raise ErroOpenAI(400, f"`messages`: {erro}", codigo="invalid_value", parametro="messages") from erro
    return "\n\n".join(sistema), saida, midias


def _ler_inteiro_positivo(corpo: dict, nome: str) -> int | None:
    """Lê um parâmetro inteiro positivo opcional.

    @param corpo Corpo da requisição.
    @param nome Nome do parâmetro.
    @return O valor, ou None quando ausente ou nulo.
    @throws ErroOpenAI 400 quando o valor não é inteiro maior que zero.
    @llmdoc Usado para `max_tokens`, `max_completion_tokens` e `n`.
    """
    valor = corpo.get(nome)
    if valor is None:
        return None
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
        raise ErroOpenAI(400, f"`{nome}` must be an integer greater than zero.", codigo="invalid_value", parametro=nome)
    return valor


def _parametros_comuns(
    corpo: dict,
    *,
    raciocinio_ativo: bool = False,
    modelo_ativo: str | None = None,
) -> dict:
    """Valida e traduz os parâmetros comuns a Chat Completions e Completions.

    @param corpo Corpo da requisição.
    @param raciocinio_ativo `True` para defaults do modo Thinking (`T=1.0, top_p=0.95, top_k=20, pp=0.0` em Qwen);
        `False` para Non-thinking (`T=0.7, top_p=0.80, top_k=20, pp=1.5` em Qwen).
    @param modelo_ativo Identificador do modelo ativo no motor (`Mistral5-Flash-422B` aplica
        `T=1.0, top_p=1.0, top_k=0, min_p=0.005, pp=0.0`), preservando Qwen intacto.
    @return Dicionário com `max_tokens` (None quando o cliente não manda nenhum dos dois campos), `temperatura`,
        `top_p`, `top_k`, `min_p`, `presence_penalty`, `parar`, `fluxo` e `incluir_uso`.
    @throws ErroOpenAI 400 para valores fora do aceito (`n` diferente de 1, `stop` inválido ...).
    @llmdoc `max_completion_tokens` tem prioridade sobre `max_tokens`; `user` e `seed`
        são aceitos e ignorados. Sem limite explícito do cliente, quem decide é o motor (`orcamento_saida`: até
        `MAX_TOKENS_PADRAO` = 16.384 tokens, limitado ao que o prompt deixa livre no contexto).
    """
    n = _ler_inteiro_positivo(corpo, "n")
    if n is not None and n != 1:
        raise ErroOpenAI(400, "`n` must be 1: the server generates a single choice per request.",
                         codigo="invalid_value", parametro="n")
    max_tokens = _ler_inteiro_positivo(corpo, "max_completion_tokens")
    if max_tokens is None:
        max_tokens = _ler_inteiro_positivo(corpo, "max_tokens")

    modelo_amostragem = modelo_ativo or (corpo.get("model") if isinstance(corpo.get("model"), str) else None)
    faltam_padroes = any(
        corpo.get(c) is None for c in ("temperature", "top_p", "top_k", "min_p", "presence_penalty")
    )
    padroes: dict[str, Any] = {}
    if faltam_padroes:
        try:
            padroes = padroes_amostragem_modo(raciocinio_ativo, modelo=modelo_amostragem)
        except ValueError as erro:
            raise ErroOpenAI(500, str(erro), tipo="server_error", codigo="invalid_env_config") from erro

    temp_bruta = padroes["temperatura"] if corpo.get("temperature") is None else corpo["temperature"]
    temperatura = numero_finito_ou_none(temp_bruta)
    if temperatura is None or not 0 <= temperatura <= 2:
        raise ErroOpenAI(400, "`temperature` must be a number between 0 and 2.", codigo="invalid_value", parametro="temperature")

    top_p_bruto = padroes["top_p"] if corpo.get("top_p") is None else corpo["top_p"]
    top_p = numero_finito_ou_none(top_p_bruto)
    if top_p is None or not 0 <= top_p <= 1:
        raise ErroOpenAI(400, "`top_p` must be a number between 0 and 1.", codigo="invalid_value", parametro="top_p")

    top_k = corpo.get("top_k")
    if top_k is None:
        top_k = padroes["top_k"]
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ErroOpenAI(400, "`top_k` must be a non-negative integer.", codigo="invalid_value", parametro="top_k")

    min_p_bruto = padroes.get("min_p", 0.0) if corpo.get("min_p") is None else corpo["min_p"]
    min_p = numero_finito_ou_none(min_p_bruto)
    if min_p is None or not 0 <= min_p <= 1:
        raise ErroOpenAI(400, "`min_p` must be a number between 0 and 1.", codigo="invalid_value", parametro="min_p")

    pp_bruto = padroes["presence_penalty"] if corpo.get("presence_penalty") is None else corpo["presence_penalty"]
    presence_penalty = numero_finito_ou_none(pp_bruto)
    if presence_penalty is None or not PRESENCE_PENALTY_MIN <= presence_penalty <= PRESENCE_PENALTY_MAX:
        raise ErroOpenAI(400, "`presence_penalty` must be a number between -2 and 2.",
                         codigo="invalid_value", parametro="presence_penalty")

    parar = corpo.get("stop")
    if parar is None:
        parar = []
    elif isinstance(parar, str):
        parar = [parar]
    if not isinstance(parar, list) or not all(isinstance(item, str) and item for item in parar):
        raise ErroOpenAI(400, "`stop` must be a string or a list of non-empty strings.",
                         codigo="invalid_value", parametro="stop")
    if len(parar) > MAX_PARADAS:
        raise ErroOpenAI(400, f"`stop` accepts at most {MAX_PARADAS} sequences.", codigo="invalid_value", parametro="stop")

    fluxo = corpo.get("stream")
    if fluxo is None:
        fluxo = False
    if not isinstance(fluxo, bool):
        raise ErroOpenAI(400, "`stream` must be a boolean.", codigo="invalid_type", parametro="stream")
    opcoes = corpo.get("stream_options")
    if opcoes is None:
        opcoes = {}
    if not isinstance(opcoes, dict):
        raise ErroOpenAI(400, "`stream_options` must be an object.", codigo="invalid_type", parametro="stream_options")
    incluir_uso = opcoes.get("include_usage", False)
    if not isinstance(incluir_uso, bool):
        raise ErroOpenAI(400, "`stream_options.include_usage` must be a boolean.",
                         codigo="invalid_type", parametro="stream_options.include_usage")

    pp_f = 0.0 if float(presence_penalty) == 0.0 else float(presence_penalty)
    min_p_f = 0.0 if float(min_p) == 0.0 else float(min_p)
    return {"max_tokens": max_tokens, "temperatura": float(temperatura), "top_p": float(top_p), "top_k": int(top_k),
            "min_p": min_p_f, "min_p_explicito": corpo.get("min_p") is not None,
            "presence_penalty": pp_f, "parar": parar, "fluxo": fluxo, "incluir_uso": incluir_uso}


def _traduzir_ferramentas(corpo: dict) -> dict:
    """Traduz `tools`, `tool_choice` e `parallel_tool_calls` nos campos `ferramentas`,
    `escolha_ferramenta` e `chamada_unica` do pedido.

    @param corpo Corpo da requisição.
    @return Campos a acrescentar ao pedido (vazio sem ferramentas ou com `tool_choice` `none`).
    @throws ErroOpenAI 400 para `tools` malformado, `tool_choice` inválido, escolha forçada sem
        ferramentas, função nomeada fora de `tools` ou `parallel_tool_calls` que não é booleano.
    @llmdoc Lista `tools` vazia equivale a não mandar ferramentas. `tools` é validado sempre,
        inclusive com `none`, pela mesma `preparar_ferramentas` do motor, para o erro sair como
        400 antes do motor; só depois o `none` descarta as ferramentas. `parallel_tool_calls`
        falso vira `chamada_unica`.
    """
    ferramentas = corpo.get("tools")
    if ferramentas is not None and not isinstance(ferramentas, list):
        raise ErroOpenAI(400, "`tools` must be a list.", codigo="invalid_type", parametro="tools")
    lista = []
    for indice, ferramenta in enumerate(ferramentas or []):
        if (not isinstance(ferramenta, dict) or ferramenta.get("type") != "function"
                or not isinstance(ferramenta.get("function"), dict)):
            caminho = f"tools[{indice}]"
            raise ErroOpenAI(400, f"`{caminho}` must be `{{\"type\": \"function\", \"function\": {{\"name\": ...}}}}`.",
                             codigo="invalid_value", parametro=caminho)
        funcao = ferramenta["function"]
        nome_func = funcao.get("name")
        desc_func = funcao.get("description")
        lista.append(
            ferramenta_template(
                sanitizar_marcadores_visao(nome_func) if isinstance(nome_func, str) else nome_func,
                sanitizar_marcadores_visao(desc_func) if isinstance(desc_func, str) else desc_func,
                _sanitizar_valor_json(funcao.get("parameters")),
            )
        )
    escolha_bruta = corpo.get("tool_choice")
    if escolha_bruta is None or escolha_bruta in ("auto", "none"):
        escolha = None
    elif escolha_bruta == "required":
        escolha = {"tipo": "obrigatoria"}
    elif (isinstance(escolha_bruta, dict) and escolha_bruta.get("type") == "function"
          and isinstance(escolha_bruta.get("function"), dict)):
        nome_esc = escolha_bruta["function"].get("name")
        if isinstance(nome_esc, str):
            nome_esc = sanitizar_marcadores_visao(nome_esc)
        escolha = {"tipo": "especifica", "nome": nome_esc}
    else:
        raise ErroOpenAI(400, "`tool_choice` accepts `none`, `auto`, `required` or "
                         "`{\"type\": \"function\", \"function\": {\"name\": ...}}`.",
                         codigo="invalid_value", parametro="tool_choice")
    paralelas = corpo.get("parallel_tool_calls")
    if paralelas is not None and not isinstance(paralelas, bool):
        raise ErroOpenAI(400, "`parallel_tool_calls` must be a boolean.", codigo="invalid_type",
                         parametro="parallel_tool_calls")
    campos = {}
    if lista:
        campos["ferramentas"] = lista
    try:
        preparar_ferramentas(campos)
    except ValueError as erro:
        raise ErroOpenAI(400, f"`tools`: {erro}", codigo="invalid_value", parametro="tools") from erro
    if escolha_bruta == "none":
        return {}
    if lista and paralelas is False:
        campos["chamada_unica"] = True
    if escolha is not None:
        campos["escolha_ferramenta"] = escolha
        try:
            preparar_ferramentas(campos)
        except ValueError as erro:
            raise ErroOpenAI(400, f"`tool_choice`: {erro}", codigo="invalid_value", parametro="tool_choice") from erro
    return campos


def _novo_id(prefixo: str) -> str:
    """Gera um identificador de resposta no estilo da OpenAI.

    @param prefixo Prefixo (`chatcmpl` ou `cmpl`).
    @return Identificador `prefixo-<hex>`.
    @llmdoc O mesmo identificador vai para o pedido do motor e para a resposta.
    """
    return f"{prefixo}-{uuid.uuid4().hex}"


def _uso(tokens_prompt: int, tokens_saida: int, reaproveitados: int) -> dict:
    """Monta o objeto `usage` da OpenAI.

    @param tokens_prompt Tokens do prompt informados no evento `inicio`.
    @param tokens_saida Tokens gerados informados no evento `fim`.
    @param reaproveitados Tokens do prompt servidos pelo cache do motor.
    @return `{"prompt_tokens", "completion_tokens", "total_tokens", "prompt_tokens_details": {"cached_tokens"}}`.
    @llmdoc Igual nas respostas com e sem fluxo.
    """
    return {"prompt_tokens": tokens_prompt, "completion_tokens": tokens_saida,
            "total_tokens": tokens_prompt + tokens_saida,
            "prompt_tokens_details": {"cached_tokens": reaproveitados}}


def _erro_recusa(evento: dict) -> ErroOpenAI:
    """Erro OpenAI de um evento `erro` com `pedido_invalido`.

    @param evento Evento `erro` do contrato, com `recusa` e `mensagem`.
    @return ErroOpenAI 400 `invalid_request_error` com o `code` de `_CODIGO_RECUSA`, ou 500 `engine_error` para
        motivo de recusa desconhecido.
    @llmdoc Ponto único da tradução da recusa: vale para a conferência prévia (`_conferir_no_motor`) e para o evento
        que chega durante a geração (`recusa_motor`, depois do `inicio`).
    """
    codigo = _CODIGO_RECUSA.get(evento.get("recusa"))
    if codigo is None:
        return ErroOpenAI(500, f"The engine refused the request with an unknown reason "
                               f"`{evento.get('recusa')}`: {evento.get('mensagem', 'no message')}",
                          tipo="server_error", codigo="engine_error")
    return ErroOpenAI(400, f"Request refused by the engine: {evento.get('mensagem', 'no message')}", codigo=codigo)


def _conferir_no_motor(motor: Any, pedido: dict) -> None:
    """Confere o pedido no motor antes de abrir a resposta.

    @param motor Motor do contrato (`conferir_pedido`).
    @param pedido Pedido já montado.
    @return None quando o pedido cabe no motor.
    @throws ErroOpenAI 400 (`_erro_recusa`) para `PedidoInvalido`; 503 `model_switch_in_progress` com a fila
        reservada para troca de modelo ou de perfil; 500 `engine_error` para outra falha da conferência.
    @llmdoc Chamada pelas duas rotas de geração, com e sem fluxo, antes do 200: é o que faz a recusa por contexto sair
        como 400 JSON também com `stream: true`.
    """
    try:
        motor.conferir_pedido(pedido)
    except PedidoInvalido as recusa:
        raise _erro_recusa(recusa.evento()) from recusa
    except ErroTrocaModeloEmAndamento as troca:
        raise ErroOpenAI(503, str(troca), tipo="server_error", codigo="model_switch_in_progress") from troca
    except Exception as excecao:
        raise ErroOpenAI(500, f"Engine failure: {excecao}", tipo="server_error", codigo="engine_error") from excecao


class _Geracao:
    """Consome os eventos do motor e acumula o que a resposta precisa.

    @llmdoc Envolve `Motor.gerar`: entrega os deltas de raciocínio e de texto e as chamadas conforme chegam e
        guarda tokens do prompt, tokens reaproveitados, tokens de saída e `finish_reason`.
    """

    def __init__(self, motor: Any, pedido: dict) -> None:
        """Prepara a geração sem chamar o motor ainda.

        @param motor Instância com `gerar(pedido)`.
        @param pedido Pedido no formato do motor.
        @return None
        @llmdoc A chamada ao motor só acontece em `eventos()`, para o fluxo começar preguiçoso.
        """
        self.motor = motor
        self.pedido = pedido
        self.tokens_prompt = 0
        self.reaproveitados = 0
        self.tokens_saida = 0
        self.metricas = {}
        self.motivo: str | None = None

    def eventos(self) -> Iterator[dict]:
        """Itera os eventos `raciocinio`, `texto` e `chamada` da geração.

        @return Iterador dos eventos `raciocinio` e `texto` (`delta`) e `chamada` (`id`, `nome`, `argumentos`) do
            motor, na ordem em que chegam.
        @throws ErroOpenAI 400 para evento `erro` com `pedido_invalido` (recusa limpa da primeira linha da troca, que
            chega depois do `inicio`), pela tradução de `_erro_recusa`; 500 para os demais eventos `erro`, exceção do
            motor, motivo de fim desconhecido ou fluxo encerrado sem evento `fim`.
        @llmdoc Eventos `fase` são ignorados; ao terminar, `motivo` guarda o `finish_reason`.
        """
        try:
            eventos = self.motor.gerar(self.pedido)
            for evento in eventos:
                tipo = evento.get("tipo")
                if tipo == "inicio":
                    self.tokens_prompt = int(evento.get("tokens_prompt", 0))
                    self.reaproveitados = int(evento.get("tokens_reaproveitados", 0))
                elif tipo in ("raciocinio", "texto", "chamada"):
                    yield evento
                elif tipo == "fim":
                    motivo = evento.get("motivo")
                    if motivo not in _MOTIVO_FIM:
                        raise ErroOpenAI(500, f"The engine finished with an unknown reason `{motivo}`.",
                                         tipo="server_error", codigo="engine_error")
                    self.motivo = _MOTIVO_FIM[motivo]
                    self.tokens_saida = int(evento.get("tokens_saida", 0))
                    if evento.get("motor_real"):
                        detalhe = evento["motor_real"]
                        self.metricas = dict(evento.get("metricas") or {})
                        self.metricas.update({nome: detalhe[nome] for nome in ("preparo_ms", "ttft_com_preparo_ms")
                                              if nome in detalhe})
                    return
                elif tipo == "erro" and evento.get("pedido_invalido") is True:
                    raise _erro_recusa(evento)
                elif tipo == "erro" and evento.get("troca_modelo") is True:
                    raise ErroOpenAI(503, evento.get("mensagem", "A model switch is in progress."),
                                     tipo="server_error", codigo="model_switch_in_progress")
                elif tipo == "erro":
                    raise ErroOpenAI(500, f"Engine error: {evento.get('mensagem', 'no message')}",
                                     tipo="server_error", codigo="engine_error")
        except ErroOpenAI:
            raise
        except Exception as excecao:
            raise ErroOpenAI(500, f"Engine failure: {excecao}", tipo="server_error", codigo="engine_error") from excecao
        raise ErroOpenAI(500, "The engine ended the generation without the end event.", tipo="server_error",
                         codigo="engine_error")


def _opcoes_raciocinio(corpo: dict, *, modelo_ativo: str | None = None) -> dict:
    """Extrai as preferências do template para Chat Completions.

    @param corpo Corpo da requisição.
    @param modelo_ativo Identificador do modelo ativo no motor; quando Mistral 5, usa a escala nativa Tekken V15
            (`low`/`high`/`max`) para que `high` não suba indevidamente para `max`.
    @return Preferências explícitas, ou dicionário vazio para preservar o padrão do servidor.
    @throws ErroOpenAI 400 para tipo incorreto, esforço não suportado, chave desconhecida em `chat_template_kwargs`,
            valores divergentes entre o corpo e `chat_template_kwargs`, ou esforço junto a raciocínio desligado.
    @llmdoc Duas fontes: o corpo (`enable_thinking` e `reasoning_effort` no vocabulário da OpenAI, de
            `ESFORCOS_OPENAI` em Qwen ou `ESFORCOS_OPENAI_MISTRAL` no Mistral 5, em que `none` desliga o raciocínio) e
            `chat_template_kwargs` (valores crus do template: `ESFORCOS_RACIOCINIO` em Qwen ou
            `ESFORCOS_TEMPLATE_MISTRAL` no Mistral 5). A mesma chave nas duas fontes precisa concordar. O template não
            aplica esforço quando `enable_thinking` é falso, por isso essa combinação é recusada. `chat_template_kwargs`
            nulo vale ausente (clientes que serializam o campo opcional como null), como o `thinking` nulo da API
            Anthropic; chave desconhecida dentro dele continua 400.
    """
    eh_mistral = modelo_eh_mistral(modelo_ativo)
    esforcos_corpo = ESFORCOS_OPENAI_MISTRAL if eh_mistral else ESFORCOS_OPENAI
    fontes = [("", corpo, esforcos_corpo)]
    if corpo.get("chat_template_kwargs") is not None:
        from redline.server.backend.reasoning import ESFORCOS_RACIOCINIO

        kwargs = corpo["chat_template_kwargs"]
        if not isinstance(kwargs, dict):
            raise ErroOpenAI(400, "`chat_template_kwargs` must be an object.", codigo="invalid_type",
                             parametro="chat_template_kwargs")
        desconhecidas = sorted(set(kwargs) - set(CHAVES_KWARGS_TEMPLATE))
        if desconhecidas:
            raise ErroOpenAI(400, "`chat_template_kwargs` only accepts " + ", ".join(CHAVES_KWARGS_TEMPLATE) + ".",
                             codigo="invalid_value", parametro="chat_template_kwargs." + desconhecidas[0])
        esforcos_tpl = ESFORCOS_TEMPLATE_MISTRAL if eh_mistral else {e: e for e in ESFORCOS_RACIOCINIO}
        fontes.append(("chat_template_kwargs.", kwargs, esforcos_tpl))
    opcoes = {}
    for prefixo, fonte, esforcos in fontes:
        parcial = {}
        if "enable_thinking" in fonte:
            ativado = fonte["enable_thinking"]
            if not isinstance(ativado, bool):
                raise ErroOpenAI(400, f"`{prefixo}enable_thinking` must be a boolean.", codigo="invalid_type",
                                 parametro=prefixo + "enable_thinking")
            parcial["enable_thinking"] = ativado
        if "reasoning_effort" in fonte:
            esforco = fonte["reasoning_effort"]
            if not isinstance(esforco, str) or esforco not in esforcos:
                raise ErroOpenAI(400, f"`{prefixo}reasoning_effort` accepts " + ", ".join(esforcos) + ".",
                                 codigo="invalid_value", parametro=prefixo + "reasoning_effort")
            if esforcos[esforco] is None:
                if parcial.get("enable_thinking") is True:
                    raise ErroOpenAI(400, f"`{prefixo}reasoning_effort` `none` contradicts `enable_thinking` true.",
                                     codigo="invalid_value", parametro=prefixo + "reasoning_effort")
                parcial["enable_thinking"] = False
            else:
                parcial["reasoning_effort"] = esforcos[esforco]
        for chave, valor in parcial.items():
            if opcoes.get(chave, valor) != valor:
                raise ErroOpenAI(400, f"`{prefixo}{chave}` differs from the value given in the body.",
                                 codigo="invalid_value", parametro=prefixo + chave)
            opcoes[chave] = valor
    if opcoes.get("enable_thinking") is False and "reasoning_effort" in opcoes:
        raise ErroOpenAI(400, "`reasoning_effort` does not apply when `enable_thinking` is false.",
                         codigo="invalid_value", parametro="reasoning_effort")
    return opcoes


def _montar_pedido(identificador: str, sistema: str, mensagens: list[dict], parametros: dict,
                   variaveis_template: dict | None = None, ferramentas: dict | None = None,
                   modelo_ativo: str = MODELO, midias: list[dict] | None = None) -> dict:
    """Monta o pedido no formato do motor.

    @param identificador Identificador da requisição.
    @param sistema Texto de sistema (pode ser vazio).
    @param mensagens Mensagens já traduzidas.
    @param parametros Saída de `_parametros_comuns`.
    @param variaveis_template Override opcional e local ao pedido de chat.
    @param ferramentas Saída de `_traduzir_ferramentas` (campos `ferramentas` e `escolha_ferramenta`), ou None.
    @param modelo_ativo Identificador real do modelo ativo (ex.: `Qwen3.8-Flash-Next` ou `Qwen4-35B-A3B`).
    @param midias Lista opcional de anexos multimodais validados; omitida do pedido quando vazia.
    @return Pedido do contrato do motor, com `max_tokens`, preferências do template, ferramentas e `midias` só quando
        explicitados.
    @llmdoc Ponto único de construção do pedido para as duas rotas de geração.
    """
    pedido = {"id": identificador, "sistema": sistema, "mensagens": mensagens,
              "temperatura": parametros["temperatura"], "top_p": parametros["top_p"], "top_k": parametros["top_k"],
              "presence_penalty": parametros["presence_penalty"],
              "parar": parametros["parar"], "modelo": modelo_ativo}
    if float(parametros.get("min_p") or 0.0) > 0.0 or parametros.get("min_p_explicito"):
        pedido["min_p"] = float(parametros.get("min_p") or 0.0)
    if parametros["max_tokens"] is not None:
        pedido["max_tokens"] = parametros["max_tokens"]
    if variaveis_template:
        pedido["variaveis_template"] = variaveis_template
    if ferramentas:
        pedido.update(ferramentas)
    if midias:
        pedido["midias"] = midias
    return pedido


def _argumentos_ou_erro(evento: dict) -> str:
    """Serializa os argumentos de um evento `chamada` para `function.arguments`.

    @param evento Evento `chamada` (`id`, `nome`, `argumentos`).
    @return String JSON dos argumentos.
    @throws ErroOpenAI 500 quando os argumentos têm número não finito (`NaN`, `Infinity`), que não é JSON válido.
    @llmdoc Ponto único da serialização nas respostas com e sem fluxo.
    """
    try:
        return serializar_argumentos(evento["argumentos"])
    except ValueError as erro:
        raise ErroOpenAI(500, f"The arguments of the `{evento['nome']}` call are not valid JSON: {erro}",
                         tipo="server_error", codigo="engine_error") from erro


def _chamada_openai(evento: dict) -> dict:
    """Converte um evento `chamada` do motor numa `tool_call` da OpenAI.

    @param evento Evento `chamada` (`id`, `nome`, `argumentos`).
    @return `{"id": "call_...", "type": "function", "function": {"name", "arguments": str JSON}}`.
    @throws ErroOpenAI 500 os de `_argumentos_ou_erro`.
    @llmdoc Usado na resposta sem fluxo; o fluxo manda os mesmos campos em dois chunks.
    """
    return {"id": PREFIXO_ID_CHAMADA + evento["id"], "type": "function",
            "function": {"name": evento["nome"], "arguments": _argumentos_ou_erro(evento)}}


def _fluxo_chat(geracao: _Geracao, identificador: str, criado: int, incluir_uso: bool,
                modelo_resposta: str = MODELO) -> Iterator[str]:
    """Gera os blocos SSE de `chat.completion.chunk`.

    @param geracao Geração preparada.
    @param identificador Identificador da resposta.
    @param criado Instante de criação (segundos Unix).
    @param incluir_uso Se True, emite o chunk final de `usage` e `usage: null` nos demais.
    @param modelo_resposta ID real do modelo ativo ecoado em `model`.
    @return Iterador de blocos SSE, terminando em `data: [DONE]`.
    @llmdoc Ordem: `delta.role`, deltas de `reasoning_content` (eventos `raciocinio`), de
        `content` e de `tool_calls` na ordem da resposta,
        `finish_reason`, `usage` (se pedido) e `[DONE]`. Cada chamada sai em dois chunks: o
        primeiro com `index`, `id`, `type` e `function.name` (e `arguments` vazio), o segundo
        com `function.arguments`. Erro no meio do fluxo (inclusive argumentos com número não
        finito, conferidos antes do primeiro chunk da chamada) vira um bloco `{"error": ...}` e
        encerra sem `[DONE]`.
    """
    def chunk(delta: dict, motivo: str | None) -> dict:
        """Monta um `chat.completion.chunk` com um único `choices[0]`.

        @param delta Conteúdo de `choices[0].delta`.
        @param motivo `finish_reason`, ou None antes do fim.
        @return Corpo do chunk (com `usage: null` quando o uso foi pedido).
        @llmdoc Função interna do fluxo.
        """
        corpo = {"id": identificador, "object": "chat.completion.chunk", "created": criado, "model": modelo_resposta,
                 "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": motivo}]}
        if incluir_uso:
            corpo["usage"] = None
        return corpo

    yield _bloco_sse(chunk({"role": "assistant", "content": ""}, None))
    try:
        indice_chamada = 0
        for evento in geracao.eventos():
            if evento["tipo"] == "chamada":
                argumentos_json = _argumentos_ou_erro(evento)
                yield _bloco_sse(chunk({"tool_calls": [{
                    "index": indice_chamada, "id": PREFIXO_ID_CHAMADA + evento["id"], "type": "function",
                    "function": {"name": evento["nome"], "arguments": ""}}]}, None))
                yield _bloco_sse(chunk({"tool_calls": [{
                    "index": indice_chamada, "function": {"arguments": argumentos_json}}]}, None))
                indice_chamada += 1
            elif evento.get("delta"):
                campo = "reasoning_content" if evento["tipo"] == "raciocinio" else "content"
                yield _bloco_sse(chunk({campo: evento["delta"]}, None))
    except ErroOpenAI as erro:
        yield _bloco_sse(erro.corpo())
        return
    yield _bloco_sse(chunk({}, geracao.motivo))
    if incluir_uso:
        fim = {"id": identificador, "object": "chat.completion.chunk", "created": criado, "model": modelo_resposta,
               "choices": [], "usage": _uso(geracao.tokens_prompt, geracao.tokens_saida, geracao.reaproveitados)}
        if geracao.metricas:
            # As métricas do motor chegam com os nomes do protocolo motor<->servidor; na resposta saem em inglês.
            fim["x_redline"] = {"metrics": {nome_metrica_en(nome): valor for nome, valor in geracao.metricas.items()}}
        yield _bloco_sse(fim)
    yield _bloco_sse("[DONE]")


def chat_completions(contexto: dict) -> dict:
    """Manipulador de `POST /v1/chat/completions`.

    @param contexto Contexto da rota (`corpo`, `motor` ...).
    @return `Resposta` JSON (`chat.completion` ou erro) ou SSE (`chat.completion.chunk`).
    @llmdoc Valida tudo e confere o pedido no motor (`_conferir_no_motor`) antes de gerar,
        para que erro de parâmetro e recusa por contexto sempre saiam como 400 JSON, mesmo com
        `stream: true`. Escolha de ferramenta forçada desliga o raciocínio no motor, por isso é
        recusada junto com `enable_thinking` verdadeiro ou com esforço (`reasoning_effort` `none`
        vira `enable_thinking` falso e é aceito). Eventos
        `raciocinio` vão para `reasoning_content` (ausente quando não houve raciocínio) e nunca
        entram em `content`. Em fluxo, o SSE sai por `intercalar_manter_vivo` (comentário a cada
        silêncio de INTERVALO_MANTER_VIVO_S).
    """
    try:
        corpo = _exigir_corpo(contexto)
        try:
            modelo_ativo = id_modelo_ativo(contexto.get("motor"))
        except Exception as erro:
            raise ErroOpenAI(500, f"Engine failure: {erro}", tipo="server_error", codigo="engine_error") from erro
        aceita_midia = motor_suporta_multimodal(contexto.get("motor"))
        sistema, mensagens, midias = _traduzir_mensagens(corpo.get("messages"), aceitar_midia=aceita_midia)
        variaveis_template = _opcoes_raciocinio(corpo, modelo_ativo=modelo_ativo)
        ferramentas = _traduzir_ferramentas(corpo)
        if "escolha_ferramenta" in ferramentas and (variaveis_template.get("enable_thinking") is True
                                                    or "reasoning_effort" in variaveis_template):
            raise ErroOpenAI(400, "A forced `tool_choice` (`required` or a named function) turns thinking off; "
                             "do not combine it with `enable_thinking: true` or with an effort that turns thinking "
                             "on: use `reasoning_effort: \"none\"` or omit the field.",
                             codigo="invalid_value", parametro="tool_choice")
        if "escolha_ferramenta" in ferramentas or variaveis_template.get("enable_thinking") is False:
            raciocinio_ativo = False
        elif variaveis_template.get("enable_thinking") is True or "reasoning_effort" in variaveis_template:
            raciocinio_ativo = True
        else:
            raciocinio_ativo = motor_raciocinio_padrao(contexto.get("motor"))
        parametros = _parametros_comuns(corpo, raciocinio_ativo=raciocinio_ativo, modelo_ativo=modelo_ativo)
        identificador = _novo_id("chatcmpl")
        pedido = _montar_pedido(identificador, sistema, mensagens, parametros, variaveis_template, ferramentas,
                                modelo_ativo=modelo_ativo, midias=midias)
        _conferir_no_motor(contexto["motor"], pedido)
    except ErroOpenAI as erro:
        return _resposta_erro(erro)

    criado = int(time.time())
    geracao = _Geracao(contexto["motor"], pedido)
    if parametros["fluxo"]:
        return {"status": 200, "cabecalhos": {},
                "sse": intercalar_manter_vivo(_fluxo_chat(geracao, identificador, criado, parametros["incluir_uso"],
                                                          modelo_ativo))}
    try:
        eventos = list(geracao.eventos())
        chamadas = [_chamada_openai(evento) for evento in eventos if evento["tipo"] == "chamada"]
    except ErroOpenAI as erro:
        return _resposta_erro(erro)
    texto = _juntar(eventos, "texto")
    mensagem = {"role": "assistant", "content": None if chamadas and not texto else texto, "refusal": None}
    raciocinio = _juntar(eventos, "raciocinio")
    if raciocinio:
        mensagem["reasoning_content"] = raciocinio
    if chamadas:
        mensagem["tool_calls"] = chamadas
    return {"status": 200, "cabecalhos": {}, "json": {
        "id": identificador, "object": "chat.completion", "created": criado, "model": modelo_ativo,
        "choices": [{"index": 0, "message": mensagem, "logprobs": None, "finish_reason": geracao.motivo}],
        "usage": _uso(geracao.tokens_prompt, geracao.tokens_saida, geracao.reaproveitados)}}


def _juntar(eventos: list[dict], tipo: str) -> str:
    """Junta os deltas de um tipo de evento.

    @param eventos Eventos devolvidos por `_Geracao.eventos()`.
    @param tipo `texto` ou `raciocinio`.
    @return Concatenação dos `delta` desse tipo, na ordem.
    @llmdoc Usado pelas respostas sem fluxo de chat e do Completions legado.
    """
    return "".join(evento["delta"] for evento in eventos if evento["tipo"] == tipo)


def _prompt_legado(corpo: dict) -> str:
    """Extrai o `prompt` de texto do Completions legado.

    @param corpo Corpo da requisição.
    @return O texto do prompt.
    @throws ErroOpenAI 400 para prompt ausente, lista com mais de um texto, tokens ou
        opções não suportadas (`echo`, `suffix`, `logprobs`, `best_of` > 1).
    @llmdoc Aceita string ou lista com exatamente uma string.
    """
    prompt = corpo.get("prompt")
    if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
        prompt = prompt[0]
    if not isinstance(prompt, str):
        raise ErroOpenAI(400, "`prompt` must be a string (or a list with a single string); tokens are not accepted.",
                         codigo="invalid_value", parametro="prompt")
    if corpo.get("echo"):
        raise ErroOpenAI(400, "`echo` is not supported.", codigo="unsupported_value", parametro="echo")
    if corpo.get("suffix"):
        raise ErroOpenAI(400, "`suffix` is not supported.", codigo="unsupported_value", parametro="suffix")
    if corpo.get("logprobs") is not None:
        raise ErroOpenAI(400, "`logprobs` is not supported.", codigo="unsupported_value", parametro="logprobs")
    melhor_de = corpo.get("best_of")
    if melhor_de is not None and melhor_de != 1:
        raise ErroOpenAI(400, "`best_of` must be 1.", codigo="unsupported_value", parametro="best_of")
    return prompt


def _fluxo_legado(geracao: _Geracao, identificador: str, criado: int, incluir_uso: bool,
                  modelo_resposta: str = MODELO) -> Iterator[str]:
    """Gera os blocos SSE do Completions legado (`text_completion`).

    @param geracao Geração preparada.
    @param identificador Identificador da resposta.
    @param criado Instante de criação (segundos Unix).
    @param incluir_uso Se True, emite o chunk final de `usage`.
    @param modelo_resposta ID real do modelo ativo ecoado em `model`.
    @return Iterador de blocos SSE, terminando em `data: [DONE]`.
    @llmdoc Mesmo tratamento de erro do fluxo de chat. O raciocínio sai em chunks com `text`
        vazio e `reasoning_content` em `choices[0]`, fora do `text`.
    """
    def chunk(texto: str, motivo: str | None, raciocinio: str = "") -> dict:
        """Monta um chunk `text_completion`.

        @param texto Texto do chunk.
        @param motivo `finish_reason`, ou None antes do fim.
        @param raciocinio Trecho do raciocínio; vazio não acrescenta `reasoning_content`.
        @return Corpo do chunk.
        @llmdoc Função interna do fluxo legado.
        """
        escolha = {"index": 0, "text": texto, "logprobs": None, "finish_reason": motivo}
        if raciocinio:
            escolha["reasoning_content"] = raciocinio
        return {"id": identificador, "object": "text_completion", "created": criado, "model": modelo_resposta,
                "choices": [escolha]}

    try:
        for evento in geracao.eventos():
            if evento.get("delta") and evento["tipo"] == "raciocinio":
                yield _bloco_sse(chunk("", None, evento["delta"]))
            elif evento.get("delta"):
                yield _bloco_sse(chunk(evento["delta"], None))
    except ErroOpenAI as erro:
        yield _bloco_sse(erro.corpo())
        return
    yield _bloco_sse(chunk("", geracao.motivo))
    if incluir_uso:
        yield _bloco_sse({"id": identificador, "object": "text_completion", "created": criado, "model": modelo_resposta,
                          "choices": [], "usage": _uso(geracao.tokens_prompt, geracao.tokens_saida, geracao.reaproveitados)})
    yield _bloco_sse("[DONE]")


def completions(contexto: dict) -> dict:
    """Manipulador de `POST /v1/completions` (legado, só texto).

    @param contexto Contexto da rota.
    @return `Resposta` JSON (`text_completion` ou erro) ou SSE.
    @llmdoc O `prompt` vai ao motor como uma única mensagem `user`, porque a interface
        do motor só recebe mensagens; segue o `raciocinio_padrao` do motor (desligado por padrão, sem
        `reasoning_content`; quando o motor é configurado com `raciocinio_padrao=True`, o raciocínio separado
        sai em `choices[0].reasoning_content` e nunca em `text`). O pedido é conferido no motor antes de gerar,
        como no chat, e o fluxo sai por `intercalar_manter_vivo`, como no chat.
    """
    try:
        corpo = _exigir_corpo(contexto)
        prompt = sanitizar_marcadores_visao(_prompt_legado(corpo))
        try:
            modelo_ativo = id_modelo_ativo(contexto.get("motor"))
        except Exception as erro:
            raise ErroOpenAI(500, f"Engine failure: {erro}", tipo="server_error", codigo="engine_error") from erro
        raciocinio_ativo = motor_raciocinio_padrao(contexto.get("motor"))
        parametros = _parametros_comuns(corpo, raciocinio_ativo=raciocinio_ativo, modelo_ativo=modelo_ativo)
        identificador = _novo_id("cmpl")
        pedido = _montar_pedido(identificador, "", [{"papel": "user", "conteudo": prompt}], parametros,
                                modelo_ativo=modelo_ativo)
        _conferir_no_motor(contexto["motor"], pedido)
    except ErroOpenAI as erro:
        return _resposta_erro(erro)

    criado = int(time.time())
    geracao = _Geracao(contexto["motor"], pedido)
    if parametros["fluxo"]:
        return {"status": 200, "cabecalhos": {},
                "sse": intercalar_manter_vivo(_fluxo_legado(geracao, identificador, criado,
                                                            parametros["incluir_uso"], modelo_ativo))}
    try:
        eventos = list(geracao.eventos())
    except ErroOpenAI as erro:
        return _resposta_erro(erro)
    escolha = {"index": 0, "text": _juntar(eventos, "texto"), "logprobs": None, "finish_reason": geracao.motivo}
    raciocinio = _juntar(eventos, "raciocinio")
    if raciocinio:
        escolha["reasoning_content"] = raciocinio
    return {"status": 200, "cabecalhos": {}, "json": {
        "id": identificador, "object": "text_completion", "created": criado, "model": modelo_ativo,
        "choices": [escolha], "usage": _uso(geracao.tokens_prompt, geracao.tokens_saida, geracao.reaproveitados)}}


def modelos(contexto: dict) -> dict:
    """Manipulador de `GET /v1/models`.

    @param contexto Contexto da rota (usa `motor` e `controlador_modelos` quando presentes).
    @return Lista no formato da OpenAI com os IDs reais dos modelos Qwen (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`).
    @throws Exception falha de `motor.estado()` (por exemplo `ValueError` de campos do modo `-fast` inválidos), que o
            núcleo devolve como 500: listar o modelo padrão como ativo seria mentir sobre o motor.
    @llmdoc O modelo ativo sempre aparece em primeiro lugar (`active: true`); nunca expõe `redline` como modelo.
    """
    motor = contexto.get("motor") if isinstance(contexto, dict) else None
    estado = motor.estado() if motor is not None else None
    controlador = (contexto.get("controlador_modelos") if isinstance(contexto, dict) else None) or ControladorTrocaModelo()
    return {"status": 200, "cabecalhos": {}, "json": {"object": "list", "data": controlador.listar_modelos_openai(estado)}}


def saude(contexto: dict) -> dict:
    """Manipulador de `GET /health`.

    @param contexto Contexto da rota (usa `motor`).
    @return 200 com `{"status": "ok", "engine": <estado>, "queue": <fila>}`, com o estado no valor público em inglês
            (`valor_publico_en("estado_motor", ...)`: `idle`, `reading`, `generating`...); 503 em erro no formato da
            OpenAI.
    @llmdoc Motor não saudável (`motor_saudavel`, o mesmo predicado que segura a conclusão da troca de modelo) ou
            exceção em `estado()` responde 503. A saúde compara o estado interno; só a resposta leva o valor traduzido.
    """
    try:
        estado = contexto["motor"].estado()
    except Exception as excecao:
        return _resposta_erro(ErroOpenAI(503, f"Engine unavailable: {excecao}", tipo="server_error",
                                         codigo="engine_unavailable"))
    situacao = estado.get("state")
    if not motor_saudavel(estado):
        return _resposta_erro(ErroOpenAI(503, "The engine is in an error state.", tipo="server_error",
                                         codigo="engine_unavailable"))
    return {"status": 200, "cabecalhos": {},
            "json": {"status": "ok", "engine": valor_publico_en("estado_motor", situacao), "queue": estado.get("queue")}}


def registrar_rotas(rotas: Any) -> None:
    """Registra as rotas OpenAI no roteador do núcleo.

    @param rotas Módulo ou objeto com `registrar(metodo, caminho, funcao)`.
    @return None
    @llmdoc Ponto de entrada do tradutor, chamado pelo núcleo na subida.
    """
    rotas.registrar("POST", "/v1/chat/completions", chat_completions)
    rotas.registrar("POST", "/v1/completions", completions)
    rotas.registrar("GET", "/v1/models", modelos)
    rotas.registrar("GET", "/health", saude)
