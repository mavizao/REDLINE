"""Adaptador do motor nativo MI300X (gfx942 Linux) para o servidor HTTP do projeto.

Responsabilidades:
- Implementar `MotorMI300(Engine)` para comunicar o servidor HTTP com o worker (`redline.engine.worker_daemon`) pelo
  socket Unix dele, com o caminho dado em `config_mi300`.
- Implementar o contrato `llm_http_server.contract.Engine`: `generate(request)` emite eventos de início, fase,
  raciocínio, texto, chamada de ferramenta e fim com métricas e uso (`input_tokens`, `output_tokens`, `ttft_ms`,
  `tok_s`).
- Declarar em `capabilities` as vagas, o contexto, as mídias, os parâmetros e os rótulos de esforço do modelo carregado.
- Expor `info_modelo()` e `state()` com os identificadores reais do modelo (`Qwen3.8-Flash-Next` ou
  `Qwen4-35B-A3B`, nunca `redline`), precisão `FP8 E4M3FNUZ` (normal) / `BF16` (cabeça/embed), alvo `gfx942`,
  `vram_gb: 192`, `max_context` e métricas de cache Radix HBM3+RAM quando disponíveis.
- Converter o pedido do contrato no protocolo NDJSON do worker, que tem as chaves em português
  (`_mensagens_do_worker`), e os eventos do worker nos do contrato (`generate`).
- Falhar de forma explícita (fail-loud) quando `config_mi300` estiver ausente/inválido ou o backend não
  responder, sem jamais recorrer a fallback silencioso para simulado ou saída sintética.
- Permitir injeção de `transporte` (callable ou objeto) para testes unitários determinísticos em CPU sem GPU.

@package redline.server.backend
@llmdoc Adaptador `MotorMI300` (subclasse completa de `Engine`) para MI300X `gfx942` Linux, com validação
        fail-loud de configuração, transporte IPC injetável, separação de raciocínio/ferramentas e
        telemetria de cache Radix HBM3+RAM. Não importa Torch/HIP nem usa SHA-256/selos como portão.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import socket
import threading
import time
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator

from llm_http_server.contract import (
    MAX_OUTPUT,
    REFUSAL_CONTEXT_EXCEEDED,
    REFUSAL_ENGINE,
    REFUSAL_INVALID_CONTENT,
    REFUSAL_MEDIA_EXCEEDED,
    REFUSAL_VISION_MISSING,
    ROLES,
    Capabilities,
    Engine,
    Event,
    InvalidRequest,
    Media,
    MediaBudget,
    MediaError,
    Request,
    State,
    media_refusal,
    output_budget,
    thinking_active,
)
from llm_http_server.reasoning import ThinkingSplitter
from llm_http_server.tools import PreparedTools, parse_events, prepare_tools, validate_history
from llm_http_server.translators.media import join_parts

from redline.engine.contas_midia import TOKENS_MARCADOR_MIDIA
from redline.engine.tokenizacao import aceita_partes, codificar_em_partes

from .sampling import (
    modelo_eh_mistral,
    padrao_min_p,
    padroes_amostragem_modo,
    validar_frequency_penalty,
    validar_inteiro,
    validar_logit_bias,
    validar_min_p,
    validar_presence_penalty,
    validar_repetition_penalty,
)

PRECISAO_CABECA_EMBED_MI300 = "BF16"
PRAZO_TRANSPORTE_PADRAO_S = 120.0
CARACTERES_ASCII_POR_TOKEN_ESTIMADO = 2.5
CACHE_SONDA_ESTADO_S = 2.0
PRAZO_SONDA_ESTADO_S = 0.5
CACHE_CONTAGEM_TTL_S = 5.0
CACHE_CONTAGEM_MAX_ENTRADAS = 8
FRACAO_PDF = (9, 10)
"""Parte dos tokens livres que as páginas de um PDF digitalizado podem ocupar."""
AVISO_PDF_CORTADO = ("\n[Note: only the first {incluidas} of the {total} pages of this PDF were included, because the rest does "
                     "not fit in the context window.]\n")
"""Texto que o modelo lê logo depois de um PDF cortado."""
CACHE_CORTES_PDF_MAX_ENTRADAS = 32
PARAMETROS_MI300 = frozenset({
    "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "logit_bias", "seed",
    "thinking_budget", "ignore_eos", "cache_prompt",
})
"""Parâmetros opcionais do contrato que o worker usa; os demais são validados pelo servidor e ignorados."""
FORMATOS_RESPOSTA = frozenset({"json_object", "json_schema"})
"""Tipos de `response_format` que o worker garante."""
MAX_LOGPROBS = 20
"""Maior quantidade de alternativas por token no evento `logprobs`."""
LOGPROB_MINIMO = -9999.0
"""Valor informado no lugar de menos infinito, que o JSON não representa; é o que a API da OpenAI usa."""
SAIDA_MAXIMA_QWEN = 262144 + 131072
"""Recomendação oficial dos dois Qwen: 262.144 tokens de raciocínio mais 131.072 de resposta."""
MARCADOR_IMAGEM = "<|vision_start|><|image_pad|><|vision_end|>"
MARCADOR_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"

# Vocabulário do protocolo do worker, que fala português, e o nome de cada valor no contrato do servidor.
TIPOS_MIDIA_WORKER = {"image": "imagem", "pdf": "pdf", "video": "video"}
"""Tipo de mídia do contrato -> `tipo` do item de `midias`."""
MOTIVOS_FIM_WORKER = {
    "fim_turno": "end_turn", "max_tokens": "max_tokens", "parada": "stop_sequence", "chamada": "tool_call",
}
"""`motivo` do evento `fim` do worker -> motivo do contrato."""
RECUSAS_WORKER = {
    "contexto_excedido": REFUSAL_CONTEXT_EXCEEDED,
    "recusa_motor": REFUSAL_ENGINE,
    "visao_ausente": REFUSAL_VISION_MISSING,
    "imagem_excedida": REFUSAL_MEDIA_EXCEEDED,
    "conteudo_invalido": REFUSAL_INVALID_CONTENT,
}
"""`recusa` do evento `erro` do worker -> recusa do contrato."""

MODELOS_MI300_OFICIAIS: dict[str, dict[str, Any]] = {
    "qwen3.8-flash-next": {
        "id": "Qwen3.8-Flash-Next",
        "nome": "Qwen3.8-Flash-Next",
        "familia_ui": "qwen3.8-flash-next",
        "camadas": 48,
        "oculto": 2560,
        "especialistas": 512,
        "top_k": 10,
        "contexto_maximo": 131072,
        "midias": ("image", "video", "pdf"),
        "precisao": None,
        "esforcos": ("xhigh", "medium", "low"),
        "opcoes_template": ("preserve_thinking", "add_vision_id"),
        "vocabulario": 248320,
        "saida_maxima": SAIDA_MAXIMA_QWEN,
    },
    "qwen4-35b-a3b": {
        "id": "Qwen4-35B-A3B",
        "nome": "Qwen4-35B-A3B",
        "familia_ui": "qwen4-35b-a3b",
        "camadas": 40,
        "oculto": 2048,
        "especialistas": 256,
        "top_k": 8,
        "contexto_maximo": 131072,
        "midias": ("image", "video", "pdf"),
        "precisao": None,
        # Níveis oficiais do Qwen4; o quarto, `off`, é o raciocínio desligado (`enable_thinking` falso).
        "esforcos": ("xhigh", "high", "low"),
        # O codificador oficial do Qwen4 não numera imagens.
        "opcoes_template": ("preserve_thinking",),
        "vocabulario": 248320,
        "saida_maxima": SAIDA_MAXIMA_QWEN,
    },
    "mistral5-flash-422b": {
        "id": "Mistral5-Flash-422B",
        "nome": "Mistral5-Flash-422B",
        "familia_ui": "mistral5-flash-422b",
        "camadas": 52,
        "oculto": 5632,
        "especialistas": 512,
        "top_k": 10,
        "contexto_maximo": 262144,
        "midias": ("image", "pdf"),
        "precisao": "MXFP4",
        "alvo_padrao": "gfx950",
        "arquitetura_padrao": "CDNA4 MI350X",
        "vram_gb_padrao": 288,
        # Níveis do template Tekken V15.
        "esforcos": ("max", "high", "low"),
        # O formato do Mistral sempre leva o raciocínio do histórico e não numera imagens.
        "opcoes_template": (),
        "vocabulario": 262144,
        # O README oficial não limita a saída: vale o contexto.
        "saida_maxima": None,
    },
}

ALIASES_MODELO_MI300: dict[str, str] = {
    "qwen3.8-flash-next": "qwen3.8-flash-next",
    "flash-next": "qwen3.8-flash-next",
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "qwen4": "qwen4-35b-a3b",
    "mistral5-flash-422b": "mistral5-flash-422b",
    "mistral5-flash": "mistral5-flash-422b",
    "nemochonk-flash-422b-a24b-preview": "mistral5-flash-422b",
}


class ErroConfiguracaoMI300(ValueError):
    """Erro explícito de configuração ausente ou inválida do motor MI300X.

    @llmdoc Levantado no construtor de `MotorMI300` ou em `carregar_configuracao_mi300`; impede qualquer
            fallback silencioso quando faltam parâmetros obrigatórios ou quando o ID de modelo é inválido.
    """


class ErroMotorMI300(RuntimeError):
    """Erro explícito de comunicação ou execução do backend nativo MI300X.

    @llmdoc Levantado de forma fail-loud quando o worker IPC/socket/HTTP não responde, devolve resposta
            malformada ou sinaliza falha de execução, sem substituir a saída por texto simulado.
    """


def normalizar_modelo_mi300(modelo: Any) -> dict[str, Any]:
    """Valida e normaliza o identificador do modelo MI300X, recusando `redline`.

    @param modelo Nome/ID do modelo informado na configuração.
    @return Dicionário com metadados canônicos (`id`, `nome`, `familia_ui`, `camadas`, `oculto`,
            `especialistas`, `top_k`, `contexto_maximo`).
    @throws ErroConfiguracaoMI300 Se o modelo for ausente, `redline` ou desconhecido.
    @llmdoc Garante que nenhum endpoint do servidor exponha `redline` como identificador de modelo.
    """
    if not isinstance(modelo, str) or not modelo.strip():
        raise ErroConfiguracaoMI300("MI300X configuration requires a non-empty 'modelo' field")
    chave = modelo.strip().lower()
    if chave == "redline" or "redline" in chave:
        raise ErroConfiguracaoMI300(
            f"model ID not allowed on MI300X: {modelo!r}; use 'Qwen3.8-Flash-Next' or 'Qwen4-35B-A3B'"
        )
    canonico = ALIASES_MODELO_MI300.get(chave)
    if canonico is None:
        permitidos = ", ".join(item["id"] for item in MODELOS_MI300_OFICIAIS.values())
        raise ErroConfiguracaoMI300(
            f"unknown MI300X model: {modelo!r}; accepted models: {permitidos}"
        )
    return dict(MODELOS_MI300_OFICIAIS[canonico])


def carregar_configuracao_mi300(
    config_mi300: dict[str, Any] | str | os.PathLike[str] | None,
    exigir_transporte: bool = True,
) -> dict[str, Any]:
    """Carrega e valida a configuração do motor MI300X a partir de dict ou JSON.

    @param config_mi300 Dicionário já carregado ou caminho de arquivo JSON.
    @param exigir_transporte Quando True (sem transporte injetado), exige `endpoint`.
    @return Dicionário de configuração normalizado e validado.
    @throws ErroConfiguracaoMI300 Se a configuração estiver ausente, ilegível, malformada ou sem `endpoint` válido.
    @llmdoc Falha alto: nunca recorre a configuração simulada.
    """
    if isinstance(config_mi300, dict):
        dados = config_mi300
    elif isinstance(config_mi300, (str, os.PathLike)):
        try:
            dados = json.loads(Path(config_mi300).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as erro:
            raise ErroConfiguracaoMI300(f"failed to read config_mi300 ({config_mi300}): {erro}") from erro
    else:
        raise ErroConfiguracaoMI300("MI300X configuration missing: pass --config FILE")
    if not isinstance(dados, dict) or not dados:
        raise ErroConfiguracaoMI300("config_mi300 must be a non-empty JSON object")

    info_modelo = normalizar_modelo_mi300(dados.get("modelo"))
    contexto_bruto = dados.get("contexto_maximo", info_modelo["contexto_maximo"])
    if isinstance(contexto_bruto, bool) or not isinstance(contexto_bruto, int) or contexto_bruto < 1:
        raise ErroConfiguracaoMI300(f"invalid contexto_maximo in the MI300X configuration: {contexto_bruto!r}")

    vagas_bruto = dados.get("vagas", 1)
    if isinstance(vagas_bruto, bool) or not isinstance(vagas_bruto, int) or vagas_bruto < 1:
        raise ErroConfiguracaoMI300(f"invalid vagas in the MI300X configuration: {vagas_bruto!r}")

    from redline.engine.gpu_arch import info_gpu_alvo

    gpu_def = info_gpu_alvo()
    alvo_padrao = info_modelo.get("alvo_padrao") or gpu_def["alvo"]
    alvo = str(dados.get("alvo") or alvo_padrao).strip()
    if not alvo:
        raise ErroConfiguracaoMI300("MI300X GPU target cannot be empty")

    vram_padrao = info_modelo.get("vram_gb_padrao") or gpu_def["vram_gb"]
    vram_gb = dados.get("vram_gb", vram_padrao)
    if isinstance(vram_gb, bool) or not isinstance(vram_gb, (int, float)) or vram_gb <= 0:
        raise ErroConfiguracaoMI300(f"invalid vram_gb in the MI300X configuration: {vram_gb!r}")

    precisao_padrao = info_modelo.get("precisao") or gpu_def["precisao_fp8"]
    precisao = str(dados.get("precisao") or precisao_padrao).strip()
    precisao_cabeca = str(dados.get("precisao_cabeca_embed") or PRECISAO_CABECA_EMBED_MI300).strip()

    endpoint = str(dados.get("endpoint") or "").strip()
    if endpoint and not (endpoint.startswith("unix://") and endpoint[len("unix://"):]):
        raise ErroConfiguracaoMI300(f"endpoint must be unix:///path/to/worker.sock, got: {endpoint!r}")
    if exigir_transporte and not endpoint:
        raise ErroConfiguracaoMI300("MI300X configuration without 'endpoint' (unix:///path/to/worker.sock)")

    prazo_s = dados.get("prazo_s", PRAZO_TRANSPORTE_PADRAO_S)
    if isinstance(prazo_s, bool) or not isinstance(prazo_s, (int, float)) or prazo_s <= 0:
        raise ErroConfiguracaoMI300(f"invalid prazo_s in the MI300X configuration: {prazo_s!r}")

    raciocinio_bruto = dados.get("raciocinio_padrao", True)
    if not isinstance(raciocinio_bruto, bool):
        raise ErroConfiguracaoMI300(
            f"invalid raciocinio_padrao in the MI300X configuration: {raciocinio_bruto!r}"
        )

    cache_radix = dados.get("cache_radix")
    if cache_radix is not None and not isinstance(cache_radix, dict):
        raise ErroConfiguracaoMI300("cache_radix, when given in the configuration, must be a JSON object")

    caminho_tokenizador = dados.get("caminho_tokenizador")
    if caminho_tokenizador is not None:
        if not isinstance(caminho_tokenizador, (str, os.PathLike)) or not str(caminho_tokenizador).strip():
            raise ErroConfiguracaoMI300("caminho_tokenizador, when given, must be a non-empty path")
        caminho_tokenizador = str(caminho_tokenizador).strip()

    return {
        "modelo_info": info_modelo,
        "modelo": info_modelo["id"],
        "alvo": alvo,
        "arquitetura": str(dados.get("arquitetura") or info_modelo.get("arquitetura_padrao") or gpu_def["arquitetura"]),
        "vram_gb": int(vram_gb) if float(vram_gb).is_integer() else float(vram_gb),
        "precisao": precisao,
        "precisao_cabeca_embed": precisao_cabeca,
        "contexto_maximo": contexto_bruto,
        "vagas": vagas_bruto,
        "endpoint": endpoint or None,
        "prazo_s": float(prazo_s),
        "raciocinio_padrao": raciocinio_bruto,
        "cache_radix": dict(cache_radix) if isinstance(cache_radix, dict) else None,
        "caminho_tokenizador": caminho_tokenizador,
        "caminho_modelo": str(dados.get("caminho_modelo") or "").strip() or None,
    }


def _serializar_prompt_mi300(
    mensagens: list[dict[str, Any]],
    sistema: str = "",
    ferramentas: list[Any] | None = None,
    prefixo: str = "",
    preservar_raciocinio: bool = True,
) -> str:
    """Serializa o prompt do contrato em texto determinístico para estimativa de tokens.

    @param mensagens Lista de mensagens validadas, com `content` em texto (`_mensagens_em_texto`).
    @param sistema Texto de sistema opcional.
    @param ferramentas Lista de ferramentas do contrato ou None.
    @param prefixo Prefixo forçado de chamada de ferramenta, se houver.
    @param preservar_raciocinio False conta só o raciocínio das respostas depois da última mensagem do usuário, como os
           templates dos Qwen fazem com `preserve_thinking` falso.
    @return Texto serializado contendo papéis, sistema, raciocínios, ferramentas e prefixo forçado.
    @llmdoc Usado quando não há tokenizador do checkpoint injetado; garante consistência entre
            `count_tokens`, `check_request` e `generate`.
    """
    partes: list[str] = []
    if ferramentas:
        partes.append(
            "<tools>" + "\n".join(json.dumps(item, ensure_ascii=False) for item in ferramentas) + "</tools>\n"
        )
    if sistema:
        partes.append(f"<system>{sistema}\n")
    ultimo_usuario = -1 if preservar_raciocinio else max(
        (i for i, mensagem in enumerate(mensagens) if mensagem["role"] == "user"), default=-1
    )
    for i, mensagem in enumerate(mensagens):
        raciocinio = mensagem.get("thinking") if i > ultimo_usuario else None
        if raciocinio:
            raciocinio = f"<think>\n{raciocinio}\n</think>\n\n"
        chamadas = "".join(
            "<tool_call>"
            + json.dumps({"nome": c["name"], "argumentos": c["arguments"]}, ensure_ascii=False)
            + "</tool_call>"
            for c in (mensagem.get("tool_calls") or [])
        )
        partes.append(f"<{mensagem['role']}>{raciocinio or ''}{mensagem['content']}{chamadas}\n")
    return "".join(partes) + prefixo


def _estimar_tokens_texto(texto: str) -> int:
    """Estima conservadoramente o número de tokens sem depender de biblioteca nativa.

    @param texto Texto qualquer (ASCII, código, JSON, CJK ou Unicode).
    @return Inteiro de tokens estimado (>= 1 para texto não vazio, 0 para vazio).
    @llmdoc Conta 1 token por caractere não-ASCII (CJK, acentos, emojis) e ceil(ascii / 2.5) para ASCII,
            evitando subestimar prompts CJK/código/JSON e preservando proteção fail-loud de contexto.
    """
    if not texto:
        return 0
    nao_ascii = sum(1 for caractere in texto if ord(caractere) > 127)
    ascii_qtd = len(texto) - nao_ascii
    estimado = nao_ascii + (math.ceil(ascii_qtd / CARACTERES_ASCII_POR_TOKEN_ESTIMADO) if ascii_qtd > 0 else 0)
    return max(1, estimado)


class _AdaptadorTokenizadorHF:
    """Envolve um `tokenizers.Tokenizer` no protocolo `.codificar(texto)`.

    @llmdoc Só para um `tokenizer.json` avulso, fora da pasta de um checkpoint conhecido.
    """

    def __init__(self, backend: Any) -> None:
        """Guarda o objeto tokenizador carregado.

        @param backend Instância de `tokenizers.Tokenizer`.
        @return None
        @llmdoc Evita acoplamento direto no caminho principal de `count_tokens`.
        """
        self._backend = backend
        self._em_partes = aceita_partes(backend)

    def codificar(self, texto: str) -> list[int]:
        """Codifica `texto` em IDs de tokens sem adicionar tokens especiais extras.

        @param texto Texto a tokenizar.
        @return Lista de IDs inteiros.
        @llmdoc Interface compatível com `MotorMI300.count_tokens`.
        """
        if self._em_partes:
            return codificar_em_partes(self._backend, texto)
        return list(self._backend.encode(texto, add_special_tokens=False).ids)


class _ContadorTekken:
    """Conta os tokens do Mistral 5 com o formatador de conversa que o motor usa.

    @llmdoc Mesma interface dos codificadores de `redline/engine/formato_qwen.py`, mais o formato da resposta, que só o
            Mistral escreve no prompt.
    """

    def __init__(self, tokenizador: Any) -> None:
        """Guarda o tokenizador.

        @param tokenizador Instância de `TokenizadorTekkenV15`.
        @return None
        @llmdoc O arquivo já foi lido por quem chama.
        """
        self._tokenizador = tokenizador

    def codificar(self, texto: str) -> list[int]:
        """Codifica um texto sem formato de conversa.

        @param texto Texto a tokenizar.
        @return Lista de IDs inteiros.
        @llmdoc Usado no prompt cru.
        """
        return self._tokenizador.encode(texto)

    def contar_tokens(
        self,
        mensagens: list[dict[str, Any]],
        sistema: str,
        ferramentas: list[Any] | None,
        escolha_ferramenta: dict[str, Any] | None,
        variaveis_template: dict[str, Any],
        formato_resposta: dict[str, Any] | None = None,
    ) -> int:
        """Conta os tokens de uma conversa, sem as imagens.

        @param mensagens Mensagens do contrato.
        @param sistema Prompt de sistema.
        @param ferramentas Ferramentas do pedido.
        @param escolha_ferramenta `tool_choice` do contrato, de onde sai o prefixo forçado.
        @param variaveis_template Opções efetivas do template.
        @param formato_resposta Formato de resposta no protocolo do worker, ou None.
        @return Quantidade de tokens.
        @throws ValueError Opção que o formato recusa.
        @llmdoc Cada mídia entra como uma imagem de um token, que ocupa dois com o fim, e os dois são descontados: a conta
                da própria mídia já traz todos os tokens dela. Assim o texto em volta é codificado em partes, como no motor.
        """
        midias = _midias_das_mensagens(mensagens)
        prefixo = prepare_tools({"tools": ferramentas, "tool_choice": escolha_ferramenta}).prefix if escolha_ferramenta else ""
        ids = self._tokenizador.formatar_chat_ids(
            _mensagens_do_worker(mensagens, em_partes=bool(midias)),
            sistema=sistema,
            enable_thinking=variaveis_template["enable_thinking"],
            reasoning_effort=variaveis_template.get("reasoning_effort"),
            tools=ferramentas,
            prefixo_forcado=prefixo,
            formato_resposta=formato_resposta,
            grades_midias=[[(1, 1)] for _ in midias] or None,
        )
        return len(ids) - 2 * len(midias)


def _carregar_tokenizador_opcional(caminho: str | os.PathLike[str] | None) -> Any | None:
    """Carrega um tokenizador local quando `caminho_tokenizador` é configurado (fail-loud se inválido).

    @param caminho Caminho para `tokenizer.json` ou diretório de checkpoint, ou None quando não configurado.
    @return Objeto com `.codificar(texto)` e, para os três modelos, `.contar_tokens(...)`; None exclusivamente quando
            `caminho` não foi informado.
    @throws ErroConfiguracaoMI300 Se `caminho` foi informado mas não existe ou não pôde ser carregado.
    @llmdoc Fail-loud para configuração explícita: só cai em `_estimar_tokens_texto` quando `caminho` é omitido.
    """
    if not caminho:
        return None
    from redline.engine.formato_qwen import abrir_codificador_qwen

    alvo = Path(caminho)
    if not alvo.exists():
        raise ErroConfiguracaoMI300(f"configured caminho_tokenizador does not exist: {alvo}")
    arquivo = alvo
    if alvo.is_dir():
        arquivo = alvo / ("tekken.json" if (alvo / "tekken.json").is_file() else "tokenizer.json")
    try:
        if arquivo.name == "tekken.json":
            from redline.engine.tekken_tokenizer import TokenizadorTekkenV15

            return _ContadorTekken(TokenizadorTekkenV15(arquivo))
        codificador = abrir_codificador_qwen(alvo)
        if codificador is not None:
            return codificador
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        return _AdaptadorTokenizadorHF(Tokenizer.from_file(str(arquivo)))
    except Exception as exc:
        raise ErroConfiguracaoMI300(f"Failed to load caminho_tokenizador={arquivo}: {exc}") from exc


def _configuracao_visual_qwen(cfg: dict[str, Any]) -> Any:
    """Lê a configuração visual do checkpoint Qwen, para contar os tokens das mídias como o motor.

    @param cfg Configuração de `carregar_configuracao_mi300`.
    @return `ConfigVisaoQwen` do checkpoint ou, sem a pasta dele, com os limites oficiais, iguais nos dois modelos.
    @throws ErroConfiguracaoMI300 Se a configuração do checkpoint estiver malformada.
    @llmdoc A pasta vem de `caminho_modelo`; sem ele, da pasta do tokenizador.
    """
    from redline.engine.contas_midia import ConfigVisaoQwen

    pastas = [Path(cfg["caminho_modelo"])] if cfg["caminho_modelo"] else []
    if cfg["caminho_tokenizador"]:
        tokenizador = Path(cfg["caminho_tokenizador"])
        pastas += [tokenizador, tokenizador.parent, tokenizador.parent.parent]
    for pasta in pastas:
        if (pasta / "config.json").is_file():
            try:
                return ConfigVisaoQwen.de_pasta_modelo(pasta)
            except (OSError, ValueError) as erro:
                raise ErroConfiguracaoMI300(f"invalid vision configuration in {pasta}: {erro}") from erro
    return ConfigVisaoQwen(min_pixels_video=4096, max_pixels_video=25_165_824,
                           delimitador_externo_video=cfg["modelo"] == "Qwen4-35B-A3B")


def _inteiro_evento(valor: Any, campo: str) -> int:
    """Converte um campo inteiro de evento do backend em `int`, falhando alto com `ErroMotorMI300`.

    @param valor Valor bruto vindo do evento JSON do backend.
    @param campo Nome do campo para diagnóstico.
    @return Inteiro validado.
    @throws ErroMotorMI300 Se `valor` for booleano ou não conversível em inteiro.
    @llmdoc Impede que payloads malformados escapem como `ValueError`/`TypeError` sem marcar o motor em erro.
    """
    if isinstance(valor, bool) or valor is None:
        raise ErroMotorMI300(f"invalid integer field {campo!r} in the MI300X backend event: {valor!r}")
    try:
        return int(valor)
    except (TypeError, ValueError) as erro:
        raise ErroMotorMI300(f"invalid integer field {campo!r} in the MI300X backend event: {valor!r}") from erro


def _numero_evento(valor: Any, campo: str) -> float:
    """Converte um campo numérico de evento do backend em `float` finito, falhando alto com `ErroMotorMI300`.

    @param valor Valor bruto vindo do evento JSON do backend.
    @param campo Nome do campo para diagnóstico.
    @return Float finito validado.
    @throws ErroMotorMI300 Se `valor` for booleano, não numérico ou NaN/Inf.
    @llmdoc Protege o cálculo de métricas e progresso contra payloads malformados do worker.
    """
    if isinstance(valor, bool) or valor is None:
        raise ErroMotorMI300(f"invalid numeric field {campo!r} in the MI300X backend event: {valor!r}")
    try:
        numero = float(valor)
    except (TypeError, ValueError) as erro:
        raise ErroMotorMI300(f"invalid numeric field {campo!r} in the MI300X backend event: {valor!r}") from erro
    if not math.isfinite(numero):
        raise ErroMotorMI300(f"non-finite numeric field {campo!r} in the MI300X backend event: {valor!r}")
    return numero


def _objeto_evento(valor: Any, campo: str) -> dict[str, Any]:
    """Valida e copia um subobjeto JSON de evento do backend, falhando alto com `ErroMotorMI300`.

    @param valor Valor bruto vindo do evento JSON do backend (None vira `{}`).
    @param campo Nome do campo para diagnóstico.
    @return Cópia de dicionário validada.
    @throws ErroMotorMI300 Se `valor` não for `None` nem `dict`.
    @llmdoc Garante que campos como `argumentos` e `metricas` nunca quebrem `dict(...)` fora de `ErroMotorMI300`.
    """
    if valor is None:
        return {}
    if not isinstance(valor, dict):
        raise ErroMotorMI300(
            f"field {campo!r} of the MI300X backend event must be a JSON object, got: {type(valor).__name__}"
        )
    return dict(valor)


def _logprob_evento(valor: Any) -> float:
    """Converte um logaritmo de probabilidade do worker em número que o JSON representa.

    @param valor Valor bruto do evento.
    @return O próprio valor, ou `LOGPROB_MINIMO` para menos infinito.
    @throws ErroMotorMI300 Se não for número, ou for NaN ou mais infinito.
    @llmdoc Probabilidade zero é um valor legítimo da distribuição, e não um defeito do motor.
    """
    return LOGPROB_MINIMO if valor == -math.inf else _numero_evento(valor, "logprob")


def _tokens_logprobs(bruto: dict[str, Any]) -> list[dict[str, Any]]:
    """Converte os itens do evento `logprobs` do worker nos do contrato.

    @param bruto Evento `logprobs` do worker.
    @return Lista de `{"token", "logprob", "top": [(texto, valor), ...]}`.
    @throws ErroMotorMI300 Se a lista ou algum item estiver malformado.
    @llmdoc Os nomes dos campos são os mesmos nos dois lados; aqui só se conferem os tipos.
    """
    tokens = bruto.get("tokens")
    if not isinstance(tokens, list):
        raise ErroMotorMI300("field 'tokens' of the MI300X backend 'logprobs' event must be a list")
    return [
        {
            "token": str(item["token"]),
            "logprob": _logprob_evento(item["logprob"]),
            "top": [(str(texto), _logprob_evento(valor)) for texto, valor in item["top"]],
        }
        for item in tokens
    ]


def _motivo_fim(bruto: dict[str, Any]) -> str:
    """Traduz o `motivo` do fim da geração no worker para o motivo do contrato.

    @param bruto Evento `fim` do worker.
    @return Motivo do contrato; sem `motivo`, `end_turn`.
    @throws ErroMotorMI300 Se o worker relatar um motivo desconhecido.
    @llmdoc Falha alto em vez de tratar um motivo novo como fim normal.
    """
    motivo = str(bruto.get("motivo") or "fim_turno")
    if motivo not in MOTIVOS_FIM_WORKER:
        raise ErroMotorMI300(f"unknown finish reason from the MI300X backend: {motivo!r}")
    return MOTIVOS_FIM_WORKER[motivo]


def _extrair_cache_radix(bruto: Any) -> dict[str, Any] | None:
    """Normaliza métricas do cache Radix HBM3+RAM recebidas do worker MI300X.

    @param bruto Objeto dicionário de cache Radix ou None.
    @return Cópia normalizada ou None quando não houver métricas válidas.
    @llmdoc Preserva os campos reais relatados pelo backend (HBM3, RAM, acertos, blocos e tokens em cache).
    """
    if not isinstance(bruto, dict) or not bruto:
        return None
    return dict(bruto)


# Chave pública (inglês) de cada campo da telemetria `cache_radix` que o worker MI300X relata. O worker e o motor
# continuam com as chaves dele (protocolo do worker); a tradução é feita só quando o bloco entra numa resposta da API
# (`info_modelo()`/`state()`, como `radix_cache`). Chave fora do mapa (já em inglês) passa igual.
_CHAVES_TELEMETRIA_EN: dict[str, str] = {
    "acertos_fork_h2h": "h2h_fork_hits",
    "acertos_prefixo": "prefix_hits",
    "alocados": "allocated",
    "arquitetura": "architecture",
    "ativo": "active",
    "ativos": "active_count",
    "blocos_compartilhados": "shared_blocks",
    "blocos_reusados_pool": "pool_reused_blocks",
    "blocos_unicos_dedup": "dedup_unique_blocks",
    "buckets_lote": "batch_buckets",
    "bytes_alocados": "allocated_bytes",
    "bytes_economizados_dedup": "dedup_saved_bytes",
    "bytes_economizados_dedup_total": "dedup_saved_bytes_total",
    "bytes_reserva_slabs_u8": "u8_slab_reserve_bytes",
    "bytes_transferidos_d2h": "d2h_transferred_bytes",
    "bytes_transferidos_h2d": "h2d_transferred_bytes",
    "bytes_usados": "used_bytes",
    "cache_tier2_ram": "tier2_ram_cache",
    "capturas": "captures",
    "carga_shards": "shard_loading",
    "cgroup_limitado": "cgroup_limited",
    "ckpts_multi_ativos": "multi_ckpts_active",
    "consultas": "queries",
    "contexto_max": "max_context",
    "cow_isolamentos": "cow_isolations",
    "cpus_host": "host_cpus",
    "decode_aux_ativo": "decode_aux_active",
    "dflash2_al_min_efetivo_por_vaga": "dflash2_al_min_effective_per_slot",
    "dflash2_al_min_efetivo_temp": "dflash2_al_min_effective_temp",
    "dflash2_al_piso_relativo": "dflash2_al_relative_floor",
    "dflash2_ativo": "dflash2_active",
    "dflash2_camadas_tap": "dflash2_tap_layers",
    "dflash2_histerese_passos_min": "dflash2_hysteresis_min_steps",
    "dflash2_min_novos_reativar": "dflash2_min_new_to_reactivate",
    "dflash2_mtp3_ema_por_vaga": "dflash2_mtp3_ema_per_slot",
    "dflash2_razao_mtp3": "dflash2_mtp3_ratio",
    "dflash2_rehabilitar_cooldown_base": "dflash2_rehabilitate_cooldown_base",
    "dflash2_rehabilitar_cooldown_max": "dflash2_rehabilitate_cooldown_max",
    "dflash2_rehabilitar_sonda_passos": "dflash2_rehabilitate_probe_steps",
    "dflash2_verificador": "dflash2_verifier",
    "em_curso_gpu": "gpu_in_flight",
    "entradas": "entries",
    "falhas": "failures",
    "fallbacks_fronteira_bpe": "bpe_boundary_fallbacks",
    "fechado": "closed",
    "fracao_ram_cache": "ram_cache_fraction",
    "grafos_capturados_draft": "captured_graphs_draft",
    "grafos_capturados_lote_draft": "captured_graphs_batch_draft",
    "grafos_capturados_lote_target": "captured_graphs_batch_target",
    "grafos_capturados_target": "captured_graphs_target",
    "grafos_draft": "draft_graphs",
    "grafos_megagrafo_b1": "megagraph_b1_graphs",
    "grafos_megagrafo_b1_temp": "megagraph_b1_temp_graphs",
    "grafos_megagrafo_lote": "megagraph_batch_graphs",
    "grafos_megagrafo_lote_temp": "megagraph_batch_temp_graphs",
    "grafos_target": "target_graphs",
    "habilitado": "enabled",
    "hip_graph_ativo": "hip_graph_active",
    "imagens": "images",
    "livres": "free",
    "lm_head_poda2_ativo": "lm_head_poda2_active",
    "lookup_compartilhado": "shared_lookup",
    "lotes_ingeridos": "ingested_batches",
    "max_entradas": "max_entries",
    "max_tokens_anel": "max_ring_tokens",
    "media_aceitos_arvore_m16": "avg_accepted_tree_m16",
    "media_aceitos_dflash2": "avg_accepted_dflash2",
    "media_aceitos_lookup_t8": "avg_accepted_lookup_t8",
    "media_lookup_t8": "avg_lookup_t8",
    "megagrafo_b1_habilitado": "megagraph_b1_enabled",
    "megagrafo_b1_temp_habilitado": "megagraph_b1_temp_enabled",
    "megagrafo_lote_habilitado": "megagraph_batch_enabled",
    "megagrafo_lote_temp_habilitado": "megagraph_batch_temp_enabled",
    "megagrafo_temp_habilitado": "megagraph_temp_enabled",
    "modo": "mode",
    "moe_f32_lote_habilitado": "moe_f32_batch_enabled",
    "moe_f32_lote_max_l": "moe_f32_batch_max_l",
    "moe_sn40_sk5_habilitado": "moe_sn40_sk5_enabled",
    "mtp_ativo": "mtp_active",
    "mtp_tokens_por_passo": "mtp_tokens_per_step",
    "orcamento_bytes": "budget_bytes",
    "orcamento_cache_ram_bytes": "ram_cache_budget_bytes",
    "orcamento_cache_ram_gib": "ram_cache_budget_gib",
    "overlap_host_lote_habilitado": "host_overlap_batch_enabled",
    "paginas_compartilhadas_total": "shared_pages_total",
    "paginas_em_quarentena": "quarantined_pages",
    "paginas_livres": "free_pages",
    "paginas_totais": "total_pages",
    "paginas_usadas": "used_pages",
    "passos_arvore_m16": "tree_m16_steps",
    "passos_dflash2": "dflash2_steps",
    "passos_dflash2_rebaixado_histerese": "dflash2_hysteresis_demoted_steps",
    "passos_lookup_t8": "lookup_t8_steps",
    "passos_megagrafo_b1": "megagraph_b1_steps",
    "passos_megagrafo_b1_temp": "megagraph_b1_temp_steps",
    "passos_megagrafo_lote": "megagraph_batch_steps",
    "passos_megagrafo_lote_temp": "megagraph_batch_temp_steps",
    "passos_overlap_dflash2": "dflash2_overlap_steps",
    "passos_overlap_host_b1": "host_overlap_b1_steps",
    "passos_overlap_host_lote": "host_overlap_batch_steps",
    "passos_por_bucket": "steps_per_bucket",
    "passos_t8": "t8_steps",
    "pdf_visual": "visual_pdf",
    "pid_worker": "worker_pid",
    "ple_hbm3_fracao": "ple_hbm3_fraction",
    "ple_modo": "ple_mode",
    "pool_ckpts_gdn": "gdn_ckpt_pool",
    "posicoes_por_vaga": "positions_per_slot",
    "preprocessamento_cpu": "cpu_preprocessing",
    "ram_disponivel_bytes": "ram_available_bytes",
    "ram_disponivel_gib": "ram_available_gib",
    "radix_entradas": "radix_entries",
    "raw_key_cauda_por_slot": "raw_key_tail_per_slot",
    "reativacoes_curtas_dflash2": "dflash2_short_reactivations",
    "reciclagens": "recycles",
    "recursos_host": "host_resources",
    "repromocoes_dflash2": "dflash2_repromotions",
    "repromocoes_dflash2_sucesso": "dflash2_repromotions_success",
    "reserva_ram_bytes": "ram_reserve_bytes",
    "reserva_ram_gib": "ram_reserve_gib",
    "restauracoes_tier2_ram": "tier2_ram_restores",
    "rewinds_dflash2": "dflash2_rewinds",
    "shards_carregados": "loaded_shards",
    "slabs_u8_consumidos_total": "u8_slabs_consumed_total",
    "slabs_u8_preaquecidos_total": "u8_slabs_prewarmed_total",
    "slabs_u8_prontos": "u8_slabs_ready",
    "slots_dflash2_rebaixados_histerese": "dflash2_hysteresis_demoted_slots",
    "spec_arvore_ativo": "spec_tree_active",
    "t8_habilitado": "t8_enabled",
    "taps_ressinc_dflash2": "dflash2_tap_resyncs",
    "tarefas_concluidas": "completed_tasks",
    "tarefas_submetidas": "submitted_tasks",
    "teto_paginas_qsa": "qsa_page_ceiling",
    "textos_longos_divididos": "long_texts_split",
    "threads_carga_pesos": "weight_loading_threads",
    "threads_tokenizacao": "tokenization_threads",
    "tokens_aceitos_arvore_m16": "tree_m16_accepted_tokens",
    "tokens_aceitos_dflash2": "dflash2_accepted_tokens",
    "tokens_aceitos_lookup_t8": "lookup_t8_accepted_tokens",
    "tokens_ativos_anel": "ring_active_tokens",
    "tokens_em_cache": "cached_tokens",
    "tokens_em_ram": "ram_tokens",
    "tokens_fork_h2h_total": "h2h_fork_tokens_total",
    "tokens_ingeridos": "ingested_tokens",
    "tokens_reaproveitados_total": "reused_tokens_total",
    "tokens_reusados": "reused_tokens",
    "total_requisicoes": "total_requests",
    "trigramas_indexados": "indexed_trigrams",
    "ultimo_consulta_ms": "last_query_ms",
    "ultimo_restore_ms": "last_restore_ms",
    "ultimo_tempo_ms": "last_time_ms",
    "ultimo_tempo_s": "last_time_s",
    "usar_buffer_pinned": "use_pinned_buffer",
    "vagas": "slots",
    "vagas_ocupadas": "busy_slots",
}


def _telemetria_em_ingles(valor: Any) -> Any:
    """Traduz recursivamente as chaves da telemetria do worker para as chaves públicas em inglês.

    @param valor Bloco `cache_radix` (ou parte dele) como o worker relatou, ou None.
    @return Cópia com as chaves de dicionário trocadas por `_CHAVES_TELEMETRIA_EN`; valores e listas preservados,
            exceto o rótulo `modo` do pool (`continuous_batch_paginado_...`), que sai com `paged` no lugar de
            `paginado`.
    @llmdoc Só para a saída da API; a lógica interna lê o bloco cru em `self._cache_radix`.
    """
    if isinstance(valor, dict):
        return {(_CHAVES_TELEMETRIA_EN.get(k, k) if isinstance(k, str) else k):
                (v.replace("paginado", "paged") if k == "modo" and isinstance(v, str) else _telemetria_em_ingles(v))
                for k, v in valor.items()}
    if isinstance(valor, list):
        return [_telemetria_em_ingles(v) for v in valor]
    return valor


class TransporteIPCWorkerMI300:
    """Transporte IPC para o worker MI300X, NDJSON sobre socket Unix.

    @llmdoc Cada chamada `executar(requisicao)` abre uma conexão, envia um JSON e lê eventos em streaming.
            Qualquer falha de conexão, timeout ou JSON inválido levanta `ErroMotorMI300` (fail-loud).
    """

    def __init__(self, endpoint: str, prazo_s: float = PRAZO_TRANSPORTE_PADRAO_S) -> None:
        """Configura o transporte IPC sem abrir conexão imediata.

        @param endpoint URI `unix:///caminho.sock`.
        @param prazo_s Tempo limite de conexão/leitura em segundos.
        @return None
        @llmdoc Conexões só são abertas durante a inferência.
        """
        self.endpoint = endpoint
        self.prazo_s = float(prazo_s)

    def _decodificar_linha_ndjson(self, linha: str, origem: str) -> dict[str, Any]:
        """Decodifica uma única linha NDJSON não vazia validando que é um objeto JSON.

        @param linha Texto da linha já sem espaços laterais.
        @param origem Rótulo da origem para mensagens de erro.
        @return Dicionário JSON validado.
        @throws ErroMotorMI300 Se o JSON for malformado ou não for um objeto.
        @llmdoc Usado por `_ler_linhas_ndjson`.
        """
        try:
            evento = json.loads(linha)
        except json.JSONDecodeError as erro:
            raise ErroMotorMI300(f"invalid JSON response from the MI300X backend ({origem}): {erro}") from erro
        if not isinstance(evento, dict):
            raise ErroMotorMI300(f"MI300X backend event outside the contract ({origem}): expected a JSON object")
        return evento

    def _ler_linhas_ndjson(self, fluxo: Any, origem: str) -> Iterator[dict[str, Any]]:
        """Decodifica linhas NDJSON de um arquivo/fluxo binário em eventos de dicionário.

        @param fluxo Objeto iterável de linhas em bytes.
        @param origem Rótulo da origem para mensagens de erro.
        @return Iterador de dicionários JSON válidos.
        @throws ErroMotorMI300 Se nenhuma linha válida for recebida ou se o JSON for malformado.
        @llmdoc Ignora linhas em branco entre eventos; recusa resposta vazia ou não-objeto.
        """
        recebeu = False
        for bruto in fluxo:
            linha = bruto.decode("utf-8", errors="replace").strip() if isinstance(bruto, (bytes, bytearray)) else str(bruto).strip()
            if not linha:
                continue
            recebeu = True
            yield self._decodificar_linha_ndjson(linha, origem)
        if not recebeu:
            raise ErroMotorMI300(f"MI300X backend ({origem}) ended without responding")

    def executar(self, requisicao: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Envia uma requisição ao worker MI300X e produz os eventos devolvidos em streaming.

        @param requisicao Dicionário JSON da requisição.
        @return Iterador de eventos do worker.
        @throws ErroMotorMI300 Em falha de conexão, timeout ou erro de leitura.
        @llmdoc Fecha o lado de escrita após enviar a linha JSON para sinalizar fim do pedido.
        """
        caminho_sock = self.endpoint[len("unix://"):]
        cliente = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        cliente.settimeout(self.prazo_s)
        try:
            try:
                cliente.connect(caminho_sock)
                carga = (json.dumps(requisicao, ensure_ascii=False) + "\n").encode("utf-8")
                cliente.sendall(carga)
                cliente.shutdown(socket.SHUT_WR)
            except OSError as erro:
                raise ErroMotorMI300(f"failed to connect to the MI300X worker ({caminho_sock}): {erro}") from erro
            with cliente.makefile("rb") as leitura:
                yield from self._ler_linhas_ndjson(leitura, caminho_sock)
        except ErroMotorMI300:
            raise
        except OSError as erro:
            raise ErroMotorMI300(f"I/O error on the MI300X worker ({caminho_sock}): {erro}") from erro
        finally:
            cliente.close()

@dataclass(frozen=True)
class MidiaMI300:
    """Mídia pronta para o worker, guardada dentro das partes da mensagem.

    @llmdoc `tipo` é o do contrato (`image`, `video` ou `pdf`). `tokens` é a estimativa usada no orçamento de contexto.
            Na rota de contagem `dados_b64` fica vazio. `paginas`, só num PDF, tem os tokens de cada página do arquivo; até
            `_limitar_pdfs` escolher quantas entram, `tokens` conta todas.

            Num PDF que mistura texto e páginas digitalizadas, `textos` tem o texto de cada página, `digitalizadas` tem os
            tokens da imagem de cada página digitalizada pelo número dela, e `paginas` soma os dois. `_limitar_pdfs` troca esse
            item pelos textos e por um item para cada página digitalizada que entra, com o número em `pagina`.
    """

    tipo: str
    mime: str
    dados_b64: str
    nome: str | None
    tokens: int
    opcoes: dict[str, Any] = field(default_factory=dict)
    paginas: tuple[int, ...] = ()
    textos: tuple[str, ...] = ()
    digitalizadas: dict[int, int] = field(default_factory=dict)
    pagina: int | None = None

    def com_paginas(self, quantidade: int) -> "MidiaMI300":
        """Devolve o mesmo PDF só com as primeiras páginas.

        @param quantidade Páginas que entram, desde a primeira.
        @return Cópia com a opção `paginas` do protocolo do worker e os tokens que sobraram.
        """
        return replace(self, tokens=self.tokens - sum(self.paginas[quantidade:]), opcoes={**self.opcoes, "paginas": quantidade})

    def partes_misto(self, quantidade: int) -> list["str | MidiaMI300"]:
        """Abre as primeiras páginas de um PDF misto em textos e páginas digitalizadas.

        @param quantidade Páginas que entram, desde a primeira, contando as em branco.
        @return Textos e itens de uma página, na ordem do documento.
        @llmdoc Todos os itens levam a lista inteira das páginas digitalizadas que entram, para o worker converter o arquivo uma
                vez só e o cache dele distinguir uma escolha de outra.
        """
        entram = [numero for numero in self.digitalizadas if numero <= quantidade]
        partes: list[str | MidiaMI300] = []
        for numero, texto in enumerate(self.textos[:quantidade], start=1):
            if texto:
                partes.append(texto)
            if numero in self.digitalizadas:
                partes.append(replace(self, tokens=self.digitalizadas[numero], opcoes={**self.opcoes, "paginas": entram},
                                      paginas=(), textos=(), digitalizadas={}, pagina=numero))
        return partes

    def para_worker(self, arquivo: int | None = None) -> dict[str, Any]:
        """Monta o item de `midias` do protocolo do worker.

        @param arquivo Posição do item que já leva o mesmo arquivo e as mesmas opções, ou None para mandar tudo neste.
        @return Dicionário `{tipo, mime, dados_b64 | arquivo, nome?, opcoes?, pagina?}`.
        @llmdoc A ordem dos itens é a das partes nas mensagens.
        """
        item: dict[str, Any] = {"tipo": TIPOS_MIDIA_WORKER[self.tipo], "mime": self.mime}
        item.update({"dados_b64": self.dados_b64} if arquivo is None else {"arquivo": arquivo})
        if self.nome:
            item["nome"] = self.nome
        if self.opcoes and arquivo is None:
            item["opcoes"] = self.opcoes
        if self.pagina is not None:
            item["pagina"] = self.pagina
        return item


def _midias_para_worker(midias: list[MidiaMI300]) -> list[dict[str, Any]]:
    """Monta o campo `midias` do worker, com o arquivo de cada PDF misto só no primeiro item dele.

    @param midias Mídias do pedido, na ordem das mensagens.
    @return Itens do protocolo do worker.
    """
    itens = []
    origens: dict[int, int] = {}
    for posicao, midia in enumerate(midias):
        arquivo = origens.setdefault(id(midia.dados_b64), posicao) if midia.pagina is not None else posicao
        itens.append(midia.para_worker(None if arquivo == posicao else arquivo))
    return itens


def _midias_das_mensagens(mensagens: list[dict[str, Any]]) -> list[MidiaMI300]:
    """Lista as mídias das mensagens na ordem em que aparecem.

    @param mensagens Lista de mensagens do contrato.
    @return Lista de mídias, vazia num pedido só de texto.
    @llmdoc `content` só é lista quando a mensagem tem mídia.
    """
    return [parte["media"] for m in mensagens if isinstance(m["content"], list)
            for parte in m["content"] if parte["type"] == "media"]


def _mensagens_em_texto(mensagens: list[dict[str, Any]], numerar: bool = False) -> list[dict[str, Any]]:
    """Troca as partes de cada mensagem por um texto só, com o marcador visual no lugar de cada mídia.

    @param mensagens Lista de mensagens do contrato.
    @param numerar True escreve `Picture N: ` ou `Video N: ` antes de cada mídia (`add_vision_id` dos Qwen).
    @return Lista de mensagens com `content` em texto; as que já são texto voltam iguais.
    @llmdoc Usada na assinatura da contagem e na estimativa sem o tokenizador do modelo; os tokens da própria mídia são
            somados à parte.
    """
    saida = []
    imagens = videos = 0
    for m in mensagens:
        if isinstance(m["content"], list):
            pedacos = []
            for parte in m["content"]:
                if parte["type"] == "text":
                    pedacos.append(parte["text"])
                    continue
                if parte["media"].tipo == "video":
                    videos += 1
                    rotulo, marcador = f"Video {videos}: ", MARCADOR_VIDEO
                else:
                    imagens += 1
                    rotulo, marcador = f"Picture {imagens}: ", MARCADOR_IMAGEM
                pedacos.append(rotulo + marcador if numerar else marcador)
            m = dict(m, content="".join(pedacos))
        saida.append(m)
    return saida


def _mensagens_do_worker(mensagens: list[dict[str, Any]], em_partes: bool) -> list[dict[str, Any]]:
    """Escreve as mensagens do contrato no protocolo do worker.

    @param mensagens Lista de mensagens do contrato, já validadas.
    @param em_partes True num pedido com mídia: as mensagens `user` e `tool` levam `conteudo` em partes
           `{"type": "text", "text"}` e `{"type": "image|pdf|video"}`.
    @return Mensagens com `papel`, `conteudo` e, quando houver, `raciocinio`, `chamadas` ou `id_chamada`.
    @llmdoc O worker neutraliza os marcadores visuais dentro das partes de texto e só casa as partes de mídia com
            `midias`. Num texto solto, um marcador escrito pelo cliente tomaria o lugar da mídia real; por isso até as
            mensagens sem mídia vão em partes.
    """
    saida = []
    for m in mensagens:
        conteudo = m["content"]
        if em_partes and m["role"] in ("user", "tool"):
            partes = conteudo if isinstance(conteudo, list) else [{"type": "text", "text": conteudo}]
            conteudo = [
                {"type": "text", "text": parte["text"]} if parte["type"] == "text" else {"type": parte["media"].tipo}
                for parte in partes
            ]
        mensagem = {"papel": m["role"], "conteudo": conteudo}
        if m.get("thinking"):
            mensagem["raciocinio"] = m["thinking"]
        if "tool_calls" in m:
            mensagem["chamadas"] = [
                {"id": c["id"], "nome": c["name"], "argumentos": c["arguments"]} for c in m["tool_calls"]
            ]
        if "tool_call_id" in m:
            mensagem["id_chamada"] = m["tool_call_id"]
        saida.append(mensagem)
    return saida


def _contar_tokens_imagem_mistral(dados: bytes) -> int:
    """Conta os tokens de uma imagem no Mistral 5.

    @param dados Bytes do arquivo.
    @return Tokens que a imagem ocupa no prompt, com as quebras de linha e o fim.
    @throws ValueError Arquivo ilegível.
    @llmdoc As medidas e a conta são as do motor: `contas_midia.py` e `mistral_imagem.py`, que não importam `torch`.
    """
    from redline.engine.contas_midia import medir_imagem
    from redline.engine.mistral_imagem import contar_tokens_imagem_mistral

    altura, largura = medir_imagem(dados)
    return contar_tokens_imagem_mistral(largura, altura)


class MotorMI300(Engine):
    """Motor de inferência MI300X/MI350X (`gfx942`/`gfx950` Linux) no contrato `llm_http_server.contract.Engine`.

    @llmdoc Comunica-se com o worker nativo (`worker_daemon.py`) via transporte IPC ou transporte injetado em
            testes. Sempre expõe IDs reais (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`, `Mistral5-Flash-422B`),
            precisão por modelo/silício (`FP8 E4M3FNUZ` / `FP8 E4M3FN` / `MXFP4`) e `BF16` (cabeça/embed),
            capacidades multimodais derivadas da telemetria viva ou do catálogo do modelo ativo e métricas Radix
            HBM3+RAM.
    """

    def __init__(
        self,
        config_mi300: dict[str, Any] | str | os.PathLike[str] | None = None,
        *,
        vagas: int | None = None,
        transporte: Callable[[dict[str, Any]], Any] | Any | None = None,
        tokenizador: Any | None = None,
        relogio: Callable[[], float] = time.monotonic,
    ) -> None:
        """Inicializa o adaptador MI300X com validação fail-loud de configuração.

        @param config_mi300 Dicionário ou caminho JSON de configuração MI300X.
        @param vagas Sobreposição opcional do número de vagas/capacidade (>= 1).
        @param transporte Callable ou objeto com `.executar(requisicao)` para testes CPU sem GPU.
        @param tokenizador Objeto opcional com `.contar_tokens(...)` ou `.codificar(...)`.
        @param relogio Função monotônica em segundos para medir `ttft_ms`, `tok_s` e `duracao_ms`.
        @return None
        @throws ErroConfiguracaoMI300 Se a configuração for ausente, inválida ou proibir o modelo, ou se os padrões de
                amostragem do ambiente (`REDLINE_PRESENCE_PENALTY*`) forem inválidos.
        @llmdoc Sem `transporte` injetado, exige backend IPC real configurado; nunca cria fallback simulado.
        """
        cfg = carregar_configuracao_mi300(config_mi300, exigir_transporte=(transporte is None))
        if vagas is not None:
            if isinstance(vagas, bool) or not isinstance(vagas, int) or vagas < 1:
                raise ErroConfiguracaoMI300(f"invalid vagas for MotorMI300: {vagas!r}")
            cfg["vagas"] = vagas

        self._config = cfg
        self._modelo_info = dict(cfg["modelo_info"])
        self.modelo = cfg["modelo"]
        self.alvo = cfg["alvo"]
        self.arquitetura = cfg["arquitetura"]
        self.vram_gb = cfg["vram_gb"]
        self.precisao = cfg["precisao"]
        self.precisao_cabeca_embed = cfg["precisao_cabeca_embed"]
        self._tokenizador = (
            tokenizador if tokenizador is not None else _carregar_tokenizador_opcional(cfg["caminho_tokenizador"])
        )
        self._cfg_visao = None if modelo_eh_mistral(self.modelo) else _configuracao_visual_qwen(cfg)
        self._relogio = relogio
        self._trava_estado = threading.Lock()
        self._em_curso = 0
        self._seq_requisicao = 0
        self._requisicoes_ativas: dict[int, dict[str, Any]] = {}
        self._cache_radix: dict[str, Any] | None = cfg["cache_radix"]
        self._geracao_cache_radix: int = 0
        self._ultima_sonda_estado_ts: float | None = None
        # PID do worker sondado por último e a versão que ele informou; um worker anterior a este campo informa None.
        self._versao_motor: tuple[int | None, str | None] = (None, None)
        self._pid_do_erro: int | None = None
        self._cache_contagem_tokens: list[tuple[bytes, int, float]] = []
        self._cache_cortes_pdf: OrderedDict[bytes, list[int]] = OrderedDict()

        if transporte is not None:
            self._transporte = transporte
        else:
            self._transporte = TransporteIPCWorkerMI300(endpoint=cfg["endpoint"], prazo_s=cfg["prazo_s"])

        self._estado: dict[str, Any] = {
            "state": "idle",
            "context_used": 0,
            "current_request": None,
            "last_error": None,
        }
        self.capabilities = Capabilities(
            slots=cfg["vagas"],
            max_context=cfg["contexto_maximo"],
            media=self._midias_aceitas(),
            parameters=PARAMETROS_MI300,
            default_thinking=cfg["raciocinio_padrao"],
            thinking_efforts=self._modelo_info["esforcos"],
            max_output_tokens=min(self._modelo_info["saida_maxima"] or cfg["contexto_maximo"], cfg["contexto_maximo"]),
            raw_prompt=True,
            max_logprobs=MAX_LOGPROBS,
            thinking_history=True,
            structured_output=FORMATOS_RESPOSTA,
            # Os três vocabulários têm os marcadores: `[PREFIX]`, `[MIDDLE]` e `[SUFFIX]` no Mistral, `<|fim_prefix|>`,
            # `<|fim_middle|>` e `<|fim_suffix|>` nos Qwen.
            fill_in_middle=True,
        )
        try:
            for raciocinio in (True, False):
                self.sampling_defaults(raciocinio)
        except ValueError as erro:
            raise ErroConfiguracaoMI300(str(erro)) from erro

    def _multimodal_efetivo(self, cache_radix: dict[str, Any] | None = None) -> dict[str, bool]:
        """Resolve o bloco `multimodal` efetivo a partir da telemetria viva ou do catálogo do modelo ativo.

        @param cache_radix Bloco `cache_radix` opcional já lido sob trava; se `None`, lê `self._cache_radix`.
        @return Dicionário com `active`, `images`, `videos`, `visual_pdf` e `audio` (todos booleanos).
        @llmdoc Prioridade: (1) telemetria viva `cache_radix["multimodal"]` do worker (se `ativo`/`active` for `False`,
                todas as mídias ficam `False`); (2) catálogo do modelo ativo. A telemetria nunca acrescenta um tipo que o
                modelo não lê: o Mistral não tem vídeo.
        """
        cr = cache_radix
        if cr is None:
            with self._trava_estado:
                cr = dict(self._cache_radix) if self._cache_radix is not None else None
        do_modelo = self._modelo_info.get("midias", ())

        if isinstance(cr, dict) and isinstance(cr.get("multimodal"), dict):
            mm = cr["multimodal"]
            ativo_raw = mm.get("ativo", mm.get("active"))
            if isinstance(ativo_raw, bool):
                ativo = ativo_raw
            else:
                ativo = bool(
                    mm.get("imagens", mm.get("images", False))
                    or mm.get("videos", False)
                    or mm.get("pdf_visual", mm.get("visual_pdf", False))
                )
            if not ativo:
                return {
                    "active": False,
                    "images": False,
                    "videos": False,
                    "visual_pdf": False,
                    "audio": False,
                }
            return {
                "active": True,
                "images": "image" in do_modelo and bool(mm.get("imagens", mm.get("images", True))),
                "videos": "video" in do_modelo and bool(mm.get("videos", True)),
                "visual_pdf": "pdf" in do_modelo and bool(mm.get("pdf_visual", mm.get("visual_pdf", True))),
                "audio": bool(mm.get("audio", False)),
            }

        return {
            "active": bool(do_modelo),
            "images": "image" in do_modelo,
            "videos": "video" in do_modelo,
            "visual_pdf": "pdf" in do_modelo,
            "audio": False,
        }

    def _midias_aceitas(self) -> frozenset[str]:
        """Lista os tipos de mídia do contrato que o worker lê agora.

        @return Conjunto com `image`, `video` e `pdf`, vazio num modelo só de texto.
        @llmdoc `capabilities.media` guarda o valor da construção. A telemetria do worker pode desligar a visão depois
                disso, e então `prepare_media` e `_validar_pedido` recusam o pedido.
        """
        bloco = self._multimodal_efetivo()
        return frozenset(
            tipo for tipo, chave in (("image", "images"), ("video", "videos"), ("pdf", "visual_pdf")) if bloco[chave]
        )

    def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
        """Devolve os padrões do modelo (Qwen ou Mistral 5) para os campos de amostragem que o cliente omite.

        @param thinking True quando o pedido abre com raciocínio.
        @return Dicionário com `temperature`, `top_p`, `top_k`, `presence_penalty` e, no Mistral 5, `min_p`.
        @throws ValueError Se o override de `presence_penalty` no ambiente for inválido.
        @llmdoc Os mesmos valores servem a `_resolver_amostragem_pedido`.
        """
        return padroes_amostragem_modo(thinking, modelo=self.modelo)

    def _sondar_estado_worker(self, *, forcar: bool = False) -> dict[str, Any] | None:
        """Consulta `{"acao": "estado"}` no endpoint IPC do worker com limite de taxa e prazo curto.

        @param forcar Quando `True`, ignora a janela `CACHE_SONDA_ESTADO_S` (ex.: na subida em `start_engine`).
        @return Cópia do bloco `cache_radix` normalizado quando o worker responder, ou `None` se indisponível,
                limitado por taxa ou com transporte injetado.
        @llmdoc Nunca aciona transportes simulados injetados em testes. Engole falhas de I/O, timeout ou
                `ErroMotorMI300` para nunca derrubar `/health` ou `/api/state`.
        """
        transporte = self._transporte
        if not isinstance(transporte, TransporteIPCWorkerMI300):
            return None

        agora = self._relogio()
        with self._trava_estado:
            if (
                not forcar
                and self._ultima_sonda_estado_ts is not None
                and (agora - self._ultima_sonda_estado_ts) < CACHE_SONDA_ESTADO_S
            ):
                return None
            self._ultima_sonda_estado_ts = agora
            geracao_ini = getattr(self, "_geracao_cache_radix", 0)

        prazo_sonda = min(PRAZO_SONDA_ESTADO_S, float(transporte.prazo_s))
        try:
            sonda = TransporteIPCWorkerMI300(endpoint=transporte.endpoint, prazo_s=prazo_sonda)
            with closing(sonda.executar({"acao": "estado"})) as eventos:
                resp = next(eventos, None)
        except (OSError, ErroMotorMI300):
            with self._trava_estado:
                self._ultima_sonda_estado_ts = self._relogio()
            return None

        if not isinstance(resp, dict):
            with self._trava_estado:
                self._ultima_sonda_estado_ts = self._relogio()
            return None

        bruto_cr = resp.get("cache_radix")
        if not isinstance(bruto_cr, dict):
            with self._trava_estado:
                self._ultima_sonda_estado_ts = self._relogio()
            return None

        extraido = _extrair_cache_radix(bruto_cr)
        if extraido is None:
            with self._trava_estado:
                self._ultima_sonda_estado_ts = self._relogio()
            return None

        versao = resp.get("versao")
        with self._trava_estado:
            self._ultima_sonda_estado_ts = self._relogio()
            pid = extraido.get("pid_worker")
            self._versao_motor = (pid, versao if isinstance(versao, str) else None)
            if self._estado["state"] == "error" and self._em_curso == 0 and pid != self._pid_do_erro:
                # O erro foi com outro worker, ou sem nenhum no ar; este acabou de responder.
                self._estado["state"] = "idle"
            if getattr(self, "_geracao_cache_radix", 0) != geracao_ini:
                return dict(self._cache_radix) if self._cache_radix is not None else None
            self._cache_radix = extraido
        return dict(extraido)

    def start_engine(self) -> dict[str, Any]:
        """Sonda a telemetria inicial do worker (se acessível) e informa conexão sob demanda por pedido.

        @return `{"phase": "deferred", "reason"}`.
        @llmdoc O worker é outro processo, e o transporte abre uma conexão por pedido. A sonda inicial
                `{"acao": "estado"}` preenche `self._cache_radix` (incluindo `pid_worker`) na subida do servidor
                antes da primeira requisição, sem falhar se o worker ainda estiver carregando pesos.
        """
        self._sondar_estado_worker(forcar=True)
        return {"phase": "deferred", "reason": "each request opens its own connection to the worker"}

    def prepare_media(self, media_item: Media, budget: MediaBudget) -> MidiaMI300:
        """Conta os tokens de uma mídia, reserva-os no orçamento e a deixa no formato do worker.

        @param media_item Item já validado pelo servidor (dados embutidos, MIME e tamanho).
        @param budget Orçamento de tokens de mídia do pedido.
        @return Item guardado na parte `media` da mensagem.
        @throws InvalidRequest Se o worker não lê esse tipo, a mídia não cabe no contexto ou o servidor não tem os
                programas de vídeo; MediaError se o arquivo for ilegível ou a opção for inválida.
        @llmdoc A mídia é decodificada no worker; aqui só o cabeçalho é lido, com as mesmas contas (`contas_midia.py`). Nos
                Qwen, os três tokens do marcador ficam na contagem do texto e são descontados daqui. O Mistral não tem
                opções de mídia: recusar evita que o cliente ache que foi atendido. De um PDF, só a primeira página é
                reservada: quantas entram depende da conversa que vem antes dele, que aqui ainda não se conhece
                (`_limitar_pdfs`). Num PDF misto, os textos das páginas são contados aqui, um por um.
        """
        if media_item.kind not in self._midias_aceitas():
            raise media_refusal(media_item.kind)
        opcoes = dict(media_item.options)
        if opcoes and self._cfg_visao is None:
            raise InvalidRequest(REFUSAL_INVALID_CONTENT,
                                 f"media options are not supported by {self.modelo}: {', '.join(sorted(opcoes))}")
        from redline.engine.contas_midia import contar_tokens_midia, contar_tokens_paginas_pdf, normalizar_opcoes_midia
        from redline.engine.mistral_imagem import contar_tokens_paginas_mistral

        tipo, dados = TIPOS_MIDIA_WORKER[media_item.kind], media_item.data
        marcador = 0 if self._cfg_visao is None else TOKENS_MARCADOR_MIDIA
        paginas: tuple[int, ...] = ()
        textos, numeros = media_item.page_texts, media_item.scanned_pages
        digitalizadas: dict[int, int] = {}
        try:
            if tipo == "pdf":
                escolha = {"paginas": numeros} if textos else {}
                paginas = tuple(
                    contar_tokens_paginas_mistral(dados, numeros if textos else None) if self._cfg_visao is None
                    else contar_tokens_paginas_pdf(dados, normalizar_opcoes_midia(tipo, {**opcoes, **escolha}), self._cfg_visao)
                )
                if textos:
                    imagens = dict(zip(numeros, paginas))
                    paginas = tuple((self._contar_texto(texto) if texto else 0) + imagens.get(numero, 0)
                                    for numero, texto in enumerate(textos, start=1))
                    digitalizadas = {numero: tokens - marcador for numero, tokens in imagens.items()}
                tokens = sum(paginas) - marcador
            elif self._cfg_visao is None:
                tokens = _contar_tokens_imagem_mistral(dados)
            else:
                tokens = contar_tokens_midia(tipo, dados, opcoes, self._cfg_visao) - marcador
        except ValueError as erro:
            raise MediaError(str(erro)) from erro
        except RuntimeError as erro:
            raise InvalidRequest(REFUSAL_ENGINE, str(erro)) from erro
        budget.reserve(next(filter(None, paginas)) - marcador if paginas else tokens)
        dados_b64 = "" if budget.count_only else base64.b64encode(dados).decode("ascii")
        return MidiaMI300(media_item.kind, media_item.mime, dados_b64, media_item.name, tokens, opcoes, paginas, textos,
                          digitalizadas)

    def info_modelo(self) -> dict[str, Any]:
        """Devolve metadados completos do modelo e do hardware MI300X/MI350X ativo.

        @return Dicionário com ID real (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` ou `Mistral5-Flash-422B`), precisão,
                `BF16` (cabeça/embed), alvo GPU, `vram_gb`, `maximum_context`, `multimodal` dinâmico e `radix_cache`
                (a telemetria do worker com as chaves em inglês, `_telemetria_em_ingles`).
        @llmdoc Nunca retorna `redline`; é o `active_model` de `state()`, que chega ao cliente como está aqui.
        """
        with self._trava_estado:
            cache_radix = dict(self._cache_radix) if self._cache_radix is not None else None
        return {
            "id": self.modelo,
            "name": self.modelo,
            "ui_family": self._modelo_info["familia_ui"],
            "layers": self._modelo_info["camadas"],
            "hidden": self._modelo_info["oculto"],
            "experts": self._modelo_info["especialistas"],
            "top_k": self._modelo_info["top_k"],
            "target": self.alvo,
            "architecture": self.arquitetura,
            "vram_gb": self.vram_gb,
            "precision": self.precisao,
            "head_embed_precision": self.precisao_cabeca_embed,
            "maximum_context": self.capabilities.max_context,
            "max_context": self.capabilities.max_context,
            "slots": self.capabilities.slots,
            "multimodal": self._multimodal_efetivo(cache_radix),
            "radix_cache": _telemetria_em_ingles(cache_radix),
        }

    def model_metadata(self) -> State:
        """Devolve só os campos do modelo, sem sondar o worker.

        @return Dicionário com `model`, `model_name`, `active_model` e `max_context`.
        @llmdoc Lido a cada pedido pelo servidor.
        """
        return {
            "model": self.modelo,
            "model_name": self.modelo,
            "active_model": self.info_modelo(),
            "max_context": self.capabilities.max_context,
        }

    def _verificar_worker_vivo(self, pid_worker: Any) -> bool:
        """Verifica se o processo do worker informado em `pid_worker` está ativo.

        @param pid_worker Valor bruto de `worker_pid` extraído da telemetria `radix_cache`.
        @return `True` quando o PID é inteiro positivo, o socket existe e o processo responde a `os.kill(pid, 0)`.
        @llmdoc Com transporte injetado em testes, sem `endpoint`, basta o PID válido.
        """
        if not isinstance(pid_worker, int) or isinstance(pid_worker, bool) or pid_worker <= 0:
            return False
        endpoint = self._config.get("endpoint")
        if not endpoint:
            return True
        if not Path(endpoint[len("unix://"):]).exists():
            return False
        try:
            os.kill(pid_worker, 0)
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def state(self) -> State:
        """Devolve o estado instantâneo do motor MI300X, seguro para chamada concorrente.

        @return Dicionário no contrato de `Engine.state()`, com alvo, precisão, VRAM e métricas de cache Radix
                HBM3+RAM quando disponíveis.
        @llmdoc Lido por `GET /api/state`, `GET /health` e SSE `/api/metrics`. A fila e as vagas são acrescentadas
                pelo servidor. Quando `self._cache_radix` está ausente, sem `pid_worker` válido, de um worker ainda não
                sondado ou com o worker aparentando morto (ex.: reinício com novo PID), sonda `{"acao": "estado"}` com
                limitação de taxa.
        """
        metadados = self.model_metadata()
        info = metadados["active_model"]
        cr = info["radix_cache"] if isinstance(info.get("radix_cache"), dict) else {}
        pid_worker = cr.get("worker_pid")
        worker_vivo = self._verificar_worker_vivo(pid_worker)

        with self._trava_estado:
            cache_ausente = self._cache_radix is None
            outro_worker = self._versao_motor[0] != pid_worker
        if cache_ausente or outro_worker or not worker_vivo:
            if self._sondar_estado_worker() is not None:
                metadados = self.model_metadata()
                info = metadados["active_model"]
                cr = info["radix_cache"] if isinstance(info.get("radix_cache"), dict) else {}
                pid_worker = cr.get("worker_pid")
                worker_vivo = self._verificar_worker_vivo(pid_worker)

        with self._trava_estado:
            copia = dict(self._estado)
            if copia["current_request"] is not None:
                copia["current_request"] = dict(copia["current_request"])
            sequencias: list[dict[str, Any]] = []
            for item in sorted(self._requisicoes_ativas.values(), key=lambda x: int(x.get("vaga", 0))):
                sequencias.append(dict(item["info"], state=item["fase"], slot=int(item.get("vaga", 0))))
            pid_versao, versao_motor = self._versao_motor
        copia.update(metadados)
        copia["engine_version"] = versao_motor if worker_vivo and pid_versao == pid_worker else None
        copia["maximum_context"] = self.capabilities.max_context
        copia["target"] = self.alvo
        copia["vram_gb"] = self.vram_gb
        copia["precision"] = self.precisao
        copia["head_embed_precision"] = self.precisao_cabeca_embed
        copia["default_reasoning"] = self.capabilities.default_thinking
        copia["radix_cache"] = info["radix_cache"]
        if sequencias:
            copia["sequences"] = sequencias
        em_erro = copia["state"] == "error"
        contaminado = bool(em_erro or (bool(cr) and not worker_vivo))
        copia["real_engine"] = {
            "resident_pid": int(pid_worker) if worker_vivo else None,
            "contaminated": contaminado,
            "target": self.alvo,
            "vram_gb": self.vram_gb,
        }
        pos_vagas = cr.get("positions_per_slot")
        origem_cache = (
            "MI350X HBM3E + Tier 2 RAM"
            if "gfx950" in self.alvo.lower()
            else "MI300X HBM3 + Tier 2 RAM"
        )
        reusos = cr.get("prefix_hits")
        if reusos is None:
            reusos = cr.get("hits")
        tokens_reusados = cr.get("reused_tokens_total")
        if tokens_reusados is None:
            tokens_reusados = cr.get("reused_tokens")
        copia["prefix_cache"] = {
            "available": bool(worker_vivo and not em_erro),
            "mode": "slot",
            "origin": origem_cache,
            "positions_per_slot": list(pos_vagas) if isinstance(pos_vagas, list) else None,
            "saved_position": cr.get("cached_tokens"),
            "reuses": reusos,
            "reused_tokens": tokens_reusados,
        }
        return copia

    def _recomputar_estado_ativo_travado(self, chave_preferida: int | None = None) -> None:
        """Recalcula `state` e `current_request` a partir das requisições ativas (sob trava).

        @param chave_preferida Chave interna da requisição que acabou de progredir, se ainda ativa.
        @return None
        @llmdoc Deve ser chamada apenas com `self._trava_estado` adquirida.
        """
        if not self._requisicoes_ativas:
            self._estado["current_request"] = None
            return
        if any(item["fase"] == "generating" for item in self._requisicoes_ativas.values()):
            self._estado["state"] = "generating"
        else:
            self._estado["state"] = "reading"
        if chave_preferida is not None and chave_preferida in self._requisicoes_ativas:
            alvo = self._requisicoes_ativas[chave_preferida]
        else:
            alvo = next(iter(self._requisicoes_ativas.values()))
        self._estado["current_request"] = dict(alvo["info"])

    def _registrar_inicio_requisicao(self, id_req: str, tokens_entrada: int) -> int:
        """Registra uma requisição ativa sob trava e incrementa `self._em_curso`.

        @param id_req Identificador público da requisição.
        @param tokens_entrada Tokens estimados de entrada.
        @return Chave inteira única desta execução em `self._requisicoes_ativas`.
        @llmdoc Mantém `self._estado` coerente sob múltiplas vagas simultâneas (`vagas > 1`) e atribui um índice de
                `vaga` estável (`0..vagas-1`, menor vaga livre) preservado até `_finalizar_requisicao`, para o
                gráfico ao vivo (`ThroughputSampler`) não renumerar pedidos em curso quando outro termina.
        """
        with self._trava_estado:
            self._seq_requisicao += 1
            chave_req = self._seq_requisicao
            vagas_ocupadas = {int(item["vaga"]) for item in self._requisicoes_ativas.values() if "vaga" in item}
            vaga = 0
            while vaga in vagas_ocupadas:
                vaga += 1
            self._em_curso += 1
            self._requisicoes_ativas[chave_req] = {
                "vaga": vaga,
                "fase": "reading",
                "info": {
                    "id": id_req,
                    "tokens": tokens_entrada,
                    "progress": 0.0,
                    "base": 0,
                    "consumed": 0,
                    "output_tokens": 0,
                },
            }
            self._recomputar_estado_ativo_travado(chave_req)
            return chave_req

    def _atualizar_requisicao(
        self,
        chave_req: int,
        *,
        fase: str | None = None,
        contexto_usado: int | None = None,
        info: dict[str, Any] | None = None,
        cache_radix: Any = None,
    ) -> None:
        """Atualiza o progresso de uma requisição ativa sem sobrescrever outras concorrentes.

        @param chave_req Chave interna devolvida por `_registrar_inicio_requisicao`.
        @param fase Nova fase da requisição (`"reading"` ou `"generating"`), opcional.
        @param contexto_usado Contexto consumido observado, opcional.
        @param info Campos a mesclar no resumo público da requisição ativa, opcional.
        @param cache_radix Bloco de métricas Radix reportado pelo worker, opcional.
        @return None
        @llmdoc Protegido por `self._trava_estado`.
        """
        with self._trava_estado:
            if cache_radix is not None:
                self._cache_radix = _extrair_cache_radix(cache_radix)
                self._geracao_cache_radix = getattr(self, "_geracao_cache_radix", 0) + 1
            if contexto_usado is not None:
                self._estado["context_used"] = contexto_usado
            entrada = self._requisicoes_ativas.get(chave_req)
            if entrada is not None:
                if fase is not None:
                    entrada["fase"] = fase
                if info is not None:
                    entrada["info"].update(info)
                self._recomputar_estado_ativo_travado(chave_req)

    def _finalizar_requisicao(self, chave_req: int, *, erro_fatal: str | None = None) -> None:
        """Remove a requisição concluída, decrementa `self._em_curso` e reconcilia o estado final.

        @param chave_req Chave interna devolvida por `_registrar_inicio_requisicao`.
        @param erro_fatal Mensagem de erro de backend se esta requisição falhou, ou None.
        @return None
        @llmdoc Só volta `state="idle"` e `current_request=None` quando `self._em_curso == 0`; se o último
                pedido concluir sem erro, limpa eventual estado `"error"` para `"idle"`, preservando `last_error`
                como diagnóstico. Sem pedido nenhum, quem limpa é a sonda, quando outro worker responde.
        """
        with self._trava_estado:
            removida = self._requisicoes_ativas.pop(chave_req, None)
            if removida is None and erro_fatal is None:
                return
            if removida is not None:
                self._em_curso = max(0, self._em_curso - 1)
            if erro_fatal is not None:
                self._estado["last_error"] = erro_fatal
                self._pid_do_erro = (self._cache_radix or {}).get("pid_worker")
            if self._em_curso > 0:
                self._recomputar_estado_ativo_travado()
            else:
                self._estado["current_request"] = None
                self._estado["state"] = "error" if erro_fatal is not None else "idle"

    def _validar_pedido(self, pedido: Request) -> tuple[PreparedTools, list[MidiaMI300]]:
        """Valida o pedido de inferência contra o contrato do servidor em passagem única.

        @param pedido Pedido no formato do contrato.
        @return Tupla `(PreparedTools, mídias na ordem das mensagens)`.
        @throws ValueError Se qualquer campo estiver malformado; InvalidRequest para mídia que o worker não lê.
        @llmdoc Compartilhado por `check_request`, `count_tokens` e `generate`.
        """
        if not isinstance(pedido, dict):
            raise ValueError("request must be an object")
        if "prompt" in pedido:
            self._validar_prompt_cru(pedido)
            mensagens = []
        else:
            if pedido.get("suffix") is not None:
                raise ValueError("suffix can only be used together with prompt")
            mensagens = pedido.get("messages")
            if not isinstance(mensagens, list) or not mensagens:
                raise ValueError("request without messages")
        for mensagem in mensagens:
            if not isinstance(mensagem, dict) or mensagem.get("role") not in ROLES:
                raise ValueError(f"message with invalid role (use {ROLES})")
            raciocinio = mensagem.get("thinking")
            if raciocinio is not None and (not isinstance(raciocinio, str) or mensagem["role"] != "assistant"):
                raise ValueError("thinking must be a string, in an assistant message")
            conteudo = mensagem.get("content")
            if isinstance(conteudo, str):
                continue
            if not isinstance(conteudo, list) or mensagem["role"] not in ("user", "tool"):
                raise ValueError("message without text content")
            for parte in conteudo:
                tipo = parte.get("type") if isinstance(parte, dict) else None
                if not (tipo == "text" and isinstance(parte.get("text"), str)
                        or tipo == "media" and isinstance(parte.get("media"), MidiaMI300)):
                    raise ValueError("message with an invalid content part")
        validate_history(mensagens)
        self._validar_variaveis_template(pedido.get("template_variables") or {})
        max_tokens = pedido.get("max_tokens")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")
        parar = pedido.get("stop") or []
        if not isinstance(parar, list) or not all(isinstance(p, str) and p for p in parar):
            raise ValueError("stop sequences must be a list of non-empty strings")
        if not isinstance(pedido.get("system") or "", str):
            raise ValueError("the system prompt must be a string")
        midias = _midias_das_mensagens(mensagens)
        if midias:
            aceitas = self._midias_aceitas()
            for midia in midias:
                if midia.tipo not in aceitas:
                    raise media_refusal(midia.tipo)
        return prepare_tools(pedido), midias

    def _validar_prompt_cru(self, pedido: Request) -> None:
        """Valida o prompt sem template de `/v1/completions` e o sufixo do preenchimento do meio.

        @param pedido Pedido no formato do contrato, com `prompt`.
        @return None
        @throws ValueError Prompt junto de campos de conversa, vazio, de outro tipo ou com id fora do vocabulário, ou
                sufixo que não é texto ou acompanha ids.
        @llmdoc Um prompt vazio só é aceito com sufixo: o meio pode começar o arquivo.
        """
        for campo in ("messages", "system", "tools", "template_variables"):
            if pedido.get(campo):
                raise ValueError(f"prompt cannot be used together with {campo}")
        prompt, sufixo = pedido["prompt"], pedido.get("suffix")
        if sufixo is not None and not (isinstance(sufixo, str) and isinstance(prompt, str)):
            raise ValueError("suffix must be a string and needs a text prompt")
        if isinstance(prompt, list):
            for token in prompt:
                validar_inteiro("prompt token id", token, 0, self._modelo_info["vocabulario"] - 1)
        elif not isinstance(prompt, str):
            raise ValueError("prompt must be a string or a list of token ids")
        if not prompt and not sufixo:
            raise ValueError("prompt must not be empty")

    def _validar_variaveis_template(self, variaveis: dict[str, Any]) -> None:
        """Valida as opções do template que só alguns modelos têm.

        @param variaveis `template_variables` do pedido.
        @return None
        @throws ValueError Valor que não é booleano, ou opção que o modelo carregado não tem.
        @llmdoc Pedir o que o formato do modelo não faz é recusado, para o cliente não achar que foi atendido; pedir o que
                ele já faz sempre é aceito.
        """
        if variaveis.get("enable_thinking") is True and variaveis.get("reasoning_effort") == "off":
            raise ValueError("reasoning_effort off contradicts enable_thinking true")
        for nome, padrao in (("preserve_thinking", True), ("add_vision_id", False)):
            valor = variaveis.get(nome)
            if valor is None:
                continue
            if not isinstance(valor, bool):
                raise ValueError(f"{nome} must be a boolean")
            if valor is not padrao and nome not in self._modelo_info["opcoes_template"]:
                raise ValueError(f"{nome} {str(valor).lower()} is not supported by {self.modelo}")

    def _campos_opcionais_worker(self, pedido: Request, raciocinio_aberto: bool, limite_saida: int) -> dict[str, Any]:
        """Valida os campos opcionais do pedido e os escreve no protocolo do worker.

        @param pedido Pedido no formato do contrato, já conferido por `_validar_pedido`.
        @param raciocinio_aberto True quando o prompt termina com o raciocínio aberto.
        @param limite_saida Limite de saída efetivo.
        @return Só os campos que mudam a geração; vazio num pedido comum.
        @throws InvalidRequest Se algum valor for inválido.
        @llmdoc Cada campo daqui tira a vaga do caminho rápido do motor (`redline/engine/controle_saida.py`). Por isso o
                valor neutro não é enviado: penalidade 0, repetição 1, viés 0 e o orçamento de raciocínio que o limite de
                saída torna inalcançável. Clientes da API Anthropic mandam o orçamento em todo pedido com raciocínio.
        """
        campos: dict[str, Any] = {}
        try:
            if pedido.get("seed") is not None:
                campos["semente"] = validar_inteiro("seed", pedido["seed"])
            if pedido.get("frequency_penalty") is not None:
                penalidade = validar_frequency_penalty(pedido["frequency_penalty"])
                if penalidade != 0.0:
                    campos["frequency_penalty"] = penalidade
            if pedido.get("repetition_penalty") is not None:
                penalidade = validar_repetition_penalty(pedido["repetition_penalty"])
                if penalidade != 1.0:
                    campos["repetition_penalty"] = penalidade
            if pedido.get("logit_bias"):
                vieses = validar_logit_bias(pedido["logit_bias"], self._modelo_info["vocabulario"])
                if vieses:
                    campos["logit_bias"] = {str(token): vies for token, vies in vieses.items()}
            if pedido.get("logprobs") is not None:
                campos["logprobs"] = validar_inteiro("logprobs", pedido["logprobs"], 0, MAX_LOGPROBS)
            if pedido.get("thinking_budget") is not None:
                orcamento = validar_inteiro("thinking_budget", pedido["thinking_budget"], 0)
                # O fechamento do raciocínio ocupa ao menos um token: com menos que isso de folga, ele seria o último.
                if raciocinio_aberto and orcamento < limite_saida - 1:
                    campos["orcamento_raciocinio"] = orcamento
            if pedido.get("response_format") is not None:
                campos["formato_resposta"] = self._formato_resposta_worker(pedido["response_format"])
        except ValueError as erro:
            raise InvalidRequest(REFUSAL_INVALID_CONTENT, str(erro)) from erro
        if pedido.get("ignore_eos"):
            campos["ignorar_eos"] = True
        if pedido.get("cache_prompt") is False:
            campos["usar_cache"] = False
        return campos

    @staticmethod
    def _formato_resposta_worker(formato: Any) -> dict[str, Any]:
        """Escreve `response_format` no protocolo do worker.

        @param formato `response_format` do contrato.
        @return `{"tipo": "json_object"}` ou `{"tipo": "json_schema", "esquema"}`.
        @throws ValueError Tipo desconhecido, esquema que não é objeto ou que a máscara do motor não sabe cumprir.
        @llmdoc `name` e `strict` não chegam ao worker: a máscara cumpre o esquema em todos os casos. O esquema é conferido
                aqui com a função do motor, para o erro sair antes de a resposta abrir; o resultado fica guardado por
                esquema, e a segunda conferência do mesmo pedido não custa nada.
        """
        from redline.engine.formato_resposta import conferir_formato_resposta

        tipo = formato.get("type") if isinstance(formato, dict) else None
        if tipo not in FORMATOS_RESPOSTA:
            raise ValueError(f"response_format type must be one of {', '.join(sorted(FORMATOS_RESPOSTA))}")
        do_worker = {"tipo": tipo}
        if tipo == "json_schema":
            if not isinstance(formato.get("schema"), dict):
                raise ValueError("response_format schema must be an object")
            do_worker["esquema"] = formato["schema"]
        conferir_formato_resposta(do_worker)
        return do_worker

    @staticmethod
    def _assinatura_contagem_texto(
        mensagens: list[dict[str, Any]],
        sistema: str,
        preparo: PreparedTools,
        escolha_ferramenta: dict[str, Any] | None,
        variaveis_template: dict[str, Any] | None,
        extras: Any = None,
    ) -> bytes:
        """Gera digest BLAKE2b-16 compacto do texto de entrada para deduplicar `check_request` -> `generate`.

        @param mensagens Lista de mensagens já validadas.
        @param sistema Texto de sistema.
        @param preparo Ferramentas já preparadas (`tools`, `prefix`).
        @param escolha_ferramenta Política de escolha de ferramentas ou None.
        @param variaveis_template Preferências de template ou None.
        @param extras O que mais entra no prompt (prompt cru, sufixo, formato de resposta), serializável em JSON, ou None.
        @return Digest BLAKE2b de 16 bytes (0 bytes de texto retidos em memória).
        @llmdoc Evita rodar uma segunda tokenização completa de 129k+ tokens entre `check_request` e `generate`.
        """
        h = hashlib.blake2b(digest_size=16)
        h.update(b"redline_tok_cnt_v1|")
        h.update(sistema.encode("utf-8", errors="replace"))
        h.update(b"\x00")
        h.update((preparo.prefix or "").encode("utf-8", errors="replace"))
        h.update(b"\x00")
        for m in mensagens:
            h.update(json.dumps(m, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
            h.update(b"\x00")
        if preparo.tools:
            h.update(json.dumps(preparo.tools, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        h.update(b"\x00")
        if escolha_ferramenta is not None:
            h.update(json.dumps(escolha_ferramenta, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        h.update(b"\x00")
        if variaveis_template is not None:
            h.update(json.dumps(variaveis_template, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        h.update(b"\x00")
        if extras is not None:
            h.update(json.dumps(extras, sort_keys=True, ensure_ascii=False).encode("utf-8", errors="replace"))
        return h.digest()

    def _raciocinio_aberto(self, pedido: Request) -> bool:
        """Diz se o prompt do pedido termina com o raciocínio aberto.

        @param pedido Pedido no formato do contrato.
        @return Resultado de `thinking_active`; sempre False num prompt cru, que não passa pelo template, e no nível
                oficial `off` do Qwen4.
        @llmdoc Regra única da contagem, da conferência e da geração.
        """
        if "prompt" in pedido or (pedido.get("template_variables") or {}).get("reasoning_effort") == "off":
            return False
        return thinking_active(pedido, self.capabilities)

    def _variaveis_efetivas_template(self, pedido: Request) -> dict[str, Any]:
        """Normaliza `template_variables` com o `enable_thinking` efetivo deste motor e pedido.

        @param pedido Pedido no formato do contrato.
        @return Dicionário de variáveis do template enviado ao worker.
        @llmdoc A mesma função serve à contagem e à geração, para as duas verem o mesmo prompt quando o motor raciocina
                por padrão ou quando uma chamada forçada desliga o raciocínio. `enable_thinking` falso sem esforço é o
                nível oficial `off` do Qwen4.
        """
        raciocinio_aberto = self._raciocinio_aberto(pedido)
        efetivas = dict(pedido.get("template_variables") or {})
        efetivas["enable_thinking"] = raciocinio_aberto
        if not raciocinio_aberto:
            efetivas.pop("reasoning_effort", None)
        return efetivas

    def _contar_tokens_texto(
        self,
        pedido: Request,
        preparo: PreparedTools,
        *,
        popular_cache: bool = False,
        consumir: bool = False,
    ) -> int:
        """Conta apenas os tokens textuais do prompt já validado, deduplicando `check_request` -> `generate`.

        @param pedido Pedido já validado.
        @param preparo Ferramentas já preparadas.
        @param popular_cache Se True (`check_request`), armazena `(digest_16, total, ts)` sem reter texto.
        @param consumir Se True (`generate`), reutiliza e consome o total recém-calculado em `check_request`.
        @return Inteiro de tokens textuais do prompt.
        @llmdoc Elimina a 2ª tokenização integral de 129k tokens no processo HTTP mantendo 100% de exatidão.
        """
        variaveis_efetivas = self._variaveis_efetivas_template(pedido)
        # Só o Mistral escreve o esquema da resposta no prompt.
        formato = pedido.get("response_format") if modelo_eh_mistral(self.modelo) else None
        mensagens = pedido.get("messages") or []
        em_texto = _mensagens_em_texto(mensagens, numerar=bool(variaveis_efetivas.get("add_vision_id")))
        sistema = pedido.get("system") or ""
        escolha_ferramenta = pedido.get("tool_choice")
        extras: dict[str, Any] = {campo: pedido[campo] for campo in ("prompt", "suffix") if campo in pedido}
        if formato is not None:
            extras["response_format"] = formato
        chave: bytes | None = None
        agora = self._relogio() if (popular_cache or consumir) else 0.0
        if popular_cache or consumir:
            chave = self._assinatura_contagem_texto(
                em_texto, sistema, preparo, escolha_ferramenta, variaveis_efetivas, extras or None
            )
            if consumir:
                with self._trava_estado:
                    self._cache_contagem_tokens = [
                        e for e in self._cache_contagem_tokens if (agora - e[2]) < CACHE_CONTAGEM_TTL_S
                    ]
                    for idx_t, (ch_t, total_t, _ts_t) in enumerate(self._cache_contagem_tokens):
                        if ch_t == chave:
                            self._cache_contagem_tokens.pop(idx_t)
                            return total_t

        if "prompt" in pedido:
            total = self._contar_prompt_cru(pedido["prompt"], pedido.get("suffix"))
        elif hasattr(self._tokenizador, "contar_tokens"):
            total = int(
                self._tokenizador.contar_tokens(
                    mensagens, sistema, preparo.tools, escolha_ferramenta, variaveis_efetivas,
                    **({} if formato is None else {"formato_resposta": self._formato_resposta_worker(formato)})
                )
            )
        else:
            texto = _serializar_prompt_mi300(em_texto, sistema, preparo.tools, preparo.prefix,
                                             variaveis_efetivas.get("preserve_thinking") is not False)
            if formato is not None:
                texto += json.dumps(formato.get("schema") or {}, ensure_ascii=False)
            total = self._contar_texto(texto)

        if popular_cache and not consumir and chave is not None:
            with self._trava_estado:
                self._cache_contagem_tokens = [
                    e for e in self._cache_contagem_tokens if (agora - e[2]) < CACHE_CONTAGEM_TTL_S
                ]
                self._cache_contagem_tokens.append((chave, total, agora))
                if len(self._cache_contagem_tokens) > CACHE_CONTAGEM_MAX_ENTRADAS:
                    self._cache_contagem_tokens = self._cache_contagem_tokens[-CACHE_CONTAGEM_MAX_ENTRADAS:]
        return total

    def _contar_texto(self, texto: str) -> int:
        """Conta os tokens de um texto com o tokenizador configurado ou, sem ele, pela estimativa.

        @param texto Texto qualquer.
        @return Quantidade de tokens.
        @llmdoc Serve ao prompt com template e ao prompt cru.
        """
        if hasattr(self._tokenizador, "codificar"):
            return len(self._tokenizador.codificar(texto))
        return _estimar_tokens_texto(texto)

    def _contar_prompt_cru(self, prompt: str | list[int], sufixo: str | None) -> int:
        """Conta os tokens de um prompt sem template.

        @param prompt Texto ou ids, já validado.
        @param sufixo Texto depois do trecho a preencher, ou None.
        @return Quantidade de tokens, com os três marcadores quando há sufixo.
        @llmdoc Ids já são tokens.
        """
        if isinstance(prompt, list):
            return len(prompt)
        total = self._contar_texto(prompt)
        return total if sufixo is None else total + self._contar_texto(sufixo) + 3

    def _limitar_pdfs(
        self, pedido: Request, preparo: PreparedTools, midias: list[MidiaMI300]
    ) -> tuple[Request, list[MidiaMI300]]:
        """Escolhe quantas páginas de cada PDF digitalizado entram no prompt.

        @param pedido Pedido já validado.
        @param preparo Ferramentas já preparadas.
        @param midias Mídias do pedido, na ordem das mensagens.
        @return O pedido e as mídias com as páginas escolhidas; os mesmos objetos quando não há PDF digitalizado.
        @throws InvalidRequest `context_exceeded` quando nem a primeira página de um PDF cabe.
        @llmdoc Único lugar da decisão: o worker converte o que a opção `paginas` disser. Cada PDF pode ocupar `FRACAO_PDF` dos
                tokens que sobram depois do que vem ANTES dele, já descontada a mesma reserva de resposta de `output_budget`.
                Por isso o corte não muda quando a conversa cresce, e o cache de prefixo continua valendo: nada do que vem
                depois do PDF, nem `max_tokens`, `tool_choice` ou o esforço de raciocínio, entra na conta. Um PDF cortado
                ganha um aviso para o modelo. As páginas escolhidas ficam guardadas por conversa, porque a conferência e a
                geração do mesmo pedido passam por aqui. O pedido recebido não é alterado. Num PDF misto, o limite vale para a
                soma dos textos e das imagens, e o PDF vira aqui os textos e as páginas digitalizadas, na ordem dele.
        """
        if all(midia.tipo != "pdf" for midia in midias):
            return pedido, midias
        variaveis = {campo: valor for campo, valor in (pedido.get("template_variables") or {}).items()
                     if campo in self._modelo_info["opcoes_template"]}
        variaveis["enable_thinking"] = False
        base = {"system": pedido.get("system"), "template_variables": variaveis}
        if modelo_eh_mistral(self.modelo) and pedido.get("response_format") is not None:
            base["response_format"] = pedido["response_format"]
        preparo = replace(preparo, prefix="")
        chave = self._assinatura_contagem_texto(
            _mensagens_em_texto(pedido["messages"]), base["system"] or "", preparo, None, variaveis,
            [base.get("response_format"), [[midia.tokens, midia.paginas] for midia in midias]],
        )
        with self._trava_estado:
            cortes = self._cache_cortes_pdf.get(chave)
        prontos = iter(cortes or ())
        escolhidas: list[int] = []
        mensagens: list[dict[str, Any]] = []
        usados = 0
        for mensagem in pedido["messages"]:
            if not isinstance(mensagem["content"], list):
                mensagens.append(mensagem)
                continue
            partes: list[dict[str, Any]] = []
            tem_misto = False
            for parte in mensagem["content"]:
                if parte["type"] == "text":
                    partes.append(parte)
                    continue
                midia = parte["media"]
                if midia.tipo != "pdf":
                    partes.append(parte)
                else:
                    if cortes is None:
                        ate_aqui = [*mensagens, {**mensagem, "content": [*partes, parte]}]
                        if all(anterior["role"] != "user" for anterior in ate_aqui):
                            # O formato do Flash recusa conversa sem mensagem do usuário, que aqui só vem depois do PDF.
                            ate_aqui.insert(0, {"role": "user", "content": ""})
                        antes = usados + self._contar_tokens_texto({**base, "messages": ate_aqui}, preparo)
                        quantidade = self._paginas_que_cabem(midia.paginas, antes)
                    else:
                        quantidade = next(prontos)
                    escolhidas.append(quantidade)
                    if midia.textos:
                        tem_misto = True
                        for pedaco in midia.partes_misto(quantidade):
                            if isinstance(pedaco, str):
                                partes.append({"type": "text", "text": pedaco})
                            else:
                                partes.append({"type": "media", "media": pedaco})
                                usados += pedaco.tokens
                    else:
                        midia = midia.com_paginas(quantidade)
                        partes.append({"type": "media", "media": midia})
                    if quantidade < len(midia.paginas):
                        aviso = AVISO_PDF_CORTADO.format(incluidas=quantidade, total=len(midia.paginas))
                        partes.append({"type": "text", "text": aviso})
                    if midia.textos:
                        continue
                usados += midia.tokens
            if tem_misto:
                # Textos vizinhos viram um só, e a mensagem volta a ser texto quando o corte não deixou nenhuma imagem.
                partes = join_parts([parte["text"] if parte["type"] == "text" else parte for parte in partes], "")
            mensagens.append({**mensagem, "content": partes})
        if cortes is None:
            with self._trava_estado:
                self._cache_cortes_pdf[chave] = escolhidas
                while len(self._cache_cortes_pdf) > CACHE_CORTES_PDF_MAX_ENTRADAS:
                    self._cache_cortes_pdf.popitem(last=False)
        return {**pedido, "messages": mensagens}, _midias_das_mensagens(mensagens)

    def _paginas_que_cabem(self, paginas: tuple[int, ...], antes: int) -> int:
        """Diz quantas páginas de um PDF cabem depois do que já está no prompt.

        @param paginas Tokens de cada página; zero numa página em branco de um PDF misto.
        @param antes Tokens que vêm antes do PDF.
        @return Quantidade de páginas inteiras, desde a primeira.
        @throws InvalidRequest `context_exceeded` quando nem a primeira cabe.
        @llmdoc A reserva da resposta (`MAX_OUTPUT`) sai do que sobra antes da fração. Quando sobra menos que ela, a fração vale
                sobre tudo o que sobra, e a recusa normal de contexto decide. Quando só a reserva impede a primeira página,
                ela entra sozinha: um documento de uma página não é recusado por falta de folga.
        """
        numerador, denominador = FRACAO_PDF
        livres = self.capabilities.max_context - antes
        limite = (livres - MAX_OUTPUT if livres > MAX_OUTPUT else livres) * numerador // denominador
        quantidade = soma = 0
        for tokens in paginas:
            soma += tokens
            if soma > limite:
                break
            quantidade += 1
        primeira = next(indice for indice, tokens in enumerate(paginas, start=1) if tokens)
        necessarios = paginas[primeira - 1]
        if quantidade < primeira and necessarios <= livres * numerador // denominador:
            quantidade = primeira
        if quantidade < primeira:
            precisos = antes + necessarios * denominador // numerador + 1
            raise InvalidRequest(
                REFUSAL_CONTEXT_EXCEEDED,
                f"prompt is too long: {precisos} tokens > {self.capabilities.max_context} maximum "
                f"(the first page of the scanned PDF needs {necessarios} tokens and does not fit: {max(0, livres)} of "
                f"the {self.capabilities.max_context} context tokens are left at that point of the conversation)",
                tokens_needed=precisos,
            )
        return quantidade

    def count_tokens(self, request: Request) -> int:
        """Conta os tokens do prompt, somando a estimativa visual das mídias.

        @param request Pedido no formato do contrato.
        @return Número total de tokens do prompt.
        @throws ValueError Se o pedido for malformado; InvalidRequest para mídia que o worker não lê.
        @llmdoc Valida com as mesmas regras de `generate` antes de contar.
        """
        preparo, midias = self._validar_pedido(request)
        request, midias = self._limitar_pdfs(request, preparo, midias)
        return self._contar_tokens_texto(request, preparo) + sum(midia.tokens for midia in midias)

    def check_request(self, request: Request) -> None:
        """Confere validade do pedido, contexto máximo (texto + mídias) e orçamento de saída sem acionar o backend.

        @param request Pedido no formato do contrato.
        @return None quando o pedido cabe no contexto do MI300X.
        @throws ValueError Para pedido malformado; InvalidRequest para contexto excedido ou mídia não lida.
        @llmdoc Chamado pelos tradutores antes de abrir a resposta HTTP/SSE para devolver 400 limpo.
        """
        preparo, midias = self._validar_pedido(request)
        request, midias = self._limitar_pdfs(request, preparo, midias)
        tokens_prompt = (
            self._contar_tokens_texto(request, preparo, popular_cache=True) + sum(midia.tokens for midia in midias)
        )
        limite_saida = output_budget(tokens_prompt, request.get("max_tokens"), self.capabilities)
        raciocinio_aberto = self._raciocinio_aberto(request)
        self._resolver_amostragem_pedido(request, raciocinio_aberto)
        self._resolver_min_p_pedido(request)
        self._campos_opcionais_worker(request, raciocinio_aberto, limite_saida)

    def _resolver_amostragem_pedido(
        self, pedido: dict[str, Any], raciocinio_aberto: bool
    ) -> tuple[float, float, int, float]:
        """Resolve e valida `(temperature, top_p, top_k, presence_penalty)` sem tocar env quando todos já vieram no pedido.

        @param pedido Dicionário do contrato recebido pela rota ou chamador interno.
        @param raciocinio_aberto Modo efetivo (`True` = Thinking; `False` = Non-thinking).
        @return Tupla `(temperature, top_p, top_k, presence_penalty)` validada.
        @throws InvalidRequest Se `presence_penalty` do pedido ou o override de env estiver inválido.
        @llmdoc Só consulta `sampling_defaults` quando algum dos 4 campos foi omitido, impedindo que uma env
                mal configurada derrube pedidos que já informam todos os parâmetros (A2).
        """
        faltam = any(pedido.get(k) is None for k in ("temperature", "top_p", "top_k", "presence_penalty"))
        padroes_modo: dict[str, Any] = {}
        if faltam:
            try:
                padroes_modo = self.sampling_defaults(raciocinio_aberto)
            except ValueError as erro:
                raise InvalidRequest(REFUSAL_INVALID_CONTENT, str(erro)) from erro
        temperatura_ef = float(
            padroes_modo["temperature"] if pedido.get("temperature") is None else pedido["temperature"]
        )
        top_p_ef = float(padroes_modo["top_p"] if pedido.get("top_p") is None else pedido["top_p"])
        top_k_ef = int(padroes_modo["top_k"] if pedido.get("top_k") is None else pedido["top_k"])
        pp_bruto = padroes_modo["presence_penalty"] if pedido.get("presence_penalty") is None else pedido["presence_penalty"]
        try:
            presence_penalty_ef = validar_presence_penalty(pp_bruto)
        except ValueError as erro:
            raise InvalidRequest(REFUSAL_INVALID_CONTENT, str(erro)) from erro
        return temperatura_ef, top_p_ef, top_k_ef, presence_penalty_ef

    def _resolver_min_p_pedido(self, pedido: Request) -> float:
        """Resolve e valida `min_p` do pedido ou o padrão do modelo ativo (`0.02` no Mistral 5; `0.0` em Qwen).

        @param pedido Pedido recebido pela rota ou por um chamador interno.
        @return Float finito validado (`[0.0, 1.0]` no Mistral 5; `[0.0, 1.0)` em Qwen).
        @throws InvalidRequest Se `min_p` estiver fora da faixa suportada pelo modelo ativo ou não for número.
        @llmdoc Não consulta `sampling_defaults`, que falha com `REDLINE_PRESENCE_PENALTY*` inválida: `min_p` não
                depende dela (A7).
        """
        bruto = pedido.get("min_p")
        try:
            return padrao_min_p(self.modelo) if bruto is None else validar_min_p(bruto, modelo=self.modelo)
        except ValueError as erro:
            raise InvalidRequest(REFUSAL_INVALID_CONTENT, str(erro)) from erro

    def _invocar_transporte(self, requisicao: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Aciona o transporte (injetado ou IPC) e normaliza a resposta em iterador de eventos.

        @param requisicao Carga JSON de inferência enviada ao backend MI300X.
        @return Iterador de eventos dicionário.
        @throws ErroMotorMI300 Se o transporte falhar, não responder ou retornar tipo inválido.
        @llmdoc Fail-loud: converte falhas de I/O e protocolos inválidos em `ErroMotorMI300`.
        """
        try:
            if callable(self._transporte):
                bruto = self._transporte(requisicao)
            elif hasattr(self._transporte, "executar"):
                bruto = self._transporte.executar(requisicao)
            else:
                raise ErroMotorMI300("invalid MI300X transport: expected a callable or an object with an executar() method")
        except ErroMotorMI300:
            raise
        except Exception as erro:
            raise ErroMotorMI300(f"communication failure with the MI300X backend: {erro}") from erro

        if bruto is None:
            raise ErroMotorMI300("MI300X backend did not respond (null return)")
        if isinstance(bruto, dict):
            yield bruto
            return
        if isinstance(bruto, (str, bytes)):
            raise ErroMotorMI300("MI300X backend returned raw text instead of structured events")
        try:
            iterador = iter(bruto)
        except TypeError as erro:
            raise ErroMotorMI300(f"MI300X backend returned a non-iterable object: {type(bruto).__name__}") from erro

        recebeu = False
        try:
            for item in iterador:
                if not isinstance(item, dict):
                    raise ErroMotorMI300(f"MI300X backend event outside the contract: {type(item).__name__}")
                recebeu = True
                yield item
        except ErroMotorMI300:
            raise
        except Exception as erro:
            raise ErroMotorMI300(f"failure while streaming from the MI300X backend: {erro}") from erro
        finally:
            fechar = getattr(iterador, "close", None)
            if fechar is not None:
                fechar()
        if not recebeu:
            raise ErroMotorMI300("MI300X backend ended the stream without emitting events")

    def generate(self, request: Request) -> Iterator[Event]:
        """Executa geração em streaming no motor MI300X emitindo texto, raciocínio, chamadas e uso.

        @param request Pedido no formato do contrato `Engine`.
        @return Iterador de eventos com texto, raciocínio, chamadas de ferramenta e evento `end` trazendo
                `input_tokens`, `output_tokens`, `ttft_ms`, `tok_s`, `usage` e `metrics`.
        @throws ErroMotorMI300 Em qualquer falha do backend (sem fallback silencioso).
        @llmdoc Recusas de contexto/saída (`InvalidRequest`) saem como evento `error` com `invalid_request=True`
                sem contaminar o estado do motor; falhas de backend põem o motor em `error` e levantam `ErroMotorMI300`.
                A requisição ao worker e os eventos que ele devolve seguem o protocolo NDJSON dele, em português.
        """
        try:
            preparo, midias = self._validar_pedido(request)
            request, midias = self._limitar_pdfs(request, preparo, midias)
            tokens_estimados = (
                self._contar_tokens_texto(request, preparo, consumir=True) + sum(midia.tokens for midia in midias)
            )
            limite_saida = output_budget(tokens_estimados, request.get("max_tokens"), self.capabilities)
        except InvalidRequest as recusa:
            yield recusa.event()
            return
        except ValueError as erro:
            yield {"type": "error", "message": str(erro), "invalid_request": True, "refusal": REFUSAL_ENGINE}
            return

        raciocinio_aberto = self._raciocinio_aberto(request)
        id_req = str(request.get("id") or "req_mi300")
        try:
            temperatura_ef, top_p_ef, top_k_ef, presence_penalty_ef = self._resolver_amostragem_pedido(
                request, raciocinio_aberto
            )
            min_p_ef = self._resolver_min_p_pedido(request)
            campos_opcionais = self._campos_opcionais_worker(request, raciocinio_aberto, limite_saida)
        except InvalidRequest as recusa:
            yield recusa.event()
            return
        if "prompt" in request:
            entrada = {"prompt_cru": request["prompt"]}
            if request.get("suffix") is not None:
                entrada["sufixo"] = request["suffix"]
        else:
            entrada = {
                "sistema": request.get("system") or "",
                "mensagens": _mensagens_do_worker(request["messages"], em_partes=bool(midias)),
                "ferramentas": preparo.tools,
                "prefixo_forcado": preparo.prefix,
                "variaveis_template": self._variaveis_efetivas_template(request),
            }
        requisicao_worker = {
            "id": id_req,
            **entrada,
            "max_tokens": limite_saida,
            "temperatura": temperatura_ef,
            "top_p": top_p_ef,
            "top_k": top_k_ef,
            "presence_penalty": presence_penalty_ef,
            "parar": list(request.get("stop") or []),
            **campos_opcionais,
        }
        if min_p_ef > 0.0 or request.get("min_p") is not None:
            requisicao_worker["min_p"] = min_p_ef
        if midias:
            requisicao_worker["midias"] = _midias_para_worker(midias)

        def _fluxo_bruto() -> Iterator[Event]:
            t_inicio = self._relogio()
            t_primeiro_token: float | None = None
            tokens_entrada = tokens_estimados
            tokens_reaproveitados = 0
            tokens_saida = 0
            emitiu_inicio = False
            emitiu_fase_gerando = False
            emitiu_fim = False
            motivo_final = "end_turn"
            metricas_backend: dict[str, Any] = {}

            chave_req = self._registrar_inicio_requisicao(id_req, tokens_entrada)
            erro_fatal: str | None = None

            try:
                for bruto in self._invocar_transporte(requisicao_worker):
                    if "cache_radix" in bruto:
                        self._atualizar_requisicao(chave_req, cache_radix=bruto["cache_radix"])

                    tipo = bruto.get("tipo")
                    if tipo == "preparando":
                        # Sinal de vida enquanto o worker converte um PDF ou vídeo: só renova o prazo de leitura.
                        continue
                    if tipo == "erro":
                        if bruto.get("pedido_invalido") is True:
                            mensagem_recusa = str(bruto.get("mensagem") or "")
                            recusa_worker = RECUSAS_WORKER.get(bruto.get("recusa"))
                            if recusa_worker is None:
                                msg_min = mensagem_recusa.lower()
                                if any(
                                    termo in msg_min
                                    for termo in (
                                        "context",
                                        "contexto",
                                        "token limit",
                                        "limite de token",
                                        "max_tokens",
                                        "too long",
                                        "prompt exceeds",
                                    )
                                ):
                                    recusa_worker = REFUSAL_CONTEXT_EXCEEDED
                                else:
                                    recusa_worker = REFUSAL_INVALID_CONTENT
                            evento_recusa = {"type": "error", "message": mensagem_recusa, "invalid_request": True,
                                             "refusal": recusa_worker}
                            if bruto.get("tokens_necessarios") is not None:
                                evento_recusa["tokens_needed"] = bruto["tokens_necessarios"]
                            yield evento_recusa
                            return
                        mensagem_erro = str(bruto.get("mensagem") or "unknown error in the MI300X backend")
                        raise ErroMotorMI300(mensagem_erro)

                    if tipo == "inicio":
                        tokens_entrada = _inteiro_evento(
                            bruto.get("tokens_entrada", tokens_entrada), "tokens_entrada"
                        )
                        tokens_reaproveitados = _inteiro_evento(
                            bruto.get("tokens_reaproveitados", 0), "tokens_reaproveitados"
                        )
                        emitiu_inicio = True
                        self._atualizar_requisicao(
                            chave_req,
                            contexto_usado=tokens_reaproveitados,
                            info={
                                "id": id_req,
                                "tokens": tokens_entrada,
                                "progress": 0.0,
                                "base": tokens_reaproveitados,
                                "consumed": tokens_reaproveitados,
                                "output_tokens": 0,
                            },
                        )
                        yield {
                            "type": "start",
                            "id": str(bruto.get("id") or id_req),
                            "prompt_tokens": tokens_entrada,
                            "input_tokens": tokens_entrada,
                            "reused_tokens": tokens_reaproveitados,
                        }
                        continue

                    if not emitiu_inicio:
                        emitiu_inicio = True
                        yield {
                            "type": "start",
                            "id": id_req,
                            "prompt_tokens": tokens_entrada,
                            "input_tokens": tokens_entrada,
                            "reused_tokens": tokens_reaproveitados,
                        }

                    if tipo == "fase":
                        fase = str(bruto.get("fase") or "lendo")
                        if bruto.get("tokens_reaproveitados") is not None:
                            tokens_reaproveitados = max(
                                tokens_reaproveitados,
                                _inteiro_evento(bruto["tokens_reaproveitados"], "tokens_reaproveitados"),
                            )
                        if fase == "gerando":
                            if t_primeiro_token is None:
                                t_primeiro_token = self._relogio()
                            info_geracao = {"consumed": tokens_entrada, "base": tokens_reaproveitados, "progress": 1.0}
                            saida_ev = 0
                            if bruto.get("tokens_saida") is not None:
                                saida_ev = max(tokens_saida, _inteiro_evento(bruto["tokens_saida"], "tokens_saida"))
                                info_geracao["output_tokens"] = saida_ev
                            self._atualizar_requisicao(
                                chave_req,
                                fase="generating",
                                contexto_usado=tokens_entrada + saida_ev,
                                info=info_geracao,
                            )
                            # O worker repete esta fase durante uma chamada de ferramenta longa, só para o painel.
                            if not emitiu_fase_gerando:
                                emitiu_fase_gerando = True
                                yield {"type": "phase", "phase": "generating"}
                        else:
                            progresso = _numero_evento(bruto.get("progresso", 0.0), "progresso")
                            base_ev = (
                                _inteiro_evento(bruto["base"], "base")
                                if "base" in bruto and bruto["base"] is not None
                                else tokens_reaproveitados
                            )
                            if "consumidos" in bruto and bruto["consumidos"] is not None:
                                consumidos_ev = _inteiro_evento(bruto["consumidos"], "consumidos")
                            else:
                                consumidos_ev = base_ev + int(
                                    round(max(0.0, min(1.0, progresso)) * max(0, tokens_entrada - base_ev))
                                )
                            self._atualizar_requisicao(
                                chave_req,
                                fase="reading",
                                contexto_usado=consumidos_ev,
                                info={"progress": progresso, "consumed": consumidos_ev, "base": base_ev},
                            )
                            yield {"type": "phase", "phase": "reading", "progress": progresso}
                        continue

                    if tipo in ("raciocinio", "texto", "chamada", "logprobs"):
                        if not emitiu_fase_gerando:
                            emitiu_fase_gerando = True
                            self._atualizar_requisicao(chave_req, fase="generating", contexto_usado=tokens_entrada)
                            yield {"type": "phase", "phase": "generating"}
                        if t_primeiro_token is None:
                            t_primeiro_token = self._relogio()
                        if tipo == "raciocinio":
                            delta = str(bruto.get("delta") or "")
                            if delta:
                                tokens_saida += _inteiro_evento(bruto.get("tokens", 1), "tokens")
                                self._atualizar_requisicao(
                                    chave_req,
                                    contexto_usado=tokens_entrada + tokens_saida,
                                    info={"output_tokens": tokens_saida},
                                )
                                yield {"type": "thinking", "delta": delta}
                        elif tipo == "texto":
                            delta = str(bruto.get("delta") or "")
                            if delta:
                                tokens_saida += _inteiro_evento(bruto.get("tokens", 1), "tokens")
                                self._atualizar_requisicao(
                                    chave_req,
                                    contexto_usado=tokens_entrada + tokens_saida,
                                    info={"output_tokens": tokens_saida},
                                )
                                yield {"type": "text", "delta": delta}
                        elif tipo == "logprobs":
                            # Não soma tokens de saída: os mesmos tokens vêm depois, no evento que eles produzem.
                            yield {"type": "logprobs", "tokens": _tokens_logprobs(bruto)}
                        else:
                            tokens_saida += _inteiro_evento(bruto.get("tokens", 1), "tokens")
                            # Sem `id`: o worker numera as chamadas a partir de zero em cada resposta (`call_0`), e
                            # um id não pode se repetir na conversa. O servidor cria um.
                            yield {
                                "type": "tool_call",
                                "name": str(bruto.get("nome") or ""),
                                "arguments": _objeto_evento(bruto.get("argumentos"), "argumentos"),
                            }
                        continue

                    if tipo == "fim":
                        emitiu_fim = True
                        motivo_final = _motivo_fim(bruto)
                        if "tokens_entrada" in bruto:
                            tokens_entrada = _inteiro_evento(bruto["tokens_entrada"], "tokens_entrada")
                        if "tokens_saida" in bruto:
                            tokens_saida = _inteiro_evento(bruto["tokens_saida"], "tokens_saida")
                        # O valor do fim é o efetivo; os anteriores podem ser estimativa.
                        if bruto.get("tokens_reaproveitados") is not None:
                            tokens_reaproveitados = _inteiro_evento(
                                bruto["tokens_reaproveitados"], "tokens_reaproveitados"
                            )
                        metricas_backend = _objeto_evento(bruto.get("metricas"), "metricas")
                        for chave_m in (
                            "ttft_ms",
                            "tok_s",
                            "decode_tok_s",
                            "prefill_tok_s",
                            "duracao_ms",
                            "tempo_por_token_ms",
                            "mtp_aceitacao",
                        ):
                            if chave_m in bruto and bruto[chave_m] is not None and chave_m not in metricas_backend:
                                metricas_backend[chave_m] = bruto[chave_m]
                        break

                    raise ErroMotorMI300(f"unknown event type from the MI300X backend: {tipo!r}")

                if not emitiu_fim:
                    raise ErroMotorMI300("MI300X backend ended generation without a 'fim' event")

                t_fim = self._relogio()
                duracao_s = max(t_fim - t_inicio, 1e-6)
                ttft_s = max((t_primeiro_token - t_inicio) if t_primeiro_token is not None else duracao_s, 1e-6)
                decode_s = max((t_fim - t_primeiro_token) if t_primeiro_token is not None else duracao_s, 1e-6)

                ttft_ms = _numero_evento(metricas_backend.get("ttft_ms", round(ttft_s * 1000.0, 3)), "ttft_ms")
                decode_tok_s = _numero_evento(
                    metricas_backend.get(
                        "decode_tok_s",
                        metricas_backend.get("tok_s", round(tokens_saida / decode_s, 3) if tokens_saida > 0 else 0.0),
                    ),
                    "decode_tok_s",
                )
                novos_prompt = max(1, tokens_entrada - tokens_reaproveitados)
                prefill_tok_s = _numero_evento(
                    metricas_backend.get("prefill_tok_s", round(novos_prompt / ttft_s, 3)),
                    "prefill_tok_s",
                )
                duracao_ms = _numero_evento(
                    metricas_backend.get("duracao_ms", round(duracao_s * 1000.0, 3)),
                    "duracao_ms",
                )
                tempo_por_token_ms = _numero_evento(
                    metricas_backend.get(
                        "tempo_por_token_ms",
                        round((decode_s * 1000.0) / tokens_saida, 3) if tokens_saida > 0 else 0.0,
                    ),
                    "tempo_por_token_ms",
                )

                metricas_finais: dict[str, Any] = {
                    "prefill_tok_s": prefill_tok_s,
                    "decode_tok_s": decode_tok_s,
                    "ttft_ms": ttft_ms,
                    "time_per_token_ms": tempo_por_token_ms,
                    "mtp_acceptance": metricas_backend.get("mtp_aceitacao"),
                    "engram_misses": metricas_backend.get("engram_faltas"),
                    "engram_wait_ms": metricas_backend.get("engram_espera_ms"),
                    "duration_ms": duracao_ms,
                    "tok_s": decode_tok_s,
                }
                uso = {
                    "input_tokens": tokens_entrada,
                    "output_tokens": tokens_saida,
                    "reused_tokens": tokens_reaproveitados,
                    "ttft_ms": ttft_ms,
                    "tok_s": decode_tok_s,
                }
                evento_fim: dict[str, Any] = {
                    "type": "end",
                    "reason": motivo_final,
                    "input_tokens": tokens_entrada,
                    "output_tokens": tokens_saida,
                    "ttft_ms": ttft_ms,
                    "tok_s": decode_tok_s,
                    "usage": uso,
                    "metrics": metricas_finais,
                    "real_engine": {"reused_tokens": tokens_reaproveitados},
                }
                with self._trava_estado:
                    entrada_vaga = self._requisicoes_ativas.get(chave_req)
                    vaga_req = int(entrada_vaga["vaga"]) if entrada_vaga is not None and "vaga" in entrada_vaga else 0
                    if self._cache_radix is not None:
                        evento_fim["radix_cache"] = _telemetria_em_ingles(self._cache_radix)
                evento_fim["batch"] = {"slot": vaga_req}
                self._finalizar_requisicao(chave_req)
                yield evento_fim
            except ErroMotorMI300 as erro:
                erro_fatal = str(erro)
                raise
            except (TypeError, ValueError, KeyError) as erro:
                erro_motor = ErroMotorMI300(f"malformed payload from the MI300X backend: {erro}")
                erro_fatal = str(erro_motor)
                raise erro_motor from erro
            finally:
                self._finalizar_requisicao(chave_req, erro_fatal=erro_fatal)

        # A68: o motor Mistral 5 consome `prefixo_forcado` em Tekken (`[TOOL_CALLS]`) e emite eventos `chamada`
        # nativos (nunca completa sintaxe ChatML `<tool_call>`). Não semear o prefixo ChatML no interpretador evita
        # vazar `<tool_call>\n<function=...>` caso uma chamada forçada seja truncada por `max_tokens`.
        # Ele também entrega o raciocínio em eventos próprios: sem `raciocinio`, o `texto` já é a resposta, e procurar
        # `</think>` nele a devolveria inteira como raciocínio.
        eh_mistral = modelo_eh_mistral(self.modelo)
        if eh_mistral:
            preparo = replace(preparo, prefix="")
        yield from _envolver_raciocinio_e_ferramentas(_fluxo_bruto(), preparo, raciocinio_aberto and not eh_mistral)


def _envolver_raciocinio_e_ferramentas(
    eventos: Iterator[dict[str, Any]],
    preparo: PreparedTools,
    raciocinio_aberto: bool,
) -> Iterator[dict[str, Any]]:
    """Envolve eventos do motor MI300X preservando `thinking` explícito e separando `<think>`/`<tool_call>`.

    @param eventos Iterador de eventos emitido pelo fluxo bruto do `MotorMI300`.
    @param preparo Ferramentas validadas do pedido.
    @param raciocinio_aberto Verdadeiro quando o prompt abriu `<think>` e o motor devolve o raciocínio dentro do texto.
    @return Iterador de eventos pronto para os tradutores OpenAI e Anthropic.
    @llmdoc Se o backend já entregar o raciocínio separado, os eventos `text` seguintes não
            passam por `ThinkingSplitter` (evitando classificá-los como raciocínio); caso contrário, usa
            exatamente `llm_http_server.tools.parse_events`. Sem ferramentas no pedido, uma chamada nativa do
            Mistral volta como texto: o cliente não ofereceu função nenhuma. Os eventos `logprobs` passam direto, e o
            texto que a separação segura só sai depois deles, como o contrato pede.
    """

    def _separar_condicional() -> Iterator[dict[str, Any]]:
        separador = ThinkingSplitter() if raciocinio_aberto else None
        raciocinio_ja_separado = False
        try:
            for evento in eventos:
                tipo = evento.get("type")
                if tipo == "thinking":
                    raciocinio_ja_separado = True
                    separador = None
                    yield evento
                elif tipo == "text" and separador is not None and not raciocinio_ja_separado:
                    yield from separador.feed(evento["delta"])
                elif tipo in ("tool_call", "end") and separador is not None and not raciocinio_ja_separado:
                    yield from separador.finish()
                    yield evento
                else:
                    yield evento
        finally:
            fechar = getattr(eventos, "close", None)
            if fechar is not None:
                fechar()

    if preparo.tools:
        yield from parse_events(_separar_condicional(), preparo, open_thinking=False)
        return
    with closing(_separar_condicional()) as fluxo:
        for evento in fluxo:
            if evento["type"] == "tool_call":
                argumentos = json.dumps(evento["arguments"], ensure_ascii=False)
                yield {"type": "text", "delta": f"{evento['name']}({argumentos})"}
            elif evento["type"] == "end" and evento["reason"] == "tool_call":
                yield dict(evento, reason="end_turn")
            else:
                yield evento
