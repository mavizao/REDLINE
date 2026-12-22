"""Adaptador do motor nativo MI300X (gfx942 Linux) para o servidor HTTP do projeto.

Responsabilidades:
- Implementar `MotorMI300(Motor)` para comunicar o servidor HTTP com o motor nativo MI300X
  (`runtime/forward_composto_mi300.py`), via worker IPC (socket Unix, TCP, HTTP local ou subprocesso NDJSON)
  configurável por `config_mi300` ou pelas variáveis de ambiente `MK_MI300_CONFIG` e `MK_MI300_ENDPOINT`.
- Suportar `gerar(...)` e `gerar_streaming(...)` no contrato de eventos do servidor, compatíveis com os
  tradutores OpenAI e Anthropic SSE em `redline.server/tradutores/`, emitindo eventos de início, fase,
  raciocínio, texto, chamada de ferramenta e fim com métricas e uso (`tokens_entrada`, `tokens_saida`,
  `ttft_ms`, `tok_s`).
- Expor `info_modelo()` e `estado()` com os identificadores reais do modelo (`Qwen3.8-Flash-Next` ou
  `Qwen4-35B-A3B`, nunca `redline`), precisão `FP8 E4M3FNUZ` (normal) / `BF16` (cabeça/embed), alvo `gfx942`,
  `vram_gb: 192`, `contexto_maximo` e métricas de cache Radix HBM3+RAM quando disponíveis.
- Falhar de forma explícita (fail-loud) quando `config_mi300` estiver ausente/inválido ou o backend não
  responder, sem jamais recorrer a fallback silencioso para simulado ou saída sintética.
- Permitir injeção de `transporte` (callable ou objeto) para testes unitários determinísticos em CPU sem GPU.

@package redline.server.backend
@llmdoc Adaptador `MotorMI300` (subclasse completa de `Motor`) para MI300X `gfx942` Linux, com validação
        fail-loud de configuração, transporte IPC injetável, separação de raciocínio/ferramentas e
        telemetria de cache Radix HBM3+RAM. Não importa Torch/HIP nem usa SHA-256/selos como portão.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import math
import os
import re
import selectors
import socket
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from .base import (
    CHAVES_METRICAS,
    LIMITE_MIDIA_ITEM_BYTES,
    LIMITE_MIDIA_TOTAL_BYTES,
    MARCADOR_IMAGEM,
    MARCADOR_VIDEO,
    MIN_P_PADRAO_MISTRAL5,
    MIMES_IMAGEM_ACEITOS,
    MIMES_PDF_ACEITOS,
    MIMES_VIDEO_ACEITOS,
    MOTIVOS_FIM,
    PAPEIS,
    RECUSA_CONTEUDO_INVALIDO,
    RECUSA_CONTEXTO_EXCEDIDO,
    RECUSA_MOTOR,
    TIPOS_MIDIA_ACEITOS,
    Motor,
    PedidoInvalido,
    modelo_eh_mistral,
    orcamento_saida,
    padroes_amostragem_modo,
    validar_min_p,
    validar_presence_penalty,
)
from .tools import PreparoFerramentas, interpretar_eventos, preparar_ferramentas, validar_historico

ALVO_PADRAO_MI300 = "gfx942"
ARQUITETURA_MI300 = "CDNA3 MI300X"
VRAM_GB_MI300 = 192
PRECISAO_NORMAL_MI300 = "FP8 E4M3FNUZ"
PRECISAO_CABECA_EMBED_MI300 = "BF16"
CONTEXTO_MAX_MI300_PADRAO = 131072
MODULO_FORWARD_MI300 = "runtime/forward_composto_mi300.py"
ENV_CONFIG_MI300 = "MK_MI300_CONFIG"
ENV_ENDPOINT_MI300 = "MK_MI300_ENDPOINT"
PRAZO_TRANSPORTE_PADRAO_S = 120.0
CARACTERES_ASCII_POR_TOKEN_ESTIMADO = 2.5
CARACTERES_POR_TOKEN_ESTIMADO = CARACTERES_ASCII_POR_TOKEN_ESTIMADO
LIMITE_STDERR_BYTES = 64 * 1024
CACHE_SONDA_TCP_S = 2.0
CACHE_MIDIAS_TTL_S = 5.0
CACHE_MIDIAS_MAX_ENTRADAS = 8
TOKENS_IMAGEM_FALLBACK = 256
TOKENS_VIDEO_MINIMO = 2048
TOKENS_PDF_POR_PAGINA = 2880
MAX_PAGINAS_PDF_VISUAL = 16
MAX_DIMENSAO_SAIDA_MIDIA = 2048
MIN_PIXELS_SMART_RESIZE = 65_536
MAX_PIXELS_SMART_RESIZE = 16_777_216
FATOR_SMART_RESIZE = 32
_RE_MARCADORES_VISAO = re.compile(f"{re.escape(MARCADOR_IMAGEM)}|{re.escape(MARCADOR_VIDEO)}")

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
        "suporta_multimodal": True,
        "precisao": None,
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
        "suporta_multimodal": True,
        "precisao": None,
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
        "suporta_multimodal": False,
        "precisao": "MXFP4",
        "alvo_padrao": "gfx950",
        "arquitetura_padrao": "CDNA4 MI350X",
        "vram_gb_padrao": 288,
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
    config_mi300: dict[str, Any] | str | os.PathLike[str] | None = None,
    endpoint: str | None = None,
    exigir_transporte: bool = True,
) -> dict[str, Any]:
    """Carrega e valida a configuração do motor MI300X a partir de dict, JSON ou ambiente.

    @param config_mi300 Dicionário já carregado, caminho de arquivo JSON, ou None (lê `MK_MI300_CONFIG`).
    @param endpoint Endpoint IPC explícito (`unix://...`, `tcp://...`, `http://...`), ou None (lê `MK_MI300_ENDPOINT`).
    @param exigir_transporte Quando True (sem transporte injetado), exige `endpoint`, `socket_unix` ou `comando_worker`.
    @return Dicionário de configuração normalizado e validado.
    @throws ErroConfiguracaoMI300 Se a configuração estiver ausente, ilegível, malformada ou sem backend válido.
    @llmdoc Fail-loud: nunca recorre a configuração simulada quando `config_mi300` e as variáveis de ambiente
            estão ausentes ou inválidas.
    """
    origem_env_config = os.environ.get(ENV_CONFIG_MI300, "").strip()
    origem_env_endpoint = os.environ.get(ENV_ENDPOINT_MI300, "").strip()
    endpoint_efetivo = (endpoint or "").strip() or origem_env_endpoint

    dados: dict[str, Any]
    if isinstance(config_mi300, dict):
        if not config_mi300:
            raise ErroConfiguracaoMI300("config_mi300 cannot be an empty dictionary")
        dados = dict(config_mi300)
    elif isinstance(config_mi300, (str, os.PathLike)):
        caminho = Path(config_mi300)
        if not str(caminho).strip() or not caminho.is_file():
            raise ErroConfiguracaoMI300(f"config_mi300 file not found: {caminho}")
        try:
            bruto = json.loads(caminho.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as erro:
            raise ErroConfiguracaoMI300(f"failed to read config_mi300 ({caminho}): {erro}") from erro
        if not isinstance(bruto, dict) or not bruto:
            raise ErroConfiguracaoMI300(f"config_mi300 must be a non-empty JSON object: {caminho}")
        dados = dict(bruto)
    elif config_mi300 is None:
        if origem_env_config:
            return carregar_configuracao_mi300(
                Path(origem_env_config), endpoint=endpoint_efetivo, exigir_transporte=exigir_transporte
            )
        if endpoint_efetivo:
            dados = {"modelo": "Qwen3.8-Flash-Next", "endpoint": endpoint_efetivo}
        else:
            raise ErroConfiguracaoMI300(
                f"MI300X configuration missing: provide config_mi300, {ENV_CONFIG_MI300} or {ENV_ENDPOINT_MI300}"
            )
    else:
        raise ErroConfiguracaoMI300(
            f"config_mi300 must be a dict or a JSON file path, got: {type(config_mi300).__name__}"
        )

    info_modelo = normalizar_modelo_mi300(dados.get("modelo"))
    contexto_bruto = dados.get("contexto_maximo", dados.get("contexto_max", info_modelo["contexto_maximo"]))
    if isinstance(contexto_bruto, bool) or not isinstance(contexto_bruto, int) or contexto_bruto < 1:
        raise ErroConfiguracaoMI300(f"invalid contexto_maximo in the MI300X configuration: {contexto_bruto!r}")

    vagas_bruto = dados.get("vagas", dados.get("capacidade", 1))
    if isinstance(vagas_bruto, bool) or not isinstance(vagas_bruto, int) or vagas_bruto < 1:
        raise ErroConfiguracaoMI300(f"invalid vagas/capacidade in the MI300X configuration: {vagas_bruto!r}")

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

    endpoint_cfg = str(dados.get("endpoint") or "").strip()
    socket_unix = str(dados.get("socket_unix") or "").strip()
    comando_worker = dados.get("comando_worker")
    if not endpoint_cfg and socket_unix:
        endpoint_cfg = f"unix://{socket_unix}"
    if not endpoint_cfg and endpoint_efetivo:
        endpoint_cfg = endpoint_efetivo

    if comando_worker is not None:
        if (
            not isinstance(comando_worker, list)
            or not comando_worker
            or not all(isinstance(arg, str) and arg for arg in comando_worker)
        ):
            raise ErroConfiguracaoMI300("comando_worker must be a non-empty list of strings")

    if exigir_transporte and not endpoint_cfg and not comando_worker:
        raise ErroConfiguracaoMI300(
            "MI300X configuration without a configurable backend: provide 'endpoint', 'socket_unix', "
            f"'comando_worker' or {ENV_ENDPOINT_MI300}"
        )

    prazo_s = dados.get("prazo_s", PRAZO_TRANSPORTE_PADRAO_S)
    if isinstance(prazo_s, bool) or not isinstance(prazo_s, (int, float)) or prazo_s <= 0:
        raise ErroConfiguracaoMI300(f"invalid prazo_s in the MI300X configuration: {prazo_s!r}")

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
        "endpoint": endpoint_cfg or None,
        "comando_worker": list(comando_worker) if comando_worker else None,
        "motor_nativo": str(dados.get("motor_nativo") or MODULO_FORWARD_MI300),
        "prazo_s": float(prazo_s),
        "raciocinio_padrao": bool(dados.get("raciocinio_padrao", False)),
        "cache_radix": dict(cache_radix) if isinstance(cache_radix, dict) else None,
        "caminho_tokenizador": caminho_tokenizador,
    }


def _serializar_prompt_mi300(
    mensagens: list[dict[str, Any]],
    sistema: str = "",
    ferramentas: list[Any] | None = None,
    prefixo: str = "",
) -> str:
    """Serializa o prompt do contrato em texto determinístico para estimativa de tokens.

    @param mensagens Lista de mensagens validadas do contrato.
    @param sistema Texto de sistema opcional.
    @param ferramentas Lista de ferramentas do contrato ou None.
    @param prefixo Prefixo forçado de chamada de ferramenta, se houver.
    @return Texto serializado contendo papéis, sistema, ferramentas e prefixo forçado.
    @llmdoc Usado quando não há tokenizador do checkpoint injetado; garante consistência entre
            `contar_tokens`, `conferir_pedido` e `gerar_streaming`.
    """
    partes: list[str] = []
    if ferramentas:
        partes.append(
            "<tools>" + "\n".join(json.dumps(item, ensure_ascii=False) for item in ferramentas) + "</tools>\n"
        )
    if sistema:
        partes.append(f"<system>{sistema}\n")
    for mensagem in mensagens:
        chamadas = "".join(
            "<tool_call>"
            + json.dumps({"nome": c["nome"], "argumentos": c["argumentos"]}, ensure_ascii=False)
            + "</tool_call>"
            for c in (mensagem.get("chamadas") or [])
        )
        partes.append(f"<{mensagem['papel']}>{mensagem['conteudo']}{chamadas}\n")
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
    """Envolve um tokenizador `tokenizers.Tokenizer` ou `transformers` no protocolo `.codificar(texto)`.

    @llmdoc Usado apenas quando `caminho_tokenizador` está presente na configuração e a biblioteca está instalada.
    """

    def __init__(self, backend: Any, usa_encode_ids: bool) -> None:
        """Guarda o objeto tokenizador carregado.

        @param backend Instância de `tokenizers.Tokenizer` ou `PreTrainedTokenizerBase`.
        @param usa_encode_ids True para `tokenizers.Tokenizer` (retorna `.ids`), False para `transformers`.
        @return None
        @llmdoc Evita acoplamento direto no caminho principal de `contar_tokens`.
        """
        self._backend = backend
        self._usa_encode_ids = usa_encode_ids

    def codificar(self, texto: str) -> list[int]:
        """Codifica `texto` em IDs de tokens sem adicionar tokens especiais extras.

        @param texto Texto a tokenizar.
        @return Lista de IDs inteiros.
        @llmdoc Interface compatível com `MotorMI300.contar_tokens`.
        """
        if self._usa_encode_ids:
            return list(self._backend.encode(texto, add_special_tokens=False).ids)
        return list(self._backend.encode(texto, add_special_tokens=False))


def _carregar_tokenizador_opcional(caminho: str | os.PathLike[str] | None) -> Any | None:
    """Carrega um tokenizador local quando `caminho_tokenizador` é configurado (fail-loud se inválido).

    @param caminho Caminho para `tokenizer.json` ou diretório de checkpoint, ou None quando não configurado.
    @return Adaptador com `.codificar(texto)`, ou None exclusivamente quando `caminho` não foi informado.
    @throws ErroConfiguracaoMI300 Se `caminho` foi informado mas não existe ou não pôde ser carregado.
    @llmdoc Fail-loud para configuração explícita: só cai em `_estimar_tokens_texto` quando `caminho` é omitido.
    """
    if not caminho:
        return None
    alvo = Path(caminho)
    if not alvo.exists():
        raise ErroConfiguracaoMI300(f"configured caminho_tokenizador does not exist: {alvo}")
    erros: list[str] = []
    arquivo_tekken = alvo / "tekken.json" if alvo.is_dir() else alvo
    if arquivo_tekken.is_file() and arquivo_tekken.name == "tekken.json":
        try:
            from redline.engine.tekken_tokenizer import TokenizadorTekkenV15

            tok_tekken = TokenizadorTekkenV15(arquivo_tekken)
            return _AdaptadorTokenizadorHF(tok_tekken, usa_encode_ids=False)
        except Exception as exc:
            erros.append(f"tekken: {exc}")
    arquivo_json = alvo / "tokenizer.json" if alvo.is_dir() else alvo
    if arquivo_json.is_file() and arquivo_json.suffix == ".json" and arquivo_json.name != "tekken.json":
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            return _AdaptadorTokenizadorHF(Tokenizer.from_file(str(arquivo_json)), usa_encode_ids=True)
        except Exception as exc:
            erros.append(f"tokenizers: {exc}")
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        pasta = alvo if alvo.is_dir() else alvo.parent
        tok = AutoTokenizer.from_pretrained(str(pasta), local_files_only=True)
        return _AdaptadorTokenizadorHF(tok, usa_encode_ids=False)
    except Exception as exc:
        erros.append(f"transformers: {exc}")
    raise ErroConfiguracaoMI300(
        f"Failed to load caminho_tokenizador={alvo} ({'; '.join(erros)})"
    )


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


def _drenar_stderr(fluxo: Any, limite_bytes: int = LIMITE_STDERR_BYTES) -> tuple[threading.Thread, bytearray]:
    """Drena `proc.stderr` em thread daemon mantendo no máximo `limite_bytes` em memória.

    @param fluxo Pipe binário `proc.stderr` do subprocesso.
    @param limite_bytes Teto de bytes retidos no buffer de diagnóstico (padrão 64 KB).
    @return Tupla `(thread_daemon, buffer_bytes)`.
    @llmdoc Evita deadlock do pipe stderr quando o worker escreve logs extensos antes ou durante o streaming.
    """
    buffer = bytearray()

    def _consumir() -> None:
        try:
            while True:
                pedaco = fluxo.read(4096)
                if not pedaco:
                    break
                espaco = limite_bytes - len(buffer)
                if espaco > 0:
                    buffer.extend(pedaco[:espaco])
        except OSError:
            pass
        finally:
            try:
                fluxo.close()
            except OSError:
                pass

    t = threading.Thread(target=_consumir, name="mi300-drenar-stderr", daemon=True)
    t.start()
    return t, buffer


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
# (`info_modelo()`/`estado()`, como `radix_cache`). Chave fora do mapa (já em inglês) passa igual.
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
    """Transporte IPC real para o worker MI300X via socket Unix, TCP, HTTP ou subprocesso NDJSON.

    @llmdoc Cada chamada `executar(requisicao)` envia um JSON de requisição e lê eventos NDJSON em streaming.
            Qualquer falha de conexão, timeout ou JSON inválido levanta `ErroMotorMI300` (fail-loud).
    """

    def __init__(
        self,
        endpoint: str | None = None,
        comando_worker: list[str] | None = None,
        prazo_s: float = PRAZO_TRANSPORTE_PADRAO_S,
    ) -> None:
        """Configura o transporte IPC sem abrir conexão imediata.

        @param endpoint URI `unix:///caminho.sock`, `tcp://host:porta` ou `http(s)://host:porta/rota`.
        @param comando_worker Lista de argumentos para lançar um worker IPC sob demanda via stdin/stdout.
        @param prazo_s Tempo limite de conexão/leitura em segundos.
        @return None
        @throws ErroConfiguracaoMI300 Se nem `endpoint` nem `comando_worker` forem fornecidos.
        @llmdoc Conexões só são abertas durante a inferência; nunca executa comandos em GPU na inicialização.
        """
        if not endpoint and not comando_worker:
            raise ErroConfiguracaoMI300("TransporteIPCWorkerMI300 requires endpoint or comando_worker")
        self.endpoint = endpoint
        self.comando_worker = list(comando_worker) if comando_worker else None
        self.prazo_s = float(prazo_s)

    def executar(self, requisicao: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Envia uma requisição ao worker MI300X e produz os eventos devolvidos em streaming.

        @param requisicao Dicionário JSON da requisição para o backend MI300X.
        @return Iterador de eventos dicionário emitidos pelo worker.
        @throws ErroMotorMI300 Se o backend não responder, falhar na conexão ou emitir saída inválida.
        @llmdoc Seleciona o protocolo conforme o esquema do endpoint ou o `comando_worker` configurado.
        """
        if self.endpoint:
            esquema = urlsplit(self.endpoint).scheme.lower()
            if esquema == "unix":
                yield from self._executar_socket_unix(requisicao)
                return
            if esquema == "tcp":
                yield from self._executar_socket_tcp(requisicao)
                return
            if esquema in ("http", "https"):
                yield from self._executar_http(requisicao)
                return
            raise ErroMotorMI300(f"unsupported MI300X endpoint scheme: {self.endpoint!r}")
        yield from self._executar_subprocesso(requisicao)

    def _decodificar_linha_ndjson(self, linha: str, origem: str) -> dict[str, Any]:
        """Decodifica uma única linha NDJSON não vazia validando que é um objeto JSON.

        @param linha Texto da linha já sem espaços laterais.
        @param origem Rótulo da origem para mensagens de erro.
        @return Dicionário JSON validado.
        @throws ErroMotorMI300 Se o JSON for malformado ou não for um objeto.
        @llmdoc Compartilhado entre leitura de fluxo bloqueante e leitura POSIX com `selectors`.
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

    def _executar_socket_unix(self, requisicao: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Executa a troca NDJSON sobre um socket Unix local (`unix:///caminho.sock`).

        @param requisicao Dicionário de requisição.
        @return Iterador de eventos do worker.
        @throws ErroMotorMI300 Em falha de conexão, timeout ou erro de leitura.
        @llmdoc Fecha o lado de escrita após enviar a linha JSON para sinalizar fim do pedido.
        """
        caminho_sock = self.endpoint[len("unix://"):] if self.endpoint else ""
        if not caminho_sock:
            raise ErroMotorMI300("unix:// endpoint without a socket path")
        if not hasattr(socket, "AF_UNIX"):
            raise ErroMotorMI300("Unix socket unavailable on this platform")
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

    def _executar_socket_tcp(self, requisicao: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Executa a troca NDJSON sobre um socket TCP (`tcp://host:porta`).

        @param requisicao Dicionário de requisição.
        @return Iterador de eventos do worker.
        @throws ErroMotorMI300 Em falha de conexão, porta ausente, timeout ou erro de leitura.
        @llmdoc Usa `socket.create_connection` com prazo explícito e leitura por linhas.
        """
        partes = urlsplit(self.endpoint or "")
        if not partes.hostname or not partes.port:
            raise ErroMotorMI300(f"invalid MI300X TCP endpoint (use tcp://host:port): {self.endpoint!r}")
        destino = f"{partes.hostname}:{partes.port}"
        try:
            cliente = socket.create_connection((partes.hostname, partes.port), timeout=self.prazo_s)
        except OSError as erro:
            raise ErroMotorMI300(f"failed to connect to the MI300X worker ({destino}): {erro}") from erro
        try:
            cliente.settimeout(self.prazo_s)
            carga = (json.dumps(requisicao, ensure_ascii=False) + "\n").encode("utf-8")
            cliente.sendall(carga)
            cliente.shutdown(socket.SHUT_WR)
            with cliente.makefile("rb") as leitura:
                yield from self._ler_linhas_ndjson(leitura, destino)
        except ErroMotorMI300:
            raise
        except OSError as erro:
            raise ErroMotorMI300(f"I/O error on the MI300X worker ({destino}): {erro}") from erro
        finally:
            cliente.close()

    def _executar_http(self, requisicao: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Executa POST JSON em um worker HTTP local que devolve NDJSON ou objeto JSON.

        @param requisicao Dicionário de requisição.
        @return Iterador de eventos do worker.
        @throws ErroMotorMI300 Em erro HTTP, falha de rede ou corpo ilegível.
        @llmdoc Aceita resposta NDJSON em streaming ou JSON único/lista quando o worker responde fechado.
        """
        carga = json.dumps(requisicao, ensure_ascii=False).encode("utf-8")
        pedido_http = urllib.request.Request(
            self.endpoint or "",
            data=carga,
            headers={"Content-Type": "application/json; charset=utf-8", "Accept": "application/x-ndjson, application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(pedido_http, timeout=self.prazo_s) as resposta:
                if getattr(resposta, "status", 200) >= 400:
                    raise ErroMotorMI300(f"worker MI300X retornou HTTP {resposta.status}")
                tipo = (resposta.headers.get("Content-Type") or "").lower()
                if "ndjson" in tipo or "event-stream" in tipo:
                    yield from self._ler_linhas_ndjson(resposta, self.endpoint or "http")
                    return
                corpo = resposta.read().decode("utf-8", errors="replace").strip()
                if not corpo:
                    raise ErroMotorMI300(f"MI300X worker ({self.endpoint}) replied with an empty body")
                if "\n" in corpo and not corpo.startswith("["):
                    yield from self._ler_linhas_ndjson(corpo.splitlines(), self.endpoint or "http")
                    return
                try:
                    decodificado = json.loads(corpo)
                except json.JSONDecodeError as erro:
                    raise ErroMotorMI300(f"invalid JSON from the MI300X worker ({self.endpoint}): {erro}") from erro
                if isinstance(decodificado, list):
                    for item in decodificado:
                        if not isinstance(item, dict):
                            raise ErroMotorMI300("MI300X worker returned a non-object item in the event list")
                        yield item
                elif isinstance(decodificado, dict):
                    yield decodificado
                else:
                    raise ErroMotorMI300("worker MI300X devolveu tipo JSON inesperado")
        except ErroMotorMI300:
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as erro:
            raise ErroMotorMI300(f"MI300X backend ({self.endpoint}) did not respond: {erro}") from erro

    def _ler_stdout_subprocesso_posix(self, stdout: Any, origem: str) -> Iterator[dict[str, Any]]:
        """Lê eventos NDJSON de `proc.stdout` usando `selectors.DefaultSelector` respeitando `prazo_s`.

        @param stdout Pipe binário `proc.stdout` do subprocesso.
        @param origem Nome do executável do worker para diagnóstico.
        @return Iterador de eventos dicionário decodificados.
        @throws ErroMotorMI300 Em timeout de leitura ou JSON malformado.
        @llmdoc Usa `os.read` direto no descritor após `select` para evitar bloqueio falso de buffer interno.
        """
        fd = stdout.fileno()
        pendente = bytearray()
        with selectors.DefaultSelector() as seletor:
            seletor.register(fd, selectors.EVENT_READ)
            prazo_leitura = time.monotonic() + self.prazo_s
            while True:
                restante = prazo_leitura - time.monotonic()
                if restante <= 0:
                    raise ErroMotorMI300(
                        f"timeout ({self.prazo_s:.2f}s) waiting for a response from the MI300X worker ({origem})"
                    )
                eventos_io = seletor.select(timeout=restante)
                if not eventos_io:
                    raise ErroMotorMI300(
                        f"timeout ({self.prazo_s:.2f}s) waiting for a response from the MI300X worker ({origem})"
                    )
                bloco = os.read(fd, 4096)
                if not bloco:
                    break
                pendente.extend(bloco)
                while True:
                    pos_nl = pendente.find(b"\n")
                    if pos_nl < 0:
                        break
                    bruto = bytes(pendente[:pos_nl])
                    del pendente[: pos_nl + 1]
                    linha = bruto.decode("utf-8", errors="replace").strip()
                    if not linha:
                        continue
                    prazo_leitura = time.monotonic() + self.prazo_s
                    yield self._decodificar_linha_ndjson(linha, origem)
        if pendente:
            linha_final = bytes(pendente).decode("utf-8", errors="replace").strip()
            if linha_final:
                yield self._decodificar_linha_ndjson(linha_final, origem)

    def _executar_subprocesso(self, requisicao: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Executa o worker MI300X como subprocesso IPC falando NDJSON por stdin/stdout.

        @param requisicao Dicionário de requisição.
        @return Iterador de eventos do worker.
        @throws ErroMotorMI300 Se o processo não iniciar, exceder `prazo_s`, sair com código != 0 ou não responder.
        @llmdoc Nunca usa `shell=True`; drena `stderr` em thread daemon (teto 64 KB) para evitar deadlock e
                lê `stdout` com `selectors.DefaultSelector` respeitando `prazo_s` a cada leitura.
        """
        assert self.comando_worker is not None
        origem = self.comando_worker[0]
        try:
            proc = subprocess.Popen(
                self.comando_worker,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as erro:
            raise ErroMotorMI300(f"failed to start the MI300X worker ({origem}): {erro}") from erro
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        thread_stderr, buffer_stderr = _drenar_stderr(proc.stderr, LIMITE_STDERR_BYTES)
        recebeu = False
        try:
            carga = (json.dumps(requisicao, ensure_ascii=False) + "\n").encode("utf-8")
            proc.stdin.write(carga)
            proc.stdin.close()
            if os.name != "nt":
                for evento in self._ler_stdout_subprocesso_posix(proc.stdout, origem):
                    recebeu = True
                    yield evento
            else:
                for evento in self._ler_linhas_ndjson(proc.stdout, origem):
                    recebeu = True
                    yield evento
            codigo = proc.wait(timeout=self.prazo_s)
            thread_stderr.join(timeout=2.0)
            detalhe = bytes(buffer_stderr).decode("utf-8", errors="replace").strip()
            if codigo != 0:
                raise ErroMotorMI300(f"MI300X worker exited with code {codigo}: {detalhe or 'no stderr'}")
            if not recebeu:
                sufixo = f": {detalhe}" if detalhe else ""
                raise ErroMotorMI300(f"MI300X backend ({origem}) ended without responding{sufixo}")
        except ErroMotorMI300:
            if proc.poll() is None:
                proc.kill()
            raise
        except (OSError, subprocess.SubprocessError) as erro:
            if proc.poll() is None:
                proc.kill()
            raise ErroMotorMI300(f"error communicating with the MI300X worker: {erro}") from erro
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
            try:
                proc.stdout.close()
            except OSError:
                pass
            thread_stderr.join(timeout=2.0)


_MIMES_POR_TIPO_MIDIA: dict[str, tuple[str, ...]] = {
    "imagem": MIMES_IMAGEM_ACEITOS,
    "video": MIMES_VIDEO_ACEITOS,
    "pdf": MIMES_PDF_ACEITOS,
}


def _dimensoes_imagem_bytes(dados: bytes) -> tuple[int, int] | None:
    """Extrai `(largura, altura)` do cabeçalho binário de PNG, GIF, WebP ou JPEG em Python stdlib pura.

    @param dados Bytes decodificados da imagem.
    @return Tupla `(largura, altura)` positiva, ou None quando o cabeçalho é atípico ou incompleto.
    @llmdoc Usado para estimar tokens visuais via `smart_resize` múltiplo de 32 sem depender de PIL.
    """
    n = len(dados)
    if n >= 24 and dados[:8] == b"\x89PNG\r\n\x1a\n" and dados[12:16] == b"IHDR":
        w, h = struct.unpack(">II", dados[16:24])
        return (w, h) if w > 0 and h > 0 else None
    if n >= 10 and dados[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", dados[6:10])
        return (w, h) if w > 0 and h > 0 else None
    if n >= 30 and dados[:4] == b"RIFF" and dados[8:12] == b"WEBP":
        chunk = dados[12:16]
        if chunk == b"VP8 " and dados[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", dados[26:30])
            w, h = w & 0x3FFF, h & 0x3FFF
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8L" and dados[20] == 0x2F:
            bits = struct.unpack("<I", dados[21:25])[0]
            return ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
        if chunk == b"VP8X":
            return (int.from_bytes(dados[24:27], "little") + 1, int.from_bytes(dados[27:30], "little") + 1)
    if n >= 4 and dados[:2] == b"\xff\xd8":
        i = 2
        while i + 1 < n:
            while i < n and dados[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marcador = dados[i]
            i += 1
            if marcador in (0xD8, 0xD9, 0x01) or 0xD0 <= marcador <= 0xD7:
                continue
            if i + 2 > n:
                break
            tam = int.from_bytes(dados[i : i + 2], "big")
            if marcador in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if i + 7 <= n:
                    h, w = struct.unpack(">HH", dados[i + 3 : i + 7])
                    return (w, h) if w > 0 and h > 0 else None
                break
            if tam < 2:
                break
            i += tam
    return None


def _smart_resize_tokens_imagem(largura: int, altura: int) -> int:
    """Estima os tokens visuais LLM de uma imagem usando downscale 2048px + `smart_resize` múltiplo de 32 (Qwen-VL).

    @param largura Largura original em pixels.
    @param altura Altura original em pixels.
    @return Número estimado de tokens visuais `(h_r // 32) * (w_r // 32)` ou fallback conservador `256`.
    @llmdoc Aplica antes do `smart_resize` o mesmo teto de lado máximo `MAX_DIMENSAO_SAIDA_MIDIA = 2048` do worker
            (`visao_qwen_mi300.py`) e depois `redimensionar_inteligente` (`fator=32`, `[65536, 16777216]` pixels).
    """
    if largura <= 0 or altura <= 0 or max(largura, altura) / min(largura, altura) > 200.0:
        return TOKENS_IMAGEM_FALLBACK
    maior_lado = max(largura, altura)
    if maior_lado > MAX_DIMENSAO_SAIDA_MIDIA:
        escala = float(MAX_DIMENSAO_SAIDA_MIDIA) / float(maior_lado)
        largura = max(1, int(round(largura * escala)))
        altura = max(1, int(round(altura * escala)))
    fator = FATOR_SMART_RESIZE
    h_bar = max(fator, round(altura / fator) * fator)
    w_bar = max(fator, round(largura / fator) * fator)
    if h_bar * w_bar > MAX_PIXELS_SMART_RESIZE:
        beta = math.sqrt((altura * largura) / float(MAX_PIXELS_SMART_RESIZE))
        h_bar = max(fator, math.floor(altura / beta / fator) * fator)
        w_bar = max(fator, math.floor(largura / beta / fator) * fator)
    elif h_bar * w_bar < MIN_PIXELS_SMART_RESIZE:
        beta = math.sqrt(float(MIN_PIXELS_SMART_RESIZE) / (altura * largura))
        h_bar = max(fator, math.ceil(altura / beta / fator) * fator)
        w_bar = max(fator, math.ceil(largura / beta / fator) * fator)
    return max(1, (h_bar // fator) * (w_bar // fator))


def _contar_paginas_pdf_bytes(bruto: bytes) -> int:
    """Conta páginas de um PDF visual (inclusive PDF 1.5+ com `/ObjStm`), respeitando `MAX_PAGINAS_PDF_VISUAL`.

    @param bruto Bytes decodificados do arquivo PDF.
    @return Número inteiro de páginas entre `1` e `MAX_PAGINAS_PDF_VISUAL` (`16`, teto real do worker).
    @llmdoc Usa `pypdf.PdfReader` quando disponível para enxergar páginas em `/ObjStm` comprimidos, com fallback
            para regex `/Type\\s*/Page\\b` e mínimo 1.
    """
    paginas = 0
    try:
        import pypdf  # noqa: PLC0415

        leitor = pypdf.PdfReader(io.BytesIO(bruto))
        paginas = len(leitor.pages)
    except Exception:
        paginas = 0
    if paginas <= 0:
        paginas = len(re.findall(rb"/Type\s*/Page\b", bruto))
    return min(MAX_PAGINAS_PDF_VISUAL, max(1, paginas))


def _estimar_tokens_midia_bytes(tipo: str, bruto: bytes) -> int:
    """Estima conservadoramente os tokens visuais de um item de mídia já decodificado em bytes.

    @param tipo Tipo normalizado (`"imagem"`, `"video"` ou `"pdf"`).
    @param bruto Bytes decodificados do payload.
    @return Estimativa inteira positiva de tokens visuais consumidos no contexto do modelo.
    @llmdoc Usa cabeçalho real + downscale 2048px + `smart_resize` para imagens (fallback 256), piso 2048/proporcional
            para vídeo e `2880` tokens/página (A4 2048x1448 -> 64x45, teto `MAX_PAGINAS_PDF_VISUAL = 16`) para PDF visual.
    """
    if tipo == "imagem":
        dims = _dimensoes_imagem_bytes(bruto)
        return _smart_resize_tokens_imagem(dims[0], dims[1]) if dims is not None else TOKENS_IMAGEM_FALLBACK
    if tipo == "video":
        quadros_est = min(32, max(2, math.ceil(len(bruto) / (512 * 1024))))
        return max(TOKENS_VIDEO_MINIMO, quadros_est * 256)
    if tipo == "pdf":
        return _contar_paginas_pdf_bytes(bruto) * TOKENS_PDF_POR_PAGINA
    return TOKENS_IMAGEM_FALLBACK


def _assinatura_b64_compacta(dados_b64: str) -> tuple[int, bytes]:
    """Gera assinatura criptográfica integral (BLAKE2b-16) da string base64 sem reter o payload gigante.

    @param dados_b64 String base64 recebida no item de mídia.
    @return Tupla `(comprimento, blake2b_16_integral)` com 0 bytes de base64 retidos no cache.
    @llmdoc Hasheia integralmente o conteúdo de `dados_b64` em C (sem `id()` e sem amostragem parcial de bordas),
            eliminando qualquer colisão por reuso de endereço `mmap` ou payload adulterado no miolo.
    """
    digest = hashlib.blake2b(dados_b64.encode("utf-8", "surrogateescape"), digest_size=16).digest()
    return (len(dados_b64), digest)


def _validar_alinhamento_marcadores_midias(
    mensagens: list[dict[str, Any]],
    validadas: list[dict[str, Any]],
) -> None:
    """Confere o invariante fail-closed entre marcadores visuais nas mensagens e a lista `midias`.

    @param mensagens Lista de mensagens já validadas do pedido.
    @param validadas Lista normalizada de itens de mídia do pedido.
    @return None quando quantidade e tipos casam exatamente em ordem.
    @throws PedidoInvalido Recusa 400 (`RECUSA_CONTEUDO_INVALIDO`) em qualquer divergência de quantidade ou tipo.
    @llmdoc `imagem` e `pdf` visual correspondem a 1 `MARCADOR_IMAGEM` inicial (expandido em N páginas no worker);
            `video` corresponde a 1 `MARCADOR_VIDEO`. Recusa também marcadores órfãos quando `midias` é vazio.
    """
    marcadores: list[str] = []
    for msg in mensagens:
        conteudo = msg.get("conteudo") if isinstance(msg, dict) else None
        if isinstance(conteudo, str) and "<|vision_start|>" in conteudo:
            marcadores.extend(_RE_MARCADORES_VISAO.findall(conteudo))
    esperados = [MARCADOR_VIDEO if item["tipo"] == "video" else MARCADOR_IMAGEM for item in validadas]
    if len(marcadores) != len(esperados):
        raise PedidoInvalido(
            RECUSA_CONTEUDO_INVALIDO,
            f"media markers in messages ({len(marcadores)}) do not match midias count ({len(esperados)})",
        )
    for idx, (encontrado, esperado) in enumerate(zip(marcadores, esperados)):
        if encontrado != esperado:
            raise PedidoInvalido(
                RECUSA_CONTEUDO_INVALIDO,
                f"media marker at index {idx} does not match midias[{idx}] type ({validadas[idx]['tipo']!r})",
            )


def _validar_midias_pedido(
    midias: Any,
    mensagens: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Valida, normaliza e estima os tokens visuais do campo opcional `midias` em passagem única (fail-closed).

    @param midias Lista de dicts `{tipo, mime, dados_b64, nome?}` ou None.
    @param mensagens Lista opcional de mensagens para conferir alinhamento estrito com `MARCADOR_IMAGEM`/`MARCADOR_VIDEO`.
    @return Tupla `(lista_normalizada, tokens_visuais_estimados)` (vazia e `0` quando `midias` é None/vazia).
    @throws PedidoInvalido Recusa 400 para áudio, tipo/MIME não suportado, base64 inválido, excesso de tamanho
            (24 MiB por item / 42 MiB total) ou desalinhamento entre marcadores e `midias` (`RECUSA_CONTEUDO_INVALIDO`).
    @llmdoc Rejeita áudio explicitamente (`"audio inputs are not supported by this model"`), protege a memória
            do worker IPC antes da serialização e evita decodificações base64 redundantes.
    """
    if midias is None:
        if mensagens is not None:
            _validar_alinhamento_marcadores_midias(mensagens, [])
        return [], 0
    if not isinstance(midias, list):
        raise PedidoInvalido(RECUSA_MOTOR, "midias must be a list of media objects")
    validadas: list[dict[str, Any]] = []
    total_bytes = 0
    tokens_visuais = 0
    limite_item_mib = LIMITE_MIDIA_ITEM_BYTES // (1024 * 1024)
    limite_total_mib = LIMITE_MIDIA_TOTAL_BYTES // (1024 * 1024)
    limite_b64 = ((LIMITE_MIDIA_ITEM_BYTES + 2) // 3) * 4 + 16
    for idx, item in enumerate(midias):
        if not isinstance(item, dict):
            raise PedidoInvalido(RECUSA_MOTOR, f"midias[{idx}] must be an object")
        tipo_bruto = item.get("tipo")
        if isinstance(tipo_bruto, str) and tipo_bruto.strip().lower().startswith("audio"):
            raise PedidoInvalido(RECUSA_MOTOR, "audio inputs are not supported by this model")
        if not isinstance(tipo_bruto, str) or tipo_bruto not in _MIMES_POR_TIPO_MIDIA:
            raise PedidoInvalido(
                RECUSA_MOTOR,
                f"midias[{idx}].tipo must be one of: {', '.join(TIPOS_MIDIA_ACEITOS)}",
            )
        mime_bruto = item.get("mime")
        if not isinstance(mime_bruto, str) or not mime_bruto.strip():
            raise PedidoInvalido(RECUSA_MOTOR, f"midias[{idx}].mime must be a non-empty string")
        mime_norm = mime_bruto.strip().lower()
        if mime_norm == "image/jpg":
            mime_norm = "image/jpeg"
        if mime_norm.startswith("audio/"):
            raise PedidoInvalido(RECUSA_MOTOR, "audio inputs are not supported by this model")
        if mime_norm not in _MIMES_POR_TIPO_MIDIA[tipo_bruto]:
            raise PedidoInvalido(
                RECUSA_MOTOR,
                f"midias[{idx}].mime {mime_bruto!r} is not supported for media type {tipo_bruto!r}",
            )
        dados_b64 = item.get("dados_b64")
        if not isinstance(dados_b64, str) or not dados_b64.strip():
            raise PedidoInvalido(RECUSA_MOTOR, f"midias[{idx}].dados_b64 must be a non-empty base64 string")
        b64_limpo = re.sub(r"\s+", "", dados_b64)
        if len(b64_limpo) > limite_b64:
            raise PedidoInvalido(RECUSA_MOTOR, f"midias[{idx}] exceeds the {limite_item_mib} MiB per-item limit")
        try:
            bruto = base64.b64decode(b64_limpo, validate=True)
        except (binascii.Error, ValueError) as erro:
            raise PedidoInvalido(RECUSA_MOTOR, f"midias[{idx}].dados_b64 is not valid base64: {erro}") from erro
        if not bruto:
            raise PedidoInvalido(RECUSA_MOTOR, f"midias[{idx}].dados_b64 decoded to empty payload")
        if len(bruto) > LIMITE_MIDIA_ITEM_BYTES:
            raise PedidoInvalido(RECUSA_MOTOR, f"midias[{idx}] exceeds the {limite_item_mib} MiB per-item limit")
        total_bytes += len(bruto)
        if total_bytes > LIMITE_MIDIA_TOTAL_BYTES:
            raise PedidoInvalido(
                RECUSA_MOTOR, f"total media payload exceeds the {limite_total_mib} MiB limit"
            )
        nome = item.get("nome")
        if nome is not None and not isinstance(nome, str):
            raise PedidoInvalido(RECUSA_MOTOR, f"midias[{idx}].nome must be a string")
        tokens_visuais += _estimar_tokens_midia_bytes(tipo_bruto, bruto)
        normalizado: dict[str, Any] = {"tipo": tipo_bruto, "mime": mime_norm, "dados_b64": b64_limpo}
        if nome:
            normalizado["nome"] = nome
        validadas.append(normalizado)
    if mensagens is not None:
        _validar_alinhamento_marcadores_midias(mensagens, validadas)
    return validadas, tokens_visuais


class MotorMI300(Motor):
    """Motor de inferência MI300X/MI350X (`gfx942`/`gfx950` Linux) compatível com o contrato HTTP/SSE do servidor.

    @llmdoc Comunica-se com o worker nativo (`worker_daemon.py`) via transporte IPC ou transporte injetado em
            testes. Sempre expõe IDs reais (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`, `Mistral5-Flash-422B`),
            precisão por modelo/silício (`FP8 E4M3FNUZ` / `FP8 E4M3FN` / `MXFP4`) e `BF16` (cabeça/embed),
            capacidades multimodais derivadas da telemetria viva ou do catálogo do modelo ativo (desabilitadas
            em `Mistral5-Flash-422B`) e métricas Radix HBM3+RAM.
    """

    def __init__(
        self,
        config_mi300: dict[str, Any] | str | os.PathLike[str] | None = None,
        *,
        endpoint: str | None = None,
        vagas: int | None = None,
        transporte: Callable[[dict[str, Any]], Any] | Any | None = None,
        tokenizador: Any | None = None,
        relogio: Callable[[], float] = time.monotonic,
    ) -> None:
        """Inicializa o adaptador MI300X com validação fail-loud de configuração.

        @param config_mi300 Dicionário ou caminho JSON de configuração MI300X (ou None para `MK_MI300_CONFIG`).
        @param endpoint Endpoint IPC explícito (opcional; sobrepõe `MK_MI300_ENDPOINT`).
        @param vagas Sobreposição opcional do número de vagas/capacidade (>= 1).
        @param transporte Callable ou objeto com `.executar(requisicao)` para testes CPU sem GPU.
        @param tokenizador Objeto opcional com `.contar_tokens(...)` ou `.codificar(...)`.
        @param relogio Função monotônica em segundos para medir `ttft_ms`, `tok_s` e `duracao_ms`.
        @return None
        @throws ErroConfiguracaoMI300 Se a configuração for ausente, inválida ou proibir o modelo.
        @llmdoc Sem `transporte` injetado, exige backend IPC real configurado; nunca cria fallback simulado.
        """
        cfg = carregar_configuracao_mi300(
            config_mi300=config_mi300,
            endpoint=endpoint,
            exigir_transporte=(transporte is None),
        )
        if vagas is not None:
            if isinstance(vagas, bool) or not isinstance(vagas, int) or vagas < 1:
                raise ErroConfiguracaoMI300(f"invalid vagas for MotorMI300: {vagas!r}")
            cfg["vagas"] = vagas

        self._config = cfg
        self._modelo_info = dict(cfg["modelo_info"])
        self._suporta_multimodal_override: bool | None = None
        self.modelo = cfg["modelo"]
        self.alvo = cfg["alvo"]
        self.arquitetura = cfg["arquitetura"]
        self.vram_gb = cfg["vram_gb"]
        self.precisao = cfg["precisao"]
        self.precisao_cabeca_embed = cfg["precisao_cabeca_embed"]
        self.contexto_max = cfg["contexto_maximo"]
        self.contexto_maximo = cfg["contexto_maximo"]
        self.capacidade = cfg["vagas"]
        self.motor_nativo = cfg["motor_nativo"]
        self.raciocinio_padrao = cfg["raciocinio_padrao"]
        self._tokenizador = (
            tokenizador if tokenizador is not None else _carregar_tokenizador_opcional(cfg["caminho_tokenizador"])
        )
        self._relogio = relogio
        self._trava_estado = threading.Lock()
        self._em_curso = 0
        self._seq_requisicao = 0
        self._requisicoes_ativas: dict[int, dict[str, Any]] = {}
        self._cache_radix: dict[str, Any] | None = cfg["cache_radix"]
        self._cache_sonda_tcp: tuple[tuple[str, int, int], bool, float] | None = None
        self._cache_midias: list[
            tuple[
                tuple[tuple[Any, Any, Any, tuple[int, bytes]], ...],
                tuple[tuple[str, str, str | None, bool], ...],
                int,
                float,
            ]
        ] = []
        self._cache_contagem_tokens: list[tuple[bytes, int, float]] = []

        if transporte is not None:
            self._transporte = transporte
        else:
            self._transporte = TransporteIPCWorkerMI300(
                endpoint=cfg["endpoint"],
                comando_worker=cfg["comando_worker"],
                prazo_s=cfg["prazo_s"],
            )

        self._estado: dict[str, Any] = {
            "state": "ocioso",
            "queue": 0,
            "in_flight": 0,
            "context_used": 0,
            "max_context": self.contexto_max,
            "maximum_context": self.contexto_maximo,
            "model": self.modelo,
            "model_name": self.modelo,
            "current_request": None,
            "last_error": None,
        }

    def _multimodal_efetivo(self, cache_radix: dict[str, Any] | None = None) -> dict[str, bool]:
        """Resolve o bloco `multimodal` efetivo a partir da telemetria viva ou do catálogo do modelo ativo.

        @param cache_radix Bloco `cache_radix` opcional já lido sob trava; se `None`, lê `self._cache_radix`.
        @return Dicionário com `active`, `images`, `videos`, `visual_pdf` e `audio` (todos booleanos).
        @llmdoc Prioridade: (1) override explícito via `motor.suporta_multimodal = ...`; (2) telemetria viva
                `cache_radix["multimodal"]` do worker (se `ativo`/`active` for `False`, todas as mídias ficam
                `False`); (3) catálogo do modelo ativo (`False` para `Mistral5-Flash-422B` sem torre visual).
        """
        override = getattr(self, "_suporta_multimodal_override", None)
        if override is not None:
            ativo_ov = bool(override)
            return {
                "active": ativo_ov,
                "images": ativo_ov,
                "videos": ativo_ov,
                "visual_pdf": ativo_ov,
                "audio": False,
            }

        cr = cache_radix
        if cr is None:
            trava = getattr(self, "_trava_estado", None)
            if trava is not None:
                with trava:
                    cr_raw = getattr(self, "_cache_radix", None)
                    cr = dict(cr_raw) if isinstance(cr_raw, dict) else None
            else:
                cr_raw = getattr(self, "_cache_radix", None)
                cr = dict(cr_raw) if isinstance(cr_raw, dict) else None

        modelo_info = getattr(self, "_modelo_info", None) or {}
        suporta_modelo = bool(modelo_info.get("suporta_multimodal", False))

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
                "images": bool(mm.get("imagens", mm.get("images", True))),
                "videos": bool(mm.get("videos", True)),
                "visual_pdf": bool(mm.get("pdf_visual", mm.get("visual_pdf", True))),
                "audio": bool(mm.get("audio", False)),
            }

        return {
            "active": suporta_modelo,
            "images": suporta_modelo,
            "videos": suporta_modelo,
            "visual_pdf": suporta_modelo,
            "audio": False,
        }

    @property
    def suporta_multimodal(self) -> bool:
        """Indica se o modelo/worker ativo suporta entradas multimodais (`multimodal.active`).

        @return `True` apenas quando o bloco multimodal efetivo está ativo; `False` para `Mistral5-Flash-422B`
                ou quando a telemetria viva reporta `multimodal.ativo == False`.
        @llmdoc Lido por `motor_suporta_multimodal`, tradutores OpenAI/Anthropic e `conferir_pedido`.
        """
        return bool(self._multimodal_efetivo()["active"])

    @suporta_multimodal.setter
    def suporta_multimodal(self, valor: bool) -> None:
        self._suporta_multimodal_override = bool(valor)

    def capacidades(self) -> dict[str, Any]:
        """Devolve as capacidades efetivas do modelo/worker ativo (incluindo `multimodal` dinâmico).

        @return Dicionário com `multimodal`, `slots`, `max_context`, `target` e `precision`.
        @llmdoc Reflete a telemetria viva do worker (ou o catálogo do modelo ativo antes do primeiro evento).
        """
        return {
            "multimodal": self._multimodal_efetivo(),
            "slots": self.capacidade,
            "max_context": self.contexto_max,
            "target": self.alvo,
            "precision": self.precisao,
        }

    def info_modelo(self) -> dict[str, Any]:
        """Devolve metadados completos do modelo e do hardware MI300X/MI350X ativo.

        @return Dicionário com ID real (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` ou `Mistral5-Flash-422B`), precisão,
                `BF16` (cabeça/embed), alvo GPU, `vram_gb`, `maximum_context`, `multimodal` dinâmico e `radix_cache`
                (a telemetria do worker com as chaves em inglês, `_telemetria_em_ingles`).
        @llmdoc Nunca retorna `redline`; usado em `estado()`, `/v1/models` e `/api/modelos`. As chaves são as públicas
                da API (em inglês).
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
            "maximum_context": self.contexto_maximo,
            "max_context": self.contexto_max,
            "slots": self.capacidade,
            "native_engine": self.motor_nativo,
            "multimodal": self._multimodal_efetivo(cache_radix),
            "radix_cache": _telemetria_em_ingles(cache_radix),
        }

    def estado(self) -> dict[str, Any]:
        """Devolve o estado instantâneo do motor MI300X, seguro para chamada concorrente.

        @return Dicionário no contrato de `Motor.estado()`, enriquecido com `active_model`, alvo `gfx942`,
                precisão, VRAM e métricas de cache Radix HBM3+RAM quando disponíveis.
        @llmdoc Lido por `GET /api/estado`, `GET /health` e SSE `/api/metricas`.
        """
        info = self.info_modelo()
        with self._trava_estado:
            copia = dict(self._estado)
            if copia["current_request"] is not None:
                copia["current_request"] = dict(copia["current_request"])
            sequencias: list[dict[str, Any]] = []
            for item in sorted(self._requisicoes_ativas.values(), key=lambda x: int(x.get("vaga", 0))):
                info_s = dict(item["info"])
                info_s["state"] = item["fase"]
                info_s["slot"] = int(item.get("vaga", 0))
                sequencias.append(info_s)
        copia["model"] = self.modelo
        copia["model_name"] = self.modelo
        copia["active_model"] = info
        copia["target"] = self.alvo
        copia["slots"] = self.capacidade
        copia["vram_gb"] = self.vram_gb
        copia["precision"] = self.precisao
        copia["head_embed_precision"] = self.precisao_cabeca_embed
        copia["default_reasoning"] = bool(self.raciocinio_padrao)
        copia["radix_cache"] = info["radix_cache"]
        if sequencias:
            copia["sequences"] = sequencias
        cr = info["radix_cache"] if isinstance(info.get("radix_cache"), dict) else {}
        pid_worker = cr.get("worker_pid")
        pid_valido = isinstance(pid_worker, int) and not isinstance(pid_worker, bool) and pid_worker > 0
        worker_vivo = False
        if pid_valido:
            endpoint_cfg = str(self._config.get("endpoint") or "").strip()
            if endpoint_cfg.startswith("unix://"):
                caminho_sock = Path(endpoint_cfg[len("unix://") :])
                if caminho_sock.exists():
                    try:
                        os.kill(pid_worker, 0)
                        worker_vivo = True
                    except PermissionError:
                        worker_vivo = True
                    except OSError:
                        worker_vivo = False
            elif endpoint_cfg.startswith(("http://", "https://", "tcp://")):
                try:
                    parsed = urlsplit(endpoint_cfg)
                    host_ep = parsed.hostname
                    porta_bruta = parsed.port
                    if parsed.scheme == "tcp":
                        porta_ep = porta_bruta
                    else:
                        porta_ep = porta_bruta if porta_bruta is not None else (443 if parsed.scheme == "https" else 80)
                    if host_ep and porta_ep is not None:
                        chave_sonda = (host_ep, int(porta_ep), int(pid_worker))
                        agora = self._relogio()
                        with self._trava_estado:
                            cache_sonda = self._cache_sonda_tcp
                        if (
                            cache_sonda is not None
                            and cache_sonda[0] == chave_sonda
                            and (agora - cache_sonda[2]) < CACHE_SONDA_TCP_S
                        ):
                            worker_vivo = cache_sonda[1]
                        else:
                            try:
                                with socket.create_connection((host_ep, int(porta_ep)), timeout=0.2):
                                    worker_vivo = True
                            except OSError:
                                worker_vivo = False
                            with self._trava_estado:
                                self._cache_sonda_tcp = (chave_sonda, worker_vivo, self._relogio())
                except (OSError, ValueError):
                    worker_vivo = False
            elif self._config.get("comando_worker"):
                # Subprocesso local (`comando_worker`): valida prova de vida via `os.kill(pid, 0)` (A23).
                try:
                    os.kill(pid_worker, 0)
                    worker_vivo = True
                except PermissionError:
                    worker_vivo = True
                except OSError:
                    worker_vivo = False
            elif not endpoint_cfg:
                # Transporte in-process injetado em testes (sem endpoint externo nem `comando_worker`).
                worker_vivo = True
        em_erro = copia.get("state") == "erro"
        contaminado = bool(em_erro or (bool(cr) and not worker_vivo))
        copia["real_engine"] = {
            "resident_pid": int(pid_worker) if worker_vivo else None,
            "tainted": contaminado,
            "target": self.alvo,
            "vram_gb": self.vram_gb,
        }
        pos_vagas = cr.get("positions_per_slot")
        copia["prefix_cache"] = {
            "available": bool(worker_vivo and not em_erro),
            "mode": "vaga",
            "origin": "MI300X HBM3 + Tier 2 RAM",
            "positions_per_slot": list(pos_vagas) if isinstance(pos_vagas, list) else None,
            "stored_position": cr.get("cached_tokens"),
            "reuses": cr.get("prefix_hits"),
            "reused_tokens": cr.get("reused_tokens_total"),
        }
        return copia

    def _recomputar_estado_ativo_travado(self, chave_preferida: int | None = None) -> None:
        """Recalcula `state`, `in_flight` e `current_request` a partir das requisições ativas (sob trava).

        @param chave_preferida Chave interna da requisição que acabou de progredir, se ainda ativa.
        @return None
        @llmdoc Deve ser chamada apenas com `self._trava_estado` adquirida.
        """
        self._estado["in_flight"] = self._em_curso
        if not self._requisicoes_ativas:
            self._estado["current_request"] = None
            return
        if any(item["fase"] == "gerando" for item in self._requisicoes_ativas.values()):
            self._estado["state"] = "gerando"
        else:
            self._estado["state"] = "lendo"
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
                `vaga` estável (`0..capacidade-1`, menor vaga livre) preservado até `_finalizar_requisicao`, para o
                gráfico ao vivo (`AmostradorVazao`) não renumerar pedidos em curso quando outro termina.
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
                "fase": "lendo",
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
        @param fase Nova fase da requisição (`"lendo"` ou `"gerando"`), opcional.
        @param contexto_usado Contexto consumido observado, opcional.
        @param info Campos a mesclar no resumo público da requisição ativa, opcional.
        @param cache_radix Bloco de métricas Radix reportado pelo worker, opcional.
        @return None
        @llmdoc Protegido por `self._trava_estado`.
        """
        with self._trava_estado:
            if cache_radix is not None:
                self._cache_radix = _extrair_cache_radix(cache_radix)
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
        @llmdoc Só volta `state="ocioso"` e `current_request=None` quando `self._em_curso == 0`; se o último
                pedido concluir sem erro, limpa eventual estado `"erro"` para `"ocioso"`, preservando `last_error`
                como diagnóstico.
        """
        with self._trava_estado:
            removida = self._requisicoes_ativas.pop(chave_req, None)
            if removida is None and erro_fatal is None:
                return
            if removida is not None:
                self._em_curso = max(0, self._em_curso - 1)
            if erro_fatal is not None:
                self._estado["last_error"] = erro_fatal
            if self._em_curso > 0:
                self._recomputar_estado_ativo_travado()
            else:
                self._estado["in_flight"] = 0
                self._estado["current_request"] = None
                self._estado["state"] = "erro" if erro_fatal is not None else "ocioso"

    def _atualizar_estado(self, **campos: Any) -> None:
        """Atualiza campos internos de estado sob trava de thread.

        @param campos Pares chave=valor a aplicar (chaves públicas do `estado()`); `requisicao` atualiza
               `current_request`.
        @return None
        @llmdoc Único ponto de escrita em `self._estado` e `self._cache_radix`.
        """
        with self._trava_estado:
            cache_radix = campos.pop("cache_radix", None)
            if cache_radix is not None:
                self._cache_radix = _extrair_cache_radix(cache_radix)
            requisicao = campos.pop("requisicao", None)
            self._estado.update(campos)
            if requisicao is not None:
                if self._estado["current_request"] is None:
                    self._estado["current_request"] = {}
                self._estado["current_request"].update(requisicao)

    def _validar_midias_com_cache(
        self,
        midias: Any,
        *,
        mensagens: list[dict[str, Any]] | None = None,
        consumir: bool = False,
        popular_cache: bool = True,
    ) -> tuple[list[dict[str, Any]], int]:
        """Valida `midias` reutilizando o resultado recente de `conferir_pedido` sem re-decodificar nem reter base64.

        @param midias Lista opcional de itens de mídia do pedido.
        @param mensagens Lista opcional de mensagens para conferir alinhamento de marcadores visuais (fail-closed).
        @param consumir Se True (chamada de `gerar_streaming`), consome e libera a entrada em cache.
        @param popular_cache Se False (ex.: `contar_tokens`), não grava nova entrada em `_cache_midias`.
        @return Tupla `(midias_normalizadas, tokens_visuais_estimados)`.
        @throws PedidoInvalido Em mídia inválida, áudio, excesso de tamanho ou divergência de marcadores.
        @llmdoc Guarda apenas chaves compactas `(len, blake2b_16)` (hash integral do payload sem `id()`) e metadados
                mínimos (0 bytes de base64 retidos no processo HTTP), evitando decodificação duplicada entre
                `conferir_pedido` e `gerar_streaming`.
        """
        if midias is None or (isinstance(midias, list) and not midias):
            if mensagens is not None:
                _validar_alinhamento_marcadores_midias(mensagens, [])
            return [], 0
        agora = self._relogio()
        chave_compacta: tuple[tuple[Any, Any, Any, tuple[int, bytes]], ...] | None = None
        if isinstance(midias, list) and all(
            isinstance(it, dict) and isinstance(it.get("dados_b64"), str) for it in midias
        ):
            chave_compacta = tuple(
                (it.get("tipo"), it.get("mime"), it.get("nome"), _assinatura_b64_compacta(it["dados_b64"]))
                for it in midias
            )
            with self._trava_estado:
                self._cache_midias = [
                    entrada for entrada in self._cache_midias if (agora - entrada[3]) < CACHE_MIDIAS_TTL_S
                ]
                for idx_c, (chave_c, meta_c, tok_c, _ts_c) in enumerate(self._cache_midias):
                    if chave_c == chave_compacta:
                        if consumir:
                            self._cache_midias.pop(idx_c)
                        reconstruidas: list[dict[str, Any]] = []
                        for item_orig, (tipo_v, mime_v, nome_v, limpar_ws) in zip(midias, meta_c):
                            b64_final = (
                                re.sub(r"\s+", "", item_orig["dados_b64"]) if limpar_ws else item_orig["dados_b64"]
                            )
                            norm: dict[str, Any] = {"tipo": tipo_v, "mime": mime_v, "dados_b64": b64_final}
                            if nome_v:
                                norm["nome"] = nome_v
                            reconstruidas.append(norm)
                        if mensagens is not None:
                            _validar_alinhamento_marcadores_midias(mensagens, reconstruidas)
                        return reconstruidas, tok_c
        validadas, tokens_visuais = _validar_midias_pedido(midias, mensagens=mensagens)
        if popular_cache and not consumir and chave_compacta is not None and validadas:
            meta_compacta = tuple(
                (
                    item_v["tipo"],
                    item_v["mime"],
                    item_v.get("nome"),
                    len(item_v["dados_b64"]) != len(item_orig["dados_b64"]),
                )
                for item_orig, item_v in zip(midias, validadas)
            )
            with self._trava_estado:
                self._cache_midias.append((chave_compacta, meta_compacta, tokens_visuais, agora))
                if len(self._cache_midias) > CACHE_MIDIAS_MAX_ENTRADAS:
                    self._cache_midias = self._cache_midias[-CACHE_MIDIAS_MAX_ENTRADAS:]
        return validadas, tokens_visuais

    def _validar_pedido(
        self,
        pedido: dict[str, Any],
        *,
        consumir_cache_midia: bool = False,
    ) -> tuple[PreparoFerramentas, list[dict[str, Any]], int]:
        """Valida o pedido de inferência contra o contrato do servidor em passagem única.

        @param pedido Dicionário do contrato (`mensagens`, `sistema`, `max_tokens`, `parar`, `ferramentas`, `midias`...).
        @param consumir_cache_midia Se True, consome o cache de validação de `midias` de `conferir_pedido`.
        @return Tupla `(PreparoFerramentas, midias_validadas, tokens_visuais_estimados)`.
        @throws ValueError Se qualquer campo estiver malformado ou fora do contrato; PedidoInvalido para mídia inválida.
        @llmdoc Compartilhado por `conferir_pedido` e `gerar_streaming` sem re-decodificar base64.
        """
        if not isinstance(pedido, dict):
            raise ValueError("request must be an object")
        mensagens = pedido.get("mensagens")
        if not isinstance(mensagens, list) or not mensagens:
            raise ValueError("request without messages")
        for mensagem in mensagens:
            if not isinstance(mensagem, dict) or mensagem.get("papel") not in PAPEIS:
                raise ValueError(f"message with invalid role (use {PAPEIS})")
            if not isinstance(mensagem.get("conteudo"), str):
                raise ValueError("message without text content")
        validar_historico(mensagens)
        max_tokens = pedido.get("max_tokens")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")
        parar = pedido.get("parar") or []
        if not isinstance(parar, list) or not all(isinstance(p, str) and p for p in parar):
            raise ValueError("parar must be a list of non-empty strings")
        sistema = pedido.get("sistema") or ""
        if not isinstance(sistema, str):
            raise ValueError("sistema must be text")
        midias_brutas = pedido.get("midias")
        if midias_brutas and not self.suporta_multimodal:
            raise PedidoInvalido(
                RECUSA_CONTEUDO_INVALIDO,
                f"multimodal media inputs are not supported by active model {getattr(self, 'modelo', 'unknown')!r}",
            )
        midias_validadas, tokens_visuais = self._validar_midias_com_cache(
            midias_brutas, mensagens=mensagens, consumir=consumir_cache_midia
        )
        return preparar_ferramentas(pedido), midias_validadas, tokens_visuais

    @staticmethod
    def _assinatura_contagem_texto(
        mensagens: list[dict[str, Any]],
        sistema: str,
        preparo: PreparoFerramentas,
        escolha_ferramenta: dict[str, Any] | None,
        variaveis_template: dict[str, Any] | None,
    ) -> bytes:
        """Gera digest BLAKE2b-16 compacto do texto de entrada para deduplicar `conferir_pedido` -> `gerar_streaming`.

        @param mensagens Lista de mensagens já validadas.
        @param sistema Texto de sistema.
        @param preparo Ferramentas já preparadas (`ferramentas`, `prefixo`).
        @param escolha_ferramenta Política de escolha de ferramentas ou None.
        @param variaveis_template Preferências de template ou None.
        @return Digest BLAKE2b de 16 bytes (0 bytes de texto retidos em memória).
        @llmdoc Evita rodar uma segunda tokenização completa de 129k+ tokens entre `conferir_pedido` e `gerar_streaming`.
        """
        h = hashlib.blake2b(digest_size=16)
        h.update(b"redline_tok_cnt_v1|")
        h.update(sistema.encode("utf-8", errors="replace"))
        h.update(b"\x00")
        h.update((preparo.prefixo or "").encode("utf-8", errors="replace"))
        h.update(b"\x00")
        for m in mensagens:
            h.update(json.dumps(m, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
            h.update(b"\x00")
        if preparo.ferramentas:
            h.update(json.dumps(preparo.ferramentas, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        h.update(b"\x00")
        if escolha_ferramenta is not None:
            h.update(json.dumps(escolha_ferramenta, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        h.update(b"\x00")
        if variaveis_template is not None:
            h.update(json.dumps(variaveis_template, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        return h.digest()

    def _variaveis_efetivas_template(
        self,
        variaveis_template: dict[str, Any] | None,
        preparo: PreparoFerramentas,
    ) -> dict[str, Any]:
        """Normaliza `variaveis_template` com o `enable_thinking` efetivo deste motor e pedido.

        @param variaveis_template Preferências do pedido (`enable_thinking`, `reasoning_effort`) ou None.
        @param preparo Ferramentas já preparadas (prefixo forçado desliga o raciocínio).
        @return Dicionário de variáveis do template idêntico ao enviado em `gerar_streaming`.
        @llmdoc Garante paridade exata entre `contar_tokens`, `conferir_pedido` e `gerar_streaming` mesmo quando
                `self.raciocinio_padrao` é `True` ou quando `preparo.prefixo` força chamada de ferramenta.
        """
        raciocinio_aberto = self._raciocinio_aberto({"variaveis_template": variaveis_template}, preparo)
        efetivas = dict(variaveis_template or {})
        efetivas["enable_thinking"] = bool(raciocinio_aberto)
        if not raciocinio_aberto:
            efetivas.pop("reasoning_effort", None)
        return efetivas

    def _contar_tokens_texto(
        self,
        mensagens: list[dict[str, Any]],
        sistema: str,
        preparo: PreparoFerramentas,
        escolha_ferramenta: dict[str, Any] | None = None,
        variaveis_template: dict[str, Any] | None = None,
        *,
        popular_cache: bool = False,
        consumir: bool = False,
    ) -> int:
        """Conta apenas os tokens textuais do prompt já validado, deduplicando `conferir_pedido` -> `gerar_streaming`.

        @param mensagens Lista de mensagens já validadas.
        @param sistema Texto de sistema.
        @param preparo Ferramentas já preparadas.
        @param escolha_ferramenta Política de escolha de ferramentas ou None.
        @param variaveis_template Preferências do template ou None.
        @param popular_cache Se True (`conferir_pedido`), armazena `(digest_16, total, ts)` sem reter texto.
        @param consumir Se True (`gerar_streaming`), reutiliza e consome o total recém-calculado em `conferir_pedido`.
        @return Inteiro de tokens textuais do prompt.
        @llmdoc Elimina a 2ª tokenização integral de 129k tokens no processo HTTP mantendo 100% de exatidão.
        """
        variaveis_efetivas = self._variaveis_efetivas_template(variaveis_template, preparo)
        chave: bytes | None = None
        agora = self._relogio() if (popular_cache or consumir) else 0.0
        if popular_cache or consumir:
            chave = self._assinatura_contagem_texto(
                mensagens, sistema, preparo, escolha_ferramenta, variaveis_efetivas
            )
            if consumir:
                with self._trava_estado:
                    self._cache_contagem_tokens = [
                        e for e in self._cache_contagem_tokens if (agora - e[2]) < CACHE_MIDIAS_TTL_S
                    ]
                    for idx_t, (ch_t, total_t, _ts_t) in enumerate(self._cache_contagem_tokens):
                        if ch_t == chave:
                            self._cache_contagem_tokens.pop(idx_t)
                            return total_t

        if self._tokenizador is not None:
            if hasattr(self._tokenizador, "contar_tokens"):
                total = int(
                    self._tokenizador.contar_tokens(
                        mensagens, sistema, preparo.ferramentas, escolha_ferramenta, variaveis_efetivas
                    )
                )
            elif hasattr(self._tokenizador, "codificar"):
                texto = _serializar_prompt_mi300(mensagens, sistema, preparo.ferramentas, preparo.prefixo)
                total = len(self._tokenizador.codificar(texto))
            else:
                texto = _serializar_prompt_mi300(mensagens, sistema, preparo.ferramentas, preparo.prefixo)
                total = _estimar_tokens_texto(texto)
        else:
            texto = _serializar_prompt_mi300(mensagens, sistema, preparo.ferramentas, preparo.prefixo)
            total = _estimar_tokens_texto(texto)

        if popular_cache and not consumir and chave is not None:
            with self._trava_estado:
                self._cache_contagem_tokens = [
                    e for e in self._cache_contagem_tokens if (agora - e[2]) < CACHE_MIDIAS_TTL_S
                ]
                self._cache_contagem_tokens.append((chave, total, agora))
                if len(self._cache_contagem_tokens) > CACHE_MIDIAS_MAX_ENTRADAS:
                    self._cache_contagem_tokens = self._cache_contagem_tokens[-CACHE_MIDIAS_MAX_ENTRADAS:]
        return total

    def contar_tokens(
        self,
        mensagens: list[dict[str, Any]],
        sistema: str = "",
        ferramentas: list[Any] | None = None,
        escolha_ferramenta: dict[str, Any] | None = None,
        variaveis_template: dict[str, Any] | None = None,
        midias: list[dict[str, Any]] | None = None,
    ) -> int:
        """Conta os tokens do prompt para o pedido MI300X, somando estimativa visual realista para `midias`.

        @param mensagens Lista de mensagens do contrato.
        @param sistema Texto de sistema opcional.
        @param ferramentas Lista de ferramentas do contrato ou None.
        @param escolha_ferramenta Política de escolha de ferramentas ou None.
        @param variaveis_template Preferências do template (`enable_thinking`, `reasoning_effort`) ou None.
        @param midias Lista opcional de mídias multimodais (`imagem`, `video`, `pdf`).
        @return Número total de tokens do prompt (texto + estimativa visual realista).
        @throws ValueError Se histórico ou ferramentas forem inválidos; PedidoInvalido para mídia inválida.
        @llmdoc Valida com as mesmas regras de `gerar_streaming` antes de contar.
        """
        validar_historico(mensagens)
        preparo = preparar_ferramentas({"ferramentas": ferramentas, "escolha_ferramenta": escolha_ferramenta})
        tokens_texto = self._contar_tokens_texto(
            mensagens, sistema, preparo, escolha_ferramenta, variaveis_template
        )
        if midias and not self.suporta_multimodal:
            raise PedidoInvalido(
                RECUSA_CONTEUDO_INVALIDO,
                f"multimodal media inputs are not supported by active model {getattr(self, 'modelo', 'unknown')!r}",
            )
        _, tokens_visuais = self._validar_midias_com_cache(
            midias, mensagens=mensagens, consumir=False, popular_cache=False
        )
        return tokens_texto + tokens_visuais

    def conferir_pedido(self, pedido: dict[str, Any]) -> None:
        """Confere validade do pedido, contexto máximo (texto + mídias) e orçamento de saída sem acionar o backend.

        @param pedido Dicionário do contrato.
        @return None quando o pedido cabe no contexto do MI300X.
        @throws ValueError Para pedido malformado; PedidoInvalido para contexto/saída excedidos ou mídia inválida.
        @llmdoc Chamado pelos tradutores antes de abrir a resposta HTTP/SSE para devolver 400 limpo.
        """
        preparo, _midias, tokens_visuais = self._validar_pedido(pedido, consumir_cache_midia=False)
        tokens_prompt = (
            self._contar_tokens_texto(
                pedido["mensagens"],
                pedido.get("sistema") or "",
                preparo,
                pedido.get("escolha_ferramenta"),
                pedido.get("variaveis_template"),
                popular_cache=True,
                consumir=False,
            )
            + tokens_visuais
        )
        orcamento_saida(tokens_prompt, pedido.get("max_tokens"), self.contexto_max)
        raciocinio_aberto = self._raciocinio_aberto(pedido, preparo)
        self._resolver_amostragem_pedido(pedido, raciocinio_aberto)

    def _resolver_amostragem_pedido(
        self, pedido: dict[str, Any], raciocinio_aberto: bool
    ) -> tuple[float, float, int, float]:
        """Resolve e valida `(temperatura, top_p, top_k, presence_penalty)` sem tocar env quando todos já vieram no pedido.

        @param pedido Dicionário do contrato recebido pela rota ou chamador interno.
        @param raciocinio_aberto Modo efetivo (`True` = Thinking; `False` = Non-thinking).
        @return Tupla `(temperatura, top_p, top_k, presence_penalty)` validada.
        @throws PedidoInvalido Se `presence_penalty` do pedido ou o override de env estiver inválido.
        @llmdoc Consulta `padroes_amostragem_modo(..., modelo=getattr(self, "modelo", None))` somente quando
                algum dos 4 campos foi omitido, preservando integralmente o contrato 4-tupla e isolando os
                defaults oficiais do Mistral 5 sem alterar os modelos Qwen.
        """
        faltam = any(pedido.get(k) is None for k in ("temperatura", "top_p", "top_k", "presence_penalty"))
        padroes_modo: dict[str, Any] = {}
        if faltam:
            try:
                padroes_modo = padroes_amostragem_modo(bool(raciocinio_aberto), modelo=getattr(self, "modelo", None))
            except ValueError as erro:
                raise PedidoInvalido(RECUSA_CONTEUDO_INVALIDO, str(erro)) from erro
        temperatura_ef = float(
            padroes_modo["temperatura"] if pedido.get("temperatura") is None else pedido["temperatura"]
        )
        top_p_ef = float(padroes_modo["top_p"] if pedido.get("top_p") is None else pedido["top_p"])
        top_k_ef = int(padroes_modo["top_k"] if pedido.get("top_k") is None else pedido["top_k"])
        pp_bruto = padroes_modo["presence_penalty"] if pedido.get("presence_penalty") is None else pedido["presence_penalty"]
        try:
            presence_penalty_ef = validar_presence_penalty(pp_bruto)
        except ValueError as erro:
            raise PedidoInvalido(RECUSA_CONTEUDO_INVALIDO, str(erro)) from erro
        return temperatura_ef, top_p_ef, top_k_ef, presence_penalty_ef

    def _resolver_min_p_pedido(self, pedido: dict[str, Any], raciocinio_aberto: bool) -> float:
        """Resolve e valida `min_p` do pedido ou o padrão oficial do modelo ativo (`0.005` no Mistral 5; `0.0` em Qwen).

        @param pedido Dicionário do contrato recebido pela rota ou chamador interno.
        @param raciocinio_aberto Modo efetivo (`True` = Thinking; `False` = Non-thinking).
        @return Float finito validado em `[0.0, 1.0]`.
        @throws PedidoInvalido Se `min_p` estiver fora de `[0.0, 1.0]` ou for inválido.
        @llmdoc Resolve diretamente por `modelo_eh_mistral` sem depender de `REDLINE_PRESENCE_PENALTY*` nem
                engolir erros de configuração (A7), preservando a retrocompatibilidade da 4-tupla nos testes.
        """
        _ = raciocinio_aberto
        if pedido.get("min_p") is not None:
            min_p_bruto = pedido["min_p"]
        else:
            min_p_bruto = MIN_P_PADRAO_MISTRAL5 if modelo_eh_mistral(getattr(self, "modelo", None)) else 0.0
        try:
            return validar_min_p(min_p_bruto)
        except ValueError as erro:
            raise PedidoInvalido(RECUSA_CONTEUDO_INVALIDO, str(erro)) from erro

    def _raciocinio_aberto(self, pedido: dict[str, Any], preparo: PreparoFerramentas) -> bool:
        """Indica se o prompt deste pedido inicia dentro de `<think>` aberto.

        @param pedido Dicionário do contrato.
        @param preparo Ferramentas validadas (prefixo forçado desliga o raciocínio).
        @return True quando o raciocínio está aberto no prompt.
        @llmdoc Segue a mesma regra de `MotorSimulado` e `MotorReal`.
        """
        if preparo.prefixo:
            return False
        variaveis = pedido.get("variaveis_template") or {}
        if variaveis.get("enable_thinking") is False:
            return False
        if variaveis.get("enable_thinking") is True or "reasoning_effort" in variaveis:
            return True
        return self.raciocinio_padrao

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

    def gerar(self, pedido: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Processa um pedido no motor MI300X e devolve o fluxo de eventos do contrato.

        @param pedido Dicionário no formato do contrato `Motor.gerar`.
        @return Iterador de eventos (`inicio`, `fase`, `raciocinio`, `texto`, `chamada`, `fim`).
        @throws ErroMotorMI300 Se o backend MI300X não responder ou falhar (fail-loud).
        @llmdoc Delega diretamente para `gerar_streaming`, preservando compatibilidade total com `FilaMultiplexada`
                e os tradutores OpenAI e Anthropic.
        """
        yield from self.gerar_streaming(pedido)

    def gerar_streaming(self, pedido: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Executa geração em streaming no motor MI300X emitindo texto, raciocínio, chamadas e uso.

        @param pedido Dicionário no formato do contrato `Motor`.
        @return Iterador de eventos com texto, raciocínio, chamadas de ferramenta e evento `fim` trazendo
                `tokens_entrada`, `tokens_saida`, `ttft_ms`, `tok_s`, `uso` e `metricas`.
        @throws ErroMotorMI300 Em qualquer falha do backend (sem fallback silencioso).
        @llmdoc Recusas de contexto/saída (`PedidoInvalido`) saem como evento `erro` com `pedido_invalido=True`
                sem contaminar o estado do motor; falhas de backend põem o motor em `erro` e levantam `ErroMotorMI300`.
        """
        try:
            preparo, midias_validadas, tokens_visuais = self._validar_pedido(pedido, consumir_cache_midia=True)
        except PedidoInvalido as recusa:
            yield recusa.evento()
            return
        except ValueError as erro:
            yield {"tipo": "erro", "mensagem": str(erro), "pedido_invalido": True, "recusa": "recusa_motor"}
            return

        tokens_estimados = (
            self._contar_tokens_texto(
                pedido["mensagens"],
                pedido.get("sistema") or "",
                preparo,
                pedido.get("escolha_ferramenta"),
                pedido.get("variaveis_template"),
                popular_cache=False,
                consumir=True,
            )
            + tokens_visuais
        )
        try:
            limite_saida = orcamento_saida(tokens_estimados, pedido.get("max_tokens"), self.contexto_max)
        except PedidoInvalido as recusa:
            yield recusa.evento()
            return

        raciocinio_aberto = self._raciocinio_aberto(pedido, preparo)
        id_req = str(pedido.get("id") or "req_mi300")
        variaveis_worker = dict(pedido.get("variaveis_template") or {})
        variaveis_worker["enable_thinking"] = bool(raciocinio_aberto)
        try:
            temperatura_ef, top_p_ef, top_k_ef, presence_penalty_ef = self._resolver_amostragem_pedido(
                pedido, raciocinio_aberto
            )
            min_p_ef = self._resolver_min_p_pedido(pedido, raciocinio_aberto)
        except PedidoInvalido as recusa:
            yield recusa.evento()
            return
        requisicao_worker = {
            "id": id_req,
            "modelo": self.modelo,
            "alvo": self.alvo,
            "precisao": self.precisao,
            "precisao_cabeca_embed": self.precisao_cabeca_embed,
            "sistema": pedido.get("sistema") or "",
            "mensagens": pedido["mensagens"],
            "max_tokens": limite_saida,
            "temperatura": temperatura_ef,
            "top_p": top_p_ef,
            "top_k": top_k_ef,
            "presence_penalty": presence_penalty_ef,
            "parar": list(pedido.get("parar") or []),
            "ferramentas": preparo.ferramentas,
            "prefixo_forcado": preparo.prefixo,
            "variaveis_template": variaveis_worker,
            "streaming": True,
        }
        if min_p_ef > 0.0 or pedido.get("min_p") is not None:
            requisicao_worker["min_p"] = min_p_ef
        if midias_validadas:
            requisicao_worker["midias"] = midias_validadas

        emitiu_raciocinio_explicito = False

        def _fluxo_bruto() -> Iterator[dict[str, Any]]:
            nonlocal emitiu_raciocinio_explicito
            t_inicio = self._relogio()
            t_primeiro_token: float | None = None
            tokens_entrada = tokens_estimados
            tokens_reaproveitados = 0
            tokens_saida = 0
            emitiu_inicio = False
            emitiu_fase_gerando = False
            emitiu_fim = False
            motivo_final = "fim_turno"
            metricas_backend: dict[str, Any] = {}

            chave_req = self._registrar_inicio_requisicao(id_req, tokens_entrada)
            erro_fatal: str | None = None

            try:
                for bruto in self._invocar_transporte(requisicao_worker):
                    if "cache_radix" in bruto:
                        self._atualizar_requisicao(chave_req, cache_radix=bruto["cache_radix"])

                    tipo = bruto.get("tipo")
                    # Aceita resposta compacta única (dict sem campo 'tipo', contendo texto/raciocinio).
                    if tipo is None and any(k in bruto for k in ("texto", "raciocinio", "delta")):
                        motivo_final = str(bruto.get("motivo") or "fim_turno")
                        if motivo_final not in MOTIVOS_FIM:
                            raise ErroMotorMI300(f"unknown finish reason from the MI300X backend: {motivo_final!r}")
                        tokens_entrada = _inteiro_evento(
                            bruto.get("tokens_entrada", bruto.get("tokens_prompt", tokens_entrada)),
                            "tokens_entrada",
                        )
                        tokens_reaproveitados = _inteiro_evento(
                            bruto.get("tokens_reaproveitados", 0), "tokens_reaproveitados"
                        )
                        emitiu_inicio = True
                        yield {
                            "tipo": "inicio",
                            "id": id_req,
                            "tokens_prompt": tokens_entrada,
                            "tokens_entrada": tokens_entrada,
                            "tokens_reaproveitados": tokens_reaproveitados,
                        }
                        yield {"tipo": "fase", "fase": "lendo", "progresso": 1.0}
                        emitiu_fase_gerando = True
                        self._atualizar_requisicao(
                            chave_req,
                            fase="gerando",
                            contexto_usado=tokens_entrada,
                            info={"id": id_req, "tokens": tokens_entrada, "progress": 1.0},
                        )
                        yield {"tipo": "fase", "fase": "gerando"}
                        t_primeiro_token = self._relogio()
                        if bruto.get("raciocinio"):
                            emitiu_raciocinio_explicito = True
                            yield {"tipo": "raciocinio", "delta": str(bruto["raciocinio"])}
                        texto_unico = bruto.get("texto", bruto.get("delta", ""))
                        if texto_unico:
                            yield {"tipo": "texto", "delta": str(texto_unico)}
                        tokens_saida = _inteiro_evento(
                            bruto.get(
                                "tokens_saida",
                                _estimar_tokens_texto(str(bruto.get("raciocinio") or "") + str(texto_unico or "")),
                            ),
                            "tokens_saida",
                        )
                        metricas_backend = _objeto_evento(bruto.get("metricas"), "metricas")
                        for chave_m in ("ttft_ms", "tok_s", "decode_tok_s", "prefill_tok_s", "duracao_ms"):
                            if chave_m in bruto and chave_m not in metricas_backend:
                                metricas_backend[chave_m] = bruto[chave_m]
                        emitiu_fim = True
                        break

                    if tipo == "erro":
                        if bruto.get("pedido_invalido") is True:
                            evento_recusa = dict(bruto)
                            evento_recusa["pedido_invalido"] = True
                            if not evento_recusa.get("recusa"):
                                msg_min = str(evento_recusa.get("mensagem") or "").lower()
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
                                    evento_recusa["recusa"] = RECUSA_CONTEXTO_EXCEDIDO
                                else:
                                    evento_recusa["recusa"] = RECUSA_CONTEUDO_INVALIDO
                            yield evento_recusa
                            return
                        mensagem_erro = str(bruto.get("mensagem") or "unknown error in the MI300X backend")
                        raise ErroMotorMI300(mensagem_erro)

                    if tipo == "inicio":
                        tokens_entrada = _inteiro_evento(
                            bruto.get("tokens_entrada", bruto.get("tokens_prompt", tokens_entrada)),
                            "tokens_entrada",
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
                            "tipo": "inicio",
                            "id": str(bruto.get("id") or id_req),
                            "tokens_prompt": tokens_entrada,
                            "tokens_entrada": tokens_entrada,
                            "tokens_reaproveitados": tokens_reaproveitados,
                        }
                        continue

                    if not emitiu_inicio:
                        emitiu_inicio = True
                        yield {
                            "tipo": "inicio",
                            "id": id_req,
                            "tokens_prompt": tokens_entrada,
                            "tokens_entrada": tokens_entrada,
                            "tokens_reaproveitados": tokens_reaproveitados,
                        }

                    if tipo == "fase":
                        fase = str(bruto.get("fase") or "lendo")
                        if "tokens_reaproveitados" in bruto and bruto["tokens_reaproveitados"] is not None:
                            tokens_reaproveitados = max(
                                tokens_reaproveitados,
                                _inteiro_evento(bruto["tokens_reaproveitados"], "tokens_reaproveitados"),
                            )
                        if fase == "gerando":
                            ja_emitiu_gerando = emitiu_fase_gerando
                            emitiu_fase_gerando = True
                            if t_primeiro_token is None:
                                t_primeiro_token = self._relogio()
                            toks_saida_ev = bruto.get("tokens_saida")
                            if toks_saida_ev is not None:
                                out_ev = max(tokens_saida, _inteiro_evento(toks_saida_ev, "tokens_saida"))
                                self._atualizar_requisicao(
                                    chave_req,
                                    fase="gerando",
                                    contexto_usado=tokens_entrada + out_ev,
                                    info={
                                        "consumed": tokens_entrada,
                                        "base": tokens_reaproveitados,
                                        "progress": 1.0,
                                        "output_tokens": out_ev,
                                    },
                                )
                            else:
                                self._atualizar_requisicao(
                                    chave_req,
                                    fase="gerando",
                                    contexto_usado=tokens_entrada,
                                    info={"consumed": tokens_entrada, "base": tokens_reaproveitados, "progress": 1.0},
                                )
                            if not ja_emitiu_gerando:
                                yield {"tipo": "fase", "fase": "gerando"}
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
                                fase="lendo",
                                contexto_usado=consumidos_ev,
                                info={"progress": progresso, "consumed": consumidos_ev, "base": base_ev},
                            )
                            yield {"tipo": "fase", "fase": "lendo", "progresso": progresso}
                        continue

                    if tipo in ("raciocinio", "texto", "chamada"):
                        if not emitiu_fase_gerando:
                            emitiu_fase_gerando = True
                            self._atualizar_requisicao(chave_req, fase="gerando", contexto_usado=tokens_entrada)
                            yield {"tipo": "fase", "fase": "gerando"}
                        if t_primeiro_token is None:
                            t_primeiro_token = self._relogio()
                        if tipo == "raciocinio":
                            emitiu_raciocinio_explicito = True
                            delta = str(bruto.get("delta") or "")
                            if delta:
                                tokens_saida += _inteiro_evento(bruto.get("tokens", 1), "tokens")
                                self._atualizar_requisicao(
                                    chave_req,
                                    contexto_usado=tokens_entrada + tokens_saida,
                                    info={"output_tokens": tokens_saida},
                                )
                                yield {"tipo": "raciocinio", "delta": delta}
                        elif tipo == "texto":
                            delta = str(bruto.get("delta") or "")
                            if delta:
                                tokens_saida += _inteiro_evento(bruto.get("tokens", 1), "tokens")
                                self._atualizar_requisicao(
                                    chave_req,
                                    contexto_usado=tokens_entrada + tokens_saida,
                                    info={"output_tokens": tokens_saida},
                                )
                                yield {"tipo": "texto", "delta": delta}
                        else:
                            tokens_saida += _inteiro_evento(bruto.get("tokens", 1), "tokens")
                            yield {
                                "tipo": "chamada",
                                "id": str(bruto.get("id") or "0"),
                                "nome": str(bruto.get("nome") or ""),
                                "argumentos": _objeto_evento(bruto.get("argumentos"), "argumentos"),
                            }
                        continue

                    if tipo == "fim":
                        emitiu_fim = True
                        motivo_final = str(bruto.get("motivo") or "fim_turno")
                        if motivo_final not in MOTIVOS_FIM:
                            raise ErroMotorMI300(f"unknown finish reason from the MI300X backend: {motivo_final!r}")
                        if "tokens_entrada" in bruto:
                            tokens_entrada = _inteiro_evento(bruto["tokens_entrada"], "tokens_entrada")
                        if "tokens_reaproveitados" in bruto and bruto["tokens_reaproveitados"] is not None:
                            tokens_reaproveitados = max(
                                tokens_reaproveitados,
                                _inteiro_evento(bruto["tokens_reaproveitados"], "tokens_reaproveitados"),
                            )
                        if "tokens_saida" in bruto:
                            tokens_saida = _inteiro_evento(bruto["tokens_saida"], "tokens_saida")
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

                    if tipo == "cache_radix":
                        continue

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

                metricas_finais: dict[str, Any] = {chave: metricas_backend.get(chave) for chave in CHAVES_METRICAS}
                metricas_finais.update(
                    {
                        "prefill_tok_s": prefill_tok_s,
                        "decode_tok_s": decode_tok_s,
                        "tok_s": decode_tok_s,
                        "ttft_ms": ttft_ms,
                        "tempo_por_token_ms": tempo_por_token_ms,
                        "duracao_ms": duracao_ms,
                    }
                )
                uso = {
                    "tokens_entrada": tokens_entrada,
                    "tokens_saida": tokens_saida,
                    "tokens_reaproveitados": tokens_reaproveitados,
                    "ttft_ms": ttft_ms,
                    "tok_s": decode_tok_s,
                }
                evento_fim: dict[str, Any] = {
                    "tipo": "fim",
                    "motivo": motivo_final,
                    "tokens_entrada": tokens_entrada,
                    "tokens_saida": tokens_saida,
                    "ttft_ms": ttft_ms,
                    "tok_s": decode_tok_s,
                    "uso": uso,
                    "metricas": metricas_finais,
                    "motor_real": {"tokens_reaproveitados": tokens_reaproveitados},
                }
                with self._trava_estado:
                    entrada_vaga = self._requisicoes_ativas.get(chave_req)
                    vaga_req = int(entrada_vaga["vaga"]) if entrada_vaga is not None and "vaga" in entrada_vaga else 0
                    if self._cache_radix is not None:
                        evento_fim["cache_radix"] = dict(self._cache_radix)
                evento_fim["lote"] = {"vaga": vaga_req}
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

        # Quando o backend emite eventos `raciocinio` separados ou texto cru com `<think>`/`<tool_call>`,
        # `interpretar_eventos` trata ferramentas e raciocínio de forma uniforme com o resto do servidor.
        fluxo = _fluxo_bruto()
        if preparo.ferramentas or raciocinio_aberto:
            # A68: o motor Mistral 5 consome `prefixo_forcado` em Tekken (`[TOOL_CALLS]`) e emite
            # eventos `chamada` nativos (nunca completa sintaxe ChatML `<tool_call>`). Não semear
            # o prefixo ChatML no `InterpretadorChamadas` evita vazar `<tool_call>\n<function=...>`
            # caso uma chamada forçada seja truncada por `max_tokens`.
            eh_mistral = "mistral" in str(getattr(self, "modelo", "") or "").lower()
            preparo_interp = (
                PreparoFerramentas(
                    ferramentas=preparo.ferramentas,
                    esquemas=preparo.esquemas,
                    prefixo="",
                    chamada_unica=preparo.chamada_unica,
                )
                if (eh_mistral and preparo.prefixo)
                else preparo
            )
            # Só aciona SeparadorRaciocinio se o backend ainda não tiver separado `raciocinio` explicitamente.
            # Para suportar ambos sem buffering prévio, envolve em um adaptador que só aplica separação se
            # o primeiro delta não vier já classificado como `raciocinio`.
            yield from _envolver_raciocinio_e_ferramentas(fluxo, preparo_interp, raciocinio_aberto)
        else:
            yield from fluxo


def _envolver_raciocinio_e_ferramentas(
    eventos: Iterator[dict[str, Any]],
    preparo: PreparoFerramentas,
    raciocinio_aberto: bool,
) -> Iterator[dict[str, Any]]:
    """Envolve eventos do motor MI300X preservando `raciocinio` explícito e separando `<think>`/`<tool_call>`.

    @param eventos Iterador de eventos emitido pelo fluxo bruto do `MotorMI300`.
    @param preparo Ferramentas validadas do pedido.
    @param raciocinio_aberto Verdadeiro quando o prompt abriu `<think>`.
    @return Iterador de eventos pronto para os tradutores OpenAI e Anthropic.
    @llmdoc Se o backend já entregar eventos `raciocinio` pré-separados, os eventos `texto` seguintes não
            passam por `SeparadorRaciocinio` (evitando classificá-los como raciocínio); caso contrário, usa
            exatamente `ferramentas.interpretar_eventos`.
    """
    from .reasoning import SeparadorRaciocinio

    def _separar_condicional() -> Iterator[dict[str, Any]]:
        separador = SeparadorRaciocinio() if raciocinio_aberto else None
        raciocinio_ja_separado = False
        try:
            for evento in eventos:
                tipo = evento.get("tipo")
                if tipo == "raciocinio":
                    raciocinio_ja_separado = True
                    separador = None
                    yield evento
                elif tipo == "texto" and separador is not None and not raciocinio_ja_separado:
                    yield from separador.alimentar(evento["delta"])
                elif tipo == "fim" and separador is not None and not raciocinio_ja_separado:
                    yield from separador.concluir()
                    yield evento
                else:
                    yield evento
        finally:
            fechar = getattr(eventos, "close", None)
            if fechar is not None:
                fechar()

    if preparo.ferramentas:
        yield from interpretar_eventos(_separar_condicional(), preparo, raciocinio_aberto=False)
    else:
        yield from _separar_condicional()
