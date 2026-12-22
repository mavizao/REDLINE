"""Servidor HTTP, despacho de rotas, SSE e rotas próprias do núcleo.

Responsabilidades:
- Subir um `ThreadingHTTPServer` (uma thread por conexão) com o motor atrás da fila FIFO (`FilaMultiplexada`, com
  tantas vagas quanto a capacidade do motor).
- Aplicar política fail-closed para bind externo (`permitir_externo`, whitelist de `Host` anti-DNS-rebinding,
  whitelist de `Origin` / anti-CSRF em rotas mutáveis e autenticação opcional por Bearer / `X-API-Key` com
  `hmac.compare_digest`).
- Ler o corpo JSON, montar o `contexto` do contrato, chamar a função da rota e escrever a resposta JSON,
  binária (arquivos estáticos) ou SSE, esta com envio imediato de cada evento.
- Cancelar o fluxo SSE quando o cliente desconecta: o iterador da rota é fechado, o que fecha a geração no motor.
- Responder erros do próprio núcleo (401, 403, 404, 405, 400 de JSON inválido, 413, 500 de exceção) no formato da
  API do caminho: Anthropic em `/v1/messages...`, OpenAI no resto de `/v1/...` e `{"erro": ...}` nas rotas do painel.
- Aplicar CORS para origens locais por padrão e respeitar `origens_permitidas` quando configurado.
- Registrar `/api/estado`, `/api/metricas` (SSE), `/api/historico`, `/api/requisicoes`, `/api/anexos/extrair` e
  rotas de catálogo/troca de modelos.

@package redline.server.core.server
@llmdoc Ponto central do núcleo; o `__main__` chama `criar_servidor` e os tradutores só registram rotas.
        Em modo loopback padrão sem opções extras, preserva 100% da compatibilidade com os testes locais existentes.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import socket
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import parse_qs, urlsplit

from ..metrics.live_throughput import AmostradorVazao
from . import attachments as anexos, static as estaticos
from .model_catalog import ControladorTrocaModelo, ErroTrocaModelo
from .queue import FilaMultiplexada

LIMITE_CORPO_BYTES = 64 * 1024 * 1024
FASES_PARTIDA_ACEITAS = ("ready", "not_applicable", "deferred")
JANELAS_HISTORICO = ("15m", "1h", "6h", "24h", "7d", "30d")
HOSTS_CORS = {"localhost", "127.0.0.1", "::1"}
HOSTS_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
ENDERECOS_CURINGA = frozenset({"0.0.0.0", "::", ""})
METODOS_MUTAVEIS = frozenset({"POST", "PUT", "DELETE"})
ROTAS_PUBLICAS_SAUDE = frozenset({"/health", "/api/saude"})
ENVS_TOKEN_API = ("REDLINE_EXP_API_TOKEN", "REDLINE_API_TOKEN")
CABECALHOS_CORS_PERMITIDOS = (
    "Content-Type, Authorization, X-API-Key, Anthropic-Version, Anthropic-Beta, "
    "OpenAI-Organization, OpenAI-Project, X-Stainless-Lang, X-Stainless-Package-Version"
)
ERROS_DESCONEXAO = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
MENSAGEM_CORPO_GRANDE = "request body too large"


class _ErroCorpoHTTP(ValueError):
    """Erro de enquadramento ou leitura do corpo HTTP com código de status explícito (400, 413 ou 501)."""

    def __init__(self, status: int, mensagem: str) -> None:
        super().__init__(mensagem)
        self.status = int(status)


def _obter_cabecalhos(headers, nome: str) -> list[str]:
    """Retorna todas as ocorrências de um cabeçalho HTTP (suporta `HTTPMessage` e mapeamentos em testes)."""
    if hasattr(headers, "get_all"):
        return list(headers.get_all(nome) or [])
    val = headers.get(nome)
    return [] if val is None else [val]


def corpo_erro(caminho: str, status: int, mensagem: str) -> dict:
    """Monta o corpo JSON de um erro do núcleo no formato da API do caminho.

    @param caminho Caminho da requisição.
    @param status Código HTTP do erro.
    @param mensagem Mensagem legível.
    @return Corpo de erro Anthropic, OpenAI ou do painel.
    @llmdoc Erros de negócio de cada API são dos tradutores; aqui só os que o núcleo produz antes ou fora da rota.
    """
    if caminho.startswith("/v1/messages"):
        tipos = {
            400: "invalid_request_error",
            401: "authentication_error",
            403: "permission_error",
            404: "not_found_error",
            405: "invalid_request_error",
            413: "request_too_large",
            500: "api_error",
        }
        return {"type": "error", "error": {"type": tipos.get(status, "api_error"), "message": mensagem}}
    if caminho.startswith("/v1/"):
        tipos_openai = {
            401: "authentication_error",
            403: "permission_error",
        }
        tipo = "server_error" if status >= 500 else tipos_openai.get(status, "invalid_request_error")
        return {"error": {"message": mensagem, "type": tipo, "param": None, "code": None}}
    return {"error": mensagem}


def bloco_sse_erro(caminho: str, mensagem: str) -> str:
    """Monta o bloco SSE de erro emitido quando a rota falha no meio do fluxo.

    @param caminho Caminho da requisição.
    @param mensagem Mensagem legível.
    @return Bloco SSE completo, terminado em linha vazia.
    @llmdoc Anthropic usa `event: error`; OpenAI e o painel recebem só `data:` com o corpo de erro.
    """
    corpo = json.dumps(corpo_erro(caminho, 500, mensagem), ensure_ascii=False)
    if caminho.startswith("/v1/messages"):
        return f"event: error\ndata: {corpo}\n\n"
    return f"data: {corpo}\n\n"


def normalizar_host(valor: str | None) -> str:
    """Extrai o nome de host ou IP em minúsculas sem porta e sem colchetes IPv6.

    @param valor Cabeçalho `Host` ou endereço de bind (ex.: `"203.0.113.10:8080"`, `"[::1]:8080"`).
    @return Host normalizado em minúsculas, ou string vazia se ausente/malformado.
    @llmdoc Recusa caracteres de controle, espaços, `@` ou `/` para evitar bypass de validação de cabeçalho `Host`.
    """
    if not valor or not isinstance(valor, str):
        return ""
    texto = valor.strip().lower()
    if not texto or any(c in texto for c in (" ", "\t", "\r", "\n", "/", "@", "\\")):
        return ""
    if texto.startswith("["):
        fechamento = texto.find("]")
        if fechamento < 0:
            return ""
        interno = texto[1:fechamento]
        resto = texto[fechamento + 1:]
        if resto and (not resto.startswith(":") or not resto[1:].isdecimal()):
            return ""
        return interno
    # IPv6 sem colchetes (ex.: "::1" ou "::" passado como endereço de bind) tem mais de um ':'.
    if texto.count(":") > 1:
        return texto
    if ":" in texto:
        host, porta = texto.rsplit(":", 1)
        if not porta.isdecimal():
            return ""
        return host
    return texto


def eh_endereco_loopback(endereco: str) -> bool:
    """Diz se um endereço de bind é estritamente loopback local (`127.0.0.1`, `localhost` ou `::1`).

    @param endereco Endereço de escuta informado ao servidor.
    @return True apenas para loopback local.
    @llmdoc Qualquer outro endereço (inclusive `0.0.0.0`, `::` ou IP de rede) é tratado como bind externo.
    """
    return normalizar_host(endereco) in HOSTS_LOOPBACK


def normalizar_origem(origem: str | None) -> str:
    """Normaliza uma origem `esquema://host[:porta]` para comparação exata.

    @param origem Valor do cabeçalho `Origin` ou entrada de `--origens-permitidas`.
    @return Origem canônica em minúsculas sem barra final, ou string vazia se inválida.
    @llmdoc Aceita somente esquemas `http` e `https` com hostname válido e sem caminho/consulta/fragmento.
    """
    if not origem or not isinstance(origem, str):
        return ""
    texto = origem.strip().rstrip("/")
    if not texto:
        return ""
    try:
        partes = urlsplit(texto)
    except ValueError:
        return ""
    esquema = partes.scheme.lower()
    host = (partes.hostname or "").lower()
    if esquema not in ("http", "https") or not host:
        return ""
    if partes.path not in ("", "/") or partes.query or partes.fragment:
        return ""
    try:
        porta = partes.port
    except ValueError:
        return ""
    host_fmt = f"[{host}]" if ":" in host else host
    if porta is None or (esquema == "http" and porta == 80) or (esquema == "https" and porta == 443):
        return f"{esquema}://{host_fmt}"
    return f"{esquema}://{host_fmt}:{porta}"


def _normalizar_lista_str(itens: Iterable[str] | str | None) -> list[str]:
    """Converte string CSV ou iterável de strings em lista de textos não vazios.

    @param itens String CSV, iterável de strings, ou None.
    @return Lista de strings sem espaços laterais.
    @throws ValueError Se o tipo não for None, str ou iterável de strings.
    @llmdoc Auxiliar comum de `hosts_permitidos` e `origens_permitidas`.
    """
    if itens is None:
        return []
    if isinstance(itens, str):
        return [p.strip() for p in itens.split(",") if p.strip()]
    saida: list[str] = []
    for item in itens:
        if not isinstance(item, str):
            raise ValueError(f"expected text in the security list, got: {type(item).__name__}")
        limpo = item.strip()
        if limpo:
            saida.append(limpo)
    return saida


def resolver_token_api(token_api: str | None = None, token_arquivo: str | os.PathLike[str] | None = None) -> str | None:
    """Resolve o token API configurado por parâmetro, arquivo ou variável de ambiente.

    @param token_api Token passado diretamente (prioridade 1).
    @param token_arquivo Caminho de arquivo de token (prioridade 2; fail-loud se ausente ou vazio).
    @return Token não vazio, ou None se autenticação não estiver habilitada.
    @throws ValueError Se `token_api` for vazio explícito ou `token_arquivo` estiver vazio; OSError se ilegível.
    @llmdoc Quando nenhum argumento é passado, consulta `REDLINE_EXP_API_TOKEN` e `REDLINE_API_TOKEN`.
    """
    if token_api is not None:
        limpo = str(token_api).strip()
        if not limpo:
            raise ValueError("token_api cannot be empty when given explicitly")
        return limpo
    if token_arquivo is not None:
        caminho = Path(token_arquivo)
        conteudo = caminho.read_text(encoding="utf-8").strip()
        if not conteudo:
            raise ValueError(f"empty token file: {caminho}")
        return conteudo
    for nome_env in ENVS_TOKEN_API:
        valor = os.environ.get(nome_env, "").strip()
        if valor:
            return valor
    return None


def validar_politica_exposicao(
    endereco: str,
    permitir_externo: bool = False,
    hosts_permitidos: Iterable[str] | str | None = None,
    origens_permitidas: Iterable[str] | str | None = None,
    validar_host: bool | None = None,
    token_api: str | None = None,
    permitir_sem_token: bool = False,
) -> dict:
    """Valida a política de bind fail-closed e devolve whitelists normalizadas de `Host` e `Origin`.

    @param endereco Endereço de escuta informado ao servidor.
    @param permitir_externo True para autorizar bind fora de loopback.
    @param hosts_permitidos Lista ou CSV de hosts/IPs permitidos no cabeçalho `Host`.
    @param origens_permitidas Lista ou CSV de origens permitidas no cabeçalho `Origin`.
    @param validar_host Força ligar/desligar a validação estrita de `Host` (None usa padrão seguro).
    @param token_api Token API efetivo (obrigatório em bind externo, salvo `permitir_sem_token=True`).
    @param permitir_sem_token Opt-in explícito para permitir bind externo sem token (padrão False, fail-closed).
    @return Dicionário com `modo_externo`, `hosts_permitidos` (frozenset), `origens_permitidas` (frozenset|None)
            e `validar_host` (bool).
    @throws ValueError Se bind externo for tentado sem `permitir_externo`, sem `token_api` (quando
            `permitir_sem_token=False`), ou se `0.0.0.0`/`::` com `permitir_externo` não trouxer
            `hosts_permitidos` explícito, ou se houver entrada malformada.
    @llmdoc Implementa fail-closed: nunca permite escuta externa sem autorização explícita, sem API key
            (salvo `permitir_sem_token=True`) nem `0.0.0.0`/`::` sem whitelist de `Host` anti-DNS-rebinding.
    """
    endereco_norm = normalizar_host(endereco) if endereco else ""
    eh_loopback = eh_endereco_loopback(endereco)
    hosts_brutos = _normalizar_lista_str(hosts_permitidos)
    hosts_norm = frozenset(h for h in (normalizar_host(item) for item in hosts_brutos) if h)
    if hosts_brutos and len(hosts_norm) != len(set(hosts_brutos)):
        # Confere se algum item era inválido (virou string vazia).
        invalidos = [item for item in hosts_brutos if not normalizar_host(item)]
        if invalidos:
            raise ValueError(f"invalid entry in hosts_permitidos: {invalidos!r}")

    origens_brutas = _normalizar_lista_str(origens_permitidas)
    origens_norm: frozenset[str] | None = None
    if origens_permitidas is not None:
        origens_invalidas = [item for item in origens_brutas if not normalizar_origem(item)]
        if origens_invalidas:
            raise ValueError(f"invalid entry in origens_permitidas: {origens_invalidas!r}")
        origens_norm = frozenset(normalizar_origem(item) for item in origens_brutas)

    if not eh_loopback:
        if not permitir_externo:
            raise ValueError(
                f"External bind refused (fail-closed) for {endereco!r}: listening outside loopback requires "
                "--permitir-externo and an explicit firewall rule restricting port 8080."
            )
        if endereco_norm in ENDERECOS_CURINGA:
            if not hosts_norm:
                raise ValueError(
                    f"Bind on wildcard address {endereco!r} with --permitir-externo requires an explicit "
                    "--hosts-permitidos (e.g. --hosts-permitidos 127.0.0.1,localhost,203.0.113.10) for "
                    "anti-DNS-rebinding protection."
                )
            hosts_efetivos = hosts_norm
        else:
            hosts_efetivos = hosts_norm if hosts_norm else (HOSTS_LOOPBACK | {endereco_norm})
        token_valido = isinstance(token_api, str) and bool(token_api.strip())
        if not token_valido and not permitir_sem_token:
            raise ValueError(
                f"External bind refused (fail-closed) for {endereco!r}: listening outside loopback requires "
                "an authentication token (--token-arquivo or REDLINE_EXP_API_TOKEN/REDLINE_API_TOKEN), "
                "unless permitir_sem_token=True is given explicitly."
            )
        return {
            "modo_externo": True,
            "hosts_permitidos": hosts_efetivos,
            "origens_permitidas": origens_norm,
            "validar_host": True if validar_host is None else bool(validar_host),
        }

    hosts_efetivos = hosts_norm if hosts_norm else HOSTS_LOOPBACK
    if validar_host is None:
        # Mesmo em loopback padrão, valida `Host` contra `HOSTS_LOOPBACK` para bloquear DNS rebinding em `/api/*`.
        validar_host_efetivo = True
    else:
        validar_host_efetivo = bool(validar_host)
    return {
        "modo_externo": bool(permitir_externo),
        "hosts_permitidos": hosts_efetivos,
        "origens_permitidas": origens_norm,
        "validar_host": validar_host_efetivo,
    }


def origem_permitida(origem: str | None) -> bool:
    """Diz se a origem do navegador pode receber cabeçalhos CORS no modo local padrão.

    @param origem Valor do cabeçalho `Origin`, ou None.
    @return Verdadeiro só para http(s) em localhost, 127.0.0.1 ou [::1], em qualquer porta.
    @llmdoc O servidor local permite apenas origens de loopback; origens públicas ficam sem CORS.
    """
    if not origem:
        return False
    try:
        partes = urlsplit(origem)
        return partes.scheme in ("http", "https") and partes.hostname in HOSTS_CORS
    except ValueError:
        return False


def recusa_solicitacao_local(contexto: dict, acao: str) -> dict | None:
    """Guardas anti-CSRF das rotas que mudam o motor (troca de modelo/perfil e partida do motor).

    @param contexto Contexto da requisição (cabeçalhos em minúsculas).
    @param acao Ação em inglês para a mensagem (ex.: `switch models`).
    @return Resposta 403 ou 415 com `{"erro": ...}` quando uma guarda recusa; None quando o pedido pode seguir.
    @llmdoc Respeita `origem_autorizada` do servidor (inclusive em bind externo) e exige JSON + `X-Solicitacao-Local: 1`.
    """
    cab = contexto.get("cabecalhos") or {}
    origem = cab.get("origin")
    validador_origem = contexto.get("origem_autorizada") or origem_permitida
    if origem is not None and not validador_origem(origem):
        return {"status": 403, "cabecalhos": {}, "json": {"error": f"origin not allowed to {acao}"}}
    if (cab.get("sec-fetch-site") or "").strip().lower() == "cross-site":
        return {"status": 403, "cabecalhos": {}, "json": {"error": "cross-site request refused"}}
    tipo_conteudo = (cab.get("content-type") or "").split(";")[0].strip().lower()
    if tipo_conteudo != "application/json":
        return {"status": 415, "cabecalhos": {}, "json": {"error": "Content-Type must be application/json"}}
    if (cab.get("x-solicitacao-local") or "").strip() != "1":
        return {"status": 403, "cabecalhos": {},
                "json": {"error": f"the X-Solicitacao-Local: 1 header is required to {acao}"}}
    return None


class ManipuladorREDLINE(BaseHTTPRequestHandler):
    """Manipulador de cada requisição HTTP.

    @llmdoc HTTP/1.1 com `Content-Length` nas respostas fechadas; SSE fecha a conexão ao terminar.
    """

    protocol_version = "HTTP/1.1"
    server_version = "REDLINE"
    disable_nagle_algorithm = True

    def log_message(self, formato: str, *argumentos) -> None:
        """Escreve o log de acesso, a menos que o servidor esteja silencioso.

        @param formato Formato do `BaseHTTPRequestHandler`.
        @param argumentos Argumentos do formato.
        @return None
        @llmdoc Os testes ligam `silencioso` para não poluir a saída.
        """
        if not self.server.silencioso:
            super().log_message(formato, *argumentos)

    def do_GET(self) -> None:
        """Atende GET.

        @return None
        @llmdoc Delegado ao despacho comum.
        """
        self._despachar()

    def do_POST(self) -> None:
        """Atende POST.

        @return None
        @llmdoc Delegado ao despacho comum.
        """
        self._despachar()

    def do_PUT(self) -> None:
        """Atende PUT.

        @return None
        @llmdoc Delegado ao despacho comum (sem rota hoje, devolve 404 ou 405).
        """
        self._despachar()

    def do_DELETE(self) -> None:
        """Atende DELETE.

        @return None
        @llmdoc Delegado ao despacho comum (sem rota hoje, devolve 404 ou 405).
        """
        self._despachar()

    def do_OPTIONS(self) -> None:
        """Responde o preflight CORS, aplicando validação de `Host` quando ativa.

        @return None
        @llmdoc 204 com os métodos e cabeçalhos aceitos; a origem só é ecoada se autorizada pela política do servidor.
        """
        caminho = urlsplit(self.path).path or "/"
        if self.server.validar_host and not self.server.host_autorizado(self.headers.get("Host")):
            self.close_connection = True
            self._escrever_json(403, {}, corpo_erro(caminho, 403, "Host header not allowed"))
            return
        self.send_response(204)
        self._enviar_cors()
        if self.server.origem_autorizada(self.headers.get("Origin")):
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
            pedidos = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers", pedidos or CABECALHOS_CORS_PERMITIDOS)
            self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _enviar_cors(self) -> None:
        """Acrescenta os cabeçalhos CORS da resposta corrente.

        @return None
        @llmdoc Ecoa apenas origens autorizadas pela política do servidor e manda `Vary: Origin`.
        """
        origem = self.headers.get("Origin")
        if self.server.origem_autorizada(origem):
            self.send_header("Access-Control-Allow-Origin", origem)
            self.send_header("Vary", "Origin")

    def _verificar_seguranca(self, caminho: str) -> bool:
        """Executa as guardas de `Host`, `Origin` (anti-CSRF) e autenticação por API key antes da rota.

        @param caminho Caminho da requisição.
        @return True se a requisição passou em todas as verificações; False após já enviar 401/403 JSON.
        @llmdoc Marca `close_connection = True` em recusas antes da leitura do corpo para preservar HTTP/1.1.
        """
        if self.server.validar_host and not self.server.host_autorizado(self.headers.get("Host")):
            self.close_connection = True
            self._escrever_json(
                403,
                {},
                corpo_erro(caminho, 403, "Host header not allowed"),
            )
            return False
        if self.command in METODOS_MUTAVEIS:
            origem = self.headers.get("Origin")
            if origem is not None and not self.server.origem_autorizada(origem):
                self.close_connection = True
                self._escrever_json(403, {}, corpo_erro(caminho, 403, "origin not allowed"))
                return False
        if self.server.exige_autenticacao(caminho):
            if not self.server.token_autorizado(self.headers.get("Authorization"), self.headers.get("X-API-Key")):
                self.close_connection = True
                self._escrever_json(
                    401,
                    {"WWW-Authenticate": "Bearer"},
                    corpo_erro(
                        caminho,
                        401,
                        "authentication required: provide a valid Authorization: Bearer or X-API-Key",
                    ),
                )
                return False
        return True

    def _ler_corpo(self) -> bytes:
        """Lê o corpo cru da requisição conforme RFC 9112 §6.3 e §7.1 (enquadramento estrito).

        @return Bytes do corpo (vazio se não houver).
        @throws _ErroCorpoHTTP Com status 400 (sintaxe/conflito/CRLF), 413 (limite) ou 501 (`Transfer-Encoding` não suportado).
        @llmdoc Recusa conflito `Transfer-Encoding` + `Content-Length`, `Content-Length` duplicado divergente ou não-dígito
                (`^[0-9]+$`), `Transfer-Encoding` desconhecido/malformado e chunk sem terminador exato `\\r\\n`.
        """
        te_vals = _obter_cabecalhos(self.headers, "Transfer-Encoding")
        cl_vals = _obter_cabecalhos(self.headers, "Content-Length")

        if te_vals:
            if cl_vals:
                raise _ErroCorpoHTTP(400, "conflicting Transfer-Encoding and Content-Length headers")
            codings: list[str] = []
            for bruto in te_vals:
                for p in bruto.split(","):
                    tok = p.strip(" \t").lower()
                    if not tok:
                        raise _ErroCorpoHTTP(400, "invalid Transfer-Encoding header")
                    codings.append(tok)
            if not codings:
                raise _ErroCorpoHTTP(400, "empty Transfer-Encoding header")
            # RFC 9112 §6.1/§6.3: `chunked` não pode repetir nem aparecer fora da posição final.
            if codings.count("chunked") > 1 or ("chunked" in codings and codings[-1] != "chunked"):
                raise _ErroCorpoHTTP(400, "invalid Transfer-Encoding sequence")
            if codings != ["chunked"]:
                raise _ErroCorpoHTTP(501, f"unsupported Transfer-Encoding: {', '.join(codings)}")

            partes: list[bytes] = []
            total = 0
            while True:
                linha_raw = self.rfile.readline(1024)
                if not linha_raw or not linha_raw.endswith(b"\r\n"):
                    raise _ErroCorpoHTTP(400, "invalid chunk size line")
                linha = linha_raw[:-2]
                bruto_tam = linha.split(b";", 1)[0].strip(b" \t")
                if not re.fullmatch(rb"[0-9a-fA-F]+", bruto_tam):
                    raise _ErroCorpoHTTP(400, "invalid chunk size")
                tamanho = int(bruto_tam, 16)
                if tamanho == 0:
                    while True:
                        trailer = self.rfile.readline(1024)
                        if not trailer or not trailer.endswith(b"\r\n"):
                            raise _ErroCorpoHTTP(400, "invalid chunk trailer")
                        if trailer == b"\r\n":
                            break
                    break
                total += tamanho
                if total > LIMITE_CORPO_BYTES:
                    raise _ErroCorpoHTTP(413, MENSAGEM_CORPO_GRANDE)
                dados = self.rfile.read(tamanho)
                if len(dados) != tamanho:
                    raise _ErroCorpoHTTP(400, "incomplete chunk data")
                term = self.rfile.readline(1024)
                if term != b"\r\n":
                    raise _ErroCorpoHTTP(400, "missing CRLF after chunk data")
                partes.append(dados)
            return b"".join(partes)

        if not cl_vals:
            return b""

        tamanhos: list[int] = []
        for bruto in cl_vals:
            for item in bruto.split(","):
                limpo = item.strip(" \t")
                if not re.fullmatch(r"[0-9]+", limpo):
                    raise _ErroCorpoHTTP(400, "invalid Content-Length header")
                tamanhos.append(int(limpo, 10))
        if not tamanhos or len(set(tamanhos)) != 1:
            raise _ErroCorpoHTTP(400, "conflicting Content-Length headers")
        tamanho = tamanhos[0]
        if tamanho > LIMITE_CORPO_BYTES:
            raise _ErroCorpoHTTP(413, MENSAGEM_CORPO_GRANDE)
        if tamanho == 0:
            return b""
        corpo = self.rfile.read(tamanho)
        if len(corpo) != tamanho:
            raise _ErroCorpoHTTP(400, "incomplete request body")
        return corpo

    def _despachar(self) -> None:
        """Resolve a rota, aplica guardas de segurança, chama a função e escreve a resposta.

        @return None
        @llmdoc Exceção da rota vira 500 no formato da API; o traceback vai para o stderr.
        """
        partes = urlsplit(self.path)
        caminho = partes.path or "/"
        if not self._verificar_seguranca(caminho):
            return
        funcao, existe = self.server.rotas.resolver(self.command, caminho)
        try:
            corpo_cru = self._ler_corpo()
        except ValueError as erro:
            self.close_connection = True
            if isinstance(erro, _ErroCorpoHTTP):
                status = erro.status
            else:
                status = 413 if str(erro) == MENSAGEM_CORPO_GRANDE else 400
            self._escrever_json(status, {}, corpo_erro(caminho, status, f"unreadable request body: {erro}"))
            return
        if funcao is None:
            if existe:
                permitidos = ", ".join(self.server.rotas.metodos(caminho))
                self._escrever_json(405, {"Allow": permitidos},
                                    corpo_erro(caminho, 405, f"method {self.command} not allowed on {caminho}"))
            else:
                self._escrever_json(404, {}, corpo_erro(caminho, 404, f"no such route: {self.command} {caminho}"))
            return
        corpo = None
        if corpo_cru.strip():
            try:
                corpo = json.loads(corpo_cru.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as erro:
                self._escrever_json(400, {}, corpo_erro(caminho, 400, f"invalid JSON body: {erro}"))
                return
        consulta = {chave: valores[-1] for chave, valores in parse_qs(partes.query, keep_blank_values=True).items()}
        contexto = {
            "corpo": corpo,
            "cabecalhos": {chave.lower(): valor for chave, valor in self.headers.items()},
            "consulta": consulta,
            "motor": self.server.motor,
            "registro": self.server.registro,
            "controlador_modelos": self.server.controlador_modelos,
            "amostrador_vazao": self.server.amostrador_vazao,
            "origem_autorizada": self.server.origem_autorizada,
            "metodo": self.command,
            "caminho": caminho,
        }
        try:
            resposta = funcao(contexto)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._escrever_json(500, {}, corpo_erro(caminho, 500, "internal server error"))
            return
        if not isinstance(resposta, dict) or "status" not in resposta:
            self._escrever_json(500, {}, corpo_erro(caminho, 500, "route returned a response outside the contract"))
            return
        cabecalhos = resposta.get("cabecalhos") or {}
        if "sse" in resposta:
            self._escrever_sse(resposta["status"], cabecalhos, resposta["sse"], caminho)
        elif "bytes" in resposta:
            self._escrever_bytes(resposta["status"], cabecalhos, resposta["bytes"])
        else:
            self._escrever_json(resposta["status"], cabecalhos, resposta.get("json"))

    def _escrever_bytes(self, status: int, cabecalhos: dict, conteudo: bytes) -> None:
        """Escreve uma resposta fechada com `Content-Length`.

        @param status Código HTTP.
        @param cabecalhos Cabeçalhos da rota.
        @param conteudo Corpo pronto.
        @return None
        @llmdoc Desconexão do cliente durante a escrita é ignorada (não há mais a quem responder).
        """
        try:
            self.send_response(status)
            for chave, valor in cabecalhos.items():
                self.send_header(chave, str(valor))
            self._enviar_cors()
            self.send_header("Content-Length", str(len(conteudo)))
            self.end_headers()
            self.wfile.write(conteudo)
        except ERROS_DESCONEXAO:
            self.close_connection = True

    def _escrever_json(self, status: int, cabecalhos: dict, objeto) -> None:
        """Serializa e escreve uma resposta JSON, registrando motivo resumido em status 4xx/5xx.

        @param status Código HTTP.
        @param cabecalhos Cabeçalhos da rota.
        @param objeto Objeto serializável em JSON.
        @return None
        @llmdoc UTF-8 sem escapar acentos; `Content-Type` padrão `application/json` se a rota não mandar outro.
                Quando `status >= 400`, registra via `log_message` (respeitando `silencioso`) apenas o caminho
                sem query string e o tipo/código sanitizado do erro (sem dados livres do cliente nem segredos).
        """
        if status >= 400 and isinstance(objeto, dict):
            categoria = ""
            bloco_erro = objeto.get("error")
            if isinstance(bloco_erro, dict):
                categoria = str(bloco_erro.get("type") or bloco_erro.get("code") or "error")
            elif isinstance(objeto.get("error"), str):
                categoria = str(objeto.get("code") or objeto.get("type") or "api_error")
            if categoria:
                categoria = re.sub(r"[^a-zA-Z0-9_.-]+", "_", categoria)[:80]
                caminho_log = (self.path or "/").split("?", 1)[0]
                self.log_message("HTTP %d %s %s -> %s", status, self.command, caminho_log, categoria)
        cabecalhos = dict(cabecalhos)
        if not any(chave.lower() == "content-type" for chave in cabecalhos):
            cabecalhos["Content-Type"] = "application/json; charset=utf-8"
        conteudo = json.dumps(objeto, ensure_ascii=False).encode("utf-8")
        self._escrever_bytes(status, cabecalhos, conteudo)

    def _escrever_sse(self, status: int, cabecalhos: dict, blocos: Iterator, caminho: str) -> None:
        """Escreve um fluxo SSE, enviando cada bloco assim que a rota o produz.

        @param status Código HTTP.
        @param cabecalhos Cabeçalhos da rota.
        @param blocos Iterador de blocos SSE completos (str ou bytes).
        @param caminho Caminho da requisição, para o formato do erro no meio do fluxo.
        @return None
        @llmdoc Ao detectar desconexão, para de iterar; o `finally` fecha o iterador da rota, que fecha
                a geração no motor e libera a fila. A conexão termina no fim do fluxo.
        """
        self.close_connection = True
        try:
            self.send_response(status)
            for chave, valor in cabecalhos.items():
                if chave.lower() not in ("content-length", "content-type"):
                    self.send_header(chave, str(valor))
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self._enviar_cors()
            self.end_headers()
            self.wfile.flush()
            try:
                for bloco in blocos:
                    dados = bloco.encode("utf-8") if isinstance(bloco, str) else bloco
                    self.wfile.write(dados)
                    self.wfile.flush()
            except ERROS_DESCONEXAO:
                raise
            except Exception as erro:
                traceback.print_exc(file=sys.stderr)
                self.wfile.write(bloco_sse_erro(caminho, f"internal error in the stream: {erro}").encode("utf-8"))
                self.wfile.flush()
        except ERROS_DESCONEXAO:
            pass
        finally:
            fechar = getattr(blocos, "close", None)
            if fechar is not None:
                fechar()


class ServidorREDLINE(ThreadingHTTPServer):
    """Servidor HTTP multithread com motor, registro, rotas e guardas de exposição externa.

    @llmdoc No Windows desliga `SO_REUSEADDR`, que lá permitiria dois servidores na mesma porta.
            Aplica política fail-closed de bind externo, whitelist de `Host`, whitelist de `Origin`
            e autenticação opcional via `hmac.compare_digest` antes de abrir o socket.
    """

    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(
        self,
        endereco: str,
        porta: int,
        motor,
        registro,
        rotas,
        silencioso: bool = False,
        controlador_modelos: ControladorTrocaModelo | None = None,
        amostrador_vazao: AmostradorVazao | None = None,
        permitir_externo: bool = False,
        hosts_permitidos: Iterable[str] | str | None = None,
        origens_permitidas: Iterable[str] | str | None = None,
        token_api: str | None = None,
        token_arquivo: str | os.PathLike[str] | None = None,
        validar_host: bool | None = None,
        permitir_sem_token: bool = False,
    ) -> None:
        """Valida a política de segurança, abre o socket e guarda as dependências compartilhadas.

        @param endereco Endereço IP de escuta (IPv4 ou IPv6).
        @param porta Porta TCP; 0 escolhe uma porta livre.
        @param motor Motor atrás da fila (`FilaMultiplexada`).
        @param registro Registro de métricas.
        @param rotas Tabela de rotas.
        @param silencioso Desliga o log de acesso.
        @param controlador_modelos Controlador do catálogo real e da troca de modelo (opcional).
        @param permitir_externo Permite bind fora de loopback quando True (padrão False, fail-closed).
        @param hosts_permitidos Lista/CSV de hosts/IPs aceitos no cabeçalho `Host`.
        @param origens_permitidas Lista/CSV de origens aceitas no cabeçalho `Origin`.
        @param token_api Token Bearer/`X-API-Key` explícito (opcional em loopback; obrigatório em bind externo).
        @param token_arquivo Caminho de arquivo contendo o token API (opcional).
        @param validar_host Força ligar/desligar a validação estrita de `Host` (opcional).
        @param permitir_sem_token Opt-in explícito para permitir bind externo sem API key (padrão False).
        @return None
        @throws ValueError Se o bind externo violar a política fail-closed; OSError se a porta estiver ocupada.
        @llmdoc A família do socket segue o endereço (IPv6 se houver `:`). A política é validada antes de
                `super().__init__` para nunca abrir a porta quando o bind for recusado.
        """
        token_resolvido = resolver_token_api(token_api=token_api, token_arquivo=token_arquivo)
        politica = validar_politica_exposicao(
            endereco,
            permitir_externo=permitir_externo,
            hosts_permitidos=hosts_permitidos,
            origens_permitidas=origens_permitidas,
            validar_host=validar_host,
            token_api=token_resolvido,
            permitir_sem_token=permitir_sem_token,
        )
        self._token_api = token_resolvido
        self.modo_externo: bool = politica["modo_externo"]
        self.hosts_permitidos: frozenset[str] = politica["hosts_permitidos"]
        self.origens_permitidas: frozenset[str] | None = politica["origens_permitidas"]
        self.validar_host: bool = politica["validar_host"]
        if ":" in endereco:
            self.address_family = socket.AF_INET6
        self.motor = motor
        self.registro = registro
        self.rotas = rotas
        self.silencioso = silencioso
        self.controlador_modelos = controlador_modelos or ControladorTrocaModelo()
        self.amostrador_vazao = amostrador_vazao
        if hasattr(motor, "definir_dica_contexto"):
            motor.definir_dica_contexto(self.controlador_modelos.dica_contexto)
        super().__init__((endereco, porta), ManipuladorREDLINE)

    def server_close(self) -> None:
        """Fecha o socket e para o amostrador da vazão ao vivo.

        @return None
        @llmdoc Contrato do `socketserver`; a thread do amostrador não sobrevive ao servidor.
        """
        try:
            super().server_close()
        finally:
            if self.amostrador_vazao is not None:
                self.amostrador_vazao.parar()

    def host_autorizado(self, cabecalho_host: str | None) -> bool:
        """Verifica se o cabeçalho `Host` (sem porta) está na whitelist configurada.

        @param cabecalho_host Valor cru do cabeçalho HTTP `Host`.
        @return True se o host normalizado pertencer a `self.hosts_permitidos`.
        @llmdoc Proteção anti-DNS-rebinding em todas as requisições quando `validar_host` está ativo.
        """
        host = normalizar_host(cabecalho_host)
        return bool(host) and host in self.hosts_permitidos

    def origem_autorizada(self, origem: str | None) -> bool:
        """Verifica se o cabeçalho `Origin` está autorizado para CORS e rotas mutáveis.

        @param origem Valor cru do cabeçalho HTTP `Origin`.
        @return True se a origem for permitida pela política local ou por `origens_permitidas`.
        @llmdoc Em modo externo com `origens_permitidas` explícito, exige correspondência exata da origem;
                sem `origens_permitidas`, exige hostname pertencente a `hosts_permitidos`. Em loopback padrão,
                mantém `origem_permitida` (`localhost`, `127.0.0.1`, `::1`).
        """
        if not origem:
            return False
        norm = normalizar_origem(origem)
        if not norm:
            return False
        if self.origens_permitidas is not None:
            if norm in self.origens_permitidas:
                return True
            if not self.modo_externo:
                return origem_permitida(origem)
            return False
        if not self.modo_externo:
            return origem_permitida(origem)
        try:
            partes = urlsplit(norm)
        except ValueError:
            return False
        host_origem = normalizar_host(partes.hostname)
        return bool(host_origem) and host_origem in self.hosts_permitidos

    def exige_autenticacao(self, caminho: str) -> bool:
        """Indica se o caminho exige autenticação por API key quando um token está configurado.

        @param caminho Caminho da requisição HTTP.
        @return True para `/v1/*` e `/api/*` (exceto rotas de saúde públicas `/health` e `/api/saude`).
        @llmdoc Sem token configurado, devolve False (compatibilidade total com o uso local padrão).
        """
        if not self._token_api:
            return False
        if caminho in ROTAS_PUBLICAS_SAUDE:
            return False
        return caminho.startswith("/v1/") or caminho.startswith("/api/")

    def token_autorizado(self, cabecalho_auth: str | None, cabecalho_chave: str | None) -> bool:
        """Valida `Authorization: Bearer <token>` ou `X-API-Key: <token>` usando `hmac.compare_digest`.

        @param cabecalho_auth Valor do cabeçalho `Authorization`, ou None.
        @param cabecalho_chave Valor do cabeçalho `X-API-Key`, ou None.
        @return True se ao menos um dos cabeçalhos trouxer o token exato em tempo constante.
        @llmdoc Usa comparação em tempo constante (`hmac.compare_digest`) sobre bytes UTF-8 para evitar timing attack.
        """
        if not self._token_api:
            return True
        esperado = self._token_api.encode("utf-8")
        candidatos: list[str] = []
        if isinstance(cabecalho_auth, str):
            texto = cabecalho_auth.strip()
            if texto.lower().startswith("bearer "):
                token_bearer = texto[7:].strip()
                if token_bearer:
                    candidatos.append(token_bearer)
        if isinstance(cabecalho_chave, str):
            chave = cabecalho_chave.strip()
            if chave:
                candidatos.append(chave)
        return any(hmac.compare_digest(candidato.encode("utf-8"), esperado) for candidato in candidatos)


def registrar_rotas_api(rotas, intervalo_metricas_s: float = 1.0, fontes_sistema=None) -> None:
    """Registra as rotas JSON e SSE do painel.

    @param rotas Tabela de rotas.
    @param intervalo_metricas_s Intervalo entre eventos do SSE `/api/metricas`.
    @param fontes_sistema Função opcional que descreve as fontes de telemetria disponíveis.
    @return None
    @llmdoc O SSE mantém os campos existentes e acrescenta tempo no ar e fontes do coletor, se disponível.
    """
    iniciado = time.monotonic()

    def estado(contexto: dict) -> dict:
        """Devolve o estado do motor com a fila do núcleo.

        @param contexto Contexto da requisição.
        @return Resposta JSON com `estado()` mais `active_profile` e `model_switch`.
        @llmdoc `GET /api/estado`.
        """
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()
        return {"status": 200, "cabecalhos": {}, "json": controlador.estado_publico(contexto["motor"].estado())}

    def metricas(contexto: dict) -> dict:
        """Abre o fluxo SSE de métricas, um evento por intervalo.

        @param contexto Contexto da requisição.
        @return Resposta SSE infinita; termina quando o cliente desconecta.
        @llmdoc `GET /api/metricas`; inclui `live_throughput` quando o amostrador está ativo.
        """
        motor = contexto["motor"]
        registro = contexto["registro"]
        amostrador = contexto.get("amostrador_vazao")
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()

        def blocos() -> Iterator[str]:
            """Produz um bloco SSE `metricas` por intervalo.

            @return Iterador infinito de blocos SSE.
            @llmdoc Encerrado pelo núcleo ao fechar o gerador depois da desconexão.
            """
            while True:
                dados = {
                    "snapshot": registro.instantaneo(),
                    "state": controlador.estado_publico(motor.estado()),
                    "token_split": registro.razao_tokens(),
                    "uptime_s": time.monotonic() - iniciado,
                }
                if fontes_sistema is not None:
                    dados["system_sources"] = fontes_sistema()
                if amostrador is not None:
                    dados["live_throughput"] = amostrador.retrato()
                yield f"event: metricas\ndata: {json.dumps(dados, ensure_ascii=False)}\n\n"
                time.sleep(intervalo_metricas_s)

        return {"status": 200, "cabecalhos": {}, "sse": blocos()}

    def historico(contexto: dict) -> dict:
        """Devolve o histórico agregado de uma janela.

        @param contexto Contexto da requisição, com `janela` opcional na consulta (padrão `1h`).
        @return Resposta JSON com `historico(janela)`, ou 400 com janela inválida.
        @llmdoc `GET /api/historico?janela=1h`.
        """
        janela = contexto["consulta"].get("janela", "1h")
        if janela not in JANELAS_HISTORICO:
            return {"status": 400, "cabecalhos": {},
                    "json": {"error": f"invalid window: {janela}; use {', '.join(JANELAS_HISTORICO)}"}}
        return {"status": 200, "cabecalhos": {}, "json": contexto["registro"].historico(janela)}

    def requisicoes(contexto: dict) -> dict:
        """Devolve as últimas requisições registradas.

        @param contexto Contexto da requisição, com `limite` opcional na consulta (padrão 50, máximo 1000).
        @return Resposta JSON com a lista de `requisicoes(limite)`, ou 400 com limite inválido.
        @llmdoc `GET /api/requisicoes?limite=50`; o corpo é a lista crua, como o Registro devolve.
        """
        texto = contexto["consulta"].get("limite", "50")
        try:
            limite = int(texto)
        except ValueError:
            limite = -1
        if not 1 <= limite <= 1000:
            return {"status": 400, "cabecalhos": {}, "json": {"error": f"invalid limit: {texto}; use 1 to 1000"}}
        return {"status": 200, "cabecalhos": {}, "json": contexto["registro"].requisicoes(limite)}

    def extrair_anexo_rota(contexto: dict) -> dict:
        """Extrai texto de um arquivo de texto, código ou PDF enviado pelo chat.

        @param contexto Contexto da requisição com JSON `{nome, conteudo_base64, tipo_mime?}`.
        @return Resposta 200 com texto e metadados, ou 400/413/415/422 com `{"erro": ...}`.
        @llmdoc `POST /api/anexos/extrair`; executa apenas em CPU, sem tocar a fila do motor nem a GPU.
        """
        try:
            resultado = anexos.extrair_anexo(contexto.get("corpo"))
        except anexos.ErroAnexo as erro:
            return {"status": erro.status, "cabecalhos": {}, "json": {"error": erro.mensagem}}
        return {"status": 200, "cabecalhos": {}, "json": resultado}

    def listar_modelos_rota(contexto: dict) -> dict:
        """Devolve o catálogo multi-modelo real e o estado atual da troca de modelo.

        @param contexto Contexto da requisição com `motor` e `controlador_modelos`.
        @return Resposta 200 JSON com `active_model`, `active_profile`, `models`, `switch` e `switch_enabled`.
        @llmdoc `GET /api/modelos`; somente leitura em CPU, sem tocar GPU.
        """
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()
        return {"status": 200, "cabecalhos": {}, "json": controlador.catalogo_api(contexto["motor"].estado())}

    def estado_troca_rota(contexto: dict) -> dict:
        """Devolve o estado persistente da troca de modelo em andamento ou mais recente.

        @param contexto Contexto da requisição com `motor` e `controlador_modelos`.
        @return Resposta 200 JSON com `{in_progress, phase, model, production, profile, profile_label, label, error,
                updated_at}`.
        @llmdoc `GET /api/modelo/troca`; reconcilia pelo `estado_troca_vivo`, o mesmo do `/api/estado` e do
                `/api/modelos`: conclui quando o modelo, o perfil e a DLL do destino estão no ar e o motor está
                saudável; com o motor em erro, a fase é `aguardando_saude`.
        """
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()
        estado_motor = contexto["motor"].estado()
        return {"status": 200, "cabecalhos": {},
                "json": controlador.estado_troca_vivo(estado_motor, controlador.perfil_ativo(estado_motor)["id"])}

    def trocar_modelo_rota(contexto: dict) -> dict:
        """Aciona a troca do modelo ativo ou do perfil de vagas dele, com proteção anti-CSRF.

        @param contexto Contexto da requisição com JSON `{modelo, perfil?}` ou `{producao}` e cabeçalhos locais.
        @return Resposta 202 (troca iniciada), 200 (já ativo), ou 400/403/409/415/501/500 com `{"erro": ...}`.
        @llmdoc `POST /api/modelo/trocar`; exige `Content-Type: application/json`, cabeçalho `X-Solicitacao-Local: 1`
                e origem autorizada, consultando o estado da fila sob trava dentro do controlador.
        """
        recusa = recusa_solicitacao_local(contexto, "switch models")
        if recusa is not None:
            return recusa
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()
        motor = contexto["motor"]
        try:
            status, resposta = controlador.solicitar_troca(contexto.get("corpo"), motor)
        except ErroTrocaModelo as erro:
            return {"status": erro.status, "cabecalhos": {}, "json": {"error": erro.mensagem}}
        return {"status": status, "cabecalhos": {}, "json": resposta}

    def iniciar_motor_rota(contexto: dict) -> dict:
        """Abre a troca do modelo e do perfil carregados, para o primeiro pedido não pagar o preparo.

        @param contexto Contexto da requisição com cabeçalhos locais (JSON, `X-Solicitacao-Local: 1`).
        @return Resposta 200/503/500/403/415 com `{"engine_start": ...}`.
        @llmdoc `POST /api/motor/iniciar`.
        """
        recusa = recusa_solicitacao_local(contexto, "start the engine")
        if recusa is not None:
            return recusa
        resultado = contexto["motor"].iniciar_motor()
        fase = resultado.get("phase")
        status = 200 if fase in FASES_PARTIDA_ACEITAS else (503 if fase == "switch_in_progress" else 500)
        corpo = {"engine_start": resultado}
        if status != 200:
            corpo["error"] = resultado.get("error") or resultado.get("reason") or f"engine start ended in phase {fase}"
        return {"status": status, "cabecalhos": {}, "json": corpo}

    rotas.registrar("GET", "/api/estado", estado)
    rotas.registrar("POST", "/api/motor/iniciar", iniciar_motor_rota)
    rotas.registrar("GET", "/api/modelos", listar_modelos_rota)
    rotas.registrar("GET", "/api/modelo/troca", estado_troca_rota)
    rotas.registrar("POST", "/api/modelo/trocar", trocar_modelo_rota)
    rotas.registrar("GET", "/api/metricas", metricas)
    rotas.registrar("GET", "/api/historico", historico)
    rotas.registrar("GET", "/api/requisicoes", requisicoes)
    rotas.registrar("POST", "/api/anexos/extrair", extrair_anexo_rota)


def criar_servidor(
    endereco: str,
    porta: int,
    motor,
    registro,
    rotas,
    pasta_front: str = estaticos.PASTA_FRONT_PADRAO,
    intervalo_metricas_s: float = 1.0,
    silencioso: bool = False,
    fontes_sistema=None,
    controlador_modelos: ControladorTrocaModelo | None = None,
    permitir_externo: bool = False,
    hosts_permitidos: Iterable[str] | str | None = None,
    origens_permitidas: Iterable[str] | str | None = None,
    token_api: str | None = None,
    token_arquivo: str | os.PathLike[str] | None = None,
    validar_host: bool | None = None,
    permitir_sem_token: bool = False,
) -> ServidorREDLINE:
    """Monta o servidor com o motor atrás da fila, política de segurança fail-closed e rotas do núcleo.

    @param endereco Endereço de escuta.
    @param porta Porta TCP (0 escolhe uma livre).
    @param motor Motor do contrato, ainda sem a fila (a capacidade dele define as vagas).
    @param registro Registro de métricas.
    @param rotas Tabela onde as rotas do núcleo são registradas (os tradutores registram na mesma).
    @param pasta_front Pasta dos arquivos estáticos.
    @param intervalo_metricas_s Intervalo do SSE `/api/metricas`.
    @param silencioso Desliga o log de acesso.
    @param fontes_sistema Leitura opcional dos diagnósticos de fonte do coletor, publicada no SSE.
    @param controlador_modelos Controlador opcional do catálogo multi-modelo e troca de produção.
    @param permitir_externo Permite bind fora de loopback quando True (padrão False, fail-closed).
    @param hosts_permitidos Lista/CSV de hosts/IPs aceitos no cabeçalho `Host`.
    @param origens_permitidas Lista/CSV de origens aceitas no cabeçalho `Origin`.
    @param token_api Token Bearer/`X-API-Key` explícito (opcional em loopback; obrigatório em bind externo).
    @param token_arquivo Caminho de arquivo com API key/bearer token (opcional).
    @param validar_host Força ligar/desligar a validação estrita de `Host` (opcional).
    @param permitir_sem_token Opt-in explícito para permitir bind externo sem API key (padrão False).
    @return Servidor pronto para `serve_forever()`.
    @throws ValueError Se o bind externo violar a política fail-closed; OSError se a porta estiver ocupada.
    @llmdoc Valida a política fail-closed antes de registrar rotas ou abrir o socket; publica `fila = 0` ao subir.
    """
    token_resolvido = resolver_token_api(token_api=token_api, token_arquivo=token_arquivo)
    validar_politica_exposicao(
        endereco,
        permitir_externo=permitir_externo,
        hosts_permitidos=hosts_permitidos,
        origens_permitidas=origens_permitidas,
        validar_host=validar_host,
        token_api=token_resolvido,
        permitir_sem_token=permitir_sem_token,
    )
    fila = FilaMultiplexada(motor, registro)
    registrar_rotas_api(rotas, intervalo_metricas_s, fontes_sistema)
    estaticos.registrar_rotas(rotas, pasta_front)
    registro.publicar("fila", 0.0)
    amostrador = AmostradorVazao(fila.estado)
    fila.definir_ao_concluir(amostrador.registrar_conclusao)
    servidor = ServidorREDLINE(
        endereco,
        porta,
        fila,
        registro,
        rotas,
        silencioso,
        controlador_modelos=controlador_modelos,
        amostrador_vazao=amostrador,
        permitir_externo=permitir_externo,
        hosts_permitidos=hosts_permitidos,
        origens_permitidas=origens_permitidas,
        token_api=token_resolvido,
        validar_host=validar_host,
        permitir_sem_token=permitir_sem_token,
    )
    amostrador.iniciar()
    return servidor
