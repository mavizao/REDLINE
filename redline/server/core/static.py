"""Entrega dos arquivos estáticos de `front/`.

Responsabilidades:
- Servir o painel em `/`, o chat em `/chat` e qualquer arquivo de `front/` em `/static/...`.
- Escolher o tipo MIME por tabela própria (o registro do Windows costuma errar `.js`).
- Recusar caminhos que saiam da pasta `front/` (`..`, caminhos absolutos, links simbólicos para fora).

@package redline.server.core.static
@llmdoc As respostas usam a forma interna `{"status", "cabecalhos", "bytes"}`, tratada só pelo núcleo.
"""

from __future__ import annotations

import mimetypes
import os
from urllib.parse import unquote

TIPOS_MIME = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".ico": "image/x-icon",
    ".webp": "image/webp",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".wasm": "application/wasm",
}

PASTA_FRONT_PADRAO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui")


def tipo_mime(caminho: str) -> str:
    """Escolhe o tipo MIME de um arquivo.

    @param caminho Caminho do arquivo.
    @return Tipo MIME, com charset nos tipos de texto.
    @llmdoc A tabela própria vem antes do `mimetypes`; o desconhecido vira `application/octet-stream`.
    """
    extensao = os.path.splitext(caminho)[1].lower()
    if extensao in TIPOS_MIME:
        return TIPOS_MIME[extensao]
    adivinhado, _ = mimetypes.guess_type(caminho)
    return adivinhado or "application/octet-stream"


def resolver_seguro(pasta: str, relativo: str) -> str | None:
    """Converte um caminho relativo da URL num arquivo dentro da pasta.

    @param pasta Pasta raiz permitida.
    @param relativo Parte do caminho da URL depois do prefixo, ainda codificada.
    @return Caminho absoluto real do arquivo, ou None se sair da pasta ou não for arquivo.
    @llmdoc Decodifica, recusa barra invertida, byte nulo e componentes `..`, e confere o caminho real
            (já com links simbólicos resolvidos) contra a raiz real.
    """
    texto = unquote(relativo)
    if "\x00" in texto or "\\" in texto or ":" in texto:
        return None
    partes = [p for p in texto.split("/") if p not in ("", ".")]
    if any(p == ".." for p in partes):
        return None
    raiz = os.path.realpath(pasta)
    alvo = os.path.realpath(os.path.join(raiz, *partes)) if partes else raiz
    if os.path.commonpath([raiz, alvo]) != raiz or not os.path.isfile(alvo):
        return None
    return alvo


def resposta_arquivo(pasta: str, relativo: str) -> dict:
    """Monta a resposta de um arquivo estático.

    @param pasta Pasta raiz permitida.
    @param relativo Caminho relativo à pasta, como veio da URL.
    @return Resposta `bytes` com 200, ou resposta JSON 404 quando o arquivo não existe ou está fora da pasta.
    @llmdoc `Cache-Control: no-cache` para o navegador sempre revalidar depois de uma troca do front.
    """
    alvo = resolver_seguro(pasta, relativo)
    if alvo is None:
        return {"status": 404, "cabecalhos": {}, "json": {"error": "file not found"}}
    with open(alvo, "rb") as arquivo:
        conteudo = arquivo.read()
    return {
        "status": 200,
        "cabecalhos": {"Content-Type": tipo_mime(alvo), "Cache-Control": "no-cache"},
        "bytes": conteudo,
    }


_ALIASES_PASTA = {
    "painel": "dashboard",
    "comum": "common",
}


def _normalizar_relativo(relativo: str) -> str:
    """Mapeia prefixos legados (`painel/`, `comum/`) para as pastas em inglês (`dashboard/`, `common/`).

    @param relativo Caminho relativo da URL sob `/static/`.
    @return Caminho relativo normalizado dentro de `ui/`.
    @llmdoc Mantém compatibilidade com clientes ou caches antigos sem duplicar arquivos.
    """
    limpo = relativo.lstrip("/")
    partes = limpo.split("/", 1)
    if partes and partes[0] in _ALIASES_PASTA:
        resto = f"/{partes[1]}" if len(partes) > 1 else ""
        return f"{_ALIASES_PASTA[partes[0]]}{resto}"
    return limpo


def registrar_rotas(rotas, pasta: str = PASTA_FRONT_PADRAO) -> None:
    """Registra as rotas do painel, do chat e de `/static/`.

    @param rotas Tabela de rotas do núcleo.
    @param pasta Pasta `ui/` a servir.
    @return None
    @llmdoc `/` serve `dashboard/index.html`, `/chat` serve `chat/index.html` e `/static/X` serve `ui/X`.
    """
    rotas.registrar("GET", "/", lambda contexto: resposta_arquivo(pasta, "dashboard/index.html"))
    rotas.registrar("GET", "/chat", lambda contexto: resposta_arquivo(pasta, "chat/index.html"))
    rotas.registrar(
        "GET",
        "/static/*",
        lambda contexto: resposta_arquivo(pasta, _normalizar_relativo(contexto["caminho"][len("/static/"):])),
    )
