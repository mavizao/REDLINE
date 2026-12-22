"""Extração de texto de arquivos anexados no chat (texto, código-fonte e PDF).

Responsabilidades:
- Decodificar e validar uploads enviados em JSON (`nome`, `conteudo_base64`, `tipo_mime`) à rota
  `POST /api/anexos/extrair`, impondo limite explícito de tamanho bruto (25 MiB) e proteção contra
  descompressão abusiva em PDF (16 MiB por stream), sem truncar o texto extraído em limite fixo de
  caracteres (o limite real de contexto do modelo controla o que cabe).
- Extrair texto de PDFs página por página usando `pypdf` (primário), com fallback para `pdftotext` e
  um extrator puro-Python para PDFs simples quando o ambiente de teste não tiver `pypdf` instalado.
- Decodificar arquivos de texto e código (UTF-8 com ou sem BOM, UTF-16, CP1252/Latin-1), recusando
  explicitamente binários não suportados (HTTP 415) e PDFs protegidos ou sem texto extraível (HTTP 422).

@package redline.server.core.attachments
@llmdoc Módulo isolado sem dependência de GPU, motor ou rede. Toda falha de validação ou extração lança
        `ErroAnexo` com `status` HTTP e `mensagem` explícita em inglês (texto mostrado no chat público), nunca
        devolvendo fallback silencioso.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import re
import selectors
import shutil
import subprocess
import tempfile
import time
import zlib

from ..backend.base import valor_publico_en

LIMITE_ANEXO_BYTES = 25 * 1024 * 1024
LIMITE_DESCOMPRESSAO_STREAM_BYTES = 16 * 1024 * 1024
LIMITE_SAIDA_PDF_BYTES = LIMITE_ANEXO_BYTES
LIMITE_STDERR_PDFTOTEXT_BYTES = 4 * 1024
PRAZO_PDFTOTEXT_S = 30.0
MIN_ALFANUM_PAGINA_TEXTUAL = 40

NOMES_CODIGO_EXATOS = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    ".env": "dotenv",
    ".gitignore": "ini",
    ".editorconfig": "ini",
}

EXTENSOES_CODIGO = {
    ".py": "python", ".pyw": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx",
    ".php": "php", ".phtml": "php",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".cu": "cpp", ".hip": "cpp",
    ".rs": "rust", ".go": "go", ".java": "java", ".kt": "kotlin", ".cs": "csharp", ".rb": "ruby",
    ".sh": "bash", ".bash": "bash", ".zsh": "bash", ".ps1": "powershell", ".bat": "bat", ".cmd": "bat",
    ".sql": "sql", ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss", ".xml": "xml",
    ".json": "json", ".jsonl": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".ini": "ini", ".conf": "ini", ".cfg": "ini", ".env": "dotenv",
    ".md": "markdown", ".markdown": "markdown", ".csv": "csv", ".tsv": "tsv",
    ".diff": "diff", ".patch": "diff",
}

EXTENSOES_BINARIAS_BLOQUEADAS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff", ".avif",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".mp4", ".webm", ".mkv", ".avi", ".mov",
    ".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz", ".zst",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".obj", ".o", ".lib", ".a", ".hsaco",
    ".safetensors", ".pt", ".pth", ".gguf", ".onnx", ".sqlite", ".db",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".ods",
}


class ErroAnexo(Exception):
    """Erro explícito de validação ou extração de anexo, com status HTTP correspondente.

    @llmdoc Traduzido diretamente para `{"error": erro.mensagem}` na rota `POST /api/anexos/extrair`.
    """

    def __init__(self, status: int, mensagem: str) -> None:
        """Inicializa o erro com código HTTP e descrição legível.

        @param status Código HTTP (400, 413, 415 ou 422).
        @param mensagem Mensagem explicativa em inglês.
        @return None
        @llmdoc Preserva a mensagem também como texto padrão da exceção.
        """
        super().__init__(mensagem)
        self.status = status
        self.mensagem = mensagem


def sanitizar_nome_arquivo(nome: str) -> str:
    """Normaliza o nome do arquivo enviado, removendo diretórios e caracteres de controle.

    @param nome Nome original informado pelo cliente.
    @return Nome base seguro e não vazio.
    @throws ErroAnexo HTTP 400 se o nome estiver vazio ou inválido.
    @llmdoc Nunca usa o nome recebido para abrir caminhos no disco; serve apenas para classificação e rótulo.
    """
    if not isinstance(nome, str) or not nome.strip():
        raise ErroAnexo(400, "missing file name")
    limpo = nome.replace("\\", "/").split("/")[-1]
    limpo = "".join(c for c in limpo if ord(c) >= 32 and c != "\x7f").strip()
    if not limpo or limpo in (".", ".."):
        raise ErroAnexo(400, "invalid file name")
    return limpo[:240]


def _decodificar_base64(conteudo_base64: str) -> bytes:
    """Decodifica o payload em base64 (aceitando prefixo `data:...;base64,`) respeitando o limite de bytes.

    @param conteudo_base64 Texto base64 enviado no JSON.
    @return Bytes decodificados do arquivo.
    @throws ErroAnexo HTTP 400 em base64 inválido ou HTTP 413 acima de `LIMITE_ANEXO_BYTES`.
    @llmdoc Verifica o tamanho estimado antes da decodificação para evitar alocação desnecessária.
    """
    if not isinstance(conteudo_base64, str) or not conteudo_base64.strip():
        raise ErroAnexo(400, "missing file content")
    texto = conteudo_base64.strip()
    if texto.startswith("data:") and "," in texto[:256]:
        texto = texto.split(",", 1)[1].strip()
    limite_b64 = ((LIMITE_ANEXO_BYTES + 2) // 3) * 4 + 1024
    if len(texto) > limite_b64:
        raise ErroAnexo(413, f"file exceeds the {LIMITE_ANEXO_BYTES // (1024 * 1024)} MiB limit")
    try:
        dados = base64.b64decode(texto, validate=True)
    except (binascii.Error, ValueError) as erro:
        raise ErroAnexo(400, f"invalid base64: {erro}") from erro
    if not dados:
        raise ErroAnexo(422, "empty file")
    if len(dados) > LIMITE_ANEXO_BYTES:
        raise ErroAnexo(413, f"file exceeds the {LIMITE_ANEXO_BYTES // (1024 * 1024)} MiB limit")
    return dados


def _formatar_paginas_pdf(paginas_texto: list[str], total_paginas: int) -> str:
    """Formata textos extraídos por página com cabeçalhos `--- Page N ---` quando há múltiplas páginas.

    @param paginas_texto Lista de textos brutos por página.
    @param total_paginas Total de páginas detectadas no documento.
    @return Texto consolidado pronto para o prompt ou resposta de extração.
    @llmdoc Mantém os textos brutos separados antes da formatação para avaliação fiel de páginas triviais.
    """
    partes = [
        f"--- Page {i} ---\n{t}" if total_paginas > 1 else t
        for i, t in enumerate(paginas_texto, start=1)
        if t
    ]
    return "\n\n".join(partes)


def _extrair_paginas_pdf_pypdf(dados: bytes) -> tuple[list[str], int, bool]:
    """Extrai o texto de cada página de um PDF usando `pypdf.PdfReader`.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(textos_por_pagina, numero_paginas, interrompido_por_limite)`.
    @throws ErroAnexo HTTP 422 se o PDF estiver criptografado, corrompido ou ultrapassar o teto de memória
            `LIMITE_SAIDA_PDF_BYTES` (proteção contra PDF zip-bomb).
    @llmdoc Importa `pypdf` sob demanda para não quebrar ambientes mínimos sem a biblioteca instalada.
            Extrai todas as páginas sem truncamento artificial de caracteres.
    """
    import pypdf  # noqa: PLC0415

    try:
        leitor = pypdf.PdfReader(io.BytesIO(dados))
    except Exception as erro:
        raise ErroAnexo(422, f"could not read the PDF: {erro}") from erro
    if leitor.is_encrypted:
        try:
            if not leitor.decrypt(""):
                raise ErroAnexo(422, "password-protected PDF; remove the protection before sending")
        except ErroAnexo:
            raise
        except Exception as erro:
            raise ErroAnexo(422, "password-protected PDF; remove the protection before sending") from erro
    try:
        paginas = len(leitor.pages)
    except Exception as erro:
        raise ErroAnexo(422, f"invalid PDF page structure: {erro}") from erro
    paginas_texto: list[str] = []
    acumulado_bytes = 0
    for indice in range(1, paginas + 1):
        try:
            pagina = leitor.pages[indice - 1]
            trecho = (pagina.extract_text() or "").strip()
        except Exception as erro:
            raise ErroAnexo(422, f"failed to extract text from PDF page {indice}: {erro}") from erro
        paginas_texto.append(trecho)
        if trecho:
            acumulado_bytes += len(trecho.encode("utf-8"))
            if acumulado_bytes > LIMITE_SAIDA_PDF_BYTES:
                raise ErroAnexo(
                    422,
                    f"extracted PDF text exceeds the {LIMITE_SAIDA_PDF_BYTES // (1024 * 1024)} MiB safety limit",
                )
    return paginas_texto, paginas, False


def _extrair_pdf_pypdf(dados: bytes) -> tuple[str, int]:
    """Extrai o texto de um PDF página por página usando `pypdf.PdfReader`.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(texto_extraido, numero_paginas)`.
    @throws ErroAnexo HTTP 422 se o PDF estiver criptografado ou corrompido.
    @llmdoc Envolve `_extrair_paginas_pdf_pypdf` mantendo o formato histórico de saída.
    """
    paginas_texto, paginas, _interrompido = _extrair_paginas_pdf_pypdf(dados)
    return _formatar_paginas_pdf(paginas_texto, paginas), paginas


def _encerrar_subprocesso_pdftotext(proc: subprocess.Popen[bytes]) -> None:
    """Finaliza imediatamente o subprocesso `pdftotext` e aguarda coleta para evitar processo zumbi.

    @param proc Instância ativa de `subprocess.Popen`.
    @return None
    @llmdoc Aplica `kill()` seguido de `wait(timeout=5)` ignorando erros caso o processo já tenha saído.
    """
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _extrair_paginas_pdf_pdftotext(dados: bytes) -> tuple[list[str], int, bool] | None:
    """Tenta extrair páginas de texto de um PDF via `pdftotext` sob limite estrito de bytes e prazo rígido.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(paginas_brutas, numero_paginas, interrompido_por_limite)` ou None se `pdftotext` não estiver instalado.
    @throws ErroAnexo HTTP 422 se o binário estourar o prazo de 30 s ou retornar erro explícito.
    @llmdoc Usa `selectors.DefaultSelector` + `os.set_blocking(fd, False)` lendo stdout até `limite_bytes + 1`
            (impedindo OOM em PDF bomb) e drenando stderr com teto de 4 KiB (impedindo deadlock de pipe > 64 KB),
            matando imediatamente com `kill()` + `wait(timeout=5)` ao atingir `limite_bytes` ou o prazo de 30 s.
    """
    executavel = shutil.which("pdftotext")
    if not executavel:
        return None
    caminho_tmp = None
    proc: subprocess.Popen[bytes] | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as arq:
            arq.write(dados)
            caminho_tmp = arq.name
        limite_bytes = LIMITE_SAIDA_PDF_BYTES
        proc = subprocess.Popen(
            [executavel, "-enc", "UTF-8", caminho_tmp, "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout_buf = bytearray()
        stderr_buf = bytearray()
        atingiu_limite = False
        estourou_prazo = False
        prazo_fim = time.monotonic() + PRAZO_PDFTOTEXT_S

        assert proc.stdout is not None and proc.stderr is not None
        fd_out = proc.stdout.fileno()
        fd_err = proc.stderr.fileno()
        if hasattr(os, "set_blocking"):
            os.set_blocking(fd_out, False)
            os.set_blocking(fd_err, False)

        sel = selectors.DefaultSelector()
        try:
            sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
            sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")
            while sel.get_map():
                restante = prazo_fim - time.monotonic()
                if restante <= 0:
                    estourou_prazo = True
                    break
                eventos = sel.select(timeout=min(0.25, restante))
                if not eventos:
                    if time.monotonic() >= prazo_fim:
                        estourou_prazo = True
                        break
                    continue
                for chave, _mascara in eventos:
                    origem = chave.data
                    fd = chave.fd
                    try:
                        bloco = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        bloco = b""
                    if not bloco:
                        sel.unregister(chave.fileobj)
                        continue
                    if origem == "stdout":
                        falta = (limite_bytes + 1) - len(stdout_buf)
                        if falta > 0:
                            stdout_buf.extend(bloco[:falta])
                        if len(stdout_buf) > limite_bytes:
                            atingiu_limite = True
                            break
                    else:
                        falta_err = LIMITE_STDERR_PDFTOTEXT_BYTES - len(stderr_buf)
                        if falta_err > 0:
                            stderr_buf.extend(bloco[:falta_err])
                if atingiu_limite:
                    break
        finally:
            sel.close()
            for fluxo in (proc.stdout, proc.stderr):
                try:
                    fluxo.close()
                except OSError:
                    pass

        if estourou_prazo:
            _encerrar_subprocesso_pdftotext(proc)
            raise ErroAnexo(422, "timed out extracting the PDF with pdftotext")

        if atingiu_limite:
            _encerrar_subprocesso_pdftotext(proc)
            raise ErroAnexo(
                422,
                f"extracted PDF text exceeds the {LIMITE_SAIDA_PDF_BYTES // (1024 * 1024)} MiB safety limit",
            )
        else:
            restante_wait = max(0.1, prazo_fim - time.monotonic())
            try:
                proc.wait(timeout=restante_wait)
            except subprocess.TimeoutExpired as erro:
                _encerrar_subprocesso_pdftotext(proc)
                raise ErroAnexo(422, "timed out extracting the PDF with pdftotext") from erro

        if proc.returncode != 0:
            detalhe = bytes(stderr_buf).decode("utf-8", errors="replace").strip()
            raise ErroAnexo(422, f"failed to extract the PDF with pdftotext: {detalhe or proc.returncode}")

        texto_bruto = bytes(stdout_buf).decode("utf-8", errors="replace")
        paginas_brutas = [p.strip() for p in texto_bruto.split("\x0c")]
        if paginas_brutas and not paginas_brutas[-1]:
            paginas_brutas.pop()
        paginas = max(1, len(paginas_brutas))
        if not paginas_brutas:
            paginas_brutas = [""]
        return paginas_brutas, paginas, False
    finally:
        if proc is not None and proc.poll() is None:
            _encerrar_subprocesso_pdftotext(proc)
        if caminho_tmp and os.path.exists(caminho_tmp):
            try:
                os.unlink(caminho_tmp)
            except OSError:
                pass


def _extrair_pdf_pdftotext(dados: bytes) -> tuple[str, int] | None:
    """Tenta extrair texto de um PDF via binário `pdftotext` (poppler), quando disponível no sistema.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(texto_extraido, numero_paginas)` ou None se `pdftotext` não estiver instalado.
    @throws ErroAnexo HTTP 422 se o binário retornar erro explícito de leitura do PDF ou estourar o prazo.
    @llmdoc Delega para `_extrair_paginas_pdf_pdftotext` com proteção streaming contra PDF bomb e deadlock de stderr.
    """
    resultado = _extrair_paginas_pdf_pdftotext(dados)
    if resultado is None:
        return None
    paginas_brutas, paginas, _interrompido = resultado
    return _formatar_paginas_pdf(paginas_brutas, paginas), paginas


def _desescapar_string_pdf(bruto: bytes) -> str:
    """Decodifica uma literal string PDF `(...)` para texto Python.

    @param bruto Bytes internos entre parênteses.
    @return Texto decodificado.
    @llmdoc Suporta escapes básicos (`\\n`, `\\r`, `\\t`, `\\(`, `\\)`, `\\\\` e octais) e UTF-16BE com BOM.
    """
    saida = bytearray()
    i = 0
    n = len(bruto)
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while i < n:
        b = bruto[i]
        if b == 92 and i + 1 < n:
            prox = bruto[i + 1]
            if prox in escapes:
                saida.append(escapes[prox])
                i += 2
            elif 48 <= prox <= 55:
                octal = bytes([prox])
                i += 2
                for _ in range(2):
                    if i < n and 48 <= bruto[i] <= 55:
                        octal += bytes([bruto[i]])
                        i += 1
                    else:
                        break
                saida.append(int(octal, 8) & 0xFF)
            elif prox in (10, 13):
                i += 2
                if prox == 13 and i < n and bruto[i] == 10:
                    i += 1
            else:
                saida.append(prox)
                i += 2
        else:
            saida.append(b)
            i += 1
    if saida.startswith(b"\xfe\xff"):
        return bytes(saida[2:]).decode("utf-16-be", errors="replace")
    return bytes(saida).decode("latin-1", errors="replace")


def _extrair_operadores_texto_pdf(fluxo: bytes) -> list[str]:
    """Extrai fragmentos de operadores `Tj` e `TJ` de um content stream PDF descomprimido.

    @param fluxo Bytes do stream de conteúdo da página.
    @return Lista de trechos extraídos em ordem de aparição.
    @llmdoc Fallback puro-Python para PDFs simples quando `pypdf` e `pdftotext` não estão disponíveis.
    """
    trechos: list[str] = []
    for bloco in re.findall(rb"BT(.*?)ET", fluxo, flags=re.DOTALL):
        linhas_bloco: list[str] = []
        i = 0
        n = len(bloco)
        while i < n:
            if bloco[i] == 40:  # '('
                profundidade = 1
                i += 1
                inicio = i
                while i < n and profundidade > 0:
                    if bloco[i] == 92:
                        i += 2
                        continue
                    if bloco[i] == 40:
                        profundidade += 1
                    elif bloco[i] == 41:
                        profundidade -= 1
                    i += 1
                if profundidade == 0:
                    linhas_bloco.append(_desescapar_string_pdf(bloco[inicio:i - 1]))
            else:
                i += 1
        junto = "".join(linhas_bloco).strip()
        if junto:
            trechos.append(junto)
    return trechos


def _extrair_paginas_pdf_puro_python(dados: bytes) -> tuple[list[str], int, str, bool]:
    """Extrator de contingência em Python puro devolvendo textos por página/stream e texto consolidado.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(textos_por_pagina, numero_paginas, texto_consolidado, interrompido_por_limite)`.
    @throws ErroAnexo HTTP 422 se o PDF estiver criptografado ou não puder ser interpretado.
    @llmdoc Lê streams `FlateDecode` e não comprimidos; usado apenas quando `pypdf` e `pdftotext` não estão disponíveis.
    """
    if b"/Encrypt" in dados:
        raise ErroAnexo(422, "password-protected PDF; remove the protection before sending")
    paginas = max(1, len(re.findall(rb"/Type\s*/Page\b", dados)))
    trechos: list[str] = []
    streams_texto: list[str] = []
    acumulado_bytes = 0
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", dados, flags=re.DOTALL):
        corpo = m.group(1)
        try:
            descompressor = zlib.decompressobj()
            descomprimido = descompressor.decompress(corpo, LIMITE_DESCOMPRESSAO_STREAM_BYTES)
        except zlib.error:
            descomprimido = corpo[:LIMITE_DESCOMPRESSAO_STREAM_BYTES]
        if b"BT" in descomprimido and (b"Tj" in descomprimido or b"TJ" in descomprimido):
            novos = _extrair_operadores_texto_pdf(descomprimido)
            if novos:
                trechos.extend(novos)
                bloco = "\n".join(novos).strip()
                streams_texto.append(bloco)
                acumulado_bytes += len(bloco.encode("utf-8"))
                if acumulado_bytes > LIMITE_SAIDA_PDF_BYTES:
                    raise ErroAnexo(
                        422,
                        f"extracted PDF text exceeds the {LIMITE_SAIDA_PDF_BYTES // (1024 * 1024)} MiB safety limit",
                    )
    texto_consolidado = "\n".join(trechos).strip()
    if paginas == 1:
        paginas_texto = [texto_consolidado]
    elif len(streams_texto) <= paginas:
        paginas_texto = streams_texto + [""] * (paginas - len(streams_texto))
    else:
        paginas_texto = streams_texto[: paginas - 1] + ["\n".join(streams_texto[paginas - 1 :])]
    return paginas_texto, paginas, texto_consolidado, False


def _extrair_pdf_puro_python(dados: bytes) -> tuple[str, int]:
    """Extrator de contingência em Python puro para PDFs sem `pypdf` nem `pdftotext`.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(texto_extraido, numero_paginas)`.
    @throws ErroAnexo HTTP 422 se o PDF estiver criptografado ou não puder ser interpretado.
    @llmdoc Lê streams `FlateDecode` e não comprimidos; usado apenas quando `pypdf` não está instalado.
    """
    _paginas_texto, paginas, texto, _interrompido = _extrair_paginas_pdf_puro_python(dados)
    return texto, paginas


def _extrair_pdf_bruto_com_paginas(dados: bytes) -> tuple[str, list[str], int, str, bool]:
    """Executa a extração de texto de um PDF preservando a lista bruta por página para análise de densidade textual.

    @param dados Bytes brutos do PDF (já conferidos não vazios).
    @return Tupla `(texto_formatado, textos_por_pagina, paginas, nome_extrator, interrompido_por_limite)`.
    @throws ErroAnexo HTTP 422 se o arquivo não for PDF válido, estiver protegido ou corrompido.
    @llmdoc Ordem explícita: `pypdf` -> `pdftotext` -> extrator puro-Python.
    """
    if not dados.lstrip().startswith(b"%PDF-"):
        raise ErroAnexo(422, "file with the .pdf extension has no valid PDF signature")
    try:
        paginas_texto, paginas, interrompido = _extrair_paginas_pdf_pypdf(dados)
        texto = _formatar_paginas_pdf(paginas_texto, paginas)
        extrator = "pypdf"
    except ImportError:
        resultado_cli = _extrair_paginas_pdf_pdftotext(dados)
        if resultado_cli is not None:
            paginas_texto, paginas, interrompido = resultado_cli
            texto = _formatar_paginas_pdf(paginas_texto, paginas)
            extrator = "pdftotext"
        else:
            paginas_texto, paginas, texto, interrompido = _extrair_paginas_pdf_puro_python(dados)
            extrator = "interno"
    return texto, paginas_texto, paginas, extrator, interrompido


def _extrair_pdf_bruto(dados: bytes) -> tuple[str, int, str]:
    """Executa a extração de texto de um PDF sem rejeitar PDF escaneado sem texto.

    @param dados Bytes brutos do PDF (já conferidos não vazios).
    @return Tupla `(texto, paginas, nome_extrator)` onde `texto` pode estar vazio em PDFs escaneados.
    @throws ErroAnexo HTTP 422 se o arquivo não for PDF válido, estiver protegido ou corrompido.
    @llmdoc Compartilhado por `_extrair_pdf` (rota de texto puro) e `extrair_texto_pdf_ou_sinalizar_escaneado`
            (tradutores multimodais OpenAI e Anthropic).
    """
    texto, _paginas_texto, paginas, extrator, _interrompido = _extrair_pdf_bruto_com_paginas(dados)
    return texto, paginas, extrator


def _pdf_maioria_paginas_triviais(
    paginas_texto: list[str],
    total_paginas: int,
    *,
    interrompido_por_limite: bool = False,
) -> bool:
    """Detecta PDF escaneado ou misto cuja maioria das páginas (`>= 50%`) tem texto trivial/vazio.

    @param paginas_texto Textos brutos por página (sem cabeçalhos sintéticos `--- Page N ---`).
    @param total_paginas Total de páginas detectadas no documento.
    @param interrompido_por_limite Mantido por compatibilidade de assinatura; quando True, evita preencher
           páginas não lidas como vazias.
    @return True quando pelo menos metade das páginas avaliadas possui menos de `MIN_ALFANUM_PAGINA_TEXTUAL` (40)
            caracteres alfanuméricos úteis (ex.: apenas `"Página 1"`, `"Page 2"` ou vazio).
    @llmdoc Permite fallback visual automático para PDFs escaneados com numeração/cabeçalho, preservando
            PDFs textuais normais.
    """
    if not paginas_texto:
        return True
    avaliadas = list(paginas_texto)
    if not interrompido_por_limite and len(avaliadas) < total_paginas:
        avaliadas.extend([""] * (total_paginas - len(avaliadas)))
    triviais = sum(
        1 for trecho in avaliadas if sum(1 for ch in trecho if ch.isalnum()) < MIN_ALFANUM_PAGINA_TEXTUAL
    )
    return triviais * 2 >= len(avaliadas)


def extrair_texto_pdf_ou_sinalizar_escaneado(dados: bytes) -> tuple[str | None, int, bool]:
    """Tenta extrair texto de um PDF e sinaliza quando se trata de PDF escaneado ou misto com texto trivial.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(texto_final_ou_None, numero_paginas, escaneado)`. Quando a maioria das páginas tem texto útil,
            retorna `(texto_integral, paginas, False)`; quando o PDF é escaneado (vazio ou maioria `>= 50%`
            das páginas com `< 40` caracteres alfanuméricos úteis), retorna `(None, paginas, True)`.
    @throws ErroAnexo HTTP 422 se os bytes não forem um PDF válido, estiverem criptografados ou corrompidos.
    @llmdoc Usado pelos tradutores OpenAI (`file`/`input_file`) e Anthropic (`document`) para enviar texto extraído
            integral quando disponível e recorrer ao pipeline visual (`tipo="pdf"`) quando o PDF for escaneado ou misto.
    """
    if not dados:
        raise ErroAnexo(422, "empty file")
    texto, paginas_texto, paginas, _extrator, interrompido = _extrair_pdf_bruto_com_paginas(dados)
    if not texto.strip() or _pdf_maioria_paginas_triviais(
        paginas_texto, paginas, interrompido_por_limite=interrompido
    ):
        return None, paginas, True
    return texto, paginas, False


def _extrair_pdf(dados: bytes) -> tuple[str, int, str]:
    """Extrai texto de um PDF escolhendo o melhor extrator disponível no ambiente.

    @param dados Bytes brutos do PDF (já conferidos não vazios).
    @return Tupla `(texto, paginas, nome_extrator)`.
    @throws ErroAnexo HTTP 422 se o arquivo não for PDF válido, estiver protegido ou sem texto extraível.
    @llmdoc Ordem explícita: `pypdf` -> `pdftotext` -> extrator puro-Python; nunca silencia PDF sem texto.
    """
    texto, paginas, extrator = _extrair_pdf_bruto(dados)
    if not texto.strip():
        raise ErroAnexo(422, "PDF without extractable text (it may be a scanned image document)")
    return texto, paginas, extrator


def _decodificar_texto(dados: bytes) -> str:
    """Decodifica bytes de um arquivo de texto ou código, rejeitando conteúdo binário.

    @param dados Bytes brutos do arquivo.
    @return Texto decodificado com quebras de linha normalizadas para `\\n`.
    @throws ErroAnexo HTTP 415 se os bytes forem binários não suportados.
    @llmdoc Aceita UTF-8 (com/sem BOM), UTF-16 com BOM e fallback CP1252/Latin-1 após barrar bytes nulos/controle.
    """
    if dados.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            texto = dados.decode("utf-16")
        except UnicodeDecodeError as erro:
            raise ErroAnexo(415, f"unreadable UTF-16 file: {erro}") from erro
    else:
        if b"\x00" in dados:
            raise ErroAnexo(415, "unsupported binary file; send text, source code or PDF files")
        try:
            texto = dados.decode("utf-8-sig")
        except UnicodeDecodeError:
            amostra = dados[:8192]
            controles = sum(1 for b in amostra if b < 32 and b not in (9, 10, 13, 12))
            if amostra and (controles / len(amostra)) > 0.05:
                raise ErroAnexo(415, "unsupported binary file; send text, source code or PDF files")
            texto = dados.decode("cp1252", errors="replace")
    amostra_txt = texto[:8192]
    controles_txt = sum(1 for ch in amostra_txt if ord(ch) < 32 and ch not in ("\t", "\n", "\r", "\f"))
    if amostra_txt and (controles_txt / len(amostra_txt)) > 0.05:
        raise ErroAnexo(415, "unsupported binary file; send text, source code or PDF files")
    return texto.replace("\r\n", "\n").replace("\r", "\n")


def extrair_anexo(corpo: dict) -> dict:
    """Processa o payload JSON de `POST /api/anexos/extrair` e devolve texto e metadados.

    @param corpo Dicionário JSON contendo `nome`, `conteudo_base64` e opcionalmente `tipo_mime`.
    @return Dicionário com `name`, `category`, `extension`, `language`, `size_bytes`, `pages`,
            `characters`, `original_characters`, `truncated`, `estimated_tokens`, `extractor` e `text`; `category`
            (`code`, `text`, `pdf`) e `extractor` (`text`, `pypdf`, `pdftotext`, `internal`) saem nos valores públicos
            em inglês (`valor_publico_en`).
    @throws ErroAnexo Em payload inválido (400), arquivo grande (413), binário não suportado (415) ou
            PDF sem texto/corrompido/criptografado (422).
    @llmdoc Entrega o texto extraído integralmente (`truncated=False`), resguardado por `LIMITE_ANEXO_BYTES` (25 MiB)
            e `LIMITE_DESCOMPRESSAO_STREAM_BYTES` (16 MiB por stream em PDF); o orçamento real de tokens do modelo
            controla o que cabe no contexto.
    """
    if not isinstance(corpo, dict):
        raise ErroAnexo(400, "the JSON body must be an object with nome and conteudo_base64")
    nome = sanitizar_nome_arquivo(corpo.get("nome", ""))
    tipo_mime = str(corpo.get("tipo_mime") or "").strip().lower()
    dados = _decodificar_base64(corpo.get("conteudo_base64", ""))
    nome_min = nome.lower()
    extensao = os.path.splitext(nome)[1].lower()
    if not extensao and nome_min.startswith(".") and nome_min.count(".") == 1:
        extensao = nome_min
    eh_pdf = (extensao == ".pdf" or dados.lstrip().startswith(b"%PDF-"))
    if not eh_pdf and extensao in EXTENSOES_BINARIAS_BLOQUEADAS:
        raise ErroAnexo(415, f"unsupported extension {extensao}; send text, source code or PDF files")

    paginas: int | None = None
    linguagem = ""
    if eh_pdf:
        texto_bruto, paginas, extrator = _extrair_pdf(dados)
        categoria = "pdf"
        linguagem = "text"
    else:
        texto_bruto = _decodificar_texto(dados)
        if not texto_bruto.strip():
            raise ErroAnexo(422, "empty text file")
        extrator = "texto"
        if nome_min in NOMES_CODIGO_EXATOS:
            categoria = "codigo"
            linguagem = NOMES_CODIGO_EXATOS[nome_min]
        elif extensao in EXTENSOES_CODIGO:
            categoria = "codigo"
            linguagem = EXTENSOES_CODIGO[extensao]
        else:
            categoria = "texto"
            linguagem = ""

    caracteres_originais = len(texto_bruto)
    return {
        "name": nome,
        "category": valor_publico_en("categoria_anexo", categoria),
        "extension": extensao,
        "language": linguagem,
        "size_bytes": len(dados),
        "pages": paginas,
        "characters": caracteres_originais,
        "original_characters": caracteres_originais,
        "truncated": False,
        "estimated_tokens": max(1, (caracteres_originais + 3) // 4),
        "extractor": valor_publico_en("extrator_anexo", extrator),
        "text": texto_bruto,
    }
