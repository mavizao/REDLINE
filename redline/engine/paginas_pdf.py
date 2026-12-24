"""Conversão das páginas de um PDF digitalizado em imagens, uma por vez.

Responsabilidades:
- Rodar o conversor que estiver instalado (`pdftoppm`, `pypdfium2` ou Ghostscript) num processo à parte, para uma falha dele não
  derrubar o worker.
- Entregar cada página assim que ela sai, por um cano: a memória não cresce com a quantidade de páginas e nada vai para o disco
  além do próprio PDF.
- Ler imagens PPM P6 de bytes e de canos, também para os quadros de vídeo de `vision_tower.py`.

@package redline.engine.paginas_pdf
@llmdoc Não importa `torch`: o processo do `pypdfium2` executa este módulo e nasce em décimos de segundo.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import BinaryIO, Iterator, Sequence

import numpy as np

from redline.engine.contas_midia import (
    DPI_PDF,
    MAX_DIMENSAO_SAIDA_MIDIA,
    MAX_DPI_GS,
    MAX_PIXELS_DECODIFICACAO,
    TIMEOUT_SUBPROCESSO_MIDIA_S,
    medir_paginas_pdf,
    numeros_paginas_pdf,
)

PRAZO_POR_PAGINA_S = 3.0
"""Tempo de conversão que cada página soma ao prazo fixo `TIMEOUT_SUBPROCESSO_MIDIA_S`."""


def parsear_cabecalho_ppm_p6(dados: bytes, *, max_pixels: int = MAX_PIXELS_DECODIFICACAO) -> tuple[int, int, int]:
    """Valida cabeçalho PPM P6 e retorna `(altura, largura, offset_payload)`."""
    n = len(dados)
    pos = 0
    tokens: list[bytes] = []
    while len(tokens) < 4:
        while pos < n and dados[pos] in (9, 10, 11, 12, 13, 32):
            pos += 1
        if pos >= n:
            raise ValueError("Incomplete PPM P6 header")
        if dados[pos] == 35:  # '#' comentário até fim de linha
            while pos < n and dados[pos] != 10:
                pos += 1
            continue
        ini = pos
        while pos < n and dados[pos] not in (9, 10, 11, 12, 13, 32, 35):
            pos += 1
        tokens.append(dados[ini:pos])

    if tokens[0] != b"P6":
        raise ValueError(f"Expected PPM P6 header, got {tokens[0]!r}")
    largura = int(tokens[1])
    altura = int(tokens[2])
    maxval = int(tokens[3])
    if largura <= 0 or altura <= 0 or maxval != 255:
        raise ValueError(f"Invalid PPM dimensions or maxval: {largura}x{altura}, maxval={maxval}")
    if largura * altura > max_pixels:
        raise ValueError("image exceeds maximum allowed pixel count")
    if pos >= n or dados[pos] not in (9, 10, 11, 12, 13, 32):
        raise ValueError("Missing separator after PPM P6 header")
    return altura, largura, pos + 1


def ler_ppm_do_cano(cano: BinaryIO) -> np.ndarray | None:
    """Lê a próxima imagem de uma sequência PPM P6 com o cabeçalho em três linhas, como `pdftoppm`, `gs` e `ffmpeg` escrevem.

    @param cano Saída do processo que gera as imagens.
    @return Array RGB `uint8` `[H, W, 3]`, só leitura, ou None quando a sequência acaba ou é cortada.
    @throws ValueError Se o cabeçalho for inválido ou a imagem passar de `MAX_PIXELS_DECODIFICACAO`.
    """
    primeira = cano.readline()
    if not primeira:
        return None
    linhas = [primeira]
    while len(linhas) < 3:
        linha = cano.readline()
        if not linha:
            return None
        if not linha.startswith(b"#"):
            linhas.append(linha)
    altura, largura, _ = parsear_cabecalho_ppm_p6(b"".join(linhas))
    pixels = cano.read(altura * largura * 3)
    if len(pixels) < altura * largura * 3:
        return None
    return np.frombuffer(pixels, dtype=np.uint8).reshape(altura, largura, 3)


def _trechos(numeros: Sequence[int]) -> list[tuple[int, int]]:
    """Junta páginas seguidas.

    @param numeros Números das páginas, em ordem crescente.
    @return Trechos `(primeira, última)`.
    """
    trechos: list[tuple[int, int]] = []
    for numero in numeros:
        if trechos and trechos[-1][1] == numero - 1:
            trechos[-1] = (trechos[-1][0], numero)
        else:
            trechos.append((numero, numero))
    return trechos


def _comandos_conversor(arquivo: Path, numeros: Sequence[int], dpi: int) -> tuple[str, list[tuple[list[str], int]]]:
    """Monta os comandos do conversor instalado, que escrevem as páginas em PPM P6 na saída padrão.

    @param arquivo PDF gravado em disco.
    @param numeros Páginas a converter, em ordem crescente.
    @param dpi Resolução em pontos por polegada.
    @return Nome do conversor e os comandos, cada um com a quantidade de páginas que entrega.
    @throws RuntimeError Se nenhum conversor estiver disponível.
    @llmdoc A ordem é a que `medir_paginas_pdf` supõe: `pdftoppm` quando existe, depois `pypdfium2`. O `pdftoppm` só aceita
            páginas seguidas e roda uma vez por trecho; os outros convertem tudo num processo só.
    """
    trechos = _trechos(numeros)
    lista = ",".join(f"{a}-{b}" for a, b in trechos)
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm is not None:
        return "pdftoppm", [
            ([pdftoppm, "-r", str(dpi), "-scale-to", str(MAX_DIMENSAO_SAIDA_MIDIA), "-f", str(a), "-l", str(b), str(arquivo)],
             b - a + 1)
            for a, b in trechos
        ]
    if importlib.util.find_spec("pypdfium2") is not None:
        return "pypdfium2", [
            ([sys.executable, "-m", "redline.engine.paginas_pdf", str(arquivo), lista, str(dpi)], len(numeros))
        ]
    gs = shutil.which("gs")
    if gs is not None:
        return "Ghostscript (gs)", [([
            gs, "-dNOPAUSE", "-dBATCH", "-dSAFER", "-dUseCropBox", "-q", "-sstdout=%stderr", "-sDEVICE=ppmraw", f"-r{min(dpi, MAX_DPI_GS)}",
            f"-dMaxBitmap={MAX_PIXELS_DECODIFICACAO}", f"-sPageList={lista}", "-sOutputFile=-", str(arquivo),
        ], len(numeros))]
    raise RuntimeError(
        "No PDF rasterization tool available: install 'pdftoppm' (poppler-utils), 'pypdfium2' or Ghostscript ('gs')."
    )


def _redimensionar(pagina: np.ndarray, altura: int, largura: int) -> np.ndarray:
    """Muda o tamanho de uma página convertida.

    @param pagina Array RGB `uint8` `[H, W, 3]`.
    @param altura Altura pedida.
    @param largura Largura pedida.
    @return Array RGB `uint8` `[altura, largura, 3]`.
    """
    from PIL import Image

    return np.asarray(Image.fromarray(pagina).resize((largura, altura), Image.Resampling.BICUBIC))


def rasterizar_paginas_pdf(dados: bytes, *, paginas: int | Sequence[int], dpi: int = DPI_PDF) -> Iterator[np.ndarray]:
    """Converte páginas de um PDF em imagens, uma por vez.

    @param dados Bytes do PDF.
    @param paginas Páginas a entregar, como em `numeros_paginas_pdf`: uma quantidade, desde a primeira, ou os números.
    @param dpi Resolução em pontos por polegada (`>= 36`).
    @return Iterador de arrays RGB `uint8` `[H, W, 3]`, só leitura, na ordem das páginas.
    @throws ValueError PDF vazio, corrompido ou sem alguma das páginas pedidas, ou conversão acima do prazo.
    @throws RuntimeError Se nenhum conversor estiver instalado.
    @llmdoc O conversor fica parado no cano enquanto quem chama trata a página, então no máximo uma ou duas existem ao mesmo
            tempo. Só o tempo de espera pelo conversor conta no prazo, que cresce com a quantidade de páginas. O Ghostscript
            não limita o lado da página, então a dele é redimensionada para as medidas de `medir_paginas_pdf`, as que a
            contagem de tokens usa.
    """
    numeros = numeros_paginas_pdf(paginas)
    if not dados:
        raise ValueError("Empty PDF bytes")
    if not numeros:
        raise ValueError(f"paginas must be positive, got {paginas}")
    if dpi < 36:
        raise ValueError(f"invalid dpi (minimum 36): {dpi}")

    with tempfile.TemporaryDirectory(prefix="redline_pdf_") as pasta, tempfile.TemporaryFile() as erros:
        arquivo = Path(pasta) / "entrada.pdf"
        arquivo.write_bytes(dados)
        conversor, comandos = _comandos_conversor(arquivo, numeros, dpi)
        medidas = medir_paginas_pdf(dados, paginas=numeros, dpi=dpi) if conversor.startswith("Ghostscript") else None
        prazo = TIMEOUT_SUBPROCESSO_MIDIA_S + PRAZO_POR_PAGINA_S * len(numeros)
        restante = prazo
        estourou = threading.Event()
        entregues = 0
        for comando, quantas in comandos:
            proc = subprocess.Popen(
                comando, cwd=str(Path(__file__).resolve().parents[2]), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=erros,
            )

            def _encerrar(processo: subprocess.Popen = proc) -> None:
                estourou.set()
                processo.kill()

            try:
                for _ in range(quantas):
                    limite = threading.Timer(restante, _encerrar)
                    limite.daemon = True
                    inicio = time.monotonic()
                    limite.start()
                    try:
                        pagina = ler_ppm_do_cano(proc.stdout)
                    finally:
                        limite.cancel()
                    restante = max(0.0, restante - (time.monotonic() - inicio))
                    if pagina is None:
                        proc.wait()
                        if estourou.is_set():
                            raise ValueError(f"{conversor} exceeded the {prazo:g}s timeout while rasterizing PDF")
                        erros.seek(0)
                        detalhe = erros.read(2000).decode("utf-8", errors="replace").replace(str(arquivo), "PDF").strip()
                        raise ValueError(f"{conversor} converted only {entregues} of {len(numeros)} PDF pages: {detalhe}")
                    if medidas is not None and pagina.shape[:2] != medidas[entregues]:
                        pagina = _redimensionar(pagina, *medidas[entregues])
                    entregues += 1
                    yield pagina
            finally:
                proc.kill()
                proc.wait()
                proc.stdout.close()


def _converter_com_pypdfium2(arquivo: Path, lista: str, dpi: int, saida: BinaryIO) -> None:
    """Escreve as páginas em PPM P6, no processo à parte.

    @param arquivo PDF em disco.
    @param lista Trechos de páginas a converter, como `1-4,9-9`.
    @param dpi Resolução, reduzida na página cujo lado maior passaria de `MAX_DIMENSAO_SAIDA_MIDIA`.
    @param saida Destino binário.
    @return None
    @throws ValueError Se uma página passar de `MAX_PIXELS_DECODIFICACAO`.
    """
    import pypdfium2

    documento = pypdfium2.PdfDocument(arquivo)
    trechos = [[int(numero) for numero in trecho.split("-")] for trecho in lista.split(",")]
    for indice in (numero - 1 for a, b in trechos for numero in range(a, b + 1)):
        if indice >= len(documento):
            break
        pagina = documento[indice]
        escala = min(dpi / 72.0, MAX_DIMENSAO_SAIDA_MIDIA / max(pagina.get_size()))
        # `rev_byteorder` pede RGB ao PDFium, que por padrão entrega BGR.
        imagem = pagina.render(scale=escala, rev_byteorder=True)
        pixels = imagem.to_numpy()
        if pixels.ndim == 2:
            pixels = pixels[:, :, None]
        altura, largura, canais = pixels.shape
        if altura * largura > MAX_PIXELS_DECODIFICACAO:
            raise ValueError("image exceeds maximum allowed pixel count")
        rgb = np.repeat(pixels, 3, axis=2) if canais == 1 else pixels[:, :, :3]
        saida.write(f"P6\n{largura} {altura}\n255\n".encode("ascii"))
        saida.write(np.ascontiguousarray(rgb).data)
        saida.flush()
        imagem.close()
        pagina.close()


def _principal(argumentos: Sequence[str]) -> int:
    """Entrada do processo à parte: `<arquivo.pdf> <trechos> <dpi>`, com as imagens na saída padrão."""
    try:
        _converter_com_pypdfium2(Path(argumentos[0]), argumentos[1], int(argumentos[2]), sys.stdout.buffer)
    except Exception as erro:
        sys.stderr.write(f"{type(erro).__name__}: {erro}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_principal(sys.argv[1:]))
