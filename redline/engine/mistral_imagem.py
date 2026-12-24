"""Conta e sequência de tokens de uma imagem no Mistral 5 Flash, só com a biblioteca padrão.

Responsabilidades:
- Calcular a grade de tokens de uma imagem a partir do tamanho em pixels, com a conta oficial do `mistral-common`.
- Contar e montar os tokens que a imagem ocupa no prompt (`[IMG]`, `[IMG_BREAK]` e `[IMG_END]`).

@package redline.engine.mistral_imagem
@llmdoc Separado da torre visual para o adaptador HTTP contar tokens sem importar `torch`.
"""

from __future__ import annotations

from typing import Sequence

from redline.engine.contas_midia import medir_paginas_pdf

ID_IMG_TEKKEN = 10
ID_IMG_QUEBRA_TEKKEN = 12
ID_IMG_FIM_TEKKEN = 13
IDS_IMAGEM_TEKKEN = (ID_IMG_TEKKEN, ID_IMG_QUEBRA_TEKKEN, ID_IMG_FIM_TEKKEN)

LADO_MAXIMO_IMAGEM_M5 = 1540
PIXELS_POR_TOKEN_M5 = 28
"""Lado, em pixels, de um token de imagem: patch de 14 pixels com junção de 2 por 2."""


def grade_imagem_mistral(largura: int, altura: int) -> tuple[int, int]:
    """Calcula quantas linhas e colunas de tokens `[IMG]` uma imagem ocupa.

    @param largura Largura da imagem em pixels, já com a rotação EXIF aplicada.
    @param altura Altura da imagem em pixels, já com a rotação EXIF aplicada.
    @return Tupla `(linhas, colunas)`, cada uma entre 1 e 55.
    @throws ValueError Se uma das dimensões não for positiva.
    @llmdoc Mesma conta de `ImageEncoder._image_to_num_tokens` do `mistral-common`: reduz o lado maior a 1540 pixels
            (nunca amplia), arredonda cada lado para cima até um múltiplo de 28 e garante pelo menos 1 pixel por lado.
    """
    if largura <= 0 or altura <= 0:
        raise ValueError(f"Invalid image dimensions: {largura}x{altura}")
    razao = max(altura / LADO_MAXIMO_IMAGEM_M5, largura / LADO_MAXIMO_IMAGEM_M5)
    if razao > 1:
        largura = max(round(largura / razao), 1)
        altura = max(round(altura / razao), 1)
    return (altura - 1) // PIXELS_POR_TOKEN_M5 + 1, (largura - 1) // PIXELS_POR_TOKEN_M5 + 1


def contar_tokens_imagem_mistral(largura: int, altura: int) -> int:
    """Conta os tokens que uma imagem ocupa no prompt, com as quebras de linha e o fim incluídos.

    @param largura Largura da imagem em pixels.
    @param altura Altura da imagem em pixels.
    @return Total exato de tokens (no máximo 3080).
    @throws ValueError Se uma das dimensões não for positiva.
    """
    linhas, colunas = grade_imagem_mistral(largura, altura)
    return linhas * (colunas + 1)


def contar_tokens_paginas_mistral(dados: bytes, paginas: int | Sequence[int] | None = None) -> list[int]:
    """Conta os tokens de cada página de um PDF digitalizado.

    @param dados Bytes do PDF.
    @param paginas Páginas contadas, como em `numeros_paginas_pdf`; None conta todas.
    @return Tokens de cada página, na ordem.
    @throws ValueError PDF ilegível ou com menos páginas que o pedido.
    """
    return [contar_tokens_imagem_mistral(largura, altura) for altura, largura in medir_paginas_pdf(dados, paginas=paginas)]


def tokens_imagem_mistral(linhas: int, colunas: int) -> list[int]:
    """Monta a sequência oficial de tokens de uma imagem.

    @param linhas Linhas da grade de tokens.
    @param colunas Colunas da grade de tokens.
    @return `colunas` tokens `[IMG]` por linha, `[IMG_BREAK]` entre as linhas e `[IMG_END]` no fim da última.
    """
    ids = ([ID_IMG_TEKKEN] * colunas + [ID_IMG_QUEBRA_TEKKEN]) * linhas
    ids[-1] = ID_IMG_FIM_TEKKEN
    return ids
