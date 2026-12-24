"""Codificação de texto longo em partes paralelas, com os mesmos tokens da codificação inteira (tokenizadores Qwen).

@package redline.engine
@llmdoc Usado pelo motor (prompt novo) e pelo servidor HTTP (contagem antes de abrir a resposta). A regra de separação do Qwen
        nunca junta uma quebra de linha ao caractere visível seguinte, então `\\n` + visível é sempre fronteira de token. O
        `tokenizers` codifica as partes em threads próprias, fora do GIL.
"""

from __future__ import annotations

import re
from typing import Any

TEXTO_PARALELO_MIN_CHARS = 16_384
CHARS_POR_PARTE = 8_192
_CORTE_SEGURO = re.compile(r"\n(?=\S)")
_BLOCO_CONFERENCIA = (
    "def f(x):\n\treturn x\n\n  # it's 42%\r\n\r\n}\n'll ok \n \n\n\u0301a\u0301 \u4e2d\u6587\n<|im_end|>\n<|im_start|>\n...\n\n\n"
)


def dividir_em_partes(texto: str) -> list[str]:
    """Divide `texto` em partes de cerca de `CHARS_POR_PARTE`, só em fronteiras certas de token.

    @param texto Texto a codificar.
    @return Partes que, concatenadas, dão `texto`. Trecho sem fronteira segura fica inteiro.
    """
    partes: list[str] = []
    ini = 0
    while len(texto) - ini > CHARS_POR_PARTE:
        corte = _CORTE_SEGURO.search(texto, ini + CHARS_POR_PARTE)
        if corte is None:
            break
        partes.append(texto[ini : corte.end()])
        ini = corte.end()
    partes.append(texto[ini:])
    return partes


def codificar_em_partes(backend: Any, texto: str) -> list[int]:
    """Codifica `texto` em partes paralelas quando ele é longo; curto, vai inteiro.

    @param backend `tokenizers.Tokenizer` aprovado por `aceita_partes`.
    @param texto Texto a codificar, sem tokens especiais automáticos.
    @return IDs iguais aos de `backend.encode(texto, add_special_tokens=False).ids`.
    """
    partes = dividir_em_partes(texto) if len(texto) >= TEXTO_PARALELO_MIN_CHARS else [texto]
    if len(partes) == 1:
        return list(backend.encode(texto, add_special_tokens=False).ids)
    saida: list[int] = []
    for parte in backend.encode_batch_fast(partes, add_special_tokens=False):
        saida.extend(parte.ids)
    return saida


def aceita_partes(backend: Any) -> bool:
    """Confere na carga se o tokenizador codifica em lote e se o corte não muda nenhum token.

    @param backend Candidato a `tokenizers.Tokenizer`.
    @return `True` quando `codificar_em_partes` pode substituir a codificação inteira.
    """
    if not callable(getattr(backend, "encode_batch_fast", None)):
        return False
    texto = _BLOCO_CONFERENCIA * (3 * CHARS_POR_PARTE // len(_BLOCO_CONFERENCIA))
    return codificar_em_partes(backend, texto) == list(backend.encode(texto, add_special_tokens=False).ids)
