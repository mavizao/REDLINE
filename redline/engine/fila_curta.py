"""Pedido curto que passa na frente de uma leitura longa, entre dois pedaços dela.

Usado pelos escalonadores do Flash e do Mistral, com os mesmos limites do Qwen4.

@package redline.engine.fila_curta
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

LIMIAR_PREFILL_CURTO = 4096  # tokens novos, já sem o que vem do cache de prefixo
# Curtos que entram em um intervalo. A leitura longa anda um pedaço a cada intervalo, por mais pedidos curtos que cheguem.
MAX_CURTOS_POR_INTERVALO = 8


def retirar_curto(fila: deque[Any], cabe: Callable[[Any], bool]) -> tuple[Any, int] | None:
    """Retira da fila o pedido mais antigo que cabe no intervalo e encerra os cancelados que encontrar antes dele.

    @param fila Fila do escalonador, com a trava dela já tomada por quem chama.
    @param cabe Diz se o pedido pode entrar agora.
    @return O pedido e a posição em que ele estava, ou `None` se nenhum cabe. Os outros continuam na mesma ordem.
    """
    pos = 0
    while pos < len(fila):
        trab = fila[pos]
        if trab.cancelado.is_set():
            del fila[pos]
            trab.fila_saida.put(None)
        elif cabe(trab):
            del fila[pos]
            return trab, pos
        else:
            pos += 1
    return None
