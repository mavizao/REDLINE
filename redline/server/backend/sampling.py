"""Sampling defaults of the Qwen and Mistral 5 checkpoints.

Responsibilities:
- Hold the official values, by thinking mode for Qwen, used for the fields a request leaves out.
- Read the `presence_penalty` overrides of the operator from the environment.
- Validate `presence_penalty` and `min_p`.

@package redline.server.backend
@llmdoc Used by `MotorMI300`. `REDLINE_PRESENCE_PENALTY_THINKING` and `REDLINE_PRESENCE_PENALTY_NON_THINKING` win over
        `REDLINE_PRESENCE_PENALTY`, which wins over the official value. For Mistral 5, `REDLINE_PRESENCE_PENALTY_MISTRAL`
        takes the place of the first two.
"""

from __future__ import annotations

import math
import os
from typing import Any

PADROES_THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
"""Official values with thinking on."""
PADROES_NON_THINKING = {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}
"""Official values with thinking off."""
PADROES_MISTRAL5 = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005, "presence_penalty": 0.0}
"""Official values of Mistral 5 Flash, the same in both modes (`README.md` of the checkpoint)."""

PRESENCE_PENALTY_MIN = -2.0
PRESENCE_PENALTY_MAX = 2.0


def _numero_no_intervalo(nome: str, valor: Any, minimo: float, maximo: float) -> float:
    """Validate and normalize a number.

    @param nome Parameter, for the message.
    @param valor Value to check.
    @param minimo Lowest accepted value.
    @param maximo Highest accepted value.
    @return Float in the range, with -0.0 as 0.0.
    @throws ValueError Not a finite number in the range. A huge integer that overflows a float is also refused.
    """
    numero = math.nan
    if isinstance(valor, (int, float)) and not isinstance(valor, bool):
        try:
            numero = float(valor)
        except OverflowError:
            pass
    if not minimo <= numero <= maximo:
        raise ValueError(f"{nome} must be a finite number in [{minimo:g}, {maximo:g}], got {valor!r}")
    return numero + 0.0


def validar_presence_penalty(valor: Any) -> float:
    """Validate and normalize a `presence_penalty`, as `_numero_no_intervalo` in [-2, 2]."""
    return _numero_no_intervalo("presence_penalty", valor, PRESENCE_PENALTY_MIN, PRESENCE_PENALTY_MAX)


def validar_min_p(valor: Any) -> float:
    """Validate and normalize a `min_p`, as `_numero_no_intervalo` in [0, 1]."""
    return _numero_no_intervalo("min_p", valor, 0.0, 1.0)


def modelo_eh_mistral(modelo: str | None) -> bool:
    """Say whether a model id belongs to the Mistral 5 family (NemoChonk included)."""
    nome = str(modelo or "").lower()
    return "mistral" in nome or "nemochonk" in nome


def padrao_min_p(modelo: str | None) -> float:
    """Return the official `min_p` of a model, 0 for Qwen."""
    return PADROES_MISTRAL5["min_p"] if modelo_eh_mistral(modelo) else 0.0


def padroes_amostragem_modo(raciocinio: bool, *, modelo: str | None = None) -> dict[str, float | int]:
    """Return the sampling defaults of a model and mode.

    @param raciocinio True with thinking on.
    @param modelo Id of the loaded model; None counts as Qwen.
    @return `temperature`, `top_p`, `top_k`, `presence_penalty` and, for Mistral 5, `min_p`.
    @throws ValueError Invalid override in the environment.
    """
    if modelo_eh_mistral(modelo):
        padroes, variavel_modo = dict(PADROES_MISTRAL5), "REDLINE_PRESENCE_PENALTY_MISTRAL"
    elif raciocinio:
        padroes, variavel_modo = dict(PADROES_THINKING), "REDLINE_PRESENCE_PENALTY_THINKING"
    else:
        padroes, variavel_modo = dict(PADROES_NON_THINKING), "REDLINE_PRESENCE_PENALTY_NON_THINKING"
    for nome in (variavel_modo, "REDLINE_PRESENCE_PENALTY"):
        texto = os.environ.get(nome, "").strip()
        if not texto:
            continue
        try:
            padroes["presence_penalty"] = validar_presence_penalty(float(texto))
        except ValueError as erro:
            raise ValueError(f"invalid {nome}: {erro}") from erro
        break
    return padroes
