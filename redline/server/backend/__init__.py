"""REDLINE server backend factory (MI300X native worker + CPU mock for unit tests)."""

from __future__ import annotations

from .base import (
    CHAVES_METRICAS,
    CONTEXTO_MAX_PADRAO,
    ESTADOS,
    FASES,
    MODELO_PADRAO,
    MOTIVOS_FIM,
    PAPEIS,
    TIPOS_EVENTO,
    Motor,
)

__all__ = [
    "CHAVES_METRICAS",
    "CONTEXTO_MAX_PADRAO",
    "ESTADOS",
    "FASES",
    "MODELO_PADRAO",
    "MOTIVOS_FIM",
    "PAPEIS",
    "TIPOS_EVENTO",
    "Motor",
    "criar_motor",
]

VAGAS_START = (1, 2, 4, 8)


def criar_motor(nome: str, vagas: int | None = None, **opcoes) -> Motor:
    """Create a REDLINE serving backend ("mi300" or "simulado"/"mock")."""
    if vagas is not None and (isinstance(vagas, bool) or vagas not in VAGAS_START):
        raise ValueError(f"Unsupported slots value (expected 1, 2, 4, or 8): {vagas!r}")
    if nome in ("simulado", "mock"):
        if vagas is not None and vagas > 1:
            from .mock_batch import MotorLoteSimulado
            return MotorLoteSimulado(capacidade=vagas, **opcoes)
        from .mock import MotorSimulado
        return MotorSimulado(**opcoes)
    if nome in ("mi300", "redline"):
        from .mi300_worker import MotorMI300
        if vagas is not None:
            opcoes["vagas"] = vagas
        return MotorMI300(**opcoes)
    raise ValueError(f"Unknown backend: {nome!r} (expected 'mi300' or 'mock')")
