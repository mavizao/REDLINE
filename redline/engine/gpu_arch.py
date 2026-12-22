"""Detecção da arquitetura GPU AMD Instinct (`gfx942` CDNA3 vs `gfx950` CDNA4) e contrato FP8 nativo.

Fornece fonte única de verdade para a família de silício ativa (MI300X `gfx942` com FP8 E4M3FNUZ
ou MI350X `gfx950` com OCP FP8 E4M3FN), preservando retrocompatibilidade total em ambientes sem GPU
(testes CPU herméticos continuam resolvendo `gfx942` por padrão salvo `REDLINE_GPU_ARCH`).

@package redline.engine.gpu_arch
@llmdoc Centraliza a detecção de alvo GPU (`gfx942` vs `gfx950`), formato FP8 nativo de hardware
        (`E4M3FNUZ` em CDNA3 vs OCP `E4M3FN` em CDNA4), diretório padrão de binários compilados e
        metadados de precisão/VRAM usados pelos motores e pelo servidor HTTP.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ALVOS_GPU_SUPORTADOS = ("gfx942", "gfx950")


def _normalizar_alvo_gpu(valor: str | None) -> str | None:
    """Normaliza uma string de arquitetura AMDGPU (ex.: `'gfx950:sramecc+:xnack-'`) para o prefixo canônico.

    @param valor Texto bruto vindo de `gcnArchName` ou variável de ambiente.
    @return `'gfx942'`, `'gfx950'` ou `None` quando vazio ou não reconhecido.
    @llmdoc Remove sufixos de features (`:sramecc+:xnack-`) e espaços antes de validar contra `ALVOS_GPU_SUPORTADOS`.
    """
    if not valor:
        return None
    limpo = str(valor).strip().lower().split(":", 1)[0]
    if limpo in ALVOS_GPU_SUPORTADOS:
        return limpo
    return None


def detectar_alvo_gpu(torch_mod: Any | None = None, *, falhar_desconhecida: bool = True) -> str:
    """Detecta o alvo AMDGPU ativo (`'gfx942'` ou `'gfx950'`) via `REDLINE_GPU_ARCH` ou dispositivo HIP.

    @param torch_mod Módulo `torch` já importado (opcional; evita import tardio em caminhos quentes).
    @param falhar_desconhecida Quando `True` (padrão em tempo de execução), lança `RuntimeError` se houver
                               GPU disponível com falha de consulta ou arquitetura não suportada. Use `False`
                               exclusivamente para constantes legadas avaliadas no import de módulos/CLI.
    @return `'gfx950'` em CDNA4 (MI350X) ou `'gfx942'` em CDNA3 (MI300X) / ambiente CPU sem GPU.
    @throws ValueError Quando `REDLINE_GPU_ARCH` é definida explicitamente com um alvo não suportado.
    @throws RuntimeError Quando `falhar_desconhecida=True` e há GPU CUDA/ROCm disponível, mas a consulta de
            `gcnArchName` falha ou retorna arquitetura desconhecida/não suportada (fail-loud).
    @llmdoc Prioridade estrita: (1) variável de ambiente `REDLINE_GPU_ARCH` (fail-loud se inválida);
            (2) quando `torch.cuda.is_available()` é `True`, exige `get_device_properties(0).gcnArchName`
            válido em `ALVOS_GPU_SUPORTADOS` (fail-loud com `RuntimeError` quando `falhar_desconhecida=True`);
            (3) fallback determinístico `'gfx942'` em ambiente CPU-only sem GPU disponível (ou no import seguro).
    """
    env_raw = os.environ.get("REDLINE_GPU_ARCH", "").strip()
    if env_raw:
        alvo_env = _normalizar_alvo_gpu(env_raw)
        if alvo_env is None:
            raise ValueError(
                f"Invalid REDLINE_GPU_ARCH={env_raw!r}; expected one of: {', '.join(ALVOS_GPU_SUPORTADOS)}"
            )
        return alvo_env

    t = torch_mod
    if t is None:
        try:
            import torch as _torch

            t = _torch
        except Exception:
            return "gfx942"

    cuda_mod = getattr(t, "cuda", None)
    is_available_fn = getattr(cuda_mod, "is_available", None)
    if not callable(is_available_fn) or not bool(is_available_fn()):
        return "gfx942"

    try:
        props = cuda_mod.get_device_properties(0)
    except Exception as exc:
        if not falhar_desconhecida:
            return "gfx942"
        raise RuntimeError(
            f"Failed to query GPU architecture via torch.cuda.get_device_properties(0) "
            f"({type(exc).__name__}: {exc}). Refusing to fall back to gfx942 silently; "
            f"set REDLINE_GPU_ARCH explicitly ({', '.join(ALVOS_GPU_SUPORTADOS)}) if needed."
        ) from exc

    arch_name = getattr(props, "gcnArchName", "") or ""
    alvo = _normalizar_alvo_gpu(arch_name)
    if alvo is None:
        if not falhar_desconhecida:
            return "gfx942"
        dev_name = getattr(props, "name", "") or "unknown"
        raise RuntimeError(
            f"Unsupported or unrecognized GPU architecture gcnArchName={arch_name!r} "
            f"(device={dev_name!r}); expected one of: {', '.join(ALVOS_GPU_SUPORTADOS)}. "
            "Refusing to fall back to gfx942 silently."
        )
    return alvo


def fp8_hardware_eh_fnuz(torch_mod: Any | None = None) -> bool:
    """Indica se as instruções MFMA/CVT FP8 do silício ativo operam em E4M3FNUZ (`True`) ou OCP E4M3FN (`False`).

    @param torch_mod Módulo `torch` opcional para detecção do dispositivo ativo.
    @return `True` em CDNA3 (`gfx942`, E4M3FNUZ bias=8, ±240, `0x80`=NaN) e `False` em CDNA4
            (`gfx950`, OCP E4M3FN bias=7, ±448, `0x7F`/`0xFF`=NaN).
    @llmdoc Regra física de hardware: CDNA3 exige saneamento `0x80->0x00` e escalas `×2.0` sobre checkpoints
            OCP E4M3FN; CDNA4 consome OCP E4M3FN nativamente com fator `×1.0` e sem mutação de bytes.
    """
    return detectar_alvo_gpu(torch_mod) == "gfx942"


def pasta_core_padrao_gpu(
    raiz_repo: Path | None = None,
    torch_mod: Any | None = None,
    *,
    falhar_desconhecida: bool = True,
) -> Path:
    """Resolve o diretório padrão dos `.so` nativos (`build/gfx942` ou `build/gfx950`) para o silício ativo.

    @param raiz_repo Raiz opcional do repositório; se omitida, retorna caminho relativo `./build/<alvo>`.
    @param torch_mod Módulo `torch` opcional para detecção do dispositivo ativo.
    @param falhar_desconhecida Repassado a `detectar_alvo_gpu`; use `False` só em constantes de importação.
    @return Caminho do diretório de artefatos compilados correspondente à arquitetura detectada.
    @llmdoc Respeita `REDLINE_BUILD_DIR` quando explicitamente configurado no ambiente.
    """
    env_dir = os.environ.get("REDLINE_BUILD_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    alvo = detectar_alvo_gpu(torch_mod, falhar_desconhecida=falhar_desconhecida)
    if raiz_repo is not None:
        return Path(raiz_repo) / "build" / alvo
    return Path(".") / "build" / alvo


def info_gpu_alvo(torch_mod: Any | None = None) -> dict[str, Any]:
    """Retorna metadados descritivos da arquitetura GPU ativa para logs, worker e catálogo HTTP.

    @param torch_mod Módulo `torch` opcional para detecção do dispositivo ativo.
    @return Dicionário com `alvo`, `arquitetura`, `precisao_fp8`, `vram_gb` e `fp8_nativo_fnuz`.
    @llmdoc Mantém contrato idêntico em `gfx942` (`CDNA3 MI300X`, `FP8 E4M3FNUZ`, `192 GB`) e reporta
            corretamente `gfx950` (`CDNA4 MI350X`, `FP8 E4M3FN`, `288 GB`).
    """
    alvo = detectar_alvo_gpu(torch_mod)
    if alvo == "gfx950":
        return {
            "alvo": "gfx950",
            "arquitetura": "CDNA4 MI350X",
            "precisao_fp8": "FP8 E4M3FN",
            "vram_gb": 288,
            "fp8_nativo_fnuz": False,
        }
    return {
        "alvo": "gfx942",
        "arquitetura": "CDNA3 MI300X",
        "precisao_fp8": "FP8 E4M3FNUZ",
        "vram_gb": 192,
        "fp8_nativo_fnuz": True,
    }
