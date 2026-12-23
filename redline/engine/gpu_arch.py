"""Detecção da arquitetura GPU AMD Instinct (`gfx942` CDNA3 vs `gfx950` CDNA4), contrato FP8 nativo e auto-tuning de clock/potência.

Fornece fonte única de verdade para a família de silício ativa (MI300X `gfx942` com FP8 E4M3FNUZ
ou MI350X/MI355X `gfx950` com OCP FP8 E4M3FN), preservando retrocompatibilidade total em ambientes sem GPU
(testes CPU herméticos continuam resolvendo `gfx942` por padrão salvo `REDLINE_GPU_ARCH`). Também implementa
auto-tuning dinâmico de piso de clock (`SCLK`, `FCLK`) e teto de potência (`PPT0`) a partir dos limites
físicos reais expostos por `amd-smi` e sysfs.

@package redline.engine.gpu_arch
@llmdoc Centraliza a detecção de alvo GPU (`gfx942` vs `gfx950`), formato FP8 nativo de hardware
        (`E4M3FNUZ` em CDNA3 vs OCP `E4M3FN` em CDNA4), diretório padrão de binários compilados,
        metadados de precisão/VRAM e auto-tuning idempotente de SCLK/FCLK/PPT0 via `amd-smi`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ALVOS_GPU_SUPORTADOS = ("gfx942", "gfx950")
_VALORES_DESABILITAR_ENV = ("0", "false", "no", "off", "nao")
_CAMINHOS_AMD_SMI_PADRAO = (
    "/opt/rocm/bin/amd-smi",
    "/opt/rocm/core-10.2/bin/amd-smi",
)
_SCLK_FALLBACK_POR_ALVO: dict[str, int] = {
    "gfx950": 2200,
    "gfx942": 2100,
}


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


def _tuning_desabilitado_por_env() -> bool:
    """Verifica se `REDLINE_AUTO_CLOCK_LOCK` desabilita explicitamente o auto-tuning de clock/potência.

    @return `True` quando a variável está configurada para um valor falsy reconhecido.
    @llmdoc Respeita o override operacional `REDLINE_AUTO_CLOCK_LOCK=0|false|no|off|nao`.
    """
    valor = os.environ.get("REDLINE_AUTO_CLOCK_LOCK", "1").strip().lower()
    return valor in _VALORES_DESABILITAR_ENV


def _power_cap_desabilitado_por_env() -> bool:
    """Verifica se `REDLINE_AUTO_POWER_CAP` desabilita a escrita automática de `PPT0`.

    @return `True` quando a variável está configurada para um valor falsy reconhecido.
    @llmdoc Permite ao operador manter um power cap customizado enquanto trava SCLK/FCLK.
    """
    valor = os.environ.get("REDLINE_AUTO_POWER_CAP", "1").strip().lower()
    return valor in _VALORES_DESABILITAR_ENV


def resolver_gpu_fisica_padrao(env: Mapping[str, str] | None = None) -> int | None:
    """Resolve o índice físico padrão da GPU (lógico `0`) compondo `ROCR_VISIBLE_DEVICES` e `HIP_VISIBLE_DEVICES`.

    @param env Mapeamento opcional de variáveis de ambiente (usa `os.environ` quando `None`).
    @return Índice físico inteiro não-negativo correspondente à GPU lógica `0`, ou `None` quando a máscara
            configurada não puder ser resolvida (UUID, valor não-inteiro ou índice fora do range), evitando
            aplicar tuning indevidamente na GPU física `0` de outro processo/tenant.
    @llmdoc Aplica primeiro `ROCR_VISIBLE_DEVICES` (se definido) para montar a lista de dispositivos visíveis ao
            runtime ROCr, e em seguida indexa essa lista pelo primeiro elemento de `HIP_VISIBLE_DEVICES` (se
            definido). Quando ambas as variáveis estão ausentes, retorna `0`; em entradas não-resolvíveis emite
            aviso em `stderr` e retorna `None`.
    """
    fonte = os.environ if env is None else env
    rocr_raw = str(fonte.get("ROCR_VISIBLE_DEVICES") or "").strip()
    hip_raw = str(fonte.get("HIP_VISIBLE_DEVICES") or "").strip()

    rocr_itens = [p.strip() for p in rocr_raw.split(",") if p.strip()] if rocr_raw else []
    hip_itens = [p.strip() for p in hip_raw.split(",") if p.strip()] if hip_raw else []

    if not rocr_itens and not hip_itens:
        return 0

    def _parse_int_nao_neg(token: str) -> int | None:
        if re.fullmatch(r"\d+", token):
            return int(token)
        return None

    if rocr_itens and hip_itens:
        hip_idx = _parse_int_nao_neg(hip_itens[0])
        if hip_idx is None:
            print(
                f"[gpu] WARNING: non-integer/UUID HIP_VISIBLE_DEVICES entry {hip_itens[0]!r}; skipping auto-tuning to avoid touching physical GPU 0",
                file=sys.stderr,
                flush=True,
            )
            return None
        if hip_idx >= len(rocr_itens):
            print(
                f"[gpu] WARNING: HIP_VISIBLE_DEVICES index {hip_idx} out of range for ROCR_VISIBLE_DEVICES={rocr_raw!r}; skipping auto-tuning to avoid touching physical GPU 0",
                file=sys.stderr,
                flush=True,
            )
            return None
        selecionado = rocr_itens[hip_idx]
        fisico = _parse_int_nao_neg(selecionado)
        if fisico is None:
            print(
                f"[gpu] WARNING: non-integer/UUID ROCR_VISIBLE_DEVICES entry {selecionado!r}; skipping auto-tuning to avoid touching physical GPU 0",
                file=sys.stderr,
                flush=True,
            )
            return None
        return fisico

    if rocr_itens:
        fisico = _parse_int_nao_neg(rocr_itens[0])
        if fisico is None:
            print(
                f"[gpu] WARNING: non-integer/UUID ROCR_VISIBLE_DEVICES entry {rocr_itens[0]!r}; skipping auto-tuning to avoid touching physical GPU 0",
                file=sys.stderr,
                flush=True,
            )
            return None
        return fisico

    fisico = _parse_int_nao_neg(hip_itens[0])
    if fisico is None:
        print(
            f"[gpu] WARNING: non-integer/UUID HIP_VISIBLE_DEVICES entry {hip_itens[0]!r}; skipping auto-tuning to avoid touching physical GPU 0",
            file=sys.stderr,
            flush=True,
        )
        return None
    return fisico


def _localizar_amd_smi() -> str | None:
    """Localiza o binário executável `amd-smi` nos caminhos padrão do ROCm ou no `PATH`.

    @return Caminho absoluto do executável `amd-smi` ou `None` quando indisponível.
    @llmdoc Verifica `/opt/rocm/bin/amd-smi`, `/opt/rocm/core-10.2/bin/amd-smi` e `shutil.which("amd-smi")`.
    """
    for caminho in _CAMINHOS_AMD_SMI_PADRAO:
        if os.path.isfile(caminho) and os.access(caminho, os.X_OK):
            return caminho
    encontrado = shutil.which("amd-smi")
    if encontrado and os.path.isfile(encontrado) and os.access(encontrado, os.X_OK):
        return encontrado
    return None


def _executar_comando_smi(
    cmd: list[str],
    *,
    timeout_s: int = 10,
) -> subprocess.CompletedProcess[str] | None:
    """Executa um comando `amd-smi` de forma segura com captura de saída e timeout fixo.

    @param cmd Lista de argumentos iniciando pelo executável `amd-smi`.
    @param timeout_s Limite de execução em segundos.
    @return Instância `CompletedProcess` ou `None` em caso de falha de processo/timeout.
    @llmdoc Nunca propaga exceções de subprocesso para não derrubar o boot do servidor.
    """
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.SubprocessError):
        return None


def _detectar_alvo_para_tuning(amd_smi: str, gpu_idx: int, alvo_explicito: str | None) -> str:
    """Resolve o alvo AMDGPU (`gfx942` ou `gfx950`) para o auto-tuning sem exigir import pesado do PyTorch.

    @param amd_smi Caminho do executável `amd-smi`.
    @param gpu_idx Índice lógico da GPU no `amd-smi`.
    @param alvo_explicito Alvo fornecido explicitamente pelo chamador, se houver.
    @return Identificador normalizado da arquitetura (`'gfx942'` ou `'gfx950'`).
    @llmdoc Ordem de resolução: argumento explícito -> `REDLINE_GPU_ARCH` -> `amd-smi static` ->
            `MK_ALVO_GPU` -> `detectar_alvo_gpu(falhar_desconhecida=False)`.
    """
    if alvo_explicito:
        return _normalizar_alvo_gpu(alvo_explicito) or str(alvo_explicito).strip().lower()

    alvo_env = _normalizar_alvo_gpu(os.environ.get("REDLINE_GPU_ARCH"))
    if alvo_env is not None:
        return alvo_env

    proc = _executar_comando_smi([amd_smi, "static", "-g", str(gpu_idx)])
    if proc is not None and proc.returncode == 0:
        texto = f"{proc.stdout}\n{proc.stderr}"
        if re.search(r"\bgfx950\b|\bmi35[05]x?\b", texto, flags=re.IGNORECASE):
            return "gfx950"
        if re.search(r"\bgfx942\b|\bmi300x?\b", texto, flags=re.IGNORECASE):
            return "gfx942"

    alvo_mk = _normalizar_alvo_gpu(os.environ.get("MK_ALVO_GPU"))
    if alvo_mk is not None:
        return alvo_mk

    return detectar_alvo_gpu(falhar_desconhecida=False)


def _normalizar_bdf(bdf_bruto: str) -> str:
    """Normaliza um endereço PCI BDF para o formato canônico `dddd:bb:dd.f` em minúsculas.

    @param bdf_bruto Endereço BDF bruto (ex.: `'0000:c1:00.0'` ou `'c1:00.0'`).
    @return Endereço BDF normalizado.
    @llmdoc Garante correspondência exata entre a saída do `amd-smi list` e os symlinks do sysfs PCI/DRM.
    """
    limpo = bdf_bruto.strip().lower()
    if limpo.count(":") == 1:
        return f"0000:{limpo}"
    return limpo


def _extrair_bdf_por_amd_smi(amd_smi: str, gpu_idx: int) -> str | None:
    """Consulta `amd-smi list` para obter o endereço PCI BDF associado a `gpu_idx`.

    @param amd_smi Caminho do executável `amd-smi`.
    @param gpu_idx Índice lógico da GPU no `amd-smi`.
    @return BDF normalizado (ex.: `'0000:c1:00.0'`) ou `None` se indisponível.
    @llmdoc Evita depender da numeração instável de `/sys/class/drm/card*` quando `card0` é VGA/ast.
    """
    proc = _executar_comando_smi([amd_smi, "list"])
    if proc is None or proc.returncode != 0:
        return None

    gpu_atual: int | None = None
    for linha in proc.stdout.splitlines():
        m_gpu = re.match(r"^\s*GPU\s*:\s*(\d+)\b", linha, flags=re.IGNORECASE)
        if m_gpu:
            gpu_atual = int(m_gpu.group(1))
            continue
        if gpu_atual == gpu_idx:
            m_bdf = re.match(
                r"^\s*BDF\s*:\s*([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]|[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])\b",
                linha,
                flags=re.IGNORECASE,
            )
            if m_bdf:
                return _normalizar_bdf(m_bdf.group(1))
    return None


def _localizar_sysfs_gpu(
    amd_smi: str,
    gpu_idx: int,
    *,
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_pci: Path = Path("/sys/bus/pci/devices"),
) -> Path | None:
    """Localiza o diretório `device` no sysfs correspondente à GPU AMD Instinct `gpu_idx`.

    @param amd_smi Caminho do executável `amd-smi`.
    @param gpu_idx Índice lógico da GPU no `amd-smi`.
    @param raiz_drm Diretório raiz DRM no sysfs (padrão `/sys/class/drm`).
    @param raiz_pci Diretório raiz PCI no sysfs (padrão `/sys/bus/pci/devices`).
    @return Caminho de `/sys/class/drm/card<N>/device` (ou `/sys/bus/pci/devices/<bdf>`) ou `None`.
    @llmdoc Mapeia prioritariamente pelo BDF de `amd-smi list`; no fallback por `/sys/class/drm/card*`,
            filtra estritamente por `vendor == 0x1002` e presença de `pp_od_clk_voltage` para ignorar VGA/ast,
            retornando apenas quando há exatamente 1 candidata e `gpu_idx == 0` (nunca adivinha em multi-GPU).
    """
    cartas_drm: list[Path] = []
    if raiz_drm.is_dir():
        cartas_drm = sorted(
            (p for p in raiz_drm.iterdir() if re.fullmatch(r"card\d+", p.name)),
            key=lambda p: int(p.name[4:]),
        )

    bdf = _extrair_bdf_por_amd_smi(amd_smi, gpu_idx)
    if bdf:
        for carta in cartas_drm:
            dev_dir = carta / "device"
            if not dev_dir.is_dir():
                continue
            try:
                if dev_dir.resolve().name.lower() == bdf:
                    return dev_dir
            except OSError:
                pass
            uevent_arq = dev_dir / "uevent"
            if uevent_arq.is_file():
                try:
                    if f"pci_slot_name={bdf}" in uevent_arq.read_text(encoding="utf-8", errors="ignore").lower():
                        return dev_dir
                except OSError:
                    pass
        pci_dir = raiz_pci / bdf
        if pci_dir.is_dir():
            return pci_dir
        return None

    dispositivos_amd_od: list[Path] = []
    dispositivos_amd: list[Path] = []
    for carta in cartas_drm:
        dev_dir = carta / "device"
        vendor_arq = dev_dir / "vendor"
        if not vendor_arq.is_file():
            continue
        try:
            vendor = vendor_arq.read_text(encoding="utf-8", errors="ignore").strip().lower()
        except OSError:
            continue
        if vendor != "0x1002":
            continue
        dispositivos_amd.append(dev_dir)
        if (dev_dir / "pp_od_clk_voltage").is_file():
            dispositivos_amd_od.append(dev_dir)

    candidatos = dispositivos_amd_od if dispositivos_amd_od else dispositivos_amd
    if len(candidatos) == 1 and gpu_idx == 0:
        return candidatos[0]
    return None


def _ler_max_mhz_secao_pp_od(conteudo: str, secao: str) -> int | None:
    """Extrai a maior frequência em MHz declarada em uma seção do arquivo `pp_od_clk_voltage`.

    @param conteudo Texto completo lido de `pp_od_clk_voltage`.
    @param secao Nome da seção desejada (ex.: `'OD_SCLK'` ou `'OD_FCLK'`).
    @return Maior frequência positiva em MHz encontrada na seção, ou `None`.
    @llmdoc Faz parse seguro por cabeçalho de seção sem confundir domínios de clock distintos.
    """
    cabecalho = f"{secao.upper()}:"
    em_secao = False
    valores: list[int] = []
    for linha in conteudo.splitlines():
        limpa = linha.strip()
        if not limpa:
            continue
        if limpa.upper() == cabecalho:
            em_secao = True
            continue
        if em_secao:
            if limpa.endswith(":") and not limpa[0].isdigit():
                break
            for mhz in re.findall(r"(\d+)\s*mhz\b", limpa, flags=re.IGNORECASE):
                val = int(mhz)
                if val > 0:
                    valores.append(val)
    return max(valores) if valores else None


def _ler_sclk_max_mhz(
    amd_smi: str,
    gpu_idx: int,
    dir_sysfs: Path | None,
    alvo: str,
) -> int:
    """Descobre dinamicamente o teto físico de SCLK (MHz) da GPU com cadeia de fallbacks segura.

    @param amd_smi Caminho do executável `amd-smi`.
    @param gpu_idx Índice lógico da GPU no `amd-smi`.
    @param dir_sysfs Diretório `device` no sysfs da GPU, se localizado.
    @param alvo Alvo AMDGPU (`'gfx950'` ou `'gfx942'`) para fallback final.
    @return Teto de frequência SCLK em MHz.
    @llmdoc Ordem de descoberta: (1) `amd-smi metric -g <id> -c` seção `GFX_0:` (`MAX_CLK:`);
            (2) sysfs `pp_od_clk_voltage` seção `OD_SCLK:`; (3) fallback por silício (`2200` gfx950, `2100` gfx942).
    """
    proc = _executar_comando_smi([amd_smi, "metric", "-g", str(gpu_idx), "-c"])
    if proc is not None and proc.returncode == 0:
        max_gfx0: int | None = None
        max_gfx_generico: int | None = None
        secao_ativa: str | None = None
        indent_secao = -1
        for linha in proc.stdout.splitlines():
            if not linha.strip():
                continue
            indent = len(linha) - len(linha.lstrip())
            limpa = linha.strip()
            if secao_ativa is not None and indent <= indent_secao:
                secao_ativa = None
                indent_secao = -1
            if re.fullmatch(r"GFX_0\s*:", limpa, flags=re.IGNORECASE):
                secao_ativa = "gfx0"
                indent_secao = indent
                continue
            if re.fullmatch(r"GFX(?:_\d+)?\s*:", limpa, flags=re.IGNORECASE):
                secao_ativa = "gfx"
                indent_secao = indent
                continue
            if secao_ativa is not None:
                m_max = re.search(r"\bMAX_CLK\s*:\s*(\d+)(?:\s*MHz)?\b", limpa, flags=re.IGNORECASE)
                if m_max:
                    val = int(m_max.group(1))
                    if val > 0:
                        if secao_ativa == "gfx0":
                            max_gfx0 = val
                            break
                        if max_gfx_generico is None:
                            max_gfx_generico = val
        if max_gfx0 is not None:
            return max_gfx0
        if max_gfx_generico is not None:
            return max_gfx_generico

    if dir_sysfs is not None:
        od_arq = dir_sysfs / "pp_od_clk_voltage"
        if od_arq.is_file():
            try:
                conteudo = od_arq.read_text(encoding="utf-8", errors="ignore")
                sclk_od = _ler_max_mhz_secao_pp_od(conteudo, "OD_SCLK")
                if sclk_od is not None:
                    return sclk_od
            except OSError:
                pass

    return _SCLK_FALLBACK_POR_ALVO.get(alvo, 2100)


def _ler_fclk_max_mhz(dir_sysfs: Path | None) -> int | None:
    """Descobre dinamicamente o teto físico de FCLK (MHz) via sysfs sem inventar valores quando ausente.

    @param dir_sysfs Diretório `device` no sysfs da GPU, se localizado.
    @return Frequência máxima de FCLK em MHz ou `None` quando o hardware/driver não expõe FCLK.
    @llmdoc Lê `pp_od_clk_voltage` (`OD_FCLK:`) e faz fallback para `pp_dpm_fclk`; omite com segurança se ausente.
    """
    if dir_sysfs is None:
        return None

    od_arq = dir_sysfs / "pp_od_clk_voltage"
    if od_arq.is_file():
        try:
            conteudo = od_arq.read_text(encoding="utf-8", errors="ignore")
            fclk_od = _ler_max_mhz_secao_pp_od(conteudo, "OD_FCLK")
            if fclk_od is not None:
                return fclk_od
        except OSError:
            pass

    dpm_arq = dir_sysfs / "pp_dpm_fclk"
    if dpm_arq.is_file():
        try:
            conteudo_dpm = dpm_arq.read_text(encoding="utf-8", errors="ignore")
            valores = [
                int(m)
                for m in re.findall(r"(\d+)\s*mhz\b", conteudo_dpm, flags=re.IGNORECASE)
                if int(m) > 0
            ]
            if valores:
                return max(valores)
        except OSError:
            pass

    return None


def _ler_ppt0_atual_w(dir_sysfs: Path | None) -> int | None:
    """Lê o limite atual de potência PPT0 (em Watts) configurado em `hwmon/hwmon*/power1_cap`.

    @param dir_sysfs Diretório `device` no sysfs da GPU, se localizado.
    @return Limite atual de potência em Watts (convertido de micro-watts) ou `None` quando indisponível.
    @llmdoc Permite registrar explicitamente mudanças de power cap (`was <N>W`) durante o auto-tuning.
    """
    if dir_sysfs is None:
        return None
    hwmon_raiz = dir_sysfs / "hwmon"
    if hwmon_raiz.is_dir():
        for hwmon_dir in sorted(hwmon_raiz.glob("hwmon*")):
            cap_arq = hwmon_dir / "power1_cap"
            if not cap_arq.is_file():
                continue
            try:
                bruto_uw = int(cap_arq.read_text(encoding="utf-8", errors="ignore").strip())
                watts = bruto_uw // 1_000_000
                if watts > 0:
                    return watts
            except (OSError, ValueError):
                continue
    return None


def _ler_ppt0_max_w(amd_smi: str, gpu_idx: int, dir_sysfs: Path | None) -> int | None:
    """Descobre dinamicamente o teto físico de potência PPT0 (em Watts) da GPU.

    @param amd_smi Caminho do executável `amd-smi`.
    @param gpu_idx Índice lógico da GPU no `amd-smi`.
    @param dir_sysfs Diretório `device` no sysfs da GPU, se localizado.
    @return Limite máximo PPT0 em Watts ou `None` quando não determinável.
    @llmdoc Lê `hwmon/hwmon*/power1_cap_max` (convertendo micro-watts para Watts) com fallback em `amd-smi set -h`.
    """
    _ = gpu_idx
    if dir_sysfs is not None:
        hwmon_raiz = dir_sysfs / "hwmon"
        if hwmon_raiz.is_dir():
            for hwmon_dir in sorted(hwmon_raiz.glob("hwmon*")):
                cap_max_arq = hwmon_dir / "power1_cap_max"
                if not cap_max_arq.is_file():
                    continue
                try:
                    bruto_uw = int(cap_max_arq.read_text(encoding="utf-8", errors="ignore").strip())
                    watts = bruto_uw // 1_000_000
                    if watts > 0:
                        return watts
                except (OSError, ValueError):
                    continue

    proc = _executar_comando_smi([amd_smi, "set", "-h"])
    if proc is not None:
        saida = f"{proc.stdout}\n{proc.stderr}"
        m_ppt = re.search(r"PPT0\s+max\s+cap\s*:\s*(\d+)\s*W\b", saida, flags=re.IGNORECASE)
        if not m_ppt:
            m_ppt = re.search(r"PPT0[^\n]*?max[^\n]*?(\d+)\s*W\b", saida, flags=re.IGNORECASE)
        if m_ppt:
            watts = int(m_ppt.group(1))
            if watts > 0:
                return watts

    return None


def aplicar_tuning_clock_gpu(
    gpu_idx: int | None = None,
    *,
    alvo: str | None = None,
    silencioso: bool = False,
) -> dict[str, Any]:
    """Aplica auto-tuning idempotente de piso de clock (`SCLK`, `FCLK`) e teto de potência (`PPT0`) na GPU.

    @param gpu_idx Índice físico da GPU no `amd-smi` (quando `None`, resolve via `resolver_gpu_fisica_padrao()`).
    @param alvo Alvo AMDGPU opcional (`'gfx942'` ou `'gfx950'`); detectado automaticamente se omitido.
    @param silencioso Quando `True`, suprime mensagens de log em stdout/stderr.
    @return Dicionário estruturado com o estado da operação (`aplicado`, `motivo` ou `alvo`, `gpu_idx`,
            `sclk_mhz`, `fclk_mhz`, `ppt0_w`, `ppt0_anterior_w`, `avisos`, `erros`).
    @llmdoc Descobre dinamicamente os tetos físicos reais via `amd-smi` e sysfs, respeita `REDLINE_AUTO_POWER_CAP=0`,
            alerta quando `sclk_max` está abaixo do nominal, nunca usa `sudo` interativo e nunca lança exceção.
    """
    if _tuning_desabilitado_por_env():
        return {"aplicado": False, "motivo": "disabled_by_env"}

    amd_smi = _localizar_amd_smi()
    if amd_smi is None:
        return {"aplicado": False, "motivo": "amd_smi_not_found"}

    obter_euid = getattr(os, "geteuid", None)
    if callable(obter_euid) and int(obter_euid()) != 0:
        if not silencioso:
            print(
                "[gpu] Clock/power lock skipped (requires root; set REDLINE_AUTO_CLOCK_LOCK=0 to silence)",
                flush=True,
            )
        return {"aplicado": False, "motivo": "requires_root"}

    gpu_resolvida = resolver_gpu_fisica_padrao() if gpu_idx is None else int(gpu_idx)
    if gpu_resolvida is None:
        return {"aplicado": False, "motivo": "unresolvable_visible_devices"}
    gpu_id = int(gpu_resolvida)
    alvo_resolvido = _detectar_alvo_para_tuning(amd_smi, gpu_id, alvo)
    dir_sysfs = _localizar_sysfs_gpu(amd_smi, gpu_id)

    sclk_alvo = _ler_sclk_max_mhz(amd_smi, gpu_id, dir_sysfs, alvo_resolvido)
    fclk_alvo = _ler_fclk_max_mhz(dir_sysfs)
    ppt0_atual_w = _ler_ppt0_atual_w(dir_sysfs)
    ppt0_alvo = None if _power_cap_desabilitado_por_env() else _ler_ppt0_max_w(amd_smi, gpu_id, dir_sysfs)

    avisos: list[str] = []
    sclk_nominal = _SCLK_FALLBACK_POR_ALVO.get(alvo_resolvido)
    if sclk_nominal is not None and sclk_alvo < sclk_nominal:
        aviso_sclk = (
            f"current sclk_max={sclk_alvo}MHz is below nominal {sclk_nominal}MHz for {alvo_resolvido}"
        )
        avisos.append(aviso_sclk)
        if not silencioso:
            print(
                f"[gpu] WARNING on {alvo_resolvido} GPU {gpu_id}: {aviso_sclk}",
                file=sys.stderr,
                flush=True,
            )

    erros: list[str] = []
    sclk_aplicado: int | None = None
    fclk_aplicado: int | None = None
    ppt0_aplicado: int | None = None

    comandos: list[tuple[str, int, list[str]]] = [
        ("sclk", sclk_alvo, [amd_smi, "set", "-g", str(gpu_id), "-L", "sclk", "min", str(sclk_alvo)]),
    ]
    if fclk_alvo is not None:
        comandos.append(
            ("fclk", fclk_alvo, [amd_smi, "set", "-g", str(gpu_id), "-L", "fclk", "min", str(fclk_alvo)])
        )
    if ppt0_alvo is not None:
        comandos.append(
            ("ppt0", ppt0_alvo, [amd_smi, "set", "-g", str(gpu_id), "-o", str(ppt0_alvo), "ppt0"])
        )

    for chave, valor, cmd in comandos:
        proc = _executar_comando_smi(cmd, timeout_s=10)
        if proc is None:
            erros.append(f"{chave}: command execution failed or timed out")
            continue
        saida_comb = "\n".join(p for p in (proc.stdout, proc.stderr) if p)
        saida_upper = saida_comb.upper()
        if chave == "fclk" and "NOT_SUPPORTED" in saida_upper:
            # Firmware/driver não expõe escrita para FCLK (ex.: MI350X) — ignorar sem falso erro.
            continue
        falha_status = (
            "NOT_SUPPORTED" in saida_upper
            or ("AMDSMI_STATUS_" in saida_upper and "SUCCESS" not in saida_upper)
            or ("UNABLE TO SET" in saida_upper)
        )
        if proc.returncode != 0 or falha_status:
            linhas_uteis = [
                ln.strip()
                for ln in saida_comb.splitlines()
                if ln.strip() and not re.fullmatch(r"GPU:\s*\d+", ln.strip(), re.IGNORECASE)
            ]
            resumo_err = linhas_uteis[0] if linhas_uteis else f"exit code {proc.returncode}"
            erros.append(f"{chave}: {resumo_err}")
            continue
        if chave == "sclk":
            sclk_aplicado = valor
        elif chave == "fclk":
            fclk_aplicado = valor
        elif chave == "ppt0":
            ppt0_aplicado = valor

    aplicado = any(v is not None for v in (sclk_aplicado, fclk_aplicado, ppt0_aplicado))
    if not silencioso:
        partes: list[str] = []
        if sclk_aplicado is not None:
            partes.append(f"sclk_min={sclk_aplicado}MHz")
        if fclk_aplicado is not None:
            partes.append(f"fclk_min={fclk_aplicado}MHz")
        if ppt0_aplicado is not None:
            if ppt0_atual_w is not None and ppt0_atual_w != ppt0_aplicado:
                partes.append(f"ppt0={ppt0_aplicado}W (was {ppt0_atual_w}W)")
            else:
                partes.append(f"ppt0={ppt0_aplicado}W")
        if partes:
            print(
                f"[gpu] Auto-tuned {alvo_resolvido} GPU {gpu_id}: {' '.join(partes)}",
                flush=True,
            )
        if erros:
            prefixo = "Auto-tuning warnings" if aplicado else "Auto-tuning failed"
            print(
                f"[gpu] {prefixo} on {alvo_resolvido} GPU {gpu_id}: {'; '.join(erros)}",
                file=sys.stderr,
                flush=True,
            )

    return {
        "aplicado": aplicado,
        "alvo": alvo_resolvido,
        "gpu_idx": gpu_id,
        "sclk_mhz": sclk_aplicado,
        "fclk_mhz": fclk_aplicado,
        "ppt0_w": ppt0_aplicado,
        "ppt0_anterior_w": ppt0_atual_w,
        "avisos": avisos,
        "erros": erros,
    }


def _executar_cli(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI de `python -m redline.engine.gpu_arch` para inspeção e auto-tuning de clock.

    @param argv Lista opcional de argumentos de linha de comando.
    @return Código de saída (`0` em sucesso ou skip seguro; `1` se todos os comandos de tuning falharem).
    @llmdoc Permite ao serviço systemd `redline-clock-gfx.service` aplicar o auto-tuning dinâmico por silício.
    """
    parser = argparse.ArgumentParser(
        prog="python -m redline.engine.gpu_arch",
        description="REDLINE AMD Instinct GPU architecture inspection and clock/power auto-tuning",
    )
    parser.add_argument(
        "--aplicar-clock",
        action="store_true",
        help="Apply dynamic SCLK/FCLK/PPT0 auto-tuning for the target AMD Instinct GPU",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="Target physical GPU index for amd-smi (default: auto-resolved from ROCR/HIP_VISIBLE_DEVICES or 0)",
    )
    parser.add_argument(
        "--alvo",
        choices=ALVOS_GPU_SUPORTADOS,
        default=None,
        help="Optional explicit AMDGPU architecture override",
    )
    parser.add_argument(
        "--silencioso",
        action="store_true",
        help="Suppress stdout/stderr status messages",
    )
    args = parser.parse_args(argv)

    if args.aplicar_clock:
        res = aplicar_tuning_clock_gpu(gpu_idx=args.gpu, alvo=args.alvo, silencioso=args.silencioso)
        if not res.get("aplicado") and res.get("erros"):
            return 1
        return 0

    print(json.dumps(info_gpu_alvo(), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_executar_cli())
