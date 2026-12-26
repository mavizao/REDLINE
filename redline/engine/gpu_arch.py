"""Placa em uso: detecção, carga das bibliotecas nativas e ajuste de clock.

A placa é escolhida uma vez por processo. Símbolos, formato FP8 e limites de cada uma ficam em `redline.engine.placas`,
um arquivo por arquitetura.

@package redline.engine.gpu_arch
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import ctypes
import functools
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

ALVOS_GPU_SUPORTADOS = ("gfx942", "gfx950")
CODIGO_SAIDA_CONTEXTO_GPU_MORTO = 75
INTERVALO_SONDA_GPU_OCIOSA_S = 15.0
# Unrecoverable hipError_t numeric codes from ROCm <hip/hip_runtime_api.h>:
# 214 = hipErrorECCNotCorrectable, 700 = hipErrorIllegalAddress, 702 = hipErrorLaunchTimeOut,
# 709 = hipErrorContextIsDestroyed, 710 = hipErrorAssert, 715 = illegal instruction,
# 719 = hipErrorLaunchFailure (post-GPU-reset dead queue), 999 = hipErrorUnknown.
_CODIGOS_HIP_CONTEXTO_FATAL = frozenset({214, 700, 702, 709, 710, 715, 719, 999})
_RE_CODIGO_HIP_NATIVO = re.compile(
    r"(?:\bhip code\s+|\bfailed with rc=|\bfailed\s*\(rc=|\bfailed with return code\s+)(-?\d+)(?!\d)",
    re.IGNORECASE,
)
_PADROES_ERRO_CONTEXTO_GPU_FATAL = (
    "unspecified launch failure",
    "hiperrorlaunchfailure",
    "illegal memory access",
    "hiperrorillegaladdress",
    "illegal instruction",
    "hiperrorillegalinstruction",
    "launch timed out",
    "hiperrorlaunchtimeout",
    "device-side assert",
    "hiperrorassert",
    "uncorrectable ecc",
    "hiperroreccnotcorrectable",
    "hiperroreccuncorrectable",
    "context is destroyed",
    "hiperrorcontextisdestroyed",
    "gpu hang",
    "memory access fault by gpu",
    "hsa_status_error_exception",
    "hsa_status_error_invalid_queue",
    "queues of 1 process",
    "no longer usable",
    "cuda error: unknown error",
    "hip error: unknown error",
    "hiperrorunknown",
)
_VALORES_DESABILITAR_ENV = ("0", "false", "no", "off", "nao")
_CAMINHOS_AMD_SMI_PADRAO = (
    "/opt/rocm/bin/amd-smi",
    "/opt/rocm/core-10.2/bin/amd-smi",
)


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


class PlacaNaoDetectada(RuntimeError):
    """Nenhuma placa suportada foi detectada e nenhuma foi informada."""


def detectar_alvo_gpu() -> str:
    """Descobre a arquitetura da placa: a informada em `REDLINE_GPU_ARCH` ou a da GPU visível. Não há placa padrão.

    @return `"gfx942"` ou `"gfx950"` (MI350X).
    @throws ValueError Se `REDLINE_GPU_ARCH` trouxer uma arquitetura não suportada.
    @throws PlacaNaoDetectada Se não houver GPU visível ou se ela não for suportada.
    """
    validas = ", ".join(ALVOS_GPU_SUPORTADOS)
    informada = os.environ.get("REDLINE_GPU_ARCH", "").strip()
    if informada:
        alvo = _normalizar_alvo_gpu(informada)
        if alvo is None:
            raise ValueError(f"Invalid REDLINE_GPU_ARCH={informada!r}; expected one of: {validas}.")
        return alvo
    como_informar = f"Set REDLINE_GPU_ARCH to one of: {validas}."
    try:
        import torch
    except ImportError as exc:
        raise PlacaNaoDetectada(f"Cannot detect the GPU: PyTorch is not installed. {como_informar}") from exc
    if not torch.cuda.is_available():
        raise PlacaNaoDetectada(f"No GPU is visible to PyTorch. {como_informar}")
    props = torch.cuda.get_device_properties(0)
    alvo = _normalizar_alvo_gpu(props.gcnArchName)
    if alvo is None:
        raise PlacaNaoDetectada(f"Unsupported GPU {props.name!r} ({props.gcnArchName}). {como_informar}")
    return alvo


@functools.lru_cache(maxsize=1)
def placa_ativa() -> ModuleType:
    """Devolve o módulo da placa em uso, escolhido uma vez por processo.

    @return Módulo com `ALVO`, `LIMITES`, `ABI` e `SIMBOLOS` da arquitetura detectada.
    @throws RuntimeError Se a GPU não puder ser consultada ou não for suportada.
    """
    return importlib.import_module(f"redline.engine.placas.{detectar_alvo_gpu()}")


def configurar_simbolos(nome: str, lib: Any) -> Any:
    """Confere a ABI de uma biblioteca aberta e liga todos os símbolos que a placa declara.

    @param nome Nome da biblioteca, sem extensão (chave de `SIMBOLOS`).
    @param lib Biblioteca aberta por `ctypes`.
    @return A própria biblioteca, com `argtypes` e `restype` de todos os símbolos.
    @throws RuntimeError Se a ABI não bater ou faltar símbolo.
    """
    placa = placa_ativa()
    if nome in placa.ABI:
        simbolo, esperada = placa.ABI[nome]
        fn_abi = getattr(lib, simbolo)
        fn_abi.argtypes, fn_abi.restype = [], ctypes.c_uint32
        obtida = int(fn_abi())
        if obtida != esperada:
            raise RuntimeError(f"{nome}.so: ABI {obtida}, expected {esperada}; rebuild kernels/{placa.ALVO}.")
    faltando = []
    for simbolo, (retorno, argumentos) in placa.SIMBOLOS[nome].items():
        exportado = placa.NOMES_EXPORTADOS.get(simbolo, simbolo)
        fn = getattr(lib, exportado, None)
        if fn is None:
            faltando.append(exportado)
            continue
        fn.argtypes, fn.restype = argumentos, retorno
        setattr(lib, simbolo, fn)
    if faltando:
        raise RuntimeError(f"{nome}.so is missing {placa.ALVO} symbols: {', '.join(faltando)}.")
    return lib


@functools.lru_cache(maxsize=None)
def _abrir_biblioteca(nome: str, caminho: Path) -> ctypes.CDLL:
    """Abre um `.so`, confere a ABI e liga todos os símbolos que a placa declara.

    @param nome Nome da biblioteca, sem extensão (chave de `SIMBOLOS`).
    @param caminho Caminho absoluto do arquivo.
    @return Biblioteca com `argtypes` e `restype` de todos os símbolos.
    @throws FileNotFoundError Se o arquivo não existir.
    @throws RuntimeError Se a ABI não bater ou faltar símbolo.
    """
    placa = placa_ativa()
    if not caminho.is_file():
        raise FileNotFoundError(f"{caminho} not found; build kernels/{placa.ALVO} into {caminho.parent}.")
    return configurar_simbolos(nome, ctypes.CDLL(str(caminho)))


def carregar_biblioteca(nome: str, pasta_core: str | Path) -> ctypes.CDLL:
    """Carrega uma biblioteca nativa da pasta configurada, e só dela.

    @param nome Nome da biblioteca, sem extensão (ex.: `"prefill"`).
    @param pasta_core Pasta com os `.so` da placa em uso.
    @return Biblioteca pronta para uso; a mesma pasta devolve sempre o mesmo objeto.
    @throws FileNotFoundError Se o arquivo não existir na pasta.
    @throws RuntimeError Se a ABI não bater ou faltar símbolo da placa.
    """
    return _abrir_biblioteca(nome, (Path(pasta_core) / f"{nome}.so").resolve())


def pasta_core_padrao_gpu(raiz_repo: Path = Path(".")) -> Path:
    """Devolve a pasta dos `.so`: a de `REDLINE_BUILD_DIR` ou `build/<placa>` dentro do repositório.

    @param raiz_repo Raiz do repositório.
    @return Pasta das bibliotecas nativas.
    @throws PlacaNaoDetectada Se `REDLINE_BUILD_DIR` não existir no ambiente e a placa não puder ser detectada.
    """
    pasta = os.environ.get("REDLINE_BUILD_DIR", "").strip()
    return Path(pasta) if pasta else Path(raiz_repo) / "build" / detectar_alvo_gpu()


def bytes_fp8_da_placa(peso_u8: Any) -> Any:
    """Entrega os bytes FP8 E4M3FN do checkpoint no formato que o silício da placa lê.

    @param peso_u8 Tensor `uint8` com os códigos lidos do checkpoint.
    @return O mesmo tensor, ou uma cópia com `0x80` trocado por `0x00` onde esse byte seria NaN.
    """
    return peso_u8.masked_fill(peso_u8 == 0x80, 0) if placa_ativa().LIMITES.apagar_zero_negativo_fp8 else peso_u8


def limitar_alocador_torch() -> None:
    """Fixa o teto do alocador do PyTorch ao fim da carga, para a falta de HBM aparecer nele e não no driver.

    @return None
    @throws RuntimeError Se a HBM livre não cobrir a folga da placa.
    @llmdoc O teto é o que o PyTorch já reservou mais a HBM livre, menos `folga_fora_torch_mib`. O que o ROCm usa por fora já
            está descontado, porque não conta como livre. Um pedido negado pelo driver com a placa ocupada mexe nas filas em uso.
    """
    folga = placa_ativa().LIMITES.folga_fora_torch_mib << 20
    if folga == 0:
        return
    import torch

    torch.cuda.synchronize()
    livre, _ = torch.cuda.mem_get_info()
    if livre < folga:
        raise RuntimeError(f"Only {livre >> 20} MiB of HBM are free after loading; the engine needs {folga >> 20} MiB for ROCm.")
    teto = torch.cuda.memory_reserved() + livre - folga
    torch.cuda.set_per_process_memory_fraction(teto / torch.cuda.get_device_properties(0).total_memory)


def eh_erro_contexto_gpu_fatal(erro_ou_msg: BaseException | str | None) -> bool:
    """Indica se a exceção ou mensagem representa morte irrecuperável da fila/contexto HIP/ROCm do processo.

    @param erro_ou_msg Exceção capturada ou texto de erro emitido pelo motor.
    @return `True` quando as filas HSA/HIP do processo ficaram inutilizáveis (ex.: após `amdgpu GPU reset`
            do hipervisor SR-IOV -> `hipErrorLaunchFailure` / `unspecified launch failure`, `illegal memory access`,
            `device-side assert`, `uncorrectable ECC` ou `HSA_STATUS_ERROR_INVALID_QUEUE`), exigindo encerrar o worker
            com código `!= 0` para o `systemd` recriar o contexto ROCm; `False` para OOM, NaN/Inf ou validação.
    """
    if erro_ou_msg is None or isinstance(erro_ou_msg, ValueError):
        return False
    if isinstance(erro_ou_msg, BaseException):
        nome_tipo = type(erro_ou_msg).__name__
        if "OutOfMemory" in nome_tipo:
            return False
        texto = f"{nome_tipo}: {erro_ou_msg}"
    else:
        texto = str(erro_ou_msg)
    msg_low = texto.strip().lower()
    if not msg_low or "out of memory" in msg_low:
        return False
    if any(padrao in msg_low for padrao in _PADROES_ERRO_CONTEXTO_GPU_FATAL):
        return True
    for m_rc in _RE_CODIGO_HIP_NATIVO.finditer(texto):
        if int(m_rc.group(1)) in _CODIGOS_HIP_CONTEXTO_FATAL:
            return True
    return False


def registrar_monitor_gpu_fatal(motor: Any, callback: Callable[[str], None] | None) -> None:
    """Registra no motor o callback do daemon chamado ao detectar contexto/fila HIP irrecuperável.

    @param motor Instância residente do motor (`Qwen4`, `Flash-Next` ou `Mistral5`).
    @param callback Função `callback(motivo)` que sinaliza saída `!= 0` do daemon, ou `None` para desarmar.
    @return None
    """
    if callback is not None:
        ler_intervalo_sonda_gpu_ociosa_s()
    setattr(motor, "_ao_erro_gpu_fatal", callback)
    cond = getattr(motor, "_cond_escalonador", None)
    if cond is not None and hasattr(cond, "acquire") and hasattr(cond, "notify_all"):
        try:
            with cond:
                cond.notify_all()
        except Exception:
            pass


def notificar_se_erro_gpu_fatal(motor: Any, erro_ou_msg: BaseException | str | None) -> bool:
    """Aciona `_ao_erro_gpu_fatal` do motor quando `erro_ou_msg` indica contexto HIP/ROCm morto.

    @param motor Instância do motor onde o erro ocorreu.
    @param erro_ou_msg Exceção ou texto do erro.
    @return `True` se o erro era fatal de contexto GPU e o monitor foi notificado; `False` caso contrário.
    """
    cb = getattr(motor, "_ao_erro_gpu_fatal", None)
    if not callable(cb) or not eh_erro_contexto_gpu_fatal(erro_ou_msg):
        return False
    if isinstance(erro_ou_msg, BaseException):
        nome = type(erro_ou_msg).__name__
        bruto = str(erro_ou_msg)
        motivo = bruto if bruto.startswith(f"{nome}:") else f"{nome}: {bruto}"
    else:
        motivo = str(erro_ou_msg)
    cb(motivo.splitlines()[0] if motivo else "GPU context failure")
    return True


def ler_intervalo_sonda_gpu_ociosa_s() -> float:
    """Lê `REDLINE_GPU_IDLE_PROBE_S` com validação explícita (`<= 0` desabilita a sonda ociosa)."""
    bruto = os.environ.get("REDLINE_GPU_IDLE_PROBE_S", "").strip()
    if not bruto:
        return INTERVALO_SONDA_GPU_OCIOSA_S
    try:
        valor = float(bruto)
    except ValueError as exc:
        raise ValueError(f"Invalid REDLINE_GPU_IDLE_PROBE_S={bruto!r}; expected a finite number of seconds.") from exc
    if not math.isfinite(valor):
        raise ValueError(f"Invalid REDLINE_GPU_IDLE_PROBE_S={bruto!r}; expected a finite number of seconds.")
    return valor


class SondaFilaGPUOciosa:
    """Sonda periódica leve (4 B na stream padrão) executada pela thread dona da GPU apenas em ociosidade total.

    @llmdoc Detecta em até `INTERVALO_SONDA_GPU_OCIOSA_S` um `GPU reset` externo do hipervisor SR-IOV ocorrido
            com o servidor ocioso (`amdgpu: GPU reset: queues of 1 process(es) are no longer usable`), permitindo ao
            `worker_daemon` encerrar com código `!= 0` e ser recriado pelo supervisor antes da chegada de novos pedidos.
            Só dispara quando `_ao_erro_gpu_fatal` foi registrado pelo `worker_daemon`, evitando qualquer lançamento
            assíncrono em testes diretos de motor fora do daemon.
    """

    def __init__(self, intervalo_s: float | None = None) -> None:
        self._intervalo_s = ler_intervalo_sonda_gpu_ociosa_s() if intervalo_s is None else float(intervalo_s)
        self._proxima_sonda = time.monotonic() + max(0.0, self._intervalo_s)
        self._buf_gpu: Any = None

    def marcar_atividade(self, agora: float | None = None) -> None:
        """Adia a próxima sonda ociosa após qualquer passo real de prefill ou decode."""
        if self._intervalo_s > 0.0:
            t_atual = time.monotonic() if agora is None else agora
            self._proxima_sonda = t_atual + self._intervalo_s

    def vencida(self, ao_erro_fatal: Any, agora: float | None = None) -> bool:
        """Indica se o monitor fatal está armado e o prazo de ociosidade para sondar a fila HIP venceu."""
        if self._intervalo_s <= 0.0 or not callable(ao_erro_fatal):
            return False
        t_atual = time.monotonic() if agora is None else agora
        return t_atual >= self._proxima_sonda

    def executar(
        self,
        torch_mod: Any,
        ao_erro_fatal: Callable[[str], None] | None,
        agora: float | None = None,
    ) -> bool:
        """Despacha um `zero_()` de 4 B + `synchronize()` na stream padrão (deve rodar sob a trava GPU do motor).

        @param torch_mod Módulo `torch` do motor.
        @param ao_erro_fatal Callback registrado pelo `worker_daemon`.
        @param agora Timestamp monotônico opcional (para testes determinísticos).
        @return `True` quando a fila HIP está saudável (ou sem GPU CUDA ativa); `False` quando detectou contexto morto.
        """
        t_atual = time.monotonic() if agora is None else agora
        if self._intervalo_s > 0.0:
            self._proxima_sonda = t_atual + self._intervalo_s
        if not callable(ao_erro_fatal) or self._intervalo_s <= 0.0:
            return True
        cuda_mod = getattr(torch_mod, "cuda", None)
        fn_disp = getattr(cuda_mod, "is_available", None) if cuda_mod is not None else None
        if not callable(fn_disp) or not bool(fn_disp()):
            return True
        try:
            with torch_mod.inference_mode(False), torch_mod.no_grad():
                if self._buf_gpu is None:
                    self._buf_gpu = torch_mod.zeros((1,), dtype=torch_mod.int32, device="cuda")
                self._buf_gpu.zero_()
            fn_cur = getattr(cuda_mod, "current_stream", None)
            if callable(fn_cur):
                st_cur = fn_cur()
                if hasattr(st_cur, "synchronize"):
                    st_cur.synchronize()
                    return True
            if hasattr(cuda_mod, "synchronize"):
                cuda_mod.synchronize()
            return True
        except BaseException as exc:
            if eh_erro_contexto_gpu_fatal(exc):
                nome = type(exc).__name__
                bruto = str(exc)
                motivo = bruto if bruto.startswith(f"{nome}:") else f"{nome}: {bruto}"
                ao_erro_fatal(motivo.splitlines()[0] if motivo else nome)
                return False
            if isinstance(exc, Exception):
                print(
                    f"[gpu] Warning: non-fatal error during idle GPU queue probe: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                return True
            raise


def _sclk_nominal_mhz(alvo: str) -> int:
    """Lê o clock nominal no arquivo da placa, sem abrir a GPU.

    @param alvo `"gfx942"` ou `"gfx950"`.
    @return SCLK nominal em MHz.
    """
    return importlib.import_module(f"redline.engine.placas.{alvo}").LIMITES.sclk_nominal_mhz


def info_gpu_alvo() -> dict[str, Any]:
    """Descreve a placa em uso para logs, worker e catálogo HTTP.

    @return Dicionário com `alvo`, `arquitetura`, `precisao_fp8` e `vram_gb`.
    """
    placa = placa_ativa()
    return {
        "alvo": placa.ALVO,
        "arquitetura": placa.LIMITES.arquitetura,
        "precisao_fp8": placa.LIMITES.precisao_fp8,
        "vram_gb": placa.LIMITES.vram_gb,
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
    """Resolve o alvo AMDGPU para o auto-tuning sem exigir import pesado do PyTorch.

    @param amd_smi Caminho do executável `amd-smi`.
    @param gpu_idx Índice lógico da GPU no `amd-smi`.
    @param alvo_explicito Alvo fornecido explicitamente pelo chamador, se houver.
    @return Identificador normalizado da arquitetura.
    @llmdoc Ordem de resolução: argumento explícito -> `REDLINE_GPU_ARCH` -> `amd-smi static` ->
            `detectar_alvo_gpu`.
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

    return detectar_alvo_gpu()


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
    @param alvo Alvo AMDGPU para fallback final.
    @return Teto de frequência SCLK em MHz.
    @llmdoc Ordem de descoberta: (1) `amd-smi metric -g <id> -c` seção `GFX_0:` (`MAX_CLK:`); (2) sysfs
            `pp_od_clk_voltage` seção `OD_SCLK:`; (3) fallback por silício.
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

    return _sclk_nominal_mhz(alvo)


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
    @param alvo Alvo AMDGPU opcional; detectado automaticamente se omitido.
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
    sclk_nominal = _sclk_nominal_mhz(alvo_resolvido)
    if sclk_alvo < sclk_nominal:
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
