"""Reserva dos contadores de desempenho da MI350X, feita pelo worker na partida.

Ligar contadores faz o driver 7.2.3 reescrever as filas de todos os processos, e nesta placa isso corrompe os kernels em
andamento. Com a reserva, o pedido de outro processo é recusado.

@package redline.engine.placas.contadores_gfx950
"""

from __future__ import annotations

import errno
import fcntl
import os
import struct
import time
from collections.abc import Callable
from pathlib import Path

NOS_KFD = Path("/sys/class/kfd/kfd/topology/nodes")
IOC_PROFILER = 0xC0284B28  # `AMDKFD_IOC_PROFILER`: `_IOWR('K', 0x28, 40 bytes)`
ESPERA_S = 5.0             # um coletor segura a reserva por frações de segundo


def reservar_contadores(log: Callable[[str], None]) -> None:
    """Reserva os contadores para este processo, sem ligar nenhum. Chame antes de criar filas; a reserva acaba com o processo.

    @param log Função que recebe uma linha de log, em inglês.
    @return None
    @llmdoc Sem a reserva o worker sobe do mesmo jeito e só avisa. Com o limitador de desempenho (PTL) presente não reserva,
            porque reservar o desligaria.
    """
    ids = [int((no / "gpu_id").read_text()) for no in sorted(NOS_KFD.iterdir(), key=lambda no: int(no.name))]
    gpus = [i for i in ids if i]
    visivel = os.environ.get("ROCR_VISIBLE_DEVICES", "0").split(",")[0]
    if any(Path("/sys/bus/pci/devices").glob("*/ptl")):
        motivo = "this host has the performance throttle limiter (PTL), which the reservation would turn off"
    elif not visivel.isdigit() or int(visivel) >= len(gpus):
        motivo = f"no GPU matches ROCR_VISIBLE_DEVICES={visivel}"
    else:
        # Campos: operação 0 (contadores), reservado, placa, `lock` = 1, `perfcount_enable` = 0 e enchimento.
        pedido = struct.pack("<10I", 0, 0, gpus[int(visivel)], 1, 0, 0, 0, 0, 0, 0)
        fd = os.open("/dev/kfd", os.O_RDWR | os.O_CLOEXEC)  # fica aberto até o fim do processo
        limite = time.monotonic() + ESPERA_S
        while True:
            try:
                fcntl.ioctl(fd, IOC_PROFILER, pedido)
                log("[worker] GPU counters reserved: profilers cannot disturb the queues of this worker.")
                return
            except OSError as exc:
                motivo = str(exc.strerror)
                if exc.errno != errno.EBUSY or time.monotonic() > limite:
                    break
                time.sleep(0.02)
    log(
        f"[worker] Warning: GPU counters not reserved ({motivo}). Do not collect GPU counters while this worker is running "
        "(rocprofv3, rocpctl or ProfilerMetrics in amd-metrics-exporter): on this GPU it can corrupt results."
    )
