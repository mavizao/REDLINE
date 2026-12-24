"""Testes sem GPU: informa a placa, porque o motor não tem uma padrão, e troca a stream da GPU por uma vazia."""

import os
from types import SimpleNamespace

import pytest
import torch

from redline.engine.gpu_arch import placa_ativa

if not torch.cuda.is_available():
    os.environ.setdefault("REDLINE_GPU_ARCH", "gfx942")
    torch.cuda.current_stream = lambda *_a: SimpleNamespace(cuda_stream=0, synchronize=lambda: None, wait_event=lambda _e: None)
    torch.cuda.synchronize = lambda *_a: None


@pytest.fixture(autouse=True)
def _placa_do_teste():
    """Relê a placa depois de cada teste, porque alguns informam outra em `REDLINE_GPU_ARCH`."""
    yield
    placa_ativa.cache_clear()
