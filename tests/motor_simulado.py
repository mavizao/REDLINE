"""Estado mínimo dos motores para testes sem GPU.

O construtor real aloca na GPU. `motor_vazio` cria o objeto sem ele e entrega, só quando o teste não definiu, o mesmo
estado que o construtor sempre deixa pronto: contadores zerados, limites da placa e buffers do decode em CPU.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import threading
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from redline.engine.flash_next_engine import CAMADAS_GDN_QWEN38, MotorStandaloneMI300
from redline.engine.gpu_arch import ALVOS_GPU_SUPORTADOS, detectar_alvo_gpu, placa_ativa
from redline.engine.host_resources import CachePrefixoTier2RAM, PerfilRecursosHost, PoolPreprocessamentoCPU
from redline.engine.mistral5_engine import _AlocadorPaginasDSAM5
from redline.engine.qwen4_engine import CAMADAS_GDN_QWEN4, CAMADAS_QSA_QWEN4, AlocadorPaginasQSAQwen4, PoolCheckpointsGDNPLE

RAIZ = Path(__file__).resolve().parents[1]
_FABRICAS = {"empty", "zeros", "ones", "full", "tensor", "arange", "as_tensor", "empty_like", "zeros_like"}


_STREAM = SimpleNamespace(cuda_stream=0, synchronize=lambda: None, wait_stream=lambda _s: None, wait_event=lambda _e: None)


class _GrafoFalso:
    """Grafo que não repete o corpo: o teste vê só a execução da captura."""

    def replay(self) -> None:
        pass


_CUDA = {
    "synchronize": lambda *a: None,
    "is_available": lambda: False,
    "current_stream": lambda *a: _STREAM,
    "stream": lambda _s: contextlib.nullcontext(),
    "graph": lambda *a, **k: contextlib.nullcontext(),
    "CUDAGraph": _GrafoFalso,
}


def completar_cuda(cuda: Any) -> Any:
    """Dá ao `cuda` simulado as funções de stream e de grafo que o teste não definiu."""
    if not hasattr(cuda, "current_stream"):
        # A espera pela stream corrente conta como sincronização no `cuda` do teste.
        st = SimpleNamespace(**{**vars(_STREAM), "synchronize": lambda: cuda.synchronize()})
        cuda.current_stream = staticmethod(lambda *a: st) if isinstance(cuda, type) else (lambda *a: st)
    for k, v in _CUDA.items():
        if not hasattr(cuda, k):
            setattr(cuda, k, staticmethod(v) if isinstance(cuda, type) else v)
    return cuda


class TorchCPU:
    """`torch` com toda alocação em CPU: ignora `device` e `pin_memory`."""

    cuda = completar_cuda(SimpleNamespace())

    def __getattr__(self, nome: str) -> Any:
        real = getattr(torch, nome)
        if nome not in _FABRICAS:
            return real

        def criar(*args: Any, **kw: Any) -> torch.Tensor:
            kw.pop("device", None)
            kw.pop("pin_memory", None)
            r = real(*args, **kw)
            return r.zero_() if nome == "empty" and r.numel() < 1 << 24 else r  # conteúdo previsível

        return criar


def torch_parcial(**trocas: Any) -> TorchCPU:
    """`torch` em CPU com alguns nomes trocados pelo teste; o que `cuda` não trouxer vem da versão sem GPU."""
    t = TorchCPU()
    if "cuda" in trocas:
        t.cuda = completar_cuda(trocas.pop("cuda"))
    for k, v in trocas.items():
        setattr(t, k, v)
    return t


def lib_lookup_real() -> Any:
    """Devolve os símbolos `mk_lookup_*` (só CPU) das `.so` da placa informada ou, na falta delas, das de outra placa."""
    for alvo in sorted(ALVOS_GPU_SUPORTADOS, key=lambda a: a != detectar_alvo_gpu()):
        placa = importlib.import_module(f"redline.engine.placas.{alvo}")
        lib = type("LibLookup", (), {"placa": alvo})()
        for nome in ("prefill", "speculative_tree"):
            so = RAIZ / "build" / alvo / f"{nome}.so"
            if not so.is_file():
                break
            aberta = ctypes.CDLL(str(so))
            for simbolo, (retorno, argumentos) in placa.SIMBOLOS[nome].items():
                if simbolo.startswith("mk_lookup"):
                    fn = getattr(aberta, simbolo)
                    fn.argtypes, fn.restype = argumentos, retorno
                    setattr(lib, simbolo, fn)
        else:
            return lib
    pytest.skip("prefill.so and speculative_tree.so are not built on this host")


_BLOCOS_FLASH = {
    "pacote_mg_b1": "saida_megagrafo_b1",
    "h_pacote_mg_b1": "h_saida_megagrafo_b1",
    "alvos_e_invalidas": "alvos_target",
    "h_alvos_e_invalidas": "h_alvos_target",
}
_BLOCOS_QWEN4 = {
    "_buf_pacote_mg_b1_gpu": "_buf_saida_megagrafo_b1_gpu",
    "_pin_pacote_mg_b1": "_pin_saida_megagrafo_b1",
    "_buf_pacote_mg_lote_gpu": "_buf_saida_megagrafo_lote_gpu",
    "_buf_alvos_e_invalidas_gpu": "_buf_alvos_i32_gpu",
    "_pin_alvos_e_invalidas": "_pin_alvos_i32",
}


class BufsFlash(dict):
    """Buffers do HIP Graph do Flash: a chave que o teste não definiu vem do alocador real, em CPU."""

    def __setitem__(self, chave: str, valor: Any) -> None:
        if chave.endswith("saida_megagrafo_lote") or chave == "x_hc":
            for k in [k for k in self if k.startswith("views_")]:
                del self[k]
        dict.__setitem__(self, chave, valor)

    def __missing__(self, chave: str) -> Any:
        if chave in _BLOCOS_FLASH:
            return self[_BLOCOS_FLASH[chave]]
        if chave.startswith("np_") and isinstance(dict.get(self, "h_" + chave[3:]), torch.Tensor):
            valor: Any = self["h_" + chave[3:]].numpy()
        elif chave.startswith("mv_"):
            valor = memoryview(self["np_" + chave[3:]].reshape(-1))
        elif chave == "views_x_hc_linhas" and "x_hc" in self:
            valor = tuple(self["x_hc"].split(1))
        elif chave.startswith("views_") and chave.endswith("saida_mg_lote"):
            base = {"views_saida_mg_lote": "saida_megagrafo_lote", "views_h_saida_mg_lote": "h_saida_megagrafo_lote"}.get(
                chave, "np_saida_megagrafo_lote")
            valor = {b: self[base][:b] for b in range(1, 9)}
        else:
            with torch.inference_mode(False):
                valor = _buffers_flash()[chave]
        self[chave] = valor
        return valor


def _buffers_flash() -> dict[str, Any]:
    """Roda o alocador real do HIP Graph em CPU, com três vagas e contexto curto."""
    aux = MotorStandaloneMI300.__new__(MotorStandaloneMI300)
    aux.__dict__.update(torch=TorchCPU(), vagas=2, _slots_estado=3, contexto_max=4096, colunas_qsa=256,
                        _limites=placa_ativa().LIMITES, pesos_gpu=defaultdict(lambda: torch.zeros(1)))
    aux.estados_gpu = {"model.layers.1.ple.ple_conv_state": torch.zeros(3, 1)}
    for c in CAMADAS_GDN_QWEN38:
        for nome in ("conv_state", "replayssm.ckpt"):
            aux.estados_gpu[f"model.layers.{c}.linear_attn.{nome}"] = torch.zeros(3, 1)
    return aux._alocar_buffers_hipgraph_flash()


def consultar(indice: Any, seq: list[int], max_k: int, min_ngram: int, max_ngram: int = 8) -> tuple[list[int], int]:
    """Consulta o índice compartilhado com a sequência inteira: o último token é a âncora."""
    seq = [int(x) for x in seq]
    return indice.consultar_k(seq[-1], max_k, min_ngram, max_ngram, contexto=seq[:-1], vocab=2**31 - 1)




# Valores que o construtor sempre define, em miniatura.
_COMUNS: dict[str, Any] = {
    "_limites": lambda: placa_ativa().LIMITES,
    "pesos_gpu": lambda: _Pesos(),
    "_lookup_compartilhado": lambda: None,
    "_cache_tier2": lambda: CachePrefixoTier2RAM(0, usar_pinned=False),
    "_lib_lookup": lambda: None,
    "_cache_ram": lambda: CachePrefixoTier2RAM(0, usar_pinned=False),
    "_pool_prep": lambda: PoolPreprocessamentoCPU(max_workers=1),
    "_perfil_host": PerfilRecursosHost.detectar,
    "_fechado": lambda: False,
    "_encerrando": lambda: False,
    "_hg_stream": lambda: _STREAM,
    "_stream_captura": lambda: _STREAM,
    "_cond_escalonador": threading.Condition,
    "_fila_trabalhos": deque,
    "_fila_pendentes": deque,
    "_thread_escalonador": lambda: threading.Thread(target=int),
}


def _ESTADOS_QWEN4() -> dict[str, torch.Tensor]:
    """Estados recorrentes de nove vagas, com um elemento por vaga."""
    e = {f"model.layers.{k}.linear_attn.{n}": torch.zeros(9, 1) for k in CAMADAS_GDN_QWEN4 for n in ("estado_S", "conv_state")}
    e["model.layers.1.ple.ple_ngram_state"] = torch.zeros((9, 2), dtype=torch.int64)
    e["model.layers.1.ple.ple_conv_state"] = torch.zeros(9, 1)
    return e


def _ESTADOS_FLASH() -> dict[str, torch.Tensor]:
    """Estados recorrentes de nove vagas, com um elemento por vaga."""
    e = {f"model.layers.{k}.linear_attn.{n}": torch.zeros(9, 1) for k in CAMADAS_GDN_QWEN38 for n in ("replayssm.ckpt", "conv_state")}
    e["model.layers.1.ple.ple_ngram_state"] = torch.zeros((9, 2), dtype=torch.int64)
    e["model.layers.1.ple.ple_conv_state"] = torch.zeros(9, 1)
    return e

_POR_CLASSE: dict[str, dict[str, Any]] = {
    "MotorQwen4MI300": {
        "estados_gpu": _ESTADOS_QWEN4,
        "_lib_dec": lambda: _LibCompleta(),
        "_lib_hip": lambda: _LibCompleta(),
        "_passos_por_bucket": lambda: {b: 0 for b in range(1, 9)},
        "_lm_head_poda2": lambda: {"q8": torch.zeros(1, dtype=torch.int8), "escala": torch.zeros(1), "cota": torch.zeros(1)},
        "_prefixos_qsa": lambda: [*(f"model.layers.{c}.self_attn" for c in CAMADAS_QSA_QWEN4), "draft::model.layers.0.self_attn"],
        "_dev_gdn_replay_n": lambda: torch.zeros(9, dtype=torch.int32),
        "_dev_gdn_buf_idx": lambda: torch.zeros(9, dtype=torch.int32),
        "_pool_ckpts_gdn": PoolCheckpointsGDNPLE,
        "_gdn_replay_buf_all": lambda: torch.zeros(len(CAMADAS_GDN_QWEN4), 2, 9, 1, 1, 1),
        "_alocador_qsa": lambda: AlocadorPaginasQSAQwen4(4096, TorchCPU()),
        "_buckets_lote": lambda: tuple(range(1, 9)),
        "_mrope_delta_b1_gpu_val": lambda: 0,
        "_ultimo_slot_ids_lote": lambda: None,
        "_pool_grafos": lambda: None,
    },
    "MotorStandaloneMI300": {
        "estados_gpu": _ESTADOS_FLASH,
        "_passos_por_bucket": lambda: {b: 0 for b in range(1, 9)},
        "_passos_hipgraph_por_bucket": lambda: {b: 0 for b in range(1, 9)},
        "_hg_bufs": BufsFlash,
        "pasta_core": lambda: RAIZ / "build" / placa_ativa().ALVO,
        "_lib_flash_decode": lambda: _LibCompleta(),
        "ple": lambda: SimpleNamespace(juntar_decode=lambda *_a: None, estatisticas=dict),
        "_buf_h_alvo_por_slot": lambda: torch.zeros((9, 1, 10240), dtype=torch.bfloat16),
        "colunas_qsa": lambda: 256,
    },
    "MotorMistral5MI350": {
        "_num_paginas_kv": lambda: 64,
        "_alocador_paginas": lambda: _AlocadorPaginasDSAM5(64),
    },
}
_PREFIXOS_BUFFER = ("_max_l_", "_g_stride", "_presenca_", "_buf_", "_pin_", "_refs_", "_views_", "_ptrs_", "_gdn_", "_ple_conv_ptr")


def _buffers_qwen4(motor: Any, cls: type) -> dict[str, Any]:
    """Roda o alocador real do decode em CPU, com os tamanhos do motor simulado."""
    d = motor.__dict__
    aux = cls.__new__(cls)
    vagas = int(d.get("vagas", 2))
    aux.__dict__.update(
        torch=TorchCPU(),
        vagas=vagas,
        _slot_pad=vagas,
        paginas_qsa=int(d.get("paginas_qsa", 64)),
        _pagina_pad=int(d.get("_pagina_pad", 64)),
        _b_max_lote=int(d.get("_b_max_lote", min(vagas, 8))),
        _buckets_lote=tuple(d.get("_buckets_lote", range(1, min(vagas, 8) + 1))),
        contexto_max=int(d.get("contexto_max", 4096)),
        colunas_qsa=int(d.get("colunas_qsa", 64)),
        _limites=placa_ativa().LIMITES,
        cfg_text=d.get("cfg_text", {}),
        estados_gpu={},
    )
    for c in CAMADAS_GDN_QWEN4:
        p = f"model.layers.{c}.linear_attn"
        aux.estados_gpu[f"{p}.estado_S"] = torch.zeros(vagas + 1, 1)
        aux.estados_gpu[f"{p}.conv_state"] = torch.zeros(vagas + 1, 1)
    aux.estados_gpu["model.layers.1.ple.ple_ngram_state"] = torch.zeros((vagas + 1, 2), dtype=torch.int64)
    aux.estados_gpu["model.layers.1.ple.ple_conv_state"] = torch.zeros(vagas + 1, 1)
    antes = set(aux.__dict__)
    cls._alocar_buffers_decode_estaticos(aux)
    return {k: v for k, v in aux.__dict__.items() if k not in antes}


class _LibCompleta(SimpleNamespace):
    """Biblioteca simulada: o kernel que o teste não definiu devolve sucesso sem escrever nada."""

    def __getattr__(self, nome: str) -> Any:  # noqa: D105
        if not nome.startswith("mk_"):
            raise AttributeError(nome)
        return lambda *_a, **_kw: 0


class _Estados(dict):
    """Estados simulados: a chave que o teste não definiu vira nove vagas de um elemento."""

    def __missing__(self, chave: str) -> torch.Tensor:
        with torch.inference_mode(False):
            self[chave] = torch.zeros((9, 1))
        return self[chave]


class _Pesos(dict):
    """Pesos simulados: a chave que o teste não definiu vira um tensor de um elemento."""

    def __missing__(self, chave: str) -> torch.Tensor:
        self[chave] = torch.zeros((1, 1), dtype=torch.bfloat16)
        return self[chave]


def motor_vazio(cls: type) -> Any:
    """Cria um motor sem rodar o construtor.

    @param cls Classe do motor.
    @return Instância que completa sozinha o estado que o teste não definiu.
    """
    padroes = {**_COMUNS, **_POR_CLASSE.get(cls.__name__, {})}

    def __getattr__(self: Any, nome: str) -> Any:
        d = self.__dict__
        if _BLOCOS_QWEN4.get(nome) in d:
            return d[_BLOCOS_QWEN4[nome]]
        if nome.endswith("_np") and isinstance(d.get(nome[:-3]), torch.Tensor):
            valor: Any = d[nome[:-3]].numpy()
        elif nome.endswith("_u32_np") and isinstance(d.get(nome[:-7]), torch.Tensor):
            valor = d[nome[:-7]].numpy().view(np.uint32)
        elif nome.startswith("_views_") and nome.endswith("_por_slot") and hasattr(self, "_buf_" + nome[7:]):
            valor = tuple(getattr(self, "_buf_" + nome[7:]))
        elif nome in ("_views_saida_mg_lote_pin", "_views_saida_mg_lote_gpu"):
            base = getattr(self, "_pin_saida_megagrafo_lote" if nome.endswith("pin") else "_buf_saida_megagrafo_lote_gpu")
            valor = {b: base[:b] for b in range(1, 9)}
        elif nome.startswith("_pin_") and nome.endswith("_mv") and hasattr(self, nome[:-3] + "_np"):
            valor = memoryview(getattr(self, nome[:-3] + "_np").reshape(-1))
        elif nome in padroes:
            with torch.inference_mode(False):
                valor = padroes[nome]()
        elif nome.startswith("_grafos_"):
            valor = {}
        elif nome.startswith(("_passos_", "_total_")):
            valor = 0
        elif nome.startswith(("_voo_", "_estado_megagrafo", "_ev_")):
            valor = None
        elif cls.__name__ == "MotorQwen4MI300" and nome.startswith(_PREFIXOS_BUFFER) and not d.get("_sim_alocando"):
            if "_sim_buffers" not in d:
                d["_sim_alocando"] = True
                try:
                    with torch.inference_mode(False):
                        d["_sim_buffers"] = _buffers_qwen4(self, cls)
                finally:
                    d["_sim_alocando"] = False
            if nome not in d["_sim_buffers"]:
                raise AttributeError(f"{cls.__name__!r} object has no attribute {nome!r}")
            valor = d["_sim_buffers"][nome]
        else:
            raise AttributeError(f"{cls.__name__!r} object has no attribute {nome!r}")
        d[nome] = valor
        return valor

    def __setattr__(self: Any, nome: str, valor: Any) -> None:
        if nome == "torch" and valor is not torch and hasattr(valor, "cuda"):
            completar_cuda(valor.cuda)
        elif nome.startswith("_lib_") and type(valor) in (SimpleNamespace, object):
            valor = _LibCompleta(**getattr(valor, "__dict__", {}))
        elif nome == "estados_gpu" and type(valor) is dict:
            valor = _Estados(valor)
        elif nome == "pesos_gpu" and type(valor) is dict:
            valor = _Pesos(valor)
        elif nome == "_hg_bufs" and type(valor) is dict:
            valor = BufsFlash(valor)
        object.__setattr__(self, nome, valor)

    return object.__new__(type(cls.__name__, (cls,), {"__getattr__": __getattr__, "__setattr__": __setattr__, "__module__": cls.__module__}))
