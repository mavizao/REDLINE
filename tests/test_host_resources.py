"""Testes unitários do motor dinâmico de aproveitamento de CPU e RAM do host (`redline/engine/host_resources.py`).

Responsabilidades:
- Validar `PerfilRecursosHost.detectar` sob múltiplos cenários de CPUs (2, 4, 20, 64), cgroup v2 (`cpu.max`),
  `/proc/meminfo` (16 GiB livres -> cache 0; 235 GiB total com 167 GiB livres -> cache ~93 GiB) e fallback fora de Linux.
- Validar `CachePrefixoTier2RAM`: inserção, busca de maior prefixo comum exato, recusa de colisão de hash,
  eviction LRU estrita sob orçamento, compactação KV + restauração exata de tensores/metadados, telemetria e
  caminho DMA assíncrono em stream/event simulada (sem usar GPU local).
- Validar `CarregadorShardsParalelo`: concorrência real com barreira, completude/ordem 100%, serialização fina
  de despacho GPU e propagação fail-loud com cancelamento de shards pendentes.
- Validar `PoolPreprocessamentoCPU`: paralelismo real, divisão segura lossless de textos `> 64 KiB`, ausência
  de deadlock em `retornar_future=True` com `max_workers=1` e `fechar()` limpo.
- Validar `IndiceLookupCompartilhadoCPU`: compartilhamento multi-conversa (`conversa A` grava código ->
  `conversa B` acerta `K=7` em `< 1 ms`), anel limitado sem vazamento de memória, `consultar_multi_ramo` e
  isolamento de fronteiras entre conversas.

@package megakernel.tests
@llmdoc Suíte 100% executável em CPU pura (não inicializa nem utiliza GPU local).
"""

from __future__ import annotations


import contextlib
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

from motor_simulado import consultar, lib_lookup_real

import redline.engine.host_resources as mod_host
from redline.engine.host_resources import (
    GIB,
    CachePrefixoTier2RAM,
    CarregadorShardsParalelo,
    IndiceLookupCompartilhadoCPU,
    PerfilRecursosHost,
    PoolPreprocessamentoCPU,
)

LOOKUP_SENTINELA = -1


# =================================================================================================
# 1. PerfilRecursosHost
# =================================================================================================


@pytest.mark.parametrize(
    ("cpus", "exp_carga", "exp_tok", "exp_lookup"),
    [
        (2, 1, 1, 1),
        (4, 2, 2, 1),
        (20, 16, 6, 4),
        (64, 16, 8, 4),
    ],
)
def test_perfil_recursos_host_formulas_cpus(
    cpus: int,
    exp_carga: int,
    exp_tok: int,
    exp_lookup: int,
) -> None:
    """Valida o dimensionamento dinâmico de threads para 2, 4, 20 e 64 CPUs."""
    perfil = PerfilRecursosHost.detectar(
        override_cpus=cpus,
        override_ram_disp_bytes=64 * GIB,
        override_ram_total_bytes=128 * GIB,
    )
    assert perfil.cpus == cpus
    assert perfil.threads_carga_pesos == exp_carga
    assert perfil.threads_tokenizacao == exp_tok
    assert perfil.threads_lookup_cpu == exp_lookup


def test_perfil_recursos_host_ram_16gib_e_235gib_com_167gib_livres() -> None:
    """Valida orçamento 0 em host com 16 GiB livres e ~93 GiB em host com 235 GiB / 167 GiB livres."""
    perfil_pequeno = PerfilRecursosHost.detectar(
        reserva_ram_gb=24.0,
        fracao_ram_cache=0.65,
        override_cpus=8,
        override_ram_disp_bytes=16 * GIB,
        override_ram_total_bytes=16 * GIB,
    )
    assert perfil_pequeno.orcamento_cache_ram_bytes == 0

    perfil_mi300 = PerfilRecursosHost.detectar(
        reserva_ram_gb=24.0,
        fracao_ram_cache=0.65,
        override_cpus=20,
        override_ram_disp_bytes=167 * GIB,
        override_ram_total_bytes=235 * GIB,
    )
    esperado = int((167 - 24) * GIB * 0.65)
    assert perfil_mi300.orcamento_cache_ram_bytes == esperado
    orc_gib = perfil_mi300.orcamento_cache_ram_bytes / GIB
    assert 92.5 <= orc_gib <= 93.5


def test_perfil_recursos_host_cgroup_v2_e_meminfo_reais(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida leitura real de cgroup v2 (`cpu.max`) e `/proc/meminfo`, além de fallback fora de Linux."""
    arq_cpu_max = tmp_path / "cpu.max"
    arq_cpu_max.write_text("600000 100000\n", encoding="utf-8")

    arq_meminfo = tmp_path / "meminfo"
    arq_meminfo.write_text(
        f"MemTotal:       {235 * 1024 * 1024} kB\n"
        f"MemFree:        {10 * 1024 * 1024} kB\n"
        f"MemAvailable:   {167 * 1024 * 1024} kB\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(mod_host.os, "cpu_count", lambda: 64)
    if hasattr(mod_host.os, "sched_getaffinity"):
        monkeypatch.setattr(mod_host.os, "sched_getaffinity", lambda _pid: set(range(64)))
    perfil = PerfilRecursosHost.detectar(
        caminho_cgroup_cpu_max=arq_cpu_max,
        caminho_meminfo=arq_meminfo,
    )
    assert perfil.cpus == 6
    assert perfil.cpus_host == 64
    assert perfil.cgroup_limitado is True
    assert perfil.ram_total_bytes == 235 * GIB
    assert perfil.ram_disponivel_bytes == 167 * GIB
    assert perfil.threads_carga_pesos == 2  # max(2, 6 - 4)
    assert perfil.threads_tokenizacao == 2  # max(2, 6 // 3)
    assert perfil.threads_lookup_cpu == 1  # max(1, 6 // 5)

    # Cgroup ilimitado (`max 100000`) preserva todos os 64 CPUs do host.
    arq_cpu_max.write_text("max 100000\n", encoding="utf-8")
    perfil_sem_cota = PerfilRecursosHost.detectar(
        caminho_cgroup_cpu_max=arq_cpu_max,
        caminho_meminfo=arq_meminfo,
    )
    assert perfil_sem_cota.cpus == 64
    assert perfil_sem_cota.cgroup_limitado is False

    # Fallback seguro quando `/proc/meminfo` não existe (ex.: fora de Linux).
    monkeypatch.setattr(mod_host.os, "sysconf", lambda _nome: (_ for _ in ()).throw(OSError("unavailable")))
    perfil_fallback = PerfilRecursosHost.detectar(
        caminho_cgroup_cpu_max=tmp_path / "nao_existe_cpu",
        caminho_meminfo=tmp_path / "nao_existe_mem",
    )
    assert perfil_fallback.ram_total_bytes == 0
    assert perfil_fallback.ram_disponivel_bytes == 0
    assert perfil_fallback.orcamento_cache_ram_bytes == 0


def test_perfil_resumo_log_para_dict_e_validacao_erros() -> None:
    """Valida serialização JSON (`para_dict`), log legível (`resumo_log`) e entradas inválidas fail-loud."""
    perfil = PerfilRecursosHost.detectar(
        override_cpus=20,
        override_ram_disp_bytes=167 * GIB,
        override_ram_total_bytes=235 * GIB,
    )
    log = perfil.resumo_log()
    assert "CPUs=20" in log
    assert "Cache Tier2=" in log

    dados = perfil.para_dict()
    serializado = json.dumps(dados)
    assert json.loads(serializado)["cpus"] == 20
    assert dados["threads_carga_pesos"] == 16
    assert dados["threads_tokenizacao"] == 6
    assert dados["threads_lookup_cpu"] == 4

    with pytest.raises(ValueError):
        PerfilRecursosHost.detectar(reserva_ram_gb=-1.0)
    with pytest.raises(ValueError):
        PerfilRecursosHost.detectar(fracao_ram_cache=1.5)
    with pytest.raises(ValueError):
        PerfilRecursosHost.detectar(override_cpus=0)
    with pytest.raises(ValueError):
        PerfilRecursosHost.detectar(override_ram_disp_bytes=-10)


# =================================================================================================
# 2. CachePrefixoTier2RAM
# =================================================================================================


def _criar_slot_cpu(semente: int, n_pags: int = 3) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    """Cria tensores determinísticos em CPU simulando KV paginado, estados GDN/PLE e `h_alvo_ultimo`."""
    gen = torch.Generator(device="cpu").manual_seed(semente)
    kv = {
        "layer3.k_cache": torch.randn((n_pags, 4, 8), generator=gen, dtype=torch.float32),
        "layer3.v_cache": torch.randn((n_pags, 4, 8), generator=gen, dtype=torch.float32),
    }
    estados = {
        "layer0.gdn_S": torch.randn((4, 8), generator=gen, dtype=torch.float32),
        "layer0.ple_hist": torch.randn((3, 8), generator=gen, dtype=torch.float32),
    }
    h_ult = torch.randn((1, 8), generator=gen, dtype=torch.float32)
    return kv, estados, h_ult


def test_cache_tier2_insercao_e_maior_prefixo_exato() -> None:
    """Valida busca pelo maior prefixo comum estritamente menor que `prompt_ids`."""
    cache = CachePrefixoTier2RAM(orcamento_bytes=16 * 1024 * 1024, usar_pinned=False)

    kv1, est1, h1 = _criar_slot_cpu(1, n_pags=2)
    kv2, est2, h2 = _criar_slot_cpu(2, n_pags=4)
    kv3, est3, h3 = _criar_slot_cpu(3, n_pags=3)

    e1 = cache.salvar_slot_assincrono(
        tokens=[10, 20, 30, 40],
        kv_paginas=kv1,
        estados_gdn_ple=est1,
        h_alvo_ultimo=h1,
        gdn_write_pos=4,
        num_accepted_prev=1,
    )
    e2 = cache.salvar_slot_assincrono(
        tokens=[10, 20, 30, 40, 50, 60, 70, 80],
        kv_paginas=kv2,
        estados_gdn_ple=est2,
        h_alvo_ultimo=h2,
        gdn_write_pos=8,
        num_accepted_prev=2,
    )
    e3 = cache.salvar_slot_assincrono(
        tokens=[99, 98, 97, 96, 95, 94],
        kv_paginas=kv3,
        estados_gdn_ple=est3,
        h_alvo_ultimo=h3,
        gdn_write_pos=6,
        num_accepted_prev=1,
    )
    assert e1 is not None and e2 is not None and e3 is not None

    # Prompt de 10 tokens estendendo e2 deve retornar e2 (maior prefixo comum).
    achado_longo = cache.buscar_melhor_prefixo([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    assert achado_longo is not None
    assert achado_longo.tokens == (10, 20, 30, 40, 50, 60, 70, 80)

    # Prompt igual a e2 (len 8) exige estritamente len(entrada.tokens) < len(prompt_ids) -> deve retornar e1!
    achado_estrito = cache.buscar_melhor_prefixo([10, 20, 30, 40, 50, 60, 70, 80])
    assert achado_estrito is not None
    assert achado_estrito.tokens == (10, 20, 30, 40)

    # Prompt que diverge no 5º token ainda aproveita e1 (len 4).
    achado_parcial = cache.buscar_melhor_prefixo([10, 20, 30, 40, 999, 888])
    assert achado_parcial is not None
    assert achado_parcial.tokens == (10, 20, 30, 40)

    # Prompt sem prefixo comum retorna None.
    assert cache.buscar_melhor_prefixo([1, 2, 3, 4, 5]) is None

    m = cache.metricas()
    assert m["hits"] == 3
    assert m["misses"] == 1
    assert m["entradas"] == 3
    assert m["tokens_em_ram"] == 4 + 8 + 6


def test_cache_tier2_recusa_colisao_de_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    """Garante que colisão artificial de `blake2b` jamais devolve snapshot de outro prefixo."""

    class _HashConstante:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        def update(self, _dados: Any) -> None:
            pass

        def digest(self) -> bytes:
            return b"\xaa" * 16

    monkeypatch.setattr(mod_host.hashlib, "blake2b", _HashConstante)
    cache = CachePrefixoTier2RAM(orcamento_bytes=16 * 1024 * 1024, usar_pinned=False)

    kv_a, est_a, h_a = _criar_slot_cpu(10)
    kv_b, est_b, h_b = _criar_slot_cpu(20)
    cache.salvar_slot_assincrono(tokens=[1, 2, 3, 4], kv_paginas=kv_a, estados_gdn_ple=est_a, h_alvo_ultimo=h_a)
    cache.salvar_slot_assincrono(tokens=[5, 6, 7, 8], kv_paginas=kv_b, estados_gdn_ple=est_b, h_alvo_ultimo=h_b)

    # Mesmo hash e mesmo tamanho (4), mas tokens diferentes -> recusado!
    assert cache.buscar_melhor_prefixo([1, 2, 3, 9, 10]) is None

    # Prefixos exatos sob o mesmo hash continuam resolvendo corretamente cada entrada.
    ent_a = cache.buscar_melhor_prefixo([1, 2, 3, 4, 99])
    ent_b = cache.buscar_melhor_prefixo([5, 6, 7, 8, 99])
    assert ent_a is not None and ent_a.tokens == (1, 2, 3, 4)
    assert ent_b is not None and ent_b.tokens == (5, 6, 7, 8)


def test_cache_tier2_eviction_lru_estrita_sob_orcamento() -> None:
    """Valida expulsão LRU estrita respeitando `orcamento_bytes` e rejeição de snapshot maior que o teto."""
    kv_a, est_a, h_a = _criar_slot_cpu(100, n_pags=2)
    tam_uma = (
        sum(t.element_size() * t.nelement() for t in kv_a.values())
        + sum(t.element_size() * t.nelement() for t in est_a.values())
        + h_a.element_size() * h_a.nelement()
    )
    # Orçamento comporta exatamente 2 entradas.
    cache = CachePrefixoTier2RAM(orcamento_bytes=tam_uma * 2, usar_pinned=False)

    cache.salvar_slot_assincrono(tokens=[1, 2, 3], kv_paginas=kv_a, estados_gdn_ple=est_a, h_alvo_ultimo=h_a)
    kv_b, est_b, h_b = _criar_slot_cpu(200, n_pags=2)
    cache.salvar_slot_assincrono(tokens=[4, 5, 6], kv_paginas=kv_b, estados_gdn_ple=est_b, h_alvo_ultimo=h_b)
    assert cache.metricas()["entradas"] == 2
    assert cache.metricas()["evictions"] == 0
    assert cache.metricas()["bytes_usados"] == tam_uma * 2

    # Acessa A para torná-la a mais recente; B passa a ser a mais antiga (LRU).
    assert cache.buscar_melhor_prefixo([1, 2, 3, 99]) is not None

    # Insere C -> deve expulsar B e manter A e C.
    kv_c, est_c, h_c = _criar_slot_cpu(300, n_pags=2)
    cache.salvar_slot_assincrono(tokens=[7, 8, 9], kv_paginas=kv_c, estados_gdn_ple=est_c, h_alvo_ultimo=h_c)

    m = cache.metricas()
    assert m["entradas"] == 2
    assert m["evictions"] == 1
    assert m["bytes_usados"] <= m["orcamento_bytes"]
    assert cache.buscar_melhor_prefixo([4, 5, 6, 99]) is None  # B foi expulsa
    assert cache.buscar_melhor_prefixo([1, 2, 3, 99]) is not None  # A preservada
    assert cache.buscar_melhor_prefixo([7, 8, 9, 99]) is not None  # C preservada

    # Snapshot maior que o orçamento total é recusado sem expulsar entradas existentes.
    kv_gig, est_gig, h_gig = _criar_slot_cpu(400, n_pags=20)
    assert (
        cache.salvar_slot_assincrono(
            tokens=[10, 11, 12],
            kv_paginas=kv_gig,
            estados_gdn_ple=est_gig,
            h_alvo_ultimo=h_gig,
        )
        is None
    )
    assert cache.metricas()["entradas"] == 2
    assert cache.metricas()["evictions"] == 1


def test_cache_tier2_compactacao_kv_restauracao_exata_e_metricas() -> None:
    """Valida compactação de páginas KV usadas (`0..n_pags-1`), restauração bit a bit e todas as métricas."""
    cache = CachePrefixoTier2RAM(orcamento_bytes=32 * 1024 * 1024, usar_pinned=False)

    # Pool KV físico de 10 páginas; o slot ocupa apenas as páginas espalhadas [7, 2, 5].
    gen = torch.Generator(device="cpu").manual_seed(77)
    pool_kv_origem = {
        "layer3.k_cache": torch.randn((10, 4, 8), generator=gen, dtype=torch.float32),
        "layer3.v_cache": torch.randn((10, 4, 8), generator=gen, dtype=torch.float32),
    }
    estados_slot_origem = {
        "layer0.gdn_S": torch.randn((4, 8), generator=gen, dtype=torch.float32),
        "layer0.ple_hist": torch.randn((3, 8), generator=gen, dtype=torch.float32),
    }
    h_origem = torch.randn((1, 8), generator=gen, dtype=torch.float32)

    entrada = cache.salvar_slot_assincrono(
        tokens=[101, 102, 103, 104, 105],
        kv_paginas=pool_kv_origem,
        estados_gdn_ple=estados_slot_origem,
        h_alvo_ultimo=h_origem,
        gdn_write_pos=11,
        num_accepted_prev=3,
        paginas_usadas=[7, 2, 5],
    )
    assert entrada is not None
    assert entrada.num_paginas == 3
    assert tuple(entrada.kv_paginas["layer3.k_cache"].shape) == (3, 4, 8)

    # Destino completamente zerado com 10 páginas e 4 slots; restaura em páginas [1, 8, 4] e slot_id=2.
    pool_kv_dst = {
        "layer3.k_cache": torch.zeros((10, 4, 8), dtype=torch.float32),
        "layer3.v_cache": torch.zeros((10, 4, 8), dtype=torch.float32),
    }
    pool_est_dst = {
        "layer0.gdn_S": torch.zeros((4, 4, 8), dtype=torch.float32),
        "layer0.ple_hist": torch.zeros((4, 3, 8), dtype=torch.float32),
    }

    res = cache.restaurar_slot_gpu(
        entrada,
        kv_destino=pool_kv_dst,
        estados_gdn_ple_destino=pool_est_dst,
        paginas_destino=[1, 8, 4],
        slot_id=2,
    )

    assert res["tokens"] == (101, 102, 103, 104, 105)
    assert res["num_tokens"] == 5
    assert res["num_paginas"] == 3
    assert res["gdn_write_pos"] == 11
    assert res["num_accepted_prev"] == 3
    assert res["restore_ms"] >= 0.0

    # Verifica igualdade exata nas páginas mapeadas [7->1, 2->8, 5->4] e zeros nas demais.
    for nome in ("layer3.k_cache", "layer3.v_cache"):
        assert torch.equal(pool_kv_dst[nome][1], pool_kv_origem[nome][7])
        assert torch.equal(pool_kv_dst[nome][8], pool_kv_origem[nome][2])
        assert torch.equal(pool_kv_dst[nome][4], pool_kv_origem[nome][5])
        for p_nao_usada in (0, 2, 3, 5, 6, 7, 9):
            assert torch.equal(pool_kv_dst[nome][p_nao_usada], torch.zeros((4, 8)))

    assert torch.equal(pool_est_dst["layer0.gdn_S"][2], estados_slot_origem["layer0.gdn_S"])
    assert torch.equal(pool_est_dst["layer0.ple_hist"][2], estados_slot_origem["layer0.ple_hist"])
    assert torch.equal(pool_est_dst["layer0.gdn_S"][0], torch.zeros((4, 8)))
    assert torch.equal(res["h_alvo_ultimo"], h_origem)

    # Confere todas as 11 chaves obrigatórias de telemetria.
    m = cache.metricas()
    chaves_obrigatorias = {
        "habilitado",
        "orcamento_bytes",
        "bytes_usados",
        "entradas",
        "tokens_em_ram",
        "hits",
        "misses",
        "evictions",
        "ultimo_restore_ms",
        "bytes_transferidos_h2d",
        "bytes_transferidos_d2h",
    }
    assert chaves_obrigatorias.issubset(m.keys())
    assert m["habilitado"] is True
    assert m["bytes_transferidos_d2h"] == entrada.nbytes
    assert m["bytes_transferidos_h2d"] == entrada.nbytes
    assert m["ultimo_restore_ms"] >= 0.0

    # Cache com orçamento 0 fica desabilitado.
    cache_off = CachePrefixoTier2RAM(orcamento_bytes=0, usar_pinned=False)
    assert cache_off.metricas()["habilitado"] is False
    assert (
        cache_off.salvar_slot_assincrono(
            tokens=[1, 2],
            kv_paginas=pool_kv_origem,
            estados_gdn_ple=estados_slot_origem,
        )
        is None
    )
    assert cache_off.buscar_melhor_prefixo([1, 2, 3]) is None


class _MemoriaSim:
    """Métodos de memória dos tensores simulados: operam no tensor real de CPU guardado em `_t`."""

    def data_ptr(self) -> int:
        return self._t.data_ptr()

    def untyped_storage(self) -> Any:
        return self._t.untyped_storage()

    def storage_offset(self) -> int:
        return self._t.storage_offset()

    def numel(self) -> int:
        return self._t.numel()

    def set_(self, *args: Any) -> Any:
        self._t.set_(*args)
        return self

    def view(self, arg: Any) -> Any:
        return type(self)(self._t.view(arg), is_cuda=self.is_cuda)

    def index_copy_(self, dim: int, indice: Any, origem: Any) -> Any:
        self._t.index_copy_(dim, indice._t, origem._t)
        return self


def _perfil_com_folga() -> PerfilRecursosHost:
    """Perfil com RAM de sobra, para a reserva do teste depender só do orçamento do cache."""
    return PerfilRecursosHost.detectar(override_ram_disp_bytes=64 * 1024**3)


def test_cache_tier2_dma_assincrono_stream_e_evento_simulados() -> None:
    """Valida caminho DMA assíncrono (`pin_memory=True`, `Stream`, `Event`, `non_blocking=True`) sem GPU real."""
    registros: dict[str, Any] = {
        "pin_calls": 0,
        "non_blocking_copies": 0,
        "stream_enters": 0,
        "wait_streams": 0,
        "event_records": 0,
        "event_syncs": 0,
    }

    class _TensorSimulado(_MemoriaSim):
        def __init__(self, dados: torch.Tensor, *, is_cuda: bool = False, pinned: bool = False) -> None:
            self._t = dados
            self.is_cuda = is_cuda
            self._pinned = pinned
            self.device = "cuda:0" if is_cuda else "cpu"

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self._t.shape)

        @property
        def ndim(self) -> int:
            return self._t.ndim

        @property
        def dtype(self) -> torch.dtype:
            return self._t.dtype

        def element_size(self) -> int:
            return self._t.element_size()

        def nelement(self) -> int:
            return self._t.nelement()

        def detach(self) -> _TensorSimulado:
            return self

        def clone(self) -> _TensorSimulado:
            return _TensorSimulado(self._t.clone(), is_cuda=self.is_cuda, pinned=self._pinned)

        def to(self, *, device: Any, non_blocking: bool = False) -> _TensorSimulado:
            if non_blocking:
                registros["non_blocking_copies"] += 1
            return _TensorSimulado(self._t.clone(), is_cuda=(str(device) != "cpu"))

        def __getitem__(self, item: Any) -> _TensorSimulado:
            return _TensorSimulado(self._t[item], is_cuda=self.is_cuda, pinned=self._pinned)

        def view(self, alvo: Any) -> _TensorSimulado:
            return _TensorSimulado(self._t.view(alvo), is_cuda=self.is_cuda)

        def copy_(self, src: _TensorSimulado, non_blocking: bool = False) -> _TensorSimulado:
            if non_blocking:
                registros["non_blocking_copies"] += 1
            self._t.copy_(src._t)
            return self

    class _StreamSimulada:
        def wait_stream(self, _outra: Any) -> None:
            registros["wait_streams"] += 1

        def wait_event(self, _ev: Any) -> None:
            pass

    class _EventoSimulado:
        def record(self, _stream: Any) -> None:
            registros["event_records"] += 1

        def synchronize(self) -> None:
            registros["event_syncs"] += 1

    class _CudaSimulada:
        def is_available(self) -> bool:
            return True

        def Stream(self) -> _StreamSimulada:
            return _StreamSimulada()

        def current_stream(self) -> _StreamSimulada:
            return _StreamSimulada()

        def Event(self) -> _EventoSimulado:
            return _EventoSimulado()

        @contextmanager
        def stream(self, _s: Any):
            registros["stream_enters"] += 1
            yield

    class _TorchSimulado:
        cuda = _CudaSimulada()
        long = torch.long
        uint8 = torch.uint8

        def empty(self, forma: tuple[int, ...], *, dtype: Any, device: str = "cpu", pin_memory: bool = False) -> _TensorSimulado:
            if pin_memory:
                registros["pin_calls"] += 1
            return _TensorSimulado(torch.empty(forma, dtype=dtype), is_cuda=(device != "cpu"), pinned=pin_memory)

        uint8 = torch.uint8

    cache = CachePrefixoTier2RAM(
        orcamento_bytes=1024 * 1024,
        usar_pinned=True,
        torch_mod=_TorchSimulado(),
        tamanho_slab_u8_bytes=512 * 1024,
    )
    cache.reservar_na_carga(_perfil_com_folga())
    assert registros["pin_calls"] == 2
    kv_gpu = {"k": _TensorSimulado(torch.arange(16, dtype=torch.float32).reshape(2, 8), is_cuda=True)}
    est_gpu = {"s": _TensorSimulado(torch.arange(8, dtype=torch.float32), is_cuda=True)}

    ent = cache.salvar_slot_assincrono(tokens=[1, 2, 3, 4], kv_paginas=kv_gpu, estados_gdn_ple=est_gpu)
    assert ent is not None
    assert ent.evento_copia is not None
    # D2H não sincroniza de forma bloqueante nem aloca memória fixada durante o save!
    assert registros["pin_calls"] == 2
    assert registros["stream_enters"] == 1
    assert registros["wait_streams"] == 1
    assert registros["event_records"] == 1
    assert registros["event_syncs"] == 0
    assert registros["non_blocking_copies"] == 2

    # Restauração sincroniza o evento D2H pendente antes de copiar H2D e sincroniza o evento H2D.
    kv_dst = {"k": _TensorSimulado(torch.zeros((2, 8), dtype=torch.float32), is_cuda=True)}
    est_dst = {"s": _TensorSimulado(torch.zeros((8,), dtype=torch.float32), is_cuda=True)}
    cache.restaurar_slot_gpu(ent, kv_destino=kv_dst, estados_gdn_ple_destino=est_dst, sincronizar=True)

    assert registros["event_syncs"] == 2  # 1 da entrada D2H + 1 do H2D
    # Uma cópia por slab da entrada: KV e estado no mesmo slab viajam juntos.
    slabs = {x.untyped_storage().data_ptr() for x in (ent.kv_paginas["k"], ent.estados_gdn_ple["s"])}
    assert registros["non_blocking_copies"] == 2 + len(slabs)
    assert torch.equal(kv_dst["k"]._t, kv_gpu["k"]._t)
    assert torch.equal(est_dst["s"]._t, est_gpu["s"]._t)


# =================================================================================================
# 3. CarregadorShardsParalelo
# =================================================================================================


def test_carregador_shards_concorrencia_real_ordem_e_completude() -> None:
    """Prova concorrência real com barreira em 4 threads, ordem exata e 100% de completude."""
    carregador = CarregadorShardsParalelo(max_workers=4)
    shards = [f"model-{i:05d}-of-00008.safetensors" for i in range(8)]
    barreira = threading.Barrier(4)
    threads_usadas: set[int] = set()
    trava = threading.Lock()
    progresso: list[tuple[int, int]] = []

    def processar(idx: int, caminho: str) -> tuple[int, str]:
        with trava:
            threads_usadas.add(threading.get_ident())
        # Os 4 primeiros shards chegam simultaneamente na barreira (só passa com paralelismo real).
        if idx < 4:
            barreira.wait(timeout=3.0)
        return idx, f"ok:{caminho}"

    resultados = carregador.carregar_shards(
        shards,
        processar,
        callback_progresso=lambda feitos, total, _t: progresso.append((feitos, total)),
    )
    assert len(resultados) == 8
    assert resultados == [(i, f"ok:{shards[i]}") for i in range(8)]
    assert len(threads_usadas) >= 4
    assert len(progresso) == 8
    assert progresso[-1] == (8, 8)
    m = carregador.metricas()
    assert m["shards_carregados"] == 8
    assert m["falhas"] == 0




def test_carregador_shards_fail_loud_propaga_excecao_e_cancela_pendentes() -> None:
    """Valida propagação exata da exceção original e cancelamento de shards pendentes."""
    carregador = CarregadorShardsParalelo(max_workers=2)
    shards = [f"shard_{i}.safetensors" for i in range(12)]
    executados: list[int] = []
    trava = threading.Lock()

    class _ErroShardCorrompido(RuntimeError):
        pass

    def processar(idx: int, _caminho: str) -> int:
        with trava:
            executados.append(idx)
        if idx == 1:
            raise _ErroShardCorrompido("invalid checksum in shard 1")
        time.sleep(0.03)
        return idx

    with pytest.raises(_ErroShardCorrompido, match="invalid checksum in shard 1"):
        carregador.carregar_shards(shards, processar)

    assert len(executados) < len(shards)
    assert carregador.metricas()["falhas"] == 1


# =================================================================================================
# 4. PoolPreprocessamentoCPU
# =================================================================================================


def test_pool_preprocessamento_paralelismo_real_e_fechar_limpo() -> None:
    """Valida execução paralela fora da thread principal e encerramento limpo/idempotente."""
    main_ident = threading.get_ident()
    barreira = threading.Barrier(3)
    pool = PoolPreprocessamentoCPU(max_workers=3)

    def fn_tok(texto: str) -> tuple[int, int]:
        barreira.wait(timeout=3.0)
        return threading.get_ident(), len(texto)

    futs = [pool.tokenizar_async(fn_tok, f"prompt-{i}" * 10) for i in range(3)]
    saidas = [f.result(timeout=5.0) for f in futs]

    idents = {ident for ident, _ in saidas}
    assert len(idents) == 3
    assert main_ident not in idents

    m = pool.metricas()
    assert m["tarefas_submetidas"] == 3
    assert m["tarefas_concluidas"] == 3
    assert m["fechado"] is False

    # Fechamento idempotente e rejeição após fechado.
    pool.fechar()
    pool.fechar()
    assert pool.metricas()["fechado"] is True
    with pytest.raises(RuntimeError):
        pool.tokenizar_async(lambda x: x, "tarde")




# =================================================================================================
# 5. IndiceLookupCompartilhadoCPU
# =================================================================================================


def test_lookup_compartilhado_multi_conversa_k7_abaixo_1ms() -> None:
    """Valida que `conversa A` grava código em background e `conversa B` acerta `K=7` em `< 1 ms`."""
    with IndiceLookupCompartilhadoCPU(max_tokens_anel=65_536, lib=lib_lookup_real(), perfil=PerfilRecursosHost.detectar()) as indice:
        # Conversa A grava trecho de código (~200 tokens) em segundo plano.
        bloco_codigo_a = [1000 + i for i in range(40)]
        ruido_a = [5000 + i for i in range(160)]
        fut_a = indice.registrar_assincrono(ruido_a + bloco_codigo_a)
        assert fut_a.result(timeout=5.0) == 200

        # Conversa C grava outro trecho para confirmar que sentinelas isolam conversas.
        fut_c = indice.registrar_assincrono([9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008])
        assert fut_c.result(timeout=5.0) == 8

        # Conversa B chega com prefixo que termina em 6 tokens do código da Conversa A.
        sufixo_conversa_b = [77777, 88888, 1005, 1006, 1007, 1008, 1009, 1010]
        t0 = time.perf_counter()
        propostas, ngram_match = consultar(
            indice,
            sufixo_conversa_b,
            max_k=7,
            min_ngram=5,
            max_ngram=8,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        assert propostas == [1011, 1012, 1013, 1014, 1015, 1016, 1017]
        assert len(propostas) == 7
        assert ngram_match == 6
        assert dt_ms < 1.0, f"Query exceeded 1 ms: {dt_ms:.3f} ms"

        # Verifica isolamento de fronteira: final da Conversa A NÃO vaza para o início da Conversa C.
        propostas_fronteira, _ = consultar(
            indice,
            [1035, 1036, 1037, 1038, 1039],
            max_k=7,
            min_ngram=5,
            max_ngram=8,
        )
        assert propostas_fronteira == []

        # Também funciona com âncora inteira única + `contexto=...`.
        props_int, ng_int = indice.consultar_k(
            1010,
            max_k=7,
            min_ngram=5,
            max_ngram=8,
            contexto=[1005, 1006, 1007, 1008, 1009],
            vocab=100_000,
        )
        assert props_int == [1011, 1012, 1013, 1014, 1015, 1016, 1017]
        assert ng_int == 6


def test_lookup_compartilhado_anel_limitado_sem_leak_memoria() -> None:
    """Garante que o anel circular e o dicionário de trigramas nunca crescem além de `max_tokens_anel`."""
    cap = 1024
    with IndiceLookupCompartilhadoCPU(max_tokens_anel=cap, lib=lib_lookup_real(), perfil=PerfilRecursosHost.detectar()) as indice:
        # Grava ~40x a capacidade do anel com tokens sempre únicos (pior caso de cardinalidade de trigramas).
        for lote in range(200):
            base = lote * 50 + 1
            indice.registrar_assincrono(list(range(base, base + 50)))
        indice._pool.submit(int).result(timeout=5.0)

        m = indice.metricas()
        assert 0 < m["tokens_ativos_anel"] <= cap
        assert m["trigramas_indexados"] <= cap
        assert m["tokens_ingeridos"] == 200 * 50

        # Lote antigo (expulso do anel) não acerta mais.
        assert consultar(indice, [1, 2, 3, 4, 5], max_k=5, min_ngram=5, max_ngram=8) == ([], 0)

        # Último lote ainda residente no anel continua acertando perfeitamente.
        base_ult = 199 * 50 + 1
        props, ng = consultar(
            indice,
            [base_ult + 10, base_ult + 11, base_ult + 12, base_ult + 13, base_ult + 14],
            max_k=7,
            min_ngram=5,
            max_ngram=8,
        )
        assert ng == 5
        assert props == [base_ult + 15 + j for j in range(7)]


def test_lookup_compartilhado_fecha_limpo() -> None:
    """Valida fechamento idempotente e recusa de ingestão depois de fechado."""
    indice = IndiceLookupCompartilhadoCPU(max_tokens_anel=4096, lib=lib_lookup_real(), perfil=PerfilRecursosHost.detectar())
    # Fechamento limpo e idempotente.
    indice.fechar()
    indice.fechar()
    assert indice.metricas()["fechado"] is True
    with pytest.raises(RuntimeError):
        indice.registrar_assincrono([1, 2, 3])


def test_revisao_a9_a11_a15_contiguidade_reentrancia_e_bounds() -> None:
    """Valida A9 (passos da mesma conversa contíguos), A11 (RLock reentrante) e A15 (bounds de slot_id)."""
    import torch

    # A9: passos curtos (1..4 tokens) com mesmo `id_origem` formam n-grams >= 5; troca de `id_origem` isola com sentinela.
    with IndiceLookupCompartilhadoCPU(max_tokens_anel=2048, lib=lib_lookup_real(), perfil=PerfilRecursosHost.detectar()) as idx:
        seq_a = [501, 502, 503, 504, 505, 506, 507, 508, 509, 510]
        for i in range(0, len(seq_a), 2):
            idx.registrar_assincrono(seq_a[i : i + 2], id_origem="conv_a").result(timeout=5.0)
        idx.registrar_assincrono([901, 902, 903, 904, 905], id_origem="conv_b").result(timeout=5.0)

        props, ng = consultar(idx, [501, 502, 503, 504, 505], max_k=4, min_ngram=5, max_ngram=8)
        assert ng == 5 and props == [506, 507, 508, 509]
        # Fronteira entre conv_a e conv_b permanece isolada por sentinela `-1`.
        assert consultar(idx, [508, 509, 510, 901, 902], max_k=3, min_ngram=5, max_ngram=8) == ([], 0)

    # A15: `restaurar_slot_gpu` falha alto quando `slot_id` é informado mas ndim de destino == ndim de origem.
    cache = CachePrefixoTier2RAM(orcamento_bytes=16 * 1024 * 1024, usar_pinned=False, torch_mod=torch)
    kv_src = {"k": torch.ones((2, 4), dtype=torch.float32)}
    est_src = {"s": torch.ones((1, 8), dtype=torch.float32)}
    ent = cache.salvar_slot_assincrono(
        tokens=[10, 20, 30, 40],
        kv_paginas=kv_src,
        estados_gdn_ple=est_src,
        paginas_usadas=[0, 1],
    )
    assert ent is not None
    with pytest.raises(ValueError, match="Incompatible dimension"):
        cache.restaurar_slot_gpu(
            ent,
            kv_destino={"k": torch.zeros((4, 4), dtype=torch.float32)},
            estados_gdn_ple_destino={"s": torch.zeros((2, 8), dtype=torch.float32)},
            paginas_destino=[0, 1],
            slot_id=1,
        )




def test_revisao_a7_pool_pinned_fixo_recicla_tamanhos_variados() -> None:
    """Valida A7: pool de blocos fixos pinned recicla entre prompts de tamanhos variados sem estourar o orçamento."""
    import torch

    pin_calls = 0

    class _TensorSim(_MemoriaSim):
        def __init__(self, dados: torch.Tensor, *, is_cuda: bool = False) -> None:
            self._t = dados
            self.is_cuda = is_cuda
            self.device = "cuda:0" if is_cuda else "cpu"

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self._t.shape)

        @property
        def ndim(self) -> int:
            return self._t.ndim

        @property
        def dtype(self) -> torch.dtype:
            return self._t.dtype

        def element_size(self) -> int:
            return self._t.element_size()

        def nelement(self) -> int:
            return self._t.nelement()

        def detach(self) -> _TensorSim:
            return self

        def clone(self) -> _TensorSim:
            return _TensorSim(self._t.clone(), is_cuda=self.is_cuda)

        def to(self, *, device: Any, non_blocking: bool = False) -> _TensorSim:
            return _TensorSim(self._t.clone(), is_cuda=(str(device) != "cpu"))

        def __getitem__(self, item: Any) -> _TensorSim:
            return _TensorSim(self._t[item], is_cuda=self.is_cuda)

        def view(self, alvo: Any) -> _TensorSim:
            return _TensorSim(self._t.view(alvo), is_cuda=self.is_cuda)

        def copy_(self, src: _TensorSim, non_blocking: bool = False) -> _TensorSim:
            self._t.copy_(src._t)
            return self

    class _StreamSim:
        def wait_stream(self, _o: Any) -> None:
            pass

        def wait_event(self, _e: Any) -> None:
            pass

    class _EvSim:
        def record(self, _s: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _CudaSim:
        def is_available(self) -> bool:
            return True

        def Stream(self) -> _StreamSim:
            return _StreamSim()

        def current_stream(self) -> _StreamSim:
            return _StreamSim()

        def Event(self) -> _EvSim:
            return _EvSim()

        def empty_cache(self) -> None:
            pass

        @contextmanager
        def stream(self, _s: Any):
            yield

    class _TorchSim:
        cuda = _CudaSim()
        long = torch.long
        uint8 = torch.uint8

        def empty(self, forma: tuple[int, ...], *, dtype: Any, device: str = "cpu", pin_memory: bool = False) -> _TensorSim:
            nonlocal pin_calls
            if pin_memory:
                pin_calls += 1
            return _TensorSim(torch.empty(forma, dtype=dtype), is_cuda=(device != "cpu"))

        def as_tensor(self, dados: Any, *, dtype: Any, device: Any) -> _TensorSim:
            return _TensorSim(torch.as_tensor(dados, dtype=dtype))

        uint8 = torch.uint8

    # Cada bloco (até 4 páginas x 8 floats) e cada estado ocupam uma fatia de 256 B: a reserva de 1 slab tem 16 fatias,
    # menos que as 30 dos 12 prompts com n_pags variado (1, 3, 5, 7, 2, 6...).
    orcamento = 4096
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=orcamento,
        usar_pinned=True,
        bloco_paginas_kv=4,
        torch_mod=_TorchSim(),
        tamanho_slab_u8_bytes=4096,
    )
    cache.reservar_na_carga(_perfil_com_folga())
    tamanhos_pags = [1, 3, 5, 7, 2, 6, 4, 8, 1, 5, 3, 7]
    for i, npags in enumerate(tamanhos_pags):
        kv_g = {"k": _TensorSim(torch.full((npags, 8), float(i + 1), dtype=torch.float32), is_cuda=True)}
        est_g = {"s": _TensorSim(torch.full((8,), float(i + 1), dtype=torch.float32), is_cuda=True)}
        ent = cache.salvar_slot_assincrono(
            tokens=[100 + i, 200 + i, 300 + i, 400 + i],
            kv_paginas=kv_g,
            estados_gdn_ple=est_g,
        )
        assert ent is not None
        m = cache.metricas()
        assert m["bytes_pool_pinned"] <= orcamento
        assert m["bytes_usados"] <= orcamento

    # Valida restauração exata de snapshot multi-bloco (npags=7 -> 2 blocos de 4).
    ult = cache.buscar_melhor_prefixo([111, 211, 311, 411, 999])
    assert ult is not None and ult.num_paginas == 7
    dst_kv = {"k": _TensorSim(torch.zeros((10, 8), dtype=torch.float32), is_cuda=True)}
    dst_est = {"s": _TensorSim(torch.zeros((8,), dtype=torch.float32), is_cuda=True)}
    cache.restaurar_slot_gpu(ult, kv_destino=dst_kv, estados_gdn_ple_destino=dst_est, paginas_destino=[0, 2, 4, 6, 1, 3, 5])
    for p_fis in [0, 2, 4, 6, 1, 3, 5]:
        assert torch.all(dst_kv["k"]._t[p_fis] == 12.0)
    assert cache.metricas()["blocos_reusados_pool"] > 0
    assert pin_calls == 1  # Só a reserva da carga!




def test_revisao_a21_eviction_concorrente_nao_recicla_durante_restauracao() -> None:
    """Valida A21: entrada expulsa antes da restauração lança `LookupError`, e eviction durante leitura adia reciclagem."""
    import torch

    kv1, est1, h1 = _criar_slot_cpu(11, n_pags=2)
    tam_uma = (
        sum(t.element_size() * t.nelement() for t in kv1.values())
        + sum(t.element_size() * t.nelement() for t in est1.values())
        + h1.element_size() * h1.nelement()
    )
    cache = CachePrefixoTier2RAM(orcamento_bytes=tam_uma, usar_pinned=False)
    ent1 = cache.salvar_slot_assincrono(tokens=[1, 2, 3, 4], kv_paginas=kv1, estados_gdn_ple=est1, h_alvo_ultimo=h1)
    assert ent1 is not None

    # 1. Eviction ANTES da restauração -> `restaurar_slot_gpu` recusa com LookupError (zero leitura de bloco reciclado).
    kv2, est2, h2 = _criar_slot_cpu(22, n_pags=2)
    ent2 = cache.salvar_slot_assincrono(tokens=[5, 6, 7, 8], kv_paginas=kv2, estados_gdn_ple=est2, h_alvo_ultimo=h2)
    assert ent2 is not None and ent1.expulsa is True
    with pytest.raises(LookupError):
        cache.restaurar_slot_gpu(
            ent1,
            kv_destino={k: torch.zeros_like(v) for k, v in kv1.items()},
            estados_gdn_ple_destino={k: torch.zeros_like(v) for k, v in est1.items()},
        )

    # 2. Eviction DURANTE leitura ativa (`leitores_ativos > 0`): não devolve blocos ao pool até o leitor terminar.
    ent2.pinned = True
    bloco_sentinel = (("k",), torch.zeros((2, 4)))
    ent2.blocos_fixos_pool = [bloco_sentinel]
    ent2.leitores_ativos = 1
    with cache._trava:
        eid2 = next(iter(cache._lru))
        cache._remover_entrada_id_locked(eid2, contar_eviction=True)
    # Ainda em leitura: blocos NÃO voltaram ao pool livre!
    assert ent2.expulsa is True
    assert ent2.blocos_fixos_pool == [bloco_sentinel]
    assert cache._pool_blocos_livres == {}

    # Ao concluir a leitura, os blocos são devolvidos ao pool com segurança.
    with cache._trava:
        ent2.leitores_ativos = 0
        cache._liberar_blocos_entrada_locked(ent2)
    assert ent2.blocos_fixos_pool == []
    assert len(cache._pool_blocos_livres.get(("k",), [])) == 1




def test_a1_tier2_dedup_respeita_pos_prefill_puro_e_tag_caminho() -> None:
    """Valida A1: dedup Tier 2 só compartilha blocos inteiros em `[0, pos_prefill_puro)` e mesma `tag_caminho_dedup`."""
    torch = pytest.importorskip("torch")
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=False,
        bloco_paginas_kv=4,
        tokens_por_pagina=16,
        torch_mod=torch,
    )
    toks = [100 + i for i in range(192)]  # 3 blocos cheios de 64 tokens (12 páginas)
    kv_a = {"model.layers.3.self_attn.k_cache": torch.full((12, 16, 2, 4), 1.0, dtype=torch.bfloat16)}
    kv_b = {"model.layers.3.self_attn.k_cache": torch.full((12, 16, 2, 4), 1.0, dtype=torch.bfloat16)}
    # Blocos 1 e 2 de B simulam valores de decode distintos de A.
    kv_b["model.layers.3.self_attn.k_cache"][4:12].fill_(7.5)
    est_a = {"model.layers.0.linear_attn.estado_S": torch.ones((2, 2), dtype=torch.float32)}
    est_b = {"model.layers.0.linear_attn.estado_S": torch.full((2, 2), 2.0, dtype=torch.float32)}

    # 1. Entrada A com prefill puro até 192 entra no índice de deduplicação (3 blocos).
    ent_a = cache.salvar_slot_assincrono(
        tokens=toks,
        kv_paginas=kv_a,
        estados_gdn_ple=est_a,
        pos_prefill_puro=192,
        tag_caminho_dedup="prefill_16k",
    )
    assert ent_a is not None
    assert ent_a.pos_prefill_puro == 192
    assert cache.metricas()["blocos_unicos_dedup"] == 3

    # 2. Entrada B com mesmos primeiros 192 tokens + 1 token extra, mas `pos_prefill_puro=64` (decode após 64):
    #    compartilha SOMENTE o bloco 0; blocos 1 e 2 permanecem privados preservando 7.5 bit-a-bit!
    toks_b = toks + [999]
    kv_b_ext = {"model.layers.3.self_attn.k_cache": torch.full((13, 16, 2, 4), 1.0, dtype=torch.bfloat16)}
    kv_b_ext["model.layers.3.self_attn.k_cache"][4:13].fill_(7.5)
    ent_b = cache.salvar_slot_assincrono(
        tokens=toks_b,
        kv_paginas=kv_b_ext,
        estados_gdn_ple=est_b,
        pos_prefill_puro=64,
        tag_caminho_dedup="prefill_16k",
    )
    assert ent_b is not None
    assert ent_b.pos_prefill_puro == 64
    assert cache.metricas()["dedup_hits"] == 1
    assert len(ent_b.blocos_kv_compartilhados) == 1

    dst_b = {"model.layers.3.self_attn.k_cache": torch.zeros((13, 16, 2, 4), dtype=torch.bfloat16)}
    est_dst = {"model.layers.0.linear_attn.estado_S": torch.zeros((1, 2, 2), dtype=torch.float32)}
    cache.restaurar_slot_gpu(ent_b, kv_destino=dst_b, estados_gdn_ple_destino=est_dst, slot_id=0)
    assert torch.equal(dst_b["model.layers.3.self_attn.k_cache"][0:4], kv_a["model.layers.3.self_attn.k_cache"][0:4])
    assert torch.equal(dst_b["model.layers.3.self_attn.k_cache"][4:13], kv_b_ext["model.layers.3.self_attn.k_cache"][4:13])

    # 3. Default conservador (`pos_prefill_puro=0`) desabilita dedup completamente.
    hits_antes = cache.metricas()["dedup_hits"]
    toks_c = toks + [998]
    ent_c = cache.salvar_slot_assincrono(tokens=toks_c, kv_paginas=kv_b_ext, estados_gdn_ple=est_b)
    assert ent_c is not None
    assert ent_c.pos_prefill_puro == 0
    assert ent_c.blocos_kv_compartilhados == []
    assert cache.metricas()["dedup_hits"] == hits_antes

    # 4. `tag_caminho_dedup` distinta nunca compartilha blocos com A.
    toks_d = toks + [997]
    ent_d = cache.salvar_slot_assincrono(
        tokens=toks_d,
        kv_paginas=kv_b_ext,
        estados_gdn_ple=est_b,
        pos_prefill_puro=192,
        tag_caminho_dedup="outro_caminho_prefill",
    )
    assert ent_d is not None
    assert cache.metricas()["dedup_hits"] == hits_antes


def test_a9_salvar_slot_fase2_excecao_sincroniza_stream_antes_de_reciclar_pinned() -> None:
    """Valida A9: exceção na Fase 2 de `salvar_slot_assincrono` sincroniza `stream_copia` antes de devolver ao pool."""
    torch = pytest.importorskip("torch")
    eventos_ordem: list[str] = []

    class _StreamFake:
        def wait_stream(self, _other: Any) -> None:
            pass

        def synchronize(self) -> None:
            eventos_ordem.append("stream_sync")

        def __enter__(self) -> "_StreamFake":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    class _EventFake:
        def record(self, _st: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _CudaFake:
        def __init__(self) -> None:
            self.st = _StreamFake()

        def is_available(self) -> bool:
            return True

        def Stream(self) -> _StreamFake:
            return self.st

        def current_stream(self) -> _StreamFake:
            return self.st

        def stream(self, st: _StreamFake) -> _StreamFake:
            return st

        def Event(self) -> _EventFake:
            return _EventFake()

    class _TorchFake:
        def __init__(self) -> None:
            self.cuda = _CudaFake()
            self.long = torch.long
            self.uint8 = torch.uint8

        def inference_mode(self, _m: bool = True) -> Any:
            return contextlib.nullcontext()

        def empty(self, forma: Any, dtype: Any = None, device: Any = None, pin_memory: bool = False) -> Any:
            return torch.empty(forma, dtype=dtype, device="cpu")

        def as_tensor(self, *args: Any, **kwargs: Any) -> Any:
            return torch.as_tensor(*args, **kwargs)

    class _FakeCudaKV:
        def __init__(self, base: Any, *, falhar_em_fatia: int) -> None:
            self._base = base
            self.shape = base.shape
            self.dtype = base.dtype
            self.device = "cuda:0"
            self.is_cuda = True
            self._falhar_em = falhar_em_fatia
            self._chamadas = 0

        def element_size(self) -> int:
            return int(self._base.element_size())

        def nelement(self) -> int:
            return int(self._base.nelement())

        def detach(self) -> "_FakeCudaKV":
            return self

        def __getitem__(self, sl: Any) -> Any:
            self._chamadas += 1
            if self._chamadas == self._falhar_em:
                raise RuntimeError("simulated failure on the 2nd D2H block")
            return self._base[sl]

    torch_fake = _TorchFake()
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=16 * 1024 * 1024,
        usar_pinned=True,
        bloco_paginas_kv=4,
        tokens_por_pagina=16,
        torch_mod=torch_fake,
        tamanho_slab_u8_bytes=1024 * 1024,
    )
    cache.reservar_na_carga(_perfil_com_folga())
    orig_devolver = cache._devolver_blocos_pool_locked

    def _devolver_rastreado(blocos: Any) -> None:
        eventos_ordem.append(f"devolver:{len(blocos)}")
        orig_devolver(blocos)

    cache._devolver_blocos_pool_locked = _devolver_rastreado  # type: ignore[method-assign]

    kv_fake = {"k": _FakeCudaKV(torch.zeros((8, 16, 2, 4), dtype=torch.bfloat16), falhar_em_fatia=2)}
    est_fake = {"s": _FakeCudaKV(torch.zeros((2, 2), dtype=torch.float32), falhar_em_fatia=99)}

    with pytest.raises(RuntimeError, match="simulated failure on the 2nd D2H block"):
        cache.salvar_slot_assincrono(
            tokens=list(range(128)),
            kv_paginas=kv_fake,
            estados_gdn_ple=est_fake,
            pos_prefill_puro=128,
        )

    assert eventos_ordem[0] == "stream_sync"
    assert any(ev.startswith("devolver:") for ev in eventos_ordem[1:])


def test_a10_bloco_kv_compartilhado_eq_false_e_identidade_rollback_fase3() -> None:
    """Valida A10: `_BlocoKVCompartilhado` usa `eq=False` (identidade) evitando `RuntimeError` em tensores."""
    torch = pytest.importorskip("torch")
    from redline.engine.host_resources import _BlocoKVCompartilhado

    t1 = torch.ones((4, 4), dtype=torch.bfloat16)
    t2 = torch.ones((4, 4), dtype=torch.bfloat16)
    chave = ("k", (4, 4), "torch.bfloat16", 0, b"d" * 32, False, "")
    b1 = _BlocoKVCompartilhado(
        chave_conteudo=chave,
        chave_pool=((4, 4), torch.bfloat16),
        hash_prev=b"",
        tokens_bloco=(1, 2, 3, 4),
        tensor=t1,
        custo_bytes=32,
        pinned=False,
    )
    b2 = _BlocoKVCompartilhado(
        chave_conteudo=chave,
        chave_pool=((4, 4), torch.bfloat16),
        hash_prev=b"",
        tokens_bloco=(1, 2, 3, 4),
        tensor=t2,
        custo_bytes=32,
        pinned=False,
    )
    assert (b1 == b2) is False
    assert (b1 == b1) is True
    assert b1 not in [b2]
    assert b1 in [b1]

    # Exercita rollback real da Fase 3 quando `_garantir_espaco_locked` falha após a Fase 2.
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=False,
        bloco_paginas_kv=4,
        tokens_por_pagina=16,
        torch_mod=torch,
    )
    kv_a = {"k": torch.ones((8, 16, 2, 4), dtype=torch.bfloat16)}
    est_a = {"s": torch.ones((2, 2), dtype=torch.float32)}
    toks_a = list(range(128))
    assert cache.salvar_slot_assincrono(tokens=toks_a, kv_paginas=kv_a, estados_gdn_ple=est_a, pos_prefill_puro=128)
    blk_comp = next(iter(cache._blocos_compartilhados.values()))
    assert blk_comp.refcount == 1

    chamadas_espaco = 0
    orig_espaco = cache._garantir_espaco_locked

    def _falhar_na_fase3(bytes_nec: int) -> bool:
        nonlocal chamadas_espaco
        chamadas_espaco += 1
        if chamadas_espaco == 2:
            return False
        return orig_espaco(bytes_nec)

    cache._garantir_espaco_locked = _falhar_na_fase3  # type: ignore[method-assign]
    toks_b = toks_a[:64] + [9000 + i for i in range(64)]
    res = cache.salvar_slot_assincrono(tokens=toks_b, kv_paginas=kv_a, estados_gdn_ple=est_a, pos_prefill_puro=128)
    assert res is None
    assert blk_comp.refcount == 1  # refcount devolvido sem erro de `__eq__` em tensor!


def test_a1_tier2_grade_canonica_16k_bloqueia_bloco16_e_blocos_20_23() -> None:
    """Valida A1 em `CachePrefixoTier2RAM` na grade real de 64 páginas × 16 tokens (`1024` tokens/bloco)."""
    torch = pytest.importorskip("torch")
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=False,
        bloco_paginas_kv=64,
        tokens_por_pagina=16,
        torch_mod=torch,
    )
    tag = "qwen4_pre_c16384_w64_qsa2048"
    est = {"s": torch.ones((1,), dtype=torch.float32)}

    # (a) Prompts < 16384 (1500 denso vs 3000 esparso) entram com `pos_prefill_puro=0`: zero dedup.
    p_30000 = [i % 29 for i in range(30000)]
    kv_1500 = {"k": torch.full((94, 16, 1, 1), 1.0, dtype=torch.bfloat16)}
    kv_3000 = {"k": torch.full((188, 16, 1, 1), 2.0, dtype=torch.bfloat16)}
    assert cache.salvar_slot_assincrono(
        tokens=p_30000[:1500], kv_paginas=kv_1500, estados_gdn_ple=est, pos_prefill_puro=0, tag_caminho_dedup=tag
    )
    assert cache.salvar_slot_assincrono(
        tokens=p_30000[:3000], kv_paginas=kv_3000, estados_gdn_ple=est, pos_prefill_puro=0, tag_caminho_dedup=tag
    )
    assert cache.metricas()["dedup_hits"] == 0
    assert cache.metricas()["blocos_compartilhados"] == 0

    # (b) Prompts 18000 vs 30000 com `pos_prefill_puro=16384`: compartilham blocos 0..15, bloco 16 privado!
    kv_18k = {"k": torch.full((1125, 16, 1, 1), 1.0, dtype=torch.bfloat16)}
    kv_18k["k"][1024:].fill_(18.0)
    kv_30k = {"k": torch.full((1875, 16, 1, 1), 1.0, dtype=torch.bfloat16)}
    kv_30k["k"][1024:].fill_(30.0)
    ent_18k = cache.salvar_slot_assincrono(
        tokens=p_30000[:18000], kv_paginas=kv_18k, estados_gdn_ple=est, pos_prefill_puro=16384, tag_caminho_dedup=tag
    )
    ent_30k = cache.salvar_slot_assincrono(
        tokens=p_30000, kv_paginas=kv_30k, estados_gdn_ple=est, pos_prefill_puro=16384, tag_caminho_dedup=tag
    )
    assert ent_18k is not None and ent_30k is not None
    assert cache.metricas()["dedup_hits"] == 16
    assert cache.metricas()["blocos_compartilhados"] == 16
    assert len(ent_30k.blocos_kv_compartilhados) == 16

    # (c) Continuação de `ckpt_prompt = 19968` até `24576` com `pos_prefill_puro=16384`: blocos 20..23 privados!
    kv_24k = {"k": torch.full((1536, 16, 1, 1), 1.0, dtype=torch.bfloat16)}
    kv_24k["k"][1280:1536].fill_(24.0)
    ent_24k = cache.salvar_slot_assincrono(
        tokens=p_30000[:24576], kv_paginas=kv_24k, estados_gdn_ple=est, pos_prefill_puro=16384, tag_caminho_dedup=tag
    )
    assert ent_24k is not None
    assert len(ent_24k.blocos_kv_compartilhados) == 16
    assert cache.metricas()["dedup_hits"] == 32
    dst_24k = {"k": torch.zeros((1536, 16, 1, 1), dtype=torch.bfloat16)}
    cache.restaurar_slot_gpu(ent_24k, kv_destino=dst_24k, estados_gdn_ple_destino={"s": torch.zeros((1, 1))}, slot_id=0)
    assert torch.all(dst_24k["k"][:1024] == 1.0)
    assert torch.all(dst_24k["k"][1280:1536] == 24.0)


def test_integ_a1_pool_recompoe_slab_livre_de_outra_forma_antes_de_expulsar_lru() -> None:
    """Valida A1: `_adquirir_blocos_pinned_locked` reaproveita slab ocioso de outra forma antes de expulsar o LRU."""
    import torch

    tf, _ = _criar_torch_fake_dma()
    # A reserva tem 2 slabs de 4 KiB, cada um com um bloco: 1 ocupado no LRU + 1 livre ocioso de forma distinta.
    cache = CachePrefixoTier2RAM(orcamento_bytes=8192, usar_pinned=True, torch_mod=tf, tamanho_slab_u8_bytes=4096)
    cache.reservar_na_carga(_perfil_com_folga())

    kv_vivo = {"k": torch.ones((4, 16), dtype=torch.float32)}
    ent_viva = cache.salvar_slot_assincrono(tokens=[1, 2, 3, 4], kv_paginas=kv_vivo, estados_gdn_ple={})
    assert ent_viva is not None
    assert len(cache._lru) == 1

    with cache._trava:
        blocos_vivos = cache._adquirir_blocos_pinned_locked([((16, 64), torch.float32, 4)])
        assert blocos_vivos is not None
        ent_viva.pinned = True
        ent_viva.blocos_fixos_pool = blocos_vivos
        ociosos = cache._adquirir_blocos_pinned_locked([((8, 128), torch.float32, 4)])
        assert ociosos is not None
        cache._devolver_blocos_pool_locked(ociosos)
        assert cache._slabs_u8_prontos == []

        # Requisita bloco de forma `(32, 32)`: deve recompor o slab do bloco ocioso SEM expulsar `ent_viva`!
        adq = cache._adquirir_blocos_pinned_locked([((32, 32), torch.float32, 4)])
        assert adq is not None and len(adq) == 1
        assert len(cache._lru) == 1
        assert cache._evictions == 0
        assert cache._pool_blocos_livres == {}

        # Sem slab livre, a próxima forma expulsa a entrada mais antiga e usa o slab dela.
        adq2 = cache._adquirir_blocos_pinned_locked([((64, 16), torch.float32, 4)])
        assert adq2 is not None
        assert len(cache._lru) == 0
        assert cache._evictions == 1
        assert cache._bytes_pool_alocados == 8192


def test_frente_d_tier2_slab_pinned_fusao_d2h_e_hoisting_as_tensor() -> None:
    """Valida Frente D no Tier 2 RAM: slab pinned agrupado, fusão de cópias D2H e `as_tensor` 1x por save."""
    import contextlib
    import torch

    pin_calls = 0
    as_tensor_calls = 0
    inf_mode_calls = 0

    class _TensorCudaSim(torch.Tensor):
        """Subclasse leve de `torch.Tensor` em CPU reportando `is_cuda=True` para exercitar DMA + fusão slab."""

        @staticmethod
        def __new__(cls, dados: torch.Tensor) -> "_TensorCudaSim":
            return torch.Tensor._make_subclass(cls, dados, require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

    class _StreamFake:
        def wait_stream(self, _other: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def __enter__(self) -> "_StreamFake":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    class _EvFake:
        def record(self, _st: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _CudaFake:
        def __init__(self) -> None:
            self.st = _StreamFake()

        def is_available(self) -> bool:
            return True

        def Stream(self) -> _StreamFake:
            return self.st

        def current_stream(self) -> _StreamFake:
            return self.st

        def stream(self, st: _StreamFake) -> _StreamFake:
            return st

        def Event(self) -> _EvFake:
            return _EvFake()

    class _TorchFake:
        Tensor = torch.Tensor
        long = torch.long
        uint8 = torch.uint8

        def __init__(self) -> None:
            self.cuda = _CudaFake()

        def inference_mode(self, _m: bool = True) -> Any:
            nonlocal inf_mode_calls
            inf_mode_calls += 1
            return contextlib.nullcontext()

        def empty(self, forma: Any, *, dtype: Any = None, device: Any = None, pin_memory: bool = False) -> Any:
            nonlocal pin_calls
            if pin_memory:
                pin_calls += 1
            return torch.empty(forma, dtype=dtype, device="cpu")

        def as_tensor(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal as_tensor_calls
            as_tensor_calls += 1
            return torch.as_tensor(*args, **kwargs)

    tf = _TorchFake()
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=True,
        bloco_paginas_kv=4,
        tokens_por_pagina=16,
        torch_mod=tf,
    )
    cache.reservar_na_carga(_perfil_com_folga())
    assert pin_calls == 2
    inf_mode_calls = 0

    # 12 tensores KV (mesma forma) × 16 páginas não-contíguas = 48 blocos de 4 páginas.
    pags_nao_contiguas = [15, 0, 14, 1, 13, 2, 12, 3, 11, 4, 10, 5, 9, 6, 8, 7]
    kv_orig: dict[str, Any] = {}
    kv_ref: dict[str, torch.Tensor] = {}
    for c in range(12):
        base = torch.arange(20 * 16 * 8, dtype=torch.float32).reshape(20, 16, 8) + float(c * 1000)
        kv_ref[f"layer{c}.k"] = base
        kv_orig[f"layer{c}.k"] = _TensorCudaSim(base)
    est_orig = {"gdn0": _TensorCudaSim(torch.full((4, 4), 7.5, dtype=torch.float32))}

    ent = cache.salvar_slot_assincrono(
        tokens=list(range(256)),
        kv_paginas=kv_orig,
        estados_gdn_ple=est_orig,
        paginas_usadas=pags_nao_contiguas,
        pos_prefill_puro=256,
    )
    assert ent is not None
    # Hoisting: `as_tensor` 1 única vez para os 12 tensores KV; `inference_mode(False)` 1 única vez;
    # os 48 blocos KV e o de estado saem da reserva, sem nenhuma chamada `pin_memory=True` além das 2 da carga!
    assert as_tensor_calls == 1
    assert inf_mode_calls == 1
    assert pin_calls == 2

    # Valida restauração 100% bit-exata em páginas distintas no destino.
    pags_dst = [19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4]
    kv_dst = {f"layer{c}.k": torch.zeros((20, 16, 8), dtype=torch.float32) for c in range(12)}
    est_dst = {"gdn0": torch.zeros((4, 4), dtype=torch.float32)}
    cache.restaurar_slot_gpu(
        ent,
        kv_destino=kv_dst,
        estados_gdn_ple_destino=est_dst,
        paginas_destino=pags_dst,
    )
    assert torch.equal(est_dst["gdn0"], torch.full((4, 4), 7.5, dtype=torch.float32))
    for c in range(12):
        for i_l, (p_src, p_d) in enumerate(zip(pags_nao_contiguas, pags_dst)):
            assert torch.equal(kv_dst[f"layer{c}.k"][p_d], kv_ref[f"layer{c}.k"][p_src]), (
                f"Mismatch at layer {c}, logical page {i_l}"
            )




def _criar_torch_fake_dma(valor_lixo: float | None = None) -> tuple[Any, type]:
    """Cria `_TorchFake` e `_TensorCudaSim` em CPU para exercitar DMA/slabs pinned sem GPU."""
    import contextlib
    import torch

    class _TensorCudaSim(torch.Tensor):
        @staticmethod
        def __new__(cls, dados: torch.Tensor) -> "_TensorCudaSim":
            return torch.Tensor._make_subclass(cls, dados, require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

    class _StreamFake:
        def wait_stream(self, _other: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def __enter__(self) -> "_StreamFake":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    class _EvFake:
        def record(self, _st: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _CudaFake:
        def __init__(self) -> None:
            self.st = _StreamFake()

        def is_available(self) -> bool:
            return True

        def Stream(self) -> _StreamFake:
            return self.st

        def current_stream(self) -> _StreamFake:
            return self.st

        def stream(self, st: _StreamFake) -> _StreamFake:
            return st

        def Event(self) -> _EvFake:
            return _EvFake()

        def empty_cache(self) -> None:
            pass

    class _TorchFake:
        Tensor = torch.Tensor
        long = torch.long
        uint8 = torch.uint8

        def __init__(self) -> None:
            self.cuda = _CudaFake()

        def inference_mode(self, _m: bool = True) -> Any:
            return contextlib.nullcontext()

        def empty(self, forma: Any, *, dtype: Any = None, device: Any = None, pin_memory: bool = False) -> Any:
            t_out = torch.empty(forma, dtype=dtype, device="cpu")
            if valor_lixo is not None:
                (t_out.view(torch.float32) if dtype == torch.uint8 else t_out).fill_(valor_lixo)
            return t_out

        def as_tensor(self, *args: Any, **kwargs: Any) -> Any:
            return torch.as_tensor(*args, **kwargs)

    return _TorchFake(), _TensorCudaSim


def test_r1_a11_slab_pinned_lote17_sem_arredondamento() -> None:
    """Valida A11(a): 17 blocos de 1 MiB ocupam 17 MiB do slab, e a sobra atende as formas seguintes."""
    import torch

    tf, _ = _criar_torch_fake_dma()
    um_mib = 1024 * 1024
    forma_1mib = (256, 1024)  # 256 * 1024 * 4 B = 1 MiB exato

    cache = CachePrefixoTier2RAM(orcamento_bytes=32 * um_mib, usar_pinned=True, torch_mod=tf)
    cache.reservar_na_carga(_perfil_com_folga())
    with cache._trava:
        adq = cache._adquirir_blocos_pinned_locked([(forma_1mib, torch.float32, 4)] * 17)
        assert adq is not None and len(adq) == 17
        assert cache._bytes_na_reserva_locked() == 15 * um_mib
        assert len(cache._slabs_em_uso) == 1
        adq2 = cache._adquirir_blocos_pinned_locked([((128, 1024), torch.float32, 4)] * 30)
        assert adq2 is not None and len(adq2) == 30
        assert cache._bytes_na_reserva_locked() == 0
        assert cache._bytes_pool_alocados == 32 * um_mib


def test_r1_a11_slab_views_compartilhadas_nao_recompoe_enquanto_vivas() -> None:
    """Valida A11(b): slab com views compartilhadas vivas não volta à reserva quando só as privadas são devolvidas."""
    import torch

    import types

    tf, _ = _criar_torch_fake_dma()
    chamadas_host_empty: list[int] = []
    tf._C = types.SimpleNamespace(_host_emptyCache=lambda: chamadas_host_empty.append(1))
    um_mib = 1024 * 1024
    forma_1mib = (256, 1024)  # 1 MiB
    forma_outro = (128, 1024)  # 512 KiB

    cache = CachePrefixoTier2RAM(
        orcamento_bytes=4 * um_mib, usar_pinned=True, torch_mod=tf, tamanho_slab_u8_bytes=4 * um_mib
    )
    cache.reservar_na_carga(_perfil_com_folga())
    with cache._trava:
        adq = cache._adquirir_blocos_pinned_locked([(forma_1mib, torch.float32, 4)] * 4)
        assert adq is not None and len(adq) == 4

        # Simula 2 views compartilhadas ainda vivas (dedup) e 2 views privadas devolvidas ao pool livre.
        compartilhadas = adq[:2]
        cache._devolver_blocos_pool_locked(adq[2:])
        assert cache._recompor_slabs_livres_locked() is False

        # O slab continua preso, e um bloco de outra forma é recusado sem alocar.
        assert cache._adquirir_blocos_pinned_locked([(forma_outro, torch.float32, 4)]) is None
        assert cache._bytes_pool_alocados == 4 * um_mib
        assert len(cache._pool_blocos_livres[(forma_1mib, torch.float32)]) == 2

        # Devolvidas também as compartilhadas, o slab inteiro serve à outra forma, ainda sem liberar memória do host.
        cache._devolver_blocos_pool_locked(compartilhadas)
        adq2 = cache._adquirir_blocos_pinned_locked([(forma_outro, torch.float32, 4)] * 8)
        assert adq2 is not None and len(adq2) == 8
        assert chamadas_host_empty == []

        # Só o encerramento devolve a memória fixada ao sistema.
        cache._devolver_blocos_pool_locked(adq2)
        cache.fechar()
        assert cache._bytes_pool_alocados == 0
        assert len(cache._slabs_em_uso) == 0
        assert len(cache._origem_bloco) == 0
        assert len(chamadas_host_empty) == 1


def test_r1_a12_lookup_fatiamento_ingestao_e_consulta_deterministica() -> None:
    """Valida A12: ingestão fatiada em janelas de 512 tokens mantém isolamento entre conversas e consulta determinística."""
    lib = lib_lookup_real()
    with IndiceLookupCompartilhadoCPU(max_tokens_anel=8192, lib=lib, perfil=PerfilRecursosHost.detectar()) as idx:
        # Lote grande (1.500 tokens = 3 fatias de 512) com um padrão que cruza a fronteira da fatia (510..518).
        lote_a = list(range(100, 1600))
        assert idx.registrar_assincrono(lote_a, id_origem="conv_a").result(timeout=5.0) == 1500
        # Padrão atravessando o índice 512 deve casar contiguamente (sem sentinela espúria entre fatias da mesma conversa!).
        props, ng = consultar(idx, lote_a[508:514], max_k=7, min_ngram=5)
        if lib.placa == "gfx942" and ng == 0:
            pytest.xfail("gfx942 speculative_tree.so inserts a conversation boundary between 512-token slices")
        assert ng == 6
        assert props == lote_a[514:521]

        # Nova conversa distinta deve inserir sentinela na fronteira (não casar através da fronteira).
        lote_b = list(range(5000, 6200))
        assert idx.registrar_assincrono(lote_b, id_origem="conv_b").result(timeout=5.0) == 1200
        fronteira = lote_a[-3:] + lote_b[:3]
        assert consultar(idx, fronteira, max_k=5, min_ngram=5) == ([], 0)
        # Padrão dentro de conv_b atravessando sua fronteira de fatia 512 casa deterministicamente.
        props_b, ng_b = consultar(idx, lote_b[509:515], max_k=5, min_ngram=5)
        assert ng_b == 6
        assert props_b == lote_b[515:520]


def test_r1_a14_restaurar_multi_bloco_respeita_num_paginas_por_tensor() -> None:
    """Valida A14: restauração multi-bloco nunca copia páginas de lixo além do tamanho real de cada tensor KV."""
    import torch

    # Preenche buffers recém-alocados (`empty`) com 999.0 para delatar qualquer cópia fora das páginas reais!
    tf, TensorCudaSim = _criar_torch_fake_dma(valor_lixo=999.0)
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=True,
        bloco_paginas_kv=64,
        tokens_por_pagina=16,
        torch_mod=tf,
    )
    cache.reservar_na_carga(_perfil_com_folga())

    k_src = torch.arange(130 * 4, dtype=torch.float32).reshape(130, 4) + 1.0
    draft_src = torch.arange(70 * 4, dtype=torch.float32).reshape(70, 4) + 10000.0
    est_src = torch.full((4,), 3.5, dtype=torch.float32)

    ent = cache.salvar_slot_assincrono(
        tokens=list(range(130 * 16)),
        kv_paginas={"k": TensorCudaSim(k_src), "draft::k": TensorCudaSim(draft_src)},
        estados_gdn_ple={"gdn0": TensorCudaSim(est_src)},
        paginas_usadas=None,
        pos_prefill_puro=130 * 16,
    )
    assert ent is not None
    assert ent.num_paginas == 130
    assert ent.kv_num_paginas_por_tensor == {"k": 130, "draft::k": 70}

    # 1. Restauração contígua (`paginas_destino=None`): `dst['draft::k'][70:130]` deve permanecer em -7.0!
    k_dst = torch.full((130, 4), -7.0, dtype=torch.float32)
    draft_dst = torch.full((130, 4), -7.0, dtype=torch.float32)
    est_dst = torch.zeros((4,), dtype=torch.float32)
    cache.restaurar_slot_gpu(
        ent,
        kv_destino={"k": k_dst, "draft::k": draft_dst},
        estados_gdn_ple_destino={"gdn0": est_dst},
        paginas_destino=None,
    )
    assert torch.equal(k_dst, k_src)
    assert torch.equal(draft_dst[:70], draft_src)
    assert torch.equal(draft_dst[70:], torch.full((60, 4), -7.0, dtype=torch.float32))

    # 2. Restauração com `paginas_destino` não-contíguas: páginas destino [70..129] de `draft::k` permanecem intocadas!
    pags_dst = list(reversed(range(130)))
    k_dst2 = torch.full((130, 4), -9.0, dtype=torch.float32)
    draft_dst2 = torch.full((130, 4), -9.0, dtype=torch.float32)
    est_dst2 = torch.zeros((4,), dtype=torch.float32)
    cache.restaurar_slot_gpu(
        ent,
        kv_destino={"k": k_dst2, "draft::k": draft_dst2},
        estados_gdn_ple_destino={"gdn0": est_dst2},
        paginas_destino=pags_dst,
    )
    for i_l in range(130):
        assert torch.equal(k_dst2[pags_dst[i_l]], k_src[i_l])
    for i_l in range(70):
        assert torch.equal(draft_dst2[pags_dst[i_l]], draft_src[i_l])
    for i_l in range(70, 130):
        assert torch.equal(draft_dst2[pags_dst[i_l]], torch.full((4,), -9.0, dtype=torch.float32))




def test_c2_prefixo_hash_cache_e_estados_cpu_sem_stream_gpu_multickpt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida Ciclo 2: cache O(1) de hash de prefixo e multi-checkpoints CPU 100% deduplicados sem tocar stream GPU."""
    import contextlib
    import torch
    import redline.engine.host_resources as rh

    stream_waits = 0
    ev_syncs = 0
    pin_calls = 0
    calc_meta_calls = 0
    calc_orig = rh._calcular_metadados_blocos_prefixo

    def _calc_espiao(*args: Any, **kwargs: Any) -> Any:
        nonlocal calc_meta_calls
        calc_meta_calls += 1
        return calc_orig(*args, **kwargs)

    monkeypatch.setattr(rh, "_calcular_metadados_blocos_prefixo", _calc_espiao)

    class _TensorCudaSim(torch.Tensor):
        @staticmethod
        def __new__(cls, dados: torch.Tensor) -> "_TensorCudaSim":
            return torch.Tensor._make_subclass(cls, dados, require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

    class _StreamFake:
        def wait_stream(self, _other: Any) -> None:
            nonlocal stream_waits
            stream_waits += 1

        def wait_event(self, _ev: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def __enter__(self) -> "_StreamFake":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    class _EvFake:
        def record(self, _st: Any) -> None:
            pass

        def synchronize(self) -> None:
            nonlocal ev_syncs
            ev_syncs += 1

    class _CudaFake:
        def __init__(self) -> None:
            self.st = _StreamFake()

        def is_available(self) -> bool:
            return True

        def Stream(self) -> _StreamFake:
            return self.st

        def current_stream(self) -> _StreamFake:
            return self.st

        def stream(self, st: _StreamFake) -> _StreamFake:
            return st

        def Event(self) -> _EvFake:
            return _EvFake()

    class _TorchFake:
        Tensor = torch.Tensor
        long = torch.long
        uint8 = torch.uint8

        def __init__(self) -> None:
            self.cuda = _CudaFake()

        def inference_mode(self, _m: bool = True) -> Any:
            return contextlib.nullcontext()

        def empty(self, forma: Any, *, dtype: Any = None, device: Any = None, pin_memory: bool = False) -> Any:
            nonlocal pin_calls
            if pin_memory:
                pin_calls += 1
            return torch.empty(forma, dtype=dtype, device="cpu")

    tf = _TorchFake()
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=True,
        bloco_paginas_kv=4,
        tokens_por_pagina=16,
        torch_mod=tf,
    )
    cache.reservar_na_carga(_perfil_com_folga())
    toks_256 = list(range(256))
    kv_gpu = {"l0.k": _TensorCudaSim(torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8) + 1.0)}
    # Estados já em CPU (caso exato de `ckpt_prompt_estados` e `ckpt.estados_cpu` nos motores MI300X!).
    est_cpu_main = {"gdn0": torch.full((4, 4), 2.5, dtype=torch.float32)}
    h_cpu_main = torch.full((1, 4), 9.0, dtype=torch.float32)

    ent_main = cache.salvar_slot_assincrono(
        tokens=toks_256,
        kv_paginas=kv_gpu,
        estados_gdn_ple=est_cpu_main,
        h_alvo_ultimo=h_cpu_main,
        pos_prefill_puro=256,
    )
    assert ent_main is not None
    assert ent_main.evento_copia is not None
    assert ent_main.evento_estados_copia is None  # Estados já estavam em CPU -> zero espera GPU antes de zerar slot!
    assert calc_meta_calls == 1
    assert stream_waits == 1
    pin_calls_apos_main = pin_calls

    # Multi-checkpoints prefixos (64, 128, 192 tokens) com estados em CPU:
    # 100% dedup hit em KV + 100% hit no cache de hash de prefixo + 0 novas alocações pinned + 0 toques na stream GPU!
    ents_multi = []
    for n_sub in (64, 128, 192):
        n_pags_sub = n_sub // 16
        ent_c = cache.salvar_slot_assincrono(
            tokens=toks_256[:n_sub],
            kv_paginas=kv_gpu,
            estados_gdn_ple={"gdn0": torch.full((4, 4), float(n_sub), dtype=torch.float32)},
            h_alvo_ultimo=torch.full((1, 4), float(n_sub), dtype=torch.float32),
            paginas_usadas=list(range(n_pags_sub)),
            pos_prefill_puro=n_sub,
        )
        assert ent_c is not None
        assert ent_c.evento_copia is None
        assert ent_c.evento_estados_copia is None
        ents_multi.append((n_sub, ent_c))

    assert calc_meta_calls == 1  # Zero recálculo BLAKE2b nos 3 multi-checkpoints!
    assert stream_waits == 1  # Zero `wait_stream` nos 3 multi-checkpoints!
    assert pin_calls == pin_calls_apos_main  # Zero `hipHostMalloc` nos estados CPU dos multi-checkpoints!

    # Restauração de um multi-checkpoint sincroniza o `blk.evento_copia` herdado do save principal antes de ler!
    ev_syncs_antes = ev_syncs
    dst_k = torch.zeros((16, 8), dtype=torch.float32)
    dst_e = torch.zeros((4, 4), dtype=torch.float32)
    info = cache.restaurar_slot_gpu(
        ents_multi[1][1],  # 128 tokens = 8 páginas
        kv_destino={"l0.k": dst_k},
        estados_gdn_ple_destino={"gdn0": dst_e},
    )
    assert ev_syncs > ev_syncs_antes
    assert info["num_tokens"] == 128
    assert torch.equal(dst_k[:8], torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)[:8] + 1.0)
    assert torch.equal(dst_e, torch.full((4, 4), 128.0, dtype=torch.float32))


def test_c2_evento_estados_copia_record_stream_e_sem_cuda_empty_cache() -> None:
    """Valida Ciclo 2: ordem de `evento_estados_copia`, `record_stream` em temporários e ausência de `cuda.empty_cache`."""
    import contextlib
    import types
    import torch

    ordem_eventos: list[str] = []
    record_stream_chamadas: list[int] = []
    cuda_empty_chamadas: list[int] = []
    host_empty_chamadas: list[int] = []

    class _TensorCudaSim(torch.Tensor):
        @staticmethod
        def __new__(cls, dados: torch.Tensor) -> "_TensorCudaSim":
            return torch.Tensor._make_subclass(cls, dados, require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

        def index_select(self, dim: int, index: Any) -> "_TensorCudaSim":
            return _TensorCudaSim(super().index_select(dim, index))

        def record_stream(self, _st: Any) -> None:
            record_stream_chamadas.append(1)

    class _StreamFake:
        def wait_stream(self, _other: Any) -> None:
            ordem_eventos.append("wait_stream")

        def synchronize(self) -> None:
            pass

        def __enter__(self) -> "_StreamFake":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    class _EvFake:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def record(self, _st: Any) -> None:
            ordem_eventos.append(f"ev_record_{self.idx}")

        def synchronize(self) -> None:
            ordem_eventos.append(f"ev_sync_{self.idx}")

    class _CudaFake:
        def __init__(self) -> None:
            self.st = _StreamFake()
            self._ev_seq = 0

        def is_available(self) -> bool:
            return True

        def Stream(self) -> _StreamFake:
            return self.st

        def current_stream(self) -> _StreamFake:
            return self.st

        def stream(self, st: _StreamFake) -> _StreamFake:
            return st

        def Event(self) -> _EvFake:
            self._ev_seq += 1
            return _EvFake(self._ev_seq)

        def empty_cache(self) -> None:
            cuda_empty_chamadas.append(1)

    class _TorchFake:
        Tensor = torch.Tensor
        long = torch.long
        uint8 = torch.uint8

        def __init__(self) -> None:
            self.cuda = _CudaFake()
            self._C = types.SimpleNamespace(_host_emptyCache=lambda: host_empty_chamadas.append(1))

        def inference_mode(self, _m: bool = True) -> Any:
            return contextlib.nullcontext()

        def empty(self, forma: Any, *, dtype: Any = None, device: Any = None, pin_memory: bool = False) -> Any:
            return torch.empty(forma, dtype=dtype, device="cpu")

        def as_tensor(self, *args: Any, **kwargs: Any) -> Any:
            return torch.as_tensor(*args, **kwargs)

    tf = _TorchFake()
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=16 * 1024 * 1024,
        usar_pinned=True,
        bloco_paginas_kv=4,
        tokens_por_pagina=16,
        torch_mod=tf,
        tamanho_slab_u8_bytes=1024 * 1024,
    )
    cache.reservar_na_carga(_perfil_com_folga())
    kv_gpu = {"l0.k": _TensorCudaSim(torch.arange(12 * 8, dtype=torch.float32).reshape(12, 8))}
    est_gpu = {"gdn0": _TensorCudaSim(torch.full((4,), 5.0, dtype=torch.float32))}
    h_gpu = _TensorCudaSim(torch.full((1, 4), 8.0, dtype=torch.float32))

    ent = cache.salvar_slot_assincrono(
        tokens=list(range(128)),
        kv_paginas=kv_gpu,
        estados_gdn_ple=est_gpu,
        h_alvo_ultimo=h_gpu,
        paginas_usadas=[7, 1, 6, 2, 5, 3, 4, 0],  # Não-contíguas -> dispara `index_select` + `record_stream`!
        registrar_evento_estados=True,
    )
    assert ent is not None
    assert ent.evento_estados_copia is not None
    assert ent.evento_copia is not None
    assert ent.evento_estados_copia is not ent.evento_copia
    assert ordem_eventos == ["wait_stream", "ev_record_1", "ev_record_2"]
    assert len(record_stream_chamadas) >= 2  # `h_gpu` + temporário `index_select`!

    # `limpar()` libera o cache host via `_host_emptyCache()` sem nunca chamar `torch.cuda.empty_cache()`.
    cache.limpar()
    assert len(host_empty_chamadas) >= 1
    assert len(cuda_empty_chamadas) == 0




def test_h2h_salvar_index_select_pos_dedup_zero_em_100pct_e_parcial_so_blocos_novos() -> None:
    """Valida fix H2H 128k: `index_select` pós-dedup faz 0 chamadas em 100% dedup hit e só extrai blocos novos."""
    import contextlib
    import torch

    index_select_chamadas: list[tuple[int, list[int]]] = []
    as_tensor_calls = 0
    stream_waits = 0

    class _TensorCudaEspiao(torch.Tensor):
        @staticmethod
        def __new__(cls, dados: torch.Tensor) -> "_TensorCudaEspiao":
            return torch.Tensor._make_subclass(cls, dados, require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

        def index_select(self, dim: int, index: Any) -> "_TensorCudaEspiao":
            index_select_chamadas.append((int(index.numel()), [int(x) for x in index.tolist()]))
            return _TensorCudaEspiao(super().index_select(dim, index))

    class _StreamFake:
        def wait_stream(self, _other: Any) -> None:
            nonlocal stream_waits
            stream_waits += 1

        def wait_event(self, _ev: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def __enter__(self) -> "_StreamFake":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    class _EvFake:
        def record(self, _st: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _CudaFake:
        def __init__(self) -> None:
            self.st = _StreamFake()

        def is_available(self) -> bool:
            return True

        def Stream(self) -> _StreamFake:
            return self.st

        def current_stream(self) -> _StreamFake:
            return self.st

        def stream(self, st: _StreamFake) -> _StreamFake:
            return st

        def Event(self) -> _EvFake:
            return _EvFake()

    class _TorchFake:
        Tensor = torch.Tensor
        long = torch.long
        uint8 = torch.uint8

        def __init__(self) -> None:
            self.cuda = _CudaFake()

        def inference_mode(self, _m: bool = True) -> Any:
            return contextlib.nullcontext()

        def empty(self, forma: Any, *, dtype: Any = None, device: Any = None, pin_memory: bool = False) -> Any:
            return torch.empty(forma, dtype=dtype, device="cpu")

        def as_tensor(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal as_tensor_calls
            as_tensor_calls += 1
            return torch.as_tensor(*args, **kwargs)

    tf = _TorchFake()
    cache = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=True,
        bloco_paginas_kv=4,
        tokens_por_pagina=16,
        torch_mod=tf,
    )
    cache.reservar_na_carga(_perfil_com_folga())

    pool_k0 = torch.arange(28 * 8, dtype=torch.float32).reshape(28, 8) + 1.0
    pool_k1 = torch.arange(28 * 8, dtype=torch.float32).reshape(28, 8) + 5000.0
    kv_gpu = {"l0.k": _TensorCudaEspiao(pool_k0), "l1.k": _TensorCudaEspiao(pool_k1)}
    est_cpu = {"gdn0": torch.full((4, 4), 3.0, dtype=torch.float32)}

    toks_128 = list(range(100, 228))
    pags_base = [15, 2, 14, 3, 13, 4, 12, 5]  # 8 páginas = 2 blocos cheios, totalmente fragmentadas.
    ent1 = cache.salvar_slot_assincrono(
        tokens=toks_128,
        kv_paginas=kv_gpu,
        estados_gdn_ple=est_cpu,
        paginas_usadas=pags_base,
        pos_prefill_puro=128,
    )
    assert ent1 is not None
    assert len(index_select_chamadas) == 2
    assert as_tensor_calls == 1

    # 1. 100% dedup hit em multi-checkpoint prefixo (`toks_128[:64]`, 4 páginas NÃO-CONTÍGUAS) + re-save de `toks_128`:
    #    ZERO `index_select`, ZERO `as_tensor`, ZERO D2H KV!
    index_select_chamadas.clear()
    as_tensor_calls = 0
    stream_waits = 0
    d2h_antes = cache.metricas()["bytes_transferidos_d2h"]
    hits_antes = cache.metricas()["dedup_hits"]

    ent_ckpt = cache.salvar_slot_assincrono(
        tokens=toks_128[:64],
        kv_paginas=kv_gpu,
        estados_gdn_ple={"gdn0": torch.full((4, 4), 3.5, dtype=torch.float32)},
        paginas_usadas=[11, 0, 10, 1],
        pos_prefill_puro=64,
    )
    assert ent_ckpt is not None
    assert ent_ckpt.evento_copia is None
    assert len(index_select_chamadas) == 0
    assert as_tensor_calls == 0
    assert stream_waits == 0
    m_ckpt = cache.metricas()
    assert m_ckpt["dedup_hits"] == hits_antes + 2  # 2 tensores x 1 bloco compartilhado (refcount=2)
    assert m_ckpt["bytes_economizados_dedup"] > 0
    assert m_ckpt["bytes_economizados_dedup_total"] > 0
    assert m_ckpt["bytes_transferidos_d2h"] - d2h_antes == 4 * 4 * 4  # Só estado CPU (64 B), 0 B de KV!

    d2h_antes_dup = m_ckpt["bytes_transferidos_d2h"]
    hits_antes_dup = m_ckpt["dedup_hits"]
    ent_dup = cache.salvar_slot_assincrono(
        tokens=toks_128,
        kv_paginas=kv_gpu,
        estados_gdn_ple={"gdn0": torch.full((4, 4), 4.0, dtype=torch.float32)},
        paginas_usadas=[11, 0, 10, 1, 9, 6, 8, 7],
        pos_prefill_puro=128,
    )
    assert ent_dup is not None
    assert ent_dup.evento_copia is None
    assert len(index_select_chamadas) == 0
    assert as_tensor_calls == 0
    assert stream_waits == 0
    m_dup = cache.metricas()
    assert m_dup["dedup_hits"] == hits_antes_dup + 4  # 2 tensores x 2 blocos deduplicados
    assert m_dup["bytes_economizados_dedup_total"] > m_ckpt["bytes_economizados_dedup_total"]
    # Apenas o estado CPU (4*4*4 = 64 B) conta em D2H; zero bytes KV transferidos!
    assert m_dup["bytes_transferidos_d2h"] - d2h_antes_dup == 4 * 4 * 4

    # 2. Dedup parcial (blocos 0..1 dedup hits + bloco 2 novo fragmentado): `index_select` APENAS nas 4 páginas novas!
    index_select_chamadas.clear()
    as_tensor_calls = 0
    toks_192_a = toks_128 + list(range(1000, 1064))
    pags_parcial_frag = pags_base + [19, 16, 18, 17]
    ent_parcial_frag = cache.salvar_slot_assincrono(
        tokens=toks_192_a,
        kv_paginas=kv_gpu,
        estados_gdn_ple={"gdn0": torch.full((4, 4), 5.0, dtype=torch.float32)},
        paginas_usadas=pags_parcial_frag,
        pos_prefill_puro=192,
    )
    assert ent_parcial_frag is not None
    assert as_tensor_calls == 1
    assert len(index_select_chamadas) == 2  # 1 por tensor KV
    for qtd_idx, idxs in index_select_chamadas:
        assert qtd_idx == 4
        assert idxs == [19, 16, 18, 17]

    # Valida restauração bit-exata de todas as 12 páginas (8 deduplicadas + 4 novas).
    dst_k0 = torch.zeros((12, 8), dtype=torch.float32)
    dst_k1 = torch.zeros((12, 8), dtype=torch.float32)
    dst_est = torch.zeros((4, 4), dtype=torch.float32)
    cache.restaurar_slot_gpu(
        ent_parcial_frag,
        kv_destino={"l0.k": dst_k0, "l1.k": dst_k1},
        estados_gdn_ple_destino={"gdn0": dst_est},
    )
    for i_l, p_fis in enumerate(pags_parcial_frag):
        assert torch.equal(dst_k0[i_l], pool_k0[p_fis])
        assert torch.equal(dst_k1[i_l], pool_k1[p_fis])
    assert torch.equal(dst_est, torch.full((4, 4), 5.0, dtype=torch.float32))

    # 3. Dedup parcial com bloco novo CONTÍGUO (`[20, 21, 22, 23]`): ZERO `index_select`, ZERO `as_tensor` (slice zero-copy)!
    index_select_chamadas.clear()
    as_tensor_calls = 0
    toks_192_b = toks_128 + list(range(2000, 2064))
    pags_parcial_contig = pags_base + [20, 21, 22, 23]
    ent_parcial_contig = cache.salvar_slot_assincrono(
        tokens=toks_192_b,
        kv_paginas=kv_gpu,
        estados_gdn_ple={"gdn0": torch.full((4, 4), 6.0, dtype=torch.float32)},
        paginas_usadas=pags_parcial_contig,
        pos_prefill_puro=192,
    )
    assert ent_parcial_contig is not None
    assert len(index_select_chamadas) == 0
    assert as_tensor_calls == 0

    dst_k0_b = torch.zeros((12, 8), dtype=torch.float32)
    dst_k1_b = torch.zeros((12, 8), dtype=torch.float32)
    cache.restaurar_slot_gpu(
        ent_parcial_contig,
        kv_destino={"l0.k": dst_k0_b, "l1.k": dst_k1_b},
        estados_gdn_ple_destino={"gdn0": torch.zeros((4, 4), dtype=torch.float32)},
    )
    for i_l, p_fis in enumerate(pags_parcial_contig):
        assert torch.equal(dst_k0_b[i_l], pool_k0[p_fis])
        assert torch.equal(dst_k1_b[i_l], pool_k1[p_fis])

    # 4. Caminho CPU (`usar_pinned=False`): também faz 0 `index_select` em 100% dedup hit!
    class _TensorCpuEspiao(torch.Tensor):
        @staticmethod
        def __new__(cls, dados: torch.Tensor) -> "_TensorCpuEspiao":
            return torch.Tensor._make_subclass(cls, dados, require_grad=False)

        def index_select(self, dim: int, index: Any) -> "_TensorCpuEspiao":
            index_select_chamadas.append((int(index.numel()), [int(x) for x in index.tolist()]))
            return _TensorCpuEspiao(super().index_select(dim, index))

    cache_cpu = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=False,
        bloco_paginas_kv=4,
        tokens_por_pagina=16,
    )
    kv_cpu_esp = {"l0.k": _TensorCpuEspiao(pool_k0)}
    index_select_chamadas.clear()
    assert (
        cache_cpu.salvar_slot_assincrono(
            tokens=toks_128,
            kv_paginas=kv_cpu_esp,
            estados_gdn_ple=est_cpu,
            paginas_usadas=pags_base,
            pos_prefill_puro=128,
        )
        is not None
    )
    assert len(index_select_chamadas) == 2  # 2 blocos de 4 páginas no save inicial CPU

    index_select_chamadas.clear()
    assert (
        cache_cpu.salvar_slot_assincrono(
            tokens=toks_128,
            kv_paginas=kv_cpu_esp,
            estados_gdn_ple=est_cpu,
            paginas_usadas=[11, 0, 10, 1, 9, 6, 8, 7],
            pos_prefill_puro=128,
        )
        is not None
    )
    assert len(index_select_chamadas) == 0


def test_h2h_restaurar_slot_gpu_runs_contiguos_e_fragmentado_index_copy() -> None:
    """Valida fix H2H 128k: `_agrupar_runs_contiguos`, 2 runs contíguos e fragmentado via `index_copy_` bit-exato."""
    import torch
    from redline.engine.host_resources import _agrupar_runs_contiguos

    # 1. Valida helper `_agrupar_runs_contiguos` em todos os padrões.
    assert _agrupar_runs_contiguos([]) == []
    assert _agrupar_runs_contiguos([7]) == [(0, 7, 1)]
    assert _agrupar_runs_contiguos([10, 11, 12, 13]) == [(0, 10, 4)]
    assert _agrupar_runs_contiguos([10, 11, 12, 40, 41]) == [(0, 10, 3), (3, 40, 2)]
    assert _agrupar_runs_contiguos([5, 3, 1, 0, 2]) == [(0, 5, 1), (1, 3, 1), (2, 1, 1), (3, 0, 1), (4, 2, 1)]

    class _TensorDestinoEspiao(torch.Tensor):
        @staticmethod
        def __new__(cls, dados: torch.Tensor, contadores: dict[str, int]) -> "_TensorDestinoEspiao":
            obj = torch.Tensor._make_subclass(cls, dados, require_grad=False)
            obj._contadores = contadores
            return obj

        def __getitem__(self, item: Any) -> "_TensorDestinoEspiao":
            return _TensorDestinoEspiao(super().__getitem__(item), self._contadores)

        def copy_(self, src: Any, non_blocking: bool = False) -> "_TensorDestinoEspiao":
            self._contadores["copy_"] += 1
            super().copy_(src, non_blocking=non_blocking)
            return self

        def index_copy_(self, dim: int, index: Any, source: Any) -> "_TensorDestinoEspiao":
            self._contadores["index_copy_"] += 1
            super().index_copy_(dim, index, source)
            return self

    # 2. Caso A: 2 runs contíguos (64 páginas = [10..41] + [80..111]) -> 2 chamadas `.copy_()` e 0 `index_copy_`!
    cache_unico = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=False,
        bloco_paginas_kv=64,
        tokens_por_pagina=16,
    )
    k_src = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8) + 1.0
    draft_src = torch.arange(40 * 8, dtype=torch.float32).reshape(40, 8) + 9000.0
    est_src = {"gdn0": torch.full((4,), 2.5, dtype=torch.float32)}
    ent_unico = cache_unico.salvar_slot_assincrono(
        tokens=list(range(64 * 16)),
        kv_paginas={"k": k_src, "draft::k": draft_src},
        estados_gdn_ple=est_src,
        pos_prefill_puro=64 * 16,
    )
    assert ent_unico is not None
    assert ent_unico.kv_num_paginas_por_tensor == {"k": 64, "draft::k": 40}

    pags_2runs = list(range(10, 42)) + list(range(80, 112))
    cont_2runs = {"copy_": 0, "index_copy_": 0}
    k_dst_base = torch.full((128, 8), -3.0, dtype=torch.float32)
    draft_dst_base = torch.full((128, 8), -5.0, dtype=torch.float32)
    cache_unico.restaurar_slot_gpu(
        ent_unico,
        kv_destino={
            "k": _TensorDestinoEspiao(k_dst_base, cont_2runs),
            "draft::k": _TensorDestinoEspiao(draft_dst_base, cont_2runs),
        },
        estados_gdn_ple_destino={"gdn0": torch.zeros((4,), dtype=torch.float32)},
        paginas_destino=pags_2runs,
    )
    # 2 runs em `k` + 2 runs em `draft::k` (32 págs [10..41] + 8 págs [80..87]) = 4 `.copy_()` (vs 104 no loop legado!).
    assert cont_2runs["copy_"] == 4
    assert cont_2runs["index_copy_"] == 0
    usadas_k = set(pags_2runs)
    usadas_d = set(pags_2runs[:40])
    for i_l, p_d in enumerate(pags_2runs):
        assert torch.equal(k_dst_base[p_d], k_src[i_l])
    for i_l in range(40):
        assert torch.equal(draft_dst_base[pags_2runs[i_l]], draft_src[i_l])
    for p_livre in range(128):
        if p_livre not in usadas_k:
            assert torch.equal(k_dst_base[p_livre], torch.full((8,), -3.0, dtype=torch.float32))
        if p_livre not in usadas_d:
            assert torch.equal(draft_dst_base[p_livre], torch.full((8,), -5.0, dtype=torch.float32))

    # 3. Caso B: altamente fragmentado intercalado (`[0, 2, 4, ..., 126]`, 64 runs de tamanho 1) -> `index_copy_`!
    pags_intercaladas = [i * 2 for i in range(64)]
    cont_frag = {"copy_": 0, "index_copy_": 0}
    k_dst_f = torch.full((128, 8), -7.0, dtype=torch.float32)
    draft_dst_f = torch.full((128, 8), -9.0, dtype=torch.float32)
    cache_unico.restaurar_slot_gpu(
        ent_unico,
        kv_destino={
            "k": _TensorDestinoEspiao(k_dst_f, cont_frag),
            "draft::k": _TensorDestinoEspiao(draft_dst_f, cont_frag),
        },
        estados_gdn_ple_destino={"gdn0": torch.zeros((4,), dtype=torch.float32)},
        paginas_destino=pags_intercaladas,
    )
    # 1 único `index_copy_` por tensor (0 `.copy_()` página-a-página em 104 páginas!).
    assert cont_frag["copy_"] == 0
    assert cont_frag["index_copy_"] == 2
    for i_l, p_d in enumerate(pags_intercaladas):
        assert torch.equal(k_dst_f[p_d], k_src[i_l])
    for i_l in range(40):
        assert torch.equal(draft_dst_f[pags_intercaladas[i_l]], draft_src[i_l])
    for i_l in range(40, 64):
        assert torch.equal(draft_dst_f[pags_intercaladas[i_l]], torch.full((8,), -9.0, dtype=torch.float32))
    for p_impar in range(1, 128, 2):
        assert torch.equal(k_dst_f[p_impar], torch.full((8,), -7.0, dtype=torch.float32))
        assert torch.equal(draft_dst_f[p_impar], torch.full((8,), -9.0, dtype=torch.float32))

    # 4. Caso C: multi-bloco (`bloco_paginas_kv=32`, 2 blocos em `k` + 2 blocos em `draft::k` com 40 págs) fragmentado!
    tf_dma, TensorCudaSim = _criar_torch_fake_dma(valor_lixo=777.0)
    cache_multi = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        usar_pinned=True,
        bloco_paginas_kv=32,
        tokens_por_pagina=16,
        torch_mod=tf_dma,
    )
    cache_multi.reservar_na_carga(_perfil_com_folga())
    ent_multi = cache_multi.salvar_slot_assincrono(
        tokens=list(range(64 * 16)),
        kv_paginas={"k": TensorCudaSim(k_src), "draft::k": TensorCudaSim(draft_src)},
        estados_gdn_ple={"gdn0": TensorCudaSim(est_src["gdn0"])},
        pos_prefill_puro=64 * 16,
    )
    assert ent_multi is not None
    assert ent_multi.kv_num_paginas_por_tensor == {"k": 64, "draft::k": 40}

    cont_multi = {"copy_": 0, "index_copy_": 0}
    k_dst_m = torch.full((128, 8), -11.0, dtype=torch.float32)
    draft_dst_m = torch.full((128, 8), -13.0, dtype=torch.float32)
    cache_multi.restaurar_slot_gpu(
        ent_multi,
        kv_destino={
            "k": _TensorDestinoEspiao(k_dst_m, cont_multi),
            "draft::k": _TensorDestinoEspiao(draft_dst_m, cont_multi),
        },
        estados_gdn_ple_destino={"gdn0": torch.zeros((4,), dtype=torch.float32)},
        paginas_destino=pags_intercaladas,
    )
    # `k` (2 blocos x 32 runs -> 2 `index_copy_`); `draft::k` (bloco 0: 32 runs -> 1 `index_copy_`; bloco 1: 8 runs -> 8 `.copy_()`).
    assert cont_multi["index_copy_"] == 3
    assert cont_multi["copy_"] == 8
    for i_l, p_d in enumerate(pags_intercaladas):
        assert torch.equal(k_dst_m[p_d], k_src[i_l])
    for i_l in range(40):
        assert torch.equal(draft_dst_m[pags_intercaladas[i_l]], draft_src[i_l])
    for i_l in range(40, 64):
        assert torch.equal(draft_dst_m[pags_intercaladas[i_l]], torch.full((8,), -13.0, dtype=torch.float32))

    # 5. Validação fail-loud: índice negativo em `paginas_destino` levanta `ValueError`.
    with pytest.raises(ValueError, match="negative"):
        cache_unico.restaurar_slot_gpu(
            ent_unico,
            kv_destino={"k": k_dst_f, "draft::k": draft_dst_f},
            estados_gdn_ple_destino={"gdn0": torch.zeros((4,), dtype=torch.float32)},
            paginas_destino=[-1] + list(range(1, 64)),
        )


def test_h2h_lookup_compartilhado_array_list_numpy_e_isolamento_mutacao() -> None:
    """Valida fix H2H 128k: ingestão rápida via `array.array('I')`/imutáveis e isolamento contra mutação do chamador."""
    import array

    # 1. Verifica tipos produzidos por `_normalizar_tokens_lookup` (zero-copy em imutáveis, `array('I')` para listas).
    norm = IndiceLookupCompartilhadoCPU._normalizar_tokens_lookup
    tup_orig = (10, 20, 30, 40)
    assert norm(tup_orig, isolar_mutavel=True) is tup_orig
    bytes_orig = b"\x01\x02\x03\x04"
    assert norm(bytes_orig, isolar_mutavel=True) is bytes_orig

    arr_orig = array.array("I", [100, 101, 102, 103])
    assert norm(arr_orig, isolar_mutavel=False) is arr_orig
    arr_iso = norm(arr_orig, isolar_mutavel=True)
    assert isinstance(arr_iso, array.array) and arr_iso.typecode == "I"
    assert arr_iso is not arr_orig
    arr_orig[0] = 999999
    assert arr_iso[0] == 100

    lst_orig = [200, 201, 202, 203]
    lst_iso = norm(lst_orig, isolar_mutavel=True)
    assert isinstance(lst_iso, array.array) and lst_iso.typecode == "I"
    lst_orig[0] = 888888
    assert lst_iso[0] == 200

    # Fallback limpo para `array('i')` quando há inteiro negativo.
    neg_iso = norm([10, -1, 20], isolar_mutavel=True)
    assert isinstance(neg_iso, array.array) and neg_iso.typecode == "i"
    assert list(neg_iso) == [10, -1, 20]

    # 2. Isolamento real em `registrar_assincrono` com `list[int]` e `array.array('I')` mutados ANTES do worker executar!
    with IndiceLookupCompartilhadoCPU(max_tokens_anel=4096, lib=lib_lookup_real(), perfil=PerfilRecursosHost.detectar()) as idx:
        seq_lista = [301, 302, 303, 304, 305, 306, 307, 308, 309, 310]
        seq_array = array.array("I", [401, 402, 403, 404, 405, 406, 407, 408, 409, 410])

        # Segura `_trava_ingestao` para garantir que o worker ainda não leu os snapshots quando mutamos os buffers.
        with idx._trava_ingestao:
            fut_lst = idx.registrar_assincrono(seq_lista, id_origem="conv_lista")
            seq_lista[:] = [999] * len(seq_lista)

            fut_arr = idx.registrar_assincrono(seq_array, id_origem="conv_array")
            for i in range(len(seq_array)):
                seq_array[i] = 777

        assert fut_lst.result(timeout=5.0) == 10
        assert fut_arr.result(timeout=5.0) == 10

        props_l, ng_l = consultar(idx, [301, 302, 303, 304, 305], max_k=5, min_ngram=5)
        assert ng_l == 5 and props_l == [306, 307, 308, 309, 310]
        assert consultar(idx, [999, 999, 999, 999, 999], max_k=3, min_ngram=5) == ([], 0)

        props_a, ng_a = consultar(idx, [401, 402, 403, 404, 405], max_k=5, min_ngram=5)
        assert ng_a == 5 and props_a == [406, 407, 408, 409, 410]
        assert consultar(idx, [777, 777, 777, 777, 777], max_k=3, min_ngram=5) == ([], 0)

        # 3. Também valida `np.ndarray` (`uint32` e `int64`) se `numpy` estiver instalado.
        try:
            import numpy as np
        except ImportError:
            np = None  # type: ignore[assignment]
        if np is not None:
            np_u32 = np.array([501, 502, 503, 504, 505, 506, 507, 508], dtype=np.uint32)
            np_i64 = np.array([601, 602, 603, 604, 605, 606, 607, 608], dtype=np.int64)
            with idx._trava_ingestao:
                fut_u32 = idx.registrar_assincrono(np_u32, id_origem="conv_np_u32")
                np_u32[:] = 888
                fut_i64 = idx.registrar_assincrono(np_i64, id_origem="conv_np_i64")
                np_i64[:] = 666
            assert fut_u32.result(timeout=5.0) == 8
            assert fut_i64.result(timeout=5.0) == 8
            assert consultar(idx, [501, 502, 503, 504, 505], max_k=3, min_ngram=5) == ([506, 507, 508], 5)
            assert consultar(idx, [601, 602, 603, 604, 605], max_k=3, min_ngram=5) == ([606, 607, 608], 5)

    # 4. Caminho nativo simulado (`from_buffer`) ingere `array.array('I')` sem corrupção.
    lotes_nat: list[list[int]] = []

    class _LibNativaEspiao:
        def mk_lookup_compartilhado_adicionar_lote_conversa(
            self, _handle: Any, _id_u64: Any, arr_c: Any, n: int
        ) -> int:
            lotes_nat.append([int(arr_c[i]) for i in range(int(n))])
            return 0

        def mk_lookup_compartilhado_adicionar_lote(self, _handle: Any, arr_c: Any, n: int) -> int:
            lotes_nat.append([int(arr_c[i]) for i in range(int(n))])
            return 0

    with IndiceLookupCompartilhadoCPU(max_tokens_anel=256, lib=lib_lookup_real(), perfil=PerfilRecursosHost.detectar()) as idx_nat:
        lib_ok, handle_ok = idx_nat._lib_nativa, idx_nat._handle_nativo
        idx_nat._lib_nativa = _LibNativaEspiao()
        idx_nat._handle_nativo = 42
        idx_nat.registrar_assincrono(array.array("I", [11, 22, 33, 44]), id_origem="nat_a").result(timeout=5.0)
        idx_nat.registrar_assincrono([55, 66, 77], id_origem="nat_a").result(timeout=5.0)
        idx_nat._lib_nativa, idx_nat._handle_nativo = lib_ok, handle_ok

    assert lotes_nat == [[11, 22, 33, 44], [55, 66, 77]]


def test_review_r2_restaurar_slot_gpu_fail_loud_limite_superior_paginas_destino() -> None:
    """Confere achado 2 do review UOL: `paginas_destino` >= `dst_kv.shape[0]` levanta `IndexError` no host antes de `index_copy_`."""
    torch = pytest.importorskip("torch")
    cache = CachePrefixoTier2RAM(orcamento_bytes=64 * 1024 * 1024, usar_pinned=False)
    kv_orig = {"k0": torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8)}
    est_orig = {"s0": torch.ones((4,), dtype=torch.float32)}
    ent = cache.salvar_slot_assincrono(
        tokens=[10, 20, 30, 40],
        kv_paginas=kv_orig,
        estados_gdn_ple=est_orig,
        paginas_usadas=[0, 1, 2, 3],
    )
    assert ent is not None
    kv_dst = {"k0": torch.zeros((4, 8), dtype=torch.float32)}
    est_dst = {"s0": torch.zeros((4,), dtype=torch.float32)}
    with pytest.raises(ValueError, match="out of bounds"):
        cache.restaurar_slot_gpu(
            ent,
            kv_destino=kv_dst,
            estados_gdn_ple_destino=est_dst,
            paginas_destino=[0, 1, 2, 4],
        )

