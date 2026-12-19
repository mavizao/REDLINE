"""Testes unitários em CPU da frente P2: alinhamento WY de checkpoints, Tier-2 sem busca dupla e A6 adaptativo.

Valida 100% em CPU (sem GPU/ROCm):
1. Alinhamento WY (`64`) de `cand_ckpt`, fronteiras antecipadas (`4096`, `8192`) e `MAX_CKPTS_MULTI_FLASH_PADRAO = 64`
   no Flash-Next (`redline/engine/flash_next_engine.py`).
2. Eliminação de busca dupla e misses espúrios no Tier 2 RAM (`redline/engine/host_resources.py`,
   `redline/engine/flash_next_engine.py` e `redline/engine/qwen4_engine.py`): `min_tokens`/`contar_miss` em
   `buscar_melhor_prefixo`, preservação de métricas em acertos HBM3 e reconsulta condicional apenas quando
   um plano pendente é invalidado.
3. Chunk de prefill preemptivo adaptativo A6 (`4096` com `ativos` não vazio vs `16384` ocioso),
   intercalação de passos de decode por chunk preemptivo (padrão `6`, adaptativo `[4..16]` com fração `0.45`,
   mais override explícito via `FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO`), rastreamento por chunk de
   `pos_prefill_puro` no Flash-Next e fatiamento preemptivo dinâmico no Qwen4.

@package tests
@llmdoc Suíte 100% CPU para regressão das 3 otimizações de cargas multi-turno reais no Flash-Next e Qwen4.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

from redline.engine import qwen4_engine as qwen4_mod
from redline.engine import flash_next_engine as flash_mod
from redline.engine import prefill as prefill_mod
from redline.engine.host_resources import CachePrefixoTier2RAM
from redline.engine.vision_tower import ConfigVisaoQwen


class _TorchCPUProxy:
    """Proxy leve sobre `torch` para testes 100% CPU com `cuda.synchronize` no-op e `cuda.is_available() == False`.

    @llmdoc Evita chamadas reais ao runtime HIP/CUDA sob `CUDA_VISIBLE_DEVICES=""` mantendo todos os ops CPU de `torch`.
    """

    def __init__(self, torch_real: Any) -> None:
        self._torch = torch_real
        self.cuda = SimpleNamespace(
            synchronize=lambda: None,
            is_available=lambda: False,
        )

    def __getattr__(self, nome: str) -> Any:
        return getattr(self._torch, nome)


def _criar_motor_flash_cpu(
    *,
    vagas: int = 2,
    total_paginas: int = 4096,
    orcamento_ram_mb: float = 64.0,
) -> flash_mod.MotorStandaloneMI300:
    """Cria instância mínima em CPU de `MotorStandaloneMI300` para testar cache, checkpoints e A6.

    @param vagas Quantidade de slots lógicos.
    @param total_paginas Capacidade do pool paginado QSA.
    @param orcamento_ram_mb Orçamento em MiB para `CachePrefixoTier2RAM`.
    @return Instância leve pronta para testes sem tocar GPU.
    @llmdoc Usa `MotorStandaloneMI300.__new__` com tensores sintéticos em CPU pura.
    """
    motor = flash_mod.MotorStandaloneMI300.__new__(flash_mod.MotorStandaloneMI300)
    motor.torch = _TorchCPUProxy(torch)
    motor.vagas = vagas
    motor.contexto_max = 131072
    motor._fechado = False
    motor._lib_lookup = None
    motor._lookup_compartilhado = None
    motor._cfg_visao = ConfigVisaoQwen()
    motor._torre_visual = None
    motor._prep_visao = None
    motor._total_prefix_hits = 0
    motor._total_requisicoes = 0
    motor._total_lookup_hits = 0
    motor._total_tokens_reaproveitados = 0
    motor._total_fork_h2h_hits = 0
    motor._total_tier2_restores = 0
    motor._total_passos_mtp = 0
    motor._total_tokens_aceitos_mtp = 0
    motor._em_curso_gpu = 0
    motor._buckets = (1, 2, 4)
    motor._passos_por_bucket = {1: 0, 2: 0, 4: 0}
    motor._passos_hipgraph_por_bucket = {1: 0, 2: 0, 4: 0}
    motor._passos_hipgraph_t8 = 0
    motor._flash_chunk_prefill = flash_mod.CHUNK_PREFILL_FLASH_PADRAO
    motor._flash_chunk_prefill_preemptivo = flash_mod.CHUNK_PREFILL_PREEMPTIVO_FLASH_PADRAO
    motor._flash_decode_passos_por_chunk_preemptivo = (
        flash_mod.DECODE_PASSOS_POR_CHUNK_PREEMPTIVO_FLASH_PADRAO
    )
    motor._flash_decode_passos_preemp_explicito = False
    motor._flash_a6_orcamento_decode_fracao = flash_mod.A6_ORCAMENTO_DECODE_FRACAO_FLASH_PADRAO
    motor._flash_a6_ema_decode_ms = flash_mod.A6_EMA_PASSO_DECODE_MS_INICIAL
    motor._max_ckpts_multi_flash = flash_mod.MAX_CKPTS_MULTI_FLASH_PADRAO
    motor._max_bytes_ckpts_multi_flash = flash_mod.MAX_BYTES_CKPTS_MULTI_FLASH_MB_PADRAO * 1024 * 1024
    motor._decode_ativo_durante_admissao = False
    motor._usar_dflash2 = False
    motor._dflash2_motor = None
    motor._gdn_replay_sujo_slots = set()
    motor._log = lambda _msg: None
    motor._materializar_estado_b1_se_pendente = lambda *_a, **_kw: None
    motor._garantir_gdn_comitado_slots = lambda *_a, **_kw: None
    motor._zerar_gdn_replay_slots = lambda *_a, **_kw: None
    motor._invalidar_dflash2_slot = lambda *_a, **_kw: None
    motor._reiniciar_histerese_dflash2_slot = lambda *_a, **_kw: None
    motor._alocador_qsa = flash_mod.AlocadorPaginasQSA(
        total_paginas_usuario=total_paginas,
        pagina_fallback=total_paginas,
        torch=torch,
    )
    motor._alocador_qsa.obter_paginas_gpu = lambda st: torch.tensor(st.paginas, dtype=torch.int64)  # type: ignore[method-assign]
    motor._estados_kv_gpu = {
        "model.layers.3.self_attn.k_cache": torch.zeros((total_paginas + 1, 16, 2, 4), dtype=torch.bfloat16),
        "model.layers.3.self_attn.v_cache": torch.zeros((total_paginas + 1, 16, 2, 4), dtype=torch.bfloat16),
    }
    est_gdn = torch.zeros((vagas, 4, 4), dtype=torch.float32)
    est_ple = torch.zeros((vagas, 9), dtype=torch.int64)
    motor._estados_slot_gpu = {
        "model.layers.0.linear_attn.replayssm.ckpt": est_gdn,
        "model.layers.1.ple.ple_ngram_state": est_ple,
    }
    motor.estados_zeraveis = [est_gdn, est_ple]
    motor.estados_gpu = {**motor._estados_kv_gpu, **motor._estados_slot_gpu}
    motor.pesos_gpu = {}
    motor.tabela_ple = SimpleNamespace(array_u8=None, ponteiro_device=0, total_bytes=1024**3)
    motor._lut_ple_bf16 = None
    motor._ple_mult_u64 = None
    motor._ple_sizes_i64 = None
    motor._ple_offs_i64 = None
    motor.eos_ids = {248044}
    motor.tokenizador = SimpleNamespace(decode=lambda ids, **_kw: "".join(f"t{i}" for i in ids))
    motor._slots = [
        flash_mod.EstadoSlotMI300(slot_id=i, bt_cpu=torch.zeros((total_paginas + 1,), dtype=torch.int32))
        for i in range(vagas)
    ]
    motor._cache_ram = (
        CachePrefixoTier2RAM(
            orcamento_bytes=int(orcamento_ram_mb * 1024 * 1024),
            torch_mod=torch,
            usar_pinned=False,
        )
        if orcamento_ram_mb > 0
        else None
    )
    return motor


def _criar_trabalho_flash(
    prompt_ids: list[int],
    *,
    id_req: str = "req_p2",
    max_tokens: int = 4,
    resetar_sempre: bool = False,
    digest_midia: bytes = b"",
    faixas_midias: tuple[tuple[int, int, bytes], ...] = (),
) -> flash_mod._TrabalhoDecodificacao:
    """Constroi um `_TrabalhoDecodificacao` sintético para testes CPU.

    @param prompt_ids Lista de IDs de tokens do prompt.
    @param id_req Identificador legível da requisição.
    @param max_tokens Máximo de tokens a gerar.
    @param resetar_sempre Se `True`, desativa reaproveitamento de prefixo.
    @param digest_midia Digest de mídias (`b""` em texto puro).
    @param faixas_midias Faixas `(ini, fim, registro)` de mídias.
    @return Instância `_TrabalhoDecodificacao`.
    @llmdoc Auxiliar para os testes unitários de checkpoints, Tier 2 e preempção A6.
    """
    return flash_mod._TrabalhoDecodificacao(
        id_req=id_req,
        prompt_ids=prompt_ids,
        max_tokens=max_tokens,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=resetar_sempre,
        digest_midia=digest_midia,
        faixas_midias=faixas_midias,
    )


def _criar_motor_qwen4_cpu(
    *,
    vagas: int = 2,
    total_paginas: int = 4096,
    orcamento_ram_mb: float = 64.0,
) -> qwen4_mod.MotorQwen4MI300:
    """Cria instância mínima em CPU de `MotorQwen4MI300` para validar Tier 2 e A6 preemptivo.

    @param vagas Quantidade de slots lógicos.
    @param total_paginas Capacidade do pool paginado QSA.
    @param orcamento_ram_mb Orçamento em MiB para `CachePrefixoTier2RAM`.
    @return Instância leve em CPU pura.
    @llmdoc Evita inicialização CUDA/ROCm ou leitura de pesos em disco.
    """
    motor = qwen4_mod.MotorQwen4MI300.__new__(qwen4_mod.MotorQwen4MI300)
    motor.torch = torch
    motor.vagas = vagas
    motor.contexto_max = 131072
    motor._encerrando = False
    motor._fechado = False
    motor._tem_mtp = False
    motor._usar_dflash2 = False
    motor._dflash2_motor = None
    motor._dflash2_mapa_camadas = {}
    motor._qwen4_chunk_prefill_preemptivo = qwen4_mod.CHUNK_PREFILL_PREEMPTIVO_QWEN4_PADRAO
    motor._log = lambda _msg: None
    motor._materializar_estado_b1_se_pendente = lambda *_a, **_kw: None
    motor._alocador_qsa = qwen4_mod.AlocadorPaginasQSAQwen4(total_paginas, torch)
    motor._slots = [qwen4_mod.EstadoSlotQwen4(slot_id=i) for i in range(vagas)]
    motor._cache_ram = CachePrefixoTier2RAM(
        orcamento_bytes=int(orcamento_ram_mb * 1024 * 1024),
        torch_mod=torch,
        usar_pinned=False,
    )
    return motor


# =================================================================================================
# Item 1: Alinhamento WY (`64`), fronteiras antecipadas (`4096`, `8192`) e `MAX_CKPTS = 64`
# =================================================================================================


def test_item1_cand_ckpt_alinhado_64_mantem_multickpt_ativo_em_100_porcento_dos_turnos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alinhar `cand_ckpt` a `CHUNK_GDN_WY` (64) garante `reaproveitados % 64 == 0` em 100% dos turnos."""
    monkeypatch.delenv("FLASH_MAX_CKPTS_PREFIXO", raising=False)
    motor = _criar_motor_flash_cpu(vagas=2)

    # Percorre comprimentos que cobrem todos os 4 restos módulo 64 de `((n - 24) // 16) * 16`.
    reap_atual = 0
    tamanhos_turnos = [1040, 2128, 4560, 9200, 17520, 34128]
    for tam in tamanhos_turnos:
        trab = _criar_trabalho_flash([10 + (i % 97) for i in range(tam)])
        pos_ckpt = motor._calcular_pos_ckpt_prompt_seguro(trab, reaproveitados=reap_atual)
        assert pos_ckpt is not None
        assert pos_ckpt % flash_mod.CHUNK_GDN_WY == 0
        assert pos_ckpt % flash_mod.PAGINA_QSA == 0
        assert reap_atual < pos_ckpt <= tam - 24

        # Com `reap_atual` vindo do turno anterior, `_calcular_posicoes_ckpt_multi_flash` nunca volta `[]` por desalinhamento!
        extras = motor._calcular_posicoes_ckpt_multi_flash(trab, reap_atual, pos_ckpt)
        if tam >= 4560:
            assert len(extras) >= 1
            assert all(p % flash_mod.CHUNK_GDN_WY == 0 for p in extras)
            assert pos_ckpt not in extras
        reap_atual = pos_ckpt

    # Mesmo com `reaproveitados` desalinhado (ex.: 1040 = 16 mod 64 após decode/fallback), captura novas
    # fronteiras `4k/8k/12k/16k` alinhadas à grade absoluta de 64 tokens (`CHUNK_GDN_WY`).
    trab_desalinhado = _criar_trabalho_flash([7] * 20000)
    extras_desal = motor._calcular_posicoes_ckpt_multi_flash(trab_desalinhado, 1040, 19968)
    assert extras_desal == [4096, 8192, 12288, 16384]
    assert all(p % flash_mod.CHUNK_GDN_WY == 0 for p in extras_desal)


def test_item1_fronteiras_cedo_4k_8k_respeitam_pos_ckpt_alvo_e_limite_64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida fronteiras antecipadas `(4096, 8192, 12288)`, deduplicação com `pos_ckpt_alvo` e padrão `64` com env override."""
    monkeypatch.delenv("FLASH_MAX_CKPTS_PREFIXO", raising=False)
    monkeypatch.delenv("FLASH_CKPT_CEDO_PREFILL_FRIO", raising=False)
    motor = _criar_motor_flash_cpu(vagas=1)

    assert flash_mod.MAX_CKPTS_MULTI_FLASH_PADRAO == 64
    assert motor._limite_ckpts_multi_flash() == 64

    # Prompts de 3k, 6k, 12k e 35k a partir de 0 (prefill frio > 16k inclui 4k/8k/12k por padrão para subagentes).
    assert motor._calcular_posicoes_ckpt_multi_flash(_criar_trabalho_flash([1] * 3000), 0, 2944) == []
    assert motor._calcular_posicoes_ckpt_multi_flash(_criar_trabalho_flash([1] * 6000), 0, 5952) == [4096]
    assert motor._calcular_posicoes_ckpt_multi_flash(_criar_trabalho_flash([1] * 12000), 0, 11968) == [4096, 8192]
    assert motor._calcular_posicoes_ckpt_multi_flash(_criar_trabalho_flash([1] * 35000), 0, 34944) == [
        4096,
        8192,
        12288,
        16384,
        32768,
    ]
    # Com `FLASH_CKPT_CEDO_PREFILL_FRIO=0`, prompts > 16k frios preservam chunks de 16k sem fatiar 4k/8k/12k.
    monkeypatch.setenv("FLASH_CKPT_CEDO_PREFILL_FRIO", "0")
    assert motor._calcular_posicoes_ckpt_multi_flash(_criar_trabalho_flash([1] * 35000), 0, 34944) == [
        16384,
        32768,
    ]
    monkeypatch.delenv("FLASH_CKPT_CEDO_PREFILL_FRIO", raising=False)

    # Respeita `pos_ckpt_alvo` (não duplica) e `reaproveitados` (somente estritamente maiores).
    assert motor._calcular_posicoes_ckpt_multi_flash(_criar_trabalho_flash([1] * 12000), 0, 4096) == [8192]
    assert motor._calcular_posicoes_ckpt_multi_flash(_criar_trabalho_flash([1] * 20000), 4096, 19968) == [
        8192,
        12288,
        16384,
    ]
    assert motor._calcular_posicoes_ckpt_multi_flash(_criar_trabalho_flash([1] * 20000), 8192, 19968) == [
        12288,
        16384,
    ]

    # Preserva override por variável de ambiente `FLASH_MAX_CKPTS_PREFIXO`.
    monkeypatch.setenv("FLASH_MAX_CKPTS_PREFIXO", "0")
    assert motor._limite_ckpts_multi_flash() == 0
    assert motor._calcular_posicoes_ckpt_multi_flash(_criar_trabalho_flash([1] * 35000), 0, 34944) == []

    monkeypatch.setenv("FLASH_MAX_CKPTS_PREFIXO", "96")
    assert motor._limite_ckpts_multi_flash() == 96


# =================================================================================================
# Item 2: Eliminação de busca dupla e misses espúrios no Tier 2 RAM
# =================================================================================================


def test_item2_buscar_melhor_prefixo_min_tokens_e_contar_miss() -> None:
    """`buscar_melhor_prefixo` filtra `min_tokens < tam < tam_prompt` e só contabiliza miss quando `contar_miss=True`."""
    cache = CachePrefixoTier2RAM(orcamento_bytes=32 * 1024 * 1024, torch_mod=torch, usar_pinned=False)
    toks_a = [100 + i for i in range(64)]
    toks_b = [200 + i for i in range(128)]
    kv_a = {"k": torch.ones((4, 16, 2, 2), dtype=torch.bfloat16)}
    kv_b = {"k": torch.ones((8, 16, 2, 2), dtype=torch.bfloat16)}
    est = {"g": torch.zeros((2, 2), dtype=torch.float32)}

    # Cache vazio com `contar_miss=False` -> não incrementa `_misses`.
    assert cache.buscar_melhor_prefixo(toks_a + [999], min_tokens=32, contar_miss=False) is None
    assert cache.metricas()["misses"] == 0

    assert cache.salvar_slot_assincrono(tokens=toks_a, kv_paginas=kv_a, estados_gdn_ple=est) is not None
    assert cache.salvar_slot_assincrono(tokens=toks_b, kv_paginas=kv_b, estados_gdn_ple=est) is not None

    # Prompt começa com `toks_a` (64), mas `min_tokens=64` exclui 64 e testa 128 (`toks_b`, que não bate).
    # Com `contar_miss=False`, retorna None com 0 hits e 0 misses!
    prompt_a_longo = toks_a + [777] * 100
    assert cache.buscar_melhor_prefixo(prompt_a_longo, min_tokens=64, contar_miss=False) is None
    m1 = cache.metricas()
    assert m1["hits"] == 0
    assert m1["misses"] == 0

    # `tam_prompt <= min_tokens + 1` curto-circuita sem contar miss quando `contar_miss=False`.
    assert cache.buscar_melhor_prefixo(toks_a + [1], min_tokens=64, contar_miss=False) is None
    assert cache.metricas()["misses"] == 0

    # Quando há entrada estritamente maior (`128 > 64`) que bate, retorna hit normalmente!
    ent_hit = cache.buscar_melhor_prefixo(toks_b + [888], min_tokens=64, contar_miss=False)
    assert ent_hit is not None
    assert len(ent_hit.tokens) == 128
    assert cache.metricas()["hits"] == 1
    assert cache.metricas()["misses"] == 0

    # Com `contar_miss=True` (padrão), miss real contabiliza exatamente 1 vez.
    assert cache.buscar_melhor_prefixo([999] * 200) is None
    assert cache.metricas()["misses"] == 1


def test_item2_hbm3_hit_nao_gera_miss_espurio_no_tier2_flash_e_qwen4() -> None:
    """Acerto HBM3 em Flash-Next e Qwen4 sonda Tier 2 com `min_tokens=melhor_hbm3, contar_miss=False` (0 misses)."""
    # 1. Flash-Next
    motor_f = _criar_motor_flash_cpu(vagas=2, total_paginas=512)
    st_f = motor_f._slots[0]
    pref_hbm = [10 + (i % 50) for i in range(640)]
    outro_ram = [500 + (i % 50) for i in range(800)]
    motor_f._alocador_qsa.garantir_paginas(st_f, 700, motor_f._slots, motor_f._resetar_estado_slot)
    st_f.tokens_em_cache = list(pref_hbm)
    st_f.h_alvo_ultimo = torch.ones((1, 16), dtype=torch.bfloat16)
    st_f.draft_pos_sinc = 640
    assert motor_f._cache_ram is not None
    assert motor_f._cache_ram.salvar_slot_assincrono(
        tokens=outro_ram,
        kv_paginas={"k": torch.ones((50, 16, 2, 4), dtype=torch.bfloat16)},
        estados_gdn_ple={"g": torch.zeros((4, 4), dtype=torch.float32)},
        h_alvo_ultimo=torch.ones((1, 16), dtype=torch.bfloat16),
    ) is not None

    sel_f = motor_f._selecionar_slot_livre(pref_hbm + [99] * 300, resetar_sempre=False)
    assert sel_f is not None
    assert sel_f[1] == 640
    assert motor_f._cache_ram.metricas()["misses"] == 0
    assert motor_f._cache_ram.metricas()["hits"] == 0

    # 2. Qwen4
    motor_q = _criar_motor_qwen4_cpu(vagas=2, total_paginas=512)
    st_q = motor_q._slots[0]
    st_q.estender_tokens_em_cache(pref_hbm)
    st_q.h_alvo_ultimo = torch.ones((1, 16), dtype=torch.bfloat16)
    st_q.draft_pos_sinc = 640
    assert motor_q._cache_ram.salvar_slot_assincrono(
        tokens=outro_ram,
        kv_paginas={"k": torch.ones((50, 16, 2, 4), dtype=torch.bfloat16)},
        estados_gdn_ple={"g": torch.zeros((4, 4), dtype=torch.float32)},
        h_alvo_ultimo=torch.ones((1, 16), dtype=torch.bfloat16),
    ) is not None

    sel_q = motor_q._selecionar_slot(pref_hbm + [99] * 300, resetar_sempre=False)
    assert sel_q is not None
    assert sel_q[1] == 640
    assert sel_q[2] is None
    assert motor_q._cache_ram.metricas()["misses"] == 0
    assert motor_q._cache_ram.metricas()["hits"] == 0


def test_item2_iniciar_prefill_flash_elimina_dupla_busca_em_cold_miss_e_reconsulta_se_invalidado(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold miss no Flash-Next consulta Tier 2 exatamente 1 vez; invalidação de plano pendente reconsulta fallback."""
    motor = _criar_motor_flash_cpu(vagas=2, total_paginas=512)
    assert motor._cache_ram is not None

    # Grava uma entrada no Tier 2 para que o cache não esteja vazio.
    pref_salvo = [30 + (i % 60) for i in range(640)]
    assert motor._cache_ram.salvar_slot_assincrono(
        tokens=pref_salvo,
        kv_paginas={
            "model.layers.3.self_attn.k_cache": torch.ones((40, 16, 2, 4), dtype=torch.bfloat16),
            "model.layers.3.self_attn.v_cache": torch.ones((40, 16, 2, 4), dtype=torch.bfloat16),
        },
        estados_gdn_ple={
            "model.layers.0.linear_attn.replayssm.ckpt": torch.zeros((4, 4), dtype=torch.float32),
            "model.layers.1.ple.ple_ngram_state": torch.zeros((9,), dtype=torch.int64),
        },
        h_alvo_ultimo=torch.ones((1, 16), dtype=torch.bfloat16),
    ) is not None

    chamadas_busca: list[tuple[int, bool]] = []
    orig_buscar = motor._cache_ram.buscar_melhor_prefixo

    def _espionar_buscar(prompt_ids: Any, min_tokens: int = 0, contar_miss: bool = True) -> Any:
        chamadas_busca.append((min_tokens, contar_miss))
        return orig_buscar(prompt_ids, min_tokens=min_tokens, contar_miss=contar_miss)

    monkeypatch.setattr(motor._cache_ram, "buscar_melhor_prefixo", _espionar_buscar)

    def _preparar_fake(_t: Any, **kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            pos_atual=kw["inicio_pos"],
            total_prompt=len(kw["prompt_ids"]),
            novos=len(kw["prompt_ids"]) - kw["inicio_pos"],
            chunk_tamanho=kw["chunk_tamanho"],
            concluido=False,
            ckpt_alvo=kw.get("pos_checkpoint"),
            posicoes_ckpt_extra=tuple(kw.get("posicoes_checkpoint_extra") or ()),
        )

    monkeypatch.setattr(flash_mod, "preparar_prefill_matricial", _preparar_fake)

    # 1. Cold miss puro: apenas 1 consulta em `_selecionar_slot_livre`, ZERO reconsulta em `_iniciar_prefill_trabalho`!
    trab_frio = _criar_trabalho_flash([900 + (i % 40) for i in range(800)], id_req="frio")
    pre_frio, _ = motor._iniciar_prefill_trabalho(trab_frio)
    assert pre_frio is not None
    assert pre_frio.reaproveitados == 0
    assert len(chamadas_busca) == 1
    assert chamadas_busca[0] == (0, True)
    assert motor._cache_ram.metricas()["misses"] == 1
    pre_frio.estado.ocupado = False

    # 2. Plano pendente (`ckpt_pos_pendente`) invalidado mid-setup -> DEVE reconsultar Tier 2 e recuperar `pref_salvo`!
    chamadas_busca.clear()
    st0 = motor._slots[0]
    st0.ocupado = False
    st0.ckpts_prefixo = {}

    def _sel_com_ckpt_invalido(*_a: Any, **_kw: Any) -> tuple[flash_mod.EstadoSlotMI300, int, bool]:
        st0.ocupado = True
        st0.ckpt_pos_pendente = 768  # Não existe mais em `st0.ckpts_prefixo` -> invalidado mid-setup!
        return st0, 768, False

    monkeypatch.setattr(motor, "_selecionar_slot_livre", _sel_com_ckpt_invalido)
    trab_rec = _criar_trabalho_flash(pref_salvo + [444] * 128, id_req="rec_tier2")
    pre_rec, _ = motor._iniciar_prefill_trabalho(trab_rec)
    assert pre_rec is not None
    assert pre_rec.reaproveitados == 640
    assert len(chamadas_busca) == 1
    assert motor._total_tier2_restores == 1


# =================================================================================================
# Item 3: Chunk preemptivo adaptativo A6 + rastreio por chunk `pos_prefill_puro` + Qwen4
# =================================================================================================


def test_item3_parsers_fail_loud_preempcao_a6(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida defaults e rejeições fail-loud dos parsers A6 do Flash-Next e Qwen4."""
    monkeypatch.delenv("FLASH_CHUNK_PREFILL_PREEMPTIVO", raising=False)
    monkeypatch.delenv("FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO", raising=False)
    monkeypatch.delenv("QWEN4_CHUNK_PREFILL_PREEMPTIVO", raising=False)

    assert flash_mod._interpretar_flash_chunk_prefill_preemptivo() == 4096
    assert flash_mod._interpretar_flash_decode_passos_por_chunk_preemptivo() == 6
    assert qwen4_mod._interpretar_qwen4_chunk_prefill_preemptivo() == 4096

    assert flash_mod._interpretar_flash_chunk_prefill_preemptivo("2048") == 2048
    assert flash_mod._interpretar_flash_decode_passos_por_chunk_preemptivo("3") == 3
    assert qwen4_mod._interpretar_qwen4_chunk_prefill_preemptivo("8192") == 8192

    for invalido in (True, False, "abc", "0", "32", "100", "-64"):
        with pytest.raises(ValueError):
            flash_mod._interpretar_flash_chunk_prefill_preemptivo(invalido)
        with pytest.raises(ValueError):
            qwen4_mod._interpretar_qwen4_chunk_prefill_preemptivo(invalido)

    for invalido_p in (True, False, "abc", "0", "-1"):
        with pytest.raises(ValueError):
            flash_mod._interpretar_flash_decode_passos_por_chunk_preemptivo(invalido_p)


def test_item3_flash_chunk_adaptativo_e_rastreio_por_chunk_pos_prefill_puro(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida clamp 4096 vs 16384 e rastreio por chunk de `pos_prefill_puro` no Flash-Next (zero ULP mismatch)."""
    monkeypatch.setenv("FLASH_MAX_CKPTS_PREFIXO", "0")
    motor = _criar_motor_flash_cpu(vagas=2, total_paginas=4096)

    chunks_executados: list[tuple[int, int, int]] = []

    def _preparar_fake(_t: Any, **kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            pos_atual=kw["inicio_pos"],
            total_prompt=len(kw["prompt_ids"]),
            novos=len(kw["prompt_ids"]) - kw["inicio_pos"],
            chunk_tamanho=kw["chunk_tamanho"],
            concluido=False,
            ckpt_alvo=kw.get("pos_checkpoint"),
            posicoes_ckpt_extra=tuple(kw.get("posicoes_checkpoint_extra") or ()),
            callback_checkpoint=kw.get("callback_checkpoint"),
            callback_checkpoint_extra=kw.get("callback_checkpoint_extra"),
        )

    def _um_chunk_fake(ctx: Any) -> bool:
        pos0 = ctx.pos_atual
        pos1 = min(ctx.total_prompt, pos0 + ctx.chunk_tamanho)
        if ctx.ckpt_alvo is not None and pos0 < ctx.ckpt_alvo < pos1:
            pos1 = ctx.ckpt_alvo
        for p_ext in ctx.posicoes_ckpt_extra:
            if pos0 < p_ext < pos1:
                pos1 = p_ext
                break
        chunks_executados.append((pos0, pos1, ctx.chunk_tamanho))
        if ctx.ckpt_alvo is not None and pos1 == ctx.ckpt_alvo and ctx.callback_checkpoint is not None:
            ctx.callback_checkpoint(pos1, torch.ones((1, 16), dtype=torch.bfloat16))
        ctx.pos_atual = pos1
        if pos1 >= ctx.total_prompt:
            ctx.concluido = True
            return False
        return True

    def _fin_fake(ctx: Any) -> dict[str, Any]:
        return {
            "greedy_token": 7,
            "draft_tokens": [1, 2, 3],
            "h_alvo_ultimo": torch.ones((1, 16), dtype=torch.bfloat16),
            "logits_ultimo": torch.zeros((1, 32), dtype=torch.float32),
        }

    monkeypatch.setattr(flash_mod, "preparar_prefill_matricial", _preparar_fake)
    monkeypatch.setattr(flash_mod, "executar_um_chunk_prefill_matricial", _um_chunk_fake)
    monkeypatch.setattr(flash_mod, "finalizar_prefill_matricial", _fin_fake)
    monkeypatch.setattr(motor.torch.cuda, "synchronize", lambda: None)

    # Caso A: 100% ocioso (`modo_preemptivo=False`) em 35.000 tokens -> chunks `[0, 16384)`, `[16384, 32768)`,
    # `[32768, 34944)`, `[34944, 35000)` -> `pos_prefill_puro == 32768`!
    trab_a = _criar_trabalho_flash([11] * 35000, id_req="ocioso_35k")
    pre_a, _ = motor._iniciar_prefill_trabalho(trab_a)
    assert pre_a is not None
    chunks_executados.clear()
    while True:
        pre_a.modo_preemptivo = False
        if not motor._executar_um_chunk_prefill_trabalho(pre_a):
            break
    assert chunks_executados == [
        (0, 16384, 16384),
        (16384, 32768, 16384),
        (32768, 34944, 16384),
        (34944, 35000, 16384),
    ]
    res_a = motor._finalizar_prefill_trabalho(pre_a)
    assert res_a["_pos_prefill_puro_rastreado"] == 32768
    motor._concluir_admissao_trabalho(
        trab_a, pre_a.estado, pre_a.reaproveitados, res_a, ckpt_salvo_no_prefill=pre_a.ckpt_salvo_flag[0]
    )
    assert pre_a.estado.pos_prefill_puro == 32768
    assert pre_a.estado.ckpt_prompt_pos_prefill_puro == 32768
    pre_a.estado.ocupado = False

    # Caso B: chunk 1 ocioso `[0, 16384)`, chunk 2 preemptivo `[16384, 20480)` (4096), depois volta ocioso!
    # `pos_prefill_puro` DEVE travar em `16384` (nunca avançar para 32768 com chunk 4096 no meio!).
    trab_b = _criar_trabalho_flash([22] * 35000, id_req="misto_35k")
    pre_b, _ = motor._iniciar_prefill_trabalho(trab_b)
    assert pre_b is not None
    chunks_executados.clear()

    pre_b.modo_preemptivo = False
    assert motor._executar_um_chunk_prefill_trabalho(pre_b) is True
    assert pre_b.pos_prefill_puro_atual == 16384

    pre_b.modo_preemptivo = True
    assert motor._executar_um_chunk_prefill_trabalho(pre_b) is True
    assert chunks_executados[-1] == (16384, 20480, 4096)
    assert pre_b.pos_prefill_puro_atual == 16384
    assert pre_b.prefill_puro_ativo is False

    # Mesmo voltando ao modo ocioso (`16384`), `pos_prefill_puro` permanece travado em `16384`!
    while True:
        pre_b.modo_preemptivo = False
        if not motor._executar_um_chunk_prefill_trabalho(pre_b):
            break
    assert chunks_executados[2] == (20480, 34944, 16384)
    res_b = motor._finalizar_prefill_trabalho(pre_b)
    assert res_b["_pos_prefill_puro_rastreado"] == 16384
    motor._concluir_admissao_trabalho(
        trab_b, pre_b.estado, pre_b.reaproveitados, res_b, ckpt_salvo_no_prefill=pre_b.ckpt_salvo_flag[0]
    )
    assert pre_b.estado.pos_prefill_puro == 16384
    assert pre_b.estado.ckpt_prompt_pos_prefill_puro == 16384


def test_item3_escalonador_flash_intercala_2_passos_decode_por_chunk_preemptivo() -> None:
    """Com `_flash_decode_passos_por_chunk_preemptivo = 2`, o escalonador intercala 2 decodes por chunk preemptivo."""
    motor = _criar_motor_flash_cpu(vagas=4, total_paginas=128)
    motor._lotes_t8 = {}
    motor._trava_gpu = threading.Lock()
    motor._trava_escalonador = threading.Lock()
    motor._cond_escalonador = threading.Condition(motor._trava_escalonador)
    motor._fila_pendentes = deque()
    motor._lookup_adicionar = lambda *_a, **_kw: None  # type: ignore[method-assign]
    motor._acumular_lookup_compartilhado_trabalho = lambda *_a, **_kw: None  # type: ignore[method-assign]
    motor._selecionar_drafts_com_lookup = lambda _st, _tok, drafts: list(drafts)  # type: ignore[method-assign]
    motor._flash_decode_passos_por_chunk_preemptivo = 2
    motor._flash_decode_passos_preemp_explicito = True

    linha_tempo: list[str] = []
    modos_vistos: list[tuple[str, bool]] = []
    ev_ativo_entrou = threading.Event()
    ev_novo_na_fila = threading.Event()

    def _iniciar_stub(trab: flash_mod._TrabalhoDecodificacao) -> tuple[flash_mod._PrefillEmCursoMI300 | None, bool]:
        st = next(s for s in motor._slots if not s.ocupado)
        st.ocupado = True
        trab.estado = st
        trab.t_inicio = time.monotonic()
        total_chunks = 1 if trab.id_req == "ativo" else 3
        ctx_fake = SimpleNamespace(
            idx=0,
            total=total_chunks,
            partes_x_final=[],
            estados_gdn_S={},
            hists_gdn_conv={},
            hist_ple_conv=None,
            inputs_embeds=None,
            pos_mrope_t=None,
        )
        return (
            flash_mod._PrefillEmCursoMI300(
                trab=trab, estado=st, reaproveitados=0, ctx_prefill=ctx_fake  # type: ignore[arg-type]
            ),
            False,
        )

    def _chunk_stub(pre: flash_mod._PrefillEmCursoMI300) -> bool:
        ctx_f = pre.ctx_prefill
        ctx_f.idx += 1
        modos_vistos.append((pre.trab.id_req, bool(pre.modo_preemptivo)))
        if pre.trab.id_req == "novo":
            linha_tempo.append(f"chunk{ctx_f.idx}")
        return ctx_f.idx < ctx_f.total

    def _fin_stub(_pre: flash_mod._PrefillEmCursoMI300) -> dict[str, Any]:
        return {"greedy_token": 7, "draft_tokens": [1, 2, 3], "h_alvo_ultimo": None, "logits_ultimo": None}

    def _decode_stub(trabs: list[flash_mod._TrabalhoDecodificacao]) -> None:
        ids = [tr.id_req for tr in trabs]
        if "ativo" in ids and not ev_ativo_entrou.is_set():
            ev_ativo_entrou.set()
            assert ev_novo_na_fila.wait(timeout=3.0)
        if ev_novo_na_fila.is_set():
            linha_tempo.append("decode")
        for tr in trabs:
            tr.passos_mtp += 1
            tr.tokens_mtp += 1
            tr.gerados.append(7)
            if len(tr.gerados) >= tr.max_tokens:
                tr.tok_atual = -1

    motor._iniciar_prefill_trabalho = _iniciar_stub  # type: ignore[method-assign]
    motor._executar_um_chunk_prefill_trabalho = _chunk_stub  # type: ignore[method-assign]
    motor._finalizar_prefill_trabalho = _fin_stub  # type: ignore[method-assign]
    motor._executar_passo_lote_mtp3 = _decode_stub  # type: ignore[method-assign]

    th = threading.Thread(target=motor._laco_escalonador_gpu, daemon=True)
    th.start()
    try:
        t_ativo = _criar_trabalho_flash([1, 2, 3, 4], id_req="ativo", max_tokens=8)
        motor._enfileirar_trabalho(t_ativo)
        assert ev_ativo_entrou.wait(timeout=3.0)

        t_novo = _criar_trabalho_flash([5, 6, 7, 8], id_req="novo", max_tokens=2)
        motor._enfileirar_trabalho(t_novo)
        ev_novo_na_fila.set()

        for tr in (t_novo, t_ativo):
            evts = []
            while True:
                ev = tr.fila_saida.get(timeout=3.0)
                if ev is None:
                    break
                evts.append(ev)
            assert any(e.get("tipo") == "fim" for e in evts)

        idx_c1 = linha_tempo.index("chunk1")
        assert linha_tempo[idx_c1 : idx_c1 + 8] == [
            "chunk1",
            "decode",
            "decode",
            "chunk2",
            "decode",
            "decode",
            "chunk3",
            "decode",
        ]
        assert ("ativo", False) in modos_vistos
        assert [m for rid, m in modos_vistos if rid == "novo"] == [True, True, True]
    finally:
        with motor._cond_escalonador:
            motor._fechado = True
            motor._cond_escalonador.notify_all()
        th.join(timeout=3.0)
        assert not th.is_alive()


def test_item3_qwen4_fatiamento_preemptivo_dinamico_4096_vs_16384(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida no Qwen4 o fatiamento dinâmico `4096` com `modo_preemptivo=True` vs `16384` ocioso e `pos_prefill_puro`."""
    motor = _criar_motor_qwen4_cpu(vagas=2, total_paginas=4096)
    motor._qwen4_chunk_prefill_preemptivo = 4096

    # Pesos mínimos e stubs O(1) para exercitar o controle real de `_executar_um_chunk_prefill_slot`.
    embed_w = torch.zeros((64, 4), dtype=torch.bfloat16)
    pesos_stub: dict[str, Any] = {"model.embed_tokens.weight": embed_w}
    w_dummy = torch.ones((4,), dtype=torch.bfloat16)
    for c in range(qwen4_mod.NUM_CAMADAS_QWEN4):
        for blk in ("attn_hyper_connection", "mlp_hyper_connection"):
            p = f"model.layers.{c}.{blk}"
            pesos_stub[f"{p}.hc_norm.weight"] = w_dummy
            pesos_stub[f"{p}.input_mix_weight_down.weight"] = w_dummy
            pesos_stub[f"{p}.input_mix_weight_up.weight"] = w_dummy
            pesos_stub[f"{p}.block_inject_weight.weight"] = w_dummy
    pesos_stub["model.hyper_connection_mixer.hc_norm.weight"] = w_dummy
    pesos_stub["model.hyper_connection_mixer.input_mix_weight_down.weight"] = w_dummy
    pesos_stub["model.hyper_connection_mixer.input_mix_weight_up.weight"] = w_dummy
    motor.pesos_gpu = pesos_stub
    motor._cos_cache = torch.zeros((1, 4), dtype=torch.bfloat16)

    faixas_rodadas: list[tuple[int, int]] = []
    ckpts_multi_salvos: list[tuple[int, int]] = []

    def _copiar_ids_stub(ids: list[int], _dev: Any) -> torch.Tensor:
        faixas_rodadas.append((len(ids), ids[0] if ids else -1))
        return torch.zeros((len(ids),), dtype=torch.long)

    def _ple_stub(x: torch.Tensor, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return x, torch.zeros((x.shape[1], 9), dtype=torch.bfloat16)

    def _hc_mix_stub(x: torch.Tensor, *_a: Any, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return x, x

    def _hc_inj_norm_stub(x: torch.Tensor, *_a: Any, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return x, x

    def _hc_inj_stub(x: torch.Tensor, *_a: Any, **_kw: Any) -> torch.Tensor:
        return x

    def _qsa_stub(mixed: torch.Tensor, **_kw: Any) -> torch.Tensor:
        return mixed

    def _gdn_stub(mixed: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, Any, Any, None]:
        return mixed, kw["estado_S"], kw["hist_conv"], None

    def _moe_stub(mixed: torch.Tensor, **_kw: Any) -> torch.Tensor:
        return mixed

    def _ckpt_multi_stub(
        _st: Any, _ids: Any, pos: int, *_a: Any, pos_prefill_puro: int = 0, **_kw: Any
    ) -> None:
        ckpts_multi_salvos.append((pos, pos_prefill_puro))

    monkeypatch.setattr(motor, "_copiar_ids_prefill_gpu", _copiar_ids_stub)
    monkeypatch.setattr(motor, "_aplicar_ple_camada1_q4", _ple_stub)
    monkeypatch.setattr(motor, "_hc_misturar_q4", _hc_mix_stub)
    monkeypatch.setattr(motor, "_hc_injetar_e_norm_q4", _hc_inj_norm_stub)
    monkeypatch.setattr(motor, "_hc_injetar_q4", _hc_inj_stub)
    monkeypatch.setattr(motor, "_aplicar_bloco_qsa_q4", _qsa_stub)
    monkeypatch.setattr(motor, "_aplicar_bloco_gdn_q4", _gdn_stub)
    monkeypatch.setattr(motor, "_aplicar_bloco_moe_q4", _moe_stub)
    monkeypatch.setattr(motor, "_capturar_ckpt_multi_slot", _ckpt_multi_stub)
    monkeypatch.setattr(qwen4_mod, "HC_LARGURA_QWEN4", 4 * qwen4_mod.HC_RAMOS)

    prompt_32k = [i % 64 for i in range(32768)]
    ctx = qwen4_mod._PrefillEmCursoQwen4(
        estado=motor._slots[0],
        prompt_ids=prompt_32k,
        inicio_pos=0,
        limites_chunks=[(0, 16384), (16384, 32768)],
        pos_ckpt_alvo=None,
        paginas_gpu=torch.zeros((2048,), dtype=torch.int64),
        hist_ple_conv=torch.zeros((16, 9), dtype=torch.bfloat16),
        estados_gdn_S={c: torch.zeros((1,), dtype=torch.float32) for c in qwen4_mod.CAMADAS_GDN_QWEN4},
        hists_gdn_conv={c: torch.zeros((1,), dtype=torch.bfloat16) for c in qwen4_mod.CAMADAS_GDN_QWEN4},
        prefill_puro_ativo=True,
        pos_prefill_puro_atual=0,
        posicoes_ckpt_multi={16384},
        modo_preemptivo=True,
    )

    # Primeiros 2 sub-chunks em modo preemptivo: [0, 4096) e [4096, 8192) avançam na grade canônica c4096.
    assert motor._executar_um_chunk_prefill_slot(ctx) is True
    assert ctx.pos_atual_chunk == 4096
    assert ctx.idx_chunk == 0
    assert ctx.pos_prefill_puro_atual == 4096
    assert ctx.tag_prefill_puro_atual == qwen4_mod.TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096
    assert ctx.prefill_puro_ativo is True

    assert motor._executar_um_chunk_prefill_slot(ctx) is True
    assert ctx.pos_atual_chunk == 8192
    assert ctx.idx_chunk == 0
    assert ctx.pos_prefill_puro_atual == 8192
    assert ctx.prefill_puro_ativo is True

    # `ativos` ficou vazio -> volta para `modo_preemptivo=False`: [8192, 16384) tem L=8192 (não canônico)
    # logo trava `pos_prefill_puro` exatamente em `8192` sem misturar com a grade c4096!
    ctx.modo_preemptivo = False
    assert motor._executar_um_chunk_prefill_slot(ctx) is True
    assert ctx.pos_atual_chunk == 16384
    assert ctx.idx_chunk == 1
    assert ctx.prefill_puro_ativo is False
    assert ckpts_multi_salvos == [(16384, 8192)]

    assert motor._executar_um_chunk_prefill_slot(ctx) is False
    assert ctx.pos_atual_chunk == 32768
    assert ctx.idx_chunk == 2
    assert ctx.pos_prefill_puro_atual == 8192
    assert [tam for tam, _ in faixas_rodadas] == [4096, 4096, 8192, 16384]
