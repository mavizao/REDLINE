"""Testes unitários 100% CPU das 5 correções de cache de prefixo e preempção A6 do Flash-Next.

Cobre integralmente em CPU (zero GPU / zero `.hip`):
(a) Fronteiras precoces `(4096, 8192, 12288)` também em prefill frio `> 16k` (`FLASH_CKPT_CEDO_PREFILL_FRIO=1`
    padrão), acabando com `reuso = 0` em subagentes `17k-22k`, com compatibilidade com `prefill_mi300.py` e
    opt-out via `FLASH_CKPT_CEDO_PREFILL_FRIO=0`.
(b) Herança de `ckpts_prefixo` no Fork H2H (incluindo `plano.ckpt` e prefixos `<= pos_tokens`, sem aliasing
    mutável em `tokens` nem em `ckpt_prompt_estados`, `em_uso_fork=0` e respeito ao LRU global) e registro
    do checkpoint restaurado pós-Restore Tier-2 RAM (ambos os caminhos, sem aliasing com buffers do Tier-2),
    habilitando Fork H2H CoW 0-byte imediato em cascata.
(c) Deduplicação KV no Tier-2 RAM compatível com preempção A6 (`4096`, tag `c4096`), com fronteiras precoces
    (`4096 x 4 -> 16384`, tag `c4096_c16384`) e deduplicação intra-slot bit-idêntica (`tag_intra_slot`) no
    `_resetar_estado_slot` entre `ckpt_prompt` e todos os seus `ckpts_multi`, mantendo isolamento estrito
    contra mistura de grades (0-ULP).
(d) Alinhamento WY-64 (`CHUNK_GDN_WY`) em mídia tardia (`pos_apos` e `pos_antes`) em
    `_calcular_pos_ckpt_prompt_seguro`, recuando para `PAGINA_QSA` (`16`) apenas quando nenhum múltiplo de 64
    couber, preservando `reaproveitados % 64 == 0` e `ckpts_multi` ativos no turno seguinte.
(e) Preempção A6 adaptativa: padrão elevado para `6` passos, orçamento adaptativo `0.45 * dt_chunk_ms` limitado
    a `[4, 16]` via `FLASH_A6_ORCAMENTO_DECODE_FRACAO`, preservação de override explícito via
    `FLASH_DECODE_PASSOS_POR_CHUNK_PREEMPTIVO`, e `_overlap_autorizado_passo = True` nos passos intermediários
    da rajada de decode entre chunks de prefill (desligando no último passo para dreno limpo sem stall).

@package tests
@llmdoc Suíte de regressão 100% CPU das 5 correções de cache de prefixo e preempção A6 no Flash-Next.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from redline.engine import flash_next_engine as flash_mod
from redline.engine import prefill as prefill_mod
from redline.engine.host_resources import CachePrefixoTier2RAM
from redline.engine.vision_tower import ConfigVisaoQwen, MidiaProcessada, hash_midias_blake2b
from redline.engine.gpu_arch import placa_ativa
from motor_simulado import motor_vazio


class _ProxyTorchCPU:
    """Proxy leve sobre `torch` com `cuda.synchronize` no-op e `cuda.is_available() == False` para testes CPU.

    @llmdoc Isola chamadas `torch.cuda` em testes unitários sem exigir dispositivo ROCm/CUDA.
    """

    def __init__(self, torch_real: Any) -> None:
        self._torch = torch_real
        self.cuda = SimpleNamespace(
            synchronize=lambda: None,
            is_available=lambda: False,
        )

    def __getattr__(self, nome: str) -> Any:
        return getattr(self._torch, nome)


def _criar_motor_cpu(
    *,
    vagas: int = 3,
    total_paginas: int = 4096,
    orcamento_ram_mb: float = 128.0,
    bloco_paginas_kv: int = 64,
) -> flash_mod.MotorStandaloneMI300:
    """Instancia `MotorStandaloneMI300` leve 100% CPU com alocador QSA, pools GDN/PLE e Tier-2 RAM real.

    @param vagas Quantidade de slots lógicos no motor sintético.
    @param total_paginas Capacidade de páginas físicas do pool QSA.
    @param orcamento_ram_mb Orçamento em MiB para `CachePrefixoTier2RAM` (`0` desabilita).
    @param bloco_paginas_kv Tamanho do bloco deduplicável em páginas KV (`64` = 1024 tokens no Flash-Next).
    @return Instância pronta para exercitar os 5 fixes sem tocar GPU.
    @llmdoc Usa `MotorStandaloneMI300.__new__` para inicialização determinística em milissegundos.
    """
    m = motor_vazio(flash_mod.MotorStandaloneMI300)
    m.torch = _ProxyTorchCPU(torch)
    m.vagas = vagas
    m.contexto_max = 131072
    m._fechado = False
    m._lib_lookup = None
    m._lookup_compartilhado = None
    m._cfg_visao = ConfigVisaoQwen()
    m._torre_visual = None
    m._prep_visao = None
    m._total_prefix_hits = 0
    m._total_requisicoes = 0
    m._total_lookup_hits = 0
    m._total_tokens_reaproveitados = 0
    m._total_fork_h2h_hits = 0
    m._total_tier2_restores = 0
    m._total_passos_mtp = 0
    m._total_tokens_aceitos_mtp = 0
    m._em_curso_gpu = 0
    m._buckets = (1, 2, 4)
    m._passos_por_bucket = {1: 0, 2: 0, 4: 0}
    m._passos_hipgraph_por_bucket = {1: 0, 2: 0, 4: 0}
    m._passos_hipgraph_t8 = 0
    m._flash_chunk_prefill = flash_mod.CHUNK_PREFILL_FLASH_PADRAO
    m._flash_chunk_prefill_preemptivo = flash_mod.CHUNK_PREFILL_PREEMPTIVO_FLASH_PADRAO
    m._flash_decode_passos_por_chunk_preemptivo = flash_mod.DECODE_PASSOS_POR_CHUNK_PREEMPTIVO_FLASH_PADRAO
    m._flash_decode_passos_preemp_explicito = False
    m._flash_a6_orcamento_decode_fracao = flash_mod.A6_ORCAMENTO_DECODE_FRACAO_FLASH_PADRAO
    m._flash_a6_ema_decode_ms = placa_ativa().LIMITES.flash_passo_decode_inicial_ms
    m._flash_ckpt_cedo_prefill_frio = True
    m._seq_despejo_tier2 = 0
    m._max_ckpts_multi_flash = flash_mod.MAX_CKPTS_MULTI_FLASH_PADRAO
    m._usar_dflash2 = False
    m._dflash2_motor = None
    m._gdn_replay_sujo_slots = set()
    m._log = lambda _msg: None
    m._materializar_estado_b1_se_pendente = lambda *_a, **_kw: None
    m._garantir_gdn_comitado_slots = lambda *_a, **_kw: None
    m._zerar_gdn_replay_slots = lambda *_a, **_kw: None
    m._invalidar_dflash2_slot = lambda *_a, **_kw: None
    m._reiniciar_histerese_dflash2_slot = lambda *_a, **_kw: None
    m._alocador_qsa = flash_mod.AlocadorPaginasQSA(
        total_paginas_usuario=total_paginas,
        pagina_fallback=total_paginas,
        torch=torch,
    )
    m._alocador_qsa.obter_paginas_gpu = lambda st: torch.tensor(st.paginas, dtype=torch.int64)  # type: ignore[method-assign]
    m._estados_kv_gpu = {
        "model.layers.3.self_attn.k_cache": torch.zeros((total_paginas + 1, 16, 1, 2), dtype=torch.bfloat16),
        "model.layers.3.self_attn.v_cache": torch.zeros((total_paginas + 1, 16, 1, 2), dtype=torch.bfloat16),
    }
    est_gdn = torch.zeros((vagas, 4, 4), dtype=torch.float32)
    est_ple = torch.zeros((vagas, 9), dtype=torch.int64)
    m._estados_slot_gpu = {
        "model.layers.0.linear_attn.replayssm.ckpt": est_gdn,
        "model.layers.1.ple.ple_ngram_state": est_ple,
    }
    m.estados_zeraveis = [est_gdn, est_ple]
    m.estados_gpu = {**m._estados_kv_gpu, **m._estados_slot_gpu}
    m.pesos_gpu = {}
    m.eos_ids = {248044}
    m.tokenizador = SimpleNamespace(decode=lambda ids, **_kw: "".join(f"t{i}" for i in ids))
    m._slots = [
        flash_mod.EstadoSlotMI300(slot_id=i, bt_cpu=torch.zeros((total_paginas + 1,), dtype=torch.int32))
        for i in range(vagas)
    ]
    m._cache_ram = (
        CachePrefixoTier2RAM(
            orcamento_bytes=int(orcamento_ram_mb * 1024 * 1024),
            torch_mod=torch,
            usar_pinned=False,
            bloco_paginas_kv=bloco_paginas_kv,
        )
        if orcamento_ram_mb > 0
        else None
    )
    return m


def _criar_trabalho(
    prompt_ids: list[int],
    *,
    id_req: str = "req_fix",
    max_tokens: int = 4,
    resetar_sempre: bool = False,
    digest_midia: bytes = b"",
    faixas_midias: tuple[tuple[int, int, bytes], ...] = (),
) -> flash_mod._TrabalhoDecodificacao:
    """Constroi um `_TrabalhoDecodificacao` sintético para testes CPU.

    @param prompt_ids Sequência de IDs de tokens de entrada.
    @param id_req Identificador legível da requisição.
    @param max_tokens Máximo de tokens novos.
    @param resetar_sempre Quando `True`, desativa cache de prefixo.
    @param digest_midia Digest BLAKE2b das mídias (`b""` em texto puro).
    @param faixas_midias Tupla de faixas `(pos_ini, pos_fim, registro_blake2b)`.
    @return Instância `_TrabalhoDecodificacao`.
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


def _midia_sintetica(tag: bytes, n_tokens: int) -> MidiaProcessada:
    """Cria `MidiaProcessada` determinística com exatamente `n_tokens` tokens visuais.

    @param tag Bytes semente únicos do conteúdo da mídia.
    @param n_tokens Quantidade de tokens visuais no prompt.
    @return Instância `MidiaProcessada` sintética.
    """
    return MidiaProcessada(
        tipo="imagem",
        pixel_values=np.zeros((1, 1), dtype=np.float32),
        grid_thw=(1, 2, 2 * n_tokens),
        num_tokens_llm=n_tokens,
        digest_blake2b=hashlib.blake2b(tag, digest_size=16).digest(),
    )


# =================================================================================================
# Fix (a): Fronteiras precoces (4096, 8192, 12288) em prefill frio > 16k para subagentes 17k-22k
# =================================================================================================


def test_fix_a_fronteiras_precoces_4k_8k_12k_em_prefill_frio_longo_e_subagente_18k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix (a): prefill frio > 16k inclui `(4096, 8192, 12288)` e subagente `18k` reaproveita `12288` em vez de `0`."""
    monkeypatch.delenv("FLASH_CKPT_CEDO_PREFILL_FRIO", raising=False)
    monkeypatch.delenv("FLASH_MAX_CKPTS_PREFIXO", raising=False)

    assert flash_mod.FRONTEIRAS_CKPT_MULTI_CEDO_FLASH == (4096, 8192, 12288)
    m = _criar_motor_cpu(vagas=2, total_paginas=4096)

    # Prompt principal frio de 40k tokens: fronteiras precoces 4k/8k/12k + periódicas 16k/32k!
    prompt_principal = [100 + (i % 251) for i in range(40000)]
    trab_princ = _criar_trabalho(prompt_principal, id_req="principal_40k")
    pos_ckpt = m._calcular_pos_ckpt_prompt_seguro(trab_princ, reaproveitados=0)
    posicoes_extra = m._calcular_posicoes_ckpt_multi_flash(trab_princ, 0, pos_ckpt)
    assert posicoes_extra == [4096, 8192, 12288, 16384, 32768]

    # Simula slot 0 já prefillado com as fronteiras precoces `4096, 8192, 12288, 16384, 32768` salvas.
    st0 = m._slots[0]
    m._alocador_qsa.garantir_paginas(st0, len(prompt_principal), m._slots, m._resetar_estado_slot)
    st0.ocupado = True
    st0.tokens_em_cache = list(prompt_principal)
    st0.draft_pos_sinc = len(prompt_principal)
    for pos_c in posicoes_extra:
        st0.ckpts_prefixo[pos_c] = flash_mod.CheckpointPrefixoMI300(
            pos_tokens=pos_c,
            tokens=prompt_principal[:pos_c],
            estados_cpu={k: v[0].clone() for k, v in m._estados_slot_gpu.items()},
            h_alvo=torch.ones((1, 16), dtype=torch.bfloat16),
            pos_prefill_puro=pos_c,
            tag_prefill_puro=flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096,
        )

    # Subagente de 18.500 tokens que compartilha os primeiros 13.000 tokens do sistema/contexto e diverge em 13.000:
    # Sem o fix (a), teria `reuso = 0`; com `(4096, 8192, 12288)` acerta exatamente `12288` via Fork H2H!
    prompt_subagente = prompt_principal[:13000] + [9999] * 5500
    sel = m._selecionar_slot_livre(prompt_subagente, resetar_sempre=False)
    assert sel is not None
    slot_dst, reap, usar_cp = sel
    assert slot_dst is m._slots[1]
    assert reap == 12288
    assert usar_cp is False
    assert slot_dst.fork_h2h_pendente is not None
    assert slot_dst.fork_h2h_pendente.pos_tokens == 12288


# =================================================================================================
# Fix (b): Herança de `ckpts_prefixo` no Fork H2H e registro pós-Restore Tier-2 RAM
# =================================================================================================


def test_fix_b_fork_h2h_herda_ckpts_prefixo_sem_aliasing_e_respeita_lru(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix (b.1): Fork H2H herda `ckpts_prefixo <= pos_tokens` + `plano.ckpt`, isola mutações e respeita LRU."""
    monkeypatch.setenv("FLASH_FORK_H2H_COW", "1")
    monkeypatch.delenv("FLASH_MAX_CKPTS_PREFIXO", raising=False)
    m = _criar_motor_cpu(vagas=3, total_paginas=4096, orcamento_ram_mb=0)
    st0, st1, st2 = m._slots

    toks_20k = [50 + (i % 199) for i in range(20480)]
    m._alocador_qsa.garantir_paginas(st0, len(toks_20k) + 64, m._slots, m._resetar_estado_slot)
    for idx_p, pag_fis in enumerate(st0.paginas[:1280]):
        m._estados_kv_gpu["model.layers.3.self_attn.k_cache"][pag_fis].fill_(float((idx_p % 17) + 1))

    st0.ocupado = True
    st0.tokens_em_cache = list(toks_20k)
    st0.draft_pos_sinc = len(toks_20k)
    st0.h_alvo_ultimo = torch.ones((1, 16), dtype=torch.bfloat16) * 2.0
    # `st0` tem ckpts em 4096, 8192, 16384 (além de `ckpt_prompt` em 12288).
    for pos_c, val in ((4096, 4.0), (8192, 8.0), (16384, 16.0)):
        st0.ckpts_prefixo[pos_c] = flash_mod.CheckpointPrefixoMI300(
            pos_tokens=pos_c,
            tokens=toks_20k[:pos_c],
            estados_cpu={
                "model.layers.0.linear_attn.replayssm.ckpt": torch.full((4, 4), val, dtype=torch.float32),
                "model.layers.1.ple.ple_ngram_state": torch.full((9,), int(val), dtype=torch.int64),
            },
            h_alvo=torch.full((1, 16), val, dtype=torch.bfloat16),
            pos_prefill_puro=pos_c,
            tag_prefill_puro=flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096,
        )
    # `ckpt_prompt` em 12288 (simulando buffer reutilizável in-place do slot origem).
    buf_mutavel_gdn = torch.full((4, 4), 12.0, dtype=torch.float32)
    buf_mutavel_ple = torch.full((9,), 12, dtype=torch.int64)
    st0.ckpt_prompt_tokens = toks_20k[:12288]
    st0.ckpt_prompt_estados = {
        "model.layers.0.linear_attn.replayssm.ckpt": buf_mutavel_gdn,
        "model.layers.1.ple.ple_ngram_state": buf_mutavel_ple,
    }
    st0.ckpt_prompt_h_alvo = torch.full((1, 16), 12.0, dtype=torch.bfloat16)
    st0.ckpt_prompt_pos_prefill_puro = 12288
    st0.ckpt_prompt_tag_prefill_puro = flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096

    # Fork em 12288 (a partir de `st0.ckpt_prompt`): deve herdar {4096, 8192, 12288} e NÃO 16384!
    prompt_sub1 = toks_20k[:12288] + [8888] * 256
    sel1 = m._selecionar_slot_livre(prompt_sub1, resetar_sempre=False)
    assert sel1 is not None
    slot_dst1, reap1, _ = sel1
    assert slot_dst1 is st1 and reap1 == 12288
    plano1 = slot_dst1.fork_h2h_pendente
    assert plano1 is not None
    slot_dst1.fork_h2h_pendente = None
    assert m._executar_fork_h2h_slot(slot_dst1, plano1) is True
    plano1.ckpt.em_uso_fork = max(0, plano1.ckpt.em_uso_fork - 1)

    assert sorted(st1.ckpts_prefixo.keys()) == [4096, 8192, 12288]
    assert 16384 not in st1.ckpts_prefixo
    for pos_h, ck_h in st1.ckpts_prefixo.items():
        assert ck_h.em_uso_fork == 0
        assert ck_h.invalidado is False
        if pos_h == 12288:
            # A9: `tokens` herdado do `ckpt_prompt` mutável DEVE ser cópia independente (sem aliasing).
            assert ck_h.tokens is not st0.ckpt_prompt_tokens
        else:
            assert ck_h.tokens is not st0.ckpts_prefixo[pos_h].tokens
            # A1: alias zero-copy preserva `criado_em` da origem (não parece mais novo no LRU).
            assert ck_h.criado_em == st0.ckpts_prefixo[pos_h].criado_em
    # Isolamento contra mutação in-place de `st0.ckpt_prompt_tokens`, `st0.ckpt_prompt_estados` e reset de `st0`!
    tok0_orig = st1.ckpts_prefixo[12288].tokens[0]
    st0.ckpt_prompt_tokens[0] = -999
    assert st1.ckpts_prefixo[12288].tokens[0] == tok0_orig
    buf_mutavel_gdn.fill_(999.0)
    buf_mutavel_ple.fill_(999)
    st0.ocupado = False
    m._resetar_estado_slot(st0, salvar_em_ram=False)
    assert torch.equal(
        st1.ckpts_prefixo[12288].estados_cpu["model.layers.0.linear_attn.replayssm.ckpt"],
        torch.full((4, 4), 12.0, dtype=torch.float32),
    )
    assert all(not ck.invalidado for ck in st1.ckpts_prefixo.values())

    # Agora `st0` já foi resetado, mas `st1` (ocupado) serve Fork H2H CoW em 8192 para `st2` usando o ckpt herdado!
    prompt_sub2 = toks_20k[:8192] + [7777] * 128
    sel2 = m._selecionar_slot_livre(prompt_sub2, resetar_sempre=False)
    assert sel2 is not None
    slot_dst2, reap2, _ = sel2
    assert slot_dst2 in (st0, st2)
    assert reap2 == 8192
    assert slot_dst2.fork_h2h_pendente is not None
    assert slot_dst2.fork_h2h_pendente.slot_origem is st1

    # A1: alias zero-copy herdado (0 bytes extras de RAM) NÃO pode expulsar checkpoint único de outro slot ocioso!
    st_ocioso = next(s for s in m._slots if s not in (st1, slot_dst2))
    st_ocioso.ocupado = False
    st_ocioso.ckpts_prefixo[4096] = flash_mod.CheckpointPrefixoMI300(
        pos_tokens=4096,
        tokens=[555] * 4096,
        estados_cpu={
            "model.layers.0.linear_attn.replayssm.ckpt": torch.full((4, 4), 77.0, dtype=torch.float32),
            "model.layers.1.ple.ple_ngram_state": torch.full((9,), 77, dtype=torch.int64),
        },
        h_alvo=torch.full((1, 16), 77.0, dtype=torch.bfloat16),
        criado_em=1.0,  # mais antigo de propósito: só sobrevive se aliases zero-copy não dispararem eviction!
    )
    unicos_antes, _, _ = m._contar_ckpts_multi_unicos_e_bytes()
    monkeypatch.setenv("FLASH_MAX_CKPTS_PREFIXO", str(unicos_antes))
    plano2 = slot_dst2.fork_h2h_pendente
    slot_dst2.fork_h2h_pendente = None
    assert m._executar_fork_h2h_slot(slot_dst2, plano2) is True
    plano2.ckpt.em_uso_fork = max(0, plano2.ckpt.em_uso_fork - 1)
    assert 8192 in slot_dst2.ckpts_prefixo
    assert 4096 in st_ocioso.ckpts_prefixo, "Zero-copy inheritance (A1) must not evict the single checkpoint of an idle slot"
    unicos_depois, _, _ = m._contar_ckpts_multi_unicos_e_bytes()
    assert unicos_depois == unicos_antes


def test_fix_b_restore_tier2_salva_ckpt_e_habilita_fork_h2h_cow_zero_byte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix (b.2): Restore Tier-2 RAM salva checkpoint em `ckpts_prefixo[reaproveitados]` e serve Fork H2H CoW."""
    monkeypatch.setenv("FLASH_FORK_H2H_COW", "1")
    monkeypatch.delenv("FLASH_MAX_CKPTS_PREFIXO", raising=False)
    m = _criar_motor_cpu(vagas=2, total_paginas=4096, orcamento_ram_mb=64.0)
    assert m._cache_ram is not None

    # Salva prefixo de 4096 tokens no Tier-2 RAM (gdn_write_pos=0, num_accepted_prev=1).
    toks_4k = [200 + (i % 131) for i in range(4096)]
    kv_4k = {
        "model.layers.3.self_attn.k_cache": torch.full((256, 16, 1, 2), 3.5, dtype=torch.bfloat16),
        "model.layers.3.self_attn.v_cache": torch.full((256, 16, 1, 2), 1.5, dtype=torch.bfloat16),
    }
    est_4k = {
        "model.layers.0.linear_attn.replayssm.ckpt": torch.full((4, 4), 5.25, dtype=torch.float32),
        "model.layers.1.ple.ple_ngram_state": torch.arange(9, dtype=torch.int64),
    }
    ent_salva = m._cache_ram.salvar_slot_assincrono(
        tokens=toks_4k,
        kv_paginas=kv_4k,
        estados_gdn_ple=est_4k,
        h_alvo_ultimo=torch.full((1, 16), 2.5, dtype=torch.bfloat16),
        gdn_write_pos=0,
        num_accepted_prev=1,
        pos_prefill_puro=4096,
        tag_caminho_dedup=flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096,
    )
    assert ent_salva is not None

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

    # 1. Requisição 1 restaura 4096 tokens do Tier-2 RAM para slot 0.
    trab1 = _criar_trabalho(toks_4k + [701] * 128, id_req="req_restore_t2")
    pre1, _ = m._iniciar_prefill_trabalho(trab1)
    assert pre1 is not None
    assert pre1.reaproveitados == 4096
    st0 = pre1.estado
    assert 4096 in st0.ckpts_prefixo
    ck_rest = st0.ckpts_prefixo[4096]
    assert ck_rest.pos_prefill_puro == 4096
    assert ck_rest.tag_prefill_puro == flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096
    # Confirma ausência de aliasing com o buffer interno da entrada no Tier-2!
    ent_salva.estados_gdn_ple["model.layers.0.linear_attn.replayssm.ckpt"].fill_(-99.0)
    assert torch.equal(
        ck_rest.estados_cpu["model.layers.0.linear_attn.replayssm.ckpt"],
        torch.full((4, 4), 5.25, dtype=torch.float32),
    )

    # 2. Enquanto slot 0 está `ocupado=True`, subagente chega com mesmo prefixo 4096 -> Fork H2H CoW 0-byte!
    #    Desabilita Tier-2 para provar que o acerto vem 100% do Fork H2H sobre o ckpt salvo no restore!
    sel_sub = m._selecionar_slot_livre(toks_4k + [802] * 128, resetar_sempre=False)
    assert sel_sub is not None
    st1, reap_sub, _ = sel_sub
    assert st1 is not st0
    assert reap_sub == 4096
    assert st1.fork_h2h_pendente is not None
    assert st1.fork_h2h_pendente.slot_origem is st0
    plano = st1.fork_h2h_pendente
    st1.fork_h2h_pendente = None
    assert m._executar_fork_h2h_slot(st1, plano) is True
    # CoW compartilhou páginas [0..254] com 0 bytes copiados e isolou apenas a última página (255)!
    assert st1.paginas[:255] == st0.paginas[:255]
    assert st1.paginas[255] != st0.paginas[255]
    assert 4096 in st1.ckpts_prefixo


# =================================================================================================
# Fix (c): Dedup KV Tier-2 RAM compatível com A6 (4096), fronteiras precoces e intra-slot
# =================================================================================================


def test_fix_c_rastreio_prefill_puro_grade_4096_e_4096_16384_com_isolamento_ulp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix (c.1): rastreia grade `c4096` (A6) e `c4096_c16384` (fronteiras precoces), mantendo isolamento ULP."""
    m = _criar_motor_cpu(vagas=2, total_paginas=4096, orcamento_ram_mb=64.0)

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
        if ctx.ckpt_alvo is not None and pos1 == ctx.ckpt_alvo and ctx.callback_checkpoint is not None:
            ctx.callback_checkpoint(pos1, torch.ones((1, 16), dtype=torch.bfloat16))
        if pos1 in ctx.posicoes_ckpt_extra and ctx.callback_checkpoint_extra is not None:
            ctx.callback_checkpoint_extra(pos1, torch.ones((1, 16), dtype=torch.bfloat16))
        ctx.pos_atual = pos1
        if pos1 >= ctx.total_prompt:
            ctx.concluido = True
            return False
        return True

    def _fin_fake(_ctx: Any) -> dict[str, Any]:
        return {
            "greedy_token": 7,
            "draft_tokens": [1, 2, 3],
            "h_alvo_ultimo": torch.ones((1, 16), dtype=torch.bfloat16),
            "logits_ultimo": torch.zeros((1, 32), dtype=torch.float32),
        }

    monkeypatch.setattr(flash_mod, "preparar_prefill_matricial", _preparar_fake)
    monkeypatch.setattr(flash_mod, "executar_um_chunk_prefill_matricial", _um_chunk_fake)
    monkeypatch.setattr(flash_mod, "finalizar_prefill_matricial", _fin_fake)

    # 1. Prefill sob A6 preemptivo contínuo (`modo_preemptivo=True`, chunks de 4096) em 20.000 tokens:
    #    `pos_prefill_puro == 16384` com tag `c4096` (em vez de 0!)
    toks_20k = [10 + (i % 97) for i in range(20000)]
    trab_a6 = _criar_trabalho(toks_20k, id_req="a6_20k")
    pre_a6, _ = m._iniciar_prefill_trabalho(trab_a6)
    assert pre_a6 is not None
    while True:
        pre_a6.modo_preemptivo = True
        if not m._executar_um_chunk_prefill_trabalho(pre_a6):
            break
    res_a6 = m._finalizar_prefill_trabalho(pre_a6)
    assert res_a6["_pos_prefill_puro_rastreado"] == 16384
    assert res_a6["_tag_prefill_puro_rastreado"] == flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096
    m._concluir_admissao_trabalho(
        trab_a6, pre_a6.estado, pre_a6.reaproveitados, res_a6, ckpt_salvo_no_prefill=pre_a6.ckpt_salvo_flag[0]
    )
    assert pre_a6.estado.pos_prefill_puro == 16384
    assert pre_a6.estado.tag_prefill_puro == flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096
    assert pre_a6.estado.ckpt_prompt_pos_prefill_puro == 16384
    assert pre_a6.estado.ckpt_prompt_tag_prefill_puro == flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096
    pre_a6.estado.ocupado = False

    # 2. Prefill ocioso frio de 35.000 tokens com fronteiras precoces `(4096, 8192, 12288)` ativas:
    #    [0,4k), [4k,8k), [8k,12k), [12k,16k) -> [16k,32k) => transição canônica `c4096_c16384`, `pos=32768`!
    toks_35k = [20 + (i % 101) for i in range(35000)]
    trab_cedo = _criar_trabalho(toks_35k, id_req="ocioso_cedo_35k")
    pre_cedo, _ = m._iniciar_prefill_trabalho(trab_cedo)
    assert pre_cedo is not None
    while True:
        pre_cedo.modo_preemptivo = False
        if not m._executar_um_chunk_prefill_trabalho(pre_cedo):
            break
    res_cedo = m._finalizar_prefill_trabalho(pre_cedo)
    assert res_cedo["_pos_prefill_puro_rastreado"] == 32768
    assert res_cedo["_tag_prefill_puro_rastreado"] == flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096_C16384
    m._concluir_admissao_trabalho(
        trab_cedo, pre_cedo.estado, pre_cedo.reaproveitados, res_cedo, ckpt_salvo_no_prefill=pre_cedo.ckpt_salvo_flag[0]
    )
    assert pre_cedo.estado.pos_prefill_puro == 32768
    assert pre_cedo.estado.tag_prefill_puro == flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096_C16384
    assert sorted(pre_cedo.estado.ckpts_prefixo.keys()) == [4096, 8192, 12288, 16384, 32768]


def test_fix_c_dedup_intraslot_e_grade_c4096_no_tier2_ram() -> None:
    """Fix (c.2): dedup intra-slot zera duplicação entre `ckpt_prompt` e `ckpts_multi` mesmo com `pos_prefill_puro=0`,
    e grade `c4096` deduplica entre slots distintos sem jamais cruzar com `c16384`."""
    m = _criar_motor_cpu(vagas=2, total_paginas=4096, orcamento_ram_mb=128.0, bloco_paginas_kv=64)
    assert m._cache_ram is not None
    st0, st1 = m._slots

    # Cenário 1: `st0` teve `pos_prefill_puro == 0` (ex.: retomada fora da grade), mas tem `ckpt_prompt` em 12.288
    # e `ckpts_multi` em 4096 e 8192 sobre exatamente as mesmas páginas físicas HBM3!
    toks_12k = [30 + (i % 173) for i in range(12288)]
    m._alocador_qsa.garantir_paginas(st0, len(toks_12k), m._slots, m._resetar_estado_slot)
    for idx_p, pag_fis in enumerate(st0.paginas[:768]):
        m._estados_kv_gpu["model.layers.3.self_attn.k_cache"][pag_fis].fill_(float((idx_p % 23) + 1))
        m._estados_kv_gpu["model.layers.3.self_attn.v_cache"][pag_fis].fill_(float((idx_p % 19) + 2))

    st0.tokens_em_cache = list(toks_12k)
    st0.draft_pos_sinc = len(toks_12k)
    st0.ckpt_prompt_tokens = list(toks_12k)
    st0.ckpt_prompt_estados = {k: v[0].clone() for k, v in m._estados_slot_gpu.items()}
    st0.ckpt_prompt_h_alvo = torch.ones((1, 16), dtype=torch.bfloat16)
    st0.ckpt_prompt_pos_prefill_puro = 0  # Sem grade global!
    st0.pos_prefill_puro = 0
    for pos_c in (4096, 8192):
        st0.ckpts_prefixo[pos_c] = flash_mod.CheckpointPrefixoMI300(
            pos_tokens=pos_c,
            tokens=toks_12k[:pos_c],
            estados_cpu={k: v[0].clone() for k, v in m._estados_slot_gpu.items()},
            h_alvo=torch.ones((1, 16), dtype=torch.bfloat16),
            pos_prefill_puro=0,
        )

    m._resetar_estado_slot(st0, salvar_em_ram=True)
    met1 = m._cache_ram.metricas()
    # 3 entradas salvas (12288, 8192, 4096):
    # - 12288 grava 12 blocos × 2 tensores (k,v) = 24 blocos únicos intra-slot;
    # - 8192 acerta 8 × 2 = 16 blocos via dedup intra-slot (0 novos blocos KV!);
    # - 4096 acerta 4 × 2 = 8 blocos via dedup intra-slot (0 novos blocos KV!) -> 24 dedup hits!
    assert met1["entradas"] == 3
    assert met1["blocos_unicos_dedup"] == 24
    assert met1["dedup_hits"] == 24

    # Slot 1 com os MESMOS tokens mas `pos_prefill_puro == 0` NÃO pode reutilizar blocos intra-slot de st0!
    m._alocador_qsa.garantir_paginas(st1, len(toks_12k), m._slots, m._resetar_estado_slot)
    for pag_fis in st1.paginas[:768]:
        m._estados_kv_gpu["model.layers.3.self_attn.k_cache"][pag_fis].fill_(77.0)
    st1.tokens_em_cache = list(toks_12k) + [999]
    st1.draft_pos_sinc = len(st1.tokens_em_cache)
    st1.ckpt_prompt_tokens = toks_12k + [999]
    st1.ckpt_prompt_estados = {k: v[1].clone() for k, v in m._estados_slot_gpu.items()}
    st1.ckpt_prompt_h_alvo = torch.ones((1, 16), dtype=torch.bfloat16)
    st1.ckpt_prompt_pos_prefill_puro = 0
    m._resetar_estado_slot(st1, salvar_em_ram=True)
    # Zero cross-slot hit em blocos intra-slot (preserva isolamento numérico total!).
    assert m._cache_ram.metricas()["dedup_hits"] == 24

    # Cenário 2: dois slots distintos na grade A6 `c4096` compartilham 100% dos blocos KV entre si,
    # mas um terceiro slot na grade `c16384` fica isolado (0 mistura ULP)!
    cache_iso = CachePrefixoTier2RAM(
        orcamento_bytes=64 * 1024 * 1024,
        torch_mod=torch,
        usar_pinned=False,
        bloco_paginas_kv=64,
    )
    toks_16k = [40 + (i % 157) for i in range(16384)]
    kv_a6 = {"k": torch.full((1024, 16, 1, 2), 4.0, dtype=torch.bfloat16)}
    kv_16 = {"k": torch.full((1024, 16, 1, 2), 16.0, dtype=torch.bfloat16)}
    est_s = {"g": torch.zeros((2, 2), dtype=torch.float32)}

    e1 = cache_iso.salvar_slot_assincrono(
        tokens=toks_16k,
        kv_paginas=kv_a6,
        estados_gdn_ple=est_s,
        pos_prefill_puro=16384,
        tag_caminho_dedup=flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096,
    )
    e2 = cache_iso.salvar_slot_assincrono(
        tokens=toks_16k + [555],
        kv_paginas={"k": torch.full((1025, 16, 1, 2), 4.0, dtype=torch.bfloat16)},
        estados_gdn_ple=est_s,
        pos_prefill_puro=16384,
        tag_caminho_dedup=flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096,
    )
    assert e1 is not None and e2 is not None
    assert e1.tag_caminho_dedup == flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH_C4096
    assert cache_iso.metricas()["dedup_hits"] == 16  # 16 blocos de 1024 tokens compartilhados em c4096!

    e3 = cache_iso.salvar_slot_assincrono(
        tokens=toks_16k + [666],
        kv_paginas={"k": torch.full((1025, 16, 1, 2), 16.0, dtype=torch.bfloat16)},
        estados_gdn_ple=est_s,
        pos_prefill_puro=16384,
        tag_caminho_dedup=flash_mod.TAG_CAMINHO_DEDUP_PREFILL_FLASH,
    )
    assert e3 is not None
    # c16384 NÃO reutiliza blocos de c4096!
    assert cache_iso.metricas()["dedup_hits"] == 16


# =================================================================================================
# Fix (d): Alinhamento WY-64 em mídia tardia com fallback QSA-16 apenas quando não couber múltiplo de 64
# =================================================================================================


def test_fix_d_alinhamento_wy64_midia_tardia_pos_apos_pos_antes_e_fallback_qsa16() -> None:
    """Fix (d): `pos_apos` e `pos_antes` preferem WY-64 mantendo `ckpts_multi` ativos, recuando a 16 só se necessário."""
    cfg = ConfigVisaoQwen()
    m = _criar_motor_cpu(vagas=1, total_paginas=256, orcamento_ram_mb=0)
    mid = _midia_sintetica(b"img_wy64", 190)
    reg = prefill_mod._serializar_registro_midia_blake2b(mid)

    # 1. `pos_antes`: imagem em [600, 790) em prompt 800 -> `pos_apos` não cabe; `(600 // 64) * 64 = 576`!
    prompt_antes = [11] * 600 + [cfg.image_token_id] * 190 + [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    trab_antes = _criar_trabalho(
        prompt_antes,
        digest_midia=hash_midias_blake2b([mid]),
        faixas_midias=((600, 790, reg),),
    )
    pos_antes = m._calcular_pos_ckpt_prompt_seguro(trab_antes, reaproveitados=0)
    assert pos_antes == 576
    assert pos_antes % flash_mod.CHUNK_GDN_WY == 0
    # No turno seguinte (reaproveitados=576, prompt 20k), `ckpts_multi` permanece 100% ATIVO!
    extras_t2 = m._calcular_posicoes_ckpt_multi_flash(_criar_trabalho([11] * 20000), pos_antes, 19968)
    assert extras_t2 == [4096, 8192, 12288, 16384]

    # 2. `pos_apos`: imagem em [540, 760) em prompt 860 (`cand_ckpt = ((860-24)//64)*64 = 832` fora; testamos com
    #    prompt 800, imagem em [540, 760) -> `cand_ckpt = 768`? Não, imagem em [540, 772) e prompt 860 ->
    #    `cand_ckpt = 832` fora. Para `cand_ckpt` cair DENTRO e caber `pos_apos` múltiplo de 64:
    #    prompt 848: `cand_ckpt = ((848 - 24) // 64) * 64 = 768`, `limite_sufixo = 840`.
    #    Imagem em [600, 772) -> `768` cai dentro de `[600, 772)`!
    #    `pos_apos` alinhado a 64 = `((772 + 63) // 64) * 64 = 832 <= 840`!
    mid_apos = _midia_sintetica(b"img_apos_wy64", 172)
    reg_apos = prefill_mod._serializar_registro_midia_blake2b(mid_apos)
    prompt_apos = [22] * 600 + [cfg.image_token_id] * 172 + [33] * 76
    trab_apos = _criar_trabalho(
        prompt_apos,
        digest_midia=hash_midias_blake2b([mid_apos]),
        faixas_midias=((600, 772, reg_apos),),
    )
    pos_apos = m._calcular_pos_ckpt_prompt_seguro(trab_apos, reaproveitados=0)
    assert pos_apos == 832
    assert pos_apos % flash_mod.CHUNK_GDN_WY == 0

    # 3. Fallback QSA-16 quando NÃO cabe múltiplo de 64 em `pos_apos` nem em `pos_antes`:
    #    `reaproveitados = 512`, prompt 800, `cand_ckpt = 768`, `limite_sufixo = 792`.
    #    Imagem em [560, 780):
    #    - `pos_apos` 64 = 832 (> 792, não cabe); `pos_apos` 16 = 784 (<= 792, CABE!) -> retorna 784!
    mid_fb_apos = _midia_sintetica(b"img_fb16_apos", 220)
    reg_fb_apos = prefill_mod._serializar_registro_midia_blake2b(mid_fb_apos)
    prompt_fb_apos = [44] * 560 + [cfg.image_token_id] * 220 + [55] * 20
    trab_fb_apos = _criar_trabalho(
        prompt_fb_apos,
        digest_midia=hash_midias_blake2b([mid_fb_apos]),
        faixas_midias=((560, 780, reg_fb_apos),),
    )
    assert m._calcular_pos_ckpt_prompt_seguro(trab_fb_apos, reaproveitados=512) == 784

    # 4. Fallback QSA-16 em `pos_antes` quando não cabe múltiplo de 64 acima de `reaproveitados`:
    #    `reaproveitados = 512`, prompt 800, imagem em [544, 795) (`limite_sufixo = 792`):
    #    - `pos_apos` 64 = 832 (> 792), `pos_apos` 16 = 800 (> 792);
    #    - `pos_antes` 64 = 512 (não é `> reaproveitados=512`!);
    #    - `pos_antes` 16 = 544 (`> 512` e `>= 512`) -> recua para `544`!
    mid_fb_antes = _midia_sintetica(b"img_fb16_antes", 251)
    reg_fb_antes = prefill_mod._serializar_registro_midia_blake2b(mid_fb_antes)
    prompt_fb_antes = [66] * 544 + [cfg.image_token_id] * 251 + [77] * 5
    trab_fb_antes = _criar_trabalho(
        prompt_fb_antes,
        digest_midia=hash_midias_blake2b([mid_fb_antes]),
        faixas_midias=((544, 795, reg_fb_antes),),
    )
    assert m._calcular_pos_ckpt_prompt_seguro(trab_fb_antes, reaproveitados=512) == 544


# =================================================================================================
# Fix (e): Preempção A6 adaptativa ([4, 16]) + overlap Host-GPU na rajada de decode entre chunks
# =================================================================================================




def test_fix_e_overlap_autorizado_na_rajada_preemptiva_e_dreno_no_ultimo_passo() -> None:
    """Fix (e.2): durante rajada de 4 passos entre chunks de prefill, overlap fica `True` nos 3 primeiros e `False` no 4º."""
    m = _criar_motor_cpu(vagas=4, total_paginas=128, orcamento_ram_mb=0)
    m._trava_gpu = threading.Lock()
    m._trava_escalonador = threading.Lock()
    m._cond_escalonador = threading.Condition(m._trava_escalonador)
    m._fila_pendentes = deque()
    m._lookup_adicionar = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._acumular_lookup_compartilhado_trabalho = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._selecionar_drafts_com_lookup = lambda _st, _tok, drafts: list(drafts)  # type: ignore[method-assign]
    m._flash_decode_passos_por_chunk_preemptivo = 4
    m._flash_decode_passos_preemp_explicito = True
    m._passo_megagrafo_em_voo = None

    eventos: list[tuple[str, bool]] = []
    erros_thread: list[BaseException] = []
    ev_ativo_rodou = threading.Event()
    ev_novo_enfileirado = threading.Event()

    def _registrar_erro_th(exc: BaseException, trs: list[flash_mod._TrabalhoDecodificacao]) -> None:
        erros_thread.append(exc)
        for tr_e in trs:
            tr_e.fila_saida.put({"tipo": "erro", "mensagem": f"{type(exc).__name__}: {exc}"})
            tr_e.fila_saida.put(None)

    def _iniciar_stub(trab: flash_mod._TrabalhoDecodificacao) -> tuple[flash_mod._PrefillEmCursoMI300 | None, bool]:
        st = next(s for s in m._slots if not s.ocupado)
        st.ocupado = True
        trab.estado = st
        trab.t_inicio = time.monotonic()
        total_chunks = 1 if trab.id_req == "ativo" else 2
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
        # Ao retomar um chunk de prefill, o voo de megagrafo DEVE estar 100% drenado (`None`)!
        try:
            assert m._passo_megagrafo_em_voo is None, "Megagraph flight was not drained before the next A6 chunk"
        except BaseException as exc:
            _registrar_erro_th(exc, [pre.trab])
            raise
        ctx_f = pre.ctx_prefill
        ctx_f.idx += 1
        if pre.trab.id_req == "novo":
            eventos.append((f"chunk{ctx_f.idx}", False))
        return ctx_f.idx < ctx_f.total

    def _fin_stub(_pre: flash_mod._PrefillEmCursoMI300) -> dict[str, Any]:
        return {"greedy_token": 7, "draft_tokens": [1, 2, 3], "h_alvo_ultimo": None, "logits_ultimo": None}

    def _decode_stub(trabs: list[flash_mod._TrabalhoDecodificacao]) -> None:
        # Simula fast-path de overlap: consome voo anterior e agenda novo voo se `_overlap_autorizado_passo` for True.
        try:
            voo = m._passo_megagrafo_em_voo
            m._passo_megagrafo_em_voo = None
            ov_flag = bool(m._overlap_autorizado_passo)
            ids = [tr.id_req for tr in trabs]
            if "ativo" in ids and not ev_ativo_rodou.is_set():
                ev_ativo_rodou.set()
                assert ev_novo_enfileirado.wait(timeout=10.0), "Timeout waiting for t_novo to be enqueued"
                ov_flag = False  # passo inicial antes da chegada do novo prefill
            elif ev_novo_enfileirado.is_set():
                eventos.append(("decode_voo" if voo is not None else "decode_dir", ov_flag))
            algum_acabou = False
            for tr in trabs:
                tr.passos_mtp += 1
                tr.tokens_mtp += 1
                tr.gerados.append(7)
                if len(tr.gerados) >= tr.max_tokens:
                    tr.tok_atual = -1
                    algum_acabou = True
            if ov_flag and not algum_acabou:
                m._passo_megagrafo_em_voo = {"trabalhos": tuple(trabs)}
        except BaseException as exc:
            _registrar_erro_th(exc, trabs)
            raise



