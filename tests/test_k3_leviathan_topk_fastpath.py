"""Testes CPU para K3-v4 (fast-path top_k Leviathan), K4 (radix_top512 1-copia) e otimizações Tier-2/Lookup.

Valida:
  - Invariantes estáticos do K3-v4 (`qwen4_decode.hip` e `flash_decode.hip`): corte calibrado na Passada 1,
    sonda L2 de 7 bandas em miss, ordenação bitônica 1-wave (`<= 128`) e CTA-1024 (`<= 2048`), cálculo paralelo
    FP64 em `lds.k3.w_topk[256]` (0 B LDS extra) e detecção fail-loud D-R32-1 (`NaN`/`+Inf`).
  - Invariantes estáticos do K4 (`p2_1copia`/`p3_1copia` em `radix_top512_ptr`, `radix_top512_batched` e Flash).
  - `CachePrefixoTier2RAM.tocar_se_existe`: hit O(1) com renovação LRU sem recópia, rejeição por `pos_prefill_puro`,
    `tag_caminho_dedup`, `exigir_h_alvo` e `mv_tokens` `uint32` zero-copy.
  - Preservação de buffers pinados `ckpt_prompt_estados` em `_resetar_estado_slot` do Qwen4 (quando sem fork/encerramento)
    e liberação em encerramento/fork ativo.
"""

from __future__ import annotations

import array
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from redline.engine.host_resources import CachePrefixoTier2RAM
from redline.engine.qwen4_engine import EstadoSlotQwen4, MotorQwen4MI300
from motor_simulado import motor_vazio

ROOT = Path(__file__).resolve().parents[1]
PLACAS = ("gfx942", "gfx950")


@pytest.mark.parametrize("placa", PLACAS)
def test_k3_v4_e_k4_qwen4_contrato_estatico(placa: str) -> None:
    src = (ROOT / "kernels" / placa / "qwen4_decode.hip").read_text(encoding="utf-8")
    assert "if (ord >= kOrdBf16PosInf)" in src
    assert "if (st.nao_finito_cnt > 0u)" in src
    if placa != "gfx942":  # cortes e capacidades abaixo foram medidos na MI300X
        return
    assert "z_cut_para_ord_q4" in src
    assert "ordenar_cand_bitonico_desc_wave64_q4" in src
    assert "ordenar_cand_bitonico_desc_cta1024_q4" in src
    assert "double w_topk[256];" in src
    assert "uint64_t cand[2048];" in src
    assert "if (top_k > 0u && top_k <= 256u)" in src
    assert "if (n_cand <= 128u && top_k <= 64u)" in src
    assert "const bool p2_1copia = (s_alvo_cnt <= 2048u);" in src
    assert "const bool p3_1copia = (s_alvo_cnt <= 2048u);" in src
    assert src.count("const bool p2_1copia = (s_alvo_cnt <= 2048u);") == 3


@pytest.mark.parametrize("placa", PLACAS)
def test_k3_v4_e_k4_flash_contrato_estatico(placa: str) -> None:
    src = (ROOT / "kernels" / placa / "flash_decode.hip").read_text(encoding="utf-8")
    assert "if (ord >= kOrdBf16PosInf)" in src
    assert "if (st.nao_finito_tot > 0u)" in src
    if placa != "gfx942":  # cortes e capacidades abaixo foram medidos na MI300X
        return
    assert "z_cut_para_ord(" in src
    assert "ordenar_cand_bitonico_desc_wave64(" in src
    assert "ordenar_cand_bitonico_desc_cta1024(" in src
    assert "double w_topk[256];" in src
    assert "uint64_t cand[2048];" in src
    assert "if (top_k > 0u && top_k <= 256u)" in src
    assert "if (n_cand <= 128u && top_k <= 64u)" in src
    assert "const bool p2_1copia = (s_alvo_cnt <= 2048u);" in src
    assert "const bool p3_1copia = (s_alvo_cnt <= 2048u);" in src


def test_tier2_tocar_se_existe_hit_lru_e_filtros() -> None:
    cache = CachePrefixoTier2RAM(orcamento_bytes=64 * 1024 * 1024, bloco_paginas_kv=2, tokens_por_pagina=16)
    toks_a = [10 + i for i in range(64)]
    toks_b = [200 + i for i in range(64)]
    kv = {"k0": torch.zeros((4, 2, 16, 4), dtype=torch.bfloat16)}
    est = {"g0": torch.zeros((2, 4), dtype=torch.float32)}
    h_alvo = torch.ones((1, 8), dtype=torch.bfloat16)

    ent_a = cache.salvar_slot_assincrono(
        tokens=toks_a,
        kv_paginas=kv,
        estados_gdn_ple=est,
        h_alvo_ultimo=h_alvo,
        paginas_usadas=[0, 1, 2, 3],
        pos_prefill_puro=64,
        tag_caminho_dedup="c16384",
    )
    assert ent_a is not None
    ent_b = cache.salvar_slot_assincrono(
        tokens=toks_b,
        kv_paginas=kv,
        estados_gdn_ple=est,
        h_alvo_ultimo=None,
        paginas_usadas=[0, 1, 2, 3],
        pos_prefill_puro=64,
        tag_caminho_dedup="c16384",
    )
    assert ent_b is not None

    mv_a = memoryview(array.array("I", toks_a))
    # Hit exato com mv_tokens uint32 e renovação LRU (A volta ao topo)
    assert cache.tocar_se_existe(
        toks_a,
        pos_prefill_puro_min=64,
        tag_caminho_dedup="c16384",
        exigir_h_alvo=True,
        mv_tokens=mv_a,
    )
    assert list(cache._lru.values())[-1].tokens == tuple(toks_a)

    # Rejeita quando tag diverge, pos_prefill_puro insuficiente ou h_alvo exigido ausente
    assert not cache.tocar_se_existe(toks_a, pos_prefill_puro_min=64, tag_caminho_dedup="c4096")
    assert not cache.tocar_se_existe(toks_a, pos_prefill_puro_min=65, tag_caminho_dedup="c16384")
    assert not cache.tocar_se_existe(toks_b, pos_prefill_puro_min=64, tag_caminho_dedup="c16384", exigir_h_alvo=True)
    assert cache.tocar_se_existe(toks_b, pos_prefill_puro_min=64, tag_caminho_dedup="c16384", exigir_h_alvo=False)
    assert not cache.tocar_se_existe([999] * 64, pos_prefill_puro_min=64)


def test_qwen4_reset_preserva_ckpt_prompt_estados_e_lookup_zero_copy() -> None:
    motor = motor_vazio(MotorQwen4MI300)
    motor._fechado = False
    motor._encerrando = False
    motor.torch = torch
    motor.estados_gpu = {
        "model.layers.1.ple.ple_ngram_state": torch.zeros((2, 9), dtype=torch.int32),
        "model.layers.1.ple.ple_conv_state": torch.zeros((2, 4), dtype=torch.bfloat16),
    }
    from redline.engine.qwen4_engine import CAMADAS_GDN_QWEN4

    for c in CAMADAS_GDN_QWEN4:
        motor.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"] = torch.zeros((2, 2), dtype=torch.float32)
        motor.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"] = torch.zeros((2, 2), dtype=torch.bfloat16)

    motor._materializar_estado_b1_se_pendente = lambda *_a, **_k: None
    motor._liberar_plano_fork_pendente = lambda *_a, **_k: None
    motor._liberar_ckpts_multi_slot = lambda *_a, **_k: None
    motor._zerar_gdn_replay_slots = lambda *_a, **_k: None
    motor._invalidar_cache_paginas_hg = lambda *_a, **_k: None
    motor._sincronizar_evento_ckpt_prompt = lambda *_a, **_k: None
    motor._invalidar_dflash2_slot = lambda *_a, **_k: None
    motor._alocador_qsa = SimpleNamespace(liberar_paginas_slot=lambda st: st.paginas.clear())

    capturados: list[list[int]] = []

    def _fake_add(handle, ptr, n):
        buf = np.ctypeslib.as_array(ptr, shape=(n,))
        capturados.append(buf.tolist())

    motor._lib_lookup = SimpleNamespace(
        mk_lookup_limpar=lambda _h: None,
        mk_lookup_adicionar_lote=_fake_add,
    )

    st = EstadoSlotQwen4(slot_id=0)
    st.lookup_handle = 12345
    buf_pin = {"k": torch.ones((4,), dtype=torch.float32)}
    st.ckpt_prompt_estados = buf_pin
    st.definir_ckpt_prompt_tokens([1, 2, 3, 4])
    st.ckpt_prompt_h_alvo = torch.ones((1, 4))

    # Reset normal sem fork preserva buffers pinados para reuso in-place, mas zera tokens e h_alvo
    motor._resetar_estado_slot(st, salvar_em_ram=False)
    assert st.ckpt_prompt_estados is buf_pin
    assert st.ckpt_prompt_tokens == []
    assert st.ckpt_prompt_h_alvo is None

    # Com encerramento ativo, libera os buffers pinados
    motor._encerrando = True
    motor._resetar_estado_slot(st, salvar_em_ram=False)
    assert st.ckpt_prompt_estados is None

    # Valida caminho zero-copy memoryview em _lookup_adicionar
    toks_grandes = list(range(100, 140))
    st.definir_tokens_em_cache(toks_grandes)
    motor._lookup_adicionar(st, st.tokens_em_cache)
    assert capturados == [toks_grandes]


def test_flash_estado_slot_obter_mv_e_lookup_zero_copy() -> None:
    """Valida `EstadoSlotMI300.obter_mv_tokens_em_cache`/`obter_mv_ckpt_prompt` (incluindo mutações in-place A5) e `_lookup_adicionar`."""
    from redline.engine.flash_next_engine import EstadoSlotMI300, MotorStandaloneMI300

    st = EstadoSlotMI300(slot_id=0)
    st.lookup_handle = 999
    st.tokens_em_cache = list(range(50, 90))
    mv1 = st.obter_mv_tokens_em_cache()
    assert mv1.format == "I"
    assert list(mv1) == list(range(50, 90))

    # Mutação in-place (del + extend além do len anterior + troca no meio): nunca pode devolver dados stale (A5)
    del st.tokens_em_cache[10:]
    st.tokens_em_cache.extend(range(500, 540))
    st.tokens_em_cache[5] = 9999
    mv2 = st.obter_mv_tokens_em_cache()
    assert list(mv2) == st.tokens_em_cache

    st.ckpt_prompt_tokens = [10, 20, 30, 40]
    mv_cp = st.obter_mv_ckpt_prompt()
    assert mv_cp.format == "I"
    assert list(mv_cp) == [10, 20, 30, 40]
    st.ckpt_prompt_tokens[2] = 777
    assert list(st.obter_mv_ckpt_prompt()) == [10, 20, 777, 40]

    capturados: list[list[int]] = []

    def _fake_add(_handle, ptr, n):
        capturados.append(np.ctypeslib.as_array(ptr, shape=(n,)).tolist())

    motor = motor_vazio(MotorStandaloneMI300)
    motor._fechado = False
    motor._lookup_compartilhado = None
    motor._lib_lookup = SimpleNamespace(mk_lookup_adicionar_lote=_fake_add)
    motor._lookup_adicionar(st, st.tokens_em_cache, registrar_compartilhado=False)
    assert capturados == [st.tokens_em_cache]


def test_flash_finalizar_trabalho_libera_slot_e_fecha_fila_em_excecao_gdn() -> None:
    """Valida A3: exceção em `_garantir_gdn_comitado_slots` libera o slot, marca encerrado e fecha `fila_saida`."""
    import queue
    from redline.engine.flash_next_engine import EstadoSlotMI300, MotorStandaloneMI300

    st = EstadoSlotMI300(slot_id=3, ocupado=True)
    fila: queue.Queue = queue.Queue()
    trab = SimpleNamespace(
        estado=st,
        decod=None,
        motivo_fim="fim",
        fila_saida=fila,
        prompt_ids=[1, 2, 3],
        reaproveitados=0,
        t_inicio=0.0,
        t_primeiro=0.0,
        tokens_mtp=0,
        passos_mtp=0,
        soma_lote_exec=0,
        gerados=[],
        falha_numerica=False,
        _encerrado=False,
    )

    resets: list[tuple[int, bool]] = []
    motor = motor_vazio(MotorStandaloneMI300)
    motor._acumular_lookup_compartilhado_trabalho = lambda *_a, **_k: None
    motor._materializar_estado_b1_se_pendente = lambda *_a, **_k: None
    motor._garantir_gdn_comitado_slots = lambda _slots: (_ for _ in ()).throw(RuntimeError("simulated HIP error"))
    motor._resetar_estado_slot = lambda s, salvar_em_ram=True: (
        resets.append((int(s.slot_id), bool(salvar_em_ram))),
        s.tokens_em_cache.clear(),
    )
    motor._log = lambda *_a, **_k: None

    st.tokens_em_cache = [1, 2, 3]
    motor._finalizar_trabalho(trab)
    assert resets == [(3, False)]
    assert st.tokens_em_cache == []
    assert st.ocupado is False
    assert trab.estado is None
    assert trab._encerrado is True
    eventos = []
    while not fila.empty():
        eventos.append(fila.get_nowait())
    assert len(eventos) == 2
    assert eventos[0]["tipo"] == "erro"
    assert "simulated HIP error" in eventos[0]["mensagem"]
    assert eventos[1] is None


def test_a1_k2_splitkv_combinador_usa_mask_at_e_a4_struct_importado() -> None:
    """Valida A1 (`mask_at` no combinador K2 em `prefill.hip`) e A4 (`import struct` em `host_resources.py`)."""
    import redline.engine.host_resources as hr

    assert hasattr(hr, "struct")
    for placa in PLACAS:
        fonte_prefill = (ROOT / "kernels" / placa / "prefill.hip").read_text(encoding="utf-8")
        ini = fonte_prefill.index("void kernel_qsa_prefill_esparso_splitkv_combinar_bf16(")
        corpo = fonte_prefill[ini : fonte_prefill.index("\n}\n", ini)]
        assert "const uint64_t mask_at = __ballot(ativo);" in corpo, placa
        assert "if (((mask_at >> s) & 1ull) != 0ull)" in corpo, placa
        assert "if (ws > 0.0f)" not in corpo, placa
        assert "|| (l_tot == 0.0f)" not in corpo, placa
        assert "((l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f)" in corpo, placa


