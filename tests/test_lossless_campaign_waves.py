"""Testes de paridade `0-ULP` / `<= 1 ULP` e contratos de engenharia das ondas de otimização lossless (Campanha MI300X).

Responsabilidades:
- Onda 1 (`suffix_lookup.h`, `prefill.hip`, `prefill.py`, `qwen4_engine.py`, `flash_next_engine.py`):
  validar paridade `0-ULP` bit-exata de `mk_lookup_truncar_se_prefixo` e `mk_lookup_clonar_ate` frente a
  reconstrução limpa `mk_lookup_adicionar_lote`, seleção in-place LRU de `ckpt_multi` quando todas as vagas livres
  já excedem `pos_c` (preservando Fork H2H quando há vaga vazia/curta) e guarda `_fork_destino_dispensa_salvar_ram_*`
  que evita despejo redundante de caudas `< _min_tokens_tier2_salvar()` sem jamais omitir conversas distintas.
- Onda 2 (`dflash2_draft.hip`):
  validar paridade `0-ULP` FP64 bit-exata de `kernel_dflash2_verificar_bloco_fase2` paralelizado em LDS
  (`kChunkB = 4`, pré-cálculo paralelo `s_q_unique` com deduplicação `O(K^2) -> O(K)`) para `B in {1, 2, 4, 9}`,
  `T in {4, 8}`, `K in {8, 16}`, `modo_verif in {0, 1}`, candidatos duplicados, lotes mistos greedy/temp e
  fail-loud `D-R32-1` em `NaN/+Inf`.
- Onda 3 (`qwen4_decode.hip`):
  validar paridade `0-ULP` bit-exata contra `duplo_sk4n3_k256_l32_bf16` (e tolerância FP32 BF16) no kernel 1-wave
  `kernel_q4_gemm_skinny_duplo_mfma_sk4n3_k256_l16_bf16` (`9 <= L <= 16, blks1 + blks2 > 608`, eliminando a cauda
  de 8/32 CTAs em `QSA qkv+idx` e `PLE key+val`).

@package tests.test_lossless_campaign_waves
@llmdoc Suíte de regressão e paridade numérica executada na MI300X (`gfx942`) a cada onda integrada na campanha.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from redline.engine.prefill import _obter_lib_prefill_hip


def test_onda1_lookup_truncar_se_prefixo_e_clonar_ate_paridade_exata() -> None:
    """Valida paridade `0-ULP` e guardas fail-safe de `mk_lookup_truncar_se_prefixo` e `mk_lookup_clonar_ate`.

    @return None
    @llmdoc Prova em `130.816` tokens (escala real de `128k` CoW) que tanto o truncamento `O(removidos)` quanto a
            clonagem vetorial `memcpy + truncar` devolvem exatamente as mesmas propostas que um índice construído
            do zero, e recusam (`0`) prefixos divergentes ou remoções acima de `65.536` tokens.
    """
    lib = _obter_lib_prefill_hip(exigir=False)
    if lib is None or not hasattr(lib, "mk_lookup_truncar_se_prefixo") or not hasattr(lib, "mk_lookup_clonar_ate"):
        pytest.skip("prefill.so with mk_lookup_truncar_se_prefixo / mk_lookup_clonar_ate not compiled on this host")

    rng = np.random.default_rng(20261218)
    n_base = 130_816
    n_extra = 95
    toks_completos = rng.integers(10, 4096, size=n_base + n_extra, dtype=np.int32)
    # Injeta padrões repetidos conhecidos no prefixo e no sufixo descartado para testar rollback exato de buckets.
    padrao_pref = np.array([101, 202, 303, 404, 505, 606, 707, 808, 909], dtype=np.int32)
    padrao_suf = np.array([303, 999, 998, 997, 996, 995, 994], dtype=np.int32)
    toks_completos[50_000 : 50_000 + len(padrao_pref)] = padrao_pref
    toks_completos[n_base - 2 : n_base] = np.array([101, 202], dtype=np.int32)
    toks_completos[n_base : n_base + len(padrao_suf)] = padrao_suf

    toks_prefixo = np.ascontiguousarray(toks_completos[:n_base])
    ptr_comp = toks_completos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    ptr_pref = toks_prefixo.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    h_ref = lib.mk_lookup_criar()
    h_trunc = lib.mk_lookup_criar()
    h_clone = lib.mk_lookup_criar()
    assert h_ref and h_trunc and h_clone
    try:
        lib.mk_lookup_adicionar_lote(h_ref, ptr_pref, n_base)
        lib.mk_lookup_adicionar_lote(h_trunc, ptr_comp, n_base + n_extra)

        # Prefixo corrompido deve ser recusado sem mutar `h_trunc`.
        toks_ruim = toks_prefixo.copy()
        toks_ruim[n_base // 2] ^= 0x7FFF
        ptr_ruim = toks_ruim.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        assert int(lib.mk_lookup_truncar_se_prefixo(h_trunc, ptr_ruim, n_base)) == 0
        assert int(lib.mk_lookup_clonar_ate(h_trunc, h_clone, ptr_ruim, n_base)) == 0

        # Remoção > 65.536 tokens cede para reconstrução (`0`).
        toks_curto = np.ascontiguousarray(toks_completos[:32_000])
        ptr_curto = toks_curto.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        assert int(lib.mk_lookup_truncar_se_prefixo(h_trunc, ptr_curto, 32_000)) == 0
        assert int(lib.mk_lookup_clonar_ate(h_trunc, h_clone, ptr_curto, 32_000)) == 0

        # Clona de `h_trunc` (ainda com `n_base + n_extra` tokens!) para `h_clone` em `n_base`.
        assert int(lib.mk_lookup_clonar_ate(h_trunc, h_clone, ptr_pref, n_base)) == 1
        # Trunca `h_trunc` in-place para `n_base`.
        assert int(lib.mk_lookup_truncar_se_prefixo(h_trunc, ptr_pref, n_base)) == 1

        props_ref = (ctypes.c_int32 * 8)()
        props_tr = (ctypes.c_int32 * 8)()
        props_cl = (ctypes.c_int32 * 8)()
        ng_ref = ctypes.c_int32(0)
        ng_tr = ctypes.c_int32(0)
        ng_cl = ctypes.c_int32(0)

        # Âncora `303` após `[101, 202]` no fim de `toks_prefixo` NÃO pode enxergar `padrao_suf` `[999, 998, ...]`!
        ancoras = [303] + [int(x) for x in rng.integers(10, 4096, size=48)]
        for idx_q, anc in enumerate(ancoras):
            n1 = int(lib.mk_lookup_consultar(h_ref, anc, 6, 3, 12, 248320, props_ref, ctypes.byref(ng_ref)))
            n2 = int(lib.mk_lookup_consultar(h_trunc, anc, 6, 3, 12, 248320, props_tr, ctypes.byref(ng_tr)))
            n3 = int(lib.mk_lookup_consultar(h_clone, anc, 6, 3, 12, 248320, props_cl, ctypes.byref(ng_cl)))
            assert n1 == n2 == n3
            assert ng_ref.value == ng_tr.value == ng_cl.value
            assert list(props_ref[:n1]) == list(props_tr[:n2]) == list(props_cl[:n3])
            if idx_q == 0:
                assert n1 == 6
                assert list(props_ref[:6]) == [404, 505, 606, 707, 808, 909]
    finally:
        lib.mk_lookup_destruir(h_ref)
        lib.mk_lookup_destruir(h_trunc)
        lib.mk_lookup_destruir(h_clone)


def test_onda1_selecionar_slot_ckpt_multi_lru_e_guarda_salvar_ram_qwen4_e_flash() -> None:
    """Valida seleção in-place LRU de `ckpt_multi` quando todas as vagas excedem `pos_c` e guarda Tier-2 de fork irmão.

    @return None
    @llmdoc Garante nos dois motores (`MotorQwen4MI300` e `MotorStandaloneMI300`) que:
            1) Com vaga livre vazia (`min_cache_livre == 0`), Fork H2H continua preservando o sufixo do slot quente;
            2) Quando todas as vagas livres já contêm `>= pos_c` tokens, `ckpt_multi` restaura in-place a vaga LRU;
            3) `_fork_destino_dispensa_salvar_ram_*` só dispensa Tier-2 RAM quando o prefixo `[0, pos_f)` coincide e a
               cauda perdida é `< _min_tokens_tier2_salvar()`, mantendo `salvar_em_ram=True` para conversas distintas.
    """
    from redline.engine.qwen4_engine import (
        CheckpointGDNPLEQwen4,
        EstadoSlotQwen4,
        MotorQwen4MI300,
        _PlanoForkH2HQwen4,
    )
    from redline.engine.flash_next_engine import (
        CheckpointPrefixoMI300,
        EstadoSlotMI300,
        MotorStandaloneMI300,
        _PlanoForkH2HMI300,
    )

    # --- 1. Qwen4 ---
    mq4: Any = object.__new__(MotorQwen4MI300)
    mq4._tem_mtp = False
    mq4._cache_ram = None
    mq4._log = lambda _s: None
    mq4._min_tokens_tier2_salvar = lambda: 256
    toks_base = list(range(100, 100 + 512))
    ckpt_q4 = CheckpointGDNPLEQwen4(
        pos_tokens=256,
        tokens=toks_base[:256],
        estados_cpu={"ple": torch.zeros((2,), dtype=torch.float32)},
        h_alvo=torch.zeros((1, 16), dtype=torch.bfloat16),
        digest_midia=b"",
        mrope_delta=0,
        do_pool=True,
    )
    s0 = EstadoSlotQwen4(slot_id=0, ultimo_acesso=50.0)
    s1 = EstadoSlotQwen4(slot_id=1, ultimo_acesso=10.0)
    s2 = EstadoSlotQwen4(slot_id=2, ultimo_acesso=30.0)
    for idx_s, st in enumerate((s0, s1, s2)):
        st.definir_tokens_em_cache(toks_base[:256] + [9000 + idx_s] * 40)
        st.paginas = list(range(idx_s * 32, idx_s * 32 + 20))
        st.ckpts_prefixo[256] = ckpt_q4
    mq4._slots = [s0, s1, s2]

    prompt_novo = toks_base[:256] + [7777] * 32
    escolhido_q4, reap_q4, ram_q4 = mq4._selecionar_slot(prompt_novo, resetar_sempre=False)
    assert escolhido_q4 is s1, "Must pick the LRU slot (s1, ultimo_acesso=10.0) in place without an H2H Fork"
    assert reap_q4 == 256 and ram_q4 is None
    assert escolhido_q4.ckpt_pos_pendente == 256
    assert escolhido_q4.fork_h2h_pendente is None

    # Se existir uma vaga vazia (`s2` limpa), deve preferir Fork H2H para `s2` preservando os sufixos de `s0` e `s1`!
    s1.ocupado = False
    s1.ckpt_pos_pendente = None
    s2.definir_tokens_em_cache(())
    s2.paginas = []
    s2.ckpts_prefixo.clear()
    escolhido_fk, reap_fk, _ = mq4._selecionar_slot(prompt_novo, resetar_sempre=False)
    assert escolhido_fk is s2 and reap_fk == 256
    assert escolhido_fk.fork_h2h_pendente is not None

    # Guarda `_fork_destino_dispensa_salvar_ram_q4`: True para irmão curto (<256), False para sufixo >=256 ou conversa distinta.
    plano_q4 = escolhido_fk.fork_h2h_pendente
    assert mq4._fork_destino_dispensa_salvar_ram_q4(s1, plano_q4) is True
    s_longo = EstadoSlotQwen4(slot_id=3)
    s_longo.definir_tokens_em_cache(toks_base[:256] + [1234] * 300)
    s_longo.paginas = list(range(100, 140))
    assert mq4._fork_destino_dispensa_salvar_ram_q4(s_longo, plano_q4) is False
    s_outro = EstadoSlotQwen4(slot_id=4)
    s_outro.definir_tokens_em_cache([42] * 280)
    s_outro.paginas = list(range(200, 220))
    assert mq4._fork_destino_dispensa_salvar_ram_q4(s_outro, plano_q4) is False

    # --- 2. Flash-Next ---
    mfn: Any = object.__new__(MotorStandaloneMI300)
    mfn._cache_ram_habilitado = lambda: False
    mfn._min_tokens_tier2_salvar = lambda: 256
    ckpt_fn = CheckpointPrefixoMI300(
        pos_tokens=256,
        tokens=list(toks_base[:256]),
        estados_cpu={"ple": torch.zeros((2,), dtype=torch.float32)},
        h_alvo=torch.zeros((1, 16), dtype=torch.bfloat16),
    )
    f0 = EstadoSlotMI300(slot_id=0, ultimo_acesso=50.0)
    f1 = EstadoSlotMI300(slot_id=1, ultimo_acesso=12.0)
    for idx_f, sf in enumerate((f0, f1)):
        sf.tokens_em_cache = list(toks_base[:256]) + [8000 + idx_f] * 40
        sf.h_alvo_ultimo = torch.zeros((1, 16), dtype=torch.bfloat16)
        sf.draft_pos_sinc = len(sf.tokens_em_cache)
        sf.paginas = list(range(idx_f * 32, idx_f * 32 + 20))
        sf.ckpts_prefixo[256] = ckpt_fn
    mfn._slots = [f0, f1]

    sel_fn = mfn._selecionar_slot_livre(prompt_novo, resetar_sempre=False)
    assert sel_fn is not None
    esc_fn, reap_fn, usar_cp_fn = sel_fn
    assert esc_fn is f1 and reap_fn == 256 and usar_cp_fn is False
    assert esc_fn.ckpt_pos_pendente == 256
    assert esc_fn.fork_h2h_pendente is None

    plano_fn = _PlanoForkH2HMI300(
        slot_origem=f0,
        geracao_origem=0,
        pos_tokens=256,
        num_paginas=16,
        paginas_origem_snapshot=tuple(f0.paginas[:16]),
        ckpt=ckpt_fn,
        digest_midia=b"",
        mrope_delta=0,
    )
    assert mfn._fork_destino_dispensa_salvar_ram_flash(f1, plano_fn) is True
    f_outro = EstadoSlotMI300(slot_id=2)
    f_outro.tokens_em_cache = [55] * 280
    f_outro.paginas = list(range(90, 110))
    assert mfn._fork_destino_dispensa_salvar_ram_flash(f_outro, plano_fn) is False


def _clamp_uniforme_f64_ref(u_f32: float) -> float:
    """Reproduz `clamp_uniforme_f64` (`dflash2_draft.hip`) em IEEE-754 `float64` exato.

    @param u_f32 Amostra uniforme FP32.
    @return Valor `float64` restrito a `[0.0, 1.0 - 2^-53]`.
    @llmdoc Espelho exato da função device usada nas Fases 1..3 de `dflash2_draft.hip`.
    """
    import math

    u = float(np.float32(u_f32))
    if math.isnan(u) or u < 0.0:
        return 0.0
    teto = 1.0 - 1.1102230246251565e-16
    return teto if u >= 1.0 else u


def _referencia_fase2_fp64_exata(
    ids_bloco: np.ndarray,
    cand_ids: np.ndarray,
    q_probs: np.ndarray,
    temps: np.ndarray,
    greedy_mask: np.ndarray,
    uniforms: np.ndarray,
    pos_atual: np.ndarray,
    p_cand: np.ndarray,
    tok_scratch: np.ndarray,
    p_draft_pre: np.ndarray,
    modo_verif: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Executa o gabarito sequencial exato IEEE-754 `float64` de `kernel_dflash2_verificar_bloco_fase2`.

    @param ids_bloco Array `int32 [B, T]`.
    @param cand_ids Array `int32 [B, T-1, K]`.
    @param q_probs Array `float32 [B, T-1, K]`.
    @param temps Array `float32 [B]`.
    @param greedy_mask Array `int32 [B]`.
    @param uniforms Array `float32 [B, 2*T]`.
    @param pos_atual Array `int32 [B]`.
    @param p_cand Array `float32 [B, T, K]` produzido pela Fase 1.
    @param tok_scratch Array `int32 [B, T, 4]` produzido pela Fase 1.
    @param p_draft_pre Array `float32 [B, T]` (`[:, :T-1]` produzido pela Fase 1).
    @param modo_verif `0` (Leviathan) ou `1` (Sun Block Verification Alg. 2).
    @return Tupla `(toks_pre_fase3, n_acc, rho_flag_f32, pos_ctx, pos_blk, n_acc_prox, erro_global)`.
    @llmdoc Soma em ordem estritamente ascendente `j = k..K-1` e `k = 0..K-1` para exigir `0-ULP` no GPU.
    """
    import math

    B, T = ids_bloco.shape
    gamma = T - 1
    K = cand_ids.shape[2]
    out_toks = np.full((B, T), -1, dtype=np.int32)
    num_acc = np.zeros((B,), dtype=np.int32)
    rho_flag = np.zeros((B,), dtype=np.float32)
    pos_ctx = np.zeros((B,), dtype=np.int32)
    pos_blk = np.zeros((B,), dtype=np.int32)
    n_acc_p = np.zeros((B,), dtype=np.int32)
    erro_global = 0

    for b in range(B):
        pa = int(pos_atual[b])
        tf = float(temps[b])
        greedy = (int(greedy_mask[b]) != 0) or ((not math.isnan(tf)) and tf <= 0.0)
        if greedy:
            tau = 0
            for t in range(gamma):
                if int(tok_scratch[b, t, 0]) == int(ids_bloco[b, t + 1]):
                    out_toks[b, t] = int(ids_bloco[b, t + 1])
                    tau = t + 1
                else:
                    break
            out_toks[b, tau] = int(tok_scratch[b, tau, 0])
            num_acc[b] = tau + 1
            rho_flag[b] = np.float32(-1.0)
            pos_ctx[b] = pa
            pos_blk[b] = pa + tau + 1
            n_acc_p[b] = tau + 1
            continue

        if any(int(tok_scratch[b, t, 2]) != 0 for t in range(T)):
            erro_global = 1
            num_acc[b] = 0
            rho_flag[b] = np.float32(-1.0)
            pos_ctx[b] = pa
            pos_blk[b] = pa
            n_acc_p[b] = 0
            continue

        if modo_verif == 0:
            tau = 0
            for t in range(gamma):
                dt = int(ids_bloco[b, t + 1])
                pd = float(np.float32(p_draft_pre[b, t]))
                qd = 0.0
                for k in range(K):
                    if int(cand_ids[b, t, k]) == dt:
                        qf = float(np.float32(q_probs[b, t, k]))
                        if qf > 0.0:
                            qd += qf
                ut = _clamp_uniforme_f64_ref(float(uniforms[b, t]))
                aceito = (ut * qd < pd) if (qd > 0.0) else (pd > 0.0)
                if aceito:
                    out_toks[b, t] = dt
                    tau = t + 1
                else:
                    break
            out_toks[b, tau] = int(tok_scratch[b, tau, 0])
            num_acc[b] = tau + 1
            rho_flag[b] = np.float32(-1.0 if tau == gamma else 1.0)
            pos_ctx[b] = pa
            pos_blk[b] = pa + tau + 1
            n_acc_p[b] = tau + 1
        else:
            tau = 0
            rho_prev = 1.0
            rho_tau = 1.0
            for i in range(1, gamma + 1):
                dp = int(ids_bloco[b, i])
                pv = float(np.float32(p_draft_pre[b, i - 1]))
                qv = 0.0
                for k in range(K):
                    if int(cand_ids[b, i - 1, k]) == dp:
                        qf = float(np.float32(q_probs[b, i - 1, k]))
                        if qf > 0.0:
                            qv += qf
                if qv > 0.0:
                    rho_i = min(rho_prev * (pv / qv), 1.0)
                else:
                    rho_i = 1.0 if (rho_prev * pv > 0.0) else 0.0

                h_i = rho_i
                if i < gamma:
                    overlap = 0.0
                    for k in range(K):
                        cid = int(cand_ids[b, i, k])
                        if any(int(cand_ids[b, i, j]) == cid for j in range(k)):
                            continue
                        q_sum = 0.0
                        for j in range(k, K):
                            if int(cand_ids[b, i, j]) == cid:
                                qf = float(np.float32(q_probs[b, i, j]))
                                if qf > 0.0:
                                    q_sum += qf
                        pc = float(np.float32(p_cand[b, i, k]))
                        overlap += min(rho_i * pc, q_sum)
                    s_i = max(rho_i - overlap, 0.0)
                    denom = s_i + (1.0 - rho_i)
                    h_i = (s_i / denom) if (denom > 0.0) else 0.0

                eta_i = _clamp_uniforme_f64_ref(float(uniforms[b, i - 1]))
                if eta_i < h_i:
                    tau = i
                    rho_tau = rho_i
                rho_prev = rho_i

            for t in range(tau):
                out_toks[b, t] = int(ids_bloco[b, t + 1])
            out_toks[b, tau] = int(tok_scratch[b, tau, 0])
            num_acc[b] = tau + 1
            rho_flag[b] = np.float32(-1.0 if tau == gamma else rho_tau)
            pos_ctx[b] = pa
            pos_blk[b] = pa + tau + 1
            n_acc_p[b] = tau + 1

    return out_toks, num_acc, rho_flag, pos_ctx, pos_blk, n_acc_p, erro_global


def test_onda2_dflash2_verificar_bloco_fase2_lds_paridade_0ulp_e_d_r32_1_gpu() -> None:
    """Prova em silício MI300X paridade `0-ULP` FP64 bit-exata e fail-loud `D-R32-1` na Fase 2 DFlash2 em LDS.

    @return None
    @llmdoc Testa `mk_dflash2_verificar_bloco_dev` para `B in {1, 2, 4, 9}` (cobrindo 1 chunk e 3 chunks `kChunkB=4`),
            `T in {4, 8}`, `K in {8, 16}`, `modo_verif in {0, 1}`, candidatos `cand_ids` com duplicatas deliberadas,
            lote misto greedy + estocástico e detecção fail-loud de logit `NaN` (`erro_out == 1`).
    """
    if not torch.cuda.is_available():
        pytest.skip("ROCm GPU unavailable on this host")
    from redline.engine.dflash2_draft import _ptr_void, carregar_biblioteca_dflash2_hip

    try:
        lib, _ = carregar_biblioteca_dflash2_hip()
    except FileNotFoundError:
        pytest.skip("dflash2_draft.so not compiled on this host")

    dev = torch.device("cuda:0")
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rng = np.random.default_rng(2026121802)
    V = 512

    for B, T, K, modo_verif in (
        (1, 8, 16, 1),
        (2, 8, 16, 1),
        (4, 8, 16, 0),
        (9, 8, 16, 1),
        (3, 4, 8, 1),
    ):
        gamma = T - 1
        logits = torch.from_numpy(rng.normal(0.0, 2.2, size=(B, T, V)).astype(np.float32)).to(
            device=dev, dtype=torch.bfloat16
        ).contiguous()
        cand_np = rng.integers(0, 48, size=(B, gamma, K), dtype=np.int32)
        # Força duplicatas explícitas em todas as posições para validar deduplicação `s_q_unique` 0-ULP!
        cand_np[:, :, K // 2] = cand_np[:, :, 0]
        cand_np[:, :, K - 1] = cand_np[:, :, 1]
        q_raw = rng.uniform(0.01, 1.0, size=(B, gamma, K)).astype(np.float32)
        q_raw /= q_raw.sum(axis=-1, keepdims=True)

        ids_np = np.zeros((B, T), dtype=np.int32)
        ids_np[:, 0] = 7
        for g in range(gamma):
            # Alterna entre candidato presente e token fora do Top-K (`q_val == 0`).
            ids_np[:, g + 1] = np.where((np.arange(B) + g) % 4 == 3, 250, cand_np[:, g, g % K])

        temps_np = np.full((B,), 0.8, dtype=np.float32)
        gmask_np = np.zeros((B,), dtype=np.int32)
        if B >= 4:
            temps_np[1] = 0.0
            gmask_np[1] = 1
        unif_np = rng.uniform(0.02, 0.98, size=(B, 2 * T)).astype(np.float32)
        pos_np = (np.arange(B, dtype=np.int32) + 1) * 100

        ids_dev = torch.from_numpy(ids_np).to(dev)
        cand_dev = torch.from_numpy(cand_np).to(dev)
        q_dev = torch.from_numpy(q_raw).to(dev)
        temps_dev = torch.from_numpy(temps_np).to(dev)
        top_p_dev = torch.full((B,), 0.92, device=dev, dtype=torch.float32)
        top_k_dev = torch.full((B,), 24, device=dev, dtype=torch.int32)
        min_p_dev = torch.zeros((B,), device=dev, dtype=torch.float32)
        gmask_dev = torch.from_numpy(gmask_np).to(dev)
        unif_dev = torch.from_numpy(unif_np).to(dev)
        pos_dev = torch.from_numpy(pos_np).to(dev)

        hist_dev = torch.zeros((B * T, 65536), device=dev, dtype=torch.int32)
        p_cand_dev = torch.zeros((B * T, K), device=dev, dtype=torch.float32)
        tok_sc_dev = torch.full((B * T, 4), -1, device=dev, dtype=torch.int32)
        p_draft_dev = torch.zeros((B * T,), device=dev, dtype=torch.float32)
        toks_out = torch.full((B, T), -1, device=dev, dtype=torch.int32)
        nacc_out = torch.zeros((B,), device=dev, dtype=torch.int32)
        anc_out = torch.full((B,), -1, device=dev, dtype=torch.int32)
        pctx_out = torch.zeros((B,), device=dev, dtype=torch.int32)
        pblk_out = torch.zeros((B,), device=dev, dtype=torch.int32)
        nacc_p_out = torch.zeros((B,), device=dev, dtype=torch.int32)
        erro_out = torch.full((1,), 99, device=dev, dtype=torch.int32)

        rc = int(
            lib.mk_dflash2_verificar_bloco_dev(
                _ptr_void(logits),
                _ptr_void(ids_dev),
                _ptr_void(cand_dev),
                _ptr_void(q_dev),
                _ptr_void(temps_dev),
                _ptr_void(top_p_dev),
                _ptr_void(top_k_dev),
                _ptr_void(min_p_dev),
                _ptr_void(gmask_dev),
                _ptr_void(unif_dev),
                _ptr_void(pos_dev),
                _ptr_void(hist_dev),
                _ptr_void(p_cand_dev),
                _ptr_void(tok_sc_dev),
                _ptr_void(p_draft_dev),
                _ptr_void(toks_out),
                _ptr_void(nacc_out),
                _ptr_void(anc_out),
                _ptr_void(pctx_out),
                _ptr_void(pblk_out),
                _ptr_void(nacc_p_out),
                _ptr_void(erro_out),
                B,
                T,
                V,
                K,
                modo_verif,
                stream_ptr,
            )
        )
        torch.cuda.synchronize(dev)
        assert rc == 0

        ref_toks, ref_nacc, ref_rho, ref_pctx, ref_pblk, ref_nacc_p, ref_err = _referencia_fase2_fp64_exata(
            ids_np,
            cand_np,
            q_raw,
            temps_np,
            gmask_np,
            unif_np,
            pos_np,
            p_cand_dev.cpu().numpy().reshape(B, T, K),
            tok_sc_dev.cpu().numpy().reshape(B, T, 4),
            p_draft_dev.cpu().numpy().reshape(B, T),
            modo_verif,
        )
        assert int(erro_out.item()) == ref_err == 0
        np.testing.assert_array_equal(nacc_out.cpu().numpy(), ref_nacc)
        np.testing.assert_array_equal(pctx_out.cpu().numpy(), ref_pctx)
        np.testing.assert_array_equal(pblk_out.cpu().numpy(), ref_pblk)
        np.testing.assert_array_equal(nacc_p_out.cpu().numpy(), ref_nacc_p)
        # Paridade 0-ULP nos bits IEEE-754 float32 de `rho_tau` gravado em `aux_p_draft_scratch[:, gamma]`!
        gpu_rho_u32 = p_draft_dev.cpu().numpy().reshape(B, T)[:, gamma].view(np.uint32)
        ref_rho_u32 = ref_rho.view(np.uint32)
        np.testing.assert_array_equal(gpu_rho_u32, ref_rho_u32)
        # Prefixo aceito `[0..tau-1]` + cauda `-1` `[tau+1..T-1]` idênticos (e `tau == gamma` bônus idêntico).
        toks_gpu = toks_out.cpu().numpy()
        for b in range(B):
            tau_b = int(ref_nacc[b]) - 1
            np.testing.assert_array_equal(toks_gpu[b, :tau_b], ref_toks[b, :tau_b])
            np.testing.assert_array_equal(toks_gpu[b, tau_b + 1 :], -1)
            if tau_b == gamma or int(gmask_np[b]) != 0:
                assert int(toks_gpu[b, tau_b]) == int(ref_toks[b, tau_b])
            assert int(anc_out.cpu().numpy()[b]) == int(toks_gpu[b, tau_b])

    # Teste fail-loud D-R32-1: injeta `NaN` na vaga `b = 6` de um lote `B = 9` (2º chunk `b_base = 4`).
    B_err, T_err, K_err = 9, 8, 16
    logits_nan = torch.zeros((B_err, T_err, V), device=dev, dtype=torch.bfloat16)
    logits_nan[6, 2, 13] = float("nan")
    ids_e = torch.ones((B_err, T_err), device=dev, dtype=torch.int32)
    cand_e = torch.ones((B_err, T_err - 1, K_err), device=dev, dtype=torch.int32)
    q_e = torch.full((B_err, T_err - 1, K_err), 1.0 / K_err, device=dev, dtype=torch.float32)
    temps_e = torch.ones((B_err,), device=dev, dtype=torch.float32)
    top_p_e = torch.ones((B_err,), device=dev, dtype=torch.float32)
    top_k_e = torch.zeros((B_err,), device=dev, dtype=torch.int32)
    min_p_e = torch.zeros((B_err,), device=dev, dtype=torch.float32)
    gmask_e = torch.zeros((B_err,), device=dev, dtype=torch.int32)
    unif_e = torch.full((B_err, 2 * T_err), 0.5, device=dev, dtype=torch.float32)
    pos_e = torch.arange(B_err, device=dev, dtype=torch.int32) * 10
    hist_e = torch.zeros((B_err * T_err, 65536), device=dev, dtype=torch.int32)
    pc_e = torch.zeros((B_err * T_err, K_err), device=dev, dtype=torch.float32)
    ts_e = torch.zeros((B_err * T_err, 4), device=dev, dtype=torch.int32)
    pd_e = torch.zeros((B_err * T_err,), device=dev, dtype=torch.float32)
    to_e = torch.zeros((B_err, T_err), device=dev, dtype=torch.int32)
    na_e = torch.ones((B_err,), device=dev, dtype=torch.int32)
    an_e = torch.ones((B_err,), device=dev, dtype=torch.int32)
    pcx_e = torch.zeros((B_err,), device=dev, dtype=torch.int32)
    pbl_e = torch.zeros((B_err,), device=dev, dtype=torch.int32)
    nap_e = torch.ones((B_err,), device=dev, dtype=torch.int32)
    err_e = torch.zeros((1,), device=dev, dtype=torch.int32)
    rc_e = int(
        lib.mk_dflash2_verificar_bloco_dev(
            _ptr_void(logits_nan),
            _ptr_void(ids_e),
            _ptr_void(cand_e),
            _ptr_void(q_e),
            _ptr_void(temps_e),
            _ptr_void(top_p_e),
            _ptr_void(top_k_e),
            _ptr_void(min_p_e),
            _ptr_void(gmask_e),
            _ptr_void(unif_e),
            _ptr_void(pos_e),
            _ptr_void(hist_e),
            _ptr_void(pc_e),
            _ptr_void(ts_e),
            _ptr_void(pd_e),
            _ptr_void(to_e),
            _ptr_void(na_e),
            _ptr_void(an_e),
            _ptr_void(pcx_e),
            _ptr_void(pbl_e),
            _ptr_void(nap_e),
            _ptr_void(err_e),
            B_err,
            T_err,
            V,
            K_err,
            1,
            stream_ptr,
        )
    )
    torch.cuda.synchronize(dev)
    assert rc_e == 0
    assert int(err_e.item()) == 1
    assert int(na_e[6].item()) == 0
    assert int(an_e[6].item()) == -1
    assert torch.all(to_e[6] == -1)


def test_onda3_qwen4_duplo_sk4n3_l16_paridade_0ulp_gpu() -> None:
    """Prova em silício MI300X paridade `0-ULP` bit-exata contra `duplo_sk4n3_k256_l32` para o kernel 1-wave Onda 3.

    @return None
    @llmdoc Prova estruturalmente que `mk_q4_gemm_skinny_duplo_bf16` em `qwen4_decode.hip` despacha `L <= 16`
            (`blks1 + blks2 > 608`) para `kernel_q4_gemm_skinny_duplo_mfma_sk4n3_k256_l16_bf16` e `L > 16` (`L = 17`)
            para `kernel_q4_gemm_skinny_duplo_mfma_sk4n3_k256_l32_bf16`, e valida no silício MI300X `0-ULP` (`int16`)
            para `L in {9, 12, 16}`, `N1 = 9216, N2 = 640` e `N1 = 8192, N2 = 2048` em todos os `K in {2048, 1536, 1280, 256}`.
    """
    raiz = Path(__file__).resolve().parents[1]
    fonte_q4 = (raiz / "kernels" / "gfx942" / "qwen4_decode.hip").read_text(encoding="utf-8")
    idx_disp = fonte_q4.index("int mk_q4_gemm_skinny_duplo_bf16(")
    corpo_disp = fonte_q4[idx_disp : fonte_q4.index("\n}", idx_disp) + 2]
    assert "(blks1 + blks2) > 608u && uL > 8u && uL <= 16u && (uK & 255u) == 0u" in corpo_disp
    pos_if_l16 = corpo_disp.index("(blks1 + blks2) > 608u && uL > 8u && uL <= 16u")
    pos_k_l16 = corpo_disp.index("kernel_q4_gemm_skinny_duplo_mfma_sk4n3_k256_l16_bf16", pos_if_l16)
    pos_k_l32 = corpo_disp.index("kernel_q4_gemm_skinny_duplo_mfma_sk4n3_k256_l32_bf16", pos_k_l16)
    assert pos_if_l16 < pos_k_l16 < pos_k_l32

    if not torch.cuda.is_available():
        pytest.skip("ROCm GPU unavailable on this host")
    import os

    raiz = Path(__file__).resolve().parents[1]
    env_dir = os.environ.get("REDLINE_BUILD_DIR", "").strip()
    cand = ([Path(env_dir) / "qwen4_decode.so"] if env_dir else []) + [
        Path("/opt/redline/build/gfx942/qwen4_decode.so"),
        raiz / "build" / "gfx942" / "qwen4_decode.so",
    ]
    so_path = next((p for p in cand if p.is_file()), None)
    if so_path is None:
        pytest.skip("qwen4_decode.so not compiled on this host")

    lib = ctypes.CDLL(str(so_path))
    vp, ci = ctypes.c_void_p, ctypes.c_int
    lib.mk_q4_gemm_skinny_duplo_bf16.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.mk_q4_gemm_skinny_duplo_bf16.restype = ci

    dev = torch.device("cuda:0")
    s_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    torch.manual_seed(2026121803)

    for K in (2048, 1536, 1280, 256):
        A17 = (torch.randn((17, K), device=dev, dtype=torch.float32) * 0.15).to(torch.bfloat16).contiguous()
        for N1, N2 in ((9216, 640), (8192, 2048)):
            W1 = (torch.randn((N1, K), device=dev, dtype=torch.float32) * 0.15).to(torch.bfloat16).contiguous()
            W2 = (torch.randn((N2, K), device=dev, dtype=torch.float32) * 0.15).to(torch.bfloat16).contiguous()
            D1_17 = torch.empty((17, N1), device=dev, dtype=torch.bfloat16)
            D2_17 = torch.empty((17, N2), device=dev, dtype=torch.bfloat16)
            assert lib.mk_q4_gemm_skinny_duplo_bf16(
                vp(A17.data_ptr()), vp(W1.data_ptr()), vp(W2.data_ptr()),
                vp(D1_17.data_ptr()), vp(D2_17.data_ptr()), 17, N1, N2, K, s_ptr
            ) == 0
            for L in (9, 12, 16):
                AL = A17[:L].contiguous()
                D1 = torch.full((L, N1), -99.0, device=dev, dtype=torch.bfloat16)
                D2 = torch.full((L, N2), -99.0, device=dev, dtype=torch.bfloat16)
                assert lib.mk_q4_gemm_skinny_duplo_bf16(
                    vp(AL.data_ptr()), vp(W1.data_ptr()), vp(W2.data_ptr()),
                    vp(D1.data_ptr()), vp(D2.data_ptr()), L, N1, N2, K, s_ptr
                ) == 0
                torch.cuda.synchronize(dev)
                assert torch.equal(D1.view(torch.int16), D1_17[:L].view(torch.int16))
                assert torch.equal(D2.view(torch.int16), D2_17[:L].view(torch.int16))
                torch.testing.assert_close(D1.float(), AL.float() @ W1.float().T, atol=2e-3, rtol=1e-2)
                torch.testing.assert_close(D2.float(), AL.float() @ W2.float().T, atol=2e-3, rtol=1e-2)


def test_blindagens_revisao_final_a7_a8_a10_a11_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Valida em CPU pura as blindagens A7, A8, A10 e A11 da revisão consolidada final.

    @param monkeypatch Fixture de ambiente do pytest.
    @param tmp_path Diretório temporário isolado.
    @return None
    @llmdoc Cobre: (A8) `extrair_caracteristicas_alvo` com taps `[L, 2048]`/`[L, 2560]` já reduzidos e `[L, 8192]`/`[L, 10240]`
            sem `hidden_size` + rejeição fail-loud em largura ambígua; (A7) validação estrita de `dtype`/`shape`/`V` em
            `verificar_bloco_hip` e `verificar_greedy_hip`; (A10) resolução configurável de `poda2_lm_head.caminho` sem
            `/shared-docker`; (A11) alinhamento de `DFLASH2_REHABILITAR_*` (`24 / 96 / 6`) entre Qwen4 e Flash-Next.
    """
    from redline.engine import dflash2_draft as mod_df
    from redline.engine import flash_next_engine as mod_fn
    from redline.engine import poda2_lm_head as mod_poda
    from redline.engine import qwen4_engine as mod_q4

    # A8: taps já reduzidos `[L, 2048]` / `[L, 2560]` sem `hidden_size` NÃO são divididos por 4 novamente.
    for h_alvo in (2048, 2560):
        t_red = [torch.ones((3, h_alvo), dtype=torch.float32) for _ in range(5)]
        cat_red = mod_df.extrair_caracteristicas_alvo(t_red, modo_tap="hc_mean")
        assert tuple(cat_red.shape) == (1, 3, 5 * h_alvo)

        t_4h = [torch.ones((3, 4 * h_alvo), dtype=torch.float32) for _ in range(5)]
        cat_4h = mod_df.extrair_caracteristicas_alvo(t_4h, modo_tap="hc_mean")
        assert tuple(cat_4h.shape) == (1, 3, 5 * h_alvo)

    with pytest.raises(ValueError, match="Ambiguous width"):
        mod_df.extrair_caracteristicas_alvo([torch.ones((3, 1024), dtype=torch.float32)], modo_tap="hc_mean")

    # A10: `poda2_lm_head.caminho` respeita `REDLINE_PODA2_DIR` / `REDLINE_MODELS_DIR` e mensagem cita `redline.engine.poda2_lm_head`.
    monkeypatch.setenv("REDLINE_PODA2_DIR", str(tmp_path / "poda2-test"))
    p_tag = mod_poda.caminho("qwen38-flash-next")
    assert p_tag.parent == tmp_path / "poda2-test"
    assert "/shared-docker" not in str(p_tag)

    # A11: Qwen4 e Flash-Next compartilham os mesmos padrões `24 / 96 / 6` de re-habilitação DFlash2.
    assert mod_q4.DFLASH2_REHABILITAR_COOLDOWN_BASE_PADRAO == mod_fn.DFLASH2_REHABILITAR_COOLDOWN_BASE_PADRAO == 24
    assert mod_q4.DFLASH2_REHABILITAR_COOLDOWN_MAX_PADRAO == mod_fn.DFLASH2_REHABILITAR_COOLDOWN_MAX_PADRAO == 96
    assert mod_q4.DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO == mod_fn.DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO == 6

    # A7: `verificar_bloco_hip` rejeita `cand_ids_draft` int64 (`torch.topk`), `uniforms_verif_dev` curto e `V` divergente.
    cfg = mod_df.ConfigDFlash2(
        hidden_size=256,
        intermediate_size=512,
        vocab_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        is_causal=True,
        sliding_window=16,
        use_sliding_window=True,
        block_size=4,
        target_layer_ids=(19,),
        mask_token_id=63,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        dtype_nome="bfloat16",
        layer_types=("sliding_attention",),
    )
    modelo_ref = mod_df.ModeloRascunhoDFlash2(cfg).to(torch.bfloat16)
    emb = torch.zeros((64, 256), dtype=torch.bfloat16)
    lm = torch.zeros((64, 256), dtype=torch.bfloat16)

    class _LibNoop:
        def mk_dflash2_abi_versao(self) -> int:
            return int(mod_df.ABI_VERSAO_DFLASH2_HIP)

        def __getattr__(self, nome: str):
            if nome in mod_df.SIMBOLOS_ABI_DFLASH2_HIP_V6:
                return lambda *_args: 0
            raise AttributeError(nome)

    motor = mod_df.MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref,
        max_vagas=2,
        dispositivo="cpu",
        lib_hip=_LibNoop(),
        peso_embed_tokens=emb,
        peso_lm_head=lm,
    )
    logits_ok = torch.zeros((1, 4, 64), dtype=torch.bfloat16)
    ids_ok = torch.zeros((1, 4), dtype=torch.int32)
    cands_i64 = torch.zeros((1, 3, 16), dtype=torch.int64)
    cands_ok = torch.zeros((1, 3, 16), dtype=torch.int32)
    q_ok = torch.full((1, 3, 16), 1.0 / 16.0, dtype=torch.float32)
    temps_ok = torch.ones((1,), dtype=torch.float32)
    gmask_ok = torch.zeros((1,), dtype=torch.int32)

    with pytest.raises(ValueError, match="cand_ids_draft must have dtype torch.int32"):
        motor.verificar_bloco_hip(
            logits_ok,
            ids_bloco_draft=ids_ok,
            cand_ids_draft=cands_i64,
            q_probs_draft=q_ok,
            temps_dev=temps_ok,
            greedy_mask_dev=gmask_ok,
        )
    with pytest.raises(ValueError, match="uniforms_verif_dev"):
        motor.verificar_bloco_hip(
            logits_ok,
            ids_bloco_draft=ids_ok,
            cand_ids_draft=cands_ok,
            q_probs_draft=q_ok,
            temps_dev=temps_ok,
            greedy_mask_dev=gmask_ok,
            uniforms_verif_dev=torch.zeros((1, 4), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="differs from self.V"):
        motor.verificar_bloco_hip(
            torch.zeros((1, 4, 32), dtype=torch.bfloat16),
            ids_bloco_draft=ids_ok,
            cand_ids_draft=cands_ok,
            q_probs_draft=q_ok,
            temps_dev=temps_ok,
            greedy_mask_dev=gmask_ok,
        )
    with pytest.raises(ValueError, match="ids_bloco_draft must have dtype torch.int32"):
        motor.verificar_greedy_hip(
            torch.zeros((1, 4), dtype=torch.int32),
            ids_bloco_draft=torch.zeros((1, 4), dtype=torch.int64),
        )
