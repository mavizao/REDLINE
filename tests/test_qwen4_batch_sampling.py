"""Testes CPU da Frente F1-Qwen4: Mega-Grafo `B = 1..8` em `temp > 0` (Leviathan `δ = 0` em GPU + Overlap Host-GPU)
e buckets intermediários sem pad (`B = 1..8`) no `MotorQwen4MI300` (ABI v17).

@package megakernel.tests
@llmdoc Roda 100% em CPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`) sem tocar em GPU.
        Valida: (1) contrato ABI v17 e 57 símbolos `mk_q4_*` (0 `ds_bpermute`, 0 `REDLINE_EXP_`); (2) buckets intermediários
        `B = 1..8` e `MK_QWEN4_BUCKETS_LOTE`; (3) normalização segura de `top_k` antes de `u32`; (4) fail-loud D-R32-1
        em `NaN`, `+Inf` e massa nula (kernel emulado, fallback Python e validação D2H do Mega-Grafo); (5) empate BF16
        exato na fronteira por menor índice `v`; (6) distribuição marginal exata Leviathan `δ = 0` via Monte Carlo;
        (7) lote misto greedy + `temp > 0` (`usar_spec=True/False`) + vaga dummy com rollback idêntico; e (8) fluxo
        Mega-Grafo `B=1` e Lote `B=3/5/6/7` em `temp > 0` com Overlap Host-GPU, seeds frescas e telemetria `/api/estado`.
"""

from __future__ import annotations

import ctypes
import math
import queue
import random
import re
import struct
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from redline.engine.qwen4_engine import (
    BUCKETS_LOTE_QWEN4,
    EOS_PLE,
    MAX_B_LOTE_QWEN4,
    PASSOS_DRAFT_MTP,
    QWEN4_DECODE_ABI_VERSAO,
    T_PASSO_MTP,
    VOCAB_QWEN4,
    EstadoSlotQwen4,
    MotorQwen4MI300,
    _TrabalhoQwen4,
    _carregar_lib_qwen4_decode,
    _empacotar_params_amostragem_req,
    _ler_buckets_lote_qwen4,
    _normalizar_top_k_u32,
    _validar_filtros_extras_amostragem,
)


CAMINHO_HIP_DECODE = Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "qwen4_decode.hip"

K_ORD_BF16_NAN = 0xFFFFFFFF
K_ORD_BF16_POS_INF = 0xFF80


# =================================================================================================
# Emulador CPU bit-fiel de `kernel_q4_amostrar_leviathan_lote_linhas` + consolidador (ABI v17)
# =================================================================================================


def _f32_para_bf16_u16(val: float) -> int:
    t = torch.tensor([val], dtype=torch.float32).to(torch.bfloat16)
    return int(t.view(torch.uint16).item())


def _bf16_u16_para_f32(bits: int) -> float:
    t = torch.tensor([bits], dtype=torch.uint16).view(torch.bfloat16).to(torch.float32)
    return float(t.item())


def _bf16_para_ord_seguro_q4(bits: int) -> int:
    bits &= 0xFFFF
    if (bits & 0x7FFF) > 0x7F80:
        return K_ORD_BF16_NAN
    if bits == 0x8000:
        bits = 0x0000
    return ((~bits) & 0xFFFF) if (bits & 0x8000) else (bits ^ 0x8000)


def _ord_para_f32_q4(ord_v: int) -> float:
    bits = (ord_v ^ 0x8000) if (ord_v & 0x8000) else ((~ord_v) & 0xFFFF)
    return _bf16_u16_para_f32(bits)


def _splitmix64_q4(x: int) -> int:
    m64 = 0xFFFFFFFFFFFFFFFF
    x = (x + 0x9E3779B97F4A7C15) & m64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m64
    return (x ^ (x >> 31)) & m64


def _u64_para_uniform01_f64_q4(r: int) -> float:
    return float(r >> 11) * (1.0 / 9007199254740992.0)


def _calcular_peso_softmax_f64_q4(z: float, max_z: float, inv_temp: float) -> float:
    if not math.isfinite(z) or not math.isfinite(max_z):
        return 0.0
    arg = (z - max_z) * inv_temp
    if arg >= 0.0:
        return 1.0
    if arg < -700.0:
        return 0.0
    return math.exp(arg)


def _passa_min_p_f64_q4(w: float, z: float, max_z: float, min_p: float) -> bool:
    if min_p <= 0.0:
        return True
    if z >= max_z:
        return True
    return w >= min_p


def _emular_leviathan_lote_gpu(
    logits_bf16_u16: np.ndarray,
    ids_target_i64: np.ndarray,
    pos_atual_i32: np.ndarray,
    slot_ids_i32: np.ndarray,
    params_lote_u32: np.ndarray,
    n_slots: int,
) -> dict[str, np.ndarray]:
    """Emula bit-a-bit `mk_q4_amostrar_leviathan_preparar_draft_lote` (ABI v17) em CPU."""
    B = int(pos_atual_i32.shape[0])
    V = int(logits_bf16_u16.shape[1])
    assert logits_bf16_u16.shape == (B * 4, V)

    scratch = np.zeros((B * 8,), dtype=np.int32)
    alvos_out = np.zeros((B * 4,), dtype=np.int32)
    aceitos_out = np.zeros((B,), dtype=np.int32)
    ids_draft_sync = np.zeros((B * 4,), dtype=np.int64)
    pos_ds = np.zeros((B,), dtype=np.int32)
    pos_s1 = np.zeros((B,), dtype=np.int32)
    pos_s2 = np.zeros((B,), dtype=np.int32)

    for b in range(B):
        slot = int(slot_ids_i32[b])
        if slot < 0 or slot >= n_slots:
            aceitos_out[b] = 1
            pos_ds[b] = 0
            pos_s1[b] = 1
            pos_s2[b] = 2
            continue

        p = params_lote_u32[b]
        modo_flags = int(p[0])
        usar_temp = (modo_flags & 1) != 0
        usar_spec = (modo_flags & 2) != 0
        inv_temp = struct.unpack("<f", struct.pack("<I", int(p[1])))[0]
        top_p = struct.unpack("<f", struct.pack("<I", int(p[2])))[0]
        min_p = struct.unpack("<f", struct.pack("<I", int(p[3])))[0]
        top_k_raw = int(p[4])
        top_k = 0 if top_k_raw >= V else top_k_raw
        seed64 = int(p[5]) | (int(p[6]) << 32)

        for l in range(4):
            if not usar_spec and l > 0:
                scratch[b * 8 + l] = 0
                scratch[b * 8 + 4 + l] = 0
                continue
            row = logits_bf16_u16[b * 4 + l]
            pode_especular = usar_spec and (l < 3)
            dk64 = int(ids_target_i64[b * 4 + l + 1]) if pode_especular else -1
            dk = dk64 if (0 <= dk64 < V) else -1

            if not usar_temp:
                best_ord = 0
                best_id = -1
                for v in range(V):
                    ord_v = _bf16_para_ord_seguro_q4(int(row[v]))
                    if best_id < 0 or ord_v > best_ord or (ord_v == best_ord and v < best_id):
                        best_ord = ord_v
                        best_id = v
                if best_id < 0 or best_id >= V:
                    scratch[b * 8 + l] = -1
                    scratch[b * 8 + 4 + l] = -1
                else:
                    scratch[b * 8 + l] = best_id
                    scratch[b * 8 + 4 + l] = 1 if (pode_especular and dk == best_id) else 0
                continue

            if (
                not math.isfinite(inv_temp)
                or not (inv_temp > 0.0)
                or not math.isfinite(top_p)
                or not (top_p > 0.0)
                or top_p > 1.0
                or not math.isfinite(min_p)
                or min_p < 0.0
                or min_p >= 1.0
            ):
                scratch[b * 8 + l] = -1
                scratch[b * 8 + 4 + l] = -1
                continue

            hist: dict[int, int] = {}
            nf_cnt = 0
            max_z = float("-inf")
            for v in range(V):
                bits = int(row[v])
                ord_v = _bf16_para_ord_seguro_q4(bits)
                if ord_v == K_ORD_BF16_NAN or ord_v >= K_ORD_BF16_POS_INF:
                    nf_cnt += 1
                    max_z = float("nan")
                else:
                    hist[ord_v] = hist.get(ord_v, 0) + 1
                    val = _ord_para_f32_q4(ord_v)
                    if not math.isnan(max_z) and val > max_z:
                        max_z = val

            if nf_cnt > 0 or not math.isfinite(max_z):
                scratch[b * 8 + l] = -1
                scratch[b * 8 + 4 + l] = -1
                continue

            # Varredura decrescente em 1024 blocos de 64 `ord`s (visitando apenas `tid`s presentes em `hist`, bit-idêntico).
            c_sub = [0] * 1024
            w_sub = [0.0] * 1024
            tids_ativos = sorted({(65535 - ov) >> 6 for ov in hist.keys()})
            for tid in tids_ativos:
                ord_hi = 65535 - tid * 64
                cs = 0
                ws = 0.0
                for k in range(64):
                    ord_v = ord_hi - k
                    c = hist.get(ord_v, 0)
                    if c:
                        z = _ord_para_f32_q4(ord_v)
                        w = _calcular_peso_softmax_f64_q4(z, max_z, inv_temp)
                        if _passa_min_p_f64_q4(w, z, max_z, min_p):
                            cs += c
                            ws += float(c) * w
                c_sub[tid] = cs
                w_sub[tid] = ws

            pref_c = [0] * 1024
            pref_w = [0.0] * 1024
            incl_w = [0.0] * 1024
            ac_c = 0
            ac_w = 0.0
            for tid in range(1024):
                pref_c[tid] = ac_c
                pref_w[tid] = ac_w
                ac_c += c_sub[tid]
                ac_w += w_sub[tid]
                incl_w[tid] = ac_w
            c_tot = ac_c
            w_tot = ac_w

            if c_tot == 0 or not (w_tot > 0.0) or not math.isfinite(w_tot):
                scratch[b * 8 + l] = -1
                scratch[b * 8 + 4 + l] = -1
                continue

            ord_lim_km = 0
            qtd_lim_km = 0
            w_pos_km = 0.0
            if top_k > 0 and top_k < c_tot:
                for tid in range(1024):
                    if pref_c[tid] < top_k <= pref_c[tid] + c_sub[tid]:
                        acc_c = pref_c[tid]
                        acc_w = pref_w[tid]
                        ord_hi = 65535 - tid * 64
                        for k in range(64):
                            ord_v = ord_hi - k
                            c = hist.get(ord_v, 0)
                            if not c:
                                continue
                            z = _ord_para_f32_q4(ord_v)
                            w = _calcular_peso_softmax_f64_q4(z, max_z, inv_temp)
                            if not _passa_min_p_f64_q4(w, z, max_z, min_p):
                                continue
                            if acc_c + c >= top_k:
                                q = top_k - acc_c
                                ord_lim_km = ord_v
                                qtd_lim_km = q
                                w_pos_km = acc_w + float(q) * w
                                break
                            acc_c += c
                            acc_w += float(c) * w
                        break
            else:
                for tid in range(1024):
                    if c_sub[tid] > 0 and pref_c[tid] + c_sub[tid] == c_tot:
                        ord_lo = 65535 - tid * 64 - 63
                        for k in range(64):
                            ord_v = ord_lo + k
                            c = hist.get(ord_v, 0)
                            if not c:
                                continue
                            z = _ord_para_f32_q4(ord_v)
                            w = _calcular_peso_softmax_f64_q4(z, max_z, inv_temp)
                            if not _passa_min_p_f64_q4(w, z, max_z, min_p):
                                continue
                            ord_lim_km = ord_v
                            qtd_lim_km = c
                            w_pos_km = w_tot
                            break
                        break

            ord_corte = ord_lim_km
            qtd_corte = qtd_lim_km
            w_final = w_pos_km
            tid_lim = (65535 - ord_lim_km) >> 6
            # Espelho 1:1 de `b_top_p` + `prefix_max_inclusivo_cta1024_f64_q4` (A3): monotonicidade bit-exata IEEE-754.
            lds_w = [0.0] * 1024
            mx_tp = 0.0
            for t in range(1024):
                if t < tid_lim:
                    b_tp = min(incl_w[t], w_pos_km) if w_sub[t] > 0.0 else 0.0
                else:
                    b_tp = w_pos_km
                if b_tp > mx_tp:
                    mx_tp = b_tp
                lds_w[t] = mx_tp

            if 0.0 < top_p < 1.0:
                alvo_w = float(top_p) * w_pos_km
                if alvo_w < w_pos_km:
                    entrou_top_p = 0
                    for tid in range(tid_lim + 1):
                        s_pref = 0.0 if tid == 0 else lds_w[tid - 1]
                        next_pref = lds_w[tid]
                        if s_pref < next_pref and s_pref <= alvo_w < next_pref:
                            entrou_top_p += 1
                            acc_w = s_pref
                            ord_hi = 65535 - tid * 64
                            ult_ord = K_ORD_BF16_NAN
                            ult_c = 0
                            ult_w_fim = s_pref
                            achou = False
                            for k in range(64):
                                ord_v = ord_hi - k
                                if ord_v < ord_lim_km:
                                    break
                                c = hist.get(ord_v, 0)
                                if not c:
                                    continue
                                if ord_v == ord_lim_km and c > qtd_lim_km:
                                    c = qtd_lim_km
                                if not c:
                                    continue
                                z = _ord_para_f32_q4(ord_v)
                                w = _calcular_peso_softmax_f64_q4(z, max_z, inv_temp)
                                if not (w > 0.0) or not _passa_min_p_f64_q4(w, z, max_z, min_p):
                                    continue
                                bw = float(c) * w
                                ult_ord = ord_v
                                ult_c = c
                                ult_w_fim = acc_w + bw
                                if ult_w_fim > alvo_w:
                                    diff = alvo_w - acc_w
                                    m = (int(math.floor(diff / w)) + 1) if diff >= 0.0 else 1
                                    m = min(m, c)
                                    while m > 1 and acc_w + float(m - 1) * w > alvo_w:
                                        m -= 1
                                    while m < c and acc_w + float(m) * w <= alvo_w:
                                        m += 1
                                    ord_corte = ord_v
                                    qtd_corte = m
                                    w_final = acc_w + float(m) * w
                                    achou = True
                                    break
                                acc_w = ult_w_fim
                            if not achou and ult_ord != K_ORD_BF16_NAN:
                                ord_corte = ult_ord
                                qtd_corte = ult_c
                                w_final = ult_w_fim
                    assert entrou_top_p == 1, f"Contiguous top_p partition must trigger exactly 1 thread (got {entrou_top_p})"

            ord_dk = _bf16_para_ord_seguro_q4(int(row[dk])) if (pode_especular and dk >= 0) else K_ORD_BF16_NAN
            precisa_emp = (
                pode_especular and ord_dk != K_ORD_BF16_NAN and ord_dk == ord_corte and qtd_corte < hist.get(ord_corte, 0)
            )
            cnt_antes_dk = 0
            if precisa_emp:
                for v in range(dk):
                    if _bf16_para_ord_seguro_q4(int(row[v])) == ord_corte:
                        cnt_antes_dk += 1

            dk_valido = False
            w_dk = 0.0
            if pode_especular and ord_dk != K_ORD_BF16_NAN and ord_dk < K_ORD_BF16_POS_INF and ord_dk >= ord_corte:
                if ord_dk > ord_corte or not precisa_emp or cnt_antes_dk < qtd_corte:
                    z_dk = _ord_para_f32_q4(ord_dk)
                    w_cand = _calcular_peso_softmax_f64_q4(z_dk, max_z, inv_temp)
                    if w_cand > 0.0 and _passa_min_p_f64_q4(w_cand, z_dk, max_z, min_p):
                        dk_valido = True
                        w_dk = w_cand

            r0 = _splitmix64_q4(seed64 ^ (((l + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF))
            r1 = _splitmix64_q4(r0)
            r2 = _splitmix64_q4(r1)
            u_acc = _u64_para_uniform01_f64_q4(r0)
            u_samp = _u64_para_uniform01_f64_q4(r1)
            u_tie = _u64_para_uniform01_f64_q4(r2)

            if pode_especular and dk >= 0 and dk_valido and (u_acc * w_final < w_dk):
                scratch[b * 8 + l] = dk
                scratch[b * 8 + 4 + l] = 1
                continue

            dk_exc = dk if (pode_especular and dk_valido) else -1
            ord_dk_exc = ord_dk if (pode_especular and dk_valido) else K_ORD_BF16_NAN

            w_res_sub = [0.0] * 1024
            for tid in tids_ativos:
                ord_hi = 65535 - tid * 64
                if ord_hi < ord_corte:
                    continue
                ws = 0.0
                for k in range(64):
                    ord_v = ord_hi - k
                    if ord_v < ord_corte:
                        break
                    c = hist.get(ord_v, 0)
                    if not c:
                        continue
                    if ord_v == ord_corte and c > qtd_corte:
                        c = qtd_corte
                    if ord_v == ord_dk_exc and c > 0:
                        c -= 1
                    if not c:
                        continue
                    z = _ord_para_f32_q4(ord_v)
                    w = _calcular_peso_softmax_f64_q4(z, max_z, inv_temp)
                    if w > 0.0 and _passa_min_p_f64_q4(w, z, max_z, min_p):
                        ws += float(c) * w
                w_res_sub[tid] = ws

            incl_res = [0.0] * 1024
            ac_r = 0.0
            for tid in range(1024):
                ac_r += w_res_sub[tid]
                incl_res[tid] = ac_r
            w_res_tot = ac_r

            if not (w_res_tot > 0.0) or not math.isfinite(w_res_tot):
                if pode_especular and dk_exc >= 0:
                    scratch[b * 8 + l] = dk_exc
                    scratch[b * 8 + 4 + l] = 1
                else:
                    scratch[b * 8 + l] = -1
                    scratch[b * 8 + 4 + l] = -1
                continue

            # Espelho 1:1 de `b_res` + `prefix_max_inclusivo_cta1024_f64_q4` + `w_res_mon` + `alvo_cap` (A3).
            lds_res = [0.0] * 1024
            mx_res = 0.0
            for tid in range(1024):
                b_res = min(incl_res[tid], w_res_tot) if w_res_sub[tid] > 0.0 else 0.0
                if b_res > mx_res:
                    mx_res = b_res
                lds_res[tid] = mx_res
            w_res_mon = lds_res[1023]
            alvo_raw = u_samp * w_res_mon
            alvo_cap = w_res_mon * 0.99999999999999988898  # 1.0 - 2^-53 exato em IEEE-754 FP64
            alvo_res = alvo_raw if alvo_raw < w_res_mon else (alvo_cap if alvo_cap < w_res_mon else 0.0)

            ord_win = K_ORD_BF16_NAN
            rank_win = 0
            entrou_res = 0
            for tid in range(1024):
                s_pref = 0.0 if tid == 0 else lds_res[tid - 1]
                next_pref = lds_res[tid]
                if s_pref < next_pref and s_pref <= alvo_res < next_pref:
                    entrou_res += 1
                    acc = s_pref
                    ord_hi = 65535 - tid * 64
                    ult_ord = K_ORD_BF16_NAN
                    ult_c = 0
                    for k in range(64):
                        ord_v = ord_hi - k
                        if ord_v < ord_corte:
                            break
                        c = hist.get(ord_v, 0)
                        if not c:
                            continue
                        if ord_v == ord_corte and c > qtd_corte:
                            c = qtd_corte
                        if ord_v == ord_dk_exc and c > 0:
                            c -= 1
                        if not c:
                            continue
                        z = _ord_para_f32_q4(ord_v)
                        w = _calcular_peso_softmax_f64_q4(z, max_z, inv_temp)
                        if not (w > 0.0) or not _passa_min_p_f64_q4(w, z, max_z, min_p):
                            continue
                        ult_ord = ord_v
                        ult_c = c
                        cw = float(c) * w
                        if acc + cw > alvo_res:
                            rk = min(int(math.floor(u_tie * float(c))), c - 1)
                            ord_win = ord_v
                            rank_win = rk
                            break
                        acc += cw
                    if ord_win == K_ORD_BF16_NAN and ult_ord != K_ORD_BF16_NAN:
                        rk = min(int(math.floor(u_tie * float(ult_c))), ult_c - 1)
                        ord_win = ult_ord
                        rank_win = rk
            assert entrou_res == 1, f"Contiguous residual partition must trigger exactly 1 thread (got {entrou_res})"

            idx_loc = 0
            tok_win = -1
            for v in range(V):
                if v != dk_exc and _bf16_para_ord_seguro_q4(int(row[v])) == ord_win:
                    if idx_loc == rank_win:
                        tok_win = v
                        break
                    idx_loc += 1
            scratch[b * 8 + l] = tok_win
            scratch[b * 8 + 4 + l] = 0 if tok_win >= 0 else -1

        # Consolidador da vaga `b` (espelha `kernel_q4_consolidar_leviathan_preparar_draft_lote` com clamp `params[7]`).
        t0, t1, t2, t3 = [int(scratch[b * 8 + k]) for k in range(4)]
        f0, f1, f2, f3 = [int(scratch[b * 8 + 4 + k]) for k in range(4)]
        erro_dr32 = (t0 < 0 or f0 < 0) or (usar_spec and (t1 < 0 or t2 < 0 or t3 < 0 or f1 < 0 or f2 < 0 or f3 < 0))
        ctx_max_b = int(p[7])
        def _clampar_pos(p_val: int, _ctx: int = ctx_max_b) -> int:
            if _ctx <= 0:
                return p_val
            return max(0, min(p_val, _ctx - 1))
        pos = int(pos_atual_i32[b])
        if erro_dr32:
            alvos_out[b * 4 + 0] = -1
            alvos_out[b * 4 + 1] = -1 if (usar_spec and t1 < 0) else t1
            alvos_out[b * 4 + 2] = -1 if (usar_spec and t2 < 0) else t2
            alvos_out[b * 4 + 3] = -1 if (usar_spec and t3 < 0) else t3
            aceitos_out[b] = 0
            ids_draft_sync[b * 4 : b * 4 + 4] = 0
            pos_ds[b] = _clampar_pos(pos)
            pos_s1[b] = _clampar_pos(pos + 1)
            pos_s2[b] = _clampar_pos(pos + 2)
        else:
            nb = 0
            if usar_spec and f0 > 0:
                nb = 1
                if f1 > 0:
                    nb = 2
                    if f2 > 0:
                        nb = 3
            ac = nb + 1
            alvos_out[b * 4 : b * 4 + 4] = [t0, t1, t2, t3]
            aceitos_out[b] = ac
            ids_draft_sync[b * 4 + 0] = t0
            ids_draft_sync[b * 4 + 1] = t1 if ac > 1 else 0
            ids_draft_sync[b * 4 + 2] = t2 if ac > 2 else 0
            ids_draft_sync[b * 4 + 3] = t3 if ac > 3 else 0
            pos_ds[b] = _clampar_pos(pos)
            pos_s1[b] = _clampar_pos(pos + ac)
            pos_s2[b] = _clampar_pos(pos + ac + 1)

    return {
        "alvos_out": alvos_out,
        "aceitos_out": aceitos_out,
        "ids_draft_sync": ids_draft_sync,
        "pos_ds": pos_ds,
        "pos_s1": pos_s1,
        "pos_s2": pos_s2,
    }


# =================================================================================================
# 1. Contrato estático HIP ABI v17 e buckets `B = 1..8`
# =================================================================================================


def test_contrato_hip_abi_v17_e_invariantes() -> None:
    """Valida ABI v17 (57 símbolos), símbolos F1, 0 `ds_bpermute`, D-R32-1, prefix-max monotônico e alinhamento no `.hip`."""
    assert QWEN4_DECODE_ABI_VERSAO == 17
    assert BUCKETS_LOTE_QWEN4 == (1, 2, 3, 4, 5, 6, 7, 8)

    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    codigo_puro = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", codigo, flags=re.S))
    assert "constexpr uint32_t kQwen4DecodeAbiVersao = 17u;" in codigo_puro
    assert "constexpr uint32_t kOrdBf16PosInf = 0xFF80u;" in codigo_puro
    assert 'extern "C" int mk_q4_lm_head_logits_lote_bf16(' in codigo_puro
    assert 'extern "C" int mk_q4_amostrar_leviathan_preparar_draft_lote(' in codigo_puro
    assert "kernel_q4_lm_head_logits_mfma_l4_bf16" in codigo_puro
    assert "kernel_q4_lm_head_logits_mfma_l16_bf16" in codigo_puro
    assert "kernel_q4_lm_head_logits_mfma_l32_bf16" in codigo_puro
    assert "kernel_q4_amostrar_leviathan_lote_linhas" in codigo_puro
    assert "kernel_q4_consolidar_leviathan_preparar_draft_lote" in codigo_puro
    assert "prefix_max_inclusivo_cta1024_f64_q4(" in codigo_puro
    assert "s_pref < next_pref && s_pref <= alvo_w && alvo_w < next_pref" in codigo_puro
    assert "s_pref < next_pref && s_pref <= alvo_res && alvo_res < next_pref" in codigo_puro
    assert "(reinterpret_cast<uintptr_t>(hist_bf16_scratch) & 15u) != 0u" in codigo_puro
    assert "reinterpret_cast<uintptr_t>(ids_draft_sync_i64)" in codigo_puro
    assert "REDLINE_EXP_" not in codigo_puro

    # Confirma que os novos kernels (seção 10 em diante) têm zero `ds_bpermute` no código (fora de comentários).
    idx_sec10 = codigo.index("// 10. MEGA-GRAFO `B = 1..8`")
    trecho_novo = codigo[idx_sec10:]
    trecho_sem_coment = re.sub(r"//[^\n]*", "", trecho_novo)
    trecho_sem_coment = re.sub(r"/\*.*?\*/", "", trecho_sem_coment, flags=re.S)
    assert "ds_bpermute" not in trecho_sem_coment
    assert "bpermute" not in trecho_sem_coment

    # Todos os 55 `extern "C" int` obrigatórios ABI v17 + 1 opcional C5B + 2 opcionais presence_penalty (= 58) + `mk_q4_decode_abi_versao` = 59 símbolos `mk_q4_*`.
    exports_int = re.findall(r'extern\s+"C"\s+int\s+(mk_q4_\w+)\s*\(', codigo_puro)
    assert len(exports_int) == 58
    assert "mk_q4_lm_head_logits_lote_bf16" in exports_int
    assert "mk_q4_amostrar_leviathan_preparar_draft_lote" in exports_int


def test_buckets_intermediarios_sem_pad_e_env_config() -> None:
    """Valida buckets `(1, 2, 3, 4, 5, 6, 7, 8)`, sobrescrita via `MK_QWEN4_BUCKETS_LOTE` e fail-loud."""
    assert _ler_buckets_lote_qwen4(8, "") == (1, 2, 3, 4, 5, 6, 7, 8)
    assert _ler_buckets_lote_qwen4(6, "") == (1, 2, 3, 4, 5, 6)
    assert _ler_buckets_lote_qwen4(3, "") == (1, 2, 3)
    assert _ler_buckets_lote_qwen4(1, "") == (1,)
    assert _ler_buckets_lote_qwen4(8, "1,2,3,4,6,8") == (1, 2, 3, 4, 6, 8)
    assert _ler_buckets_lote_qwen4(8, "2, 4, 8") == (1, 2, 4, 8)
    assert _ler_buckets_lote_qwen4(6, "1,2,4,8") == (1, 2, 4, 8)

    with pytest.raises(ValueError, match="out-of-range bucket"):
        _ler_buckets_lote_qwen4(8, "1,2,9")
    with pytest.raises(ValueError, match="non-integer value"):
        _ler_buckets_lote_qwen4(8, "1,dois,4")

    motor = object.__new__(MotorQwen4MI300)
    motor._buckets_lote = _ler_buckets_lote_qwen4(8, "")
    for n in range(1, 9):
        assert motor._escolher_bucket_lote(n) == n  # ZERO padding em B=1..8!


def test_normalizar_top_k_e_empacotar_params() -> None:
    """Valida normalização segura de `top_k` antes de `u32` (sem wrap 2^32) e empacotamento por vaga."""
    assert _normalizar_top_k_u32(0, vocab=1000) == 0
    assert _normalizar_top_k_u32(50, vocab=1000) == 50
    assert _normalizar_top_k_u32(1000, vocab=1000) == 0
    assert _normalizar_top_k_u32(9999999, vocab=1000) == 0
    for inv in (-1, -100, True, False, 1.5, "10"):
        with pytest.raises(ValueError):
            _normalizar_top_k_u32(inv, vocab=1000)

    assert _validar_filtros_extras_amostragem(0, 0.0, vocab=1000) == (0, 0.0)
    assert _validar_filtros_extras_amostragem(2000, 0.05, vocab=1000) == (0, 0.05)
    with pytest.raises(ValueError):
        _validar_filtros_extras_amostragem(0, 1.0, vocab=1000)
    with pytest.raises(ValueError):
        _validar_filtros_extras_amostragem(0, float("nan"), vocab=1000)

    p_greedy = _empacotar_params_amostragem_req(0.0, 0.95, 50, 0.05, usar_spec=True)
    assert p_greedy == (2, 0, 0, 0, 0, 0, 0, 0)

    p_greedy_nospec = _empacotar_params_amostragem_req(0.7, 0.0, 50, 0.05, usar_spec=False)
    assert p_greedy_nospec == (0, 0, 0, 0, 0, 0, 0, 0)

    p_temp = _empacotar_params_amostragem_req(
        0.5, 0.9, 999999, 0.02, usar_spec=True, vocab=248320, seed64=0x1122334455667788
    )
    assert p_temp[0] == 3  # bit0=1 (temp>0), bit1=1 (usar_spec)
    assert math.isclose(struct.unpack("<f", struct.pack("<I", p_temp[1]))[0], 2.0, rel_tol=1e-6)
    assert p_temp[4] == 0  # top_k >= vocab normalizado para 0 sem wrap
    assert p_temp[5] == 0x55667788
    assert p_temp[6] == 0x11223344
    assert p_temp[7] == 0


# =================================================================================================
# 2. D-R32-1 fail-loud em NaN / +Inf / todos -Inf (emulador GPU + fallback Python)
# =================================================================================================


@pytest.mark.parametrize("valor_bad", [float("nan"), float("inf")])
def test_dr32_fail_loud_nan_e_posinf_gpu_e_python(valor_bad: float) -> None:
    """Confirma fail-loud D-R32-1 em `temp > 0` (`alvos=-1`, `aceitos=0`, `RuntimeError`) e paridade `argmax` em greedy (`temp == 0`)."""
    V = 64
    logits_f = torch.zeros((4, V), dtype=torch.bfloat16)
    logits_f[0, 17] = valor_bad
    logits_u16 = logits_f.view(torch.uint16).numpy()

    ids_t = np.array([1, 2, 3, 4], dtype=np.int64)
    pos_t = np.array([10], dtype=np.int32)
    slots_t = np.array([0], dtype=np.int32)

    # Vaga estocástica (`temp = 0.8`): fail-loud D-R32-1 (`aceitos=0`, `alvos=-1`, `ids_draft_sync=0` seguro no grafo).
    params_t = np.array(
        [_empacotar_params_amostragem_req(0.8, 0.95, 0, 0.0, usar_spec=True, vocab=V, seed64=42)],
        dtype=np.uint32,
    )
    res_t = _emular_leviathan_lote_gpu(logits_u16, ids_t, pos_t, slots_t, params_t, n_slots=4)
    assert int(res_t["aceitos_out"][0]) == 0
    assert int(res_t["alvos_out"][0]) == -1
    assert res_t["ids_draft_sync"].tolist() == [0, 0, 0, 0]
    assert int(res_t["pos_ds"][0]) == 10
    assert int(res_t["pos_s1"][0]) == 11
    assert int(res_t["pos_s2"][0]) == 12

    # Vaga greedy (`temp = 0.0`) em lote misto: paridade exata com `eh_melhor_topk_f32` / `torch.argmax` -> devolve índice 17!
    params_g = np.array(
        [_empacotar_params_amostragem_req(0.0, 0.95, 0, 0.0, usar_spec=True, vocab=V, seed64=42)],
        dtype=np.uint32,
    )
    res_g = _emular_leviathan_lote_gpu(logits_u16, ids_t, pos_t, slots_t, params_g, n_slots=4)
    assert int(res_g["alvos_out"][0]) == 17
    assert int(res_g["aceitos_out"][0]) == 1

    # Fallback Python em `temp > 0` também levanta RuntimeError fail-loud (nunca retorna 0 silenciosamente).
    motor = object.__new__(MotorQwen4MI300)
    motor.torch = torch
    with pytest.raises(RuntimeError, match="D-R32-1"):
        motor._amostrar_logits(logits_f[0], 0.8, 0.95)
    with pytest.raises(RuntimeError, match="D-R32-1"):
        motor._amostrar_especulativo_t4(logits_f, [2, 3, 4], 0.8, 0.95)


def test_dr32_fail_loud_todos_neg_inf() -> None:
    """Linha composta 100% por `-Inf` dispara fail-loud D-R32-1 (`aceitos=0`, `alvos=-1`, `RuntimeError`)."""
    V = 32
    logits_f = torch.full((4, V), float("-inf"), dtype=torch.bfloat16)
    logits_u16 = logits_f.view(torch.uint16).numpy()
    params = np.array(
        [_empacotar_params_amostragem_req(0.7, 0.95, 0, 0.0, usar_spec=True, vocab=V, seed64=7)],
        dtype=np.uint32,
    )
    res = _emular_leviathan_lote_gpu(
        logits_u16,
        np.array([1, 2, 3, 4], dtype=np.int64),
        np.array([5], dtype=np.int32),
        np.array([0], dtype=np.int32),
        params,
        n_slots=2,
    )
    assert int(res["aceitos_out"][0]) == 0
    assert int(res["alvos_out"][0]) == -1

    motor = object.__new__(MotorQwen4MI300)
    motor.torch = torch
    with pytest.raises(RuntimeError, match="D-R32-1"):
        motor._amostrar_logits(logits_f[0], 0.7, 0.95)


# =================================================================================================
# 3. Empate BF16 exato na fronteira por menor índice `v` + Leviathan `δ = 0` Monte Carlo
# =================================================================================================


def test_empate_bf16_fronteira_desempatado_por_menor_indice_v() -> None:
    """Empate BF16 exato na fronteira de `top_k=2` e `top_p` inclui estritamente os menores índices `v` (GPU == Python)."""
    V = 32
    # Todos os tokens 5, 10, 15, 20 têm exatamente o mesmo logit BF16 = 4.0; restante = -20.0.
    logits_f = torch.full((4, V), -20.0, dtype=torch.bfloat16)
    for row_i in range(4):
        for idx_emp in (5, 10, 15, 20):
            logits_f[row_i, idx_emp] = 4.0
    logits_u16 = logits_f.view(torch.uint16).numpy()

    # Com `top_k = 2`, apenas os 2 menores índices `{5, 10}` pertencem ao conjunto filtrado `S_l`!
    amostras_gpu: set[int] = set()
    for s in range(200):
        params = np.array(
            [_empacotar_params_amostragem_req(1.0, 1.0, 2, 0.0, usar_spec=False, vocab=V, seed64=1000 + s)],
            dtype=np.uint32,
        )
        res = _emular_leviathan_lote_gpu(
            logits_u16,
            np.array([0, 15, 20, 0], dtype=np.int64),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            params,
            n_slots=2,
        )
        assert int(res["aceitos_out"][0]) == 1
        amostras_gpu.add(int(res["alvos_out"][0]))
    assert amostras_gpu == {5, 10}

    # Draft `dk = 15` (mesmo logit 4.0, mas fora dos 2 menores índices `{5, 10}`) DEVE ser rejeitado 100% das vezes!
    for s in range(50):
        params = np.array(
            [_empacotar_params_amostragem_req(1.0, 1.0, 2, 0.0, usar_spec=True, vocab=V, seed64=5000 + s)],
            dtype=np.uint32,
        )
        res = _emular_leviathan_lote_gpu(
            logits_u16,
            np.array([0, 15, 15, 15], dtype=np.int64),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            params,
            n_slots=2,
        )
        assert int(res["aceitos_out"][0]) == 1
        assert int(res["alvos_out"][0]) in {5, 10}

    # Mesmo teste no fallback Python `_amostrar_logits` e `_amostrar_especulativo_t4`: estritamente `{5, 10}`!
    motor = object.__new__(MotorQwen4MI300)
    motor.torch = torch
    torch.manual_seed(1234)
    random.seed(1234)
    amostras_py = {motor._amostrar_logits(logits_f[0], 1.0, 1.0, top_k=2, min_p=0.0) for _ in range(100)}
    assert amostras_py == {5, 10}
    for _ in range(40):
        toks_py, nb_py = motor._amostrar_especulativo_t4(logits_f, [15, 15, 15], 1.0, 1.0, top_k=2, min_p=0.0)
        assert nb_py == 0
        assert toks_py[0] in {5, 10}


def test_leviathan_delta_zero_monte_carlo_gpu_emulador() -> None:
    """Prova estatística Monte Carlo (`N = 12.000`): distribuição marginal de `tok0` sob Leviathan `δ = 0`
    (`top_k + min_p + top_p`) coincide exatamente com `p_target(x)` e nunca sorteia token de peso 0."""
    V = 24
    # Logits BF16 bem definidos incluindo tokens com -Inf e pesos baixos cortados por min_p/top_p/top_k.
    brutos = [3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0] + [-10.0] * 12 + [float("-inf"), float("-inf")]
    logits_row = torch.tensor(brutos, dtype=torch.bfloat16)
    logits_4 = logits_row.unsqueeze(0).repeat(4, 1)
    logits_u16 = logits_4.view(torch.uint16).numpy()

    temp = 0.8
    inv_t = 1.0 / temp
    top_k = 8
    min_p = 0.05
    top_p = 0.92

    # Calcula distribuição exata `p_target(x)` na ordem `top_k -> min_p -> top_p` em FP64.
    vals_f = logits_row.float().numpy()
    max_z = float(np.max(vals_f[np.isfinite(vals_f)]))
    ws = np.array(
        [_calcular_peso_softmax_f64_q4(float(z), max_z, inv_t) for z in vals_f],
        dtype=np.float64,
    )
    for i in range(V):
        if not _passa_min_p_f64_q4(float(ws[i]), float(vals_f[i]), max_z, min_p):
            ws[i] = 0.0
    ordem = sorted(range(V), key=lambda idx: (-float(vals_f[idx]), idx))
    manter_km = set(ordem[:top_k])
    ws_km = np.array([ws[i] if i in manter_km else 0.0 for i in range(V)], dtype=np.float64)
    soma_km = float(ws_km.sum())
    alvo_w = top_p * soma_km
    acc = 0.0
    ws_final = np.zeros((V,), dtype=np.float64)
    for idx in ordem:
        w = float(ws_km[idx])
        if w <= 0.0:
            continue
        if acc <= alvo_w:
            ws_final[idx] = w
        acc += w
    p_ref = ws_final / float(ws_final.sum())
    suporte_ref = {i for i in range(V) if p_ref[i] > 0.0}

    # Draft propositalmente no token 1 (`d0 = 1`), testando tanto aceitação (`u_acc < p(1)`) quanto residual `S \ {1}`!
    d0 = 1
    ids_t = np.array([0, d0, 0, 0], dtype=np.int64)
    pos_t = np.array([10], dtype=np.int32)
    slots_t = np.array([0], dtype=np.int32)

    N = 12000
    contagem = np.zeros((V,), dtype=np.int64)
    aceitos_d0 = 0
    for i in range(N):
        params = np.array(
            [_empacotar_params_amostragem_req(temp, top_p, top_k, min_p, usar_spec=True, vocab=V, seed64=0x900000 + i)],
            dtype=np.uint32,
        )
        res = _emular_leviathan_lote_gpu(logits_u16, ids_t, pos_t, slots_t, params, n_slots=2)
        ac = int(res["aceitos_out"][0])
        assert 1 <= ac <= 4
        tok0 = int(res["alvos_out"][0])
        assert tok0 in suporte_ref  # NUNCA sorteia token de peso 0 ou fora do suporte!
        if ac >= 2:
            assert tok0 == d0
            aceitos_d0 += 1
        else:
            assert tok0 != d0
        contagem[tok0] += 1

    p_emp = contagem / float(N)
    tv_dist = 0.5 * float(np.abs(p_emp - p_ref).sum())
    taxa_acc_emp = aceitos_d0 / float(N)
    assert tv_dist < 0.025, f"TV distance too high for Leviathan δ=0: {tv_dist:.4f}"
    assert abs(taxa_acc_emp - float(p_ref[d0])) < 0.02


# =================================================================================================
# 4. Lote misto (`B = 3, 5, 6, 7`): greedy + `temp > 0` (`usar_spec=True/False`) + dummy + rollback
# =================================================================================================


def _distribuicao_exata_referencia_q4(
    logits_f32: np.ndarray,
    *,
    temperatura: float,
    top_p: float,
    top_k: int,
    min_p: float,
) -> np.ndarray:
    """Calcula a distribuição alvo exata em FP64 (`min_p -> top_k -> top_p`) independente do kernel/histograma (A5)."""
    V_loc = int(logits_f32.shape[0])
    vals_f = np.asarray(logits_f32, dtype=np.float64)
    inv_t = 1.0 / float(temperatura)
    max_z = float(np.max(vals_f[np.isfinite(vals_f)]))
    ws = np.array(
        [_calcular_peso_softmax_f64_q4(float(z), max_z, inv_t) for z in vals_f],
        dtype=np.float64,
    )
    for i in range(V_loc):
        if not _passa_min_p_f64_q4(float(ws[i]), float(vals_f[i]), max_z, min_p):
            ws[i] = 0.0
    ordem = sorted(range(V_loc), key=lambda idx: (-float(vals_f[idx]), idx))
    eleg_ordem = [idx for idx in ordem if ws[idx] > 0.0]
    if 0 < top_k < len(eleg_ordem):
        eleg_ordem = eleg_ordem[:top_k]
    ws_km = np.zeros((V_loc,), dtype=np.float64)
    for idx in eleg_ordem:
        ws_km[idx] = ws[idx]
    soma_km = float(ws_km.sum())
    if 0.0 < top_p < 1.0 and soma_km > 0.0:
        alvo_w = float(top_p) * soma_km
        acc = 0.0
        ws_final = np.zeros((V_loc,), dtype=np.float64)
        for idx in eleg_ordem:
            w = float(ws_km[idx])
            ws_final[idx] = w
            acc += w
            if acc > alvo_w:
                break
    else:
        ws_final = ws_km
    return ws_final / float(ws_final.sum())


@pytest.mark.parametrize("B", [3, 5, 6, 7])
def test_lote_misto_greedy_temp_dummy_e_rollback_identico(B: int) -> None:
    """Valida lote misto nos buckets intermediários `B = 3, 5, 6, 7`:
    vaga 0 greedy, vaga 1 temp>0 spec, vaga 2 temp>0 sem spec, demais ativas/dummy, com rollback idêntico."""
    V = 48
    gen = torch.Generator(device="cpu").manual_seed(777 + B)
    logits_f = (torch.randn((B * 4, V), generator=gen) * 1.5).to(torch.bfloat16)
    # Torna vaga 0 (greedy) com argmax conhecido nos drafts [11, 12, 13] -> deve aceitar 3 tokens (aceitos=3).
    logits_f[0, 11] = 12.0
    logits_f[1, 12] = 12.0
    logits_f[2, 29] = 12.0  # rejeita d2=13 -> aceitos=3, tok2=29

    logits_u16 = logits_f.view(torch.uint16).numpy()
    ids_t = np.zeros((B * 4,), dtype=np.int64)
    ids_t[0:4] = [10, 11, 12, 13]
    for b in range(1, B):
        ids_t[b * 4 : b * 4 + 4] = [2, 3, 4, 5]

    pos_t = np.array([100 + b * 10 for b in range(B)], dtype=np.int32)
    # Última vaga de `B` é dummy (`slot_id = -1`) para testar padding seguro dentro do bucket!
    slots_t = np.array([b if b < B - 1 else -1 for b in range(B)], dtype=np.int32)

    params_list = []
    for b in range(B):
        if b == 0:
            params_list.append(_empacotar_params_amostragem_req(0.0, 0.95, 0, 0.0, usar_spec=True, vocab=V))
        elif b == 2 and b < B - 1:
            params_list.append(_empacotar_params_amostragem_req(0.8, 0.9, 16, 0.01, usar_spec=False, vocab=V, seed64=42 + b))
        elif b < B - 1:
            params_list.append(_empacotar_params_amostragem_req(0.7, 0.95, 20, 0.0, usar_spec=True, vocab=V, seed64=42 + b))
        else:
            params_list.append((0, 0, 0, 0, 0, 0, 0, 0))
    params_arr = np.array(params_list, dtype=np.uint32)

    res = _emular_leviathan_lote_gpu(logits_u16, ids_t, pos_t, slots_t, params_arr, n_slots=8)

    # Vaga 0 (greedy): aceita d0=11, d1=12, rejeita d2=13 -> aceitos=3, alvos=[11, 12, 29, ...]
    assert int(res["aceitos_out"][0]) == 3
    assert res["alvos_out"][0:3].tolist() == [11, 12, 29]
    assert res["ids_draft_sync"][0:4].tolist() == [11, 12, 29, 0]
    assert int(res["pos_ds"][0]) == 100
    assert int(res["pos_s1"][0]) == 103
    assert int(res["pos_s2"][0]) == 104

    # Vaga 2 (`usar_spec=False`): sempre aceitos=1!
    if B - 1 > 2:
        assert int(res["aceitos_out"][2]) == 1
        assert 0 <= int(res["alvos_out"][8]) < V
        assert int(res["ids_draft_sync"][8]) == int(res["alvos_out"][8])
        assert res["ids_draft_sync"][9:12].tolist() == [0, 0, 0]

    # Última vaga (dummy `slot_id = -1`): valores exatos de no-op seguro!
    b_dum = B - 1
    assert int(res["aceitos_out"][b_dum]) == 1
    assert res["alvos_out"][b_dum * 4 : b_dum * 4 + 4].tolist() == [0, 0, 0, 0]
    assert res["ids_draft_sync"][b_dum * 4 : b_dum * 4 + 4].tolist() == [0, 0, 0, 0]
    assert int(res["pos_ds"][b_dum]) == 0
    assert int(res["pos_s1"][b_dum]) == 1
    assert int(res["pos_s2"][b_dum]) == 2

    # Rollback GDN/PLE idêntico ao caminho independente de 2-grafos (A5 — sem tautologia!):
    # Simula o caminho de referência 2-grafos linha a linha com a distribuição exata + mesmas uniformes SplitMix64.
    snaps = torch.arange(B * 4, dtype=torch.float32).view(B, 4, 1)
    estado_s_mg = torch.zeros((B, 1), dtype=torch.float32)
    estado_s_2g = torch.zeros((B, 1), dtype=torch.float32)
    for b in range(B - 1):
        ac_mg = int(res["aceitos_out"][b])
        assert 1 <= ac_mg <= 4
        modo_b = int(params_arr[b, 0])
        usar_temp_b = (modo_b & 1) != 0
        usar_spec_b = (modo_b & 2) != 0
        if not usar_temp_b:
            # Referência 2-grafos greedy: argmax direto em FP32 + cascata contra ids_t[b*4+1..3]
            alvos_2g = [int(torch.argmax(logits_f[b * 4 + l].float()).item()) for l in range(4)]
            nb_2g = 0
            if usar_spec_b:
                for l in range(3):
                    if alvos_2g[l] == int(ids_t[b * 4 + l + 1]):
                        nb_2g += 1
                    else:
                        break
            ac_2g = nb_2g + 1
            assert res["alvos_out"][b * 4 : b * 4 + ac_2g].tolist() == alvos_2g[:ac_2g]
        elif not usar_spec_b:
            # Referência 2-grafos sem especulação: sempre aceita exatamente 1 token (linha 0).
            ac_2g = 1
        else:
            # Referência 2-grafos temp > 0 com especulação: calcula p_ref(dk) exato em FP64 e testa cascata u_acc.
            inv_t_b = struct.unpack("<f", struct.pack("<I", int(params_arr[b, 1])))[0]
            top_p_b = struct.unpack("<f", struct.pack("<I", int(params_arr[b, 2])))[0]
            min_p_b = struct.unpack("<f", struct.pack("<I", int(params_arr[b, 3])))[0]
            top_k_b = int(params_arr[b, 4])
            seed64_b = int(params_arr[b, 5]) | (int(params_arr[b, 6]) << 32)
            nb_2g = 0
            for l in range(3):
                p_ref = _distribuicao_exata_referencia_q4(
                    logits_f[b * 4 + l].float().numpy(),
                    temperatura=1.0 / inv_t_b,
                    top_p=top_p_b,
                    top_k=top_k_b,
                    min_p=min_p_b,
                )
                dk_l = int(ids_t[b * 4 + l + 1])
                r0_l = _splitmix64_q4(seed64_b ^ (((l + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF))
                u_acc_l = _u64_para_uniform01_f64_q4(r0_l)
                if p_ref[dk_l] > 0.0 and u_acc_l < float(p_ref[dk_l]):
                    nb_2g += 1
                else:
                    break
            ac_2g = nb_2g + 1

        assert ac_mg == ac_2g, f"Accepted-count mismatch Mega-Graph ({ac_mg}) vs 2-graphs ({ac_2g}) at slot {b}"
        estado_s_mg[b] = snaps[b, ac_mg - 1]
        estado_s_2g[b] = snaps[b, ac_2g - 1]
    assert torch.equal(estado_s_mg, estado_s_2g)


def test_a1_a2_qwen4_clamp_contexto_max_e_validacao_top_p_min_p() -> None:
    """Valida A1 (clamp `pos_draft_sync/s1/s2 <= contexto_max - 1` via `params[7]`) e A2 (validação `top_p`/`min_p`)."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    codigo_puro = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", codigo, flags=re.S))

    # A1 + achado `53c06522` #1: consolidador lê `params_lote_u32[base8 + 7u]` e QSA lote protege `p_log >= pag_stride`
    # com fail-loud `0x7fc0u` em `q_rope_out`/`iq_rope_out` sem silenciar a escrita de Q.
    assert "params_lote_u32[base8 + 7u]" in codigo_puro
    assert "const bool pag_valida = (p_log < pag_stride);" in codigo_puro
    assert "if (p_log_g >= pag_stride) return;" in codigo_puro
    # A2: núcleo `temp > 0` valida `inv_temp`, `top_p` e `min_p` (alinhado ao Flash).
    assert "!isfinite(top_p) || !(top_p > 0.0f) || top_p > 1.0f" in codigo_puro
    assert "!isfinite(min_p) || min_p < 0.0f || min_p >= 1.0f" in codigo_puro

    V = 32
    ctx_max = 8192
    logits_f = torch.zeros((4, V), dtype=torch.bfloat16)
    logits_f[0, 11] = 10.0
    logits_f[1, 12] = 10.0
    logits_f[2, 13] = 10.0
    logits_f[3, 14] = 10.0
    logits_u16 = logits_f.view(torch.uint16).numpy()
    ids_t = np.array([10, 11, 12, 13], dtype=np.int64)
    slots_t = np.array([0], dtype=np.int32)

    # A1 fronteira: `pos = contexto_max - 4`, `aceitos = 4` -> sem clamp produziria `ctx_max` e `ctx_max + 1`;
    # com `contexto_max=ctx_max` em `params[7]`, ambos ficam clampados a `ctx_max - 1`!
    p_ctx = _empacotar_params_amostragem_req(0.0, 0.95, 0, 0.0, usar_spec=True, vocab=V, contexto_max=ctx_max)
    assert p_ctx[7] == ctx_max
    res_lim = _emular_leviathan_lote_gpu(
        logits_u16, ids_t, np.array([ctx_max - 4], dtype=np.int32), slots_t, np.array([p_ctx], dtype=np.uint32), n_slots=2
    )
    assert int(res_lim["aceitos_out"][0]) == 4
    assert int(res_lim["pos_ds"][0]) == ctx_max - 4
    assert int(res_lim["pos_s1"][0]) == ctx_max - 1
    assert int(res_lim["pos_s2"][0]) == ctx_max - 1

    # A2 fail-loud: `top_p` ou `min_p` corrompidos (`NaN`, `0`, `1.1`, `-0.1`, `1.0`) -> `aceitos = 0`, `alvos[0] = -1`
    # e mesmo em `erro_dr32` na fronteira `pos = ctx_max - 1`, `pos_s1/pos_s2` permanecem clampados a `ctx_max - 1`!
    inv_ok = struct.unpack("<I", struct.pack("<f", 1.0))[0]
    tp_ok = struct.unpack("<I", struct.pack("<f", 0.9))[0]
    mp_ok = struct.unpack("<I", struct.pack("<f", 0.05))[0]
    casos_invalidos = [
        (inv_ok, struct.unpack("<I", struct.pack("<f", float("nan")))[0], mp_ok),
        (inv_ok, struct.unpack("<I", struct.pack("<f", 0.0))[0], mp_ok),
        (inv_ok, struct.unpack("<I", struct.pack("<f", 1.1))[0], mp_ok),
        (inv_ok, tp_ok, struct.unpack("<I", struct.pack("<f", float("nan")))[0]),
        (inv_ok, tp_ok, struct.unpack("<I", struct.pack("<f", -0.1))[0]),
        (inv_ok, tp_ok, struct.unpack("<I", struct.pack("<f", 1.0))[0]),
    ]
    for inv_u, tp_u, mp_u in casos_invalidos:
        p_bad = np.array([[3, inv_u, tp_u, mp_u, 0, 123, 456, ctx_max]], dtype=np.uint32)
        res_err = _emular_leviathan_lote_gpu(
            logits_u16, ids_t, np.array([ctx_max - 1], dtype=np.int32), slots_t, p_bad, n_slots=2
        )
        assert int(res_err["aceitos_out"][0]) == 0
        assert int(res_err["alvos_out"][0]) == -1
        assert int(res_err["pos_s1"][0]) == ctx_max - 1
        assert int(res_err["pos_s2"][0]) == ctx_max - 1


# =================================================================================================
# 5. Integração `MotorQwen4MI300`: Mega-Grafo `B=1` e Lote `B=3/6` `temp > 0` + Overlap + Fail-Loud
# =================================================================================================


class _GrafoStub:
    """Stub de `CUDAGraph` em CPU que executa um callback a cada `replay()`."""

    def __init__(self, on_replay: Any) -> None:
        self._on_replay = on_replay
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1
        self._on_replay(self.replays)


class _LibDecF1Stub:
    """Stub mínimo da ABI v17 para testar roteamento do Mega-Grafo `temp > 0` em CPU."""

    def __init__(self) -> None:
        self.chamadas: list[str] = []

    def __getattr__(self, nome: str) -> Any:
        def _fn(*_args: Any) -> int:
            self.chamadas.append(nome)
            return 0

        return _fn


class _AlocadorQsaStub:
    paginas_usadas = 1
    paginas_livres = 100
    total_paginas = 101

    def garantir_paginas(self, st: EstadoSlotQwen4, toks: int, *_args: Any) -> None:
        prec = max(1, (int(toks) + 15) // 16)
        while len(st.paginas) < prec:
            st.paginas.append(len(st.paginas))
            st.bt_versao += 1


def _criar_motor_f1_stub(vagas: int = 8) -> MotorQwen4MI300:
    """Cria instância leve de `MotorQwen4MI300` em CPU pronta para exercitar Mega-Grafo `temp > 0` e buckets `B=1..8`."""
    m = object.__new__(MotorQwen4MI300)
    m.torch = torch
    m.vagas = vagas
    m.contexto_max = 8192
    m.paginas_qsa = 256
    m.colunas_qsa = 512
    m._pagina_pad = 256
    m._slot_pad = vagas
    m._buckets_lote = _ler_buckets_lote_qwen4(vagas, "")
    m._b_max_lote = max(m._buckets_lote)
    m._tem_mtp = True
    m._usar_hip_graph = True
    m._usar_megagrafo_b1 = True
    m._usar_megagrafo_lote = True
    m._usar_megagrafo_temp = True
    m._usar_overlap_host_lote = True
    m._usar_espalhar_estados_lote = True
    m._usar_lote_otimizar_copias = True
    m._arvore_em_prosa = False
    m._lib_dec = _LibDecF1Stub()
    m._lib_hip = object()
    m._lib_spec = None
    m._lib_lookup = None
    m._lookup_compartilhado = None
    m._alocador_qsa = _AlocadorQsaStub()
    m.eos_ids = {EOS_PLE}
    m._encerrando = False
    m._fechado = False
    m._fila_trabalhos = []
    m._fila_pendentes = []
    m._devolver_pendentes = []
    m._slots = [EstadoSlotQwen4(slot_id=s, paginas=[s, s + 16]) for s in range(vagas)]
    m._grafos_target = {}
    m._grafos_draft_sync = {}
    m._grafos_draft_cadeia = {}
    m._grafos_megagrafo_b1 = {}
    m._megagrafo_b1_regimes_falhos = set()
    m._grafos_megagrafo_b1_temp = {}
    m._megagrafo_b1_temp_regimes_falhos = set()
    m._grafos_target_lote = {}
    m._grafos_draft_lote = {}
    m._grafos_megagrafo_lote = {}
    m._megagrafo_lote_regimes_falhos = set()
    m._grafos_megagrafo_lote_temp = {}
    m._megagrafo_lote_temp_regimes_falhos = set()
    m._passos_megagrafo_lote = 0
    m._passos_megagrafo_b1_temp = 0
    m._passos_megagrafo_lote_temp = 0
    m._passos_overlap_host_lote = 0
    m._passos_overlap_host_b1 = 0
    m._total_passos_mtp = 0
    m._total_tokens_aceitos_mtp = 0
    m._total_passos_lookup_t8 = 0
    m._total_tokens_aceitos_lookup_t8 = 0
    m._total_passos_arvore_m16 = 0
    m._total_tokens_aceitos_arvore_m16 = 0
    m._total_lookup_hits = 0
    m._total_prefix_hits = 0
    m._total_tier2_restores = 0
    m._total_requisicoes = 0
    m._passos_por_bucket = {b: 0 for b in m._buckets_lote}
    m._voo_megagrafo_b1 = None
    m._voo_megagrafo_lote = None
    m._estado_megagrafo_b1_pendente = None
    m._slot_ptrs_b1_atual = 0
    m._mrope_delta_b1_gpu_val = 0
    m._buf_paginas_chave = None
    m._ultimo_slot_ids_lote = None

    b_max = m._b_max_lote
    m._buf_saida_megagrafo_b1_gpu = torch.zeros((8,), dtype=torch.int32)
    m._pin_saida_megagrafo_b1 = torch.zeros((8,), dtype=torch.int32)
    m._pin_saida_megagrafo_b1_np = m._pin_saida_megagrafo_b1.numpy()
    m._buf_ple_conv_ptrs_b1_gpu = torch.zeros((1,), dtype=torch.int64)
    m._buf_params_amostragem_b1_gpu = torch.zeros((8,), dtype=torch.int32)
    m._pin_params_amostragem_b1 = torch.zeros((8,), dtype=torch.int32)
    m._pin_params_amostragem_b1_u32_np = m._pin_params_amostragem_b1.numpy().view(np.uint32)
    m._buf_hist_leviathan_u32 = torch.zeros((1,), dtype=torch.int32)

    m._buf_h_alvo_por_slot = torch.zeros((vagas, 1, 8), dtype=torch.bfloat16)
    m._buf_x_d_raiz_por_slot = torch.zeros((vagas, 1, 8), dtype=torch.bfloat16)
    m._buf_mixed_d1_por_slot = torch.zeros((vagas, 1, 8), dtype=torch.bfloat16)
    m._views_h_alvo_por_slot = tuple(m._buf_h_alvo_por_slot[i] for i in range(vagas))
    m._views_x_d_raiz_por_slot = tuple(m._buf_x_d_raiz_por_slot[i] for i in range(vagas))
    m._views_mixed_d1_por_slot = tuple(m._buf_mixed_d1_por_slot[i] for i in range(vagas))
    m._refs_bufs_slot_views = (m._buf_h_alvo_por_slot, m._buf_x_d_raiz_por_slot, m._buf_mixed_d1_por_slot)

    # Buffers lote
    l_lote = b_max * T_PASSO_MTP
    m._buf_saida_megagrafo_lote_gpu = torch.zeros((b_max, 8), dtype=torch.int32)
    m._pin_saida_megagrafo_lote = torch.zeros((b_max, 8), dtype=torch.int32)
    m._pin_saida_megagrafo_lote_np = m._pin_saida_megagrafo_lote.numpy()
    m._views_saida_mg_lote_pin = {bv: m._pin_saida_megagrafo_lote[:bv] for bv in m._buckets_lote if bv >= 2}
    m._views_saida_mg_lote_gpu = {bv: m._buf_saida_megagrafo_lote_gpu[:bv] for bv in m._buckets_lote if bv >= 2}
    m._refs_saida_mg_lote = (m._pin_saida_megagrafo_lote, m._buf_saida_megagrafo_lote_gpu)
    m._buf_slot_ids_lote_gpu = torch.full((b_max,), -1, dtype=torch.int32)
    m._pin_slot_ids_lote = torch.full((b_max,), -1, dtype=torch.int32)
    m._pin_slot_ids_lote_np = m._pin_slot_ids_lote.numpy()
    m._buf_pos_lote_gpu = torch.zeros((b_max,), dtype=torch.int32)
    m._pin_pos_lote = torch.zeros((b_max,), dtype=torch.int32)
    m._pin_pos_lote_np = m._pin_pos_lote.numpy()
    m._buf_mrope_delta_lote_gpu = torch.zeros((b_max,), dtype=torch.int32)
    m._pin_mrope_delta_lote = torch.zeros((b_max,), dtype=torch.int32)
    m._pin_mrope_delta_lote_np = m._pin_mrope_delta_lote.numpy()
    m._buf_ids_target_lote_gpu = torch.zeros((l_lote,), dtype=torch.int64)
    m._pin_ids_target_lote = torch.zeros((l_lote,), dtype=torch.int64)
    m._pin_ids_target_lote_np = m._pin_ids_target_lote.numpy()
    m._buf_ids_ple_ext_lote_gpu = torch.full((b_max, T_PASSO_MTP + 2), EOS_PLE, dtype=torch.int64)
    m._pin_ids_ple_ext_lote = torch.full((b_max, T_PASSO_MTP + 2), EOS_PLE, dtype=torch.int64)
    m._pin_ids_ple_ext_lote_np = m._pin_ids_ple_ext_lote.numpy()
    m._pin_aceitos_lote = torch.ones((b_max,), dtype=torch.int32)
    m._pin_aceitos_lote_np = m._pin_aceitos_lote.numpy()
    m._pin_pos_draft_sync_lote = torch.zeros((b_max,), dtype=torch.int32)
    m._pin_pos_draft_sync_lote_np = m._pin_pos_draft_sync_lote.numpy()
    m._pin_pos_draft_s1_lote = torch.ones((b_max,), dtype=torch.int32)
    m._pin_pos_draft_s1_lote_np = m._pin_pos_draft_s1_lote.numpy()
    m._pin_pos_draft_s2_lote = torch.full((b_max,), 2, dtype=torch.int32)
    m._pin_pos_draft_s2_lote_np = m._pin_pos_draft_s2_lote.numpy()
    m._pin_ids_draft_sync_lote = torch.zeros((l_lote,), dtype=torch.int64)
    m._pin_ids_draft_sync_lote_np = m._pin_ids_draft_sync_lote.numpy()
    m._buf_params_amostragem_lote_gpu = torch.zeros((b_max, 8), dtype=torch.int32)
    m._pin_params_amostragem_lote = torch.zeros((b_max, 8), dtype=torch.int32)
    m._pin_params_amostragem_lote_u32_np = m._pin_params_amostragem_lote.numpy().view(np.uint32)
    m._buf_paginas_lote_chaves = [None] * b_max
    m._ple_conv_ptr_por_slot_np = np.arange(vagas + 1, dtype=np.int64)
    m._gdn_conv_ptrs_mat_np = np.zeros((30, vagas + 1), dtype=np.int64)
    m._gdn_s_ptrs_mat_np = np.zeros((30, vagas + 1), dtype=np.int64)
    m._pin_ple_conv_ptrs_lote = torch.zeros((b_max,), dtype=torch.int64)
    m._pin_ple_conv_ptrs_lote_np = m._pin_ple_conv_ptrs_lote.numpy()
    m._pin_gdn_conv_ptrs_lote = torch.zeros((30, b_max), dtype=torch.int64)
    m._pin_gdn_conv_ptrs_lote_np = m._pin_gdn_conv_ptrs_lote.numpy()
    m._pin_gdn_s_ptrs_lote = torch.zeros((30, b_max), dtype=torch.int64)
    m._pin_gdn_s_ptrs_lote_np = m._pin_gdn_s_ptrs_lote.numpy()
    m._buf_ple_conv_ptrs_lote_gpu = torch.zeros((b_max,), dtype=torch.int64)
    m._buf_gdn_conv_ptrs_lote_gpu = torch.zeros((30, b_max), dtype=torch.int64)
    m._buf_gdn_s_ptrs_lote_gpu = torch.zeros((30, b_max), dtype=torch.int64)
    m._buf_h2d_target_lote_gpu = None
    m._pin_h2d_target_lote = None
    m._buf_meta_target_lote_i32_gpu = None
    m._pin_meta_target_lote_i32 = None
    m._buf_ptrs_lote_gpu = None
    m._pin_ptrs_lote = None
    m._refs_staging_lote_mv = None
    m._sincronizar_buf_paginas_slot = lambda st: setattr(
        m, "_buf_paginas_chave", (st.slot_id, st.geracao, st.bt_versao, len(st.paginas))
    )
    m._sincronizar_ptrs_slot_b1 = lambda s: setattr(m, "_slot_ptrs_b1_atual", s)
    m._enviar_inputs_target_b1 = lambda **_kw: True
    m._sincronizar_paginas_lote_em_bloco = lambda faixas: [
        m._buf_paginas_lote_chaves.__setitem__(
            r, (st.slot_id, st.geracao, st.bt_versao, len(st.paginas)) if st is not None else (-1, -1, -1, 0)
        )
        for r, st in faixas
    ]
    m._materializar_estado_b1_se_pendente = lambda *_a, **_kw: None
    m._lookup_adicionar = lambda *_a, **_kw: None
    m._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None
    return m


def test_megagrafo_b1_temp_overlap_e_seeds_frescas() -> None:
    """Valida Mega-Grafo `B=1 temp > 0` + Overlap Host-GPU: seeds frescas por passo e contador `passos_megagrafo_b1_temp`."""
    m = _criar_motor_f1_stub(vagas=4)
    st = m._slots[0]
    st.tokens_em_cache = [1, 2, 3, 4]
    trab = _TrabalhoQwen4(
        id_req="b1-temp",
        prompt_ids=[1, 2, 3, 4],
        max_tokens=10,
        temperatura=0.7,
        top_p=0.95,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        estado=st,
        tok_atual=50,
        drafts=[51, 52, 53],
        pos_atual=4,
        top_k=40,
        min_p=0.02,
    )

    pacotes = [
        [51, 60, 0, 0, 2, 61, 62, 63],  # Passo 1: aceita 2 (51, 60), drafts (61, 62, 63)
        [61, 62, 70, 0, 3, 71, 72, 73],  # Passo 2 (overlap!): aceita 3 (61, 62, 70)
    ]
    seeds_vistas: list[int] = []

    def _on_replay(idx: int) -> None:
        p = m._buf_params_amostragem_b1_gpu.numpy().view(np.uint32)
        assert int(p[0]) == 3  # temp>0 + usar_spec
        assert int(p[4]) == 40  # top_k=40
        seeds_vistas.append(int(p[5]) | (int(p[6]) << 32))
        m._buf_saida_megagrafo_b1_gpu.copy_(torch.tensor(pacotes[idx - 1], dtype=torch.int32))

    grafo_b1_temp = _GrafoStub(_on_replay)
    m._grafos_megagrafo_b1_temp[False] = grafo_b1_temp

    random.seed(20261212)
    m._executar_passo_b1_trabalho(trab)
    # Passo 1 disparou overlap para o Passo 2!
    assert grafo_b1_temp.replays == 2
    assert m._voo_megagrafo_b1 is not None
    assert m._voo_megagrafo_b1["eh_temp"] is True
    assert m._passos_megagrafo_b1_temp == 1
    assert m._passos_overlap_host_b1 == 1
    assert len(seeds_vistas) == 2 and seeds_vistas[0] != seeds_vistas[1]
    assert trab.gerados == [51, 60]

    # Consome o Passo 2 que já estava em voo (desarmando overlap para fechar).
    m._permitir_overlap_passo_atual = False
    m._executar_passo_b1_trabalho(trab)
    assert m._voo_megagrafo_b1 is None
    assert m._passos_megagrafo_b1_temp == 2
    assert trab.gerados == [51, 60, 61, 62, 70]


def test_megagrafo_lote_bucket_intermediario_b3_misto_e_overlap() -> None:
    """Valida Mega-Grafo Lote `B=3` (sem pad!) com lote misto greedy + `temp > 0` + Overlap Host-GPU + `/api/estado`."""
    m = _criar_motor_f1_stub(vagas=8)
    ativos: list[_TrabalhoQwen4] = []
    # Req 0: greedy (`temp=0.0`), Req 1: `temp=0.7, top_p=0.95`, Req 2: `temp=0.9, top_k=32, min_p=0.05`
    cfgs = [(0.0, 0.95, 0, 0.0), (0.7, 0.95, 0, 0.0), (0.9, 0.9, 32, 0.05)]
    for i, (tp, topp, topk, minp) in enumerate(cfgs):
        st = m._slots[i]
        st.tokens_em_cache = [10 + i, 20 + i]
        ativos.append(
            _TrabalhoQwen4(
                id_req=f"req-{i}",
                prompt_ids=[10 + i, 20 + i],
                max_tokens=12,
                temperatura=tp,
                top_p=topp,
                parar=[],
                parar_em_eos=True,
                resetar_sempre=False,
                estado=st,
                tok_atual=100 + i * 10,
                drafts=[101 + i * 10, 102 + i * 10, 103 + i * 10],
                pos_atual=2,
                top_k=topk,
                min_p=minp,
            )
        )

    # Bucket escolhido para 3 ativos DEVE ser exatamente B=3 (ZERO padding!).
    assert m._escolher_bucket_lote(3) == 3

    pacote_p1 = torch.tensor(
        [
            [2, 101, 105, 0, 0, 106, 107, 108],
            [1, 119, 0, 0, 0, 116, 117, 118],
            [3, 121, 122, 129, 0, 126, 127, 128],
        ],
        dtype=torch.int32,
    )
    pacote_p2 = torch.tensor(
        [
            [1, 109, 0, 0, 0, 130, 131, 132],
            [2, 116, 119, 0, 0, 133, 134, 135],
            [1, 128, 0, 0, 0, 136, 137, 138],
        ],
        dtype=torch.int32,
    )
    params_vistos: list[np.ndarray] = []

    def _on_replay(idx: int) -> None:
        p = m._buf_params_amostragem_lote_gpu[:3].numpy().view(np.uint32).copy()
        params_vistos.append(p)
        # Req 0 greedy (`modo_flags=2`), Req 1 e 2 `temp > 0` (`modo_flags=3`).
        assert int(p[0, 0]) == 2
        assert int(p[1, 0]) == 3
        assert int(p[2, 0]) == 3
        assert int(p[2, 4]) == 32
        pac = pacote_p1 if idx == 1 else pacote_p2
        m._buf_saida_megagrafo_lote_gpu[:3].copy_(pac)

    grafo_b3_temp = _GrafoStub(_on_replay)
    m._grafos_megagrafo_lote_temp[(3, False)] = grafo_b3_temp

    random.seed(999)
    m._executar_passo_lote_batched(ativos)
    assert grafo_b3_temp.replays == 2  # Passo 1 + launch-ahead Passo 2!
    assert m._voo_megagrafo_lote is not None
    assert m._voo_megagrafo_lote["B_bkt"] == 3
    assert m._voo_megagrafo_lote["eh_temp"] is True
    assert m._passos_megagrafo_lote_temp == 1
    assert m._passos_por_bucket[3] == 1
    assert m._passos_overlap_host_lote == 1
    # Seeds de Req 1 e Req 2 mudaram entre Passo 1 e Passo 2!
    s1_p1 = int(params_vistos[0][1, 5]) | (int(params_vistos[0][1, 6]) << 32)
    s1_p2 = int(params_vistos[1][1, 5]) | (int(params_vistos[1][1, 6]) << 32)
    assert s1_p1 != s1_p2

    # Consome o Passo 2 em voo.
    m._permitir_overlap_passo_atual = False
    m._executar_passo_lote_batched(ativos)
    assert m._voo_megagrafo_lote is None
    assert m._passos_megagrafo_lote_temp == 2
    assert m._passos_por_bucket[3] == 2
    assert ativos[0].gerados == [101, 105, 109]
    assert ativos[1].gerados == [119, 116, 119]
    assert ativos[2].gerados == [121, 122, 129, 128]

    # Telemetria `/api/estado` expõe `passos_megagrafo_b1_temp`, `passos_megagrafo_lote_temp` e `buckets_lote`.
    m.tabela_ple_gpu = torch.zeros((1,), dtype=torch.uint8)
    m._perfil_host = type("_P", (), {"para_dict": lambda self: {}})()
    m._metricas_carga_shards = {}
    m._cache_ram = type("_C", (), {"metricas": lambda self: {}})()
    m._pool_prep = type("_PP", (), {"metricas": lambda self: {}})()
    m._pool_ckpts_gdn = None
    est = m._metricas_cache_radix()
    assert est["buckets_lote"] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert est["passos_megagrafo_b1_temp"] == 0
    assert est["passos_megagrafo_lote_temp"] == 2
    assert est["megagrafo_temp_habilitado"] is True
    assert est["grafos_megagrafo_lote_temp"] == 1


def test_megagrafo_temp_fail_loud_sentinela_dr32_no_d2h() -> None:
    """Sentinela D-R32-1 (`aceitos == 0` ou token `< 0`) no D2H dispara `RuntimeError` fail-loud em B=1 e Lote."""
    m = _criar_motor_f1_stub(vagas=4)
    st0 = m._slots[0]
    st1 = m._slots[1]
    st0.tokens_em_cache = [1, 2]
    st1.tokens_em_cache = [3, 4]
    t0 = _TrabalhoQwen4("r0", [1, 2], 5, 0.8, 0.95, [], True, False, estado=st0, tok_atual=10, drafts=[11, 12, 13], pos_atual=2)
    t1 = _TrabalhoQwen4("r1", [3, 4], 5, 0.8, 0.95, [], True, False, estado=st1, tok_atual=20, drafts=[21, 22, 23], pos_atual=2)

    # 1. B=1 com `aceitos = 0`, `tok0 = -1`.
    m._buf_saida_megagrafo_b1_gpu.copy_(torch.tensor([-1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="invalid aceitos=0"):
        m._consumir_pacote_mg_b1_e_overlap(
            t0, st0, [10, 11, 12, 13], [11, 12, 13], 2, False, permitir_overlap=False, eh_temp=True
        )
    assert t0.gerados == []
    assert st0.h_alvo_ultimo is None

    # 2. Lote B=2 com faixa 1 retornando `aceitos = 0` e `tok0 = -1` (D-R32-1).
    m._buf_saida_megagrafo_lote_gpu[:2].copy_(
        torch.tensor([[1, 15, 0, 0, 0, 16, 17, 18], [0, -1, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)
    )
    with pytest.raises(RuntimeError, match="invalid aceitos=0"):
        m._consumir_pacote_mg_lote_e_overlap(
            [t0, t1],
            2,
            False,
            [0, 1],
            [[10, 11, 12, 13], [20, 21, 22, 23]],
            [(11, 12, 13), (21, 22, 23)],
            permitir_overlap=False,
            eh_temp=True,
        )
    assert t0.gerados == [] and t1.gerados == []

    # 3. Lote B=2 com `aceitos = 1` mas `tok0 = -1` (sentinela de token negativo).
    m._buf_saida_megagrafo_lote_gpu[:2].copy_(
        torch.tensor([[1, 15, 0, 0, 0, 16, 17, 18], [1, -1, 0, 0, 0, 26, 27, 28]], dtype=torch.int32)
    )
    with pytest.raises(RuntimeError, match="outside the vocabulary"):
        m._consumir_pacote_mg_lote_e_overlap(
            [t0, t1],
            2,
            False,
            [0, 1],
            [[10, 11, 12, 13], [20, 21, 22, 23]],
            [(11, 12, 13), (21, 22, 23)],
            permitir_overlap=False,
            eh_temp=True,
        )


def test_corpo_megagrafo_lote_temp_le_lm_head_uma_unica_vez() -> None:
    """Confirma que `_corpo_megagrafo_lote_temp_rapido` despacha `mk_q4_lm_head_logits_lote_bf16` 1 única vez
    e `mk_q4_amostrar_leviathan_preparar_draft_lote` 1 única vez, sem nunca chamar `F.linear` nem `lm_head_argmax`."""
    m = _criar_motor_f1_stub(vagas=8)
    m._buf_logits_lote_bf16 = torch.zeros((24, 64), dtype=torch.bfloat16)
    m._buf_lm_max_vals = torch.zeros((24, 1), dtype=torch.float32)
    m._buf_scratch_leviathan_i32 = torch.zeros((64,), dtype=torch.int32)
    m._buf_alvos_i32_gpu = torch.zeros((24,), dtype=torch.int32)
    m._buf_aceitos_lote_gpu = torch.ones((8,), dtype=torch.int32)
    m._buf_ids_draft_sync_lote_gpu = torch.zeros((24,), dtype=torch.int64)
    m._buf_pos_draft_sync_lote_gpu = torch.zeros((8,), dtype=torch.int32)
    m._buf_pos_draft_s1_lote_gpu = torch.ones((8,), dtype=torch.int32)
    m._buf_pos_draft_s2_lote_gpu = torch.full((8,), 2, dtype=torch.int32)
    m._buf_drafts_out_lote_i32_gpu = torch.zeros((3, 8), dtype=torch.int32)
    m.pesos_gpu = {"lm_head.weight": torch.zeros((16, 16), dtype=torch.bfloat16)}

    class _CudaFake:
        class _St:
            cuda_stream = 0

        @staticmethod
        def current_stream() -> Any:
            return _CudaFake._St()

    m.torch = type("_T", (), {"cuda": _CudaFake})()
    chamadas_target: list[tuple[int, bool, bool]] = []
    chamadas_draft: list[tuple[int, bool]] = []

    def _target_stub(B: int, eh_longo: bool, *, usar_logits_hip: bool = False) -> None:
        chamadas_target.append((B, eh_longo, usar_logits_hip))
        assert usar_logits_hip is True
        m._executar_lm_head_logits_rapido(1024, m._buf_logits_lote_bf16.data_ptr(), B * 4, 0, "teste")

    m._corpo_target_lote_rapido = _target_stub
    m._corpo_draft_lote_rapido = lambda B, eh_longo: chamadas_draft.append((B, eh_longo))

    m._corpo_megagrafo_lote_temp_rapido(6, False)
    assert chamadas_target == [(6, False, True)]
    assert chamadas_draft == [(6, False)]
    assert m._lib_dec.chamadas == [
        "mk_q4_lm_head_logits_lote_bf16",
        "mk_q4_amostrar_leviathan_preparar_draft_lote",
        "mk_q4_empacotar_saida_megagrafo_batched",
    ]
