"""Testes unitários CPU da Frente F1-Flash: Mega-Grafo de Lote `B=1..8` em `temp > 0` / Misto + Buckets Intermediários.

Cobertura sem GPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`):
- Auditoria estática ABI v6 (35 símbolos `mk_fn_*`, preservação 100% da ABI v5, `kOrdBf16PosInf = 0xFF80u`,
  zero `__shfl`, `atomicAdd` exclusivo em `hist[]`, suporte `L = 12, 20, 24, 28` em todos os kernels).
- Sanitização de `top_k` antes de `uint32` sem wrap `2^32` (Lição #3 da Rodada 1).
- Buckets intermediários `B = 3, 5, 6, 7` via `FLASH_BUCKETS_LOTE` e padrão `(1..8)` com `FLASH_PULAR_N5_HIPGRAPH=1`
  vs `(1, 2, 4, 8)` no modo legado N5.
- Espelho CPU fiel de `mk_fn_amostrar_leviathan_preparar_draft_lote`:
  * Lote misto (greedy `temp=0` + `temp=0.7` + `temp=1.0` + vaga dummy com `NaN`/`+Inf` ignorada sem erro);
  * Fail-loud D-R32-1 para `NaN`, `+Inf` (`0x7F80 -> ord=0xFF80u`) e massa zero (grava `-1` e `aceitos=0`,
    host levanta `RuntimeError`);
  * Prova estatística Leviathan `δ = 0` Monte Carlo em lote heterogêneo `B=4` (TV dentro do erro padrão).
- Paridade exata de rollback/estado entre caminho 2-grafos vs Mega-Grafo lote `temp > 0` (em `B=3` e `B=4` misto),
  overlap Host-GPU (`modo="lote_temp"`) com drenagem segura e telemetria `/api/estado`.

@package megakernel.tests
@llmdoc Testes determinísticos CPU puros (zero acesso à GPU local ou MI300X).
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import struct
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from redline.engine import flash_next_engine as motor_mod
from redline.engine.flash_next_engine import (
    BUCKETS_LOTE_HIPGRAPH_MI300,
    BUCKETS_LOTE_MI300,
    CAMADAS_GDN_QWEN38,
    EOS_PLE_QWEN38,
    FLAG_VAGA_DUMMY,
    FLAG_VAGA_GREEDY,
    FLAG_VAGA_TEMP,
    FLASH_DECODE_ABI_VERSAO,
    MAX_L_DEC_FLASH,
    OCULTO_QWEN38,
    PASSOS_DRAFT_MTP,
    SIMBOLOS_FLASH_DECODE_ABI_V5,
    SIMBOLOS_FLASH_DECODE_ABI_V6,
    SIMBOLOS_FLASH_DECODE_ABI_V7,
    SIMBOLOS_FLASH_DECODE_ABI_V8,
    T_PASSO_MTP,
    VOCAB_QWEN38,
    EstadoSlotMI300,
    MotorStandaloneMI300,
    _ErroValidacaoColetaVoo,
    _configurar_assinaturas_flash_decode,
    _empacotar_params_amostragem_b1,
    _empacotar_params_amostragem_lote,
    _interpretar_flash_buckets_lote,
)


RAIZ_REPO = Path(__file__).resolve().parent.parent
CAMINHO_HIP_FLASH = RAIZ_REPO / "kernels" / "gfx942" / "flash_decode.hip"

_K_ORD_NAN = 0xFFFFFFFF
_K_ORD_POS_INF = 0xFF80


# =================================================================================================
# ESPELHO CPU EXATO DO KERNEL `mk_fn_amostrar_leviathan_preparar_draft_lote` (ABI v6)
# =================================================================================================


def _f32_para_bf16_u16(val: float) -> int:
    """Converte float32 para BF16 round-to-nearest-even (mesma semântica de `f32_para_bf16_rne`).

    @param val Valor em ponto flutuante (inclui `NaN`, `+Inf`, `-Inf`).
    @return Representação `uint16` dos 16 bits superiores IEEE-754.
    @llmdoc Canonicaliza `-0.0` para `+0.0` e preserva `NaN` / `+Inf` / `-Inf`.
    """
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    if (u & 0x7FFFFFFF) == 0x7F800000:
        return (u >> 16) & 0xFFFF
    lsb = (u >> 16) & 1
    u_r = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    bits = (u_r >> 16) & 0xFFFF
    if bits == 0x8000:
        bits = 0x0000
    return bits


def _bf16_u16_para_f32(bits: int) -> float:
    """Converte bits BF16 `uint16` para float Python exato."""
    return struct.unpack("<f", struct.pack("<I", (int(bits) & 0xFFFF) << 16))[0]


def _bf16_para_ord_seguro(bits: int) -> int:
    """Espelho exato de `bf16_para_ord_seguro` em `flash_decode_aux.hip`."""
    b = int(bits) & 0xFFFF
    if (b & 0x7FFF) > 0x7F80:
        return _K_ORD_NAN
    if b == 0x8000:
        b = 0x0000
    return ((~b) & 0xFFFF) if (b & 0x8000) else (b ^ 0x8000)


def _ord_para_f32(ord_v: int) -> float:
    """Espelho exato de `ord_para_f32` em `flash_decode_aux.hip`."""
    bits = (ord_v ^ 0x8000) if (ord_v & 0x8000) else ((~ord_v) & 0xFFFF)
    return _bf16_u16_para_f32(bits)


def _splitmix64_amostra(x: int) -> int:
    """Espelho exato de `splitmix64_amostra` em `flash_decode_aux.hip`."""
    m = 0xFFFFFFFFFFFFFFFF
    x = (x + 0x9E3779B97F4A7C15) & m
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m
    return (x ^ (x >> 31)) & m


def _u64_para_uniform01_f64(r: int) -> float:
    """Espelho exato de `u64_para_uniform01_f64` em `flash_decode_aux.hip`."""
    return float((r & 0xFFFFFFFFFFFFFFFF) >> 11) * (1.0 / 9007199254740992.0)


def _calcular_peso_softmax_f64(z: float, max_z: float, inv_temp: float) -> float:
    """Espelho exato de `calcular_peso_softmax_f64` em `flash_decode_aux.hip`."""
    if math.isinf(max_z) and max_z > 0.0:
        return 1.0 if (math.isinf(z) and z > 0.0) else 0.0
    if not math.isfinite(z) or not math.isfinite(max_z):
        return 0.0
    arg = (z - max_z) * inv_temp
    if arg >= 0.0:
        return 1.0
    if arg < -700.0:
        return 0.0
    return math.exp(arg)


def _passa_min_p_f64(w: float, z: float, max_z: float, min_p: float) -> bool:
    """Espelho exato de `passa_min_p_f64` em `flash_decode_aux.hip`."""
    if min_p <= 0.0:
        return True
    if z >= max_z:
        return True
    return w >= min_p


def _distribuicao_alvo_exata_bf16(
    row_bf16_u16: np.ndarray,
    temperatura: float,
    *,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
) -> np.ndarray:
    """Calcula em FP64 a distribuição alvo exata sobre logits BF16 após `min_p`, `top_k` e `top_p`.

    @param row_bf16_u16 Vetor `uint16 [V]` com bits BF16 finitos.
    @param temperatura Temperatura `> 0.0`.
    @param top_p Nucleus sampling em `(0, 1]`.
    @param top_k Limite `top_k` (`0` = desabilitado).
    @param min_p Filtro relativo `min_p` em `[0, 1)`.
    @return Vetor FP64 `[V]` normalizado somando `1.0`.
    @llmdoc Referência matemática exata para a prova Monte Carlo Leviathan `δ = 0`.
    """
    V = len(row_bf16_u16)
    ords = np.array([_bf16_para_ord_seguro(int(b)) for b in row_bf16_u16], dtype=np.int64)
    assert not np.any((ords == _K_ORD_NAN) | (ords >= _K_ORD_POS_INF))
    inv_temp = 1.0 / max(float(temperatura), 1e-5)
    max_ord = int(ords.max())
    max_z = _ord_para_f32(max_ord)
    zs = np.array([_ord_para_f32(int(o)) for o in ords], dtype=np.float64)
    ws = np.array([_calcular_peso_softmax_f64(float(z), max_z, inv_temp) for z in zs], dtype=np.float64)
    passou = np.array([_passa_min_p_f64(float(ws[v]), float(zs[v]), max_z, float(min_p)) for v in range(V)])
    pares = sorted([(-int(ords[v]), v) for v in range(V) if passou[v]])
    if top_k > 0 and top_k < len(pares):
        pares = pares[:top_k]
    pesos_ord = [float(ws[v]) for _, v in pares]
    w_tot = sum(pesos_ord)
    if 0.0 < top_p < 1.0 and w_tot > 0.0:
        alvo = float(top_p) * w_tot
        acc = 0.0
        n_keep = len(pares)
        for idx, w in enumerate(pesos_ord):
            acc += w
            if acc > alvo:
                n_keep = idx + 1
                break
        pares = pares[:n_keep]
        pesos_ord = pesos_ord[:n_keep]
    w_f = sum(pesos_ord)
    probs = np.zeros(V, dtype=np.float64)
    for (_, v), w in zip(pares, pesos_ord):
        probs[v] = w / w_f
    return probs


def _executar_kernel_leviathan_lote_cpu(
    logits_lote_bf16: np.ndarray,
    ids_target_lote: list[int],
    pos_atual_lote: list[int],
    params_lote_u32: np.ndarray,
    flags_vaga_u32: np.ndarray,
    *,
    contexto_max: int = 4096,
) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Espelho CPU fiel 1:1 de `mk_fn_amostrar_leviathan_preparar_draft_lote` (ABI v6).

    @param logits_lote_bf16 Matriz `uint16 [4 * B, V]` com bits BF16.
    @param ids_target_lote Lista `int` `[4 * B]` com `[tok_atual, d0, d1, d2]` por vaga.
    @param pos_atual_lote Lista `int` `[B]` com posições lógicas por vaga.
    @param params_lote_u32 Matriz `uint32 [B, 6]` com parâmetros empacotados por vaga.
    @param flags_vaga_u32 Vetor `uint32 [B]` (`0=dummy, 1=temp>0, 2=greedy`).
    @param contexto_max Limite máximo de contexto (`>= 4`).
    @return Tupla `(alvos_out [4*B], aceitos_out [B], ids_draft_sync [4*B], pos_d1 [B], pos_d2 [B])`.
    @llmdoc Reproduz exatamente a semântica D-R32-1 fail-loud, o modo greedy em lote misto, o descarte de vagas
            dummy e a partição contígua de `top_p`/residual sem corrida de ULP de `flash_decode_aux.hip`.
    """
    B = len(pos_atual_lote)
    L, V = logits_lote_bf16.shape
    assert L == 4 * B
    pos_lim = contexto_max - 1

    alvos_out = [0] * (4 * B)
    aceitos_out = [1] * B
    ids_draft_sync = [0] * (4 * B)
    pos_d1 = [0] * B
    pos_d2 = [0] * B

    for r in range(B):
        flag_v = int(flags_vaga_u32[r])
        row0 = r * 4
        pos_r = int(pos_atual_lote[r])
        if flag_v == FLAG_VAGA_DUMMY:
            alvos_out[row0 : row0 + 4] = [0, 0, 0, 0]
            aceitos_out[r] = 1
            ids_draft_sync[row0 : row0 + 4] = [0, 0, 0, 0]
            pos_d1[r] = min(pos_lim, pos_r + 1)
            pos_d2[r] = min(pos_lim, pos_r + 2)
            continue

        sc_tok = [0, 0, 0, 0]
        sc_flg = [0, 0, 0, 0]

        for l in range(4):
            row_bits = logits_lote_bf16[row0 + l]
            ords = np.array([_bf16_para_ord_seguro(int(b)) for b in row_bits], dtype=np.int64)
            nao_finitos = int(np.sum((ords == _K_ORD_NAN) | (ords >= _K_ORD_POS_INF)))

            if flag_v == FLAG_VAGA_GREEDY:
                if V <= 0:
                    sc_tok[l] = -1
                    sc_flg[l] = -1
                    continue
                # Paridade com greedy puro (`eh_melhor_topk_f32` / `torch.argmax`):
                # `NaN (0xFFFFFFFF) > +Inf (0xFF80) > finitos > -Inf (0x007F)`, menor `v` no empate.
                max_ord = int(ords.max())
                win_v = int(np.argmax(ords == max_ord))
                dk = int(ids_target_lote[row0 + l + 1]) if l < 3 else -1
                sc_tok[l] = win_v
                sc_flg[l] = 1 if (l < 3 and dk == win_v) else 0
                continue

            if flag_v != FLAG_VAGA_TEMP:
                sc_tok[l] = -1
                sc_flg[l] = -1
                continue

            p_r = params_lote_u32[r]
            inv_temp = struct.unpack("<f", struct.pack("<I", int(p_r[0])))[0]
            top_p = struct.unpack("<f", struct.pack("<I", int(p_r[1])))[0]
            min_p = struct.unpack("<f", struct.pack("<I", int(p_r[2])))[0]
            top_k_raw = int(p_r[3])
            top_k = 0 if top_k_raw >= V else top_k_raw
            seed64 = int(p_r[4]) | (int(p_r[5]) << 32)

            if (
                not math.isfinite(inv_temp)
                or not (inv_temp > 0.0)
                or not math.isfinite(top_p)
                or not (0.0 < top_p <= 1.0)
                or not math.isfinite(min_p)
                or min_p < 0.0
                or min_p >= 1.0
            ):
                sc_tok[l] = -1
                sc_flg[l] = -1
                continue

            if nao_finitos > 0 or V <= 0:
                sc_tok[l] = -1
                sc_flg[l] = -1
                continue

            max_ord = int(ords.max())
            max_z = _ord_para_f32(max_ord)
            if not math.isfinite(max_z):
                sc_tok[l] = -1
                sc_flg[l] = -1
                continue

            hist = np.bincount(ords, minlength=65536).astype(np.int64)
            ords_ativos = np.flatnonzero(hist)[::-1]
            c_tot = 0
            w_tot = 0.0
            itens_minp: list[tuple[int, int, float]] = []
            for o_np in ords_ativos:
                o_i = int(o_np)
                c_i = int(hist[o_i])
                z_i = _ord_para_f32(o_i)
                w_i = _calcular_peso_softmax_f64(z_i, max_z, inv_temp)
                if _passa_min_p_f64(w_i, z_i, max_z, min_p):
                    c_tot += c_i
                    w_tot += float(c_i) * w_i
                    itens_minp.append((o_i, c_i, w_i))

            if c_tot == 0 or not (w_tot > 0.0) or not math.isfinite(w_tot):
                sc_tok[l] = -1
                sc_flg[l] = -1
                continue

            # 2b. top_k
            if top_k > 0 and top_k < c_tot:
                acc_c = 0
                acc_w = 0.0
                ord_lim_km = 0
                qtd_lim_km = 0
                w_pos_km = 0.0
                for o_i, c_i, w_i in itens_minp:
                    if acc_c + c_i >= top_k:
                        q = top_k - acc_c
                        ord_lim_km = o_i
                        qtd_lim_km = q
                        w_pos_km = acc_w + float(q) * w_i
                        break
                    acc_c += c_i
                    acc_w += float(c_i) * w_i
            else:
                ord_lim_km, qtd_lim_km, _ = itens_minp[-1]
                w_pos_km = w_tot

            ord_corte = ord_lim_km
            qtd_corte = qtd_lim_km
            w_final = w_pos_km

            # 2c. top_p (partição contígua livre de corrida ULP)
            if 0.0 < top_p < 1.0 and w_pos_km > 0.0:
                alvo_w = float(top_p) * w_pos_km
                if alvo_w < w_pos_km:
                    acc_w = 0.0
                    ult_ord = _K_ORD_NAN
                    ult_c = 0
                    ult_acc = 0.0
                    achou = False
                    for o_i, c_i, w_i in itens_minp:
                        if o_i < ord_lim_km:
                            break
                        c_ef = min(c_i, qtd_lim_km) if o_i == ord_lim_km else c_i
                        if c_ef <= 0 or not (w_i > 0.0):
                            continue
                        bw = float(c_ef) * w_i
                        ult_ord = o_i
                        ult_c = c_ef
                        ult_acc = acc_w + bw
                        if acc_w + bw > alvo_w:
                            diff = alvo_w - acc_w
                            m = (int(math.floor(diff / w_i)) + 1) if diff >= 0.0 else 1
                            m = min(max(m, 1), c_ef)
                            while m > 1 and acc_w + float(m - 1) * w_i > alvo_w:
                                m -= 1
                            while m < c_ef and acc_w + float(m) * w_i <= alvo_w:
                                m += 1
                            ord_corte = o_i
                            qtd_corte = m
                            w_final = acc_w + float(m) * w_i
                            achou = True
                            break
                        acc_w += bw
                    if not achou and ult_ord != _K_ORD_NAN:
                        ord_corte = ult_ord
                        qtd_corte = ult_c
                        w_final = ult_acc

            # 3. Verificação Leviathan δ = 0
            dk = int(ids_target_lote[row0 + l + 1]) if l < 3 else -1
            ord_dk = int(ords[dk]) if (0 <= dk < V) else _K_ORD_NAN
            dk_valido = False
            w_dk = 0.0
            if ord_dk != _K_ORD_NAN and ord_dk < _K_ORD_POS_INF and ord_dk >= ord_corte:
                entra = True
                if ord_dk == ord_corte and qtd_corte < int(hist[ord_corte]):
                    cnt_ant = int(np.sum(ords[:dk] == ord_corte))
                    entra = cnt_ant < qtd_corte
                if entra:
                    z_dk = _ord_para_f32(ord_dk)
                    w_cand = _calcular_peso_softmax_f64(z_dk, max_z, inv_temp)
                    if _passa_min_p_f64(w_cand, z_dk, max_z, min_p):
                        dk_valido = True
                        w_dk = w_cand

            r0 = _splitmix64_amostra(seed64 ^ ((l + 1) * 0x9E3779B97F4A7C15))
            r1 = _splitmix64_amostra(r0)
            r2 = _splitmix64_amostra(r1)
            u_acc = _u64_para_uniform01_f64(r0)
            u_samp = _u64_para_uniform01_f64(r1)
            u_tie = _u64_para_uniform01_f64(r2)

            p_dk = (w_dk / w_final) if w_final > 0.0 else 0.0
            if l < 3 and 0 <= dk < V and dk_valido and u_acc < p_dk:
                sc_tok[l] = dk
                sc_flg[l] = 1
                continue

            # 4. Amostragem residual exata `S_l \ {dk}` com soma não-negativa exata
            dk_exc = dk if dk_valido else -1
            ord_dk_exc = ord_dk if dk_valido else _K_ORD_NAN
            itens_res: list[tuple[int, int, float]] = []
            w_res_exato = 0.0
            for o_i, c_i, w_i in itens_minp:
                if o_i < ord_corte:
                    break
                c_ef = min(c_i, qtd_corte) if o_i == ord_corte else c_i
                if o_i == ord_dk_exc and c_ef > 0:
                    c_ef -= 1
                if c_ef <= 0 or not (w_i > 0.0):
                    continue
                itens_res.append((o_i, c_ef, w_i))
                w_res_exato += float(c_ef) * w_i

            if not (w_res_exato > 0.0) or not math.isfinite(w_res_exato):
                if 0 <= dk_exc < V:
                    sc_tok[l] = dk_exc
                    sc_flg[l] = 0
                else:
                    sc_tok[l] = -1
                    sc_flg[l] = -1
                continue

            alvo_raw = u_samp * w_res_exato
            alvo_cap = w_res_exato * 0.99999999999999988898
            alvo_res = alvo_raw if alvo_raw < w_res_exato else (alvo_cap if alvo_cap < w_res_exato else 0.0)
            acc = 0.0
            ord_win = _K_ORD_NAN
            rank_win = 0
            for o_i, c_ef, w_i in itens_res:
                cw = float(c_ef) * w_i
                if acc + cw > alvo_res:
                    rk = min(c_ef - 1, int(math.floor(u_tie * float(c_ef))))
                    ord_win = o_i
                    rank_win = rk
                    break
                acc += cw
            if ord_win == _K_ORD_NAN:
                o_i, c_ef, _ = itens_res[-1]
                ord_win = o_i
                rank_win = min(c_ef - 1, int(math.floor(u_tie * float(c_ef))))

            matches = [int(v) for v in np.flatnonzero(ords == ord_win) if int(v) != dk_exc]
            sc_tok[l] = matches[rank_win]
            sc_flg[l] = 0

        # Consolidação por vaga (espelho de `kernel_fn_consolidar_leviathan_preparar_draft_lote`)
        if any(t_v < 0 for t_v in sc_tok) or any(f_v < 0 for f_v in sc_flg):
            alvos_out[row0 : row0 + 4] = [-1, -1, -1, -1]
            aceitos_out[r] = 0
            ids_draft_sync[row0 : row0 + 4] = [0, 0, 0, 0]
            pos_d1[r] = min(pos_lim, pos_r + 1)
            pos_d2[r] = min(pos_lim, pos_r + 2)
            continue

        nb = 0
        if sc_flg[0] != 0:
            nb = 1
            if sc_flg[1] != 0:
                nb = 2
                if sc_flg[2] != 0:
                    nb = 3
        ac = nb + 1
        alvos_out[row0 : row0 + 4] = list(sc_tok)
        aceitos_out[r] = ac
        t_ult = sc_tok[ac - 1]
        ids_draft_sync[row0 + 0] = sc_tok[0]
        ids_draft_sync[row0 + 1] = sc_tok[1] if ac > 1 else t_ult
        ids_draft_sync[row0 + 2] = sc_tok[2] if ac > 2 else t_ult
        ids_draft_sync[row0 + 3] = sc_tok[3] if ac > 3 else t_ult
        pos_d1[r] = min(pos_lim, pos_r + ac)
        pos_d2[r] = min(pos_lim, pos_r + ac + 1)

    return alvos_out, aceitos_out, ids_draft_sync, pos_d1, pos_d2


# =================================================================================================
# 1. AUDITORIA ESTÁTICA ABI v6 E SANITIZAÇÃO DE `top_k`
# =================================================================================================


def test_auditoria_estatica_f1_flash_abi_v6() -> None:
    """Audita ABI v6 (35 símbolos), D-R32-1 `+Inf`/`NaN`, prefix-max monotônico e suporte `L=12/20/24/28` no HIP."""
    fonte = CAMINHO_HIP_FLASH.read_text(encoding="utf-8")
    sem_bloco = re.sub(r"/\*.*?\*/", "", fonte, flags=re.DOTALL)
    codigo_puro = re.sub(r"//[^\n]*", "", sem_bloco)

    assert FLASH_DECODE_ABI_VERSAO == 8
    assert len(SIMBOLOS_FLASH_DECODE_ABI_V5) == 32
    assert len(SIMBOLOS_FLASH_DECODE_ABI_V6) == 35
    assert len(SIMBOLOS_FLASH_DECODE_ABI_V7) == 38
    assert len(SIMBOLOS_FLASH_DECODE_ABI_V8) == 39
    assert set(SIMBOLOS_FLASH_DECODE_ABI_V5).issubset(set(SIMBOLOS_FLASH_DECODE_ABI_V6))
    assert set(SIMBOLOS_FLASH_DECODE_ABI_V6).issubset(set(SIMBOLOS_FLASH_DECODE_ABI_V7))
    assert set(SIMBOLOS_FLASH_DECODE_ABI_V7).issubset(set(SIMBOLOS_FLASH_DECODE_ABI_V8))
    assert "mk_fn_amostrar_leviathan_preparar_draft_lote" in SIMBOLOS_FLASH_DECODE_ABI_V6

    assert "kFlashDecodeAbiVersao = 8u" in codigo_puro
    assert "kOrdBf16PosInf = 0xFF80u" in codigo_puro
    assert "__shfl" not in codigo_puro
    assert "#if MK_" not in codigo_puro

    for simbolo in (
        "template <uint32_t M_TILES>",
        "__launch_bounds__(1024, 1) void kernel_fn_lm_head_logits_mfma_bf16",
        "__launch_bounds__(1024, 1) void kernel_fn_amostrar_leviathan_lote_linhas",
        "__launch_bounds__(64, 4) void kernel_fn_consolidar_leviathan_preparar_draft_lote",
        'extern "C" int mk_fn_amostrar_leviathan_preparar_draft_lote(',
        "kernel_fn_lm_head_logits_mfma_bf16<1u>",
        "kernel_fn_lm_head_logits_mfma_bf16<2u>",
        "prefix_max_inclusivo_cta1024_f64(",
        "kFlagVagaDummy",
        "kFlagVagaTemp",
        "kFlagVagaGreedy",
    ):
        assert simbolo in codigo_puro, f"Símbolo/contrato ABI v6 ausente: {simbolo}"

    for linha in codigo_puro.splitlines():
        if "atomicAdd(" in linha:
            assert (
                "hist[" in linha or "&st.cand_cnt" in linha or "&s_cnt" in linha
            ), f"atomicAdd fora de hist[]/&st.cand_cnt/&s_cnt: {linha}"


def test_sanitizacao_top_k_sem_wrap_u32_e_empacotamento_lote_misto() -> None:
    """Valida Lição #3 da Rodada 1 (`top_k` sem wrap `2^32`) e `_empacotar_params_amostragem_lote`."""
    # `top_k <= 0` ou `>= VOCAB_QWEN38` (inclusive `2**32 + 5`!) -> sanitizado para `0` (sem wrap!)
    for tk_desabilitado in (0, -1, -100, VOCAB_QWEN38, VOCAB_QWEN38 + 1, (1 << 32) + 5, (1 << 33) + 40):
        p = _empacotar_params_amostragem_b1(0.7, 0.9, tk_desabilitado, 0.05, seed64=42)
        assert p[3] == 0, f"top_k={tk_desabilitado} deveria virar 0, obtido {p[3]}"

    # `0 < top_k < VOCAB_QWEN38` -> preservado exatamente
    p_ok = _empacotar_params_amostragem_b1(0.7, 0.9, 50, 0.05, seed64=0x0102030405060708)
    assert p_ok[3] == 50
    assert p_ok[4] == 0x05060708
    assert p_ok[5] == 0x01020304

    # Lote misto B=4 com 3 trabalhos ativos (greedy + temp=0.7 + temp=1.0) + 1 vaga dummy
    trabs = [
        SimpleNamespace(temperatura=0.0, top_p=0.95, top_k=0, min_p=0.0),
        SimpleNamespace(temperatura=0.7, top_p=0.9, top_k=40, min_p=0.05),
        SimpleNamespace(temperatura=1.0, top_p=0.95, top_k=(1 << 32) + 7, min_p=0.0),
    ]
    np_par = np.zeros((8, 6), dtype=np.uint32)
    np_flg = np.zeros((8,), dtype=np.uint32)
    _empacotar_params_amostragem_lote(trabs, 4, np_par, np_flg, seeds64=[None, 111, 222])

    assert np_flg[:4].tolist() == [FLAG_VAGA_GREEDY, FLAG_VAGA_TEMP, FLAG_VAGA_TEMP, FLAG_VAGA_DUMMY]
    assert np_par[0].tolist() == [0, 0, 0, 0, 0, 0]
    assert np_par[1, 3] == 40
    assert np_par[1, 4] == 111
    assert np_par[2, 3] == 0  # `2**32 + 7` sanitizado para `0`!
    assert np_par[2, 4] == 222
    assert np_par[3].tolist() == [0, 0, 0, 0, 0, 0]


# =================================================================================================
# 2. BUCKETS INTERMEDIÁRIOS (`B = 3, 5, 6, 7`) E `FLASH_BUCKETS_LOTE`
# =================================================================================================


def test_buckets_intermediarios_modo_pular_n5_e_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida `BUCKETS_LOTE_HIPGRAPH_MI300` (`B=1..8`), modo legado N5 `(1,2,4,8)` e `FLASH_BUCKETS_LOTE`."""
    monkeypatch.delenv("FLASH_BUCKETS_LOTE", raising=False)

    # Modo HIP Graph (`modo_pular_n5=True`): todos os 8 buckets sem padding!
    assert _interpretar_flash_buckets_lote(modo_pular_n5=True, vagas=8) == BUCKETS_LOTE_HIPGRAPH_MI300
    assert _interpretar_flash_buckets_lote(modo_pular_n5=True, vagas=6) == (1, 2, 3, 4, 5, 6)
    assert _interpretar_flash_buckets_lote(modo_pular_n5=True, vagas=3) == (1, 2, 3)

    # Modo legado N5 (`modo_pular_n5=False`): preserva `(1, 2, 4, 8)` + regra A13 sem inflar o boot N5
    assert _interpretar_flash_buckets_lote(modo_pular_n5=False, vagas=8) == BUCKETS_LOTE_MI300
    assert _interpretar_flash_buckets_lote(modo_pular_n5=False, vagas=3) == (1, 2, 4)
    assert _interpretar_flash_buckets_lote(modo_pular_n5=False, vagas=5) == (1, 2, 4, 8)

    # Override explícito `FLASH_BUCKETS_LOTE`
    monkeypatch.setenv("FLASH_BUCKETS_LOTE", "1,2,3,4,6,8")
    assert _interpretar_flash_buckets_lote(modo_pular_n5=True, vagas=8) == (1, 2, 3, 4, 6, 8)
    assert _interpretar_flash_buckets_lote(modo_pular_n5=True, vagas=5) == (1, 2, 3, 4, 6)

    # Fail-loud em valores inválidos
    for invalido in ("", "2,4,8", "1,2,2,4", "0,1,2", "1,2,9", "1,8", "1,abc", True, []):
        if invalido == "":
            continue
        with pytest.raises(ValueError):
            _interpretar_flash_buckets_lote(invalido, modo_pular_n5=True, vagas=8)

    # `_escolher_bucket_lote` sem padding para N = 1..8 quando buckets=(1..8)
    m = MotorStandaloneMI300.__new__(MotorStandaloneMI300)
    m._buckets = BUCKETS_LOTE_HIPGRAPH_MI300
    for n in range(1, 9):
        assert m._escolher_bucket_lote(n) == n


# =================================================================================================
# 3. FAIL-LOUD D-R32-1 (`NaN`/`+Inf`), LOTE MISTO E PROVA MONTE CARLO LEVIATHAN `δ = 0` EM LOTE
# =================================================================================================


def test_lote_misto_e_fail_loud_d_r32_1_nan_pos_inf_e_vaga_dummy() -> None:
    """Valida lote misto (greedy + temp=0.7 + temp=1.0 + dummy com NaN/+Inf) e fail-loud D-R32-1 em vagas ativas."""
    V = 16
    B = 4
    base_f32 = [2.5, 1.8, 1.2, 0.7, 0.3, -0.2, -0.8, -1.5] + [-2.0] * (V - 8)
    row_ok = np.array([_f32_para_bf16_u16(x) for x in base_f32], dtype=np.uint16)
    logits = np.repeat(row_ok[None, :], 4 * B, axis=0)

    # Vaga 3 é dummy e recebe NaN + +Inf propositais: DEVE ser ignorada sem erro!
    logits[12, 0] = 0x7FC0  # NaN
    logits[13, 1] = 0x7F80  # +Inf
    logits[14, 2] = 0x7FFF  # sNaN
    logits[15, 3] = 0x7F80  # +Inf

    ids_target = [
        0, 0, 0, 0,  # vaga 0 (greedy): argmax=0 -> aceita todos d0=0, d1=0, d2=0 -> aceitos=4!
        1, 0, 1, 2,  # vaga 1 (temp=0.7)
        2, 1, 0, 3,  # vaga 2 (temp=1.0)
        0, 0, 0, 0,  # vaga 3 (dummy)
    ]
    pos_lote = [10, 20, 30, 0]
    params = np.zeros((B, 6), dtype=np.uint32)
    flags = np.array([FLAG_VAGA_GREEDY, FLAG_VAGA_TEMP, FLAG_VAGA_TEMP, FLAG_VAGA_DUMMY], dtype=np.uint32)
    params[1, :] = _empacotar_params_amostragem_b1(0.7, 0.9, 5, 0.05, seed64=0xABCDEF0123456789)
    params[2, :] = _empacotar_params_amostragem_b1(1.0, 0.95, 0, 0.0, seed64=0x1122334455667788)

    alvos, aceitos, ids_ds, p1, p2 = _executar_kernel_leviathan_lote_cpu(
        logits, ids_target, pos_lote, params, flags, contexto_max=4096
    )
    # Vaga 0 greedy: 100% determinística, argmax=0, aceitos=4
    assert alvos[0:4] == [0, 0, 0, 0]
    assert aceitos[0] == 4
    assert p1[0] == 14 and p2[0] == 15
    # Vagas 1 e 2 temp > 0: válidas
    assert 1 <= aceitos[1] <= 4 and all(0 <= t < V for t in alvos[4:8])
    assert 1 <= aceitos[2] <= 4 and all(0 <= t < V for t in alvos[8:12])
    # Vaga 3 dummy com NaN/+Inf: ignorada sem erro!
    assert alvos[12:16] == [0, 0, 0, 0]
    assert aceitos[3] == 1
    assert ids_ds[12:16] == [0, 0, 0, 0]

    # Agora testa D-R32-1 fail-loud em vagas ATIVAS:
    # (a) NaN na vaga 1 (`temp > 0`) -> alvos=-1, aceitos=0 (NUNCA token 0 silencioso!)
    logits_nan = logits.copy()
    logits_nan[5, 3] = 0x7FC0
    alvos_n, aceitos_n, ids_ds_n, _, _ = _executar_kernel_leviathan_lote_cpu(
        logits_nan, ids_target, pos_lote, params, flags, contexto_max=4096
    )
    assert alvos_n[4:8] == [-1, -1, -1, -1]
    assert aceitos_n[1] == 0
    assert ids_ds_n[4:8] == [0, 0, 0, 0]  # seguro para draft downstream no grafo
    assert aceitos_n[0] == 4 and 1 <= aceitos_n[2] <= 4  # demais vagas ilesas

    # (b) +Inf (`0x7F80` -> `ord = 0xFF80u`) na vaga 2 (`temp > 0`) -> alvos=-1, aceitos=0
    logits_inf = logits.copy()
    logits_inf[8, 7] = 0x7F80
    alvos_i, aceitos_i, _, _, _ = _executar_kernel_leviathan_lote_cpu(
        logits_inf, ids_target, pos_lote, params, flags, contexto_max=4096
    )
    assert alvos_i[8:12] == [-1, -1, -1, -1]
    assert aceitos_i[2] == 0

    # (c) NaN e +Inf na vaga 0 (greedy em lote misto) -> paridade exata com greedy puro / `torch.argmax`
    #     (devolve índice do NaN/+Inf sem abortar com -1, enquanto vagas `temp > 0` continuam fail-loud!).
    logits_g_nan = logits.copy()
    logits_g_nan[0, 2] = 0x7FC0  # NaN em v=2
    alvos_gn, aceitos_gn, _, _, _ = _executar_kernel_leviathan_lote_cpu(
        logits_g_nan, ids_target, pos_lote, params, flags, contexto_max=4096
    )
    assert alvos_gn[0] == 2
    assert aceitos_gn[0] == 1  # d0=0 != 2 -> aceita 1 token (o próprio índice 2 do NaN, igual a torch.argmax)

    logits_g_inf = logits.copy()
    logits_g_inf[0, 5] = 0x7F80  # +Inf em v=5
    alvos_gi, aceitos_gi, _, _, _ = _executar_kernel_leviathan_lote_cpu(
        logits_g_inf, ids_target, pos_lote, params, flags, contexto_max=4096
    )
    assert alvos_gi[0] == 5
    assert aceitos_gi[0] == 1

    # (d) Todos `-Inf` (`0xFF80`) na vaga 1 (`temp > 0`, `w_tot == 0.0`) -> alvos=-1, aceitos=0
    logits_neginf = logits.copy()
    logits_neginf[4, :] = 0xFF80
    alvos_ni, aceitos_ni, _, _, _ = _executar_kernel_leviathan_lote_cpu(
        logits_neginf, ids_target, pos_lote, params, flags, contexto_max=4096
    )
    assert alvos_ni[4:8] == [-1, -1, -1, -1]
    assert aceitos_ni[1] == 0


def test_prova_monte_carlo_leviathan_delta_zero_lote_heterogeneo_b4() -> None:
    """Prova estatística Leviathan `δ = 0` em lote misto `B=4` (greedy + 3 vagas `temp > 0` com filtros distintos)."""
    V = 300  # > 256 para provar ausência de truncamento top-256!
    B = 4

    # Vaga 0: greedy com pico único em v=7
    f_g = [-2.0] * V
    f_g[7] = 3.5
    row_g = np.array([_f32_para_bf16_u16(x) for x in f_g], dtype=np.uint16)

    # Vaga 1: temp=0.7, top_p=0.85 com empate exato BF16 na fronteira (v=1,2,3,4 todos 1.0)
    f_1 = [2.0, 1.0, 1.0, 1.0, 1.0, -3.0, -3.0, -3.0] + [-5.0] * (V - 8)
    row_1 = np.array([_f32_para_bf16_u16(x) for x in f_1], dtype=np.uint16)

    # Vaga 2: temp=0.9, top_k=5, min_p=0.15, top_p=0.92
    f_2 = [3.0, 2.3, 1.8, 1.4, 1.1, 0.9, 0.2, -1.0] + [-4.0] * (V - 8)
    row_2 = np.array([_f32_para_bf16_u16(x) for x in f_2], dtype=np.uint16)

    # Vaga 3: distribuição uniforme plana sobre todos os 300 tokens (`temp=1.0, top_p=0.95`)
    row_3 = np.full(V, _f32_para_bf16_u16(1.0), dtype=np.uint16)

    logits = np.zeros((4 * B, V), dtype=np.uint16)
    for l in range(4):
        logits[0 + l] = row_g
        logits[4 + l] = row_1
        logits[8 + l] = row_2
        logits[12 + l] = row_3

    p1_ref = _distribuicao_alvo_exata_bf16(row_1, 0.7, top_p=0.85, top_k=0, min_p=0.0)
    p2_ref = _distribuicao_alvo_exata_bf16(row_2, 0.9, top_p=0.92, top_k=5, min_p=0.15)
    p3_ref = _distribuicao_alvo_exata_bf16(row_3, 1.0, top_p=0.95, top_k=0, min_p=0.0)

    ids_target = [
        0, 7, 7, 7,    # vaga 0 greedy
        0, 2, 0, 0,    # vaga 1 draft dentro do empate fronteira
        0, 3, 0, 0,    # vaga 2 draft no top-5
        0, 270, 0, 0,  # vaga 3 draft > 256!
    ]
    pos_lote = [10, 10, 10, 10]
    flags = np.array([FLAG_VAGA_GREEDY, FLAG_VAGA_TEMP, FLAG_VAGA_TEMP, FLAG_VAGA_TEMP], dtype=np.uint32)

    n_amostras = 10000
    cnt1 = np.zeros(V, dtype=np.int64)
    cnt2 = np.zeros(V, dtype=np.int64)
    cnt3 = np.zeros(V, dtype=np.int64)
    params = np.zeros((B, 6), dtype=np.uint32)

    for i in range(n_amostras):
        s_base = 0x517CC1B727220A95 + i * 0x9E3779B97F4A7C15
        params[1, :] = _empacotar_params_amostragem_b1(0.7, 0.85, 0, 0.0, seed64=s_base + 1)
        params[2, :] = _empacotar_params_amostragem_b1(0.9, 0.92, 5, 0.15, seed64=s_base + 2)
        params[3, :] = _empacotar_params_amostragem_b1(1.0, 0.95, 0, 0.0, seed64=s_base + 3)
        alvos, aceitos, _, _, _ = _executar_kernel_leviathan_lote_cpu(
            logits, ids_target, pos_lote, params, flags, contexto_max=4096
        )
        assert alvos[0] == 7 and aceitos[0] == 4
        t1, t2, t3 = alvos[4], alvos[8], alvos[12]
        assert p1_ref[t1] > 0.0
        assert p2_ref[t2] > 0.0
        assert p3_ref[t3] > 0.0
        cnt1[t1] += 1
        cnt2[t2] += 1
        cnt3[t3] += 1

    # Distância TV dentro do erro padrão Monte Carlo (N=10000)
    tv1 = 0.5 * float(np.sum(np.abs(cnt1 / n_amostras - p1_ref)))
    tv2 = 0.5 * float(np.sum(np.abs(cnt2 / n_amostras - p2_ref)))
    # Para uniforme de 285 tokens (top_p=0.95 * 300), E[TV] ~ 0.5 * sqrt(285 / (pi*N)) ~ 0.048 -> margem 0.08
    tv3 = 0.5 * float(np.sum(np.abs(cnt3 / n_amostras - p3_ref)))
    assert tv1 < 0.025, f"TV vaga 1 acima do esperado: {tv1}"
    assert tv2 < 0.025, f"TV vaga 2 acima do esperado: {tv2}"
    assert tv3 < 0.085, f"TV vaga 3 (uniforme 300) acima do esperado: {tv3}"


# =================================================================================================
# 4. INTEGRAÇÃO RUNTIME: BUCKETS `B=3/5/6/7`, ROLLBACK 2-GRAFOS VS MEGA-GRAFO, OVERLAP E `/api/estado`
# =================================================================================================


class _FuncaoRegistro:
    """Stub gravador de chamadas `ctypes` para verificar despacho de `flash_decode_aux.so` em CPU."""

    def __init__(self, nome: str, retorno: int = 0) -> None:
        self.nome = nome
        self.retorno = retorno
        self.chamadas: list[tuple[Any, ...]] = []
        self.argtypes: list[Any] | None = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> int:
        self.chamadas.append(args)
        return self.retorno


class _LibFalsaV7:
    """Stub ABI v6 completo (35 símbolos)."""

    def __init__(self) -> None:
        for nome in SIMBOLOS_FLASH_DECODE_ABI_V8:
            ret = FLASH_DECODE_ABI_VERSAO if nome == "mk_fn_decode_abi_versao" else 0
            setattr(self, nome, _FuncaoRegistro(nome, retorno=ret))


class _DecodFakeSemParada:
    """Decodificador incremental fake compatível com `adicionar_lote_sem_parada`."""

    def __init__(self) -> None:
        self._parar = None
        self.emitidos: list[int] = []

    def adicionar_lote_sem_parada(self, toks: list[int]) -> tuple[str, int]:
        self.emitidos.extend(toks)
        return ",".join(str(x) for x in toks), len(toks)


class _FilaFake:
    """Fila leve de saída para capturar eventos emitidos."""

    def __init__(self) -> None:
        self.itens: list[Any] = []

    def put(self, item: Any) -> None:
        self.itens.append(item)


def _montar_motor_lote_temp_cpu(
    *,
    vagas: int = 8,
    buckets: tuple[int, ...] = BUCKETS_LOTE_HIPGRAPH_MI300,
    overlap: bool = True,
) -> tuple[MotorStandaloneMI300, dict[str, Any], _LibFalsaV7]:
    """Monta instância mínima CPU de `MotorStandaloneMI300` com buffers ABI v6 para testar lote `temp > 0`."""
    m = MotorStandaloneMI300.__new__(MotorStandaloneMI300)
    m.torch = SimpleNamespace(
        cuda=SimpleNamespace(synchronize=lambda: None),
        nn=torch.nn,
        tensor=torch.tensor,
        zeros=torch.zeros,
        empty=torch.empty,
        int32=torch.int32,
        int64=torch.int64,
        float32=torch.float32,
        bfloat16=torch.bfloat16,
    )
    m._log = lambda _msg: None
    m.vagas = vagas
    m.contexto_max = 4096
    m.colunas_qsa = 256
    m._buckets = buckets
    m._buckets_t8 = ()
    m._lotes_t8 = {}
    m._num_dummies = 3
    m._slots_estado = vagas + 3
    m._pagina_dummy_base = 200
    m._usar_hipgraph_flash = True
    m._flash_hipgraph_min_b = 1
    m._flash_hipgraph_t8 = False
    m._flash_hipgraph_exigir = True
    m._modo_pular_n5_hipgraph = True
    m._flash_megagrafo_b1 = True
    m._flash_megagrafo_b1_temp = True
    m._flash_megagrafo_lote = True
    m._flash_megagrafo_lote_temp = True
    m._flash_overlap_host_lote = overlap
    m._flash_moe_sn40_sk5 = True
    m._flash_moe_f32_lote = True
    m._moe_f32_lote_max_l = 8
    m._usar_moe_f32_lote = True
    m._fechado = False
    m._fila_pendentes = []
    m._lib_lookup = None
    m._lookup_compartilhado = None
    m.eos_ids = (248044,)
    m._total_passos_mtp = 0
    m._total_tokens_aceitos_mtp = 0
    m._total_lookup_hits = 0
    m._total_prefix_hits = 0
    m._total_requisicoes = 0
    m._em_curso_gpu = 0
    m._passos_por_bucket = {b: 0 for b in buckets}
    m._passos_hipgraph_por_bucket = {b: 0 for b in buckets}
    m._passos_hipgraph_t8 = 0
    m._passos_megagrafo_b1 = 0
    m._passos_megagrafo_b1_temp = 0
    m._passos_megagrafo_lote = 0
    m._passos_megagrafo_lote_temp = 0
    m._passos_overlap_host_lote = 0
    m._hg_grafos_target = {}
    m._hg_grafos_draft = {}
    m._hg_grafos_megagrafo_b1 = {}
    m._megagrafo_b1_regimes_falhos = set()
    m._hg_grafos_megagrafo_b1_temp = {}
    m._megagrafo_b1_temp_regimes_falhos = set()
    m._hg_grafos_megagrafo_lote = {}
    m._megagrafo_lote_regimes_falhos = set()
    m._hg_grafos_megagrafo_lote_temp = {}
    m._megagrafo_lote_temp_regimes_falhos = set()
    m._estado_megagrafo_b1_pendente = None
    m._estados_megagrafo_lote_pendentes = []
    m._passo_megagrafo_em_voo = None
    m._overlap_autorizado_passo = overlap

    lib = _LibFalsaV7()
    abi = _configurar_assinaturas_flash_decode(lib)
    m._lib_flash_decode = lib
    m._flash_decode_abi = abi
    m._caminho_flash_decode_so = Path("/tmp/build-f1-flash/flash_decode_aux.so")

    max_b = 8
    n_gdn = len(CAMADAS_GDN_QWEN38)
    n_ple_ext = max_b * 10
    n_tgt_din = n_ple_ext + 55
    n_gdn_ptrs = n_gdn * max_b
    n_tgt_ptrs = max_b + 2 * n_gdn_ptrs

    h_h2d_tgt_tudo = torch.zeros((n_tgt_din + n_tgt_ptrs,), dtype=torch.int64)
    h_h2d_tgt_din = h_h2d_tgt_tudo[0:n_tgt_din]
    h_ids_ple_ext = h_h2d_tgt_din[0:n_ple_ext]
    h_tgt_i32 = h_h2d_tgt_din[n_ple_ext : n_ple_ext + 55].view(torch.int32)
    h_ids_target = h_tgt_i32[0:MAX_L_DEC_FLASH]
    h_pos_por_req = h_tgt_i32[MAX_L_DEC_FLASH : MAX_L_DEC_FLASH + max_b]
    h_mrope_delta = h_tgt_i32[MAX_L_DEC_FLASH + max_b : MAX_L_DEC_FLASH + 2 * max_b]
    h_params_b1 = h_tgt_i32[MAX_L_DEC_FLASH + 2 * max_b : MAX_L_DEC_FLASH + 2 * max_b + 6]
    off_lp = MAX_L_DEC_FLASH + 2 * max_b + 6
    h_params_lote = h_tgt_i32[off_lp : off_lp + max_b * 6].view(max_b, 6)
    h_flags_lote = h_tgt_i32[off_lp + max_b * 6 : off_lp + max_b * 6 + max_b]
    h_h2d_tgt_ptrs = h_h2d_tgt_tudo[n_tgt_din : n_tgt_din + n_tgt_ptrs]
    h_ple_ptrs = h_h2d_tgt_ptrs[0:max_b]
    h_gdn_c_ptrs = h_h2d_tgt_ptrs[max_b : max_b + n_gdn_ptrs].view(n_gdn, max_b)
    h_gdn_s_ptrs = h_h2d_tgt_ptrs[max_b + n_gdn_ptrs : max_b + 2 * n_gdn_ptrs].view(n_gdn, max_b)

    h2d_tgt_tudo = torch.zeros_like(h_h2d_tgt_tudo)
    h2d_tgt_din = h2d_tgt_tudo[0:n_tgt_din]
    ids_ple_ext = h2d_tgt_din[0:n_ple_ext]
    tgt_i32 = h2d_tgt_din[n_ple_ext : n_ple_ext + 55].view(torch.int32)
    ids_target = tgt_i32[0:MAX_L_DEC_FLASH]
    pos_por_req = tgt_i32[MAX_L_DEC_FLASH : MAX_L_DEC_FLASH + max_b]
    mrope_delta = tgt_i32[MAX_L_DEC_FLASH + max_b : MAX_L_DEC_FLASH + 2 * max_b]
    params_b1 = tgt_i32[MAX_L_DEC_FLASH + 2 * max_b : MAX_L_DEC_FLASH + 2 * max_b + 6]
    params_lote = tgt_i32[off_lp : off_lp + max_b * 6].view(max_b, 6)
    flags_lote = tgt_i32[off_lp + max_b * 6 : off_lp + max_b * 6 + max_b]
    h2d_tgt_ptrs = h2d_tgt_tudo[n_tgt_din : n_tgt_din + n_tgt_ptrs]
    ple_ptrs = h2d_tgt_ptrs[0:max_b]
    gdn_c_ptrs = h2d_tgt_ptrs[max_b : max_b + n_gdn_ptrs].view(n_gdn, max_b)
    gdn_s_ptrs = h2d_tgt_ptrs[max_b + n_gdn_ptrs : max_b + 2 * n_gdn_ptrs].view(n_gdn, max_b)

    h_saida_lote = torch.zeros((max_b, 8), dtype=torch.int32)
    saida_lote = torch.zeros((max_b, 8), dtype=torch.int32)
    np_saida_lote = h_saida_lote.numpy()

    np_ids_t = h_ids_target.numpy()
    np_ple_e = h_ids_ple_ext.numpy()
    np_pos_r = h_pos_por_req.numpy()

    h_alvos_t = torch.zeros((MAX_L_DEC_FLASH,), dtype=torch.int32)
    h_aceitos_t = torch.ones((max_b,), dtype=torch.int32)
    h_ids_ds_t = torch.zeros((MAX_L_DEC_FLASH,), dtype=torch.int32)
    h_pos_d1_t = torch.zeros((max_b,), dtype=torch.int32)
    h_pos_d2_t = torch.zeros((max_b,), dtype=torch.int32)
    h_out_d3_t = torch.zeros((PASSOS_DRAFT_MTP, max_b), dtype=torch.int32)

    bufs: dict[str, Any] = {
        "x_hc": torch.zeros((MAX_L_DEC_FLASH, 16), dtype=torch.bfloat16),
        "mixed_final": torch.zeros((MAX_L_DEC_FLASH, 16), dtype=torch.bfloat16),
        "lm_logits_bf16": torch.zeros((MAX_L_DEC_FLASH, 16), dtype=torch.bfloat16),
        "lm_max_vals": torch.zeros((MAX_L_DEC_FLASH, 4), dtype=torch.float32),
        "lm_hist_bf16": torch.zeros((MAX_L_DEC_FLASH, 16), dtype=torch.int32),
        "leviathan_scratch_b1": torch.zeros((8,), dtype=torch.int32),
        "leviathan_scratch_lote": torch.zeros((max_b, 8), dtype=torch.int32),
        "alvos_target": torch.zeros((MAX_L_DEC_FLASH,), dtype=torch.int32),
        "h_alvos_target": h_alvos_t,
        "np_alvos_target": h_alvos_t.numpy(),
        "aceitos_por_req": torch.ones((max_b,), dtype=torch.int32),
        "h_aceitos": h_aceitos_t,
        "np_aceitos": h_aceitos_t.numpy(),
        "ids_draft_sync": torch.zeros((MAX_L_DEC_FLASH,), dtype=torch.int32),
        "h_ids_draft_sync": h_ids_ds_t,
        "np_ids_draft_sync": h_ids_ds_t.numpy(),
        "pos_draft_1": torch.zeros((max_b,), dtype=torch.int32),
        "h_pos_draft_1": h_pos_d1_t,
        "np_pos_draft_1": h_pos_d1_t.numpy(),
        "pos_draft_2": torch.zeros((max_b,), dtype=torch.int32),
        "h_pos_draft_2": h_pos_d2_t,
        "np_pos_draft_2": h_pos_d2_t.numpy(),
        "out_drafts_3": torch.zeros((PASSOS_DRAFT_MTP, max_b), dtype=torch.int32),
        "h_out_drafts_3": h_out_d3_t,
        "np_out_drafts_3": h_out_d3_t.numpy(),
        "saida_megagrafo_lote": saida_lote,
        "h_saida_megagrafo_lote": h_saida_lote,
        "np_saida_megagrafo_lote": np_saida_lote,
        "views_saida_mg_lote": {b: saida_lote[:b] for b in range(2, max_b + 1)},
        "views_h_saida_mg_lote": {b: h_saida_lote[:b] for b in range(2, max_b + 1)},
        "views_np_saida_mg_lote": {b: np_saida_lote[:b] for b in range(1, max_b + 1)},
        "refs_saida_mg_lote": (h_saida_lote, saida_lote, np_saida_lote),
        "h2d_tgt_tudo": h2d_tgt_tudo,
        "h_h2d_tgt_tudo": h_h2d_tgt_tudo,
        "h2d_tgt_din": h2d_tgt_din,
        "h_h2d_tgt_din": h_h2d_tgt_din,
        "h2d_tgt_ptrs": h2d_tgt_ptrs,
        "h_h2d_tgt_ptrs": h_h2d_tgt_ptrs,
        "ids_target": ids_target,
        "ids_ple_ext": ids_ple_ext,
        "pos_por_req": pos_por_req,
        "mrope_delta": mrope_delta,
        "params_amostragem_b1": params_b1,
        "params_amostragem_lote": params_lote,
        "flags_vaga_lote": flags_lote,
        "ple_conv_ptrs": ple_ptrs,
        "gdn_conv_ptrs": gdn_c_ptrs,
        "gdn_s_ptrs": gdn_s_ptrs,
        "h_ids_target": h_ids_target,
        "np_ids_target": np_ids_t,
        "mv_ids_target": memoryview(np_ids_t),
        "h_ids_ple_ext": h_ids_ple_ext,
        "np_ids_ple_ext": np_ple_e,
        "mv_ids_ple_ext": memoryview(np_ple_e),
        "h_pos_por_req": h_pos_por_req,
        "np_pos_por_req": np_pos_r,
        "mv_pos_por_req": memoryview(np_pos_r),
        "refs_mv_staging": (np_ids_t, np_ple_e, np_pos_r),
        "h_mrope_delta": h_mrope_delta,
        "np_mrope_delta": h_mrope_delta.numpy(),
        "h_params_amostragem_b1": h_params_b1,
        "np_params_amostragem_b1": h_params_b1.numpy().view(np.uint32),
        "h_params_amostragem_lote": h_params_lote,
        "np_params_amostragem_lote": h_params_lote.numpy().view(np.uint32),
        "h_flags_vaga_lote": h_flags_lote,
        "np_flags_vaga_lote": h_flags_lote.numpy().view(np.uint32),
        "h_paginas_por_req": torch.zeros((max_b, m.colunas_qsa), dtype=torch.int64),
        "paginas_por_req": torch.zeros((max_b, m.colunas_qsa), dtype=torch.int64),
        "h_ple_conv_ptrs": h_ple_ptrs,
        "np_ple_conv_ptrs": h_ple_ptrs.numpy().view(np.uint64),
        "h_gdn_conv_ptrs": h_gdn_c_ptrs,
        "np_gdn_conv_ptrs": h_gdn_c_ptrs.numpy().view(np.uint64),
        "h_gdn_s_ptrs": h_gdn_s_ptrs,
        "np_gdn_s_ptrs": h_gdn_s_ptrs.numpy().view(np.uint64),
        "ple_conv_base_ptrs": np.arange(1000, 1000 + m._slots_estado, dtype=np.uint64),
        "gdn_conv_base_ptrs": np.arange(2000, 2000 + n_gdn * m._slots_estado, dtype=np.uint64).reshape(
            n_gdn, m._slots_estado
        ),
        "gdn_s_base_ptrs": np.arange(5000, 5000 + n_gdn * m._slots_estado, dtype=np.uint64).reshape(
            n_gdn, m._slots_estado
        ),
        "bt_cache_faixas_hg": [(-1, -1) for _ in range(max_b)],
        "bt_n_pags_hg": [0] * max_b,
        "ptrs_slots_cache_hg": [-1] * max_b,
        "slots_ativos": [0] * max_b,
    }
    m._hg_bufs = bufs
    m._bt_dummies_cpu = [torch.full((m.colunas_qsa,), m._pagina_dummy_base + d, dtype=torch.int64) for d in range(3)]
    m.pesos_gpu = {"lm_head.weight": torch.zeros((16, 16), dtype=torch.bfloat16)}
    m._alocador_qsa = SimpleNamespace(paginas_usadas=8, paginas_livres=200, total_paginas=208, folga_crescimento_paginas=0)
    m._slots = []
    m.tabela_ple = SimpleNamespace(total_bytes=48 * 1024**3)
    return m, bufs, lib


def test_corpo_megagrafo_lote_temp_despacha_buckets_intermediarios_b3_b5_b6_b7() -> None:
    """Confirma que `_corpo_megagrafo_lote_temp_hipgraph_flash` chama os 3 kernels certos para `B = 3, 5, 6, 7`."""
    m, bufs, lib = _montar_motor_lote_temp_cpu()
    chamadas_tgt: list[tuple[int, int, int, bool]] = []
    chamadas_dft: list[tuple[int, int, int]] = []
    m._corpo_target_hipgraph_flash = lambda B, T, el, _b, _s, com_argmax=True: chamadas_tgt.append(  # type: ignore[method-assign]
        (B, T, el, com_argmax)
    )
    m._corpo_draft_hipgraph_flash = lambda B, T, el, _b, _s: chamadas_dft.append((B, T, el))  # type: ignore[method-assign]

    for B in (2, 3, 4, 5, 6, 7, 8):
        m._corpo_megagrafo_lote_temp_hipgraph_flash(B, 0, 0, bufs, 0x1234)
        assert chamadas_tgt[-1] == (B, T_PASSO_MTP, 0, False)
        assert chamadas_dft[-1] == (B, T_PASSO_MTP, 0)
        args_lm = lib.mk_fn_lm_head_logits_bf16.chamadas[-1]
        assert args_lm[4] == B * T_PASSO_MTP and args_lm[5] == VOCAB_QWEN38
        args_lev = lib.mk_fn_amostrar_leviathan_preparar_draft_lote.chamadas[-1]
        assert args_lev[13] == B and args_lev[14] == VOCAB_QWEN38 and args_lev[15] == m.contexto_max
        args_emp = lib.mk_fn_empacotar_saida_megagrafo_batched.chamadas[-1]
        assert args_emp[4] == B


def _criar_trabalho_teste(slot_id: int, tok_atual: int, drafts: list[int], temp: float, top_p: float = 0.95) -> Any:
    """Cria trabalho mínimo com estado canônico pronto para HIP Graph."""
    st = EstadoSlotMI300(slot_id=slot_id, ocupado=True, paginas=[slot_id + 1, slot_id + 10])
    st.bt_cpu = torch.full((256,), slot_id + 1, dtype=torch.int64)
    st.bt_versao = 1
    st.tokens_em_cache = [100 + slot_id, 200 + slot_id]
    st.gdn_write_pos = 0
    st.num_accepted_prev = 1
    st.mrope_delta = 0
    return SimpleNamespace(
        estado=st,
        tok_atual=tok_atual,
        drafts=list(drafts),
        pos_atual=2,
        temperatura=temp,
        top_p=top_p,
        top_k=40 if temp > 0.0 else 0,
        min_p=0.05 if temp > 0.0 else 0.0,
        max_tokens=64,
        gerados=[],
        passos_mtp=0,
        tokens_mtp=0,
        soma_lote_exec=0,
        parar_em_eos=True,
        permitir_t8=False,
        cancelado=SimpleNamespace(is_set=lambda: False),
        decod=_DecodFakeSemParada(),
        fila_saida=_FilaFake(),
        buf_lookup_compartilhado=[],
        motivo_fim="",
    )


@pytest.mark.parametrize("B", [3, 4])
def test_paridade_rollback_2_grafos_vs_megagrafo_lote_temp_misto_b3_e_b4(B: int) -> None:
    """Prova paridade exata de estado/rollback entre 2-grafos vs Mega-Grafo lote `temp > 0` em `B=3` e `B=4` (A7)."""
    # Cenário heterogêneo sem pad para B=3 e B=4:
    # vaga 0: greedy (`temp=0.0`), draft=[11, 12, 13], alvos=[11, 12, 99, 14] -> aceitos=3 (nb=2)
    # vaga 1: `temp=0.7`, draft=[21, 22, 23], Leviathan aceita d0=21, rejeita d1 com 88 -> aceitos=2 (nb=1)
    # vaga 2: `temp=1.0`, draft=[31, 32, 33], Leviathan rejeita d0 com 77 -> aceitos=1 (nb=0)
    # vaga 3 (quando B=4): `temp=0.8`, draft=[41, 42, 43], Leviathan aceita todos [41, 42, 43, 66] -> aceitos=4 (nb=3)
    todos_pacotes = [
        [11, 12, 99, 14, 3, 101, 102, 103],
        [21, 88, 22, 23, 2, 201, 202, 203],
        [77, 31, 32, 33, 1, 301, 302, 303],
        [41, 42, 43, 66, 4, 401, 402, 403],
    ]
    pacotes_passo = todos_pacotes[:B]
    flags_esperados = [FLAG_VAGA_GREEDY, FLAG_VAGA_TEMP, FLAG_VAGA_TEMP, FLAG_VAGA_TEMP][:B]
    aceitos_esperados = [3, 2, 1, 4][:B]

    def _montar_trabs() -> list[Any]:
        base = [
            _criar_trabalho_teste(0, 10, [11, 12, 13], temp=0.0),
            _criar_trabalho_teste(1, 20, [21, 22, 23], temp=0.7, top_p=0.9),
            _criar_trabalho_teste(2, 30, [31, 32, 33], temp=1.0, top_p=0.95),
            _criar_trabalho_teste(3, 40, [41, 42, 43], temp=0.8, top_p=0.92),
        ]
        return base[:B]

    # A. Caminho Mega-Grafo lote temp > 0 (`B=3` e `B=4`, overlap desligado para comparação 1 passo)
    m_mg, bufs_mg, _ = _montar_motor_lote_temp_cpu(overlap=False)
    trabs_mg = _montar_trabs()
    m_mg._slots = [tr.estado for tr in trabs_mg]

    def _replay_mg() -> None:
        assert bufs_mg["flags_vaga_lote"][:B].tolist() == flags_esperados
        for r_i, pac in enumerate(pacotes_passo):
            bufs_mg["saida_megagrafo_lote"][r_i].copy_(torch.tensor(pac, dtype=torch.int32))

    m_mg._hg_grafos_megagrafo_lote_temp[(B, 0, 0)] = SimpleNamespace(replay=_replay_mg)
    m_mg._executar_passo_lote_hipgraph_flash(trabs_mg, B, t_passo=T_PASSO_MTP)

    # B. Caminho 2-grafos (`FLASH_MEGAGRAFO_LOTE_TEMP=0`) executando exatamente as mesmas decisões de amostragem
    m_2g, bufs_2g, _ = _montar_motor_lote_temp_cpu(overlap=False)
    m_2g._flash_megagrafo_lote_temp = False
    trabs_2g = _montar_trabs()
    m_2g._slots = [tr.estado for tr in trabs_2g]

    def _replay_tgt_2g() -> None:
        bufs_2g["alvos_target"][:4].copy_(torch.tensor([11, 12, 99, 14], dtype=torch.int32))

    def _replay_dft_2g() -> None:
        drafts_cols = [[101, 201, 301, 401][:B], [102, 202, 302, 402][:B], [103, 203, 303, 403][:B]]
        bufs_2g["out_drafts_3"][:, :B].copy_(torch.tensor(drafts_cols, dtype=torch.int32))

    m_2g._hg_grafos_target[(B, T_PASSO_MTP, 0)] = SimpleNamespace(replay=_replay_tgt_2g)
    m_2g._hg_grafos_draft[(B, T_PASSO_MTP, 0)] = SimpleNamespace(replay=_replay_dft_2g)
    respostas_lista = [([21, 88], 1), ([77], 0)] + ([([41, 42, 43, 66], 3)] if B == 4 else [])
    respostas_2g = iter(respostas_lista)
    m_2g._amostrar_especulativo_t4 = lambda *_a, **_kw: next(respostas_2g)  # type: ignore[method-assign]
    m_2g._executar_passo_lote_hipgraph_flash(trabs_2g, B, t_passo=T_PASSO_MTP)

    # Verifica paridade 100% entre Mega-Grafo lote temp > 0 e 2-grafos em todas as B vagas!
    assert m_mg._passos_megagrafo_lote == 1
    assert m_mg._passos_megagrafo_lote_temp == 1
    assert m_2g._passos_megagrafo_lote_temp == 0
    for r in range(B):
        assert trabs_mg[r].pos_atual == trabs_2g[r].pos_atual
        assert trabs_mg[r].gerados == trabs_2g[r].gerados
        assert trabs_mg[r].tok_atual == trabs_2g[r].tok_atual
        assert trabs_mg[r].drafts == trabs_2g[r].drafts
        assert trabs_mg[r].estado.tokens_em_cache == trabs_2g[r].estado.tokens_em_cache
        assert trabs_mg[r].estado.gdn_write_pos == 0 == trabs_2g[r].estado.gdn_write_pos
        assert trabs_mg[r].estado.num_accepted_prev == 1 == trabs_2g[r].estado.num_accepted_prev
    assert bufs_2g["aceitos_por_req"][:B].tolist() == aceitos_esperados


def test_overlap_host_gpu_megagrafo_lote_temp_e_telemetria_api_estado() -> None:
    """Valida Overlap Host-GPU (`modo='lote_temp'`), renovação de seeds, dreno limpo e `/api/estado`."""
    m, bufs, _ = _montar_motor_lote_temp_cpu(overlap=True)
    trabs = [
        _criar_trabalho_teste(0, 10, [11, 12, 13], temp=0.7, top_p=0.9),
        _criar_trabalho_teste(1, 20, [21, 22, 23], temp=0.0, top_p=0.95),
        _criar_trabalho_teste(2, 30, [31, 32, 33], temp=1.0, top_p=0.95),
    ]
    m._slots = [tr.estado for tr in trabs]

    seq_pacotes = [
        [
            [11, 50, 12, 13, 2, 51, 52, 53],
            [21, 22, 60, 23, 3, 61, 62, 63],
            [70, 31, 32, 33, 1, 71, 72, 73],
        ],
        [
            [51, 52, 53, 80, 4, 81, 82, 83],
            [61, 90, 62, 63, 2, 91, 92, 93],
            [71, 72, 95, 73, 3, 96, 97, 98],
        ],
        [
            [81, 85, 82, 83, 2, 111, 112, 113],
            [91, 92, 93, 94, 4, 121, 122, 123],
            [96, 99, 97, 98, 2, 131, 132, 133],
        ],
    ]
    seeds_vistos: list[tuple[int, int]] = []
    idx_replay = [0]

    def _replay_ov() -> None:
        i = idx_replay[0]
        idx_replay[0] += 1
        # Confere que flags mistas e novas seeds foram empacotadas no H2D de cada passo
        assert bufs["flags_vaga_lote"][:3].tolist() == [FLAG_VAGA_TEMP, FLAG_VAGA_GREEDY, FLAG_VAGA_TEMP]
        s0 = int(bufs["params_amostragem_lote"][0, 4].item()) | (int(bufs["params_amostragem_lote"][0, 5].item()) << 32)
        s2 = int(bufs["params_amostragem_lote"][2, 4].item()) | (int(bufs["params_amostragem_lote"][2, 5].item()) << 32)
        seeds_vistos.append((s0, s2))
        pac = seq_pacotes[min(i, len(seq_pacotes) - 1)]
        for r_i, p_r in enumerate(pac):
            bufs["saida_megagrafo_lote"][r_i].copy_(torch.tensor(p_r, dtype=torch.int32))

    m._hg_grafos_megagrafo_lote_temp[(3, 0, 0)] = SimpleNamespace(replay=_replay_ov)

    # Passo 1 dispara replay #1 + launch-ahead replay #2 (`modo == 'lote_temp'`)
    m._executar_passo_lote_hipgraph_flash(trabs, 3, t_passo=T_PASSO_MTP)
    assert m._passo_megagrafo_em_voo is not None
    assert m._passo_megagrafo_em_voo["modo"] == "lote_temp"
    assert m._passos_megagrafo_lote_temp == 1
    assert m._passos_overlap_host_lote == 1
    assert idx_replay[0] == 2

    # Passo 2 consome voo #2 e lança voo #3
    m._executar_passo_lote_hipgraph_flash(trabs, 3, t_passo=T_PASSO_MTP)
    assert m._passo_megagrafo_em_voo is not None
    assert m._passo_megagrafo_em_voo["modo"] == "lote_temp"
    assert m._passos_megagrafo_lote_temp == 2
    assert m._passos_overlap_host_lote == 2
    assert idx_replay[0] == 3
    assert len(set(seeds_vistos)) == 3  # seeds renovadas a cada passo!

    # Dreno limpo consome voo #3 sem lançar voo #4
    drenou = m._drenar_passo_megagrafo_em_voo_se_ativo()
    assert drenou is True
    assert m._passo_megagrafo_em_voo is None
    assert m._passos_megagrafo_lote_temp == 3
    assert idx_replay[0] == 3

    # Telemetria `/api/estado` (`_metricas_cache_radix`)
    snap = m._metricas_cache_radix()
    assert snap["buckets_lote"] == [1, 2, 3, 4, 5, 6, 7, 8]
    hg = snap["hipgraph_occ4"]
    assert hg["abi"] == FLASH_DECODE_ABI_VERSAO
    assert hg["passos_megagrafo_lote"] == 3
    assert hg["passos_megagrafo_lote_temp"] == 3
    assert hg["grafos_megagrafo_lote_temp"] == 1
    assert hg["megagrafo_lote_temp_habilitado"] is True
    assert hg["passos_overlap_host_lote"] == 2


def test_host_fail_loud_runtime_error_em_sentinela_d_r32_1() -> None:
    """Confirma que `aceitos=0` ou `alvo=-1` (D-R32-1) levantam `RuntimeError` fail-loud no host."""
    m, bufs, _ = _montar_motor_lote_temp_cpu(overlap=False)
    trabs = [
        _criar_trabalho_teste(0, 10, [11, 12, 13], temp=0.7),
        _criar_trabalho_teste(1, 20, [21, 22, 23], temp=1.0),
    ]
    m._slots = [tr.estado for tr in trabs]

    # Caso 1: vaga 1 retorna sentinela D-R32-1 (`alvos=-1, aceitos=0`)
    def _replay_fail_ac0() -> None:
        bufs["saida_megagrafo_lote"][0].copy_(torch.tensor([11, 50, 12, 13, 2, 51, 52, 53], dtype=torch.int32))
        bufs["saida_megagrafo_lote"][1].copy_(torch.tensor([-1, -1, -1, -1, 0, 0, 0, 0], dtype=torch.int32))

    m._hg_grafos_megagrafo_lote_temp[(2, 0, 0)] = SimpleNamespace(replay=_replay_fail_ac0)
    with pytest.raises(_ErroValidacaoColetaVoo) as exc_info:
        m._executar_passo_lote_hipgraph_flash(trabs, 2, t_passo=T_PASSO_MTP)
    assert isinstance(exc_info.value, RuntimeError)
    assert "aceitos inválido=0" in str(exc_info.value)

    # Caso 2: vaga 1 retorna `aceitos=1` mas `alvo[0] = -1` -> também fail-loud `RuntimeError`!
    def _replay_fail_tok_neg() -> None:
        bufs["saida_megagrafo_lote"][0].copy_(torch.tensor([11, 50, 12, 13, 2, 51, 52, 53], dtype=torch.int32))
        bufs["saida_megagrafo_lote"][1].copy_(torch.tensor([-1, 0, 0, 0, 1, 0, 0, 0], dtype=torch.int32))

    m._hg_grafos_megagrafo_lote_temp[(2, 0, 0)] = SimpleNamespace(replay=_replay_fail_tok_neg)
    with pytest.raises(_ErroValidacaoColetaVoo) as exc_info2:
        m._executar_passo_lote_hipgraph_flash(trabs, 2, t_passo=T_PASSO_MTP)
    assert isinstance(exc_info2.value, RuntimeError)
    assert "alvo[0]=-1" in str(exc_info2.value)
