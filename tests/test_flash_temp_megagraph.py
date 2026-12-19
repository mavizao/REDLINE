"""Testes unitários CPU do Mega-Grafo B=1 `temperatura > 0` (Leviathan `δ = 0`, ABI v6).

Valida integralmente em CPU (sem tocar na GPU local nem na MI300X viva; a execução real dos binários HIP em GPU
é validada no passo de silício na MI300X):
1. Auditoria estática e ancoragem direta das fórmulas críticas nos kernels ABI v6 em `kernels/gfx942/flash_decode.hip`
   (`kernel_fn_lm_head_logits_mfma_bf16`, `kernel_fn_amostrar_leviathan_b1_linhas`,
   `kernel_fn_consolidar_leviathan_preparar_draft_b1`, exports `mk_fn_lm_head_logits_bf16` e
   `mk_fn_amostrar_leviathan_preparar_draft_b1`, guarda fail-loud D-R32-1 `NaN`/`+Inf`, partição disjunta `s_pref`
   sem corrida ULP e ordem `min_p -> top_k -> top_p`), validação de parâmetros e empacotamento `params_amostragem_b1`.
2. Validação estatística do espelho CPU de Leviathan `δ = 0` (Monte Carlo com distância de variação total dentro do
   erro padrão estatístico) e paridade de desempate BF16 exato em `MotorStandaloneMI300._amostrar_especulativo_t4`.
3. Equivalência de orquestração/rollback/consumo no runtime Python entre o caminho de 2 grafos (`FLASH_MEGAGRAFO_B1_TEMP=0`)
   e o Mega-Grafo `B=1 temp > 0` (`FLASH_MEGAGRAFO_B1_TEMP=1`, com e sem overlap Host-GPU) sobre mocks CPU.
4. Contabilização de telemetria em `/api/estado`, dreno de voo `"b1_temp"`, aborto fail-loud D-R32-1 em `NaN`/`+Inf`
   e fallback limpo na fronteira `2048` ou falha isolada de captura.

@package megakernel.tests
@llmdoc Suíte 100% CPU cobrindo contratos ABI, ancoragem no fonte HIP, espelho estatístico Leviathan `δ = 0`,
        paridade de desempate BF16, fail-loud D-R32-1 e orquestração do Mega-Grafo `B=1 temp > 0`.
"""

from __future__ import annotations

import math
import queue
import random
import re
import struct
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from redline.engine import flash_next_engine as motor_mod
from redline.engine.flash_next_engine import (
    CAMADAS_GDN_QWEN38,
    EOS_PLE_QWEN38,
    FLASH_DECODE_ABI_VERSAO,
    LIMIAR_QSA_FLASH_CAUSAL,
    OCULTO_QWEN38,
    PAGINA_QSA,
    PASSOS_DRAFT_MTP,
    SIMBOLOS_FLASH_DECODE_ABI_V6,
    SIMBOLOS_FLASH_DECODE_ABI_V7,
    SIMBOLOS_FLASH_DECODE_ABI_V8,
    T_PASSO_MTP,
    VOCAB_QWEN38,
    EstadoSlotMI300,
    MotorStandaloneMI300,
    _TrabalhoDecodificacao,
    _empacotar_params_amostragem_b1,
    _validar_filtros_extras_amostragem,
    _validar_parametros_amostragem,
)


RAIZ_REPO = Path(__file__).resolve().parent.parent
CAMINHO_HIP_FLASH = RAIZ_REPO / "kernels" / "gfx942" / "flash_decode.hip"

_K_ORD_NAN = 0xFFFFFFFF
_K_ORD_POS_INF = 0xFF80


# =================================================================================================
# 0. MODELO CPU FIEL AO KERNEL HIP `kernel_fn_amostrar_leviathan_b1_linhas` + DISTRIBUIÇÃO ALVO EXATA
# =================================================================================================


def _f32_para_bf16_u16(x: float) -> int:
    """Converte `float` para bits `uint16` BF16 com arredondamento RNE (idêntico a `f32_para_bf16_rne`).

    @param x Valor em ponto flutuante.
    @return Inteiro `uint16` representando o BF16 arredondado.
    @llmdoc Canonicaliza `-0.0` (`0x8000`) para `+0.0` (`0x0000`) igual a `kernel_fn_lm_head_logits_mfma_bf16`.
    """
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
    out = (bits >> 16) & 0xFFFF
    return 0x0000 if out == 0x8000 else out


def _bf16_u16_para_f32(b: int) -> float:
    """Reconstrói `float32` exato a partir dos 16 bits BF16 (idêntico a `bf16_para_f32`)."""
    return float(struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0])


def _bf16_para_ord_seguro(bits: int) -> int:
    """Espelho fiel de `bf16_para_ord_seguro` em `flash_decode_aux.hip`."""
    bits &= 0xFFFF
    if (bits & 0x7FFF) > 0x7F80:
        return _K_ORD_NAN
    if bits == 0x8000:
        bits = 0x0000
    return ((~bits) & 0xFFFF) if (bits & 0x8000) else (bits ^ 0x8000)


def _ord_para_f32(ord_v: int) -> float:
    """Espelho fiel de `ord_para_f32` em `flash_decode_aux.hip`."""
    bits = (ord_v ^ 0x8000) if (ord_v & 0x8000) else ((~ord_v) & 0xFFFF)
    return _bf16_u16_para_f32(bits)


def _splitmix64(x: int) -> int:
    """Espelho bit-exato de `splitmix64_amostra` em `flash_decode_aux.hip`."""
    mask = 0xFFFFFFFFFFFFFFFF
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return (x ^ (x >> 31)) & mask


def _u64_para_uniform01(r: int) -> float:
    """Espelho bit-exato de `u64_para_uniform01_f64` em `flash_decode_aux.hip`."""
    return float(r >> 11) * (1.0 / 9007199254740992.0)


def _peso_softmax_f64(z: float, max_z: float, inv_temp: float) -> float:
    """Espelho fiel de `calcular_peso_softmax_f64` em `flash_decode_aux.hip`."""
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


def _distribuicao_alvo_exata_bf16(
    logits_bf16_u16: np.ndarray,
    temperatura: float,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
) -> np.ndarray:
    """Calcula a distribuição alvo analítica exata `p*(v)` (ordem `top_k -> min_p -> top_p`, desempate por menor `v`).

    @param logits_bf16_u16 Vetor 1D `uint16 [V]` com os logits BF16.
    @param temperatura Temperatura finita `> 0.0`.
    @param top_p Nucleus sampling em `(0.0, 1.0]`.
    @param top_k Limite inteiro `>= 0` (`0` = desabilitado).
    @param min_p Piso relativo em `[0.0, 1.0)` (`0.0` = desabilitado).
    @return Vetor FP64 `[V]` somando `1.0` com a probabilidade exata de cada token.
    @llmdoc Referência matemática independente (sem histograma) para provar `δ = 0` do kernel GPU.
    """
    V = int(logits_bf16_u16.shape[0])
    inv_temp = float(np.float32(1.0 / max(float(temperatura), 1e-5)))
    top_p_f32 = float(np.float32(top_p))
    min_p_f32 = float(np.float32(min_p))

    zs = np.array([_bf16_u16_para_f32(int(b)) for b in logits_bf16_u16], dtype=np.float64)
    ords = np.array([_bf16_para_ord_seguro(int(b)) for b in logits_bf16_u16], dtype=np.int64)
    validos = ords != _K_ORD_NAN
    if not np.any(validos):
        p = np.zeros(V, dtype=np.float64)
        p[0] = 1.0
        return p

    max_z = float(np.max(zs[validos]))
    ws = np.array(
        [_peso_softmax_f64(float(zs[v]), max_z, inv_temp) if validos[v] else 0.0 for v in range(V)],
        dtype=np.float64,
    )

    # Ordena tokens válidos em ordem decrescente de `ord` e crescente de `v` (desempate determinístico).
    indices_val = [v for v in range(V) if validos[v]]
    indices_val.sort(key=lambda v: (-int(ords[v]), v))

    # Filtro `min_p` (comutativo com `top_k` pois o máximo global sempre sobrevive).
    if min_p_f32 > 0.0:
        indices_val = [v for v in indices_val if (zs[v] >= max_z or ws[v] >= min_p_f32)]

    # Filtro `top_k`.
    if 0 < top_k < len(indices_val):
        indices_val = indices_val[:top_k]

    w_pos_km = sum(ws[v] for v in indices_val)
    if w_pos_km <= 0.0:
        p = np.zeros(V, dtype=np.float64)
        p[0] = 1.0
        return p

    # Filtro `top_p`: inclui elemento enquanto `acumulado_antes <= top_p * w_pos_km` (sempre >= 1 token).
    if 0.0 < top_p_f32 < 1.0:
        alvo_w = float(top_p_f32) * w_pos_km
        selecionados: list[int] = []
        acc = 0.0
        for v in indices_val:
            if acc > alvo_w and selecionados:
                break
            selecionados.append(v)
            acc += ws[v]
        indices_val = selecionados

    p = np.zeros(V, dtype=np.float64)
    soma = sum(ws[v] for v in indices_val)
    for v in indices_val:
        p[v] = ws[v] / soma
    return p


def _executar_kernel_leviathan_b1_cpu(
    logits_4_bf16_u16: np.ndarray,
    ids_target_4: list[int],
    pos_atual: int,
    params_u32: tuple[int, int, int, int, int, int],
    contexto_max: int,
) -> tuple[list[int], int, list[int], int, int]:
    """Modelo CPU 1:1 fiel aos kernels `kernel_fn_amostrar_leviathan_b1_linhas` + `consolidar_leviathan_preparar_draft_b1`.

    @param logits_4_bf16_u16 Matriz `uint16 [4, V]` com os logits BF16 das 4 linhas.
    @param ids_target_4 Lista `[tok_atual, d0, d1, d2]`.
    @param pos_atual Posição lógica atual.
    @param params_u32 Tupla de 6 `uint32` gerada por `_empacotar_params_amostragem_b1`.
    @param contexto_max Limite máximo de contexto.
    @return Tupla `(alvos_4, aceitos, ids_draft_sync_4, pos_draft_1, pos_draft_2)`.
    @llmdoc Reproduz exatamente a aritmética do histograma 16-bit BF16, SplitMix64, filtros e busca ordenada
            em `kernels/gfx942/flash_decode.hip` para provar `δ = 0` e equivalência de rollback em CPU.
    """
    V = int(logits_4_bf16_u16.shape[1])
    inv_temp = struct.unpack("<f", struct.pack("<I", params_u32[0]))[0]
    top_p = struct.unpack("<f", struct.pack("<I", params_u32[1]))[0]
    min_p = struct.unpack("<f", struct.pack("<I", params_u32[2]))[0]
    top_k_raw = int(params_u32[3])
    top_k = 0 if (top_k_raw >= V or top_k_raw <= 0) else top_k_raw
    seed64 = int(params_u32[4]) | (int(params_u32[5]) << 32)

    tok_escolhido = [-1, -1, -1, -1]
    aceito_flag = [-1, -1, -1, -1]

    # Validação estrita D-R32-1 espelhando `executar_linha_leviathan_ou_greedy_cta1024` (A6).
    params_validos = (
        math.isfinite(inv_temp)
        and inv_temp > 0.0
        and math.isfinite(top_p)
        and 0.0 < top_p <= 1.0
        and math.isfinite(min_p)
        and 0.0 <= min_p < 1.0
    )

    for l in range(4):
        if not params_validos:
            tok_escolhido[l] = -1
            aceito_flag[l] = -1
            continue
        row = logits_4_bf16_u16[l]
        ords = np.array([_bf16_para_ord_seguro(int(b)) for b in row], dtype=np.int64)
        tem_nao_finito = bool(np.any((ords == _K_ORD_NAN) | (ords >= _K_ORD_POS_INF)))
        if tem_nao_finito:
            tok_escolhido[l] = -1
            aceito_flag[l] = -1
            continue

        ords_val = ords
        hist = np.bincount(ords_val, minlength=65536).astype(np.uint32)
        ord_max = int(np.max(ords_val))
        max_z = _ord_para_f32(ord_max)

        # Varredura por 1024 sub-blocos de 64 `ord`s em ordem decrescente (espelho 1:1 da GPU + `prefix_max_inclusivo`, A6).
        ocupados = np.flatnonzero(hist)[::-1]
        elegiveis: list[tuple[int, int, float]] = []
        w_sub_arr = np.zeros(1024, dtype=np.float64)
        c_tot = 0
        for ord_v_np in ocupados:
            ord_v = int(ord_v_np)
            c = int(hist[ord_v])
            z = _ord_para_f32(ord_v)
            w = _peso_softmax_f64(z, max_z, inv_temp)
            if min_p > 0.0 and z < max_z and w < float(min_p):
                continue
            elegiveis.append((ord_v, c, w))
            c_tot += c
            w_sub_arr[(65535 - ord_v) >> 6] += float(c) * w

        incl_w_arr = np.cumsum(w_sub_arr, dtype=np.float64)
        w_tot = float(incl_w_arr[1023])

        if c_tot == 0 or not (w_tot > 0.0) or not math.isfinite(w_tot):
            tok_escolhido[l] = -1
            aceito_flag[l] = -1
            continue

        # 2b. `top_k`
        if 0 < top_k < c_tot:
            acc_c = 0
            acc_w = 0.0
            ord_lim_km = elegiveis[-1][0]
            qtd_lim_km = elegiveis[-1][1]
            w_pos_km = w_tot
            for ord_v, c, w in elegiveis:
                if acc_c + c >= top_k:
                    q = top_k - acc_c
                    ord_lim_km = ord_v
                    qtd_lim_km = q
                    w_pos_km = acc_w + float(q) * w
                    break
                acc_c += c
                acc_w += float(c) * w
        else:
            ord_lim_km = elegiveis[-1][0]
            qtd_lim_km = elegiveis[-1][1]
            w_pos_km = w_tot

        # 2c. `top_p` com prefix-max inclusivo monotônico FP64 e fallback `ult_ord` (espelho 1:1 da GPU, A6).
        ord_corte = ord_lim_km
        qtd_corte = qtd_lim_km
        w_final = w_pos_km
        tid_lim_km = (65535 - ord_lim_km) >> 6
        if 0.0 < top_p < 1.0 and w_pos_km > 0.0:
            b_tp = np.where(w_sub_arr > 0.0, np.minimum(incl_w_arr, w_pos_km), 0.0)
            b_tp[tid_lim_km:] = w_pos_km
            lds_tp = np.maximum.accumulate(b_tp)
            alvo_w = float(top_p) * w_pos_km
            if alvo_w < w_pos_km:
                tid = int(np.searchsorted(lds_tp, alvo_w, side="right"))
                if tid < 1024:
                    p_ini = 0.0 if tid == 0 else float(lds_tp[tid - 1])
                    p_fim = float(lds_tp[tid])
                    if p_ini < p_fim and p_ini <= alvo_w < p_fim:
                        acc_w = p_ini
                        ord_hi = 65535 - tid * 64
                        ult_ord = _K_ORD_NAN
                        ult_c = 0
                        ult_w_fim = p_ini
                        achou = False
                        for k in range(64):
                            ord_v = ord_hi - k
                            if ord_v < ord_lim_km:
                                break
                            c_raw = int(hist[ord_v])
                            if not c_raw:
                                continue
                            c = min(c_raw, qtd_lim_km) if ord_v == ord_lim_km else c_raw
                            if c <= 0:
                                continue
                            z = _ord_para_f32(ord_v)
                            w = _peso_softmax_f64(z, max_z, inv_temp)
                            if not (w > 0.0) or (min_p > 0.0 and z < max_z and w < float(min_p)):
                                continue
                            bw = float(c) * w
                            ult_ord = ord_v
                            ult_c = c
                            ult_w_fim = acc_w + bw
                            if ult_w_fim > alvo_w:
                                diff = alvo_w - acc_w
                                m = (int(math.floor(diff / w)) + 1) if diff >= 0.0 else 1
                                if m > c:
                                    m = c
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
                        if not achou and ult_ord != _K_ORD_NAN:
                            ord_corte = ult_ord
                            qtd_corte = ult_c
                            w_final = ult_w_fim

        # 3. Verificação Leviathan
        dk = int(ids_target_4[l + 1]) if l < 3 else -1
        ord_dk = int(ords[dk]) if (0 <= dk < V) else _K_ORD_NAN
        dk_valido = False
        w_dk = 0.0
        if ord_dk != _K_ORD_NAN and ord_dk >= ord_corte:
            if ord_dk > ord_corte or qtd_corte >= int(hist[ord_corte]):
                entra_empate = True
            else:
                cnt_antes_dk = int(np.sum(ords[:dk] == ord_corte))
                entra_empate = cnt_antes_dk < qtd_corte
            if entra_empate:
                z_dk = _ord_para_f32(ord_dk)
                w_cand = _peso_softmax_f64(z_dk, max_z, inv_temp)
                if not (min_p > 0.0 and z_dk < max_z and w_cand < float(min_p)):
                    dk_valido = True
                    w_dk = w_cand

        r0 = _splitmix64(seed64 ^ (((l + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF))
        r1 = _splitmix64(r0)
        r2 = _splitmix64(r1)
        u_acc = _u64_para_uniform01(r0)
        u_samp = _u64_para_uniform01(r1)
        u_tie = _u64_para_uniform01(r2)

        p_dk = (w_dk / w_final) if w_final > 0.0 else 0.0
        if l < 3 and 0 <= dk < V and dk_valido and u_acc < p_dk:
            tok_escolhido[l] = dk
            aceito_flag[l] = 1
            continue

        # 4a. Soma exata não-negativa do resíduo `S_l \ {dk_excluir}` com `prefix_max_inclusivo` + `w_res_mon` + `alvo_cap` (A6).
        dk_excluir = dk if dk_valido else -1
        ord_dk_exc = ord_dk if dk_valido else _K_ORD_NAN
        w_res_sub = np.zeros(1024, dtype=np.float64)
        for ord_v, c_raw, w in elegiveis:
            if ord_v < ord_corte:
                break
            c = min(c_raw, qtd_corte) if ord_v == ord_corte else c_raw
            if ord_v == ord_dk_exc and c > 0:
                c -= 1
            if c <= 0 or not (w > 0.0):
                continue
            w_res_sub[(65535 - ord_v) >> 6] += float(c) * w

        incl_res = np.cumsum(w_res_sub, dtype=np.float64)
        w_res_exato = float(incl_res[1023])

        if not (w_res_exato > 0.0) or not math.isfinite(w_res_exato):
            if 0 <= dk_excluir < V:
                tok_escolhido[l] = dk_excluir
                aceito_flag[l] = 0
            else:
                tok_escolhido[l] = -1
                aceito_flag[l] = -1
            continue

        b_res = np.where(w_res_sub > 0.0, np.minimum(incl_res, w_res_exato), 0.0)
        lds_res = np.maximum.accumulate(b_res)

        w_res_mon = float(lds_res[1023])
        alvo_raw = u_samp * w_res_mon
        alvo_cap = w_res_mon * 0.99999999999999988898
        alvo_res = alvo_raw if alvo_raw < w_res_mon else (alvo_cap if alvo_cap < w_res_mon else 0.0)
        ord_win = _K_ORD_NAN
        rank_win = 0
        tid_r = int(np.searchsorted(lds_res, alvo_res, side="right"))
        if tid_r < 1024:
            p_ini = 0.0 if tid_r == 0 else float(lds_res[tid_r - 1])
            p_fim = float(lds_res[tid_r])
            if p_ini < p_fim and p_ini <= alvo_res < p_fim:
                acc = p_ini
                ord_hi = 65535 - tid_r * 64
                ult_ord = _K_ORD_NAN
                ult_c = 0
                for k in range(64):
                    ord_v = ord_hi - k
                    if ord_v < ord_corte:
                        break
                    c_raw = int(hist[ord_v])
                    if not c_raw:
                        continue
                    c = min(c_raw, qtd_corte) if ord_v == ord_corte else c_raw
                    if ord_v == ord_dk_exc and c > 0:
                        c -= 1
                    if c <= 0:
                        continue
                    z = _ord_para_f32(ord_v)
                    w = _peso_softmax_f64(z, max_z, inv_temp)
                    if not (w > 0.0) or (min_p > 0.0 and z < max_z and w < float(min_p)):
                        continue
                    ult_ord = ord_v
                    ult_c = c
                    cw = float(c) * w
                    if acc + cw > alvo_res:
                        rk = min(c - 1, int(math.floor(u_tie * float(c))))
                        ord_win = ord_v
                        rank_win = rk
                        break
                    acc += cw
                if ord_win == _K_ORD_NAN and ult_ord != _K_ORD_NAN:
                    ord_win = ult_ord
                    rank_win = min(ult_c - 1, int(math.floor(u_tie * float(ult_c))))

        if ord_win == _K_ORD_NAN:
            tok_escolhido[l] = -1
            aceito_flag[l] = -1
            continue

        # 4b. Busca ordenada pelo `rank_win`-ésimo `v != dk_excluir` com `ords[v] == ord_win`.
        matches = np.flatnonzero(ords == ord_win)
        if dk_excluir >= 0:
            matches = matches[matches != dk_excluir]
        if rank_win >= len(matches):
            tok_escolhido[l] = -1
            aceito_flag[l] = -1
            continue
        tok_escolhido[l] = int(matches[rank_win])
        aceito_flag[l] = 0

    # Consolidação (espelho de `kernel_fn_consolidar_leviathan_preparar_draft_b1`, fail-loud D-R32-1).
    erro_nao_finito = any(t_i < 0 for t_i in tok_escolhido) or any(f_i < 0 for f_i in aceito_flag)
    nb = 0
    if not erro_nao_finito and aceito_flag[0] != 0:
        nb = 1
        if aceito_flag[1] != 0:
            nb = 2
            if aceito_flag[2] != 0:
                nb = 3
    aceitos = 0 if erro_nao_finito else (nb + 1)
    if aceitos == 0:
        ids_draft_sync = [0, 0, 0, 0]
    else:
        t_ult = tok_escolhido[nb]
        ids_draft_sync = [
            tok_escolhido[0],
            tok_escolhido[1] if aceitos > 1 else t_ult,
            tok_escolhido[2] if aceitos > 2 else t_ult,
            tok_escolhido[3] if aceitos > 3 else t_ult,
        ]
    pos_lim = contexto_max - 1
    pos_d1 = max(0, min(pos_lim, pos_atual + aceitos))
    pos_d2 = max(0, min(pos_lim, pos_atual + aceitos + 1))
    return tok_escolhido, aceitos, ids_draft_sync, pos_d1, pos_d2


# =================================================================================================
# 1. AUDITORIA ESTÁTICA ABI v6 E VALIDAÇÃO DE PARÂMETROS
# =================================================================================================


def test_auditoria_estatica_megagrafo_temp_abi_v6() -> None:
    """Audita os novos kernels ABI v6 em `flash_decode_aux.hip` e seus contratos de segurança."""
    import re

    fonte = CAMINHO_HIP_FLASH.read_text(encoding="utf-8")
    sem_bloco = re.sub(r"/\*.*?\*/", "", fonte, flags=re.DOTALL)
    codigo_puro = re.sub(r"//[^\n]*", "", sem_bloco)

    assert FLASH_DECODE_ABI_VERSAO == 8
    assert len(SIMBOLOS_FLASH_DECODE_ABI_V6) == 35
    assert len(SIMBOLOS_FLASH_DECODE_ABI_V7) == 38
    assert len(SIMBOLOS_FLASH_DECODE_ABI_V8) == 39
    assert "kFlashDecodeAbiVersao = 8u" in codigo_puro
    assert "__shfl" not in codigo_puro

    for simbolo in (
        "__launch_bounds__(1024, 1) void kernel_fn_lm_head_logits_mfma_bf16",
        "__launch_bounds__(1024, 1) void kernel_fn_amostrar_leviathan_b1_linhas",
        "__launch_bounds__(64, 4) void kernel_fn_consolidar_leviathan_preparar_draft_b1",
        'extern "C" int mk_fn_lm_head_logits_bf16(',
        'extern "C" int mk_fn_amostrar_leviathan_preparar_draft_b1(',
        "bf16_para_ord_seguro(",
        "splitmix64_amostra(",
        "u64_para_uniform01_f64(",
        "prefix_max_inclusivo_cta1024_f64(",
    ):
        assert simbolo in codigo_puro, f"Símbolo ABI v6 ausente: {simbolo}"

    for linha in codigo_puro.splitlines():
        if "atomicAdd(" in linha:
            assert (
                "hist[" in linha or "&st.cand_cnt" in linha or "&s_cnt" in linha
            ), f"atomicAdd fora de hist[]/&st.cand_cnt/&s_cnt: {linha}"

    # A4 + A8 + A10 + A14: ancoragem direta das fórmulas críticas no núcleo compartilhado `executar_linha_leviathan_ou_greedy_cta1024`
    # (usado por `kernel_fn_amostrar_leviathan_b1_linhas` e `_lote_linhas`) e `kernel_fn_consolidar_leviathan_preparar_draft_b1`.
    ini_lev = codigo_puro.index("void executar_linha_leviathan_ou_greedy_cta1024(")
    ini_cons = codigo_puro.index("void kernel_fn_consolidar_leviathan_preparar_draft_b1(")
    fim_cons = codigo_puro.index('extern "C" uint32_t mk_fn_decode_abi_versao()')
    corpo_lev = codigo_puro[ini_lev:ini_cons]
    corpo_cons = codigo_puro[ini_cons:fim_cons]

    assert "constexpr uint32_t kOrdBf16PosInf = 0xFF80u;" in codigo_puro
    ini_hist_helper = codigo_puro.index("void acumular_ord_hist_lds_ou_l2(")
    corpo_hist_helper = codigo_puro[ini_hist_helper:ini_lev]
    assert "if (ord == kOrdBf16Nan || ord >= kOrdBf16PosInf)" in corpo_hist_helper
    assert "processar_u4_hist_lds(" in corpo_lev and "acumular_ord_hist_lds_ou_l2(" in corpo_lev
    assert "st.nao_finito_tot = nf_tot;" in corpo_lev
    assert "if (st.nao_finito_tot > 0u || !isfinite(max_z))" in corpo_lev
    assert "sc_req_i32[l] = -1;" in corpo_lev
    assert "if (t0 < 0 || t1 < 0 || t2 < 0 || t3 < 0 || f0 < 0 || f1 < 0 || f2 < 0 || f3 < 0)" in corpo_cons
    assert "aceitos_out_i32[0] = 0;" in corpo_cons

    # A8: partição estritamente monotônica via `prefix_max_inclusivo_cta1024_f64` (0 inversão ULP) + fallback residual `w > 0.0`.
    assert corpo_lev.count("prefix_max_inclusivo_cta1024_f64(lds.w, lds_wave_w,") == 2
    assert "if (p_ini < p_fim && p_ini <= alvo_w && alvo_w < p_fim)" in corpo_lev
    assert "if (p_ini < p_fim && p_ini <= alvo_res && alvo_res < p_fim)" in corpo_lev
    assert "if (w > 0.0 && passa_min_p_f64(w, z, max_z, min_p))" in corpo_lev

    # A14: ordem de filtros `min_p` (passo 2) -> `top_k` (passo 2b) -> `top_p` (passo 2c) e corte estrito `acc_w + bw > alvo_w`.
    pos_min_p = corpo_lev.index("if (passa_min_p_f64(w, z, max_z, min_p))")
    pos_top_k = corpo_lev.index("if (top_k > 0u && top_k < c_tot)")
    pos_top_p = corpo_lev.index("if (top_p > 0.0f && top_p < 1.0f && w_pos_km > 0.0)")
    assert pos_min_p < pos_top_k < pos_top_p
    assert "if (acc_w + bw > alvo_w)" in corpo_lev


def test_empacotamento_e_validacao_filtros_amostragem() -> None:
    """Valida `_validar_filtros_extras_amostragem`, `_validar_parametros_amostragem` e `_empacotar_params_amostragem_b1` (A12/A15)."""
    assert _validar_filtros_extras_amostragem(0, 0.0) == (0, 0.0)
    assert _validar_filtros_extras_amostragem(40, 0.05) == (40, pytest.approx(0.05))
    # A12: normaliza `top_k >= vocab` (incluindo `>= 2^32`) para `0`, evitando wrap `u32` GPU vs fallback!
    assert _validar_filtros_extras_amostragem(VOCAB_QWEN38, 0.0) == (0, 0.0)
    assert _validar_filtros_extras_amostragem((1 << 32) + 5, 0.05) == (0, pytest.approx(0.05))

    for tk_inv in (-1, True, 1.5, "10"):
        with pytest.raises(ValueError):
            _validar_filtros_extras_amostragem(tk_inv, 0.0)
    for mp_inv in (-0.01, 1.0, 1.5, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            _validar_filtros_extras_amostragem(0, mp_inv)

    # A15: cobertura explícita de `min_p` × `temperatura` inválida em `_validar_parametros_amostragem` e `_amostrar_logits`.
    m_val = object.__new__(MotorStandaloneMI300)
    m_val.torch = torch
    logits_ok = torch.zeros(16, dtype=torch.float32)
    for temp_inv in (-0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            _validar_parametros_amostragem(16, temp_inv, 0.95)
        with pytest.raises(ValueError):
            m_val._amostrar_logits(logits_ok, temperatura=temp_inv, top_p=0.95, top_k=0, min_p=0.1)

    seed = 0x123456789ABCDEF0
    p0, p1, p2, p3, p4, p5 = _empacotar_params_amostragem_b1(0.8, 0.92, 50, 0.05, seed64=seed)
    assert struct.unpack("<f", struct.pack("<I", p0))[0] == pytest.approx(1.0 / 0.8, rel=1e-6)
    assert struct.unpack("<f", struct.pack("<I", p1))[0] == pytest.approx(0.92, rel=1e-6)
    assert struct.unpack("<f", struct.pack("<I", p2))[0] == pytest.approx(0.05, rel=1e-6)
    assert p3 == 50
    assert p4 == 0x9ABCDEF0
    assert p5 == 0x12345678

    # A12: `top_k = 2^32 + 5` NÃO pode sofrer wrap para `5` no empacotamento `u32`!
    _, _, _, p3_wrap, _, _ = _empacotar_params_amostragem_b1(0.7, 0.95, (1 << 32) + 5, 0.0, seed64=seed)
    assert p3_wrap == 0
    _, _, _, p3_voc, _, _ = _empacotar_params_amostragem_b1(0.7, 0.95, VOCAB_QWEN38, 0.0, seed64=seed)
    assert p3_voc == 0


# =================================================================================================
# 2. PROVA ESTATÍSTICA LEVIATHAN δ = 0 (MONTE CARLO — TV DISTANCE DENTRO DO ERRO PADRÃO)
# =================================================================================================


@pytest.mark.parametrize(
    "nome_cenario,logits_f32,draft_d0,temperatura,top_p,top_k,min_p",
    [
        # 1. Temperatura pura (`top_p=1.0`), draft no pico
        ("temp_pura_draft_pico", [2.5, 1.8, 1.2, 0.7, 0.3, -0.2, -0.8, -1.5], 0, 0.7, 1.0, 0, 0.0),
        # 2. Temperatura pura (`top_p=1.0`), draft na cauda
        ("temp_pura_draft_cauda", [2.5, 1.8, 1.2, 0.7, 0.3, -0.2, -0.8, -1.5], 6, 0.9, 1.0, 0, 0.0),
        # 3. Nucleus `top_p=0.85` com EMPATE EXATO BF16 na fronteira (v=1,2,3,4 todos iguais a 1.0!) e dk DENTRO
        ("top_p_empate_dk_dentro", [2.0, 1.0, 1.0, 1.0, 1.0, -3.0, -3.0, -3.0], 2, 1.0, 0.85, 0, 0.0),
        # 4. Nucleus `top_p=0.85` com EMPATE EXATO BF16 na fronteira e dk FORA dos `qtd_corte`
        ("top_p_empate_dk_fora", [2.0, 1.0, 1.0, 1.0, 1.0, -3.0, -3.0, -3.0], 4, 1.0, 0.85, 0, 0.0),
        # 5. `top_k=3` com EMPATE EXATO na fronteira (tokens 1,2,3,4 empatados em 1.5; só 1 e 2 entram!)
        ("top_k_empate_fronteira", [2.5, 1.5, 1.5, 1.5, 1.5, 0.5, 0.0, -1.0], 2, 0.8, 1.0, 3, 0.0),
        # 6. `top_k=3` com draft no empatado EXCLUÍDO (v=4 tem mesmo logit 1.5 mas índice > corte!)
        ("top_k_empate_dk_excluido", [2.5, 1.5, 1.5, 1.5, 1.5, 0.5, 0.0, -1.0], 4, 0.8, 1.0, 3, 0.0),
        # 7. `min_p=0.20` (corta cauda abaixo de 20% do pico)
        ("min_p_020", [3.0, 2.2, 1.6, 1.0, 0.5, -1.0, -2.0, -4.0], 1, 1.0, 1.0, 0, 0.20),
        # 8. Combinação completa `temperature + top_k + min_p + top_p`
        ("combinado_completo", [3.0, 2.4, 2.0, 1.7, 1.4, 1.1, 0.8, 0.2, -0.5, -1.2], 3, 0.9, 0.88, 6, 0.12),
        # 9. Distribuição 100% uniforme sobre 320 tokens (> 256! Testa ausência total de truncamento top-256!)
        ("uniforme_plana_320", [1.0] * 320, 177, 1.0, 0.95, 0, 0.0),
    ],
)
def test_prova_estatistica_leviathan_delta_zero_kernel(
    nome_cenario: str,
    logits_f32: list[float],
    draft_d0: int,
    temperatura: float,
    top_p: float,
    top_k: int,
    min_p: float,
) -> None:
    """Valida estatisticamente em CPU que o espelho do algoritmo Leviathan (ancorado em `flash_decode_aux.hip`)
    gera distribuição marginal exata (`δ = 0`); a execução real do binário HIP em GPU é validada na MI300X."""
    V = len(logits_f32)
    row_bf16 = np.array([_f32_para_bf16_u16(x) for x in logits_f32], dtype=np.uint16)
    logits_4 = np.repeat(row_bf16[None, :], 4, axis=0)
    p_alvo = _distribuicao_alvo_exata_bf16(row_bf16, temperatura, top_p=top_p, top_k=top_k, min_p=min_p)

    n_amostras = 16000 if V <= 16 else 24000
    contagens = np.zeros(V, dtype=np.int64)
    ids_target = [0, draft_d0, 0, 0]

    for i in range(n_amostras):
        params = _empacotar_params_amostragem_b1(
            temperatura, top_p, top_k, min_p, seed64=0x517CC1B727220A95 + i * 0x9E3779B97F4A7C15
        )
        alvos, _ac, _ids_ds, _p1, _p2 = _executar_kernel_leviathan_b1_cpu(
            logits_4, ids_target, pos_atual=10, params_u32=params, contexto_max=4096
        )
        tok0 = alvos[0]
        assert p_alvo[tok0] > 0.0, f"[{nome_cenario}] Token fora do suporte filtrado sorteado: tok={tok0}"
        contagens[tok0] += 1

    p_emp = contagens / float(n_amostras)
    tv = 0.5 * float(np.sum(np.abs(p_emp - p_alvo)))
    k_suporte = int(np.sum(p_alvo > 0.0))
    # Erro padrão da distância TV sob multinomial exata: E[TV] <= sqrt(K / (2 * pi * N)).
    limite_tv = max(0.015, 3.2 * math.sqrt(k_suporte / (4.0 * n_amostras)))
    assert tv <= limite_tv, f"[{nome_cenario}] TV={tv:.5f} excede limite estatístico {limite_tv:.5f} (K={k_suporte})"

    # Checa também o z-score específico do token draft `d0` (prova ausência de viés de aceitação!).
    p_d0 = float(p_alvo[draft_d0])
    se_d0 = math.sqrt(max(p_d0 * (1.0 - p_d0), 1e-12) / n_amostras)
    assert abs(float(p_emp[draft_d0]) - p_d0) <= max(4.5 * se_d0, 1e-4), (
        f"[{nome_cenario}] Viés no draft d0={draft_d0}: emp={p_emp[draft_d0]:.5f} vs alvo={p_d0:.5f}"
    )


def test_prova_estatistica_cadeia_t4_e_fallback_pytorch() -> None:
    """Prova distribuição marginal exata `δ = 0` na cadeia `T=4` (linhas 0..3) e no fallback `_amostrar_especulativo_t4`."""
    logits_mat = [
        [2.2, 1.7, 1.0, 0.4, -0.5, -1.2],
        [0.5, 2.0, 1.6, 0.9, -0.2, -1.0],
        [-0.3, 0.8, 2.1, 1.5, 0.4, -0.8],
        [1.1, 0.6, 0.2, 2.3, 1.2, -0.4],
    ]
    drafts = [0, 1, 2]
    temperatura, top_p, top_k, min_p = 0.85, 0.90, 4, 0.08
    logits_bf16 = np.array([[_f32_para_bf16_u16(x) for x in ln] for ln in logits_mat], dtype=np.uint16)
    p_alvos = [
        _distribuicao_alvo_exata_bf16(logits_bf16[l], temperatura, top_p=top_p, top_k=top_k, min_p=min_p)
        for l in range(4)
    ]

    # 1. Verifica cadeia completa no modelo do kernel GPU (incluindo probabilidade exata de atingir cada profundidade!).
    n_am = 20000
    cont_l = [np.zeros(6, dtype=np.int64) for _ in range(4)]
    hits_l = [0, 0, 0, 0]
    for i in range(n_am):
        params = _empacotar_params_amostragem_b1(temperatura, top_p, top_k, min_p, seed64=100000 + i * 7919)
        alvos, aceitos, _ids_ds, _p1, _p2 = _executar_kernel_leviathan_b1_cpu(
            logits_bf16, [5] + drafts, pos_atual=100, params_u32=params, contexto_max=4096
        )
        assert 1 <= aceitos <= 4
        for l in range(aceitos):
            hits_l[l] += 1
            cont_l[l][alvos[l]] += 1
            if l < aceitos - 1:
                assert alvos[l] == drafts[l]

    # Taxa de aceitação de cada linha deve coincidir com o produto acumulado de `p_alvos[j][drafts[j]]`!
    prob_chegar = 1.0
    for l in range(4):
        assert hits_l[l] > 500
        taxa_emp = hits_l[l] / float(n_am)
        se = math.sqrt(max(prob_chegar * (1.0 - prob_chegar), 1e-12) / n_am)
        assert abs(taxa_emp - prob_chegar) <= max(4.5 * se, 1e-3), f"Linha {l}: taxa={taxa_emp} vs {prob_chegar}"
        p_emp_l = cont_l[l] / float(hits_l[l])
        tv_l = 0.5 * float(np.sum(np.abs(p_emp_l - p_alvos[l])))
        assert tv_l <= 0.035, f"Linha {l}: TV={tv_l:.4f} acima do erro padrão (hits={hits_l[l]})"
        if l < 3:
            prob_chegar *= float(p_alvos[l][drafts[l]])

    # 2. Verifica paridade exata do caminho fallback PyTorch `_amostrar_especulativo_t4` com `top_k` e `min_p`.
    m = MotorStandaloneMI300.__new__(MotorStandaloneMI300)
    m.torch = torch
    logits_t = torch.tensor(
        [[_bf16_u16_para_f32(int(b)) for b in ln] for ln in logits_bf16], dtype=torch.bfloat16
    )
    random.seed(42)
    torch.manual_seed(42)
    cont_fb = np.zeros(6, dtype=np.int64)
    n_fb = 8000
    for _ in range(n_fb):
        toks, _nb = m._amostrar_especulativo_t4(logits_t, drafts, temperatura, top_p, top_k=top_k, min_p=min_p)
        cont_fb[toks[0]] += 1
    tv_fb = 0.5 * float(np.sum(np.abs(cont_fb / float(n_fb) - p_alvos[0])))
    assert tv_fb <= 0.025, f"Fallback PyTorch `_amostrar_especulativo_t4` TV={tv_fb:.4f} acima do esperado"


# =================================================================================================
# 3. HARNESS DE SIMULAÇÃO CPU PARA COMPARAR 2-GRAFOS vs MEGA-GRAFO B=1 `temp > 0` (ROLLBACK + TELEMETRIA)
# =================================================================================================


class _GrafoFalso:
    """Stub de `CUDAGraph` que executa a função capturada ao receber `replay()`."""

    def __init__(self, fn_replay: Any) -> None:
        self._fn_replay = fn_replay
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1
        self._fn_replay()


class _MotorTempSimulado:
    """Ambiente CPU completo para comparar o caminho 2-grafos e o Mega-Grafo B=1 `temp > 0` com rollback GDN/PLE."""

    def __init__(
        self,
        *,
        flash_megagrafo_b1_temp: bool,
        flash_overlap_host_lote: bool = False,
        pos_inicial: int = 4096,
        contexto_max: int = 8192,
        temperatura: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        max_tokens: int = 32,
        aceitos_forcados: list[int] | None = None,
    ) -> None:
        self.eventos_gpu: list[str] = []
        self.chamadas_poda2_tags: list[str] = []
        self.chamadas_f_linear: int = 0
        self.chamadas_lm_head_logits: int = 0
        self.chamadas_leviathan_gpu: int = 0
        self.seeds_observadas: list[int] = []
        self.historico_commit_rollback: list[dict[str, Any]] = []
        self.aceitos_forcados = list(aceitos_forcados or [1, 2, 3, 4])
        self._idx_passo = 0

        # Estado recorrente simulado (GDN `S`, GDN `conv`, PLE `conv`) para provar equivalência de rollback!
        self.gdn_s_slot = torch.zeros((4,), dtype=torch.float32)
        self.gdn_conv_slot = torch.zeros((3,), dtype=torch.int32)
        self.ple_conv_slot = torch.zeros((9,), dtype=torch.int32)
        self.s_snaps_sim = torch.zeros((4, 4), dtype=torch.float32)

        m = MotorStandaloneMI300.__new__(MotorStandaloneMI300)
        m.torch = _TorchCpuFake(self)
        m.contexto_max = contexto_max
        m.colunas_qsa = contexto_max // PAGINA_QSA
        m.vagas = 1
        m.eos_ids = (248044,)
        m._usar_hipgraph_flash = True
        m._flash_hipgraph_min_b = 1
        m._flash_hipgraph_t8 = False
        m._flash_hipgraph_exigir = False
        m._flash_hipgraph_poda2 = True
        m._flash_moe_sn40_sk5 = True
        m._flash_moe_f32_lote = True
        m._usar_moe_f32_lote = True
        m._moe_f32_lote_max_l = 8
        m._flash_megagrafo_b1 = True
        m._flash_megagrafo_b1_temp = bool(flash_megagrafo_b1_temp)
        m._flash_megagrafo_lote = True
        m._flash_overlap_host_lote = bool(flash_overlap_host_lote)
        m._modo_pular_n5_hipgraph = False
        m._fechado = False
        m._em_curso_gpu = 0
        m._buckets = (1,)
        m._fila_pendentes = []
        m._buckets_t8 = ()
        m._lotes_t8 = {}
        m._passos_por_bucket = {}
        m._passos_hipgraph_por_bucket = {}
        m._passos_hipgraph_t8 = 0
        m._passos_megagrafo_b1 = 0
        m._passos_megagrafo_b1_temp = 0
        m._passos_megagrafo_lote = 0
        m._passos_overlap_host_lote = 0
        m._total_passos_mtp = 0
        m._total_tokens_aceitos_mtp = 0
        m._total_passos_lookup_t8 = 0
        m._total_tokens_aceitos_lookup_t8 = 0
        m._total_lookup_hits = 0
        m._total_prefix_hits = 0
        m._total_requisicoes = 1
        m._total_tokens_reaproveitados = 0
        m._hg_grafos_target = {}
        m._hg_grafos_draft = {}
        m._hg_grafos_megagrafo_b1 = {}
        m._megagrafo_b1_regimes_falhos = set()
        m._hg_grafos_megagrafo_b1_temp = {}
        m._megagrafo_b1_temp_regimes_falhos = set()
        m._hg_grafos_megagrafo_lote = {}
        m._megagrafo_lote_regimes_falhos = set()
        m._estado_megagrafo_b1_pendente = None
        m._estados_megagrafo_lote_pendentes = []
        m._passo_megagrafo_em_voo = None
        m._overlap_autorizado_passo = bool(flash_overlap_host_lote)
        m._lib_lookup = None
        m._lookup_compartilhado = None
        m._alocador_qsa = SimpleNamespace(
            folga_crescimento_paginas=0, paginas_usadas=0, paginas_livres=512, total_paginas=512
        )
        m._caminho_flash_decode_so = Path("/tmp/fake/flash_decode_aux.so")
        m._flash_decode_abi = FLASH_DECODE_ABI_VERSAO
        m._torre_visual = None
        m.tabela_ple = SimpleNamespace(total_bytes=0)
        m.pesos_gpu = {"lm_head.weight": torch.zeros((16, 8), dtype=torch.bfloat16)}
        m._slots = []
        m._log = lambda _msg: None

        # Constrói `_hg_bufs` mínimos compatíveis com o slab H2D contíguo real.
        max_b = 8
        n_gdn = len(CAMADAS_GDN_QWEN38)
        n_ple_ext = max_b * 10
        n_tgt_din = n_ple_ext + 27
        h_h2d_tgt_din = torch.zeros((n_tgt_din,), dtype=torch.int64)
        h_ids_ple_ext = h_h2d_tgt_din[0:n_ple_ext]
        h_tgt_i32 = h_h2d_tgt_din[n_ple_ext : n_ple_ext + 27].view(torch.int32)
        h_ids_target = h_tgt_i32[0:32]
        h_pos_por_req = h_tgt_i32[32:40]
        h_mrope_delta = h_tgt_i32[40:48]
        h_params_b1 = h_tgt_i32[48:54]

        h2d_tgt_din = torch.zeros_like(h_h2d_tgt_din)
        ids_ple_ext = h2d_tgt_din[0:n_ple_ext]
        tgt_i32 = h2d_tgt_din[n_ple_ext : n_ple_ext + 27].view(torch.int32)
        ids_target = tgt_i32[0:32]
        pos_por_req = tgt_i32[32:40]
        mrope_delta = tgt_i32[40:48]
        params_b1 = tgt_i32[48:54]

        h_h2d_dft_i32 = torch.zeros((56,), dtype=torch.int32)
        h_aceitos = h_h2d_dft_i32[0:8]
        h_ids_draft_sync = h_h2d_dft_i32[8:40]
        h_pos_draft_1 = h_h2d_dft_i32[40:48]
        h_pos_draft_2 = h_h2d_dft_i32[48:56]

        h2d_dft_i32 = torch.zeros_like(h_h2d_dft_i32)
        aceitos_por_req = h2d_dft_i32[0:8]
        ids_draft_sync = h2d_dft_i32[8:40]
        pos_draft_1 = h2d_dft_i32[40:48]
        pos_draft_2 = h2d_dft_i32[48:56]

        h_saida_mg_b1 = torch.zeros((8,), dtype=torch.int32)
        h_alvos_target = torch.zeros((32,), dtype=torch.int32)
        h_out_drafts_3 = torch.zeros((PASSOS_DRAFT_MTP, max_b), dtype=torch.int32)

        self.bufs: dict[str, Any] = {
            "x_hc": torch.zeros((32, 8), dtype=torch.bfloat16),
            "mixed_final": torch.zeros((32, 8), dtype=torch.bfloat16),
            "alvos_target": torch.zeros((32,), dtype=torch.int32),
            "lm_max_vals": torch.zeros((32, 8), dtype=torch.float32),
            "lm_logits_bf16": torch.zeros((T_PASSO_MTP, 16), dtype=torch.bfloat16),
            "lm_hist_bf16": torch.zeros((T_PASSO_MTP, 65536), dtype=torch.int32),
            "leviathan_scratch_b1": torch.zeros((8,), dtype=torch.int32),
            "out_drafts_3": torch.zeros((PASSOS_DRAFT_MTP, max_b), dtype=torch.int32),
            "saida_megagrafo_b1": torch.zeros((8,), dtype=torch.int32),
            "h_saida_megagrafo_b1": h_saida_mg_b1,
            "np_saida_megagrafo_b1": h_saida_mg_b1.numpy(),
            "h_alvos_target": h_alvos_target,
            "np_alvos_target": h_alvos_target.numpy(),
            "h_out_drafts_3": h_out_drafts_3,
            "np_out_drafts_3": h_out_drafts_3.numpy(),
            "h2d_tgt_din": h2d_tgt_din,
            "h_h2d_tgt_din": h_h2d_tgt_din,
            "h2d_tgt_ptrs": torch.zeros((1,), dtype=torch.int64),
            "h_h2d_tgt_ptrs": torch.zeros((1,), dtype=torch.int64),
            "h2d_dft_i32": h2d_dft_i32,
            "h_h2d_dft_i32": h_h2d_dft_i32,
            "ids_target": ids_target,
            "ids_ple_ext": ids_ple_ext,
            "pos_por_req": pos_por_req,
            "mrope_delta": mrope_delta,
            "params_amostragem_b1": params_b1,
            "aceitos_por_req": aceitos_por_req,
            "ids_draft_sync": ids_draft_sync,
            "pos_draft_1": pos_draft_1,
            "pos_draft_2": pos_draft_2,
            "paginas_por_req": torch.zeros((max_b, m.colunas_qsa), dtype=torch.int64),
            "h_paginas_por_req": torch.zeros((max_b, m.colunas_qsa), dtype=torch.int64),
            "h_ids_target": h_ids_target,
            "np_ids_target": h_ids_target.numpy(),
            "h_ids_ple_ext": h_ids_ple_ext,
            "np_ids_ple_ext": h_ids_ple_ext.numpy(),
            "h_pos_por_req": h_pos_por_req,
            "np_pos_por_req": h_pos_por_req.numpy(),
            "h_mrope_delta": h_mrope_delta,
            "np_mrope_delta": h_mrope_delta.numpy(),
            "h_params_amostragem_b1": h_params_b1,
            "np_params_amostragem_b1": h_params_b1.numpy().view(np.uint32),
            "h_aceitos": h_aceitos,
            "np_aceitos": h_aceitos.numpy(),
            "h_ids_draft_sync": h_ids_draft_sync,
            "np_ids_draft_sync": h_ids_draft_sync.numpy(),
            "h_pos_draft_1": h_pos_draft_1,
            "np_pos_draft_1": h_pos_draft_1.numpy(),
            "h_pos_draft_2": h_pos_draft_2,
            "np_pos_draft_2": h_pos_draft_2.numpy(),
            "ple_conv_base_ptrs": np.zeros((max_b,), dtype=np.uint64),
            "gdn_conv_base_ptrs": np.zeros((n_gdn, max_b), dtype=np.uint64),
            "gdn_s_base_ptrs": np.zeros((n_gdn, max_b), dtype=np.uint64),
            "np_ple_conv_ptrs": np.zeros((max_b,), dtype=np.uint64),
            "np_gdn_conv_ptrs": np.zeros((n_gdn, max_b), dtype=np.uint64),
            "np_gdn_s_ptrs": np.zeros((n_gdn, max_b), dtype=np.uint64),
            "bt_cache_faixas_hg": [(0, 1)] + [(-1, -1)] * (max_b - 1),
            "bt_n_pags_hg": [m.colunas_qsa] + [0] * (max_b - 1),
            "ptrs_slots_cache_hg": [0] + [-1] * (max_b - 1),
            "slots_ativos": [0] * max_b,
        }
        m._hg_bufs = self.bufs
        m._lib_flash_decode = SimpleNamespace(
            mk_fn_verificar_greedy_preparar_draft_b1=self._stub_ok,
            mk_fn_empacotar_saida_megagrafo_b1=self._stub_ok,
            mk_fn_lm_head_logits_bf16=self._stub_ok,
            mk_fn_amostrar_leviathan_preparar_draft_b1=self._stub_ok,
        )

        # Instala grafos simulados para target, draft, megagrafo greedy e megagrafo temp > 0!
        for el in (0, 1):
            m._hg_grafos_target[(1, T_PASSO_MTP, el)] = _GrafoFalso(lambda e=el: self._rodar_target(com_poda2=True))
            m._hg_grafos_draft[(1, T_PASSO_MTP, el)] = _GrafoFalso(lambda e=el: self._rodar_draft())
            for el_d in (0, 1):
                m._hg_grafos_megagrafo_b1[(el, el_d)] = _GrafoFalso(
                    lambda: self._rodar_megagrafo_greedy()
                )
                m._hg_grafos_megagrafo_b1_temp[(el, el_d)] = _GrafoFalso(
                    lambda: self._rodar_megagrafo_temp()
                )

        # Substitui apenas helpers de amostragem/lookup/emissão por versões determinísticas controladas.
        m._consolidar_slot_para_hipgraph = lambda _st: None
        m._materializar_estado_b1_se_pendente = lambda *a, **kw: False
        m._lookup_adicionar = lambda *a, **kw: None
        m._acumular_lookup_compartilhado_trabalho = lambda *a, **kw: None
        m._selecionar_drafts_com_lookup = lambda _st, _tok, dfts: list(dfts)
        m._amostrar_especulativo_t4 = self._amostrar_2grafos_deterministico

        # Cria slot e trabalho.
        st = EstadoSlotMI300(slot_id=0)
        st.paginas = list(range(m.colunas_qsa))
        st.bt_cpu = torch.arange(m.colunas_qsa, dtype=torch.int64)
        st.bt_versao = 1
        st.tokens_em_cache = [100 + i for i in range(pos_inicial)]
        st.gdn_write_pos = 0
        st.num_accepted_prev = 1
        st.draft_pendente_h = []
        m._slots = [st]

        class _DecodFalso:
            _parar: list[str] = []

            def __init__(self) -> None:
                self.emitidos: list[int] = []

            def adicionar_lote_sem_parada(self, toks: list[int]) -> tuple[str, int]:
                self.emitidos.extend(toks)
                return ",".join(str(x) for x in toks), len(toks)

            def adicionar(self, tok: int) -> tuple[str, bool]:
                self.emitidos.append(tok)
                return str(tok), False

        self.decod = _DecodFalso()
        self.trab = _TrabalhoDecodificacao(
            id_req="req_temp_b1",
            prompt_ids=list(st.tokens_em_cache),
            max_tokens=max_tokens,
            temperatura=temperatura,
            top_p=top_p,
            parar=[],
            parar_em_eos=True,
            resetar_sempre=False,
            fila_saida=queue.Queue(),
            cancelado=threading.Event(),
            estado=st,
            tok_atual=50,
            drafts=[51, 52, 53],
            pos_atual=pos_inicial,
            decod=self.decod,
            permitir_t8=False,
            top_k=top_k,
            min_p=min_p,
        )
        self.motor = m

    def _stub_ok(self, *args: Any) -> int:
        return 0

    def _passo_resultados_esperados(self) -> tuple[list[int], int]:
        """Retorna `(alvos_4, aceitos)` determinísticos para o passo atual (`idx_passo`)."""
        ac = self.aceitos_forcados[self._idx_passo % len(self.aceitos_forcados)]
        self._idx_passo += 1
        ids_t = self.bufs["ids_target"][:4].tolist()
        # Drafts aceitos reproduzem `ids_target[1..nb]`; token de rejeição/bônus é determinístico a partir da âncora!
        alvos = []
        for k in range(4):
            if k < ac - 1:
                alvos.append(int(ids_t[k + 1]))
            else:
                alvos.append(int(700 + (self._idx_passo * 10 + k) % 1000))
        return alvos, ac

    def _rodar_target(self, *, com_poda2: bool) -> None:
        self.eventos_gpu.append("target")
        # Simula avanço dos 4 snapshots GDN S no target (para testar rollback exato!)
        ids_t = self.bufs["ids_target"][:4].tolist()
        base = self.gdn_s_slot.clone()
        for k in range(4):
            base = base + float(ids_t[k]) * (k + 1)
            self.s_snaps_sim[k].copy_(base)
        self.gdn_s_slot.copy_(base)
        if com_poda2:
            self.chamadas_poda2_tags.append("target")
            self.bufs["alvos_target"][:4] = torch.tensor([ids_t[1], ids_t[2], ids_t[3], 999], dtype=torch.int32)

    def _rodar_draft(self) -> None:
        self.eventos_gpu.append("draft")
        ac = int(self.bufs["aceitos_por_req"][0].item())
        ids_ds = self.bufs["ids_draft_sync"][:4].tolist()
        p1 = int(self.bufs["pos_draft_1"][0].item())
        p2 = int(self.bufs["pos_draft_2"][0].item())
        # Commit/rollback exato de GDN S + conv_state + ple_conv_state!
        self.gdn_s_slot.copy_(self.s_snaps_sim[ac - 1])
        ids_t = self.bufs["ids_target"][:4].tolist()
        hist_gdn = self.gdn_conv_slot.tolist() + ids_t[:ac]
        self.gdn_conv_slot.copy_(torch.tensor(hist_gdn[-3:], dtype=torch.int32))
        hist_ple = self.ple_conv_slot.tolist() + ids_t[:ac]
        self.ple_conv_slot.copy_(torch.tensor(hist_ple[-9:], dtype=torch.int32))
        self.historico_commit_rollback.append(
            {"aceitos": ac, "ids_draft_sync": ids_ds, "pos_draft_1": p1, "pos_draft_2": p2}
        )
        # Gera 3 próximos drafts determinísticos a partir do estado `ids_draft_sync` e `p1/p2`.
        self.chamadas_poda2_tags.extend(["d1", "d2", "d3"])
        base_d = (ids_ds[ac - 1] + p1 + p2) % 500 + 200
        self.bufs["out_drafts_3"][0, 0] = base_d
        self.bufs["out_drafts_3"][1, 0] = base_d + 1
        self.bufs["out_drafts_3"][2, 0] = base_d + 2

    def _rodar_megagrafo_greedy(self) -> None:
        self._rodar_target(com_poda2=True)
        alvos = self.bufs["alvos_target"][:4].tolist()
        self.bufs["aceitos_por_req"][0] = 4
        self.bufs["ids_draft_sync"][:4] = torch.tensor(alvos, dtype=torch.int32)
        pos = int(self.bufs["pos_por_req"][0].item())
        self.bufs["pos_draft_1"][0] = min(self.motor.contexto_max - 1, pos + 4)
        self.bufs["pos_draft_2"][0] = min(self.motor.contexto_max - 1, pos + 5)
        self._rodar_draft()
        self.bufs["saida_megagrafo_b1"][:4] = torch.tensor(alvos, dtype=torch.int32)
        self.bufs["saida_megagrafo_b1"][4] = 4
        self.bufs["saida_megagrafo_b1"][5] = self.bufs["out_drafts_3"][0, 0]
        self.bufs["saida_megagrafo_b1"][6] = self.bufs["out_drafts_3"][1, 0]
        self.bufs["saida_megagrafo_b1"][7] = self.bufs["out_drafts_3"][2, 0]

    def _rodar_megagrafo_temp(self) -> None:
        self._rodar_target(com_poda2=False)
        self.chamadas_lm_head_logits += 1
        self.chamadas_leviathan_gpu += 1
        par_u32 = self.bufs["params_amostragem_b1"].numpy().view(np.uint32)
        seed64 = int(par_u32[4]) | (int(par_u32[5]) << 32)
        self.seeds_observadas.append(seed64)
        alvos, ac = self._passo_resultados_esperados()
        t_ult = alvos[ac - 1]
        ids_ds = [alvos[k] if k < ac else t_ult for k in range(4)]
        pos = int(self.bufs["pos_por_req"][0].item())
        self.bufs["alvos_target"][:4] = torch.tensor(alvos, dtype=torch.int32)
        self.bufs["aceitos_por_req"][0] = ac
        self.bufs["ids_draft_sync"][:4] = torch.tensor(ids_ds, dtype=torch.int32)
        self.bufs["pos_draft_1"][0] = min(self.motor.contexto_max - 1, pos + ac)
        self.bufs["pos_draft_2"][0] = min(self.motor.contexto_max - 1, pos + ac + 1)
        self._rodar_draft()
        self.bufs["saida_megagrafo_b1"][:4] = torch.tensor(alvos, dtype=torch.int32)
        self.bufs["saida_megagrafo_b1"][4] = ac
        self.bufs["saida_megagrafo_b1"][5] = self.bufs["out_drafts_3"][0, 0]
        self.bufs["saida_megagrafo_b1"][6] = self.bufs["out_drafts_3"][1, 0]
        self.bufs["saida_megagrafo_b1"][7] = self.bufs["out_drafts_3"][2, 0]

    def _amostrar_2grafos_deterministico(
        self,
        _logits_4: Any,
        _drafts: list[int],
        _temperatura: float,
        _top_p: float = 0.95,
        *,
        top_k: int = 0,
        min_p: float = 0.0,
    ) -> tuple[list[int], int]:
        alvos, ac = self._passo_resultados_esperados()
        return alvos[:ac], ac - 1


class _TorchCpuFake:
    """Wrapper leve em torno de `torch` real que intercepta `cuda.synchronize` e conta `F.linear`."""

    def __init__(self, sim: _MotorTempSimulado) -> None:
        self._sim = sim
        self.cuda = SimpleNamespace(synchronize=lambda: None)
        self.nn = SimpleNamespace(functional=SimpleNamespace(linear=self._linear_rastreado))

    def _linear_rastreado(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        self._sim.chamadas_f_linear += 1
        return torch.nn.functional.linear(x, w)

    def __getattr__(self, nome: str) -> Any:
        return getattr(torch, nome)


# =================================================================================================
# 4. EQUIVALÊNCIA EXATA DE ROLLBACK, OVERLAP HOST-GPU E TELEMETRIA `/api/estado`
# =================================================================================================


def test_equivalencia_rollback_e_estados_2grafos_vs_megagrafo_temp() -> None:
    """Valida em CPU (sobre mocks dos grafos) a equivalência de orquestração/rollback/draft_sync no runtime Python
    para `aceitos in (1,2,3,4)`; a execução real dos kernels de commit/rollback em GPU é validada na MI300X."""
    seq_aceitos = [1, 2, 3, 4, 2, 1]
    sim_2g = _MotorTempSimulado(
        flash_megagrafo_b1_temp=False,
        flash_overlap_host_lote=False,
        aceitos_forcados=seq_aceitos,
    )
    sim_mg = _MotorTempSimulado(
        flash_megagrafo_b1_temp=True,
        flash_overlap_host_lote=False,
        aceitos_forcados=seq_aceitos,
    )
    sim_ov = _MotorTempSimulado(
        flash_megagrafo_b1_temp=True,
        flash_overlap_host_lote=True,
        aceitos_forcados=seq_aceitos,
    )

    for _ in range(len(seq_aceitos)):
        sim_2g.motor._executar_passo_lote_hipgraph_flash([sim_2g.trab], 1, t_passo=T_PASSO_MTP)
        sim_mg.motor._executar_passo_lote_hipgraph_flash([sim_mg.trab], 1, t_passo=T_PASSO_MTP)
        sim_ov.motor._executar_passo_lote_hipgraph_flash([sim_ov.trab], 1, t_passo=T_PASSO_MTP)

    # Drena o último passo em voo do overlap para igualar a contagem exata de passos consumidos.
    if sim_ov.motor._passo_megagrafo_em_voo is not None:
        # Antes de drenar, comparamos exatamente os 6 passos já executados:
        # no overlap, o 6º passo disparou o 7º em voo -> fazemos 1 passo extra no 2g/mg para 7 passos idênticos!
        assert sim_ov.motor._passo_megagrafo_em_voo["modo"] == "b1_temp"
        sim_ov.motor._drenar_passo_megagrafo_em_voo_se_ativo()
        sim_2g.motor._executar_passo_lote_hipgraph_flash([sim_2g.trab], 1, t_passo=T_PASSO_MTP)
        sim_mg.motor._executar_passo_lote_hipgraph_flash([sim_mg.trab], 1, t_passo=T_PASSO_MTP)

    for nome, cand in (("megagrafo_temp", sim_mg), ("megagrafo_temp_overlap", sim_ov)):
        assert cand.historico_commit_rollback == sim_2g.historico_commit_rollback, (
            f"[{nome}] Divergência em commit/rollback/draft_sync/pos_draft!"
        )
        assert torch.equal(cand.gdn_s_slot, sim_2g.gdn_s_slot), f"[{nome}] Estado GDN S divergiu após rollback!"
        assert torch.equal(cand.gdn_conv_slot, sim_2g.gdn_conv_slot), f"[{nome}] GDN conv_state divergiu!"
        assert torch.equal(cand.ple_conv_slot, sim_2g.ple_conv_slot), f"[{nome}] PLE conv_state divergiu!"
        assert cand.trab.pos_atual == sim_2g.trab.pos_atual
        assert cand.trab.tok_atual == sim_2g.trab.tok_atual
        assert cand.trab.gerados == sim_2g.trab.gerados
        assert cand.trab.drafts == sim_2g.trab.drafts
        assert cand.trab.estado.tokens_em_cache == sim_2g.trab.estado.tokens_em_cache
        assert cand.trab.estado.gdn_write_pos == 0
        assert cand.trab.estado.num_accepted_prev == 1

    # Confirma eliminação de `poda2` no target e de `F.linear` eager no Mega-Grafo `temp > 0`!
    assert sim_2g.chamadas_f_linear == 7
    assert sim_2g.chamadas_poda2_tags.count("target") == 7
    assert sim_mg.chamadas_f_linear == 0
    assert sim_mg.chamadas_poda2_tags.count("target") == 0
    assert sim_mg.chamadas_lm_head_logits == 7
    assert sim_mg.chamadas_leviathan_gpu == 7
    assert sim_ov.chamadas_f_linear == 0
    assert sim_ov.chamadas_poda2_tags.count("target") == 0
    assert sim_ov.chamadas_leviathan_gpu == 7

    # Confirma que cada passo em overlap recebeu uma semente RNG 64-bit fresca distinta!
    assert len(set(sim_ov.seeds_observadas)) == len(sim_ov.seeds_observadas)


def test_telemetria_estado_e_roteamento_greedy_vs_temp_e_fronteira_2048() -> None:
    """Valida contadores `/api/estado` (`passos_megagrafo_b1`, `passos_megagrafo_b1_temp`) e recuo na fronteira 2048."""
    # 1. Caso `temp > 0`: ambos `passos_megagrafo_b1` e `passos_megagrafo_b1_temp` sobem!
    sim_temp = _MotorTempSimulado(
        flash_megagrafo_b1_temp=True,
        flash_overlap_host_lote=True,
        temperatura=0.7,
        top_p=0.95,
        top_k=40,
        min_p=0.05,
    )
    sim_temp.motor._executar_passo_lote_hipgraph_flash([sim_temp.trab], 1, t_passo=T_PASSO_MTP)
    sim_temp.motor._drenar_passo_megagrafo_em_voo_se_ativo()
    est_temp = sim_temp.motor._metricas_cache_radix()["hipgraph_occ4"]
    assert est_temp["megagrafo_b1_habilitado"] is True
    assert est_temp["megagrafo_b1_temp_habilitado"] is True
    assert est_temp["grafos_megagrafo_b1_temp"] == 4
    assert est_temp["passos_megagrafo_b1"] == 2
    assert est_temp["passos_megagrafo_b1_temp"] == 2
    assert est_temp["passos_overlap_host_lote"] == 1

    # 2. Caso greedy (`temperatura == 0.0`): `passos_megagrafo_b1` sobe, `passos_megagrafo_b1_temp == 0`!
    sim_g = _MotorTempSimulado(
        flash_megagrafo_b1_temp=True,
        flash_overlap_host_lote=False,
        temperatura=0.0,
        top_p=0.95,
    )
    sim_g.motor._executar_passo_lote_hipgraph_flash([sim_g.trab], 1, t_passo=T_PASSO_MTP)
    est_g = sim_g.motor._metricas_cache_radix()["hipgraph_occ4"]
    assert est_g["passos_megagrafo_b1"] == 1
    assert est_g["passos_megagrafo_b1_temp"] == 0
    assert sim_g.chamadas_leviathan_gpu == 0

    # 3. Caso `temperatura > 0` mas `top_p == 0.0` (matematicamente greedy): usa Mega-Grafo greedy!
    sim_tp0 = _MotorTempSimulado(
        flash_megagrafo_b1_temp=True,
        flash_overlap_host_lote=False,
        temperatura=0.8,
        top_p=0.0,
    )
    sim_tp0.motor._executar_passo_lote_hipgraph_flash([sim_tp0.trab], 1, t_passo=T_PASSO_MTP)
    est_tp0 = sim_tp0.motor._metricas_cache_radix()["hipgraph_occ4"]
    assert est_tp0["passos_megagrafo_b1"] == 1
    assert est_tp0["passos_megagrafo_b1_temp"] == 0

    # 4. Fronteira `pos ≈ 2048` (`eh_longo_draft_min != eh_longo_draft_max`): recua limpo para 2 grafos!
    sim_front = _MotorTempSimulado(
        flash_megagrafo_b1_temp=True,
        flash_overlap_host_lote=False,
        pos_inicial=LIMIAR_QSA_FLASH_CAUSAL - 3,  # pos_d2_min+1 = 2048 (<=2048), pos_d2_max+1 = 2051 (>2048)
        temperatura=0.8,
        top_p=0.95,
    )
    sim_front.motor._executar_passo_lote_hipgraph_flash([sim_front.trab], 1, t_passo=T_PASSO_MTP)
    est_front = sim_front.motor._metricas_cache_radix()["hipgraph_occ4"]
    assert est_front["passos_megagrafo_b1"] == 0
    assert est_front["passos_megagrafo_b1_temp"] == 0
    assert sim_front.chamadas_f_linear == 1


def test_ordem_despacho_corpo_megagrafo_b1_temp_e_fallback_captura() -> None:
    """Verifica a ordem exata de chamadas no `_corpo_megagrafo_b1_temp_hipgraph_flash` e fallback isolado de captura."""
    sim = _MotorTempSimulado(flash_megagrafo_b1_temp=True, flash_overlap_host_lote=False)
    m = sim.motor
    ordem: list[str] = []

    def _fake_target(B: int, T: int, eh_longo: int, bufs: dict[str, Any], stream: int, *, com_argmax: bool = True) -> None:
        assert B == 1 and T == T_PASSO_MTP and com_argmax is False
        ordem.append(f"target(el={eh_longo},argmax={com_argmax})")

    def _fake_draft(B: int, T: int, eh_longo: int, bufs: dict[str, Any], stream: int) -> None:
        assert B == 1 and T == T_PASSO_MTP
        ordem.append(f"draft(el={eh_longo})")

    def _fake_lm_logits(*args: Any) -> int:
        assert len(args) == 7
        assert args[4] == T_PASSO_MTP and args[5] == VOCAB_QWEN38
        ordem.append("lm_head_logits_bf16")
        return 0

    def _fake_leviathan(*args: Any) -> int:
        assert len(args) == 15
        assert args[12] == VOCAB_QWEN38 and args[13] == m.contexto_max
        ordem.append("amostrar_leviathan_preparar_draft_b1")
        return 0

    def _fake_empacotar(*args: Any) -> int:
        assert len(args) == 6
        ordem.append("empacotar_saida_megagrafo_b1")
        return 0

    m._corpo_target_hipgraph_flash = _fake_target
    m._corpo_draft_hipgraph_flash = _fake_draft
    m._lib_flash_decode = SimpleNamespace(
        mk_fn_lm_head_logits_bf16=_fake_lm_logits,
        mk_fn_amostrar_leviathan_preparar_draft_b1=_fake_leviathan,
        mk_fn_empacotar_saida_megagrafo_b1=_fake_empacotar,
    )
    m._corpo_megagrafo_b1_temp_hipgraph_flash(1, 1, sim.bufs, 0x1234)
    assert ordem == [
        "target(el=1,argmax=False)",
        "lm_head_logits_bf16",
        "amostrar_leviathan_preparar_draft_b1",
        "draft(el=1)",
        "empacotar_saida_megagrafo_b1",
    ]

    # Fallback isolado de captura com `FLASH_HIPGRAPH_EXIGIR=0`: falha num regime não derruba os demais!
    m._hg_grafos_megagrafo_b1_temp.clear()
    m._megagrafo_b1_temp_regimes_falhos.clear()
    m._hg_stream = SimpleNamespace(cuda_stream=0, synchronize=lambda: None)
    m._salvar_estados_recorrentes_slots = lambda _slots: {}
    m._restaurar_estados_recorrentes_slots = lambda _bkp: None

    def _falhar_captura(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("captura sintetica bloqueada")

    m._corpo_megagrafo_b1_temp_hipgraph_flash = _falhar_captura
    m.torch.cuda.stream = lambda _s: SimpleNamespace(__enter__=lambda self: None, __exit__=lambda self, *a: False)
    ok = m._executar_megagrafo_b1_temp_hipgraph_flash(1, 1)
    assert ok is False
    assert (1, 1) in m._megagrafo_b1_temp_regimes_falhos
    assert (0, 0) not in m._megagrafo_b1_temp_regimes_falhos


def test_fail_loud_nan_e_pos_inf_megagrafo_temp_d_r32_1() -> None:
    """Valida aborto fail-loud D-R32-1 para `NaN`, `+Inf` e distribuição degenerada no Mega-Grafo `temp > 0` e no fallback (A8/A11)."""
    params = _empacotar_params_amostragem_b1(0.8, 0.95, 0, 0.0, seed64=999)
    base_ok = np.array([_f32_para_bf16_u16(v) for v in (2.0, 1.0, 0.5, -0.5, -1.0, -2.0, -3.0, -4.0)], dtype=np.uint16)

    # 1. Um único NaN na linha 0 -> sentinela `-1`, `aceitos = 0`, `ids_draft_sync` in-bounds `[0,0,0,0]`.
    mat_nan = np.tile(base_ok, (4, 1))
    mat_nan[0, 3] = np.uint16(0x7FC0)
    alvos_nan, acc_nan, sync_nan, _, _ = _executar_kernel_leviathan_b1_cpu(mat_nan, [1, 0, 0, 0], 10, params, 4096)
    assert alvos_nan[0] == -1 and acc_nan == 0 and sync_nan == [0, 0, 0, 0]

    # 2. Linha inteira NaN -> sentinela `-1`, `aceitos = 0` (nunca emite token 0 nem aceita dk==0!).
    mat_all_nan = np.tile(base_ok, (4, 1))
    mat_all_nan[0, :] = np.uint16(0x7FC0)
    alvos_an, acc_an, _, _, _ = _executar_kernel_leviathan_b1_cpu(mat_all_nan, [1, 0, 0, 0], 10, params, 4096)
    assert alvos_an[0] == -1 and acc_an == 0

    # 3. Um único +Inf (`0x7F80`) -> sentinela `-1`, `aceitos = 0` (paridade com aborto de `torch.softmax`/`multinomial`).
    mat_pinf = np.tile(base_ok, (4, 1))
    mat_pinf[1, 2] = np.uint16(0x7F80)
    alvos_pi, acc_pi, _, _, _ = _executar_kernel_leviathan_b1_cpu(mat_pinf, [1, 0, 0, 0], 10, params, 4096)
    assert alvos_pi[1] == -1 and acc_pi == 0

    # 4. Linha inteira -Inf (`0xFF80`) -> distribuição degenerada (`w_tot == 0`) -> sentinela `-1`, `aceitos = 0`.
    mat_ninf = np.tile(base_ok, (4, 1))
    mat_ninf[0, :] = np.uint16(0xFF80)
    alvos_ni, acc_ni, _, _, _ = _executar_kernel_leviathan_b1_cpu(mat_ninf, [1, 0, 0, 0], 10, params, 4096)
    assert alvos_ni[0] == -1 and acc_ni == 0

    # 5. Consumo no runtime (`_consumir_pacote_mg_b1_e_overlap(..., eh_temp=True)`) levanta `RuntimeError` sem mutar estado!
    sim = _MotorTempSimulado(flash_megagrafo_b1_temp=True, flash_overlap_host_lote=False)
    pos_antes = sim.trab.pos_atual
    ger_antes = list(sim.trab.gerados)
    for pac_ruim in ([-1, 2, 3, 4, 0, 0, 0, 0], [5, -1, 3, 4, 0, 0, 0, 0], [5, 2, 3, 4, 0, 0, 0, 0]):
        sim.bufs["np_saida_megagrafo_b1"][:] = np.array(pac_ruim, dtype=np.int32)
        with pytest.raises(RuntimeError, match="logit não-finito"):
            sim.motor._consumir_pacote_mg_b1_e_overlap(
                [sim.trab],
                [[0, 0, 0]],
                0,
                0,
                permitir_overlap=False,
                consumir_padrao=True,
                eh_temp=True,
            )
    assert sim.trab.pos_atual == pos_antes
    assert sim.trab.gerados == ger_antes

    # 6. Fallback `_amostrar_especulativo_t4` também falha alto em NaN e +Inf (paridade 100% D-R32-1).
    m_fb = object.__new__(MotorStandaloneMI300)
    m_fb.torch = torch
    for bad_val in (float("nan"), float("inf")):
        logits_bad = torch.tensor([[2.0, bad_val, 0.5, -1.0]] * 4, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError):
            m_fb._amostrar_especulativo_t4(logits_bad, [0, 0, 0], 0.8, 0.95, top_k=2, min_p=0.0)


def test_paridade_empate_bf16_fronteira_top_k_fallback_t4() -> None:
    """Valida que `_amostrar_especulativo_t4` desempata empates BF16 exatos na fronteira de `top_k`
    estritamente por menor índice `v`, igualando 100% o kernel GPU `mk_fn_amostrar_leviathan_preparar_draft_b1` (A13)."""
    m_fb = object.__new__(MotorStandaloneMI300)
    m_fb.torch = torch
    # Tokens 1, 2, 3, 4 têm logit BF16 idêntico `1.5`; com `top_k=3`, apenas `{0, 1, 2}` entram no suporte!
    # Para estressar a ordem interna do topk, colocamos também outro caso onde `torch.topk` poderia permutar empates.
    linha = torch.tensor([2.5, 1.5, 1.5, 1.5, 1.5, 0.5, 0.0, -1.0], dtype=torch.bfloat16)
    logits_4 = linha.unsqueeze(0).repeat(4, 1)

    random.seed(2026)
    emitidos_d4: set[int] = set()
    aceitos_d4 = 0
    for _ in range(400):
        toks, nb = m_fb._amostrar_especulativo_t4(logits_4, [4, 4, 4], 0.8, 1.0, top_k=3, min_p=0.0)
        emitidos_d4.add(toks[0])
        if nb > 0:
            aceitos_d4 += 1

    # Draft `d0 = 4` está empatado em 1.5 mas FORA dos 3 menores índices `{0, 1, 2}` -> p(4) == 0 exato!
    assert aceitos_d4 == 0, f"Draft excluído (v=4) não pode ser aceito com top_k=3, aceitos={aceitos_d4}"
    assert emitidos_d4.issubset({0, 1, 2}), f"Fallback emitiu token empatado fora de {{0,1,2}}: {emitidos_d4}"
    assert {0, 1, 2}.issubset(emitidos_d4), f"Suporte {{0,1,2}} incompleto em 400 amostras: {emitidos_d4}"

    # Também valida que com `d0 = 2` (dentro de `{0, 1, 2}`), `d0 = 2` É aceito com probabilidade > 0.
    aceitos_d2 = 0
    for _ in range(400):
        _, nb = m_fb._amostrar_especulativo_t4(logits_4, [2, 2, 2], 0.8, 1.0, top_k=3, min_p=0.0)
        if nb > 0:
            aceitos_d2 += 1
    assert aceitos_d2 > 20, f"Draft incluído (v=2) deveria ser aceito com prob > 0, aceitos={aceitos_d2}"


def test_espelho_cpu_residuo_exato_top_k_ge_v_e_fail_loud_l3() -> None:
    """Valida alinhamento CPU-GPU do espelho B=1: `top_k >= V`, soma residual exata e fail-loud em `l=3` sem `dk` (A5)."""
    V = 8
    logits_ok = np.array([[_f32_para_bf16_u16(x) for x in [2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0]]] * 4, dtype=np.uint16)

    # `top_k >= V` (passado cru em `params_u32[3]`) sanitizado para 0 sem erro, idêntico à GPU.
    p_tk_v = (
        struct.unpack("<I", struct.pack("<f", 1.0 / 0.8))[0],
        struct.unpack("<I", struct.pack("<f", 0.95))[0],
        struct.unpack("<I", struct.pack("<f", 0.0))[0],
        V + 10,
        12345,
        0,
    )
    alvos, aceitos, _, _, _ = _executar_kernel_leviathan_b1_cpu(logits_ok, [0, 0, 1, 2], 10, p_tk_v, 1024)
    assert 1 <= aceitos <= 4 and all(0 <= t < V for t in alvos)

    # Linha `l=3` (`dk=-1`) com todos `-Inf` -> massa residual nula sem `dk` válido -> fail-loud `-1 / aceitos=0` (nunca 0!).
    logits_l3_vazio = logits_ok.copy()
    logits_l3_vazio[3, :] = 0xFF80  # -Inf BF16 em todos os tokens da linha l=3
    alvos_f, aceitos_f, ids_ds_f, _, _ = _executar_kernel_leviathan_b1_cpu(
        logits_l3_vazio, [0, 0, 1, 2], 10, p_tk_v, 1024
    )
    assert alvos_f[3] == -1
    assert aceitos_f == 0
    assert ids_ds_f == [0, 0, 0, 0]

    # A6: parâmetros corrompidos (`inv_temp`, `top_p`, `min_p`) empacotados manualmente -> fail-loud (`aceitos=0`, `alvos=-1`).
    inv_ok = struct.unpack("<I", struct.pack("<f", 1.25))[0]
    tp_ok = struct.unpack("<I", struct.pack("<f", 0.9))[0]
    mp_ok = struct.unpack("<I", struct.pack("<f", 0.05))[0]
    casos_params_ruins = [
        (struct.unpack("<I", struct.pack("<f", 0.0))[0], tp_ok, mp_ok),
        (struct.unpack("<I", struct.pack("<f", float("nan")))[0], tp_ok, mp_ok),
        (inv_ok, struct.unpack("<I", struct.pack("<f", 0.0))[0], mp_ok),
        (inv_ok, struct.unpack("<I", struct.pack("<f", float("nan")))[0], mp_ok),
        (inv_ok, struct.unpack("<I", struct.pack("<f", 1.05))[0], mp_ok),
        (inv_ok, tp_ok, struct.unpack("<I", struct.pack("<f", 1.0))[0]),
        (inv_ok, tp_ok, struct.unpack("<I", struct.pack("<f", -0.05))[0]),
        (inv_ok, tp_ok, struct.unpack("<I", struct.pack("<f", float("nan")))[0]),
    ]
    for p0, p1, p2 in casos_params_ruins:
        alvos_b, aceitos_b, ids_ds_b, _, _ = _executar_kernel_leviathan_b1_cpu(
            logits_ok, [0, 0, 1, 2], 10, (p0, p1, p2, 0, 123, 0), 1024
        )
        assert aceitos_b == 0
        assert alvos_b == [-1, -1, -1, -1]
        assert ids_ds_b == [0, 0, 0, 0]




