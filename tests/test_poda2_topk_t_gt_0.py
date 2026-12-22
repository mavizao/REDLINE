"""Suíte completa de provas matemáticas CPU (NumPy/PyTorch) e silício MI300X (`ctypes` HIP) para a Frente 2:
`CABECA-PODA` Top-K Exata `0-ULP` em `T > 0` (`1 <= top_k <= 64` + `greedy` + `presence_penalty` fundida).

Cobre integralmente:
1. Prova de `0` falsos cortes em `520+` cenários aleatórios e adversariais (incluindo todos os Top-64 concentrados em
   1 único tile de 16 colunas / 1 única wave de 64 colunas, empates BF16 exatos na fronteira `K in {1, 20, 64}`,
   `presence_penalty in {-2.0, -0.5, 0.0, 0.3, 0.5, 1.5, 2.0}`, deduplicação 1x entre histórico e bloco especulativo,
   fallback exato `manter_tudo` em `K == 0` / `K > 64` / `||h|| > 2^60` e fail-loud `D-R32-1` em `NaN`/`+Inf`);
2. Prova de paridade `0-ULP` bit-exata (`100%` mesmos tokens aceitos, mesmo `aceitos` e mesmo token bônus) no
   amostrador especulativo Leviathan (`top_k <= 64, min_p, top_p`, lotes mistos `greedy + T > 0 + dummy`) e na
   distribuição marginal de verificação em bloco estilo DFlash2, comparando `logits_esparsos_poda2_topk_pp_np` contra
   `logits_completos_bf16 + presence_penalty`;
3. Testes em GPU real MI300X (`gfx942`) carregando `qwen4_decode.so` e `flash_decode.so` via `ctypes` (incluindo
   captura/replay em `torch.cuda.CUDAGraph`) e validando `mk_q4_lm_head_poda2_topk_logits_bf16` e
   `mk_fn_lm_head_poda2_topk_logits_bf16` + Leviathan GPU com paridade `0-ULP`.

@package redline.tests
@llmdoc Testes CPU + GPU MI300X da CABECA-PODA Top-K Exata `0-ULP` com `presence_penalty` fundida.
"""

from __future__ import annotations

import ctypes
import math
import os
import struct
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from redline.engine.poda2_lm_head import (
    TILE,
    corte_topk_pp,
    corte_topk_pp_np,
    gerar_poda2_np,
    logits_bf16_arvore_wave64_np,
    logits_esparsos_poda2_topk_pp_np,
    rne_bf16_chave,
    rne_bf16_chave_np,
    rne_bf16_f32_np,
    rne_bf16_u16_np,
)

try:
    import torch as _torch_mod
except Exception:  # pragma: no cover
    _torch_mod = None


RAIZ_REPO = Path(__file__).resolve().parents[1]


def _tem_gpu_hip() -> bool:
    """Verifica se há GPU ROCm/CUDA ativa disponível no ambiente atual.

    @return `True` se `torch` estiver instalado e `torch.cuda.is_available()` for verdadeiro; `False` caso contrário.
    @llmdoc Usado nos marcadores `skipif` dos testes de silício MI300X sem quebrar execuções somente-CPU.
    """
    return bool(_torch_mod is not None and _torch_mod.cuda.is_available())


def _localizar_so_com_simbolo(variavel_env: str, nomes_arquivo: tuple[str, ...], simbolo: str) -> Path | None:
    """Procura uma biblioteca compartilhada `.so` contendo o símbolo `extern "C"` solicitado.

    @param variavel_env Nome da variável de ambiente prioritária (ex.: `'QWEN4_DECODE_SO'`).
    @param nomes_arquivo Tupla de nomes de arquivo candidatos (ex.: `('qwen4_decode.so', 'qwen4_decode_aux.so')`).
    @param simbolo Nome exato da função C exportada exigida.
    @return `Path` resolvido da `.so` compatível ou `None` se ausente/ainda não recompilada.
    @llmdoc Varre caminhos canônicos do repositório e `/shared-docker/megakernel/build` sem invocar subprocessos.
    """
    pastas_base = (
        RAIZ_REPO / "build" / "gfx942",
        RAIZ_REPO / "native" / "gfx942",
        RAIZ_REPO / "kernels" / "gfx942",
        RAIZ_REPO / "build",
    )
    candidatos: list[Path] = []
    caminho_env = os.environ.get(variavel_env, "").strip()
    if caminho_env:
        candidatos.append(Path(caminho_env))
    for pasta in pastas_base:
        for nome in nomes_arquivo:
            candidatos.append(pasta / nome)

    vistos: set[str] = set()
    for cand in candidatos:
        chave = str(cand)
        if chave in vistos or not cand.is_file():
            continue
        vistos.add(chave)
        try:
            lib = ctypes.CDLL(str(cand))
        except OSError:
            continue
        if hasattr(lib, simbolo):
            return cand
    return None


def _aplicar_presence_penalty_denso_ref_np(
    logits_u16: np.ndarray,
    pp_por_req: np.ndarray,
    *,
    t_passo: int,
    slot_ids: np.ndarray | None = None,
    n_slots: int = 8,
    tokens_vistos_por_req: list[set[int]] | None = None,
    ids_spec_por_req: np.ndarray | None = None,
    usar_ancora_zero: bool = False,
) -> np.ndarray:
    """Aplica `presence_penalty` BF16 RNE dedup 1x sobre a matriz completa `logits_u16 [B * T_passo, V]`.

    @param logits_u16 Matriz `uint16 [L, V]` de logits BF16 pré-penalidade (`-0.0` já canonicalizado para `0x0000`).
    @param pp_por_req Vetor `float32 [B]` com `presence_penalty` de cada vaga.
    @param t_passo Quantidade de linhas por vaga (`L = B * t_passo`).
    @param slot_ids Vetor opcional `int32 [B]` (`< 0` ou `>= n_slots` = vaga dummy inativa).
    @param n_slots Capacidade total de vagas válidas.
    @param tokens_vistos_por_req Lista opcional de `B` conjuntos de tokens vistos no histórico.
    @param ids_spec_por_req Matriz opcional `int64 [B, stride_spec]` de tokens especulativos do passo.
    @param usar_ancora_zero `True` quando `ids_spec_por_req[b, 0]` é a âncora (`j in [1, l_local]`).
    @return Matriz `uint16 [L, V]` de logits BF16 pós-penalidade (com `0x7FC0` na coluna 0 se `!isfinite(pp)`).
    @throws ValueError Se `L` não for múltiplo de `t_passo`.
    @llmdoc Referência densa bit-exata equivalente a `kernel_{q4,fn}_aplicar_presence_penalty_lote_bf16`.
    """
    l_tot, vocab = int(logits_u16.shape[0]), int(logits_u16.shape[1])
    if (l_tot % t_passo) != 0:
        raise ValueError(f"L={l_tot} incompatible with t_passo={t_passo}")
    b_lote = l_tot // t_passo
    saida = logits_u16.copy()
    off_anc = 1 if usar_ancora_zero else 0

    for b in range(b_lote):
        sl = b if slot_ids is None else int(slot_ids[b])
        if sl < 0 or sl >= n_slots:
            continue
        ppr = np.float32(pp_por_req[b])
        for l_loc in range(t_passo):
            tok = b * t_passo + l_loc
            if not bool(np.isfinite(ppr)):
                saida[tok, 0] = np.uint16(0x7FC0)
                continue
            if float(ppr) == 0.0:
                continue
            vistos: set[int] = set()
            if tokens_vistos_por_req is not None and b < len(tokens_vistos_por_req):
                for tv in tokens_vistos_por_req[b]:
                    if 0 <= int(tv) < vocab:
                        vistos.add(int(tv))
            if ids_spec_por_req is not None and l_loc > 0:
                for j in range(off_anc, min(l_loc, 16) + off_anc):
                    if j < ids_spec_por_req.shape[1]:
                        dj = int(ids_spec_por_req[b, j])
                        if 0 <= dj < vocab:
                            vistos.add(dj)
            if not vistos:
                continue
            idx_v = np.asarray(sorted(vistos), dtype=np.int64)
            z_f32 = (saida[tok, idx_v].astype(np.uint32) << np.uint32(16)).view(np.float32)
            fin = np.isfinite(z_f32)
            with np.errstate(over="ignore", invalid="ignore"):
                pen_u16 = rne_bf16_u16_np((z_f32 - ppr).astype(np.float32))
            saida[tok, idx_v] = np.where(fin, pen_u16, saida[tok, idx_v])
    return saida


def _bf16_u16_para_ord_leviathan_np(u16: np.ndarray) -> np.ndarray:
    """Converte bits `uint16` BF16 para código ordinal Leviathan `[0..65535]` ou `0xFFFFFFFF` (`NaN`).

    @param u16 Array `uint16` de bits BF16.
    @return Array `uint32` com a mesma codificação de `bf16_para_ord_seguro` dos kernels HIP.
    @llmdoc Canonicaliza `-0.0 (0x8000) -> +0.0 (0x0000)` e mapeia `+Inf -> 0xFF80`, `NaN -> 0xFFFFFFFF`.
    """
    u = u16.astype(np.uint32)
    eh_nan = (u & np.uint32(0x7FFF)) > np.uint32(0x7F80)
    u_norm = np.where(u == np.uint32(0x8000), np.uint32(0), u)
    eh_neg = (u_norm & np.uint32(0x8000)) != np.uint32(0)
    ord_fin = np.where(eh_neg, (~u_norm) & np.uint32(0xFFFF), u_norm ^ np.uint32(0x8000))
    return np.where(eh_nan, np.uint32(0xFFFFFFFF), ord_fin)


def _splitmix64_py(x: int) -> int:
    """Executa 1 passo do gerador stateless SplitMix64 de 64 bits idêntico ao kernel HIP.

    @param x Estado inteiro de 64 bits sem sinal.
    @return Próximo inteiro pseudoaleatório de 64 bits sem sinal.
    @llmdoc Reproduz bit-a-bit `splitmix64_amostra` em `qwen4_decode.hip` e `flash_decode.hip`.
    """
    m64 = 0xFFFFFFFFFFFFFFFF
    x = (x + 0x9E3779B97F4A7C15) & m64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m64
    return (x ^ (x >> 31)) & m64


def _u64_para_uniform01_py(r: int) -> float:
    """Converte inteiro `uint64` em `float` IEEE-754 de 53 bits uniforme em `[0.0, 1.0)`.

    @param r Inteiro de 64 bits sem sinal.
    @return Valor `float` (`double`) em `[0.0, 1.0)`.
    @llmdoc Reproduz `double(r >> 11) * (1.0 / 9007199254740992.0)` dos kernels HIP.
    """
    return float(r >> 11) * (1.0 / 9007199254740992.0)


def _emular_passo_leviathan_lote_np(
    logits_u16: np.ndarray,
    ids_bloco: np.ndarray,
    *,
    temperaturas: Sequence[float] | np.ndarray,
    top_ks: Sequence[int] | np.ndarray,
    top_ps: Sequence[float] | np.ndarray,
    min_ps: Sequence[float] | np.ndarray,
    greedy_mask: Sequence[bool] | np.ndarray,
    slot_ids: Sequence[int] | np.ndarray,
    sementes: Sequence[int] | np.ndarray,
    n_slots: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Emula em CPU (`float64` IEEE-754) a verificação especulativa Leviathan `δ = 0` por lote (`B` vagas × `T` linhas).

    @param logits_u16 Matriz `uint16 [B * T, V]` de logits BF16 (densos ou esparsos podados).
    @param ids_bloco Matriz `int64 [B, T]` contendo `[ancora, d_0, ..., d_{T-2}]` por vaga.
    @param temperaturas Temperaturas por vaga `[B]`.
    @param top_ks Valores `top_k` por vaga `[B]`.
    @param top_ps Valores `top_p` por vaga `[B]`.
    @param min_ps Valores `min_p` por vaga `[B]`.
    @param greedy_mask Máscara booleana `[B]` (`True` = greedy `T == 0`).
    @param slot_ids Índices de slot `[B]` (`< 0` ou `>= n_slots` = dummy).
    @param sementes Sementes de 64 bits `[B]` do SplitMix64.
    @param n_slots Capacidade total de slots válidos.
    @return Tupla `(alvos_out [B, T] int32, aceitos_out [B] int32)` com `-1` / `0` em falha fail-loud D-R32-1.
    @llmdoc Implementa exatamente a cascata `top_k -> min_p -> top_p` + rejeição especulativa + resíduo sem
        cancelamento catastrófico e desempate uniforme/menor-id de `executar_linha_leviathan` nos kernels HIP.
    """
    b_lote, t_passo = int(ids_bloco.shape[0]), int(ids_bloco.shape[1])
    vocab = int(logits_u16.shape[1])
    alvos_out = np.zeros((b_lote, t_passo), dtype=np.int32)
    aceitos_out = np.zeros((b_lote,), dtype=np.int32)

    for b in range(b_lote):
        sl = int(slot_ids[b])
        if sl < 0 or sl >= n_slots:
            aceitos_out[b] = 1
            continue

        eh_greedy = bool(greedy_mask[b])
        inv_temp = 0.0 if eh_greedy else float(np.float32(1.0 / float(temperaturas[b])))
        top_k = int(top_ks[b])
        if top_k <= 0 or top_k >= vocab:
            top_k = 0
        top_p = float(np.float32(top_ps[b]))
        min_p = float(np.float32(min_ps[b]))
        seed64 = int(sementes[b]) & 0xFFFFFFFFFFFFFFFF

        toks_linha = np.full((t_passo,), -1, dtype=np.int32)
        flags_linha = np.full((t_passo,), -1, dtype=np.int32)

        for l_loc in range(t_passo):
            row_u16 = logits_u16[b * t_passo + l_loc]
            ords = _bf16_u16_para_ord_leviathan_np(row_u16)

            if eh_greedy:
                if bool((ords == np.uint32(0xFFFFFFFF)).any()):
                    toks_linha[l_loc] = -1
                    flags_linha[l_loc] = -1
                    continue
                max_ord = int(np.max(ords))
                win_vid = int(np.flatnonzero(ords == np.uint32(max_ord))[0])
                dk = int(ids_bloco[b, l_loc + 1]) if (l_loc + 1) < t_passo else -1
                toks_linha[l_loc] = win_vid
                flags_linha[l_loc] = 1 if ((l_loc + 1) < t_passo and dk == win_vid) else 0
                continue

            if bool((ords >= np.uint32(0xFF80)).any()):
                toks_linha[l_loc] = -1
                flags_linha[l_loc] = -1
                continue

            finitos_mask = ords > np.uint32(0x007F)
            if not bool(finitos_mask.any()):
                toks_linha[l_loc] = -1
                flags_linha[l_loc] = -1
                continue

            row_f32 = (row_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            max_z = float(np.max(row_f32[finitos_mask]))
            if not math.isfinite(max_z):
                toks_linha[l_loc] = -1
                flags_linha[l_loc] = -1
                continue

            idx_fin = np.flatnonzero(finitos_mask)
            ords_fin = ords[idx_fin]
            ordem_desc = np.lexsort((idx_fin, -ords_fin.astype(np.int64)))
            if top_k > 0:
                ordem_desc = ordem_desc[:top_k]
            cand_v = idx_fin[ordem_desc]
            cand_ord = ords_fin[ordem_desc]
            cand_z = row_f32[cand_v]

            pesos = np.empty((cand_v.size,), dtype=np.float64)
            for i_c in range(cand_v.size):
                arg = float(np.float32(cand_z[i_c] - np.float32(max_z))) * float(inv_temp)
                if arg >= 0.0:
                    pesos[i_c] = 1.0
                elif arg < -700.0:
                    pesos[i_c] = 0.0
                else:
                    pesos[i_c] = math.exp(arg)

            n_km = 0
            w_pos_km = 0.0
            i = 0
            while i < cand_v.size:
                ord_i = cand_ord[i]
                j = i + 1
                while j < cand_v.size and cand_ord[j] == ord_i:
                    j += 1
                z_i = float(cand_z[i])
                w_i = float(pesos[i])
                passa_mp = True if (min_p <= 0.0 or z_i >= max_z) else (w_i >= float(min_p))
                if not passa_mp:
                    break
                w_pos_km += float(j - i) * w_i
                n_km = j
                i = j

            if n_km == 0 or not (w_pos_km > 0.0) or not math.isfinite(w_pos_km):
                toks_linha[l_loc] = -1
                flags_linha[l_loc] = -1
                continue

            n_final = n_km
            w_final = w_pos_km
            if 0.0 < top_p < 1.0:
                alvo_w = float(top_p) * w_pos_km
                if alvo_w < w_pos_km:
                    acc_w = 0.0
                    ult_end = 0
                    ult_w_fim = 0.0
                    achou = False
                    i = 0
                    while i < n_km:
                        ord_i = cand_ord[i]
                        j = i + 1
                        while j < n_km and cand_ord[j] == ord_i:
                            j += 1
                        c_grp = j - i
                        w_i = float(pesos[i])
                        if w_i > 0.0:
                            bw = float(c_grp) * w_i
                            ult_end = j
                            ult_w_fim = acc_w + bw
                            if ult_w_fim > alvo_w:
                                diff = alvo_w - acc_w
                                m = (int(math.floor(diff / w_i)) + 1) if diff >= 0.0 else 1
                                if m > c_grp:
                                    m = c_grp
                                while m > 1 and acc_w + float(m - 1) * w_i > alvo_w:
                                    m -= 1
                                while m < c_grp and acc_w + float(m) * w_i <= alvo_w:
                                    m += 1
                                n_final = i + m
                                w_final = acc_w + float(m) * w_i
                                achou = True
                                break
                            acc_w = ult_w_fim
                        i = j
                    if not achou and ult_end > 0:
                        n_final = ult_end
                        w_final = ult_w_fim

            dk = int(ids_bloco[b, l_loc + 1]) if (l_loc + 1) < t_passo else -1
            dk_valido = False
            w_dk = 0.0
            if 0 <= dk < vocab:
                for i_c in range(n_final):
                    if int(cand_v[i_c]) == dk and pesos[i_c] > 0.0:
                        dk_valido = True
                        w_dk = float(pesos[i_c])
                        break

            r0 = _splitmix64_py(seed64 ^ (((l_loc + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF))
            r1 = _splitmix64_py(r0)
            r2 = _splitmix64_py(r1)
            u_acc = _u64_para_uniform01_py(r0)
            u_samp = _u64_para_uniform01_py(r1)
            u_tie = _u64_para_uniform01_py(r2)

            p_dk = (w_dk / w_final) if w_final > 0.0 else 0.0
            if (l_loc + 1) < t_passo and dk_valido and u_acc < p_dk:
                toks_linha[l_loc] = dk
                flags_linha[l_loc] = 1
                continue

            dk_exc = dk if dk_valido else -1
            w_res_tot = 0.0
            grupos_res: list[tuple[int, int, int, float]] = []
            i = 0
            while i < n_final:
                ord_i = cand_ord[i]
                j = i
                c_eff = 0
                while j < n_final and cand_ord[j] == ord_i:
                    if int(cand_v[j]) != dk_exc:
                        c_eff += 1
                    j += 1
                w_i = float(pesos[i])
                if c_eff > 0 and w_i > 0.0:
                    w_res_tot += float(c_eff) * w_i
                    grupos_res.append((i, j, c_eff, w_i))
                i = j

            if not (w_res_tot > 0.0) or not math.isfinite(w_res_tot):
                if 0 <= dk_exc < vocab:
                    toks_linha[l_loc] = dk_exc
                    flags_linha[l_loc] = 0
                else:
                    toks_linha[l_loc] = -1
                    flags_linha[l_loc] = -1
                continue

            alvo_raw = u_samp * w_res_tot
            alvo_cap = w_res_tot * 0.99999999999999988898
            alvo_res = alvo_raw if alvo_raw < w_res_tot else (alvo_cap if alvo_cap < w_res_tot else 0.0)
            acc = 0.0
            win_i, win_j, win_ceff, _ = grupos_res[-1]
            for g_i, g_j, g_c, g_w in grupos_res:
                cw = float(g_c) * g_w
                if acc + cw > alvo_res:
                    win_i, win_j, win_ceff = g_i, g_j, g_c
                    break
                acc += cw

            rk = int(math.floor(u_tie * float(win_ceff)))
            if rk >= win_ceff:
                rk = win_ceff - 1
            vistos_emp = 0
            for p_idx in range(win_i, win_j):
                vp = int(cand_v[p_idx])
                if vp == dk_exc:
                    continue
                if vistos_emp == rk:
                    toks_linha[l_loc] = vp
                    flags_linha[l_loc] = 0
                    break
                vistos_emp += 1

        falha = False
        nb = 0
        for l_loc in range(t_passo):
            if toks_linha[l_loc] < 0 or flags_linha[l_loc] < 0:
                falha = True
                break
        if falha:
            alvos_out[b, :] = -1
            aceitos_out[b] = 0
        else:
            for l_loc in range(t_passo - 1):
                alvos_out[b, l_loc] = toks_linha[l_loc]
                if flags_linha[l_loc] == 1:
                    nb += 1
                else:
                    break
            aceitos = nb + 1
            alvos_out[b, aceitos - 1] = toks_linha[aceitos - 1]
            for k_rest in range(aceitos, t_passo):
                alvos_out[b, k_rest] = toks_linha[aceitos - 1]
            aceitos_out[b] = aceitos

    return alvos_out, aceitos_out


def _probabilidades_verificacao_bloco_np(
    logits_u16: np.ndarray,
    temperatura: float,
    top_k: int,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> np.ndarray:
    """Calcula a distribuição de probabilidade FP32 de verificação em bloco (`DFlash2`) sobre `logits_u16 [L, V]`.

    @param logits_u16 Matriz `uint16 [L, V]` de logits BF16.
    @param temperatura Temperatura estritamente positiva.
    @param top_k Limite `top_k` (`1..64`) com desempate determinístico pelos menores índices `v`.
    @param top_p Limite `top_p` em `(0, 1]`.
    @param min_p Limite `min_p` em `[0, 1)`.
    @return Matriz `float32 [L, V]` de probabilidades normalizadas.
    @llmdoc Espelha `probabilidades_amostragem` do DFlash2 para validar `0-ULP` na distribuição marginal completa.
    """
    l_tot, vocab = int(logits_u16.shape[0]), int(logits_u16.shape[1])
    logits_f32 = (logits_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    chaves = rne_bf16_chave_np(logits_f32)
    probs_out = np.zeros((l_tot, vocab), dtype=np.float32)
    idx_vocab = np.arange(vocab, dtype=np.int64)

    for r in range(l_tot):
        ordem = np.lexsort((idx_vocab, -chaves[r].astype(np.int64)))
        if 0 < top_k < vocab:
            sel = ordem[:top_k]
        else:
            sel = ordem
        esc = (logits_f32[r, sel] / np.float32(temperatura)).astype(np.float32)
        mx = np.max(esc)
        exp_v = np.exp((esc - mx).astype(np.float32)).astype(np.float32)
        p = (exp_v / np.sum(exp_v, dtype=np.float32)).astype(np.float32)
        if min_p > 0.0:
            p_max = np.max(p)
            manter_mp = (p >= np.float32(p_max * np.float32(min_p))) | (p >= p_max)
            p = (p * manter_mp).astype(np.float32)
            p = (p / np.maximum(np.sum(p, dtype=np.float32), np.finfo(np.float32).tiny)).astype(np.float32)
        if top_p < 1.0:
            ord_p = np.argsort(-p, kind="stable")
            p_ord = p[ord_p]
            manter_tp = (np.cumsum(p_ord, dtype=np.float32) - p_ord) < np.float32(top_p)
            manter_tp[0] = True
            p_ord = (p_ord * manter_tp).astype(np.float32)
            p_ord = (p_ord / np.maximum(np.sum(p_ord, dtype=np.float32), np.finfo(np.float32).tiny)).astype(np.float32)
            p_novo = np.zeros_like(p)
            p_novo[ord_p] = p_ord
            p = p_novo
        probs_out[r, sel] = p
    return probs_out


def test_zero_falsos_cortes_500_casos_aleatorios_e_adversariais_np() -> None:
    """Prova `0` falsos cortes e `0-ULP` nos Top-`K` logits em `520+` casos aleatórios + adversariais em CPU pura.

    @return None
    @llmdoc Exercita `504` linhas aleatórias (gaussianas, heavy-tail, uniformes, esparsas, `pp` variado em
        `{-2.0, -0.5, 0.0, 0.3, 0.5, 1.5, 2.0}`, `K in {1..64}`, ambos os modos `'qwen4'` e `'flash'`, `L in {1,4,8,16,32}`)
        mais `24` cenários adversariais extremos (todos os Top-64 em 1 único tile de 16 colunas e em 1 única wave de 64 colunas,
        empates BF16 exatos na fronteira `K=1, 20, 64`, `K=0` e `K=80` fallback `manter_tudo`, `h` com `NaN`/`+Inf`/`||h|| > 2^60`
        e `pp = NaN/+Inf/-Inf` fail-loud `D-R32-1`).
    """
    rng = np.random.default_rng(20261218)
    vocab = 2048  # 128 tiles -> 64..128 waves ativas
    k_hid = 512   # múltiplo de 512 -> árvore wave64 DPP exata

    w_base = rne_bf16_f32_np(rng.standard_normal((vocab, k_hid), dtype=np.float32) * np.float32(0.12))
    poda_base = gerar_poda2_np(w_base)

    pps_lista = (-2.0, -0.5, 0.0, 0.3, 0.5, 1.5, 2.0)
    ks_lista = (1, 2, 5, 16, 20, 32, 48, 64)
    modos = ("flash", "qwen4")
    tamanhos_l = (1, 4, 8, 16, 32)

    total_casos_validados = 0

    # 1) 504 linhas aleatórias cobrindo todas as combinações de distribuição, L, modo_particao, top_k e pp.
    idx_config = 0
    while total_casos_validados < 504:
        l_passo = tamanhos_l[idx_config % len(tamanhos_l)]
        modo = modos[(idx_config // len(tamanhos_l)) % len(modos)]
        dist_tipo = idx_config % 4
        idx_config += 1

        if dist_tipo == 0:
            h_raw = rng.standard_normal((l_passo, k_hid), dtype=np.float32)
        elif dist_tipo == 1:
            # Heavy-tail (razão de normais truncada)
            num = rng.standard_normal((l_passo, k_hid), dtype=np.float32)
            den = np.maximum(np.abs(rng.standard_normal((l_passo, k_hid), dtype=np.float32)), np.float32(0.05))
            h_raw = (num / den).astype(np.float32)
        elif dist_tipo == 2:
            h_raw = rng.uniform(-3.5, 3.5, size=(l_passo, k_hid)).astype(np.float32)
        else:
            masc_esp = (rng.random((l_passo, k_hid)) < 0.15).astype(np.float32)
            h_raw = (rng.standard_normal((l_passo, k_hid), dtype=np.float32) * np.float32(4.0) * masc_esp).astype(np.float32)

        h_bf16 = rne_bf16_f32_np(h_raw)
        if l_passo >= 4 and (l_passo % 4) == 0:
            t_p = 4
        else:
            t_p = 1
        b_lote = l_passo // t_p

        tk_req = np.asarray([ks_lista[(idx_config + b) % len(ks_lista)] for b in range(b_lote)], dtype=np.int32)
        pp_req = np.asarray([pps_lista[(idx_config * 3 + b) % len(pps_lista)] for b in range(b_lote)], dtype=np.float32)
        gr_req = np.asarray([((idx_config + b) % 9) == 0 for b in range(b_lote)], dtype=bool)
        vistos_req = [
            set(int(x) for x in rng.choice(vocab, size=int(rng.integers(0, 350)), replace=False))
            for _ in range(b_lote)
        ]
        usar_ancora = bool(idx_config & 1)
        ids_spec = rng.integers(0, vocab, size=(b_lote, t_p + 1), dtype=np.int64)
        if t_p >= 3:
            # Força duplicata intencional entre histórico e rascunhos especulativos para provar dedup 1x.
            ids_spec[:, 2] = ids_spec[:, 1]

        res_esp = logits_esparsos_poda2_topk_pp_np(
            h_bf16,
            w_base,
            poda_base["q8"],
            poda_base["escala"],
            poda_base["cota"],
            tk_req,
            pp_req,
            greedy_por_req=gr_req,
            tokens_vistos_por_req=vistos_req,
            ids_spec_por_req=ids_spec,
            t_passo=t_p,
            usar_ancora_zero=usar_ancora,
            modo_particao=modo,
        )

        ref_pre_u16 = logits_bf16_arvore_wave64_np(h_bf16, w_base)
        ref_pos_u16 = _aplicar_presence_penalty_denso_ref_np(
            ref_pre_u16,
            pp_req,
            t_passo=t_p,
            tokens_vistos_por_req=vistos_req,
            ids_spec_por_req=ids_spec,
            usar_ancora_zero=usar_ancora,
        )

        for tok in range(l_passo):
            b = tok // t_p
            k_ef = 1 if bool(gr_req[b]) else int(tk_req[b])
            ref_f32 = (ref_pos_u16[tok].astype(np.uint32) << np.uint32(16)).view(np.float32)
            chaves_ref = rne_bf16_chave_np(ref_f32)
            chaves_ord = np.sort(chaves_ref)[::-1]
            chave_fronteira_k = chaves_ord[k_ef - 1]

            # Todo token com logit verdadeiro >= K-ésimo maior (incluindo 100% dos empates BF16!) deve sobreviver 0-ULP!
            cols_topk_e_empates = np.flatnonzero(chaves_ref >= chave_fronteira_k)
            tiles_necessarios = cols_topk_e_empates // TILE
            assert bool(res_esp["mascara_tiles"][tok, tiles_necessarios].all()), (
                f"False cut detected at tok={tok}, K={k_ef}, pp={pp_req[b]}, mode={modo}"
            )
            np.testing.assert_array_equal(
                res_esp["logits_u16"][tok, cols_topk_e_empates],
                ref_pos_u16[tok, cols_topk_e_empates],
            )
            # Os tiles descartados devem estar preenchidos com -Inf BF16 (0xFF80)
            masc_cols_ativas = np.repeat(res_esp["mascara_tiles"][tok], TILE)[:vocab]
            assert bool((res_esp["logits_u16"][tok, ~masc_cols_ativas] == np.uint16(0xFF80)).all())
            # O máximo global reduzido de max_vals_blks deve coincidir 0-ULP com o máximo real!
            max_esp = np.max(res_esp["max_vals_blks"][tok])
            max_ref = np.max(ref_f32)
            assert np.float32(max_esp).view(np.uint32) == np.float32(max_ref).view(np.uint32)
            total_casos_validados += 1

    assert total_casos_validados >= 504

    # 2) Adversarial extremo A: todos os Top-64 concentrados em 1 único tile de 16 colunas + 3 tiles vizinhos
    #    (64 colunas = 1 única wave da Fase 1!), com pp em {-2.0, 0.0, +2.0}.
    h_adv = rne_bf16_f32_np(np.ones((1, k_hid), dtype=np.float32) * np.float32(0.5))
    w_adv = rne_bf16_f32_np(rng.uniform(-0.05, 0.05, size=(vocab, k_hid)).astype(np.float32))
    # Coloca pesos fortemente alinhados a h_adv apenas nas colunas 32..95 (tiles 2, 3, 4, 5 -> 1 única wave quando n_blks*16 <= 32,
    # e nas colunas 32..47 = 1 único tile de 16 colunas os maiores valores absolutos!).
    for idx_c in range(16):
        w_adv[32 + idx_c, :] = rne_bf16_f32_np(np.float32(0.45 - 0.002 * idx_c))
    for idx_c in range(16, 64):
        w_adv[32 + idx_c, :] = rne_bf16_f32_np(np.float32(0.30 - 0.001 * idx_c))
    poda_adv = gerar_poda2_np(w_adv)

    for modo in ("flash", "qwen4"):
        for pp_adv in (-2.0, -0.5, 0.0, 0.5, 2.0):
            vistos_adv = [set(range(32, 48))]  # penaliza justamente o tile mais forte!
            res_a = logits_esparsos_poda2_topk_pp_np(
                h_adv,
                w_adv,
                poda_adv["q8"],
                poda_adv["escala"],
                poda_adv["cota"],
                [64],
                [pp_adv],
                tokens_vistos_por_req=vistos_adv,
                modo_particao=modo,
            )
            ref_a = _aplicar_presence_penalty_denso_ref_np(
                logits_bf16_arvore_wave64_np(h_adv, w_adv),
                np.asarray([pp_adv], dtype=np.float32),
                t_passo=1,
                tokens_vistos_por_req=vistos_adv,
            )
            ch_a = rne_bf16_chave_np((ref_a[0].astype(np.uint32) << np.uint32(16)).view(np.float32))
            lim_64 = np.sort(ch_a)[::-1][63]
            cols_64 = np.flatnonzero(ch_a >= lim_64)
            np.testing.assert_array_equal(res_a["logits_u16"][0, cols_64], ref_a[0, cols_64])

    # 3) Adversarial extremo B: empates BF16 exatos na fronteira K in {1, 20, 64} espalhados em 50 tiles distantes.
    w_emp = w_base.copy()
    linha_empate = rne_bf16_f32_np(np.full((k_hid,), 0.25, dtype=np.float32))
    cols_empate = [t_idx * TILE + (t_idx % TILE) for t_idx in range(0, 100, 2)]  # 50 tiles distintos
    for c_e in cols_empate:
        w_emp[c_e, :] = linha_empate
    # Garante 10 colunas estritamente maiores que o platô de empate
    for c_top in range(10):
        w_emp[c_top * 37, :] = rne_bf16_f32_np(np.full((k_hid,), 0.40 + 0.01 * c_top, dtype=np.float32))
    poda_emp = gerar_poda2_np(w_emp)

    for k_emp in (1, 20, 64):
        for pp_emp in (-0.5, 0.0, 0.5):
            vistos_emp_set = [set(cols_empate[:25])]
            res_e = logits_esparsos_poda2_topk_pp_np(
                h_adv,
                w_emp,
                poda_emp["q8"],
                poda_emp["escala"],
                poda_emp["cota"],
                [k_emp],
                [pp_emp],
                tokens_vistos_por_req=vistos_emp_set,
                modo_particao="qwen4",
            )
            ref_e = _aplicar_presence_penalty_denso_ref_np(
                logits_bf16_arvore_wave64_np(h_adv, w_emp),
                np.asarray([pp_emp], dtype=np.float32),
                t_passo=1,
                tokens_vistos_por_req=vistos_emp_set,
            )
            ch_e = rne_bf16_chave_np((ref_e[0].astype(np.uint32) << np.uint32(16)).view(np.float32))
            lim_e = np.sort(ch_e)[::-1][k_emp - 1]
            cols_e = np.flatnonzero(ch_e >= lim_e)
            np.testing.assert_array_equal(res_e["logits_u16"][0, cols_e], ref_e[0, cols_e])

    # 4) Fallbacks manter_tudo (K=0, K=80 > 64, ||h|| > 2^60, h com NaN/+Inf) e fail-loud D-R32-1 (pp = NaN/+Inf/-Inf).
    for k_fb in (0, 80):
        res_fb = logits_esparsos_poda2_topk_pp_np(
            h_adv, w_base, poda_base["q8"], poda_base["escala"], poda_base["cota"], [k_fb], [0.5],
            tokens_vistos_por_req=[{1, 2, 3}],
        )
        assert bool(res_fb["mascara_tiles"].all())
        ref_fb = _aplicar_presence_penalty_denso_ref_np(
            logits_bf16_arvore_wave64_np(h_adv, w_base),
            np.asarray([0.5], dtype=np.float32),
            t_passo=1,
            tokens_vistos_por_req=[{1, 2, 3}],
        )
        np.testing.assert_array_equal(res_fb["logits_u16"], ref_fb)

    h_gigante = rne_bf16_f32_np(np.full((1, k_hid), 1e35, dtype=np.float32))  # ||h||^2 > 2^120 -> n_norm = +Inf
    masc_gig, _, _, _ = corte_topk_pp_np(
        h_gigante, poda_base["q8"], poda_base["escala"], poda_base["cota"], [20], [0.0]
    )
    assert bool(masc_gig.all())

    h_nan = h_adv.copy()
    h_nan[0, 7] = np.float32(np.nan)
    res_hnan = logits_esparsos_poda2_topk_pp_np(
        h_nan, w_base, poda_base["q8"], poda_base["escala"], poda_base["cota"], [20], [0.0]
    )
    assert bool(res_hnan["mascara_tiles"].all())
    assert bool(np.isnan(res_hnan["max_vals_blks"][0]).any())

    for pp_invalido in (float("nan"), float("inf"), float("-inf")):
        res_pp_inv = logits_esparsos_poda2_topk_pp_np(
            h_adv, w_base, poda_base["q8"], poda_base["escala"], poda_base["cota"], [20], [pp_invalido]
        )
        assert res_pp_inv["logits_u16"][0, 0] == np.uint16(0x7FC0)
        assert bool(np.isnan(res_pp_inv["max_vals_blks"][0, 0]))


@pytest.mark.skipif(_torch_mod is None, reason="PyTorch not installed in this environment")
def test_paridade_corte_pytorch_vs_numpy() -> None:
    """Valida equivalência bit-a-bit entre `corte_topk_pp` (PyTorch) e `corte_topk_pp_np` (NumPy puro).

    @return None
    @llmdoc Confere `rne_bf16_chave`, `mascara_tiles`, `lcut_bf` e `inf_k` em ambos os modos `'flash'` e `'qwen4'`.
    """
    assert _torch_mod is not None
    t = _torch_mod
    rng = np.random.default_rng(777)
    vocab, k_hid, r_tot = 1536, 512, 8
    w_np = rne_bf16_f32_np(rng.standard_normal((vocab, k_hid), dtype=np.float32) * np.float32(0.15))
    h_np = rne_bf16_f32_np(rng.standard_normal((r_tot, k_hid), dtype=np.float32))
    poda = gerar_poda2_np(w_np)

    amostra_f32 = np.array(
        [-np.inf, -123.5, -0.0, 0.0, 1e-6, 0.3, 1.5, 255.0, np.inf, np.nan], dtype=np.float32
    )
    ch_np = rne_bf16_chave_np(amostra_f32)
    ch_pt = rne_bf16_chave(t, t.from_numpy(amostra_f32)).numpy()
    np.testing.assert_array_equal(ch_np, ch_pt)

    ks = [1, 10, 20, 64, 0, 20, 32, 5]
    pps = [0.0, 0.5, -0.5, 1.5, 0.0, 0.3, -2.0, float("nan")]
    for modo in ("flash", "qwen4"):
        m_np, lc_np, ik_np, _ = corte_topk_pp_np(
            h_np, poda["q8"], poda["escala"], poda["cota"], ks, pps, modo_particao=modo
        )
        m_pt, lc_pt, ik_pt = corte_topk_pp(
            t,
            t.from_numpy(h_np).to(t.bfloat16),
            t.from_numpy(poda["q8"]),
            t.from_numpy(poda["escala"]),
            t.from_numpy(poda["cota"]),
            ks,
            pps,
            modo_particao=modo,
        )
        np.testing.assert_array_equal(m_np, m_pt.numpy())
        np.testing.assert_array_equal(lc_np.view(np.uint32), lc_pt.numpy().view(np.uint32))
        np.testing.assert_array_equal(ik_np.view(np.uint32), ik_pt.numpy().view(np.uint32))


def test_paridade_0_ulp_leviathan_e_dflash2_lotes_mistos_np() -> None:
    """Prova paridade `0-ULP` bit-exata (`100%` mesmos tokens aceitos e bônus) no Leviathan e DFlash2 em lotes mistos.

    @return None
    @llmdoc Compara 120 passos especulativos completos (`B in {1, 2, 4, 8}`, `T_passo in {4, 8}`, misturando vagas
        `greedy`, vagas `T > 0` com `1 <= top_k <= 64`, `top_p`, `min_p`, `presence_penalty != 0` e vagas `dummy`)
        entre logits esparsos podados (`CABECA-PODA Top-K`) e logits BF16 completos + `presence_penalty`.
    """
    rng = np.random.default_rng(991122)
    vocab, k_hid = 2048, 512
    w_np = rne_bf16_f32_np(rng.standard_normal((vocab, k_hid), dtype=np.float32) * np.float32(0.14))
    poda = gerar_poda2_np(w_np)

    configs_lote = (
        (1, 4),
        (2, 4),
        (4, 4),
        (8, 4),
        (2, 8),
        (4, 8),
    )
    pps_opcoes = (-2.0, -0.5, 0.0, 0.3, 0.5, 1.5, 2.0)
    ks_opcoes = (1, 5, 16, 20, 40, 64)
    top_ps_opcoes = (0.6, 0.85, 0.95, 1.0)
    min_ps_opcoes = (0.0, 0.03, 0.15)
    temps_opcoes = (0.2, 0.6, 0.9, 1.4)

    for passo_idx in range(120):
        b_lote, t_passo = configs_lote[passo_idx % len(configs_lote)]
        l_tot = b_lote * t_passo
        modo = "qwen4" if (passo_idx & 1) else "flash"

        h_np = rne_bf16_f32_np(rng.standard_normal((l_tot, k_hid), dtype=np.float32) * np.float32(0.9))
        ref_pre_u16 = logits_bf16_arvore_wave64_np(h_np, w_np)

        # Gera rascunhos plausíveis (misturando hits do Top-5 real com tokens aleatórios para exercitar aceitação e rejeição!).
        ids_bloco = rng.integers(0, vocab, size=(b_lote, t_passo), dtype=np.int64)
        for b in range(b_lote):
            for l_loc in range(t_passo - 1):
                if rng.random() < 0.55:
                    ch_r = rne_bf16_chave_np(
                        (ref_pre_u16[b * t_passo + l_loc].astype(np.uint32) << np.uint32(16)).view(np.float32)
                    )
                    top5 = np.argsort(-ch_r)[:5]
                    ids_bloco[b, l_loc + 1] = int(rng.choice(top5))

        slot_ids = np.arange(b_lote, dtype=np.int32)
        if b_lote >= 4 and (passo_idx % 3) == 0:
            slot_ids[b_lote - 1] = -1  # vaga dummy

        greedy_mask = np.asarray([((passo_idx + b) % 4) == 0 for b in range(b_lote)], dtype=bool)
        tk_req = np.asarray([ks_opcoes[(passo_idx + b) % len(ks_opcoes)] for b in range(b_lote)], dtype=np.int32)
        pp_req = np.asarray([pps_opcoes[(passo_idx * 2 + b) % len(pps_opcoes)] for b in range(b_lote)], dtype=np.float32)
        tp_req = np.asarray([top_ps_opcoes[(passo_idx + b) % len(top_ps_opcoes)] for b in range(b_lote)], dtype=np.float32)
        mp_req = np.asarray([min_ps_opcoes[(passo_idx + b) % len(min_ps_opcoes)] for b in range(b_lote)], dtype=np.float32)
        temp_req = np.asarray([temps_opcoes[(passo_idx + b) % len(temps_opcoes)] for b in range(b_lote)], dtype=np.float32)
        sementes = np.asarray([int(rng.integers(1, 2**62, dtype=np.int64)) for _ in range(b_lote)], dtype=np.uint64)
        vistos_req = [
            set(int(x) for x in rng.choice(vocab, size=int(rng.integers(0, 250)), replace=False))
            for _ in range(b_lote)
        ]

        res_esp = logits_esparsos_poda2_topk_pp_np(
            h_np,
            w_np,
            poda["q8"],
            poda["escala"],
            poda["cota"],
            tk_req,
            pp_req,
            greedy_por_req=greedy_mask,
            slot_ids_por_req=slot_ids,
            n_slots=8,
            tokens_vistos_por_req=vistos_req,
            ids_spec_por_req=ids_bloco,
            t_passo=t_passo,
            usar_ancora_zero=True,
            modo_particao=modo,
        )
        ref_pos_u16 = _aplicar_presence_penalty_denso_ref_np(
            ref_pre_u16,
            pp_req,
            t_passo=t_passo,
            slot_ids=slot_ids,
            n_slots=8,
            tokens_vistos_por_req=vistos_req,
            ids_spec_por_req=ids_bloco,
            usar_ancora_zero=True,
        )

        alvos_esp, aceitos_esp = _emular_passo_leviathan_lote_np(
            res_esp["logits_u16"],
            ids_bloco,
            temperaturas=temp_req,
            top_ks=tk_req,
            top_ps=tp_req,
            min_ps=mp_req,
            greedy_mask=greedy_mask,
            slot_ids=slot_ids,
            sementes=sementes,
            n_slots=8,
        )
        alvos_ref, aceitos_ref = _emular_passo_leviathan_lote_np(
            ref_pos_u16,
            ids_bloco,
            temperaturas=temp_req,
            top_ks=tk_req,
            top_ps=tp_req,
            min_ps=mp_req,
            greedy_mask=greedy_mask,
            slot_ids=slot_ids,
            sementes=sementes,
            n_slots=8,
        )

        np.testing.assert_array_equal(aceitos_esp, aceitos_ref)
        np.testing.assert_array_equal(alvos_esp, alvos_ref)

        # Verifica também paridade 0-ULP exata das probabilidades marginais estilo DFlash2 nas vagas T > 0 ativas!
        for b in range(b_lote):
            if int(slot_ids[b]) < 0 or bool(greedy_mask[b]):
                continue
            r0 = b * t_passo
            r1 = r0 + t_passo
            probs_esp = _probabilidades_verificacao_bloco_np(
                res_esp["logits_u16"][r0:r1],
                float(temp_req[b]),
                int(tk_req[b]),
                float(tp_req[b]),
                float(mp_req[b]),
            )
            probs_ref = _probabilidades_verificacao_bloco_np(
                ref_pos_u16[r0:r1],
                float(temp_req[b]),
                int(tk_req[b]),
                float(tp_req[b]),
                float(mp_req[b]),
            )
            np.testing.assert_array_equal(probs_esp.view(np.uint32), probs_ref.view(np.uint32))


def _empacotar_params_q4_u32(
    temperatura: float,
    top_p: float,
    min_p: float,
    top_k: int,
    seed64: int,
    *,
    usar_spec: bool = True,
) -> list[int]:
    """Empacota uma linha `uint32 [8]` no formato de `mk_q4_amostrar_leviathan_preparar_draft_lote`.

    @param temperatura Temperatura (`<= 0` = greedy).
    @param top_p Limite `top_p` em `(0, 1]`.
    @param min_p Limite `min_p` em `[0, 1)`.
    @param top_k Limite `top_k` (`1..64` ou `0`).
    @param seed64 Semente de 64 bits.
    @param usar_spec Se `True`, liga bit 1 de `modo_flags`.
    @return Lista de 8 inteiros `uint32`.
    @llmdoc Compatível com `_empacotar_params_amostragem_req` de `qwen4_engine.py`.
    """
    bit_spec = 2 if usar_spec else 0
    if temperatura <= 0.0 or top_p <= 0.0:
        return [bit_spec, 0, 0, 0, 0, 0, 0, 4096]
    inv_t = struct.unpack("<I", struct.pack("<f", 1.0 / temperatura))[0]
    tp_u = struct.unpack("<I", struct.pack("<f", top_p))[0]
    mp_u = struct.unpack("<I", struct.pack("<f", min_p))[0]
    s64 = int(seed64) & 0xFFFFFFFFFFFFFFFF
    return [1 | bit_spec, inv_t, tp_u, mp_u, int(top_k) & 0xFFFFFFFF, s64 & 0xFFFFFFFF, (s64 >> 32) & 0xFFFFFFFF, 4096]


def _empacotar_params_fn_u32(
    temperatura: float,
    top_p: float,
    min_p: float,
    top_k: int,
    seed64: int,
) -> tuple[list[int], int]:
    """Empacota uma linha `uint32 [6]` + `flag_vaga` no formato do Flash-Next (`flash_decode.hip`).

    @param temperatura Temperatura (`<= 0` = greedy).
    @param top_p Limite `top_p` em `(0, 1]`.
    @param min_p Limite `min_p` em `[0, 1)`.
    @param top_k Limite `top_k` (`1..64` ou `0`).
    @param seed64 Semente de 64 bits.
    @return Tupla `(params_6_u32, flag_vaga)` onde `flag_vaga = 2` (greedy) ou `1` (`temp > 0`).
    @llmdoc Em greedy, `params[0] == 0` para compatibilidade simultânea com `B=1` e `Lote` do Flash-Next.
    """
    if temperatura <= 0.0 or top_p <= 0.0:
        return [0, 0, 0, 0, 0, 0], 2
    inv_t = struct.unpack("<I", struct.pack("<f", 1.0 / temperatura))[0]
    tp_u = struct.unpack("<I", struct.pack("<f", top_p))[0]
    mp_u = struct.unpack("<I", struct.pack("<f", min_p))[0]
    s64 = int(seed64) & 0xFFFFFFFFFFFFFFFF
    return [inv_t, tp_u, mp_u, int(top_k) & 0xFFFFFFFF, s64 & 0xFFFFFFFF, (s64 >> 32) & 0xFFFFFFFF], 1


def _construir_bitmask_presenca_u32(
    vistos_por_slot: dict[int, set[int]],
    n_slots: int,
    vocab: int,
) -> np.ndarray:
    """Constrói a matriz `uint32 [n_slots, ceil(V / 32)]` de bits de presença por vaga.

    @param vistos_por_slot Mapa `slot_id -> conjunto de token IDs vistos`.
    @param n_slots Quantidade total de slots.
    @param vocab Tamanho do vocabulário.
    @return Array `uint32 [n_slots, (vocab + 31) // 32]`.
    @llmdoc Mesmo layout `bits_slot[v >> 5] |= (1u << (v & 31u))` consumido pelos kernels HIP.
    """
    v_words = (vocab + 31) // 32
    bits = np.zeros((n_slots, v_words), dtype=np.uint32)
    for slot_id, conj in vistos_por_slot.items():
        if 0 <= slot_id < n_slots:
            for v in conj:
                vi = int(v)
                if 0 <= vi < vocab:
                    bits[slot_id, vi >> 5] |= np.uint32(1 << (vi & 31))
    return bits


@pytest.mark.skipif(not _tem_gpu_hip(), reason="Requires an active ROCm/HIP MI300X GPU")
def test_gpu_mi300x_qwen4_poda2_topk_logits_e_leviathan() -> None:
    """Valida `mk_q4_lm_head_poda2_topk_logits_bf16` + Leviathan GPU + `CUDAGraph` na MI300X (`H = 2048`).

    @return None
    @llmdoc Exercita `L in {1, 4, 8, 16, 32}` (todos os 5 kernels Fase 1 do Qwen4), lotes mistos `greedy + top_k<=64 + dummy`,
        `presence_penalty` positiva/negativa/nula, `D-R32-1` (`NaN`/`+Inf`), replay de `CUDAGraph` e paridade `0-ULP`
        contra `logits_esparsos_poda2_topk_pp_np` e `mk_q4_amostrar_leviathan_preparar_draft_lote`.
    """
    assert _torch_mod is not None
    t = _torch_mod
    arq_so = _localizar_so_com_simbolo(
        "QWEN4_DECODE_SO",
        ("qwen4_decode.so", "qwen4_decode_aux.so"),
        "mk_q4_lm_head_poda2_topk_logits_bf16",
    )
    if arq_so is None:
        pytest.skip("qwen4_decode.so with mk_q4_lm_head_poda2_topk_logits_bf16 not found")

    lib = ctypes.CDLL(str(arq_so))
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int32
    vp = ctypes.c_void_p

    lib.mk_q4_lm_head_poda2_topk_logits_bf16.argtypes = (
        [u64] * 17 + [i32, i32, i32, u64, i32, i32, i32, i32, vp]
    )
    lib.mk_q4_lm_head_poda2_topk_logits_bf16.restype = i32
    lib.mk_q4_lm_head_logits_lote_bf16.argtypes = [u64] * 4 + [i32, i32, vp]
    lib.mk_q4_lm_head_logits_lote_bf16.restype = i32
    lib.mk_q4_aplicar_presence_penalty_lote_bf16.argtypes = [u64] * 4 + [i32, u64, u64, i32, i32, i32, i32, vp]
    lib.mk_q4_aplicar_presence_penalty_lote_bf16.restype = i32
    lib.mk_q4_amostrar_leviathan_preparar_draft_lote.argtypes = [u64] * 14 + [i32, i32, i32, vp]
    lib.mk_q4_amostrar_leviathan_preparar_draft_lote.restype = i32

    rng = np.random.default_rng(202604)
    vocab = 20480
    k_hid = 2048
    n_slots = 8
    n_tiles = (vocab + 15) // 16
    n_blks = min((vocab + 511) // 512, 304)
    assert n_blks >= 32
    disp = t.device("cuda:0")
    stream = t.cuda.current_stream(disp).cuda_stream

    w_np = rne_bf16_f32_np(rng.standard_normal((vocab, k_hid), dtype=np.float32) * np.float32(0.08))
    poda = gerar_poda2_np(w_np)
    w_gpu = t.from_numpy(rne_bf16_u16_np(w_np).view(np.int16)).to(device=disp).view(t.bfloat16).contiguous()
    q8_gpu = t.from_numpy(poda["q8"]).to(device=disp).contiguous()
    esc_gpu = t.from_numpy(poda["escala"]).to(device=disp).contiguous()
    cota_gpu = t.from_numpy(poda["cota"]).to(device=disp).contiguous()

    # 1) Testa todos os 5 kernels de Fase 1 (L = 1, 4, 8, 12, 16, 32) com `vocab=20480` (`n_blks=40 >= 32`, `n_split=32` real!)
    for b_cfg, t_cfg in ((1, 1), (1, 4), (2, 4), (3, 4), (4, 4), (8, 4)):
        l_tot = b_cfg * t_cfg
        h_np = rne_bf16_f32_np(rng.standard_normal((l_tot, k_hid), dtype=np.float32) * np.float32(0.7))
        h_gpu = t.from_numpy(rne_bf16_u16_np(h_np).view(np.int16)).to(device=disp).view(t.bfloat16).contiguous()

        tile_sup_g = t.empty((l_tot, n_tiles), dtype=t.float32, device=disp)
        wave_lmax_g = t.empty((l_tot, n_blks * 16), dtype=t.float32, device=disp)
        cand_tiles_g = t.empty((l_tot, n_tiles), dtype=t.int32, device=disp)
        cand_cnt_g = t.empty((l_tot,), dtype=t.int32, device=disp)
        logits_esp_g = t.empty((l_tot, vocab), dtype=t.bfloat16, device=disp)
        max_vals_esp_g = t.empty((l_tot, n_blks), dtype=t.float32, device=disp)

        slots_np = np.arange(b_cfg, dtype=np.int32)
        tk_np = np.asarray([([1, 20, 64, 16][b % 4]) for b in range(b_cfg)], dtype=np.int32)
        gr_np = np.asarray([1 if (b == 0 and b_cfg > 1) else 0 for b in range(b_cfg)], dtype=np.int32)
        pp_np = np.asarray([([0.0, 0.5, -0.5, 1.5, -2.0, 0.3, 2.0, 0.0][b % 8]) for b in range(b_cfg)], dtype=np.float32)
        vistos_map = {b: set(int(x) for x in rng.choice(vocab, size=120, replace=False)) for b in range(b_cfg)}
        bits_np = _construir_bitmask_presenca_u32(vistos_map, n_slots, vocab)
        ids_spec_np = rng.integers(0, vocab, size=(b_cfg, t_cfg), dtype=np.int64)

        slots_g = t.from_numpy(slots_np).to(device=disp)
        tk_g = t.from_numpy(tk_np).to(device=disp)
        gr_g = t.from_numpy(gr_np).to(device=disp)
        pp_g = t.from_numpy(pp_np).to(device=disp)
        bits_g = t.from_numpy(bits_np.view(np.int32)).to(device=disp)
        ids_spec_g = t.from_numpy(ids_spec_np).to(device=disp)

        rc = lib.mk_q4_lm_head_poda2_topk_logits_bf16(
            h_gpu.data_ptr(),
            w_gpu.data_ptr(),
            q8_gpu.data_ptr(),
            esc_gpu.data_ptr(),
            cota_gpu.data_ptr(),
            tile_sup_g.data_ptr(),
            wave_lmax_g.data_ptr(),
            cand_tiles_g.data_ptr(),
            cand_cnt_g.data_ptr(),
            logits_esp_g.data_ptr(),
            max_vals_esp_g.data_ptr(),
            slots_g.data_ptr(),
            0,
            tk_g.data_ptr(),
            gr_g.data_ptr(),
            bits_g.data_ptr(),
            ids_spec_g.data_ptr(),
            1,
            t_cfg,
            1,
            pp_g.data_ptr(),
            b_cfg,
            t_cfg,
            n_slots,
            vocab,
            ctypes.c_void_p(stream),
        )
        assert rc == 0
        t.cuda.synchronize(disp)

        n_split_esp = min(n_blks, 64 if l_tot <= 4 else (32 if l_tot <= 16 else 16))
        ref_cpu = logits_esparsos_poda2_topk_pp_np(
            h_np,
            w_np,
            poda["q8"],
            poda["escala"],
            poda["cota"],
            tk_np,
            pp_np,
            greedy_por_req=gr_np.astype(bool),
            slot_ids_por_req=slots_np,
            n_slots=n_slots,
            tokens_vistos_por_req=[vistos_map[b] for b in range(b_cfg)],
            ids_spec_por_req=ids_spec_np,
            t_passo=t_cfg,
            usar_ancora_zero=True,
            n_blks=n_blks,
            n_split=n_split_esp,
            n_blks_lev=n_blks,
            modo_particao="qwen4",
        )

        if 9 <= l_tot <= 16:
            assert n_split_esp == 32
        logits_gpu_u16 = logits_esp_g.view(t.int16).cpu().numpy().view(np.uint16)
        np.testing.assert_array_equal(max_vals_esp_g.cpu().numpy(), ref_cpu["max_vals_blks"])
        # Os logits refinados na Fase 3 usam exatamente a mesma árvore wave64 DPP -> paridade 0-ULP nos Top-K!
        for tok in range(l_tot):
            b = tok // t_cfg
            k_ef = 1 if gr_np[b] != 0 else int(tk_np[b])
            ch_ref = rne_bf16_chave_np(ref_cpu["logits_f32"][tok])
            lim_k = np.sort(ch_ref)[::-1][k_ef - 1]
            cols_k = np.flatnonzero(ch_ref >= lim_k)
            np.testing.assert_array_equal(logits_gpu_u16[tok, cols_k], ref_cpu["logits_u16"][tok, cols_k])

    # 2) Teste ponta-a-ponta MTP3 Lote Misto (B=4, T=4) com Leviathan GPU + captura CUDAGraph!
    b_lev, t_lev = 4, 4
    l_lev = b_lev * t_lev
    h_lev_np = rne_bf16_f32_np(rng.standard_normal((l_lev, k_hid), dtype=np.float32) * np.float32(0.75))
    h_lev_g = t.from_numpy(rne_bf16_u16_np(h_lev_np).view(np.int16)).to(device=disp).view(t.bfloat16).contiguous()

    params_rows = [
        _empacotar_params_q4_u32(0.0, 1.0, 0.0, 0, 101),       # vaga 0: greedy + pp
        _empacotar_params_q4_u32(0.7, 0.9, 0.02, 20, 202),     # vaga 1: padrao Qwen top_k=20 + pp
        _empacotar_params_q4_u32(1.1, 0.95, 0.0, 64, 303),     # vaga 2: top_k=64 + pp negativo
        _empacotar_params_q4_u32(0.8, 1.0, 0.0, 20, 404),      # vaga 3: dummy (slot = -1)
    ]
    params_g = t.from_numpy(np.asarray(params_rows, dtype=np.uint32).view(np.int32)).to(device=disp).contiguous()
    slots_lev_g = t.tensor([0, 1, 2, -1], dtype=t.int32, device=disp)
    pp_lev_g = t.tensor([0.5, 1.5, -0.5, 0.0], dtype=t.float32, device=disp)
    vistos_lev = {0: {5, 10, 15}, 1: {20, 40, 60, 80}, 2: {7, 14, 21}}
    bits_lev_g = t.from_numpy(_construir_bitmask_presenca_u32(vistos_lev, n_slots, vocab).view(np.int32)).to(device=disp)
    ids_tgt_g = t.from_numpy(rng.integers(0, vocab, size=(b_lev * t_lev,), dtype=np.int64)).to(device=disp)
    pos_g = t.tensor([128, 256, 512, 0], dtype=t.int32, device=disp)

    tile_sup_g = t.empty((l_lev, n_tiles), dtype=t.float32, device=disp)
    wave_lmax_g = t.empty((l_lev, n_blks * 16), dtype=t.float32, device=disp)
    cand_tiles_g = t.empty((l_lev, n_tiles), dtype=t.int32, device=disp)
    cand_cnt_g = t.empty((l_lev,), dtype=t.int32, device=disp)

    logits_esp_g = t.empty((l_lev, vocab), dtype=t.bfloat16, device=disp)
    max_esp_g = t.empty((l_lev, n_blks), dtype=t.float32, device=disp)
    logits_den_g = t.empty((l_lev, vocab), dtype=t.bfloat16, device=disp)
    max_den_g = t.empty((l_lev, n_blks), dtype=t.float32, device=disp)

    hist_g = t.empty((l_lev, 65536), dtype=t.int32, device=disp)
    scr_g = t.empty((b_lev * 8,), dtype=t.int32, device=disp)
    alvos_esp_g = t.empty((l_lev,), dtype=t.int32, device=disp)
    aceitos_esp_g = t.empty((b_lev,), dtype=t.int32, device=disp)
    alvos_den_g = t.empty((l_lev,), dtype=t.int32, device=disp)
    aceitos_den_g = t.empty((b_lev,), dtype=t.int32, device=disp)
    dsync_g = t.empty((l_lev,), dtype=t.int64, device=disp)
    p0_g = t.empty((b_lev,), dtype=t.int32, device=disp)
    p1_g = t.empty((b_lev,), dtype=t.int32, device=disp)
    p2_g = t.empty((b_lev,), dtype=t.int32, device=disp)

    # Captura e replay em CUDAGraph do novo pipeline esparso + Leviathan!
    s_cap = t.cuda.Stream(device=disp)
    t.cuda.synchronize(disp)
    with t.cuda.stream(s_cap):
        s_ptr = ctypes.c_void_p(s_cap.cuda_stream)
        for _ in range(2):
            assert lib.mk_q4_lm_head_poda2_topk_logits_bf16(
                h_lev_g.data_ptr(), w_gpu.data_ptr(), q8_gpu.data_ptr(), esc_gpu.data_ptr(), cota_gpu.data_ptr(),
                tile_sup_g.data_ptr(), wave_lmax_g.data_ptr(), cand_tiles_g.data_ptr(), cand_cnt_g.data_ptr(),
                logits_esp_g.data_ptr(), max_esp_g.data_ptr(), slots_lev_g.data_ptr(), params_g.data_ptr(),
                0, 0, bits_lev_g.data_ptr(), ids_tgt_g.data_ptr(), 1, t_lev, 1, pp_lev_g.data_ptr(),
                b_lev, t_lev, n_slots, vocab, s_ptr,
            ) == 0
            assert lib.mk_q4_amostrar_leviathan_preparar_draft_lote(
                logits_esp_g.data_ptr(), max_esp_g.data_ptr(), hist_g.data_ptr(), ids_tgt_g.data_ptr(),
                pos_g.data_ptr(), slots_lev_g.data_ptr(), params_g.data_ptr(), scr_g.data_ptr(),
                alvos_esp_g.data_ptr(), aceitos_esp_g.data_ptr(), dsync_g.data_ptr(),
                p0_g.data_ptr(), p1_g.data_ptr(), p2_g.data_ptr(), b_lev, n_slots, vocab, s_ptr,
            ) == 0
        grafo = t.cuda.CUDAGraph()
        with t.cuda.graph(grafo, stream=s_cap):
            assert lib.mk_q4_lm_head_poda2_topk_logits_bf16(
                h_lev_g.data_ptr(), w_gpu.data_ptr(), q8_gpu.data_ptr(), esc_gpu.data_ptr(), cota_gpu.data_ptr(),
                tile_sup_g.data_ptr(), wave_lmax_g.data_ptr(), cand_tiles_g.data_ptr(), cand_cnt_g.data_ptr(),
                logits_esp_g.data_ptr(), max_esp_g.data_ptr(), slots_lev_g.data_ptr(), params_g.data_ptr(),
                0, 0, bits_lev_g.data_ptr(), ids_tgt_g.data_ptr(), 1, t_lev, 1, pp_lev_g.data_ptr(),
                b_lev, t_lev, n_slots, vocab, s_ptr,
            ) == 0
            assert lib.mk_q4_amostrar_leviathan_preparar_draft_lote(
                logits_esp_g.data_ptr(), max_esp_g.data_ptr(), hist_g.data_ptr(), ids_tgt_g.data_ptr(),
                pos_g.data_ptr(), slots_lev_g.data_ptr(), params_g.data_ptr(), scr_g.data_ptr(),
                alvos_esp_g.data_ptr(), aceitos_esp_g.data_ptr(), dsync_g.data_ptr(),
                p0_g.data_ptr(), p1_g.data_ptr(), p2_g.data_ptr(), b_lev, n_slots, vocab, s_ptr,
            ) == 0
        grafo.replay()
    s_cap.synchronize()

    # Executa referência densa completa na GPU e compara Leviathan!
    s_main = ctypes.c_void_p(stream)
    assert lib.mk_q4_lm_head_logits_lote_bf16(
        h_lev_g.data_ptr(), w_gpu.data_ptr(), logits_den_g.data_ptr(), max_den_g.data_ptr(), l_lev, vocab, s_main,
    ) == 0
    assert lib.mk_q4_aplicar_presence_penalty_lote_bf16(
        logits_den_g.data_ptr(), max_den_g.data_ptr(), bits_lev_g.data_ptr(), ids_tgt_g.data_ptr(), 1,
        slots_lev_g.data_ptr(), pp_lev_g.data_ptr(), b_lev, t_lev, n_slots, vocab, s_main,
    ) == 0
    assert lib.mk_q4_amostrar_leviathan_preparar_draft_lote(
        logits_den_g.data_ptr(), max_den_g.data_ptr(), hist_g.data_ptr(), ids_tgt_g.data_ptr(),
        pos_g.data_ptr(), slots_lev_g.data_ptr(), params_g.data_ptr(), scr_g.data_ptr(),
        alvos_den_g.data_ptr(), aceitos_den_g.data_ptr(), dsync_g.data_ptr(),
        p0_g.data_ptr(), p1_g.data_ptr(), p2_g.data_ptr(), b_lev, n_slots, vocab, s_main,
    ) == 0
    t.cuda.synchronize(disp)

    np.testing.assert_array_equal(aceitos_esp_g.cpu().numpy()[:3], aceitos_den_g.cpu().numpy()[:3])
    np.testing.assert_array_equal(alvos_esp_g.cpu().numpy()[:12], alvos_den_g.cpu().numpy()[:12])

    # 3) Fail-loud D-R32-1 com pp = +Inf no replay do próprio CUDAGraph (sincronizando stream padrão -> s_cap, A19)!
    pp_lev_g[1] = float("inf")
    s_cap.wait_stream(t.cuda.current_stream(disp))
    with t.cuda.stream(s_cap):
        grafo.replay()
    s_cap.synchronize()
    assert int(aceitos_esp_g[1].item()) == 0
    assert int(alvos_esp_g[4].item()) == -1


@pytest.mark.skipif(not _tem_gpu_hip(), reason="Requires an active ROCm/HIP MI300X GPU")
def test_gpu_mi300x_flash_poda2_topk_logits_e_leviathan() -> None:
    """Valida `mk_fn_lm_head_poda2_topk_logits_bf16` + Leviathan GPU + `CUDAGraph` na MI300X (`H = 2560`).

    @return None
    @llmdoc Exercita `L in {1, 4, 8, 16, 32}` (todos os 4 kernels Fase 1 do Flash-Next com `w_q8` empacotado),
        `B=1` e `Lote` misto, `presence_penalty` fundida, `D-R32-1` (`NaN`/`+Inf`), captura em `CUDAGraph` e paridade
        `0-ULP` com `mk_fn_amostrar_leviathan_preparar_draft_lote`.
    """
    assert _torch_mod is not None
    t = _torch_mod
    arq_so = _localizar_so_com_simbolo(
        "FLASH_DECODE_SO",
        ("flash_decode.so", "flash_decode_aux.so"),
        "mk_fn_lm_head_poda2_topk_logits_bf16",
    )
    if arq_so is None:
        pytest.skip("flash_decode.so with mk_fn_lm_head_poda2_topk_logits_bf16 not found")

    lib = ctypes.CDLL(str(arq_so))
    p = ctypes.c_void_p
    i = ctypes.c_int

    lib.mk_fn_lm_head_poda2_topk_logits_bf16.argtypes = [p] * 18 + [i, i, p, i, i, i, i, p]
    lib.mk_fn_lm_head_poda2_topk_logits_bf16.restype = i
    lib.mk_fn_lm_head_logits_bf16.argtypes = [p] * 4 + [i, i, p]
    lib.mk_fn_lm_head_logits_bf16.restype = i
    lib.mk_fn_aplicar_presence_penalty_lote_bf16.argtypes = [p] * 6 + [i] * 4 + [p]
    lib.mk_fn_aplicar_presence_penalty_lote_bf16.restype = i
    lib.mk_fn_amostrar_leviathan_preparar_draft_lote.argtypes = [p] * 13 + [i, i, i, p]
    lib.mk_fn_amostrar_leviathan_preparar_draft_lote.restype = i

    rng = np.random.default_rng(202608)
    vocab = 20480
    k_hid = 2560
    n_slots = 8
    n_tiles = vocab // 16
    n_blks_poda = min(n_tiles, 304)
    n_blks_lev = min((vocab + 511) // 512, 304)
    assert n_blks_lev >= 32
    disp = t.device("cuda:0")
    stream = t.cuda.current_stream(disp).cuda_stream

    w_np = rne_bf16_f32_np(rng.standard_normal((vocab, k_hid), dtype=np.float32) * np.float32(0.07))
    poda = gerar_poda2_np(w_np, empacotar_layout=True)
    w_gpu = t.from_numpy(rne_bf16_u16_np(w_np).view(np.int16)).to(device=disp).view(t.bfloat16).contiguous()
    q8_emp_gpu = t.from_numpy(poda["q8_empacotado"]).to(device=disp).contiguous()
    esc_gpu = t.from_numpy(poda["escala"]).to(device=disp).contiguous()
    cota_gpu = t.from_numpy(poda["cota"]).to(device=disp).contiguous()

    # 1) Testa todos os 4 kernels Fase 1 do Flash-Next (L = 1, 4, 8, 12, 16, 32) com `vocab=20480` (`n_blks_lev=40 >= 32`)
    for b_cfg, t_cfg in ((1, 1), (1, 4), (2, 4), (3, 4), (4, 4), (8, 4)):
        l_tot = b_cfg * t_cfg
        h_np = rne_bf16_f32_np(rng.standard_normal((l_tot, k_hid), dtype=np.float32) * np.float32(0.7))
        h_gpu = t.from_numpy(rne_bf16_u16_np(h_np).view(np.int16)).to(device=disp).view(t.bfloat16).contiguous()

        tile_sup_g = t.empty((l_tot, n_tiles), dtype=t.float32, device=disp)
        wave_lmax_g = t.empty((l_tot, n_blks_poda * 16), dtype=t.float32, device=disp)
        cand_tiles_g = t.empty((l_tot, n_tiles), dtype=t.int32, device=disp)
        cand_cnt_g = t.empty((l_tot,), dtype=t.int32, device=disp)
        logits_esp_g = t.empty((l_tot, vocab), dtype=t.bfloat16, device=disp)
        max_vals_esp_g = t.empty((l_tot, n_blks_lev), dtype=t.float32, device=disp)

        slots_np = np.arange(b_cfg, dtype=np.int32)
        tk_np = np.asarray([([20, 1, 64, 32][b % 4]) for b in range(b_cfg)], dtype=np.int32)
        gr_np = np.asarray([1 if (b == 1 and b_cfg > 1) else 0 for b in range(b_cfg)], dtype=np.int32)
        pp_np = np.asarray([([0.5, 0.0, -0.5, 1.5, -2.0, 0.3, 2.0, 0.0][b % 8]) for b in range(b_cfg)], dtype=np.float32)
        vistos_map = {b: set(int(x) for x in rng.choice(vocab, size=120, replace=False)) for b in range(b_cfg)}
        bits_np = _construir_bitmask_presenca_u32(vistos_map, n_slots, vocab)
        ids_spec_np = rng.integers(0, vocab, size=(b_cfg, t_cfg), dtype=np.int32)

        slots_g = t.from_numpy(slots_np).to(device=disp)
        tk_g = t.from_numpy(tk_np).to(device=disp)
        gr_g = t.from_numpy(gr_np).to(device=disp)
        pp_g = t.from_numpy(pp_np).to(device=disp)
        bits_g = t.from_numpy(bits_np.view(np.int32)).to(device=disp)
        ids_spec_g = t.from_numpy(ids_spec_np).to(device=disp)

        rc = lib.mk_fn_lm_head_poda2_topk_logits_bf16(
            ctypes.c_void_p(h_gpu.data_ptr()),
            ctypes.c_void_p(q8_emp_gpu.data_ptr()),
            ctypes.c_void_p(esc_gpu.data_ptr()),
            ctypes.c_void_p(cota_gpu.data_ptr()),
            ctypes.c_void_p(w_gpu.data_ptr()),
            ctypes.c_void_p(tile_sup_g.data_ptr()),
            ctypes.c_void_p(wave_lmax_g.data_ptr()),
            ctypes.c_void_p(cand_tiles_g.data_ptr()),
            ctypes.c_void_p(cand_cnt_g.data_ptr()),
            ctypes.c_void_p(logits_esp_g.data_ptr()),
            ctypes.c_void_p(max_vals_esp_g.data_ptr()),
            ctypes.c_void_p(slots_g.data_ptr()),
            None,
            None,
            ctypes.c_void_p(tk_g.data_ptr()),
            ctypes.c_void_p(gr_g.data_ptr()),
            ctypes.c_void_p(bits_g.data_ptr()),
            ctypes.c_void_p(ids_spec_g.data_ptr()),
            t_cfg,
            1,
            ctypes.c_void_p(pp_g.data_ptr()),
            b_cfg,
            t_cfg,
            n_slots,
            vocab,
            ctypes.c_void_p(stream),
        )
        assert rc == 0
        t.cuda.synchronize(disp)

        n_split_esp = min(n_blks_lev, 64 if l_tot <= 4 else (32 if l_tot <= 16 else 16))
        ref_cpu = logits_esparsos_poda2_topk_pp_np(
            h_np,
            w_np,
            poda["q8"],
            poda["escala"],
            poda["cota"],
            tk_np,
            pp_np,
            greedy_por_req=gr_np.astype(bool),
            slot_ids_por_req=slots_np,
            n_slots=n_slots,
            tokens_vistos_por_req=[vistos_map[b] for b in range(b_cfg)],
            ids_spec_por_req=ids_spec_np,
            t_passo=t_cfg,
            usar_ancora_zero=True,
            n_blks=n_blks_poda,
            n_split=n_split_esp,
            n_blks_lev=n_blks_lev,
            modo_particao="flash",
        )

        if 9 <= l_tot <= 16:
            assert n_split_esp == 32
        logits_gpu_u16 = logits_esp_g.view(t.int16).cpu().numpy().view(np.uint16)
        np.testing.assert_array_equal(max_vals_esp_g.cpu().numpy(), ref_cpu["max_vals_blks"])
        for tok in range(l_tot):
            b = tok // t_cfg
            k_ef = 1 if gr_np[b] != 0 else int(tk_np[b])
            ch_ref = rne_bf16_chave_np(ref_cpu["logits_f32"][tok])
            lim_k = np.sort(ch_ref)[::-1][k_ef - 1]
            cols_k = np.flatnonzero(ch_ref >= lim_k)
            np.testing.assert_array_equal(logits_gpu_u16[tok, cols_k], ref_cpu["logits_u16"][tok, cols_k])

    # 2) Teste ponta-a-ponta MTP3 Lote Misto (B=4, T=4) com Leviathan GPU + captura CUDAGraph no Flash-Next!
    b_lev, t_lev = 4, 4
    l_lev = b_lev * t_lev
    h_lev_np = rne_bf16_f32_np(rng.standard_normal((l_lev, k_hid), dtype=np.float32) * np.float32(0.75))
    h_lev_g = t.from_numpy(rne_bf16_u16_np(h_lev_np).view(np.int16)).to(device=disp).view(t.bfloat16).contiguous()

    p0_row, f0 = _empacotar_params_fn_u32(0.0, 1.0, 0.0, 0, 501)
    p1_row, f1 = _empacotar_params_fn_u32(0.7, 0.9, 0.02, 20, 502)
    p2_row, f2 = _empacotar_params_fn_u32(1.0, 0.95, 0.0, 64, 503)
    p3_row, _ = _empacotar_params_fn_u32(0.8, 1.0, 0.0, 20, 504)

    params_g = t.from_numpy(np.asarray([p0_row, p1_row, p2_row, p3_row], dtype=np.uint32).view(np.int32)).to(device=disp).contiguous()
    flags_g = t.from_numpy(np.asarray([f0, f1, f2, 0], dtype=np.uint32).view(np.int32)).to(device=disp).contiguous()
    slots_lev_g = t.tensor([0, 1, 2, -1], dtype=t.int32, device=disp)
    pp_lev_g = t.tensor([0.5, 1.5, -0.5, 0.0], dtype=t.float32, device=disp)
    vistos_lev = {0: {3, 6, 9}, 1: {12, 24, 36, 48}, 2: {11, 22, 33}}
    bits_lev_g = t.from_numpy(_construir_bitmask_presenca_u32(vistos_lev, n_slots, vocab).view(np.int32)).to(device=disp)
    ids_tgt_g = t.from_numpy(rng.integers(0, vocab, size=(l_lev,), dtype=np.int32)).to(device=disp)
    pos_g = t.tensor([64, 128, 256, 0], dtype=t.int32, device=disp)

    tile_sup_g = t.empty((l_lev, n_tiles), dtype=t.float32, device=disp)
    wave_lmax_g = t.empty((l_lev, n_blks_poda * 16), dtype=t.float32, device=disp)
    cand_tiles_g = t.empty((l_lev, n_tiles), dtype=t.int32, device=disp)
    cand_cnt_g = t.empty((l_lev,), dtype=t.int32, device=disp)

    logits_esp_g = t.empty((l_lev, vocab), dtype=t.bfloat16, device=disp)
    max_esp_g = t.empty((l_lev, n_blks_lev), dtype=t.float32, device=disp)
    logits_den_g = t.empty((l_lev, vocab), dtype=t.bfloat16, device=disp)
    max_den_g = t.empty((l_lev, n_blks_lev), dtype=t.float32, device=disp)

    hist_g = t.empty((l_lev, 65536), dtype=t.int32, device=disp)
    scr_g = t.empty((b_lev, 8), dtype=t.int32, device=disp)
    alvos_esp_g = t.empty((l_lev,), dtype=t.int32, device=disp)
    aceitos_esp_g = t.empty((b_lev,), dtype=t.int32, device=disp)
    alvos_den_g = t.empty((l_lev,), dtype=t.int32, device=disp)
    aceitos_den_g = t.empty((b_lev,), dtype=t.int32, device=disp)
    dsync_g = t.empty((l_lev,), dtype=t.int32, device=disp)
    pd1_g = t.empty((b_lev,), dtype=t.int32, device=disp)
    pd2_g = t.empty((b_lev,), dtype=t.int32, device=disp)

    s_cap = t.cuda.Stream(device=disp)
    t.cuda.synchronize(disp)
    with t.cuda.stream(s_cap):
        s_ptr = ctypes.c_void_p(s_cap.cuda_stream)
        for _ in range(2):
            assert lib.mk_fn_lm_head_poda2_topk_logits_bf16(
                ctypes.c_void_p(h_lev_g.data_ptr()), ctypes.c_void_p(q8_emp_gpu.data_ptr()),
                ctypes.c_void_p(esc_gpu.data_ptr()), ctypes.c_void_p(cota_gpu.data_ptr()),
                ctypes.c_void_p(w_gpu.data_ptr()), ctypes.c_void_p(tile_sup_g.data_ptr()),
                ctypes.c_void_p(wave_lmax_g.data_ptr()), ctypes.c_void_p(cand_tiles_g.data_ptr()),
                ctypes.c_void_p(cand_cnt_g.data_ptr()), ctypes.c_void_p(logits_esp_g.data_ptr()),
                ctypes.c_void_p(max_esp_g.data_ptr()), ctypes.c_void_p(slots_lev_g.data_ptr()),
                ctypes.c_void_p(params_g.data_ptr()), ctypes.c_void_p(flags_g.data_ptr()),
                None, None, ctypes.c_void_p(bits_lev_g.data_ptr()), ctypes.c_void_p(ids_tgt_g.data_ptr()),
                t_lev, 1, ctypes.c_void_p(pp_lev_g.data_ptr()), b_lev, t_lev, n_slots, vocab, s_ptr,
            ) == 0
            assert lib.mk_fn_amostrar_leviathan_preparar_draft_lote(
                ctypes.c_void_p(logits_esp_g.data_ptr()), ctypes.c_void_p(max_esp_g.data_ptr()),
                ctypes.c_void_p(hist_g.data_ptr()), ctypes.c_void_p(ids_tgt_g.data_ptr()),
                ctypes.c_void_p(pos_g.data_ptr()), ctypes.c_void_p(params_g.data_ptr()),
                ctypes.c_void_p(flags_g.data_ptr()), ctypes.c_void_p(scr_g.data_ptr()),
                ctypes.c_void_p(alvos_esp_g.data_ptr()), ctypes.c_void_p(aceitos_esp_g.data_ptr()),
                ctypes.c_void_p(dsync_g.data_ptr()), ctypes.c_void_p(pd1_g.data_ptr()),
                ctypes.c_void_p(pd2_g.data_ptr()), b_lev, vocab, 4096, s_ptr,
            ) == 0
        grafo = t.cuda.CUDAGraph()
        with t.cuda.graph(grafo, stream=s_cap):
            assert lib.mk_fn_lm_head_poda2_topk_logits_bf16(
                ctypes.c_void_p(h_lev_g.data_ptr()), ctypes.c_void_p(q8_emp_gpu.data_ptr()),
                ctypes.c_void_p(esc_gpu.data_ptr()), ctypes.c_void_p(cota_gpu.data_ptr()),
                ctypes.c_void_p(w_gpu.data_ptr()), ctypes.c_void_p(tile_sup_g.data_ptr()),
                ctypes.c_void_p(wave_lmax_g.data_ptr()), ctypes.c_void_p(cand_tiles_g.data_ptr()),
                ctypes.c_void_p(cand_cnt_g.data_ptr()), ctypes.c_void_p(logits_esp_g.data_ptr()),
                ctypes.c_void_p(max_esp_g.data_ptr()), ctypes.c_void_p(slots_lev_g.data_ptr()),
                ctypes.c_void_p(params_g.data_ptr()), ctypes.c_void_p(flags_g.data_ptr()),
                None, None, ctypes.c_void_p(bits_lev_g.data_ptr()), ctypes.c_void_p(ids_tgt_g.data_ptr()),
                t_lev, 1, ctypes.c_void_p(pp_lev_g.data_ptr()), b_lev, t_lev, n_slots, vocab, s_ptr,
            ) == 0
            assert lib.mk_fn_amostrar_leviathan_preparar_draft_lote(
                ctypes.c_void_p(logits_esp_g.data_ptr()), ctypes.c_void_p(max_esp_g.data_ptr()),
                ctypes.c_void_p(hist_g.data_ptr()), ctypes.c_void_p(ids_tgt_g.data_ptr()),
                ctypes.c_void_p(pos_g.data_ptr()), ctypes.c_void_p(params_g.data_ptr()),
                ctypes.c_void_p(flags_g.data_ptr()), ctypes.c_void_p(scr_g.data_ptr()),
                ctypes.c_void_p(alvos_esp_g.data_ptr()), ctypes.c_void_p(aceitos_esp_g.data_ptr()),
                ctypes.c_void_p(dsync_g.data_ptr()), ctypes.c_void_p(pd1_g.data_ptr()),
                ctypes.c_void_p(pd2_g.data_ptr()), b_lev, vocab, 4096, s_ptr,
            ) == 0
        grafo.replay()
    s_cap.synchronize()

    s_main = ctypes.c_void_p(stream)
    assert lib.mk_fn_lm_head_logits_bf16(
        ctypes.c_void_p(h_lev_g.data_ptr()), ctypes.c_void_p(w_gpu.data_ptr()),
        ctypes.c_void_p(logits_den_g.data_ptr()), ctypes.c_void_p(max_den_g.data_ptr()),
        l_lev, vocab, s_main,
    ) == 0
    assert lib.mk_fn_aplicar_presence_penalty_lote_bf16(
        ctypes.c_void_p(logits_den_g.data_ptr()), ctypes.c_void_p(max_den_g.data_ptr()),
        ctypes.c_void_p(bits_lev_g.data_ptr()), ctypes.c_void_p(ids_tgt_g.data_ptr()),
        ctypes.c_void_p(slots_lev_g.data_ptr()), ctypes.c_void_p(pp_lev_g.data_ptr()),
        b_lev, t_lev, n_slots, vocab, s_main,
    ) == 0
    assert lib.mk_fn_amostrar_leviathan_preparar_draft_lote(
        ctypes.c_void_p(logits_den_g.data_ptr()), ctypes.c_void_p(max_den_g.data_ptr()),
        ctypes.c_void_p(hist_g.data_ptr()), ctypes.c_void_p(ids_tgt_g.data_ptr()),
        ctypes.c_void_p(pos_g.data_ptr()), ctypes.c_void_p(params_g.data_ptr()),
        ctypes.c_void_p(flags_g.data_ptr()), ctypes.c_void_p(scr_g.data_ptr()),
        ctypes.c_void_p(alvos_den_g.data_ptr()), ctypes.c_void_p(aceitos_den_g.data_ptr()),
        ctypes.c_void_p(dsync_g.data_ptr()), ctypes.c_void_p(pd1_g.data_ptr()),
        ctypes.c_void_p(pd2_g.data_ptr()), b_lev, vocab, 4096, s_main,
    ) == 0
    t.cuda.synchronize(disp)

    np.testing.assert_array_equal(aceitos_esp_g.cpu().numpy()[:3], aceitos_den_g.cpu().numpy()[:3])
    np.testing.assert_array_equal(alvos_esp_g.cpu().numpy()[:12], alvos_den_g.cpu().numpy()[:12])

    # 3) Fail-loud D-R32-1 com pp = NaN no replay do CUDAGraph (sincronizando stream padrão -> s_cap, A19)!
    pp_lev_g[2] = float("nan")
    s_cap.wait_stream(t.cuda.current_stream(disp))
    with t.cuda.stream(s_cap):
        grafo.replay()
    s_cap.synchronize()
    assert int(aceitos_esp_g[2].item()) == 0
    assert int(alvos_esp_g[8].item()) == -1


def test_roteamento_limiar_max_l_poda2_topk_qwen4_e_flash(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida os limiares adaptativos padrão (`L <= 16` no `Qwen4` e `L <= 8` no `Flash-Next`) de `*_LM_HEAD_PODA2_TOPK_MAX_L`.

    @param monkeypatch Utilitário de isolamento de variáveis de ambiente do `pytest`.
    @return None
    @llmdoc Confirma que `CABECA-PODA Top-K` permanece ativa até `L <= 16` no `Qwen4` (`B=1..4` MTP3 e `B=1..2` DFlash2 `T=8`)
        e até `L <= 8` no `Flash-Next` (`B=1..2` MTP3 e `B=1` DFlash2 `T=8`), cedendo ao GEMM 2D MFMA BF16 acima do limiar,
        aceitando overrides explícitos `MAX_L=8`/`16`/`32` e falhando fail-loud (`ValueError`) em configurações inválidas.
    """
    from redline.engine.flash_next_engine import MotorStandaloneMI300
    from redline.engine.qwen4_engine import MotorQwen4MI300

    class _LibStubQ4:
        mk_q4_lm_head_poda2_topk_logits_bf16 = object()

    class _LibStubFn:
        mk_fn_lm_head_poda2_topk_logits_bf16 = object()

    q4 = object.__new__(MotorQwen4MI300)
    q4._usar_lm_head_poda2 = True
    q4._lib_dec = _LibStubQ4()
    q4._lm_head_poda2 = {"q8": object(), "escala": object(), "cota": object()}
    q4.pesos_gpu = {"lm_head.weight": object()}
    q4._buf_poda_tile_sup = object()
    q4._buf_poda_wave_lmax = object()
    q4._buf_poda_cand_tiles = object()
    q4._buf_poda_cand_cnt = object()

    fn = object.__new__(MotorStandaloneMI300)
    fn._flash_hipgraph_poda2 = True
    fn._lib_flash_decode = _LibStubFn()
    fn.pesos_gpu = {
        "lm_head.weight": object(),
        "lm_head.poda.q8": object(),
        "lm_head.poda.escala": object(),
        "lm_head.poda.cota": object(),
    }
    bufs_fn = {
        "lm_poda_tile_sup": object(),
        "lm_poda_wave_lmax": object(),
        "lm_poda_cand_tiles": object(),
        "lm_poda_cand_cnt": object(),
    }
    fn._hg_bufs = bufs_fn

    for var in (
        "QWEN4_LM_HEAD_PODA2_TOPK",
        "QWEN4_LM_HEAD_PODA2_TOPK_MAX_L",
        "FLASH_LM_HEAD_PODA2_TOPK",
        "FLASH_LM_HEAD_PODA2_TOPK_MAX_L",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Padrão (`MAX_L = 16` no Qwen4, `MAX_L = 8` no Flash-Next).
    for l_q4 in (1, 4, 8, 12, 16):
        assert q4._tem_poda2_topk_hip_qwen4(l_q4) is True
    for l_q4_off in (20, 24, 32):
        assert q4._tem_poda2_topk_hip_qwen4(l_q4_off) is False
    for l_fn in (1, 4, 8):
        assert fn._tem_poda2_topk_hip_flash(bufs_fn, l_fn) is True
    for l_fn_off in (12, 16, 20, 32):
        assert fn._tem_poda2_topk_hip_flash(bufs_fn, l_fn_off) is False

    # 1b. Overrides explícitos (`MAX_L = 8` no Qwen4 e `MAX_L = 16` no Flash-Next).
    monkeypatch.setenv("QWEN4_LM_HEAD_PODA2_TOPK_MAX_L", "8")
    monkeypatch.setenv("FLASH_LM_HEAD_PODA2_TOPK_MAX_L", "16")
    assert q4._tem_poda2_topk_hip_qwen4(8) is True
    assert q4._tem_poda2_topk_hip_qwen4(12) is False
    assert fn._tem_poda2_topk_hip_flash(bufs_fn, 16) is True
    assert fn._tem_poda2_topk_hip_flash(bufs_fn, 20) is False

    # 2. Override explícito (`MAX_L = 32`): habilita até B=8 (L=32).
    monkeypatch.setenv("QWEN4_LM_HEAD_PODA2_TOPK_MAX_L", "32")
    monkeypatch.setenv("FLASH_LM_HEAD_PODA2_TOPK_MAX_L", "32")
    assert q4._tem_poda2_topk_hip_qwen4(32) is True
    assert fn._tem_poda2_topk_hip_flash(bufs_fn, 32) is True

    # 3. Desativação explícita (`*_TOPK = 0`).
    monkeypatch.setenv("QWEN4_LM_HEAD_PODA2_TOPK", "0")
    monkeypatch.setenv("FLASH_LM_HEAD_PODA2_TOPK", "0")
    assert q4._tem_poda2_topk_hip_qwen4(4) is False
    assert fn._tem_poda2_topk_hip_flash(bufs_fn, 4) is False

    # 4. Valores inválidos falham fail-loud (`ValueError`).
    monkeypatch.setenv("QWEN4_LM_HEAD_PODA2_TOPK", "1")
    monkeypatch.setenv("FLASH_LM_HEAD_PODA2_TOPK", "1")
    for inv in ("0", "-4", "abc"):
        monkeypatch.setenv("QWEN4_LM_HEAD_PODA2_TOPK_MAX_L", inv)
        with pytest.raises(ValueError):
            q4._tem_poda2_topk_hip_qwen4(4)
        monkeypatch.setenv("FLASH_LM_HEAD_PODA2_TOPK_MAX_L", inv)
        with pytest.raises(ValueError):
            fn._tem_poda2_topk_hip_flash(bufs_fn, 4)


@pytest.mark.skipif(not _tem_gpu_hip(), reason="Requires an active ROCm/HIP MI300X GPU")
def test_gpu_mi300x_dflash2_verificar_bloco_fast_skip_neginf_poda2() -> None:
    """Prova paridade `0-ULP` de `mk_dflash2_verificar_bloco_dev` sobre logits esparsos podados (`~93%` `0xFF80`).

    @return None
    @llmdoc Valida que o fast-skip de `-Inf` BF16 (`0xFF80` / pacotes `0xFF80FF80`) no histograma do verificador
        em bloco `dflash2_draft.so` produz exatamente os mesmos `tokens_aceitos`, `num_aceitos` e `ids_ancora_prox`
        que a matriz BF16 densa completa tanto em Block Verification (`modo_verif=1`) quanto Leviathan (`modo_verif=0`).
    """
    assert _torch_mod is not None
    t = _torch_mod
    arq_so = _localizar_so_com_simbolo(
        "DFLASH2_DRAFT_SO",
        ("dflash2_draft.so", "dflash2_mi300.so"),
        "mk_dflash2_verificar_bloco_dev",
    )
    if arq_so is None:
        pytest.skip("dflash2_draft.so with mk_dflash2_verificar_bloco_dev not found")

    from redline.engine.dflash2_draft import configurar_assinaturas_dflash2_hip

    lib = configurar_assinaturas_dflash2_hip(ctypes.CDLL(str(arq_so)))
    disp = t.device("cuda:0")
    stream = ctypes.c_void_p(t.cuda.current_stream(disp).cuda_stream)

    rng = np.random.default_rng(20261217)
    b_ef, t_ef, vocab, k_hid, k_cand = 1, 8, 4096, 512, 16
    w_np = rne_bf16_f32_np(rng.standard_normal((vocab, k_hid), dtype=np.float32) * np.float32(0.11))
    h_np = rne_bf16_f32_np(rng.standard_normal((b_ef * t_ef, k_hid), dtype=np.float32) * np.float32(0.85))
    poda = gerar_poda2_np(w_np)

    tk_req = np.asarray([20], dtype=np.int32)
    pp_req = np.asarray([0.5], dtype=np.float32)
    vistos_req = [set(int(x) for x in rng.choice(vocab, size=180, replace=False))]
    ids_blk_np = rng.integers(0, vocab, size=(b_ef, t_ef), dtype=np.int32)

    # Primeiro constrói os candidatos e tokens draft `ids_blk_np` do bloco a partir dos logits base,
    # para que a deduplicação especulativa `S_0 U {d_0..d_{l-1}}` da presence_penalty e o verificador
    # `mk_dflash2_verificar_bloco_dev` operem exatamente sobre os mesmos drafts verificados (A26).
    logits_base_u16 = logits_bf16_arvore_wave64_np(h_np, w_np)
    cands_np = np.zeros((b_ef, t_ef - 1, k_cand), dtype=np.int32)
    q_probs_np = np.zeros((b_ef, t_ef - 1, k_cand), dtype=np.float32)
    for passo in range(t_ef - 1):
        ch_base = rne_bf16_chave_np((logits_base_u16[passo].astype(np.uint32) << np.uint32(16)).view(np.float32))
        top16 = np.argsort(-ch_base)[:k_cand].astype(np.int32)
        cands_np[0, passo] = top16
        pesos_q = np.exp(-0.35 * np.arange(k_cand, dtype=np.float32))
        q_probs_np[0, passo] = pesos_q / np.sum(pesos_q)
        ids_blk_np[0, passo + 1] = int(top16[passo % 3])

    res_esp = logits_esparsos_poda2_topk_pp_np(
        h_np,
        w_np,
        poda["q8"],
        poda["escala"],
        poda["cota"],
        tk_req,
        pp_req,
        tokens_vistos_por_req=vistos_req,
        ids_spec_por_req=ids_blk_np.astype(np.int64),
        t_passo=t_ef,
        usar_ancora_zero=True,
        modo_particao="qwen4",
    )
    ref_den_u16 = _aplicar_presence_penalty_denso_ref_np(
        logits_base_u16,
        pp_req,
        t_passo=t_ef,
        tokens_vistos_por_req=vistos_req,
        ids_spec_por_req=ids_blk_np.astype(np.int64),
        usar_ancora_zero=True,
    )
    # Garante que há predominância real de tiles podados (-Inf = 0xFF80) exercitando o fast-skip uint4.
    frac_neginf = float(np.mean(res_esp["logits_u16"] == np.uint16(0xFF80)))
    assert frac_neginf > 0.50

    logits_esp_g = t.from_numpy(res_esp["logits_u16"].view(np.int16)).to(device=disp).view(t.bfloat16).contiguous()
    logits_den_g = t.from_numpy(ref_den_u16.view(np.int16)).to(device=disp).view(t.bfloat16).contiguous()
    ids_blk_g = t.from_numpy(ids_blk_np).to(device=disp).contiguous()
    cands_g = t.from_numpy(cands_np).to(device=disp).contiguous()
    q_probs_g = t.from_numpy(q_probs_np).to(device=disp).contiguous()
    temps_g = t.tensor([1.0], dtype=t.float32, device=disp)
    top_p_g = t.tensor([0.95], dtype=t.float32, device=disp)
    top_k_g = t.tensor([20], dtype=t.int32, device=disp)
    min_p_g = t.tensor([0.0], dtype=t.float32, device=disp)
    gmask_g = t.tensor([0], dtype=t.int32, device=disp)
    unifs_g = t.from_numpy(rng.uniform(0.01, 0.99, size=(b_ef, 2 * t_ef)).astype(np.float32)).to(device=disp).contiguous()
    pos_blk_g = t.tensor([128], dtype=t.int32, device=disp)

    hist_g = t.empty((b_ef * t_ef, 65536), dtype=t.int32, device=disp)
    aux_pc_g = t.empty((b_ef * t_ef, k_cand), dtype=t.float32, device=disp)
    aux_tk_g = t.empty((b_ef * t_ef, 4), dtype=t.int32, device=disp)
    aux_pd_g = t.empty((b_ef * t_ef,), dtype=t.float32, device=disp)

    for modo_verif in (0, 1):
        saidas: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for mat_g in (logits_esp_g, logits_den_g):
            toks_out = t.full((b_ef, t_ef), -1, dtype=t.int32, device=disp)
            nacc_out = t.zeros((b_ef,), dtype=t.int32, device=disp)
            anc_out = t.zeros((b_ef,), dtype=t.int32, device=disp)
            pctx_out = t.zeros((b_ef,), dtype=t.int32, device=disp)
            pblk_out = t.zeros((b_ef,), dtype=t.int32, device=disp)
            np_out = t.zeros((b_ef,), dtype=t.int32, device=disp)
            err_out = t.zeros((b_ef,), dtype=t.int32, device=disp)
            rc = lib.mk_dflash2_verificar_bloco_dev(
                ctypes.c_void_p(mat_g.data_ptr()),
                ctypes.c_void_p(ids_blk_g.data_ptr()),
                ctypes.c_void_p(cands_g.data_ptr()),
                ctypes.c_void_p(q_probs_g.data_ptr()),
                ctypes.c_void_p(temps_g.data_ptr()),
                ctypes.c_void_p(top_p_g.data_ptr()),
                ctypes.c_void_p(top_k_g.data_ptr()),
                ctypes.c_void_p(min_p_g.data_ptr()),
                ctypes.c_void_p(gmask_g.data_ptr()),
                ctypes.c_void_p(unifs_g.data_ptr()),
                ctypes.c_void_p(pos_blk_g.data_ptr()),
                ctypes.c_void_p(hist_g.data_ptr()),
                ctypes.c_void_p(aux_pc_g.data_ptr()),
                ctypes.c_void_p(aux_tk_g.data_ptr()),
                ctypes.c_void_p(aux_pd_g.data_ptr()),
                ctypes.c_void_p(toks_out.data_ptr()),
                ctypes.c_void_p(nacc_out.data_ptr()),
                ctypes.c_void_p(anc_out.data_ptr()),
                ctypes.c_void_p(pctx_out.data_ptr()),
                ctypes.c_void_p(pblk_out.data_ptr()),
                ctypes.c_void_p(np_out.data_ptr()),
                ctypes.c_void_p(err_out.data_ptr()),
                b_ef,
                t_ef,
                vocab,
                k_cand,
                modo_verif,
                stream,
            )
            assert rc == 0
            t.cuda.synchronize(disp)
            assert int(err_out[0].item()) == 0
            saidas.append(
                (
                    toks_out.cpu().numpy(),
                    nacc_out.cpu().numpy(),
                    anc_out.cpu().numpy(),
                    pblk_out.cpu().numpy(),
                )
            )
        for arr_esp, arr_den in zip(saidas[0], saidas[1]):
            np.testing.assert_array_equal(arr_esp, arr_den)

