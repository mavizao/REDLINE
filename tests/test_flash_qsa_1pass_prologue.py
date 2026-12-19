#!/usr/bin/env python3
"""Testes CPU do vencedor `T6-Flash` (Onda 2 B=1: QSA Curto 1-Pass em `B=1` + Prólogo MTP3 Fundido).

@package redline.tests.test_flash_qsa_1pass_prologue
@llmdoc Suíte 100% CPU (sem GPU) que valida:
        1) Contrato estático ABI v8 (`39` símbolos obrigatórios + `4` opcionais = `43` exports), pureza ISA
           (`0 __shfl`, `0 ds_bpermute`, `0 #if MK_*`, `0 -fast`, `0 ler_flag_env_flash`, ausência de
           `T2a`/`T2b` podados) e limites LDS `Occ=2/4`;
        2) Bijeção de swizzle XCD-8, contrato matemático independente contra referência PyTorch FP32
           (`<= 1 ULP BF16` + D-R32-1 `NaN`/`+Inf`/`-Inf`/`pos_ini < 0` em `T6a` e guarda OOB A4 `0x7FC0`
           em `T6b`) e ancoragem estática literal no fonte `.hip` (prova 0-ULP bit-exata em GPU é validada
           em silício `EXACT(512t)`);
        3) Flags opt-out fail-loud (`FLASH_QSA_CURTO_1PASS`, `FLASH_MTP_PROLOGO_FUNDIDO`) e despacho real no
           `MotorStandaloneMI300` — incluindo a restrição crítica provada em silício: QSA curto 1-pass
           (`eh_longo_hip == -1`) ativo SOMENTE em `B == 1` (`B >= 2` preserva Split-KV `eh_longo_hip == 0`).
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from redline.engine.flash_next_engine import (
    BUDGET_QSA_GRUPOS,
    FLASH_DECODE_ABI_VERSAO,
    GDN_Z_DIM_QWEN38,
    HC_LARGURA_QWEN38,
    HC_RAMOS,
    OCULTO_QWEN38,
    QSA_IDX_QWEN38,
    QSA_QKV_QWEN38,
    SIMBOLOS_FLASH_DECODE_ABI_V7,
    SIMBOLOS_FLASH_DECODE_ABI_V8,
    MotorStandaloneMI300,
    _configurar_assinaturas_flash_decode,
    _interpretar_flag_bool_flash,
)

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_HIP_FLASH = RAIZ / "kernels" / "gfx942" / "flash_decode.hip"
K_QSA_ESCALA_LOG2E = 0.0625 * 1.4426950408889634


def _remover_comentarios_cpp(texto: str) -> str:
    """Remove comentários de bloco e de linha de código C++/HIP."""
    sem_bloco = re.sub(r"/\*.*?\*/", "", texto, flags=re.S)
    return re.sub(r"//[^\n]*", "", sem_bloco)


def _extrair_corpo_funcao(codigo: str, assinatura: str) -> str:
    """Extrai o corpo entre chaves correspondente à primeira ocorrência de `assinatura`."""
    idx = codigo.index(assinatura)
    abre = codigo.index("{", idx)
    prof = 0
    for pos in range(abre, len(codigo)):
        ch = codigo[pos]
        if ch == "{":
            prof += 1
        elif ch == "}":
            prof -= 1
            if prof == 0:
                return codigo[idx : pos + 1]
    raise AssertionError(f"Chave de fechamento ausente para {assinatura}")


def _swizzle_xcd8_linear(wg_id: int, total_wg: int) -> int:
    """Espelho exato de `swizzle_xcd8_linear` em `flash_decode_aux.hip`."""
    if total_wg <= 8:
        return wg_id
    xcd = wg_id & 7
    local = wg_id >> 3
    base = total_wg >> 3
    rem = total_wg & 7
    offset = xcd * base + min(xcd, rem)
    return offset + local


def _f32_para_bf16_u16(x: float) -> int:
    """Converte FP32 para BF16 RNE (`uint16`), espelhando `f32_para_bf16_rne`."""
    if math.isnan(x):
        return 0x7FC0
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    exp = (u >> 23) & 0xFF
    if exp == 0xFF:
        return (u >> 16) & 0xFFFF
    round_bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + round_bias) >> 16) & 0xFFFF


def _bf16_u16_para_f32(b: int) -> float:
    """Converte BF16 (`uint16`) para FP32 exato."""
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def _f32_bf16_rne(x: float) -> float:
    """Arredonda FP32 para o valor representável em BF16 RNE."""
    return _bf16_u16_para_f32(_f32_para_bf16_u16(x))


def _fmax_prop_nan(a: float, b: float) -> float:
    """Espelho exato de `fmax_propagar_nan_f32`."""
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return a if a >= b else b


def _dist_ulp_bf16(u1: int, u2: int) -> int:
    """Calcula a distância em ULPs BF16 entre dois padrões finitos `uint16` (tratando `+0.0 == -0.0`)."""
    if (u1 & 0x7FFF) == 0 and (u2 & 0x7FFF) == 0:
        return 0
    s1 = (0x8000 - (u1 & 0x7FFF)) if (u1 & 0x8000) else (0x8000 + (u1 & 0x7FFF))
    s2 = (0x8000 - (u2 & 0x7FFF)) if (u2 & 0x8000) else (0x8000 + (u2 & 0x7FFF))
    return abs(s1 - s2)


def _max_ulp_bf16_tensores(a: torch.Tensor, b: torch.Tensor) -> int:
    """Retorna a divergência máxima em ULPs BF16 entre dois tensores BF16 finitos de mesma forma."""
    ua = a.contiguous().view(torch.uint16).reshape(-1).tolist()
    ub = b.contiguous().view(torch.uint16).reshape(-1).tolist()
    assert len(ua) == len(ub)
    return max((_dist_ulp_bf16(x, y) for x, y in zip(ua, ub)), default=0)


def _reduzir_soma_wave64_f32(vals_256: torch.Tensor) -> torch.Tensor:
    """Emula a redução em árvore DPP `reduzir_soma_wave64` sobre 4 waves64 em FP32, retornando `lds_s[4]`."""
    w = vals_256.to(torch.float32).view(4, 64)
    for _ in range(6):
        w = w[:, 0::2] + w[:, 1::2]
    return w.squeeze(-1)


class _FnStub:
    """Stub gravador de chamadas e assinaturas `ctypes` para testes CPU."""

    def __init__(self, nome: str, retorno: int = 0) -> None:
        self.nome = nome
        self.retorno = retorno
        self.argtypes: list[Any] | None = None
        self.restype: Any = None
        self.chamadas: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> int:
        self.chamadas.append(args)
        return self.retorno


def _criar_lib_v8(abi: int = FLASH_DECODE_ABI_VERSAO, omitir: tuple[str, ...] = ()) -> Any:
    """Cria objeto stub completo compatível com ABI v8 (`39` símbolos obrigatórios + opcional `sk2`)."""
    ns = SimpleNamespace()
    for nome in SIMBOLOS_FLASH_DECODE_ABI_V8:
        if nome in omitir:
            continue
        ret = abi if nome == "mk_fn_decode_abi_versao" else 0
        setattr(ns, nome, _FnStub(nome, retorno=ret))
    setattr(ns, "mk_fn_out_proj_hc_injetar_sk2_bf16", _FnStub("mk_fn_out_proj_hc_injetar_sk2_bf16", retorno=0))
    return ns


# =================================================================================================
# 1. Contrato estático ABI v8 (`T6-Flash`, sem `T2a`/`T2b`), pureza ISA e assinaturas ctypes
# =================================================================================================


def test_t6_flash_abi_v8_e_pureza_hip() -> None:
    """Valida ABI v8 (39 símbolos obrigatórios + 4 opcionais = 43 exports), poda de T2a/T2b, pureza ISA e contratos T6.

    @return None
    @llmdoc Confere unicidade e cobertura 1:1 dos 43 exports `extern "C"` de `flash_decode.hip` e guardas estáticas T6.
    """
    assert FLASH_DECODE_ABI_VERSAO == 8
    assert len(SIMBOLOS_FLASH_DECODE_ABI_V7) == 38
    assert len(SIMBOLOS_FLASH_DECODE_ABI_V8) == 39
    assert set(SIMBOLOS_FLASH_DECODE_ABI_V7).issubset(set(SIMBOLOS_FLASH_DECODE_ABI_V8))
    assert "mk_fn_draft_prologo_embed_norms_bf16" in SIMBOLOS_FLASH_DECODE_ABI_V8
    assert "mk_fn_hc_norm_down_silu_l8_bf16" not in SIMBOLOS_FLASH_DECODE_ABI_V8
    assert "mk_fn_hc_up_mix_inject_320_bf16" not in SIMBOLOS_FLASH_DECODE_ABI_V8

    texto = CAMINHO_HIP_FLASH.read_text(encoding="utf-8")
    limpo = _remover_comentarios_cpp(texto)

    assert "kFlashDecodeAbiVersao = 8u" in limpo
    exports = re.findall(r'extern\s+"C"\s+(?:int|uint32_t)\s+(mk_fn_[a-zA-Z0-9_]+)\s*\(', limpo)
    assert len(exports) == 43
    assert len(set(exports)) == 43
    assert set(exports) == set(SIMBOLOS_FLASH_DECODE_ABI_V8) | {
        "mk_fn_out_proj_hc_injetar_sk2_bf16",
        "mk_fn_aplicar_presence_penalty_lote_bf16",
        "mk_fn_marcar_presenca_aceitos_lote",
        "mk_fn_lm_head_poda2_topk_logits_bf16",
    }

    # Perdedores podados (`T2a`/`T2b`) ausentes do código compilável
    for podado in (
        "kernel_fn_hc_norm_down_mfma_w8_n16_l8_bf16",
        "kernel_fn_hc_up_mix_inject_mfma_sk4_n8_w8_bf16",
        "mk_fn_hc_norm_down_silu_l8_bf16",
        "mk_fn_hc_up_mix_inject_320_bf16",
    ):
        assert podado not in limpo

    # Pureza ISA e política lossless
    assert "__shfl" not in limpo
    assert "ds_bpermute" not in limpo
    assert "#if MK_" not in limpo
    assert "#ifdef MK_" not in limpo
    assert "-fast" not in texto
    assert "ler_flag_env_flash" not in limpo
    assert "@llmdoc" in texto

    # T6a: QSA curto 1-pass (`eh_longo < 0`, Block=512, Occ=2, sem tmp_o/tmp_ml)
    corpo_qsa_1p = _extrair_corpo_funcao(limpo, "void kernel_fn_qsa_curto_1pass_gate_batched_bf16(")
    assert "lds_o[kQsaNSplit][256]" in corpo_qsa_1p
    assert "swizzle_xcd8_linear(wg_id, kQsaHq * L)" in corpo_qsa_1p
    assert "__launch_bounds__(512, 2) void kernel_fn_qsa_curto_1pass_gate_batched_bf16(" in limpo
    exp_qsa = _extrair_corpo_funcao(limpo, 'extern "C" int mk_fn_qsa_batched_bf16(')
    assert "else if (eh_longo < 0)" in exp_qsa
    assert "kernel_fn_qsa_curto_1pass_gate_batched_bf16" in exp_qsa

    # T6b: Prólogo MTP3 fundido (`embed + norm(2560) || norm(10240)`, Block=256, Occ=4)
    corpo_mtp = _extrair_corpo_funcao(limpo, "void kernel_fn_draft_prologo_embed_norms_bf16(")
    assert "0x7fc07fc0u" in corpo_mtp
    assert "__launch_bounds__(256, 4) void kernel_fn_draft_prologo_embed_norms_bf16(" in limpo
    exp_mtp = _extrair_corpo_funcao(limpo, 'extern "C" int mk_fn_draft_prologo_embed_norms_bf16(')
    assert "dim3(2u * uint32_t(L)), dim3(256)" in exp_mtp

    # Configurador ctypes fail-loud
    lib_ok = _criar_lib_v8()
    assert _configurar_assinaturas_flash_decode(lib_ok) == 8
    assert len(lib_ok.mk_fn_draft_prologo_embed_norms_bf16.argtypes) == 9
    assert lib_ok.mk_fn_draft_prologo_embed_norms_bf16.restype is ctypes.c_int

    with pytest.raises(RuntimeError, match="ABI v7, esperado v8"):
        _configurar_assinaturas_flash_decode(_criar_lib_v8(abi=7))
    with pytest.raises(RuntimeError, match="mk_fn_draft_prologo_embed_norms_bf16"):
        _configurar_assinaturas_flash_decode(_criar_lib_v8(omitir=("mk_fn_draft_prologo_embed_norms_bf16",)))


# =================================================================================================
# 2. T6-Flash: QSA Curto 1-Pass (contrato PyTorch FP32 + D-R32-1 + ancoragem `.hip`) e Prólogo MTP3
# =================================================================================================


@pytest.mark.parametrize("B,T", [(1, 1), (1, 4), (1, 8), (2, 4), (4, 4), (8, 4)])
def test_t6_qsa_1pass_swizzle_xcd8_bijeccao(B: int, T: int) -> None:
    """Prova bijeção exata do swizzle XCD-8 de `kernel_fn_qsa_curto_1pass_gate_batched_bf16`."""
    L = B * T
    total = 24 * L
    vistos: set[tuple[int, int]] = set()
    por_xcd_hkv: list[set[tuple[int, int]]] = [set() for _ in range(8)]
    per_rhkv = T * 12
    for by in range(L):
        for bx in range(24):
            wg_id = by * 24 + bx
            swz = _swizzle_xcd8_linear(wg_id, total)
            rhkv = swz // per_rhkv
            rem = swz - rhkv * per_rhkv
            req = rhkv >> 1
            hkv = rhkv & 1
            j_tok = rem // 12
            g = rem - j_tok * 12
            q = req * T + j_tok
            head = hkv * 12 + g
            assert 0 <= q < L and 0 <= head < 24
            vistos.add((q, head))
            por_xcd_hkv[wg_id & 7].add((req, hkv))
    assert len(vistos) == total
    if (B, T) == (4, 4):
        assert all(len(s) == 1 for s in por_xcd_hkv)


_LIBM_FMA = ctypes.CDLL("libm.so.6")
_LIBM_FMA.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_LIBM_FMA.fmaf.restype = ctypes.c_float


def _emular_qsa_curto_1pass_flash(
    q_vec: list[int],
    k_seq: list[list[int]],
    v_seq: list[list[int]],
    gate_vec: list[int],
    pos_ini_s: int,
    j_tok: int,
    pag_stride: int,
) -> list[int]:
    """Emula em CPU o algoritmo intra-CTA de 16 splits de `kernel_fn_qsa_curto_1pass_gate_batched_bf16`."""
    D = len(q_vec)
    pos_ini = pos_ini_s if pos_ini_s > 0 else 0
    pos_q = pos_ini + j_tok
    max_toks_pag = pag_stride << 4
    total_toks_bruto = 0 if pos_ini_s < 0 else (pos_q + 1)
    total_toks = min(total_toks_bruto, max_toks_pag)
    n_splits_ativos = (
        1
        if total_toks < 16
        else (2 if total_toks < 32 else (4 if total_toks < 64 else (8 if total_toks < 128 else 16)))
    )

    lds_m = [float("-inf")] * 16
    lds_l = [0.0] * 16
    lds_o: list[list[float]] = [[float("nan")] * D for _ in range(16)]

    fmaf_c = _LIBM_FMA.fmaf
    q_reg = [_bf16_u16_para_f32(q_vec[d]) * K_QSA_ESCALA_LOG2E for d in range(D)]
    for split in range(16):
        if split >= n_splits_ativos:
            continue
        tok_ini = (total_toks * split) // n_splits_ativos
        tok_fim = (total_toks * (split + 1)) // n_splits_ativos
        if tok_ini >= tok_fim:
            continue

        o_reg = [0.0] * D
        m_reg = float("-inf")
        l_reg = 0.0
        for tok in range(tok_ini, tok_fim):
            kf = [_bf16_u16_para_f32(k_seq[tok][d]) for d in range(D)]
            vf = [_bf16_u16_para_f32(v_seq[tok][d]) for d in range(D)]
            dot = 0.0
            for d in range(D):
                dot = float(fmaf_c(q_reg[d], kf[d], dot))
            m_prev = m_reg
            m_raw = _fmax_prop_nan(m_prev, dot)
            eh_inv = math.isnan(m_raw) or (math.isinf(dot) and dot > 0.0)
            m_new = float("nan") if eh_inv else m_raw
            r_sc = float("nan") if eh_inv else (0.0 if m_prev == float("-inf") else math.pow(2.0, m_prev - m_new))
            p = (
                float("nan")
                if eh_inv
                else (0.0 if (dot == float("-inf") and m_new == float("-inf")) else math.pow(2.0, dot - m_new))
            )
            m_reg = m_new
            l_reg = float(fmaf_c(l_reg, r_sc, p))
            for d in range(D):
                o_reg[d] = float(fmaf_c(o_reg[d], r_sc, p * vf[d]))

        if math.isnan(l_reg) or l_reg > 0.0:
            lds_o[split] = o_reg
        lds_m[split] = m_reg
        lds_l[split] = l_reg

    algum_nan = any(math.isnan(lds_m[s]) or math.isnan(lds_l[s]) for s in range(16))
    ativos = [lds_l[s] > 0.0 for s in range(16)]
    m_glob = float("-inf")
    for s in range(16):
        val = lds_m[s] if ativos[s] else float("-inf")
        m_glob = _fmax_prop_nan(m_glob, val)
    ws = [math.pow(2.0, lds_m[s] - m_glob) if ativos[s] else 0.0 for s in range(16)]
    algum_w_nan = any(ativos[s] and math.isnan(ws[s]) for s in range(16))
    l_tot = sum(ws[s] * lds_l[s] for s in range(16) if ativos[s])
    tem_nan = algum_nan or algum_w_nan or math.isnan(m_glob) or math.isnan(l_tot) or (l_tot == 0.0)
    inv_l = float("nan") if tem_nan else (1.0 / l_tot)

    out_u16: list[int] = []
    for d in range(D):
        o_val = 0.0
        if not tem_nan:
            for s in range(16):
                if ativos[s]:
                    o_val = float(fmaf_c(ws[s], lds_o[s][d], o_val))
        a_bf = _f32_bf16_rne(o_val * inv_l)
        g_raw = _bf16_u16_para_f32(gate_vec[d])
        sig = 1.0 / (1.0 + math.exp(-g_raw))
        out_u16.append(_f32_para_bf16_u16(a_bf * sig))
    return out_u16


def _referencia_qsa_pytorch_fp32(
    q_u16: list[int],
    k_u16: list[list[int]],
    v_u16: list[list[int]],
    gate_u16: list[int],
    pos_ini_s: int,
    j_tok: int,
    pag_stride: int,
) -> list[int]:
    """Referência independente PyTorch FP32 (`Q @ K.T * 0.0625 -> softmax -> @ V * sigmoid(gate)` + D-R32-1)."""
    D = len(q_u16)
    max_toks_pag = pag_stride << 4
    total_toks = 0 if pos_ini_s < 0 else min((pos_ini_s if pos_ini_s > 0 else 0) + j_tok + 1, max_toks_pag)
    if total_toks == 0:
        return [0x7FC0] * D

    q_f32 = torch.tensor(q_u16, dtype=torch.uint16).view(torch.bfloat16).float()
    k_f32 = torch.tensor(k_u16[:total_toks], dtype=torch.uint16).view(torch.bfloat16).float()
    v_f32 = torch.tensor(v_u16[:total_toks], dtype=torch.uint16).view(torch.bfloat16).float()
    gate_f32 = torch.tensor(gate_u16, dtype=torch.uint16).view(torch.bfloat16).float()

    scores = torch.matmul(k_f32, q_f32) * 0.0625
    if torch.isnan(scores).any() or torch.isposinf(scores).any():
        return [0x7FC0] * D
    probs = torch.softmax(scores, dim=0)
    if torch.isnan(probs).any():
        return [0x7FC0] * D
    attn_bf = torch.matmul(probs, v_f32).to(torch.bfloat16).float()
    out_bf = (attn_bf * torch.sigmoid(gate_f32)).to(torch.bfloat16)
    return out_bf.view(torch.uint16).tolist()


@pytest.mark.parametrize("pos_ini_s", [-1, 0, 7, 15, 31, 63, 127, 255, 511])
def test_t6_qsa_1pass_paridade_bit_exata_e_dr32_1(pos_ini_s: int) -> None:
    """Ancora `kernel_fn_qsa_curto_1pass_gate_batched_bf16` no `.hip` e valida o emulador `libm.fmaf` contra PyTorch FP32 (`<= 1 ULP`) e D-R32-1.

    A execução direta dos binários compilados `mk_fn_qsa_batched_bf16` (`eh_longo = -1` vs `0`) e
    `mk_fn_draft_prologo_embed_norms_bf16` vs `mk_fn_gemma_rmsnorm_bf16` na GPU MI300X roda em
    `test_t6_qsa_1pass_e_prologo_mtp3_gpu_real` abaixo.
    """
    if pos_ini_s == -1:
        test_t6_qsa_1pass_ancoragem_estatica_hip()
    g = torch.Generator().manual_seed(6000 + max(pos_ini_s, 0))
    D = 16
    n_tok = max(pos_ini_s + 2, 16)
    q_u16 = (torch.randn((D,), generator=g) * 0.5).to(torch.bfloat16).view(torch.uint16).tolist()
    k_u16 = (torch.randn((n_tok, D), generator=g) * 0.5).to(torch.bfloat16).view(torch.uint16).tolist()
    v_u16 = (torch.randn((n_tok, D), generator=g) * 0.5).to(torch.bfloat16).view(torch.uint16).tolist()
    gate_u16 = (torch.randn((D,), generator=g) * 0.5).to(torch.bfloat16).view(torch.uint16).tolist()

    out_1p = _emular_qsa_curto_1pass_flash(q_u16, k_u16, v_u16, gate_u16, pos_ini_s, 0, pag_stride=64)
    out_ref = _referencia_qsa_pytorch_fp32(q_u16, k_u16, v_u16, gate_u16, pos_ini_s, 0, pag_stride=64)
    if pos_ini_s < 0:
        assert all(v == 0x7FC0 for v in out_1p)
        assert all(v == 0x7FC0 for v in out_ref)
    else:
        assert max(_dist_ulp_bf16(a, b) for a, b in zip(out_1p, out_ref)) <= 1

    if pos_ini_s >= 15:
        q_pos = list(q_u16)
        q_pos[0] = 0x3F80
        for inj_u16 in (0x7F80, 0x7FC0):
            k_bad = [list(row) for row in k_u16]
            k_bad[pos_ini_s // 2][0] = inj_u16
            o1 = _emular_qsa_curto_1pass_flash(q_pos, k_bad, v_u16, gate_u16, pos_ini_s, 0, pag_stride=64)
            oref = _referencia_qsa_pytorch_fp32(q_pos, k_bad, v_u16, gate_u16, pos_ini_s, 0, pag_stride=64)
            assert all(v == 0x7FC0 for v in o1)
            assert all(v == 0x7FC0 for v in oref)
        k_neginf = [list(row) for row in k_u16]
        k_neginf[pos_ini_s // 2][0] = 0xFF80
        o1_ni = _emular_qsa_curto_1pass_flash(q_pos, k_neginf, v_u16, gate_u16, pos_ini_s, 0, pag_stride=64)
        oref_ni = _referencia_qsa_pytorch_fp32(q_pos, k_neginf, v_u16, gate_u16, pos_ini_s, 0, pag_stride=64)
        assert not any(v == 0x7FC0 for v in o1_ni)
        assert max(_dist_ulp_bf16(a, b) for a, b in zip(o1_ni, oref_ni)) <= 1


def test_t6_qsa_1pass_ancoragem_estatica_hip() -> None:
    """Ancoragem estática literal em `flash_decode.hip`: confere guardas D-R32-1 de `curto_1pass` +
    `combinar_gate<16u>` e o novo caminho padrão denso MFMA (`K1`: `kDenso=true`)."""
    limpo = _remover_comentarios_cpp(CAMINHO_HIP_FLASH.read_text(encoding="utf-8"))
    c_1p = _extrair_corpo_funcao(limpo, "void kernel_fn_qsa_curto_1pass_gate_batched_bf16(")
    c_mfma = _extrair_corpo_funcao(limpo, "void kernel_fn_qsa_splitkv_fase1_esparso_mfma_batched(")
    c_cg = _extrair_corpo_funcao(limpo, "void kernel_fn_qsa_splitkv_combinar_gate_bf16(")

    assert "if constexpr (kDenso)" in c_mfma

    # 1. Partição densa adaptativa e núcleo softmax online D-R32-1 em `curto_1pass`
    trechos_fase1 = (
        "const uint32_t total_toks_bruto = (pos_ini_s < 0) ? 0u : (pos_q + 1u);",
        "tok_ini = (total_toks * split) / n_splits_ativos;",
        "tok_fim = (total_toks * (split + 1u)) / n_splits_ativos;",
        "dot = reduzir_soma_subwave32(dot);",
        "const float m_raw = fmax_propagar_nan_f32(m_prev, dot);",
        "const bool eh_invalido = isnan(m_raw) || (isinf(dot) && dot > 0.0f);",
        "const float r_sc = eh_invalido ? NAN : ((m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - m_new));",
        "const float p = eh_invalido ? NAN : ((dot == -INFINITY && m_new == -INFINITY) ? 0.0f : exp2f(dot - m_new));",
    )
    for trecho in trechos_fase1:
        assert trecho in c_1p, f"Ausente em curto_1pass: {trecho}"

    assert "dot = fmaf(q_reg[d], kf[d], dot);" in c_1p
    assert "l_reg = fmaf(l_reg, r_sc, p);" in c_1p
    assert "o_reg[d] = fmaf(o_reg[d], r_sc, p * vf[d]);" in c_1p
    assert "if (isnan(l_reg) || l_reg > 0.0f)" in c_1p

    # 2. Mesma combinação de 16 splits em ordem crescente `s = 0..15` e gate FP32 entre `combinar_gate` e `curto_1pass`
    trechos_comb = (
        "const bool split_nan = eh_s && (isnan(ms) || isnan(ls));",
        "const bool ativo = (eh_s && ls > 0.0f);",
        "const float m_sw16 = reduzir_max_subwave16_prop_nan(ativo ? ms : -INFINITY);",
        "const float l_sw16 = reduzir_soma_subwave16(ativo ? (w * ls) : 0.0f);",
        "const bool tem_nan = algum_nan || algum_w_nan || isnan(m_glob) || isnan(l_tot) || (l_tot == 0.0f);",
        "o0 = fmaf(w0, v0.x, o0); o1 = fmaf(w0, v0.y, o1); o2 = fmaf(w0, v0.z, o2); o3 = fmaf(w0, v0.w, o3);",
        "o0 = fmaf(w1, v1.x, o0); o1 = fmaf(w1, v1.y, o1); o2 = fmaf(w1, v1.z, o2); o3 = fmaf(w1, v1.w, o3);",
        "o0 = fmaf(w2, v2.x, o0); o1 = fmaf(w2, v2.y, o1); o2 = fmaf(w2, v2.z, o2); o3 = fmaf(w2, v2.w, o3);",
        "o0 = fmaf(w3, v3.x, o0); o1 = fmaf(w3, v3.y, o1); o2 = fmaf(w3, v3.z, o2); o3 = fmaf(w3, v3.w, o3);",
        "const uint32_t s = uint32_t(__builtin_ctzll(bits));",
        "const float a_bf = bf16_para_f32(f32_para_bf16_rne(o_val * inv_l));",
        "const float sig = 1.0f / (1.0f + expf(-g_raw));",
        "return f32_para_bf16_rne(a_bf * sig);",
    )
    for trecho in trechos_comb:
        assert trecho in c_cg, f"Ausente em combinar_gate: {trecho}"
        assert trecho in c_1p, f"Ausente em curto_1pass: {trecho}"
    assert "for (uint32_t s = 0u; s < kQsaNSplit; s += 4u)" in c_1p
    assert c_1p.count("__syncthreads();") == 1


def _emular_gemma_rmsnorm_passo256_flash(x_bf16: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    """Emula a ordem exata de `kernel_fn_draft_prologo_embed_norms_bf16` / `kernel_fn_gemma_rmsnorm_bf16`:
    laço de passo 256 em FP32 (`libm.fmaf` IEEE-754 de arredondamento único em `v0`, depois `v1`), redução DPP
    em 4 waves64 e soma linear `((lds_s[0] + lds_s[1]) + lds_s[2]) + lds_s[3]`."""
    L, D = x_bf16.shape
    pares = D // 2
    assert pares % 256 == 0
    n_it = pares // 256
    w_f32 = 1.0 + w_bf16.float()
    out = torch.empty((L, D), dtype=torch.bfloat16)
    inv_d = torch.tensor(1.0 / float(D), dtype=torch.float32)
    eps = torch.tensor(1e-6, dtype=torch.float32)
    fmaf_c = _LIBM_FMA.fmaf
    for tok in range(L):
        xf = x_bf16[tok].float()
        x_pares = xf.view(n_it, 256, 2).tolist()
        soma_lista = [0.0] * 256
        for it in range(n_it):
            bloco_it = x_pares[it]
            for tid_l in range(256):
                v0, v1 = bloco_it[tid_l]
                s_acc = float(fmaf_c(v0, v0, soma_lista[tid_l]))
                soma_lista[tid_l] = float(fmaf_c(v1, v1, s_acc))
        soma_thread = torch.tensor(soma_lista, dtype=torch.float32)
        lds_s = _reduzir_soma_wave64_f32(soma_thread)
        soma_tot = ((lds_s[0] + lds_s[1]) + lds_s[2]) + lds_s[3]
        inv_rms = torch.rsqrt(soma_tot * inv_d + eps)
        out[tok] = (xf * inv_rms * w_f32).to(torch.bfloat16)
    return out


def test_t6_prologo_mtp3_fundido_paridade_bit_exata_e_oob_a4() -> None:
    """Valida emulador fiel do prólogo MTP3 fundido (`passo 256 + 4 waves64 + soma linear`) contra referência
    independente `torch.nn.functional.rms_norm` FP32 (`<= 1 ULP BF16`), guarda OOB A4 (`0x7FC0`) e ancoragem
    estática literal no `.hip` comparando `kernel_fn_draft_prologo_embed_norms_bf16` com `kernel_fn_gemma_rmsnorm_bf16`.

    Nota: a prova 0-ULP bit-exata em GPU é validada em silício (`EXACT(512t)`).
    """
    g = torch.Generator().manual_seed(6600)
    L = 4
    V_sub = 32
    w_emb = (torch.randn((V_sub, OCULTO_QWEN38), generator=g) * 0.5).to(torch.bfloat16)
    w_ne = (torch.randn((OCULTO_QWEN38,), generator=g) * 0.25).to(torch.bfloat16)
    x_in = (torch.randn((L, HC_LARGURA_QWEN38), generator=g) * 0.5).to(torch.bfloat16)
    w_nh = (torch.randn((HC_LARGURA_QWEN38,), generator=g) * 0.25).to(torch.bfloat16)
    ids = [3, 17, -1, 248320]

    # 1. Referência independente PyTorch FP32 (`torch.nn.functional.rms_norm`)
    e_n_ref_valid = torch.nn.functional.rms_norm(
        w_emb[torch.tensor([3, 17], dtype=torch.int64)].float(),
        (OCULTO_QWEN38,),
        weight=(1.0 + w_ne.float()),
        eps=1e-6,
    ).to(torch.bfloat16)
    h_n_ref = torch.nn.functional.rms_norm(
        x_in.float(),
        (HC_LARGURA_QWEN38,),
        weight=(1.0 + w_nh.float()),
        eps=1e-6,
    ).to(torch.bfloat16)

    # 2. Emulador fiel à ordem do kernel `kernel_fn_draft_prologo_embed_norms_bf16` (passo 256, 4 waves64, soma linear)
    e_n_fus = torch.empty((L, OCULTO_QWEN38), dtype=torch.bfloat16)
    for t_i, tid in enumerate(ids):
        if tid < 0 or tid >= 248320:
            e_n_fus[t_i] = torch.tensor(0x7FC0, dtype=torch.uint16).view(torch.bfloat16)
        else:
            e_n_fus[t_i] = _emular_gemma_rmsnorm_passo256_flash(w_emb[tid : tid + 1], w_ne)[0]
    h_n_fus = _emular_gemma_rmsnorm_passo256_flash(x_in, w_nh)

    assert _max_ulp_bf16_tensores(e_n_fus[:2], e_n_ref_valid) <= 1
    assert _max_ulp_bf16_tensores(h_n_fus, h_n_ref) <= 1
    assert (e_n_fus[2].view(torch.uint16) == 0x7FC0).all()
    assert (e_n_fus[3].view(torch.uint16) == 0x7FC0).all()

    # 3. Ancoragem estática literal no `.hip`: `draft_prologo_embed_norms` vs `gemma_rmsnorm`
    limpo = _remover_comentarios_cpp(CAMINHO_HIP_FLASH.read_text(encoding="utf-8"))
    c_rms = _extrair_corpo_funcao(limpo, "void kernel_fn_gemma_rmsnorm_bf16(")
    c_pro = _extrair_corpo_funcao(limpo, "void kernel_fn_draft_prologo_embed_norms_bf16(")

    assert "if (tid_raw < 0 || uint32_t(tid_raw) >= kVocabQwen38)" in c_pro
    assert "o_u32[tid + it * 256u] = 0x7fc07fc0u;" in c_pro
    assert "const uint32_t idx = tid + it * 256u;" in c_pro
    assert "for (uint32_t idx = tid; idx < kParesH; idx += 256u)" in c_pro
    assert "for (uint32_t idx = tid; idx < pares; idx += 256u)" in c_rms

    bloco_fma = "soma_sq = fmaf(v0, v0, soma_sq);\n"
    assert bloco_fma in c_rms and "soma_sq = fmaf(v1, v1, soma_sq);" in c_rms
    assert c_pro.count("soma_sq = fmaf(v0, v0, soma_sq);") == 2
    assert c_pro.count("soma_sq = fmaf(v1, v1, soma_sq);") == 2
    assert c_pro.index("soma_sq = fmaf(v0, v0, soma_sq);") < c_pro.index("soma_sq = fmaf(v1, v1, soma_sq);")
    assert c_rms.count("soma_sq = reduzir_soma_wave64(soma_sq);") == 1
    assert c_pro.count("soma_sq = reduzir_soma_wave64(soma_sq);") == 2
    assert c_rms.count("if (lane == 0u) lds_s[wave] = soma_sq;") == 1
    assert c_pro.count("if (lane == 0u) lds_s[wave] = soma_sq;") == 2
    assert "(lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3])" in c_rms
    assert c_pro.count("(lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3])") == 2
    assert "f32_para_bf16_rne(v0 * inv_rms * w0)" in c_rms and c_pro.count("f32_para_bf16_rne(v0 * inv_rms * w0)") == 2
    assert "f32_para_bf16_rne(v1 * inv_rms * w1)" in c_rms and c_pro.count("f32_para_bf16_rne(v1 * inv_rms * w1)") == 2


# =================================================================================================
# 3. Flags opt-out fail-loud e despacho com restrição `B == 1` no `MotorStandaloneMI300`
# =================================================================================================


@pytest.mark.parametrize("nome_flag", ["FLASH_QSA_CURTO_1PASS", "FLASH_MTP_PROLOGO_FUNDIDO"])
def test_t6_flash_flags_opt_out_fail_loud(nome_flag: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirma padrão `True`, opt-out limpo e `ValueError` fail-loud em literais inválidos."""
    monkeypatch.delenv(nome_flag, raising=False)
    assert _interpretar_flag_bool_flash(nome_flag, padrao=True) is True
    monkeypatch.setenv(nome_flag, "0")
    assert _interpretar_flag_bool_flash(nome_flag, padrao=True) is False
    monkeypatch.setenv(nome_flag, "off")
    assert _interpretar_flag_bool_flash(nome_flag, padrao=True) is False
    monkeypatch.setenv(nome_flag, "1")
    assert _interpretar_flag_bool_flash(nome_flag, padrao=True) is True
    monkeypatch.setenv(nome_flag, "invalido_t6")
    with pytest.raises(ValueError, match=nome_flag):
        _interpretar_flag_bool_flash(nome_flag, padrao=True)


def test_t6_flash_despacho_qsa_apenas_b1_e_prologo_mtp3() -> None:
    """Valida restrição crítica `B == 1` no QSA 1-pass (0% regressão em `B=2/4/8`) e prólogo MTP3 fundido."""
    lib = _criar_lib_v8()
    m = object.__new__(MotorStandaloneMI300)
    m._lib_flash_decode = lib
    m._flash_qsa_curto_1pass = True
    m._flash_mtp_prologo_fundido = True
    m._flash_out_proj_sk2 = True
    m.colunas_qsa = 128

    pref_qsa = "model.layers.3.self_attn"
    m.pesos_gpu = {
        f"{pref_qsa}.qkv_proj.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
        f"{pref_qsa}.indexer.index_qk_proj.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
        f"{pref_qsa}.q_norm.weight": torch.zeros((16,), dtype=torch.bfloat16),
        f"{pref_qsa}.k_norm.weight": torch.zeros((16,), dtype=torch.bfloat16),
        f"{pref_qsa}.indexer.q_layernorm.weight": torch.zeros((16,), dtype=torch.bfloat16),
        f"{pref_qsa}.indexer.k_layernorm.weight": torch.zeros((16,), dtype=torch.bfloat16),
        f"{pref_qsa}.rotary_emb.cos_cache": torch.zeros((256, 16), dtype=torch.bfloat16),
        f"{pref_qsa}.rotary_emb.sin_cache": torch.zeros((256, 16), dtype=torch.bfloat16),
        f"{pref_qsa}.o_proj.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
        "model.embed_tokens.weight": torch.zeros((32, 16), dtype=torch.bfloat16),
        "draft::mtp.pre_fc_norm_embedding.weight": torch.zeros((16,), dtype=torch.bfloat16),
        "draft::mtp.fc_embedding.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
        "draft::mtp.pre_fc_norm_hidden.weight": torch.zeros((16,), dtype=torch.bfloat16),
        "draft::mtp.fc_hidden.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
    }
    m.estados_gpu = {
        f"{pref_qsa}.k_cache": torch.zeros((16,), dtype=torch.bfloat16),
        f"{pref_qsa}.v_cache": torch.zeros((16,), dtype=torch.bfloat16),
        f"{pref_qsa}.raw_key_cache": torch.zeros((16,), dtype=torch.bfloat16),
        f"{pref_qsa}.compressed_key_cache": torch.zeros((16,), dtype=torch.bfloat16),
    }
    bufs = {
        "mixed": torch.zeros((32, 4), dtype=torch.bfloat16),
        "raw_inject": torch.zeros((32, 4), dtype=torch.bfloat16),
        "qsa_qkv": torch.zeros((32, 16), dtype=torch.bfloat16),
        "qsa_idx": torch.zeros((32, 16), dtype=torch.bfloat16),
        "qsa_q_rope": torch.zeros((32, 16), dtype=torch.bfloat16),
        "qsa_iq_rope": torch.zeros((32, 16), dtype=torch.bfloat16),
        "qsa_scores": torch.zeros((32, 16), dtype=torch.float32),
        "qsa_top_g": torch.zeros((32, 16), dtype=torch.int64),
        "qsa_tmp_o": torch.zeros((32, 16), dtype=torch.float32),
        "qsa_tmp_ml": torch.zeros((32, 16), dtype=torch.float32),
        "qsa_gated": torch.zeros((32, 16), dtype=torch.bfloat16),
        "qsa_g_stride": 512,
        "moe_parcial_rotas": torch.zeros((32, 16), dtype=torch.float32),
        "draft_emb": torch.zeros((32, OCULTO_QWEN38), dtype=torch.bfloat16),
        "draft_e_n": torch.zeros((32, OCULTO_QWEN38), dtype=torch.bfloat16),
        "draft_e_fc": torch.zeros((32, OCULTO_QWEN38), dtype=torch.bfloat16),
        "draft_h_n": torch.zeros((32, HC_LARGURA_QWEN38), dtype=torch.bfloat16),
        "draft_h_fc": torch.zeros((32, HC_LARGURA_QWEN38), dtype=torch.bfloat16),
    }
    x_hc = torch.zeros((32, HC_LARGURA_QWEN38), dtype=torch.bfloat16)
    pos_t = torch.zeros((8,), dtype=torch.int32)
    mrope_t = torch.zeros((8,), dtype=torch.int32)
    pags_t = torch.zeros((8, 128), dtype=torch.int64)

    # 1) QSA curto 1-pass:
    #    - B=1 T=4 curto -> -1 (1-pass!)
    #    - B=1 T=8 curto -> -1 (1-pass!)
    #    - B=2 T=4 curto -> 0 (Split-KV, 0% regressão!)
    #    - B=4 T=4 curto -> 0 (Split-KV!)
    #    - B=8 T=4 curto -> 0 (Split-KV!)
    #    - B=1 T=4 longo -> 1 (Esparso Top-512!)
    # Opt-in explícito `m._flash_qsa_curto_1pass = True` em B=1 -> -1; B>=2 -> 0; longo -> 1; padrão (False) -> 0
    m._flash_qsa_curto_1pass = True
    for b_val, t_val, eh_l in ((1, 4, 0), (1, 8, 0), (2, 4, 0), (4, 4, 0), (8, 4, 0), (1, 4, 1)):
        m._aplicar_qsa_hipgraph_flash(
            bufs["mixed"],
            pref_qsa,
            b_val,
            t_val,
            bufs,
            0,
            rope_desl=0,
            eh_longo=eh_l,
            pos_t=pos_t,
            mrope_t=mrope_t,
            pags_t=pags_t,
            x_hc=x_hc,
            raw_inject=bufs["raw_inject"],
        )

    # Padrão K1 (`_flash_qsa_curto_1pass = False`) em B=1 -> 0 (Split-KV denso MFMA)
    m._flash_qsa_curto_1pass = False
    m._aplicar_qsa_hipgraph_flash(
        bufs["mixed"],
        pref_qsa,
        1,
        4,
        bufs,
        0,
        rope_desl=0,
        eh_longo=0,
        pos_t=pos_t,
        mrope_t=mrope_t,
        pags_t=pags_t,
        x_hc=x_hc,
        raw_inject=bufs["raw_inject"],
    )
    eh_longos_chamados = [c[27] for c in lib.mk_fn_qsa_batched_bf16.chamadas]
    assert eh_longos_chamados == [-1, -1, 0, 0, 0, 1, 0]

    # 2) Prólogo MTP3 fundido vs opt-out
    m._hc_misturar_hipgraph_flash = lambda *a, **kw: None  # type: ignore[method-assign]
    m._aplicar_qsa_hipgraph_flash = lambda *a, **kw: None  # type: ignore[method-assign]
    m._aplicar_moe_e_injetar_hipgraph_flash = lambda *a, **kw: None  # type: ignore[method-assign]
    ids_in = torch.zeros((4,), dtype=torch.int32)
    x_out = torch.zeros((4, HC_LARGURA_QWEN38), dtype=torch.bfloat16)
    mixed_out = torch.zeros((4, OCULTO_QWEN38), dtype=torch.bfloat16)

    m._executar_camada_draft_hipgraph_flash(
        x_hc[:4],
        ids_in,
        1,
        4,
        bufs,
        0,
        eh_longo=0,
        pos_t=pos_t,
        mrope_t=mrope_t,
        pags_t=pags_t,
        x_out=x_out,
        mixed_out=mixed_out,
    )
    assert len(lib.mk_fn_draft_prologo_embed_norms_bf16.chamadas) == 1
    assert len(lib.mk_fn_embed_gather_bf16.chamadas) == 0
    assert len(lib.mk_fn_gemma_rmsnorm_bf16.chamadas) == 0

    m._flash_mtp_prologo_fundido = False
    m._executar_camada_draft_hipgraph_flash(
        x_hc[:4],
        ids_in,
        1,
        4,
        bufs,
        0,
        eh_longo=0,
        pos_t=pos_t,
        mrope_t=mrope_t,
        pags_t=pags_t,
        x_out=x_out,
        mixed_out=mixed_out,
    )
    assert len(lib.mk_fn_draft_prologo_embed_norms_bf16.chamadas) == 1
    assert len(lib.mk_fn_embed_gather_bf16.chamadas) == 1
    assert len(lib.mk_fn_gemma_rmsnorm_bf16.chamadas) == 2
    assert [c[4] for c in lib.mk_fn_gemma_rmsnorm_bf16.chamadas] == [OCULTO_QWEN38, HC_LARGURA_QWEN38]
    assert GDN_Z_DIM_QWEN38 == 6144 and HC_RAMOS == 4 and BUDGET_QSA_GRUPOS == 512 and QSA_QKV_QWEN38 == 13312 and QSA_IDX_QWEN38 == 640


def test_t6_qsa_1pass_e_prologo_mtp3_gpu_real() -> None:
    """Executa diretamente `flash_decode.so` na GPU MI300X provando QSA 1-pass vs Split-KV e prólogo MTP3 0-ULP (A25).

    @llmdoc Carrega o binário real `flash_decode.so` via `ctypes` e verifica no silício:
            1) `mk_fn_draft_prologo_embed_norms_bf16` vs `mk_fn_gemma_rmsnorm_bf16` + `_emular_gemma_rmsnorm_passo256_flash`:
               paridade `0-ULP` bit-exata (`int16`) tanto em `e_n_out [L, 2560]` quanto em `h_n_out [L, 10240]`,
               e preenchimento fail-loud `0x7FC0` para `tid < 0` e `tid >= 248320`;
            2) `mk_fn_qsa_batched_bf16` com `eh_longo = -1` (`kernel_fn_qsa_curto_1pass_gate_batched_bf16`) contra
               `_emular_qsa_curto_1pass_flash` e PyTorch FP32 (`<= 1 ULP` BF16), contra `eh_longo = 0` Split-KV MFMA
               (`max_abs <= 1e-3`, `<= 2 ULP` para `|y| >= 1e-2`), e fail-loud `0x7FC0` quando `pos_por_req[0] = -1`.
    """
    if not torch.cuda.is_available():
        pytest.skip("GPU ROCm indisponível em execução CPU-only.")
    build_env = os.environ.get("REDLINE_BUILD_DIR", "")
    candidatos = ([Path(build_env) / "flash_decode.so"] if build_env else []) + [
        RAIZ / "build" / "gfx942" / "flash_decode.so",
        Path("/opt/redline/build/gfx942/flash_decode.so"),
    ]
    so_fn = next((p for p in candidatos if p.is_file()), None)
    if so_fn is None:
        pytest.skip("flash_decode.so não compilado neste host.")

    lib_fn = ctypes.CDLL(str(so_fn))
    _configurar_assinaturas_flash_decode(lib_fn)
    dev = torch.device("cuda:0")
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    # 1) Prólogo MTP3 fundido vs gemma_rmsnorm desfundido + fidelidade 0-ULP do emulador CPU libm.fmaf!
    torch.manual_seed(6611)
    L = 4
    w_emb_g = torch.zeros((256, OCULTO_QWEN38), dtype=torch.bfloat16, device=dev)
    w_emb_g[:64] = (torch.randn((64, OCULTO_QWEN38), device=dev) * 0.4).to(torch.bfloat16)
    w_ne_g = (torch.randn((OCULTO_QWEN38,), device=dev) * 0.25).to(torch.bfloat16).contiguous()
    x_in_g = (torch.randn((L, HC_LARGURA_QWEN38), device=dev) * 0.4).to(torch.bfloat16).contiguous()
    w_nh_g = (torch.randn((HC_LARGURA_QWEN38,), device=dev) * 0.25).to(torch.bfloat16).contiguous()
    ids_g = torch.tensor([3, 17, -1, 248320], dtype=torch.int32, device=dev)

    e_fus_g = torch.empty((L, OCULTO_QWEN38), dtype=torch.bfloat16, device=dev)
    h_fus_g = torch.empty((L, HC_LARGURA_QWEN38), dtype=torch.bfloat16, device=dev)
    assert (
        lib_fn.mk_fn_draft_prologo_embed_norms_bf16(
            ids_g.data_ptr(),
            w_emb_g.data_ptr(),
            w_ne_g.data_ptr(),
            x_in_g.data_ptr(),
            w_nh_g.data_ptr(),
            e_fus_g.data_ptr(),
            h_fus_g.data_ptr(),
            L,
            stream_ptr,
        )
        == 0
    )

    emb_valid_g = w_emb_g[torch.tensor([3, 17], dtype=torch.int64, device=dev)].contiguous()
    e_sep_g = torch.empty((2, OCULTO_QWEN38), dtype=torch.bfloat16, device=dev)
    h_sep_g = torch.empty((L, HC_LARGURA_QWEN38), dtype=torch.bfloat16, device=dev)
    assert lib_fn.mk_fn_gemma_rmsnorm_bf16(emb_valid_g.data_ptr(), w_ne_g.data_ptr(), e_sep_g.data_ptr(), 2, OCULTO_QWEN38, stream_ptr) == 0
    assert lib_fn.mk_fn_gemma_rmsnorm_bf16(x_in_g.data_ptr(), w_nh_g.data_ptr(), h_sep_g.data_ptr(), L, HC_LARGURA_QWEN38, stream_ptr) == 0
    torch.cuda.synchronize(dev)

    assert torch.equal(e_fus_g[:2].view(torch.int16), e_sep_g.view(torch.int16))
    assert torch.equal(h_fus_g.view(torch.int16), h_sep_g.view(torch.int16))
    assert (e_fus_g[2].view(torch.uint16) == 0x7FC0).all()
    assert (e_fus_g[3].view(torch.uint16) == 0x7FC0).all()

    e_emu_cpu = _emular_gemma_rmsnorm_passo256_flash(emb_valid_g.cpu(), w_ne_g.cpu())
    h_emu_cpu = _emular_gemma_rmsnorm_passo256_flash(x_in_g.cpu(), w_nh_g.cpu())
    assert torch.equal(e_sep_g.cpu().view(torch.int16), e_emu_cpu.view(torch.int16))
    assert torch.equal(h_sep_g.cpu().view(torch.int16), h_emu_cpu.view(torch.int16))

    # 2) QSA curto 1-pass (eh_longo = -1) vs Split-KV denso MFMA (eh_longo = 0) em B=1, T=4 na GPU MI300X!
    n_pags = 8
    pag_tam = 16
    hq, hkv, d_qsa = 24, 2, 256
    qkv_g = (torch.randn((L, QSA_QKV_QWEN38), device=dev) * 0.2).to(torch.bfloat16).contiguous()
    idx_g = (torch.randn((L, QSA_IDX_QWEN38), device=dev) * 0.2).to(torch.bfloat16).contiguous()
    wq_g = (torch.ones((d_qsa,), device=dev) * 0.9).to(torch.bfloat16).contiguous()
    wk_g = (torch.ones((d_qsa,), device=dev) * 0.9).to(torch.bfloat16).contiguous()
    wiq_g = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    wkl_g = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    cos_g = torch.ones((128, 32), dtype=torch.bfloat16, device=dev)
    sin_g = torch.zeros((128, 32), dtype=torch.bfloat16, device=dev)
    pags_g = torch.arange(n_pags, dtype=torch.int64, device=dev).unsqueeze(0).contiguous()
    pos_g = torch.tensor([35], dtype=torch.int32, device=dev)
    mrope_g = torch.zeros((1,), dtype=torch.int32, device=dev)
    q_rope_g = torch.empty((L, hq, d_qsa), dtype=torch.bfloat16, device=dev)
    iq_rope_g = torch.empty((L, 4, 128), dtype=torch.bfloat16, device=dev)
    k_base = (torch.randn((n_pags, pag_tam, hkv, d_qsa), device=dev) * 0.2).to(torch.bfloat16).contiguous()
    v_base = (torch.randn((n_pags, pag_tam, hkv, d_qsa), device=dev) * 0.2).to(torch.bfloat16).contiguous()
    raw_k_base = torch.zeros((n_pags, pag_tam, 1, 128), dtype=torch.bfloat16, device=dev)
    comp_k_base = torch.zeros((n_pags, 4, 1, 128), dtype=torch.bfloat16, device=dev)
    tmp_o_g = torch.empty((L, hq, 64, d_qsa), dtype=torch.float32, device=dev)
    tmp_ml_g = torch.empty((L, hq, 64, 2), dtype=torch.float32, device=dev)
    out_1p_g = torch.empty((L, GDN_Z_DIM_QWEN38), dtype=torch.bfloat16, device=dev)
    out_sk_g = torch.empty((L, GDN_Z_DIM_QWEN38), dtype=torch.bfloat16, device=dev)

    k_1p, v_1p, rk_1p, ck_1p = k_base.clone(), v_base.clone(), raw_k_base.clone(), comp_k_base.clone()
    assert (
        lib_fn.mk_fn_qsa_batched_bf16(
            qkv_g.data_ptr(), idx_g.data_ptr(), wq_g.data_ptr(), wk_g.data_ptr(), wiq_g.data_ptr(), wkl_g.data_ptr(),
            cos_g.data_ptr(), sin_g.data_ptr(), pags_g.data_ptr(), pos_g.data_ptr(), mrope_g.data_ptr(),
            q_rope_g.data_ptr(), iq_rope_g.data_ptr(), k_1p.data_ptr(), v_1p.data_ptr(), rk_1p.data_ptr(), ck_1p.data_ptr(),
            0, 0, tmp_o_g.data_ptr(), tmp_ml_g.data_ptr(), out_1p_g.data_ptr(),
            ctypes.c_int32(0), ctypes.c_int32(128), n_pags, 0, 0, -1, 1, L, stream_ptr,
        )
        == 0
    )
    k_sk, v_sk, rk_sk, ck_sk = k_base.clone(), v_base.clone(), raw_k_base.clone(), comp_k_base.clone()
    assert (
        lib_fn.mk_fn_qsa_batched_bf16(
            qkv_g.data_ptr(), idx_g.data_ptr(), wq_g.data_ptr(), wk_g.data_ptr(), wiq_g.data_ptr(), wkl_g.data_ptr(),
            cos_g.data_ptr(), sin_g.data_ptr(), pags_g.data_ptr(), pos_g.data_ptr(), mrope_g.data_ptr(),
            q_rope_g.data_ptr(), iq_rope_g.data_ptr(), k_sk.data_ptr(), v_sk.data_ptr(), rk_sk.data_ptr(), ck_sk.data_ptr(),
            0, 0, tmp_o_g.data_ptr(), tmp_ml_g.data_ptr(), out_sk_g.data_ptr(),
            ctypes.c_int32(0), ctypes.c_int32(128), n_pags, 0, 0, 0, 1, L, stream_ptr,
        )
        == 0
    )
    torch.cuda.synchronize(dev)
    assert not torch.isnan(out_1p_g).any()
    assert not torch.isnan(out_sk_g).any()
    # `eh_longo = -1` (escalar FP32 `p * vf`) vs `eh_longo = 0` (Split-KV MFMA BF16 `bf16(p) @ V`): max_abs <= 1e-3
    # (e <= 2 ULP fora de elementos de cancelamento próximos a zero |y| >= 1e-2).
    assert float(torch.max(torch.abs(out_1p_g.float() - out_sk_g.float())).item()) <= 1e-3
    mascara_longe_zero = out_1p_g.float().abs() >= 1e-2
    assert _max_ulp_bf16_tensores(out_1p_g[mascara_longe_zero].cpu(), out_sk_g[mascara_longe_zero].cpu()) <= 2

    # Compara a saída real em GPU de `kernel_fn_qsa_curto_1pass_gate_batched_bf16` (head = 0, j_tok = 0..3)
    # diretamente contra `_emular_qsa_curto_1pass_flash` e `_referencia_qsa_pytorch_fp32` (`<= 1 ULP` BF16).
    k_flat_u16 = k_1p.view(-1, hkv, d_qsa)[:, 0, :].view(torch.uint16).cpu().tolist()
    v_flat_u16 = v_1p.view(-1, hkv, d_qsa)[:, 0, :].view(torch.uint16).cpu().tolist()
    for j_t in range(L):
        q_h0_u16 = q_rope_g[j_t, 0, :].view(torch.uint16).cpu().tolist()
        g_h0_u16 = qkv_g[j_t, :d_qsa].view(torch.uint16).cpu().tolist()
        gpu_h0_u16 = out_1p_g[j_t, :d_qsa].view(torch.uint16).cpu().tolist()
        emu_h0_u16 = _emular_qsa_curto_1pass_flash(q_h0_u16, k_flat_u16, v_flat_u16, g_h0_u16, 35, j_t, n_pags)
        ref_h0_u16 = _referencia_qsa_pytorch_fp32(q_h0_u16, k_flat_u16, v_flat_u16, g_h0_u16, 35, j_t, n_pags)
        assert max(_dist_ulp_bf16(a, b) for a, b in zip(gpu_h0_u16, emu_h0_u16)) <= 1
        assert max(_dist_ulp_bf16(a, b) for a, b in zip(gpu_h0_u16, ref_h0_u16)) <= 1

    # D-R32-1 em GPU real: pos_por_req[0] = -1 propaga NaN canônico 0x7FC0 em 100% da saída do 1-pass!
    pos_neg_g = torch.tensor([-1], dtype=torch.int32, device=dev)
    out_neg_g = torch.zeros((L, GDN_Z_DIM_QWEN38), dtype=torch.bfloat16, device=dev)
    assert (
        lib_fn.mk_fn_qsa_batched_bf16(
            qkv_g.data_ptr(), idx_g.data_ptr(), wq_g.data_ptr(), wk_g.data_ptr(), wiq_g.data_ptr(), wkl_g.data_ptr(),
            cos_g.data_ptr(), sin_g.data_ptr(), pags_g.data_ptr(), pos_neg_g.data_ptr(), mrope_g.data_ptr(),
            q_rope_g.data_ptr(), iq_rope_g.data_ptr(), k_1p.data_ptr(), v_1p.data_ptr(), rk_1p.data_ptr(), ck_1p.data_ptr(),
            0, 0, tmp_o_g.data_ptr(), tmp_ml_g.data_ptr(), out_neg_g.data_ptr(),
            ctypes.c_int32(0), ctypes.c_int32(128), n_pags, 0, 0, -1, 1, L, stream_ptr,
        )
        == 0
    )
    torch.cuda.synchronize(dev)
    assert (out_neg_g.view(torch.uint16) == 0x7FC0).all()
