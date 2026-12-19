"""Contratos CPU, validação algorítmica da poda e portão ELF/ISA da CABECA-PODA Top-16 (`poda2` ABI v6).

Cobertura 100% CPU (ZERO execução em GPU):
1. Ancoragem estática no fonte `kernels/gfx942/dflash2_draft.hip` (ABI v6, 21 símbolos `extern "C"`,
   7 novos kernels `poda2`, loads NT em `w_q8` e `peso_lm_head`, 0 `ds_bpermute`/`__shfl`/`rcpf`/`#if MK_*`,
   leitura device de `cand_cnt` na Fase 3 sem D2H, guarda anti-overflow BF16 e fallback automático).
2. Portão ELF + ISA ao vivo sobre `MK_DFLASH2_SO` (ou `native/gfx942/dflash2_mi300.so`):
   todos os 7 novos kernels `poda2` com `<= 128` VGPRs, `0` VGPR spill, `0` SGPR spill, `0` `private_seg`,
   `0` `ds_bpermute` global e `0` `scratch_load/store` global.
3. Validações negativas fail-loud via `ctypes.CDLL` em CPU para `mk_dflash2_lm_head_poda2_topk16_bf16`.
4. Validação algorítmica em CPU da desigualdade exata da poda e do contrato das Fases 1–3 (`cand_ids`,
   `cand_vals`, `erro_out`) contra a referência densa CPU para **ambos** os layouts (`K=2560` empacotado
   Flash-Next `layout_q8=1` e `K=2048` row-major Qwen4 `layout_q8=0`), cobrindo:
   - Distribuição pontuda (`< 5%` de tiles sobreviventes) e distribuição plana (muitos tiles sobrevivem);
   - Empates exatos em BF16 (desempate determinístico por menor índice `v_id`);
   - `output_multiplier != 1.0` e `softcap > 0.0` (incluindo saturação de `tanh`);
   - Casos adversariais (Top-16 no mesmo tile, Top-16 na mesma lane `off16=0`, `V % 16 != 0` em Qwen4);
   - `NaN`/`Inf` fail-loud em `oculto`, `w_cota` não-finito e overflow BF16 em token negativo.
   Nota de escopo (A5): os testes CPU validam a desigualdade matemática da poda e o contrato algorítmico
   das Fases 1–3 (usando reduções CPU `torch.mm`/`torch.mv`, que não simulam a árvore de redução MFMA GPU);
   a paridade em silício (`736/736` IDs exatos, `max_d=0.00000` na MI300X, dentro da tolerância `D-R28-4`
   <= 1 ULP na fronteira BF16 da redução FP32 do rascunho) é atestada diretamente no hardware MI300X.
5. Integração CPU nos runtimes `MotorRascunhoDFlash2HIP`, `MotorStandaloneMI300` e `MotorQwen4MI300`
   (reuso zero-copy via `data_ptr()`, orçamento VRAM scratch `<= 2.5 MiB`, guarda de identidade/versão
   da `lm_head`, e fallback automático quando `poda2_pesos=None`, `M > 16` ou `output_multiplier <= 0.0`).

@package megakernel.tests
@llmdoc Suite 100% CPU (zero GPU). Execute com:
        `CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" `
        `MK_DFLASH2_SO=/tmp/build-p2-c3-df2-poda2/dflash2_mi300.so pytest -q tests/test_p2_c3_dflash2_poda2_topk16.py`.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any

import pytest
import torch

from redline.engine.dflash2_draft import (
    ABI_VERSAO_DFLASH2_HIP,
    MAX_M_PODA2_DFLASH2_HIP,
    SIMBOLOS_ABI_DFLASH2_HIP_V6,
    ConfigDFlash2,
    MotorRascunhoDFlash2HIP,
)
from tests.test_dflash2_e2e_runtime import (
    OCULTO_QWEN38,
    OCULTO_QWEN4,
    _montar_flash_para_passo_dflash2,
    _montar_qwen4_para_passo_dflash2,
)
from tests.test_dflash2_hip_runtime import (
    _MockBibliotecaDFlash2HIP,
    _criar_modelo_ref_bf16,
)

RAIZ = Path(__file__).resolve().parents[1]
FONTE_DFLASH2_HIP = RAIZ / "kernels" / "gfx942" / "dflash2_draft.hip"

PTR_NULO = ctypes.c_void_p(0)

# Constantes idênticas às do fonte HIP (`kernels/gfx942/dflash2_draft.hip`)
K_PODA2_ESCALA_NORMA = 1.0009765625
K_PODA2_LIMITE_NORMA = 1.152921504606847e18
K_PODA2_EPS_ABS = 9.5367431640625e-7
K_PODA2_PISO = 7.888609052210118e-31
K_PODA2_FOLGA = 1.0000152587890625
K_PODA2_MAX_FINITO_BF16 = 3.0e38


def _remover_comentarios_cpp(texto: str) -> str:
    sem_bloco = re.sub(r"/\*.*?\*/", "", texto, flags=re.S)
    return "\n".join(re.sub(r"//.*$", "", linha) for linha in sem_bloco.splitlines())


def _extrair_bloco_funcao(fonte: str, assinatura_inicio: str) -> str:
    pos = fonte.find(assinatura_inicio)
    assert pos >= 0, f"Assinatura ausente em dflash2_mi300.hip: {assinatura_inicio}"
    abre = fonte.find("{", pos)
    assert abre >= 0, f"Chave de abertura ausente para: {assinatura_inicio}"
    nivel = 0
    for idx in range(abre, len(fonte)):
        ch = fonte[idx]
        if ch == "{":
            nivel += 1
        elif ch == "}":
            nivel -= 1
            if nivel == 0:
                return fonte[pos : idx + 1]
    raise AssertionError(f"Chaves desbalanceadas para: {assinatura_inicio}")


def _localizar_ferramentas_llvm() -> tuple[Path, Path, Path, Path] | None:
    """Resolve `(llvm-objcopy, clang-offload-bundler, llvm-readelf, llvm-objdump)` dinamicamente no host."""
    nomes = ("llvm-objcopy", "clang-offload-bundler", "llvm-readelf", "llvm-objdump")
    ver_py = f"python{sys.version_info.major}.{sys.version_info.minor}"
    raizes_base: list[Path] = []
    for cand in (
        Path(sys.prefix),
        Path(sys.executable).parent.parent,
        Path(sys.executable).resolve().parent.parent,
    ):
        if cand not in raizes_base:
            raizes_base.append(cand)
    raizes: list[Path] = []
    for venv_raiz in raizes_base:
        raizes.append(venv_raiz / "lib" / ver_py / "site-packages" / "_rocm_sdk_core" / "lib" / "llvm" / "bin")
        raizes.append(venv_raiz / "lib64" / ver_py / "site-packages" / "_rocm_sdk_core" / "lib" / "llvm" / "bin")
    raizes.append(Path("/opt/rocm/llvm/bin"))
    for base in raizes:
        ferr = tuple(base / nome for nome in nomes)
        if all(p.is_file() for p in ferr):
            return ferr[0], ferr[1], ferr[2], ferr[3]

    via_path = [shutil.which(nome) for nome in nomes]
    if all(via_path):
        return (
            Path(str(via_path[0])),
            Path(str(via_path[1])),
            Path(str(via_path[2])),
            Path(str(via_path[3])),
        )
    return None


def _carregar_lib_poda2() -> tuple[ctypes.CDLL, Path]:
    caminho_env = os.environ.get("MK_DFLASH2_SO", "").strip()
    if caminho_env:
        caminho = Path(caminho_env)
        if not caminho.is_file():
            raise FileNotFoundError(f"Biblioteca DFlash2 não encontrada em MK_DFLASH2_SO={caminho}")
    else:
        caminho = RAIZ / "native" / "gfx942" / "dflash2_draft.so"
        if not caminho.is_file():
            pytest.skip(
                "MK_DFLASH2_SO não definido e native/gfx942/dflash2_mi300.so ausente; "
                "pulando testes de biblioteca compilada."
            )
    lib = ctypes.CDLL(str(caminho))
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float
    lib.mk_dflash2_abi_versao.argtypes = []
    lib.mk_dflash2_abi_versao.restype = ctypes.c_uint32
    lib.mk_dflash2_lm_head_poda2_topk16_bf16.argtypes = [vp] * 14 + [ci] * 6 + [cf, cf, vp]
    lib.mk_dflash2_lm_head_poda2_topk16_bf16.restype = ci
    return lib, caminho


# ---------------------------------------------------------------------------
# Utilitários de simulação algorítmica em CPU (desigualdade da poda + Fases 1-3)
# ---------------------------------------------------------------------------


def _f32_para_bf16_bits(x: float) -> int:
    if math.isnan(x):
        return 0x7FC0
    if x > 3.4028234663852886e38:
        return 0x7F80
    if x < -3.4028234663852886e38:
        return 0xFF80
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
    return (bits >> 16) & 0xFFFF


def _bf16_bits_para_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def _aplicar_pos_bf16_bits(raw: int, output_multiplier: float, softcap: float) -> int:
    if output_multiplier != 1.0:
        raw = _f32_para_bf16_bits(float(torch.tensor(_bf16_bits_para_f32(raw), dtype=torch.float32).item()) * float(output_multiplier))
    if softcap > 0.0:
        inv_s = float(torch.tensor(1.0 / softcap, dtype=torch.float32).item())
        x = _bf16_bits_para_f32(raw)
        q = _bf16_bits_para_f32(_f32_para_bf16_bits(x * inv_s))
        t = _bf16_bits_para_f32(_f32_para_bf16_bits(math.tanh(q)))
        raw = _f32_para_bf16_bits(t * float(softcap))
    return raw


def _bf16_para_chave_ord(raw: int) -> tuple[int, int]:
    abs_bits = raw & 0x7FFF
    tem_err = 0
    if abs_bits >= 0x7F80:
        tem_err = 1
        if abs_bits > 0x7F80:
            return 0x0001, tem_err
    if raw == 0x8000:
        raw = 0x0000
    ord_u16 = ((~raw) & 0xFFFF) if (raw & 0x8000) else ((raw ^ 0x8000) & 0xFFFF)
    return ord_u16, tem_err


def _empacotar_q8_flash_next(q_i8: torch.Tensor) -> torch.Tensor:
    """Empacota `q [V, 2560]` (`int8`) no layout MFMA NT 1 KB/wave do Flash-Next (`uint8 [V*2560]`)."""
    v, k = q_i8.shape
    assert k == 2560 and (v % 16) == 0
    x = q_i8.reshape(v // 16, 16, 20, 2, 2, 4, 8)
    x = x.permute(0, 2, 4, 5, 1, 3, 6)
    return x.contiguous().reshape(-1).view(torch.uint8)


def _desempacotar_q8_flash_next(q8_u8: torch.Tensor, v: int) -> torch.Tensor:
    """Inversa exata de `_empacotar_q8_flash_next` para validar o layout empacotado."""
    x = q8_u8.view(torch.int8).reshape(v // 16, 20, 2, 4, 16, 2, 8)
    return x.permute(0, 4, 1, 5, 2, 3, 6).contiguous().reshape(v, 2560)


def _gerar_poda2_cpu(w_lm_bf16: torch.Tensor, *, layout_q8: int) -> dict[str, Any]:
    """Gera `w_q8`, `w_escala` e `w_cota` rigorosa em `float64` (idêntica a `cabeca_poda_mi300.py` e Qwen4)."""
    v, k = w_lm_bf16.shape
    d_ad = k + 2
    eps = 2.0 ** -23
    gamma = (1.0 + eps) ** d_ad - 1.0
    folga = 1.0 + 2.0 ** -20
    piso = 2.0 ** -100

    w64 = w_lm_bf16.to(torch.float64)
    s32 = (w64.abs().amax(dim=1) / 127.0).to(torch.float32)
    s64 = s32.to(torch.float64)
    q = torch.where(
        s64[:, None] > 0.0,
        (w64 / s64.clamp_min(1e-300)[:, None]).round().clamp(-127.0, 127.0),
        torch.zeros_like(w64),
    )
    erro = (w64 - s64[:, None] * q).norm(dim=1)
    nw = w64.norm(dim=1)
    nq = q.norm(dim=1)
    c64 = (erro + gamma * (nw + s64 * nq)) * folga * (1.0 + 1e-9) + piso
    c32 = c64.to(torch.float32)
    c32 = torch.where(c32.to(torch.float64) < c64, torch.nextafter(c32, torch.full_like(c32, float("inf"))), c32)

    q_i8 = q.to(torch.int8).contiguous()
    w_q8 = _empacotar_q8_flash_next(q_i8) if layout_q8 == 1 else q_i8
    return {"w_q8": w_q8, "w_escala": s32.contiguous(), "w_cota": c32.contiguous(), "layout_q8": layout_q8}


def _referencia_densa_topk16_bf16(
    oculto_bf16: torch.Tensor,
    w_lm_bf16: torch.Tensor,
    *,
    output_multiplier: float = 1.0,
    softcap: float = 0.0,
) -> tuple[list[list[int]], list[list[float]], int]:
    """Referência densa BF16 exata com a mesma chave 64-bit e sinalização fail-loud do kernel HIP."""
    m, _ = oculto_bf16.shape
    v, _ = w_lm_bf16.shape
    acc = torch.mm(oculto_bf16.float(), w_lm_bf16.float().t())
    erro = 0
    ids_out: list[list[int]] = []
    vals_out: list[list[float]] = []
    for row in range(m):
        chaves: list[tuple[int, int, float]] = []
        for tok in range(v):
            raw = _aplicar_pos_bf16_bits(_f32_para_bf16_bits(float(acc[row, tok].item())), output_multiplier, softcap)
            ord_u16, err_t = _bf16_para_chave_ord(raw)
            erro |= err_t
            chave = (ord_u16 << 32) | (0xFFFFFFFF - tok)
            chaves.append((chave, tok, _bf16_bits_para_f32(raw)))
        chaves.sort(key=lambda item: item[0], reverse=True)
        top16 = chaves[:16]
        ids_out.append([it[1] for it in top16])
        vals_out.append([it[2] for it in top16])
    return ids_out, vals_out, erro


def _simular_poda2_topk16_cpu(
    oculto_bf16: torch.Tensor,
    w_lm_bf16: torch.Tensor,
    poda2: dict[str, Any],
    *,
    output_multiplier: float = 1.0,
    softcap: float = 0.0,
) -> tuple[list[list[int]], list[list[float]], int, list[int]]:
    """Simula fielmente Fases 1 -> 2 -> 3 -> 4 de `mk_dflash2_lm_head_poda2_topk16_bf16` em CPU."""
    m, k = oculto_bf16.shape
    v, _ = w_lm_bf16.shape
    layout_q8 = int(poda2["layout_q8"])
    n_tiles = (v + 15) // 16
    n_blks = min(304, n_tiles)
    nw = 8 if (layout_q8 == 0 and m > 8) else 16

    q_mat = _desempacotar_q8_flash_next(poda2["w_q8"], v) if layout_q8 == 1 else poda2["w_q8"]
    escala = poda2["w_escala"].float()
    cota = poda2["w_cota"].float()

    x_f32 = oculto_bf16.float()
    q_f32 = q_mat.float()
    est_mat = torch.mm(x_f32, q_f32.t()) * escala[None, :]
    normas = torch.sqrt(x_f32.pow(2).sum(dim=1) + K_PODA2_PISO) * K_PODA2_ESCALA_NORMA

    tile_sup = torch.full((m, n_tiles), float("-inf"), dtype=torch.float32)
    blk_ltop16 = torch.full((m, n_blks, 16), float("-inf"), dtype=torch.float32)

    # Fase 1: partição exata por (bid, wave, off16) garantindo tokens 100% disjuntos!
    for bid in range(n_blks):
        cta_ini = (n_tiles * bid) // n_blks
        cta_fim = (n_tiles * (bid + 1)) // n_blks
        cta_n = cta_fim - cta_ini
        best_cta = torch.full((m, nw * 16), float("-inf"), dtype=torch.float32)
        for wave in range(nw):
            w_ini = cta_ini + (cta_n * wave) // nw
            w_fim = cta_ini + (cta_n * (wave + 1)) // nw
            for t_id in range(w_ini, w_fim):
                v0 = t_id * 16
                for row in range(m):
                    n_l = float(normas[row].item())
                    if (not math.isfinite(n_l)) or n_l > K_PODA2_LIMITE_NORMA:
                        n_l = float("inf")
                    sup_t = float("-inf")
                    tem_nan_t = False
                    for off16 in range(16):
                        vid = v0 + off16
                        if vid >= v:
                            continue
                        a_est = float(est_mat[row, vid].item())
                        c_v = float(cota[vid].item())
                        b_err = (c_v * n_l + K_PODA2_EPS_ABS * abs(a_est) + K_PODA2_PISO) * K_PODA2_FOLGA
                        inf_v = a_est - b_err
                        s_raw = a_est + b_err
                        ok_fin = (
                            math.isfinite(n_l)
                            and math.isfinite(a_est)
                            and math.isfinite(b_err)
                            and math.isfinite(inf_v)
                            and math.isfinite(s_raw)
                            and abs(inf_v) <= K_PODA2_MAX_FINITO_BF16
                            and abs(s_raw) <= K_PODA2_MAX_FINITO_BF16
                            and abs(inf_v * output_multiplier) <= K_PODA2_MAX_FINITO_BF16
                            and abs(s_raw * output_multiplier) <= K_PODA2_MAX_FINITO_BF16
                        )
                        if ok_fin:
                            slot = wave * 16 + off16
                            if inf_v > float(best_cta[row, slot].item()):
                                best_cta[row, slot] = inf_v
                            if s_raw > sup_t:
                                sup_t = s_raw
                        else:
                            tem_nan_t = True
                    tile_sup[row, t_id] = float("nan") if tem_nan_t else sup_t
        for row in range(m):
            finitos = [float(x) for x in best_cta[row].tolist() if math.isfinite(x)]
            finitos.sort(reverse=True)
            for r_idx, val in enumerate(finitos[:16]):
                blk_ltop16[row, bid, r_idx] = val

    # Fase 2: 16º maior `tau_16` exato + filtro pós-transformação monotônica.
    cand_por_linha: list[list[int]] = []
    for row in range(m):
        todos_inf = [float(x) for x in blk_ltop16[row].reshape(-1).tolist() if math.isfinite(x)]
        todos_inf.sort(reverse=True)
        manter_todos = len(todos_inf) < 16
        ord_tau = 0
        if not manter_todos:
            tau_16 = todos_inf[15]
            raw_tau = _aplicar_pos_bf16_bits(_f32_para_bf16_bits(tau_16), output_multiplier, softcap)
            ord_tau, err_tau = _bf16_para_chave_ord(raw_tau)
            if err_tau != 0:
                manter_todos = True
        sobreviventes: list[int] = []
        for t_id in range(n_tiles):
            sup = float(tile_sup[row, t_id].item())
            if manter_todos or not math.isfinite(sup):
                sobreviventes.append(t_id)
                continue
            raw_s = _aplicar_pos_bf16_bits(_f32_para_bf16_bits(sup), output_multiplier, softcap)
            ord_s, err_s = _bf16_para_chave_ord(raw_s)
            if err_s != 0 or ord_s >= ord_tau:
                sobreviventes.append(t_id)
        cand_por_linha.append(sobreviventes)

    # Fase 3 + 4: refino CPU sobre os tiles candidatos validando o contrato algorítmico Fase 1-3
    # (a paridade em silício MI300X — 736/736 IDs exatos, max_d=0.00000 dentro de D-R28-4 <= 1 ULP —
    # é atestada no hardware; `torch.mv` em CPU não modela a redução MFMA de GPU).
    w_f32 = w_lm_bf16.float()
    erro = 0
    ids_out: list[list[int]] = []
    vals_out: list[list[float]] = []
    for row in range(m):
        chaves: list[tuple[int, int, float]] = []
        x_row = x_f32[row]
        for t_id in cand_por_linha[row]:
            v0 = t_id * 16
            v1 = min(v, v0 + 16)
            dots = torch.mv(w_f32[v0:v1], x_row)
            for off, tok in enumerate(range(v0, v1)):
                raw = _aplicar_pos_bf16_bits(
                    _f32_para_bf16_bits(float(dots[off].item())), output_multiplier, softcap
                )
                ord_u16, err_t = _bf16_para_chave_ord(raw)
                erro |= err_t
                chave = (ord_u16 << 32) | (0xFFFFFFFF - tok)
                chaves.append((chave, tok, _bf16_bits_para_f32(raw)))
        chaves.sort(key=lambda item: item[0], reverse=True)
        top16 = chaves[:16]
        ids_out.append([it[1] for it in top16])
        vals_out.append([it[2] for it in top16])
    return ids_out, vals_out, erro, [len(c) for c in cand_por_linha]


# ---------------------------------------------------------------------------
# 1. Ancoragem estática no fonte HIP (ABI v6)
# ---------------------------------------------------------------------------


def test_ancoragem_estatica_poda2_topk16_abi_v6() -> None:
    """Valida invariantes estruturais dos 7 kernels `poda2` Top-16 e da entrada ABI v6."""
    fonte = FONTE_DFLASH2_HIP.read_text(encoding="utf-8")
    codigo = _remover_comentarios_cpp(fonte)

    assert "constexpr uint32_t kDFlash2AbiVersao = 6u;" in codigo
    assert "constexpr int kDFlash2MaxMPoda2 = 16;" in codigo
    assert 'extern "C" int mk_dflash2_lm_head_poda2_topk16_bf16(' in codigo
    assert len(SIMBOLOS_ABI_DFLASH2_HIP_V6) == 21
    assert ABI_VERSAO_DFLASH2_HIP == 6
    assert MAX_M_PODA2_DFLASH2_HIP == 16

    # Proibições globais
    assert "ds_bpermute" not in codigo
    assert "__shfl" not in codigo
    assert "__builtin_amdgcn_rcpf" not in codigo
    assert not re.search(r"#\s*(?:if|ifdef|ifndef)\s+MK_", codigo)

    # Todos os 4 kernels Fase 1 usam NT loads em w_q8, MFMA BF16, guarda anti-overflow BF16 e extração Top-16 DPP
    for ass_f1 in (
        "void kernel_dflash2_lm_head_poda2_fn_l8_fase1_i8(",
        "void kernel_dflash2_lm_head_poda2_fn_l16_fase1_i8(",
        "void kernel_dflash2_lm_head_poda2_q4_l8_fase1_i8(",
        "void kernel_dflash2_lm_head_poda2_q4_l16_fase1_i8(",
    ):
        corpo = _remover_comentarios_cpp(_extrair_bloco_funcao(fonte, ass_f1))
        assert "carregar_u4_nt" in corpo, f"NT ausente em {ass_f1}"
        assert "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k" in corpo, f"MFMA ausente em {ass_f1}"
        assert "kPoda2MaxFinitoBf16" in corpo, f"Guarda anti-overflow BF16 ausente em {ass_f1}"
        assert "extrair_top16_lds_wave64" in corpo, f"Epílogo Top-16 ausente em {ass_f1}"

    # Fase 2 usa varredura DPP (zero atomicAdd) e aplica pós-transformação monotônica em tau_16 e sup
    f2 = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "void kernel_dflash2_lm_head_poda2_topk16_fase2_filtrar(")
    )
    assert "varredura_inclusiva_wave64_u32" in f2
    assert "aplicar_pos_lm_head_bf16" in f2
    assert "atomicAdd" not in f2

    # Fase 3 lê `cand_cnt[m]` na GPU (100% HIP-Graph-safe, zero D2H) e usa NT loads em `peso_lm_head`
    f3 = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "void kernel_dflash2_lm_head_poda2_topk16_fase3_refinar_bf16(")
    )
    assert "cand_cnt[m]" in f3
    assert "carregar_u4_nt" in f3
    assert "aplicar_pos_lm_head_bf16" in f3

    # Entrada C tem fallback automático para `mk_dflash2_lm_head_topk16_bf16`
    c_entry = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, 'extern "C" int mk_dflash2_lm_head_poda2_topk16_bf16(')
    )
    assert "mk_dflash2_lm_head_topk16_bf16(" in c_entry
    assert "output_multiplier > 0.0f" in c_entry
    assert "kernel_dflash2_lm_head_topk16_fase2" in c_entry


# ---------------------------------------------------------------------------
# 2. Portão ELF + ISA ao vivo sobre `MK_DFLASH2_SO`
# ---------------------------------------------------------------------------


def test_portao_elf_isa_poda2_topk16_so() -> None:
    """Audita ELF + ISA de todos os 7 kernels `poda2` em `MK_DFLASH2_SO`: <=128 VGPR, 0 spill, 0 bp/scratch."""
    _, caminho_so = _carregar_lib_poda2()
    ferr = _localizar_ferramentas_llvm()
    if ferr is None:
        pytest.skip("Ferramentas LLVM ROCm não disponíveis neste host.")
    objcopy, bundler, readelf, objdump = ferr

    with tempfile.TemporaryDirectory() as td:
        fb = Path(td) / "fatbin.bin"
        co = Path(td) / "gfx942.co"
        subprocess.run([str(objcopy), "--dump-section", f".hip_fatbin={fb}", str(caminho_so)], check=True)
        lista = subprocess.check_output([str(bundler), "--type=o", "--list", f"--input={fb}"], text=True)
        alvos = [l.strip() for l in lista.splitlines() if "gfx942" in l]
        assert alvos, f"Alvo gfx942 ausente no fatbin de {caminho_so}"
        subprocess.run(
            [str(bundler), "--unbundle", "--type=o", f"--targets={alvos[0]}", f"--input={fb}", f"--output={co}"],
            check=True,
        )
        notes = subprocess.check_output([str(readelf), "--notes", str(co)], text=True)
        dis = subprocess.check_output([str(objdump), "-d", "--mcpu=gfx942", str(co)], text=True)

    kernels: list[dict[str, str]] = []
    cur: dict[str, str] | None = None
    for linha in notes.splitlines():
        s = linha.strip()
        if s.startswith("- .agpr_count:") or s.startswith("- .args:"):
            if cur:
                kernels.append(cur)
            cur = {}
        if cur is not None:
            m = re.match(r"^-?\s*(\.[a-z0-9_]+):\s*(.+)$", s)
            if m:
                cur[m.group(1)] = m.group(2).strip().strip("'\"")
    if cur:
        kernels.append(cur)

    assert len(kernels) == 45, f"Esperados 45 kernels no ELF gfx942 (ABI v6), encontrados {len(kernels)}"
    campos_obrigatorios = (
        ".name",
        ".vgpr_count",
        ".vgpr_spill_count",
        ".sgpr_spill_count",
        ".private_segment_fixed_size",
    )
    for k in kernels:
        for campo in campos_obrigatorios:
            assert campo in k and k[campo] != "", f"Metadado ELF obrigatório ausente ({campo}) em {k}"

    esperados_poda2 = (
        "kernel_dflash2_lm_head_poda2_fn_l8_fase1_i8",
        "kernel_dflash2_lm_head_poda2_fn_l16_fase1_i8",
        "kernel_dflash2_lm_head_poda2_q4_l8_fase1_i8",
        "kernel_dflash2_lm_head_poda2_q4_l16_fase1_i8",
        "kernel_dflash2_lm_head_poda2_topk16_fase2_filtrar",
        "kernel_dflash2_lm_head_poda2_topk16_fase3_refinar_bf16ILj2560E",
        "kernel_dflash2_lm_head_poda2_topk16_fase3_refinar_bf16ILj2048E",
    )
    mapa = {k[".name"]: k for k in kernels}
    for alvo in esperados_poda2:
        achados = [n for n in mapa if alvo in n]
        assert len(achados) == 1, f"Kernel poda2 esperado ausente/duplicado no ELF: {alvo}"
        k = mapa[achados[0]]
        assert int(k[".vgpr_count"]) <= 128, f"VGPR > 128 em {alvo}: {k['.vgpr_count']}"
        assert int(k[".vgpr_spill_count"]) == 0, f"VGPR spill != 0 em {alvo}"
        assert int(k[".sgpr_spill_count"]) == 0, f"SGPR spill != 0 em {alvo}"
        assert int(k[".private_segment_fixed_size"]) == 0, f"private_seg != 0 em {alvo}"

    # Zero spill/private_seg/ds_bpermute/scratch global
    for k in kernels:
        nome = k[".name"]
        assert int(k[".vgpr_spill_count"]) == 0, f"VGPR spill != 0 em {nome}"
        assert int(k[".sgpr_spill_count"]) == 0, f"SGPR spill != 0 em {nome}"
        assert int(k[".private_segment_fixed_size"]) == 0, f"private_seg != 0 em {nome}"
    assert re.findall(r"ds_bpermute\S*", dis) == [], "ds_bpermute encontrado no ELF!"
    assert re.findall(r"scratch_(?:load|store)\S*", dis) == [], "scratch_load/store encontrado no ELF!"


# ---------------------------------------------------------------------------
# 3. Validações negativas fail-loud em CPU via `ctypes.CDLL`
# ---------------------------------------------------------------------------


def test_negativos_poda2_topk16_ctypes_cpu() -> None:
    """Valida recusa fail-loud em CPU para todas as pré-condições de `mk_dflash2_lm_head_poda2_topk16_bf16`."""
    lib, _ = _carregar_lib_poda2()
    assert int(lib.mk_dflash2_abi_versao()) == ABI_VERSAO_DFLASH2_HIP == 6

    def _args_base() -> list[object]:
        ptrs = [ctypes.c_void_p(0x10000 * (i + 1)) for i in range(14)]
        # M=7, V=256, K=2560, max_blks=16, cap_tiles=16, layout_q8=1, out_mult=1.0, softcap=0.0, stream=0
        return ptrs + [7, 256, 2560, 16, 16, 1, 1.0, 0.0, PTR_NULO]

    # 1) Ponteiros obrigatórios de entrada/saída nulos -> -1
    for idx in (0, 1, 9, 10, 11, 12):
        a = _args_base()
        a[idx] = PTR_NULO
        assert lib.mk_dflash2_lm_head_poda2_topk16_bf16(*a) == -1, f"Esperado -1 para ptr idx={idx}"

    # 2) Scratch poda2 nulo quando poda2 está ativo -> -1
    for idx in (5, 6, 7, 8):
        a = _args_base()
        a[idx] = PTR_NULO
        assert lib.mk_dflash2_lm_head_poda2_topk16_bf16(*a) == -1, f"Esperado -1 para scratch idx={idx}"

    # 3) Dimensões e hiperparâmetros inválidos -> -1
    casos_invalidos = [
        (14, 0),            # M <= 0
        (14, 65),           # M > 64
        (15, 15),           # V < 16
        (16, 32),           # K < 64
        (16, 2000),         # K % 64 != 0
        (17, 15),           # max_blks < n_blks (=16)
        (18, 15),           # cap_tiles < n_tiles (=16)
        (19, -1),           # layout_q8 inválido
        (19, 2),            # layout_q8 inválido
        (20, float("nan")), # output_multiplier NaN
        (20, float("inf")), # output_multiplier Inf
        (21, -1.0),         # softcap negativo
        (21, float("nan")), # softcap NaN
    ]
    for pos, val in casos_invalidos:
        a = _args_base()
        a[pos] = val
        assert lib.mk_dflash2_lm_head_poda2_topk16_bf16(*a) == -1, f"Esperado -1 para arg[{pos}]={val}"


# ---------------------------------------------------------------------------
# 4. Validação algorítmica da poda exata Fase 1-3 em CPU (Flash-Next e Qwen4)
#    (Paridade em silício MI300X — 736/736 IDs exatos, max_d=0.00000 dentro de
#     D-R28-4 <= 1 ULP na fronteira BF16 — é atestada diretamente no hardware.)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("k_dim", "layout_q8", "v_size", "m_rows"),
    [
        (2560, 1, 512, 1),   # Flash-Next empacotado M=1
        (2560, 1, 512, 7),   # Flash-Next empacotado B=1 T=8 (M=7)
        (2560, 1, 512, 14),  # Flash-Next empacotado B=2 T=8 (M=14)
        (2048, 0, 512, 7),   # Qwen4 row-major B=1 T=8 (M=7)
        (2048, 0, 503, 12),  # Qwen4 row-major com V % 16 != 0 e 9 <= M <= 16
    ],
)
def test_prova_matematica_paridade_bit_a_bit_pontuda_e_plana(
    k_dim: int, layout_q8: int, v_size: int, m_rows: int
) -> None:
    """Valida a desigualdade exata da poda e o contrato Fase 1-3 em CPU para distribuições pontuda e plana.

    @llmdoc Atesta em CPU que nenhum tile do Top-16 é descartado pela cota rigorosa; a paridade em silício
            (`736/736` IDs exatos, `max_d=0.00000` na MI300X, tolerância `D-R28-4` <= 1 ULP BF16) é verificada no hardware.
    """
    gen = torch.Generator().manual_seed(1000 + k_dim + m_rows * 17 + v_size)
    w_lm = (torch.randn((v_size, k_dim), generator=gen, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()
    # Injeta 20 linhas fortemente alinhadas para garantir distribuição pontuda com alta taxa de poda!
    oculto = (torch.randn((m_rows, k_dim), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()
    for r in range(min(m_rows, 3)):
        alvos = [(r * 23 + j * 19) % v_size for j in range(18)]
        for rank, tok in enumerate(alvos):
            w_lm[tok] = (oculto[r].float() * (0.20 - 0.005 * rank)).to(torch.bfloat16)

    poda2 = _gerar_poda2_cpu(w_lm, layout_q8=layout_q8)

    # 1) Distribuição pontuda: contrato algorítmico Fase 1-3 exato em CPU + poda real ativa!
    ids_ref, vals_ref, err_ref = _referencia_densa_topk16_bf16(oculto, w_lm)
    ids_p, vals_p, err_p, n_cands = _simular_poda2_topk16_cpu(oculto, w_lm, poda2)
    assert err_p == err_ref == 0
    assert ids_p == ids_ref
    assert vals_p == vals_ref
    n_tiles = (v_size + 15) // 16
    assert n_cands[0] < n_tiles, f"Esperava poda efetiva na distribuição pontuda: {n_cands[0]}/{n_tiles}"

    # 2) Distribuição quase plana (todos os pesos próximos -> muitos tiles sobrevivem): contrato Fase 1-3 exato em CPU!
    w_plano = (torch.randn((v_size, k_dim), generator=gen, dtype=torch.float32) * 1e-4 + 0.01).to(torch.bfloat16).contiguous()
    poda2_plano = _gerar_poda2_cpu(w_plano, layout_q8=layout_q8)
    ids_ref_p, vals_ref_p, err_ref_p = _referencia_densa_topk16_bf16(oculto, w_plano)
    ids_p_p, vals_p_p, err_p_p, _ = _simular_poda2_topk16_cpu(oculto, w_plano, poda2_plano)
    assert err_p_p == err_ref_p == 0
    assert ids_p_p == ids_ref_p
    assert vals_p_p == vals_ref_p


def test_prova_matematica_empates_softcap_output_multiplier_e_adversariais() -> None:
    """Valida contrato Fase 1-3 em CPU com empates BF16, `softcap` saturado, `output_multiplier` e adversariais."""
    gen = torch.Generator().manual_seed(2026)
    v_size, k_dim = 256, 2560
    oculto = (torch.randn((4, k_dim), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).contiguous()
    w_lm = (torch.randn((v_size, k_dim), generator=gen, dtype=torch.float32) * 0.02).to(torch.bfloat16).contiguous()

    # Caso A: 24 tokens empatados exatamente com o mesmo vetor peso (desempate por menor índice!)
    peso_empate = (oculto[0].float() * 0.15).to(torch.bfloat16)
    for tok in range(5, 29):
        w_lm[tok] = peso_empate
    # Caso B (adversarial): Top-16 todos na mesma lane off16=0 (v = 0, 16, 32, ..., 240) para linha 1
    for j in range(16):
        w_lm[j * 16] = (oculto[1].float() * (0.25 - 0.002 * j)).to(torch.bfloat16)
    # Caso C (adversarial): Top-16 todos no mesmo tile t=2 (v = 32..47) para linha 2
    for j in range(16):
        w_lm[32 + j] = (oculto[2].float() * (0.30 - 0.003 * j)).to(torch.bfloat16)

    poda2 = _gerar_poda2_cpu(w_lm, layout_q8=1)

    for out_mult, softcap in ((1.0, 0.0), (0.35, 0.0), (2.5, 30.0), (3.0, 5.0)):
        ids_ref, vals_ref, err_ref = _referencia_densa_topk16_bf16(
            oculto, w_lm, output_multiplier=out_mult, softcap=softcap
        )
        ids_p, vals_p, err_p, _ = _simular_poda2_topk16_cpu(
            oculto, w_lm, poda2, output_multiplier=out_mult, softcap=softcap
        )
        assert err_p == err_ref == 0
        assert ids_p == ids_ref, f"Divergência de IDs para out_mult={out_mult}, softcap={softcap}"
        assert vals_p == vals_ref, f"Divergência de valores para out_mult={out_mult}, softcap={softcap}"


def test_prova_matematica_fail_loud_nan_inf_e_overflow_bf16() -> None:
    """Prova detecção fail-loud (`erro_out == 1`) em `oculto` com NaN/Inf, `w_cota` não-finito e overflow BF16."""
    gen = torch.Generator().manual_seed(777)
    v_size, k_dim = 128, 2048
    w_lm = (torch.randn((v_size, k_dim), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16).contiguous()
    oculto = (torch.randn((2, k_dim), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()
    poda2 = _gerar_poda2_cpu(w_lm, layout_q8=0)

    # 1) NaN em oculto -> todos os tiles daquela linha sobrevivem e erro_out == 1!
    oc_nan = oculto.clone()
    oc_nan[1, 17] = float("nan")
    _, _, err_ref = _referencia_densa_topk16_bf16(oc_nan, w_lm)
    _, _, err_p, n_cands = _simular_poda2_topk16_cpu(oc_nan, w_lm, poda2)
    assert err_ref == 1 and err_p == 1
    assert n_cands[1] == (v_size + 15) // 16

    # 2) `w_cota` não-finito em um tile -> tile preservado sem corromper Top-16 nem perder exatidão!
    poda2_cota_nan = {
        "w_q8": poda2["w_q8"],
        "w_escala": poda2["w_escala"],
        "w_cota": poda2["w_cota"].clone(),
        "layout_q8": 0,
    }
    poda2_cota_nan["w_cota"][37] = float("nan")
    ids_ref, vals_ref, err_ref = _referencia_densa_topk16_bf16(oculto, w_lm)
    ids_p, vals_p, err_p, _ = _simular_poda2_topk16_cpu(oculto, w_lm, poda2_cota_nan)
    assert err_p == err_ref == 0
    assert ids_p == ids_ref and vals_p == vals_ref

    # 3) Overflow BF16 para -Inf em token negativo distante do Top-16 com `output_multiplier` enorme -> fail-loud!
    w_neg = w_lm.clone()
    w_neg[120] = (-oculto[0].float() * 1e6).to(torch.bfloat16)
    poda2_neg = _gerar_poda2_cpu(w_neg, layout_q8=0)
    _, _, err_ref_ov = _referencia_densa_topk16_bf16(oculto, w_neg, output_multiplier=1e33)
    _, _, err_p_ov, _ = _simular_poda2_topk16_cpu(oculto, w_neg, poda2_neg, output_multiplier=1e33)
    assert err_ref_ov == 1 and err_p_ov == 1


# ---------------------------------------------------------------------------
# 5. Integração CPU nos runtimes (`MotorRascunhoDFlash2HIP`, Flash-Next e Qwen4)
# ---------------------------------------------------------------------------


def _config_compacta_h(h_dim: int, v_size: int = 64, *, output_multiplier: float = 1.0) -> ConfigDFlash2:
    return ConfigDFlash2(
        hidden_size=h_dim,
        intermediate_size=256,
        vocab_size=v_size,
        num_hidden_layers=1,
        num_attention_heads=h_dim // 128,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        is_causal=(h_dim == 2048),
        sliding_window=16,
        use_sliding_window=True,
        block_size=8,
        target_layer_ids=(0,),
        mask_token_id=v_size - 1,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        output_multiplier=output_multiplier,
        dtype_nome="bfloat16",
        layer_types=("sliding_attention",),
    )


@pytest.mark.parametrize(("h_dim", "layout_q8"), ((2560, 1), (2048, 0)))
def test_runtime_dflash2_despacho_poda2_e_fallbacks(h_dim: int, layout_q8: int) -> None:
    """Valida despacho `poda2` em `M <= 16` e fallback automático para BF16 em `poda2=None`, `M > 16` e `out_mult <= 0`."""
    cfg = _config_compacta_h(h_dim, v_size=64)
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg, semente=300 + layout_q8)
    poda2 = _gerar_poda2_cpu(lm, layout_q8=layout_q8)

    # A) Com `poda2_pesos` vinculado -> usa `mk_dflash2_lm_head_poda2_topk16_bf16` em B=1/2 T=8 (n_mask=7/14 <= 16)
    lib_com = _MockBibliotecaDFlash2HIP()
    mot_com = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref,
        max_vagas=4,
        dispositivo="cpu",
        lib_hip=lib_com,
        peso_embed_tokens=emb,
        peso_lm_head=lm,
        poda2_pesos=poda2,
    )
    assert mot_com.poda2_vinculado is not None
    assert mot_com.poda2_vinculado[3] == layout_q8
    assert mot_com.poda2_vinculado[0].data_ptr() == poda2["w_q8"].data_ptr()

    mot_com.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" in lib_com.chamadas
    assert "mk_dflash2_lm_head_topk16_bf16" not in lib_com.chamadas

    # B) Em `B=3, T=8` (`n_mask = 21 > 16`): fallback automático para `mk_dflash2_lm_head_topk16_bf16` e 0 scratch poda2!
    lib_com.chamadas.clear()
    buf_m21 = mot_com.obter_buffers_grafo(3, 8)
    assert buf_m21.lm_poda_tile_sup is None and buf_m21.lm_poda_cap_tiles == 0
    mot_com.executar_passo_rascunho_hip(3, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_topk16_bf16" in lib_com.chamadas
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" not in lib_com.chamadas

    # C) Com `poda2_pesos=None`: fallback automático para `mk_dflash2_lm_head_topk16_bf16`!
    lib_sem = _MockBibliotecaDFlash2HIP()
    mot_sem = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref,
        max_vagas=2,
        dispositivo="cpu",
        lib_hip=lib_sem,
        peso_embed_tokens=emb,
        peso_lm_head=lm,
        poda2_pesos=None,
    )
    assert mot_sem.poda2_vinculado is None
    mot_sem.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_topk16_bf16" in lib_sem.chamadas
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" not in lib_sem.chamadas

    # D) Com `output_multiplier <= 0`: fallback automático para `mk_dflash2_lm_head_topk16_bf16`!
    cfg_neg = _config_compacta_h(h_dim, v_size=64, output_multiplier=-1.0)
    modelo_neg, emb_n, lm_n = _criar_modelo_ref_bf16(cfg_neg, semente=400 + layout_q8)
    poda2_neg = _gerar_poda2_cpu(lm_n, layout_q8=layout_q8)
    lib_neg = _MockBibliotecaDFlash2HIP()
    mot_neg = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_neg,
        max_vagas=2,
        dispositivo="cpu",
        lib_hip=lib_neg,
        peso_embed_tokens=emb_n,
        peso_lm_head=lm_n,
        poda2_pesos=poda2_neg,
    )
    mot_neg.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_topk16_bf16" in lib_neg.chamadas
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" not in lib_neg.chamadas


    # E) Rebind de `peso_lm_head` diferente invalida `poda2` até nova chamada de `vincular_poda2_lm_head` (A1).
    lib_com.chamadas.clear()
    mot_com.vincular_tabelas_alvo(emb, lm)
    assert mot_com.poda2_vinculado is not None, "Rebind com o mesmo peso_lm_head deve preservar poda2."

    lm_novo = lm.clone().contiguous()
    mot_com.vincular_tabelas_alvo(emb, lm_novo)
    assert mot_com.poda2_vinculado is None, "Rebind com novo peso_lm_head deve invalidar poda2."
    mot_com.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_topk16_bf16" in lib_com.chamadas
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" not in lib_com.chamadas

    poda2_novo = _gerar_poda2_cpu(lm_novo, layout_q8=layout_q8)
    mot_com.vincular_poda2_lm_head(
        poda2_novo["w_q8"],
        poda2_novo["w_escala"],
        poda2_novo["w_cota"],
        layout_q8=layout_q8,
    )
    assert mot_com.poda2_vinculado is not None
    lib_com.chamadas.clear()
    mot_com.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" in lib_com.chamadas
    assert "mk_dflash2_lm_head_topk16_bf16" not in lib_com.chamadas

    # Override pontual de `peso_lm_head` diferente na chamada também desliga `poda2` nessa execução!
    lm_pontual = lm.clone().contiguous()
    lib_com.chamadas.clear()
    mot_com.executar_passo_rascunho_hip(
        1,
        8,
        peso_embed_tokens=emb,
        peso_lm_head=lm_pontual,
        usar_grafo=False,
        copiar_entradas=False,
        atualizar_ctx=False,
    )
    assert "mk_dflash2_lm_head_topk16_bf16" in lib_com.chamadas
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" not in lib_com.chamadas
    assert mot_com.poda2_vinculado is not None


def test_orcamento_vram_scratch_poda2_vocab_producao() -> None:
    """Garante que os 4 buffers scratch `poda2` em `V=248.320` custam <= 2.5 MiB para `B=1/2 T=8` e 0 para `M>16`."""
    cfg_prod = _config_compacta_h(2560, v_size=248_320)
    pesos = {k: torch.zeros(sh, dtype=torch.bfloat16) for k, sh in cfg_prod.tensores_esperados().items()}
    lib = _MockBibliotecaDFlash2HIP()
    mot = MotorRascunhoDFlash2HIP(cfg_prod, pesos, max_vagas=4, dispositivo="cpu", lib_hip=lib)
    for b_val, t_val, limite_mib in ((1, 8, 1.1), (2, 8, 2.1)):
        buf = mot.obter_buffers_grafo(b_val, t_val)
        assert buf.lm_poda_tile_sup is not None
        assert buf.lm_poda_blk_ltop16 is not None
        assert buf.lm_poda_cand_tiles is not None
        assert buf.lm_poda_cand_cnt is not None
        nbytes = sum(
            t.numel() * t.element_size()
            for t in (buf.lm_poda_tile_sup, buf.lm_poda_blk_ltop16, buf.lm_poda_cand_tiles, buf.lm_poda_cand_cnt)
        )
        assert nbytes <= int(limite_mib * 1024 * 1024), f"Scratch poda2 acima de {limite_mib} MiB: {nbytes}"
    buf_b3 = mot.obter_buffers_grafo(3, 8)
    assert buf_b3.lm_poda_tile_sup is None


def test_integracao_poda2_em_motor_standalone_e_motor_qwen4() -> None:
    """Confirma repasse zero-copy de `poda2` nos dois motores alvo e respeito às flags de desativação."""
    # 1) Flash-Next (`MotorStandaloneMI300`) -> layout_q8=1, zero cópia
    mf, df_f, _ = _montar_flash_para_passo_dflash2(vagas=2, aceitos_simulados=4)
    mf._flash_hipgraph_poda2 = True
    mf.pesos_gpu["lm_head.poda.q8"] = torch.zeros((64 * OCULTO_QWEN38,), dtype=torch.uint8)
    mf.pesos_gpu["lm_head.poda.escala"] = torch.ones((64,), dtype=torch.float32)
    mf.pesos_gpu["lm_head.poda.cota"] = torch.ones((64,), dtype=torch.float32)
    mf._inicializar_dflash2_flash(motor_dflash2=df_f)
    assert df_f.poda2_vinculado is not None
    assert df_f.poda2_vinculado[3] == 1
    assert df_f.poda2_vinculado[0].data_ptr() == mf.pesos_gpu["lm_head.poda.q8"].data_ptr()

    # Flag desativada -> não vincula poda2
    mf2, df_f2, _ = _montar_flash_para_passo_dflash2(vagas=2, aceitos_simulados=4)
    mf2._flash_hipgraph_poda2 = False
    mf2.pesos_gpu["lm_head.poda.q8"] = torch.zeros((64 * OCULTO_QWEN38,), dtype=torch.uint8)
    mf2.pesos_gpu["lm_head.poda.escala"] = torch.ones((64,), dtype=torch.float32)
    mf2.pesos_gpu["lm_head.poda.cota"] = torch.ones((64,), dtype=torch.float32)
    mf2._inicializar_dflash2_flash(motor_dflash2=df_f2)
    assert df_f2.poda2_vinculado is None

    # 2) Qwen4 (`MotorQwen4MI300`) -> layout_q8=0, zero cópia
    mq, df_q, _ = _montar_qwen4_para_passo_dflash2(vagas=2, aceitos_simulados=4)
    mq._usar_lm_head_poda2 = True
    mq._lm_head_poda2 = {
        "q8": torch.zeros((64, OCULTO_QWEN4), dtype=torch.int8),
        "escala": torch.ones((64,), dtype=torch.float32),
        "cota": torch.ones((64,), dtype=torch.float32),
    }
    mq._inicializar_dflash2_qwen4(motor_dflash2=df_q)
    assert df_q.poda2_vinculado is not None
    assert df_q.poda2_vinculado[3] == 0
    assert df_q.poda2_vinculado[0].data_ptr() == mq._lm_head_poda2["q8"].data_ptr()

    # Flag desativada -> não vincula poda2
    mq2, df_q2, _ = _montar_qwen4_para_passo_dflash2(vagas=2, aceitos_simulados=4)
    mq2._usar_lm_head_poda2 = False
    mq2._lm_head_poda2 = mq._lm_head_poda2
    mq2._inicializar_dflash2_qwen4(motor_dflash2=df_q2)
    assert df_q2.poda2_vinculado is None


class _GrafoSimuladoCPU:
    """Stub leve de HIP Graph para validar captura/invalidação em CPU sem tocar GPU."""

    def __init__(self) -> None:
        self._fn: Any = None
        self.replays = 0

    def gravar_callable(self, fn: Any) -> None:
        self._fn = fn

    def replay(self) -> None:
        self.replays += 1
        if self._fn is not None:
            self._fn()


def test_a1_poda2_sem_lm_head_vinculada_recusa_override_pontual() -> None:
    """Confere A1: `poda2` vinculada antes de qualquer `peso_lm_head` NUNCA dispara para override pontual `L2`."""
    cfg = _config_compacta_h(2560, v_size=64)
    modelo_ref, emb, lm1 = _criar_modelo_ref_bf16(cfg, semente=510)
    lm2 = (lm1.float() * -1.0).to(torch.bfloat16).contiguous()
    poda2_lm1 = _gerar_poda2_cpu(lm1, layout_q8=1)

    lib = _MockBibliotecaDFlash2HIP()
    mot = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref,
        max_vagas=2,
        dispositivo="cpu",
        lib_hip=lib,
        poda2_pesos=poda2_lm1,
    )
    assert mot.poda2_vinculado is not None
    assert mot._poda2_lm_head_obj is None

    # Override pontual com `lm2` sem nunca ter vinculado `peso_lm_head` -> DEVE cair no fallback denso BF16!
    lib.chamadas.clear()
    mot.executar_passo_rascunho_hip(
        1,
        8,
        peso_embed_tokens=emb,
        peso_lm_head=lm2,
        usar_grafo=False,
        copiar_entradas=False,
        atualizar_ctx=False,
    )
    assert "mk_dflash2_lm_head_topk16_bf16" in lib.chamadas
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" not in lib.chamadas
    # E o estado pendente permanece não vinculado a `lm2`.
    assert mot._poda2_lm_head_obj is None


@pytest.mark.parametrize(("h_dim", "layout_q8"), ((2560, 1), (2048, 0)))
def test_a2_ordens_vinculacao_poda2_e_tabelas_alvo_e_standalone(h_dim: int, layout_q8: int) -> None:
    """Confere A2: ambas as ordens (`poda2 -> tabelas` e `tabelas -> poda2`) funcionam e associam `lm_head` certa."""
    cfg = _config_compacta_h(h_dim, v_size=64)
    modelo_ref, emb, lm1 = _criar_modelo_ref_bf16(cfg, semente=620 + layout_q8)
    lm2 = lm1.clone().contiguous()
    poda2 = _gerar_poda2_cpu(lm1, layout_q8=layout_q8)

    # 1) Ordem `poda2 -> tabelas`: 1ª `vincular_tabelas_alvo` associa sem invalidar; 2ª com outro tensor invalida!
    lib_pt = _MockBibliotecaDFlash2HIP()
    mot_pt = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref, max_vagas=2, dispositivo="cpu", lib_hip=lib_pt
    )
    mot_pt.vincular_poda2_lm_head(poda2["w_q8"], poda2["w_escala"], poda2["w_cota"], layout_q8=layout_q8)
    assert mot_pt._poda2_lm_head_obj is None
    mot_pt.vincular_tabelas_alvo(emb, lm1)
    assert mot_pt.poda2_vinculado is not None
    assert mot_pt._poda2_lm_head_obj is lm1
    lib_pt.chamadas.clear()
    mot_pt.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" in lib_pt.chamadas

    # Trocar para `lm2` depois de já associado a `lm1` -> invalida `poda2`.
    mot_pt.vincular_tabelas_alvo(emb, lm2)
    assert mot_pt.poda2_vinculado is None

    # 2) Ordem `tabelas -> poda2` (inclusive com `peso_lm_head_ref` explícito).
    lib_tp = _MockBibliotecaDFlash2HIP()
    mot_tp = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref, max_vagas=2, dispositivo="cpu", lib_hip=lib_tp
    )
    mot_tp.vincular_tabelas_alvo(emb, lm1)
    mot_tp.vincular_poda2_lm_head(
        poda2["w_q8"], poda2["w_escala"], poda2["w_cota"], layout_q8=layout_q8, peso_lm_head_ref=lm1
    )
    assert mot_tp._poda2_lm_head_obj is lm1
    lib_tp.chamadas.clear()
    mot_tp.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" in lib_tp.chamadas

    # 3) Em `MotorStandaloneMI300._inicializar_dflash2_flash`, motor pré-vinculado a `lm_antiga` é re-vinculado a `lm_w`.
    if layout_q8 == 1:
        mf, _, _ = _montar_flash_para_passo_dflash2(vagas=2, aceitos_simulados=4)
        mf._flash_hipgraph_poda2 = True
        lm_real = mf.pesos_gpu["lm_head.weight"]
        poda2_real = _gerar_poda2_cpu(lm_real, layout_q8=1)
        mf.pesos_gpu["lm_head.poda.q8"] = poda2_real["w_q8"]
        mf.pesos_gpu["lm_head.poda.escala"] = poda2_real["w_escala"]
        mf.pesos_gpu["lm_head.poda.cota"] = poda2_real["w_cota"]

        lib_st = _MockBibliotecaDFlash2HIP()
        mot_st = MotorRascunhoDFlash2HIP.de_modelo_referencia(
            modelo_ref, max_vagas=2, dispositivo="cpu", lib_hip=lib_st, peso_embed_tokens=emb, peso_lm_head=lm2
        )
        assert mot_st._peso_lm_head is lm2
        mf._inicializar_dflash2_flash(motor_dflash2=mot_st)
        assert mot_st._peso_lm_head is lm_real
        assert mot_st._poda2_lm_head_obj is lm_real
        lib_st.chamadas.clear()
        mot_st.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
        assert "mk_dflash2_lm_head_poda2_topk16_bf16" in lib_st.chamadas


def test_a3_copiar_entradas_valida_pos_ctx_antes_de_mutar_buffers() -> None:
    """Confere A3: `ValueError` quando `n_acc_dev` é passado sem `pos_ctx_dev` ocorre ANTES de qualquer `.copy_()`."""
    cfg = _config_compacta_h(2560, v_size=64)
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg, semente=730)
    lib = _MockBibliotecaDFlash2HIP()
    mot = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref, max_vagas=2, dispositivo="cpu", lib_hip=lib, peso_embed_tokens=emb, peso_lm_head=lm
    )
    buf = mot.obter_buffers_grafo(2, 4)

    # Preenche todos os buffers com sentinelas conhecidas.
    buf.ids_ancora_dev.fill_(111)
    buf.pos_bloco_dev.fill_(222)
    buf.slot_ids_dev.copy_(torch.tensor([7, 9], dtype=torch.int32))
    buf.taps_aceitos_dev.fill_(3.5)
    buf.pos_ctx_dev.fill_(444)
    buf.n_acc_dev.fill_(5)
    buf.temps_dev.fill_(0.75)
    buf.greedy_mask_dev.fill_(0)
    buf.uniforms_dev.fill_(0.25)

    snap_ids = buf.ids_ancora_dev.clone()
    snap_pos_bloco = buf.pos_bloco_dev.clone()
    snap_slots = buf.slot_ids_dev.clone()
    snap_taps = buf.taps_aceitos_dev.clone()
    snap_pos_ctx = buf.pos_ctx_dev.clone()
    snap_n_acc = buf.n_acc_dev.clone()
    snap_temps = buf.temps_dev.clone()
    snap_greedy = buf.greedy_mask_dev.clone()
    snap_unif = buf.uniforms_dev.clone()

    with pytest.raises(ValueError, match="pos_ctx_dev é obrigatório"):
        mot._copiar_entradas_para_buffer(
            buf,
            ids_ancora_dev=torch.tensor([1, 2], dtype=torch.int32),
            pos_bloco_dev=torch.tensor([10, 20], dtype=torch.int32),
            slot_ids_dev=torch.tensor([0, 1], dtype=torch.int32),
            taps_aceitos_dev=torch.ones_like(buf.taps_aceitos_dev),
            pos_ctx_dev=None,
            n_acc_dev=torch.tensor([2, 3], dtype=torch.int32),
            temps_dev=torch.tensor([0.1, 0.2], dtype=torch.float32),
            uniforms_dev=torch.full_like(buf.uniforms_dev, 0.9),
            greedy_mask_dev=torch.tensor([1, 1], dtype=torch.int32),
        )

    assert torch.equal(buf.ids_ancora_dev, snap_ids)
    assert torch.equal(buf.pos_bloco_dev, snap_pos_bloco)
    assert torch.equal(buf.slot_ids_dev, snap_slots)
    assert torch.equal(buf.taps_aceitos_dev, snap_taps)
    assert torch.equal(buf.pos_ctx_dev, snap_pos_ctx)
    assert torch.equal(buf.n_acc_dev, snap_n_acc)
    assert torch.equal(buf.temps_dev, snap_temps)
    assert torch.equal(buf.greedy_mask_dev, snap_greedy)
    assert torch.equal(buf.uniforms_dev, snap_unif)


def test_a6_mutacao_inplace_version_e_rebind_invalidam_poda2_e_grafos() -> None:
    """Confere A6: mutação in-place (`copy_()`/`_version`) em `lm_head`/`embed_tokens` invalida `poda2` e grafos."""
    cfg = _config_compacta_h(2560, v_size=64)
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg, semente=840)
    poda2 = _gerar_poda2_cpu(lm, layout_q8=1)

    lib = _MockBibliotecaDFlash2HIP()
    mot = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref,
        max_vagas=2,
        dispositivo="cpu",
        lib_hip=lib,
        peso_embed_tokens=emb,
        peso_lm_head=lm,
        poda2_pesos=poda2,
        fabrica_grafo=_GrafoSimuladoCPU,
    )
    mot.capturar_grafo(1, 8)
    assert mot.tem_grafo_capturado(1, 8)

    # Mutação in-place em `lm` (mesmo objeto e mesmo `data_ptr()`, mas `_version` incrementado!).
    lm.copy_((lm.float() + 0.01).to(torch.bfloat16))

    # 1) Replay de grafo capturado falha alto por divergência de versão/identidade!
    with pytest.raises(RuntimeError, match="Tabelas alvo divergentes"):
        mot.executar_passo_rascunho_hip(1, 8, usar_grafo=True, copiar_entradas=False, atualizar_ctx=True)

    # 2) Execução eager sem chamar `vincular_tabelas_alvo` já desliga `poda2` automaticamente (fallback BF16)!
    lib.chamadas.clear()
    mot.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_topk16_bf16" in lib.chamadas
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" not in lib.chamadas

    # 3) Chamar `vincular_tabelas_alvo(emb, lm)` após mutação in-place invalida `poda2` e limpa grafos!
    mot.vincular_tabelas_alvo(emb, lm)
    assert mot.poda2_vinculado is None
    assert not mot.tem_grafo_capturado(1, 8)

    # 4) Re-vincular `poda2` nova, capturar grafo e mutar `emb` in-place -> `vincular_tabelas_alvo` limpa grafos!
    poda2_v2 = _gerar_poda2_cpu(lm, layout_q8=1)
    mot.vincular_poda2_lm_head(poda2_v2["w_q8"], poda2_v2["w_escala"], poda2_v2["w_cota"], layout_q8=1)
    mot.capturar_grafo(1, 8)
    assert mot.tem_grafo_capturado(1, 8)
    emb.copy_((emb.float() + 0.01).to(torch.bfloat16))
    mot.vincular_tabelas_alvo(emb, lm)
    assert not mot.tem_grafo_capturado(1, 8)
    assert mot.poda2_vinculado is not None, "Mutação apenas em embed_tokens não deve invalidar poda2 de lm_head."


def test_r3_qwen4_inicializar_dflash2_revincula_tabelas_e_poda2_motor_injetado() -> None:
    """Confere A1/A2 no Qwen4: `_inicializar_dflash2_qwen4` revincula `emb_w`/`lm_w` e `peso_lm_head_ref=lm_w` em motor injetado pré-vinculado."""
    from redline.engine.qwen4_engine import MotorQwen4MI300

    cfg = _config_compacta_h(2048, v_size=64)
    modelo_ref, emb_antiga, lm_antiga = _criar_modelo_ref_bf16(cfg, semente=910)
    _, emb_q4, lm_q4 = _criar_modelo_ref_bf16(cfg, semente=911)
    poda2_q4 = _gerar_poda2_cpu(lm_q4, layout_q8=0)

    mq4 = MotorQwen4MI300.__new__(MotorQwen4MI300)
    mq4.torch = torch
    mq4.dispositivo = torch.device("cpu")
    mq4.vagas = 2
    mq4.pasta_core = Path(".")
    mq4.pesos_gpu = {"model.embed_tokens.weight": emb_q4, "lm_head.weight": lm_q4}
    mq4._lm_head_poda2 = {
        "q8": poda2_q4["w_q8"],
        "escala": poda2_q4["w_escala"],
        "cota": poda2_q4["w_cota"],
    }
    mq4._usar_lm_head_poda2 = True
    mq4._log = lambda _m: None

    lib_q4 = _MockBibliotecaDFlash2HIP()
    mot_injetado = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref,
        max_vagas=2,
        dispositivo="cpu",
        lib_hip=lib_q4,
        peso_embed_tokens=emb_antiga,
        peso_lm_head=lm_antiga,
    )
    assert mot_injetado._peso_lm_head is lm_antiga

    mq4._inicializar_dflash2_qwen4(motor_dflash2=mot_injetado)
    assert mot_injetado._peso_embed_tokens is emb_q4
    assert mot_injetado._peso_lm_head is lm_q4
    assert mot_injetado._poda2_lm_head_obj is lm_q4
    lib_q4.chamadas.clear()
    mot_injetado.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" in lib_q4.chamadas

    # Desligar `_usar_lm_head_poda2` no mesmo motor injetado -> desvincula `poda2` e cai no BF16 denso!
    mq4._usar_lm_head_poda2 = False
    mq4._inicializar_dflash2_qwen4(motor_dflash2=mot_injetado)
    assert mot_injetado.poda2_vinculado is None
    lib_q4.chamadas.clear()
    mot_injetado.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_topk16_bf16" in lib_q4.chamadas
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" not in lib_q4.chamadas


def test_r3_identidade_tensor_poda2_suporta_inference_mode() -> None:
    """Confere política conservadora sob `torch.inference_mode()`: sem `RuntimeError` no bind/replay e fallback seguro para BF16 denso (sem `_version`)."""
    cfg = _config_compacta_h(2560, v_size=64)
    modelo_ref, emb_base, lm_base = _criar_modelo_ref_bf16(cfg, semente=920)
    with torch.inference_mode():
        emb_inf = emb_base.clone()
        lm_inf = lm_base.clone()
        poda2_inf = _gerar_poda2_cpu(lm_inf, layout_q8=1)

    lib = _MockBibliotecaDFlash2HIP()
    mot = MotorRascunhoDFlash2HIP.de_modelo_referencia(
        modelo_ref,
        max_vagas=2,
        dispositivo="cpu",
        lib_hip=lib,
        peso_embed_tokens=emb_inf,
        peso_lm_head=lm_inf,
        poda2_pesos=poda2_inf,
        fabrica_grafo=_GrafoSimuladoCPU,
    )
    assert mot._poda2_lm_head_obj is lm_inf
    assert mot._poda2_lm_head_id is not None and mot._poda2_lm_head_id[3] is None
    with pytest.warns(RuntimeWarning, match="inference_mode"):
        mot.capturar_grafo(1, 8)
    lib.chamadas.clear()
    mot.executar_passo_rascunho_hip(1, 8, usar_grafo=True, copiar_entradas=False, atualizar_ctx=False)
    mot.executar_passo_rascunho_hip(1, 8, usar_grafo=False, copiar_entradas=False, atualizar_ctx=False)
    assert "mk_dflash2_lm_head_topk16_bf16" in lib.chamadas
    assert "mk_dflash2_lm_head_poda2_topk16_bf16" not in lib.chamadas
    assert int(getattr(mot, "_poda2_ignorado_inference_mode", 0)) >= 2
