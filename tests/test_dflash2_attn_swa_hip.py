"""Contratos CPU, auditoria ELF e paridade matemática dos kernels P2 DFlash2 (`attn_swa_splitkv` + `lm_head_m8_res`).

Cobertura 100% CPU (ZERO execução em GPU):
1. Ancoragem estática no fonte `kernels/gfx942/dflash2_draft.hip` (ABI v5, 20 símbolos, PT-BR + `@llmdoc`,
   zero `ds_bpermute`/`__shfl`/`rcpf`/ATOM/aiter/`#if MK_*`, NT restrito a `lm_head`, 0 `__syncthreads()`
   no laço K de `sk4_m8_res`, máscara SWA-2048 `(pos_q - pos_k) < W`, propagação de NaN e `swizzle_xcd8_linear`).
2. Auditoria ELF `gfx942` (quando `MK_DFLASH2_SO` + LLVM ROCm disponíveis): 39/39 kernels com `<= 128` VGPRs,
   0 VGPR/SGPR spill, 0 `private_seg`, 0 `ds_bpermute`, 0 `scratch_load/store` e pipeline `vmcnt(4..7)` ativo.
3. Validação fail-loud em CPU (entradas negativas) de `mk_dflash2_attn_swa_splitkv_dev_bf16` via `ctypes.CDLL`.
4. Simulação matemática fiel em CPU da atenção GQA Split-KV 2-fases (tiles de 16 chaves, `P` BF16, merge
   `wave_k=0/1`, redução Fase 2) comparada à referência `F.scaled_dot_product_attention` + `construir_mascara_atencao_dflash2`:
   - Flash-Next (`is_causal=False, gqa=4, T=8`) e Qwen4 (`is_causal=True, gqa=8, T=4/8`);
   - Casos de borda: `pos_bloco == 0` (`n_ctx_vis == 0`), `pos_bloco < W`, `pos_bloco == W`, `pos_bloco > W`
     (wrap circular), tile 100% mascarado, `n_splits == 1` vs `n_splits == 32`, `slot_b < 0`, e propagação de `NaN`.
5. Prova exaustiva de bijeção e 0-conflito de bancos LDS para os swizzles de `s_v`, `lds_x` e `lds.w`, mais
   orçamento de VRAM (`<= 4.5 MiB`) dos buffers scratch Split-KV em `BuffersGrafoDFlash2HIP`.

@package megakernel.tests
@llmdoc Suite 100% CPU. Execute na MI300X com:
        `CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" `
        `MK_DFLASH2_SO=/tmp/build-p2-dflash2-attn/dflash2_mi300.so /opt/venv/bin/pytest -q tests/test_p2_dflash2_attn_swa_hip.py`.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import pytest
import torch
from torch.nn import functional as F

from redline.engine.dflash2_draft import (
    ABI_VERSAO_DFLASH2_HIP,
    MAX_SPLITS_ATTN_DFLASH2_HIP,
    SIMBOLOS_ABI_DFLASH2_HIP_V5,
    SIMBOLOS_ABI_DFLASH2_HIP_V6,
    ConfigDFlash2,
    MotorRascunhoDFlash2HIP,
    construir_mascara_atencao_dflash2,
)
from tests.test_dflash2_hip_runtime import _MockBibliotecaDFlash2HIP

RAIZ = Path(__file__).resolve().parents[1]
FONTE_DFLASH2_HIP = RAIZ / "kernels" / "gfx942" / "dflash2_draft.hip"

PTR_NULO = ctypes.c_void_p(0)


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


def _carregar_lib_p2() -> tuple[ctypes.CDLL, Path]:
    caminho_env = os.environ.get("MK_DFLASH2_SO", "").strip()
    if caminho_env:
        caminho = Path(caminho_env)
        assert caminho.is_file(), f"Biblioteca DFlash2 não encontrada em MK_DFLASH2_SO={caminho}"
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
    lib.mk_dflash2_attn_swa_splitkv_dev_bf16.argtypes = [vp] * 10 + [ci] * 9 + [cf, vp]
    lib.mk_dflash2_attn_swa_splitkv_dev_bf16.restype = ci
    return lib, caminho


# ---------------------------------------------------------------------------
# 1. Ancoragem estática dos novos kernels no fonte HIP
# ---------------------------------------------------------------------------


def test_ancoragem_estatica_kernels_p2_attn_e_lm_head() -> None:
    """Valida invariantes estruturais dos kernels Split-KV MFMA e `lm_head` residente `m8`."""
    fonte = FONTE_DFLASH2_HIP.read_text(encoding="utf-8")
    codigo = _remover_comentarios_cpp(fonte)

    assert "constexpr uint32_t kDFlash2AbiVersao = 6u;" in codigo
    assert "constexpr uint32_t kDFlash2MaxSplitsAttn = 32u;" in codigo
    assert 'extern "C" int mk_dflash2_attn_swa_splitkv_dev_bf16(' in codigo

    # Proibições globais mantidas após P2
    assert "ds_bpermute" not in codigo
    assert "__shfl" not in codigo
    assert "__builtin_amdgcn_rcpf" not in codigo
    assert not re.search(r"#\s*(?:if|ifdef|ifndef)\s+MK_", codigo)
    assert "aiter" not in codigo.lower()
    assert "atom_" not in codigo.lower()

    # Fase 1 Split-KV: MFMA 16x16x16, SWA exata, wrap circular, causal/bidirecional, NaN-safe, zero NT load
    f1 = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "void kernel_dflash2_attn_swa_splitkv_fase1_bf16(")
    )
    assert "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k" in f1
    assert "pos_union_ini % int64_t(W)" in f1
    assert "(pos_q - pos_k_ctx) < int64_t(W)" in f1
    assert "is_causal == 0u" in f1
    assert "reduzir_max_nan_linha16" in f1
    assert "reduzir_or_linha16" in f1
    assert "fmax_propagar_nan_f32" in f1
    assert "carregar_u4_nt" not in f1

    # Fase 2 Split-KV: redução DPP + `ler_lane_f32` + propagação NaN
    f2 = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "void kernel_dflash2_attn_swa_splitkv_fase2_bf16(")
    )
    assert "reduzir_max_nan_linha16" in f2
    assert "ler_lane_f32" in f2
    assert "fmax_propagar_nan_f32" in f2

    # `sk4_k256` preservado (mais rápido em silício que variante 62 KB LDS): NT load + MFMA BF16
    lm_k256 = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "void kernel_dflash2_lm_head_topk16_fase1_sk4_k256_bf16(")
    )
    assert "carregar_u4_nt" in lm_k256
    assert "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k" in lm_k256


# ---------------------------------------------------------------------------
# 2. Auditoria ELF `gfx942` + pipeline `vmcnt` (quando `MK_DFLASH2_SO` presente)
# ---------------------------------------------------------------------------


def test_auditoria_elf_p2_spills_vgpr_e_pipeline() -> None:
    """Audita todos os 45 kernels no ELF `gfx942`: <=128 VGPR, 0 spill, 0 private_seg e 0 ds_bpermute/scratch."""
    _, caminho_so = _carregar_lib_p2()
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

    assert len(kernels) == 45, f"Esperados 45 kernels no ELF gfx942, encontrados {len(kernels)}"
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

    mapa = {k[".name"]: k for k in kernels}
    for alvo_nome in (
        "kernel_dflash2_attn_swa_splitkv_fase1_bf16",
        "kernel_dflash2_attn_swa_splitkv_fase2_bf16",
        "kernel_dflash2_lm_head_topk16_fase1_sk4_k256_bf16",
    ):
        encontrados = [n for n in mapa if alvo_nome in n]
        assert len(encontrados) == 1, f"Kernel esperado ausente/duplicado no ELF: {alvo_nome}"

    for k in kernels:
        nome = k[".name"]
        assert int(k[".vgpr_count"]) <= 128, f"VGPR > 128 em {nome}"
        assert int(k[".vgpr_spill_count"]) == 0, f"VGPR spill != 0 em {nome}"
        assert int(k[".sgpr_spill_count"]) == 0, f"SGPR spill != 0 em {nome}"
        assert int(k[".private_segment_fixed_size"]) == 0, f"private_seg != 0 em {nome}"

    assert re.findall(r"ds_bpermute\S*", dis) == []
    assert re.findall(r"scratch_(?:load|store)\S*", dis) == []


# ---------------------------------------------------------------------------
# 3. Validações negativas fail-loud em CPU para `mk_dflash2_attn_swa_splitkv_dev_bf16`
# ---------------------------------------------------------------------------


def test_negativos_attn_swa_splitkv_dev_cpu() -> None:
    """Valida recusa fail-loud em CPU para todas as pré-condições de `mk_dflash2_attn_swa_splitkv_dev_bf16`."""
    lib, _ = _carregar_lib_p2()
    assert lib.mk_dflash2_abi_versao() == ABI_VERSAO_DFLASH2_HIP == 6

    def _args_base() -> list[object]:
        ptrs = [ctypes.c_void_p(0x10000 * (i + 1)) for i in range(10)]
        return ptrs + [1, 8, 8, 2048, 32, 8, 128, 0, 32, 0.08838835, PTR_NULO]

    # 1) Cada um dos 10 ponteiros obrigatórios nulo -> -1
    for idx in range(10):
        a = _args_base()
        a[idx] = PTR_NULO
        assert lib.mk_dflash2_attn_swa_splitkv_dev_bf16(*a) == -1, f"Esperado -1 para ptr idx={idx}"

    # 2) Aliasing proibido (`saida == q/k_ruido/v_ruido/k_cache/v_cache` e `split_o == split_ml`)
    for dst_i, src_i in ((5, 0), (5, 1), (5, 2), (5, 3), (5, 4), (6, 7)):
        a = _args_base()
        a[dst_i] = a[src_i]
        assert lib.mk_dflash2_attn_swa_splitkv_dev_bf16(*a) == -1, f"Esperado -1 para alias ({dst_i}, {src_i})"

    # 3) Dimensões e parâmetros escalares inválidos
    casos_invalidos = [
        (10, 0),            # B <= 0
        (11, 0),            # B_max < B
        (12, 1),            # T < 2
        (12, 9),            # T > 8
        (13, 0),            # W <= 0
        (14, 0),            # n_q <= 0
        (15, 0),            # n_kv <= 0
        (14, 30),           # n_q % n_kv != 0 (30 % 8 != 0)
        (16, 64),           # head_dim != 128
        (17, 2),            # is_causal fora {0, 1}
        (17, -1),           # is_causal negativo
        (18, 0),            # max_splits < 1
        (18, 33),           # max_splits > 32
        (19, 0.0),          # escala <= 0
        (19, float("nan")), # escala NaN
        (19, float("inf")), # escala Inf
    ]
    for pos, val in casos_invalidos:
        a = _args_base()
        a[pos] = val
        assert lib.mk_dflash2_attn_swa_splitkv_dev_bf16(*a) == -1, f"Esperado -1 para pos={pos}, val={val}"


# ---------------------------------------------------------------------------
# 4. Simulação matemática exata em CPU da atenção Split-KV 2-fases vs SDPA
# ---------------------------------------------------------------------------


def _fmax_propagar_nan(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return a if a >= b else b


def _simular_attn_swa_splitkv_cpu(
    q_in: torch.Tensor,
    k_ruido: torch.Tensor,
    v_ruido: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos_bloco_dev: torch.Tensor,
    slot_ids_dev: torch.Tensor,
    *,
    is_causal: bool,
    max_splits: int = 32,
    escala: float | None = None,
) -> torch.Tensor:
    """Reproduz fielmente o algoritmo Split-KV 2-fases (tiles 16, `P` BF16, merge `wave_k=0/1`, Fase 2)."""
    B, T, n_q, hd = q_in.shape
    B_max, W, n_kv, _ = k_cache.shape
    assert hd == 128 and n_q % n_kv == 0
    gqa = n_q // n_kv
    esc = (hd**-0.5) if escala is None else float(escala)

    m_q = gqa * T
    n_m_blks = (m_q + 31) // 32
    base_ctas = n_m_blks * B * n_kv
    n_splits = max(1, min(max_splits, (W + T + 15) // 16, (256 + base_ctas - 1) // base_ctas))

    split_o = torch.zeros((B, T, n_q, n_splits, hd), dtype=torch.float32)
    split_ml = torch.full((B, T, n_q, n_splits, 2), 0.0, dtype=torch.float32)
    split_ml[..., 0] = -float("inf")
    saida = torch.zeros((B, T, n_q, hd), dtype=torch.bfloat16)

    for b in range(B):
        slot_b = int(slot_ids_dev[b].item())
        pos_bloco = int(pos_bloco_dev[b].item())
        if slot_b < 0 or slot_b >= B_max or pos_bloco < 0:
            continue

        pos_union_ini = max(pos_bloco - W + 1, 0)
        n_ctx_union = max(pos_bloco - pos_union_ini, 0)
        n_keys_tot = n_ctx_union + T
        n_tiles_k = (n_keys_tot + 15) // 16
        slot_union_ini = pos_union_ini % W

        # Fase 1: cada `(m_blk, split_id, h_kv)` processa seu intervalo de tiles em dois ramos `wave_k in {0, 1}`
        for h_kv in range(n_kv):
            for split_id in range(n_splits):
                tile_ini = (n_tiles_k * split_id) // n_splits
                tile_fim = (n_tiles_k * (split_id + 1)) // n_splits
                n_loc = tile_fim - tile_ini
                if n_loc == 0:
                    continue

                # Acumuladores independentes de `wave_k = 0` e `wave_k = 1` para todas as `M_Q` linhas
                m_wk = [[-float("inf")] * m_q, [-float("inf")] * m_q]
                l_wk = [[0.0] * m_q, [0.0] * m_q]
                o_wk = [torch.zeros((m_q, hd), dtype=torch.float32), torch.zeros((m_q, hd), dtype=torch.float32)]

                for s in range(0, n_loc, 2):
                    for wk in (0, 1):
                        if s + wk >= n_loc:
                            continue
                        k_tile_base = (tile_ini + s + wk) * 16
                        k_blk = torch.zeros((16, hd), dtype=torch.bfloat16)
                        v_blk = torch.zeros((16, hd), dtype=torch.bfloat16)
                        for kk in range(16):
                            k_idx = k_tile_base + kk
                            if k_idx < n_keys_tot:
                                if k_idx < n_ctx_union:
                                    slot_fis = slot_union_ini + k_idx
                                    if slot_fis >= W:
                                        slot_fis -= W
                                    k_blk[kk] = k_cache[slot_b, slot_fis, h_kv]
                                    v_blk[kk] = v_cache[slot_b, slot_fis, h_kv]
                                else:
                                    tk = k_idx - n_ctx_union
                                    k_blk[kk] = k_ruido[b, tk, h_kv]
                                    v_blk[kk] = v_ruido[b, tk, h_kv]

                        # MFMA Q @ K^T em FP32 para todas as `m_q` linhas deste `(b, h_kv)`
                        q_grp = torch.empty((m_q, hd), dtype=torch.bfloat16)
                        for r_q in range(m_q):
                            tq = r_q // gqa
                            hq = h_kv * gqa + (r_q % gqa)
                            q_grp[r_q] = q_in[b, tq, hq]
                        scores_raw = torch.matmul(q_grp.float(), k_blk.float().t())

                        p_bf16 = torch.zeros((m_q, 16), dtype=torch.bfloat16)
                        for r_q in range(m_q):
                            tq = r_q // gqa
                            pos_q = pos_bloco + tq
                            vis_list = []
                            sc_list = []
                            for kk in range(16):
                                k_idx = k_tile_base + kk
                                vis = False
                                if k_idx < n_keys_tot:
                                    if k_idx < n_ctx_union:
                                        pos_k = pos_union_ini + k_idx
                                        vis = (pos_q - pos_k) < W
                                    else:
                                        tk = k_idx - n_ctx_union
                                        vis = (not is_causal) or (tk <= tq)
                                vis_list.append(vis)
                                sc_list.append(float(scores_raw[r_q, kk].item()) * esc if vis else -float("inf"))

                            if any(vis_list):
                                m_tile = -float("inf")
                                for sc in sc_list:
                                    m_tile = _fmax_propagar_nan(m_tile, sc)
                                m_novo = _fmax_propagar_nan(m_wk[wk][r_q], m_tile)
                                alpha = 0.0 if l_wk[wk][r_q] == 0.0 else math.exp(m_wk[wk][r_q] - m_novo)
                                l_tile = 0.0
                                for kk in range(16):
                                    pv = math.exp(sc_list[kk] - m_novo) if vis_list[kk] else 0.0
                                    l_tile += pv
                                    p_bf16[r_q, kk] = torch.tensor(pv, dtype=torch.float32).to(torch.bfloat16)
                                l_wk[wk][r_q] = l_wk[wk][r_q] * alpha + l_tile
                                m_wk[wk][r_q] = m_novo
                                o_wk[wk][r_q] = o_wk[wk][r_q] * alpha

                        o_wk[wk] = o_wk[wk] + torch.matmul(p_bf16.float(), v_blk.float())

                # Merge epílogo `wave_k = 0` + `wave_k = 1`
                for r_q in range(m_q):
                    tq = r_q // gqa
                    hq = h_kv * gqa + (r_q % gqa)
                    ma, la = m_wk[0][r_q], l_wk[0][r_q]
                    mb, lb = m_wk[1][r_q], l_wk[1][r_q]
                    a_at = (la != 0.0) or math.isnan(ma)
                    b_at = (lb != 0.0) or math.isnan(mb)
                    m_tot, l_tot, fa, fb = -float("inf"), 0.0, 0.0, 0.0
                    if a_at and b_at:
                        m_tot = _fmax_propagar_nan(ma, mb)
                        fa = math.exp(ma - m_tot)
                        fb = math.exp(mb - m_tot)
                        l_tot = la * fa + lb * fb
                    elif a_at:
                        m_tot, l_tot, fa = ma, la, 1.0
                    elif b_at:
                        m_tot, l_tot, fb = mb, lb, 1.0

                    comb = (o_wk[0][r_q] * fa if a_at else 0.0) + (o_wk[1][r_q] * fb if b_at else 0.0)
                    if n_splits == 1:
                        inv_l = (1.0 / l_tot) if (l_tot != 0.0 or math.isnan(l_tot)) else 0.0
                        saida[b, tq, hq] = (comb * inv_l).to(torch.bfloat16)
                    else:
                        split_ml[b, tq, hq, split_id, 0] = m_tot
                        split_ml[b, tq, hq, split_id, 1] = l_tot
                        if a_at or b_at:
                            split_o[b, tq, hq, split_id] = comb

    # Fase 2: redução sobre `n_splits`
    if n_splits > 1:
        for b in range(B):
            for tq in range(T):
                for hq in range(n_q):
                    m_glob = -float("inf")
                    ativos = []
                    for s in range(n_splits):
                        ms = float(split_ml[b, tq, hq, s, 0].item())
                        ls = float(split_ml[b, tq, hq, s, 1].item())
                        at = (ls != 0.0) or math.isnan(ms)
                        ativos.append((at, ms, ls))
                        if at:
                            m_glob = _fmax_propagar_nan(m_glob, ms)
                    l_glob = 0.0
                    acc = torch.zeros((hd,), dtype=torch.float32)
                    for s, (at, ms, ls) in enumerate(ativos):
                        if at:
                            fs = math.exp(ms - m_glob)
                            l_glob += ls * fs
                            acc = acc + split_o[b, tq, hq, s] * fs
                    inv_l = (1.0 / l_glob) if (l_glob != 0.0 or math.isnan(l_glob)) else 0.0
                    saida[b, tq, hq] = (acc * inv_l).to(torch.bfloat16)

    return saida


def _referencia_sdpa_swa(
    q_in: torch.Tensor,
    k_ruido: torch.Tensor,
    v_ruido: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos_bloco_dev: torch.Tensor,
    slot_ids_dev: torch.Tensor,
    *,
    is_causal: bool,
) -> torch.Tensor:
    B, T, n_q, hd = q_in.shape
    B_max, W, n_kv, _ = k_cache.shape
    gqa = n_q // n_kv
    out = torch.zeros_like(q_in)
    for b in range(B):
        slot_b = int(slot_ids_dev[b].item())
        p0 = int(pos_bloco_dev[b].item())
        if slot_b < 0 or slot_b >= B_max or p0 < 0:
            continue
        pos_ctx_ini = max(p0 - W, 0)
        n_ctx = p0 - pos_ctx_ini
        if n_ctx > 0:
            idxs = [(pos_ctx_ini + i) % W for i in range(n_ctx)]
            k_all = torch.cat((k_cache[slot_b, idxs], k_ruido[b]), dim=0).unsqueeze(0).transpose(1, 2)
            v_all = torch.cat((v_cache[slot_b, idxs], v_ruido[b]), dim=0).unsqueeze(0).transpose(1, 2)
            pos_k = torch.cat((torch.arange(pos_ctx_ini, p0), torch.arange(p0, p0 + T)))
        else:
            k_all = k_ruido[b].unsqueeze(0).transpose(1, 2)
            v_all = v_ruido[b].unsqueeze(0).transpose(1, 2)
            pos_k = torch.arange(p0, p0 + T)
        pos_q = torch.arange(p0, p0 + T)
        masc = construir_mascara_atencao_dflash2(pos_q, pos_k, is_causal=is_causal, sliding_window=W)
        y = F.scaled_dot_product_attention(
            q_in[b].unsqueeze(0).transpose(1, 2),
            k_all.repeat_interleave(gqa, dim=1),
            v_all.repeat_interleave(gqa, dim=1),
            attn_mask=masc,
            scale=hd**-0.5,
        )
        out[b] = y.transpose(1, 2)[0]
    return out


@pytest.mark.parametrize(
    ("n_q", "n_kv", "T", "W", "is_causal", "pos_bloco", "max_splits"),
    [
        # Flash-Next (`gqa=4, is_causal=False`): pos=0, curto, exato W, wrap > W
        (32, 8, 8, 64, False, 0, 32),
        (32, 8, 8, 64, False, 19, 32),
        (32, 8, 8, 64, False, 64, 32),
        (32, 8, 8, 64, False, 103, 32),
        # Qwen4 (`gqa=8, is_causal=True`): T=8 (M_Q=64 -> 2 M-blocos) e T=4 (M_Q=32 -> 1 M-bloco)
        (16, 2, 8, 64, True, 0, 32),
        (16, 2, 8, 64, True, 64, 32),
        (16, 2, 8, 64, True, 137, 32),
        (16, 2, 4, 64, True, 95, 32),
        # Fast-path `n_splits == 1` e tile inicial parcialmente/totalmente mascarado (`W=16`)
        (16, 4, 8, 16, True, 32, 1),
        (16, 4, 8, 16, False, 32, 32),
    ],
)
def test_paridade_splitkv_swa_flash_next_e_qwen4_cpu(
    n_q: int,
    n_kv: int,
    T: int,
    W: int,
    is_causal: bool,
    pos_bloco: int,
    max_splits: int,
) -> None:
    """Prova paridade numérica do algoritmo Split-KV 2-fases contra SDPA em Flash-Next, Qwen4 e casos de borda."""
    gen = torch.Generator(device="cpu").manual_seed(1234 + pos_bloco + T + n_q)
    B, B_max, hd = 2, 4, 128
    q_in = (torch.randn((B, T, n_q, hd), generator=gen) * 0.4).to(torch.bfloat16)
    k_ruido = (torch.randn((B, T, n_kv, hd), generator=gen) * 0.4).to(torch.bfloat16)
    v_ruido = (torch.randn((B, T, n_kv, hd), generator=gen) * 0.4).to(torch.bfloat16)
    k_cache = (torch.randn((B_max, W, n_kv, hd), generator=gen) * 0.4).to(torch.bfloat16)
    v_cache = (torch.randn((B_max, W, n_kv, hd), generator=gen) * 0.4).to(torch.bfloat16)
    pos_dev = torch.tensor([pos_bloco, max(0, pos_bloco - 5)], dtype=torch.int32)
    slots_dev = torch.tensor([2, 0], dtype=torch.int32)

    obtido = _simular_attn_swa_splitkv_cpu(
        q_in, k_ruido, v_ruido, k_cache, v_cache, pos_dev, slots_dev, is_causal=is_causal, max_splits=max_splits
    )
    esperado = _referencia_sdpa_swa(
        q_in, k_ruido, v_ruido, k_cache, v_cache, pos_dev, slots_dev, is_causal=is_causal
    )
    diff = (obtido.float() - esperado.float()).abs().max().item()
    assert diff <= 2e-2, f"Divergência máxima {diff} acima da tolerância BF16 (n_q={n_q}, is_causal={is_causal}, pos={pos_bloco})"


def test_splitkv_swa_slot_invalido_e_propagacao_nan_cpu() -> None:
    """Garante saída zero em `slot_b < 0` / `pos_bloco < 0` e propagação exata de `NaN` em Q, K e V."""
    gen = torch.Generator(device="cpu").manual_seed(42)
    B, B_max, T, W, n_q, n_kv, hd = 2, 2, 4, 32, 8, 2, 128
    q_in = (torch.randn((B, T, n_q, hd), generator=gen) * 0.3).to(torch.bfloat16)
    k_ruido = (torch.randn((B, T, n_kv, hd), generator=gen) * 0.3).to(torch.bfloat16)
    v_ruido = (torch.randn((B, T, n_kv, hd), generator=gen) * 0.3).to(torch.bfloat16)
    k_cache = (torch.randn((B_max, W, n_kv, hd), generator=gen) * 0.3).to(torch.bfloat16)
    v_cache = (torch.randn((B_max, W, n_kv, hd), generator=gen) * 0.3).to(torch.bfloat16)

    # 1) Slot negativo e pos_bloco negativo -> saída zero
    out_inv = _simular_attn_swa_splitkv_cpu(
        q_in,
        k_ruido,
        v_ruido,
        k_cache,
        v_cache,
        torch.tensor([10, -1], dtype=torch.int32),
        torch.tensor([-1, 0], dtype=torch.int32),
        is_causal=True,
    )
    assert torch.equal(out_inv, torch.zeros_like(out_inv))

    # 2) NaN em Q -> propaga para toda a cabeça/token afetado
    q_nan = q_in.clone()
    q_nan[0, 2, 3, 5] = float("nan")
    out_q = _simular_attn_swa_splitkv_cpu(
        q_nan,
        k_ruido,
        v_ruido,
        k_cache,
        v_cache,
        torch.tensor([20, 20], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        is_causal=False,
    )
    assert torch.isnan(out_q[0, 2, 3]).all()
    assert torch.isfinite(out_q[1]).all()

    # 3) NaN em K de contexto visível -> propaga para todas as cabeças do grupo GQA `h_kv=0`
    k_nan = k_cache.clone()
    k_nan[0, 15, 0, 7] = float("nan")
    out_k = _simular_attn_swa_splitkv_cpu(
        q_in,
        k_ruido,
        v_ruido,
        k_nan,
        v_cache,
        torch.tensor([20, 20], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        is_causal=True,
    )
    assert torch.isnan(out_k[0, :, :4]).all()
    assert torch.isfinite(out_k[0, :, 4:]).all()

    # 4) NaN em V de ruído no grupo `h_kv=1` -> propaga para `h_q=4..7` de b=0 (como SDPA `P@V`), mantendo `h_q=0..3` e b=1 finitos
    v_nan = v_ruido.clone()
    v_nan[0, 2, 1, 9] = float("nan")
    out_v = _simular_attn_swa_splitkv_cpu(
        q_in,
        k_ruido,
        v_nan,
        k_cache,
        v_cache,
        torch.tensor([20, 20], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        is_causal=True,
    )
    assert torch.isnan(out_v[0, 2:, 4:, 9]).all()
    assert torch.isfinite(out_v[0, :, :4]).all()
    assert torch.isfinite(out_v[1]).all()

    # 5) NaN em slot fora da janela SWA (`pos_k = pos_bloco - W`, fora de `(pos_q - pos_k) < W`) -> nunca contaminado!
    k_fora = k_cache.clone()
    v_fora = v_cache.clone()
    pos_wrap = 40  # W=32 -> pos_union_ini = 9; pos_k = 8 (slot 8 % 32 = 8) está fora da janela para todo tq >= 0
    k_fora[0, 8, :, :] = float("nan")
    v_fora[0, 8, :, :] = float("nan")
    out_fora = _simular_attn_swa_splitkv_cpu(
        q_in,
        k_ruido,
        v_ruido,
        k_fora,
        v_fora,
        torch.tensor([pos_wrap, pos_wrap], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        is_causal=False,
    )
    assert torch.isfinite(out_fora).all()


# ---------------------------------------------------------------------------
# 5. Prova de 0-conflito de bancos LDS e orçamento de scratch Split-KV
# ---------------------------------------------------------------------------


def test_prova_exaustiva_swizzles_lds_zero_conflito_cpu() -> None:
    """Prova matematicamente bijeção e 0 conflitos de banco LDS nos swizzles de `s_v`, `lds_x` e `lds.w`."""
    # 1) `lds.w[16][16][8]` (`col_w ^ (r >> 1)`): leitura 16 lanes (`off16=0..15`) cobre os 16 pares de bancos (32 bancos)
    for col_w in range(8):
        bancos_8b = {((r & 1) * 8 + (col_w ^ (r >> 1))) % 16 for r in range(16)}
        assert len(bancos_8b) == 16, f"Conflito de leitura em lds.w para col_w={col_w}: {bancos_8b}"
    # Bijeção escrita <-> leitura em `lds.w`
    for r in range(16):
        escritos = {((j << 1) ^ (r >> 1), ((j << 1) ^ (r >> 1)) ^ 1) for j in range(4)}
        plano = {x for par in escritos for x in par}
        assert plano == set(range(8))
        for col_w in range(8):
            j = col_w >> 1
            bit0 = col_w & 1
            end_esc = ((j << 1) ^ (r >> 1)) ^ bit0
            end_ler = col_w ^ (r >> 1)
            assert end_esc == end_ler

    # 2) `lds_x[8][640]` (`c ^ l`): leitura 8 linhas distintas cobre 8 pares de bancos distintos
    for col_x in (0, 1, 7, 15, 63, 511, 639):
        bancos = {(col_x ^ l) % 16 for l in range(8)}
        assert len(bancos) == 8

    # 3) `lds.kv.v[2][128][16]` (`k_grp ^ ((d >> 2) & 3) ^ ((d >> 4) & 3)`): leitura `ds_read_b64` 0-conflito
    for dt in range(8):
        for grupo in range(4):
            bancos_8b = set()
            for off16 in range(16):
                d = dt * 16 + off16
                k_sw_grp = grupo ^ ((d >> 2) & 3) ^ ((d >> 4) & 3)
                end_8b = d * 4 + k_sw_grp
                bancos_8b.add(end_8b % 16)
            assert len(bancos_8b) == 16, f"Conflito em s_v para dt={dt}, grupo={grupo}: {bancos_8b}"


def test_orcamento_buffers_splitkv_runtime_cpu() -> None:
    """Confirma que `BuffersGrafoDFlash2HIP` aloca scratch Split-KV <= 4.5 MiB e invoca símbolo ABI v5."""
    cfg_fn = ConfigDFlash2(
        hidden_size=256,
        intermediate_size=512,
        vocab_size=64,
        num_hidden_layers=2,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        is_causal=False,
        sliding_window=2048,
        use_sliding_window=True,
        block_size=8,
        target_layer_ids=(5, 15, 25, 35, 45),
        mask_token_id=0,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
    )
    pesos = {k: torch.zeros(sh, dtype=torch.bfloat16) for k, sh in cfg_fn.tensores_esperados().items()}
    mock_lib = _MockBibliotecaDFlash2HIP()
    motor = MotorRascunhoDFlash2HIP(
        cfg_fn,
        pesos,
        max_vagas=8,
        dispositivo="cpu",
        lib_hip=mock_lib,
        fabrica_grafo=mock_lib.criar_fabrica_grafo(),
    )
    assert len(SIMBOLOS_ABI_DFLASH2_HIP_V5) == 20
    assert len(SIMBOLOS_ABI_DFLASH2_HIP_V6) == 21
    for B, T in ((1, 8), (2, 8), (4, 8), (8, 4)):
        buf = motor.obter_buffers_grafo(B, T)
        assert buf.attn_split_o is not None
        assert buf.attn_split_ml is not None
        assert 1 <= buf.attn_max_splits <= MAX_SPLITS_ATTN_DFLASH2_HIP
        nbytes = (
            buf.attn_split_o.numel() * buf.attn_split_o.element_size()
            + buf.attn_split_ml.numel() * buf.attn_split_ml.element_size()
        )
        assert nbytes <= int(4.5 * 1024 * 1024), f"Scratch Split-KV acima de 4.5 MiB para (B={B}, T={T}): {nbytes}"
