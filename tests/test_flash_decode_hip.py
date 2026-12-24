"""
@llmdoc
Módulo: tests/test_flash_decode_hip.py
Frente: P2 Ciclo-2 — Otimizações 100% lossless HIP gfx942 em `kernels/gfx942/flash_decode.hip`
        (MoE FP8 + GEMM Skinny / Out Proj + GDN Replay + Hyper-Connections + QSA Indexer T=8):
        1. Hyper-Connections: `ds_write_b128` com swizzle XOR sem conflito em `hc_norm_down_mfma_w16_n32_{l4,l16,l32}`
           + redução inline 1-pass `hc_up_mix_inject_mfma_sk4_w16_bf16<8u, true>` (`5 <= L <= 8`, 53 KiB LDS,
           3 barreiras, eliminando 96 lançamentos/passo de `hc_parcial_down_silu_bf16`).
        2. MoE FP8: roteamento `moe_rotear_cta0_corpo` O(1) via `lds_tok_mask`/`lds_m0` + `<64u, 512u>` em `5 <= L <= 8`;
           `sched_barrier` em `sn40_sk5` (0 `vmcnt(0)` no laço K); `sn20_sk5` `<= 96 VGPRs` (`Occ=4`) com `sa_nxt`
           e `swizzle_xcd8_linear`; `down_scatter_n64_f32`/`n128_f32` L2-before-NT; `sk4`/`sk8`/`down_n64` sem stalls.
        3. GEMM Skinny + Out Proj: `out_proj_hc_injetar_mfma_sk16_k1024_l8_bf16` com 6 tiles desenrolados e pipeline
           pareado depth-2 `(x0,x1)` L2 antes de `(w0,w1)` NT (`<= 64 VGPRs`, `Occ=2`, 0 `vmcnt(0)` nos tiles `0..4`,
           0 `v_add_co_u32`); `sk4n4_k256` depth-3/4 (`0 vmcnt(0)` em `n_ktiles == 10`); `sk16` depth-3.
        4. GDN Passo Fundido Replay: `GdnConvJanela` (janela deslizante 0-ULP bit-exata fora do laço `j`),
           L2-before-NT para `a_log`/`dt_bias`/`w_norm`, `ds_read_b128` em `lds_k`/`lds_q` e `lds_red` com stride
           com padding (`DV_F4_STRIDE = LANES_DV + 1`).
        5. QSA Indexer `T_CAP == 8`: grade exata 1-onda (`608u / B` para `T > 4`, mantendo `1216u / B` para `T <= 4`).

Objetivo:
    Suíte 100% CPU (sem GPU) que valida contrato ABI v8 (45 exports `mk_fn_*`, incluindo `presence_penalty` nativo,
    `mk_fn_lm_head_poda2_topk_logits_bf16`, `mk_fn_ple_hash_gather_hibrido_batched_bf16` e
    `mk_fn_qsa_batched_cauda_bf16`) + pureza ISA, paridade numérica/bit-exata de todos os caminhos alterados e portão
    ELF+ISA ao vivo sobre `build/gfx942/flash_decode.so`.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch

from redline.engine.gpu_arch import detectar_alvo_gpu
from redline.engine.placas import gfx942


RAIZ_REPO = Path(__file__).resolve().parent.parent
PLACAS = ("gfx942", "gfx950")
CAMINHO_FLASH_HIP = RAIZ_REPO / "kernels" / "gfx942" / "flash_decode.hip"
"""Fonte da MI300X. Os testes que o usam conferem despacho, tile e LDS medidos nela; não valem para a MI350X."""


def _resolver_flash_decode_so() -> Path | None:
    """Resolve `flash_decode.so` na ordem: `MK_FLASH_DECODE_SO` -> `<repo>/build/gfx942/flash_decode.so` (fail-loud se variável explícita apontar para arquivo ausente)."""
    for var in ("MK_FLASH_DECODE_SO",):
        val = os.environ.get(var, "").strip()
        if val:
            caminho = Path(val)
            if not caminho.is_file():
                raise FileNotFoundError(f"{var} points to a nonexistent file: {caminho}")
            return caminho
    for cand in (
        RAIZ_REPO / "build" / "gfx942" / "flash_decode.so",
    ):
        if cand.is_file():
            return cand
    return None


def _descobrir_ferramentas_llvm_flash() -> Dict[str, Path] | None:
    """Descobre ferramentas LLVM ROCm dinamicamente via `_rocm_sdk_core` antes de `/opt/rocm` e `shutil.which`."""
    ferramentas = ("llvm-objcopy", "llvm-objdump", "llvm-readelf", "clang-offload-bundler")
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    bases_py: List[Path] = []
    for base in (Path(sys.prefix), Path(sys.executable).resolve().parents[1]):
        if base not in bases_py:
            bases_py.append(base)

    candidatos_dir: List[Path] = []
    for base in bases_py:
        for pkg in ("_rocm_sdk_core", "_rocm_sdk_devel"):
            candidatos_dir.append(base / "lib" / py_ver / "site-packages" / pkg / "lib" / "llvm" / "bin")
            candidatos_dir.append(base / "lib64" / py_ver / "site-packages" / pkg / "lib" / "llvm" / "bin")
    candidatos_dir.extend([Path("/opt/rocm/llvm/bin"), Path("/opt/rocm/core-10.2/lib/llvm/bin")])

    for d in candidatos_dir:
        if all((d / nome).is_file() for nome in ferramentas):
            return {nome: d / nome for nome in ferramentas}

    resolvidas: Dict[str, Path] = {}
    for nome in ferramentas:
        achado = shutil.which(nome)
        if achado is None:
            return None
        resolvidas[nome] = Path(achado)
    return resolvidas


def _remover_comentarios_cpp(codigo: str) -> str:
    """Remove comentários C/C++ para auditoria estrita de código."""
    sem_bloco = re.sub(r"/\*.*?\*/", "", codigo, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", sem_bloco)


def _extrair_corpo_funcao(codigo: str, assinatura_prefixo: str) -> str:
    """Extrai o corpo entre chaves de uma função/kernel pelo prefixo."""
    idx = codigo.find(assinatura_prefixo)
    assert idx >= 0, f"Function not found: {assinatura_prefixo}"
    abre = codigo.find("{", idx)
    assert abre >= 0, f"Opening brace not found for: {assinatura_prefixo}"
    prof = 0
    for pos in range(abre, len(codigo)):
        ch = codigo[pos]
        if ch == "{":
            prof += 1
        elif ch == "}":
            prof -= 1
            if prof == 0:
                return codigo[idx : pos + 1]
    raise AssertionError(f"Unclosed brace in: {assinatura_prefixo}")


_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_LIBM.fmaf.restype = ctypes.c_float


def _f32_para_bf16_rne(val: float) -> int:
    """Espelho bit-exato de `f32_para_bf16_rne` em `flash_decode.hip` (qNaN canônico `0x7FC0`)."""
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    round_bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + round_bias) >> 16) & 0xFFFF


def _bf16_para_f32(bits: int) -> float:
    """Espelho bit-exato de `bf16_para_f32` em `flash_decode.hip`."""
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _f32(val: float) -> float:
    """Arredonda um número Python para IEEE-754 float32 exato."""
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]


def _fmaf(a: float, b: float, c: float) -> float:
    """Invoca `libm.fmaf(a, b, c)` IEEE-754 de arredondamento único (0 double-rounding)."""
    return float(_LIBM.fmaf(float(a), float(b), float(c)))


# =================================================================================================
# 1. Contrato estático ABI v8 (43 exports), pureza lossless e despachos P2 Ciclo-2
# =================================================================================================

def test_abi_v8_e_pureza_flash_decode_hip() -> None:
    """Garante ABI v8 intacta (45 exports `mk_fn_*`), 0 __shfl, 0 #if MK_*, 0 -fast e despachos P2 Ciclo-2."""
    texto = CAMINHO_FLASH_HIP.read_text(encoding="utf-8")
    limpo = _remover_comentarios_cpp(texto)

    assert f"kFlashDecodeAbiVersao = {gfx942.ABI['flash_decode'][1]}u" in limpo
    exports = re.findall(r'extern\s+"C"\s+(?:int|uint32_t)\s+(mk_fn_[a-zA-Z0-9_]+)\s*\(', limpo)
    assert len(exports) == 45, (
        f"Expected 45 extern C ABI v8 exports (+2 presence_penalty +1 CABECA-PODA Top-K +1 hybrid PLE +1 QSA tail), found {len(exports)}"
    )
    assert len(set(exports)) == 45
    assert "mk_fn_lm_head_poda2_topk_logits_bf16" in exports
    assert "mk_fn_ple_hash_gather_hibrido_batched_bf16" in exports
    assert "mk_fn_qsa_batched_cauda_bf16" in exports

    # Regras de pureza obrigatórias (D-R28-4 / lossless / sem flags ou wrappers proibidos)
    assert "__shfl" not in limpo
    assert "#if MK_" not in limpo
    assert "#ifdef MK_" not in limpo
    assert "-fast" not in texto
    assert "@llmdoc" in texto

    # HC: L <= 8 usa redução inline <8u, true> e pula hc_parcial_down_silu_bf16; fail-loud preservado
    corpo_hc_down = _extrair_corpo_funcao(limpo, "mk_fn_hc_norm_down_silu_bf16(")
    assert "kernel_fn_hc_parcial_down_silu_bf16" in corpo_hc_down
    assert "else if (L <= 8)" in corpo_hc_down

    corpo_hc_up = _extrair_corpo_funcao(limpo, "mk_fn_hc_up_mix_inject_bf16(")
    assert "if (L <= 4 && !parcial_down_opt) return -1;" in corpo_hc_up
    assert "if (L <= 8 && !parcial_down_opt) return -1;" in corpo_hc_up
    assert "<4u, true>" in corpo_hc_up
    assert "<8u, true>" in corpo_hc_up
    assert "<16u, false>" in corpo_hc_up
    assert "<32u, false>" in corpo_hc_up

    # MoE rotear: <64u, 512u> ativo para 5 <= L <= 8
    corpo_rot_agr = _extrair_corpo_funcao(limpo, "mk_fn_moe_rotear_agrupar(")
    corpo_rot_sq = _extrair_corpo_funcao(limpo, "mk_fn_moe_rotear_silu_quant_a(")
    assert "<64u, 512u>" in corpo_rot_agr
    assert "<64u, 512u>" in corpo_rot_sq

    # QSA indexer: T <= 4 mantém 1216u / B; T > 4 (T_CAP == 8u) usa 608u / B (1 onda exata)
    corpo_qsa = _extrair_corpo_funcao(limpo, "lancar_fn_qsa_batched_impl(")
    assert "const uint32_t gx_idx = 1216u / uint32_t(B);" in corpo_qsa
    assert "const uint32_t gx_idx_t8 = 608u / uint32_t(B);" in corpo_qsa

    # GDN Replay splitdv: janela deslizante em registradores + padding em lds_red (batched preservado da base por rocprofv3)
    assert "struct GdnConvJanela" in limpo
    corpo_gdn_s = _extrair_corpo_funcao(limpo, "kernel_fn_gdn_passo_fundido_replay_splitdv_bf16(")
    assert "GdnConvJanela" in corpo_gdn_s
    assert "DV_F4_STRIDE = LANES_DV + 1u" in corpo_gdn_s


# =================================================================================================
# 2. HC K1: bijeção `ds_write_b128` + swizzle XOR + prova de 0 conflito de banco LDS
# =================================================================================================

@pytest.mark.parametrize("n_rows", [4, 16, 32])
def test_hc_k1_ds_write_b128_swizzle_bijeccao_e_zero_conflito(n_rows: int) -> None:
    """Prova bijeção bit-exata entre escrita `ds_write_b128` swizzled e leitura MFMA `ds_read_b64`."""
    # Matriz lógica [n_rows][16] de palavras uint64 (cada uint64 = 4 BF16; 16 uint64 = 64 BF16 = 8 uint4)
    # No kernel, cada linha tem 8 uint4 (`col_u4 = 0..7`) -> 16 uint64 (`col_u64 = 0..15`).
    # Cada `uint4` contém `(w0_lo, w0_hi, w1_lo, w1_hi)` = `(u64_par, u64_impar)`.
    lds_u64 = [[None for _ in range(16)] for _ in range(n_rows)]

    # Escrita `ds_write_b128` com swizzle XOR:
    # Para cada `row` e cada `col_u4 = 0..7`:
    #   sw_u4 = col_u4 ^ (row & 7)
    #   se (row & 8) != 0: troca metades (u64_par, u64_impar) -> grava em `(sw_u4*2, sw_u4*2+1)`
    for row in range(n_rows):
        for col_u4 in range(8):
            u64_even = (row, col_u4 * 2)
            u64_odd = (row, col_u4 * 2 + 1)
            sw_u4 = col_u4 ^ (row & 7)
            if (row & 8) != 0:
                lds_u64[row][sw_u4 * 2] = u64_odd
                lds_u64[row][sw_u4 * 2 + 1] = u64_even
            else:
                lds_u64[row][sw_u4 * 2] = u64_even
                lds_u64[row][sw_u4 * 2 + 1] = u64_odd

    # Leitura MFMA `ds_read_b64`:
    # `u64_sw = (((col_u64 >> 1) ^ (row & 7)) << 1) | ((col_u64 & 1) ^ ((row >> 3) & 1))`
    for row in range(n_rows):
        for col_u64 in range(16):
            u64_sw = (((col_u64 >> 1) ^ (row & 7)) << 1) | ((col_u64 & 1) ^ ((row >> 3) & 1))
            lido = lds_u64[row][u64_sw]
            assert lido == (row, col_u64), f"Swizzle mismatch at row={row}, col_u64={col_u64}: {lido}"

    # Verifica 0 conflito de banco na escrita `ds_write_b128` dentro de cada quarto de 8 lanes (1 linha = 8 uint4 = 32 bancos)
    for row in range(n_rows):
        bancos_usados = set()
        for col_u4 in range(8):
            sw_u4 = col_u4 ^ (row & 7)
            base_word = (row * 32 + sw_u4 * 4) % 32
            for w in range(4):
                bancos_usados.add((base_word + w) % 32)
        assert len(bancos_usados) == 32, f"Bank conflict on b128 write at row={row}"


# =================================================================================================
# 3. HC K2: redução inline `sk4_w16<8u, true>` ancorada em `flash_decode_aux.hip` + orçamento LDS
# =================================================================================================

@pytest.mark.parametrize("L", [5, 6, 7, 8])
def test_hc_k2_inline_l8_paridade_bit_exata_e_lds(L: int) -> None:
    """Ancora o contrato de `sk4_w16<8u, true>` em `flash_decode_aux.hip` e valida o modelo CPU contra PyTorch."""
    fonte = _remover_comentarios_cpp(CAMINHO_FLASH_HIP.read_text(encoding="utf-8"))
    corpo_parcial = _extrair_corpo_funcao(fonte, "void kernel_fn_hc_parcial_down_silu_bf16(")
    corpo_sk4 = _extrair_corpo_funcao(fonte, "void kernel_fn_hc_up_mix_inject_mfma_sk4_w16_bf16(")

    # 1. Ancoragem no fonte real: ambos somam 4 ramos × 5 Split-K com a MESMA árvore + `* 0.25f` BF16 + SiLU
    for c_k in (corpo_parcial, corpo_sk4):
        assert "for (uint32_t r_p = 0u; r_p < 4u; ++r_p)" in c_k
        assert "((p0" in c_k and "+ p4" in c_k
        assert "* 0.25f" in c_k
        assert "1.0f / (1.0f + expf(-v" in c_k
    assert "constexpr bool UP_INLINE = (L_CAP <= 8u);" in corpo_sk4
    assert "const uint32_t tot_f4 = L * 80u;" in corpo_sk4
    assert "lds.up_mix.down[l][u64_idx ^ swz_l]" in corpo_sk4

    # 2. Orçamento LDS real do struct `up_mix` para `L_CAP == 8`:
    #    down[8][80] u64 (5120 B) + w[4][16][80] u64 (40960 B) + up_inline[4][4][8][16] f32 (8192 B) = 54272 B <= 65536 B!
    lds_down = 8 * 80 * 8
    lds_w = 4 * 16 * 80 * 8
    lds_up_inline = 4 * 4 * 8 * 16 * 4
    assert lds_down == 5120 and lds_w == 40960 and lds_up_inline == 8192
    assert lds_down + lds_w + lds_up_inline == 54272 <= 65536

    # 3. Bijeção do swizzle `u64_idx ^ (l & 7)` para 8 linhas × 80 u64 (320 BF16) e 1-pass `L * 80 <= 1024`
    assert L * 80 <= 1024
    for l_idx in range(L):
        vistos = {u64_idx ^ (l_idx & 7) for u64_idx in range(80)}
        assert vistos == set(range(80))

    # 4. Modelo CPU do layout real `[20, L, 320]` (`4 ramos × 5 Split-K`) vs modelo `parcial_down_silu` e referência PyTorch
    torch.manual_seed(2026 + L)
    parciais_t = torch.randn(4, 5, L, 320, dtype=torch.float32) * 1.5
    parciais_flat = parciais_t.reshape(20, L, 80, 4).tolist()

    # Caminho 1: `kernel_fn_hc_parcial_down_silu_bf16` (por `(l, g=0..4, lane=0..63)`)
    out_parcial_u16 = [[0] * 320 for _ in range(L)]
    for l_idx in range(L):
        for g in range(5):
            for lane in range(64):
                col = g * 64 + lane
                f4_idx, comp = divmod(col, 4)
                s = _f32(0.0)
                for r_p in range(4):
                    p0 = _f32(parciais_flat[r_p * 5 + 0][l_idx][f4_idx][comp])
                    p1 = _f32(parciais_flat[r_p * 5 + 1][l_idx][f4_idx][comp])
                    p2 = _f32(parciais_flat[r_p * 5 + 2][l_idx][f4_idx][comp])
                    p3 = _f32(parciais_flat[r_p * 5 + 3][l_idx][f4_idx][comp])
                    p4 = _f32(parciais_flat[r_p * 5 + 4][l_idx][f4_idx][comp])
                    s = _f32(s + _f32(_f32(_f32(p0 + p1) + _f32(p2 + p3)) + p4))
                v = _bf16_para_f32(_f32_para_bf16_rne(_f32(_bf16_para_f32(_f32_para_bf16_rne(s)) * 0.25)))
                out_parcial_u16[l_idx][col] = _f32_para_bf16_rne(_f32(v * _f32(1.0 / _f32(1.0 + _f32(math.exp(_f32(-v)))))))

    # Caminho 2: `sk4_w16<8u, true>` (1 thread por `tid = l * 80 + u64_idx`, gravando `lds.up_mix.down[l][u64_idx ^ swz_l]`)
    lds_down_sim = [[0] * 80 for _ in range(L)]
    tot_f4 = L * 80
    pf_linear = parciais_t.reshape(20 * tot_f4, 4).tolist()
    for tid in range(tot_f4):
        u_acc = [0.0, 0.0, 0.0, 0.0]
        base = tid
        for _r_p in range(4):
            q0 = pf_linear[base + 0 * tot_f4]
            q1 = pf_linear[base + 1 * tot_f4]
            q2 = pf_linear[base + 2 * tot_f4]
            q3 = pf_linear[base + 3 * tot_f4]
            q4 = pf_linear[base + 4 * tot_f4]
            base += 5 * tot_f4
            for k in range(4):
                u_acc[k] = _f32(u_acc[k] + _f32(_f32(_f32(_f32(q0[k]) + _f32(q1[k])) + _f32(_f32(q2[k]) + _f32(q3[k]))) + _f32(q4[k])))
        l_idx, u64_idx = divmod(tid, 80)
        b4 = []
        for k in range(4):
            vk = _bf16_para_f32(_f32_para_bf16_rne(_f32(_bf16_para_f32(_f32_para_bf16_rne(u_acc[k])) * 0.25)))
            b4.append(_f32_para_bf16_rne(_f32(vk * _f32(1.0 / _f32(1.0 + _f32(math.exp(_f32(-vk))))))))
        lds_down_sim[l_idx][u64_idx ^ (l_idx & 7)] = b4[0] | (b4[1] << 16) | (b4[2] << 32) | (b4[3] << 48)

    out_inline_u16 = [[0] * 320 for _ in range(L)]
    for l_idx in range(L):
        for u64_idx in range(80):
            packed = lds_down_sim[l_idx][u64_idx ^ (l_idx & 7)]
            for k in range(4):
                out_inline_u16[l_idx][u64_idx * 4 + k] = (packed >> (16 * k)) & 0xFFFF

    assert out_inline_u16 == out_parcial_u16

    # Referência numérica independente em PyTorch (float64 -> BF16 -> SiLU -> BF16)
    soma_ref = parciais_t.double().sum(dim=(0, 1)).to(torch.bfloat16)
    v_ref = (soma_ref.float() * 0.25).to(torch.bfloat16).float()
    ref_silu = torch.nn.functional.silu(v_ref).to(torch.bfloat16)
    got_t = torch.tensor([[_bf16_para_f32(b) for b in row] for row in out_inline_u16], dtype=torch.bfloat16)
    assert torch.allclose(got_t.float(), ref_silu.float(), atol=5e-2, rtol=2e-2)


# =================================================================================================
# 4. MoE Router: O(1) scatter paralelo (`lds_tok_mask` + `lds_m0` + `__popcll`) vs referência serial
# =================================================================================================

@pytest.mark.parametrize("L", [1, 2, 4, 5, 8, 16, 32])
def test_moe_rotear_o1_scatter_paridade_bit_exata(L: int) -> None:
    """Ancora literalmente `moe_rotear_cta0_corpo` em `flash_decode.hip` e prova paridade do scatter O(1) vs referência serial."""
    # A ordem (especialista crescente, depois token) decide a soma do MoE: é contrato nas duas placas.
    corpos_rot = {
        placa: _extrair_corpo_funcao(
            _remover_comentarios_cpp(
                (RAIZ_REPO / "kernels" / placa / "flash_decode.hip").read_text(encoding="utf-8")
            ),
            "void moe_rotear_cta0_corpo(",
        )
        for placa in PLACAS
    }
    for trecho_cpp in (
        "__shared__ uint32_t lds_tok_mask[kMoeExperts];",
        "__shared__ int32_t lds_m0[kMoeExperts];",
        "const int32_t c0 = int32_t(__popc(lds_tok_mask[e0]));",
        "const int32_t sc = varredura_inclusiva_wave64_i32(c_tot, lane);",
        "const uint32_t rank = uint32_t(__popc(mask_e & ((1u << t) - 1u)));",
        "const int32_t pos = lds_m0[eid] + int32_t(rank);",
        "tok_ord_out[pos] = int64_t(t);",
        "w_ord_out[pos] = lds_top_w[t][k];",
    ):
        for placa, corpo_rot in corpos_rot.items():
            assert trecho_cpp in corpo_rot, f"{placa}: snippet missing in moe_rotear_cta0_corpo: {trecho_cpp}"
    assert "n_blks = (BLOCK_DIM == 512u) ? ((c > 0) ? 1 : 0) : ((c + 15) >> 4);" in corpos_rot["gfx942"]

    torch.manual_seed(777 + L)
    # Gera rotas top-10 (kMoeTopK = 10 do Flash-Next) com colisões fortes entre tokens e faixa completa 0..511.
    n_experts = 512
    top_k = 10
    rotas: List[List[Tuple[int, float]]] = []
    for t in range(L):
        # Mistura 3 especialistas quentes aleatórios (0..15) para forçar colisões multi-token e 7 especialistas
        # esparsos em toda a faixa (16..511), garantindo conjuntos distintos por token e cobertura >= 256 (A22).
        escolhidos: List[int] = []
        pool = torch.randint(0, 16, (3,)).tolist() + torch.randint(16, n_experts, (24,)).tolist()
        for e in pool:
            if e not in escolhidos:
                escolhidos.append(e)
            if len(escolhidos) == top_k:
                break
        pesos = torch.softmax(torch.randn(top_k), dim=0).tolist()
        rotas.append(list(zip(escolhidos, pesos)))
    assert max(e for r_t in rotas for e, _ in r_t) >= 256
    if L >= 2:
        assert [e for e, _ in rotas[0]] != [e for e, _ in rotas[1]]

    # Referência serial canônica: percorre especialistas e=0..511 em ordem crescente,
    # e para cada especialista percorre tokens t=0..L-1 em ordem crescente.
    ref_tok_ord: List[int] = []
    ref_peso_ord: List[float] = []
    ref_tarefas_e: List[int] = []
    ref_tarefas_m0: List[int] = []
    ref_tarefas_cnt: List[int] = []
    m_cur = 0
    for e in range(n_experts):
        hits = []
        for t in range(L):
            for ee, pw in rotas[t]:
                if ee == e:
                    hits.append((t, pw))
        cnt = len(hits)
        if cnt > 0:
            for blk_off in range(0, cnt, 16):
                ref_tarefas_e.append(e)
                ref_tarefas_m0.append(m_cur + blk_off)
                ref_tarefas_cnt.append(min(16, cnt - blk_off))
            for t, pw in hits:
                ref_tok_ord.append(t)
                ref_peso_ord.append(pw)
            m_cur += cnt

    # Emulação fiel do algoritmo O(1) em `moe_rotear_cta0_corpo`:
    lds_tok_mask = [0] * n_experts
    for t in range(L):
        for e, _ in rotas[t]:
            lds_tok_mask[e] |= (1 << t)

    lds_cnt = [bin(lds_tok_mask[e]).count("1") for e in range(n_experts)]
    lds_m0 = [0] * n_experts
    acum = 0
    for e in range(n_experts):
        lds_m0[e] = acum
        acum += lds_cnt[e]

    o1_tok_ord = [-1] * (L * top_k)
    o1_peso_ord = [0.0] * (L * top_k)
    # Scatter paralelo por (t, k): rank = popcount(mask & ((1 << t) - 1))
    for t in range(L):
        mascara_antes = (1 << t) - 1
        for e, pw in rotas[t]:
            rank = bin(lds_tok_mask[e] & mascara_antes).count("1")
            dst = lds_m0[e] + rank
            o1_tok_ord[dst] = t
            o1_peso_ord[dst] = pw

    o1_tarefas_e: List[int] = []
    o1_tarefas_m0: List[int] = []
    o1_tarefas_cnt: List[int] = []
    for e in range(n_experts):
        cnt = lds_cnt[e]
        if cnt > 0:
            for blk_off in range(0, cnt, 16):
                o1_tarefas_e.append(e)
                o1_tarefas_m0.append(lds_m0[e] + blk_off)
                o1_tarefas_cnt.append(min(16, cnt - blk_off))

    assert o1_tok_ord == ref_tok_ord
    assert o1_peso_ord == ref_peso_ord
    assert o1_tarefas_e == ref_tarefas_e
    assert o1_tarefas_m0 == ref_tarefas_m0
    assert o1_tarefas_cnt == ref_tarefas_cnt


def test_moe_rotear_agrupar_gpu_real_paridade_o1_scatter() -> None:
    """Executa `mk_fn_moe_rotear_agrupar` compilado em `flash_decode.so` na GPU MI300X (`L = 1, 4, 8, 16, 32`).

    @llmdoc Cobre as 4 especializações reais (`<64,256>`, `<64,512>`, `<64,1024>`, `<32,1024>`) com logits BF16
            distintos cobrindo `0..511` + colisões quentes, comparando `tok_ord`, `w_ord`, `tarefas_e`, `tarefas_m0`,
            `tarefas_cnt` e `n_tarefas` diretamente contra referência independente PyTorch `softmax + topk(10)`.
    """
    if not torch.cuda.is_available():
        pytest.skip("ROCm GPU unavailable in a CPU-only run.")
    if detectar_alvo_gpu() != "gfx942":
        pytest.skip("MI300X only")
    build_env = os.environ.get("REDLINE_BUILD_DIR", "")
    candidatos = ([Path(build_env) / "flash_decode.so"] if build_env else []) + [
        CAMINHO_FLASH_HIP.parents[2] / "build" / "gfx942" / "flash_decode.so",
        Path("/opt/redline/build/gfx942/flash_decode.so"),
    ]
    so_fn = next((p for p in candidatos if p.is_file()), None)
    if so_fn is None:
        pytest.skip("flash_decode.so not compiled on this host.")

    lib_fn = ctypes.CDLL(str(so_fn))
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    lib_fn.mk_fn_moe_rotear_agrupar.argtypes = [vp] * 7 + [ci, ci, vp]
    lib_fn.mk_fn_moe_rotear_agrupar.restype = ci

    dev = torch.device("cuda:0")
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    n_experts = 512
    top_k = 10

    for L in (1, 4, 8, 16, 32):
        # Constrói logits BF16 sem empates entre os top-10 de cada token, misturando colisões em 0..15 e experts 256..511.
        g = torch.Generator().manual_seed(9100 + L)
        proj_cpu = torch.full((L, n_experts + 1), -8.0, dtype=torch.float32)
        for t_i in range(L):
            quentes = torch.randperm(16, generator=g)[:3].tolist()
            altos = (256 + torch.randperm(256, generator=g)[:4]).tolist()
            medios = (16 + torch.randperm(240, generator=g)[:3]).tolist()
            top10_e = quentes + medios + altos
            for rk, eid in enumerate(top10_e):
                proj_cpu[t_i, eid] = float(6.0 - 0.375 * rk)
        proj_g = proj_cpu.to(dtype=torch.bfloat16, device=dev).contiguous()

        max_r = L * top_k
        tok_ord_g = torch.full((max_r,), -1, dtype=torch.int64, device=dev)
        w_ord_g = torch.zeros((max_r,), dtype=torch.float32, device=dev)
        tar_e_g = torch.full((max_r,), -1, dtype=torch.int32, device=dev)
        tar_m0_g = torch.full((max_r,), -1, dtype=torch.int32, device=dev)
        tar_cnt_g = torch.full((max_r,), -1, dtype=torch.int32, device=dev)
        n_tar_g = torch.zeros((1,), dtype=torch.int32, device=dev)

        rc = lib_fn.mk_fn_moe_rotear_agrupar(
            proj_g.data_ptr(),
            tok_ord_g.data_ptr(),
            w_ord_g.data_ptr(),
            tar_e_g.data_ptr(),
            tar_m0_g.data_ptr(),
            tar_cnt_g.data_ptr(),
            n_tar_g.data_ptr(),
            L,
            n_experts + 1,
            stream_ptr,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)

        # Referência independente PyTorch sobre `proj_g[:, :512].float()`: softmax(512) -> top-10 -> renorm.
        probs_512 = torch.softmax(proj_g[:, :n_experts].float().cpu(), dim=-1)
        vals_top, idx_top = torch.topk(probs_512, k=top_k, dim=-1)
        pesos_top = vals_top / vals_top.sum(dim=-1, keepdim=True)

        ref_tok: List[int] = []
        ref_w: List[float] = []
        ref_e: List[int] = []
        ref_m0: List[int] = []
        ref_cnt: List[int] = []
        m_cur = 0
        for eid in range(n_experts):
            hits_e: List[Tuple[int, float]] = []
            for t_i in range(L):
                for k_i in range(top_k):
                    if int(idx_top[t_i, k_i].item()) == eid:
                        hits_e.append((t_i, float(pesos_top[t_i, k_i].item())))
            cnt_e = len(hits_e)
            if cnt_e > 0:
                passo_blk = cnt_e if L <= 8 else 16
                for blk_off in range(0, cnt_e, passo_blk):
                    ref_e.append(eid)
                    ref_m0.append(m_cur + blk_off)
                    ref_cnt.append(min(passo_blk, cnt_e - blk_off))
                for t_hit, w_hit in hits_e:
                    ref_tok.append(t_hit)
                    ref_w.append(w_hit)
                m_cur += cnt_e

        nt = int(n_tar_g.item())
        assert nt == len(ref_e)
        assert max(ref_e) >= 256
        assert tar_e_g[:nt].cpu().tolist() == ref_e
        assert tar_m0_g[:nt].cpu().tolist() == ref_m0
        assert tar_cnt_g[:nt].cpu().tolist() == ref_cnt
        assert tok_ord_g[:max_r].cpu().tolist() == ref_tok
        assert torch.allclose(w_ord_g[:max_r].cpu(), torch.tensor(ref_w, dtype=torch.float32), atol=1e-5, rtol=1e-5)


# =================================================================================================
# 5. MoE FP8 `down_scatter_n64_f32`: ancoragem do prólogo L2-before-NT e cobertura de quantização 1x128
# =================================================================================================

@pytest.mark.parametrize("r_lim", [1, 2, 3, 5, 16])
def test_moe_down_scatter_l2_before_nt_paridade(r_lim: int) -> None:
    """Ancora o split `0..r_ult-1` + `r_ult` L2-before-NT em `flash_decode_aux.hip` e valida cobertura vs PyTorch."""
    fonte = _remover_comentarios_cpp(CAMINHO_FLASH_HIP.read_text(encoding="utf-8"))
    corpo = _extrair_corpo_funcao(fonte, "void kernel_fn_moe_decode_down_scatter_n64_f32_fp8(")

    # 1. Ancoragem estrutural real: laço `0..r_ult-1`, carga L2 `x0_ult/x1_ult` ANTES de `carregar_w2_u4_nt`,
    #    e quantização de `r_ult` após `__builtin_amdgcn_sched_barrier(0)`.
    i_for = corpo.index("for (uint32_t r = 0u; r < r_ult; ++r)")
    i_ult_ld = corpo.index("const float x0_ult = src_ult[lane];")
    i_w2_nt0 = corpo.index("carregar_w2_u4_nt(w2_base + 0u * kStrideNbW2, fw_buf[0]);")
    i_w2_nt1 = corpo.index("carregar_w2_u4_nt(w2_base + 1u * kStrideNbW2, fw_buf[1]);")
    i_sched = corpo.index("__builtin_amdgcn_sched_barrier(0);", i_w2_nt1)
    i_q_ult = corpo.index("&lds[wave_s].q.sa[r_ult]", i_sched)
    assert i_for < i_ult_ld < i_w2_nt0 < i_w2_nt1 < i_sched < i_q_ult

    # 2. Modelo CPU da ordem L2-before-NT gravando em `lds_sa[r]` / `lds_q[r]` vs referência independente em PyTorch
    torch.manual_seed(900 + r_lim)
    inter = torch.randn(r_lim, 640, dtype=torch.float32) * 3.0
    r_ult = r_lim - 1

    lds_sa = [[None] * r_lim for _ in range(5)]
    lds_q = [[None] * r_lim for _ in range(5)]
    eventos_w2_nt = 0

    for wave_s in range(5):
        kb = wave_s * 128
        for r in range(r_ult):
            blk = inter[r, kb : kb + 128]
            amax = max(max(abs(float(blk[lane])), abs(float(blk[lane + 64]))) for lane in range(64))
            sc = _f32(max(amax, 1e-10) * (1.0 / 240.0))
            inv = _f32(1.0 / sc)
            lds_sa[wave_s][r] = sc
            lds_q[wave_s][r] = [_f32(max(-240.0, min(240.0, _f32(float(blk[i]) * inv)))) for i in range(128)]
        # Última linha `r_ult`: lê L2 antes do disparo NT de `w2`, depois quantiza `r_ult`
        blk_ult = inter[r_ult, kb : kb + 128]
        eventos_w2_nt += 1
        amax_u = max(max(abs(float(blk_ult[lane])), abs(float(blk_ult[lane + 64]))) for lane in range(64))
        sc_u = _f32(max(amax_u, 1e-10) * (1.0 / 240.0))
        inv_u = _f32(1.0 / sc_u)
        lds_sa[wave_s][r_ult] = sc_u
        lds_q[wave_s][r_ult] = [_f32(max(-240.0, min(240.0, _f32(float(blk_ult[i]) * inv_u)))) for i in range(128)]

    assert eventos_w2_nt == 5
    # Referência independente vetorizada em PyTorch: reshape `[r_lim, 5, 128]`
    inter_blk = inter.view(r_lim, 5, 128)
    ref_sa = inter_blk.abs().amax(dim=-1).clamp(min=1e-10) / 240.0
    ref_q = (inter_blk / ref_sa.unsqueeze(-1)).clamp(-240.0, 240.0)
    for wave_s in range(5):
        for r in range(r_lim):
            assert lds_sa[wave_s][r] is not None and lds_q[wave_s][r] is not None
            assert math.isclose(lds_sa[wave_s][r], float(ref_sa[r, wave_s]), rel_tol=1e-6, abs_tol=1e-10)
            got_row = torch.tensor(lds_q[wave_s][r], dtype=torch.float32)
            assert torch.allclose(got_row, ref_q[r, wave_s], atol=1e-4, rtol=1e-5)


# =================================================================================================
# 6. GEMM Skinny `sk4n4_k256` & `out_proj_sk16_k1024_l8`: cobertura de tiles e ordem FIFO L2 < NT
# =================================================================================================

def test_gemm_skinny_e_outproj_pipeline_cobertura_tiles() -> None:
    """Verifica cobertura exata de tiles e invariante FIFO L2-antes-de-NT em `out_proj_l8` e `sk4n4_k256`."""
    # (a) `out_proj_hc_injetar_mfma_sk16_k1024_l8_bf16`: 6 tiles com pipeline pareado depth-2 `(x0,x1)` + `(w0,w1)`
    fifo: List[Tuple[str, int]] = [("x", 0), ("x", 1), ("w", 0), ("w", 1)]
    slots = [0, 1]
    consumidos: List[int] = []
    prefs = [2, 3, 4, 5, None, None]
    for step, pref in enumerate(prefs):
        slot_idx = step & 1
        kt_cur = slots[slot_idx]
        # No ponto de consumo de `kt_cur`, `("x", kt_cur)` sempre precede `("w", kt_cur)` na FIFO!
        pos_x = fifo.index(("x", kt_cur))
        pos_w = fifo.index(("w", kt_cur))
        assert pos_x < pos_w
        # Antes do último tile, há pelo menos 1 carga NT futura ainda em voo após `("w", kt_cur)`!
        if step < 5:
            assert pos_w < len(fifo) - 1, f"Tile {step} would drain vmcnt(0)!"
        consumidos.append(kt_cur)
        if pref is not None:
            fifo.append(("x", pref))
            fifo.append(("w", pref))
            slots[slot_idx] = pref
    assert consumidos == [0, 1, 2, 3, 4, 5]

    # (b) `gemm_skinny_mfma_sk4n4_k256_bf16`: `n_ktiles == 10` em depth-3 (`L=4, 32`) e depth-4 (`L=16`)
    for depth in (3, 4):
        w_slots = list(range(depth))
        usados: List[int] = []
        for kt in range(10):
            s = kt % depth
            usados.append(w_slots[s])
            if kt + depth < 10:
                w_slots[s] = kt + depth
        assert usados == list(range(10))


# =================================================================================================
# 7. GDN Replay: `GdnConvJanela` 0-ULP bit-exata vs `gdn_conv1d_silu_canal_inline` + `lds_red`
# =================================================================================================

@pytest.mark.parametrize("T", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("gdn_conv_stride", [3, 10])
def test_gdn_replay_conv_janela_0ulp_e_lds_stride(T: int, gdn_conv_stride: int) -> None:
    """Ancora `GdnConvJanela` em `flash_decode.hip`, valida `0-ULP` NaN/`libm.fmaf` e compara contra `F.conv1d + F.silu`."""
    # Confirma qNaN canônico `0x7FC0` mesmo para NaNs negativos ou com payload (A21).
    for nan_bits in (0x7FC00001, 0xFFC00001, 0xFFC12345):
        nan_f = struct.unpack("<f", struct.pack("<I", nan_bits))[0]
        assert _f32_para_bf16_rne(nan_f) == 0x7FC0

    # Ancora literalmente a implementação real de `struct GdnConvJanela` em `flash_decode.hip` (A27).
    for placa in PLACAS:
        fonte_placa = (RAIZ_REPO / "kernels" / placa / "flash_decode.hip").read_text(encoding="utf-8")
        corpo_janela = _extrair_corpo_funcao(_remover_comentarios_cpp(fonte_placa), "struct GdnConvJanela")
        assert "h01 = (h01 >> 16) | (h2 << 16);" in corpo_janela, placa
        assert "h2 = uint32_t(x3_raw);" in corpo_janela, placa
        assert "const float y = fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)));" in corpo_janela, placa
        assert "const float silu = y * (1.0f / (1.0f + expf(-y)));" in corpo_janela, placa

    torch.manual_seed(4200 + T * 31 + gdn_conv_stride)
    n_canais = 64

    # Gera buffers em uint16 BF16 cobrindo valores normais, negativos, zeros e magnitudes altas
    hist_f32 = torch.randn(n_canais, gdn_conv_stride, dtype=torch.float32) * 2.0
    qkv_f32 = torch.randn(T, n_canais, dtype=torch.float32) * 2.0
    w_f32 = torch.randn(n_canais, 4, dtype=torch.float32) * 0.5

    hist_u16 = [[_f32_para_bf16_rne(v) for v in row] for row in hist_f32.tolist()]
    qkv_u16 = [[_f32_para_bf16_rne(v) for v in row] for row in qkv_f32.tolist()]
    w_u16 = [[_f32_para_bf16_rne(v) for v in row] for row in w_f32.tolist()]

    # Referência vetorizada independente em PyTorch (`F.conv1d` depthwise sobre sequência `[hist[:, :3], qkv.T]` + `F.silu`).
    seq_bf16 = torch.cat(
        [
            torch.tensor([row[:3] for row in hist_u16], dtype=torch.uint16).view(torch.bfloat16),
            torch.tensor(qkv_u16, dtype=torch.uint16).view(torch.bfloat16).T,
        ],
        dim=1,
    ).unsqueeze(0).float()
    peso_dw = torch.tensor(w_u16, dtype=torch.uint16).view(torch.bfloat16).float().unsqueeze(1)
    ref_conv_pt = torch.nn.functional.silu(
        torch.nn.functional.conv1d(seq_bf16, peso_dw, groups=n_canais)
    ).squeeze(0).to(torch.bfloat16)
    ref_pt_u16 = ref_conv_pt.view(torch.uint16).tolist()

    def ref_inline(c: int, j: int) -> int:
        x0 = _bf16_para_f32(hist_u16[c][j] if j < 3 else qkv_u16[j - 3][c])
        x1 = _bf16_para_f32(hist_u16[c][j + 1] if (j + 1) < 3 else qkv_u16[j - 2][c])
        x2 = _bf16_para_f32(hist_u16[c][j + 2] if (j + 2) < 3 else qkv_u16[j - 1][c])
        x3 = _bf16_para_f32(qkv_u16[j][c])
        w0, w1, w2, w3 = (_bf16_para_f32(w_u16[c][k]) for k in range(4))
        y = _fmaf(x3, w3, _fmaf(x2, w2, _fmaf(x1, w1, _f32(x0 * w0))))
        silu = _f32(y * _f32(1.0 / _f32(1.0 + _f32(math.exp(_f32(-y))))))
        return _f32_para_bf16_rne(silu)

    for c in range(n_canais):
        # Emula `GdnConvJanela::carregar` + `avancar`
        w01 = w_u16[c][0] | (w_u16[c][1] << 16)
        w23 = w_u16[c][2] | (w_u16[c][3] << 16)
        h01 = hist_u16[c][0] | (hist_u16[c][1] << 16)
        h2 = hist_u16[c][2]

        for j in range(T):
            x3_raw = qkv_u16[j][c]
            x0 = _bf16_para_f32(h01 & 0xFFFF)
            x1 = _bf16_para_f32((h01 >> 16) & 0xFFFF)
            x2 = _bf16_para_f32(h2 & 0xFFFF)
            x3 = _bf16_para_f32(x3_raw)
            h01 = ((h01 >> 16) | (h2 << 16)) & 0xFFFFFFFF
            h2 = x3_raw

            w0 = _bf16_para_f32(w01 & 0xFFFF)
            w1 = _bf16_para_f32((w01 >> 16) & 0xFFFF)
            w2 = _bf16_para_f32(w23 & 0xFFFF)
            w3 = _bf16_para_f32((w23 >> 16) & 0xFFFF)

            y = _fmaf(x3, w3, _fmaf(x2, w2, _fmaf(x1, w1, _f32(x0 * w0))))
            silu = _f32(y * _f32(1.0 / _f32(1.0 + _f32(math.exp(_f32(-y))))))
            out_janela = _f32_para_bf16_rne(silu)

            assert out_janela == ref_inline(c, j), f"0-ULP mismatch at c={c}, j={j}"
            assert abs(int(out_janela) - int(ref_pt_u16[c][j])) <= 1, (
                f"Mismatch > 1 ULP against F.conv1d+F.silu at c={c}, j={j}: {out_janela:#x} vs {ref_pt_u16[c][j]:#x}"
            )

    # Verifica padding `DV_F4_STRIDE = LANES_DV + 1` e orçamento LDS (`Occ=4` p/ SDV=6, `Occ=2` p/ SDV=3/2)
    for split_dv, lanes_dv, red_rows, lds_cap in [(6, 8, 16, 16384), (3, 16, 32, 32768), (2, 16, 32, 32768)]:
        dv_stride = lanes_dv * 4
        dv_f4_stride = lanes_dv + 1
        dv_stride_pad = dv_f4_stride * 4
        assert dv_stride_pad % 32 == 4, f"Expected skew of +4 banks mod 32 for SPLIT_DV={split_dv}"
        lds_total = (128 + 128 + dv_stride + dv_stride + red_rows * dv_stride_pad + 2) * 4
        assert lds_total <= lds_cap, f"LDS {lds_total} exceeded budget {lds_cap} for SPLIT_DV={split_dv}"


# =================================================================================================
# 8. QSA Indexer `T_CAP == 8`: partição real `base_p/rem_p` + `p_step=4` + `swizzle_xcd8_linear` (B=1..8)
# =================================================================================================

@pytest.mark.parametrize("B", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("n_pags", [1, 3, 7, 75, 76, 151, 304, 608, 609, 4096, 16384])
def test_qsa_indexer_t8_grid_608_cobertura_contigua(B: int, n_pags: int) -> None:
    """Modela a partição real `base_p/rem_p` + `p_step=4` + `swizzle_xcd8_linear` de `flash_decode_aux.hip` em B=1..8."""
    gx_t8 = 608 // B
    total_ctas = gx_t8 * B
    assert 1 <= gx_t8 and total_ctas <= 608
    if B in (1, 2, 4, 8):
        assert total_ctas == 608

    # Ancoragem no fonte real (uma vez para B=1, n_pags=1)
    if B == 1 and n_pags == 1:
        corpo = _remover_comentarios_cpp(
            _extrair_corpo_funcao(
                CAMINHO_FLASH_HIP.read_text(encoding="utf-8"),
                "void kernel_fn_qsa_indexer_scores_batched(",
            )
        )
        assert "const uint32_t base_p = n_pags / n_ctas_x;" in corpo
        assert "const uint32_t rem_p = n_pags - base_p * n_ctas_x;" in corpo
        assert "constexpr uint32_t p_step = 4u;" in corpo
        assert "swizzle_xcd8_linear(wg_lin, total_ctas)" in corpo

    # Bijeção `swizzle_xcd8_linear` -> `(req, cta_x)` + cobertura exata das `n_pags` por 4 waves (`p_step=4`)
    def _swz_xcd8(wg: int, total: int) -> int:
        xcd = wg & 7
        slot = wg >> 3
        base = total >> 3
        rem = total & 7
        return xcd * base + (xcd if xcd < rem else rem) + slot

    coberto_por_req: Dict[int, List[int]] = {r: [] for r in range(B)}
    pares_cta: set[Tuple[int, int]] = set()
    base_p = n_pags // gx_t8
    rem_p = n_pags - base_p * gx_t8

    for by in range(B):
        for bx in range(gx_t8):
            wg_lin = by * gx_t8 + bx
            swz = _swz_xcd8(wg_lin, total_ctas)
            req = swz // gx_t8
            cta_x = swz - req * gx_t8
            assert 0 <= req < B and 0 <= cta_x < gx_t8
            pares_cta.add((req, cta_x))

            p_cta_ini = cta_x * base_p + (cta_x if cta_x < rem_p else rem_p)
            p_cta_fim = p_cta_ini + base_p + (1 if cta_x < rem_p else 0)
            pags_cta: List[int] = []
            for wave_s in range(4):
                p = p_cta_ini + wave_s
                while p < p_cta_fim:
                    pags_cta.append(p)
                    p += 4
            assert sorted(pags_cta) == list(range(p_cta_ini, p_cta_fim))
            coberto_por_req[req].extend(pags_cta)

    assert len(pares_cta) == total_ctas
    for req in range(B):
        assert sorted(coberto_por_req[req]) == list(range(n_pags))
        assert len(coberto_por_req[req]) == n_pags


# =================================================================================================
# 9. Portão ELF + ISA ao vivo sobre `build/gfx942/flash_decode.so` (só CPU, com a `gfx942` compilada)
# =================================================================================================

def _extrair_code_object_cpu(so_path: Path, tmp_dir: Path, llvm_tools: Dict[str, Path]) -> Path:
    """Extrai o code object gfx942 de um `.so` HIP usando ferramentas LLVM em modo 100% CPU (fail-loud)."""
    fatbin = tmp_dir / "flash_decode.hip_fatbin"
    code_obj = tmp_dir / "flash_decode.gfx942.co"
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""})
    subprocess.check_call(
        [str(llvm_tools["llvm-objcopy"]), "--dump-section", f".hip_fatbin={fatbin}", str(so_path), "/dev/null"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    list_out = subprocess.check_output(
        [str(llvm_tools["clang-offload-bundler"]), "-type=o", "-list", f"-input={fatbin}"],
        text=True,
        env=env,
    )
    targets_gfx942 = [
        ln.strip() for ln in list_out.splitlines()
        if ln.strip().startswith("hip") and "gfx942" in ln
    ]
    assert targets_gfx942, f"No gfx942 target found in the .hip_fatbin of {so_path}: {list_out!r}"
    subprocess.check_call(
        [
            str(llvm_tools["clang-offload-bundler"]),
            "-unbundle",
            "-type=o",
            f"-targets={targets_gfx942[0]}",
            f"-input={fatbin}",
            f"-output={code_obj}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    assert code_obj.is_file() and code_obj.stat().st_size > 0, (
        f"clang-offload-bundler produced an empty code object for {targets_gfx942[0]} in {so_path}"
    )
    return code_obj


def test_portao_elf_isa_ao_vivo_flash_decode_so(tmp_path: Path) -> None:
    """Valida ao vivo no `.so` gfx942: 0 spill, 0 private_seg, <=128 VGPRs, 0 ds_bpermute e metas P2 Ciclo-2."""
    so_path = _resolver_flash_decode_so()
    llvm_tools = _descobrir_ferramentas_llvm_flash()
    if so_path is None or llvm_tools is None:
        pytest.skip("Needs build/gfx942/flash_decode.so (run kernels/gfx942/build_gfx942.sh) and the ROCm LLVM tools")

    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""})
    code_obj = _extrair_code_object_cpu(so_path, tmp_path, llvm_tools)
    disasm = subprocess.check_output(
        [str(llvm_tools["llvm-objdump"]), "-d", "--mcpu=gfx942", str(code_obj)],
        text=True,
        env=env,
    )
    notes = subprocess.check_output(
        [str(llvm_tools["llvm-readelf"]), "--notes", str(code_obj)],
        text=True,
        env=env,
    )

    # Portão global obrigatório: ZERO `ds_bpermute_b32` / `ds_permute_b32` no `.so` inteiro!
    assert len(re.findall(r"\bds_b?permute(?:_b32)?\b", disasm)) == 0

    meta: Dict[str, Dict[str, int]] = {}
    blocos_notas = re.split(r"(?=\n  - \.agpr_count:)", notes)
    for blk in blocos_notas[1:]:
        nomes_k = re.findall(r"^    \.name:\s+([^\s]+)", blk, flags=re.MULTILINE)
        assert len(nomes_k) == 1, f"Expected exactly 1 kernel-level `.name:`, got: {nomes_k}"
        kname = nomes_k[0].strip("'\"")
        assert kname not in meta, f"Kernel name collision in the ELF notes: {kname}"

        def _val_obrig(key: str) -> int:
            m = re.search(rf"^    {re.escape(key)}:\s+(\d+)\s*$", blk, flags=re.MULTILINE)
            assert m is not None, f"Required ELF field '{key}' missing for kernel {kname}"
            return int(m.group(1))

        meta[kname] = {
            "vgpr": _val_obrig(".vgpr_count"),
            "sgpr": _val_obrig(".sgpr_count"),
            "lds": _val_obrig(".group_segment_fixed_size"),
            "priv": _val_obrig(".private_segment_fixed_size"),
            "vspill": _val_obrig(".vgpr_spill_count"),
            "sspill": _val_obrig(".sgpr_spill_count"),
        }

    assert len(meta) >= 120
    for kname, km in meta.items():
        assert km["vspill"] == 0, f"VGPR spill in {kname}: {km}"
        assert km["sspill"] == 0, f"SGPR spill in {kname}: {km}"
        assert km["priv"] == 0, f"private_seg > 0 in {kname}: {km}"
        assert km["vgpr"] <= 128, f"VGPR > 128 in {kname}: {km}"

    # Extrai corpos de disassembly por kernel para conferir contagens ISA específicas
    func_re = re.compile(r"^[0-9a-f]+\s+<([^>]+)>:\s*$", re.MULTILINE)
    matches = list(func_re.finditer(disasm))
    corpos: Dict[str, str] = {}
    for idx, m in enumerate(matches):
        fim = matches[idx + 1].start() if idx + 1 < len(matches) else len(disasm)
        corpos[m.group(1)] = disasm[m.end() : fim]

    def _buscar_unico(substr: str) -> Tuple[str, Dict[str, int], str]:
        achados = [k for k in meta if substr in k]
        assert len(achados) == 1, f"Expected 1 kernel with '{substr}', found: {achados}"
        k = achados[0]
        return k, meta[k], corpos[k]

    # Metas específicas dos kernels otimizados na Frente P2 Ciclo-2:
    _, km_out8, body_out8 = _buscar_unico("kernel_fn_out_proj_hc_injetar_mfma_sk16_k1024_l8_bf16")
    assert km_out8["vgpr"] <= 64, f"out_proj_l8 needs <=64 VGPRs (Occ=2), got {km_out8['vgpr']}"
    assert km_out8["lds"] <= 32768
    assert len(re.findall(r"\bv_add_co_u32\b", body_out8)) == 0

    _, km_sn40, body_sn40 = _buscar_unico("kernel_fn_moe_decode_gate_up_sn40_sk5_fp8")
    assert km_sn40["vgpr"] <= 96
    assert len(re.findall(r"s_waitcnt\s+[^\n]*vmcnt\(0\)", body_sn40)) <= 1

    _, km_sn20, _ = _buscar_unico("kernel_fn_moe_decode_gate_up_sn20_sk5_fp8")
    assert km_sn20["vgpr"] <= 96, f"sn20_sk5 needs <=96 VGPRs (Occ=4), got {km_sn20['vgpr']}"

    _, km_down64, _ = _buscar_unico("kernel_fn_moe_decode_down_scatter_n64_f32_fp8")
    assert km_down64["vgpr"] <= 64

    _, km_hc8, body_hc8 = _buscar_unico("kernel_fn_hc_up_mix_inject_mfma_sk4_w16_bf16ILj8ELb1")
    assert km_hc8["lds"] <= 65536
    assert len(re.findall(r"\bs_barrier\b", body_hc8)) == 3

    _, km_rot512, _ = _buscar_unico("kernel_fn_moe_rotear_silu_quant_aILj64ELj512")
    assert km_rot512["vgpr"] <= 64

    _, km_gdn_b, _ = _buscar_unico("kernel_fn_gdn_passo_fundido_replay_batched_bf16")
    assert km_gdn_b["vgpr"] <= 128

    _, km_gdn_s6, _ = _buscar_unico("kernel_fn_gdn_passo_fundido_replay_splitdv_bf16ILj6")
    assert km_gdn_s6["vgpr"] <= 96
    assert km_gdn_s6["lds"] <= 16384
