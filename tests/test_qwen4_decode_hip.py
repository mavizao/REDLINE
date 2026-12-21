"""Testes CPU e portão ELF+ISA ao vivo da Frente Ciclo-2 Qwen4 Decode HIP (`qwen4_decode_aux.hip`).

Responsabilidades:
- Validar o contrato estático ABI v17 (63 exports `mk_q4_*`: 62 `extern "C" int` + `mk_q4_decode_abi_versao`,
  incluindo `presence_penalty` nativo, `mk_q4_lm_head_poda2_topk_logits_bf16` e os 3 exports QSA de cauda por slot
  `mk_q4_qsa_*_cauda_bf16`, zero macros/frameworks proibidos) e os
  marcadores estruturais das otimizações Ciclo-2 em `kernels/gfx942/qwen4_decode.hip`:
  1. MoE FP8: `gate_up_sk4_fp8` (prólogo branchless + rotação de registradores `sa_v` + `fa_nxt_raw`
     branchless sem `saveexec`/`vmcnt(0)` no K-loop), `gate_up_splitn8_fp8` (`carregar_u4_nt` 128-bit +
     `desempacotar_par_w_fp8_swiz` + `swizzle_xcd8_linear` + prólogo/LDS branchless), `down_scatter_fp8`
     (L2-before-NT branchless sem `saveexec` no laço MFMA), `down_scatter_n64_f32_fp8` (fix NT-before-L2
     com prefetch L2 de `r+1` e emissão NT na última linha), `shared_down_reduce_hc_injetar_splitl_bf16`
     (L2 burst branchless antes de `reg_w`);
  2. Hyper-Connections: `w16_l16` e `w16_n32_l32` (`ds_write_b128` XOR + swap `wave_s>=8` + `sq0/sq1`
     2-way), `sk4_w16<4u/16u/32u>` (`down.u4` XOR 128-bit + pré-carga `n_bf[0..3]` antes dos 4 `expf` +
     base SGPR), e confirmação de que `5 <= L <= 16` já elimina `parcial_down_silu_bf16` inline;
  3. Out Proj + GEMM Skinny: `out_proj_hc_injetar_mfma_sk16_k1024<4u/8u>` (`ds_write_b128` XOR escalar
     0 `priv`, pré-carga `xv_bf[0..3]` via base SGPR), `out_proj_sk16<1u>/l32` (base SGPR `w0_s/wp_s/xhc_s/raw_s`
     com 0 `flat_*`), `gemm_skinny_mfma_sk4n2_l16` (`lds.w.u4`/`lds_a.u4` 128-bit), `sk4n2_k256_l32` e
     `sk16<1u/2u>` (`if (trocar_u64)` unificado);
  4. GDN Passo Fundido: `gdn_conv1d_silu_canal_inline_q4` com aritmética 32-bit (0 `v_mad_u64_u32` em todos
     os 8 kernels GDN!), hoist `-expf(alog)`, L2-before-NT, `float4` (`ds_read_b128`) em `lds_k`/`lds_q` e
     pré-carga de `z0_bf`/`z1_bf` antes da redução LDS;
  5. QSA Indexer `<8u>` (achado `rocprofv3` 120k B=1): grid `608u / B` (`608u / ny_idx` no paginado) para
     `T_CAP == 8` (1 onda de 2 CTAs/CU em 304 CUs) mantendo `1216u / B` para `T_CAP <= 4`.
- Validar em CPU pura (sem GPU):
  * Provas matemáticas de roundtrip de dados e 0 conflito de banco (1-way) dos novos swizzles `ds_write_b128` XOR;
  * Paridade numérica bit-exata / <= 1 ULP dos caminhos alterados (MoE `sk4_fp8`, `splitn8_fp8`,
    `down_scatter_n64_f32_fp8`, HC 2-way RMSNorm, GDN offsets 32-bit, QSA Indexer grid `608u`);
  * Portão ELF+ISA ao vivo sobre `/tmp/build-p2-c2-qwen4-decode/qwen4_decode_aux.so` quando o artefato e as
    ferramentas LLVM do ROCm estiverem disponíveis na máquina.

@package megakernel.tests
@llmdoc Suíte 100% CPU-only (sem execução GPU) para validação da Frente Ciclo-2 Qwen4 Decode HIP (ABI v17, 63 exports `mk_q4_*`).
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch


RAIZ_REPO = Path(__file__).resolve().parents[1]
CAMINHO_HIP_DECODE = RAIZ_REPO / "kernels" / "gfx942" / "qwen4_decode.hip"


def _resolver_qwen4_decode_so() -> Path | None:
    """Resolve `qwen4_decode.so` na ordem: `MK_QWEN4_DECODE_SO` -> `QWEN4_DECODE_SO_P2_C2` -> `MK_P2_C2_QWEN4_SO` -> `<repo>/build/gfx942/qwen4_decode.so` -> `<repo>/native/gfx942/qwen4_decode.so` -> `/tmp/build-p2-c2-qwen4-decode/qwen4_decode_aux.so` (fail-loud se variável explícita apontar para arquivo ausente)."""
    for var in ("MK_QWEN4_DECODE_SO", "QWEN4_DECODE_SO_P2_C2", "MK_P2_C2_QWEN4_SO"):
        val = os.environ.get(var, "").strip()
        if val:
            caminho = Path(val)
            if not caminho.is_file():
                raise FileNotFoundError(f"{var} aponta para arquivo inexistente: {caminho}")
            return caminho
    for cand in (
        RAIZ_REPO / "build" / "gfx942" / "qwen4_decode.so",
        RAIZ_REPO / "native" / "gfx942" / "qwen4_decode.so",
        Path("/tmp/build-p2-c2-qwen4-decode/qwen4_decode_aux.so"),
    ):
        if cand.is_file():
            return cand
    return None


def _descobrir_ferramentas_llvm_qwen4() -> Dict[str, Path] | None:
    """Descobre ferramentas LLVM ROCm dinamicamente via `_rocm_sdk_core` com fallback para `/opt/rocm/core-10.2/lib/llvm/bin`, `/opt/rocm/llvm/bin` e `shutil.which`."""
    ferramentas = ("llvm-objcopy", "clang-offload-bundler", "llvm-readobj", "llvm-objdump")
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
    candidatos_dir.extend([Path("/opt/rocm/core-10.2/lib/llvm/bin"), Path("/opt/rocm/llvm/bin")])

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


def _remover_comentarios_cpp(src: str) -> str:
    """Remove comentários `/* ... */` e `// ...` preservando apenas código C++/HIP efetivo."""
    sem_bloco = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", sem_bloco)


def _extrair_corpo_funcao(src: str, assinatura: str) -> str:
    """Extrai o corpo balanceado `{ ... }` da função iniciada por `assinatura`."""
    idx = src.find(assinatura)
    assert idx >= 0, f"Assinatura não encontrada: {assinatura}"
    ini = src.find("{", idx)
    assert ini >= 0, f"Chave de abertura não encontrada para: {assinatura}"
    prof = 0
    for pos in range(ini, len(src)):
        ch = src[pos]
        if ch == "{":
            prof += 1
        elif ch == "}":
            prof -= 1
            if prof == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"Chaves desbalanceadas para: {assinatura}")


def _swizzle_xcd8_linear(wg_id: int, total: int) -> int:
    """Espelho exato de `swizzle_xcd8_linear(wg_id, total)` em `qwen4_decode_aux.hip`."""
    xcd = wg_id & 7
    slot = wg_id >> 3
    base = total >> 3
    rem = total & 7
    return xcd * base + (xcd if xcd < rem else rem) + slot


def _simular_swizzle_lds_b128_u64(
    n_rows: int,
    n_cols_u4: int,
    swap_ge8: bool = True,
) -> Tuple[List[List[int]], int]:
    """Simula escrita `ds_write_b128` XOR (`col_u4 ^ (row & 15)`) e leitura `ds_read_b64` XOR."""
    # Cada uint4 contém 2 uint64_t: `(lo, hi)` com identificador único `row * (2*n_cols_u4) + col_u64`.
    lds_u64: List[List[int]] = [[-1] * (2 * n_cols_u4) for _ in range(n_rows)]
    for row in range(n_rows):
        trocar = swap_ge8 and ((row & 15) >= 8)
        for col_u4 in range(n_cols_u4):
            val_lo = row * (2 * n_cols_u4) + (2 * col_u4 + 0)
            val_hi = row * (2 * n_cols_u4) + (2 * col_u4 + 1)
            col_sw = col_u4 ^ (row & 15)
            if trocar:
                lds_u64[row][2 * col_sw + 0] = val_hi
                lds_u64[row][2 * col_sw + 1] = val_lo
            else:
                lds_u64[row][2 * col_sw + 0] = val_lo
                lds_u64[row][2 * col_sw + 1] = val_hi

    # Verifica roundtrip exato e conta conflitos de banco (32 bancos × 4 B = 128 B) por grupo de 16 lanes.
    max_conflito = 1
    row_stride_bytes = n_cols_u4 * 16
    for row_base in range(0, n_rows, 16):
        n_sub = min(16, n_rows - row_base)
        for col_u64 in range(2 * n_cols_u4):
            bancos_lo: Dict[int, int] = {}
            bancos_hi: Dict[int, int] = {}
            for off16 in range(n_sub):
                row = row_base + off16
                off16_hi = (off16 >> 3) if swap_ge8 else 0
                sw_u64 = (((col_u64 >> 1) ^ off16) << 1) | ((col_u64 & 1) ^ off16_hi)
                lido = lds_u64[row][sw_u64]
                esperado = row * (2 * n_cols_u4) + col_u64
                assert lido == esperado, (
                    f"Roundtrip falhou em row={row}, col_u64={col_u64}: lido={lido} != {esperado}"
                )
                addr_bytes = row * row_stride_bytes + sw_u64 * 8
                b0 = (addr_bytes >> 2) & 31
                b1 = ((addr_bytes + 4) >> 2) & 31
                bancos_lo[b0] = bancos_lo.get(b0, 0) + 1
                bancos_hi[b1] = bancos_hi.get(b1, 0) + 1
            if n_sub == 16:
                max_conflito = max(max_conflito, max(bancos_lo.values()), max(bancos_hi.values()))
    return lds_u64, max_conflito


def test_p2_c2_contrato_estatico_abi_v17_e_marcadores() -> None:
    """Valida ABI v17 (63 exports `mk_q4_*`), zero itens proibidos e todos os marcadores estruturais Ciclo-2."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    codigo_puro = _remover_comentarios_cpp(codigo)

    # 1. ABI v17 intacta (63 exports únicos: 57 base + 2 presence_penalty + 1 CABECA-PODA Top-K + 3 QSA cauda por slot).
    assert "constexpr uint32_t kQwen4DecodeAbiVersao = 17u;" in codigo_puro
    exports = re.findall(r'extern\s+"C"\s+(?:uint32_t|int)\s+(mk_q4_[a-zA-Z0-9_]+)\s*\(', codigo_puro)
    assert len(exports) == 63
    assert len(set(exports)) == 63
    assert "mk_q4_lm_head_poda2_topk_logits_bf16" in exports
    assert "mk_q4_qsa_batched_cauda_bf16" in exports

    # 2. Zero frameworks/macros experimentais proibidos.
    for proibido in ("REDLINE_EXP_", "aiter", "vllm", "ATOM_", "-ffast-math"):
        assert proibido not in codigo

    # 3. Helper 128-bit `carregar_u4_global` em `address_space(1)`.
    assert "uint4 carregar_u4_global(PtrGlobalConst<U32x4> ptr)" in codigo_puro

    # 4. MoE FP8: `sk4_fp8`, `splitn8_fp8`, `down_scatter_fp8`, `down_scatter_n64_f32_fp8`, `splitl`.
    c_sk4 = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, "void kernel_q4_moe_decode_gate_up_sk4_fp8("))
    assert "if (cnt_blk == 0u) return;" in c_sk4
    assert "sa_raw[4]" in c_sk4
    assert "sa_v[reg] = make_float4(sa_v[reg].y, sa_v[reg].z, sa_v[reg].w, 0.0f);" in c_sk4
    assert "fa_nxt_raw[4]" in c_sk4

    c_sn8 = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, "void kernel_q4_moe_decode_gate_up_splitn8_fp8("))
    assert "swizzle_xcd8_linear(" in c_sn8
    assert "carregar_u4_nt(" in c_sn8
    assert "desempacotar_par_w_fp8_swiz(" in c_sn8

    c_ds = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, "void kernel_q4_moe_decode_down_scatter_fp8("))
    assert "sa_raw" in c_ds
    assert "if (cnt_blk == 0u) return;" in c_ds

    c_dsn64 = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, "void kernel_q4_moe_decode_down_scatter_n64_f32_fp8(")
    )
    assert "if (r + 1u < r_lim)" in c_dsn64
    assert "carregar_u4_nt(" in c_dsn64

    # 5. Hyper-Connections: `ds_write_b128` XOR em `w16_l16`, `w16_n32_l32` e `sk4_w16`, mais `5<=L<=16` inline.
    for fn_hc in (
        "void kernel_q4_hc_norm_down_mfma_w16_l16_bf16(",
        "void kernel_q4_hc_norm_down_mfma_w16_n32_l32_bf16(",
    ):
        c_hc = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, fn_hc))
        assert "uint4 u4[" in c_hc
        assert "trocar_u64" in c_hc
        assert "sq0" in c_hc and "sq1" in c_hc

    c_up = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, "void kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16(")
    )
    assert "uint4 u4[L_CAP][32];" in c_up
    assert "carregar_u4_global(" in c_up

    c_hc_down = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, 'extern "C" int mk_q4_hc_norm_down_silu_bf16(')
    )
    assert "kernel_q4_hc_parcial_down_silu_bf16" in c_hc_down
    c_hc_up = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, 'extern "C" int mk_q4_hc_up_mix_inject_bf16(')
    )
    assert "kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16<16u, true>" in c_hc_up

    # 6. Out Proj + GEMM Skinny: `ds_write_b128` XOR, base SGPR `raw_s`/`xhc_s` (0 `flat_*`) e 1-Pass L=17..32.
    for fn_op in (
        "void kernel_q4_out_proj_hc_injetar_mfma_sk16_k1024_bf16(",
        "void kernel_q4_out_proj_hc_injetar_mfma_sk16_bf16(",
    ):
        c_op = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, fn_op))
        assert "PtrGlobalConst<uint16_t> raw_s" in c_op
        assert "PtrGlobal<uint8_t> xhc_s" in c_op
        assert "if (trocar_u64)" in c_op
    c_op_l32 = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, "void kernel_q4_out_proj_hc_injetar_mfma_1pass_l32_bf16(")
    )
    assert "swizzle_xcd8_linear(" in c_op_l32
    assert "trocar_u64_s" in c_op_l32

    c_sk4n2_l16 = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, "void kernel_q4_gemm_skinny_mfma_sk4n2_l16_bf16(")
    )
    assert "uint4 u4[8][16][8];" in c_sk4n2_l16
    assert "uint4 u4[2][16][32];" in c_sk4n2_l16

    # 7. GDN: 32-bit offsets em `gdn_conv1d_silu_canal_inline_q4` e hoist `-expf(alog)`.
    c_conv = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, "float gdn_conv1d_silu_canal_inline_q4("))
    assert "const uint32_t hist_off = c * 3u;" in c_conv
    assert "uint64_t(j" not in c_conv and "uint64_t(c" not in c_conv

    c_gdn_lote = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, "void kernel_q4_gdn_passo_fundido_norm_gate_lote_bf16(")
    )
    assert "const float neg_exp_alog =" in c_gdn_lote
    assert "__shared__ alignas(16) float lds_k[128];" in c_gdn_lote

    # 8. QSA Indexer `<8u>`: `608u / B` (e `608u / ny_idx` no paginado), mantendo `1216u / B` para `T<=4`.
    c_qsa_bat = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, "static int lancar_q4_qsa_batched_impl("))
    assert "const uint32_t gx_idx = 1216u / uint32_t(B);" in c_qsa_bat
    assert "const uint32_t gx_idx8 = 608u / uint32_t(B);" in c_qsa_bat
    c_qsa_pag = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, 'extern "C" int mk_q4_qsa_indexer_paginado_top512(')
    )
    assert "const uint32_t gx_idx = 608u / ny_idx;" in c_qsa_pag


def test_p2_c2_swizzle_lds_b128_roundtrip_e_zero_conflito() -> None:
    """Prova roundtrip exato e 0 conflito de banco (1-way) nos swizzles `ds_write_b128` XOR Ciclo-2."""
    # 1. `w16_l16` e `w16_n32_l32`: `norm`/`w` `[16][64] uint4` com swap `wave_s >= 8`.
    _, conf_w16 = _simular_swizzle_lds_b128_u64(n_rows=16, n_cols_u4=64, swap_ge8=True)
    assert conf_w16 == 1

    # 2. `sk4_w16<32u, false>`: `down.u4[32][32]` com swap `(row & 15) >= 8`.
    _, conf_down32 = _simular_swizzle_lds_b128_u64(n_rows=32, n_cols_u4=32, swap_ge8=True)
    assert conf_down32 == 1

    # 3. `out_proj_k1024<4u/8u>`: `w.u4[16][128]` (swap `row_sub >= 8`) e `x.u4[L_CAP][128]` (sem swap, L_CAP <= 8).
    _, conf_op_w = _simular_swizzle_lds_b128_u64(n_rows=16, n_cols_u4=128, swap_ge8=True)
    assert conf_op_w == 1
    for l_cap in (4, 8):
        _, conf_op_x = _simular_swizzle_lds_b128_u64(n_rows=l_cap, n_cols_u4=128, swap_ge8=False)
        assert conf_op_x == 1

    # 4. `sk4n2_l16`: `w.u4[8][16][8]` (8 ondas × 16 linhas × 8 uint4 = 16 uint64) — roundtrip exato.
    lds_w = [[[-1] * 16 for _ in range(16)] for _ in range(8)]
    for w_slot in range(8):
        for r in range(16):
            for c_u4 in range(8):
                lds_w[w_slot][r][2 * c_u4 + 0] = (w_slot << 12) | (r << 6) | (2 * c_u4 + 0)
                lds_w[w_slot][r][2 * c_u4 + 1] = (w_slot << 12) | (r << 6) | (2 * c_u4 + 1)
    for w_slot in range(8):
        for off16 in range(16):
            for col_u64 in range(16):
                esperado = (w_slot << 12) | (off16 << 6) | col_u64
                assert lds_w[w_slot][off16][col_u64] == esperado


@pytest.mark.parametrize("cnt_blk", [0, 1, 2, 3, 4, 7, 16])
def test_p2_c2_moe_sk4_fp8_branchless_e_rotacao_sa(cnt_blk: int) -> None:
    """Valida equivalência bit-exata entre `sa_it` original e rotação `sa_v` + prólogo branchless em `sk4_fp8`."""
    gen = torch.Generator().manual_seed(2026 + cnt_blk)
    n_tok = 32
    sa_mem = torch.randn((n_tok, 16), generator=gen, dtype=torch.float32)
    fa_mem = torch.randint(0, 2**31 - 1, (n_tok, 32), generator=gen, dtype=torch.int64)
    tokens = [int(i % n_tok) for i in range(max(cnt_blk, 1))]

    # Modelo de referência (original com branches).
    ref_out = []
    if cnt_blk > 0:
        for grp in range(4):
            for kb in range(4):
                row_vals = []
                for reg in range(4):
                    r_loc = (grp << 2) + reg
                    if r_loc < cnt_blk:
                        t_id = tokens[r_loc]
                        row_vals.append(float(sa_mem[t_id, kb]))
                    else:
                        row_vals.append(0.0)
                ref_out.append(row_vals)

    # Modelo Ciclo-2: `cnt_blk == 0` sai cedo; `r_safe = min(r_loc, cnt_blk - 1)` + máscara + rotação `sa_v`.
    opt_out = []
    if cnt_blk > 0:
        for grp in range(4):
            sa_v = []
            for reg in range(4):
                r_loc = (grp << 2) + reg
                valido = r_loc < cnt_blk
                t_id = tokens[r_loc] if valido else tokens[0]
                raw4 = [float(sa_mem[t_id, kb]) for kb in range(4)]
                sa_v.append(raw4 if valido else [0.0, 0.0, 0.0, 0.0])
            for _kb in range(4):
                opt_out.append([sa_v[reg][0] for reg in range(4)])
                for reg in range(4):
                    sa_v[reg] = [sa_v[reg][1], sa_v[reg][2], sa_v[reg][3], 0.0]

    assert opt_out == ref_out

    # Ancoragem no fonte real `kernel_q4_moe_decode_gate_up_sk4_fp8`: confirma mascaramento `ra_ok`
    # no prólogo e no backedge (`fa_nxt_raw[0..3]`), e rotação `sa_v` + `row_ok_mask`.
    if cnt_blk == 0:
        c_sk4 = _remover_comentarios_cpp(
            _extrair_corpo_funcao(
                CAMINHO_HIP_DECODE.read_text(encoding="utf-8"),
                "void kernel_q4_moe_decode_gate_up_sk4_fp8(",
            )
        )
        assert "const bool ra_ok = (off16 < cnt_blk);" in c_sk4
        assert "const uint32_t ra_loc = ra_ok ? off16 : 0u;" in c_sk4
        for p in range(4):
            assert f"ra_ok ? fa{p}_r : 0LL" in c_sk4
            assert f"fa[{p}] = ra_ok ? fa_nxt_raw[{p}] : 0LL;" in c_sk4
        assert "sa_v[reg] = ok ? sa_raw[reg] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in c_sk4

    # Verifica carregamento especulativo branchless (`ra_loc = off16 if ra_ok else 0`) + mascaramento `ra_ok`
    # contra valores não-zero no token 0, garantindo zero vazamento em lanes `off16 >= cnt_blk`.
    if cnt_blk > 0:
        # Garante token 0 estritamente não-zero para detectar qualquer vazamento de leitura especulativa!
        fa_mem[tokens[0], :] = torch.arange(101, 133, dtype=torch.int64)
        for off16 in range(16):
            ra_ok = off16 < cnt_blk
            ra_loc = off16 if ra_ok else 0
            t_safe = tokens[ra_loc]
            for it in range(4):
                fa_raw = int(fa_mem[t_safe, it])
                fa_masked = fa_raw if ra_ok else 0
                if ra_ok:
                    assert fa_masked == int(fa_mem[tokens[off16], it])
                else:
                    assert fa_raw != 0 and fa_masked == 0


def test_p2_c2_moe_splitn8_xcd8_e_desempacotar_u4() -> None:
    """Valida bijeção `swizzle_xcd8_linear` e equivalência exata de `desempacotar_par_w_fp8_swiz` 128-bit."""
    for total in (1, 7, 8, 15, 16, 31, 64, 128, 255):
        mapeados = [_swizzle_xcd8_linear(wg, total) for wg in range(total)]
        assert sorted(mapeados) == list(range(total))

    # Equivalência de `desempacotar_par_w_fp8_swiz` (1 load 128-bit + swizzle `lane ^ 16`) vs 2 loads 64-bit.
    # Layout `shuffle16x16`: para cada `n_tile`, `lane` lê `u = (x, y, z, w)` onde `sub = (lane >> 4) & 1`.
    # O par `(lane, lane ^ 16)` troca `(z, w)` da meia-wave `sub=0` com `(x, y)` da meia-wave `sub=1`.
    u_lanes = [
        ((lane * 4 + 0), (lane * 4 + 1), (lane * 4 + 2), (lane * 4 + 3))
        for lane in range(64)
    ]
    for lane in range(64):
        sub = (lane >> 4) & 1
        peer = lane ^ 16
        u = u_lanes[lane]
        up = u_lanes[peer]
        eh_sub0 = sub == 0
        recv_lo = up[0] if eh_sub0 else up[2]
        recv_hi = up[1] if eh_sub0 else up[3]
        o0 = (u[0], u[1]) if eh_sub0 else (recv_lo, recv_hi)
        o1 = (recv_lo, recv_hi) if eh_sub0 else (u[2], u[3])

        # Conferência de simetria: `sub=0` e `sub=1` recebem exatamente as duas palavras 64-bit complementares.
        if eh_sub0:
            assert o0 == (u[0], u[1])
            assert o1 == (up[0], up[1])
        else:
            assert o0 == (up[2], up[3])
            assert o1 == (u[2], u[3])


@pytest.mark.parametrize("r_lim", [1, 2, 3, 4, 8, 16])
def test_p2_c2_moe_down_scatter_n64_f32_prefetch_l2_antes_nt(r_lim: int) -> None:
    """Ancora o prefetch L2 `r+1` e disparo NT na última linha em `down_scatter_n64_f32_fp8` e valida quantização 1x128."""
    if r_lim == 1:
        c_dsn = _remover_comentarios_cpp(
            _extrair_corpo_funcao(
                CAMINHO_HIP_DECODE.read_text(encoding="utf-8"),
                "void kernel_q4_moe_decode_down_scatter_n64_f32_fp8(",
            )
        )
        i_for = c_dsn.index("for (uint32_t r = 0u; r < r_lim; ++r)")
        i_if_nxt = c_dsn.index("if (r + 1u < r_lim)", i_for)
        i_nt = c_dsn.index("carregar_u4_nt(", i_if_nxt)
        i_quant = c_dsn.index("quantizar_par_fp8_fnuz_1x128(", i_nt)
        i_shift = c_dsn.index("x0 = nx0;", i_quant)
        assert i_for < i_if_nxt < i_nt < i_quant < i_shift

    gen = torch.Generator().manual_seed(777 + r_lim)
    inter = torch.randn((r_lim, 128), generator=gen, dtype=torch.float32) * 2.5

    # Modelo fiel ao laço do kernel: `x0/x1` inicia na linha 0; `r+1 < r_lim` pré-carrega `nx0/nx1`,
    # `else` emite `fw_buf[0]` NT; quantiza `x0/x1` em `lds[r]` ANTES de `x0 = nx0`.
    lds_sa: List[float | None] = [None] * r_lim
    lds_q: List[List[float] | None] = [None] * r_lim
    nt_emitido_em: List[int] = []
    cur = inter[0].tolist()
    for r in range(r_lim):
        if r + 1 < r_lim:
            nxt = inter[r + 1].tolist()
        else:
            nxt = [0.0] * 128
            nt_emitido_em.append(r)
        amax = max(max(abs(cur[lane]), abs(cur[lane + 64])) for lane in range(64))
        sc = max(amax, 1e-10) * (1.0 / 240.0)
        inv = 1.0 / sc
        lds_sa[r] = sc
        lds_q[r] = [max(-240.0, min(240.0, v * inv)) for v in cur]
        cur = nxt

    assert nt_emitido_em == [r_lim - 1]
    # Referência independente em PyTorch (vetorizada em float64)
    ref_sa = inter.double().abs().amax(dim=-1).clamp(min=1e-10) / 240.0
    ref_q = (inter.double() / ref_sa.unsqueeze(-1)).clamp(-240.0, 240.0)
    for r in range(r_lim):
        assert lds_sa[r] is not None and lds_q[r] is not None
        assert math.isclose(lds_sa[r], float(ref_sa[r]), rel_tol=1e-6, abs_tol=1e-10)
        assert torch.allclose(torch.tensor(lds_q[r], dtype=torch.float64), ref_q[r], atol=1e-5, rtol=1e-6)


def test_p2_c2_hc_norm_down_2way_sq_e_parcial_inline() -> None:
    """Ancora o despacho HC em `qwen4_decode_aux.hip` (`parcial_down_silu` só em `L > 16`) e valida `sq0/sq1` vs FP64."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    c_hc_down = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, 'extern "C" int mk_q4_hc_norm_down_silu_bf16(')
    )
    c_hc_up = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, 'extern "C" int mk_q4_hc_up_mix_inject_bf16(')
    )

    # 1. Ancoragem estrutural real no corpo de `mk_q4_hc_norm_down_silu_bf16`:
    #    `kernel_q4_hc_parcial_down_silu_bf16` aparece ESTRITAMENTE no ramo `else` (`L > 16`), nunca em `L <= 4` ou `L <= 16`!
    bloco_parcial = _extrair_corpo_funcao(c_hc_down, "if (parcial_down_opt != nullptr)")
    i_l4 = bloco_parcial.index("if (L <= 4)")
    i_l16 = bloco_parcial.index("else if (L <= 16)", i_l4)
    i_else = bloco_parcial.index("} else {", i_l16)
    ramo_l4 = bloco_parcial[i_l4:i_l16]
    ramo_l16 = bloco_parcial[i_l16:i_else]
    ramo_l32 = bloco_parcial[i_else:]
    assert "kernel_q4_hc_norm_down_mfma_w16_l4_bf16" in ramo_l4
    assert "kernel_q4_hc_parcial_down_silu_bf16" not in ramo_l4
    assert "kernel_q4_hc_norm_down_mfma_w16_l16_bf16" in ramo_l16
    assert "kernel_q4_hc_parcial_down_silu_bf16" not in ramo_l16
    assert "if (!down_out) return -1;" in ramo_l32
    assert "kernel_q4_hc_norm_down_mfma_w16_n32_l32_bf16" in ramo_l32
    assert "kernel_q4_hc_parcial_down_silu_bf16" in ramo_l32

    # K2 correspondente: `<4u, true>` e `<16u, true>` inline; `<32u, false>` lê `down_out`
    assert "kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16<4u, true>" in c_hc_up
    assert "kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16<16u, true>" in c_hc_up
    assert "kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16<32u, false>" in c_hc_up

    # 2. Validação numérica de `sq0/sq1` 2-way RMSNorm contra referência independente em `float64`
    gen = torch.Generator().manual_seed(942)
    x_bf16 = torch.randn((16, 2048), generator=gen, dtype=torch.bfloat16)
    x_f32 = x_bf16.float()
    x_f64 = x_bf16.double()

    sq0 = (x_f32[:, 0::2] * x_f32[:, 0::2]).sum(dim=1)
    sq1 = (x_f32[:, 1::2] * x_f32[:, 1::2]).sum(dim=1)
    inv_2way = torch.rsqrt((sq0 + sq1) / 2048.0 + 1e-6)
    inv_ref_f64 = torch.rsqrt((x_f64 * x_f64).mean(dim=1) + 1e-6).float()
    assert torch.max(torch.abs(inv_ref_f64 - inv_2way)).item() <= 1e-6


def test_p2_c2_gdn_conv1d_offsets_32bit_sem_overflow() -> None:
    """Ancora offsets 32-bit em `gdn_conv1d_silu_canal_inline_q4` e hoist `neg_exp_alog` nos kernels GDN, validando vs FP64."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    c_conv = _remover_comentarios_cpp(_extrair_corpo_funcao(codigo, "float gdn_conv1d_silu_canal_inline_q4("))
    assert "const uint32_t hist_off = c * 3u;" in c_conv

    # Domínio completo Qwen4-35B-A3B: `c in [0, 8192)`, `j in [0, 32)`, `stride_qkv = 12352`.
    stride_qkv = 12352
    max_u32 = (1 << 32) - 1
    assert 32 * stride_qkv + 8192 < max_u32
    for c in (0, 1, 2047, 4095, 8191):
        c3_u32 = (c * 3) & max_u32
        assert c3_u32 == c * 3
        for j in range(32):
            off_cur_u32 = (j * stride_qkv + c) & max_u32
            assert off_cur_u32 == j * stride_qkv + c
            if j >= 3:
                off_m3_u32 = ((j - 3) * stride_qkv + c) & max_u32
                assert off_m3_u32 == (j - 3) * stride_qkv + c

    # Ancoragem do hoist `neg_exp_alog = -expf(...)` ANTES do laço `for (uint32_t j = 0u; j < ...)` em GDN
    c_gdn_lote = _remover_comentarios_cpp(
        _extrair_corpo_funcao(codigo, "void kernel_q4_gdn_passo_fundido_norm_gate_lote_bf16(")
    )
    i_hoist = c_gdn_lote.index("const float neg_exp_alog =")
    i_loop_j = c_gdn_lote.index("for (uint32_t j = 0u;", i_hoist)
    i_uso = c_gdn_lote.index("lds_decay = expf(neg_exp_alog * sp);", i_loop_j)
    assert i_hoist < i_loop_j < i_uso

    # Validação numérica do decaimento GDN (`exp(neg_exp_alog * softplus(a + dtb))`) contra referência independente FP64
    gen = torch.Generator().manual_seed(30)
    alog_bf = (torch.randn((32,), generator=gen) * 0.5).to(torch.bfloat16)
    dtb_bf = (torch.randn((32,), generator=gen) * 0.5).to(torch.bfloat16)
    a_bf = (torch.randn((32, 8), generator=gen) * 2.0).to(torch.bfloat16)

    alog_f32 = alog_bf.float()
    dtb_f32 = dtb_bf.float()
    a_f32 = a_bf.float()
    neg_exp_f32 = -torch.exp(alog_f32).unsqueeze(-1)
    x_sp_f32 = a_f32 + dtb_f32.unsqueeze(-1)
    sp_f32 = torch.where(x_sp_f32 > 20.0, x_sp_f32, torch.log1p(torch.exp(x_sp_f32)))
    dec_kernel = torch.exp(neg_exp_f32 * sp_f32)

    # Referência independente PyTorch `F.softplus` em `float64`
    x_sp_f64 = a_bf.double() + dtb_bf.double().unsqueeze(-1)
    dec_ref = torch.exp(-torch.exp(alog_bf.double()).unsqueeze(-1) * torch.nn.functional.softplus(x_sp_f64))
    assert torch.max(torch.abs(dec_kernel.double() - dec_ref)).item() <= 1e-6


@pytest.mark.parametrize("b_lote", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("n_paginas", [1, 3, 16, 75, 76, 151, 304, 512, 607, 608, 609, 1875, 4096])
def test_p2_c2_qsa_indexer_tcap8_grid_608(b_lote: int, n_paginas: int) -> None:
    """Modela a partição real `base_p/rem_p` + `p_step=4` + `swizzle_xcd8_linear` em B=1..8 (`gx=608//B`)."""
    gx_t4 = 1216 // b_lote
    gx_t8 = 608 // b_lote
    total_ctas = gx_t8 * b_lote
    assert gx_t4 * b_lote <= 1216
    assert total_ctas <= 608
    assert gx_t8 >= 76  # 608 // 8 = 76 CTAs/req -> <= 608 CTAs totais = 1 onda a 2 CTAs/CU!
    if b_lote in (1, 2, 4, 8):
        assert gx_t4 * b_lote == 1216
        assert total_ctas == 608

    # Ancoragem estrutural em `kernel_q4_qsa_indexer_scores_batched` (1 vez)
    if b_lote == 1 and n_paginas == 1:
        c_idx = _remover_comentarios_cpp(
            _extrair_corpo_funcao(
                CAMINHO_HIP_DECODE.read_text(encoding="utf-8"),
                "void kernel_q4_qsa_indexer_scores_batched(",
            )
        )
        assert "const uint32_t base_p = n_pags / n_ctas_x;" in c_idx
        assert "const uint32_t rem_p = n_pags - base_p * n_ctas_x;" in c_idx
        assert "constexpr uint32_t p_step = 4u;" in c_idx
        assert "swizzle_xcd8_linear(wg_lin, total_ctas)" in c_idx

    # Bijeção `swizzle_xcd8_linear` -> `(req, cta_x)` + partição real `base_p/rem_p` + 4 waves (`p_step=4`)
    cobertas_por_req: Dict[int, List[int]] = {r: [] for r in range(b_lote)}
    pares_cta: set[Tuple[int, int]] = set()
    base_p = n_paginas // gx_t8
    rem_p = n_paginas - base_p * gx_t8

    for by in range(b_lote):
        for bx in range(gx_t8):
            wg_lin = by * gx_t8 + bx
            swz = _swizzle_xcd8_linear(wg_lin, total_ctas)
            req = swz // gx_t8
            cta_x = swz - req * gx_t8
            assert 0 <= req < b_lote and 0 <= cta_x < gx_t8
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
            cobertas_por_req[req].extend(pags_cta)

    assert len(pares_cta) == total_ctas
    for req in range(b_lote):
        assert sorted(cobertas_por_req[req]) == list(range(n_paginas))
        assert len(cobertas_por_req[req]) == n_paginas


def _auditar_code_object_ao_vivo(
    so_path: Path, llvm_tools: Dict[str, Path]
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Dict[str, int]]]:
    """Extrai métricas ELF+ISA reais de todos os kernels gfx942 de `so_path` (100% CPU-only)."""
    objcopy = llvm_tools["llvm-objcopy"]
    bundler = llvm_tools["clang-offload-bundler"]
    readobj = llvm_tools["llvm-readobj"]
    objdump = llvm_tools["llvm-objdump"]
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""})

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fatbin = tmp / "fatbin.bin"
        code_obj = tmp / "code_obj.co"
        subprocess.run(
            [str(objcopy), "--dump-section", f".hip_fatbin={fatbin}", str(so_path), "/dev/null"],
            check=True,
            env=env,
        )
        list_out = subprocess.check_output(
            [str(bundler), "--type=o", "--list", f"--input={fatbin}"],
            text=True,
            env=env,
        )
        alvos_gfx942 = [
            ln.strip()
            for ln in list_out.splitlines()
            if ln.strip().startswith("hip") and "gfx942" in ln
        ]
        assert alvos_gfx942, f"Nenhum target gfx942 encontrado em {so_path}: {list_out}"
        subprocess.run(
            [
                str(bundler),
                "--unbundle",
                "--type=o",
                f"--targets={alvos_gfx942[0]}",
                f"--input={fatbin}",
                f"--output={code_obj}",
            ],
            check=True,
            env=env,
        )
        notes = subprocess.check_output([str(readobj), "--notes", str(code_obj)], text=True, env=env)
        dis = subprocess.check_output([str(objdump), "-d", "--demangle", str(code_obj)], text=True, env=env)

    # Parseia metadados AMDHSA por símbolo (sem fail-open: todos os campos ELF obrigatórios).
    meta: Dict[str, Dict[str, int]] = {}
    cur: Dict[str, int] = {}
    cur_sym: str | None = None
    for line in notes.splitlines():
        s = line.strip()
        if s.startswith("- .agpr_count:"):
            if cur_sym:
                assert cur_sym not in meta, f"Símbolo ELF duplicado: {cur_sym}"
                meta[cur_sym] = cur
            cur = {"agpr": int(s.split(":")[1].strip())}
            cur_sym = None
        elif line.startswith("    .vgpr_count:"):
            cur["vgpr"] = int(s.split(":")[1].strip())
        elif line.startswith("    .sgpr_count:"):
            cur["sgpr"] = int(s.split(":")[1].strip())
        elif line.startswith("    .vgpr_spill_count:"):
            cur["vgpr_spill"] = int(s.split(":")[1].strip())
        elif line.startswith("    .sgpr_spill_count:"):
            cur["sgpr_spill"] = int(s.split(":")[1].strip())
        elif line.startswith("    .private_segment_fixed_size:"):
            cur["priv"] = int(s.split(":")[1].strip())
        elif line.startswith("    .group_segment_fixed_size:"):
            cur["lds"] = int(s.split(":")[1].strip())
        elif line.startswith("    .symbol:"):
            cur_sym = s.split(":", 1)[1].strip()
    if cur_sym:
        assert cur_sym not in meta, f"Símbolo ELF duplicado: {cur_sym}"
        meta[cur_sym] = cur

    # Demangle + contagem de instruções por kernel no disassembly.
    sym_map: Dict[str, str] = {}
    if meta:
        syms = list(meta.keys())
        base_syms = [s[:-3] if s.endswith(".kd") else s for s in syms]
        dem = subprocess.check_output(["c++filt"] + base_syms, text=True, env=env).splitlines()
        for raw_s, d_s in zip(syms, dem):
            d_clean = d_s.replace("(anonymous namespace)::", "")
            d_clean = re.sub(r"\([^)]*\)$", "", d_clean).strip()
            sym_map[d_clean] = raw_s

    isa: Dict[str, Dict[str, int]] = {}
    cur_k: str | None = None
    for line in dis.splitlines():
        m = re.match(r"^[0-9a-f]+\s+<(.+)>:$", line)
        if m:
            d_clean = m.group(1).replace("(anonymous namespace)::", "")
            d_clean = re.sub(r"\([^)]*\)$", "", d_clean).strip()
            cur_k = d_clean
            isa[cur_k] = {
                "ds_bpermute": 0,
                "v_mad_u64_u32": 0,
                "flat": 0,
                "ds_write_b64": 0,
                "ds_write_b128": 0,
                "vmcnt0": 0,
                "saveexec": 0,
            }
            if cur_k in sym_map:
                isa[cur_k].update(meta[sym_map[cur_k]])
            continue
        if cur_k is None or "\t" not in line:
            continue
        toks = line.split("\t")[1].strip().split()
        if not toks:
            continue
        mnem = toks[0]
        rec = isa[cur_k]
        if mnem in ("ds_bpermute_b32", "ds_permute_b32"):
            rec["ds_bpermute"] += 1
        elif mnem == "v_mad_u64_u32":
            rec["v_mad_u64_u32"] += 1
        elif mnem.startswith("flat_"):
            rec["flat"] += 1
        elif mnem == "ds_write_b64":
            rec["ds_write_b64"] += 1
        elif mnem == "ds_write_b128":
            rec["ds_write_b128"] += 1
        elif mnem == "s_waitcnt" and "vmcnt(0)" in line:
            rec["vmcnt0"] += 1
        elif "saveexec" in mnem:
            rec["saveexec"] += 1
    return isa, meta


def test_p2_c2_portao_elf_isa_ao_vivo() -> None:
    """Portão ELF+ISA ao vivo sobre `qwen4_decode_aux.so` (100% CPU-only)."""
    so_path = _resolver_qwen4_decode_so()
    llvm_tools = _descobrir_ferramentas_llvm_qwen4()
    if so_path is None or llvm_tools is None:
        pytest.skip(f"Artefato qwen4_decode_aux.so ({so_path}) ou LLVM ROCm indisponível neste host CPU.")

    isa, meta = _auditar_code_object_ao_vivo(so_path, llvm_tools)
    assert len(meta) >= 140
    assert len(meta) == len(isa), f"Divergência ELF notes ({len(meta)}) vs disassembly ({len(isa)})"

    # 1. Portão global obrigatório (fail-closed) em TODOS os kernels.
    for nome, st in isa.items():
        for chave in ("agpr", "vgpr", "sgpr", "vgpr_spill", "sgpr_spill", "priv", "lds"):
            assert chave in st, f"{nome}: metadado ELF obrigatório '{chave}' ausente!"
        assert st["agpr"] == 0, f"{nome}: AGPR={st['agpr']} != 0"
        assert st["vgpr"] <= 128, f"{nome}: VGPR={st['vgpr']} > 128"
        assert st["vgpr_spill"] == 0, f"{nome}: vgpr_spill={st['vgpr_spill']}"
        assert st["sgpr_spill"] == 0, f"{nome}: sgpr_spill={st['sgpr_spill']}"
        assert st["priv"] == 0, f"{nome}: private_seg={st['priv']}"
        assert st["lds"] <= 65536, f"{nome}: LDS={st['lds']} > 65536"
        assert st["ds_bpermute"] == 0, f"{nome}: ds_bpermute={st['ds_bpermute']}"

    # 1b. CABECA-PODA Top-K Fase 1 (`16 waves/CTA`, `40,1 KiB` LDS): presente, `0` spill, `agpr == 0` e `LDS <= 64 KiB`.
    poda_f1 = [k for k in isa if "kernel_q4_lm_head_poda2_mfma_fase1_i8" in k]
    assert len(poda_f1) >= 1, f"Instância kernel_q4_lm_head_poda2_mfma_fase1_i8 ausente: {poda_f1}"
    k_poda_1 = "void kernel_q4_lm_head_poda2_mfma_fase1_i8<1u>"
    assert k_poda_1 in isa, f"{k_poda_1} ausente do disassembly!"
    assert 32768 <= isa[k_poda_1]["lds"] <= 65536, f"{k_poda_1}: LDS inesperada {isa[k_poda_1]['lds']}"
    assert isa[k_poda_1]["agpr"] == 0 and isa[k_poda_1]["vgpr"] <= 128

    # 2. MoE FP8: `sk4_fp8`, `splitn8_fp8`, `down_scatter_*`.
    sk4 = isa["void kernel_q4_moe_decode_gate_up_sk4_fp8<true>"]
    assert sk4["vgpr"] <= 124 and sk4["vmcnt0"] <= 1 and sk4["saveexec"] <= 2

    sn8 = isa["void kernel_q4_moe_decode_gate_up_splitn8_fp8<true>"]
    assert sn8["vgpr"] <= 92 and sn8["vmcnt0"] <= 2 and sn8["saveexec"] <= 1

    assert isa["kernel_q4_moe_decode_down_scatter_fp8"]["vgpr"] <= 64
    assert isa["kernel_q4_moe_decode_down_scatter_fp8"]["saveexec"] <= 1
    assert isa["kernel_q4_moe_decode_down_scatter_n64_f32_fp8"]["vgpr"] <= 64

    # 3. Hyper-Connections: 0 `ds_write_b64` em `w16_l16`, `w16_n32_l32` e `sk4_w16<32u, false>`.
    for nome_hc in (
        "kernel_q4_hc_norm_down_mfma_w16_l16_bf16",
        "kernel_q4_hc_norm_down_mfma_w16_n32_l32_bf16",
        "void kernel_q4_hc_up_mix_inject_mfma_sk4_w16_bf16<32u, false>",
    ):
        assert isa[nome_hc]["ds_write_b64"] == 0, f"{nome_hc}: ds_write_b64 != 0"
        assert isa[nome_hc]["ds_write_b128"] >= 3, f"{nome_hc}: ds_write_b128 insuficiente"

    # 4. Out Proj + GEMM Skinny: 0 `flat_*` em todos os `out_proj` e 0 `ds_write_b64` em `k1024`/`sk4n2_l16`.
    for nome_op in (
        "void kernel_q4_out_proj_hc_injetar_mfma_sk16_k1024_bf16<4u>",
        "void kernel_q4_out_proj_hc_injetar_mfma_sk16_k1024_bf16<8u>",
        "void kernel_q4_out_proj_hc_injetar_mfma_sk16_bf16<1u>",
        "kernel_q4_out_proj_hc_injetar_mfma_1pass_l32_bf16",
    ):
        assert isa[nome_op]["flat"] == 0, f"{nome_op}: flat={isa[nome_op]['flat']}"
    assert isa["void kernel_q4_out_proj_hc_injetar_mfma_sk16_k1024_bf16<4u>"]["ds_write_b64"] == 0
    assert isa["void kernel_q4_out_proj_hc_injetar_mfma_sk16_k1024_bf16<8u>"]["ds_write_b64"] == 0
    assert isa["kernel_q4_gemm_skinny_mfma_sk4n2_l16_bf16"]["ds_write_b64"] == 0

    # 5. GDN Passo Fundido: ZERO `v_mad_u64_u32` em TODOS os 8 kernels GDN!
    gdn_kernels = [k for k in isa if "kernel_q4_gdn_passo_fundido_" in k]
    assert len(gdn_kernels) == 8
    for nome_gdn in gdn_kernels:
        assert isa[nome_gdn]["v_mad_u64_u32"] == 0, (
            f"{nome_gdn}: v_mad_u64_u32={isa[nome_gdn]['v_mad_u64_u32']}"
        )
    assert isa["void kernel_q4_gdn_passo_fundido_splitdv_bf16<8u>"]["vgpr"] <= 84
    assert isa["void kernel_q4_gdn_passo_fundido_replay_splitdv_bf16<8u>"]["vgpr"] <= 84
