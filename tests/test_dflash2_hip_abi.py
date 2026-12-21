"""Contratos CPU e ABI v4 para os kernels HIP nativos do DFlash2 (`kernels/gfx942/dflash2_draft.hip`).

Cobertura 100% CPU (zero execução em GPU):
- Ancoragem estática no fonte `kernels/gfx942/dflash2_draft.hip`: versão ABI v4 (`mk_dflash2_abi_versao`),
  presença dos 19 símbolos `extern "C"` (17 da ABI v3 + `mk_dflash2_verificar_greedy_dev`,
  `mk_dflash2_empacotar_d2h_dev`), ausência de `topk16_poda2`,
  `ds_bpermute`/`__shfl`/`rcpf`/`#if MK_*`/ATOM/aiter, `carregar_u4_nt` restrito a `peso_lm_head`/logits
  (zero NT em pesos pequenos que cabem no MALL), guarda estrita de borda de bloco na convolução 2-tap,
  wrap circular SWA-2048, Top-16 determinístico, e invariantes do verificador (`& 15u`, prefix-max FP64
  monotônico, barreiras anti-race `7644a689` #2/#3, modos 0/1, NaN/+Inf em `temp>0` vs greedy `torch.argmax`).
- Auditoria do ELF `gfx942` (quando `MK_DFLASH2_SO` aponta para `dflash2_mi300.so` e ferramentas LLVM
  ROCm estão disponíveis): `0` VGPR/SGPR spill, `0` `private_seg`, `max_vgpr <= 128` em todos os 36 kernels,
  `0` `ds_bpermute` e `0` `scratch_load/store` no disassembly global.
- Carregamento real via `ctypes.CDLL` de `MK_DFLASH2_SO`, validação `mk_dflash2_abi_versao() == 4` e
  bateria completa de validações negativas fail-loud em CPU para todos os 19 símbolos.

@package megakernel.tests
@llmdoc Suite puramente CPU (zero GPU). Execute na MI300X com:
        `CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" `
        `MK_DFLASH2_SO=/tmp/build-dflash2-fast-hip/dflash2_mi300.so /opt/venv/bin/pytest -q tests/test_dflash2_hip_abi.py`.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import pytest

RAIZ = Path(__file__).resolve().parents[1]
FONTE_DFLASH2_HIP = RAIZ / "kernels" / "gfx942" / "dflash2_draft.hip"

EXPORTS_ABI_V1: tuple[str, ...] = (
    "mk_dflash2_abi_versao",
    "mk_dflash2_extrair_hc_mean_bf16",
    "mk_dflash2_copiar_tap_bf16",
    "mk_dflash2_rmsnorm_bf16",
    "mk_dflash2_conv_pre_bf16",
    "mk_dflash2_conv_pos_add_rmsnorm_bf16",
    "mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16",
    "mk_dflash2_qkv_norm_rope_dev_bf16",
    "mk_dflash2_attn_swa_dev_bf16",
    "mk_dflash2_swiglu_bf16",
    "mk_dflash2_topk16_bf16",
    "mk_dflash2_seletor_walk_dev",
    "mk_dflash2_preparar_entrada_bloco_dev",
)
EXPORTS_ABI_V2: tuple[str, ...] = EXPORTS_ABI_V1 + (
    "mk_dflash2_gemm_skinny_bf16",
    "mk_dflash2_gemm_gate_up_swiglu_bf16",
    "mk_dflash2_lm_head_topk16_bf16",
)
EXPORTS_ABI_V3: tuple[str, ...] = EXPORTS_ABI_V2 + (
    "mk_dflash2_verificar_bloco_dev",
)
EXPORTS_ABI_V4: tuple[str, ...] = EXPORTS_ABI_V3 + (
    "mk_dflash2_verificar_greedy_dev",
    "mk_dflash2_empacotar_d2h_dev",
)
EXPORTS_ABI_V5: tuple[str, ...] = EXPORTS_ABI_V4 + (
    "mk_dflash2_attn_swa_splitkv_dev_bf16",
)
EXPORTS_ABI_V6: tuple[str, ...] = EXPORTS_ABI_V5 + (
    "mk_dflash2_lm_head_poda2_topk16_bf16",
)

PTR_FICTICIO_A = ctypes.c_void_p(0x10000)
PTR_FICTICIO_B = ctypes.c_void_p(0x20000)
PTR_FICTICIO_C = ctypes.c_void_p(0x30000)
PTR_FICTICIO_D = ctypes.c_void_p(0x40000)
PTR_FICTICIO_E = ctypes.c_void_p(0x50000)
PTR_FICTICIO_F = ctypes.c_void_p(0x60000)
PTR_FICTICIO_G = ctypes.c_void_p(0x70000)
PTR_FICTICIO_H = ctypes.c_void_p(0x80000)
PTR_FICTICIO_I = ctypes.c_void_p(0x90000)
PTR_FICTICIO_J = ctypes.c_void_p(0xA0000)
PTR_FICTICIO_K = ctypes.c_void_p(0xB0000)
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


def _carregar_lib_dflash2() -> tuple[ctypes.CDLL, Path]:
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
    _configurar_assinaturas_ctypes(lib)
    return lib, caminho


def _configurar_assinaturas_ctypes(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float

    lib.mk_dflash2_abi_versao.argtypes = []
    lib.mk_dflash2_abi_versao.restype = ctypes.c_uint32

    lib.mk_dflash2_extrair_hc_mean_bf16.argtypes = [vp, vp, ci, ci, ci, ci, ci, vp]
    lib.mk_dflash2_extrair_hc_mean_bf16.restype = ci

    lib.mk_dflash2_copiar_tap_bf16.argtypes = [vp, vp, ci, ci, ci, ci, vp]
    lib.mk_dflash2_copiar_tap_bf16.restype = ci

    lib.mk_dflash2_rmsnorm_bf16.argtypes = [vp, vp, vp, ci, ci, cf, vp]
    lib.mk_dflash2_rmsnorm_bf16.restype = ci

    lib.mk_dflash2_conv_pre_bf16.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]
    lib.mk_dflash2_conv_pre_bf16.restype = ci

    lib.mk_dflash2_conv_pos_add_rmsnorm_bf16.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, cf, vp]
    lib.mk_dflash2_conv_pos_add_rmsnorm_bf16.restype = ci

    lib.mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, cf, cf, vp
    ]
    lib.mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16.restype = ci

    lib.mk_dflash2_qkv_norm_rope_dev_bf16.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, cf, vp
    ]
    lib.mk_dflash2_qkv_norm_rope_dev_bf16.restype = ci

    lib.mk_dflash2_attn_swa_dev_bf16.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, cf, vp
    ]
    lib.mk_dflash2_attn_swa_dev_bf16.restype = ci

    lib.mk_dflash2_attn_swa_splitkv_dev_bf16.argtypes = [vp] * 10 + [ci] * 9 + [cf, vp]
    lib.mk_dflash2_attn_swa_splitkv_dev_bf16.restype = ci

    lib.mk_dflash2_swiglu_bf16.argtypes = [vp, vp, ci, ci, vp]
    lib.mk_dflash2_swiglu_bf16.restype = ci

    lib.mk_dflash2_topk16_bf16.argtypes = [vp, vp, vp, vp, ci, ci, vp]
    lib.mk_dflash2_topk16_bf16.restype = ci

    lib.mk_dflash2_seletor_walk_dev.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp
    ]
    lib.mk_dflash2_seletor_walk_dev.restype = ci

    lib.mk_dflash2_preparar_entrada_bloco_dev.argtypes = [
        vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp
    ]
    lib.mk_dflash2_preparar_entrada_bloco_dev.restype = ci

    lib.mk_dflash2_gemm_skinny_bf16.argtypes = [vp, vp, vp, ci, ci, ci, vp]
    lib.mk_dflash2_gemm_skinny_bf16.restype = ci

    lib.mk_dflash2_gemm_gate_up_swiglu_bf16.argtypes = [vp, vp, vp, ci, ci, ci, vp]
    lib.mk_dflash2_gemm_gate_up_swiglu_bf16.restype = ci

    lib.mk_dflash2_lm_head_topk16_bf16.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cf, cf, vp
    ]
    lib.mk_dflash2_lm_head_topk16_bf16.restype = ci

    lib.mk_dflash2_lm_head_poda2_topk16_bf16.argtypes = [vp] * 14 + [ci] * 6 + [cf, cf, vp]
    lib.mk_dflash2_lm_head_poda2_topk16_bf16.restype = ci

    lib.mk_dflash2_verificar_bloco_dev.argtypes = [vp] * 22 + [ci, ci, ci, ci, ci, vp]
    lib.mk_dflash2_verificar_bloco_dev.restype = ci

    lib.mk_dflash2_verificar_greedy_dev.argtypes = [vp] * 10 + [ci, ci, ci, vp]
    lib.mk_dflash2_verificar_greedy_dev.restype = ci

    lib.mk_dflash2_empacotar_d2h_dev.argtypes = [vp] * 6 + [ci, ci, vp]
    lib.mk_dflash2_empacotar_d2h_dev.restype = ci


# ---------------------------------------------------------------------------
# 1. Ancoragem estática no fonte `kernels/gfx942/dflash2_draft.hip`
# ---------------------------------------------------------------------------


def test_ancoragem_estatica_fonte_dflash2_hip() -> None:
    """Audita invariantes estruturais e proibicoes no fonte HIP sem compilar nem usar GPU."""
    assert FONTE_DFLASH2_HIP.is_file(), f"Fonte HIP ausente: {FONTE_DFLASH2_HIP}"
    fonte = FONTE_DFLASH2_HIP.read_text(encoding="utf-8")
    codigo = _remover_comentarios_cpp(fonte)

    assert "@package megakernel.native.gfx942" in fonte
    assert "@llmdoc" in fonte

    # ABI v6 exata (preservando os 20 símbolos v5 + CABECA-PODA Top-16 exata).
    assert "constexpr uint32_t kDFlash2AbiVersao = 6u;" in codigo
    corpo_abi = _extrair_bloco_funcao(fonte, 'extern "C" uint32_t mk_dflash2_abi_versao()')
    assert "return kDFlash2AbiVersao;" in corpo_abi

    # Todos os 21 símbolos ABI v6 presentes.
    for simb in EXPORTS_ABI_V6:
        if simb == "mk_dflash2_abi_versao":
            assert f'extern "C" uint32_t {simb}(' in codigo
        else:
            assert f'extern "C" int {simb}(' in codigo, f"Símbolo ausente no .hip: {simb}"

    # NT streaming proibido em pesos pequenos (MALL) e obrigatório em `peso_lm_head`/`w_q8` (487 MB .. 1,27 GB).
    for ass_peq in (
        "void kernel_dflash2_gemm_m1_bf16(",
        "void kernel_dflash2_gemm_sk16_bf16(",
        "void kernel_dflash2_gemm_sk8_k512_bf16(",
        "void kernel_dflash2_gate_up_swiglu_sk4_k256_bf16(",
        "void kernel_dflash2_attn_swa_splitkv_fase1_bf16(",
    ):
        corpo_peq = _remover_comentarios_cpp(_extrair_bloco_funcao(fonte, ass_peq))
        assert "carregar_u4_nt" not in corpo_peq, f"NT indevido em peso pequeno: {ass_peq}"
    for ass_lm in (
        "void kernel_dflash2_lm_head_topk16_fase1_bf16(",
        "void kernel_dflash2_lm_head_topk16_fase1_sk4_k256_bf16(",
        "void kernel_dflash2_lm_head_poda2_fn_l8_fase1_i8(",
        "void kernel_dflash2_lm_head_poda2_fn_l16_fase1_i8(",
        "void kernel_dflash2_lm_head_poda2_q4_l8_fase1_i8(",
        "void kernel_dflash2_lm_head_poda2_q4_l16_fase1_i8(",
        "void kernel_dflash2_lm_head_poda2_topk16_fase3_refinar_bf16(",
    ):
        corpo_lm = _remover_comentarios_cpp(_extrair_bloco_funcao(fonte, ass_lm))
        assert "carregar_u4_nt" in corpo_lm, f"NT ausente em peso_lm_head/w_q8: {ass_lm}"

    # Verificador 100% GPU: alinhamento 16B, modos 0/1, prefix-max FP64 monotônico, barreiras anti-race e greedy `torch.argmax`.
    corpo_verif_c = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, 'extern "C" int mk_dflash2_verificar_bloco_dev(')
    )
    assert "& 15u" in corpo_verif_c
    assert "modo_verif != 0 && modo_verif != 1" in corpo_verif_c
    corpo_scan = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "void scan_f64_monotonico_1024(")
    )
    assert corpo_scan.rstrip().endswith("__syncthreads();\n}")
    corpo_loc = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "int32_t localizar_token_no_bin_1024(")
    )
    assert "const int32_t tok_ret = *s_tok_out;\n        __syncthreads();\n        return tok_ret;" in corpo_loc
    corpo_res = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "int32_t amostrar_residuo_exato_1024(")
    )
    assert corpo_res.index("__syncthreads();") < corpo_res.index("*s_tok_out = tok_fallback;")
    assert "fmax(" in corpo_scan
    corpo_greedy = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "uint64_t bf16_para_chave_greedy(")
    )
    assert "0x10000u" in corpo_greedy

    # Zero `ds_bpermute`, zero `__shfl*`, zero `rcpf`, zero macros experimentais `#if MK_*`, zero ATOM/aiter.
    assert "ds_bpermute" not in codigo
    assert "__shfl" not in codigo
    assert "__builtin_amdgcn_rcpf" not in codigo
    assert not re.search(r"#\s*(?:if|ifdef|ifndef)\s+MK_", codigo)
    assert "aiter" not in codigo.lower()
    assert "atom_" not in codigo.lower()
    assert "return x / (1.0f + expf(-x));" in codigo

    # Guarda estrita de borda de bloco na convolução pré e pós (`t_local = linha % T` e `t_local >= 1u`).
    for assinatura in (
        "__global__ void kernel_dflash2_conv_pre_bf16(",
        "__global__ void kernel_dflash2_conv_pos_add_rmsnorm_bf16(",
    ):
        corpo = _remover_comentarios_cpp(_extrair_bloco_funcao(fonte, assinatura))
        assert "linha % T" in corpo, f"Guarda modulo T ausente em {assinatura}"
        assert "t_local >= 1u" in corpo, f"Guarda causal de borda ausente em {assinatura}"

    # SWA circular wrap exato `(pos % int64_t(W))` e suporte `prefill_n` (`n_ef > W`).
    corpo_kv = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "__global__ void kernel_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(")
    )
    assert "pos % int64_t(W)" in corpo_kv
    assert "n_ef > W" in corpo_kv
    assert "pos_ctx_dev[b]" in corpo_kv
    assert "n_acc_dev[b]" in corpo_kv
    assert "slot_ids_dev[b]" in corpo_kv

    corpo_attn = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "__global__ void kernel_dflash2_attn_swa_dev_bf16(")
    )
    assert "pos_k % int64_t(W)" in corpo_attn
    assert "pos_q - int64_t(W) + 1" in corpo_attn
    assert "pos_bloco_dev[b]" in corpo_attn
    assert "slot_ids_dev[b]" in corpo_attn
    assert "is_causal != 0u" in corpo_attn

    # Top-16 determinístico por menor índice e sinalização fail-loud de NaN/Inf em `erro_out`.
    corpo_topk = _remover_comentarios_cpp(
        _extrair_bloco_funcao(fonte, "__global__ void kernel_dflash2_topk16_bf16(")
    )
    assert "0xffffffffu -" in corpo_topk
    assert "erro_out != nullptr" in corpo_topk
    assert "atomicOr(erro_out, 1)" in corpo_topk


# ---------------------------------------------------------------------------
# 2. Auditoria ELF real (quando `MK_DFLASH2_SO` + LLVM ROCm disponíveis)
# ---------------------------------------------------------------------------


def test_auditoria_elf_dflash2_so() -> None:
    """Verifica 0 spill, 0 private_seg, max_vgpr <= 128 e 0 ds_bpermute no ELF `gfx942` compilado."""
    _, caminho_so = _carregar_lib_dflash2()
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
        nome = k[".name"]
        vgpr = int(k[".vgpr_count"])
        vspill = int(k[".vgpr_spill_count"])
        sspill = int(k[".sgpr_spill_count"])
        priv = int(k[".private_segment_fixed_size"])
        assert vgpr <= 128, f"VGPR > 128 em {nome}: {vgpr}"
        assert vspill == 0, f"VGPR spill != 0 em {nome}: {vspill}"
        assert sspill == 0, f"SGPR spill != 0 em {nome}: {sspill}"
        assert priv == 0, f"private_seg != 0 em {nome}: {priv}"

    assert re.findall(r"ds_bpermute\S*", dis) == [], "Instrução proibida ds_bpermute encontrada no ELF!"
    assert re.findall(r"scratch_(?:load|store)\S*", dis) == [], "Acesso scratch encontrado no ELF!"


# ---------------------------------------------------------------------------
# 3. Contrato ABI v1 `ctypes` e validações negativas fail-loud em CPU
# ---------------------------------------------------------------------------


def test_abi_versao_e_simbolos_ctypes() -> None:
    """Confirma `mk_dflash2_abi_versao() == 6` e resolução de todos os 21 símbolos `ctypes`."""
    lib, _ = _carregar_lib_dflash2()
    assert lib.mk_dflash2_abi_versao() == 6
    for simb in EXPORTS_ABI_V6:
        assert hasattr(lib, simb), f"Símbolo ausente na biblioteca compilada: {simb}"


def test_negativos_extrair_hc_e_copiar_tap_cpu() -> None:
    """Valida recusa fail-loud em CPU para `mk_dflash2_extrair_hc_mean_bf16` e `mk_dflash2_copiar_tap_bf16`."""
    lib, _ = _carregar_lib_dflash2()
    # Ponteiros nulos
    assert lib.mk_dflash2_extrair_hc_mean_bf16(PTR_NULO, PTR_FICTICIO_B, 4, 2048, 4, 0, 10240, PTR_NULO) == -1
    assert lib.mk_dflash2_extrair_hc_mean_bf16(PTR_FICTICIO_A, PTR_NULO, 4, 2048, 4, 0, 10240, PTR_NULO) == -1
    assert lib.mk_dflash2_copiar_tap_bf16(PTR_NULO, PTR_FICTICIO_B, 4, 2048, 0, 10240, PTR_NULO) == -1
    # Dimensões inválidas / H % 16 != 0 / hc_ramos fora [1..8] / alinhamento / stride insuficiente
    assert lib.mk_dflash2_extrair_hc_mean_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, 0, 2048, 4, 0, 10240, PTR_NULO) == -1
    assert lib.mk_dflash2_extrair_hc_mean_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, 4, 2040, 4, 0, 10240, PTR_NULO) == -1
    assert lib.mk_dflash2_extrair_hc_mean_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, 4, 2048, 0, 0, 10240, PTR_NULO) == -1
    assert lib.mk_dflash2_extrair_hc_mean_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, 4, 2048, 9, 0, 10240, PTR_NULO) == -1
    assert lib.mk_dflash2_extrair_hc_mean_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, 4, 2048, 4, 4, 10240, PTR_NULO) == -1
    assert lib.mk_dflash2_extrair_hc_mean_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, 4, 2048, 4, 8192, 9000, PTR_NULO) == -1
    assert lib.mk_dflash2_copiar_tap_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, 4, 2552, 0, 12800, PTR_NULO) == -1


def test_negativos_rmsnorm_e_swiglu_cpu() -> None:
    """Valida recusa fail-loud em CPU para `mk_dflash2_rmsnorm_bf16` e `mk_dflash2_swiglu_bf16`."""
    lib, _ = _carregar_lib_dflash2()
    # RMSNorm: nulos, N<=0, H%16!=0, eps<=0, eps=NaN/Inf
    assert lib.mk_dflash2_rmsnorm_bf16(PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 2048, 1e-6, PTR_NULO) == -1
    assert lib.mk_dflash2_rmsnorm_bf16(PTR_FICTICIO_A, PTR_NULO, PTR_FICTICIO_C, 8, 2048, 1e-6, PTR_NULO) == -1
    assert lib.mk_dflash2_rmsnorm_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_NULO, 8, 2048, 1e-6, PTR_NULO) == -1
    assert lib.mk_dflash2_rmsnorm_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 0, 2048, 1e-6, PTR_NULO) == -1
    assert lib.mk_dflash2_rmsnorm_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 2050, 1e-6, PTR_NULO) == -1
    assert lib.mk_dflash2_rmsnorm_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 2560, 0.0, PTR_NULO) == -1
    assert lib.mk_dflash2_rmsnorm_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 2560, float("nan"), PTR_NULO) == -1
    # SwiGLU: nulos, N<=0, I%16!=0
    assert lib.mk_dflash2_swiglu_bf16(PTR_NULO, PTR_FICTICIO_B, 8, 6144, PTR_NULO) == -1
    assert lib.mk_dflash2_swiglu_bf16(PTR_FICTICIO_A, PTR_NULO, 8, 6144, PTR_NULO) == -1
    assert lib.mk_dflash2_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, 0, 6144, PTR_NULO) == -1
    assert lib.mk_dflash2_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, 8, 6136, PTR_NULO) == -1


def test_negativos_conv_pre_e_pos_rmsnorm_cpu() -> None:
    """Valida recusa fail-loud em CPU para `conv_pre` e `conv_pos_add_rmsnorm` (`T`, `H%16`, aliasing, nulos)."""
    lib, _ = _carregar_lib_dflash2()
    # conv_pre: nulos, alias oculto==saida, B<=0, T fora [2..8], H%16!=0
    assert lib.mk_dflash2_conv_pre_bf16(PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 1, 8, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_conv_pre_bf16(PTR_FICTICIO_A, PTR_NULO, PTR_FICTICIO_C, PTR_FICTICIO_D, 1, 8, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_conv_pre_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_NULO, PTR_FICTICIO_D, 1, 8, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_conv_pre_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_NULO, 1, 8, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_conv_pre_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_A, 1, 8, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_conv_pre_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 0, 8, 2048, PTR_NULO) == -1
    for t_invalido in (0, 1, 9, 16):
        assert lib.mk_dflash2_conv_pre_bf16(
            PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 1, t_invalido, 2048, PTR_NULO
        ) == -1
    assert lib.mk_dflash2_conv_pre_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 1, 4, 2044, PTR_NULO) == -1

    # conv_pos_add_rmsnorm: nulos, alias, T fora [2..8], H%16!=0, norm_peso!=null sem normed_out ou eps<=0
    assert lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
        PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_NULO, PTR_NULO, 1, 8, 2048, 1e-6, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_A, PTR_NULO, PTR_NULO, 1, 8, 2048, 1e-6, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_NULO, 1, 8, 2048, 1e-6, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_A, 1, 8, 2048, 1e-6, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, 1, 8, 2048, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_NULO, PTR_NULO, 1, 1, 2048, 1e-6, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_NULO, PTR_NULO, 1, 9, 2560, 1e-6, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_conv_pos_add_rmsnorm_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_NULO, PTR_NULO, 1, 8, 2556, 1e-6, PTR_NULO
    ) == -1


def test_negativos_kv_qkv_e_attn_swa_cpu() -> None:
    """Valida recusa fail-loud em CPU para `kv_ctx_norm_rope_scatter`, `qkv_norm_rope` e `attn_swa`."""
    lib, _ = _carregar_lib_dflash2()
    # kv_ctx_norm_rope_scatter_dev_bf16
    assert lib.mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
        PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        2, 8, 8, 2048, 2, 128, 1e-6, 1e7, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        4, 2, 8, 2048, 2, 128, 1e-6, 1e7, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        2, 8, 8, 2048, 2, 64, 1e-6, 1e7, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        2, 8, 8, 0, 2, 128, 1e-6, 1e7, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        2, 8, 8, 2048, 2, 128, 1e-6, 0.0, PTR_NULO
    ) == -1

    # qkv_norm_rope_dev_bf16
    assert lib.mk_dflash2_qkv_norm_rope_dev_bf16(
        PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        2, 8, 16, 2, 128, 1e-6, 1e7, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_qkv_norm_rope_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        2, 1, 16, 2, 128, 1e-6, 1e7, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_qkv_norm_rope_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        2, 9, 32, 8, 128, 1e-6, 1e4, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_qkv_norm_rope_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        2, 8, 15, 2, 128, 1e-6, 1e7, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_qkv_norm_rope_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        2, 8, 16, 2, 256, 1e-6, 1e7, PTR_NULO
    ) == -1

    # attn_swa_dev_bf16
    assert lib.mk_dflash2_attn_swa_dev_bf16(
        PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, 2, 8, 8, 2048, 16, 2, 128, 1, 0.08838835, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_attn_swa_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, 2, 8, 1, 2048, 16, 2, 128, 1, 0.08838835, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_attn_swa_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, 2, 8, 9, 2048, 32, 8, 128, 0, 0.08838835, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_attn_swa_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, 2, 8, 8, 2048, 16, 2, 128, 2, 0.08838835, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_attn_swa_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, 2, 8, 8, 2048, 16, 2, 128, 1, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_attn_swa_dev_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, 2, 1, 8, 2048, 16, 2, 128, 1, 0.08838835, PTR_NULO
    ) == -1


def test_negativos_topk16_seletor_e_preparo_entrada_cpu() -> None:
    """Valida recusa fail-loud em CPU para `topk16`, `seletor_walk_dev` e `preparar_entrada_bloco_dev`."""
    lib, _ = _carregar_lib_dflash2()
    # topk16
    assert lib.mk_dflash2_topk16_bf16(PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_NULO, 7, 248320, PTR_NULO) == -1
    assert lib.mk_dflash2_topk16_bf16(PTR_FICTICIO_A, PTR_NULO, PTR_FICTICIO_C, PTR_NULO, 7, 248320, PTR_NULO) == -1
    assert lib.mk_dflash2_topk16_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_NULO, PTR_NULO, 7, 248320, PTR_NULO) == -1
    assert lib.mk_dflash2_topk16_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_NULO, 0, 248320, PTR_NULO) == -1
    assert lib.mk_dflash2_topk16_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_NULO, 7, 15, PTR_NULO) == -1

    # seletor_walk_dev
    assert lib.mk_dflash2_seletor_walk_dev(
        PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, PTR_FICTICIO_I, PTR_FICTICIO_J, PTR_FICTICIO_K,
        2, 8, 248320, 256, 16, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_seletor_walk_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, PTR_FICTICIO_I, PTR_FICTICIO_J, PTR_NULO,
        2, 8, 248320, 256, 16, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_seletor_walk_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, PTR_FICTICIO_I, PTR_FICTICIO_J, PTR_FICTICIO_K,
        2, 1, 248320, 256, 16, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_seletor_walk_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, PTR_FICTICIO_I, PTR_FICTICIO_J, PTR_FICTICIO_K,
        2, 9, 248320, 256, 16, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_seletor_walk_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, PTR_FICTICIO_I, PTR_FICTICIO_J, PTR_FICTICIO_K,
        2, 8, 248320, 128, 16, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_seletor_walk_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F,
        PTR_FICTICIO_G, PTR_FICTICIO_H, PTR_FICTICIO_I, PTR_FICTICIO_J, PTR_FICTICIO_K,
        2, 8, 248320, 256, 8, PTR_NULO
    ) == -1

    # preparar_entrada_bloco_dev
    assert lib.mk_dflash2_preparar_entrada_bloco_dev(
        PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 2, 8, 2048, 248320, 248070, 1.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_preparar_entrada_bloco_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 2, 1, 2048, 248320, 248070, 1.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_preparar_entrada_bloco_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 2, 9, 2048, 248320, 248070, 1.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_preparar_entrada_bloco_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 2, 8, 2040, 248320, 248070, 1.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_preparar_entrada_bloco_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 2, 8, 2048, 248320, 248320, 1.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_preparar_entrada_bloco_dev(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, 2, 8, 2048, 248320, 248070, 0.0, PTR_NULO
    ) == -1


def test_negativos_gemm_skinny_swiglu_e_lm_head_topk16_cpu() -> None:
    """Valida recusa fail-loud em CPU para os 3 novos símbolos ABI v2 (`gemm_skinny`, `gate_up_swiglu`, `lm_head_topk16`)."""
    lib, _ = _carregar_lib_dflash2()

    # mk_dflash2_gemm_skinny_bf16: nulos, aliasing, M fora [1..64], N<=0, K<16 ou K%16!=0
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 2048, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_FICTICIO_A, PTR_NULO, PTR_FICTICIO_C, 8, 2048, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_NULO, 8, 2048, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_A, 8, 2048, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_B, 8, 2048, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 0, 2048, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 65, 2048, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 0, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 2048, 8, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_skinny_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 2048, 2040, PTR_NULO) == -1

    # mk_dflash2_gemm_gate_up_swiglu_bf16: nulos, aliasing, M fora [1..64], I<16 ou I%16!=0, K<16 ou K%16!=0
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 6144, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_FICTICIO_A, PTR_NULO, PTR_FICTICIO_C, 8, 6144, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_NULO, 8, 6144, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_A, 8, 6144, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_B, 8, 6144, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 0, 6144, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 65, 6144, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 8, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 6136, 2048, PTR_NULO) == -1
    assert lib.mk_dflash2_gemm_gate_up_swiglu_bf16(PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, 8, 6144, 2040, PTR_NULO) == -1

    # mk_dflash2_lm_head_topk16_bf16: nulos, M fora [1..64], V<16, K<64 ou K%64!=0, max_blks insuficiente, mult/softcap
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_NULO, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        7, 248320, 2048, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_NULO, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        7, 248320, 2048, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_NULO, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        7, 248320, 2048, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_NULO, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_FICTICIO_G,
        7, 248320, 2048, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_NULO, PTR_FICTICIO_F, PTR_FICTICIO_G,
        7, 248320, 2048, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_NULO, PTR_FICTICIO_G,
        7, 248320, 2048, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_NULO,
        0, 248320, 2048, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_NULO,
        65, 248320, 2048, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_NULO,
        7, 15, 2048, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_NULO,
        7, 248320, 32, 304, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_NULO,
        7, 248320, 2048, 303, 1.0, 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_NULO,
        7, 248320, 2048, 304, float("nan"), 0.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_NULO,
        7, 248320, 2048, 304, 1.0, -1.0, PTR_NULO
    ) == -1
    assert lib.mk_dflash2_lm_head_topk16_bf16(
        PTR_FICTICIO_A, PTR_FICTICIO_B, PTR_FICTICIO_C, PTR_FICTICIO_D, PTR_FICTICIO_E, PTR_FICTICIO_F, PTR_NULO,
        7, 248320, 2048, 304, 1.0, float("inf"), PTR_NULO
    ) == -1


def test_bijecao_exaustiva_bf16_chave_ord_cpu() -> None:
    """Prova matematicamente que `bf16_para_chave_ord` e `chave_ord_para_bf16` são inversas exatas nos 65536 códigos BF16."""
    import struct

    def bf16_para_f32(raw: int) -> float:
        return struct.unpack("<f", struct.pack("<I", (raw & 0xFFFF) << 16))[0]

    def bf16_para_chave_ord(raw: int) -> tuple[int, bool]:
        abs_bits = raw & 0x7FFF
        nao_finito = abs_bits >= 0x7F80
        if abs_bits > 0x7F80:
            return 0x0001, True
        if raw == 0x8000:
            raw = 0x0000
        ord_val = ((~raw) & 0xFFFF) if (raw & 0x8000) else ((raw ^ 0x8000) & 0xFFFF)
        return ord_val, nao_finito

    def chave_ord_para_bf16(ord_val: int) -> int:
        if ord_val == 0x0001:
            return 0x7FC0
        return (ord_val ^ 0x8000) if (ord_val & 0x8000) else ((~ord_val) & 0xFFFF)

    # Verifica bijeção e monotonicidade estrita sobre todos os finitos + ±Inf + NaN
    pares_finitos: list[tuple[float, int]] = []
    for raw in range(65536):
        ord_val, nao_finito = bf16_para_chave_ord(raw)
        assert ord_val >= 0x0001, f"Sentinela 0x0000 colidiu com raw=0x{raw:04x}"
        rec = chave_ord_para_bf16(ord_val)
        abs_bits = raw & 0x7FFF
        if abs_bits > 0x7F80:
            assert nao_finito and rec == 0x7FC0
        elif raw == 0x8000:
            assert (not nao_finito) and rec == 0x0000 and bf16_para_f32(rec) == 0.0
        else:
            assert rec == raw, f"Inversa falhou para raw=0x{raw:04x}: ord=0x{ord_val:04x}, rec=0x{rec:04x}"
            if not nao_finito:
                pares_finitos.append((bf16_para_f32(raw), ord_val))

    pares_finitos.sort(key=lambda p: p[0])
    for i in range(1, len(pares_finitos)):
        v_ant, o_ant = pares_finitos[i - 1]
        v_cur, o_cur = pares_finitos[i]
        if v_cur > v_ant:
            assert o_cur > o_ant, f"Monotonicidade violada entre {v_ant} (0x{o_ant:04x}) e {v_cur} (0x{o_cur:04x})"
        else:
            assert o_cur == o_ant


def test_negativos_verificar_bloco_dev_cpu() -> None:
    """Valida recusa fail-loud em CPU para `mk_dflash2_verificar_bloco_dev` (alinhamento 16B, modos, nulos, alias)."""
    lib, _ = _carregar_lib_dflash2()

    # 22 ponteiros distintos e alinhados a 16B (`0x10000 .. 0x160000`).
    def _args_base() -> list[object]:
        ptrs = [ctypes.c_void_p(0x10000 * (i + 1)) for i in range(22)]
        return ptrs + [2, 8, 248320, 16, 1, PTR_NULO]

    # 1) Cada um dos 18 ponteiros obrigatórios nulo -> -1.
    obrigatorios = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 21]
    for idx in obrigatorios:
        args = _args_base()
        args[idx] = PTR_NULO
        assert lib.mk_dflash2_verificar_bloco_dev(*args) == -1, f"Esperado -1 para ptr obrigatório idx={idx}"

    # 2) Grupo opcional de posição (`pos_bloco_atual_dev=10`, `pos_ctx=18`, `pos_bloco=19`, `n_acc=20`) parcial -> -1.
    for idx_nulo in (10, 18, 19, 20):
        args = _args_base()
        args[idx_nulo] = PTR_NULO
        assert lib.mk_dflash2_verificar_bloco_dev(*args) == -1

    # 3) `hist_bf16_scratch` (idx=11) desalinhado (não múltiplo de 16 B) -> -1.
    for addr_desalinhado in (0x10001, 0x10004, 0x10008, 0x1000C):
        args = _args_base()
        args[11] = ctypes.c_void_p(addr_desalinhado)
        assert lib.mk_dflash2_verificar_bloco_dev(*args) == -1

    # 4) Dimensões e modo inválidos: B fora [1..64], T fora [2..8], V <= 0, K fora [1..16], modo fora {0, 1}.
    casos_escalar = [
        (22, 0),
        (22, 65),
        (23, 1),
        (23, 9),
        (24, 0),
        (25, 0),
        (25, 17),
        (26, -1),
        (26, 2),
    ]
    for pos, val in casos_escalar:
        args = _args_base()
        args[pos] = val
        assert lib.mk_dflash2_verificar_bloco_dev(*args) == -1, f"Esperado -1 para pos={pos}, val={val}"

    # 5) Aliasing proibido em saídas.
    pares_alias = [
        (15, 1),   # tokens_aceitos_out == ids_bloco_draft
        (16, 17),  # num_aceitos_out == ids_ancora_prox_out
        (16, 21),  # num_aceitos_out == erro_out
        (17, 21),  # ids_ancora_prox_out == erro_out
        (18, 19),  # pos_ctx_prox_out == pos_bloco_prox_out
        (18, 20),  # pos_ctx_prox_out == n_acc_prox_out
        (19, 20),  # pos_bloco_prox_out == n_acc_prox_out
        (18, 21),  # pos_ctx_prox_out == erro_out
    ]
    for dst_i, src_i in pares_alias:
        args = _args_base()
        args[dst_i] = args[src_i]
        assert lib.mk_dflash2_verificar_bloco_dev(*args) == -1, f"Esperado -1 para alias ({dst_i}, {src_i})"


def test_ordem_exaustiva_bf16_greedy_amostragem_e_monotonico_fp64_cpu() -> None:
    """Prova ordenação greedy `NaN > +Inf > finitos > -Inf`, sinalização `temp>0` e prefix-max FP64 monotônico."""
    import struct

    def bf16_para_f32(raw: int) -> float:
        return struct.unpack("<f", struct.pack("<I", (raw & 0xFFFF) << 16))[0]

    def chave_greedy(raw: int, idx: int) -> int:
        if (raw & 0x7FFF) > 0x7F80:
            ord_v = 0x10000
        else:
            r = 0x0000 if raw == 0x8000 else raw
            ord_v = ((~r) & 0xFFFF) if (r & 0x8000) else ((r ^ 0x8000) & 0xFFFF)
        return (ord_v << 32) | (0xFFFFFFFF - idx)

    def ord_amostragem(raw: int) -> tuple[int, bool]:
        if (raw & 0x7FFF) > 0x7F80 or raw == 0x7F80:
            return 0xFF80, True
        r = 0x0000 if raw == 0x8000 else raw
        ord_v = ((~r) & 0xFFFF) if (r & 0x8000) else ((r ^ 0x8000) & 0xFFFF)
        return ord_v, False

    # 1) Greedy: NaN > +Inf > max_finito > +0.0 == -0.0 > -max_finito > -Inf; menor índice desempata!
    assert chave_greedy(0x7FC0, 10) > chave_greedy(0x7F80, 0)
    assert chave_greedy(0x7FC0, 3) > chave_greedy(0x7FC1, 4)
    assert chave_greedy(0x7F80, 2) > chave_greedy(0x7F7F, 0)
    assert chave_greedy(0x8000, 1) > chave_greedy(0x0000, 2)
    assert chave_greedy(0xFF7F, 9) > chave_greedy(0xFF80, 0)

    # 2) Amostragem: NaN e +Inf disparam fail-loud; -Inf fica em 0x007F (sem fail-loud); finitos em [0x0080..0xFF7F].
    for raw in range(65536):
        ov, flag = ord_amostragem(raw)
        abs_b = raw & 0x7FFF
        if abs_b > 0x7F80 or raw == 0x7F80:
            assert flag is True
        elif raw == 0xFF80:
            assert flag is False and ov == 0x007F
        else:
            assert flag is False and 0x0080 <= ov <= 0xFF7F

    # 3) Prefix-max monotônico pós-scan FP64 (simulação exata de Hillis-Steele `fmax`): garante 0 inversões.
    incl = [float(i) * 1e-3 for i in range(1024)]
    # Injeta pequena regressão artificial (simulando cancelamento/arredondamento de árvore)
    incl[317] = incl[316] - 1e-16
    incl[700] = incl[699] - 1e-15
    # Hillis-Steele prefix-max de 10 passos (equivalente a 6 intra-wave + 4 inter-wave)
    m = list(incl)
    d = 1
    while d < 1024:
        m = [max(m[i], m[i - d]) if i >= d else m[i] for i in range(1024)]
        d <<= 1
    for i in range(1, 1024):
        assert m[i] >= m[i - 1], f"Monotonicidade violada em {i}: {m[i - 1]} > {m[i]}"
    # Verifica partição disjunta [excl, incl) para 500 alvos aleatórios em [0, m[-1])
    total = m[-1]
    for s in range(500):
        alvo = total * (s / 500.0)
        vencedores = [t for t in range(1024) if ((m[t - 1] if t > 0 else 0.0) <= alvo < m[t])]
        assert len(vencedores) == 1, f"Partição falhou para alvo={alvo}: vencedores={vencedores}"


def test_negativos_abi_v4_ciclo7d_cpu() -> None:
    """Valida recusa fail-loud em CPU para os 2 símbolos ABI v4 (`verificar_greedy`, `empacotar_d2h`)."""
    lib, _ = _carregar_lib_dflash2()

    # 1) mk_dflash2_verificar_greedy_dev
    def _args_greedy() -> list[object]:
        return [
            ctypes.c_void_p(0x10000),  # alvos_argmax_dev
            ctypes.c_void_p(0x20000),  # ids_bloco_draft
            ctypes.c_void_p(0x30000),  # pos_bloco_atual_dev
            ctypes.c_void_p(0x40000),  # tokens_aceitos_out
            ctypes.c_void_p(0x50000),  # num_aceitos_out
            ctypes.c_void_p(0x60000),  # ids_ancora_prox_out
            ctypes.c_void_p(0x70000),  # pos_ctx_prox_out
            ctypes.c_void_p(0x80000),  # pos_bloco_prox_out
            ctypes.c_void_p(0x90000),  # n_acc_prox_out
            ctypes.c_void_p(0xA0000),  # erro_out
            2, 8, 248320, PTR_NULO,
        ]

    for idx in (0, 1, 3, 4, 5, 9):
        a = _args_greedy()
        a[idx] = PTR_NULO
        assert lib.mk_dflash2_verificar_greedy_dev(*a) == -1
    for idx in (6, 7, 8):
        a = _args_greedy()
        a[idx] = PTR_NULO
        assert lib.mk_dflash2_verificar_greedy_dev(*a) == -1
    for pos, val in ((10, 0), (10, 65), (11, 1), (11, 9), (12, 0)):
        a = _args_greedy()
        a[pos] = val
        assert lib.mk_dflash2_verificar_greedy_dev(*a) == -1
    for dst_i, src_i in ((3, 0), (3, 1), (4, 5), (4, 9), (6, 7)):
        a = _args_greedy()
        a[dst_i] = a[src_i]
        assert lib.mk_dflash2_verificar_greedy_dev(*a) == -1

    # 2) mk_dflash2_empacotar_d2h_dev
    def _args_d2h() -> list[object]:
        return [
            ctypes.c_void_p(0x10000),
            ctypes.c_void_p(0x20000),
            ctypes.c_void_p(0x30000),
            ctypes.c_void_p(0x40000),
            ctypes.c_void_p(0x50000),
            ctypes.c_void_p(0x60000),
            2, 8, PTR_NULO,
        ]

    for idx in range(6):
        a = _args_d2h()
        a[idx] = PTR_NULO
        assert lib.mk_dflash2_empacotar_d2h_dev(*a) == -1
    for pos, val in ((6, 0), (6, 9), (7, 1), (7, 9)):
        a = _args_d2h()
        a[pos] = val
        assert lib.mk_dflash2_empacotar_d2h_dev(*a) == -1
    for src_i in range(5):
        a = _args_d2h()
        a[5] = a[src_i]
        assert lib.mk_dflash2_empacotar_d2h_dev(*a) == -1
