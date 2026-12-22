"""Testes CPU da frente T5b-Qwen4 (ABI v17, 57 exports `mk_q4_*`):
- T5b-Qwen4 (vencedor comprovado em silício: −2,7% a −5,2% em ms/p em B=1 e B=4, sem regressão em B=2/8):
  `mk_q4_gemm_skinny_duplo_bf16` (QSA `qkv+idx`, PLE `key+val`) + redirecionamento `draft::mtp.fc_*`
  eliminando 100% do rocBLAS `Cijk` no Mega-Grafo B=1;
- Contrato ABI v17 (56 `extern "C" int` + `mk_q4_decode_abi_versao` = 57 exports `mk_q4_*`, consolidando
  `T5b` + `T6-Qwen4`), flag opt-out fail-loud (`QWEN4_GEMM_DUPLO_ZERO_ROCBLAS`) e ausência de código morto
  dos sub-itens reprovados em silício (`T4-Qwen4` e `T5a-Qwen4`) em `kernels/gfx942/qwen4_decode.hip`.

@package tests.test_b1_t4t5_qwen4_mi300
@llmdoc 100% CPU (sem GPU/HIP live); cobre contrato ABI v17 (57 exports `mk_q4_*`), particionamento do GEMM skinny
        duplo, zero `F.linear`/rocBLAS no Mega-Grafo B=1, despacho B=1/B=2/B=8 e opt-out por flag.
"""

from __future__ import annotations

import ctypes
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from redline.engine.qwen4_engine import (
    CAMADAS_GDN_QWEN4,
    CAMADAS_QSA_QWEN4,
    GDN_CONV_C_QWEN4,
    GDN_QKVZBA_QWEN4,
    GDN_Z_DIM_QWEN4,
    HC_LARGURA_QWEN4,
    HC_RAMOS,
    NUM_CAMADAS_QWEN4,
    OCULTO_QWEN4,
    QSA_QKV_QWEN4,
    QWEN4_DECODE_ABI_VERSAO,
    MotorQwen4MI300,
    _carregar_lib_qwen4_decode,
    _interpretar_flag_bool_qwen4,
)

RAIZ_REPO = Path(__file__).resolve().parents[1]
CAMINHO_HIP_DECODE = RAIZ_REPO / "kernels" / "gfx942" / "qwen4_decode.hip"

EXPORTS_NOVOS_V17 = ("mk_q4_gemm_skinny_duplo_bf16",)

SIMBOLOS_PODADOS_T4_T5A = (
    "mk_q4_gdn_passo_splitdv_sem_norm_bf16",
    "mk_q4_gdn_rmsnorm_gate_out_proj_hc_injetar_bf16",
    "mk_q4_out_proj_hc_injetar_256_bf16",
    "kernel_q4_out_proj_hc_injetar_mfma_sk16_k1024_n8_bf16",
    "kernel_q4_gdn_rmsnorm_gate_out_proj_hc_injetar",
)


class _FnStub:
    """Stub leve de função C para capturar `argtypes`, `restype` e chamadas."""

    def __init__(self, retorno: int = 0) -> None:
        self.argtypes: list[Any] | None = None
        self.restype: Any = None
        self.retorno = retorno
        self.chamadas: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> int:
        self.chamadas.append(args)
        return self.retorno


def _extrair_assinaturas_c_hip(codigo_puro: str) -> dict[str, list[Any]]:
    """Extrai `{simbolo: [tipos_ctypes]}` de todos os `extern "C" int mk_q4_*` do `.hip`."""
    padrao = re.compile(r'extern\s+"C"\s+int\s+(mk_q4_[a-zA-Z0-9_]+)\s*\(([^)]*)\)', re.MULTILINE)
    resultado: dict[str, list[Any]] = {}
    for match in padrao.finditer(codigo_puro):
        nome = match.group(1)
        params_txt = match.group(2).strip()
        tipos: list[Any] = []
        if params_txt:
            for p_raw in params_txt.split(","):
                p = " ".join(p_raw.strip().split())
                if ("void*" in p or "void *" in p) and not p.startswith("const "):
                    tipos.append(ctypes.c_void_p)
                elif "*" in p:
                    tipos.append(ctypes.c_uint64)
                elif p.startswith("int32_t ") or p.startswith("int "):
                    tipos.append(ctypes.c_int32)
                else:
                    raise AssertionError(f"Unexpected C type in {nome}: {p!r}")
        resultado[nome] = tipos
    return resultado


def _remover_comentarios(codigo: str) -> str:
    """Remove comentários `/* ... */` e `// ...` do código HIP."""
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", codigo, flags=re.S))


def _criar_lib_stub_v17(codigo_puro: str, abi: int = 17) -> SimpleNamespace:
    """Cria stub completo de `qwen4_decode_aux.so` ABI v17 ancorado diretamente no `.hip`."""
    ns = SimpleNamespace(mk_q4_decode_abi_versao=_FnStub(retorno=abi))
    for nome in _extrair_assinaturas_c_hip(codigo_puro):
        setattr(ns, nome, _FnStub(retorno=0))
    return ns


# =================================================================================================
# 1. Contrato ABI v17 (57 exports `mk_q4_*`) e invariantes estruturais no `.hip`
# =================================================================================================


def test_contrato_abi_v17_e_ancoragem_hip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida ABI v17 (56 `extern "C" int` + `abi_versao` = 57 `mk_q4_*`), ctypes 1:1, 0 `ds_bpermute`
    na seção 12 e ausência completa de símbolos/kernels podados de T4 e T5a."""
    assert QWEN4_DECODE_ABI_VERSAO == 17
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    codigo_puro = _remover_comentarios(codigo)

    assert "constexpr uint32_t kQwen4DecodeAbiVersao = 17u;" in codigo_puro
    for proibido in ("REDLINE_EXP_", "aiter", "vllm", "ATOM_", "-ffast-math", "#if MK_"):
        assert proibido not in codigo_puro

    for podado in SIMBOLOS_PODADOS_T4_T5A:
        assert podado not in codigo_puro, f"Pruned symbol still present in the .hip: {podado}"

    assinaturas_hip = _extrair_assinaturas_c_hip(codigo_puro)
    assert len(assinaturas_hip) == 58
    for nome_novo in EXPORTS_NOVOS_V17:
        assert nome_novo in assinaturas_hip

    # Seção 12 (T5b `gemm_skinny_duplo`) livre de `ds_bpermute` / `bpermute`.
    idx_sec12 = codigo.index("// 12. T5b QWEN4:")
    sec12_puro = _remover_comentarios(codigo[idx_sec12:])
    assert "ds_bpermute" not in sec12_puro
    assert "bpermute" not in sec12_puro

    # Confirma remoção do ramo `fundir_norm_gate == 2` em `mk_q4_gdn_passo_fundido_replay_bf16`.
    ini_rep = codigo_puro.index('extern "C" int mk_q4_gdn_passo_fundido_replay_bf16(')
    fim_rep = codigo_puro.index('extern "C" int mk_q4_gdn_commit_replay_slots(', ini_rep)
    corpo_rep = codigo_puro[ini_rep:fim_rep]
    assert "fundir_norm_gate == 2" not in corpo_rep
    assert "if (fundir_norm_gate != 0)" in corpo_rep
    assert "if (err1 != hipSuccess) return int(err1);" in corpo_rep

    # Carregamento ctypes: rejeita ABI v16, aceita ABI v17 e confere argtypes 1:1 com o `.hip`.
    so_falso = tmp_path / "qwen4_decode.so"
    so_falso.write_bytes(b"ELF-mock-v17")
    logs: list[str] = []

    stub_v16 = _criar_lib_stub_v17(codigo_puro, abi=16)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: stub_v16)
    lib_rej, arq_rej = _carregar_lib_qwen4_decode(tmp_path, logs.append)
    assert lib_rej is None and arq_rej is None
    assert any("ABI=16 (esperada=17)" in m for m in logs)

    stub_v17 = _criar_lib_stub_v17(codigo_puro, abi=17)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: stub_v17)
    lib_ok, arq_ok = _carregar_lib_qwen4_decode(tmp_path, logs.append)
    assert lib_ok is stub_v17
    assert arq_ok == so_falso.resolve()

    for nome, tipos_hip in assinaturas_hip.items():
        fn = getattr(stub_v17, nome)
        assert fn.argtypes == tipos_hip, f"ctypes mismatch in {nome}: {fn.argtypes} != {tipos_hip}"
        assert fn.restype is ctypes.c_int32


# =================================================================================================
# 2. Flag opt-out fail-loud e particionamento/despacho de T5b (`gemm_skinny_duplo`)
# =================================================================================================


def test_flag_t5b_padrao_true_e_fail_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida que `QWEN4_GEMM_DUPLO_ZERO_ROCBLAS` tem padrão True, aceita 0/1 e falha alto em valor inválido."""
    nome = "QWEN4_GEMM_DUPLO_ZERO_ROCBLAS"
    monkeypatch.delenv(nome, raising=False)
    assert _interpretar_flag_bool_qwen4(nome, padrao=True) is True
    monkeypatch.setenv(nome, "0")
    assert _interpretar_flag_bool_qwen4(nome, padrao=True) is False
    monkeypatch.setenv(nome, "1")
    assert _interpretar_flag_bool_qwen4(nome, padrao=True) is True
    monkeypatch.setenv(nome, "valor_invalido")
    with pytest.raises(ValueError, match=nome):
        _interpretar_flag_bool_qwen4(nome, padrao=True)


def test_gemm_skinny_duplo_particionamento_e_despacho() -> None:
    """Valida particionamento de blocos `bid >= blks1` do `gemm_skinny_duplo` para QSA (`9216+640`) e
    PLE (`8192+2048`) e o despacho/opt-out de `_executar_gemm_skinny_duplo_bf16`."""
    for n1, n2, bloco in ((9216, 640, 16), (8192, 2048, 16), (9216, 640, 32), (8192, 2048, 32), (513, 1281, 8)):
        blks1 = (n1 + bloco - 1) // bloco
        blks2 = (n2 + bloco - 1) // bloco
        vistos1: set[int] = set()
        vistos2: set[int] = set()
        for bid in range(blks1 + blks2):
            eh_seg = bid >= blks1
            base = (bid - blks1 if eh_seg else bid) * bloco
            n_alvo = n2 if eh_seg else n1
            for off in range(bloco):
                if base + off < n_alvo:
                    (vistos2 if eh_seg else vistos1).add(base + off)
        assert vistos1 == set(range(n1))
        assert vistos2 == set(range(n2))

    codigo_puro = _remover_comentarios(CAMINHO_HIP_DECODE.read_text(encoding="utf-8"))
    stub = _criar_lib_stub_v17(codigo_puro, abi=17)

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor._lib_dec = stub
    motor._usar_gemm_skinny = True
    motor._usar_gemm_duplo_zero_rocblas = True

    a = torch.randn((4, 128), dtype=torch.bfloat16)
    w1 = torch.randn((64, 128), dtype=torch.bfloat16)
    w2 = torch.randn((32, 128), dtype=torch.bfloat16)
    b1 = torch.empty((8, 64), dtype=torch.bfloat16)
    b2 = torch.empty((8, 32), dtype=torch.bfloat16)

    c1, c2 = motor._executar_gemm_skinny_duplo_bf16(a, w1, w2, b1, b2, 55, "QSA qkv+idx")
    assert c1.shape == (4, 64) and c2.shape == (4, 32)
    assert len(stub.mk_q4_gemm_skinny_duplo_bf16.chamadas) == 1
    assert len(stub.mk_q4_gemm_skinny_bf16.chamadas) == 0

    # Com opt-out OFF (`fallback_skinny=True`), volta a 2 chamadas `mk_q4_gemm_skinny_bf16`.
    motor._usar_gemm_duplo_zero_rocblas = False
    motor._executar_gemm_skinny_duplo_bf16(a, w1, w2, b1, b2, 55, "QSA qkv+idx", fallback_skinny=True)
    assert len(stub.mk_q4_gemm_skinny_duplo_bf16.chamadas) == 1
    assert len(stub.mk_q4_gemm_skinny_bf16.chamadas) == 2

    # Com opt-out OFF (`fallback_skinny=False`, caso PLE), executa `F.linear` exato.
    r1, r2 = motor._executar_gemm_skinny_duplo_bf16(a, w1, w2, b1, b2, 55, "PLE key+val", fallback_skinny=False)
    assert torch.equal(r1, torch.nn.functional.linear(a, w1))
    assert torch.equal(r2, torch.nn.functional.linear(a, w2))


# =================================================================================================
# 3. Zero rocBLAS (`F.linear` / `torch.mm`) no caminho completo Mega-Grafo B=1 e lote B=2/B=8
# =================================================================================================


def _montar_motor_mock_b1_t5b(
    *,
    usar_replay: bool = True,
    usar_t5b: bool = True,
) -> tuple[MotorQwen4MI300, SimpleNamespace, SimpleNamespace]:
    """Constrói um `MotorQwen4MI300` leve na CPU com buffers estáticos reais (alinhados a 16 B) e stubs HIP."""
    codigo_puro = _remover_comentarios(CAMINHO_HIP_DECODE.read_text(encoding="utf-8"))
    stub_dec = _criar_lib_stub_v17(codigo_puro, abi=17)
    stub_hip = SimpleNamespace(mk_ple_hash_gather_dequant_bf16_q4=_FnStub(retorno=0))

    # Wrapper leve sobre `torch` para injetar `cuda.current_stream()` e capturar qualquer `F.linear`/`mm`.
    f_proxy = SimpleNamespace(linear=torch.nn.functional.linear)
    torch_proxy = SimpleNamespace(
        bfloat16=torch.bfloat16,
        int32=torch.int32,
        int64=torch.int64,
        float32=torch.float32,
        cuda=SimpleNamespace(current_stream=lambda: SimpleNamespace(cuda_stream=1234)),
        nn=SimpleNamespace(functional=f_proxy),
        mm=torch.mm,
    )

    n_gdn = len(CAMADAS_GDN_QWEN4)
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch_proxy
    motor._lib_dec = stub_dec
    motor._lib_hip = stub_hip
    motor.vagas = 4
    motor._gdn_replay_n_vagas = 5
    motor._gdn_replay_t_cap = 8
    motor._usar_gdn_replay = usar_replay
    motor._usar_gemm_duplo_zero_rocblas = usar_t5b
    motor._usar_gemm_skinny = True
    motor._usar_out_proj_sk2 = True
    motor._usar_gdn_fundir_norm_gate = True
    motor._gdn_fundir_min_b = 8
    motor._g_stride_qsa = 512
    motor._pag_stride_lote = 16

    # Buffers B=1 (dimensões exatas compatíveis com `OCULTO_QWEN4`, `HC_LARGURA_QWEN4`, `QSA_QKV_QWEN4`, etc.).
    motor._buf_ids_target_gpu = torch.zeros((8,), dtype=torch.int64)
    motor._buf_x_target_final = torch.zeros((8, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_ids_ple_ext_gpu = torch.zeros((10,), dtype=torch.int64)
    motor._buf_ple_emb = torch.zeros((32, OCULTO_QWEN4), dtype=torch.bfloat16)
    motor._buf_ple_key = torch.zeros((32, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_ple_val = torch.zeros((32, OCULTO_QWEN4), dtype=torch.bfloat16)
    motor._buf_ple_gated = torch.zeros((32, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_ent_ple_conv = torch.zeros((HC_LARGURA_QWEN4, 17), dtype=torch.bfloat16)
    motor._buf_ple_conv_ptrs_b1_gpu = torch.zeros((1,), dtype=torch.int64)
    motor._buf_qkvzba_gdn_all = torch.zeros((n_gdn, 8, GDN_QKVZBA_QWEN4), dtype=torch.bfloat16)
    motor._buf_gdn_conv_out = torch.zeros((32, GDN_CONV_C_QWEN4), dtype=torch.bfloat16)
    motor._buf_gdn_gated = torch.zeros((32, GDN_Z_DIM_QWEN4), dtype=torch.bfloat16)
    motor._buf_gdn_conv_ptrs_b1_gpu = torch.zeros((n_gdn, 1), dtype=torch.int64)
    motor._buf_gdn_s_ptrs_b1_gpu = torch.zeros((n_gdn, 1), dtype=torch.int64)
    motor._buf_slot_id_b1_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._dev_gdn_replay_n = torch.zeros((5,), dtype=torch.int32)
    motor._dev_gdn_buf_idx = torch.zeros((5,), dtype=torch.int32)
    motor._gdn_replay_buf_all = torch.zeros((n_gdn, 1, 16), dtype=torch.float32)
    motor._s_snaps_gdn = torch.zeros((n_gdn, 8, 1), dtype=torch.float32)

    motor._buf_qsa_qkv = torch.zeros((32, QSA_QKV_QWEN4), dtype=torch.bfloat16)
    motor._buf_qsa_idx_qk = torch.zeros((32, 640), dtype=torch.bfloat16)
    motor._buf_qsa_q_rope = torch.zeros((32, 16, 256), dtype=torch.bfloat16)
    motor._buf_qsa_iq_rope = torch.zeros((32, 4, 128), dtype=torch.bfloat16)
    motor._buf_qsa_tmp_o = torch.zeros((32, 16, 16, 256), dtype=torch.float32)
    motor._buf_qsa_tmp_ml = torch.zeros((32, 16, 16, 2), dtype=torch.float32)
    motor._buf_qsa_gated = torch.zeros((32, 4096), dtype=torch.bfloat16)
    motor._buf_qsa_top_g = torch.zeros((32, 512), dtype=torch.int64)
    motor._buf_qsa_scores = torch.zeros((32, 512), dtype=torch.float32)
    motor._buf_paginas_gpu = torch.zeros((16,), dtype=torch.int64)
    motor._buf_pos_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_mrope_delta_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_alvos_i32_gpu = torch.zeros((32,), dtype=torch.int32)

    motor._buf_draft_en = torch.zeros((4, OCULTO_QWEN4), dtype=torch.bfloat16)
    motor._buf_draft_hn = torch.zeros((4, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_draft_efc = torch.zeros((4, OCULTO_QWEN4), dtype=torch.bfloat16)
    motor._buf_draft_hfc = torch.zeros((4 * HC_RAMOS, OCULTO_QWEN4), dtype=torch.bfloat16)
    motor._buf_draft_xd = torch.zeros((4, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_moe_dec = {"parcial_rotas": torch.zeros((256, OCULTO_QWEN4), dtype=torch.float32)}

    # Buffers lote para B=2 / B=8.
    motor._buf_ids_target_lote_gpu = torch.zeros((32,), dtype=torch.int64)
    motor._buf_x_target_lote_final = torch.zeros((32, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_mixed_final_lote = torch.zeros((32, OCULTO_QWEN4), dtype=torch.bfloat16)
    motor._buf_qkvzba_gdn_lote_all = torch.zeros((n_gdn, 32, GDN_QKVZBA_QWEN4), dtype=torch.bfloat16)
    motor._buf_gdn_conv_ptrs_lote_gpu = torch.zeros((n_gdn, 8), dtype=torch.int64)
    motor._buf_gdn_s_ptrs_lote_gpu = torch.zeros((n_gdn, 8), dtype=torch.int64)
    motor._buf_slot_ids_lote_gpu = torch.zeros((8,), dtype=torch.int32)
    motor._s_snaps_gdn_lote = torch.zeros((n_gdn, 8, 4, 1), dtype=torch.float32)
    motor._buf_pos_lote_gpu = torch.zeros((8,), dtype=torch.int32)
    motor._buf_mrope_delta_lote_gpu = torch.zeros((8,), dtype=torch.int32)
    motor._buf_paginas_lote_gpu = torch.zeros((8, 16), dtype=torch.int64)
    motor._buf_ids_ple_ext_lote_gpu = torch.zeros((8, 6), dtype=torch.int64)
    motor._buf_ent_ple_conv_lote = torch.zeros((8, HC_LARGURA_QWEN4, 13), dtype=torch.bfloat16)
    motor._buf_ple_conv_ptrs_lote_gpu = torch.zeros((8,), dtype=torch.int64)

    motor.tabela_ple_gpu = torch.zeros((16,), dtype=torch.uint8)
    motor._lut_ple_bf16 = torch.zeros((256,), dtype=torch.bfloat16)
    motor._cos_cache = torch.zeros((64, 32), dtype=torch.bfloat16)
    motor._sin_cache = torch.zeros((64, 32), dtype=torch.bfloat16)

    # Tensores de peso compartilhados por formato para manter memória mínima na CPU (alinhados a 16 B).
    w_emb = torch.zeros((64, OCULTO_QWEN4), dtype=torch.bfloat16)
    w_ple_key = torch.zeros((HC_LARGURA_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16)
    w_ple_val = torch.zeros((OCULTO_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16)
    w_qsa_qkv = torch.zeros((QSA_QKV_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16)
    w_qsa_idx = torch.zeros((640, OCULTO_QWEN4), dtype=torch.bfloat16)
    w_gdn_in = torch.zeros((GDN_QKVZBA_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16)
    w_out = torch.zeros((OCULTO_QWEN4, 4096), dtype=torch.bfloat16)
    w_fc = torch.zeros((OCULTO_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16)
    w_dummy = torch.zeros((128,), dtype=torch.bfloat16)

    pesos: dict[str, Any] = {
        "model.embed_tokens.weight": w_emb,
        "model.hyper_connection_mixer.hc_norm.weight": w_dummy,
        "model.hyper_connection_mixer.input_mix_weight_down.weight": w_dummy,
        "model.hyper_connection_mixer.input_mix_weight_up.weight": w_dummy,
        "model.layers.1.ple.layer_multipliers": w_dummy,
        "model.layers.1.ple.ngram_heads_vocab_sizes": w_dummy,
        "model.layers.1.ple.ngram_heads_offsets": w_dummy,
        "model.layers.1.ple.key_proj.weight": w_ple_key,
        "model.layers.1.ple.value_proj.weight": w_ple_val,
        "model.layers.1.ple.norm_key.weight": w_dummy,
        "model.layers.1.ple.norm_query.weight": w_dummy,
        "model.layers.1.ple.norm_conv.weight": w_dummy,
        "model.layers.1.ple.conv1d.weight": w_dummy,
        "draft::mtp.pre_fc_norm_embedding.weight": w_dummy,
        "draft::mtp.pre_fc_norm_hidden.weight": w_dummy,
        "draft::mtp.fc_embedding.weight": w_fc,
        "draft::mtp.fc_hidden.weight": w_fc,
        "draft::model.layers.0.attn_hyper_connection.hc_norm.weight": w_dummy,
        "draft::model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": w_dummy,
        "draft::model.layers.0.attn_hyper_connection.input_mix_weight_up.weight": w_dummy,
        "draft::model.layers.0.attn_hyper_connection.block_inject_weight.weight": w_dummy,
        "draft::model.layers.0.mlp_hyper_connection.hc_norm.weight": w_dummy,
        "draft::model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": w_dummy,
        "draft::model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": w_dummy,
        "draft::model.layers.0.mlp_hyper_connection.block_inject_weight.weight": w_dummy,
        "draft::model.hyper_connection_mixer.hc_norm.weight": w_dummy,
        "draft::model.hyper_connection_mixer.input_mix_weight_down.weight": w_dummy,
        "draft::model.hyper_connection_mixer.input_mix_weight_up.weight": w_dummy,
    }
    estados: dict[str, Any] = {}
    qsa_prefixos = [f"model.layers.{c}.self_attn" for c in CAMADAS_QSA_QWEN4] + ["draft::model.layers.0.self_attn"]
    for pq in qsa_prefixos:
        pesos[f"{pq}.qkv_proj.weight"] = w_qsa_qkv
        pesos[f"{pq}.indexer.index_qk_proj.weight"] = w_qsa_idx
        pesos[f"{pq}.q_norm.weight"] = w_dummy
        pesos[f"{pq}.k_norm.weight"] = w_dummy
        pesos[f"{pq}.indexer.q_layernorm.weight"] = w_dummy
        pesos[f"{pq}.indexer.k_layernorm.weight"] = w_dummy
        pesos[f"{pq}.o_proj.weight"] = w_out
        for suf in ("k_cache", "v_cache", "raw_key_cache", "compressed_key_cache"):
            estados[f"{pq}.{suf}"] = w_dummy

    for c in range(NUM_CAMADAS_QWEN4):
        for suf in ("attn_hyper_connection", "mlp_hyper_connection"):
            pesos[f"model.layers.{c}.{suf}.hc_norm.weight"] = w_dummy
            pesos[f"model.layers.{c}.{suf}.input_mix_weight_down.weight"] = w_dummy
            pesos[f"model.layers.{c}.{suf}.input_mix_weight_up.weight"] = w_dummy
            pesos[f"model.layers.{c}.{suf}.block_inject_weight.weight"] = w_dummy
        if c not in CAMADAS_QSA_QWEN4:
            pg = f"model.layers.{c}.linear_attn"
            pesos[f"{pg}.in_proj_qkvzba.weight"] = w_gdn_in
            pesos[f"{pg}.conv1d.weight"] = w_dummy
            pesos[f"{pg}.A_log"] = w_dummy
            pesos[f"{pg}.dt_bias"] = w_dummy
            pesos[f"{pg}.norm.weight"] = w_dummy
            pesos[f"{pg}.out_proj.weight"] = w_out

    motor.pesos_gpu = pesos
    motor.estados_gpu = estados

    def _hc_stub(_x: Any, *_a: Any, mixed_out_buf: Any | None = None, **_kw: Any) -> tuple[Any, Any]:
        L_cur = int(_x.shape[0])
        mixed = mixed_out_buf[:L_cur] if mixed_out_buf is not None else torch.zeros((L_cur, OCULTO_QWEN4), dtype=torch.bfloat16)
        return mixed, torch.zeros((L_cur, HC_RAMOS), dtype=torch.bfloat16)

    motor._hc_misturar_decode_rapido = _hc_stub  # type: ignore[method-assign]
    motor._aplicar_moe_e_injetar_decode_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]
    motor._executar_lm_head_argmax_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]
    return motor, stub_dec, stub_hip


def test_megagrafo_b1_zero_rocblas_t5b_ativo() -> None:
    """Comprova ZERO chamadas `F.linear`/`torch.mm` (rocBLAS) em todo o caminho B=1 MTP3
    (`target L=4` + `draft_sync L=4` + `draft d2 L=1` + `draft d3 L=1`), conferindo todas as contagens T5b."""
    motor, stub_dec, _ = _montar_motor_mock_b1_t5b(usar_replay=True, usar_t5b=True)

    chamadas_rocblas: list[str] = []

    def _proibir_linear(*_a: Any, **_kw: Any) -> Any:
        chamadas_rocblas.append("F.linear")
        raise AssertionError("F.linear (rocBLAS) must not be called in the B=1 Mega-Graph with T5b active!")

    def _proibir_mm(*_a: Any, **_kw: Any) -> Any:
        chamadas_rocblas.append("torch.mm")
        raise AssertionError("torch.mm (rocBLAS) must not be called in the B=1 Mega-Graph with T5b active!")

    motor.torch.nn.functional.linear = _proibir_linear
    motor.torch.mm = _proibir_mm

    # 1. Target B=1 `L=4`: 1 PLE + 10 QSA + 30 GDN.
    motor._corpo_target_decode_rapido(0, 4, False, False)
    # 2. 3 passadas de draft MTP3: `draft_sync (L=4)`, `d2 (L=1)`, `d3 (L=1)`.
    motor._executar_camada_draft_decode_rapido(
        motor._buf_x_target_final[:4],
        torch.zeros((4,), dtype=torch.int64),
        pos_ptr_gpu=motor._buf_pos_gpu,
        L=4,
        eh_longo=False,
        stream=1234,
        mixed_todos=True,
    )
    for _ in range(2):
        motor._executar_camada_draft_decode_rapido(
            motor._buf_x_target_final[:1],
            torch.zeros((1,), dtype=torch.int32),
            pos_ptr_gpu=motor._buf_pos_gpu,
            L=1,
            eh_longo=False,
            stream=1234,
        )

    assert chamadas_rocblas == []

    # GDN replay (30× com `fundir_norm_gate == 0`) + `out_proj` 128 CTAs/L1 (30 GDN + 10 QSA + 3 draft = 43×).
    assert len(stub_dec.mk_q4_gdn_passo_fundido_replay_bf16.chamadas) == 30
    assert all(ch[16] == 0 for ch in stub_dec.mk_q4_gdn_passo_fundido_replay_bf16.chamadas)
    assert len(stub_dec.mk_q4_out_proj_hc_injetar_bf16.chamadas) == 43

    # T5b: 1 PLE (`key+val`) + 10 target QSA (`qkv+idx`) + 3 draft QSA (`qkv+idx`) = 14× `gemm_skinny_duplo`;
    #      30 GDN `in_proj` + 6 MTP (`3× fc_embedding + 3× fc_hidden`) = 36× `gemm_skinny_bf16`!
    assert len(stub_dec.mk_q4_gemm_skinny_duplo_bf16.chamadas) == 14
    assert len(stub_dec.mk_q4_gemm_skinny_bf16.chamadas) == 36


def test_t5b_sem_replay_e_lote_b2_b8() -> None:
    """Valida T5b em B=1 sem replay (`MK_QWEN4_GDN_REPLAY=0`), B=2 lote (`L=8`) e B=8 lote (`L=32`)."""
    # Caso 1: B=1 sem replay -> `mk_q4_gdn_passo_batched_bf16` + 40× `out_proj` 128 CTAs + 11× `gemm_skinny_duplo`.
    m1, stub1, _ = _montar_motor_mock_b1_t5b(usar_replay=False, usar_t5b=True)
    m1._corpo_target_decode_rapido(0, 4, False, False)
    assert len(stub1.mk_q4_gdn_passo_batched_bf16.chamadas) == 30
    assert len(stub1.mk_q4_out_proj_hc_injetar_bf16.chamadas) == 40
    assert len(stub1.mk_q4_gemm_skinny_duplo_bf16.chamadas) == 11  # 1 PLE + 10 QSA

    # Caso 2: B=2 lote (`L=8`) -> replay `fundir_norm_gate=0` + 40× `out_proj` 128 CTAs + 11× `gemm_skinny_duplo`.
    m2, stub2, _ = _montar_motor_mock_b1_t5b(usar_replay=True, usar_t5b=True)
    m2._corpo_target_lote_rapido(2, False, T=4)
    assert len(stub2.mk_q4_gdn_passo_fundido_replay_bf16.chamadas) == 30
    assert all(ch[16] == 0 for ch in stub2.mk_q4_gdn_passo_fundido_replay_bf16.chamadas)
    assert len(stub2.mk_q4_out_proj_hc_injetar_bf16.chamadas) == 40
    assert len(stub2.mk_q4_gemm_skinny_duplo_bf16.chamadas) == 11  # 1 PLE + 10 QSA

    # Caso 3: B=8 lote (`L=32`, `usar_gdn_fundido=True`) -> single-launch (`fundir_norm_gate=1`) + 40× `out_proj_sk2` + 11× `gemm_skinny_duplo`.
    m8, stub8, _ = _montar_motor_mock_b1_t5b(usar_replay=True, usar_t5b=True)
    m8._corpo_target_lote_rapido(8, False, T=4)
    assert len(stub8.mk_q4_gdn_passo_fundido_replay_bf16.chamadas) == 30
    assert all(ch[16] == 1 for ch in stub8.mk_q4_gdn_passo_fundido_replay_bf16.chamadas)
    assert len(stub8.mk_q4_out_proj_hc_injetar_sk2_bf16.chamadas) == 40
    assert len(stub8.mk_q4_gemm_skinny_duplo_bf16.chamadas) == 11
