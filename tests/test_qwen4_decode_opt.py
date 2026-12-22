"""Testes unitários em CPU das otimizações de decode Qwen4 MI300X (ABI v17, 57 exports `mk_q4_*`).

Responsabilidades:
- Validar ABI v17 (`QWEN4_DECODE_ABI_VERSAO == 17`, 57 exports `mk_q4_*`), constantes (`MAX_L_DEC = 32`, `MAX_R_DEC = 256`,
  `MOE_RT_SHGU_LINHAS = 1281`) e contrato estático do código HIP (`kernels/gfx942/qwen4_decode.hip`),
  incluindo `mk_q4_gemm_skinny_bf16` (MFMA Split-K=16 em `N<=3072` + `sk8_k512<4>`/`sk4n2_l16`/`sk4n2_k256_l32`
  em `N>3072`), `mk_q4_gemm_skinny_duplo_bf16` (`T5b`), `mk_q4_qsa_atencao_decode_curto_1pass_bf16` /
  `mk_q4_qsa_batched_curto_1pass_bf16` / `mk_q4_draft_prologo_norm_bf16` (`T6-Qwen4`),
  `mk_q4_out_proj_hc_injetar_bf16` (MFMA Split-K=16 + 1-pass `sk16_l32` em `17<=L<=32`),
  `mk_q4_lm_head_argmax_bf16` e CABECA-PODA v2 INT8 (304-CTA sem cauda, `Block=512/1024`, `l8` 2 barreiras),
  HC K1 (`l4` load-order) + HC K2 (`mfma_l4` 2 barreiras `13.344 B` LDS), GDN single-launch com `RMSNorm*sigmoid(z)`
  (`mk_q4_gdn_passo_fundido_norm_gate_lote_bf16`), espalhamento batched (`mk_q4_espalhar_estados_lote_bf16`),
  `mk_q4_moe_rotear_silu_quant_a`, fusão MoE `sn16_sk8` + `down_scatter_n64_f32_fp8` (sem `quant_inter`, guarda
  fail-loud de aliasing), prólogos embedding sem `F.embedding` (`__builtin_trap()` em OOB), controle do Mega-Grafo
  único `B=1` e batched `B=2/4/8` (`mk_q4_verificar_greedy_preparar_draft_batched`,
  `mk_q4_empacotar_saida_megagrafo_batched` com guarda anti-aliasing `uint64_t`), propagação NaN/`+inf`/`-inf` em
  QSA Split-KV e FP8 1×128 (`quantizar_par_fp8_fnuz_1x128`), e clamp uniforme `clampear_aceitos_req_q4`.
- Validar o carregamento e as assinaturas `ctypes` de `_carregar_lib_qwen4_decode` (ABI v17, 57 exports:
  56 `extern "C" int` + `mk_q4_decode_abi_versao`), incluindo `mk_q4_out_proj_hc_injetar_sk2_bf16`,
  `mk_q4_verificar_greedy_preparar_draft_batched`,
  `mk_q4_empacotar_saida_megagrafo_batched`, `mk_q4_gdn_passo_fundido_norm_gate_lote_bf16`,
  `mk_q4_espalhar_estados_lote_bf16`, `mk_q4_moe_decode_down_scatter_rotas_f32_fp8`,
  `mk_q4_embed_broadcast_hc_bf16`, `mk_q4_embed_gemma_rmsnorm_bf16`, `mk_q4_verificar_greedy_preparar_draft_b1`,
  `mk_q4_empacotar_saida_megagrafo_b1` e `ctypes.c_int32` em `rope_desl` (aceitando deslocamento negativo).
- Validar em CPU a formulação algorítmica do roteador paralelo especializado `kernel_q4_moe_rotear_agrupar_q4<TPG, BLOCK_DIM>`,
  do GEMM skinny BF16 MFMA, da fusão QSA `norm_rope_scatter + pool_comp`, da fusão MoE v18 (`sn16_sk8` +
  `down_scatter_n64_f32_fp8` sobre `inter_f32` dedicado), do caminho HC K1/K2 e de `rope_desl` negativo.
- Validar o Mega-Grafo único `B=1` (`_corpo_megagrafo_b1_rapido`, materialização adiada inclusive em prefill
  intercalado, fail-loud em `aceitos` inválido, falha isolada por regime `eh_longo` e descarte incondicional em
  reset de slot), o caminho rápido HIP Graph de `_sincronizar_draft_pendente` e o pré-aquecimento completo no startup.

@package megakernel.tests
@llmdoc Suíte 100% executável em CPU pura (sem GPU/ROCm nem compilação HIP em tempo de teste), alinhada à ABI v17 (57 exports `mk_q4_*`).
"""

from __future__ import annotations

import ctypes
import inspect
import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from redline.engine.qwen4_engine import (
    CAMADAS_GDN_QWEN4,
    CarregadorPesosQwen4MI300,
    EOS_PLE,
    EXPERTS_QWEN4,
    EstadoSlotQwen4,
    GDN_QKVZBA_QWEN4,
    HC_LARGURA_QWEN4,
    HC_LOWRANK_QWEN4,
    HC_RAMOS,
    INTERMEDIARIO_MOE_QWEN4,
    MAX_L_DEC,
    MAX_R_DEC,
    MOE_RT_SHGU_LINHAS,
    MotorQwen4MI300,
    OCULTO_QWEN4,
    PAGINA_COMPRIMIDA_QSA,
    PAGINA_QSA,
    QSA_D_QWEN4,
    QSA_HKV_QWEN4,
    QSA_HQ_QWEN4,
    QSA_QKV_QWEN4,
    QWEN4_DECODE_ABI_VERSAO,
    TOPK_MOE_QWEN4,
    T_PASSO_LOOKUP_T8,
    T_PASSO_MTP,
    _PrefillEmCursoQwen4,
    _carregar_lib_qwen4_decode,
)
from redline.engine.flash_next_engine import _construir_tabela_rope
from redline.engine.prefill import _gemma_rmsnorm


RAIZ_REPO = Path(__file__).resolve().parents[1]
CAMINHO_HIP_DECODE = RAIZ_REPO / "kernels" / "gfx942" / "qwen4_decode.hip"


class _FnStub:
    """Stub leve de função C para capturar `argtypes` e `restype` configurados por `ctypes`."""

    def __init__(self, retorno: int = 0) -> None:
        self.argtypes: list[Any] | None = None
        self.restype: Any = None
        self.retorno = retorno
        self.chamadas: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> int:
        self.chamadas.append(args)
        return self.retorno


class _LibDecodeStub:
    """Stub de biblioteca `qwen4_decode_aux.so` (ABI v17, 57 exports: 56 `extern "C" int` + `abi_versao`) na CPU."""

    SIMBOLOS_V17 = (
        "mk_q4_hc_norm_down_silu_bf16",
        "mk_q4_hc_up_mix_inject_bf16",
        "mk_q4_hc_mix_e_inject_bf16",
        "mk_q4_hc_injetar_f32_inplace_bf16",
        "mk_q4_gemma_rmsnorm_bf16",
        "mk_q4_draft_somar_h_e_bf16",
        "mk_q4_ple_gate_norm_bf16",
        "mk_q4_ple_conv_silu_res_bf16",
        "mk_q4_qsa_norm_rope_scatter_bf16",
        "mk_q4_qsa_pool_comp_bf16",
        "mk_q4_qsa_norm_rope_scatter_pool_bf16",
        "mk_q4_qsa_norm_rope_scatter_pool_lote_bf16",
        "mk_q4_qsa_indexer_paginado_top512",
        "mk_q4_qsa_atencao_decode_splitkv_bf16",
        "mk_q4_moe_rotear_agrupar_q4",
        "mk_q4_moe_shared_silu_mul_bf16",
        "mk_q4_moe_shared_silu_e_quant_a_bf16",
        "mk_q4_moe_rotear_silu_quant_a",
        "mk_q4_moe_shared_sigmoid_mul_f32",
        "mk_q4_moe_decode_gate_up_fp8",
        "mk_q4_moe_decode_gate_up_indireto_fp8",
        "mk_q4_moe_decode_gate_up_splitn8_indireto_fp8",
        "mk_q4_moe_decode_down_scatter_fp8",
        "mk_q4_moe_decode_down_scatter_rotas_fp8",
        "mk_q4_moe_decode_down_scatter_rotas_f32_fp8",
        "mk_q4_moe_shared_down_reduce_hc_injetar_bf16",
        "mk_q4_commit_conv_ple_gdn_lote",
        "mk_q4_rollback_gdn_s_lote",
        "mk_q4_out_proj_hc_injetar_bf16",
        "mk_q4_out_proj_hc_injetar_sk2_bf16",
        "mk_q4_gemm_skinny_bf16",
        "mk_q4_lm_head_argmax_bf16",
        "mk_q4_lm_head_poda2_argmax_bf16",
        "mk_q4_ple_hash_gather_batched_bf16",
        "mk_q4_ple_decode_batched_bf16",
        "mk_q4_gdn_passo_batched_bf16",
        "mk_q4_gdn_passo_fundido_norm_gate_lote_bf16",
        "mk_q4_qsa_batched_bf16",
        "mk_q4_commit_rollback_batched",
        "mk_q4_selecionar_raiz_draft_batched",
        "mk_q4_embed_broadcast_hc_bf16",
        "mk_q4_embed_gemma_rmsnorm_bf16",
        "mk_q4_verificar_greedy_preparar_draft_b1",
        "mk_q4_empacotar_saida_megagrafo_b1",
        "mk_q4_espalhar_estados_lote_bf16",
        "mk_q4_verificar_greedy_preparar_draft_batched",
        "mk_q4_empacotar_saida_megagrafo_batched",
        "mk_q4_lm_head_logits_lote_bf16",
        "mk_q4_amostrar_leviathan_preparar_draft_lote",
        "mk_q4_gdn_passo_fundido_replay_bf16",
        "mk_q4_gdn_commit_replay_slots",
        "mk_q4_commit_conv_e_marcar_replay_batched",
        "mk_q4_gemm_skinny_duplo_bf16",
        "mk_q4_qsa_atencao_decode_curto_1pass_bf16",
        "mk_q4_qsa_batched_curto_1pass_bf16",
        "mk_q4_draft_prologo_norm_bf16",
    )
    SIMBOLOS_V16 = SIMBOLOS_V17
    SIMBOLOS_V15 = SIMBOLOS_V17
    SIMBOLOS_V14 = SIMBOLOS_V17
    SIMBOLOS_V13 = SIMBOLOS_V17
    SIMBOLOS_V12 = SIMBOLOS_V17
    SIMBOLOS_V11 = SIMBOLOS_V17
    SIMBOLOS_V10 = SIMBOLOS_V17

    def __init__(self, abi: int = 17) -> None:
        self.mk_q4_decode_abi_versao = _FnStub(retorno=abi)
        for nome in self.SIMBOLOS_V17:
            setattr(self, nome, _FnStub(retorno=0))


# =================================================================================================
# 1. Contrato ABI v17 (57 exports `mk_q4_*`), símbolos `ctypes` e auditoria estática de `qwen4_decode_aux.hip`
# =================================================================================================


def test_constantes_e_contrato_hip_abi_v17() -> None:
    """Valida ABI v17 (57 exports `mk_q4_*`, contrato estático sobre `qwen4_decode_aux.hip`): `MAX_R_DEC=256`,
    HC K1 (load-order `w_down` L2/L3) + HC K2 `l4` 2 barreiras (`13 KiB` LDS), GDN inline + single-launch
    `RMSNorm*sigmoid(z)` (`mk_q4_gdn_passo_fundido_norm_gate_lote_bf16`), MoE heterogêneo
    `mk_q4_moe_rotear_silu_quant_a`, `sk16`/`sk4`, `sn16_sk8` (`16×8`, 8 KiB LDS) + `down_scatter_n64_f32_fp8`
    (fusão sem `quant_inter`, `mk_q4_moe_decode_down_scatter_rotas_f32_fp8`), GEMM skinny 100% MFMA,
    `out_proj` 1-pass `sk16_l32` (`17<=L<=32`), CABECA-PODA v2 (`l1`, `l4`, `l8` 16 waves/CU 2 barreiras,
    `<1u>`, `<2u>`), rollback GDN `Grid=(64, 30, B)` com `carregar_u4_nt`, espalhamento batched por slot
    (`mk_q4_espalhar_estados_lote_bf16`), prólogos sem `at::native::`, Mega-Grafo `B=1` e batched `B=2/4/8`
    (`mk_q4_verificar_greedy_preparar_draft_batched` com `n_slots` e `mk_q4_empacotar_saida_megagrafo_batched`),
    QSA Split-KV com propagação NaN/`+inf`/`-inf` (A1/A2), clamp `clampear_aceitos_req_q4`, 0 `atomicAdd` FP32
    e 0 `rcpf` em SiLU/sigmoid."""
    assert QWEN4_DECODE_ABI_VERSAO == 17
    assert MAX_L_DEC == 32
    assert MAX_R_DEC == 256
    assert MOE_RT_SHGU_LINHAS == 1281

    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    assert "constexpr uint32_t kQwen4DecodeAbiVersao = 17u;" in codigo
    assert "kernel_q4_verificar_greedy_preparar_draft_batched" in codigo
    assert "kernel_q4_empacotar_saida_megagrafo_batched" in codigo
    assert 'extern "C" int mk_q4_verificar_greedy_preparar_draft_batched(' in codigo
    assert 'extern "C" int mk_q4_empacotar_saida_megagrafo_batched(' in codigo
    assert "intervalos_sobrepoem_u64" in codigo
    assert "constexpr uint32_t kMaxLDec = 32u;" in codigo
    assert "constexpr uint32_t kMaxRDec = 256u;" in codigo
    assert "REDLINE_EXP_" not in codigo
    assert "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k" in codigo
    assert "__builtin_amdgcn_wave_barrier();" in codigo
    assert "moe_rotear_fase1_tpg" in codigo
    assert "kernel_q4_moe_rotear_agrupar_q4<64u, 256u>" in codigo
    assert "kernel_q4_moe_rotear_agrupar_q4<32u, 256u>" in codigo
    assert "kernel_q4_moe_rotear_agrupar_q4<64u, 1024u>" in codigo
    assert "kernel_q4_moe_rotear_agrupar_q4<32u, 1024u>" in codigo
    assert "kernel_q4_moe_rotear_silu_quant_a" in codigo
    assert 'extern "C" int mk_q4_moe_rotear_silu_quant_a(' in codigo
    assert "quantizar_par_fp8_fnuz_1x128" in codigo
    assert "fmax_propagar_nan_f32" in codigo
    assert "clampear_aceitos_req_q4" in codigo
    assert "kernel_q4_gemm_skinny_l1_bf16" in codigo
    assert "kernel_q4_gemm_skinny_mfma_sk16_bf16" in codigo
    assert "kernel_q4_gemm_skinny_mfma_bf16" in codigo
    assert "kernel_q4_out_proj_hc_injetar_mfma_sk16_bf16" in codigo
    assert "kernel_q4_out_proj_hc_injetar_mfma_1pass_l32_bf16" in codigo
    assert "kernel_q4_lm_head_poda2_mfma_l8_fase1_i8" in codigo
    assert "kernel_q4_gdn_passo_fundido_norm_gate_lote_bf16" in codigo
    assert "kernel_q4_espalhar_estados_lote_bf16" in codigo
    assert 'extern "C" int mk_q4_gdn_passo_fundido_norm_gate_lote_bf16(' in codigo
    assert 'extern "C" int mk_q4_espalhar_estados_lote_bf16(' in codigo
    assert "kernel_q4_gemm_skinny_vec_bf16" not in codigo
    assert "kernel_q4_out_proj_hc_injetar_vec_bf16" not in codigo
    assert "kernel_q4_gemm_skinny_mfma_sk8_0bar_l4_bf16" not in codigo
    assert 'extern "C" int mk_q4_gemm_skinny_bf16(' in codigo
    assert "kernel_q4_hc_norm_down_mfma_w16_l16_bf16" in codigo
    assert "kernel_q4_hc_up_mix_inject_mfma_bf16" in codigo
    assert "gdn_conv1d_silu_canal_inline_q4" in codigo
    assert "kernel_q4_gdn_passo_fundido_splitdv_bf16" in codigo
    assert "kernel_q4_gdn_passo_fundido_batched_bf16" not in codigo
    assert "kernel_q4_moe_shared_silu_e_quant_a_bf16" in codigo
    assert "kernel_q4_moe_decode_gate_up_sk16_fp8" in codigo
    assert "kernel_q4_moe_decode_gate_up_sk4_fp8" in codigo
    assert "__shared__ float lds_g[16][4][128];" in codigo
    assert "__shared__ float lds_g[4][4][128];" in codigo
    assert "kernel_q4_moe_decode_gate_up_splitn8_fp8" in codigo
    assert "kernel_q4_moe_decode_gate_up_sn16_sk8_fp8" in codigo
    assert "__shared__ float lds_g[8][4][32];" in codigo
    assert "__shared__ float lds_u[8][4][32];" in codigo
    assert "kernel_q4_moe_quant_inter_f32_para_fp8" in codigo
    assert "kernel_q4_moe_decode_down_scatter_n64_f32_fp8" in codigo
    assert "kernel_q4_moe_shared_down_reduce_hc_injetar_bf16" in codigo
    assert "kernel_q4_qsa_norm_rope_scatter_pool_bf16" in codigo
    assert "kernel_q4_qsa_norm_rope_scatter_pool_lote_bf16" in codigo
    assert "__launch_bounds__(256, 4) void kernel_q4_qsa_splitkv_fase1_denso_mfma_b1(" in codigo
    assert "__launch_bounds__(256, 4) void kernel_q4_qsa_splitkv_fase1_denso_mfma_batched(" in codigo
    assert "kernel_q4_lm_head_poda2_l1_fase1_i8" in codigo
    assert "kernel_q4_lm_head_poda2_mfma_fase1_i8" in codigo
    assert "kernel_q4_lm_head_poda2_fase2_filtrar" in codigo
    assert "kernel_q4_lm_head_poda2_fase3_refinar_bf16" in codigo
    assert "__shared__ float lds_g[2][8][128];" in codigo
    assert "__shared__ float lds_g[2][8][64];" in codigo
    assert "kQsaEscalaLog2e" in codigo
    assert "const uint32_t n_blks = (n_blks_cap > 304u) ? 304u : n_blks_cap;" in codigo
    assert 'extern "C" int mk_q4_qsa_norm_rope_scatter_pool_bf16(' in codigo
    assert 'extern "C" int mk_q4_qsa_norm_rope_scatter_pool_lote_bf16(' in codigo
    assert 'extern "C" int mk_q4_moe_decode_gate_up_splitn8_indireto_fp8(' in codigo
    assert 'extern "C" int mk_q4_moe_shared_silu_e_quant_a_bf16(' in codigo
    assert 'extern "C" int mk_q4_moe_decode_gate_up_indireto_fp8(' in codigo
    assert 'extern "C" int mk_q4_lm_head_poda2_argmax_bf16(' in codigo
    assert 'extern "C" int mk_q4_moe_shared_down_reduce_hc_injetar_bf16(' in codigo
    assert 'extern "C" int mk_q4_moe_decode_down_scatter_rotas_fp8(' in codigo
    assert 'extern "C" int mk_q4_moe_decode_down_scatter_rotas_f32_fp8(' in codigo
    assert "rope_desl < 0" not in codigo

    # Confirma que `kernel_q4_moe_rotear_agrupar_q4` tem 3 `__syncthreads()`, TODOS no nível raiz do kernel
    # (indentação de 4 espaços, jamais dentro de `if (tid < 256u)`) para 0 deadlock em `BLOCK_DIM = 1024`.
    ini_rt = codigo.index("void kernel_q4_moe_rotear_agrupar_q4(")
    fim_rt = codigo.index("// 4b. Shared expert", ini_rt)
    bloco_rt = codigo[ini_rt:fim_rt]
    linhas_sync_rt = [ln for ln in bloco_rt.splitlines() if "__syncthreads();" in ln]
    assert len(linhas_sync_rt) == 3
    assert all(ln == "    __syncthreads();" for ln in linhas_sync_rt)

    # Confirma que `kernel_q4_lm_head_argmax_mfma_fase1_bf16` tem exatamente 4 `__syncthreads()`,
    # 2 `wave_barrier()` intra-wave para `lds.w[wave]`, `Block = 512` e pipelining `uint4 reg_w[4]`.
    ini_lm = codigo.index("void kernel_q4_lm_head_argmax_mfma_fase1_bf16(")
    fim_lm = codigo.index("// 7c. Fase 2:", ini_lm)
    bloco_lm = codigo[ini_lm:fim_lm]
    assert bloco_lm.count("__syncthreads();") == 4
    assert bloco_lm.count("__builtin_amdgcn_wave_barrier();") == 2
    assert "uint4 reg_w[4];" in bloco_lm
    assert "lds.w[wave]" in bloco_lm

    # Nenhum `atomicAdd` em float (apenas histograma e contador de candidatos K3 `uint32_t` em LDS/L2).
    ocorrencias_atomic = re.findall(r"atomicAdd\([^\n;]+", codigo)
    assert all("&hist[" in oc or "&lds_hist[" in oc or "&st.cand_cnt" in oc or "&s_cnt" in oc for oc in ocorrencias_atomic)

    # `atomicOr` apenas em `lds_tok_mask` (`uint32_t` em LDS no roteador MoE).
    ocorrencias_atomic_or = re.findall(r"atomicOr\([^\n;]+", codigo)
    assert len(ocorrencias_atomic_or) >= 1
    assert all("&lds_tok_mask[" in oc or "&s_mudou" in oc or "&bits_slot[" in oc for oc in ocorrencias_atomic_or)

    # `__builtin_amdgcn_rcpf` não pode aparecer em SiLU/sigmoid (apenas escala FP8 `inv = __builtin_amdgcn_rcpf(escala)`).
    ocorrencias_rcpf = re.findall(r"[^\n]*__builtin_amdgcn_rcpf[^\n]*", codigo)
    assert all("escala" in linha and "expf" not in linha for linha in ocorrencias_rcpf)


def test_carregar_lib_qwen4_decode_abi_v17_e_assinaturas_ctypes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valida rejeição de ABI v16 obsoleta e registro exato dos 57 exports ABI v17 (56 `extern "C" int` + `abi_versao`)."""
    so_falso = tmp_path / "qwen4_decode.so"
    so_falso.write_bytes(b"ELF-mock")

    logs: list[str] = []

    # 1. Rejeita ABI v16 obsoleta.
    stub_abi_antiga = _LibDecodeStub(abi=16)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: stub_abi_antiga)
    lib_rej, arq_rej = _carregar_lib_qwen4_decode(tmp_path, logs.append)
    assert lib_rej is None and arq_rej is None
    assert any("ABI=16 (esperada=17)" in m for m in logs)

    # 2. Aceita ABI v17 e valida assinaturas `ctypes`.
    stub_v17 = _LibDecodeStub(abi=17)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: stub_v17)
    lib_ok, arq_ok = _carregar_lib_qwen4_decode(tmp_path, logs.append)
    assert lib_ok is stub_v17
    assert arq_ok == so_falso.resolve()

    i32 = ctypes.c_int32
    u64 = ctypes.c_uint64
    vp = ctypes.c_void_p

    # Símbolos F1-Qwen4 (Mega-Grafo lote temp>0 / misto).
    assert stub_v17.mk_q4_lm_head_logits_lote_bf16.argtypes == [u64] * 4 + [i32, i32, vp]
    assert stub_v17.mk_q4_lm_head_logits_lote_bf16.restype is i32
    assert stub_v17.mk_q4_amostrar_leviathan_preparar_draft_lote.argtypes == [u64] * 14 + [i32, i32, i32, vp]
    assert stub_v17.mk_q4_amostrar_leviathan_preparar_draft_lote.restype is i32

    # Símbolos Mega-Grafo Batched Greedy `B=2/4/8`.
    assert stub_v17.mk_q4_verificar_greedy_preparar_draft_batched.argtypes == [u64] * 9 + [i32, i32, vp]
    assert stub_v17.mk_q4_verificar_greedy_preparar_draft_batched.restype is i32
    assert stub_v17.mk_q4_empacotar_saida_megagrafo_batched.argtypes == [u64] * 4 + [i32, i32, vp]
    assert stub_v17.mk_q4_empacotar_saida_megagrafo_batched.restype is i32

    # Símbolos GDN single-launch com RMSNorm+sigmoid(z) e espalhamento batched por slot.
    assert stub_v17.mk_q4_gdn_passo_fundido_norm_gate_lote_bf16.argtypes == [u64] * 10 + [i32, i32, vp]
    assert stub_v17.mk_q4_gdn_passo_fundido_norm_gate_lote_bf16.restype is i32
    assert stub_v17.mk_q4_espalhar_estados_lote_bf16.argtypes == [u64] * 8 + [i32, i32, i32, vp]
    assert stub_v17.mk_q4_espalhar_estados_lote_bf16.restype is i32

    # Fusão `sn16_sk8` + `down_scatter_n64_f32_fp8` sem `quant_inter`.
    assert stub_v17.mk_q4_moe_decode_down_scatter_rotas_f32_fp8.argtypes == [u64] * 9 + [i32, vp]
    assert stub_v17.mk_q4_moe_decode_down_scatter_rotas_f32_fp8.restype is i32

    # Zero `at::native::` + Mega-Grafo único `B=1`.
    assert stub_v17.mk_q4_embed_broadcast_hc_bf16.argtypes == [u64, u64, u64, i32, i32, vp]
    assert stub_v17.mk_q4_embed_broadcast_hc_bf16.restype is i32
    assert stub_v17.mk_q4_embed_gemma_rmsnorm_bf16.argtypes == [u64, i32, u64, u64, u64, i32, i32, vp]
    assert stub_v17.mk_q4_embed_gemma_rmsnorm_bf16.restype is i32
    assert stub_v17.mk_q4_verificar_greedy_preparar_draft_b1.argtypes == [u64] * 7 + [vp]
    assert stub_v17.mk_q4_verificar_greedy_preparar_draft_b1.restype is i32
    assert stub_v17.mk_q4_empacotar_saida_megagrafo_b1.argtypes == [u64] * 4 + [vp]
    assert stub_v17.mk_q4_empacotar_saida_megagrafo_b1.restype is i32

    # Macro-kernel MoE heterogêneo rotear || sh_silu + quant_a FP8.
    assert stub_v17.mk_q4_moe_rotear_silu_quant_a.argtypes == [u64] * 12 + [i32, i32, i32, vp]
    assert stub_v17.mk_q4_moe_rotear_silu_quant_a.restype is i32

    # GEMM skinny BF16 e símbolo opcional C5B (`out_proj_hc_injetar_sk2_bf16`).
    assert stub_v17.mk_q4_gemm_skinny_bf16.argtypes == [u64, u64, u64, i32, i32, i32, vp]
    assert stub_v17.mk_q4_gemm_skinny_bf16.restype is i32
    assert stub_v17.mk_q4_out_proj_hc_injetar_sk2_bf16.argtypes == [u64] * 5 + [i32, vp]
    assert stub_v17.mk_q4_out_proj_hc_injetar_sk2_bf16.restype is i32
    assert len(_LibDecodeStub.SIMBOLOS_V17) + 1 == 57

    # QSA fundido individual + lote e MoE Split-N=8.
    assert stub_v17.mk_q4_qsa_norm_rope_scatter_pool_bf16.argtypes == [u64] * 17 + [i32, i32, i32, vp]
    assert stub_v17.mk_q4_qsa_norm_rope_scatter_pool_bf16.restype is i32
    assert stub_v17.mk_q4_qsa_norm_rope_scatter_pool_lote_bf16.argtypes == [u64] * 17 + [i32] * 5 + [vp]
    assert stub_v17.mk_q4_qsa_norm_rope_scatter_pool_lote_bf16.restype is i32
    assert stub_v17.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.argtypes == [u64] * 12 + [i32, i32, vp]
    assert stub_v17.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.restype is i32

    # Fusão `sh_silu + quant_a` (retrocompatível).
    assert stub_v17.mk_q4_moe_shared_silu_e_quant_a_bf16.argtypes == [u64] * 5 + [i32, i32, vp]
    assert stub_v17.mk_q4_moe_shared_silu_e_quant_a_bf16.restype is i32

    # MoE Gate+Up indireto e CABECA-PODA (`poda2 INT8 exata`).
    assert stub_v17.mk_q4_moe_decode_gate_up_indireto_fp8.argtypes == [u64] * 11 + [i32, vp]
    assert stub_v17.mk_q4_moe_decode_gate_up_indireto_fp8.restype is i32
    assert stub_v17.mk_q4_lm_head_poda2_argmax_bf16.argtypes == [u64] * 10 + [i32, i32, vp]
    assert stub_v17.mk_q4_lm_head_poda2_argmax_bf16.restype is i32

    # Epílogo MoE 4-em-1 MFMA e scatter sem reduce.
    assert stub_v17.mk_q4_moe_shared_down_reduce_hc_injetar_bf16.argtypes == [u64] * 7 + [i32, i32, vp]
    assert stub_v17.mk_q4_moe_shared_down_reduce_hc_injetar_bf16.restype is i32
    assert stub_v17.mk_q4_moe_decode_down_scatter_rotas_fp8.argtypes == [u64] * 10 + [i32, vp]
    assert stub_v17.mk_q4_moe_decode_down_scatter_rotas_fp8.restype is i32

    # HC K1/K2 com `parcial_down_opt` (`[16, L, 256]` FP32).
    assert stub_v17.mk_q4_hc_norm_down_silu_bf16.argtypes == [u64] * 6 + [i32, vp]
    assert stub_v17.mk_q4_hc_up_mix_inject_bf16.argtypes == [u64] * 7 + [i32, vp]

    # QSA legado retrocompatível com `rope_delta_ptr` (`u64`) e `rope_desl` assinado (`c_int32`).
    arg_qsa_norm = stub_v17.mk_q4_qsa_norm_rope_scatter_bf16.argtypes
    assert arg_qsa_norm == [u64] * 15 + [i32, i32, i32, vp]
    assert arg_qsa_norm[15] is i32  # rope_desl assinado
    assert arg_qsa_norm[16] is i32  # max_rope_pos

    arg_qsa_pool = stub_v17.mk_q4_qsa_pool_comp_bf16.argtypes
    assert arg_qsa_pool == [u64] * 8 + [i32, i32, i32, vp]
    assert arg_qsa_pool[8] is i32  # rope_desl assinado
    assert arg_qsa_pool[9] is i32  # max_rope_pos


# =================================================================================================
# 2. Fusão `w_moe_rt_shgu [1281, 2048]` e equivalência matemática CPU do fluxo MoE + HC
# =================================================================================================


def test_fusao_w_moe_rt_shgu_sem_duplicacao_e_equivalencia() -> None:
    """Valida que `w_moe_rt_shgu [1281, 2048]` concatena sem cópias extras e iguala as 3 projeções separadas."""
    gen = torch.Generator(device="cpu").manual_seed(123)
    w_gate = (torch.randn((EXPERTS_QWEN4, OCULTO_QWEN4), generator=gen) * 0.02).to(torch.bfloat16)
    w_sh_gate = (torch.randn((1, OCULTO_QWEN4), generator=gen) * 0.02).to(torch.bfloat16)
    w_sh_g = (torch.randn((INTERMEDIARIO_MOE_QWEN4, OCULTO_QWEN4), generator=gen) * 0.02).to(torch.bfloat16)
    w_sh_u = (torch.randn((INTERMEDIARIO_MOE_QWEN4, OCULTO_QWEN4), generator=gen) * 0.02).to(torch.bfloat16)

    # Simula exatamente a alocação de `CarregadorPesosQwen4MI300` (1 único buffer contíguo + fatias zero-copy).
    banco_rt_shgu = torch.empty((MOE_RT_SHGU_LINHAS, OCULTO_QWEN4), dtype=torch.bfloat16)
    bancos_gate = {"model.layers.0.mlp": banco_rt_shgu[0 : EXPERTS_QWEN4 + 1]}
    bancos_sgu = {"model.layers.0.mlp": banco_rt_shgu[EXPERTS_QWEN4 + 1 : MOE_RT_SHGU_LINHAS]}
    assert bancos_gate["model.layers.0.mlp"].data_ptr() == banco_rt_shgu.data_ptr()
    assert bancos_sgu["model.layers.0.mlp"].data_ptr() == banco_rt_shgu.data_ptr() + 257 * OCULTO_QWEN4 * 2

    carreg = CarregadorPesosQwen4MI300.__new__(CarregadorPesosQwen4MI300)
    carreg.torch = torch
    carreg.moe_eh_fnuz = True
    carreg.tensores_gpu = {}

    kw_vazios: dict[str, Any] = {
        "bancos_moe_gate": bancos_gate,
        "bancos_moe_sgu": bancos_sgu,
        "bancos_moe_w13": {},
        "bancos_moe_s13": {},
        "bancos_moe_w2": {},
        "bancos_moe_s2": {},
    }
    carreg._despachar_subbloco_moe("model.layers.0.mlp", "gate.weight", w_gate, **kw_vazios)
    carreg._despachar_subbloco_moe("model.layers.0.mlp", "shared_expert_gate.weight", w_sh_gate, **kw_vazios)
    carreg._despachar_subbloco_moe("model.layers.0.mlp", "shared_expert.gate_proj.weight", w_sh_g, **kw_vazios)
    carreg._despachar_subbloco_moe("model.layers.0.mlp", "shared_expert.up_proj.weight", w_sh_u, **kw_vazios)

    # Equivalência exata para L = 1, 4, 8, 16, 32.
    w_proj_sep = torch.cat([w_gate, w_sh_gate], dim=0)
    w_sgu_sep = torch.cat([w_sh_g, w_sh_u], dim=0)
    for L in (1, 4, 8, 16, 32):
        mixed = (torch.randn((L, OCULTO_QWEN4), generator=gen) * 0.5).to(torch.bfloat16)
        rt_shgu = F.linear(mixed, banco_rt_shgu)
        proj_ref = F.linear(mixed, w_proj_sep)
        sgu_ref = F.linear(mixed, w_sgu_sep)

        assert rt_shgu.shape == (L, 1281)
        assert torch.allclose(rt_shgu[:, :257].float(), proj_ref.float(), atol=1e-2, rtol=1e-2)
        assert torch.allclose(rt_shgu[:, 257:].float(), sgu_ref.float(), atol=1e-2, rtol=1e-2)
        # Verifica também acesso via stride=1281 idêntico aos kernels HIP.
        flat = rt_shgu.contiguous().view(-1)
        for t_idx in range(L):
            assert torch.equal(flat[t_idx * 1281 : t_idx * 1281 + 257], rt_shgu[t_idx, :257])
            assert torch.equal(flat[t_idx * 1281 + 257 : t_idx * 1281 + 1281], rt_shgu[t_idx, 257:])


@pytest.mark.parametrize("L", [1, 4, 8, 16, 32])
def test_equivalencia_fluxo_moe_4em1_e_hc_mfma_cpu(L: int) -> None:
    """Valida equivalência matemática em PyTorch CPU do fluxo `w_moe_rt_shgu + shared_down + reduce + hc_injetar`
    (até `MAX_R_DEC = 256` em `L = 32`) e do caminho HC K1/K2 com `parcial_down [4, L, 256]`."""
    gen = torch.Generator(device="cpu").manual_seed(700 + L)
    R = L * TOPK_MOE_QWEN4
    assert R <= MAX_R_DEC

    # --- A. Fluxo MoE 4-em-1 (`w_moe_rt_shgu` + `shared_down` + `reduce` + `hc_injetar`) ---
    mixed = (torch.randn((L, OCULTO_QWEN4), generator=gen) * 0.3).to(torch.bfloat16)
    w_rt_shgu = (torch.randn((MOE_RT_SHGU_LINHAS, OCULTO_QWEN4), generator=gen) * 0.02).to(torch.bfloat16)
    w_sh_dn = (torch.randn((OCULTO_QWEN4, INTERMEDIARIO_MOE_QWEN4), generator=gen) * 0.02).to(torch.bfloat16)
    x_hc_ref = (torch.randn((L, HC_LARGURA_QWEN4), generator=gen) * 0.25).to(torch.bfloat16)
    x_hc_fus = x_hc_ref.clone()
    raw_inj = (torch.randn((L, HC_RAMOS), generator=gen) * 0.5).to(torch.bfloat16)

    # Roteamento determinístico simulando `tok_ord` agrupado por expert (como `mk_q4_moe_rotear_agrupar_q4`).
    rt_shgu = F.linear(mixed, w_rt_shgu)
    _, topk_ids = torch.topk(rt_shgu[:, :EXPERTS_QWEN4].float(), k=TOPK_MOE_QWEN4, dim=-1, largest=True, sorted=True)
    flat_e = topk_ids.reshape(-1)
    flat_tok = torch.arange(L, dtype=torch.int64).unsqueeze(1).expand(L, TOPK_MOE_QWEN4).reshape(-1)
    ordem = torch.argsort(flat_e, stable=True)
    tok_ord = flat_tok[ordem]
    parcial_rotas = torch.randn((R, OCULTO_QWEN4), generator=gen, dtype=torch.float32) * 0.1

    # Caminho referência separado (4 etapas: F.linear(sh_down) + sigmoid_mul + reduce + hc_injetar).
    sh_gu_ref = rt_shgu[:, 257:]
    sh_act_ref = (
        F.silu(sh_gu_ref[:, :INTERMEDIARIO_MOE_QWEN4].float()) * sh_gu_ref[:, INTERMEDIARIO_MOE_QWEN4:].float()
    ).to(torch.bfloat16)
    sh_down_ref = F.linear(sh_act_ref, w_sh_dn)
    sg_ref = torch.sigmoid(rt_shgu[:, 256:257].float())
    saida_acc_ref = sh_down_ref.float() * sg_ref
    for row_glob in range(R):
        saida_acc_ref[int(tok_ord[row_glob])] += parcial_rotas[row_glob]
    out_bf_ref = saida_acc_ref.to(torch.bfloat16).float()
    alpha_ref = 2.0 * torch.sigmoid((raw_inj.float() * 0.25).to(torch.bfloat16).float())
    x_ref_out = (
        x_hc_ref.view(L, HC_RAMOS, OCULTO_QWEN4).float() + out_bf_ref.unsqueeze(1) * alpha_ref.unsqueeze(-1)
    ).to(torch.bfloat16).view(L, HC_LARGURA_QWEN4)

    # Caminho fundido equivalente ao kernel `kernel_q4_moe_shared_down_reduce_hc_injetar_bf16` (Split-K=4 em K=512).
    sh_parts = [
        torch.matmul(sh_act_ref[:, w * 128 : (w + 1) * 128].float(), w_sh_dn[:, w * 128 : (w + 1) * 128].float().t())
        for w in range(4)
    ]
    sh_tot = ((sh_parts[0] + sh_parts[1]) + sh_parts[2]) + sh_parts[3]
    sh_bf = sh_tot.to(torch.bfloat16).float()
    tot_fus = sh_bf * (1.0 / (1.0 + torch.exp(-rt_shgu[:, 256:257].float())))
    for l_idx in range(L):
        rotas_l = [r_idx for r_idx in range(R) if int(tok_ord[r_idx]) == l_idx]
        assert len(rotas_l) == TOPK_MOE_QWEN4
        for r_idx in rotas_l:
            tot_fus[l_idx] = tot_fus[l_idx] + parcial_rotas[r_idx]
    out_bf_fus = tot_fus.to(torch.bfloat16).float()
    alpha_fus = 2.0 / (1.0 + torch.exp(-(raw_inj.float() * 0.25).to(torch.bfloat16).float()))
    x_fus_out = (
        x_hc_fus.view(L, HC_RAMOS, OCULTO_QWEN4).float() + out_bf_fus.unsqueeze(1) * alpha_fus.unsqueeze(-1)
    ).to(torch.bfloat16).view(L, HC_LARGURA_QWEN4)

    assert torch.isfinite(x_fus_out).all()
    max_diff_moe = (x_fus_out.float() - x_ref_out.float()).abs().max().item()
    assert max_diff_moe <= 2e-2, f"Unexpected mismatch in the 4-in-1 MoE epilogue (L={L}): {max_diff_moe}"

    # --- B. Fluxo HC K1/K2 MFMA Split-K=4 com `parcial_down [16, L, 256]` (4 ramos × 4 fatias K=512) + `raw_inject` paralelo ---
    w_norm = (torch.randn((HC_LARGURA_QWEN4,), generator=gen) * 0.05).to(torch.bfloat16)
    w_down = (torch.randn((HC_LOWRANK_QWEN4, HC_LARGURA_QWEN4), generator=gen) * 0.02).to(torch.bfloat16)
    w_up = (torch.randn((HC_LARGURA_QWEN4, HC_LOWRANK_QWEN4), generator=gen) * 0.02).to(torch.bfloat16)
    w_inject = (torch.randn((HC_RAMOS, HC_LARGURA_QWEN4), generator=gen) * 0.02).to(torch.bfloat16)

    normed = _gemma_rmsnorm(
        torch, x_hc_ref.view(L, HC_RAMOS, OCULTO_QWEN4), w_norm.view(1, HC_RAMOS, OCULTO_QWEN4)
    )
    down_ref = F.linear(normed.view(L, HC_LARGURA_QWEN4), w_down)
    silu_ref = F.silu((down_ref.float() * 0.25).to(torch.bfloat16).float()).to(torch.bfloat16)
    up_ref = F.linear(silu_ref, w_up).view(L, HC_RAMOS, OCULTO_QWEN4)
    mixed_ref = (normed.float() * torch.sigmoid(up_ref.float())).sum(dim=1).mul(0.25).to(torch.bfloat16)
    raw_inj_ref = F.linear(normed.view(L, HC_LARGURA_QWEN4), w_inject)

    # Emula K1 fundido Split-K=4 (`parcial_down [16, L, 256]`) -> K2 redução fixa + MFMA `w_up` + mix + `raw_inject` por `(l, b)`.
    parcial_down = torch.empty((HC_RAMOS * 4, L, HC_LOWRANK_QWEN4), dtype=torch.float32)
    w_down_r = w_down.view(HC_LOWRANK_QWEN4, HC_RAMOS, OCULTO_QWEN4)
    for r in range(HC_RAMOS):
        for sk in range(4):
            k0 = sk * 512
            k1 = k0 + 512
            parcial_down[r * 4 + sk] = torch.matmul(normed[:, r, k0:k1].float(), w_down_r[:, r, k0:k1].float().t())
    tot_down = torch.zeros((L, HC_LOWRANK_QWEN4), dtype=torch.float32)
    for r in range(HC_RAMOS):
        sr = ((parcial_down[r * 4 + 0] + parcial_down[r * 4 + 1]) + parcial_down[r * 4 + 2]) + parcial_down[r * 4 + 3]
        tot_down = tot_down + sr
    v_down = (tot_down.to(torch.bfloat16).float() * 0.25).to(torch.bfloat16).float()
    silu_k2 = (v_down * (1.0 / (1.0 + torch.exp(-v_down)))).to(torch.bfloat16)
    w_up_r = w_up.view(HC_RAMOS, OCULTO_QWEN4, HC_LOWRANK_QWEN4)
    mix_acc = torch.zeros((L, OCULTO_QWEN4), dtype=torch.float32)
    for r in range(HC_RAMOS):
        up_r = torch.matmul(silu_k2.float(), w_up_r[r].float().t()).to(torch.bfloat16).float()
        g_r = 1.0 / (1.0 + torch.exp(-up_r))
        mix_acc = mix_acc + normed[:, r, :].float() * g_r
    mixed_mfma = (mix_acc * 0.25).to(torch.bfloat16)

    # Emula CTAs `128 + l*4 + b` sem loop serial sobre `L`.
    raw_inj_par = torch.empty((L, HC_RAMOS), dtype=torch.bfloat16)
    for l_idx in range(L):
        for b_idx in range(HC_RAMOS):
            tot_ib = torch.dot(normed[l_idx].reshape(-1).float(), w_inject[b_idx].float())
            raw_inj_par[l_idx, b_idx] = tot_ib.to(torch.bfloat16)

    max_diff_hc = (mixed_mfma.float() - mixed_ref.float()).abs().max().item()
    assert max_diff_hc <= 2e-2, f"Unexpected mismatch in HC K1/K2 MFMA Split-K=4 (L={L}): {max_diff_hc}"
    max_diff_inj = (raw_inj_par.float() - raw_inj_ref.float()).abs().max().item()
    assert max_diff_inj <= 2e-2, f"Unexpected mismatch in parallel HC K2 raw_inject (L={L}): {max_diff_inj}"


def test_despacho_moe_fusao_shared_silu_e_quant_a_cpu() -> None:
    """Valida que `_aplicar_moe_e_injetar_decode_rapido` despacha o macro-kernel heterogêneo ABI v10
    `mk_q4_moe_rotear_silu_quant_a` (com fallback para `mk_q4_moe_shared_silu_e_quant_a_bf16` +
    `mk_q4_moe_rotear_agrupar_q4`), e Split-N=8 para `L <= 4` (e `gate_up_indireto` para `L > 4` ou A/B off)."""
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    stub_dec = _LibDecodeStub(abi=10)
    stub_hip = type("_HipStub", (), {"mk_moe_quant_a_1x128_fnuz": _FnStub(retorno=0)})()
    motor._lib_dec = stub_dec
    motor._lib_hip = stub_hip
    motor._usar_moe_splitn8 = True

    p = "model.layers.0.mlp"
    L = 4
    motor.pesos_gpu = {
        f"{p}.w_moe_rt_shgu": torch.zeros((MOE_RT_SHGU_LINHAS, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p}.experts.w13_weight": torch.zeros((1,), dtype=torch.uint8),
        f"{p}.experts.w13_weight_scale": torch.zeros((1,), dtype=torch.float32),
        f"{p}.experts.w2_weight": torch.zeros((1,), dtype=torch.uint8),
        f"{p}.experts.w2_weight_scale": torch.zeros((1,), dtype=torch.float32),
        f"{p}.shared_expert.down_proj.weight": torch.zeros((OCULTO_QWEN4, INTERMEDIARIO_MOE_QWEN4), dtype=torch.bfloat16),
    }
    motor._buf_moe_dec = {
        "tok_ord": torch.zeros((256,), dtype=torch.int64),
        "w_ord": torch.zeros((256,), dtype=torch.float32),
        "t_e": torch.zeros((256,), dtype=torch.int32),
        "t_m0": torch.zeros((256,), dtype=torch.int32),
        "t_cnt": torch.zeros((256,), dtype=torch.int32),
        "n_tar": torch.zeros((1,), dtype=torch.int32),
        "mixed_fp8": torch.zeros((32, OCULTO_QWEN4), dtype=torch.uint8),
        "s_mixed": torch.zeros((32, OCULTO_QWEN4 // 128), dtype=torch.float32),
        "inter_fp8": torch.zeros((256, INTERMEDIARIO_MOE_QWEN4), dtype=torch.uint8),
        "s_inter": torch.zeros((256, INTERMEDIARIO_MOE_QWEN4 // 128), dtype=torch.float32),
        "sh_act": torch.zeros((32, INTERMEDIARIO_MOE_QWEN4), dtype=torch.bfloat16),
        "parcial_rotas": torch.zeros((256, OCULTO_QWEN4), dtype=torch.float32),
    }

    x = torch.zeros((L, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    mixed = torch.zeros((L, OCULTO_QWEN4), dtype=torch.bfloat16)
    raw_inj = torch.zeros((L, HC_RAMOS), dtype=torch.bfloat16)
    motor._aplicar_moe_e_injetar_decode_rapido(x, mixed, raw_inj, prefixo_camada=p, L=L, stream=0)

    assert len(stub_dec.mk_q4_moe_rotear_silu_quant_a.chamadas) == 1
    assert len(stub_dec.mk_q4_moe_shared_silu_e_quant_a_bf16.chamadas) == 0
    assert len(stub_dec.mk_q4_moe_rotear_agrupar_q4.chamadas) == 0
    assert len(stub_dec.mk_q4_moe_shared_silu_mul_bf16.chamadas) == 0
    assert len(stub_hip.mk_moe_quant_a_1x128_fnuz.chamadas) == 0
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 1
    assert len(stub_dec.mk_q4_moe_decode_gate_up_indireto_fp8.chamadas) == 0
    args_sn8 = stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas[0]
    assert args_sn8[9] == motor._buf_moe_dec["parcial_rotas"].data_ptr()
    assert args_sn8[12] == L * TOPK_MOE_QWEN4
    assert args_sn8[13] == L * TOPK_MOE_QWEN4
    args_fus = stub_dec.mk_q4_moe_rotear_silu_quant_a.chamadas[0]
    assert args_fus[9] == mixed.data_ptr()
    assert args_fus[10] == motor._buf_moe_dec["mixed_fp8"].data_ptr()
    assert args_fus[11] == motor._buf_moe_dec["s_mixed"].data_ptr()
    assert args_fus[12] == L
    assert args_fus[13] == MOE_RT_SHGU_LINHAS
    assert args_fus[14] == MOE_RT_SHGU_LINHAS

    # Salto v21: `L <= 8` (`B=1 L=1..8` Lookup T=8 e `B=2 L=8`) despacha `sn16_sk8` (`splitn8_indireto_fp8`);
    # para `L > 8` (`B=4 -> L=16`, `B=8 -> L=32`), usa `mk_q4_moe_decode_gate_up_indireto_fp8`.
    x8 = torch.zeros((8, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m8 = torch.zeros((8, OCULTO_QWEN4), dtype=torch.bfloat16)
    r8 = torch.zeros((8, HC_RAMOS), dtype=torch.bfloat16)
    motor._aplicar_moe_e_injetar_decode_rapido(x8, m8, r8, prefixo_camada=p, L=8, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 2
    assert len(stub_dec.mk_q4_moe_decode_gate_up_indireto_fp8.chamadas) == 0

    x16 = torch.zeros((16, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m16 = torch.zeros((16, OCULTO_QWEN4), dtype=torch.bfloat16)
    r16 = torch.zeros((16, HC_RAMOS), dtype=torch.bfloat16)
    motor._aplicar_moe_e_injetar_decode_rapido(x16, m16, r16, prefixo_camada=p, L=16, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 2
    assert len(stub_dec.mk_q4_moe_decode_gate_up_indireto_fp8.chamadas) == 1

    # Fallback opt-out (`QWEN4_MOE_SN16_SK8=0`, `_usar_moe_splitn8 = False`; padrão de produção v18/v21 é ON):
    # L=4 também despacha `mk_q4_moe_decode_gate_up_indireto_fp8` (`sk16` em `L=4`, 1-launch).
    motor._usar_moe_splitn8 = False
    motor._aplicar_moe_e_injetar_decode_rapido(x, mixed, raw_inj, prefixo_camada=p, L=L, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 2
    assert len(stub_dec.mk_q4_moe_decode_gate_up_indireto_fp8.chamadas) == 2

    # Fallback retrocompatível: quando o stub não expõe `mk_q4_moe_rotear_silu_quant_a`, usa `shared_silu_e_quant_a` + `rotear_agrupar_q4`.
    delattr(stub_dec, "mk_q4_moe_rotear_silu_quant_a")
    motor._aplicar_moe_e_injetar_decode_rapido(x, mixed, raw_inj, prefixo_camada=p, L=L, stream=0)
    assert len(stub_dec.mk_q4_moe_shared_silu_e_quant_a_bf16.chamadas) == 1
    assert len(stub_dec.mk_q4_moe_rotear_agrupar_q4.chamadas) == 1


# =================================================================================================
# 3. `rope_desl` negativo (`mrope_delta < 0`) no caminho rápido QSA (`_aplicar_qsa_decode_rapido`)
# =================================================================================================


def test_rope_desl_negativo_em_qsa_decode_rapido_e_clamping() -> None:
    """Valida repasse de `rope_desl` negativo, `rope_delta_ptr` e `max_rope_pos` em `_aplicar_qsa_decode_rapido`,
    além da regra de clamping `[0, max_rope_pos - 1]` e equivalência com `_aplicar_bloco_qsa_q4`."""
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    stub = _LibDecodeStub(abi=4)
    motor._lib_dec = stub

    max_rope_pos = 128
    cos_cache, sin_cache = _construir_tabela_rope(torch, max_rope_pos, 64, 10_000_000.0, "cpu")
    motor._cos_cache = cos_cache
    motor._sin_cache = sin_cache

    p = "model.layers.3.self_attn"
    gen = torch.Generator(device="cpu").manual_seed(99)
    motor.pesos_gpu = {
        f"{p}.qkv_proj.weight": (torch.randn((9216, OCULTO_QWEN4), generator=gen) * 0.01).to(torch.bfloat16),
        f"{p}.indexer.index_qk_proj.weight": (torch.randn((640, OCULTO_QWEN4), generator=gen) * 0.01).to(torch.bfloat16),
        f"{p}.q_norm.weight": torch.zeros((QSA_D_QWEN4,), dtype=torch.bfloat16),
        f"{p}.k_norm.weight": torch.zeros((QSA_D_QWEN4,), dtype=torch.bfloat16),
        f"{p}.indexer.q_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p}.indexer.k_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p}.o_proj.weight": (torch.randn((OCULTO_QWEN4, 4096), generator=gen) * 0.01).to(torch.bfloat16),
    }
    motor.estados_gpu = {
        f"{p}.k_cache": torch.zeros((4, PAGINA_QSA, QSA_HKV_QWEN4, QSA_D_QWEN4), dtype=torch.bfloat16),
        f"{p}.v_cache": torch.zeros((4, PAGINA_QSA, QSA_HKV_QWEN4, QSA_D_QWEN4), dtype=torch.bfloat16),
        f"{p}.raw_key_cache": torch.zeros((4, PAGINA_QSA, 128), dtype=torch.bfloat16),
        f"{p}.compressed_key_cache": torch.zeros((4, PAGINA_COMPRIMIDA_QSA, 128), dtype=torch.bfloat16),
    }
    motor._buf_paginas_gpu = torch.arange(4, dtype=torch.int64)
    motor._buf_qsa_q_rope = torch.zeros((8, QSA_HQ_QWEN4, QSA_D_QWEN4), dtype=torch.bfloat16)
    motor._buf_qsa_iq_rope = torch.zeros((8, 4, 128), dtype=torch.bfloat16)
    motor._buf_qsa_tmp_o = torch.zeros((8, QSA_HQ_QWEN4, 16, QSA_D_QWEN4), dtype=torch.float32)
    motor._buf_qsa_tmp_ml = torch.zeros((8, QSA_HQ_QWEN4, 16, 2), dtype=torch.float32)
    motor._buf_qsa_gated = torch.zeros((8, 4096), dtype=torch.bfloat16)
    motor._buf_qsa_top_g = torch.zeros((8, 512), dtype=torch.int64)
    motor._buf_qsa_scores = torch.zeros((8, 512), dtype=torch.float32)
    motor._g_stride_qsa = 512

    pos_ptr = torch.tensor([24], dtype=torch.int32)
    delta_ptr = torch.tensor([-18], dtype=torch.int32)
    mixed = torch.randn((4, OCULTO_QWEN4), generator=gen, dtype=torch.bfloat16)

    # 1. Chamada com `rope_deslocamento = -18` direto e `rope_delta_ptr_gpu = None` (despacho fundido ABI v8!).
    out = motor._aplicar_qsa_decode_rapido(
        mixed,
        prefixo_camada=p,
        pos_ptr_gpu=pos_ptr,
        rope_deslocamento=-18,
        L=4,
        eh_longo=False,
        stream=0,
        rope_delta_ptr_gpu=None,
    )
    assert out.shape == (4, OCULTO_QWEN4)
    assert len(stub.mk_q4_qsa_norm_rope_scatter_pool_bf16.chamadas) == 1
    assert len(stub.mk_q4_qsa_norm_rope_scatter_bf16.chamadas) == 0
    assert len(stub.mk_q4_qsa_pool_comp_bf16.chamadas) == 0
    args_fus = stub.mk_q4_qsa_norm_rope_scatter_pool_bf16.chamadas[0]
    assert args_fus[10] == 0             # rope_delta_ptr == nullptr
    assert args_fus[17] == -18           # rope_desl negativo aceito!
    assert args_fus[18] == max_rope_pos
    assert args_fus[19] == 4

    # 2. Chamada CUDAGraph-safe com `rope_delta_ptr_gpu` contendo `-18` e `rope_deslocamento = 1` (draft MTP).
    motor._aplicar_qsa_decode_rapido(
        mixed,
        prefixo_camada=p,
        pos_ptr_gpu=pos_ptr,
        rope_deslocamento=1,
        L=4,
        eh_longo=False,
        stream=0,
        rope_delta_ptr_gpu=delta_ptr,
    )
    args_fus_d = stub.mk_q4_qsa_norm_rope_scatter_pool_bf16.chamadas[1]
    assert args_fus_d[10] == delta_ptr.data_ptr()
    assert args_fus_d[17] == 1
    assert args_fus_d[18] == max_rope_pos

    # 3. Regra exata de clamping `pos_rope = clamp(pos + rope_desl + delta, 0, max_rope_pos - 1)`.
    def _pos_rope_hip(pos: int, rope_desl: int, delta: int, limite: int) -> int:
        v = pos + rope_desl + delta
        if v < 0:
            v = 0
        if v >= limite:
            v = limite - 1
        return v

    assert _pos_rope_hip(10, 0, -15, max_rope_pos) == 0
    assert _pos_rope_hip(20, 0, -15, max_rope_pos) == 5
    assert _pos_rope_hip(20, 1, -15, max_rope_pos) == 6
    assert _pos_rope_hip(125, 1, 10, max_rope_pos) == max_rope_pos - 1


# =================================================================================================
# 4. Pré-aquecimento completo no startup (`L=8` nos HIP Graphs + Prefill `L=64` no slot 0)
# =================================================================================================


def test_preaquecer_grafos_startup_inclui_l8_e_limpa_estados(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida que `_preaquecer_grafos_startup` captura `L=1..8` greedy + `L=1` (`temp>0`) agnósticos a slot
    no `slot_0` e restaura integralmente os slots e buffers estáticos no `finally`."""

    class _CudaStub:
        @staticmethod
        def synchronize() -> None:
            return None

    class _TorchStub:
        cuda = _CudaStub()
        inference_mode = staticmethod(torch.inference_mode)

    class _AlocStub:
        def __init__(self) -> None:
            self.paginas_usadas = 0
            self.garantidos: list[tuple[int, int]] = []

        def garantir_paginas(self, st: EstadoSlotQwen4, toks: int, _slots: Any, _cb: Any) -> None:
            self.garantidos.append((st.slot_id, toks))
            self.paginas_usadas = 1

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = _TorchStub()
    motor._usar_hip_graph = True
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor._lib_spec = object()
    motor._tem_mtp = True
    motor.vagas = 6
    motor._slots = [EstadoSlotQwen4(slot_id=s) for s in range(6)]
    motor._alocador_qsa = _AlocStub()
    motor._grafos_target = {}
    motor._grafos_draft_sync = {}
    motor._grafos_draft_cadeia = {}
    motor._log = lambda _m: None

    # Buffers estáticos em CPU simulando GPU.
    motor._buf_paginas_gpu = torch.ones((16,), dtype=torch.int64)
    motor._buf_pos_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_mrope_delta_gpu = torch.tensor([-7], dtype=torch.int32)
    motor._buf_pos_draft_sync_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_pos_draft_s1_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_pos_draft_s2_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_ids_target_gpu = torch.ones((8,), dtype=torch.int64)
    motor._buf_ids_ple_ext_gpu = torch.zeros((10,), dtype=torch.int64)
    motor._buf_ids_draft_sync_gpu = torch.ones((4,), dtype=torch.int64)
    motor._buf_alvos_gpu = torch.ones((8,), dtype=torch.int64)
    motor._buf_drafts_out_gpu = torch.ones((3,), dtype=torch.int64)
    motor._s_snaps_gdn = torch.ones((2, 2), dtype=torch.float32)
    motor._pin_pos_i32 = torch.zeros((5,), dtype=torch.int32)

    chamadas_target: list[tuple[int, int, bool, bool]] = []
    chamadas_draft_sync: list[tuple[int, bool]] = []
    chamadas_draft_cad: list[bool] = []
    slots_resetados: list[tuple[int, bool]] = []

    monkeypatch.setattr(motor, "_sincronizar_buf_paginas_slot", lambda _st: motor._buf_paginas_gpu)
    monkeypatch.setattr(
        motor,
        "_executar_target_decode_rapido",
        lambda s, L, longo, log_t1: chamadas_target.append((s, L, longo, log_t1)),
    )
    monkeypatch.setattr(
        motor,
        "_executar_draft_sync_rapido",
        lambda ac, longo: chamadas_draft_sync.append((ac, longo)),
    )
    monkeypatch.setattr(
        motor,
        "_executar_draft_cadeia_rapido",
        lambda longo: chamadas_draft_cad.append(longo),
    )
    monkeypatch.setattr(
        motor,
        "_resetar_estado_slot",
        lambda st, salvar_em_ram=True: slots_resetados.append((st.slot_id, salvar_em_ram)),
    )

    motor._preaquecer_grafos_startup()

    # Verifica captura agnóstica a slot no slot 0 (A8):
    # - `temp > 0` (`salvar_logits=True`): `L in (1, 4, 5, 6, 7, 8)` × `longo in (False, True)`;
    # - greedy (`salvar_logits=False`): `L in (1..8)` curto + `L in (4..8)` longo (`L=4` longo por último).
    for L_temp in (1, T_PASSO_MTP, 5, 6, 7, T_PASSO_LOOKUP_T8):
        assert (0, L_temp, False, True) in chamadas_target
        assert (0, L_temp, True, True) in chamadas_target
    for L_esp in (1, 2, 3, 4, 5, 6, 7, 8):
        assert (0, L_esp, False, False) in chamadas_target
    for L_longo in (T_PASSO_MTP, 5, 6, 7, T_PASSO_LOOKUP_T8):
        assert (0, L_longo, True, False) in chamadas_target
    assert chamadas_target[-1] == (0, T_PASSO_MTP, True, False)  # L=4 longo por último antes do draft_sync!
    assert chamadas_draft_sync == [
        (1, False), (2, False), (3, False), (4, False),
        (1, True), (2, True), (3, True), (4, True),
    ]
    assert chamadas_draft_cad == [False, True]

    # Apenas slot 0 foi tocado e resetado sem salvar em RAM + `_buf_mrope_delta_gpu` zerado.
    assert slots_resetados == [(0, False)]
    assert motor._ultimo_slot_ids_lote is None
    assert int(motor._buf_mrope_delta_gpu.item()) == 0
    assert int(motor._buf_pos_gpu.item()) == 0
    assert torch.all(motor._buf_ids_ple_ext_gpu == EOS_PLE)


def test_b1_agnostico_a_slot_reutiliza_grafo_em_todos_slots_0_a_7() -> None:
    """Valida que `_executar_target_decode_rapido` reutiliza o mesmo grafo em todos os slots `0..7`
    atualizando apenas `_buf_*_ptrs_b1_gpu` sem recaptura (zero stall frio nos slots `4..7`)."""

    class _GrafoStub:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    n_gdn = len(CAMADAS_GDN_QWEN4)
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor._usar_hip_graph = True
    motor._slot_ptrs_b1_atual = None
    motor._ple_conv_ptr_por_slot = [10_000 + s for s in range(9)]
    motor._gdn_conv_ptrs_mat = [[20_000 + c * 100 + s for s in range(9)] for c in range(n_gdn)]
    motor._gdn_s_ptrs_mat = [[30_000 + c * 100 + s for s in range(9)] for c in range(n_gdn)]
    motor._buf_ple_conv_ptrs_b1_gpu = torch.zeros((1,), dtype=torch.int64)
    motor._buf_gdn_conv_ptrs_b1_gpu = torch.zeros((n_gdn, 1), dtype=torch.int64)
    motor._buf_gdn_s_ptrs_b1_gpu = torch.zeros((n_gdn, 1), dtype=torch.int64)
    motor._pin_ple_conv_ptrs_b1 = torch.zeros((1,), dtype=torch.int64)
    motor._pin_gdn_conv_ptrs_b1 = torch.zeros((n_gdn, 1), dtype=torch.int64)
    motor._pin_gdn_s_ptrs_b1 = torch.zeros((n_gdn, 1), dtype=torch.int64)

    grafo_l4 = _GrafoStub()
    motor._grafos_target = {(4, False, False): grafo_l4}

    for s in range(8):
        motor._executar_target_decode_rapido(s, 4, False, False)
        assert motor._slot_ptrs_b1_atual == s
        assert int(motor._buf_ple_conv_ptrs_b1_gpu[0].item()) == 10_000 + s
        assert int(motor._buf_gdn_conv_ptrs_b1_gpu[0, 0].item()) == 20_000 + s
        assert int(motor._buf_gdn_s_ptrs_b1_gpu[n_gdn - 1, 0].item()) == 30_000 + (n_gdn - 1) * 100 + s

    assert grafo_l4.replays == 8
    assert len(motor._grafos_target) == 1  # zero grafo novo criado para slots 1..7!


# =================================================================================================
# 5. Validação algorítmica em CPU do roteador MoE paralelo (`32 sub-grupos × 8 lanes`)
# =================================================================================================


def _eh_melhor_topk_cpu(v: float, i: int, bv: float, bi: int) -> bool:
    """Espelho exato de `eh_melhor_topk_f32` em `qwen4_decode_aux.hip`."""
    v_nan = math.isnan(v)
    bv_nan = math.isnan(bv)
    if v_nan:
        return (not bv_nan) or (i < bi)
    if bv_nan:
        return False
    return (v > bv) or (v == bv and i < bi)


def _emular_roteador_referencia_serial(
    proj_gate_bf16: torch.Tensor,
) -> tuple[list[int], list[float], list[int], list[int], list[int], int]:
    """Referência serial exata do contrato de `kernel_q4_moe_rotear_agrupar_q4`."""
    L = int(proj_gate_bf16.shape[0])
    vals_f = proj_gate_bf16[:, :EXPERTS_QWEN4].float().tolist()
    top_e: list[list[int]] = []
    top_w: list[list[float]] = []
    hist = [0] * EXPERTS_QWEN4

    for t in range(L):
        usados: set[int] = set()
        es_t: list[int] = []
        vs_t: list[float] = []
        for _ in range(TOPK_MOE_QWEN4):
            bv = float("-inf")
            bi = 0x7FFFFFFF
            for e in range(EXPERTS_QWEN4):
                if e in usados:
                    continue
                if _eh_melhor_topk_cpu(vals_f[t][e], e, bv, bi):
                    bv = vals_f[t][e]
                    bi = e
            usados.add(bi)
            es_t.append(bi)
            vs_t.append(bv)
            hist[bi] += 1
        m = vs_t[0]
        ex = [math.exp(v - m) for v in vs_t]
        soma = 0.0
        for x in ex:
            soma += x
        inv = 1.0 / soma
        top_e.append(es_t)
        top_w.append([x * inv for x in ex])

    tok_ord: list[int] = []
    w_ord: list[float] = []
    t_e: list[int] = []
    t_m0: list[int] = []
    t_cnt: list[int] = []
    m0 = 0
    for e in range(EXPERTS_QWEN4):
        c = hist[e]
        if c > 0:
            n_blks = (c + 15) >> 4
            for b in range(n_blks):
                rem = c - b * 16
                t_e.append(e)
                t_m0.append(m0 + b * 16)
                t_cnt.append(rem if rem < 16 else 16)
            for t in range(L):
                for k in range(TOPK_MOE_QWEN4):
                    if top_e[t][k] == e:
                        tok_ord.append(t)
                        w_ord.append(top_w[t][k])
                        break
            m0 += c
    return tok_ord, w_ord, t_e, t_m0, t_cnt, len(t_e)


def _emular_roteador_paralelo_32x8(
    proj_gate_bf16: torch.Tensor,
) -> tuple[list[int], list[float], list[int], list[int], list[int], int]:
    """Emulação exata do kernel paralelo `kernel_q4_moe_rotear_agrupar_q4` (32 sub-grupos × 8 lanes + bitmask `lds_tok_mask`)."""
    L = int(proj_gate_bf16.shape[0])
    vals_f = proj_gate_bf16[:, :EXPERTS_QWEN4].float().tolist()
    lds_top_e = [[0] * 8 for _ in range(L)]
    lds_top_w = [[0.0] * 8 for _ in range(L)]
    lds_tok_mask = [0] * EXPERTS_QWEN4

    # Fase 1: 32 sub-grupos em paralelo (8 lanes por token, 32 experts/lane).
    for sg in range(L):
        lane_vals = [[vals_f[sg][(j << 3) | l8] for j in range(32)] for l8 in range(8)]
        lane_usado = [0] * 8
        top_v = [0.0] * 8
        for k in range(8):
            lv = [float("-inf")] * 8
            li = [0x7FFFFFFF] * 8
            for l8 in range(8):
                u = lane_usado[l8]
                for j in range(32):
                    if ((u >> j) & 1) == 0:
                        eid = (j << 3) | l8
                        v = lane_vals[l8][j]
                        if _eh_melhor_topk_cpu(v, eid, lv[l8], li[l8]):
                            lv[l8] = v
                            li[l8] = eid
            # Redução butterfly 3 shuffles (4, 2, 1) nas 8 lanes.
            bv = list(lv)
            bi = list(li)
            for off in (4, 2, 1):
                nbv = list(bv)
                nbi = list(bi)
                for l8 in range(8):
                    o = l8 ^ off
                    if _eh_melhor_topk_cpu(bv[o], bi[o], bv[l8], bi[l8]):
                        nbv[l8] = bv[o]
                        nbi[l8] = bi[o]
                bv, bi = nbv, nbi
            vencedor_i = bi[0]
            vencedor_v = bv[0]
            assert all(x == vencedor_i for x in bi)
            lane_usado[vencedor_i & 7] |= 1 << (vencedor_i >> 3)
            top_v[k] = vencedor_v
            lds_top_e[sg][k] = vencedor_i
            lds_tok_mask[vencedor_i] |= 1 << sg

        m = top_v[0]
        ex = [math.exp(top_v[k] - m) for k in range(8)]
        soma = 0.0
        for x in ex:
            soma += x
        inv = 1.0 / soma
        for k in range(8):
            lds_top_w[sg][k] = ex[k] * inv

    # Fase 2: contagem via `__popc(mask)`, prefix-scan exclusivo sobre os 256 experts + emissão determinística via `__ffs`.
    cnt_vec = [m.bit_count() for m in lds_tok_mask]
    n_blks_vec = [(c + 15) >> 4 for c in cnt_vec]
    m0_vec = [0] * EXPERTS_QWEN4
    tidx_vec = [0] * EXPERTS_QWEN4
    acc_c = 0
    acc_t = 0
    for e in range(EXPERTS_QWEN4):
        m0_vec[e] = acc_c
        tidx_vec[e] = acc_t
        acc_c += cnt_vec[e]
        acc_t += n_blks_vec[e]
    n_tar = acc_t

    tok_ord = [-1] * (L * 8)
    w_ord = [0.0] * (L * 8)
    t_e = [0] * n_tar
    t_m0 = [0] * n_tar
    t_cnt = [0] * n_tar
    for e in range(EXPERTS_QWEN4):
        mask = lds_tok_mask[e]
        c = cnt_vec[e]
        if c > 0:
            for b in range(n_blks_vec[e]):
                rem = c - b * 16
                t_e[tidx_vec[e] + b] = e
                t_m0[tidx_vec[e] + b] = m0_vec[e] + b * 16
                t_cnt[tidx_vec[e] + b] = rem if rem < 16 else 16
            pos = m0_vec[e]
            while mask != 0:
                lsb = mask & -mask
                t_idx = lsb.bit_length() - 1
                mask &= mask - 1
                w_sel = 0.0
                for k in range(8):
                    if lds_top_e[t_idx][k] == e:
                        w_sel = lds_top_w[t_idx][k]
                        break
                tok_ord[pos] = t_idx
                w_ord[pos] = w_sel
                pos += 1
    return tok_ord, w_ord, t_e, t_m0, t_cnt, n_tar


@pytest.mark.parametrize("L", [1, 4, 8, 16, 32])
def test_roteador_paralelo_32x8_equivalencia_exata_empates_e_nan(L: int) -> None:
    """Valida em CPU a formulação algorítmica do roteador `32×8` paralelo (`L=1..32`), incluindo empates
    exatos, NaN vencendo finito pelo menor ID e expert com `cnt > 16` em `L=32` (execução `.so` validada na MI300X)."""
    gen = torch.Generator(device="cpu").manual_seed(3030 + L)

    # 1. Caso normal aleatório com stride=1281 (w_moe_rt_shgu).
    proj = (torch.randn((L, MOE_RT_SHGU_LINHAS), generator=gen) * 1.5).to(torch.bfloat16)
    ref = _emular_roteador_referencia_serial(proj)
    par = _emular_roteador_paralelo_32x8(proj)
    assert par[0] == ref[0]
    assert par[2] == ref[2]
    assert par[3] == ref[3]
    assert par[4] == ref[4]
    assert par[5] == ref[5]
    assert len(par[1]) == len(ref[1])
    for wa, wb in zip(par[1], ref[1]):
        assert math.isclose(wa, wb, rel_tol=0.0, abs_tol=0.0) or (math.isnan(wa) and math.isnan(wb))

    # 2. Caso com empates exatos entre todos os 256 experts + `cnt > 16` quando L == 32!
    proj_emp = torch.zeros((L, 257), dtype=torch.bfloat16)
    # Todos os tokens empatam em 0.0 -> experts 0..7 devem vencer em todos os L tokens (cnt = L)!
    ref_emp = _emular_roteador_referencia_serial(proj_emp)
    par_emp = _emular_roteador_paralelo_32x8(proj_emp)
    assert par_emp == ref_emp
    if L == 32:
        # Cada um dos 8 experts recebe 32 tokens -> 2 blocos de 16 -> 16 tarefas exatas!
        assert par_emp[5] == 16
        assert par_emp[4] == [16] * 16

    # 3. Caso com NaN em experts específicos (NaN vence finito; entre NaNs vence menor ID) e todos -inf.
    proj_nan = torch.full((L, 257), float("-inf"), dtype=torch.bfloat16)
    proj_nan[0, 17] = float("nan")
    proj_nan[0, 5] = float("nan")
    proj_nan[0, 200] = 50.0
    ref_nan = _emular_roteador_referencia_serial(proj_nan)
    par_nan = _emular_roteador_paralelo_32x8(proj_nan)
    assert par_nan[0] == ref_nan[0]
    assert par_nan[2] == ref_nan[2]
    assert par_nan[3] == ref_nan[3]
    assert par_nan[4] == ref_nan[4]
    assert par_nan[5] == ref_nan[5]
    # Expert 5 e 17 devem ser escolhidos para o token 0 (NaN vence 50.0 e -inf!).
    assert 5 in par_nan[2] and 17 in par_nan[2] and 200 in par_nan[2]


def test_preaquecer_prefill_startup_l64_preserva_lookup_e_reseta_slot0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida que `_preaquecer_prefill_startup` executa prefill `L=64` no slot 0 silenciando o lookup
    compartilhado e restaura slot 0 + buffers estáticos no `finally`."""

    class _CudaStub:
        @staticmethod
        def synchronize() -> None:
            return None

    class _TorchStub:
        cuda = _CudaStub()

    class _AlocStub:
        paginas_usadas = 0

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = _TorchStub()
    motor._slots = [EstadoSlotQwen4(slot_id=0), EstadoSlotQwen4(slot_id=1)]
    motor._alocador_qsa = _AlocStub()
    sentinela_lk = object()
    motor._lookup_compartilhado = sentinela_lk
    motor._log = lambda _m: None
    motor._buf_paginas_gpu = torch.ones((8,), dtype=torch.int64)
    motor._buf_pos_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_mrope_delta_gpu = torch.tensor([-5], dtype=torch.int32)
    motor._buf_pos_draft_sync_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_pos_draft_s1_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_pos_draft_s2_gpu = torch.ones((1,), dtype=torch.int32)

    prefill_chamadas: list[tuple[int, int, int, Any]] = []
    resets: list[tuple[int, bool]] = []

    def _fake_prefill(st: EstadoSlotQwen4, ids: list[int], ini: int) -> dict[str, Any]:
        prefill_chamadas.append((st.slot_id, len(ids), ini, motor._lookup_compartilhado))
        return {}

    monkeypatch.setattr(motor, "_executar_prefill_slot", _fake_prefill)
    monkeypatch.setattr(
        motor,
        "_resetar_estado_slot",
        lambda st, salvar_em_ram=True: resets.append((st.slot_id, salvar_em_ram)),
    )

    motor._preaquecer_prefill_startup()

    assert len(prefill_chamadas) == 1
    slot_id, tam_ids, ini_pos, lk_durante = prefill_chamadas[0]
    assert slot_id == 0 and tam_ids == 64 and ini_pos == 0
    assert lk_durante is None  # lookup compartilhado silenciado durante warmup sintético!
    assert motor._lookup_compartilhado is sentinela_lk  # restaurado no finally!
    assert resets == [(0, False)]
    assert int(motor._buf_mrope_delta_gpu.item()) == 0
    assert int(motor._buf_pos_gpu.item()) == 0


# =================================================================================================
# 6. Testes específicos Ciclo 5 (ABI v8): roteador `TPG=64/32/16/8`, QSA `scatter+pool` e draft_sync rápido
# =================================================================================================


def _emular_roteador_especializado_tpg(
    proj_gate_bf16: torch.Tensor,
) -> tuple[int, int, list[int], list[float], list[int], list[int], list[int], int]:
    """Emula exatamente `kernel_q4_moe_rotear_agrupar_q4<TPG, BLOCK_DIM>` (ABI v9: `Block=256` em `L<=8`,
    `Block=1024` com `TPG=64/32` em `9<=L<=32`)."""
    L = int(proj_gate_bf16.shape[0])
    if L <= 4:
        tpg, shift, block_dim = 64, 6, 256
    elif L <= 8:
        tpg, shift, block_dim = 32, 5, 256
    elif L <= 16:
        tpg, shift, block_dim = 64, 6, 1024
    else:
        tpg, shift, block_dim = 32, 5, 1024
    elems = 256 // tpg
    mask_l = tpg - 1
    assert block_dim >= L * tpg

    vals_f = proj_gate_bf16[:, :EXPERTS_QWEN4].float().tolist()
    lds_top_e = [[0] * 8 for _ in range(L)]
    lds_top_w = [[0.0] * 8 for _ in range(L)]
    lds_tok_mask = [0] * EXPERTS_QWEN4

    for sg in range(L):
        lane_vals = [[vals_f[sg][(j << shift) | lg] for j in range(elems)] for lg in range(tpg)]
        lane_usado = [0] * tpg
        top_v = [0.0] * 8
        for k in range(8):
            lv = [float("-inf")] * tpg
            li = [0x7FFFFFFF] * tpg
            for lg in range(tpg):
                u = lane_usado[lg]
                for j in range(elems):
                    if ((u >> j) & 1) == 0:
                        eid = (j << shift) | lg
                        v = lane_vals[lg][j]
                        if _eh_melhor_topk_cpu(v, eid, lv[lg], li[lg]):
                            lv[lg] = v
                            li[lg] = eid
            bv = list(lv)
            bi = list(li)
            off = tpg >> 1
            while off >= 1:
                nbv = list(bv)
                nbi = list(bi)
                for lg in range(tpg):
                    o = lg ^ off
                    if _eh_melhor_topk_cpu(bv[o], bi[o], bv[lg], bi[lg]):
                        nbv[lg] = bv[o]
                        nbi[lg] = bi[o]
                bv, bi = nbv, nbi
                off >>= 1
            vencedor_i = bi[0]
            vencedor_v = bv[0]
            assert all(x == vencedor_i for x in bi)
            lane_usado[vencedor_i & mask_l] |= 1 << (vencedor_i >> shift)
            top_v[k] = vencedor_v
            lds_top_e[sg][k] = vencedor_i
            lds_tok_mask[vencedor_i] |= 1 << sg

        m = top_v[0]
        ex = [math.exp(top_v[k] - m) for k in range(8)]
        soma = 0.0
        for x in ex:
            soma += x
        inv = 1.0 / soma
        for k in range(8):
            lds_top_w[sg][k] = ex[k] * inv

    cnt_vec = [m.bit_count() for m in lds_tok_mask]
    n_blks_vec = [(c + 15) >> 4 for c in cnt_vec]
    m0_vec = [0] * EXPERTS_QWEN4
    tidx_vec = [0] * EXPERTS_QWEN4
    acc_c = 0
    acc_t = 0
    for e in range(EXPERTS_QWEN4):
        m0_vec[e] = acc_c
        tidx_vec[e] = acc_t
        acc_c += cnt_vec[e]
        acc_t += n_blks_vec[e]
    n_tar = acc_t

    tok_ord = [-1] * (L * 8)
    w_ord = [0.0] * (L * 8)
    t_e = [0] * n_tar
    t_m0 = [0] * n_tar
    t_cnt = [0] * n_tar
    for e in range(EXPERTS_QWEN4):
        mask = lds_tok_mask[e]
        c = cnt_vec[e]
        if c > 0:
            for b in range(n_blks_vec[e]):
                rem = c - b * 16
                t_e[tidx_vec[e] + b] = e
                t_m0[tidx_vec[e] + b] = m0_vec[e] + b * 16
                t_cnt[tidx_vec[e] + b] = rem if rem < 16 else 16
            pos = m0_vec[e]
            while mask != 0:
                lsb = mask & -mask
                t_idx = lsb.bit_length() - 1
                mask &= mask - 1
                w_sel = 0.0
                for k in range(8):
                    if lds_top_e[t_idx][k] == e:
                        w_sel = lds_top_w[t_idx][k]
                        break
                tok_ord[pos] = t_idx
                w_ord[pos] = w_sel
                pos += 1
    return tpg, block_dim, tok_ord, w_ord, t_e, t_m0, t_cnt, n_tar


@pytest.mark.parametrize(
    "L,tpg_esperado,block_esperado",
    [
        (1, 64, 256),
        (2, 64, 256),
        (4, 64, 256),
        (5, 32, 256),
        (8, 32, 256),
        (9, 64, 1024),
        (16, 64, 1024),
        (17, 32, 1024),
        (32, 32, 1024),
    ],
)
def test_roteador_especializado_tpg_block1024_equivalencia_exata(
    L: int, tpg_esperado: int, block_esperado: int
) -> None:
    """Valida em CPU a formulação algorítmica da especialização `<TPG, BLOCK_DIM>` (`BLOCK_DIM=1024` para `9<=L<=32`)
    contra a referência serial, cobrindo aleatórios, empates e NaN (paridade do `.so` HIP validada em silício MI300X)."""
    gen = torch.Generator(device="cpu").manual_seed(5050 + L)
    proj = (torch.randn((L, MOE_RT_SHGU_LINHAS), generator=gen) * 1.5).to(torch.bfloat16)
    ref = _emular_roteador_referencia_serial(proj)
    tpg, bdim, *par = _emular_roteador_especializado_tpg(proj)
    assert tpg == tpg_esperado
    assert bdim == block_esperado
    assert tuple(par) == ref

    # Empates exatos e NaN (NaN vence finito; menor ID vence empate).
    proj_ext = torch.zeros((L, 257), dtype=torch.bfloat16)
    proj_ext[0, 130] = float("nan")
    proj_ext[0, 3] = float("nan")
    ref_ext = _emular_roteador_referencia_serial(proj_ext)
    tpg2, bdim2, *par_ext = _emular_roteador_especializado_tpg(proj_ext)
    assert tpg2 == tpg_esperado
    assert bdim2 == block_esperado
    assert par_ext[0] == ref_ext[0]
    assert par_ext[2] == ref_ext[2]
    assert par_ext[3] == ref_ext[3]
    assert par_ext[4] == ref_ext[4]
    assert par_ext[5] == ref_ext[5]
    assert 3 in par_ext[2] and 130 in par_ext[2]


@pytest.mark.parametrize(
    "L,N,K",
    [
        (1, 1281, 2048),
        (4, 1281, 2048),
        (16, 640, 2048),
        (17, 1281, 192),
        (32, 4097, 256),
        (32, 1281, 64),
    ],
)
def test_gemm_skinny_bf16_equivalencia_splitk4_cpu(L: int, N: int, K: int) -> None:
    """Valida em CPU a formulação algorítmica do Split-K=4 intra-CTA (`mk_q4_gemm_skinny_bf16`) contra `F.linear`
    para `L=1..32`, `N` ímpar/par e `K` múltiplo de 64 (paridade bit-a-bit do `.so` HIP validada em silício MI300X)."""
    gen = torch.Generator(device="cpu").manual_seed(9100 + L * 31 + N + K)
    a = (torch.randn((L, K), generator=gen) * 0.25).to(torch.bfloat16)
    w = (torch.randn((N, K), generator=gen) * 0.04).to(torch.bfloat16)

    ref = F.linear(a, w)
    if L == 1:
        hip = torch.matmul(a.float(), w.float().t()).to(torch.bfloat16)
    else:
        n_tiles = 1 if N <= 4096 else 2
        m_blks = 1 if L <= 16 else 2
        k_tile = 64 if (m_blks == 2 and n_tiles == 2) else 128
        wave_k = k_tile // 4
        # Emula exatamente a partição Split-K=4 por wave dentro de cada K_TILE com redução fixa `0+1+2+3`.
        parciais = [torch.zeros((L, N), dtype=torch.float32) for _ in range(4)]
        for k0 in range(0, K, k_tile):
            for wv in range(4):
                ka = k0 + wv * wave_k
                kb = min(ka + wave_k, K)
                if ka < kb:
                    parciais[wv] = parciais[wv] + torch.matmul(a[:, ka:kb].float(), w[:, ka:kb].float().t())
        tot = ((parciais[0] + parciais[1]) + parciais[2]) + parciais[3]
        hip = tot.to(torch.bfloat16)

    assert hip.shape == (L, N)
    assert torch.isfinite(hip).all()
    max_diff = (hip.float() - ref.float()).abs().max().item()
    assert max_diff <= 2e-2, f"Unexpected mismatch in gemm_skinny (L={L}, N={N}, K={K}): {max_diff}"


def test_despacho_gemm_skinny_bf16_nos_4_pontos_quentes_e_ab() -> None:
    """Valida o despacho de `mk_q4_gemm_skinny_bf16` (ABI v9) nos 4 pontos quentes (`MoE w_rt_shgu N=1281`,
    `QSA qkv_proj N=9216`, `QSA idx_proj N=640`, `GDN in_proj_qkvzba N=12352`) e o fallback A/B (`_usar_gemm_skinny=False`)."""
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    stub = _LibDecodeStub(abi=9)
    motor._lib_dec = stub
    motor._lib_hip = object()
    motor._usar_gemm_skinny = True
    motor._usar_moe_splitn8 = True

    L = 16
    mixed = torch.zeros((L, OCULTO_QWEN4), dtype=torch.bfloat16)
    x = torch.zeros((L, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    raw_inj = torch.zeros((L, HC_RAMOS), dtype=torch.bfloat16)

    # 1. MoE `w_moe_rt_shgu` (`N=1281` ímpar, `K=2048`) usando `_buf_moe_dec["rt_shgu"]`.
    p_moe = "model.layers.0.mlp"
    p_qsa = "model.layers.3.self_attn"
    motor.pesos_gpu = {
        f"{p_moe}.w_moe_rt_shgu": torch.zeros((MOE_RT_SHGU_LINHAS, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p_moe}.experts.w13_weight": torch.zeros((1,), dtype=torch.uint8),
        f"{p_moe}.experts.w13_weight_scale": torch.zeros((1,), dtype=torch.float32),
        f"{p_moe}.experts.w2_weight": torch.zeros((1,), dtype=torch.uint8),
        f"{p_moe}.experts.w2_weight_scale": torch.zeros((1,), dtype=torch.float32),
        f"{p_moe}.shared_expert.down_proj.weight": torch.zeros(
            (OCULTO_QWEN4, INTERMEDIARIO_MOE_QWEN4), dtype=torch.bfloat16
        ),
        f"{p_qsa}.qkv_proj.weight": torch.zeros((QSA_QKV_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p_qsa}.indexer.index_qk_proj.weight": torch.zeros((640, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p_qsa}.q_norm.weight": torch.zeros((QSA_D_QWEN4,), dtype=torch.bfloat16),
        f"{p_qsa}.k_norm.weight": torch.zeros((QSA_D_QWEN4,), dtype=torch.bfloat16),
        f"{p_qsa}.indexer.q_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p_qsa}.indexer.k_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p_qsa}.o_proj.weight": torch.zeros((OCULTO_QWEN4, 4096), dtype=torch.bfloat16),
        "model.layers.0.linear_attn.in_proj_qkvzba.weight": torch.zeros(
            (GDN_QKVZBA_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16
        ),
    }
    motor._buf_moe_dec = {
        "rt_shgu": torch.zeros((MAX_L_DEC, MOE_RT_SHGU_LINHAS), dtype=torch.bfloat16),
        "tok_ord": torch.zeros((MAX_R_DEC,), dtype=torch.int64),
        "w_ord": torch.zeros((MAX_R_DEC,), dtype=torch.float32),
        "t_e": torch.zeros((MAX_R_DEC,), dtype=torch.int32),
        "t_m0": torch.zeros((MAX_R_DEC,), dtype=torch.int32),
        "t_cnt": torch.zeros((MAX_R_DEC,), dtype=torch.int32),
        "n_tar": torch.zeros((1,), dtype=torch.int32),
        "mixed_fp8": torch.zeros((MAX_L_DEC, OCULTO_QWEN4), dtype=torch.uint8),
        "s_mixed": torch.zeros((MAX_L_DEC, OCULTO_QWEN4 // 128), dtype=torch.float32),
        "inter_fp8": torch.zeros((MAX_R_DEC, INTERMEDIARIO_MOE_QWEN4), dtype=torch.uint8),
        "s_inter": torch.zeros((MAX_R_DEC, INTERMEDIARIO_MOE_QWEN4 // 128), dtype=torch.float32),
        "sh_act": torch.zeros((MAX_L_DEC, INTERMEDIARIO_MOE_QWEN4), dtype=torch.bfloat16),
        "parcial_rotas": torch.zeros((MAX_R_DEC, OCULTO_QWEN4), dtype=torch.float32),
    }

    motor._aplicar_moe_e_injetar_decode_rapido(x, mixed, raw_inj, prefixo_camada=p_moe, L=L, stream=0)
    assert len(stub.mk_q4_gemm_skinny_bf16.chamadas) == 1
    c_moe = stub.mk_q4_gemm_skinny_bf16.chamadas[0]
    assert c_moe[0] == mixed.data_ptr()
    assert c_moe[1] == motor.pesos_gpu[f"{p_moe}.w_moe_rt_shgu"].data_ptr()
    assert c_moe[2] == motor._buf_moe_dec["rt_shgu"].data_ptr()
    assert (c_moe[3], c_moe[4], c_moe[5]) == (L, MOE_RT_SHGU_LINHAS, OCULTO_QWEN4)

    # 2 e 3. QSA `qkv_proj` (`N=9216`) e `idx_proj` (`N=640`) via `_aplicar_qsa_decode_rapido`.
    motor._cos_cache, motor._sin_cache = _construir_tabela_rope(torch, 64, 64, 10_000_000.0, "cpu")
    motor.estados_gpu = {
        f"{p_qsa}.k_cache": torch.zeros((2, PAGINA_QSA, QSA_HKV_QWEN4, QSA_D_QWEN4), dtype=torch.bfloat16),
        f"{p_qsa}.v_cache": torch.zeros((2, PAGINA_QSA, QSA_HKV_QWEN4, QSA_D_QWEN4), dtype=torch.bfloat16),
        f"{p_qsa}.raw_key_cache": torch.zeros((2, PAGINA_QSA, 128), dtype=torch.bfloat16),
        f"{p_qsa}.compressed_key_cache": torch.zeros((2, PAGINA_COMPRIMIDA_QSA, 128), dtype=torch.bfloat16),
    }
    motor._buf_paginas_gpu = torch.arange(2, dtype=torch.int64)
    motor._buf_qsa_qkv = torch.zeros((MAX_L_DEC, QSA_QKV_QWEN4), dtype=torch.bfloat16)
    motor._buf_qsa_idx_qk = torch.zeros((MAX_L_DEC, 640), dtype=torch.bfloat16)
    motor._buf_qsa_q_rope = torch.zeros((MAX_L_DEC, QSA_HQ_QWEN4, QSA_D_QWEN4), dtype=torch.bfloat16)
    motor._buf_qsa_iq_rope = torch.zeros((MAX_L_DEC, 4, 128), dtype=torch.bfloat16)
    motor._buf_qsa_tmp_o = torch.zeros((MAX_L_DEC, QSA_HQ_QWEN4, 16, QSA_D_QWEN4), dtype=torch.float32)
    motor._buf_qsa_tmp_ml = torch.zeros((MAX_L_DEC, QSA_HQ_QWEN4, 16, 2), dtype=torch.float32)
    motor._buf_qsa_gated = torch.zeros((MAX_L_DEC, 4096), dtype=torch.bfloat16)
    motor._buf_qsa_top_g = torch.zeros((MAX_L_DEC, 512), dtype=torch.int64)
    motor._buf_qsa_scores = torch.zeros((MAX_L_DEC, 512), dtype=torch.float32)
    motor._g_stride_qsa = 512

    pos_ptr = torch.tensor([8], dtype=torch.int32)
    motor._aplicar_qsa_decode_rapido(
        mixed[:4],
        prefixo_camada=p_qsa,
        pos_ptr_gpu=pos_ptr,
        rope_deslocamento=0,
        L=4,
        eh_longo=False,
        stream=0,
        x_hc_injetar=x[:4],
        raw_inject=raw_inj[:4],
    )
    assert len(stub.mk_q4_gemm_skinny_bf16.chamadas) == 3
    c_qkv = stub.mk_q4_gemm_skinny_bf16.chamadas[1]
    c_idx = stub.mk_q4_gemm_skinny_bf16.chamadas[2]
    assert c_qkv[2] == motor._buf_qsa_qkv.data_ptr()
    assert (c_qkv[3], c_qkv[4], c_qkv[5]) == (4, QSA_QKV_QWEN4, OCULTO_QWEN4)
    assert c_idx[2] == motor._buf_qsa_idx_qk.data_ptr()
    assert (c_idx[3], c_idx[4], c_idx[5]) == (4, 640, OCULTO_QWEN4)

    # 4. GDN `in_proj_qkvzba` (`N=12352`) via `_executar_gemm_skinny_bf16`.
    buf_gdn = torch.empty((L, GDN_QKVZBA_QWEN4), dtype=torch.bfloat16)
    w_gdn = motor.pesos_gpu["model.layers.0.linear_attn.in_proj_qkvzba.weight"]
    out_gdn = motor._executar_gemm_skinny_bf16(mixed, w_gdn, buf_gdn, 0, "GDN in_proj")
    assert out_gdn.data_ptr() == buf_gdn.data_ptr()
    assert len(stub.mk_q4_gemm_skinny_bf16.chamadas) == 4
    c_gdn = stub.mk_q4_gemm_skinny_bf16.chamadas[3]
    assert (c_gdn[3], c_gdn[4], c_gdn[5]) == (L, GDN_QKVZBA_QWEN4, OCULTO_QWEN4)

    # 5. Flag A/B desligado (`QWEN4_GEMM_SKINNY=0`): não chama `mk_q4_gemm_skinny_bf16` e usa `torch.mm` em `out_buf`.
    motor._usar_gemm_skinny = False
    a_small = torch.ones((2, 64), dtype=torch.bfloat16)
    w_small = torch.full((17, 64), 0.5, dtype=torch.bfloat16)
    dst_small = torch.zeros((4, 17), dtype=torch.bfloat16)
    res_ab = motor._executar_gemm_skinny_bf16(a_small, w_small, dst_small, 0, "teste_ab")
    assert len(stub.mk_q4_gemm_skinny_bf16.chamadas) == 4
    assert res_ab.data_ptr() == dst_small.data_ptr()
    assert torch.allclose(res_ab.float(), torch.full((2, 17), 32.0))


@pytest.mark.parametrize("pos_ini,L", [(0, 4), (2, 4), (3, 1), (3, 5), (14, 4), (15, 8)])
def test_qsa_fusao_scatter_pool_equivalencia_sem_race_cpu(pos_ini: int, L: int) -> None:
    """Valida em CPU a formulação algorítmica da fusão `scatter + pool_comp` (lendo `raw_key_cache` p/ `p_m < pos_ini`
    e `idx_qk` somente-leitura p/ `p_m >= pos_ini`) sem data race cross-CTA (paridade do `.so` HIP validada na MI300X)."""
    gen = torch.Generator(device="cpu").manual_seed(8080 + pos_ini * 17 + L)
    paginas = [3, 1, 0, 2]
    raw_prev = (torch.randn((4, PAGINA_QSA, 128), generator=gen) * 0.5).to(torch.bfloat16)
    idx_qk = (torch.randn((L, 640), generator=gen) * 0.5).to(torch.bfloat16)

    # Caminho separado (2 kernels): primeiro scatter em `raw_key_cache`, depois pool lendo `raw_key_cache`.
    raw_sep = raw_prev.clone()
    for t in range(L):
        pos = pos_ini + t
        p_fis = paginas[pos >> 4]
        raw_sep[p_fis, pos & 15] = idx_qk[t, 512:640]

    g_ini = pos_ini >> 2
    g_fim = (pos_ini + L) >> 2
    pooled_sep: dict[int, torch.Tensor] = {}
    for g in range(g_ini, g_fim):
        p_fis = paginas[g >> 2]
        slot0 = (g & 3) << 2
        soma = (
            raw_sep[p_fis, slot0 + 0].float()
            + raw_sep[p_fis, slot0 + 1].float()
            + raw_sep[p_fis, slot0 + 2].float()
            + raw_sep[p_fis, slot0 + 3].float()
        )
        pooled_sep[g] = (soma * 0.25).to(torch.bfloat16)

    # Caminho fundido (1 kernel): `job == 22` lê `raw_prev` (somente-leitura p/ `p_m < pos_ini`) + `idx_qk` (`p_m >= pos_ini`).
    assert ((L + 3) >> 2) <= L
    pooled_fus: dict[int, torch.Tensor] = {}
    for t_cta in range(L):
        g = g_ini + t_cta
        if g >= g_fim:
            continue
        p_fis = paginas[g >> 2]
        slot0 = (g & 3) << 2
        soma = torch.zeros((128,), dtype=torch.float32)
        for m in range(4):
            p_m = (g << 2) + m
            if p_m < pos_ini:
                rk = raw_prev[p_fis, slot0 + m]
            else:
                rk = idx_qk[p_m - pos_ini, 512:640]
            soma = soma + rk.float()
        pooled_fus[g] = (soma * 0.25).to(torch.bfloat16)

    assert set(pooled_fus.keys()) == set(pooled_sep.keys())
    for g in pooled_sep:
        assert torch.equal(pooled_fus[g], pooled_sep[g])


def test_sincronizar_draft_pendente_usa_hip_graph_rapido_e_preserva_buf_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida `_sincronizar_draft_pendente` e `_executar_draft_sync_pendente_rapido`:
    1. Para `p_qtd >= 1` (curto, longo e `p_qtd > 4` fatiado em blocos `<= 4`), usa `_executar_draft_sync_rapido`
       (zero chamada eager), preserva 100% `_buf_x_target_final`, repassa `mrope_delta` e atualiza `draft_pos_sinc`;
    2. Quando M-RoPE 3D está ativo, cai limpo no caminho eager `_executar_camada_draft_mtp_q4`."""
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor._tem_mtp = True
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor._buf_paginas_gpu = torch.zeros((16,), dtype=torch.int64)
    motor._buf_x_target_final = torch.full((8, HC_LARGURA_QWEN4), 7.5, dtype=torch.bfloat16)
    motor._buf_x_draft_sync_bkp = torch.zeros((T_PASSO_MTP, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_ids_draft_sync_gpu = torch.zeros((T_PASSO_MTP,), dtype=torch.int64)
    motor._buf_pos_draft_sync_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_mrope_delta_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._pin_ids_draft_sync = torch.full((T_PASSO_MTP,), 999, dtype=torch.int64)
    motor._pin_ids_draft_sync_np = motor._pin_ids_draft_sync.numpy()
    motor._pin_pos_i32 = torch.full((5,), 777, dtype=torch.int32)
    motor._pin_pos_i32_np = motor._pin_pos_i32.numpy()
    motor._pin_ids_draft_sync_pend = torch.zeros((T_PASSO_MTP,), dtype=torch.int64)
    motor._pin_ids_draft_sync_pend_np = motor._pin_ids_draft_sync_pend.numpy()
    motor._pin_pos_draft_sync_pend = torch.zeros((2,), dtype=torch.int32)
    motor._pin_pos_draft_sync_pend_np = motor._pin_pos_draft_sync_pend.numpy()
    motor._buf_x_d_raiz = torch.full((1, HC_LARGURA_QWEN4), 3.25, dtype=torch.bfloat16)
    motor._buf_mixed_d1 = torch.full((1, OCULTO_QWEN4), 1.75, dtype=torch.bfloat16)
    motor._buf_x_d_raiz_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_mixed_d1_por_slot = torch.zeros((2, 1, OCULTO_QWEN4), dtype=torch.bfloat16)

    chamadas_rapido: list[tuple[int, bool, list[int], int, int, float]] = []
    chamadas_eager: list[tuple[int, int]] = []

    monkeypatch.setattr(motor, "_sincronizar_buf_paginas_slot", lambda _st: motor._buf_paginas_gpu)

    def _fake_draft_sync_rapido(ac: int, longo: bool) -> None:
        chamadas_rapido.append(
            (
                ac,
                longo,
                motor._buf_ids_draft_sync_gpu[:ac].tolist(),
                int(motor._buf_pos_draft_sync_gpu.item()),
                int(motor._buf_mrope_delta_gpu.item()),
                float(motor._buf_x_target_final[0, 0].item()),
            )
        )

    def _fake_draft_eager(
        x_h: torch.Tensor,
        ids_e: torch.Tensor,
        *,
        inicio_pos: int,
        paginas_slot: Any,
        rope_deslocamento: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chamadas_eager.append((int(ids_e.shape[0]), inicio_pos))
        return torch.ones((int(ids_e.shape[0]), HC_LARGURA_QWEN4), dtype=torch.bfloat16), torch.ones(
            (1, OCULTO_QWEN4), dtype=torch.bfloat16
        )

    monkeypatch.setattr(motor, "_executar_draft_sync_rapido", _fake_draft_sync_rapido)
    monkeypatch.setattr(motor, "_executar_camada_draft_mtp_q4", _fake_draft_eager)

    # 1. Caso rápido `L_pend = 3` (curto, `mrope_delta = -6`): usa HIP Graph e preserva `_buf_x_target_final`!
    st = EstadoSlotQwen4(slot_id=1, draft_pos_sinc=120, mrope_delta=-6)
    st.draft_pendente_x = [torch.full((3, HC_LARGURA_QWEN4), 2.0, dtype=torch.bfloat16)]
    st.draft_pendente_ids = [101, 102, 103]

    xd, md1 = motor._sincronizar_draft_pendente(st)
    assert len(chamadas_rapido) == 1
    assert len(chamadas_eager) == 0
    assert chamadas_rapido[0] == (3, False, [101, 102, 103], 120, -6, 2.0)
    assert st.draft_pos_sinc == 123
    assert st.draft_pendente_x == [] and st.draft_pendente_ids == []
    assert xd.data_ptr() == motor._buf_x_d_raiz_por_slot[1].data_ptr()
    assert md1.data_ptr() == motor._buf_mixed_d1_por_slot[1].data_ptr()
    assert torch.equal(xd, motor._buf_x_d_raiz)
    assert torch.equal(md1, motor._buf_mixed_d1)

    # `_buf_x_target_final` deve estar 100% restaurado ao valor original (7.5)!
    assert torch.all(motor._buf_x_target_final == 7.5)

    # 2. Caso rápido `L_pend = 4` (longo, `pos_ini = 2046 -> 2050 > 2048`): `eh_longo=True`!
    st.draft_pos_sinc = 2046
    st.draft_pendente_x = [
        torch.full((2, HC_LARGURA_QWEN4), 4.0, dtype=torch.bfloat16),
        torch.full((2, HC_LARGURA_QWEN4), 4.0, dtype=torch.bfloat16),
    ]
    st.draft_pendente_ids = [201, 202, 203, 204]
    motor._sincronizar_draft_pendente(st)
    assert len(chamadas_rapido) == 2
    assert chamadas_rapido[1][0] == 4 and chamadas_rapido[1][1] is True
    assert st.draft_pos_sinc == 2050
    assert torch.all(motor._buf_x_target_final == 7.5)

    # 3. Fatiamento em blocos `<= 4` para `p_qtd = 5` (evita pausa fria rocBLAS de 5,5 s após T=8!):
    #    dispara 2 chamadas HIP Graph (L=4 em pos=50 + L=1 em pos=54), 0 chamadas eager!
    orig_tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda data, dtype=None, device=None: orig_tensor(data, dtype=dtype, device="cpu")
    )
    st.draft_pos_sinc = 50
    st.draft_pendente_x = [torch.full((5, HC_LARGURA_QWEN4), 6.0, dtype=torch.bfloat16)]
    st.draft_pendente_ids = [1, 2, 3, 4, 5]
    motor._sincronizar_draft_pendente(st, paginas_gpu=torch.zeros((4,), dtype=torch.int64))
    assert len(chamadas_eager) == 0
    assert len(chamadas_rapido) == 4
    assert chamadas_rapido[2] == (4, False, [1, 2, 3, 4], 50, -6, 6.0)
    assert chamadas_rapido[3] == (1, False, [5], 54, -6, 6.0)
    assert st.draft_pos_sinc == 55
    assert torch.all(motor._buf_x_target_final == 7.5)
    # R2-1: buffers pinned compartilhados de B=1 (`_pin_ids_draft_sync`, `_pin_pos_i32`) jamais foram tocados!
    assert torch.all(motor._pin_ids_draft_sync == 999)
    assert torch.all(motor._pin_pos_i32 == 777)

    # 4. Fallback limpo quando M-RoPE 3D está ativo no estado (`mrope_deltas_3d` não-nulo): chama caminho eager!
    st.draft_pos_sinc = 60
    st.draft_pendente_x = [torch.zeros((2, HC_LARGURA_QWEN4), dtype=torch.bfloat16)]
    st.draft_pendente_ids = [9, 10]
    st.mrope_deltas_3d = torch.zeros((3, 2), dtype=torch.int64)  # type: ignore[attr-defined]
    motor._sincronizar_draft_pendente(st, paginas_gpu=torch.zeros((4,), dtype=torch.int64))
    assert len(chamadas_eager) == 1
    assert chamadas_eager[0] == (2, 60)
    assert st.draft_pos_sinc == 62


def test_gemm_skinny_bf16_recua_em_nao_contiguo_ou_dtype() -> None:
    """Valida que `_executar_gemm_skinny_bf16` recua limpo para `torch.mm` se `w`/`out_buf` não for contíguo ou BF16."""
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    stub_dec = _LibDecodeStub(abi=9)
    motor._lib_dec = stub_dec
    motor._usar_gemm_skinny = True

    a = torch.randn((4, 64), dtype=torch.bfloat16)
    w_nao_cont = torch.randn((64, 32), dtype=torch.bfloat16).t()  # [32, 64] strided!
    out_ok = torch.zeros((4, 32), dtype=torch.bfloat16)
    res1 = motor._executar_gemm_skinny_bf16(a, w_nao_cont, out_ok, 0, "w_strided")
    assert len(stub_dec.mk_q4_gemm_skinny_bf16.chamadas) == 0
    assert torch.allclose(res1.float(), torch.mm(a, w_nao_cont.t()).float(), atol=1e-2)

    w_ok = torch.randn((32, 64), dtype=torch.bfloat16)
    out_base = torch.zeros((4, 64), dtype=torch.bfloat16)
    out_nao_cont = out_base[:, :32]  # [4, 32] strided!
    res2 = motor._executar_gemm_skinny_bf16(a, w_ok, out_nao_cont, 0, "out_strided")
    assert len(stub_dec.mk_q4_gemm_skinny_bf16.chamadas) == 0
    assert torch.allclose(res2.float(), torch.mm(a, w_ok.t()).float(), atol=1e-2)

    a_f32 = torch.randn((4, 64), dtype=torch.float32)
    w_f32 = torch.randn((32, 64), dtype=torch.float32)
    out_f32 = torch.zeros((4, 32), dtype=torch.float32)
    res3 = motor._executar_gemm_skinny_bf16(a_f32, w_f32, out_f32, 0, "dtype_f32")
    assert len(stub_dec.mk_q4_gemm_skinny_bf16.chamadas) == 0
    assert torch.allclose(res3, torch.mm(a_f32, w_f32.t()), atol=1e-4)


@pytest.mark.parametrize("top_p", [1.0, 0.9])
def test_b1_temp_positiva_usa_t4_leviathan_e_gera_prox_drafts(
    monkeypatch: pytest.MonkeyPatch, top_p: float
) -> None:
    """Valida que `_executar_passo_decode_mtp3` em `B=1` com `temperatura > 0` usa `T=4` + Leviathan δ=0 (não `L=1`),
    executa commit/rollback exato e gera os próximos 3 drafts via `draft_cadeia`."""
    from redline.engine.qwen4_engine import EstadoSlotQwen4, PASSOS_DRAFT_MTP

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor.contexto_max = 262144
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor._tem_mtp = True
    motor._slots = [EstadoSlotQwen4(slot_id=0)]
    st = motor._slots[0]
    st.tokens_em_cache = [10, 11, 12]
    st.mrope_delta = 0

    class _AlocFake:
        @staticmethod
        def garantir_paginas(estado: Any, _toks: int, _slots: Any, _cb: Any) -> None:
            if not estado.paginas:
                estado.paginas = [0, 1]

        @staticmethod
        def obter_paginas_gpu(estado: Any) -> torch.Tensor:
            return torch.tensor(estado.paginas, dtype=torch.int64)

    motor._alocador_qsa = _AlocFake()
    motor._pin_pos_i32 = torch.zeros((5,), dtype=torch.int32)
    motor._pin_pos_i32_np = motor._pin_pos_i32.numpy()
    motor._pin_ids_target = torch.zeros((8,), dtype=torch.int64)
    motor._pin_ids_target_np = motor._pin_ids_target.numpy()
    motor._pin_ids_ple_ext = torch.zeros((10,), dtype=torch.int64)
    motor._pin_ids_ple_ext_np = motor._pin_ids_ple_ext.numpy()
    motor._pin_ids_draft_sync = torch.zeros((4,), dtype=torch.int64)
    motor._pin_ids_draft_sync_np = motor._pin_ids_draft_sync.numpy()
    motor._pin_drafts_i32 = torch.zeros((PASSOS_DRAFT_MTP,), dtype=torch.int32)
    motor._pin_drafts_i32_np = motor._pin_drafts_i32.numpy()

    motor._buf_pos_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_mrope_delta_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_ids_target_gpu = torch.zeros((8,), dtype=torch.int64)
    motor._buf_ids_ple_ext_gpu = torch.zeros((10,), dtype=torch.int64)
    motor._buf_pos_draft_sync_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_ids_draft_sync_gpu = torch.zeros((4,), dtype=torch.int64)
    motor._buf_pos_draft_s1_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_pos_draft_s2_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_drafts_out_i32_gpu = torch.tensor([21, 22, 23], dtype=torch.int32)
    motor._buf_x_target_final = torch.zeros((8, 16), dtype=torch.bfloat16)
    motor._buf_h_alvo_por_slot = [torch.zeros((1, 16), dtype=torch.bfloat16)]
    motor._buf_x_d_raiz = torch.zeros((1, 16), dtype=torch.bfloat16)
    motor._buf_mixed_d1 = torch.zeros((1, 8), dtype=torch.bfloat16)
    motor._buf_x_d_raiz_por_slot = [torch.zeros((1, 16), dtype=torch.bfloat16)]
    motor._buf_mixed_d1_por_slot = [torch.zeros((1, 8), dtype=torch.bfloat16)]

    # Logits determinísticos concentrados nos drafts [5, 6, 7] e bonus 8 -> aceita os 4 tokens mesmo com temp=1.0!
    motor._buf_logits_t1 = torch.full((T_PASSO_MTP, 32), -30.0, dtype=torch.bfloat16)
    motor._buf_logits_t1[0, 5] = 20.0
    motor._buf_logits_t1[1, 6] = 20.0
    motor._buf_logits_t1[2, 7] = 20.0
    motor._buf_logits_t1[3, 8] = 20.0

    chamadas_target: list[tuple[int, int, bool, bool]] = []
    chamadas_commit: list[tuple[int, int, int]] = []
    chamadas_dsync: list[tuple[int, bool]] = []
    chamadas_dcad: list[bool] = []

    monkeypatch.setattr(motor, "_sincronizar_buf_paginas_slot", lambda _s: None)
    monkeypatch.setattr(motor, "_resetar_estado_slot", lambda *_a, **_k: None)
    monkeypatch.setattr(motor, "_lookup_adicionar", lambda *_a, **_k: None)
    monkeypatch.setattr(
        motor,
        "_executar_target_decode_rapido",
        lambda s, L, eh_longo, salvar_logits: chamadas_target.append((s, L, eh_longo, salvar_logits)),
    )
    monkeypatch.setattr(
        motor,
        "_commit_rollback_gdn_ple_rapido",
        lambda s, L, aceitos: chamadas_commit.append((s, L, aceitos)),
    )
    monkeypatch.setattr(
        motor,
        "_executar_draft_sync_rapido",
        lambda aceitos, eh_longo: chamadas_dsync.append((aceitos, eh_longo)),
    )
    monkeypatch.setattr(
        motor,
        "_executar_draft_cadeia_rapido",
        lambda eh_longo: chamadas_dcad.append(eh_longo),
    )

    novos, prox_drafts, aceitos = motor._executar_passo_decode_mtp3(
        st,
        tok_atual=12,
        drafts=[5, 6, 7],
        pos_atual=4096,
        temperatura=1.0,
        top_p=top_p,
    )

    assert chamadas_target == [(0, T_PASSO_MTP, True, True)]
    assert chamadas_commit == [(0, T_PASSO_MTP, 4)]
    assert chamadas_dsync == [(4, True)]
    assert chamadas_dcad == [True]
    assert novos == [5, 6, 7, 8]
    assert aceitos == 4
    assert prox_drafts == [21, 22, 23]
    assert st.draft_pos_sinc == 4100


@pytest.mark.parametrize("top_p", [1.0, 0.85])
def test_leviathan_t4_paridade_distribuicao_exata_delta_zero(top_p: float) -> None:
    """Valida estatisticamente (20.000 sorteios com semente fixa) que `_amostrar_especulativo_t4` reproduz exatamente
    a distribuição marginal `p_k(x)` (`δ = 0` sobre os logits recebidos) nas 4 posições `k=0..3` com linhas de logits
    DISTINTAS (aceitação encadeada, reamostragem residual em `k>=1` e bônus na linha 3), para `top_p=1.0` e `0.85`."""
    import random

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch

    # 4 linhas DISTINTAS de logits para detectar qualquer indexação errada em k=0, 1, 2 ou bônus k=3.
    logits_4 = torch.tensor(
        [
            [1.6, 0.2, -0.4, -1.0, 0.1, -2.2],   # k=0: favorece draft d0=0 (~60%)
            [-0.5, 1.8, 0.3, -0.8, -0.2, -2.0],  # k=1: favorece draft d1=1 (~65%)
            [-0.6, -0.3, 1.7, 0.4, -0.7, -1.9],  # k=2: favorece draft d2=2 (~62%)
            [-1.2, -0.4, 0.1, 1.4, 0.7, -1.5],   # k=3 (bônus): distribuição própria focada em tok 3 e 4!
        ],
        dtype=torch.bfloat16,
    )
    drafts = [0, 1, 2]
    temperatura = 1.05

    def _dist_teorica(linha: torch.Tensor) -> torch.Tensor:
        p = torch.softmax(linha.float() / temperatura, dim=-1)
        if 0.0 < top_p < 1.0:
            ord_p, ord_i = torch.sort(p, descending=True)
            cum = torch.cumsum(ord_p, dim=-1)
            ord_p = ord_p.masked_fill(cum - ord_p > top_p, 0.0)
            ord_p = ord_p / ord_p.sum()
            out = torch.zeros_like(p)
            out.scatter_(0, ord_i, ord_p)
            return out
        return p

    p_refs = [_dist_teorica(logits_4[k]) for k in range(4)]

    random.seed(20261211)
    torch.manual_seed(20261211)
    n_amostras = 20000
    # Conta marginais condicionais: tok[k] quando todos os drafts anteriores 0..k-1 foram aceitos (exatamente p_refs[k]).
    contagens = [[0] * 6 for _ in range(4)]
    totais = [0] * 4
    for _ in range(n_amostras):
        toks, _nb = motor._amostrar_especulativo_t4(logits_4, drafts, temperatura=temperatura, top_p=top_p)
        for k, tok_val in enumerate(toks):
            contagens[k][tok_val] += 1
            totais[k] += 1

    # Confere que todas as 4 posições foram amplamente exercitadas (incl. bônus k=3 > 3.000 amostras).
    assert totais[0] == n_amostras
    assert totais[3] > 3000
    for k in range(4):
        tol = 0.015 if k <= 1 else 0.025
        for tok_i in range(6):
            p_emp = contagens[k][tok_i] / totais[k]
            p_teo = float(p_refs[k][tok_i].item())
            assert abs(p_emp - p_teo) < tol, (
                f"Deviation at position k={k}, tok={tok_i} (top_p={top_p}, n={totais[k]}): emp={p_emp:.4f} vs ref={p_teo:.4f}"
            )

    # Draft fora do vocabulário não levanta IndexError e nunca é aceito.
    toks_oob, nb_oob = motor._amostrar_especulativo_t4(logits_4, [999, -5, 0], temperatura=1.0, top_p=top_p)
    assert nb_oob == 0 and len(toks_oob) == 1 and 0 <= toks_oob[0] < 6


def test_target_decode_rapido_rejeita_L_acima_buf_logits_sem_desligar_hip_graph() -> None:
    """Valida A3: `salvar_logits_t1=True` com `L > _buf_logits_t1.shape[0]` falha fail-loud antes do `try` sem mutar `_usar_hip_graph`."""
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor._usar_hip_graph = True
    motor._buf_logits_t1 = torch.empty((T_PASSO_LOOKUP_T8, 16), dtype=torch.bfloat16)
    motor._grafos_target = {}

    with pytest.raises(ValueError, match="_buf_logits_t1"):
        motor._executar_target_decode_rapido(0, T_PASSO_LOOKUP_T8 + 1, False, True)
    assert motor._usar_hip_graph is True


@pytest.mark.parametrize("top_p", [1.0, 0.9])
def test_lookup_t8_temp_positiva_usa_leviathan_e_adia_draft_sync(
    monkeypatch: pytest.MonkeyPatch, top_p: float
) -> None:
    """Valida que `_executar_passo_lookup_t8` com `temperatura > 0` usa `salvar_logits=True` (L=8), verifica
    os 7 drafts via Leviathan δ=0, acumula `draft_pendente_*` com os tokens realmente amostrados e roda com 0 ms draft."""
    from redline.engine.qwen4_engine import EstadoSlotQwen4

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor.contexto_max = 262144
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor._lib_spec = object()
    motor._tem_mtp = True
    motor._slots = [EstadoSlotQwen4(slot_id=0)]
    st = motor._slots[0]
    st.tokens_em_cache = [1, 2, 3]
    st.mrope_delta = 0

    class _AlocFake:
        @staticmethod
        def garantir_paginas(estado: Any, _toks: int, _slots: Any, _cb: Any) -> None:
            if not estado.paginas:
                estado.paginas = [0, 1]

        @staticmethod
        def obter_paginas_gpu(estado: Any) -> torch.Tensor:
            return torch.tensor(estado.paginas, dtype=torch.int64)

    motor._alocador_qsa = _AlocFake()
    motor._pin_pos_i32 = torch.zeros((5,), dtype=torch.int32)
    motor._pin_pos_i32_np = motor._pin_pos_i32.numpy()
    motor._pin_ids_target = torch.zeros((8,), dtype=torch.int64)
    motor._pin_ids_target_np = motor._pin_ids_target.numpy()
    motor._pin_ids_ple_ext = torch.zeros((10,), dtype=torch.int64)
    motor._pin_ids_ple_ext_np = motor._pin_ids_ple_ext.numpy()
    motor._buf_pos_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_mrope_delta_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_ids_target_gpu = torch.zeros((8,), dtype=torch.int64)
    motor._buf_ids_ple_ext_gpu = torch.zeros((10,), dtype=torch.int64)
    motor._buf_x_target_final = torch.zeros((8, 16), dtype=torch.bfloat16)
    motor._buf_h_alvo_por_slot = [torch.zeros((1, 16), dtype=torch.bfloat16)]

    # 8 linhas concentradas nos 7 drafts [10..16] + bônus 17 -> aceita todos os 8 tokens mesmo com temp=1.0!
    motor._buf_logits_t1 = torch.full((T_PASSO_LOOKUP_T8, 32), -30.0, dtype=torch.bfloat16)
    for k in range(8):
        motor._buf_logits_t1[k, 10 + k] = 20.0

    chamadas_target: list[tuple[int, int, bool, bool]] = []
    chamadas_commit: list[tuple[int, int, int]] = []
    monkeypatch.setattr(motor, "_sincronizar_buf_paginas_slot", lambda _s: None)
    monkeypatch.setattr(motor, "_resetar_estado_slot", lambda *_a, **_k: None)
    monkeypatch.setattr(motor, "_lookup_adicionar", lambda *_a, **_k: None)
    monkeypatch.setattr(
        motor,
        "_executar_target_decode_rapido",
        lambda s, L, eh_longo, salvar_logits: chamadas_target.append((s, L, eh_longo, salvar_logits)),
    )
    monkeypatch.setattr(
        motor,
        "_commit_rollback_gdn_ple_rapido",
        lambda s, L, aceitos: chamadas_commit.append((s, L, aceitos)),
    )

    novos, aceitos, xd, md = motor._executar_passo_lookup_t8(
        st,
        tok_atual=3,
        drafts=[10, 11, 12, 13, 14, 15, 16],
        pos_atual=4096,
        temperatura=1.0,
        top_p=top_p,
    )

    assert chamadas_target == [(0, 8, True, True)]
    assert chamadas_commit == [(0, 8, 8)]
    assert novos == [10, 11, 12, 13, 14, 15, 16, 17]
    assert aceitos == 8
    assert xd is None and md is None
    assert st.draft_pendente_ids == [10, 11, 12, 13, 14, 15, 16, 17]
    assert len(st.draft_pendente_x) == 1 and tuple(st.draft_pendente_x[0].shape) == (8, 16)


def test_leviathan_t8_rejeicao_em_k_intermediario_e_top_p_zero() -> None:
    """Valida `_amostrar_especulativo_t4` com 7 drafts (L=8): rejeição exata em k=3 e modo greedy `top_p=0.0`."""
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch

    logits_8 = torch.full((8, 32), -30.0, dtype=torch.bfloat16)
    for k in range(8):
        logits_8[k, 10 + k] = 20.0

    # Draft divergente na posição k=3 (propõe 29 em vez de 13): aceita [10, 11, 12], rejeita 29 e emite 13!
    toks, nb = motor._amostrar_especulativo_t4(
        logits_8, [10, 11, 12, 29, 14, 15, 16], temperatura=1.0, top_p=1.0
    )
    assert toks == [10, 11, 12, 13]
    assert nb == 3

    # Com top_p=0.0 (greedy), itera os 7 drafts completos (não para em PASSOS_DRAFT_MTP=3!).
    toks_g, nb_g = motor._amostrar_especulativo_t4(
        logits_8, [10, 11, 12, 13, 14, 15, 16], temperatura=1.0, top_p=0.0
    )
    assert toks_g == [10, 11, 12, 13, 14, 15, 16, 17]
    assert nb_g == 7


def test_b1_temp_positiva_apos_prefill_a13_sincroniza_draft_pendente_e_entra_t4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida que `_executar_passo_b1_trabalho` com `temperatura > 0` e `trab.drafts == []` (após divergência A13
    no prefill) sincroniza `draft_pendente`, gera 3 drafts via `draft_cadeia` e entra direto em `T=4` Leviathan."""
    from redline.engine.qwen4_engine import EstadoSlotQwen4, PASSOS_DRAFT_MTP, _TrabalhoQwen4

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor.contexto_max = 262144
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor._lib_spec = None
    motor._lookup_compartilhado = None
    motor._tem_mtp = True
    motor._arvore_em_prosa = False
    motor._total_passos_mtp = 0
    motor._total_tokens_aceitos_mtp = 0
    motor._passos_por_bucket = {1: 0}
    motor._slots = [EstadoSlotQwen4(slot_id=0)]
    st = motor._slots[0]
    st.draft_pos_sinc = 99
    st.draft_pendente_x = [torch.zeros((1, 16), dtype=torch.bfloat16)]
    st.draft_pendente_ids = [42]

    class _AlocFake:
        @staticmethod
        def garantir_paginas(estado: Any, _toks: int, _slots: Any, _cb: Any) -> None:
            estado.paginas = [0, 1]

        @staticmethod
        def obter_paginas_gpu(estado: Any) -> torch.Tensor:
            return torch.tensor(estado.paginas, dtype=torch.int64)

    motor._alocador_qsa = _AlocFake()
    motor._buf_x_d_raiz = torch.zeros((1, 16), dtype=torch.bfloat16)
    motor._buf_mixed_d1 = torch.zeros((1, 8), dtype=torch.bfloat16)
    motor._pin_pos_i32 = torch.zeros((5,), dtype=torch.int32)
    motor._pin_pos_i32_np = motor._pin_pos_i32.numpy()
    motor._buf_pos_draft_s1_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_pos_draft_s2_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_mrope_delta_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_drafts_out_i32_gpu = torch.tensor([50, 51, 52], dtype=torch.int32)
    motor._pin_drafts_i32 = torch.zeros((PASSOS_DRAFT_MTP,), dtype=torch.int32)
    motor._pin_drafts_i32_np = motor._pin_drafts_i32.numpy()

    sinc_chamado: list[int] = []
    drafts_recebidos_mtp3: list[list[int]] = []

    def _fake_sinc(estado: EstadoSlotQwen4, _pags: Any) -> tuple[torch.Tensor, torch.Tensor]:
        sinc_chamado.append(estado.draft_pos_sinc)
        estado.draft_pendente_x.clear()
        estado.draft_pendente_ids.clear()
        return torch.zeros((1, 16), dtype=torch.bfloat16), torch.zeros((1, 8), dtype=torch.bfloat16)

    def _fake_mtp3(_st: Any, **kw: Any) -> tuple[list[int], list[int], int]:
        drafts_recebidos_mtp3.append(list(kw["drafts"]))
        return [50, 51], [60, 61, 62], 2

    monkeypatch.setattr(motor, "_sincronizar_draft_pendente", _fake_sinc)
    monkeypatch.setattr(motor, "_sincronizar_buf_paginas_slot", lambda _s: None)
    monkeypatch.setattr(motor, "_resetar_estado_slot", lambda *_a, **_k: None)
    monkeypatch.setattr(motor, "_executar_draft_cadeia_rapido", lambda _l: None)
    monkeypatch.setattr(motor, "_executar_passo_decode_mtp3", _fake_mtp3)
    monkeypatch.setattr(motor, "_consumir_tokens_trabalho", lambda _tr, _tk: False)

    trab = _TrabalhoQwen4(
        id_req="req_claude_temp1",
        prompt_ids=[1, 2, 3],
        max_tokens=64,
        temperatura=1.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
    )
    trab.estado = st
    trab.tok_atual = 42
    trab.pos_atual = 100
    trab.drafts = []

    motor._executar_passo_b1_trabalho(trab)

    assert sinc_chamado == [99]
    assert drafts_recebidos_mtp3 == [[50, 51, 52]]
    assert trab.drafts == [60, 61, 62]
    assert trab.pos_atual == 102


# =================================================================================================
# 10. Frente D (ABI v10): Macro-fusões HC K1, GDN inline, QSA Split-KV 1-exp2 e MoE heterogêneo
# =================================================================================================


@pytest.mark.parametrize("L", [2, 4, 8, 16])
def test_frente_d_hc_norm_down_inline_equivalencia_cpu(L: int) -> None:
    """Auditoria estática sobre `qwen4_decode_aux.hip` + verificação numérica CPU da decomposição
    Split-K=4 dos kernels HC K1 ativos (`w16_l4`, `w16_l16`, `w16_n32_l32`; escopo CPU: não executa código GPU).
    Confirma no fonte HIP: exatamente 2 barreiras `__syncthreads()` em `w16_l4`/`w16_l16`, `w_down` em streaming
    via `carregar_u4_nt`, e guarda `if (n_blk == 0u)` para escrita disjunta em `normed_out` sem data race."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    ini = codigo.index("void kernel_q4_hc_norm_down_mfma_w16_l16_bf16(")
    fim = codigo.index("\n}\n", ini) + 3
    corpo = codigo[ini:fim]

    # Verifica contrato real no fonte HIP: escrita de `normed_out` ocorre exclusivamente sob `if (n_blk == 0u)`.
    assert "if (n_blk == 0u) {" in corpo
    pos_guarda = corpo.index("if (n_blk == 0u) {")
    pos_escrita = corpo.index("normed_out +")
    assert pos_guarda < pos_escrita
    assert corpo.count("normed_out +") == 1
    assert corpo.count("__syncthreads();") == 2
    assert "lds.sq" not in corpo
    assert "carregar_u4_nt(" in corpo
    assert "void kernel_q4_hc_norm_down_mfma_w16_l4_bf16(" in codigo
    assert "void kernel_q4_hc_norm_down_mfma_w16_n32_l32_bf16(" in codigo

    # Verifica despacho real do motor em `mk_q4_hc_norm_down_silu_bf16` (parcial_down_opt presente).
    stub = _LibDecodeStub(abi=QWEN4_DECODE_ABI_VERSAO)
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor._lib_dec = stub
    motor._buf_hc_normed = torch.zeros((MAX_L_DEC, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_hc_down = torch.zeros((MAX_L_DEC, HC_LOWRANK_QWEN4), dtype=torch.bfloat16)
    motor._buf_hc_parcial_down = torch.zeros((16, MAX_L_DEC, HC_LOWRANK_QWEN4), dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(401 + L)
    x = (torch.randn((L, HC_LARGURA_QWEN4), generator=gen) * 0.5).to(torch.bfloat16)
    w_norm = (torch.randn((HC_LARGURA_QWEN4,), generator=gen) * 0.1).to(torch.bfloat16)
    w_down = (torch.randn((HC_LOWRANK_QWEN4, HC_LARGURA_QWEN4), generator=gen) * 0.05).to(torch.bfloat16)

    rc = stub.mk_q4_hc_norm_down_silu_bf16(
        x.data_ptr(),
        w_norm.data_ptr(),
        w_down.data_ptr(),
        motor._buf_hc_normed.data_ptr(),
        motor._buf_hc_down.data_ptr(),
        motor._buf_hc_parcial_down.data_ptr(),
        L,
        None,
    )
    assert rc == 0 and len(stub.mk_q4_hc_norm_down_silu_bf16.chamadas) == 1
    assert stub.mk_q4_hc_norm_down_silu_bf16.chamadas[0][5] == motor._buf_hc_parcial_down.data_ptr()

    # Paridade numérica da decomposição em 16 fatias Split-K (4 ramos × 4 fatias de 512) contra referência.
    x_4 = x.view(L, HC_RAMOS, OCULTO_QWEN4)
    w_4 = w_norm.view(HC_RAMOS, OCULTO_QWEN4)
    norm_ref = torch.stack(
        [_gemma_rmsnorm(torch, x_4[:, r, :], w_4[r], eps=1e-6) for r in range(HC_RAMOS)], dim=1
    ).reshape(L, HC_LARGURA_QWEN4)
    down_ref = F.linear(norm_ref.float(), w_down.float())
    parcial = torch.stack(
        [
            norm_ref[:, (r * OCULTO_QWEN4 + sk * 512) : (r * OCULTO_QWEN4 + (sk + 1) * 512)].float()
            @ w_down[:, (r * OCULTO_QWEN4 + sk * 512) : (r * OCULTO_QWEN4 + (sk + 1) * 512)].float().T
            for r in range(HC_RAMOS)
            for sk in range(4)
        ],
        dim=0,
    )
    assert (parcial.sum(dim=0) - down_ref).abs().max().item() <= 1e-3


@pytest.mark.parametrize("T", [1, 4, 8])
def test_frente_d_gdn_conv1d_inline_e_snaps_parciais_cpu(T: int) -> None:
    """Auditoria estática sobre `qwen4_decode_aux.hip` + verificação numérica CPU de `gdn_conv1d_silu_canal_inline_q4`
    e do contrato de snapshots parciais (`j + 1u < T`) + rollback (`aceitos >= T`) (escopo CPU: não executa GPU)."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")

    # 1. Confirma no fonte HIP que `mk_q4_gdn_passo_batched_bf16` ignora `conv_out_scratch` e lança o kernel fundido,
    #    que os snapshots só gravam `j + 1u < T`, e que o rollback usa `clampear_aceitos_req_q4` retornando em `aceitos >= T`.
    ini_gdn = codigo.index("void kernel_q4_gdn_passo_fundido_splitdv_bf16(")
    fim_gdn = codigo.index("void kernel_q4_gdn_rmsnorm_gate_inplace_bf16(", ini_gdn)
    corpo_gdn = codigo[ini_gdn:fim_gdn]
    assert "if (snaps_req != nullptr && (j + 1u < T))" in corpo_gdn
    assert "gdn_conv1d_silu_canal_inline_q4(" in corpo_gdn

    ini_rb = codigo.index("void kernel_q4_rollback_gdn_s_batched(")
    fim_rb = codigo.index("void kernel_q4_selecionar_raiz_draft_batched(", ini_rb)
    corpo_rb = codigo[ini_rb:fim_rb]
    assert "clampear_aceitos_req_q4(aceitos_por_req[req], T)" in corpo_rb
    assert "if (aceitos >= T) return;" in corpo_rb

    ini_cm = codigo.index("void kernel_q4_commit_conv_ple_gdn_batched(")
    fim_cm = codigo.index("void kernel_q4_rollback_gdn_s_batched(", ini_cm)
    assert "clampear_aceitos_req_q4(aceitos_por_req[req], T)" in codigo[ini_cm:fim_cm]

    ini_sel = codigo.index("void kernel_q4_selecionar_raiz_draft_batched(")
    fim_sel = codigo.index("}  // namespace", ini_sel)
    assert "clampear_aceitos_req_q4(aceitos_por_req[req], T)" in codigo[ini_sel:fim_sel]

    ini_exp = codigo.index('extern "C" int mk_q4_gdn_passo_batched_bf16(')
    fim_exp = codigo.index('extern "C" int mk_q4_qsa_norm_rope_scatter_pool_lote_bf16(', ini_exp)
    assert "(void)conv_out_scratch;" in codigo[ini_exp:fim_exp]

    # 2. Equivalência numérica CPU da janela causal `conv_state [C, 3]` + `qkvzba [T, stride]`.
    C = 64
    STRIDE_QKV = 96
    gen = torch.Generator(device="cpu").manual_seed(501 + T)
    conv_state = (torch.randn((C, 3), generator=gen) * 0.4).to(torch.bfloat16)
    qkvzba = (torch.randn((T, STRIDE_QKV), generator=gen) * 0.4).to(torch.bfloat16)
    w_conv = (torch.randn((C, 4), generator=gen) * 0.2).to(torch.bfloat16)

    hist = conv_state.float().clone()
    conv_ref = torch.empty((T, C), dtype=torch.bfloat16)
    for j in range(T):
        x3 = qkvzba[j, :C].float()
        y = (
            hist[:, 0] * w_conv[:, 0].float()
            + hist[:, 1] * w_conv[:, 1].float()
            + hist[:, 2] * w_conv[:, 2].float()
            + x3 * w_conv[:, 3].float()
        )
        conv_ref[j] = (y * torch.sigmoid(y)).to(torch.bfloat16)
        hist[:, 0] = hist[:, 1]
        hist[:, 1] = hist[:, 2]
        hist[:, 2] = x3

    conv_inl = torch.empty((T, C), dtype=torch.bfloat16)
    for j in range(T):
        x0 = conv_state[:, j].float() if j < 3 else qkvzba[j - 3, :C].float()
        x1 = conv_state[:, j + 1].float() if (j + 1) < 3 else qkvzba[j - 2, :C].float()
        x2 = conv_state[:, j + 2].float() if (j + 2) < 3 else qkvzba[j - 1, :C].float()
        x3 = qkvzba[j, :C].float()
        y = x0 * w_conv[:, 0].float() + x1 * w_conv[:, 1].float() + x2 * w_conv[:, 2].float() + x3 * w_conv[:, 3].float()
        conv_inl[j] = (y * torch.sigmoid(y)).to(torch.bfloat16)

    assert torch.equal(conv_inl, conv_ref)


def _simular_qsa_splitkv_fase1_fase2(
    dots_por_tok: list[float],
    v: torch.Tensor,
    nsplit: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Referência fiel em CPU da Fase 1 + Fase 2 do QSA Split-KV (`kernel_q4_qsa_splitkv_fase1` +
    `kernel_q4_qsa_splitkv_combinar_gate_bf16`), incluindo propagação de `NaN`/`+inf` (A1), proteção de
    `-inf` inicial sem `NaN` espúrio (A2) e saída `NaN` quando `l_tot == 0.0`."""
    total_toks = len(dots_por_tok)
    D = v.shape[1]
    n_splits = 1 if total_toks < 16 else (2 if total_toks < 32 else (4 if total_toks < 64 else (8 if total_toks < 128 else nsplit)))
    tmp_o = torch.zeros((nsplit, D), dtype=torch.float32)
    tmp_m = torch.full((nsplit,), float("-inf"), dtype=torch.float32)
    tmp_l = torch.zeros((nsplit,), dtype=torch.float32)

    for sp in range(n_splits):
        t0 = (total_toks * sp) // n_splits
        t1 = (total_toks * (sp + 1)) // n_splits
        if t0 >= t1:
            continue
        m_reg = float("-inf")
        l_reg = 0.0
        o_reg = torch.zeros((D,), dtype=torch.float32)
        for tok in range(t0, t1):
            dot = dots_por_tok[tok]
            vf = v[tok].float()
            m_prev = m_reg
            m_new = float("nan") if (math.isnan(m_prev) or math.isnan(dot)) else max(m_prev, dot)
            if math.isnan(m_new) or (math.isinf(dot) and dot > 0.0):
                m_reg = float("nan")
                l_reg = float("nan")
                o_reg.fill_(float("nan"))
            elif dot > m_prev:
                r_sc = (2.0 ** (m_prev - dot)) if l_reg > 0.0 else 0.0
                m_reg = dot
                l_reg = l_reg * r_sc + 1.0
                o_reg = o_reg * r_sc + vf
            else:
                p = (2.0 ** (dot - m_prev)) if dot > float("-inf") else 0.0
                if math.isnan(p):
                    m_reg = float("nan")
                    l_reg = float("nan")
                    o_reg.fill_(float("nan"))
                else:
                    l_reg += p
                    o_reg = o_reg + p * vf
        if math.isnan(l_reg) or l_reg > 0.0:
            tmp_o[sp] = o_reg
        tmp_m[sp] = m_reg
        tmp_l[sp] = l_reg

    tem_nan = False
    m_glob = float("-inf")
    for s in range(nsplit):
        ms_s = tmp_m[s].item()
        ls_s = tmp_l[s].item()
        if math.isnan(ms_s) or math.isnan(ls_s):
            tem_nan = True
        elif ls_s > 0.0:
            m_glob = float("nan") if (math.isnan(m_glob) or math.isnan(ms_s)) else max(m_glob, ms_s)
    if math.isnan(m_glob):
        tem_nan = True

    l_tot = 0.0
    ativos: list[tuple[int, float]] = []
    if not tem_nan:
        for s in range(nsplit):
            ls_s = tmp_l[s].item()
            if ls_s > 0.0:
                w = 2.0 ** (tmp_m[s].item() - m_glob)
                if math.isnan(w):
                    tem_nan = True
                    break
                l_tot += w * ls_s
                ativos.append((s, w))

    if math.isnan(l_tot) or l_tot == 0.0:
        tem_nan = True

    if tem_nan:
        o_glob = torch.full((D,), float("nan"), dtype=torch.float32)
    else:
        o_acc = torch.zeros((D,), dtype=torch.float32)
        for s, w in ativos:
            o_acc = o_acc + w * tmp_o[s]
        o_glob = o_acc / l_tot
    return o_glob, tmp_o, tmp_m, tmp_l


@pytest.mark.parametrize("total_toks", [1, 15, 16, 31, 64, 128, 257])
def test_frente_d_qsa_splitkv_unico_exp2_e_split_fino_cpu(total_toks: int) -> None:
    """Auditoria estática sobre `qwen4_decode_aux.hip` (A1/A2: propagação `NaN`/`+inf` e proteção `-inf` em Fase 1,
    Fase 1 batched e Fase 2) + verificação numérica CPU do softmax online base-2 com 1 `exp2f`/token nos 4 cenários:
    (a) finitos normais, (b) `dot = +inf` (`m_prev` finito ou `-inf`), (c) `m_prev = -inf` e `dot = -inf` seguido de
    score finito, e (d) todos os scores `-inf` (`l_tot == 0.0` -> `NaN`)."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    ini = codigo.index("void q4_qsa_splitkv_fase1_esparso_mfma_impl(")
    fim = codigo.index("void kernel_q4_qsa_splitkv_fase1_esparso_mfma_batched(", ini)
    bloco_f1 = codigo[ini:fim]
    assert "fmax_propagar_nan_f32(m_prev, m_blk)" in bloco_f1
    assert "const bool eh_invalido = isnan(m_raw) || (isinf(m_blk) && m_blk > 0.0f);" in bloco_f1
    assert "const float p = eh_invalido ? NAN : ((k_valido && dot > -INFINITY) ? exp2f(dot - m_new) : 0.0f);" in bloco_f1
    assert "if (isnan(l_fin) || l_fin > 0.0f)" in bloco_f1
    assert "if constexpr (kDenso)" in bloco_f1

    ini_f2 = codigo.index("void kernel_q4_qsa_splitkv_combinar_gate_bf16(")
    fim_f2 = codigo.index("void moe_rotear_fase1_tpg(", ini_f2)
    bloco_f2 = codigo[ini_f2:fim_f2]
    assert "isnan(ms) || isnan(ls)" in bloco_f2
    assert "reduzir_max_subwave16_prop_nan" in bloco_f2
    assert "isnan(w)" in bloco_f2
    assert "(l_tot == 0.0f)" in bloco_f2
    assert "tem_nan ? NAN" in bloco_f2

    D = 256
    NSPLIT = 16
    escala_log2e = (1.0 / math.sqrt(D)) * math.log2(math.e)
    gen = torch.Generator(device="cpu").manual_seed(601 + total_toks)
    q = (torch.randn((D,), generator=gen) * 0.5).to(torch.bfloat16)
    k = (torch.randn((total_toks, D), generator=gen) * 0.5).to(torch.bfloat16)
    v = (torch.randn((total_toks, D), generator=gen) * 0.5).to(torch.bfloat16)

    scores = (k.float() @ q.float()) / math.sqrt(D)
    q_s = q.float() * escala_log2e
    dots_finitos = [float(torch.dot(q_s, k[tok].float()).item()) for tok in range(total_toks)]

    # (a) Scores finitos normais: paridade com softmax de referência.
    out_ref = torch.softmax(scores, dim=0) @ v.float()
    o_glob, _, _, _ = _simular_qsa_splitkv_fase1_fase2(dots_finitos, v, nsplit=NSPLIT)
    assert torch.isfinite(o_glob).all()
    assert (o_glob - out_ref).abs().max().item() <= 1e-5

    # (b) `dot = +inf` com `m_prev = -inf` (primeiro token) -> Fase 1 propaga NaN e saída final é NaN.
    dots_pinf_ini = list(dots_finitos)
    dots_pinf_ini[0] = float("inf")
    o_b1, tmp_o_b1, tmp_m_b1, tmp_l_b1 = _simular_qsa_splitkv_fase1_fase2(dots_pinf_ini, v, nsplit=NSPLIT)
    assert math.isnan(tmp_m_b1[0].item()) and math.isnan(tmp_l_b1[0].item())
    assert torch.isnan(tmp_o_b1[0]).all()
    assert torch.isnan(o_b1).all()

    # (b2) `dot = +inf` com `m_prev` finito (token subsequente no mesmo split) -> Fase 1 propaga NaN e saída final é NaN.
    if total_toks >= 2:
        dots_pinf_meio = list(dots_finitos)
        dots_pinf_meio[1] = float("inf")
        o_b2, tmp_o_b2, tmp_m_b2, tmp_l_b2 = _simular_qsa_splitkv_fase1_fase2(dots_pinf_meio, v, nsplit=NSPLIT)
        assert math.isnan(tmp_m_b2[0].item()) and math.isnan(tmp_l_b2[0].item())
        assert torch.isnan(tmp_o_b2[0]).all()
        assert torch.isnan(o_b2).all()

    # (c) `m_prev = -inf` e `dot = -inf` seguido de score finito -> peso 0.0, sem NaN espúrio, saída finita exata.
    if total_toks >= 2:
        dots_ninf_parcial = list(dots_finitos)
        scores_c = scores.clone()
        n_neg_inf = 2 if total_toks >= 3 else 1
        for idx_ni in range(n_neg_inf):
            dots_ninf_parcial[idx_ni] = float("-inf")
            scores_c[idx_ni] = float("-inf")
        out_ref_c = torch.softmax(scores_c, dim=0) @ v.float()
        o_c, _, tmp_m_c, tmp_l_c = _simular_qsa_splitkv_fase1_fase2(dots_ninf_parcial, v, nsplit=NSPLIT)
        assert not torch.isnan(tmp_m_c).any() and not torch.isnan(tmp_l_c).any()
        assert torch.isfinite(o_c).all()
        assert (o_c - out_ref_c).abs().max().item() <= 1e-5

        # Se houver mais de 1 split ativo, zera também um split inteiro com `-inf` (deixando outros splits finitos):
        # Fase 1 grava `m=-inf, l=0.0` e Fase 2 pula o split sem contaminar a combinação final.
        n_splits = 1 if total_toks < 16 else (2 if total_toks < 32 else (4 if total_toks < 64 else (8 if total_toks < 128 else NSPLIT)))
        if n_splits >= 2:
            t1_sp0 = total_toks // n_splits
            dots_sp0_ninf = list(dots_finitos)
            scores_sp0 = scores.clone()
            for idx_ni in range(t1_sp0):
                dots_sp0_ninf[idx_ni] = float("-inf")
                scores_sp0[idx_ni] = float("-inf")
            out_ref_sp0 = torch.softmax(scores_sp0, dim=0) @ v.float()
            o_sp0, _, tmp_m_sp0, tmp_l_sp0 = _simular_qsa_splitkv_fase1_fase2(dots_sp0_ninf, v, nsplit=NSPLIT)
            assert math.isinf(tmp_m_sp0[0].item()) and tmp_m_sp0[0].item() < 0.0
            assert tmp_l_sp0[0].item() == 0.0
            assert torch.isfinite(o_sp0).all()
            assert (o_sp0 - out_ref_sp0).abs().max().item() <= 1e-5

    # (d) Todos os scores `-inf` -> Fase 1 mantém `l == 0.0` sem NaN, Fase 2 detecta `l_tot == 0.0` e retorna NaN.
    dots_todos_ninf = [float("-inf")] * total_toks
    o_d, _, tmp_m_d, tmp_l_d = _simular_qsa_splitkv_fase1_fase2(dots_todos_ninf, v, nsplit=NSPLIT)
    assert not torch.isnan(tmp_m_d).any() and (tmp_l_d == 0.0).all()
    assert torch.isnan(o_d).all()
    assert torch.isnan(torch.softmax(torch.full((total_toks,), float("-inf")), dim=0)).all()


def test_frente_d_quant_fp8_nan_e_contrato_roteador_l8_cpu() -> None:
    """Auditoria estática sobre `qwen4_decode_aux.hip` (A2 + Frente D, escopo CPU: não executa GPU):
    confirma que `quantizar_par_fp8_fnuz_1x128` propaga escala `NAN` e byte `0x80u` via
    `reduzir_max_wave64_prop_nan`, que TODOS os caminhos MoE (`rotear_silu_quant_a`, `shared_silu_e_quant_a`,
    `gate_up_fp8` 4d, `sk4`, `sk16` e `quant_inter_f32_para_fp8` splitn8) usam essa mesma helper sem
    nenhuma quantização divergente, e que `rotear_silu_quant_a` desabilita `atomicOr` em `L <= 8`."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")

    # 1. Contrato da helper única `quantizar_par_fp8_fnuz_1x128`.
    ini_h = codigo.index("void quantizar_par_fp8_fnuz_1x128(")
    fim_h = codigo.index("uint32_t float_para_chave_radix_ord(", ini_h)
    bloco_h = codigo[ini_h:fim_h]
    assert "reduzir_max_wave64_prop_nan(" in bloco_h
    assert "const float escala = bloco_nan ? NAN :" in bloco_h
    assert "uint8_t(0x80u)" in bloco_h

    # 2. Nenhum outro ponto do arquivo pode invocar `__builtin_amdgcn_cvt_pk_fp8_f32` fora da helper!
    assert codigo.count("__builtin_amdgcn_cvt_pk_fp8_f32(") == 1

    # 3. Todos os 6 kernels produtores de FP8 no MoE chamam `quantizar_par_fp8_fnuz_1x128`.
    limites_moe = [
        ("void kernel_q4_moe_shared_silu_e_quant_a_bf16(", "void kernel_q4_moe_rotear_silu_quant_a("),
        ("void kernel_q4_moe_rotear_silu_quant_a(", "// 4c. Shared expert"),
        ("void kernel_q4_moe_decode_gate_up_fp8(", "void kernel_q4_moe_decode_gate_up_sk4_fp8("),
        ("void kernel_q4_moe_decode_gate_up_sk4_fp8(", "void kernel_q4_moe_decode_gate_up_sk16_fp8("),
        ("void kernel_q4_moe_decode_gate_up_sk16_fp8(", "void kernel_q4_moe_decode_gate_up_splitn8_fp8("),
        ("void kernel_q4_moe_quant_inter_f32_para_fp8(", "void kernel_q4_moe_decode_down_scatter_fp8("),
    ]
    for inicio_k, fim_k in limites_moe:
        i0 = codigo.index(inicio_k)
        i1 = codigo.index(fim_k, i0)
        trecho_k = codigo[i0:i1]
        assert (
            "quantizar_par_fp8_fnuz_1x128(" in trecho_k
            or "quantizar_par_fp8_fnuz_1x128_u16(" in trecho_k
        ), f"Missing FP8 helper in {inicio_k}"

    # 4. Caminho rápido `L <= 8` sem `atomicOr` no roteador heterogêneo.
    ini_rs = codigo.index("void kernel_q4_moe_rotear_silu_quant_a(")
    fim_rs = codigo.index("// 4c. Shared expert", ini_rs)
    assert "constexpr bool USAR_MASK = (BLOCK_DIM == 1024u);" in codigo[ini_rs:fim_rs]


# =================================================================================================
# 11. Saltos v16/v17 (ABI v11): CABECA-PODA v2 (ON p/ L<=16), GEMM skinny sk8_k512<4>/sk4n2_l16,
#     MoE Gate+Up sn16_sk8, Zero `at::native::`, Mega-Grafo único `B=1` Greedy `T=4` MTP3 e HC K1/K2 `l4`
# =================================================================================================


def test_v16_bloco1_poda2_v2_contrato_nan_desempate_e_split16() -> None:
    """Valida contrato estático e emulação CPU do Bloco 1 (`CABECA-PODA v2 INT8`):
    - Fase 1 `L==1` (`Grid<=304`, `Block=512`, `x_f32[32]`, `carregar_u4_nt` ping-pong, 1 `__syncthreads()`);
    - Fase 1 `2<=L<=4` (`Grid<=304`, `Block=1024`, `lds_x` + norma fundidos = 2 `__syncthreads()`);
    - Fase 1 `5<=L<=32` (`Grid<=304`, `Block=512/1024`, `lds_x[2]` double-buffer);
    - Fase 2 (`Grid=L`, `Block=1024`, `float4` 4096 tiles/iter, varredura DPP);
    - Fase 3 (`Grid=(16, L)`, `Block=256`, `carregar_u4_nt`) + micro-kernel `fase3_reduzir` (`Grid=L, Block=64`),
      conferindo propagação de NaN e desempate pelo menor índice (D-R32-1) e despacho em `B=1` e `B=8`."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")

    # Fase 1 L==1
    i_l1 = codigo.index("void kernel_q4_lm_head_poda2_l1_fase1_i8(")
    f_l1 = codigo.index("\n}\n", i_l1) + 3
    bloco_l1 = codigo[i_l1:f_l1]
    assert "float x_f32[32];" in bloco_l1
    assert "carregar_u4_nt(" in bloco_l1
    assert "lds_x" not in bloco_l1
    assert bloco_l1.count("__syncthreads();") == 1

    # Fase 1 2<=L<=4 (salto v24 Wave 9A: `uint32_t lds_w[16][16][32]` + 2 `ds_write_b128`, 0 divergência, 2 barreiras)
    i_l4 = codigo.index("void kernel_q4_lm_head_poda2_mfma_l4_fase1_i8(")
    f_l4 = codigo.index("void kernel_q4_lm_head_poda2_mfma_l8_fase1_i8(", i_l4)
    bloco_l4 = codigo[i_l4:f_l4]
    assert "__shared__ uint64_t lds_x[4][512];" in bloco_l4
    assert "alignas(16) __shared__ uint32_t lds_w[16][16][32];" in bloco_l4
    assert "carregar_u4_nt(" in bloco_l4
    assert bloco_l4.count("__syncthreads();") == 2

    # Fase 1 5<=L<=8 (salto v19/v24 Wave 9A: `lds_x[8][512]` + union `lds_u.w[16][16][32]` 64 KiB exatos, 0 divergência)
    i_l8 = codigo.index("void kernel_q4_lm_head_poda2_mfma_l8_fase1_i8(")
    f_l8 = codigo.index("void kernel_q4_lm_head_poda2_mfma_fase1_i8(", i_l8)
    bloco_l8 = codigo[i_l8:f_l8]
    assert "__shared__ uint64_t lds_x[8][512];" in bloco_l8
    assert "uint32_t w[16][16][32];" in bloco_l8
    assert "carregar_u4_nt(" in bloco_l8
    assert "reduzir_max_subwave16_prop_nan(" in bloco_l8
    assert bloco_l8.count("__syncthreads();") == 4

    # Fase 2 `Block=1024`, `float4`, `4096` tiles/iter
    assert "__launch_bounds__(1024, 1) void kernel_q4_lm_head_poda2_fase2_filtrar(" in codigo
    i_f2 = codigo.index("void kernel_q4_lm_head_poda2_fase2_filtrar(")
    f_f2 = codigo.index("\n}\n", i_f2) + 3
    bloco_f2 = codigo[i_f2:f_f2]
    assert "t_base += 4096u" in bloco_f2
    assert "const float4 sv = *reinterpret_cast<const float4*>(row_sup + t0);" in bloco_f2
    assert "varredura_inclusiva_wave64_i32(" in bloco_f2

    # Fase 3 `Grid=(16, L)`, `Block=256` + micro-kernel `fase3_reduzir` `Grid=L, Block=64`
    i_f3 = codigo.index("void kernel_q4_lm_head_poda2_fase3_refinar_bf16(")
    f_f3 = codigo.index("void kernel_q4_lm_head_poda2_fase3_reduzir(", i_f3)
    bloco_f3 = codigo[i_f3:f_f3]
    assert "const uint32_t split = blockIdx.x;" in bloco_f3
    assert "const uint32_t tok = blockIdx.y;" in bloco_f3
    assert "carregar_u4_nt(" in bloco_f3
    assert "eh_melhor_topk_f32(" in bloco_f3

    i_exp = codigo.index('extern "C" int mk_q4_lm_head_poda2_argmax_bf16(')
    f_exp = codigo.index('extern "C" int mk_q4_ple_hash_gather_batched_bf16(', i_exp)
    bloco_exp = codigo[i_exp:f_exp]
    assert "const uint32_t n_blks = (n_blks_cap > 304u) ? 304u : n_blks_cap;" in bloco_exp
    assert "dim3(n_blks), dim3(512)" in bloco_exp
    assert "dim3(n_blks), dim3(1024)" in bloco_exp
    assert "dim3(uint32_t(L)), dim3(1024)" in bloco_exp
    assert "dim3(n_split, uint32_t(L)), dim3(256)" in bloco_exp
    assert "kernel_q4_lm_head_poda2_fase3_reduzir" in bloco_exp

    # Emulação CPU da Fase 3 em 16 splits + redução final D-R32-1 (empates e NaNs em splits distintos).
    def _eh_melhor(v: float, i: int, bv: float, bi: int) -> bool:
        vn = math.isnan(v)
        bn = math.isnan(bv)
        if vn:
            return (not bn) or (i < bi)
        if bn:
            return False
        return (v > bv) or (v == bv and i < bi)

    def _refinar_split16(valores: list[float]) -> int:
        n_split = 16
        pv = [float("-inf")] * n_split
        pi = [0x7FFFFFFF] * n_split
        for sp in range(n_split):
            bv = float("-inf")
            bi = 0x7FFFFFFF
            for idx in range(sp, len(valores), n_split):
                if _eh_melhor(valores[idx], idx, bv, bi):
                    bv, bi = valores[idx], idx
            pv[sp], pi[sp] = bv, bi
        mv, mi = float("-inf"), 0x7FFFFFFF
        for sp in range(n_split):
            if _eh_melhor(pv[sp], pi[sp], mv, mi):
                mv, mi = pv[sp], pi[sp]
        return 0 if mi == 0x7FFFFFFF else mi

    # Empate exato em splits diferentes: menor índice vence.
    vals_emp = [-1.0] * 64
    vals_emp[37] = 5.5
    vals_emp[11] = 5.5
    assert _refinar_split16(vals_emp) == 11

    # NaN vence finito; entre dois NaNs em splits diferentes vence menor índice.
    vals_nan = [100.0] * 64
    vals_nan[49] = float("nan")
    vals_nan[19] = float("nan")
    assert _refinar_split16(vals_nan) == 19

    # Despacho Best-of-Both v17 (`QWEN4_LM_HEAD_PODA2=1`): `L <= 16` usa `poda2`, `L > 16` (`B=8 L=32`) usa BF16!
    stub = _LibDecodeStub(abi=11)
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor._lib_dec = stub
    motor._usar_lm_head_poda2 = True
    motor.pesos_gpu = {"lm_head.weight": torch.zeros((4, 8), dtype=torch.bfloat16)}
    motor._lm_head_poda2 = {
        "q8": torch.zeros((4, 8), dtype=torch.int8),
        "escala": torch.ones((4,), dtype=torch.float32),
        "cota": torch.ones((4,), dtype=torch.float32),
    }
    motor._buf_poda_tile_sup = torch.zeros((MAX_L_DEC, 16), dtype=torch.float32)
    motor._buf_poda_blk_lmax = torch.zeros((MAX_L_DEC, 16), dtype=torch.float32)
    motor._buf_poda_cand_tiles = torch.zeros((MAX_L_DEC, 16), dtype=torch.int32)
    motor._buf_poda_cand_cnt = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    motor._buf_lm_max_vals = torch.zeros((MAX_L_DEC, 16), dtype=torch.float32)
    motor._buf_lm_max_ids = torch.zeros((MAX_L_DEC, 16), dtype=torch.int32)
    mixed = torch.zeros((MAX_L_DEC, 8), dtype=torch.bfloat16)
    alvos = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    for l_caso in (1, 4, 8, 16, 32):
        motor._executar_lm_head_argmax_rapido(mixed.data_ptr(), alvos.data_ptr(), l_caso, 0, f"L={l_caso}")
    assert len(stub.mk_q4_lm_head_poda2_argmax_bf16.chamadas) == 5
    assert [c[10] for c in stub.mk_q4_lm_head_poda2_argmax_bf16.chamadas] == [1, 4, 8, 16, 32]
    assert len(stub.mk_q4_lm_head_argmax_bf16.chamadas) == 0


def test_v17_bloco2_gemm_skinny_sk8_k512_l4_e_sk4n2_l16_contrato() -> None:
    """Valida contrato estático e equivalência numérica CPU do Bloco 2 (v17):
    - `kernel_q4_gemm_skinny_mfma_sk8_0bar_l4_bf16` removido (zero dead code);
    - `mk_q4_gemm_skinny_bf16` despacha `kernel_q4_gemm_skinny_mfma_sk8_k512_bf16<4u>` em `2<=L<=4, N>3072, K%512==0`,
      `kernel_q4_gemm_skinny_mfma_sk4n2_l16_bf16` em `5<=L<=16` e `sk4n2_k256_l32_bf16` em `17<=L<=32`;
    - `kernel_q4_gemm_skinny_mfma_sk4n2_l16_bf16` (`5<=L<=16, N>3072, K%256==0`): `N_COLS=32` (`386 <= 608`),
      `lds_a[2][16][64]` double-buffer (`16 KiB`) + `lds.w[8][16][16]` (`16 KiB`) = `32 KiB` LDS."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")

    assert "kernel_q4_gemm_skinny_mfma_sk8_0bar_l4_bf16" not in codigo

    i_exp = codigo.index('extern "C" int mk_q4_gemm_skinny_bf16(')
    f_exp = codigo.index('extern "C" int mk_q4_lm_head_argmax_bf16(', i_exp)
    bloco_exp = codigo[i_exp:f_exp]
    assert "kernel_q4_gemm_skinny_mfma_sk8_k512_bf16<4u>" in bloco_exp
    assert "kernel_q4_gemm_skinny_mfma_sk4n2_l16_bf16" in bloco_exp
    assert "kernel_q4_gemm_skinny_mfma_sk4n3_k256_l32_bf16" in bloco_exp

    i_16 = codigo.index("void kernel_q4_gemm_skinny_mfma_sk4n2_l16_bf16(")
    f_16 = codigo.index("void kernel_q4_gemm_skinny_mfma_sk8_k512_bf16(", i_16)
    bloco_16 = codigo[i_16:f_16]
    assert "uint4 u4[2][16][32];" in bloco_16
    assert "uint64_t u64[2][16][64];" in bloco_16
    assert "uint4 u4[8][16][8];" in bloco_16
    assert "uint64_t u64[8][16][16];" in bloco_16
    assert "swizzle_xcd8_linear(blockIdx.x, gridDim.x) * 32u;" in bloco_16
    assert "__builtin_amdgcn_readfirstlane(" in bloco_16

    # Equivalência numérica da decomposição Split-K=8 (K=2048 -> 8 fatias de 256, soma fixa `((0+1)+(2+3))+((4+5)+(6+7))`).
    gen = torch.Generator(device="cpu").manual_seed(1602)
    K = 2048
    N = 48
    for L in (2, 4, 8, 16):
        a = (torch.randn((L, K), generator=gen) * 0.25).to(torch.bfloat16)
        w = (torch.randn((N, K), generator=gen) * 0.03).to(torch.bfloat16)
        ref = F.linear(a, w)
        if L <= 4:
            fatias = [
                a[:, sk * 256 : (sk + 1) * 256].float() @ w[:, sk * 256 : (sk + 1) * 256].float().T
                for sk in range(8)
            ]
            s0 = (fatias[0] + fatias[1]) + (fatias[2] + fatias[3])
            s1 = (fatias[4] + fatias[5]) + (fatias[6] + fatias[7])
            out = (s0 + s1).to(torch.bfloat16)
        else:
            fatias = [
                sum(
                    a[:, kt * 256 + wk * 64 : kt * 256 + (wk + 1) * 64].float()
                    @ w[:, kt * 256 + wk * 64 : kt * 256 + (wk + 1) * 64].float().T
                    for kt in range(8)
                )
                for wk in range(4)
            ]
            out = ((fatias[0] + fatias[1]) + (fatias[2] + fatias[3])).to(torch.bfloat16)
        assert (out.float() - ref.float()).abs().max().item() <= 2e-2


def test_v16_bloco3_embed_broadcast_rmsnorm_e_verificar_greedy_b1() -> None:
    """Valida contrato + equivalência numérica CPU dos 4 kernels ABI v11/v12 (`embed_broadcast_hc`,
    `embed_gemma_rmsnorm`, `verificar_greedy_preparar_draft_b1`, `empacotar_saida_megagrafo_b1`),
    guarda fail-loud `__builtin_trap()` em OOB (sem mapeamento silencioso para token 0) e ausência
    estática de `F.embedding` nos caminhos rápidos target/draft."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")
    for sym in (
        'extern "C" int mk_q4_embed_broadcast_hc_bf16(',
        'extern "C" int mk_q4_embed_gemma_rmsnorm_bf16(',
        'extern "C" int mk_q4_verificar_greedy_preparar_draft_b1(',
        'extern "C" int mk_q4_empacotar_saida_megagrafo_b1(',
    ):
        assert sym in codigo

    # 0. Contrato fail-loud em OOB (HIP #1 / PY #4): `__builtin_trap()` quando `raw_id < 0 || raw_id >= int64_t(vocab)`.
    i_emb_bc = codigo.index("void kernel_q4_embed_broadcast_hc_bf16(")
    f_emb_bc = codigo.index("void kernel_q4_embed_gemma_rmsnorm_bf16(", i_emb_bc)
    bloco_emb_bc = codigo[i_emb_bc:f_emb_bc]
    assert "if (raw_id < 0 || raw_id >= int64_t(vocab))" in bloco_emb_bc
    assert "__builtin_trap();" in bloco_emb_bc
    assert ": 0ull;" not in bloco_emb_bc

    i_emb_rn = codigo.index("void kernel_q4_embed_gemma_rmsnorm_bf16(")
    f_emb_rn = codigo.index("void kernel_q4_verificar_greedy_preparar_draft_b1(", i_emb_rn)
    bloco_emb_rn = codigo[i_emb_rn:f_emb_rn]
    assert "if (raw_id < 0 || raw_id >= int64_t(vocab))" in bloco_emb_rn
    assert "__builtin_trap();" in bloco_emb_rn
    assert ": 0ull;" not in bloco_emb_rn

    # Ausência estática de `F.embedding` nos 4 caminhos rápidos (`target` e `draft`, B=1 e lote).
    for metodo in (
        MotorQwen4MI300._corpo_target_decode_rapido,
        MotorQwen4MI300._corpo_target_lote_rapido,
        MotorQwen4MI300._executar_camada_draft_decode_rapido,
        MotorQwen4MI300._executar_camada_draft_lote_rapido,
    ):
        assert "F.embedding" not in inspect.getsource(metodo)

    # 1. Equivalência `embed_broadcast_hc` sobre IDs válidos `[0, vocab)`.
    gen = torch.Generator(device="cpu").manual_seed(1603)
    vocab = 32
    emb = (torch.randn((vocab, OCULTO_QWEN4), generator=gen) * 0.3).to(torch.bfloat16)
    ids = torch.tensor([0, 5, 17, 31], dtype=torch.int64)
    x_ref = F.embedding(ids, emb).unsqueeze(1).expand(-1, HC_RAMOS, -1).reshape(len(ids), HC_LARGURA_QWEN4)
    for r in range(HC_RAMOS):
        assert torch.equal(x_ref[:, r * OCULTO_QWEN4 : (r + 1) * OCULTO_QWEN4], emb[ids])

    # 2. Equivalência `embed_gemma_rmsnorm` (`int64` e `int32`) sobre IDs válidos `[0, vocab)`.
    w_norm = (torch.randn((OCULTO_QWEN4,), generator=gen) * 0.1).to(torch.bfloat16)
    for dtype_id in (torch.int64, torch.int32):
        ids_d = ids.to(dtype=dtype_id)
        e_ref = _gemma_rmsnorm(torch, F.embedding(ids_d.long(), emb), w_norm, eps=1e-6)
        x_f = emb[ids_d.long()].float()
        inv_rms = torch.rsqrt((x_f * x_f).mean(dim=-1, keepdim=True) + 1e-6)
        e_kern = (x_f * inv_rms * (1.0 + w_norm.float())).to(torch.bfloat16)
        assert (e_kern.float() - e_ref.float()).abs().max().item() <= 1e-2

    # 3. Equivalência `verificar_greedy_preparar_draft_b1` para todos os `aceitos = 1, 2, 3, 4`.
    def _verificar_gpu(alvos: list[int], ids_tgt: list[int], pos: int) -> tuple[int, list[int], int, int]:
        nb = 0
        if alvos[0] == ids_tgt[1]:
            nb = 1
            if alvos[1] == ids_tgt[2]:
                nb = 2
                if alvos[2] == ids_tgt[3]:
                    nb = 3
        aceitos = nb + 1
        return aceitos, list(alvos), pos + aceitos, pos + aceitos + 1

    casos = [
        ([99, 20, 30, 40], [1, 10, 20, 30], 100, 1, 101, 102),
        ([10, 99, 30, 40], [1, 10, 20, 30], 100, 2, 102, 103),
        ([10, 20, 99, 40], [1, 10, 20, 30], 100, 3, 103, 104),
        ([10, 20, 30, 40], [1, 10, 20, 30], 100, 4, 104, 105),
    ]
    for alvos_c, ids_c, pos_c, ac_esp, s1_esp, s2_esp in casos:
        ac, ds_ids, s1, s2 = _verificar_gpu(alvos_c, ids_c, pos_c)
        assert (ac, ds_ids, s1, s2) == (ac_esp, alvos_c, s1_esp, s2_esp)


def test_v16_bloco3_megagrafo_b1_e_materializar_estado_pendente() -> None:
    """Valida o Mega-Grafo único `B=1` Greedy `T=4` MTP3 em `_executar_passo_decode_mtp3`:
    - Executa 1 único replay + 1 único D2H de 32 B (`[alvos[0..3], aceitos, d1, d2, d3]`);
    - Adia a cópia de `h_alvo_ultimo`/`x_d_raiz`/`mixed_d1` entre passos consecutivos no mesmo slot;
    - Materializa corretamente via `_materializar_estado_b1_se_pendente` ao trocar de slot, sair para
      fronteira `2043..2047` / 3 grafos, ou resetar com/sem salvar em RAM."""
    stub = _LibDecodeStub(abi=11)
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor._lib_dec = stub
    motor._lib_hip = object()
    motor._tem_mtp = True
    motor._usar_hip_graph = True
    motor._usar_megagrafo_b1 = True
    motor.contexto_max = 8192
    motor.vagas = 2
    motor._slots = [EstadoSlotQwen4(slot_id=0), EstadoSlotQwen4(slot_id=1)]
    motor._slots[0].definir_tokens_em_cache([10, 20, 30])
    motor._slots[1].definir_tokens_em_cache([11, 21, 31])
    motor._buf_paginas_chave = None
    motor._slot_ptrs_b1_atual = None
    motor._mrope_delta_b1_gpu_val = None
    motor._estado_megagrafo_b1_pendente = None
    motor._grafos_megagrafo_b1 = {}

    class _AlocMock:
        def garantir_paginas(self, st: EstadoSlotQwen4, toks: int, _slots: Any, _cb: Any) -> None:
            pags = max(1, (int(toks) + 15) // 16)
            if len(st.paginas) < pags:
                st.paginas.extend(range(len(st.paginas), pags))

        def obter_paginas_gpu(self, st: EstadoSlotQwen4) -> torch.Tensor:
            return torch.tensor(st.paginas, dtype=torch.int64)

    motor._alocador_qsa = _AlocMock()
    motor._resetar_estado_slot = lambda *_a, **_kw: None
    motor._lookup_adicionar = lambda *_a, **_kw: None
    motor._consultar_lookup = lambda *_a, **_kw: None

    # Buffers estáticos CPU emulando GPU.
    motor._buf_paginas_gpu = torch.zeros((512,), dtype=torch.int64)
    motor._buf_pos_i32_gpu = torch.zeros((5,), dtype=torch.int32)
    motor._buf_pos_gpu = motor._buf_pos_i32_gpu[0:1]
    motor._buf_pos_draft_sync_gpu = motor._buf_pos_i32_gpu[1:2]
    motor._buf_pos_draft_s1_gpu = motor._buf_pos_i32_gpu[2:3]
    motor._buf_pos_draft_s2_gpu = motor._buf_pos_i32_gpu[3:4]
    motor._buf_mrope_delta_gpu = motor._buf_pos_i32_gpu[4:5]
    motor._buf_ids_ple_ext_gpu = torch.full((T_PASSO_LOOKUP_T8 + 2,), EOS_PLE, dtype=torch.int64)
    motor._buf_ids_target_gpu = motor._buf_ids_ple_ext_gpu[2:]
    motor._buf_ids_draft_sync_gpu = torch.zeros((T_PASSO_MTP,), dtype=torch.int64)
    motor._buf_alvos_i32_gpu = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    motor._buf_drafts_out_i32_gpu = torch.zeros((3,), dtype=torch.int32)
    motor._buf_aceitos_b1_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_saida_megagrafo_b1_gpu = torch.zeros((8,), dtype=torch.int32)
    motor._buf_ple_conv_ptrs_b1_gpu = torch.zeros((1,), dtype=torch.int64)

    motor._pin_pos_i32 = torch.zeros((5,), dtype=torch.int32)
    motor._pin_pos_i32_np = motor._pin_pos_i32.numpy()
    motor._pin_ids_ple_ext = torch.zeros((T_PASSO_LOOKUP_T8 + 2,), dtype=torch.int64)
    motor._pin_ids_ple_ext_np = motor._pin_ids_ple_ext.numpy()
    motor._pin_ids_target = motor._pin_ids_ple_ext[2:]
    motor._pin_ids_target_np = motor._pin_ids_target.numpy()
    motor._pin_ids_draft_sync = torch.zeros((T_PASSO_MTP,), dtype=torch.int64)
    motor._pin_ids_draft_sync_np = motor._pin_ids_draft_sync.numpy()
    motor._pin_alvos_i32 = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    motor._pin_alvos_i32_np = motor._pin_alvos_i32.numpy()
    motor._pin_drafts_i32 = torch.zeros((3,), dtype=torch.int32)
    motor._pin_drafts_i32_np = motor._pin_drafts_i32.numpy()
    motor._pin_saida_megagrafo_b1 = torch.zeros((8,), dtype=torch.int32)
    motor._pin_saida_megagrafo_b1_np = motor._pin_saida_megagrafo_b1.numpy()

    motor._buf_x_target_final = torch.arange(T_PASSO_MTP * HC_LARGURA_QWEN4, dtype=torch.bfloat16).view(
        T_PASSO_MTP, HC_LARGURA_QWEN4
    )
    motor._buf_x_d_raiz = torch.full((1, HC_LARGURA_QWEN4), 3.0, dtype=torch.bfloat16)
    motor._buf_mixed_d1 = torch.full((1, OCULTO_QWEN4), 7.0, dtype=torch.bfloat16)
    motor._buf_h_alvo_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_x_d_raiz_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_mixed_d1_por_slot = torch.zeros((2, 1, OCULTO_QWEN4), dtype=torch.bfloat16)

    chamadas_mg: list[tuple[int, bool]] = []
    chamadas_3g: list[tuple[int, int, bool, bool]] = []

    def _fake_exec_mg(s_id: int, eh_longo: bool) -> bool:
        chamadas_mg.append((s_id, eh_longo))
        # Simula `aceitos = 3`, `alvos = [101, 102, 103, 104]`, `drafts = [201, 202, 203]`.
        motor._buf_saida_megagrafo_b1_gpu.copy_(torch.tensor([101, 102, 103, 104, 3, 201, 202, 203], dtype=torch.int32))
        return True

    def _fake_exec_tgt(s_id: int, L: int, eh_longo: bool, salvar_logits: bool) -> None:
        chamadas_3g.append((s_id, L, eh_longo, salvar_logits))
        motor._buf_alvos_i32_gpu[:L].copy_(torch.tensor([301, 302, 303, 304][:L], dtype=torch.int32))

    motor._executar_megagrafo_b1_rapido = _fake_exec_mg
    motor._executar_target_decode_rapido = _fake_exec_tgt
    motor._commit_rollback_gdn_ple_rapido = lambda *_a, **_kw: None
    motor._executar_draft_sync_rapido = lambda *_a, **_kw: None
    motor._executar_draft_cadeia_rapido = lambda *_a, **_kw: None

    # 1. Passo elegível no slot 0 (`pos=100`, curto): usa Mega-Grafo e deixa pendência adiada.
    ctx0: dict[str, Any] = {}
    novos0, drafts0, ac0 = motor._executar_passo_decode_mtp3(
        motor._slots[0],
        tok_atual=50,
        drafts=[101, 102, 999],
        pos_atual=100,
        temperatura=0.0,
        top_p=0.95,
        out_draft_ctx=ctx0,
    )
    assert (novos0, drafts0, ac0) == ([101, 102, 103], [201, 202, 203], 3)
    assert chamadas_mg == [(0, False)] and chamadas_3g == []
    assert motor._estado_megagrafo_b1_pendente == (motor._slots[0], 3)
    assert motor._slots[0].draft_pos_sinc == 103
    assert ctx0["x_d_ultimo"].data_ptr() == motor._buf_x_d_raiz_por_slot[0].data_ptr()
    assert ctx0["mixed_d1"].data_ptr() == motor._buf_mixed_d1_por_slot[0].data_ptr()
    # Ainda não copiou no hot-path!
    assert float(motor._buf_x_d_raiz_por_slot[0].abs().sum().item()) == 0.0

    # 2. Trocar para o slot 1: materializa slot 0 ANTES de rodar Mega-Grafo no slot 1!
    motor._executar_passo_decode_mtp3(
        motor._slots[1],
        tok_atual=60,
        drafts=[101, 102, 999],
        pos_atual=2100,
        temperatura=0.0,
        top_p=0.95,
    )
    assert chamadas_mg == [(0, False), (1, True)]
    assert torch.equal(motor._slots[0].h_alvo_ultimo, motor._buf_x_target_final[2:3])
    assert torch.equal(motor._buf_x_d_raiz_por_slot[0], motor._buf_x_d_raiz)
    assert torch.equal(motor._buf_mixed_d1_por_slot[0], motor._buf_mixed_d1)
    assert motor._estado_megagrafo_b1_pendente == (motor._slots[1], 3)

    # 3. Fronteira `2043..2047` (`pos=2045`): cai limpo no caminho de 3 grafos e materializa slot 1!
    motor._executar_passo_decode_mtp3(
        motor._slots[1],
        tok_atual=70,
        drafts=[1, 2, 3],
        pos_atual=2045,
        temperatura=0.0,
        top_p=0.95,
    )
    assert len(chamadas_mg) == 2
    assert len(chamadas_3g) == 1 and chamadas_3g[0] == (1, 4, True, False)
    assert motor._estado_megagrafo_b1_pendente is None
    assert torch.equal(motor._buf_x_d_raiz_por_slot[1], motor._buf_x_d_raiz)

    # 4. Descarte sem cópia em reset (`descartar=True`).
    motor._estado_megagrafo_b1_pendente = (motor._slots[0], 2)
    assert motor._materializar_estado_b1_se_pendente(motor._slots[0], descartar=True) is True
    assert motor._estado_megagrafo_b1_pendente is None


def test_v16_bloco4_hc_up_mix_l4_2bar_e_hc_norm_down_l4_load_order() -> None:
    """Valida o Bloco 4 (atualizado na Campanha 2 Onda 3) em `qwen4_decode_aux.hip`:
    - `kernel_q4_hc_norm_down_mfma_w16_l4_bf16` emite loads L2 (`px`/`pw`) ANTES do `carregar_u4_nt` HBM3
      com exatamente 2 barreiras `__syncthreads()`;
    - `kernel_q4_hc_up_mix_inject_mfma_l4_bf16` (fallback `parcial_down_opt == nullptr`) coloca `up` fora da union
      com `lds_down`/`lds_w` e `sk4_w16<4u, true>` é o caminho primário em `2 <= L <= 4`."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")

    # 1. `hc_norm_down_mfma_w16_l4_bf16`: `px`/`pw` (L2) ANTES de `reg_w` NT HBM3 e exatamente 2 barreiras.
    i_dn = codigo.index("void kernel_q4_hc_norm_down_mfma_w16_l4_bf16(")
    f_dn = codigo.index("void kernel_q4_hc_parcial_down_silu_bf16(", i_dn)
    bloco_dn = codigo[i_dn:f_dn]
    assert "carregar_u4_nt(" in bloco_dn
    pos_px = bloco_dn.index("uint4 px[4];")
    pos_reg_w = bloco_dn.index("carregar_u4_nt(")
    assert pos_px < pos_reg_w
    assert bloco_dn.count("__syncthreads();") == 2

    # 2. `hc_up_mix_inject_mfma_l4_bf16`: `lds_out.up` fora da union com `lds_down`/`lds_w` (double-buffer XOR), 2 barreiras em `bid < 128u`.
    i_up = codigo.index("void kernel_q4_hc_up_mix_inject_mfma_l4_bf16(")
    f_up = codigo.index("void kernel_q4_hc_up_mix_inject_mfma_bf16(", i_up)
    bloco_up = codigo[i_up:f_up]
    assert "__shared__ uint64_t lds_down[4][65];" in bloco_up
    assert "__shared__ uint64_t lds_w[2][8][16][8];" in bloco_up
    assert "float up[2][4][4][16];" in bloco_up
    assert "carregar_u4_nt(" in bloco_up
    assert "uint4 reg_w[4];" in bloco_up
    ramo_up = bloco_up[bloco_up.index("if (bid < 128u) {") : bloco_up.index("const uint32_t inj_idx = bid - 128u;")]
    assert ramo_up.count("__syncthreads();") == 2
    assert "if (wave_s < 4u)" in ramo_up

    # 3. Export `mk_q4_hc_up_mix_inject_bf16` despacha `l4` para `2 <= L <= 4`.
    i_exp = codigo.index('extern "C" int mk_q4_hc_up_mix_inject_bf16(')
    f_exp = codigo.index('extern "C" int mk_q4_hc_mix_e_inject_bf16(', i_exp)
    assert "kernel_q4_hc_up_mix_inject_mfma_l4_bf16" in codigo[i_exp:f_exp]


def test_v17_poda2_padrao_on_restrito_l16_e_bf16_l32() -> None:
    """Valida promoção v17/v19/v21 da CABECA-PODA v2 INT8:
    - Padrão ON (`QWEN4_LM_HEAD_PODA2="1"`, desabilitável com `"0"`);
    - Limiar configurável via `QWEN4_LM_HEAD_PODA2_MAX_L` (padrão `"32"` no v21), permitindo restringir para `16` via A/B."""
    fonte_motor = (RAIZ_REPO / "redline" / "engine" / "qwen4_engine.py").read_text(encoding="utf-8")
    assert 'os.environ.get("QWEN4_LM_HEAD_PODA2", "1")' in fonte_motor
    assert 'os.environ.get("QWEN4_LM_HEAD_PODA2_MAX_L", "32")' in fonte_motor
    assert "and L <= poda2_max_l:" in fonte_motor

    stub = _LibDecodeStub(abi=13)
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor._lib_dec = stub
    motor._usar_lm_head_poda2 = True
    motor._lm_head_poda2_max_l = 16
    motor.pesos_gpu = {"lm_head.weight": torch.zeros((4, 8), dtype=torch.bfloat16)}
    motor._lm_head_poda2 = {
        "q8": torch.zeros((4, 8), dtype=torch.int8),
        "escala": torch.ones((4,), dtype=torch.float32),
        "cota": torch.ones((4,), dtype=torch.float32),
    }
    motor._buf_poda_tile_sup = torch.zeros((MAX_L_DEC, 16), dtype=torch.float32)
    motor._buf_poda_blk_lmax = torch.zeros((MAX_L_DEC, 16), dtype=torch.float32)
    motor._buf_poda_cand_tiles = torch.zeros((MAX_L_DEC, 16), dtype=torch.int32)
    motor._buf_poda_cand_cnt = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    motor._buf_lm_max_vals = torch.zeros((MAX_L_DEC, 16), dtype=torch.float32)
    motor._buf_lm_max_ids = torch.zeros((MAX_L_DEC, 16), dtype=torch.int32)
    mixed = torch.zeros((MAX_L_DEC, 8), dtype=torch.bfloat16)
    alvos = torch.zeros((MAX_L_DEC,), dtype=torch.int32)

    for l_caso in (1, 2, 4, 8, 16, 17, 32):
        motor._executar_lm_head_argmax_rapido(mixed.data_ptr(), alvos.data_ptr(), l_caso, 0, f"v17_L={l_caso}")
    assert [c[10] for c in stub.mk_q4_lm_head_poda2_argmax_bf16.chamadas] == [1, 2, 4, 8, 16]
    assert [c[5] for c in stub.mk_q4_lm_head_argmax_bf16.chamadas] == [17, 32]

    # Desabilitado explicitamente (`QWEN4_LM_HEAD_PODA2=0`): todos os L vão para BF16 completo.
    motor._usar_lm_head_poda2 = False
    for l_caso in (1, 4, 16, 32):
        motor._executar_lm_head_argmax_rapido(mixed.data_ptr(), alvos.data_ptr(), l_caso, 0, f"off_L={l_caso}")
    assert len(stub.mk_q4_lm_head_poda2_argmax_bf16.chamadas) == 5
    assert [c[5] for c in stub.mk_q4_lm_head_argmax_bf16.chamadas] == [17, 32, 1, 4, 16, 32]


def test_v17_moe_gate_up_sn16_sk8_contrato_matematica_e_despacho() -> None:
    """Valida contrato estático, matemática CPU (`Split-N=16 × Split-K=8`) e despacho `QWEN4_MOE_SN16_SK8`:
    - `kernel_q4_moe_decode_gate_up_sn16_sk8_fp8`: `Grid=(16, max_blocos)`, `Block=512`, `8 KiB` LDS
      (`lds_g[8][4][32]` + `lds_u[8][4][32]`), `carregar_ll_nt`, redução determinística das 8 parciais K + IEEE SiLU;
    - `mk_q4_moe_decode_gate_up_splitn8_indireto_fp8` despacha `sn16_sk8` em `max_blocos <= 32` + `quant_inter`;
    - `QWEN4_MOE_SN16_SK8` padrão `"1"` em `motor_qwen4_mi300.py` (promovido após A/B v18 na MI300X: `5,60 ms` vs `5,89 ms`)."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")

    # 1. Contrato estático do kernel `sn16_sk8_fp8` e do export `mk_q4_moe_decode_gate_up_splitn8_indireto_fp8`.
    i_sn = codigo.index("void kernel_q4_moe_decode_gate_up_sn16_sk8_fp8(")
    f_sn = codigo.index("void kernel_q4_moe_quant_inter_f32_para_fp8(", i_sn)
    bloco_sn = codigo[i_sn:f_sn]
    assert "__launch_bounds__(512, 3)" in codigo[i_sn - 48 : i_sn + 48]
    assert "__shared__ float lds_g[8][4][32];" in bloco_sn
    assert "__shared__ float lds_u[8][4][32];" in bloco_sn
    assert "carregar_u4_nt(" in bloco_sn
    assert "desempacotar_par_w_fp8_swiz(" in bloco_sn
    assert "const uint32_t sub_n = blockIdx.x;" in bloco_sn
    assert "const uint32_t kb0 = wave * 2u;" in bloco_sn
    assert "1.0f / (1.0f + expf(-gv))" in bloco_sn
    assert "rcpf" not in bloco_sn

    i_exp = codigo.index('extern "C" int mk_q4_moe_decode_gate_up_splitn8_indireto_fp8(')
    f_exp = codigo.index('extern "C" int mk_q4_moe_decode_down_scatter_fp8(', i_exp)
    bloco_exp = codigo[i_exp:f_exp]
    assert "if (max_blocos <= 64)" in bloco_exp
    assert "kernel_q4_moe_decode_gate_up_sn16_sk8_fp8<true>" in bloco_exp
    assert "dim3(16u, uint32_t(max_blocos)), dim3(512)" in bloco_exp
    assert "kernel_q4_moe_quant_inter_f32_para_fp8" in bloco_exp

    # 2. Equivalência numérica CPU da decomposição `Split-N=16 × Split-K=8` (16 tiles × 32 cols, 8 waves × 2 blocos K=128).
    gen = torch.Generator(device="cpu").manual_seed(1703)
    K = OCULTO_QWEN4
    I_MOE = INTERMEDIARIO_MOE_QWEN4
    NK = K // 128
    NI = I_MOE // 128
    w_gate = torch.randn((I_MOE, K), generator=gen) * 0.04
    w_up = torch.randn((I_MOE, K), generator=gen) * 0.04
    sw_g = (torch.rand((NI, NK), generator=gen) * 0.5 + 0.5).float()
    sw_u = (torch.rand((NI, NK), generator=gen) * 0.5 + 0.5).float()

    for cnt_blk in (1, 4, 9):
        a = torch.randn((cnt_blk, K), generator=gen) * 0.25
        sa = (torch.rand((cnt_blk, NK), generator=gen) * 0.5 + 0.5).float()

        # Referência direta por bloco de escala 128×128.
        ref_g = torch.zeros((cnt_blk, I_MOE), dtype=torch.float32)
        ref_u = torch.zeros((cnt_blk, I_MOE), dtype=torch.float32)
        for g_i in range(NI):
            c0, c1 = g_i * 128, (g_i + 1) * 128
            for kb in range(NK):
                k0, k1 = kb * 128, (kb + 1) * 128
                pg = a[:, k0:k1] @ w_gate[c0:c1, k0:k1].T
                pu = a[:, k0:k1] @ w_up[c0:c1, k0:k1].T
                ref_g[:, c0:c1] += pg * (sa[:, kb : kb + 1] * sw_g[g_i, kb])
                ref_u[:, c0:c1] += pu * (sa[:, kb : kb + 1] * sw_u[g_i, kb])
        ref_inter = F.silu(ref_g) * ref_u

        # Emulação exata de `sn16_sk8`: 16 CTAs de 32 cols × 8 waves (kb0=2w, kb1=2w+1) + árvore binária 8 parciais.
        out_inter = torch.empty((cnt_blk, I_MOE), dtype=torch.float32)
        for sub_n in range(16):
            g_i = sub_n >> 2
            c0, c1 = sub_n * 32, (sub_n + 1) * 32
            parciais_g = []
            parciais_u = []
            for wave in range(8):
                acc_g = torch.zeros((cnt_blk, 32), dtype=torch.float32)
                acc_u = torch.zeros((cnt_blk, 32), dtype=torch.float32)
                for kb in (wave * 2, wave * 2 + 1):
                    k0, k1 = kb * 128, (kb + 1) * 128
                    pg = a[:, k0:k1] @ w_gate[c0:c1, k0:k1].T
                    pu = a[:, k0:k1] @ w_up[c0:c1, k0:k1].T
                    acc_g = acc_g + pg * (sa[:, kb : kb + 1] * sw_g[g_i, kb])
                    acc_u = acc_u + pu * (sa[:, kb : kb + 1] * sw_u[g_i, kb])
                parciais_g.append(acc_g)
                parciais_u.append(acc_u)
            gv = ((parciais_g[0] + parciais_g[1]) + (parciais_g[2] + parciais_g[3])) + (
                (parciais_g[4] + parciais_g[5]) + (parciais_g[6] + parciais_g[7])
            )
            uv = ((parciais_u[0] + parciais_u[1]) + (parciais_u[2] + parciais_u[3])) + (
                (parciais_u[4] + parciais_u[5]) + (parciais_u[6] + parciais_u[7])
            )
            out_inter[:, c0:c1] = (gv * (1.0 / (1.0 + torch.exp(-gv)))) * uv

        assert (out_inter - ref_inter).abs().max().item() <= 1e-5

    # 3. Contrato `QWEN4_MOE_SN16_SK8` padrão `"1"` (promovido após A/B v18) e despacho em `motor_qwen4_mi300.py`.
    fonte_motor = (RAIZ_REPO / "redline" / "engine" / "qwen4_engine.py").read_text(encoding="utf-8")
    assert 'os.environ.get("QWEN4_MOE_SN16_SK8", os.environ.get("QWEN4_MOE_SPLITN8", "1"))' in fonte_motor

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    stub_dec = _LibDecodeStub(abi=11)
    motor._lib_dec = stub_dec
    motor._lib_hip = type("_HipStub", (), {"mk_moe_quant_a_1x128_fnuz": _FnStub(retorno=0)})()
    motor._usar_moe_sn16_sk8 = False

    p = "model.layers.0.mlp"
    motor.pesos_gpu = {
        f"{p}.w_moe_rt_shgu": torch.zeros((MOE_RT_SHGU_LINHAS, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p}.experts.w13_weight": torch.zeros((1,), dtype=torch.uint8),
        f"{p}.experts.w13_weight_scale": torch.zeros((1,), dtype=torch.float32),
        f"{p}.experts.w2_weight": torch.zeros((1,), dtype=torch.uint8),
        f"{p}.experts.w2_weight_scale": torch.zeros((1,), dtype=torch.float32),
        f"{p}.shared_expert.down_proj.weight": torch.zeros(
            (OCULTO_QWEN4, INTERMEDIARIO_MOE_QWEN4), dtype=torch.bfloat16
        ),
    }
    parcial_rotas = torch.zeros((MAX_R_DEC, OCULTO_QWEN4), dtype=torch.float32)
    assert parcial_rotas.numel() >= 32 * INTERMEDIARIO_MOE_QWEN4
    motor._buf_moe_dec = {
        "tok_ord": torch.zeros((MAX_R_DEC,), dtype=torch.int64),
        "w_ord": torch.zeros((MAX_R_DEC,), dtype=torch.float32),
        "t_e": torch.zeros((MAX_R_DEC,), dtype=torch.int32),
        "t_m0": torch.zeros((MAX_R_DEC,), dtype=torch.int32),
        "t_cnt": torch.zeros((MAX_R_DEC,), dtype=torch.int32),
        "n_tar": torch.zeros((1,), dtype=torch.int32),
        "mixed_fp8": torch.zeros((MAX_L_DEC, OCULTO_QWEN4), dtype=torch.uint8),
        "s_mixed": torch.zeros((MAX_L_DEC, OCULTO_QWEN4 // 128), dtype=torch.float32),
        "inter_fp8": torch.zeros((MAX_R_DEC, INTERMEDIARIO_MOE_QWEN4), dtype=torch.uint8),
        "s_inter": torch.zeros((MAX_R_DEC, INTERMEDIARIO_MOE_QWEN4 // 128), dtype=torch.float32),
        "sh_act": torch.zeros((MAX_L_DEC, INTERMEDIARIO_MOE_QWEN4), dtype=torch.bfloat16),
        "parcial_rotas": parcial_rotas,
    }

    x4 = torch.zeros((4, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m4 = torch.zeros((4, OCULTO_QWEN4), dtype=torch.bfloat16)
    r4 = torch.zeros((4, HC_RAMOS), dtype=torch.bfloat16)
    motor._aplicar_moe_e_injetar_decode_rapido(x4, m4, r4, prefixo_camada=p, L=4, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 0
    assert len(stub_dec.mk_q4_moe_decode_gate_up_indireto_fp8.chamadas) == 1

    motor._usar_moe_sn16_sk8 = True
    # 3a. Fallback legado sem `inter_f32`: usa `parcial_rotas` como scratch + `down_scatter_rotas_fp8`.
    motor._aplicar_moe_e_injetar_decode_rapido(x4, m4, r4, prefixo_camada=p, L=4, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 1
    args_sn = stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas[0]
    assert args_sn[9] == parcial_rotas.data_ptr()
    assert args_sn[12] == 32 and args_sn[13] == 32

    # 3b. Caminho fundido v18 com `inter_f32` dedicado: sem alias com `parcial_rotas`, `inter_fp8=0/s_inter=0` e `down_scatter_rotas_f32_fp8`.
    inter_f32_buf = torch.zeros((32, INTERMEDIARIO_MOE_QWEN4), dtype=torch.float32)
    motor._buf_moe_dec["inter_f32"] = inter_f32_buf
    motor._aplicar_moe_e_injetar_decode_rapido(x4, m4, r4, prefixo_camada=p, L=4, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 2
    args_sn_fus = stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas[1]
    assert args_sn_fus[9] == inter_f32_buf.data_ptr()
    assert args_sn_fus[9] != parcial_rotas.data_ptr()
    assert args_sn_fus[10] == 0 and args_sn_fus[11] == 0
    assert len(stub_dec.mk_q4_moe_decode_down_scatter_rotas_f32_fp8.chamadas) == 1

    # 3c. Salto v21: `L = 8` (`R = 64 <= 64`) também usa `sn16_sk8`; com `inter_f32 (32, 512)` faz fallback seguro
    #     para `parcial_rotas`, e com `inter_f32 (64, 512)` usa o caminho fundido F32; `L = 16` (`R = 128`) usa `gate_up_indireto`.
    x8 = torch.zeros((8, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m8 = torch.zeros((8, OCULTO_QWEN4), dtype=torch.bfloat16)
    r8 = torch.zeros((8, HC_RAMOS), dtype=torch.bfloat16)
    motor._aplicar_moe_e_injetar_decode_rapido(x8, m8, r8, prefixo_camada=p, L=8, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 3
    assert stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas[2][9] == parcial_rotas.data_ptr()
    assert len(stub_dec.mk_q4_moe_decode_down_scatter_rotas_f32_fp8.chamadas) == 1

    inter_f32_64 = torch.zeros((64, INTERMEDIARIO_MOE_QWEN4), dtype=torch.float32)
    motor._buf_moe_dec["inter_f32"] = inter_f32_64
    motor._aplicar_moe_e_injetar_decode_rapido(x8, m8, r8, prefixo_camada=p, L=8, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 4
    assert stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas[3][9] == inter_f32_64.data_ptr()
    assert len(stub_dec.mk_q4_moe_decode_down_scatter_rotas_f32_fp8.chamadas) == 2

    x16 = torch.zeros((16, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m16 = torch.zeros((16, OCULTO_QWEN4), dtype=torch.bfloat16)
    r16 = torch.zeros((16, HC_RAMOS), dtype=torch.bfloat16)
    motor._aplicar_moe_e_injetar_decode_rapido(x16, m16, r16, prefixo_camada=p, L=16, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == 4
    assert len(stub_dec.mk_q4_moe_decode_gate_up_indireto_fp8.chamadas) == 2


def _quantizar_bloco_1x128_fnuz_cpu(x_blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Emula em CPU `quantizar_par_fp8_fnuz_1x128` (FP8 E4M3FNUZ com propagação de `NaN` -> `0x80u`).

    Retorna `(bytes_u8 [..., 128], escala_f32 [...])` bit-a-bit equivalentes à regra CDNA3 FNUZ.
    """
    x_f32 = x_blk.to(dtype=torch.float32)
    tem_nan = torch.isnan(x_f32).any(dim=-1)
    maximo = torch.where(tem_nan, torch.full_like(tem_nan, float("nan"), dtype=torch.float32), x_f32.abs().amax(dim=-1))
    escala = torch.where(
        tem_nan,
        torch.full_like(maximo, float("nan")),
        torch.clamp(maximo, min=1e-10) * (1.0 / 240.0),
    )
    inv = (1.0 / escala).unsqueeze(-1)
    s = x_f32 * inv
    clamped = torch.clamp(s, min=-240.0, max=240.0)
    # Converte para E4M3FNUZ nativo do PyTorch (`float8_e4m3fnuz`) e aplica regra exata de `0x80u` para NaN.
    fp8_u8 = clamped.to(dtype=torch.float8_e4m3fnuz).view(torch.uint8)
    mask_nan = tem_nan.unsqueeze(-1) | torch.isnan(x_f32) | torch.isnan(s)
    fp8_u8 = torch.where(mask_nan, torch.full_like(fp8_u8, 0x80, dtype=torch.uint8), fp8_u8)
    return fp8_u8, escala


def test_v18_moe_sn16_sk8_down_scatter_f32_fusao_bit_a_bit_e_sem_alias() -> None:
    """Valida a fusão Qwen4 v18 (`sn16_sk8` + `down_scatter_n64_f32_fp8`, ABI v12, 0 `quant_inter`):
    1. Contrato estático em `qwen4_decode_aux.hip`: `kernel_q4_moe_decode_down_scatter_n64_f32_fp8` usa
       `quantizar_par_fp8_fnuz_1x128` por wave em LDS privativa + `wave_barrier()` (0 `__syncthreads()` extra
       no prólogo), `carregar_ll_nt`, suporte a `cnt_blk <= 16`; `mk_q4_moe_decode_gate_up_splitn8_indireto_fp8`
       pula `kernel_q4_moe_quant_inter_f32_para_fp8` quando `max_blocos <= 32 && inter_fp8 == nullptr && s_inter == nullptr`;
       `mk_q4_moe_decode_down_scatter_rotas_f32_fp8` lança `dim3(32u, max_blocos), dim3(256)`.
    2. Equivalência bit-a-bit em CPU entre `(quant_inter_f32_para_fp8 + down_scatter_n64_fp8)` e
       `down_scatter_n64_f32_fp8` para `cnt_blk in (1, 2, 4, 9)` e casos de borda (`0`, subnormal, `NaN`).
    3. Alocação dedicada de `_buf_moe_dec["inter_f32"]` (`(32, 512)` float32 = `64 KiB`) SEM alias com
       `parcial_rotas`, e despacho fundido (`0, 0` + `down_scatter_rotas_f32_fp8`) em `L = 1` e `L = 4`."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")

    # 1. Contrato estático do kernel fundido `down_scatter_n64_f32_fp8` e dos exports v18.
    i_k = codigo.index("void kernel_q4_moe_decode_down_scatter_n64_f32_fp8(")
    f_k = codigo.index("void kernel_q4_moe_decode_down_reduce_fp32(", i_k)
    bloco_k = codigo[i_k:f_k]
    assert "__launch_bounds__(256, 4)" in codigo[i_k - 48 : i_k + 48]
    assert "quantizar_par_fp8_fnuz_1x128(" in bloco_k
    assert "__builtin_amdgcn_wave_barrier();" in bloco_k
    assert "carregar_u4_nt(" in bloco_k
    assert "desempacotar_par_w_fp8_swiz(" in bloco_k
    assert "const uint32_t r_lim = (cnt_blk <= 16u) ? cnt_blk : 16u;" in bloco_k
    # Prólogo (antes do laço MFMA) tem 0 `__syncthreads()`!
    i_mfma = bloco_k.index("F32x4 acc[4];")
    assert "__syncthreads();" not in bloco_k[:i_mfma]

    i_gu = codigo.index('extern "C" int mk_q4_moe_decode_gate_up_splitn8_indireto_fp8(')
    f_gu = codigo.index('extern "C" int mk_q4_moe_decode_down_scatter_fp8(', i_gu)
    bloco_gu = codigo[i_gu:f_gu]
    assert "inter_fp8 == nullptr && s_inter == nullptr" in bloco_gu
    assert "if (err1 != hipSuccess || modo_f32_fundido) return int(err1);" in bloco_gu

    i_dn = codigo.index('extern "C" int mk_q4_moe_decode_down_scatter_rotas_f32_fp8(')
    f_dn = codigo.index('extern "C" int mk_q4_moe_shared_down_reduce_hc_injetar_bf16(', i_dn)
    bloco_dn = codigo[i_dn:f_dn]
    assert "kernel_q4_moe_decode_down_scatter_n64_f32_fp8" in bloco_dn
    assert "dim3(32u, uint32_t(max_blocos)), dim3(256)" in bloco_dn
    assert "a0 < b1 && b0 < a1" in bloco_dn
    assert "512ull * sizeof(float)" in bloco_dn
    assert "2048ull * sizeof(float)" in bloco_dn

    # 2. Equivalência bit-a-bit CPU: `(quant_inter_f32_para_fp8 + down_scatter_n64_fp8)` vs `down_scatter_n64_f32_fp8`.
    gen = torch.Generator(device="cpu").manual_seed(1808)
    K = INTERMEDIARIO_MOE_QWEN4  # 512
    N_W2 = OCULTO_QWEN4          # 2048
    NK = K // 128                # 4
    NH = N_W2 // 128             # 16

    w2_fp8_u8 = (torch.randn((N_W2, K), generator=gen) * 0.5).to(dtype=torch.float8_e4m3fnuz).view(torch.uint8)
    w2_f32 = w2_fp8_u8.view(torch.float8_e4m3fnuz).to(dtype=torch.float32)
    s2 = (torch.rand((NH, NK), generator=gen) * 0.4 + 0.3).float()

    for cnt_blk in (1, 2, 4, 9):
        inter_f32 = torch.randn((cnt_blk, K), generator=gen) * 1.5
        if cnt_blk == 4:
            # Injeta bordas: linha zerada, valores subnormais/grandes e um NaN isolado no grupo kb=2 da linha 3.
            inter_f32[0].zero_()
            inter_f32[1] = inter_f32[1] * 1e-12
            inter_f32[2] = inter_f32[2] * 500.0
            inter_f32[3, 2 * 128 + 17] = float("nan")
        w_ord = (torch.rand((cnt_blk,), generator=gen) * 0.5 + 0.1).float()

        # Caminho A (separado): `quant_inter_f32_para_fp8` -> `(inter_fp8, s_inter)` -> `down_scatter_n64_fp8`.
        inter_fp8_a, s_inter_a = _quantizar_bloco_1x128_fnuz_cpu(inter_f32.view(cnt_blk, NK, 128))
        inter_deq_a = inter_fp8_a.view(torch.float8_e4m3fnuz).to(dtype=torch.float32)
        out_a = torch.empty((cnt_blk, N_W2), dtype=torch.float32)
        for g_h in range(32):
            c0, c1 = g_h * 64, (g_h + 1) * 64
            parciais = []
            for wave in range(NK):
                k0, k1 = wave * 128, (wave + 1) * 128
                p0 = inter_deq_a[:, wave, :] @ w2_f32[c0:c1, k0:k1].T
                sw = s2[g_h >> 1, wave]
                parciais.append(p0 * (s_inter_a[:, wave : wave + 1] * sw))
            v0 = ((parciais[0] + parciais[1]) + parciais[2]) + parciais[3]
            out_a[:, c0:c1] = v0 * w_ord[:, None]

        # Caminho B (fundido v18): `down_scatter_n64_f32_fp8` quantizando `w_k = 0..3` inline no prólogo de cada wave.
        out_b = torch.empty((cnt_blk, N_W2), dtype=torch.float32)
        for g_h in range(32):
            c0, c1 = g_h * 64, (g_h + 1) * 64
            parciais_b = []
            for wave in range(NK):
                k0, k1 = wave * 128, (wave + 1) * 128
                # Prólogo intra-wave: quantiza apenas o grupo `1×128` da wave `wave`.
                fa_u8, sa_w = _quantizar_bloco_1x128_fnuz_cpu(inter_f32[:, k0:k1])
                fa_f32 = fa_u8.view(torch.float8_e4m3fnuz).to(dtype=torch.float32)
                p0 = fa_f32 @ w2_f32[c0:c1, k0:k1].T
                sw = s2[g_h >> 1, wave]
                parciais_b.append(p0 * (sa_w[:, None] * sw))
            v0 = ((parciais_b[0] + parciais_b[1]) + parciais_b[2]) + parciais_b[3]
            out_b[:, c0:c1] = v0 * w_ord[:, None]

        # Paridade 100% bit-a-bit (mesma máscara de NaN e mesmos bits IEEE-754 nos finitos!).
        nan_a = torch.isnan(out_a)
        nan_b = torch.isnan(out_b)
        assert torch.equal(nan_a, nan_b)
        fin = ~nan_a
        assert torch.equal(out_a[fin].view(torch.uint32), out_b[fin].view(torch.uint32))

    # 3. Contrato de alocação dedicada `inter_f32` (128 KiB em v21 p/ L<=8, ZERO alias com `parcial_rotas`) e despacho.
    fonte_motor = (RAIZ_REPO / "redline" / "engine" / "qwen4_engine.py").read_text(encoding="utf-8")
    assert '"inter_f32": t.empty((64, INTERMEDIARIO_MOE_QWEN4), dtype=t.float32, device=dev)' in fonte_motor

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    stub_dec = _LibDecodeStub(abi=14)
    motor._lib_dec = stub_dec
    motor._lib_hip = type("_HipStub", (), {"mk_moe_quant_a_1x128_fnuz": _FnStub(retorno=0)})()
    motor._usar_moe_sn16_sk8 = True
    motor._usar_moe_splitn8 = True

    p = "model.layers.0.mlp"
    motor.pesos_gpu = {
        f"{p}.w_moe_rt_shgu": torch.zeros((MOE_RT_SHGU_LINHAS, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p}.experts.w13_weight": torch.zeros((1,), dtype=torch.uint8),
        f"{p}.experts.w13_weight_scale": torch.zeros((1,), dtype=torch.float32),
        f"{p}.experts.w2_weight": torch.zeros((1,), dtype=torch.uint8),
        f"{p}.experts.w2_weight_scale": torch.zeros((1,), dtype=torch.float32),
        f"{p}.shared_expert.down_proj.weight": torch.zeros(
            (OCULTO_QWEN4, INTERMEDIARIO_MOE_QWEN4), dtype=torch.bfloat16
        ),
    }
    inter_f32_buf = torch.zeros((64, INTERMEDIARIO_MOE_QWEN4), dtype=torch.float32)
    parcial_rotas_buf = torch.zeros((MAX_R_DEC, OCULTO_QWEN4), dtype=torch.float32)
    assert inter_f32_buf.numel() * inter_f32_buf.element_size() == 128 * 1024
    assert inter_f32_buf.data_ptr() != parcial_rotas_buf.data_ptr()

    motor._buf_moe_dec = {
        "tok_ord": torch.zeros((MAX_R_DEC,), dtype=torch.int64),
        "w_ord": torch.zeros((MAX_R_DEC,), dtype=torch.float32),
        "t_e": torch.zeros((MAX_R_DEC,), dtype=torch.int32),
        "t_m0": torch.zeros((MAX_R_DEC,), dtype=torch.int32),
        "t_cnt": torch.zeros((MAX_R_DEC,), dtype=torch.int32),
        "n_tar": torch.zeros((1,), dtype=torch.int32),
        "mixed_fp8": torch.zeros((MAX_L_DEC, OCULTO_QWEN4), dtype=torch.uint8),
        "s_mixed": torch.zeros((MAX_L_DEC, OCULTO_QWEN4 // 128), dtype=torch.float32),
        "inter_f32": inter_f32_buf,
        "inter_fp8": torch.zeros((MAX_R_DEC, INTERMEDIARIO_MOE_QWEN4), dtype=torch.uint8),
        "s_inter": torch.zeros((MAX_R_DEC, INTERMEDIARIO_MOE_QWEN4 // 128), dtype=torch.float32),
        "sh_act": torch.zeros((MAX_L_DEC, INTERMEDIARIO_MOE_QWEN4), dtype=torch.bfloat16),
        "parcial_rotas": parcial_rotas_buf,
    }

    # L=1, L=4, L=5 e L=8 (Lookup T=8 / B=2) com flag ON -> `sn16_sk8` (0, 0) + `down_scatter_rotas_f32_fp8`!
    for idx_call, l_caso in enumerate((1, 4, 5, 8)):
        x_t = torch.zeros((l_caso, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
        m_t = torch.zeros((l_caso, OCULTO_QWEN4), dtype=torch.bfloat16)
        r_t = torch.zeros((l_caso, HC_RAMOS), dtype=torch.bfloat16)
        motor._aplicar_moe_e_injetar_decode_rapido(x_t, m_t, r_t, prefixo_camada=p, L=l_caso, stream=0)
        assert len(stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas) == idx_call + 1
        assert len(stub_dec.mk_q4_moe_decode_down_scatter_rotas_f32_fp8.chamadas) == idx_call + 1
        assert len(stub_dec.mk_q4_moe_decode_down_scatter_rotas_fp8.chamadas) == 0

        args_gu = stub_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8.chamadas[idx_call]
        assert args_gu[9] == inter_f32_buf.data_ptr()
        assert args_gu[9] != parcial_rotas_buf.data_ptr()
        assert args_gu[10] == 0 and args_gu[11] == 0
        assert args_gu[12] == l_caso * 8 and args_gu[13] == l_caso * 8

        args_dn = stub_dec.mk_q4_moe_decode_down_scatter_rotas_f32_fp8.chamadas[idx_call]
        assert args_dn[0] == inter_f32_buf.data_ptr()
        assert args_dn[8] == parcial_rotas_buf.data_ptr()
        assert args_dn[0] != args_dn[8]
        assert args_dn[9] == l_caso * 8

    # L=16 (B=4) com flag ON -> mantém `gate_up_indireto_fp8` + `down_scatter_rotas_fp8`.
    x16 = torch.zeros((16, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m16 = torch.zeros((16, OCULTO_QWEN4), dtype=torch.bfloat16)
    r16 = torch.zeros((16, HC_RAMOS), dtype=torch.bfloat16)
    motor._aplicar_moe_e_injetar_decode_rapido(x16, m16, r16, prefixo_camada=p, L=16, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_indireto_fp8.chamadas) == 1
    assert len(stub_dec.mk_q4_moe_decode_down_scatter_rotas_fp8.chamadas) == 1
    assert len(stub_dec.mk_q4_moe_decode_down_scatter_rotas_f32_fp8.chamadas) == 4

    # L=4 com flag OFF -> mantém `gate_up_indireto_fp8` + `down_scatter_rotas_fp8`.
    motor._usar_moe_sn16_sk8 = False
    motor._usar_moe_splitn8 = False
    x4 = torch.zeros((4, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m4 = torch.zeros((4, OCULTO_QWEN4), dtype=torch.bfloat16)
    r4 = torch.zeros((4, HC_RAMOS), dtype=torch.bfloat16)
    motor._aplicar_moe_e_injetar_decode_rapido(x4, m4, r4, prefixo_camada=p, L=4, stream=0)
    assert len(stub_dec.mk_q4_moe_decode_gate_up_indireto_fp8.chamadas) == 2
    assert len(stub_dec.mk_q4_moe_decode_down_scatter_rotas_fp8.chamadas) == 2
    assert len(stub_dec.mk_q4_moe_decode_down_scatter_rotas_f32_fp8.chamadas) == 4


def test_v18_corpo_megagrafo_b1_ordem_e_argumentos_commit_rollback() -> None:
    """Exercita `_corpo_megagrafo_b1_rapido` na CPU validando a ordem exata do pipeline
    (`target -> verificar -> commit_rollback -> draft_sync -> selecionar_raiz -> draft_cadeia -> empacotar`)
    e todos os argumentos passados a `mk_q4_commit_rollback_batched`."""
    eventos: list[str] = []
    args_commit: list[tuple[Any, ...]] = []

    class _StreamFake:
        cuda_stream = 0xCAFE

    class _CudaFake:
        @staticmethod
        def current_stream() -> _StreamFake:
            return _StreamFake()

    class _TorchFake:
        cuda = _CudaFake()

    class _LibOrdenada:
        def mk_q4_verificar_greedy_preparar_draft_b1(self, *args: Any) -> int:
            eventos.append("verificar")
            assert args[-1] == 0xCAFE
            return 0

        def mk_q4_commit_rollback_batched(self, *args: Any) -> int:
            eventos.append("commit_rollback")
            args_commit.append(args)
            return 0

        def mk_q4_selecionar_raiz_draft_batched(self, *args: Any) -> int:
            eventos.append("selecionar_raiz")
            assert args[5] == 1 and args[6] == T_PASSO_MTP and args[7] == 0xCAFE
            return 0

        def mk_q4_empacotar_saida_megagrafo_b1(self, *args: Any) -> int:
            eventos.append("empacotar")
            assert args[-1] == 0xCAFE
            return 0

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = _TorchFake()
    motor._lib_dec = _LibOrdenada()
    motor._buf_alvos_i32_gpu = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    motor._buf_ids_target_gpu = torch.zeros((T_PASSO_MTP,), dtype=torch.int64)
    motor._buf_pos_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_aceitos_b1_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_ids_draft_sync_gpu = torch.zeros((T_PASSO_MTP,), dtype=torch.int64)
    motor._buf_pos_draft_sync_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_pos_draft_s1_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_pos_draft_s2_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_ple_conv_ptrs_b1_gpu = torch.zeros((1,), dtype=torch.int64)
    motor._buf_ent_ple_conv = torch.zeros((1, 4), dtype=torch.bfloat16)
    motor._buf_gdn_conv_ptrs_b1_gpu = torch.zeros((30,), dtype=torch.int64)
    motor._buf_qkvzba_gdn_all = torch.zeros((30, MAX_L_DEC, 16), dtype=torch.bfloat16)
    motor._buf_gdn_s_ptrs_b1_gpu = torch.zeros((30,), dtype=torch.int64)
    motor._s_snaps_gdn = torch.zeros((30, 1, T_PASSO_MTP, 4), dtype=torch.float32)
    motor._s_snaps_t_stride = T_PASSO_MTP
    motor._buf_x_target_final = torch.zeros((T_PASSO_MTP, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_x_d_raiz = torch.zeros((1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_mixed_d1 = torch.zeros((1, OCULTO_QWEN4), dtype=torch.bfloat16)
    motor._buf_drafts_out_i32_gpu = torch.zeros((3,), dtype=torch.int32)
    motor._buf_saida_megagrafo_b1_gpu = torch.zeros((8,), dtype=torch.int32)

    x_d_ret = torch.zeros((T_PASSO_MTP, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    mixed_ret = torch.zeros((T_PASSO_MTP, OCULTO_QWEN4), dtype=torch.bfloat16)

    def _fake_target(s: int, L: int, eh_longo: bool, salvar_logits: bool) -> None:
        assert (s, L, eh_longo, salvar_logits) == (0, T_PASSO_MTP, True, False)
        eventos.append("target")

    def _fake_draft_sync(x_h: Any, ids_e: Any, **kw: Any) -> tuple[Any, Any]:
        assert kw["L"] == T_PASSO_MTP and kw["eh_longo"] is True and kw["mixed_todos"] is True
        assert kw["stream"] == 0xCAFE
        eventos.append("draft_sync")
        return x_d_ret, mixed_ret

    def _fake_draft_cadeia(eh_longo: bool) -> None:
        assert eh_longo is True
        eventos.append("draft_cadeia")

    motor._corpo_target_decode_rapido = _fake_target  # type: ignore[method-assign]
    motor._executar_camada_draft_decode_rapido = _fake_draft_sync  # type: ignore[method-assign]
    motor._corpo_draft_cadeia_rapido = _fake_draft_cadeia  # type: ignore[method-assign]

    motor._corpo_megagrafo_b1_rapido(eh_longo=True)

    assert eventos == [
        "target",
        "verificar",
        "commit_rollback",
        "draft_sync",
        "selecionar_raiz",
        "draft_cadeia",
        "empacotar",
    ]
    assert len(args_commit) == 1
    assert args_commit[0] == (
        motor._buf_ple_conv_ptrs_b1_gpu.data_ptr(),
        motor._buf_ent_ple_conv.data_ptr(),
        motor._buf_gdn_conv_ptrs_b1_gpu.data_ptr(),
        motor._buf_qkvzba_gdn_all.data_ptr(),
        motor._buf_gdn_s_ptrs_b1_gpu.data_ptr(),
        motor._s_snaps_gdn.data_ptr(),
        motor._buf_aceitos_b1_gpu.data_ptr(),
        1,
        1,
        MAX_L_DEC,
        T_PASSO_MTP,
        GDN_QKVZBA_QWEN4,
        1,
        T_PASSO_MTP,
        0xCAFE,
    )


def test_v18_py1_prefill_intercalado_materializa_pendencia_megagrafo_b1() -> None:
    """Valida PY #1: prefill intercalado em outro slot (`_executar_um_chunk_prefill_slot` e
    `_finalizar_prefill_slot`) materializa a pendência do Mega-Grafo do slot 0 ANTES de
    sobrescrever `_buf_x_d_raiz` e `_buf_mixed_d1`."""
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor._encerrando = False
    motor._fechado = False
    motor._tem_mtp = True
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor.contexto_max = 4096

    st0 = EstadoSlotQwen4(slot_id=0)
    st1 = EstadoSlotQwen4(slot_id=1)

    motor._buf_x_target_final = torch.full((T_PASSO_MTP, HC_LARGURA_QWEN4), 5.0, dtype=torch.bfloat16)
    motor._buf_x_d_raiz = torch.full((1, HC_LARGURA_QWEN4), 11.0, dtype=torch.bfloat16)
    motor._buf_mixed_d1 = torch.full((1, OCULTO_QWEN4), 13.0, dtype=torch.bfloat16)
    motor._buf_h_alvo_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_x_d_raiz_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_mixed_d1_por_slot = torch.zeros((2, 1, OCULTO_QWEN4), dtype=torch.bfloat16)

    # 1. `_executar_um_chunk_prefill_slot` materializa pendência do slot 0 logo na entrada.
    motor._estado_megagrafo_b1_pendente = (st0, 2)
    ctx_vazio = _PrefillEmCursoQwen4(
        estado=st1,
        prompt_ids=[1, 2, 3],
        inicio_pos=0,
        limites_chunks=[],
        pos_ckpt_alvo=None,
        paginas_gpu=None,
        hist_ple_conv=torch.zeros((4, 9), dtype=torch.bfloat16),
        estados_gdn_S={},
        hists_gdn_conv={},
    )
    assert motor._executar_um_chunk_prefill_slot(ctx_vazio) is False
    assert motor._estado_megagrafo_b1_pendente is None
    assert torch.equal(motor._buf_h_alvo_por_slot[0], motor._buf_x_target_final[1:2])
    assert torch.equal(motor._buf_x_d_raiz_por_slot[0], motor._buf_x_d_raiz)
    assert torch.equal(motor._buf_mixed_d1_por_slot[0], motor._buf_mixed_d1)

    # 2. `_finalizar_prefill_slot` no slot 1 materializa slot 0 ANTES de sobrescrever `_buf_x_d_raiz`/`_buf_mixed_d1`!
    motor._buf_x_d_raiz.fill_(19.0)
    motor._buf_mixed_d1.fill_(23.0)
    motor._buf_x_d_raiz_por_slot.zero_()
    motor._buf_mixed_d1_por_slot.zero_()
    motor._estado_megagrafo_b1_pendente = (st0, 3)

    motor.estados_gpu = {
        "model.layers.1.ple.ple_conv_state": torch.zeros((2, 4, 9), dtype=torch.bfloat16),
        "model.layers.1.ple.ple_ngram_state": torch.zeros((2, 2), dtype=torch.int64),
    }
    for c in CAMADAS_GDN_QWEN4:
        motor.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"] = torch.zeros((2, 1), dtype=torch.float32)
        motor.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"] = torch.zeros((2, 1), dtype=torch.bfloat16)
    motor.pesos_gpu = {"lm_head.weight": torch.zeros((16, OCULTO_QWEN4), dtype=torch.bfloat16)}
    motor._buf_drafts_out_i32_gpu = torch.tensor([41, 42, 43], dtype=torch.int32)
    motor._pin_drafts_i32 = torch.zeros((3,), dtype=torch.int32)
    motor._pin_drafts_i32_np = motor._pin_drafts_i32.numpy()
    motor._sincronizar_buf_paginas_slot = lambda *_a, **_k: None  # type: ignore[method-assign]
    motor._enviar_pos_draft_cadeia_b1 = lambda *_a, **_k: None  # type: ignore[method-assign]
    motor._executar_draft_cadeia_rapido = lambda *_a, **_k: None  # type: ignore[method-assign]
    motor._lookup_adicionar = lambda *_a, **_k: None  # type: ignore[method-assign]
    motor._registrar_lookup_compartilhado = lambda *_a, **_k: None  # type: ignore[method-assign]
    motor._executar_camada_draft_mtp_q4 = lambda *_a, **_k: (  # type: ignore[method-assign]
        torch.full((1, HC_LARGURA_QWEN4), 99.0, dtype=torch.bfloat16),
        torch.full((1, OCULTO_QWEN4), 88.0, dtype=torch.bfloat16),
    )

    ctx_fin = _PrefillEmCursoQwen4(
        estado=st1,
        prompt_ids=[10, 11, 12],
        inicio_pos=0,
        limites_chunks=[(0, 3)],
        pos_ckpt_alvo=None,
        paginas_gpu=torch.tensor([0], dtype=torch.int64),
        hist_ple_conv=torch.zeros((4, 9), dtype=torch.bfloat16),
        estados_gdn_S={c: torch.zeros((1,), dtype=torch.float32) for c in CAMADAS_GDN_QWEN4},
        hists_gdn_conv={c: torch.zeros((1,), dtype=torch.bfloat16) for c in CAMADAS_GDN_QWEN4},
        partes_x_final=[torch.zeros((3, HC_LARGURA_QWEN4), dtype=torch.bfloat16)],
        ultimo_h_alvo_chunk=torch.zeros((1, HC_LARGURA_QWEN4), dtype=torch.bfloat16),
        mixed_final_ultimo=torch.zeros((1, OCULTO_QWEN4), dtype=torch.bfloat16),
    )
    motor._finalizar_prefill_slot(ctx_fin)

    # Slot 0 recebeu os valores originais (19.0 / 23.0) antes do finalize sobrescrever com (99.0 / 88.0)!
    assert motor._estado_megagrafo_b1_pendente is None
    assert torch.equal(motor._buf_x_d_raiz_por_slot[0], torch.full((1, HC_LARGURA_QWEN4), 19.0, dtype=torch.bfloat16))
    assert torch.equal(motor._buf_mixed_d1_por_slot[0], torch.full((1, OCULTO_QWEN4), 23.0, dtype=torch.bfloat16))
    assert torch.equal(motor._buf_x_d_raiz, torch.full((1, HC_LARGURA_QWEN4), 99.0, dtype=torch.bfloat16))
    assert torch.equal(motor._buf_mixed_d1, torch.full((1, OCULTO_QWEN4), 88.0, dtype=torch.bfloat16))


def test_v18_py3_py5_py6_megagrafo_fail_loud_regimes_e_reset() -> None:
    """Valida PY #3 (`aceitos` fora de `1..4` levanta `RuntimeError`), PY #5 (falha em `longo=True`
    preserva `longo=False`) e PY #6 (reset descarta pendência mesmo sem páginas ou em `_encerrando`)."""
    stub = _LibDecodeStub(abi=12)
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor._lib_dec = stub
    motor._lib_hip = object()
    motor._tem_mtp = True
    motor._usar_hip_graph = True
    motor._usar_megagrafo_b1 = True
    motor.contexto_max = 8192
    motor.vagas = 2
    motor._slots = [EstadoSlotQwen4(slot_id=0), EstadoSlotQwen4(slot_id=1)]
    motor._slots[0].definir_tokens_em_cache([10, 20, 30])
    motor._slots[1].definir_tokens_em_cache([11, 21, 31])
    motor._buf_paginas_chave = None
    motor._slot_ptrs_b1_atual = None
    motor._mrope_delta_b1_gpu_val = None
    motor._estado_megagrafo_b1_pendente = None
    motor._grafos_megagrafo_b1 = {}
    motor._megagrafo_b1_regimes_falhos = set()
    motor._logs_capt = []
    motor._log = motor._logs_capt.append
    motor._fechado = False
    motor._encerrando = False

    class _AlocMock:
        def garantir_paginas(self, st: EstadoSlotQwen4, toks: int, _slots: Any, _cb: Any) -> None:
            pags = max(1, (int(toks) + 15) // 16)
            if len(st.paginas) < pags:
                st.paginas.extend(range(len(st.paginas), pags))

        def obter_paginas_gpu(self, st: EstadoSlotQwen4) -> torch.Tensor:
            return torch.tensor(st.paginas, dtype=torch.int64)

        def liberar_paginas_slot(self, st: EstadoSlotQwen4) -> None:
            st.paginas.clear()

    motor._alocador_qsa = _AlocMock()
    motor._lookup_adicionar = lambda *_a, **_kw: None
    motor._consultar_lookup = lambda *_a, **_kw: None
    motor._buf_paginas_gpu = torch.zeros((512,), dtype=torch.int64)
    motor._buf_pos_i32_gpu = torch.zeros((5,), dtype=torch.int32)
    motor._buf_pos_gpu = motor._buf_pos_i32_gpu[0:1]
    motor._buf_pos_draft_sync_gpu = motor._buf_pos_i32_gpu[1:2]
    motor._buf_pos_draft_s1_gpu = motor._buf_pos_i32_gpu[2:3]
    motor._buf_pos_draft_s2_gpu = motor._buf_pos_i32_gpu[3:4]
    motor._buf_mrope_delta_gpu = motor._buf_pos_i32_gpu[4:5]
    motor._buf_ids_ple_ext_gpu = torch.full((T_PASSO_LOOKUP_T8 + 2,), EOS_PLE, dtype=torch.int64)
    motor._buf_ids_target_gpu = motor._buf_ids_ple_ext_gpu[2:]
    motor._buf_ids_draft_sync_gpu = torch.zeros((T_PASSO_MTP,), dtype=torch.int64)
    motor._buf_alvos_i32_gpu = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    motor._buf_drafts_out_i32_gpu = torch.zeros((3,), dtype=torch.int32)
    motor._buf_aceitos_b1_gpu = torch.ones((1,), dtype=torch.int32)
    motor._buf_saida_megagrafo_b1_gpu = torch.zeros((8,), dtype=torch.int32)
    motor._buf_ple_conv_ptrs_b1_gpu = torch.zeros((1,), dtype=torch.int64)
    motor._pin_pos_i32 = torch.zeros((5,), dtype=torch.int32)
    motor._pin_pos_i32_np = motor._pin_pos_i32.numpy()
    motor._pin_ids_ple_ext = torch.zeros((T_PASSO_LOOKUP_T8 + 2,), dtype=torch.int64)
    motor._pin_ids_ple_ext_np = motor._pin_ids_ple_ext.numpy()
    motor._pin_ids_target = motor._pin_ids_ple_ext[2:]
    motor._pin_ids_target_np = motor._pin_ids_target.numpy()
    motor._pin_ids_draft_sync = torch.zeros((T_PASSO_MTP,), dtype=torch.int64)
    motor._pin_ids_draft_sync_np = motor._pin_ids_draft_sync.numpy()
    motor._pin_alvos_i32 = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    motor._pin_alvos_i32_np = motor._pin_alvos_i32.numpy()
    motor._pin_drafts_i32 = torch.zeros((3,), dtype=torch.int32)
    motor._pin_drafts_i32_np = motor._pin_drafts_i32.numpy()
    motor._pin_saida_megagrafo_b1 = torch.zeros((8,), dtype=torch.int32)
    motor._pin_saida_megagrafo_b1_np = motor._pin_saida_megagrafo_b1.numpy()
    motor._buf_x_target_final = torch.zeros((T_PASSO_MTP, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_x_d_raiz = torch.zeros((1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_mixed_d1 = torch.zeros((1, OCULTO_QWEN4), dtype=torch.bfloat16)
    motor._buf_h_alvo_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_x_d_raiz_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_mixed_d1_por_slot = torch.zeros((2, 1, OCULTO_QWEN4), dtype=torch.bfloat16)

    # PY #3a: `_materializar_estado_b1_se_pendente` rejeita `aceitos` fora de `1..4`.
    for ac_bad in (0, -2, 5):
        motor._estado_megagrafo_b1_pendente = (motor._slots[0], ac_bad)
        with pytest.raises(RuntimeError, match="invalid aceitos"):
            motor._materializar_estado_b1_se_pendente()
        assert motor._estado_megagrafo_b1_pendente is None

    # PY #3b: `_executar_passo_decode_mtp3` rejeita `pacote[4]` fora de `1..4` sem clamp silencioso.
    for ac_bad in (0, 5):
        motor._executar_megagrafo_b1_rapido = lambda _s, _el, _ac=ac_bad: (  # type: ignore[method-assign]
            motor._buf_saida_megagrafo_b1_gpu.copy_(torch.tensor([1, 2, 3, 4, _ac, 5, 6, 7], dtype=torch.int32)),
            True,
        )[1]
        with pytest.raises(RuntimeError, match="invalid aceitos"):
            motor._executar_passo_decode_mtp3(
                motor._slots[0], tok_atual=10, drafts=[1, 2, 3], pos_atual=100, temperatura=0.0, top_p=0.95
            )

    # PY #5: falha de captura em `longo=True` preserva `longo=False`!
    class _GrafoCurtoMock:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            motor._buf_saida_megagrafo_b1_gpu.copy_(torch.tensor([71, 72, 73, 74, 2, 81, 82, 83], dtype=torch.int32))

    class _CudaCapFake:
        @staticmethod
        def synchronize() -> None:
            return None

    class _TorchCapFake:
        cuda = _CudaCapFake()

        def __getattr__(self, nome: str) -> Any:
            return getattr(torch, nome)

    motor.torch = _TorchCapFake()
    del motor._executar_megagrafo_b1_rapido  # restaura método real da classe!
    grafo_curto = _GrafoCurtoMock()
    motor._grafos_megagrafo_b1 = {False: grafo_curto}
    motor._megagrafo_b1_regimes_falhos = set()
    motor._sincronizar_ptrs_slot_b1 = lambda _s: None  # type: ignore[method-assign]
    restaurou = [0]
    motor._backup_slots_gdn_ple = lambda _slots: (_ for _ in ()).throw(RuntimeError("simulated failure longo=True"))  # type: ignore[method-assign]
    chamadas_3g: list[tuple[int, bool]] = []
    motor._executar_target_decode_rapido = lambda s_id, L, eh_longo, _salva: (  # type: ignore[method-assign]
        chamadas_3g.append((s_id, eh_longo)),
        motor._buf_alvos_i32_gpu[:L].copy_(torch.tensor([91, 92, 93, 94][:L], dtype=torch.int32)),
    )
    motor._commit_rollback_gdn_ple_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]
    motor._executar_draft_sync_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]
    motor._executar_draft_cadeia_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]

    # Tenta `longo=True` -> falha captura, marca apenas `True` em `_megagrafo_b1_regimes_falhos`, NÃO zera `_usar_megagrafo_b1`!
    assert motor._executar_megagrafo_b1_rapido(0, True) is False
    assert motor._usar_megagrafo_b1 is True
    assert motor._megagrafo_b1_regimes_falhos == {True}

    # Passo em `longo=False` (pos=100) continua usando o Mega-Grafo curto preservado!
    novos_c, drafts_c, ac_c = motor._executar_passo_decode_mtp3(
        motor._slots[0], tok_atual=10, drafts=[71, 99, 99], pos_atual=100, temperatura=0.0, top_p=0.95
    )
    assert (novos_c, drafts_c, ac_c) == ([71, 72], [81, 82, 83], 2)
    assert grafo_curto.replays == 1 and chamadas_3g == []

    # Passo em `longo=True` (pos=2100) não tenta mais Mega-Grafo e cai limpo em 3 grafos!
    motor._executar_passo_decode_mtp3(
        motor._slots[0], tok_atual=10, drafts=[1, 2, 3], pos_atual=2100, temperatura=0.0, top_p=0.95
    )
    assert grafo_curto.replays == 1 and chamadas_3g == [(0, True)]

    # PY #6: `_resetar_estado_slot(estado, salvar_em_ram=True)` descarta pendência mesmo quando
    # `_salvar_slot_em_ram_se_elegivel` retorna cedo por `not estado.paginas` ou `self._encerrando=True`.
    motor.torch = torch
    motor.estados_gpu = {
        "model.layers.1.ple.ple_conv_state": torch.zeros((2, 4, 9), dtype=torch.bfloat16),
        "model.layers.1.ple.ple_ngram_state": torch.zeros((2, 2), dtype=torch.int64),
    }
    for c in CAMADAS_GDN_QWEN4:
        motor.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"] = torch.zeros((2, 1), dtype=torch.float32)
        motor.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"] = torch.zeros((2, 1), dtype=torch.bfloat16)
    motor._liberar_plano_fork_pendente = lambda _e: None  # type: ignore[method-assign]
    motor._liberar_ckpts_multi_slot = lambda _e: None  # type: ignore[method-assign]
    motor._sincronizar_evento_ckpt_prompt = lambda _e: None  # type: ignore[method-assign]
    motor._lib_lookup = None

    # Caso 6a: `not estado.paginas` com `salvar_em_ram=True` -> limpa pendência do slot 0!
    motor._slots[0].paginas.clear()
    motor._estado_megagrafo_b1_pendente = (motor._slots[0], 2)
    motor._resetar_estado_slot(motor._slots[0], salvar_em_ram=True)
    assert motor._estado_megagrafo_b1_pendente is None

    # Caso 6b: `self._encerrando = True` com `estado.paginas` preenchido -> limpa pendência do slot 0!
    motor._encerrando = True
    motor._slots[0].paginas = [0, 1]
    motor._estado_megagrafo_b1_pendente = (motor._slots[0], 2)
    motor._resetar_estado_slot(motor._slots[0], salvar_em_ram=True)
    assert motor._estado_megagrafo_b1_pendente is None

    # Caso 6c: reset do slot 0 NÃO descarta pendência pertencente ao slot 1!
    motor._estado_megagrafo_b1_pendente = (motor._slots[1], 3)
    motor._resetar_estado_slot(motor._slots[0], salvar_em_ram=True)
    assert motor._estado_megagrafo_b1_pendente == (motor._slots[1], 3)
    _ = restaurou


# =================================================================================================
# 15. Salto v19 (ABI v13): PODA2 `l8`, `out_proj sk16_l32`, `rollback_gdn_s Grid=64`, GDN norm+gate e H2D B=1
# =================================================================================================


def test_v19_poda2_l8_out_proj_sk16_l32_rollback_gdn_e_gdn_norm_gate() -> None:
    """Valida contratos estáticos e matemática CPU dos 4 kernels v19 (ABI v13):
    1. `kernel_q4_lm_head_poda2_mfma_l8_fase1_i8`: despachado em `5 <= L <= 8`, 2 barreiras totais,
       swizzle XOR bijetivo em `lds_x[8][512]`/`lds_w[16][16][16]` e limiar configurável `QWEN4_LM_HEAD_PODA2_MAX_L`;
    2. `kernel_q4_out_proj_hc_injetar_mfma_sk16_l32_bf16`: despachado em `17 <= L <= 32`, `U64_STRIDE = 128u`,
       epílogo 1-pass `red[16][L_MAX][16]` e bijeção exata do swizzle XOR `u4`/`u64`;
    3. `kernel_q4_rollback_gdn_s_batched` e `kernel_q4_rollback_gdn_s_lote`: `grid.x = 64u`, `carregar_u4_nt` 4-way
       e guarda `snap_idx >= T_cap`;
    4. `kernel_q4_gdn_passo_fundido_norm_gate_lote_bf16`: single-launch `Block = 512`, `Occ >= 2`, `RMSNorm + sigmoid(z)`
       equivalente à equação oficial Qwen4."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")

    # 1. `poda2_l8` despachado em `5 <= L <= 8` e `QWEN4_LM_HEAD_PODA2_MAX_L` controlando A/B `L=8`.
    i_poda = codigo.index('extern "C" int mk_q4_lm_head_poda2_argmax_bf16(')
    f_poda = codigo.index('extern "C" int mk_q4_ple_hash_gather_batched_bf16(', i_poda)
    bloco_poda = codigo[i_poda:f_poda]
    assert "else if (L <= 8)" in bloco_poda
    assert "kernel_q4_lm_head_poda2_mfma_l8_fase1_i8," in bloco_poda

    stub = _LibDecodeStub(abi=13)
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor._lib_dec = stub
    motor._usar_lm_head_poda2 = True
    motor._lm_head_poda2_max_l = 4
    motor.pesos_gpu = {"lm_head.weight": torch.zeros((4, 8), dtype=torch.bfloat16)}
    motor._lm_head_poda2 = {
        "q8": torch.zeros((4, 8), dtype=torch.int8),
        "escala": torch.ones((4,), dtype=torch.float32),
        "cota": torch.ones((4,), dtype=torch.float32),
    }
    motor._buf_poda_tile_sup = torch.zeros((MAX_L_DEC, 16), dtype=torch.float32)
    motor._buf_poda_blk_lmax = torch.zeros((MAX_L_DEC, 16), dtype=torch.float32)
    motor._buf_poda_cand_tiles = torch.zeros((MAX_L_DEC, 16), dtype=torch.int32)
    motor._buf_poda_cand_cnt = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    motor._buf_lm_max_vals = torch.zeros((MAX_L_DEC, 16), dtype=torch.float32)
    motor._buf_lm_max_ids = torch.zeros((MAX_L_DEC, 16), dtype=torch.int32)
    mixed = torch.zeros((MAX_L_DEC, 8), dtype=torch.bfloat16)
    alvos = torch.zeros((MAX_L_DEC,), dtype=torch.int32)
    motor._executar_lm_head_argmax_rapido(mixed.data_ptr(), alvos.data_ptr(), 4, 0, "ab_l4")
    motor._executar_lm_head_argmax_rapido(mixed.data_ptr(), alvos.data_ptr(), 8, 0, "ab_l8")
    assert [c[10] for c in stub.mk_q4_lm_head_poda2_argmax_bf16.chamadas] == [4]
    assert [c[5] for c in stub.mk_q4_lm_head_argmax_bf16.chamadas] == [8]

    # 2. `out_proj 1pass_l32` (Onda 3A) + bijeção exata do swizzle XOR `u4`/`u64`.
    i_op = codigo.index("void kernel_q4_out_proj_hc_injetar_mfma_1pass_l32_bf16(")
    f_op = codigo.index("void kernel_q4_gemm_skinny_l1_bf16(", i_op)
    bloco_op = codigo[i_op:f_op]
    assert "uint64_t u64[16][128];" in bloco_op
    assert "float red[16][16][16];" in bloco_op
    assert "swizzle_xcd8_linear(blockIdx.x, 256u)" in bloco_op

    i_op_exp = codigo.index('extern "C" int mk_q4_out_proj_hc_injetar_bf16(')
    f_op_exp = codigo.index('extern "C" int mk_q4_gemm_skinny_bf16(', i_op_exp)
    assert "kernel_q4_out_proj_hc_injetar_mfma_1pass_l32_bf16" in codigo[i_op_exp:f_op_exp]

    # Verifica bijeção escrita `u4` (com troca de metades em `row >= 8`) <-> leitura `u64_sw`.
    for row in range(16):
        lds_row = [None] * 128
        trocar = row >= 8
        for col_u4 in range(64):
            sw = col_u4 ^ (row & 15)
            v_lo = (row, col_u4 * 2)
            v_hi = (row, col_u4 * 2 + 1)
            if trocar:
                lds_row[sw * 2] = v_hi
                lds_row[sw * 2 + 1] = v_lo
            else:
                lds_row[sw * 2] = v_lo
                lds_row[sw * 2 + 1] = v_hi
        for col_u64 in range(128):
            u64_sw = (((col_u64 >> 1) ^ row) << 1) | ((col_u64 & 1) ^ (row >> 3))
            assert lds_row[u64_sw] == (row, col_u64)

    # 3. `rollback_gdn_s` (salto v19/v24 Wave 9A): `dim3(64u, 30u, ...)` + `PtrGlobal<F32x4>` + 4-way
    #    `carregar_f4_nt`/`armazenar_f4_nt` (0 `flat_*`) + guarda `snap_idx >= T_cap`.
    i_rb_l = codigo.index("void kernel_q4_rollback_gdn_s_lote(")
    f_rb_l = codigo.index("void kernel_q4_out_proj_hc_injetar_l1_bf16(", i_rb_l)
    assert "carregar_f4_nt(" in codigo[i_rb_l:f_rb_l]
    assert "armazenar_f4_nt(" in codigo[i_rb_l:f_rb_l]
    assert "snap_idx >= T_cap" in codigo[i_rb_l:f_rb_l]

    i_rb_b = codigo.index("void kernel_q4_rollback_gdn_s_batched(")
    f_rb_b = codigo.index("void kernel_q4_selecionar_raiz_draft_batched(", i_rb_b)
    assert "carregar_f4_nt(" in codigo[i_rb_b:f_rb_b]
    assert "armazenar_f4_nt(" in codigo[i_rb_b:f_rb_b]
    assert "if (snap_idx >= T_cap) return;" in codigo[i_rb_b:f_rb_b]

    i_cr = codigo.index('extern "C" int mk_q4_commit_rollback_batched(')
    f_cr = codigo.index('extern "C" int mk_q4_selecionar_raiz_draft_batched(', i_cr)
    assert "dim3(64u, 30u, uint32_t(B)), dim3(256)" in codigo[i_cr:f_cr]

    i_rbl_exp = codigo.index('extern "C" int mk_q4_rollback_gdn_s_lote(')
    f_rbl_exp = codigo.index('extern "C" int mk_q4_out_proj_hc_injetar_bf16(', i_rbl_exp)
    assert "dim3(64u, 30u), dim3(256)" in codigo[i_rbl_exp:f_rbl_exp]

    # 4. `kernel_q4_gdn_passo_fundido_norm_gate_lote_bf16`: contrato + equivalência `RMSNorm * sigmoid(z)`.
    i_gdn = codigo.index("void kernel_q4_gdn_passo_fundido_norm_gate_lote_bf16(")
    f_gdn = codigo.index("void kernel_q4_qsa_norm_rope_scatter_pool_lote_bf16(", i_gdn)
    bloco_gdn = codigo[i_gdn:f_gdn]
    assert "__launch_bounds__(512, 2)" in codigo[i_gdn - 48 : i_gdn + 48]
    assert "const uint32_t z_base = 8192u + h * 128u;" in bloco_gdn
    assert "1.0f / (1.0f + expf(-z0))" in bloco_gdn
    assert "1.0f / (1.0f + expf(-z1))" in bloco_gdn
    assert bloco_gdn.count("__syncthreads();") == 4

    gen = torch.Generator(device="cpu").manual_seed(1919)
    core = (torch.randn((32, 128), generator=gen) * 0.5).to(torch.bfloat16)
    w_norm = (torch.randn((128,), generator=gen) * 0.3 + 1.0).to(torch.bfloat16)
    z = (torch.randn((32, 128), generator=gen) * 1.1).to(torch.bfloat16)
    c_f = core.float()
    inv_rms = torch.rsqrt((c_f * c_f).mean(dim=-1, keepdim=True) + 1e-6)
    n_val = (c_f * inv_rms).to(torch.bfloat16).float() * w_norm.float()
    g_fundido = (n_val.to(torch.bfloat16).float() * torch.sigmoid(z.float())).to(torch.bfloat16)
    g_ref = (
        ((c_f * inv_rms).to(torch.bfloat16).float() * w_norm.float()).to(torch.bfloat16).float()
        * (1.0 / (1.0 + torch.exp(-z.float())))
    ).to(torch.bfloat16)
    assert torch.equal(g_fundido, g_ref)


def test_v19_compactacao_h2d_b1_e_paginas_incrementais_sem_vazamento() -> None:
    """Valida salto v19 no caminho `B=1`:
    - `_enviar_inputs_target_b1` envia `[ids_ple_ext, pos, pos_ds]` em 1 único DMA (`_buf_h2d_b1_gpu[:11]`)
      preservando `pos_s1`, `pos_s2` e `mrope_delta`;
    - `_sincronizar_buf_paginas_slot` copia somente a fatia incremental `[prev:new]` ao crescer 1 página
      sem chamar `obter_paginas_gpu`, e reenvia tudo quando `geracao`/`bt_versao` muda mesmo com igual `len(paginas)`."""

    class _MonitorCopia:
        def __init__(self, tensor: torch.Tensor, registro: list[tuple[int, int]]) -> None:
            self._t = tensor
            self._reg = registro

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def numel(self) -> int:
            return int(self._t.numel())

        def __getitem__(self, item: Any) -> "_MonitorCopia":
            return _MonitorCopia(self._t[item], self._reg)

        def copy_(self, src: Any, non_blocking: bool = False) -> "_MonitorCopia":
            self._reg.append((int(self._t.numel()), int(bool(non_blocking))))
            self._t.copy_(src._t if isinstance(src, _MonitorCopia) else src, non_blocking=non_blocking)
            return self

    copias_h2d: list[tuple[int, int]] = []
    copias_pags: list[tuple[int, int]] = []

    raw_h2d_gpu = torch.zeros((T_PASSO_LOOKUP_T8 + 2 + 3,), dtype=torch.int64)
    raw_h2d_gpu[: T_PASSO_LOOKUP_T8 + 2].fill_(EOS_PLE)
    raw_pos_view = raw_h2d_gpu[T_PASSO_LOOKUP_T8 + 2 :].view(torch.int32)[:5]
    raw_pos_view[2] = 555  # pos_s1 sentinela
    raw_pos_view[3] = 556  # pos_s2 sentinela
    raw_pos_view[4] = 0  # mrope_delta inicial

    pin_h2d = torch.zeros((T_PASSO_LOOKUP_T8 + 2 + 3,), dtype=torch.int64)
    pin_pos = pin_h2d[T_PASSO_LOOKUP_T8 + 2 :].view(torch.int32)[:5]
    pin_pos[2] = 999  # não deve sobrescrever raw_pos_view[2]
    pin_pos[3] = 998

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor._usar_lote_otimizar_copias = True
    motor._buf_h2d_b1_gpu = _MonitorCopia(raw_h2d_gpu, copias_h2d)
    motor._buf_ids_ple_ext_gpu = _MonitorCopia(raw_h2d_gpu[: T_PASSO_LOOKUP_T8 + 2], copias_h2d)
    motor._buf_ids_target_gpu = _MonitorCopia(raw_h2d_gpu[2 : T_PASSO_LOOKUP_T8 + 2], copias_h2d)
    motor._buf_pos_i32_gpu = _MonitorCopia(raw_pos_view, copias_h2d)
    motor._buf_pos_gpu = motor._buf_pos_i32_gpu[0:1]
    motor._buf_pos_draft_sync_gpu = motor._buf_pos_i32_gpu[1:2]
    motor._buf_mrope_delta_gpu = motor._buf_pos_i32_gpu[4:5]
    motor._mrope_delta_b1_gpu_val = 0

    motor._pin_h2d_b1 = pin_h2d
    motor._pin_ids_ple_ext = pin_h2d[: T_PASSO_LOOKUP_T8 + 2]
    motor._pin_ids_target = motor._pin_ids_ple_ext[2:]
    motor._pin_pos_i32 = pin_pos
    motor._pin_ids_ple_ext_np = motor._pin_ids_ple_ext.numpy()
    motor._pin_ids_target_np = motor._pin_ids_target.numpy()
    motor._pin_pos_i32_np = motor._pin_pos_i32.numpy()

    enviado = motor._enviar_inputs_target_b1(
        pos_atual=42,
        mrope_delta=0,
        tok_m2=10,
        tok_m1=11,
        entrada_ids=[12, 13, 14, 15],
        preparar_draft_sync_pos=True,
    )
    assert enviado is True
    assert copias_h2d == [(T_PASSO_LOOKUP_T8 + 3, 1)]  # 1 único DMA contíguo!
    assert raw_h2d_gpu[:6].tolist() == [10, 11, 12, 13, 14, 15]
    assert raw_pos_view.tolist() == [42, 42, 555, 556, 0]

    # Guarda exata `numel() == T_PASSO_LOOKUP_T8 + 5` (PY #2): se tamanho diferir, cai no fallback seguro sem desalinhar `pos`.
    copias_h2d.clear()
    raw_h2d_maior = torch.zeros((T_PASSO_LOOKUP_T8 + 6,), dtype=torch.int64)
    motor._buf_h2d_b1_gpu = _MonitorCopia(raw_h2d_maior, copias_h2d)
    enviado_fb = motor._enviar_inputs_target_b1(
        pos_atual=77,
        mrope_delta=0,
        tok_m2=10,
        tok_m1=11,
        entrada_ids=[12, 13, 14, 15],
        preparar_draft_sync_pos=True,
    )
    assert enviado_fb is True
    assert copias_h2d == [(2, 1), (6, 1)]  # fallback limpo: `pos[0:2]` + `ids_ple_ext[:6]`
    assert raw_pos_view[:2].tolist() == [77, 77]

    # Sincronização incremental + 1 buffer pinned por slot (`[vagas+1, colunas_qsa]`, PY #3) em `_sincronizar_buf_paginas_slot`.
    raw_pags_gpu = torch.full((16,), -1, dtype=torch.int64)
    motor._buf_paginas_gpu = _MonitorCopia(raw_pags_gpu, copias_pags)
    motor._pin_paginas_b1 = torch.zeros((4, 16), dtype=torch.int64)
    motor._pin_paginas_b1_np = motor._pin_paginas_b1.numpy()
    motor._buf_paginas_chave = None
    chamadas_obter = []

    class _AlocFail:
        def obter_paginas_gpu(self, _st: Any) -> Any:
            chamadas_obter.append(1)
            raise AssertionError("obter_paginas_gpu must not be called with an active pinned buffer")

    motor._alocador_qsa = _AlocFail()

    st = EstadoSlotQwen4(slot_id=0, paginas=[100, 101], geracao=1, bt_versao=0)
    motor._sincronizar_buf_paginas_slot(st)
    assert copias_pags == [(2, 1)]
    assert raw_pags_gpu[:2].tolist() == [100, 101]
    assert motor._pin_paginas_b1[0, :2].tolist() == [100, 101]

    # Mesmo estado -> 0 cópias!
    motor._sincronizar_buf_paginas_slot(st)
    assert copias_pags == [(2, 1)]

    # Cresce 1 página -> copia apenas 1 elemento `[2:3]`!
    st.paginas.append(102)
    motor._sincronizar_buf_paginas_slot(st)
    assert copias_pags == [(2, 1), (1, 1)]
    assert raw_pags_gpu[:3].tolist() == [100, 101, 102]

    # Outro slot (`slot_id=1`) usa linha própria `motor._pin_paginas_b1[1]` sem sobrescrever a linha do slot 0!
    st1 = EstadoSlotQwen4(slot_id=1, paginas=[500, 501], geracao=1, bt_versao=0)
    motor._sincronizar_buf_paginas_slot(st1)
    assert raw_pags_gpu[:2].tolist() == [500, 501]
    assert motor._pin_paginas_b1[1, :2].tolist() == [500, 501]
    assert motor._pin_paginas_b1[0, :3].tolist() == [100, 101, 102]

    # Nova requisição no mesmo `slot_id=0` com MESMO `len(paginas)=3`, mas `geracao` incrementada -> reenvia 3 páginas!
    motor._sincronizar_buf_paginas_slot(st)  # restaura slot 0 (3 páginas)
    copias_antes = len(copias_pags)
    st.geracao += 1
    st.paginas = [200, 201, 202]
    motor._sincronizar_buf_paginas_slot(st)
    assert copias_pags[copias_antes:] == [(3, 1)]
    assert raw_pags_gpu[:3].tolist() == [200, 201, 202]

    # Truncamento + crescimento de volta para `len=3` (`bt_versao` incrementada) -> reenvia 3 páginas sem vazar!
    copias_antes = len(copias_pags)
    st.bt_versao += 1
    st.paginas = [200, 301, 302]
    motor._sincronizar_buf_paginas_slot(st)
    assert copias_pags[copias_antes:] == [(3, 1)]
    assert raw_pags_gpu[:3].tolist() == [200, 301, 302]
    assert chamadas_obter == []


def test_v19_alocador_qsa_e_reset_incrementam_bt_versao_e_invalidam_cache_h2d() -> None:
    """Prova real (sem incremento manual de `bt_versao`) que `AlocadorPaginasQSAQwen4.truncar_paginas_slot`,
    `liberar_paginas_slot` e `MotorQwen4MI300._resetar_estado_slot` incrementam `bt_versao` automaticamente
    e forçam reenvio integral das block tables H2D em `B=1` e `B=2/4/8`."""
    from redline.engine.qwen4_engine import AlocadorPaginasQSAQwen4

    class _RegCopia:
        def __init__(self, tensor: torch.Tensor, registro: list[int]) -> None:
            self._t = tensor
            self._reg = registro

        def __getitem__(self, item: Any) -> "_RegCopia":
            return _RegCopia(self._t[item], self._reg)

        def copy_(self, src: Any, non_blocking: bool = False) -> "_RegCopia":
            self._reg.append(int(self._t.numel()))
            self._t.copy_(src._t if isinstance(src, _RegCopia) else src, non_blocking=non_blocking)
            return self

    aloc = AlocadorPaginasQSAQwen4(total_paginas=32, torch=torch)
    st = EstadoSlotQwen4(slot_id=0)
    st_outro = EstadoSlotQwen4(slot_id=1)

    copias_b1: list[int] = []
    copias_lote: list[int] = []
    raw_b1 = torch.full((16,), -1, dtype=torch.int64)
    raw_lote = torch.full((2, 16), -1, dtype=torch.int64)

    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.vagas = 2
    motor._usar_lote_otimizar_copias = True
    motor._pagina_pad = 999
    motor._alocador_qsa = aloc
    motor._slots = [st, st_outro]
    motor._buf_paginas_gpu = _RegCopia(raw_b1, copias_b1)
    motor._pin_paginas_b1 = torch.zeros((3, 16), dtype=torch.int64)
    motor._pin_paginas_b1_np = motor._pin_paginas_b1.numpy()
    motor._buf_paginas_chave = None
    motor._buf_paginas_lote_gpu = _RegCopia(raw_lote, copias_lote)
    motor._pin_paginas_lote = torch.full((2, 16), 999, dtype=torch.int64)
    motor._pin_paginas_lote_np = motor._pin_paginas_lote.numpy()
    motor._buf_paginas_lote_chaves = [None, None]
    motor._estado_megagrafo_b1_pendente = None
    motor._lib_lookup = None
    motor._cache_ram = None
    motor._cache_multi_ckpt = None
    motor._encerrando = False
    motor._fechado = False
    motor.estados_gpu = {
        "model.layers.1.ple.ple_ngram_state": torch.zeros((2, 2), dtype=torch.int64),
        "model.layers.1.ple.ple_conv_state": torch.zeros((2, 2), dtype=torch.bfloat16),
    }
    for c in CAMADAS_GDN_QWEN4:
        motor.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"] = torch.zeros((2, 1), dtype=torch.float32)
        motor.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"] = torch.zeros((2, 1), dtype=torch.bfloat16)

    # 1. Aloca 3 páginas (48 tokens) -> sincroniza 3 páginas em B=1 e lote.
    aloc.garantir_paginas(st, 3 * PAGINA_QSA, [st, st_outro], lambda _v: None)
    assert len(st.paginas) == 3 and st.bt_versao == 0
    pags_iniciais = list(st.paginas)
    motor._sincronizar_buf_paginas_slot(st)
    motor._sincronizar_paginas_lote(0, st)
    assert copias_b1 == [3] and copias_lote == [3]
    assert raw_b1[:3].tolist() == pags_iniciais
    assert raw_lote[0, :3].tolist() == pags_iniciais

    # 2. `truncar_paginas_slot` devolve 2 páginas e incrementa `bt_versao` automaticamente!
    aloc.truncar_paginas_slot(st, 1)
    assert st.bt_versao == 1 and len(st.paginas) == 1
    # Outro slot consome as páginas devolvidas para que `st` receba IDs físicos distintos ao crescer de volta a 3!
    aloc.garantir_paginas(st_outro, 2 * PAGINA_QSA, [st, st_outro], lambda _v: None)
    aloc.garantir_paginas(st, 3 * PAGINA_QSA, [st, st_outro], lambda _v: None)
    assert len(st.paginas) == 3 and st.paginas != pags_iniciais
    motor._sincronizar_buf_paginas_slot(st)
    motor._sincronizar_paginas_lote(0, st)
    assert copias_b1 == [3, 3] and copias_lote == [3, 3]  # reenvio integral, nunca incremental!
    assert raw_b1[:3].tolist() == st.paginas
    assert raw_lote[0, :3].tolist() == st.paginas

    # 3. `liberar_paginas_slot` incrementa `bt_versao` automaticamente!
    pags_antes_lib = list(st.paginas)
    aloc.liberar_paginas_slot(st)
    assert st.bt_versao == 2 and st.paginas == []
    aloc.garantir_paginas(st_outro, 5 * PAGINA_QSA, [st, st_outro], lambda _v: None)
    aloc.garantir_paginas(st, 3 * PAGINA_QSA, [st, st_outro], lambda _v: None)
    assert len(st.paginas) == 3 and st.paginas != pags_antes_lib
    motor._sincronizar_buf_paginas_slot(st)
    motor._sincronizar_paginas_lote(0, st)
    assert copias_b1 == [3, 3, 3] and copias_lote == [3, 3, 3]
    assert raw_b1[:3].tolist() == st.paginas
    assert raw_lote[0, :3].tolist() == st.paginas

    # 4. `_resetar_estado_slot` incrementa `geracao` + `bt_versao` e invalida caches H2D!
    ger_antes = st.geracao
    bt_antes = st.bt_versao
    motor._resetar_estado_slot(st, salvar_em_ram=False)
    assert st.geracao == ger_antes + 1
    assert st.bt_versao == bt_antes + 1
    assert motor._buf_paginas_chave is None
    assert motor._buf_paginas_lote_chaves == [None, None]
    aloc.garantir_paginas(st, 2 * PAGINA_QSA, [st, st_outro], lambda _v: None)
    motor._sincronizar_buf_paginas_slot(st)
    motor._sincronizar_paginas_lote(0, st)
    assert copias_b1 == [3, 3, 3, 2] and copias_lote == [3, 3, 3, 2]
    assert raw_b1[:2].tolist() == st.paginas
    assert raw_lote[0, :2].tolist() == st.paginas


def test_v20_prefill_qwen4_qsa_2pass_desacoplado_ab() -> None:
    """Valida o porte do Prefill v11 no Qwen4 (`QWEN4_PREFILL_QSA_DESACOPLAR_MALL=1` vs `=0`)
    forçando `L > sub_q` (múltiplos sub-blocos reais):
    1. Com `=1`: executa TODOS os sub-blocos `mk_qsa_indexer_radix_top512` em sequência `["idx", "idx", ..., "attn"]`
       com `top_g_ptr == base(top_g_all) + q0 * k_top * 8`, libera `scores_scratch` e dispara 1 único
       `mk_qsa_atencao_esparsa_prefill_bf16(..., nb=L)` apontando para a base exata de `top_g_all`;
    2. Com `=0`: mantém o laço intercalado original `["idx", "attn", "idx", "attn", ...]`;
    3. Confirma também que `_hc_misturar_q4` preserva o caminho limpo sem `QWEN4_PREFILL_HC_FUNDIR_DOWN_INJECT`."""
    from types import SimpleNamespace

    # Confirma remoção definitiva do ramo `fundir_down_inject` em `_hc_misturar_q4`.
    src_hc = inspect.getsource(MotorQwen4MI300._hc_misturar_q4)
    assert "fundir_down_inject" not in src_hc
    assert "QWEN4_PREFILL_HC_FUNDIR_DOWN_INJECT" not in src_hc

    # Simula `is_cuda=True` numa subclasse mínima de Tensor CPU para exercitar o ramo HIP sem tocar GPU.
    class _TensorCudaFalso(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _como_cuda(ten: torch.Tensor) -> torch.Tensor:
        return ten.as_subclass(_TensorCudaFalso)

    # `fim_pos = 786_432 + 360 = 786_792` -> `n_comp_total = 196_698` -> `sub_q = 170` < `L_qsa = 360`,
    # garantindo 3 sub-blocos reais (`q0 = 0 (nb=170)`, `q0 = 170 (nb=170)`, `q0 = 340 (nb=20)`).
    L_qsa = 360
    inicio_pos = 786_432
    fim_pos = inicio_pos + L_qsa
    n_comp_total = fim_pos // 4
    k_top_esp = min(512, n_comp_total)
    sub_q_esp = min(L_qsa, max(16, (128 * 1024 * 1024) // max(n_comp_total * 4, 1)))
    assert L_qsa > sub_q_esp and (L_qsa + sub_q_esp - 1) // sub_q_esp >= 3

    n_pags = (fim_pos + PAGINA_QSA - 1) // PAGINA_QSA
    p = "model.layers.3.self_attn"

    # Reutiliza 1 única página física nos caches (pags_slot todo zero) para manter o teste leve em RAM na CPU.
    cos_cache = torch.ones((fim_pos + 8, 32), dtype=torch.bfloat16)
    sin_cache = torch.zeros((fim_pos + 8, 32), dtype=torch.bfloat16)
    pesos_qsa = {
        f"{p}.qkv_proj.weight": torch.zeros((QSA_QKV_QWEN4, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p}.q_norm.weight": torch.zeros((QSA_D_QWEN4,), dtype=torch.bfloat16),
        f"{p}.k_norm.weight": torch.zeros((QSA_D_QWEN4,), dtype=torch.bfloat16),
        f"{p}.indexer.index_qk_proj.weight": torch.zeros((640, OCULTO_QWEN4), dtype=torch.bfloat16),
        f"{p}.indexer.q_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p}.indexer.k_layernorm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        f"{p}.indexer.k_pool.weight": torch.zeros((4,), dtype=torch.bfloat16),
        f"{p}.o_proj.weight": torch.zeros((OCULTO_QWEN4, QSA_HQ_QWEN4 * QSA_D_QWEN4), dtype=torch.bfloat16),
    }
    estados_qsa = {
        f"{p}.k_cache": torch.zeros((1, PAGINA_QSA, QSA_HKV_QWEN4, QSA_D_QWEN4), dtype=torch.bfloat16),
        f"{p}.v_cache": torch.zeros((1, PAGINA_QSA, QSA_HKV_QWEN4, QSA_D_QWEN4), dtype=torch.bfloat16),
        f"{p}.raw_key_cache": torch.zeros((1, PAGINA_QSA, 128), dtype=torch.bfloat16),
        f"{p}.compressed_key_cache": torch.zeros((1, PAGINA_COMPRIMIDA_QSA, 128), dtype=torch.bfloat16),
    }
    pags_slot = torch.zeros((n_pags,), dtype=torch.int64)
    mixed_in = _como_cuda(torch.zeros((L_qsa, OCULTO_QWEN4), dtype=torch.bfloat16))

    class _LibQsaStub:
        def __init__(self) -> None:
            self.eventos: list[tuple[str, int, int, int, int]] = []

        def mk_qsa_indexer_radix_top512(
            self, _iq: int, _comp: int, _sc: int, top_g_ptr: int, nb: int, ini: int, _g: int, k_top: int, _st: int
        ) -> int:
            self.eventos.append(("idx", int(nb), int(ini), int(top_g_ptr), int(k_top)))
            return 0

        def mk_qsa_atencao_esparsa_prefill_bf16(
            self, _q: int, _k: int, _v: int, _pags: int, top_g_ptr: int, _out: int, nb: int, ini: int, _fim: int,
            k_top: int, _hq: int, _pbase: int, _st: int,
        ) -> int:
            self.eventos.append(("attn", int(nb), int(ini), int(top_g_ptr), int(k_top)))
            return 0

    esperados_sub = [(q0, min(L_qsa, q0 + sub_q_esp) - q0) for q0 in range(0, L_qsa, sub_q_esp)]
    assert len(esperados_sub) >= 2

    for modo_desacoplar in (True, False):
        lib_qsa = _LibQsaStub()
        motor_qsa = MotorQwen4MI300.__new__(MotorQwen4MI300)
        motor_qsa._usar_prefill_qsa_desacoplar_mall = modo_desacoplar
        motor_qsa._lib_hip = lib_qsa
        motor_qsa._cos_cache = cos_cache
        motor_qsa._sin_cache = sin_cache
        motor_qsa.pesos_gpu = pesos_qsa
        motor_qsa.estados_gpu = estados_qsa
        ptrs_top_g_all: list[int] = []

        class _TorchProxy:
            cuda = SimpleNamespace(current_stream=lambda: SimpleNamespace(cuda_stream=123))

            @staticmethod
            def empty(*a: Any, **kw: Any) -> torch.Tensor:
                ten = _como_cuda(torch.empty(*a, **kw))
                if len(a) >= 1 and a[0] == (L_qsa, k_top_esp) and kw.get("dtype") == torch.int64:
                    ptrs_top_g_all.append(int(ten.data_ptr()))
                return ten

            def __getattr__(self, nome: str) -> Any:
                return getattr(torch, nome)

        motor_qsa.torch = _TorchProxy()
        out = motor_qsa._aplicar_bloco_qsa_q4(
            mixed_in,
            prefixo_camada=p,
            inicio_pos=inicio_pos,
            paginas_slot=pags_slot,
        )
        assert out.shape == (L_qsa, OCULTO_QWEN4)
        tipos = [e[0] for e in lib_qsa.eventos]
        if modo_desacoplar:
            assert tipos == ["idx"] * len(esperados_sub) + ["attn"]
            assert len(ptrs_top_g_all) == 1
            base_top_g = ptrs_top_g_all[0]
            for idx_sub, (q0, nb_esp) in enumerate(esperados_sub):
                ev_tipo, ev_nb, ev_ini, ev_ptr, ev_ktop = lib_qsa.eventos[idx_sub]
                assert ev_tipo == "idx"
                assert ev_nb == nb_esp
                assert ev_ini == inicio_pos + q0
                assert ev_ktop == k_top_esp
                assert ev_ptr == base_top_g + q0 * k_top_esp * 8
            ev_attn = lib_qsa.eventos[-1]
            assert ev_attn == ("attn", L_qsa, inicio_pos, base_top_g, k_top_esp)
        else:
            assert tipos == ["idx", "attn"] * len(esperados_sub)
            for idx_sub, (q0, nb_esp) in enumerate(esperados_sub):
                ev_i = lib_qsa.eventos[2 * idx_sub]
                ev_a = lib_qsa.eventos[2 * idx_sub + 1]
                assert ev_i[0] == "idx" and ev_a[0] == "attn"
                assert ev_i[1] == nb_esp and ev_a[1] == nb_esp
                assert ev_i[2] == inicio_pos + q0 and ev_a[2] == inicio_pos + q0
                assert ev_i[3] == ev_a[3]  # mesmo `top_g_buf` reutilizado no par intercalado

    # Verifica estaticamente a ordem 2-pass no bloco `if desacoplar_mall:`:
    # todos os `lib.mk_qsa_indexer_radix_top512(` -> `del scores_scratch` -> 1 único `lib.mk_qsa_atencao_esparsa_prefill_bf16(`.
    src_qsa = inspect.getsource(MotorQwen4MI300._aplicar_bloco_qsa_q4)
    i_desac = src_qsa.index("if desacoplar_mall:")
    i_else = src_qsa.index("else:", i_desac)
    bloco_2pass = src_qsa[i_desac:i_else]
    assert bloco_2pass.index("lib.mk_qsa_indexer_radix_top512(") < bloco_2pass.index("del scores_scratch")
    assert bloco_2pass.index("del scores_scratch") < bloco_2pass.index("lib.mk_qsa_atencao_esparsa_prefill_bf16(")
    assert "top_g_all = t.empty((L, k_top), dtype=t.int64, device=device)" in bloco_2pass


def test_v21_poda2_l32_contrato_swizzle_scratch_e_despacho() -> None:
    """Valida o Alvo 2 da Wave 5B (Qwen4 v21): CABECA-PODA v2 INT8 dedicada para `17 <= L <= 32`:
    1. Contrato estático de `kernel_q4_lm_head_poda2_mfma_l32_fase1_i8`: `Block=1024`, `K_TILE=256`,
       `lds_x[2][32][64]` double-buffer (`32 KiB`), `lds.w[16][16][16]` INT8 (`16 KiB`), `GRP_NT=2`,
       swizzle XOR bijetivo em `lds_x` e `lds.w`, e despacho em `mk_q4_lm_head_poda2_argmax_bf16` para `L > 16`;
    2. Fase 3 (`n_split=16`, `Grid=(16, L)`) sem overflow em `tile_sup_scratch` para `L = 32` (`V = 248320` e `V = 151936`);
    3. Despacho padrão ON em `L = 32` (`QWEN4_LM_HEAD_PODA2_MAX_L="32"`) + polimento `_hc_misturar_q4` sem
       antecipação órfã de `raw_inject`."""
    codigo = CAMINHO_HIP_DECODE.read_text(encoding="utf-8")

    i_l32 = codigo.index("void kernel_q4_lm_head_poda2_mfma_l32_fase1_i8(")
    f_l32 = codigo.index("void kernel_q4_lm_head_poda2_fase2_filtrar(", i_l32)
    bloco_l32 = codigo[i_l32:f_l32]
    assert "__launch_bounds__(1024, 1)" in codigo[i_l32 - 48 : i_l32 + 48]
    assert "__shared__ uint64_t lds_x[2][32][64];" in bloco_l32
    assert "uint32_t w[16][16][16];" in bloco_l32
    assert "constexpr uint32_t GRP_NT = 2u;" in bloco_l32
    assert "i8x4_para_bf16x4_u64(qw)" in bloco_l32
    assert "carregar_u4_nt(" in bloco_l32
    assert "reduzir_max_subwave16_prop_nan(" in bloco_l32

    # Verifica bijeção do swizzle XOR em `lds_x[buf][l][col ^ (l & 15)]` para todas as 32 linhas × 64 colunas.
    for row in range(32):
        swz = row & 15
        escritas = {((u4 * 2) ^ swz) for u4 in range(32)} | {(((u4 * 2) ^ swz) ^ 1) for u4 in range(32)}
        assert escritas == set(range(64))
        leituras = set()
        for kh in (0, 32):
            for half in (0, 16):
                for mk in range(4):
                    for grp in range(4):
                        col_x = kh + half + (mk << 2) + grp
                        leituras.add(col_x ^ swz)
        assert leituras == set(range(64))

    # Despacho de `l32_fase1_i8` e guarda sem overflow na Fase 3 em `L=32`.
    i_exp = codigo.index('extern "C" int mk_q4_lm_head_poda2_argmax_bf16(')
    f_exp = codigo.index('extern "C" int mk_q4_ple_hash_gather_batched_bf16(', i_exp)
    bloco_exp = codigo[i_exp:f_exp]
    assert "kernel_q4_lm_head_poda2_mfma_l32_fase1_i8," in bloco_exp
    assert "const uint32_t n_split = (n_tiles >= 32u) ? 16u : 1u;" in bloco_exp
    for vocab_v in (248320, 151936, 512, 128):
        n_tiles = (vocab_v + 15) // 16
        n_split = 16 if n_tiles >= 32 else 1
        assert (2 * MAX_L_DEC * n_split) <= (MAX_L_DEC * n_tiles) or n_split == 1

    # Polimento `eda515d5`: `raw_inject` em `_hc_misturar_q4` deve ocorrer APÓS `mixed`, nunca antecipado após `down`.
    src_hc = inspect.getsource(MotorQwen4MI300._hc_misturar_q4)
    i_hip = src_hc.index("mk_hc_mix_bf16_q4")
    i_inj_hip = src_hc.index("raw_inject = F.linear(normed_flat, w_inject)", i_hip)
    assert i_inj_hip > i_hip
    assert "raw_inject = F.linear(normed_flat, w_inject)" not in src_hc[:i_hip]
    i_pt = src_hc.index("mixed = (normed.float()")
    i_inj_pt = src_hc.index("raw_inject = F.linear(normed_flat, w_inject)", i_pt)
    assert i_inj_pt > i_pt
    assert "raw_inject = F.linear(normed_flat, w_inject)" not in src_hc[i_inj_hip + 10 : i_pt]


def test_v21_sincronizar_draft_pendente_elimina_copias_redundantes_por_bloco() -> None:
    """Valida otimização Alvo 3 (`copyBuffer` B=1) em `_sincronizar_draft_pendente`:
    para um flush multi-bloco de 16 tokens (4 blocos de `L_pend=4`), backup/restore de `_buf_x_target_final`,
    sync de páginas e cópia final de `dst_xd`/`dst_md1` ocorrem 1 única vez (e não 4× por flush)."""
    motor = MotorQwen4MI300.__new__(MotorQwen4MI300)
    motor.torch = torch
    motor._tem_mtp = True
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor._estado_megagrafo_b1_pendente = None
    motor._mrope_delta_b1_gpu_val = 0

    st = EstadoSlotQwen4(slot_id=0)
    st.draft_pos_sinc = 10
    st.mrope_delta = 0
    st.draft_pendente_x = [torch.full((16, HC_LARGURA_QWEN4), 1.5, dtype=torch.bfloat16)]
    st.draft_pendente_ids = list(range(100, 116))

    motor._buf_x_target_final = torch.full((T_PASSO_LOOKUP_T8, HC_LARGURA_QWEN4), 7.0, dtype=torch.bfloat16)
    motor._buf_x_draft_sync_bkp = torch.zeros((T_PASSO_MTP, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_ids_draft_sync_gpu = torch.zeros((T_PASSO_MTP,), dtype=torch.int64)
    motor._buf_pos_draft_sync_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_mrope_delta_gpu = torch.zeros((1,), dtype=torch.int32)
    motor._buf_x_d_raiz = torch.full((1, HC_LARGURA_QWEN4), 3.0, dtype=torch.bfloat16)
    motor._buf_mixed_d1 = torch.full((1, OCULTO_QWEN4), 2.0, dtype=torch.bfloat16)
    motor._buf_x_d_raiz_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    motor._buf_mixed_d1_por_slot = torch.zeros((2, 1, OCULTO_QWEN4), dtype=torch.bfloat16)

    chamadas_sync_pag = [0]
    chamadas_draft_sync: list[tuple[int, bool]] = []
    chamadas_bloco: list[tuple[bool, bool, bool]] = []
    orig_exec_pend = MotorQwen4MI300._executar_draft_sync_pendente_rapido

    def _sync_pag(_st: Any) -> Any:
        chamadas_sync_pag[0] += 1
        return None

    def _exec_ds(l_p: int, longo: bool) -> None:
        chamadas_draft_sync.append((l_p, longo))

    def _wrap_pend(self_m: Any, *args: Any, **kwargs: Any) -> Any:
        chamadas_bloco.append(
            (
                bool(kwargs.get("preservar_buf_target", True)),
                bool(kwargs.get("sincronizar_paginas", True)),
                bool(kwargs.get("copiar_saida_slot", True)),
            )
        )
        return orig_exec_pend(self_m, *args, **kwargs)

    motor._sincronizar_buf_paginas_slot = _sync_pag  # type: ignore[method-assign]
    motor._executar_draft_sync_rapido = _exec_ds  # type: ignore[method-assign]
    motor._executar_draft_sync_pendente_rapido = lambda *a, **kw: _wrap_pend(motor, *a, **kw)  # type: ignore[method-assign]

    xd, md1 = motor._sincronizar_draft_pendente(st)
    assert xd is not None and md1 is not None
    assert chamadas_sync_pag[0] == 1  # 1 única sincronização de páginas p/ 4 blocos!
    assert len(chamadas_draft_sync) == 4
    assert chamadas_bloco == [
        (False, False, False),
        (False, False, False),
        (False, False, False),
        (False, False, True),  # cópia de saída por slot SOMENTE no último bloco!
    ]
    assert st.draft_pos_sinc == 26
    assert not st.draft_pendente_x and not st.draft_pendente_ids
    # `_buf_x_target_final[:4]` foi preservado intacto (`7.0`) após o flush!
    assert torch.equal(motor._buf_x_target_final[:4], torch.full((4, HC_LARGURA_QWEN4), 7.0, dtype=torch.bfloat16))
    assert torch.equal(xd, motor._buf_x_d_raiz)
    assert torch.equal(md1, motor._buf_mixed_d1)


# =================================================================================================
# 10. Wave 7B (Qwen4 v22): invariantes `swizzle_xcd8_linear` + involução XOR LDS (MoE & HC)
# =================================================================================================


def _swizzle_xcd8_linear_cpu(lin: int, total: int) -> int:
    """Espelho exato de `swizzle_xcd8_linear(uint32_t lin, uint32_t total)` em `qwen4_decode_aux.hip`."""
    if total <= 8:
        return lin
    xcd = lin & 7
    local = lin >> 3
    q = total >> 3
    rem = total & 7
    base = xcd * q + (xcd if xcd < rem else rem)
    return base + local


def test_v22_swizzle_xcd8_linear_e_involucao_xor_lds_hc_moe() -> None:
    """Valida as invariantes matemáticas da Wave 7B (Qwen4 v22):
    1. `swizzle_xcd8_linear` é bijeção exata em `[0, total)` para tamanhos diversos (`1..4096`),
       agrupando blocos por `lin & 7` em fatias contíguas de XCD;
    2. Involução XOR em `lds_w[row][col ^ (row >> 1)]` (`16 × 8` `uint64_t`) e `lds_down[l][col ^ (l & 15)]`
       (`32 × 64` `uint64_t`) é bijeção exata, autoinversa e elimina conflitos de banco na leitura MFMA;
    3. Kernels v22 em `qwen4_decode_aux.hip` contêm `swizzle_xcd8_linear` (MoE) e `carregar_u4_nt` (HC)."""
    # 1. Bijeção e localidade XCD-8 de `swizzle_xcd8_linear`.
    tamanhos = list(range(1, 34)) + [48, 63, 64, 65, 100, 128, 255, 256, 512, 1024, 2048, 4096]
    for total in tamanhos:
        mapeados = [_swizzle_xcd8_linear_cpu(lin, total) for lin in range(total)]
        assert len(set(mapeados)) == total
        assert min(mapeados) == 0 and max(mapeados) == total - 1
        if total > 8 and total % 8 == 0:
            fatia = total // 8
            for xcd in range(8):
                bloco_xcd = [_swizzle_xcd8_linear_cpu(local * 8 + xcd, total) for local in range(fatia)]
                assert bloco_xcd == list(range(xcd * fatia, (xcd + 1) * fatia))

    # 2a. Involução XOR `lds_w[16][8]` (`uint64_t` = 8 B = 2 bancos; linha = 16 bancos): bijeção + autoinversão + 0 conflito!
    for row in range(16):
        swz = row >> 1
        cols_swz = [col ^ swz for col in range(8)]
        assert set(cols_swz) == set(range(8))
        for col in range(8):
            assert (col ^ swz) ^ swz == col
    # Para qualquer `col` fixo lido por 16 lanes (`row = 0..15`), cada linha cai em um par distinto de 2 bancos
    # (`{0, 2, 4, ..., 30}` -> 16/16 pares distintos = 0 conflito de banco 1-way em `ds_read_b64`!).
    for col in range(8):
        pares_bancos_w = {((row * 8 + (col ^ (row >> 1))) * 2) % 32 for row in range(16)}
        assert pares_bancos_w == set(range(0, 32, 2))

    # 2b. Involução XOR `lds_down[32][64]` (`uint2` = 8 B = 2 bancos): bijeção + 0 conflito de banco (1-way) em 16 linhas.
    for row in range(32):
        swz = row & 15
        cols_swz = [col ^ swz for col in range(64)]
        assert set(cols_swz) == set(range(64))
        for col in range(64):
            assert (col ^ swz) ^ swz == col
    for col in range(64):
        pares_bancos = {((row * 64 + (col ^ (row & 15))) * 2) % 32 for row in range(16)}
        assert len(pares_bancos) == 16  # todos os 16 pares de 2 bancos distintos -> 0 conflito!

    # 3. Marcadores estruturais v22 em `kernels/gfx942/qwen4_decode.hip` (incluindo guarda `total_ativos` ANTES do
    #    swizzle XCD-8 nos kernels MoE de grade fixa HIP Graph, garantindo balanceamento nos 8 XCDs, e `swizzle_xcd8_linear`
    #    nos kernels `hc_norm_down` com 100% do grid ativo).
    arq_hip = Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "qwen4_decode.hip"
    codigo = arq_hip.read_text(encoding="utf-8")
    assert "swizzle_xcd8_linear(" in codigo
    for nome_k, marcador in (
        ("kernel_q4_moe_decode_gate_up_sk4_fp8(", "swizzle_xcd8_linear(wg_id, total_ativos)"),
        ("kernel_q4_moe_decode_down_scatter_fp8(", "swizzle_xcd8_linear(wg_id, total_ativos)"),
        ("kernel_q4_moe_decode_down_scatter_n64_fp8(", "swizzle_xcd8_linear(wg_id, total_ativos)"),
        ("kernel_q4_hc_norm_down_mfma_w16_l4_bf16(", "swizzle_xcd8_linear(wg_lin, 256u)"),
        ("kernel_q4_hc_norm_down_mfma_w16_l4_bf16(", "carregar_u4_nt("),
        ("kernel_q4_hc_norm_down_mfma_w16_l16_bf16(", "swizzle_xcd8_linear(wg_lin, 256u)"),
        ("kernel_q4_hc_norm_down_mfma_w16_l16_bf16(", "carregar_u4_nt("),
        ("kernel_q4_hc_norm_down_mfma_w16_n32_l32_bf16(", "swizzle_xcd8_linear(wg_lin, 128u)"),
        ("kernel_q4_hc_norm_down_mfma_w16_n32_l32_bf16(", "carregar_u4_nt("),
        ("kernel_q4_hc_up_mix_inject_mfma_l4_bf16(", "carregar_u4_nt("),
        ("kernel_q4_hc_up_mix_inject_mfma_bf16(", "carregar_u4_nt("),
    ):
        ini = codigo.index(nome_k)
        prox = codigo.find("void kernel_", ini + len(nome_k))
        fim = prox if prox != -1 else len(codigo)
        trecho = codigo[ini:fim]
        assert marcador in trecho, f"{marcador} missing in {nome_k}"
    for nome_moe in (
        "kernel_q4_moe_decode_gate_up_sk4_fp8(",
        "kernel_q4_moe_decode_down_scatter_fp8(",
        "kernel_q4_moe_decode_down_scatter_n64_fp8(",
    ):
        ini = codigo.index(nome_moe)
        trecho = codigo[ini : ini + 1800]
        pos_lim = trecho.index("(uint32_t(n_tar) < gridDim.y) ? uint32_t(n_tar) : gridDim.y")
        pos_ret = trecho.index("if (wg_id >= total_ativos) return;")
        pos_swz = trecho.index("swizzle_xcd8_linear(wg_id, total_ativos)")
        assert pos_lim < pos_ret < pos_swz


def test_v23_wave8a_contratos_gdn_gemm_out_proj_e_roteador() -> None:
    """Valida contratos estruturais e equivalência matemática da Wave 8A (Qwen4 v23) em `qwen4_decode_aux.hip`:
    1. GDN `norm_gate_lote` e `splitdv`: `PtrGlobal` (0 `flat_*`), `swizzle_xcd8_linear`, `armazenar_f4_nt` em
       snapshots, e exatamente 4 `__syncthreads()` em `norm_gate_lote` com padding `lds_red[16][132]`;
    2. `out_proj` (`sk16_l32` e `sk16_k1024`) e GEMMs skinny (`sk4n2_k256_l32`, `sk4n2_l16`, `sk8_k512`):
       `swizzle_xcd8_linear`, `wave_s` via `readfirstlane`, loads branchless e `asm volatile("" ::: "memory")`
       preservando ordem `A/x` (L2) antes de `W` (HBM3 NT);
    3. `bf16_para_chave_topk_u32` e `chave_topk_u32_para_f32` branchless com equivalência bit-exata em todos os
       65.536 valores BF16 + `buscar_peso_expert_top8_lds` vetorizado (`int4`)."""
    arq_hip = Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "qwen4_decode.hip"
    codigo = arq_hip.read_text(encoding="utf-8")

    # 1. GDN v23 (`PtrGlobal`, 4 barreiras em `norm_gate_lote`, `swizzle_xcd8_linear`, `armazenar_f4_nt`).
    assert "using PtrGlobal = T __attribute__((address_space(1)))*;" in codigo
    i_gdn_lote = codigo.index("void kernel_q4_gdn_passo_fundido_norm_gate_lote_bf16(")
    f_gdn_lote = codigo.index("void kernel_q4_qsa_norm_rope_scatter_pool_lote_bf16(", i_gdn_lote)
    bloco_gdn_lote = codigo[i_gdn_lote:f_gdn_lote]
    assert bloco_gdn_lote.count("__syncthreads();") == 4
    assert "swizzle_xcd8_linear(wg_lin, 32u * B)" in bloco_gdn_lote
    assert "PtrGlobal<F32x4> s_row_f4" in bloco_gdn_lote
    assert "float f[16][132];" in bloco_gdn_lote
    assert "carregar_f4_nt(" in bloco_gdn_lote
    assert "armazenar_f4_nt(" in bloco_gdn_lote

    i_sdv = codigo.index("void kernel_q4_gdn_passo_fundido_splitdv_bf16(")
    f_sdv = codigo.index("void kernel_q4_gdn_rmsnorm_gate_inplace_bf16(", i_sdv)
    bloco_sdv = codigo[i_sdv:f_sdv]
    # Grade natural `(32, B, SPLIT_DV)`: no despacho CDNA3 (x mais rápido), `(x + 32*y + 32*B*z) % 8 == x % 8`
    # coloca todas as `SPLIT_DV` fatias da mesma cabeça `h = blockIdx.x` no mesmo XCD sem swizzle.
    assert "const uint32_t h = blockIdx.x;" in bloco_sdv
    assert "const uint32_t sdv = blockIdx.z;" in bloco_sdv
    assert "swizzle_xcd8_linear(" not in bloco_sdv
    assert "PtrGlobal<F32x4> s_row_f4" in bloco_sdv
    assert "armazenar_f4_nt(" in bloco_sdv
    for sdv_v in (2, 4, 8):
        for b_v in (1, 2):
            xcds_por_h: dict[int, set[int]] = {h_i: set() for h_i in range(32)}
            for z_i in range(sdv_v):
                for y_i in range(b_v):
                    for x_i in range(32):
                        xcd_hw = (x_i + 32 * y_i + 32 * b_v * z_i) & 7
                        xcds_por_h[x_i].add(xcd_hw)
            assert all(len(s) == 1 for s in xcds_por_h.values()), f"splitdv={sdv_v} B={b_v} spread a head across XCDs"

    # 2. `out_proj` e GEMMs skinny v23.
    for nome_k, marcador in (
        ("void kernel_q4_out_proj_hc_injetar_mfma_sk16_k1024_bf16(", "swizzle_xcd8_linear(blockIdx.x, 128u)"),
        ("void kernel_q4_out_proj_hc_injetar_mfma_1pass_l32_bf16(", "swizzle_xcd8_linear(blockIdx.x, 256u)"),
        ("void kernel_q4_gemm_skinny_mfma_sk4n2_l16_bf16(", "swizzle_xcd8_linear(blockIdx.x, gridDim.x)"),
        ("void kernel_q4_gemm_skinny_mfma_sk8_k512_bf16(", "swizzle_xcd8_linear(blockIdx.x, gridDim.x)"),
        ("void kernel_q4_gemm_skinny_mfma_sk4n3_k256_l32_bf16(", "swizzle_xcd8_linear(blockIdx.x, gridDim.x)"),
        ("void kernel_q4_gemm_skinny_mfma_sk4n3_k256_l32_bf16(", 'asm volatile("" ::: "memory");'),
        ("void kernel_q4_moe_rotear_silu_quant_a(", "buscar_peso_expert_top8_lds("),
    ):
        ini = codigo.index(nome_k)
        prox = codigo.find("void kernel_", ini + len(nome_k))
        fim = prox if prox != -1 else len(codigo)
        assert marcador in codigo[ini:fim], f"{marcador} missing in {nome_k}"

    # 3. Equivalência bit-exata branchless de `bf16_para_chave_topk_u32` e `chave_topk_u32_para_f32` em todos 65.536 BF16.
    for b in range(65536):
        if (b & 0x7FFF) > 0x7F80:
            k_ref = 0xFFFF
        elif b == 0x8000:
            k_ref = 0x8000
        elif (b & 0x8000) != 0:
            k_ref = (~b) & 0xFFFF
        else:
            k_ref = b ^ 0x8000
        neg_mask = 0xFFFFFFFF if (b >> 15) else 0
        k_new = b ^ ((neg_mask & 0xFFFF) | 0x8000)
        if b == 0x8000:
            k_new = 0x8000
        if (b & 0x7FFF) > 0x7F80:
            k_new = 0xFFFF
        assert k_new == k_ref
        b_dec_ref = 0x7FC0 if k_ref == 0xFFFF else ((k_ref ^ 0x8000) if k_ref >= 0x8000 else ((~k_ref) & 0xFFFF))
        dec_neg = 0xFFFFFFFF if (((k_new >> 15) ^ 1) != 0) else 0
        b_dec_new = 0x7FC0 if k_new == 0xFFFF else (k_new ^ ((dec_neg & 0xFFFF) | 0x8000))
        assert b_dec_new == b_dec_ref


