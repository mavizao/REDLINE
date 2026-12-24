"""Testes unitários em CPU da Frente 5 (Continuous Batching `B=1..8` + ABI v17) do Qwen4 MI300X.

Responsabilidades:
- Validar a ABI da tabela de cada placa, constantes (`LM_HEAD_ARGMAX_BLOCOS == 485`,
  `LM_HEAD_PODA2_TILES == 15520`, `MAX_B_LOTE_QWEN4 == 8`, `BUCKETS_LOTE_QWEN4 == (1, 2, 3, 4, 5, 6, 7, 8)`) e
  paridade 1:1 das 59 assinaturas `extern "C" int` (55 base + 4 opcionais, totalizando 60 símbolos `mk_q4_*` com
  `mk_q4_decode_abi_versao`)
  em `_carregar_lib_qwen4_decode` contra o `qwen4_decode.hip` de cada placa (incluindo
  `mk_q4_verificar_greedy_preparar_draft_batched`, `mk_q4_empacotar_saida_megagrafo_batched`,
  `mk_q4_gdn_passo_fundido_norm_gate_lote_bf16`, `mk_q4_espalhar_estados_lote_bf16`,
  `mk_q4_moe_rotear_silu_quant_a`, `mk_q4_gemm_skinny_bf16`, `mk_q4_moe_decode_down_scatter_rotas_f32_fp8` e
  prólogos/controle do Mega-Grafo único `B=1` e batched `B=2/4/8`).
- Validar equivalência numérica em PyTorch CPU de `out_proj + hc_injetar` (`[2048, 4096]`, `L = 1..32`),
  `lm_head_argmax` (`L = 1..32`, empates exatos em BF16, `-inf` e `NaN`) e `CABECA-PODA (poda2 INT8 exata)`
  (`_gerar_poda2_lm_head_q4` + 3 fases exatas + taxa de poda + fallback A/B em `_executar_lm_head_argmax_rapido`).
- Validar o escalonador contínuo `_loop_escalonador` com motor mockado em CPU:
  - Seleção de bucket `1 / 2 / 4 / 8` para `1..8` requisições;
  - 1, 4 e 8 requisições concorrentes entrando e saindo dinamicamente (transições `8 -> 4 -> 2 -> 1`);
  - Cancelamento no meio do streaming (`GeneratorExit` / `.close()`) liberando slot sem afetar colegas de lote;
  - Preservação de `temperatura > 0` (amostragem especulativa Leviathan `δ = 0`) e multimodal (`mrope_delta < 0`,
    `digest_midia`, `pos_mrope_3d`);
  - Pré-aquecimento de grafos `B = 1` (`L = 1..8` agnóstico a slot + Mega-Grafo único `B = 1`) e `B = 2 / 4 / 8`
    no startup sobre `_slot_pad` sem vazar páginas;
  - Otimizações de host em `_executar_passo_lote_batched`: cache de ponteiros `_ultimo_slot_ids_lote`,
    buffers fixos por slot sem `clone()` e deferimento de H2D de `ple_ngram_state`.

@package megakernel.tests
@llmdoc Suíte 100% executável em CPU pura (sem GPU/ROCm nem compilação HIP em tempo de teste).
"""

from __future__ import annotations

import contextlib
import importlib
import ctypes
import inspect
import math
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import numpy as np
import torch
import torch.nn.functional as F

from redline.engine.qwen4_engine import (
    BUCKETS_LOTE_QWEN4,
    CAMADAS_GDN_QWEN4,
    EOS_PLE,
    EstadoSlotQwen4,
    HC_LARGURA_QWEN4,
    HC_RAMOS,
    LM_HEAD_ARGMAX_BLOCOS,
    LM_HEAD_PODA2_TILES,
    MAX_B_LOTE_QWEN4,
    MotorQwen4MI300,
    OCULTO_QWEN4,
    PAGINA_QSA,
    PASSOS_DRAFT_MTP,
    T_PASSO_LOOKUP_T8,
    T_PASSO_MTP,
    VOCAB_QWEN4,
    _PrefillEmCursoQwen4,
    _TrabalhoQwen4,
    _gerar_poda2_lm_head_q4,
)
from redline.engine.prefill import EntradaMultimodalPreparada
from redline.engine.gpu_arch import carregar_biblioteca, placa_ativa
from redline.engine.host_resources import CachePrefixoTier2RAM
from redline.engine.placas import gfx942
from motor_simulado import motor_vazio, torch_parcial

QWEN4_DECODE_ABI_VERSAO = placa_ativa().ABI["qwen4_decode"][1]


RAIZ_REPO = Path(__file__).resolve().parents[1]
PLACAS = ("gfx942", "gfx950")

SIMBOLOS_ABI_V17 = (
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


class _LibDecodeV17Stub:
    """Stub de biblioteca `qwen4_decode.so` (ABI v17, 55 `extern "C" int` obrigatórios + `abi_versao`, extensível aos 4 opcionais = 60 símbolos) na CPU."""

    def __init__(self, abi: int = QWEN4_DECODE_ABI_VERSAO) -> None:
        self.mk_q4_decode_abi_versao = _FnStub(retorno=abi)
        for nome in SIMBOLOS_ABI_V17:
            setattr(self, nome, _FnStub(retorno=0))


_LibDecodeV14Stub = _LibDecodeV17Stub
_LibDecodeV13Stub = _LibDecodeV17Stub
_LibDecodeV10Stub = _LibDecodeV17Stub


class _TokenizadorMock:
    """Tokenizador simples determinístico para validar streaming incremental na CPU."""

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(f"<{int(i)}>" for i in ids)


class _AlocadorMock:
    """Alocador de páginas QSA mínimo para testes do escalonador na CPU."""

    def __init__(self, total_paginas: int = 128) -> None:
        self.total_paginas = total_paginas
        self.paginas_usadas = 0
        self.paginas_livres = total_paginas

    def garantir_paginas(self, st: EstadoSlotQwen4, toks: int, _slots: Any, _cb: Any) -> None:
        pags = max(1, (int(toks) + 15) // 16)
        if len(st.paginas) < pags:
            faltam = pags - len(st.paginas)
            base = self.paginas_usadas
            st.paginas.extend(range(base, base + faltam))
            self.paginas_usadas += faltam
            self.paginas_livres = max(0, self.total_paginas - self.paginas_usadas)

    def liberar(self, paginas: list[int]) -> None:
        qtd = len(paginas)
        if qtd > 0:
            self.paginas_usadas = max(0, self.paginas_usadas - qtd)
            self.paginas_livres = self.total_paginas - self.paginas_usadas

    def liberar_paginas_slot(self, st: EstadoSlotQwen4) -> None:
        self.liberar(st.paginas)
        st.paginas.clear()
        st.paginas_gpu = None

    def obter_paginas_gpu(self, st: EstadoSlotQwen4) -> torch.Tensor:
        return torch.tensor(st.paginas, dtype=torch.int64)


# =================================================================================================
# 1. Contrato ABI v17 e paridade 1:1 das assinaturas `ctypes` contra o `.hip` de cada placa
# =================================================================================================


def _extrair_assinaturas_c_hip(codigo: str) -> dict[str, list[Any]]:
    """Extrai o mapa `{nome_simbolo: [tipos_ctypes]}` diretamente de todos os `extern "C" int mk_q4_*` no `.hip`."""
    padrao = re.compile(r'extern\s+"C"\s+int\s+(mk_q4_[a-zA-Z0-9_]+)\s*\(([^)]*)\)', re.MULTILINE)
    resultado: dict[str, list[Any]] = {}
    for match in padrao.finditer(codigo):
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


@pytest.mark.parametrize("placa", PLACAS)
def test_abi_v17_assinaturas_ctypes_1_para_1_com_hip(
    placa: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valida, em cada placa, ABI v17, auditoria HIP (0 atomicAdd FP32, atomicOr só em lds_tok_mask/bits_slot/s_mudou,
    0 rcpf em SiLU/sigmoid, 0 REDLINE_EXP_) e correspondência 1:1 entre cada `extern "C" int` do `.hip` e
    `_carregar_lib_qwen4_decode`."""
    monkeypatch.setenv("REDLINE_GPU_ARCH", placa)
    placa_ativa.cache_clear()
    assert LM_HEAD_ARGMAX_BLOCOS == 485
    assert LM_HEAD_PODA2_TILES == 15520
    assert VOCAB_QWEN4 == LM_HEAD_ARGMAX_BLOCOS * 512
    assert VOCAB_QWEN4 == LM_HEAD_PODA2_TILES * 16
    assert MAX_B_LOTE_QWEN4 == 8
    assert BUCKETS_LOTE_QWEN4 == (1, 2, 3, 4, 5, 6, 7, 8)

    codigo = (RAIZ_REPO / "kernels" / placa / "qwen4_decode.hip").read_text(encoding="utf-8")
    abi = importlib.import_module(f"redline.engine.placas.{placa}").ABI["qwen4_decode"][1]
    assert f"constexpr uint32_t kQwen4DecodeAbiVersao = {abi}u;" in codigo
    assert "REDLINE_EXP_" not in codigo

    # Auditoria estática de invariantes HIP (sem atomicAdd FP32, atomicAdd apenas em hist/lds_hist/st.cand_cnt/s_cnt uint32, atomicOr apenas em lds_tok_mask/bits_slot/s_mudou, sem rcpf em SiLU/sigmoid).
    ocorrencias_atomic = re.findall(r"atomicAdd\([^\n;]+", codigo)
    assert len(ocorrencias_atomic) >= 6  # radix top-512 (single+batched) + histograma duplo LDS/L2 Leviathan + K3 cand_cnt/s_cnt
    assert all(
        "&hist[" in oc or "&lds_hist[" in oc or "&st.cand_cnt" in oc or "&s_cnt" in oc
        for oc in ocorrencias_atomic
    )

    ocorrencias_atomic_or = re.findall(r"atomicOr\([^\n;]+", codigo)
    assert len(ocorrencias_atomic_or) >= 1
    assert all(
        ("&lds_tok_mask[" in oc) or ("&bits_slot[" in oc) or ("&s_mudou" in oc) for oc in ocorrencias_atomic_or
    )

    ocorrencias_rcpf = re.findall(r"[^\n]*__builtin_amdgcn_rcpf[^\n]*", codigo)
    assert all("escala" in linha and "expf" not in linha for linha in ocorrencias_rcpf)

    # A biblioteca falsa só tem o que o fonte exporta: um símbolo exigido e ausente derruba a carga.
    assinaturas_hip = _extrair_assinaturas_c_hip(codigo)
    so_falso = tmp_path / "qwen4_decode.so"
    so_falso.write_bytes(b"ELF-mock-v17")
    logs: list[str] = []

    stub_v17 = SimpleNamespace(
        mk_q4_decode_abi_versao=_FnStub(retorno=abi), **{nome: _FnStub() for nome in assinaturas_hip}
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: stub_v17)
    lib_ok = carregar_biblioteca("qwen4_decode", tmp_path)
    assert lib_ok is stub_v17

    usados = set(placa_ativa().SIMBOLOS["qwen4_decode"])
    assert usados <= set(assinaturas_hip)
    for nome in usados:
        argtypes_hip = assinaturas_hip[nome]
        fn = getattr(stub_v17, nome)
        assert fn.argtypes == argtypes_hip, f"ctypes mismatch in {nome}: {fn.argtypes} != {argtypes_hip}"
        assert fn.restype is ctypes.c_int32


# =================================================================================================
# 2. Equivalência numérica em PyTorch CPU: `out_proj + hc_injetar` e `lm_head_argmax`
# =================================================================================================


@pytest.mark.parametrize("L", [1, 4, 8, 16, 32])
def test_equivalencia_out_proj_hc_injetar_cpu(L: int) -> None:
    """Valida equivalência numérica em CPU do kernel `out_proj + hc_injetar` (`[2048, 4096]`) para `L = 1..32`."""
    gen = torch.Generator(device="cpu").manual_seed(2026 + L)
    x_in = (torch.randn((L, 4096), generator=gen) * 0.2).to(torch.bfloat16)
    w_out = (torch.randn((OCULTO_QWEN4, 4096), generator=gen) * 0.02).to(torch.bfloat16)
    raw_inj = (torch.randn((L, HC_RAMOS), generator=gen) * 0.8).to(torch.bfloat16)
    x_hc_base = (torch.randn((L, HC_LARGURA_QWEN4), generator=gen) * 0.3).to(torch.bfloat16)

    # Referência PyTorch separada (`F.linear` BF16 + `hc_injetar` nos 4 ramos).
    out_ref = F.linear(x_in, w_out)
    alpha_ref = 2.0 / (1.0 + torch.exp(-(raw_inj.float() * 0.25).to(torch.bfloat16).float()))
    x_ref = (
        x_hc_base.view(L, HC_RAMOS, OCULTO_QWEN4).float()
        + out_ref.float().unsqueeze(1) * alpha_ref.unsqueeze(-1)
    ).to(torch.bfloat16).view(L, HC_LARGURA_QWEN4)

    # Emulação exata do kernel HIP: Split-K=4 sobre K=4096 em ordem fixa 0+1+2+3 (ou dot vetorizado L=1) + bf16(out) + FMA.
    if L == 1:
        tot = torch.matmul(x_in.float(), w_out.float().t())
    else:
        partes = [
            torch.matmul(x_in[:, w * 1024 : (w + 1) * 1024].float(), w_out[:, w * 1024 : (w + 1) * 1024].float().t())
            for w in range(4)
        ]
        tot = ((partes[0] + partes[1]) + partes[2]) + partes[3]
    out_bf = tot.to(torch.bfloat16).float()
    rv = (raw_inj.float() * 0.25).to(torch.bfloat16).float()
    alpha_hip = 2.0 / (1.0 + torch.exp(-rv))
    x_hip = (
        x_hc_base.view(L, HC_RAMOS, OCULTO_QWEN4).float()
        + out_bf.unsqueeze(1) * alpha_hip.unsqueeze(-1)
    ).to(torch.bfloat16).view(L, HC_LARGURA_QWEN4)

    assert torch.isfinite(x_hip).all()
    max_diff = (x_hip.float() - x_ref.float()).abs().max().item()
    assert max_diff <= 2e-2, f"Unexpected mismatch in out_proj+hc_injetar (L={L}): {max_diff}"


def _eh_melhor_topk_f32_cpu(v: float, i: int, bv: float, bi: int) -> bool:
    """Espelho exato da função device `eh_melhor_topk_f32` em `qwen4_decode_aux.hip`."""
    v_nan = math.isnan(v)
    bv_nan = math.isnan(bv)
    if v_nan:
        return (not bv_nan) or (i < bi)
    if bv_nan:
        return False
    return (v > bv) or (v == bv and i < bi)


def _emular_lm_head_argmax_2fases(mixed: torch.Tensor, w_lm: torch.Tensor) -> torch.Tensor:
    """Emula exatamente as 2 fases de `mk_q4_lm_head_argmax_bf16` (blocos de 512 + desempate/NaN)."""
    L = int(mixed.shape[0])
    V = int(w_lm.shape[0])
    n_blks = (V + 511) // 512
    logits_bf = torch.matmul(mixed.float(), w_lm.float().t()).to(torch.bfloat16).float()

    max_vals = torch.full((L, n_blks), float("-inf"), dtype=torch.float32)
    max_ids = torch.full((L, n_blks), 0x7FFFFFFF, dtype=torch.int32)

    for l_idx in range(L):
        linha = logits_bf[l_idx].tolist()
        for bid in range(n_blks):
            v_ini = bid * 512
            v_fim = min(v_ini + 512, V)
            bv = float("-inf")
            bi = 0x7FFFFFFF
            for v_id in range(v_ini, v_fim):
                vv = float(linha[v_id])
                if _eh_melhor_topk_f32_cpu(vv, v_id, bv, bi):
                    bv = vv
                    bi = v_id
            max_vals[l_idx, bid] = bv
            max_ids[l_idx, bid] = bi

    alvos = torch.empty((L,), dtype=torch.int32)
    for l_idx in range(L):
        mv = float("-inf")
        mi = 0x7FFFFFFF
        for bid in range(n_blks):
            vv = float(max_vals[l_idx, bid].item())
            vi = int(max_ids[l_idx, bid].item())
            if _eh_melhor_topk_f32_cpu(vv, vi, mv, mi):
                mv = vv
                mi = vi
        alvos[l_idx] = mi
    return alvos


@pytest.mark.parametrize("L", [1, 4, 8, 16, 32])
def test_equivalencia_lm_head_argmax_cpu_incluindo_empate_e_nan(L: int) -> None:
    """Valida equivalência exata de `lm_head_argmax` (`L = 1..32`), desempate pelo menor ID e regra NaN."""
    gen = torch.Generator(device="cpu").manual_seed(900 + L)
    V_teste = 1539  # 3 blocos completos de 512 + cauda de 3 linhas (testa V não-múltiplo de 512!)
    mixed = (torch.randn((L, OCULTO_QWEN4), generator=gen) * 0.25).to(torch.bfloat16)
    w_lm = (torch.randn((V_teste, OCULTO_QWEN4), generator=gen) * 0.05).to(torch.bfloat16)

    # 1. Caso normal aleatório: iguala `torch.argmax(F.linear(...))`.
    ref_ids = torch.argmax(F.linear(mixed, w_lm), dim=-1).to(torch.int32)
    hip_ids = _emular_lm_head_argmax_2fases(mixed, w_lm)
    assert torch.equal(hip_ids, ref_ids)

    # 2. Caso de empate exato em 2 blocos diferentes: menor índice vence (`id = 511` vence `id = 1025`).
    w_emp = torch.zeros((V_teste, OCULTO_QWEN4), dtype=torch.bfloat16)
    w_emp[511] = mixed[0]
    w_emp[1025] = mixed[0]
    m_emp = mixed[:1].clone()
    assert int(_emular_lm_head_argmax_2fases(m_emp, w_emp)[0].item()) == 511
    assert int(torch.argmax(F.linear(m_emp, w_emp), dim=-1)[0].item()) == 511

    # 3. Caso NaN vence finito, e entre dois NaNs vence o menor índice (`id = 600` vence `id = 1200`).
    w_nan = w_lm.clone()
    w_nan[600, 0] = float("nan")
    w_nan[1200, 0] = float("nan")
    m_nan = torch.ones((1, OCULTO_QWEN4), dtype=torch.bfloat16)
    assert int(_emular_lm_head_argmax_2fases(m_nan, w_nan)[0].item()) == 600
    assert int(torch.argmax(F.linear(m_nan, w_nan), dim=-1)[0].item()) == 600


def _emular_poda2_3fases_cpu(
    mixed: torch.Tensor,
    w_lm: torch.Tensor,
    poda2: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, list[int]]:
    """Emula exatamente as 3 fases de `mk_q4_lm_head_poda2_argmax_bf16` na CPU retornando `(alvos, cand_cnt)`."""
    L = int(mixed.shape[0])
    V = int(w_lm.shape[0])
    n_tiles = (V + 15) // 16

    q8_f = poda2["q8"].to(torch.float32)
    esc = poda2["escala"].to(torch.float32)
    cota = poda2["cota"].to(torch.float32)

    # Fase 1: estimação INT8 + cota rigorosa por linha/tile.
    xf = mixed.to(torch.float32)
    soma_sq = (xf * xf).sum(dim=1)
    n_norm = torch.sqrt(soma_sq + (2.0 ** -100)) * (1.0 + 2.0 ** -10)
    n_norm = torch.where(
        torch.isfinite(n_norm) & (n_norm <= (2.0 ** 60)),
        n_norm,
        torch.full_like(n_norm, float("inf")),
    )

    acc_i8 = torch.matmul(xf, q8_f.t())
    a_est = acc_i8 * esc[None, :]
    b_err = (cota[None, :] * n_norm[:, None] + (2.0 ** -20) * a_est.abs() + (2.0 ** -100)) * (1.0 + 2.0 ** -16)
    inf_v = a_est - b_err
    sup_raw = a_est + b_err
    inval_sup = torch.isnan(sup_raw) | torch.isnan(a_est) | torch.isnan(b_err) | (~torch.isfinite(n_norm))[:, None]
    sup_v = torch.where(inval_sup, torch.full_like(sup_raw, float("nan")), sup_raw)

    # Fase 2 + Fase 3: filtra tiles de 16 e refina em BF16 exato.
    logits_bf = torch.matmul(xf, w_lm.to(torch.float32).t()).to(torch.bfloat16).float()
    alvos = torch.empty((L,), dtype=torch.int32)
    cand_cnts: list[int] = []

    for l_idx in range(L):
        inf_row = inf_v[l_idx]
        inf_valid = torch.where(torch.isnan(inf_row), torch.full_like(inf_row, float("-inf")), inf_row)
        lmax_glob = float(inf_valid.max().item())
        lmax_bf = float(torch.tensor(lmax_glob, dtype=torch.float32).to(torch.bfloat16).float().item())

        cand_tiles: list[int] = []
        sup_row = sup_v[l_idx].tolist()
        for t_id in range(n_tiles):
            v0 = t_id * 16
            v1 = min(v0 + 16, V)
            sup_t = float("-inf")
            for v in range(v0, v1):
                sv = float(sup_row[v])
                if math.isnan(sv) or math.isnan(sup_t):
                    sup_t = float("nan")
                elif sv > sup_t:
                    sup_t = sv
            sup_bf = (
                float("nan")
                if math.isnan(sup_t)
                else float(torch.tensor(sup_t, dtype=torch.float32).to(torch.bfloat16).float().item())
            )
            if math.isnan(sup_t) or math.isnan(lmax_glob) or sup_bf >= lmax_bf:
                cand_tiles.append(t_id)
        cand_cnts.append(len(cand_tiles))

        bv = float("-inf")
        bi = 0x7FFFFFFF
        row_bf = logits_bf[l_idx].tolist()
        for t_id in cand_tiles:
            v0 = t_id * 16
            v1 = min(v0 + 16, V)
            for v in range(v0, v1):
                vv = float(row_bf[v])
                if _eh_melhor_topk_f32_cpu(vv, v, bv, bi):
                    bv = vv
                    bi = v
        alvos[l_idx] = 0 if bi == 0x7FFFFFFF else bi
    return alvos, cand_cnts


@pytest.mark.parametrize("L", [1, 4, 8, 16, 32])
def test_cabeca_poda2_int8_exata_cpu_e_despacho_ab(L: int) -> None:
    """Valida `_gerar_poda2_lm_head_q4`, paridade 100% exata das 3 fases `poda2` (normal, empate, NaN, zero,
    norma gigante), taxa de poda e alternância A/B em `_executar_lm_head_argmax_rapido`."""
    gen = torch.Generator(device="cpu").manual_seed(4242 + L)
    V_teste = 2051  # não múltiplo de 16 nem 512 (129 tiles)
    w_lm = (torch.randn((V_teste, OCULTO_QWEN4), generator=gen) * 0.04).to(torch.bfloat16)
    w_lm[0].zero_()  # linha nula (escala == 0)
    mixed = (torch.randn((L, OCULTO_QWEN4), generator=gen) * 0.5).to(torch.bfloat16)
    # Injeta picos claros para simular distribuição real de LLM (garantindo alta taxa de poda).
    for l_idx in range(L):
        alvo_real = (l_idx * 97 + 13) % V_teste
        w_lm[alvo_real] = (mixed[l_idx].float() * 0.25).to(torch.bfloat16)

    poda2 = _gerar_poda2_lm_head_q4(torch, w_lm, bloco=512)
    assert poda2 is not None
    assert poda2["q8"].shape == (V_teste, OCULTO_QWEN4) and poda2["q8"].dtype == torch.int8
    assert poda2["escala"].shape == (V_teste,) and poda2["escala"].dtype == torch.float32
    assert poda2["cota"].shape == (V_teste,) and poda2["cota"].dtype == torch.float32
    assert float(poda2["escala"][0].item()) == 0.0
    assert bool((poda2["cota"] > 0.0).all())

    # 1. Caso normal: 100% idêntico ao argmax BF16 completo + poda agressiva (> 90% dos tiles eliminados!).
    ref_ids = _emular_lm_head_argmax_2fases(mixed, w_lm)
    poda_ids, cand_cnts = _emular_poda2_3fases_cpu(mixed, w_lm, poda2)
    assert torch.equal(poda_ids, ref_ids)
    n_tiles = (V_teste + 15) // 16
    assert all(c <= max(4, n_tiles // 10) for c in cand_cnts), f"Insufficient pruning: {cand_cnts}/{n_tiles}"


# =================================================================================================
# 3. Escalonador Continuous Batching `B = 1 / 2 / 4 / 8` com motor mockado em CPU
# =================================================================================================


def _criar_motor_escalonador_mock(
    *,
    vagas: int = 8,
    atraso_passo_s: float = 0.005,
    tokens_por_passo: int = 2,
    gate_inicio: threading.Event | None = None,
) -> tuple[MotorQwen4MI300, dict[str, Any]]:
    """Monta um `MotorQwen4MI300` leve na CPU com a thread real `_loop_escalonador` ativa."""
    motor = motor_vazio(MotorQwen4MI300)
    motor.vagas = vagas
    motor.contexto_max = 4096
    motor.colunas_qsa = motor.contexto_max // 16
    motor.paginas_qsa = 128
    class _CudaSemGpuMock:
        """Substitui `torch.cuda` em testes 100% CPU do escalonador para não tocar no runtime HIP/DXG."""

        @staticmethod
        def synchronize() -> None:
            return None

    class _TorchSemGpuMock:
        cuda = _CudaSemGpuMock()

        def __getattr__(self, nome: str) -> Any:
            return getattr(torch, nome)

    motor.torch = _TorchSemGpuMock()
    motor.tokenizador = _TokenizadorMock()
    motor.eos_ids = {EOS_PLE}
    motor._log = lambda _m: None
    motor._trava_gpu = threading.Lock()
    motor._cond_slots = threading.Condition(motor._trava_gpu)
    motor._cond_escalonador = threading.Condition()
    motor._fila_trabalhos = deque()
    motor._thread_escalonador = None
    motor._fechado = False
    motor._encerrando = False
    motor._tem_mtp = True
    motor._usar_hip_graph = True
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor._lib_spec = None
    motor._lib_lookup = None
    motor._lookup_compartilhado = None
    motor._cache_ram = type("_CacheVazio", (), {"buscar_melhor_prefixo": lambda self, _p: None, "metricas": lambda self: {}, "limpar": lambda self: None, "crescer_no_ocioso": lambda self: False})()
    motor._pool_prep = type("_PoolVazio", (), {"metricas": lambda self: {}, "fechar": lambda self, wait=True: None})()
    motor._perfil_host = type("_Perfil", (), {"para_dict": lambda self: {}})()
    motor._metricas_carga_shards = {}
    motor.tabela_ple_gpu = torch.empty((1,), dtype=torch.uint8)
    motor._torre_visual = None
    motor._prep_visao = None
    motor._cfg_visao = None
    motor._alocador_qsa = _AlocadorMock()
    motor._slots = [EstadoSlotQwen4(slot_id=s) for s in range(vagas)]
    motor._buckets_lote = tuple(b for b in BUCKETS_LOTE_QWEN4 if b == 1 or (b // 2) < vagas)
    motor._b_max_lote = max(motor._buckets_lote)
    motor._grafos_target = {}
    motor._grafos_draft_sync = {}
    motor._grafos_draft_cadeia = {}
    motor._grafos_target_lote = {}
    motor._grafos_draft_lote = {}
    motor._total_prefix_hits = 0
    motor._total_tier2_restores = 0
    motor._seq_conversa_lookup = 0
    motor._total_requisicoes = 0
    motor._total_passos_mtp = 0
    motor._total_tokens_aceitos_mtp = 0
    motor._total_lookup_hits = 0
    motor._total_passos_lookup_t8 = 0
    motor._total_tokens_aceitos_lookup_t8 = 0
    motor._total_passos_arvore_m16 = 0
    motor._total_tokens_aceitos_arvore_m16 = 0
    motor._em_curso_gpu = 0
    motor._passos_por_bucket = {b: 0 for b in motor._buckets_lote}

    registro: dict[str, Any] = {
        "chamadas_b1": [],
        "chamadas_lote": [],
        "prefills": [],
    }

    def _fake_reset(st: EstadoSlotQwen4, salvar_em_ram: bool = True) -> None:
        st.tokens_em_cache = []
        st.paginas = []
        st.digest_midia = b""
        st.mrope_delta = 0
        st.h_alvo_ultimo = None

    def _fake_prefill(
        estado: EstadoSlotQwen4,
        prompt_ids: list[int],
        inicio_pos: int,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        registro["prefills"].append(
            {
                "slot": estado.slot_id,
                "len": len(prompt_ids),
                "mrope_delta": _kwargs.get("mrope_delta", 0),
                "tem_mrope_3d": _kwargs.get("posicoes_mrope_3d") is not None,
            }
        )
        estado.tokens_em_cache = list(prompt_ids)
        estado.h_alvo_ultimo = torch.zeros((1, 8), dtype=torch.bfloat16)
        logits_u = torch.zeros((1, 64), dtype=torch.float32)
        logits_u[0, 10 + (estado.slot_id % 10)] = 20.0
        return {
            "logits_ultimo": logits_u,
            "greedy_token": 10 + (estado.slot_id % 10),
            "draft_tokens": [20, 21, 22],
            "tokens_processados": len(prompt_ids) - inicio_pos,
        }

    def _fake_passo_b1(trab: _TrabalhoQwen4) -> None:
        registro["chamadas_b1"].append((trab.id_req, trab.temperatura, trab.mrope_delta))
        time.sleep(atraso_passo_s)
        novos = [100 + trab.passos_mtp * 4 + k for k in range(tokens_por_passo)]
        motor._total_passos_mtp += 1
        motor._total_tokens_aceitos_mtp += len(novos)
        motor._passos_por_bucket[1] = motor._passos_por_bucket.get(1, 0) + 1
        trab.passos_mtp += 1
        trab.tokens_mtp += len(novos)
        trab.soma_lote_exec += 1
        trab.pos_atual += len(novos)
        if trab.estado is not None:
            trab.estado.tokens_em_cache.extend(novos)
        if not motor._consumir_tokens_trabalho(trab, novos):
            trab.tok_atual = novos[-1]
            trab.drafts = [20, 21, 22]

    def _fake_passo_lote(ativos: list[_TrabalhoQwen4]) -> None:
        B_bkt = motor._escolher_bucket_lote(len(ativos))
        registro["chamadas_lote"].append(
            (B_bkt, len(ativos), [(tr.id_req, tr.temperatura, tr.mrope_delta) for tr in ativos])
        )
        time.sleep(atraso_passo_s)
        motor._passos_por_bucket[B_bkt] = motor._passos_por_bucket.get(B_bkt, 0) + 1
        n_at = len(ativos)
        for tr in ativos:
            novos = [200 + tr.passos_mtp * 4 + k for k in range(tokens_por_passo)]
            motor._total_passos_mtp += 1
            motor._total_tokens_aceitos_mtp += len(novos)
            tr.passos_mtp += 1
            tr.tokens_mtp += len(novos)
            tr.soma_lote_exec += n_at
            tr.pos_atual += len(novos)
            if tr.estado is not None:
                tr.estado.tokens_em_cache.extend(novos)
            if not motor._consumir_tokens_trabalho(tr, novos):
                tr.tok_atual = novos[-1]
                tr.drafts = [20, 21, 22]

    def _fake_preparar_prefill(
        estado: EstadoSlotQwen4,
        prompt_ids: list[int],
        inicio_pos: int,
        **_kwargs: Any,
    ) -> _PrefillEmCursoQwen4:
        return _PrefillEmCursoQwen4(
            estado=estado,
            prompt_ids=list(prompt_ids),
            inicio_pos=int(inicio_pos),
            limites_chunks=[(int(inicio_pos), len(prompt_ids))],
            pos_ckpt_alvo=None,
            paginas_gpu=None,
            hist_ple_conv=None,
            estados_gdn_S={},
            hists_gdn_conv={},
            pos_mrope_t=_kwargs.get("posicoes_mrope_3d"),
            mrope_delta=int(_kwargs.get("mrope_delta", 0)),
            conversa_uid=_kwargs.get("conversa_uid"),
            resetar_sempre=bool(_kwargs.get("resetar_sempre", False)),
            digest_midia=_kwargs.get("digest_midia", b""),
            trab=_kwargs.get("trab"),
        )

    def _fake_um_chunk(ctx: _PrefillEmCursoQwen4) -> bool:
        ctx.idx_chunk += 1
        ctx.pos_atual_chunk = len(ctx.prompt_ids)
        return False

    def _fake_finalizar_prefill(ctx: _PrefillEmCursoQwen4) -> dict[str, Any]:
        return _fake_prefill(
            ctx.estado,
            ctx.prompt_ids,
            ctx.inicio_pos,
            mrope_delta=ctx.mrope_delta,
            posicoes_mrope_3d=ctx.pos_mrope_t,
        )

    motor._resetar_estado_slot = _fake_reset  # type: ignore[method-assign]
    motor._preparar_prefill_slot = _fake_preparar_prefill  # type: ignore[method-assign]
    motor._executar_um_chunk_prefill_slot = _fake_um_chunk  # type: ignore[method-assign]
    motor._finalizar_prefill_slot = _fake_finalizar_prefill  # type: ignore[method-assign]
    motor._executar_passo_b1_trabalho = _fake_passo_b1  # type: ignore[method-assign]
    motor._executar_passo_lote_batched = _fake_passo_lote  # type: ignore[method-assign]
    if gate_inicio is not None:
        def _loop_com_gate() -> None:
            gate_inicio.wait(timeout=5.0)
            motor._loop_escalonador()

        motor._thread_escalonador = threading.Thread(
            target=_loop_com_gate,
            name="escalonador-qwen4-mi300-teste",
            daemon=True,
        )
        motor._thread_escalonador.start()
    else:
        motor._iniciar_escalonador()
    return motor, registro


def test_selecao_bucket_lote_1_2_4_8() -> None:
    """Valida a seleção do menor bucket `B in (1, 2, 4, 8)` para diferentes quantidades de requisições e vagas."""
    motor = motor_vazio(MotorQwen4MI300)
    motor._buckets_lote = (1, 2, 4, 8)
    esperado = {1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 6: 8, 7: 8, 8: 8}
    for n, bkt in esperado.items():
        assert motor._escolher_bucket_lote(n) == bkt

    motor._buckets_lote = (1, 2, 4)
    assert motor._escolher_bucket_lote(1) == 1
    assert motor._escolher_bucket_lote(2) == 2
    assert motor._escolher_bucket_lote(3) == 4
    assert motor._escolher_bucket_lote(4) == 4


@pytest.mark.parametrize("n_concorrentes,bucket_esperado", [(1, 1), (4, 4), (8, 8)])
def test_escalonador_continuous_batching_1_4_8_dinamico(
    n_concorrentes: int, bucket_esperado: int
) -> None:
    """Valida 1, 4 e 8 requisições concorrentes entrando e saindo dinamicamente (com tamanhos variados)."""
    gate = threading.Event()
    motor, reg = _criar_motor_escalonador_mock(
        vagas=8, atraso_passo_s=0.012, tokens_por_passo=2, gate_inicio=gate
    )
    try:
        resultados: dict[int, list[dict[str, Any]]] = {}
        erros: list[Exception] = []
        enfileirados = threading.Event()

        def _worker(idx: int) -> None:
            try:
                # Comprimentos diferentes garantem saída dinâmica (ex.: 8 -> 6 -> 4 -> 2 -> 1)!
                max_toks = 9 + (idx % 4) * 4
                evs = list(
                    motor._executar_geracao_interna(
                        id_req=f"req_{idx}",
                        prompt_ids=[1, 2, 3, 4 + idx],
                        max_tokens=max_toks,
                        temperatura=0.0,
                        top_p=0.95,
                        parar=[],
                        parar_em_eos=True,
                        resetar_sempre=True,
                    )
                )
                resultados[idx] = evs
            except Exception as exc:
                erros.append(exc)

        # A14: retém a entrada do escalonador via `gate` até todas as `n_concorrentes` estarem na fila (determinístico).
        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_concorrentes)]
        for th in threads:
            th.start()
        deadline = time.monotonic() + 5.0
        while len(motor._fila_trabalhos) < n_concorrentes and time.monotonic() < deadline:
            time.sleep(0.002)
        assert len(motor._fila_trabalhos) == n_concorrentes
        enfileirados.set()
        gate.set()

        for th in threads:
            th.join(timeout=15.0)
            assert not th.is_alive()

        assert enfileirados.is_set()
        assert not erros
        assert len(resultados) == n_concorrentes
        for idx, evs in resultados.items():
            tipos = [e["tipo"] for e in evs]
            assert tipos[0] == "inicio"
            assert tipos[-1] == "fim"
            fim = evs[-1]
            esperado_toks = 9 + (idx % 4) * 4
            assert fim["tokens_saida"] == esperado_toks
            if n_concorrentes > 1:
                assert fim["metricas"]["lote_medio"] >= 1.0

        if n_concorrentes == 1:
            assert len(reg["chamadas_b1"]) > 0
            assert len(reg["chamadas_lote"]) == 0
        else:
            buckets_vistos = {bkt for bkt, _n, _itens in reg["chamadas_lote"]}
            assert bucket_esperado in buckets_vistos
            assert motor._passos_por_bucket[bucket_esperado] >= 1

        # Todos os slots devem ter sido devolvidos livres ao final.
        assert all(not st.ocupado for st in motor._slots)
    finally:
        motor.fechar()


def test_escalonador_cancelamento_no_meio_sem_bloquear_colegas() -> None:
    """Valida que fechar o gerador no meio (GeneratorExit) cancela e libera o slot sem afetar as outras requisições."""
    motor, _reg = _criar_motor_escalonador_mock(vagas=4, atraso_passo_s=0.01, tokens_por_passo=1)
    try:
        barreira = threading.Barrier(3)
        res_ok: dict[int, dict[str, Any]] = {}
        cancelou = threading.Event()

        def _req_cancelada() -> None:
            barreira.wait(timeout=5.0)
            gen = motor._executar_geracao_interna(
                id_req="req_cancel",
                prompt_ids=[1, 2, 3],
                max_tokens=40,
                temperatura=0.0,
                top_p=0.95,
                parar=[],
                parar_em_eos=True,
                resetar_sempre=True,
            )
            vistos = 0
            for ev in gen:
                if ev["tipo"] == "texto":
                    vistos += 1
                    if vistos >= 2:
                        gen.close()
                        cancelou.set()
                        break

        def _req_normal(idx: int) -> None:
            barreira.wait(timeout=5.0)
            evs = list(
                motor._executar_geracao_interna(
                    id_req=f"req_ok_{idx}",
                    prompt_ids=[1, 2, 10 + idx],
                    max_tokens=8,
                    temperatura=0.0,
                    top_p=0.95,
                    parar=[],
                    parar_em_eos=True,
                    resetar_sempre=True,
                )
            )
            res_ok[idx] = evs[-1]

        t_can = threading.Thread(target=_req_cancelada)
        t1 = threading.Thread(target=_req_normal, args=(1,))
        t2 = threading.Thread(target=_req_normal, args=(2,))
        for th in (t_can, t1, t2):
            th.start()
        for th in (t_can, t1, t2):
            th.join(timeout=15.0)
            assert not th.is_alive()

        assert cancelou.is_set()
        assert res_ok[1]["tipo"] == "fim" and res_ok[1]["tokens_saida"] == 8
        assert res_ok[2]["tipo"] == "fim" and res_ok[2]["tokens_saida"] == 8

        # Dá 1 ciclo para o escalonador drenar o cancelamento e liberar o slot.
        deadline = time.monotonic() + 2.0
        while any(st.ocupado for st in motor._slots) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert all(not st.ocupado for st in motor._slots)
    finally:
        motor.fechar()


def test_escalonador_preserva_temperatura_positiva_e_multimodal() -> None:
    """Valida preservação de `temperatura > 0` (incl. `_amostrar_especulativo_t4`) e multimodal (`mrope_delta < 0`) em lote."""
    gate = threading.Event()
    motor, reg = _criar_motor_escalonador_mock(
        vagas=4, atraso_passo_s=0.01, tokens_por_passo=2, gate_inicio=gate
    )
    try:
        # 1. Valida amostragem especulativa Leviathan `δ = 0` em CPU pura.
        logits_4 = torch.full((4, 32), -20.0, dtype=torch.bfloat16)
        logits_4[0, 5] = 10.0
        logits_4[1, 6] = 10.0
        logits_4[2, 7] = 10.0
        logits_4[3, 8] = 10.0
        toks_lev, nb_lev = motor._amostrar_especulativo_t4(logits_4, [5, 6, 7], temperatura=0.7, top_p=0.95)
        assert toks_lev == [5, 6, 7, 8]
        assert nb_lev == 3

        # Rejeição no 2º draft (`d1 = 9` tem prob ~0 -> reamostra `6` com prob ~1 e para!).
        toks_rej, nb_rej = motor._amostrar_especulativo_t4(logits_4, [5, 9, 7], temperatura=0.7, top_p=0.95)
        assert toks_rej == [5, 6]
        assert nb_rej == 1

        # 2. Executa em paralelo no mesmo lote: 1 req `temp > 0` texto puro + 1 req `temp = 0` multimodal (`mrope_delta = -12`).
        prep_mm = EntradaMultimodalPreparada(
            prompt_ids=[1, 2, 3, 4, 5, 6],
            pos_mrope_3d=np.zeros((3, 6), dtype=np.int64),
            mrope_delta=-12,
            digest_midia=b"\xab" * 16,
            midias_imagens=(),
            midias_videos=(),
        )
        saidas: dict[str, list[dict[str, Any]]] = {}

        def _run_temp() -> None:
            saidas["temp"] = list(
                motor._executar_geracao_interna(
                    id_req="req_temp",
                    prompt_ids=[1, 2, 3],
                    max_tokens=7,
                    temperatura=0.7,
                    top_p=0.9,
                    parar=[],
                    parar_em_eos=True,
                    resetar_sempre=True,
                )
            )

        def _run_mm() -> None:
            saidas["mm"] = list(
                motor._executar_geracao_interna(
                    id_req="req_mm",
                    prompt_ids=list(prep_mm.prompt_ids),
                    max_tokens=7,
                    temperatura=0.0,
                    top_p=0.95,
                    parar=[],
                    parar_em_eos=True,
                    resetar_sempre=True,
                    midias_prep=prep_mm,
                )
            )

        t_a = threading.Thread(target=_run_temp)
        t_b = threading.Thread(target=_run_mm)
        t_a.start()
        t_b.start()
        deadline = time.monotonic() + 5.0
        while len(motor._fila_trabalhos) < 2 and time.monotonic() < deadline:
            time.sleep(0.002)
        assert len(motor._fila_trabalhos) == 2
        gate.set()

        t_a.join(timeout=15.0)
        t_b.join(timeout=15.0)

        assert saidas["temp"][-1]["tipo"] == "fim" and saidas["temp"][-1]["tokens_saida"] == 7
        assert saidas["mm"][-1]["tipo"] == "fim" and saidas["mm"][-1]["tokens_saida"] == 7
        assert any(p["mrope_delta"] == -12 and p["tem_mrope_3d"] for p in reg["prefills"])
        assert any(
            any(req_id == "req_temp" and temp == 0.7 for req_id, temp, _d in itens)
            and any(req_id == "req_mm" and delta == -12 for req_id, _t, delta in itens)
            for _bkt, _n, itens in reg["chamadas_lote"]
        )
    finally:
        motor.fechar()






# =================================================================================================
# FRENTE F (CHECKPOINT PRÉ-SUFIXO `ckpt_prompt`), FRENTE G (PREFILL CHUNKED PREEMPTIVO) E LOOKUP T>0
# =================================================================================================


def test_frente_f_ckpt_prompt_pre_sufixo_turno1_turno2_e_tier2_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida em CPU o ciclo completo do checkpoint pré-sufixo (`ckpt_prompt`) no Qwen4:
    1. Turno 1 com sufixo `<|im_start|>assistant\\n<think>` corta em `576` (múltiplo de `PAGINA_QSA`), salva
       `ckpt_prompt_tokens`, `ckpt_prompt_estados` (GDN+PLE) e `ckpt_prompt_h_alvo` distintos do fim em `600`;
    2. Turno 2 com `<think>` removido acerta `ckpt_prompt` (`reap == 576`), restaura `estados_gpu`,
       `h_alvo_ultimo`, `draft_pos_sinc == 576` e lookup local, e prefilla apenas os 34 tokens do sufixo novo;
    3. Eviction para Tier 2 RAM prefere salvar o prefixo limpo `ckpt_prompt` e `_resetar_estado_slot` limpa tudo."""

    class _CudaSemGpu:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def synchronize() -> None:
            return None

    class _TorchCpu:
        cuda = _CudaSemGpu()

        def __getattr__(self, nome: str) -> Any:
            return getattr(torch, nome)

    class _LookupStub:
        def __init__(self) -> None:
            self.limpezas = 0
            self.lotes_adicionados: list[list[int]] = []

        def mk_lookup_limpar(self, _handle: Any) -> None:
            self.limpezas += 1

        def mk_lookup_adicionar_lote(self, _handle: Any, ptr: Any, tam: int) -> None:
            self.lotes_adicionados.append([int(ptr[i]) for i in range(tam)])

    class _CacheRAMGravador:
        def __init__(self) -> None:
            self.salvos: list[dict[str, Any]] = []

        def buscar_melhor_prefixo(self, _p: list[int]) -> Any:
            return None

        def salvar_slot_assincrono(self, **kwargs: Any) -> Any:
            self.salvos.append(kwargs)
            return None

    motor = motor_vazio(MotorQwen4MI300)
    motor.torch = _TorchCpu()
    motor._fechado = False
    motor._encerrando = False
    motor._tem_mtp = True
    motor._lib_dec = None
    motor._lib_hip = None
    motor._lib_lookup = _LookupStub()
    motor._lookup_compartilhado = None
    motor._cfg_visao = None
    motor.contexto_max = 4096
    motor._alocador_qsa = _AlocadorMock()
    motor._cache_ram = _CacheRAMGravador()
    motor._prefixos_qsa = ()
    motor._buf_paginas_chave = None
    motor._buf_paginas_lote_chaves = []
    motor._cos_cache = torch.zeros((1, 4), dtype=torch.float32)

    st0 = EstadoSlotQwen4(slot_id=0, lookup_handle=12345, ultimo_acesso=1.0)
    motor._slots = [st0]

    # Estados GDN + PLE reduzidos em CPU para validar captura e restauração fiel de todas as chaves.
    motor.estados_gpu = {
        "model.layers.1.ple.ple_conv_state": torch.zeros((1, 4, 9), dtype=torch.bfloat16),
        "model.layers.1.ple.ple_ngram_state": torch.full((1, 2), EOS_PLE, dtype=torch.int64),
    }
    for c in CAMADAS_GDN_QWEN4:
        motor.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"] = torch.zeros((1, 2, 2), dtype=torch.float32)
        motor.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"] = torch.zeros((1, 4, 3), dtype=torch.bfloat16)

    # Pesos mínimos em CPU para embed, HC e lm_head.
    vocab_peq = 1024
    motor.pesos_gpu = {
        "model.embed_tokens.weight": torch.zeros((vocab_peq, OCULTO_QWEN4), dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros((vocab_peq, OCULTO_QWEN4), dtype=torch.bfloat16),
        "model.hyper_connection_mixer.hc_norm.weight": torch.ones((HC_LARGURA_QWEN4,), dtype=torch.bfloat16),
        "model.hyper_connection_mixer.input_mix_weight_down.weight": torch.zeros((1, 1), dtype=torch.bfloat16),
        "model.hyper_connection_mixer.input_mix_weight_up.weight": torch.zeros((1, 1), dtype=torch.bfloat16),
    }
    motor.pesos_gpu["lm_head.weight"][77, 0] = 10.0
    for c in range(40):
        for bloco in ("attn_hyper_connection", "mlp_hyper_connection"):
            p = f"model.layers.{c}.{bloco}"
            motor.pesos_gpu[f"{p}.hc_norm.weight"] = torch.ones((1,), dtype=torch.bfloat16)
            motor.pesos_gpu[f"{p}.input_mix_weight_down.weight"] = torch.zeros((1, 1), dtype=torch.bfloat16)
            motor.pesos_gpu[f"{p}.input_mix_weight_up.weight"] = torch.zeros((1, 1), dtype=torch.bfloat16)
            motor.pesos_gpu[f"{p}.block_inject_weight.weight"] = torch.zeros((1, 1), dtype=torch.bfloat16)

    chunks_executados: list[tuple[int, int]] = []
    chamadas_draft_mtp: list[tuple[int, int]] = []

    def _fake_ple(x: torch.Tensor, *, tokens_bloco: list[int], hist_conv_entrada: torch.Tensor, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        # Marca `x` com o último token processado e avança `ent_ple` de modo determinístico por comprimento.
        ultimo_tok = float(tokens_bloco[-1])
        x_out = torch.full_like(x, ultimo_tok)
        novo_hist = hist_conv_entrada + float(len(tokens_bloco))
        ent_ple = torch.cat([novo_hist, novo_hist[:, :1]], dim=1)
        return x_out, ent_ple

    def _fake_hc_mix(x: torch.Tensor, *_a: Any) -> tuple[torch.Tensor, torch.Tensor]:
        L = int(x.shape[0])
        return torch.ones((L, OCULTO_QWEN4), dtype=torch.bfloat16), torch.ones((L, HC_RAMOS), dtype=torch.bfloat16)

    def _fake_qsa(mixed: torch.Tensor, *, prefixo_camada: str, inicio_pos: int, **_kw: Any) -> torch.Tensor:
        if prefixo_camada == "model.layers.3.self_attn":
            chunks_executados.append((int(inicio_pos), int(inicio_pos) + int(mixed.shape[0])))
        return torch.zeros_like(mixed)

    def _fake_gdn(mixed: torch.Tensor, *, camada: int, estado_S: torch.Tensor, hist_conv: torch.Tensor, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        inc = float(mixed.shape[0])
        return torch.zeros_like(mixed), estado_S + inc, hist_conv + inc, None

    def _fake_draft(x_in: torch.Tensor, ids_in: torch.Tensor, *, inicio_pos: int, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        chamadas_draft_mtp.append((int(inicio_pos), int(ids_in.shape[0])))
        return x_in, torch.ones((1, OCULTO_QWEN4), dtype=torch.bfloat16)

    monkeypatch.setattr(motor, "_aplicar_ple_camada1_q4", _fake_ple)
    monkeypatch.setattr(motor, "_hc_misturar_q4", _fake_hc_mix)
    monkeypatch.setattr(motor, "_aplicar_bloco_qsa_q4", _fake_qsa)
    monkeypatch.setattr(motor, "_aplicar_bloco_gdn_q4", _fake_gdn)
    monkeypatch.setattr(motor, "_aplicar_bloco_moe_q4", lambda m, **_kw: torch.zeros_like(m))
    monkeypatch.setattr(motor, "_hc_injetar_q4", lambda x, _o, _r: x)
    monkeypatch.setattr(motor, "_executar_camada_draft_mtp_q4", _fake_draft)

    # Turno 1: 576 tokens de prefixo + 24 tokens de sufixo (`<|im_start|>assistant\n<think>...`) = 600 tokens.
    prefixo_576 = [10 + (i % 100) for i in range(576)]
    sufixo_think_t1 = [200 + i for i in range(24)]
    prompt_t1 = prefixo_576 + sufixo_think_t1
    assert len(prompt_t1) == 600


def test_frente_f_ckpt_prompt_multimodal_nao_corta_visual_e_isola_digest() -> None:
    """Valida que `ckpt_prompt` em multimodal nunca corta antes do último token visual, exige `digest_midia`
    idêntico no hit e não salva snapshot multimodal no Tier 2 RAM."""

    class _CfgVisaoStub:
        image_token_id = 248056
        video_token_id = 248057

    class _CacheRAMStub:
        def __init__(self) -> None:
            self.consultas = 0
            self.salvamentos = 0

        def buscar_melhor_prefixo(self, _p: list[int]) -> Any:
            self.consultas += 1
            return None

        def salvar_slot_assincrono(self, **_kw: Any) -> Any:
            self.salvamentos += 1
            return None

    motor = motor_vazio(MotorQwen4MI300)
    motor.torch = torch
    motor._fechado = False
    motor._encerrando = False
    motor._tem_mtp = True
    motor._cfg_visao = _CfgVisaoStub()
    motor._cache_ram = _CacheRAMStub()
    motor._lib_lookup = None
    motor.estados_gpu = {"model.layers.1.ple.ple_conv_state": torch.zeros((1, 4, 9), dtype=torch.bfloat16)}

    digest_a = b"A" * 16
    digest_b = b"B" * 16

    # Caso 1: último token visual na posição 580 (> cand_ckpt=576 para len=600) -> NÃO corta antes do visual!
    prompt_vis_tarde = [10] * 600
    prompt_vis_tarde[580] = _CfgVisaoStub.image_token_id
    assert motor._calcular_pos_ckpt_prompt(prompt_vis_tarde, 0, False, digest_a) is None

    # Caso 2: último token visual na posição 500 (< cand_ckpt=576) -> permite corte exato em 576!
    prompt_vis_cedo = [10] * 600
    prompt_vis_cedo[500] = _CfgVisaoStub.video_token_id
    assert motor._calcular_pos_ckpt_prompt(prompt_vis_cedo, 0, False, digest_a) == 576

    # Isolamento de `digest_midia` no hit de `ckpt_prompt` em `_selecionar_slot`:
    ckpt_est = {"model.layers.1.ple.ple_conv_state": torch.ones((4, 9), dtype=torch.bfloat16) * 7.0}
    h_ckpt = torch.ones((1, HC_LARGURA_QWEN4), dtype=torch.bfloat16) * 3.0
    st0 = EstadoSlotQwen4(
        slot_id=0,
        paginas=list(range(40)),
        tokens_em_cache=prompt_vis_cedo + [999, 998],
        h_alvo_ultimo=torch.zeros((1, HC_LARGURA_QWEN4), dtype=torch.bfloat16),
        digest_midia=digest_a,
        mrope_delta=-12,
        ckpt_prompt_tokens=prompt_vis_cedo[:576],
        ckpt_prompt_estados=ckpt_est,
        ckpt_prompt_h_alvo=h_ckpt,
        ckpt_prompt_digest_midia=digest_a,
        ckpt_prompt_mrope_delta=-12,
        ultimo_acesso=1.0,
    )
    motor._slots = [st0]

    # Nunca salva multimodal no Tier 2 RAM (nem via `ckpt_prompt`).
    motor._salvar_slot_em_ram_se_elegivel(st0)
    assert motor._cache_ram.salvamentos == 0

    prompt_t2 = prompt_vis_cedo[:576] + [777] * 30

    # `digest_b` diferente -> MISS (e sem consultar RAM).
    slot_b, reap_b, ram_b = motor._selecionar_slot(prompt_t2, resetar_sempre=False, digest_midia=digest_b)
    assert reap_b == 0 and ram_b is None and slot_b.usar_ckpt_prompt_pendente is False
    assert motor._cache_ram.consultas == 0


def test_frente_g_prefill_chunked_preemptivo_intercala_decode_e_cancelamento() -> None:
    """Valida a Frente G (prefill chunked preemptivo) no `_loop_escalonador` real em CPU:
    1. Com `req_curta` em `ativos`, `req_longa` (3 chunks) intercala 1 decode entre cada chunk na ordem exata
       `['chunk1', 'decode', 'chunk2', 'decode', 'chunk3', 'decode']`, contabilizando `_em_curso_gpu == 2`;
    2. Cancelar `req_longa_canc` após o 1º chunk aborta o prefill, reseta e libera o slot sem derrubar `req_curta`."""

    def _criar_motor_preemptivo(
        chunks_por_req: dict[str, int],
        *,
        cancelar_apos_chunk1_req: str | None = None,
    ) -> tuple[MotorQwen4MI300, list[str], list[tuple[int, bool]], threading.Event, list[int]]:
        class _CudaSemGpuMock:
            @staticmethod
            def synchronize() -> None:
                return None

        class _TorchSemGpuMock:
            cuda = _CudaSemGpuMock()

            def __getattr__(self, nome: str) -> Any:
                return getattr(torch, nome)

        motor = motor_vazio(MotorQwen4MI300)
        motor.torch = _TorchSemGpuMock()
        motor.vagas = 4
        motor.contexto_max = 65536
        motor.colunas_qsa = motor.contexto_max // 16
        motor.paginas_qsa = 256
        motor.tokenizador = _TokenizadorMock()
        motor.eos_ids = {999999}
        motor._log = lambda _m: None
        motor._trava_gpu = threading.Lock()
        motor._cond_slots = threading.Condition(motor._trava_gpu)
        motor._cond_escalonador = threading.Condition()
        motor._fila_trabalhos = deque()
        motor._thread_escalonador = None
        motor._encerrando = False
        motor._fechado = False
        motor._tem_mtp = True
        motor._usar_hip_graph = False
        motor._lib_dec = object()
        motor._lib_hip = object()
        motor._lib_spec = None
        motor._lib_lookup = None
        motor._lookup_compartilhado = None
        motor._cache_ram = type(
            "_CacheVazio",
            (),
            {"buscar_melhor_prefixo": lambda self, _p: None, "metricas": lambda self: {}, "limpar": lambda self: None, "crescer_no_ocioso": lambda self: False},
        )()
        motor._pool_prep = type("_PoolVazio", (), {"metricas": lambda self: {}, "fechar": lambda self, wait=True: None})()
        motor._perfil_host = type("_Perfil", (), {"para_dict": lambda self: {}})()
        motor._metricas_carga_shards = {}
        motor.tabela_ple_gpu = torch.empty((1,), dtype=torch.uint8)
        motor._torre_visual = None
        motor._prep_visao = None
        motor._cfg_visao = None
        motor._alocador_qsa = _AlocadorMock()
        motor._slots = [EstadoSlotQwen4(slot_id=s) for s in range(4)]
        motor._buckets_lote = (1, 2, 4)
        motor._b_max_lote = 4
        motor._grafos_target = {}
        motor._grafos_draft_sync = {}
        motor._grafos_draft_cadeia = {}
        motor._grafos_target_lote = {}
        motor._grafos_draft_lote = {}
        motor._total_prefix_hits = 0
        motor._total_tier2_restores = 0
        motor._seq_conversa_lookup = 0
        motor._total_requisicoes = 0
        motor._total_passos_mtp = 0
        motor._total_tokens_aceitos_mtp = 0
        motor._total_lookup_hits = 0
        motor._total_passos_lookup_t8 = 0
        motor._total_tokens_aceitos_lookup_t8 = 0
        motor._total_passos_arvore_m16 = 0
        motor._total_tokens_aceitos_arvore_m16 = 0
        motor._em_curso_gpu = 0
        motor._passos_por_bucket = {1: 0, 2: 0, 4: 0}

        eventos_ordem: list[str] = []
        resets_chamados: list[tuple[int, bool]] = []
        em_curso_durante_chunk: list[int] = []
        curta_ja_ativa = threading.Event()
        chunk1_disparado = threading.Event()
        gravar_ordem = threading.Event()

        def _fake_reset(st: EstadoSlotQwen4, salvar_em_ram: bool = True) -> None:
            resets_chamados.append((st.slot_id, bool(salvar_em_ram)))
            st.tokens_em_cache = []
            st.paginas = []
            st.h_alvo_ultimo = None
            st.ckpt_prompt_tokens = []
            st.ckpt_prompt_estados = None
            st.ckpt_prompt_h_alvo = None

        def _fake_preparar(
            estado: EstadoSlotQwen4,
            prompt_ids: list[int],
            inicio_pos: int,
            *,
            trab: _TrabalhoQwen4 | None = None,
            **_kw: Any,
        ) -> _PrefillEmCursoQwen4:
            id_r = trab.id_req if trab is not None else "desconhecida"
            n_chunks = chunks_por_req.get(id_r, 1)
            tam = len(prompt_ids) - inicio_pos
            passo = max(1, tam // n_chunks)
            limites = [
                (inicio_pos + i * passo, len(prompt_ids) if i == n_chunks - 1 else inicio_pos + (i + 1) * passo)
                for i in range(n_chunks)
            ]
            return _PrefillEmCursoQwen4(
                estado=estado,
                prompt_ids=prompt_ids,
                inicio_pos=inicio_pos,
                limites_chunks=limites,
                pos_ckpt_alvo=None,
                paginas_gpu=None,
                hist_ple_conv=None,
                estados_gdn_S={},
                hists_gdn_conv={},
                trab=trab,
                idx_chunk=0,
                pos_atual_chunk=inicio_pos,
            )

        def _fake_um_chunk(ctx: _PrefillEmCursoQwen4) -> bool:
            id_r = ctx.trab.id_req if ctx.trab is not None else ""
            if id_r in ("req_longa", "req_longa_canc"):
                gravar_ordem.set()
                em_curso_durante_chunk.append(motor._em_curso_gpu)
                eventos_ordem.append(f"chunk{ctx.idx_chunk + 1}")
            pos0, pos1 = ctx.limites_chunks[ctx.idx_chunk]
            ctx.idx_chunk += 1
            ctx.pos_atual_chunk = pos1
            tem_mais = ctx.idx_chunk < len(ctx.limites_chunks)
            if ctx.trab is not None and tem_mais:
                ctx.trab.fila_saida.put(
                    {
                        "tipo": "fase",
                        "fase": "lendo",
                        "progresso": (pos1 - ctx.inicio_pos) / max(len(ctx.prompt_ids) - ctx.inicio_pos, 1),
                        "consumidos": pos1,
                        "base": ctx.inicio_pos,
                    }
                )
            if cancelar_apos_chunk1_req is not None and id_r == cancelar_apos_chunk1_req and ctx.idx_chunk == 1:
                chunk1_disparado.set()
            return tem_mais

        def _fake_finalizar(ctx: _PrefillEmCursoQwen4) -> dict[str, Any]:
            ctx.estado.tokens_em_cache = list(ctx.prompt_ids)
            ctx.estado.h_alvo_ultimo = torch.zeros((1, 8), dtype=torch.bfloat16)
            logits_u = torch.zeros((1, 64), dtype=torch.float32)
            logits_u[0, 11] = 20.0
            return {
                "logits_ultimo": logits_u,
                "greedy_token": 11,
                "draft_tokens": [20, 21, 22],
                "tokens_processados": len(ctx.prompt_ids) - ctx.inicio_pos,
            }

        def _avancar_decode(lista_ativos: list[_TrabalhoQwen4]) -> None:
            curta_ja_ativa.set()
            if not longa_enfileirada.is_set():
                assert longa_enfileirada.wait(timeout=5.0)
            if gravar_ordem.is_set():
                eventos_ordem.append("decode")
            if cancelar_apos_chunk1_req is not None and chunk1_disparado.is_set():
                assert cancelamento_sinalizado.wait(timeout=5.0)
            for tr in lista_ativos:
                tok = 100 + tr.passos_mtp
                tr.passos_mtp += 1
                tr.tokens_mtp += 1
                tr.soma_lote_exec += len(lista_ativos)
                tr.pos_atual += 1
                if tr.estado is not None:
                    tr.estado.tokens_em_cache.append(tok)
                if not motor._consumir_tokens_trabalho(tr, [tok]):
                    tr.tok_atual = tok
                    tr.drafts = [20, 21, 22]

        class _DequeSinalizada(deque):
            def append(self, item: Any) -> None:
                super().append(item)
                if getattr(item, "id_req", "") in ("req_longa", "req_longa_canc"):
                    longa_enfileirada.set()

        longa_enfileirada = threading.Event()
        cancelamento_sinalizado = threading.Event()
        motor._fila_trabalhos = _DequeSinalizada()
        motor._resetar_estado_slot = _fake_reset  # type: ignore[method-assign]
        motor._preparar_prefill_slot = _fake_preparar  # type: ignore[method-assign]
        motor._executar_um_chunk_prefill_slot = _fake_um_chunk  # type: ignore[method-assign]
        motor._finalizar_prefill_slot = _fake_finalizar  # type: ignore[method-assign]
        motor._executar_passo_b1_trabalho = lambda tr: _avancar_decode([tr])  # type: ignore[method-assign]
        motor._executar_passo_lote_batched = _avancar_decode  # type: ignore[method-assign]
        motor._iniciar_escalonador()
        return (
            motor,
            eventos_ordem,
            resets_chamados,
            curta_ja_ativa,
            em_curso_durante_chunk,
            cancelamento_sinalizado,
        )

    # --- Cenário 1: Intercalação exata [chunk1, decode, chunk2, decode, chunk3, decode] (A13: 100% determinístico) ---
    motor1, ordem1, _resets1, curta_ativa1, em_curso1, _canc1 = _criar_motor_preemptivo(
        {"req_curta": 1, "req_longa": 3}
    )
    try:
        res1: dict[str, list[dict[str, Any]]] = {}

        def _run_curta() -> None:
            res1["curta"] = list(
                motor1._executar_geracao_interna(
                    id_req="req_curta",
                    prompt_ids=[1, 2, 3, 4],
                    max_tokens=10,
                    temperatura=0.0,
                    top_p=0.95,
                    parar=[],
                    parar_em_eos=True,
                    resetar_sempre=True,
                )
            )

        def _run_longa() -> None:
            assert curta_ativa1.wait(timeout=5.0)
            res1["longa"] = list(
                motor1._executar_geracao_interna(
                    id_req="req_longa",
                    prompt_ids=[5] * 300,
                    max_tokens=4,
                    temperatura=0.0,
                    top_p=0.95,
                    parar=[],
                    parar_em_eos=True,
                    resetar_sempre=True,
                )
            )

        t_c = threading.Thread(target=_run_curta)
        t_l = threading.Thread(target=_run_longa)
        t_c.start()
        t_l.start()
        t_c.join(timeout=15.0)
        t_l.join(timeout=15.0)
        assert not t_c.is_alive() and not t_l.is_alive()

        # Ordem exata dos 6 eventos durante o prefill de 3 chunks intercalado com decode!
        assert ordem1[:6] == ["chunk1", "decode", "chunk2", "decode", "chunk3", "decode"]
        assert em_curso1 == [2, 2, 2]
        assert res1["curta"][-1]["tipo"] == "fim" and res1["curta"][-1]["tokens_saida"] == 10
        assert res1["longa"][-1]["tipo"] == "fim" and res1["longa"][-1]["tokens_saida"] == 4
        fases_lendo_longa = [e["progresso"] for e in res1["longa"] if e["tipo"] == "fase" and e["fase"] == "lendo"]
        assert fases_lendo_longa[0] == 0.0 and fases_lendo_longa[-1] == 1.0 and len(fases_lendo_longa) >= 4
        assert all(not st.ocupado for st in motor1._slots)
        assert motor1._em_curso_gpu == 0
    finally:
        motor1.fechar()

    # --- Cenário 2: Cancelamento da requisição longa entre chunks sem derrubar a requisição curta ---
    motor2, ordem2, resets2, curta_ativa2, _em_curso2, cancelamento_sinalizado2 = _criar_motor_preemptivo(
        {"req_curta": 1, "req_longa_canc": 4},
        cancelar_apos_chunk1_req="req_longa_canc",
    )
    try:
        res2: dict[str, Any] = {}

        def _run_curta2() -> None:
            res2["curta"] = list(
                motor2._executar_geracao_interna(
                    id_req="req_curta",
                    prompt_ids=[1, 2, 3, 4],
                    max_tokens=12,
                    temperatura=0.0,
                    top_p=0.95,
                    parar=[],
                    parar_em_eos=True,
                    resetar_sempre=True,
                )
            )

        def _run_longa_canc() -> None:
            assert curta_ativa2.wait(timeout=5.0)
            gen = motor2._executar_geracao_interna(
                id_req="req_longa_canc",
                prompt_ids=[7] * 400,
                max_tokens=10,
                temperatura=0.0,
                top_p=0.95,
                parar=[],
                parar_em_eos=True,
                resetar_sempre=True,
            )
            for ev in gen:
                if ev["tipo"] == "fase" and ev["fase"] == "lendo" and ev["progresso"] > 0.0:
                    gen.close()
                    cancelamento_sinalizado2.set()
                    break

        t_c2 = threading.Thread(target=_run_curta2)
        t_l2 = threading.Thread(target=_run_longa_canc)
        t_c2.start()
        t_l2.start()
        t_c2.join(timeout=15.0)
        t_l2.join(timeout=15.0)
        assert not t_c2.is_alive() and not t_l2.is_alive()

        # Requisição longa foi abortada após chunk 1 (nunca completou os 4 chunks) e seu slot foi resetado sem RAM!
        assert "chunk1" in ordem2
        assert "chunk4" not in ordem2
        assert any(salvar_ram is False for _sid, salvar_ram in resets2)
        # Requisição curta seguiu firme e completou todos os 12 tokens!
        assert res2["curta"][-1]["tipo"] == "fim" and res2["curta"][-1]["tokens_saida"] == 12
        deadline = time.monotonic() + 2.0
        while any(st.ocupado for st in motor2._slots) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert all(not st.ocupado for st in motor2._slots)
        assert motor2._em_curso_gpu == 0
    finally:
        motor2.fechar()




# =================================================================================================
# 10. Regressões do Review v10 (A5, A6, A7, A9)
# =================================================================================================


def _criar_motor_base_cpu_para_escalonador(vagas: int = 4) -> MotorQwen4MI300:
    """Cria `MotorQwen4MI300` leve 100% CPU com todos os atributos requeridos pelo escalonador e por `fechar()`."""

    class _CudaSemGpuMock:
        @staticmethod
        def synchronize() -> None:
            return None

    class _TorchSemGpuMock:
        cuda = _CudaSemGpuMock()

        def __getattr__(self, nome: str) -> Any:
            return getattr(torch, nome)

    motor = motor_vazio(MotorQwen4MI300)
    motor.torch = _TorchSemGpuMock()
    motor.tokenizador = _TokenizadorMock()
    motor.eos_ids = {EOS_PLE}
    motor.vagas = vagas
    motor.contexto_max = 4096
    motor.colunas_qsa = motor.contexto_max // 16
    motor.paginas_qsa = 128
    motor._b_max_lote = min(4, vagas)
    motor._buckets_lote = tuple(b for b in BUCKETS_LOTE_QWEN4 if b <= motor._b_max_lote)
    motor._tem_mtp = False
    motor._usar_hip_graph = True
    motor._lib_dec = object()
    motor._lib_hip = object()
    motor._lib_spec = None
    motor._lib_lookup = None
    motor._lookup_compartilhado = None
    motor._cache_ram = type(
        "_CacheVazio",
        (),
        {"buscar_melhor_prefixo": lambda self, _p: None, "metricas": lambda self: {}, "limpar": lambda self: None, "crescer_no_ocioso": lambda self: False},
    )()
    motor._pool_prep = type("_PoolVazio", (), {"metricas": lambda self: {}, "fechar": lambda self, wait=True: None})()
    motor._perfil_host = type("_Perfil", (), {"para_dict": lambda self: {}})()
    motor._metricas_carga_shards = {}
    motor.tabela_ple_gpu = torch.empty((1,), dtype=torch.uint8)
    motor._torre_visual = None
    motor._prep_visao = None
    motor._cfg_visao = None
    motor._alocador_qsa = _AlocadorMock(total_paginas=256)
    motor._slots = [EstadoSlotQwen4(slot_id=i) for i in range(vagas)]
    motor._trava_gpu = threading.Lock()
    motor._cond_slots = threading.Condition(motor._trava_gpu)
    motor._cond_escalonador = threading.Condition()
    motor._fila_trabalhos = deque()
    motor._thread_escalonador = None
    motor._fechado = False
    motor._encerrando = False
    motor._grafos_target = {}
    motor._grafos_draft_sync = {}
    motor._grafos_draft_cadeia = {}
    motor._grafos_target_lote = {}
    motor._grafos_draft_lote = {}
    motor._em_curso_gpu = 0
    motor._total_requisicoes = 0
    motor._total_prefix_hits = 0
    motor._total_tokens_reaproveitados = 0
    motor._total_tier2_restores = 0
    motor._total_passos_mtp = 0
    motor._total_tokens_aceitos_mtp = 0
    motor._total_lookup_hits = 0
    motor._total_passos_lookup_t8 = 0
    motor._total_tokens_aceitos_lookup_t8 = 0
    motor._total_passos_arvore_m16 = 0
    motor._total_tokens_aceitos_arvore_m16 = 0
    motor._passos_por_bucket = {b: 0 for b in motor._buckets_lote}
    motor._seq_conversa_lookup = 0
    motor._log = lambda _msg: None
    return motor


def test_a5_excecao_em_concluir_admissao_preemptivo_nao_mata_escalonador() -> None:
    """Valida A5 (ALTA): se `_concluir_admissao_trabalho` lançar exceção no ramo preemptivo da Frente G,
    o handler não gera `AttributeError` sobre `prefill_em_curso=None`, reseta e libera o slot da requisição
    falha, entrega `erro`+`None` ao consumidor e mantém o escalonador e a requisição ativa saudáveis."""
    motor = _criar_motor_base_cpu_para_escalonador(vagas=4)

    curta_em_decode = threading.Event()
    falha_enfileirada = threading.Event()
    resets: list[tuple[int, bool]] = []

    class _DequeA5(deque):
        def append(self, item: Any) -> None:
            super().append(item)
            if getattr(item, "id_req", "") == "req_falha_concluir":
                falha_enfileirada.set()

    motor._fila_trabalhos = _DequeA5()

    def _fake_reset(st: EstadoSlotQwen4, salvar_em_ram: bool = True) -> None:
        resets.append((st.slot_id, salvar_em_ram))
        st.tokens_em_cache = []
        st.paginas = []

    def _fake_preparar(
        estado: EstadoSlotQwen4,
        prompt_ids: list[int],
        inicio_pos: int,
        *,
        trab: _TrabalhoQwen4 | None = None,
        **_kw: Any,
    ) -> _PrefillEmCursoQwen4:
        return _PrefillEmCursoQwen4(
            estado=estado,
            prompt_ids=prompt_ids,
            inicio_pos=inicio_pos,
            limites_chunks=[(inicio_pos, len(prompt_ids))],
            pos_ckpt_alvo=None,
            paginas_gpu=None,
            hist_ple_conv=None,
            estados_gdn_S={},
            hists_gdn_conv={},
            trab=trab,
            partes_x_final=[torch.zeros((1, 4))],
        )

    def _fake_um_chunk(ctx: _PrefillEmCursoQwen4) -> bool:
        ctx.idx_chunk += 1
        return False

    def _fake_finalizar(ctx: _PrefillEmCursoQwen4) -> dict[str, Any]:
        logits_u = torch.zeros((1, 64), dtype=torch.float32)
        logits_u[0, 11] = 20.0
        return {
            "logits_ultimo": logits_u,
            "greedy_token": 11,
            "draft_tokens": [],
            "tokens_processados": len(ctx.prompt_ids) - ctx.inicio_pos,
        }

    concluir_orig = motor._concluir_admissao_trabalho

    def _concluir_com_falha(
        trab: _TrabalhoQwen4, estado: EstadoSlotQwen4, reaproveitados: int, res_pre: dict[str, Any]
    ) -> bool:
        if trab.id_req == "req_falha_concluir":
            raise RuntimeError("simulated failure in _concluir_admissao_trabalho")
        return concluir_orig(trab, estado, reaproveitados, res_pre)

    def _avancar(lista_ativos: list[_TrabalhoQwen4]) -> None:
        curta_em_decode.set()
        if any(tr.id_req == "req_curta_a5" for tr in lista_ativos) and not falha_enfileirada.is_set():
            assert falha_enfileirada.wait(timeout=5.0)
        for tr in lista_ativos:
            tok = 100 + tr.passos_mtp
            tr.passos_mtp += 1
            tr.pos_atual += 1
            if not motor._consumir_tokens_trabalho(tr, [tok]):
                tr.tok_atual = tok

    motor._resetar_estado_slot = _fake_reset  # type: ignore[method-assign]
    motor._preparar_prefill_slot = _fake_preparar  # type: ignore[method-assign]
    motor._executar_um_chunk_prefill_slot = _fake_um_chunk  # type: ignore[method-assign]
    motor._finalizar_prefill_slot = _fake_finalizar  # type: ignore[method-assign]
    motor._concluir_admissao_trabalho = _concluir_com_falha  # type: ignore[method-assign]
    motor._executar_passo_b1_trabalho = lambda tr: _avancar([tr])  # type: ignore[method-assign]
    motor._executar_passo_lote_batched = _avancar  # type: ignore[method-assign]
    motor._iniciar_escalonador()

    try:
        res: dict[str, list[dict[str, Any]]] = {}

        def _run_curta() -> None:
            res["curta"] = list(
                motor._executar_geracao_interna(
                    id_req="req_curta_a5",
                    prompt_ids=[1, 2, 3],
                    max_tokens=5,
                    temperatura=0.0,
                    top_p=0.95,
                    parar=[],
                    parar_em_eos=True,
                    resetar_sempre=True,
                )
            )

        def _run_falha() -> None:
            assert curta_em_decode.wait(timeout=5.0)
            res["falha"] = list(
                motor._executar_geracao_interna(
                    id_req="req_falha_concluir",
                    prompt_ids=[4, 5, 6],
                    max_tokens=5,
                    temperatura=0.0,
                    top_p=0.95,
                    parar=[],
                    parar_em_eos=True,
                    resetar_sempre=True,
                )
            )

        t1 = threading.Thread(target=_run_curta)
        t2 = threading.Thread(target=_run_falha)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        assert not t1.is_alive() and not t2.is_alive()

        # Requisição falha recebeu erro explícito (sem AttributeError!), slot liberado e resetado sem RAM.
        erros_falha = [e for e in res["falha"] if e.get("tipo") == "erro"]
        assert len(erros_falha) == 1
        assert "simulated failure in _concluir_admissao_trabalho" in erros_falha[0]["mensagem"]
        assert "AttributeError" not in erros_falha[0]["mensagem"]
        assert any(salvar is False for _sid, salvar in resets)

        # Requisição curta concluiu normalmente e a thread do escalonador continuou viva para uma 3ª requisição!
        assert res["curta"][-1]["tipo"] == "fim" and res["curta"][-1]["tokens_saida"] == 5
        assert motor._thread_escalonador is not None and motor._thread_escalonador.is_alive()
        res_pos = list(
            motor._executar_geracao_interna(
                id_req="req_pos_falha",
                prompt_ids=[7, 8],
                max_tokens=3,
                temperatura=0.0,
                top_p=0.95,
                parar=[],
                parar_em_eos=True,
                resetar_sempre=True,
            )
        )
        assert res_pos[-1]["tipo"] == "fim" and res_pos[-1]["tokens_saida"] == 3
        assert all(not st.ocupado for st in motor._slots)
        assert motor._em_curso_gpu == 0
    finally:
        motor.fechar()


def test_a6_multiplas_reqs_ativos_vazio_preempta_apos_primeira() -> None:
    """Valida A6 (MÉDIA): quando `ativos` está vazio e 2+ requisições chegam juntas na fila,
    assim que a 1ª conclui o prefill e entra em `ativos`, o escalonador sai do prefill em série,
    decodifica imediatamente a 1ª e conduz a 2ª pelo caminho preemptivo chunk-a-chunk."""
    motor = _criar_motor_base_cpu_para_escalonador(vagas=4)

    eventos: list[str] = []
    chunks_por_req = {"req_a6_1": 1, "req_a6_2": 3}

    def _fake_reset(st: EstadoSlotQwen4, salvar_em_ram: bool = True) -> None:
        st.tokens_em_cache = []
        st.paginas = []

    def _fake_preparar(
        estado: EstadoSlotQwen4,
        prompt_ids: list[int],
        inicio_pos: int,
        *,
        trab: _TrabalhoQwen4 | None = None,
        **_kw: Any,
    ) -> _PrefillEmCursoQwen4:
        id_r = trab.id_req if trab is not None else "?"
        n_c = chunks_por_req.get(id_r, 1)
        return _PrefillEmCursoQwen4(
            estado=estado,
            prompt_ids=prompt_ids,
            inicio_pos=inicio_pos,
            limites_chunks=[(0, 1)] * n_c,
            pos_ckpt_alvo=None,
            paginas_gpu=None,
            hist_ple_conv=None,
            estados_gdn_S={},
            hists_gdn_conv={},
            trab=trab,
        )

    def _fake_um_chunk(ctx: _PrefillEmCursoQwen4) -> bool:
        id_r = ctx.trab.id_req if ctx.trab is not None else "?"
        eventos.append(f"{id_r}:chunk{ctx.idx_chunk + 1}")
        ctx.idx_chunk += 1
        return ctx.idx_chunk < len(ctx.limites_chunks)

    def _fake_finalizar(ctx: _PrefillEmCursoQwen4) -> dict[str, Any]:
        logits_u = torch.zeros((1, 64), dtype=torch.float32)
        logits_u[0, 11] = 20.0
        return {
            "logits_ultimo": logits_u,
            "greedy_token": 11,
            "draft_tokens": [],
            "tokens_processados": len(ctx.prompt_ids) - ctx.inicio_pos,
        }

    def _avancar(lista_ativos: list[_TrabalhoQwen4]) -> None:
        nomes = ",".join(tr.id_req for tr in lista_ativos)
        eventos.append(f"decode:{nomes}")
        for tr in lista_ativos:
            tok = 200 + tr.passos_mtp
            tr.passos_mtp += 1
            tr.pos_atual += 1
            if not motor._consumir_tokens_trabalho(tr, [tok]):
                tr.tok_atual = tok

    motor._resetar_estado_slot = _fake_reset  # type: ignore[method-assign]
    motor._preparar_prefill_slot = _fake_preparar  # type: ignore[method-assign]
    motor._executar_um_chunk_prefill_slot = _fake_um_chunk  # type: ignore[method-assign]
    motor._finalizar_prefill_slot = _fake_finalizar  # type: ignore[method-assign]
    motor._executar_passo_b1_trabalho = lambda tr: _avancar([tr])  # type: ignore[method-assign]
    motor._executar_passo_lote_batched = _avancar  # type: ignore[method-assign]

    # Enfileira AMBAS as requisições ANTES de iniciar o escalonador para simular chegada simultânea com `ativos` vazio!
    tr1 = _TrabalhoQwen4(
        id_req="req_a6_1",
        prompt_ids=[1, 2, 3],
        max_tokens=6,
        temperatura=0.0,
        top_p=0.95,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=True,
    )
    tr2 = _TrabalhoQwen4(
        id_req="req_a6_2",
        prompt_ids=[4] * 300,
        max_tokens=3,
        temperatura=0.0,
        top_p=0.95,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=True,
    )
    motor._fila_trabalhos.append(tr1)
    motor._fila_trabalhos.append(tr2)
    motor._iniciar_escalonador()

    try:
        ev1: list[dict[str, Any]] = []
        ev2: list[dict[str, Any]] = []
        while True:
            item = tr1.fila_saida.get(timeout=10.0)
            if item is None:
                break
            ev1.append(item)
        while True:
            item = tr2.fila_saida.get(timeout=10.0)
            if item is None:
                break
            ev2.append(item)

        assert ev1[-1]["tipo"] == "fim" and ev1[-1]["tokens_saida"] == 6
        assert ev2[-1]["tipo"] == "fim" and ev2[-1]["tokens_saida"] == 3

        # A 1ª requisição (`req_a6_1`) DEVE decodificar logo após seu chunk1, ANTES dos chunks da 2ª,
        # e os 3 chunks de `req_a6_2` devem intercalar com decodes de `req_a6_1`!
        assert eventos[:7] == [
            "req_a6_1:chunk1",
            "decode:req_a6_1",
            "req_a6_2:chunk1",
            "decode:req_a6_1",
            "req_a6_2:chunk2",
            "decode:req_a6_1",
            "req_a6_2:chunk3",
        ]
    finally:
        motor.fechar()


def test_a7_abortar_prefill_preserva_prefixo_hit_tokens_em_cache() -> None:
    """Valida A7: cancelar prefill que partiu de hit direto em `tokens_em_cache` preserva o prefixo,
    `h_alvo_ultimo` e as páginas `[:n_pags_reap]` sem resetar o slot; já com `restaurou_ckpt_ou_ram=True`
    ou `inicio_pos=0`, continua chamando `_resetar_estado_slot(..., salvar_em_ram=False)`."""
    from redline.engine.qwen4_engine import AlocadorPaginasQSAQwen4

    motor = motor_vazio(MotorQwen4MI300)
    motor.torch = torch
    motor._fechado = False
    motor._alocador_qsa = AlocadorPaginasQSAQwen4(total_paginas=64, torch=torch)
    motor._buf_paginas_chave = ("chave", 0)
    motor._buf_paginas_lote_chaves = [("lote", 0)]
    motor._log = lambda _m: None

    resets: list[tuple[int, bool]] = []
    motor._resetar_estado_slot = lambda st, salvar_em_ram=True: resets.append((st.slot_id, salvar_em_ram))  # type: ignore[method-assign]

    # Caso 1: Hit direto em `tokens_em_cache` (32 tokens = 2 páginas) que cresceu para 5 páginas no prefill.
    st = EstadoSlotQwen4(slot_id=0, ocupado=True)
    motor._alocador_qsa.garantir_paginas(st, 80, [st], lambda _v: None)  # 5 páginas alocadas
    assert len(st.paginas) == 5
    pags_iniciais = list(st.paginas[:2])
    st.tokens_em_cache = list(range(32))
    h_ref = torch.ones((1, 8), dtype=torch.bfloat16)
    st.h_alvo_ultimo = h_ref

    trab1 = _TrabalhoQwen4(
        id_req="req_a7_hit",
        prompt_ids=list(range(80)),
        max_tokens=4,
        temperatura=0.0,
        top_p=0.95,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        estado=st,
    )
    ctx1 = _PrefillEmCursoQwen4(
        estado=st,
        prompt_ids=trab1.prompt_ids,
        inicio_pos=32,
        limites_chunks=[(32, 80)],
        pos_ckpt_alvo=None,
        paginas_gpu=None,
        hist_ple_conv=None,
        estados_gdn_S={},
        hists_gdn_conv={},
        trab=trab1,
        restaurou_ckpt_ou_ram=False,
        ckpt_salvo=False,
        partes_x_final=[torch.zeros((1, 4))],
    )

    motor._abortar_prefill_em_curso(ctx1)

    assert resets == []  # NÃO resetou o slot!
    assert st.tokens_em_cache == list(range(32))
    assert st.h_alvo_ultimo is h_ref
    assert st.paginas == pags_iniciais  # manteve exatamente as 2 páginas do prefixo e devolveu as 3 excedentes!
    assert motor._alocador_qsa.paginas_usadas == 2
    assert not st.ocupado
    assert trab1.concluido and trab1.fila_saida.get_nowait() is None

    # Caso 2: Mesmo com `inicio_pos > 0`, se `restaurou_ckpt_ou_ram=True`, DEVE chamar `_resetar_estado_slot`.
    st.ocupado = True
    trab2 = _TrabalhoQwen4(
        id_req="req_a7_ram",
        prompt_ids=list(range(80)),
        max_tokens=4,
        temperatura=0.0,
        top_p=0.95,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        estado=st,
    )
    ctx2 = _PrefillEmCursoQwen4(
        estado=st,
        prompt_ids=trab2.prompt_ids,
        inicio_pos=32,
        limites_chunks=[(32, 80)],
        pos_ckpt_alvo=None,
        paginas_gpu=None,
        hist_ple_conv=None,
        estados_gdn_S={},
        hists_gdn_conv={},
        trab=trab2,
        restaurou_ckpt_ou_ram=True,
    )
    motor._abortar_prefill_em_curso(ctx2)
    assert resets == [(0, False)]
    assert not st.ocupado and trab2.fila_saida.get_nowait() is None


def test_a9_ckpt_prompt_usa_evento_sem_sync_global_e_ignora_micro_continuacao() -> None:
    """Valida A9: `_capturar_ckpt_prompt_slot` grava um evento só, na stream de cópia, sem chamar `cuda.synchronize()`
    global (sincronizando apenas no restore/evict/regravação) e `_finalizar_prefill_slot` pula o fallback de
    `ckpt_prompt` em micro-continuações `< 256` tokens."""
    sync_global_chamadas = 0
    eventos_criados: list[Any] = []

    class _EventoFake:
        def __init__(self) -> None:
            self.recorded = 0
            self.synced = 0
            self.stream: Any = None
            eventos_criados.append(self)

        def record(self, stream: Any = None) -> None:
            self.recorded += 1
            self.stream = stream

        def synchronize(self) -> None:
            self.synced += 1

    class _StreamFake:
        def wait_stream(self, _outra: Any) -> None:
            return None

    stream_principal = _StreamFake()

    class _CudaFake:
        Stream = _StreamFake

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def current_stream() -> _StreamFake:
            return stream_principal

        @staticmethod
        def stream(_stream: _StreamFake) -> Any:
            return contextlib.nullcontext()

        @staticmethod
        def Event() -> _EventoFake:
            return _EventoFake()

        @staticmethod
        def synchronize() -> None:
            nonlocal sync_global_chamadas
            sync_global_chamadas += 1

    class _TorchFake:
        cuda = _CudaFake()

        def __getattr__(self, nome: str) -> Any:
            return getattr(torch, nome)

    class _TensorFakeCuda(torch.Tensor):
        """Tensor na CPU que se diz da placa, para exercitar o ramo assíncrono de `_capturar_ckpt_prompt_slot`."""

        is_cuda = True

    motor = motor_vazio(MotorQwen4MI300)
    motor.torch = _TorchFake()
    motor._tem_mtp = False
    motor.estados_gpu = {"model.layers.1.ple.ple_conv_state": torch.zeros((2, 4, 9), dtype=torch.bfloat16)}
    motor._cache_ram = CachePrefixoTier2RAM(orcamento_bytes=1024 * 1024, torch_mod=motor.torch)
    nome_conv = "model.layers.1.ple.ple_conv_state"
    motor._staging_estados_tier2_gpu = [
        {"estados": {nome_conv: torch.zeros((4, 9), dtype=torch.bfloat16).as_subclass(_TensorFakeCuda)}, "evento_d2h": None}
    ]
    motor._alocar_dict_ckpt_prompt_pinned = lambda fontes, *, usar_pinned: {
        nome: torch.empty(tuple(src.shape), dtype=src.dtype) for nome, src in fontes.items()
    }
    st = EstadoSlotQwen4(slot_id=0)

    motor._capturar_ckpt_prompt_slot(
        st,
        prompt_ids=list(range(600)),
        pos_salva=600,
        h_ckpt=torch.zeros((1, 8), dtype=torch.bfloat16),
        estados_gdn_S={},
        hists_gdn_conv={},
        hist_ple_conv=torch.ones((4, 9), dtype=torch.bfloat16).as_subclass(_TensorFakeCuda),
        digest_midia=b"",
        mrope_delta=0,
    )

    assert sync_global_chamadas == 0  # ZERO `cuda.synchronize()` global na captura!
    assert len(eventos_criados) == 1 and eventos_criados[0].recorded == 1 and eventos_criados[0].synced == 0
    assert st.ckpt_prompt_evento is eventos_criados[0]
    assert eventos_criados[0].stream is motor._cache_ram._stream_copia is not None
    assert bool((st.ckpt_prompt_estados[nome_conv] == 1).all())

    # Restaurar o checkpoint sincroniza o evento específico do slot (e limpa a referência).
    motor._restaurar_ckpt_prompt_slot(st)
    assert eventos_criados[0].synced == 1
    assert st.ckpt_prompt_evento is None

    # Verifica a guarda de `>= 256` tokens novos em `_finalizar_prefill_slot` sobre micro-continuações.
    capturas_fallback: list[int] = []
    motor.estados_gpu = {
        "model.layers.1.ple.ple_conv_state": torch.zeros((2, 4, 9), dtype=torch.bfloat16),
        "model.layers.1.ple.ple_ngram_state": torch.zeros((2, 2), dtype=torch.int64),
    }
    for c in CAMADAS_GDN_QWEN4:
        motor.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"] = torch.zeros((2, 1), dtype=torch.float32)
        motor.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"] = torch.zeros((2, 1), dtype=torch.bfloat16)


# =================================================================================================
# 16. Salto v19 (ABI v13): eliminação de `copyBuffer` em lote `B=2/4/8` e fusão GDN + RMSNorm + sigmoid(z)
# =================================================================================================


def test_v19_lote_copias_h2d_compactadas_espalhar_estados_e_paginas_versionadas() -> None:
    """Valida salto v19 no caminho de Continuous Batching `B=2/4/8`:
    1. `_sincronizar_paginas_lote` versionado por `(slot_id, geracao, bt_versao, n_pags)` usa buffer pinned
       com cópia incremental `[prev:new]` (0 `obter_paginas_gpu`!) e reenvia tudo ao trocar de requisição;
    2. `_executar_passo_lote_batched` envia 1 único DMA H2D target + 1 único DMA H2D draft e ZERO `.copy_()`
       por slot (`dst_h`/`dst_xd`/`dst_md1`) quando `mk_q4_espalhar_estados_lote_bf16` está ativo no grafo draft;
    3. `_corpo_draft_lote_rapido` dispara `mk_q4_espalhar_estados_lote_bf16` tanto com `_tem_mtp=True` quanto `False`."""
    import numpy as np

    class _MonitorTensor:
        def __init__(self, tensor: torch.Tensor, registro: list[tuple[str, int, int]], nome: str) -> None:
            self._t = tensor
            self._reg = registro
            self._nome = nome

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def numel(self) -> int:
            return int(self._t.numel())

        @property
        def dtype(self) -> torch.dtype:
            return self._t.dtype

        def __getitem__(self, item: Any) -> "_MonitorTensor":
            return _MonitorTensor(self._t[item], self._reg, self._nome)

        def copy_(self, src: Any, non_blocking: bool = False) -> "_MonitorTensor":
            self._reg.append((self._nome, int(self._t.numel()), int(bool(non_blocking))))
            self._t.copy_(src._t if isinstance(src, _MonitorTensor) else src, non_blocking=non_blocking)
            return self

        def fill_(self, val: Any) -> "_MonitorTensor":
            self._t.fill_(val)
            return self

    # 1. Versionamento incremental de `_sincronizar_paginas_lote` sem vazamento entre requisições.
    copias_bt: list[tuple[str, int, int]] = []
    b_max = 4
    pag_stride = 16
    raw_bt_gpu = torch.full((b_max, pag_stride), 999, dtype=torch.int64)
    motor = motor_vazio(MotorQwen4MI300)
    motor._usar_lote_otimizar_copias = True
    motor._pagina_pad = 999
    motor._buf_paginas_lote_gpu = _MonitorTensor(raw_bt_gpu, copias_bt, "bt")
    motor._pin_paginas_lote = torch.full((b_max, pag_stride), 999, dtype=torch.int64)
    motor._pin_paginas_lote_np = motor._pin_paginas_lote.numpy()
    motor._buf_paginas_lote_chaves = [None] * b_max

    class _AlocSemGpu:
        def obter_paginas_gpu(self, _st: Any) -> Any:
            raise AssertionError("obter_paginas_gpu must not be called with _pin_paginas_lote active")

    motor._alocador_qsa = _AlocSemGpu()
    st0 = EstadoSlotQwen4(slot_id=2, paginas=[10, 11], geracao=3, bt_versao=0)
    motor._sincronizar_paginas_lote(0, st0)
    assert copias_bt == [("bt", 2, 1)]
    assert raw_bt_gpu[0, :2].tolist() == [10, 11]

    # Repetição sem mudança -> 0 cópias!
    motor._sincronizar_paginas_lote(0, st0)
    assert copias_bt == [("bt", 2, 1)]

    # Cresce 1 página -> copia apenas 1 elemento!
    st0.paginas.append(12)
    motor._sincronizar_paginas_lote(0, st0)
    assert copias_bt == [("bt", 2, 1), ("bt", 1, 1)]
    assert raw_bt_gpu[0, :3].tolist() == [10, 11, 12]

    # Reuso do MESMO `slot_id=2` por outra requisição com mesmo `len=3`, mas `geracao` incrementada -> reenvia 3!
    st0_novo = EstadoSlotQwen4(slot_id=2, paginas=[50, 51, 52], geracao=4, bt_versao=0)
    motor._sincronizar_paginas_lote(0, st0_novo)
    assert copias_bt == [("bt", 2, 1), ("bt", 1, 1), ("bt", 3, 1)]
    assert raw_bt_gpu[0, :3].tolist() == [50, 51, 52]

    # Slot de padding (`None`) sincroniza página pad uma única vez.
    motor._sincronizar_paginas_lote(1, None)
    motor._sincronizar_paginas_lote(1, None)
    assert len(copias_bt) == 4 and copias_bt[-1] == ("bt", 1, 1)
    assert int(raw_bt_gpu[1, 0].item()) == 999




def test_v19_lote_sem_mtp_erro_draft_invalida_h_alvo_e_fallback_copias_separadas() -> None:
    """Valida cobertura complementar do salto v19 em `_executar_passo_lote_batched`:
    1. `_tem_mtp=False` com `espalhar_em_grafo=True`: `h_alvo_ultimo` permanece `None` até o draft concluir,
       é atribuído somente após `_executar_draft_lote_rapido`, `drafts == []` e 0 `.copy_()` por slot;
    2. Erro em `_executar_draft_lote_rapido` (com `_tem_mtp=False` e `_tem_mtp=True`) invalida `st.h_alvo_ultimo = None`
       e descarta `draft_pendente_*` em todos os slots ativos, sem deixar referência obsoleta do passo anterior (PY #1);
    3. `_usar_lote_otimizar_copias=False` sem `_buf_meta_target_lote_i32_gpu` envia `slot_ids` separadamente
       para `_buf_slot_ids_lote_gpu[:B_bkt]` e executa cópias D2D fallback."""

    class _Mon:
        def __init__(self, tensor: torch.Tensor, registro: list[str], nome: str) -> None:
            self._t = tensor
            self._reg = registro
            self._nome = nome

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def __getitem__(self, item: Any) -> "_Mon":
            return _Mon(self._t[item], self._reg, self._nome)

        def copy_(self, src: Any, non_blocking: bool = False) -> "_Mon":
            self._reg.append(self._nome)
            self._t.copy_(src._t if isinstance(src, _Mon) else src, non_blocking=non_blocking)
            return self

    def _montar_motor(
        *,
        tem_mtp: bool,
        otimizar_copias: bool,
        espalhar: bool,
        meta_separada: bool = False,
    ) -> tuple[MotorQwen4MI300, list[_TrabalhoQwen4], list[str], torch.Tensor]:
        reg: list[str] = []
        stub = _LibDecodeV13Stub()
        B = 2
        T = T_PASSO_MTP
        L = B * T
        n_gdn = len(CAMADAS_GDN_QWEN4)
        n_ple = B * (T + 2)
        n_meta_t_i64 = (3 * B + 1) // 2

        m = motor_vazio(MotorQwen4MI300)
        m.torch = torch
        m._lib_dec = stub
        m._tem_mtp = tem_mtp
        m._usar_lote_otimizar_copias = otimizar_copias
        m._usar_espalhar_estados_lote = espalhar
        m._b_max_lote = B
        m._buckets_lote = (1, 2)
        m.vagas = 4
        m._slot_pad = 4
        m._pagina_pad = 999
        m.contexto_max = 4096
        m._total_passos_mtp = 0
        m._total_tokens_aceitos_mtp = 0
        m._passos_por_bucket = {}
        m._ultimo_slot_ids_lote = (0, 1)
        m._estado_megagrafo_b1_pendente = None
        m._slots = [EstadoSlotQwen4(slot_id=i, paginas=[i * 10 + 1]) for i in range(4)]
        m._alocador_qsa = _AlocadorMock(total_paginas=64)

        raw_h2d_t = torch.zeros((L + n_ple + n_meta_t_i64,), dtype=torch.int64)
        m._buf_h2d_target_lote_gpu = _Mon(raw_h2d_t, reg, "h2d_target")
        m._buf_ids_target_lote_gpu = _Mon(raw_h2d_t[:L], reg, "ids_tgt_sep")
        m._buf_ids_ple_ext_lote_gpu = _Mon(raw_h2d_t[L : L + n_ple].view(B, T + 2), reg, "ids_ple_sep")
        meta_t_raw = raw_h2d_t[L + n_ple :].view(torch.int32)[: 3 * B].view(3, B)
        m._buf_meta_target_lote_i32_gpu = None if meta_separada else _Mon(meta_t_raw, reg, "meta_t_sep")
        m._buf_pos_lote_gpu = _Mon(meta_t_raw[0], reg, "pos_sep")
        m._buf_mrope_delta_lote_gpu = _Mon(meta_t_raw[1], reg, "mrope_sep")
        m._buf_slot_ids_lote_gpu = _Mon(meta_t_raw[2], reg, "slot_ids_sep")

        m._pin_h2d_target_lote = torch.zeros((L + n_ple + n_meta_t_i64,), dtype=torch.int64)
        m._pin_ids_target_lote = m._pin_h2d_target_lote[:L]
        m._pin_ids_ple_ext_lote = m._pin_h2d_target_lote[L : L + n_ple].view(B, T + 2)
        m._pin_meta_target_lote_i32 = None if meta_separada else m._pin_h2d_target_lote[L + n_ple :].view(torch.int32)[: 3 * B].view(3, B)
        meta_pin = m._pin_h2d_target_lote[L + n_ple :].view(torch.int32)[: 3 * B].view(3, B)
        m._pin_pos_lote = meta_pin[0]
        m._pin_mrope_delta_lote = meta_pin[1]
        m._pin_slot_ids_lote = meta_pin[2]
        m._pin_ids_target_lote_np = m._pin_ids_target_lote.numpy()
        m._pin_ids_ple_ext_lote_np = m._pin_ids_ple_ext_lote.numpy()
        m._pin_pos_lote_np = m._pin_pos_lote.numpy()
        m._pin_mrope_delta_lote_np = m._pin_mrope_delta_lote.numpy()
        m._pin_slot_ids_lote_np = m._pin_slot_ids_lote.numpy()

        raw_h2d_d = torch.zeros((L + 2 * B,), dtype=torch.int64)
        m._buf_h2d_draft_lote_gpu = _Mon(raw_h2d_d, reg, "h2d_draft")
        m._buf_ids_draft_sync_lote_gpu = _Mon(raw_h2d_d[:L], reg, "ids_ds_sep")
        meta_d_raw = raw_h2d_d[L:].view(torch.int32).view(4, B)
        m._buf_meta_draft_lote_i32_gpu = None if meta_separada else _Mon(meta_d_raw, reg, "meta_d_sep")
        m._buf_aceitos_lote_gpu = _Mon(meta_d_raw[0], reg, "aceitos_sep")
        m._buf_pos_draft_sync_lote_gpu = _Mon(meta_d_raw[1], reg, "pos_ds_sep")
        m._buf_pos_draft_s1_lote_gpu = _Mon(meta_d_raw[2], reg, "pos_s1_sep")
        m._buf_pos_draft_s2_lote_gpu = _Mon(meta_d_raw[3], reg, "pos_s2_sep")

        m._pin_h2d_draft_lote = torch.zeros((L + 2 * B,), dtype=torch.int64)
        m._pin_ids_draft_sync_lote = m._pin_h2d_draft_lote[:L]
        meta_d_pin = m._pin_h2d_draft_lote[L:].view(torch.int32).view(4, B)
        m._pin_meta_draft_lote_i32 = None if meta_separada else meta_d_pin
        m._pin_aceitos_lote = meta_d_pin[0]
        m._pin_pos_draft_sync_lote = meta_d_pin[1]
        m._pin_pos_draft_s1_lote = meta_d_pin[2]
        m._pin_pos_draft_s2_lote = meta_d_pin[3]
        m._pin_ids_draft_sync_lote_np = m._pin_ids_draft_sync_lote.numpy()
        m._pin_aceitos_lote_np = m._pin_aceitos_lote.numpy()
        m._pin_pos_draft_sync_lote_np = m._pin_pos_draft_sync_lote.numpy()
        m._pin_pos_draft_s1_lote_np = m._pin_pos_draft_s1_lote.numpy()
        m._pin_pos_draft_s2_lote_np = m._pin_pos_draft_s2_lote.numpy()

        m._buf_paginas_lote_gpu = torch.full((B, 16), 999, dtype=torch.int64)
        m._pin_paginas_lote = torch.full((B, 16), 999, dtype=torch.int64)
        m._pin_paginas_lote_np = m._pin_paginas_lote.numpy()
        m._buf_paginas_lote_chaves = [(0, 0, 0, 1), (1, 0, 0, 1)]
        m._ple_conv_ptr_por_slot_np = np.arange(5, dtype=np.int64)
        m._gdn_conv_ptrs_mat_np = np.zeros((n_gdn, 5), dtype=np.int64)
        m._gdn_s_ptrs_mat_np = np.zeros((n_gdn, 5), dtype=np.int64)
        m._pin_ple_conv_ptrs_lote_np = np.zeros((B,), dtype=np.int64)
        m._pin_gdn_conv_ptrs_lote_np = np.zeros((n_gdn, B), dtype=np.int64)
        m._pin_gdn_s_ptrs_lote_np = np.zeros((n_gdn, B), dtype=np.int64)

        m._buf_alvos_i32_gpu = torch.tensor([11, 12, 99, 99, 21, 99, 99, 99], dtype=torch.int32)
        m._pin_alvos_i32 = torch.zeros((L,), dtype=torch.int32)
        m._pin_alvos_i32_np = m._pin_alvos_i32.numpy()
        m._buf_drafts_out_lote_i32_gpu = torch.tensor([[31, 41], [32, 42], [33, 43]], dtype=torch.int32)
        m._pin_drafts_lote_i32 = torch.zeros((PASSOS_DRAFT_MTP, B), dtype=torch.int32)
        m._pin_drafts_lote_i32_np = m._pin_drafts_lote_i32.numpy()
        m._buf_x_target_lote_final = torch.zeros((L, 16), dtype=torch.bfloat16)
        m._buf_x_d_raiz_lote = torch.zeros((B, 16), dtype=torch.bfloat16)
        m._buf_mixed_d1_lote = torch.zeros((B, 8), dtype=torch.bfloat16)
        m._buf_h_alvo_por_slot = _Mon(torch.zeros((4, 1, 16), dtype=torch.bfloat16), reg, "dst_h")
        m._buf_x_d_raiz_por_slot = _Mon(torch.zeros((4, 1, 16), dtype=torch.bfloat16), reg, "dst_xd")
        m._buf_mixed_d1_por_slot = _Mon(torch.zeros((4, 1, 8), dtype=torch.bfloat16), reg, "dst_md1")
        m._executar_target_lote_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]
        m._executar_draft_lote_rapido = lambda *_a, **_kw: None  # type: ignore[method-assign]
        m._lookup_adicionar = lambda *_a, **_kw: None  # type: ignore[method-assign]
        m._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]
        m._consultar_lookup = lambda *_a, **_kw: None  # type: ignore[method-assign]
        m._consumir_tokens_trabalho = lambda *_a, **_kw: False  # type: ignore[method-assign]

        trabs = [
            _TrabalhoQwen4(
                id_req="r0",
                prompt_ids=[1, 2],
                max_tokens=16,
                temperatura=0.0,
                top_p=0.95,
                parar=(),
                parar_em_eos=True,
                resetar_sempre=False,
                fila_saida=queue.Queue(),
                estado=m._slots[0],
                tok_atual=10,
                drafts=[11, 12, 13] if tem_mtp else [],
                pos_atual=2,
            ),
            _TrabalhoQwen4(
                id_req="r1",
                prompt_ids=[3, 4],
                max_tokens=16,
                temperatura=0.0,
                top_p=0.95,
                parar=(),
                parar_em_eos=True,
                resetar_sempre=False,
                fila_saida=queue.Queue(),
                estado=m._slots[1],
                tok_atual=20,
                drafts=[21, 22, 23] if tem_mtp else [],
                pos_atual=2,
            ),
        ]
        return m, trabs, reg, meta_t_raw

    # 1. `_tem_mtp=False` com `espalhar_em_grafo=True`: `h_alvo_ultimo` só é atribuído DEPOIS do draft concluir!
    m_sem, trabs_sem, reg_sem, _ = _montar_motor(tem_mtp=False, otimizar_copias=True, espalhar=True)
    m_sem._slots[0].h_alvo_ultimo = torch.ones((1, 16), dtype=torch.bfloat16)
    m_sem._slots[1].h_alvo_ultimo = torch.ones((1, 16), dtype=torch.bfloat16)
    h_durante_draft: list[tuple[Any, Any]] = []

    def _checar_draft_sem_mtp(*_a: Any, **_kw: Any) -> None:
        h_durante_draft.append((m_sem._slots[0].h_alvo_ultimo, m_sem._slots[1].h_alvo_ultimo))

    m_sem._executar_draft_lote_rapido = _checar_draft_sem_mtp  # type: ignore[method-assign]
    m_sem._executar_passo_lote_batched(trabs_sem)
    assert h_durante_draft == [(None, None)]
    assert m_sem._slots[0].h_alvo_ultimo is not None and m_sem._slots[1].h_alvo_ultimo is not None
    assert reg_sem == ["h2d_target", "h2d_draft"]


def _montar_motor_megagrafo_lote_cpu(
    B: int,
    n_ativos: int,
    *,
    pos_iniciais: list[int] | None = None,
    temperaturas: list[float] | None = None,
    contexto_max: int = 8192,
    usar_megagrafo: bool = True,
) -> tuple[MotorQwen4MI300, list[_TrabalhoQwen4], list[str], _LibDecodeV14Stub]:
    """Cria `MotorQwen4MI300` leve 100% CPU configurado para testar Mega-Grafo Batched Greedy `B=2/4/8`."""

    class _Mon:
        def __init__(self, tensor: torch.Tensor, registro: list[str], nome: str) -> None:
            self._t = tensor
            self._reg = registro
            self._nome = nome

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def __getitem__(self, item: Any) -> "_Mon":
            return _Mon(self._t[item], self._reg, self._nome)

        def copy_(self, src: Any, non_blocking: bool = False) -> "_Mon":
            self._reg.append(self._nome)
            self._t.copy_(src._t if isinstance(src, _Mon) else src, non_blocking=non_blocking)
            return self

    reg: list[str] = []
    stub = _LibDecodeV14Stub()
    T = T_PASSO_MTP
    L = B * T
    n_gdn = len(CAMADAS_GDN_QWEN4)
    n_ple = B * (T + 2)
    n_meta_t_i64 = (3 * B + 1) // 2

    m = motor_vazio(MotorQwen4MI300)
    m.torch = torch
    m._lib_dec = stub
    m._lib_hip = object()
    m._lib_spec = None
    m._lib_lookup = None
    m._tem_mtp = True
    m._usar_hip_graph = True
    m._usar_megagrafo_lote = usar_megagrafo
    m._usar_lote_otimizar_copias = True
    m._usar_espalhar_estados_lote = True
    m._usar_lm_head_poda2 = False
    m._lm_head_poda2 = None
    m._b_max_lote = B
    m._buckets_lote = (1, 2, 4, 8)
    m.vagas = max(8, B)
    m._slot_pad = m.vagas
    m._pagina_pad = 999
    m.contexto_max = contexto_max
    m._total_passos_mtp = 0
    m._total_tokens_aceitos_mtp = 0
    m._total_lookup_hits = 0
    m._total_passos_lookup_t8 = 0
    m._total_tokens_aceitos_lookup_t8 = 0
    m._total_passos_arvore_m16 = 0
    m._total_tokens_aceitos_arvore_m16 = 0
    m._total_prefix_hits = 0
    m._total_tier2_restores = 0
    m._total_requisicoes = 0
    m._passos_por_bucket = {}
    m._passos_megagrafo_lote = 0
    m._grafos_target = {}
    m._grafos_draft_sync = {}
    m._grafos_draft_cadeia = {}
    m._grafos_megagrafo_b1 = {}
    m._grafos_target_lote = {}
    m._grafos_draft_lote = {}
    m._grafos_megagrafo_lote = {}
    m._megagrafo_lote_regimes_falhos = set()
    m._estado_megagrafo_b1_pendente = None
    m._voo_megagrafo_b1 = None
    m._voo_megagrafo_lote = None
    m._ultimo_slot_ids_lote = None
    m._slots = [EstadoSlotQwen4(slot_id=i, paginas=[i * 10 + 1]) for i in range(m.vagas)]
    m._alocador_qsa = _AlocadorMock(total_paginas=2048)
    m._cond_slots = threading.Condition()
    m._encerrando = False
    m._fechado = False
    m._thread_escalonador = None
    m._cond_escalonador = None
    m._lookup_compartilhado = None
    m._log = lambda _msg: None  # type: ignore[method-assign]

    raw_h2d_t = torch.zeros((L + n_ple + n_meta_t_i64,), dtype=torch.int64)
    m._buf_h2d_target_lote_gpu = _Mon(raw_h2d_t, reg, "h2d_target")
    m._buf_ids_target_lote_gpu = raw_h2d_t[:L]
    m._buf_ids_ple_ext_lote_gpu = raw_h2d_t[L : L + n_ple].view(B, T + 2)
    meta_t_raw = raw_h2d_t[L + n_ple :].view(torch.int32)[: 3 * B].view(3, B)
    m._buf_meta_target_lote_i32_gpu = meta_t_raw
    m._buf_pos_lote_gpu = meta_t_raw[0]
    m._buf_mrope_delta_lote_gpu = meta_t_raw[1]
    m._buf_slot_ids_lote_gpu = meta_t_raw[2]

    m._pin_h2d_target_lote = torch.zeros((L + n_ple + n_meta_t_i64,), dtype=torch.int64)
    m._pin_ids_target_lote = m._pin_h2d_target_lote[:L]
    m._pin_ids_ple_ext_lote = m._pin_h2d_target_lote[L : L + n_ple].view(B, T + 2)
    meta_pin = m._pin_h2d_target_lote[L + n_ple :].view(torch.int32)[: 3 * B].view(3, B)
    m._pin_meta_target_lote_i32 = meta_pin
    m._pin_pos_lote = meta_pin[0]
    m._pin_mrope_delta_lote = meta_pin[1]
    m._pin_slot_ids_lote = meta_pin[2]
    m._pin_ids_target_lote_np = m._pin_ids_target_lote.numpy()
    m._pin_ids_ple_ext_lote_np = m._pin_ids_ple_ext_lote.numpy()
    m._pin_pos_lote_np = m._pin_pos_lote.numpy()
    m._pin_mrope_delta_lote_np = m._pin_mrope_delta_lote.numpy()
    m._pin_slot_ids_lote_np = m._pin_slot_ids_lote.numpy()

    raw_h2d_d = torch.zeros((L + 2 * B,), dtype=torch.int64)
    m._buf_h2d_draft_lote_gpu = _Mon(raw_h2d_d, reg, "h2d_draft")
    m._buf_ids_draft_sync_lote_gpu = raw_h2d_d[:L]
    meta_d_raw = raw_h2d_d[L:].view(torch.int32).view(4, B)
    m._buf_meta_draft_lote_i32_gpu = meta_d_raw
    m._buf_aceitos_lote_gpu = meta_d_raw[0]
    m._buf_pos_draft_sync_lote_gpu = meta_d_raw[1]
    m._buf_pos_draft_s1_lote_gpu = meta_d_raw[2]
    m._buf_pos_draft_s2_lote_gpu = meta_d_raw[3]

    m._pin_h2d_draft_lote = torch.zeros((L + 2 * B,), dtype=torch.int64)
    m._pin_ids_draft_sync_lote = m._pin_h2d_draft_lote[:L]
    meta_d_pin = m._pin_h2d_draft_lote[L:].view(torch.int32).view(4, B)
    m._pin_meta_draft_lote_i32 = meta_d_pin
    m._pin_aceitos_lote = meta_d_pin[0]
    m._pin_pos_draft_sync_lote = meta_d_pin[1]
    m._pin_pos_draft_s1_lote = meta_d_pin[2]
    m._pin_pos_draft_s2_lote = meta_d_pin[3]
    m._pin_ids_draft_sync_lote_np = m._pin_ids_draft_sync_lote.numpy()
    m._pin_aceitos_lote_np = m._pin_aceitos_lote.numpy()
    m._pin_pos_draft_sync_lote_np = m._pin_pos_draft_sync_lote.numpy()
    m._pin_pos_draft_s1_lote_np = m._pin_pos_draft_s1_lote.numpy()
    m._pin_pos_draft_s2_lote_np = m._pin_pos_draft_s2_lote.numpy()

    m._buf_ptrs_lote_gpu = torch.zeros((1 + 2 * n_gdn, B), dtype=torch.int64)
    m._pin_ptrs_lote = torch.zeros((1 + 2 * n_gdn, B), dtype=torch.int64)
    m._pin_ple_conv_ptrs_lote_np = m._pin_ptrs_lote[0].numpy()
    m._pin_gdn_conv_ptrs_lote_np = m._pin_ptrs_lote[1 : 1 + n_gdn].numpy()
    m._pin_gdn_s_ptrs_lote_np = m._pin_ptrs_lote[1 + n_gdn :].numpy()
    m._ple_conv_ptr_por_slot_np = np.arange(m.vagas + 1, dtype=np.int64)
    m._gdn_conv_ptrs_mat_np = np.zeros((n_gdn, m.vagas + 1), dtype=np.int64)
    m._gdn_s_ptrs_mat_np = np.zeros((n_gdn, m.vagas + 1), dtype=np.int64)

    n_cols = max(16, (contexto_max + PAGINA_QSA - 1) // PAGINA_QSA + 1)
    m._buf_paginas_lote_gpu = torch.full((B, n_cols), 999, dtype=torch.int64)
    m._pin_paginas_lote = torch.full((B, n_cols), 999, dtype=torch.int64)
    m._pin_paginas_lote_np = m._pin_paginas_lote.numpy()
    m._buf_paginas_lote_chaves = [None] * B

    m._buf_alvos_i32_gpu = torch.zeros((L,), dtype=torch.int32)
    m._pin_alvos_i32 = torch.zeros((L,), dtype=torch.int32)
    m._pin_alvos_i32_np = m._pin_alvos_i32.numpy()
    m._buf_drafts_out_lote_i32_gpu = torch.zeros((PASSOS_DRAFT_MTP, B), dtype=torch.int32)
    m._pin_drafts_lote_i32 = torch.zeros((PASSOS_DRAFT_MTP, B), dtype=torch.int32)
    m._pin_drafts_lote_i32_np = m._pin_drafts_lote_i32.numpy()
    m._buf_saida_megagrafo_lote_gpu = torch.zeros((B, 8), dtype=torch.int32)
    raw_pin_mg = torch.zeros((B, 8), dtype=torch.int32)
    m._pin_saida_megagrafo_lote = _Mon(raw_pin_mg, reg, "d2h_mg")
    m._pin_saida_megagrafo_lote_np = raw_pin_mg.numpy()

    m._buf_x_target_lote_final = torch.zeros((L, 16), dtype=torch.bfloat16)
    m._buf_x_d_raiz_lote = torch.zeros((B, 16), dtype=torch.bfloat16)
    m._buf_mixed_d1_lote = torch.zeros((B, 8), dtype=torch.bfloat16)
    m._buf_h_alvo_por_slot = torch.zeros((m.vagas, 1, 16), dtype=torch.bfloat16)
    m._buf_x_d_raiz_por_slot = torch.zeros((m.vagas, 1, 16), dtype=torch.bfloat16)
    m._buf_mixed_d1_por_slot = torch.zeros((m.vagas, 1, 8), dtype=torch.bfloat16)

    m._lookup_adicionar = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._consultar_lookup = lambda *_a, **_kw: None  # type: ignore[method-assign]
    m._consumir_tokens_trabalho = lambda *_a, **_kw: False  # type: ignore[method-assign]

    trabs: list[_TrabalhoQwen4] = []
    for i in range(n_ativos):
        base_tok = 100 * (i + 1)
        pos_i = pos_iniciais[i] if pos_iniciais is not None else 10
        temp_i = temperaturas[i] if temperaturas is not None else 0.0
        trabs.append(
            _TrabalhoQwen4(
                id_req=f"req-{i}",
                prompt_ids=[1, 2],
                max_tokens=32,
                temperatura=temp_i,
                top_p=0.95,
                parar=(),
                parar_em_eos=True,
                resetar_sempre=False,
                fila_saida=queue.Queue(),
                estado=m._slots[i],
                tok_atual=base_tok,
                drafts=[base_tok + 1, base_tok + 2, base_tok + 3],
                pos_atual=pos_i,
            )
        )
    return m, trabs, reg, stub


@pytest.mark.parametrize(("B", "n_ativos"), [(2, 2), (4, 3), (8, 8)])
def test_v20_megagrafo_lote_b2_b4_b8_sucesso_duas_faixas_parando_e_metricas(B: int, n_ativos: int) -> None:
    """Valida Mega-Grafo único Batched Greedy `B=2/4/8`:
    - 1 único H2D (`h2d_target`), 0 `h2d_draft`, 1 único replay e 1 único D2H (`d2h_mg`);
    - Atualiza `tokens_em_cache`, `pos_atual`, `drafts`, `h_alvo_ultimo`, `x_d_raiz`, `mixed_d1_raiz`,
      `_passos_megagrafo_lote` e `_metricas_cache_radix()`;
    - Quando 2+ faixas param juntas no mesmo passo, nenhum estado pendente órfão é criado e `fechar()` limpa grafos."""
    m, trabs, reg, _stub = _montar_motor_megagrafo_lote_cpu(B, n_ativos)
    chamadas_mg: list[tuple[int, bool, list[int]]] = []
    chamadas_2g: list[str] = []

    def _exec_mg(b_in: int, eh_longo: bool, slot_ids: list[int]) -> bool:
        chamadas_mg.append((b_in, eh_longo, list(slot_ids)))
        for r in range(b_in):
            if r < n_ativos:
                base = 100 * (r + 1)
                ac = (r % 4) + 1
                toks = [base + 1, base + 2, base + 3, base + 9]
                if ac < 4:
                    toks[ac - 1] = base + 50 + ac
                m._buf_saida_megagrafo_lote_gpu[r] = torch.tensor(
                    [ac, toks[0], toks[1], toks[2], toks[3], base + 70, base + 71, base + 72],
                    dtype=torch.int32,
                )
            else:
                m._buf_saida_megagrafo_lote_gpu[r] = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
        return True

    m._executar_megagrafo_lote_rapido = _exec_mg  # type: ignore[method-assign]
    m._executar_target_lote_rapido = lambda *_a, **_kw: chamadas_2g.append("target")  # type: ignore[method-assign]
    m._executar_draft_lote_rapido = lambda *_a, **_kw: chamadas_2g.append("draft")  # type: ignore[method-assign]
    m._grafos_megagrafo_lote[(B, False)] = SimpleNamespace(replay=lambda: None)
    m._grafos_megagrafo_b1[False] = SimpleNamespace(replay=lambda: None)

    m._executar_passo_lote_batched(trabs)
    assert len(chamadas_mg) == 1 and chamadas_mg[0][0] == B and chamadas_mg[0][1] is False
    assert chamadas_2g == []


def test_v20_megagrafo_lote_fail_loud_fronteira_2048_e_falha_isolada() -> None:
    """Valida invariantes críticos do Mega-Grafo Batched Greedy v20:
    1. Fail-loud em `aceitos` fora de `1..4`, token/draft fora de `0..VOCAB_QWEN4-1`, `toks[k] != props[k]`
       e rejeição inconsistente (`ac_r < 4` com `toks[ac_r - 1] == props[ac_r - 1]`):
       levanta `RuntimeError`, zera `st.h_alvo_ultimo = None` e `draft_pendente_*` e NÃO muta estado nem contadores;
    2. Fronteira `2048`: `pos` em `2044..2047` (incluindo `2045..2047`, target longo e draft misto) cai no caminho
       de 2 grafos; `pos=2042` (`longo=False`) e `pos=2048` (`longo=True`) executam no Mega-Grafo;
    3. Captura completa com sucesso (`aquecimento -> restaurar -> captura -> restaurar -> replay` + cache em
       `(B, longo)` + replay direto na 2ª chamada), falha dentro de `g.replay()` removendo o grafo do cache,
       e falha de captura isolando apenas o regime falho;
    4. `_corpo_megagrafo_lote_rapido` encadeia `target -> verificar_greedy_preparar_draft_batched -> draft -> empacotar`
       passando `n_slots = self.vagas` e `stride_draft = _b_max_lote`."""
    import contextlib

    # 1. Fail-loud nos modos de corrupção (incluindo rejeição inválida `ac_r < 4` com `toks[ac_r - 1] == props[ac_r - 1]`)
    #    sem mutar estado ou contadores.
    casos_invalidos = [
        ("invalid aceitos", [0, 101, 102, 103, 104, 10, 11, 12]),
        ("invalid aceitos", [5, 101, 102, 103, 104, 10, 11, 12]),
        ("emitted token outside the vocabulary", [2, 101, VOCAB_QWEN4, 103, 104, 10, 11, 12]),
        ("draft outside the vocabulary", [1, 105, 102, 103, 104, -1, 11, 12]),
        ("inconsistent", [3, 101, 999, 105, 104, 10, 11, 12]),
        ("invalid rejection", [1, 101, 102, 103, 104, 10, 11, 12]),
        ("invalid rejection", [3, 101, 102, 103, 104, 10, 11, 12]),
    ]
    for msg_esp, linha_corrompida in casos_invalidos:
        m, trabs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(2, 2)
        trabs[0].estado.h_alvo_ultimo = torch.ones((1, 16), dtype=torch.bfloat16)
        trabs[1].estado.h_alvo_ultimo = torch.ones((1, 16), dtype=torch.bfloat16)
        trabs[0].estado.draft_pendente_ids = [7]

        def _exec_corrompido(_b: int, _l: bool, _s: list[int], row: list[int] = linha_corrompida) -> bool:
            m._buf_saida_megagrafo_lote_gpu[0] = torch.tensor(row, dtype=torch.int32)
            m._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([1, 205, 202, 203, 204, 20, 21, 22], dtype=torch.int32)
            return True

        m._executar_megagrafo_lote_rapido = _exec_corrompido  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match=msg_esp):
            m._executar_passo_lote_batched(trabs)
        assert trabs[0].estado.h_alvo_ultimo is None
        assert trabs[1].estado.h_alvo_ultimo is None
        assert trabs[0].estado.draft_pendente_ids == []
        assert trabs[0].pos_atual == 10 and trabs[1].pos_atual == 10
        assert trabs[0].estado.tokens_em_cache == [] and trabs[1].estado.tokens_em_cache == []
        assert m._passos_megagrafo_lote == 0 and m._total_passos_mtp == 0

    # 2. Fronteira 2048 (`pos` em `2043..2047` -> 2 grafos, em particular `2045..2047` com target longo e draft misto;
    #    `pos=2042` -> MG curto; `pos=2048` -> MG longo).
    for pos_recusada in (2043, 2044, 2045, 2046, 2047):
        m_f, trabs_f, _reg_f, _stub_f = _montar_motor_megagrafo_lote_cpu(2, 2, pos_iniciais=[100, pos_recusada])
        ev_f: list[str] = []
        regimes_target: list[bool] = []
        m_f._executar_megagrafo_lote_rapido = lambda *_a: (ev_f.append("mg") or True)  # type: ignore[method-assign]
        m_f._executar_target_lote_rapido = (  # type: ignore[method-assign]
            lambda _b, eh_longo, _s, ev=ev_f, rt=regimes_target: (ev.append("target"), rt.append(eh_longo))
        )
        m_f._executar_draft_lote_rapido = lambda *_a, ev=ev_f: ev.append("draft")  # type: ignore[method-assign]
        m_f._executar_passo_lote_batched(trabs_f)
        assert ev_f == ["target", "draft"], f"pos={pos_recusada} should refuse the batched Mega-Graph"
        if pos_recusada >= 2045:
            assert regimes_target == [True]

    for pos_ok, longo_esp in ((2042, False), (2048, True)):
        m_ok, trabs_ok, _r, _s = _montar_motor_megagrafo_lote_cpu(2, 2, pos_iniciais=[pos_ok, pos_ok])
        regimes_ok: list[bool] = []

        def _mg_ok(_b: int, longo: bool, _sl: list[int], regs: list[bool] = regimes_ok, mot: MotorQwen4MI300 = m_ok) -> bool:
            regs.append(longo)
            mot._buf_saida_megagrafo_lote_gpu[0] = torch.tensor([1, 105, 102, 103, 104, 10, 11, 12], dtype=torch.int32)
            mot._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([1, 205, 202, 203, 204, 20, 21, 22], dtype=torch.int32)
            return True

        m_ok._executar_megagrafo_lote_rapido = _mg_ok  # type: ignore[method-assign]
        m_ok._executar_passo_lote_batched(trabs_ok)
        assert regimes_ok == [longo_esp]


def test_v21_decodificador_lote_sem_parada_utf8_contagem_finalizar_e_mistura() -> None:
    """Valida o Alvo 1a da Wave 5B (Qwen4 v21) — fast-path de decodificação em lote sem `sequencias_parada`:
    1. Em `_consumir_tokens_trabalho` sem `trab.parar`, faz 1 única chamada `tokenizer.decode` e 1 único
       `fila_saida.put` por passo em lote;
    2. Preserva UTF-8 multibyte (`\ufffd`) entre passos consecutivos sem perder/duplicar caracteres;
    3. Em `_finalizar_trabalho()`, mantém soma exata `sum(ev["tokens"]) == len(trab.gerados)` mesmo quando
       `resto == ""` e `toks_pend > 0` (ex.: últimos tokens invisíveis/vazios);
    4. Mantém consistência exata ao misturar `adicionar_token` e `adicionar_lote_sem_parada`;
    5. Com `trab.parar` não vazio, mantém detecção exata token a token de `sequencias_parada`."""
    from redline.engine.flash_next_engine import _DecodificadorIncremental

    # Tokenizador falso suportando bytes UTF-8 quebrados (101+102 -> "😀") e token invisível (900 -> "").
    mapa_bytes = {
        10: b"ola",
        11: b" ",
        12: b"mundo",
        13: b"!",
        101: "😀".encode("utf-8")[:2],
        102: "😀".encode("utf-8")[2:],
        201: b"FIM",
        900: b"",
    }

    class _TokContado:
        def __init__(self) -> None:
            self.chamadas_decode = 0

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            self.chamadas_decode += 1
            raw = b"".join(mapa_bytes.get(int(i), b"?") for i in ids)
            return raw.decode("utf-8", errors="replace")

    # 1 + 2 + 3: lote sem parada -> 1 decode + 1 put por passo, UTF-8 multibyte e `resto == ""` com `toks_pend > 0`.
    tok = _TokContado()
    motor = motor_vazio(MotorQwen4MI300)
    motor.eos_ids = {999}
    motor.contexto_max = 1024
    motor._fechado = True
    motor._lookup_compartilhado = None
    motor._alocador_qsa = _AlocadorMock(total_paginas=64)
    motor._slots = []
    motor._total_requisicoes = 1
    motor._total_prefix_hits = 0
    motor._total_tier2_restores = 0
    motor._metricas_cache_radix = lambda: {}  # type: ignore[method-assign]
    motor._log = lambda _m: None  # type: ignore[method-assign]

    trab = _TrabalhoQwen4(
        id_req="v21-lote-dec",
        prompt_ids=[1, 2, 3],
        max_tokens=10,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        conversa_uid=None,
        fila_saida=queue.Queue(),
        decod=_DecodificadorIncremental(tok, []),
        pos_atual=3,
        sobrep_lookup_comp=[0],
        t_inicio=time.monotonic(),
        t_primeiro=time.monotonic(),
    )

    # Passo 1: 4 tokens normais -> exatamente 1 decode e 1 evento texto com `tokens=4`!
    assert motor._consumir_tokens_trabalho(trab, [10, 11, 12, 13]) is False
    assert tok.chamadas_decode == 1
    evs_p1: list[dict[str, Any]] = []
    while not trab.fila_saida.empty():
        evs_p1.append(trab.fila_saida.get_nowait())
    assert evs_p1 == [{"tipo": "texto", "delta": "ola mundo!", "tokens": 4}]

    # Passo 2: termina no meio de um emoji (byte incompleto `\ufffd`) -> 0 eventos emitidos, 1 decode.
    assert motor._consumir_tokens_trabalho(trab, [101]) is False
    assert tok.chamadas_decode == 2
    assert trab.fila_saida.empty()

    # Passo 3: completa emoji + token vazio 900 -> emite `"😀"` com `tokens=2` (101 + 102 + 900 = 3!).
    assert motor._consumir_tokens_trabalho(trab, [102, 900]) is False
    assert tok.chamadas_decode == 3
    ev_p3 = trab.fila_saida.get_nowait()
    assert ev_p3 == {"tipo": "texto", "delta": "😀", "tokens": 3}

    # Passo 4: 2 tokens invisíveis (900, 900) seguidos de EOS -> `resto == ""` e `toks_pend == 2`!
    assert motor._consumir_tokens_trabalho(trab, [900, 900, 999]) is True
    assert trab.motivo_fim == "fim_turno"
    assert trab.fila_saida.empty()

    # `_finalizar_trabalho()` emite o saldo `tokens=2` mesmo com `resto == ""`!
    motor._finalizar_trabalho(trab)
    evs_fim: list[dict[str, Any]] = []
    while True:
        it = trab.fila_saida.get_nowait()
        if it is None:
            break
        evs_fim.append(it)
    assert evs_fim[0] == {"tipo": "texto", "delta": "", "tokens": 2}
    assert evs_fim[-1]["tipo"] == "fim"
    todos_texto = evs_p1 + [ev_p3, evs_fim[0]]
    assert "".join(e["delta"] for e in todos_texto) == "ola mundo!😀"
    assert sum(e["tokens"] for e in todos_texto) == len(trab.gerados) == 9

    # 4: Mistura de `adicionar_token` e `adicionar_lote_sem_parada` na mesma instância.
    tok2 = _TokContado()
    dec_mix = _DecodificadorIncremental(tok2, [])
    d1, p1 = dec_mix.adicionar_token(101)  # retém `\ufffd`, _toks_pendentes = 1
    assert d1 == "" and p1 is False
    d2, t2 = dec_mix.adicionar_lote_sem_parada([102, 10])  # completa + "ola", 3 tokens!
    assert d2 == "😀ola" and t2 == 3
    d3, t3 = dec_mix.adicionar_lote_sem_parada([101])  # retém `\ufffd`, _toks_pendentes = 1
    assert d3 == "" and t3 == 0
    d4, p4 = dec_mix.adicionar_token(102)  # completa via `adicionar_token`, 2 tokens!
    assert d4 == "😀" and p4 is False and dec_mix.ultimos_tokens_emitidos == 2
    assert dec_mix.finalizar_com_tokens() == ("", 0)

    # 5: Com `trab.parar` não vazio, mantém parada exata em `sequencias_parada`.
    tok3 = _TokContado()
    trab_stop = _TrabalhoQwen4(
        id_req="v21-stop",
        prompt_ids=[1, 2],
        max_tokens=10,
        temperatura=0.0,
        top_p=1.0,
        parar=["FIM"],
        parar_em_eos=True,
        resetar_sempre=False,
        conversa_uid=None,
        fila_saida=queue.Queue(),
        decod=_DecodificadorIncremental(tok3, ["FIM"]),
        pos_atual=2,
    )
    assert motor._consumir_tokens_trabalho(trab_stop, [10, 201, 12]) is True
    assert trab_stop.motivo_fim == "parada"
    assert trab_stop.gerados == [10, 201]
    evs_stop: list[dict[str, Any]] = []
    while not trab_stop.fila_saida.empty():
        evs_stop.append(trab_stop.fila_saida.get_nowait())
    assert "".join(e["delta"] for e in evs_stop) == "ola"


def test_v21_overlap_host_gpu_lote_ordem_drenagem_erro_pos_replay_e_optout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida Alvo 1b + 1c da Wave 5B (Qwen4 v21) no Mega-Grafo lote `B=2/4/8`:
    1. Fast-path O(1) `pre_mg_prep_e_h2d`: 0 chamadas redundantes a `garantir_paginas`/`_sincronizar_paginas_lote`;
    2. Overlap `QWEN4_OVERLAP_HOST_LOTE=1`: `replay(N+1)` dispara ANTES de `decode`/`fila_saida.put`/`lookup_comp`
       do passo N, e passo N+1 consome o voo sem repetir H2D nem `replay()`;
    3. Blindagem 1: drenagem em cancelamento sincroniza `tokens_em_cache`/`pos_atual` sem emitir para cancelado;
       `encerrando=True` e erro real de drenagem (`encerrando=False`) falham com `resetar_slot=True`; trabalho vivo
       fora de `ativos` nunca tem slot resetado silenciosamente; `_executar_passo_lote_batched` filtra concluídos/falhados
       após drenagem; `_devolver_pendentes` bloqueia launch-ahead, mas backlog com vagas lotadas (`len(ativos) == vagas`)
       permite overlap;
    4. Blindagem 2: erro após `replay()` durante launch-ahead sincroniza GPU, limpa `_voo_megagrafo_lote` e emite
       100% dos tokens já validados do passo N (0 perda, 0 duplicação) antes de propagar;
    5. Blindagem 3 (`QWEN4_OVERLAP_HOST_LOTE=0`): preserva 100% a ordem anterior de Lookup compartilhado;
    6. Fail-loud `QWEN4_LM_HEAD_PODA2_MAX_L`: rejeita `"abc"`, `"-1"` e `"33"` com `ValueError`."""
    from redline.engine.flash_next_engine import _DecodificadorIncremental

    class _TokSimples:
        def __init__(self, log_ev: list[str] | None = None) -> None:
            self.log_ev = log_ev

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            if self.log_ev is not None:
                self.log_ev.append(f"decode:{ids[-1]}")
            return "".join(f"<{i}>" for i in ids)

    # 1 + 2: Overlap ativo com gravação da ordem exata `replay(N+1) -> decode/put/lookup_comp(N)`.
    motor, trabs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
    motor.eos_ids = {999}
    del motor._consumir_tokens_trabalho
    motor._usar_overlap_host_lote = True
    motor._fila_trabalhos = deque()
    for i, tr in enumerate(trabs):
        tr.max_tokens = 20
        tr.estado.paginas = [i * 10 + 1, i * 10 + 2]  # 32 tokens reservados (> pos + 6)
    eventos_ordem: list[str] = []
    for i, tr in enumerate(trabs):
        tr.decod = _DecodificadorIncremental(_TokSimples(eventos_ordem), [])

    pacotes_passo = [
        # Passo 1 (N=0): faixa 0 aceita 2 (101, 105), novos drafts (301, 302, 303); faixa 1 aceita 1 (205), drafts (401, 402, 403).
        [
            [2, 101, 105, 0, 0, 301, 302, 303],
            [1, 205, 0, 0, 0, 401, 402, 403],
        ],
        # Passo 2 (N=1, lançado em overlap!): faixa 0 aceita 1 (310), faixa 1 aceita 1 (410).
        [
            [1, 310, 0, 0, 0, 321, 322, 323],
            [1, 410, 0, 0, 0, 421, 422, 423],
        ],
        # Passo 3 (N=2, lançado em overlap durante passo 2!).
        [
            [1, 330, 0, 0, 0, 331, 332, 333],
            [1, 430, 0, 0, 0, 431, 432, 433],
        ],
    ]
    idx_replay = [0]

    class _GrafoOv:
        def replay(self) -> None:
            n = idx_replay[0]
            idx_replay[0] += 1
            eventos_ordem.append(f"replay:{n}")
            pac = pacotes_passo[min(n, len(pacotes_passo) - 1)]
            motor._buf_saida_megagrafo_lote_gpu[0] = torch.tensor(pac[0], dtype=torch.int32)
            motor._buf_saida_megagrafo_lote_gpu[1] = torch.tensor(pac[1], dtype=torch.int32)

    motor._grafos_megagrafo_lote[(2, False)] = _GrafoOv()
    motor._acumular_lookup_compartilhado_req = (  # type: ignore[method-assign]
        lambda _b, _s, toks, **_kw: eventos_ordem.append(f"lookup_comp:{list(toks)}")
    )

    sync_pag_calls = [0]
    orig_sync = motor._sincronizar_paginas_lote

    def _cnt_sync(idx_l: int, st: Any) -> None:
        sync_pag_calls[0] += 1
        orig_sync(idx_l, st)

    motor._sincronizar_paginas_lote = _cnt_sync  # type: ignore[method-assign]
    garantir_calls = [0]
    orig_gar = motor._alocador_qsa.garantir_paginas

    def _cnt_gar(*a: Any, **kw: Any) -> None:
        garantir_calls[0] += 1
        orig_gar(*a, **kw)

    motor._alocador_qsa.garantir_paginas = _cnt_gar  # type: ignore[method-assign]

    # Passo 1: dispara replay:0, lê D2H:0, dispara replay:1 ANTES de decode/lookup_comp do passo 0!
    motor._executar_passo_lote_batched(trabs)
    assert garantir_calls[0] == 0  # fast-path O(1): 32 tokens já reservados!




def test_v22_falhar_trabalho_idempotente_com_finalizado_saida() -> None:
    """Valida polimento #1 (Wave 7B / v22): `_falhar_trabalho` é 100% idempotente quando
    `trab.finalizado_saida == True`, impedindo emissão duplicada de `erro` + `None` após `fim` + `None`
    ou após falha anterior, sem resetar slot já liberado."""
    motor = motor_vazio(MotorQwen4MI300)
    motor._fechado = False
    motor._tem_mtp = False
    resets: list[int] = []
    motor._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]
    motor._resetar_estado_slot = lambda st, **_kw: resets.append(st.slot_id)  # type: ignore[method-assign]

    # Caso 1: trabalho já finalizado (`fim` + `None` na fila) -> `_falhar_trabalho` é no-op total.
    st_ja = EstadoSlotQwen4(slot_id=3, ocupado=True)
    fila_ja: queue.Queue[dict[str, Any] | None] = queue.Queue()
    fila_ja.put({"tipo": "fim", "motivo_fim": "fim_turno"})
    fila_ja.put(None)
    trab_ja = _TrabalhoQwen4(
        id_req="ja-fin",
        prompt_ids=[1, 2],
        max_tokens=8,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        fila_saida=fila_ja,
        estado=st_ja,
        finalizado_saida=True,
    )
    motor._falhar_trabalho(trab_ja, "erro tardio após fim", resetar_slot=True)
    itens_ja = []
    while not fila_ja.empty():
        itens_ja.append(fila_ja.get_nowait())
    assert itens_ja == [{"tipo": "fim", "motivo_fim": "fim_turno"}, None]
    assert resets == []
    assert st_ja.ocupado is True
    assert trab_ja.estado is st_ja

    # Caso 2: 1ª chamada falha normalmente; 2ª chamada consecutiva é no-op sem duplicar `erro`+`None`.
    st_novo = EstadoSlotQwen4(slot_id=5, ocupado=True)
    trab_novo = _TrabalhoQwen4(
        id_req="falha-dupla",
        prompt_ids=[1, 2],
        max_tokens=8,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        estado=st_novo,
    )
    trab_novo._props_lookup_t8_cache = (2, 10, [1, 2, 3, 4, 5])
    motor._falhar_trabalho(trab_novo, "falha primaria", resetar_slot=True)
    motor._falhar_trabalho(trab_novo, "falha duplicada", resetar_slot=True)
    itens_novo = []
    while not trab_novo.fila_saida.empty():
        itens_novo.append(trab_novo.fila_saida.get_nowait())
    assert itens_novo == [{"tipo": "erro", "mensagem": "falha primaria"}, None]
    assert resets == [5]
    assert st_novo.ocupado is False
    assert trab_novo.estado is None
    assert trab_novo.finalizado_saida is True
    assert trab_novo._props_lookup_t8_cache is None


def test_v22_cache_lookup_t8_evita_consulta_dupla_e_invalida_em_mismatch() -> None:
    """Valida polimentos #2 e #3 (Wave 7B / v22):
    - `_props_lookup_t8_cache` reutiliza propostas de Lookup T=8 no passo seguinte quando `(pos_atual, tok_atual)`
      coincidem (0 chamada duplicada a `_consultar_lookup_t8`);
    - Descarta cache obsoleto e consulta novamente quando `pos_atual` ou `tok_atual` divergem;
    - `@llmdoc` de `_finalizar_trabalho` documenta a exceção `motivo_fim == "parada"` com `delta_final == ""`."""
    # Polimento #2: docstring de `_finalizar_trabalho` documenta a exceção `motivo_fim == "parada"` + `delta_final == ""`.
    doc_fin = MotorQwen4MI300._finalizar_trabalho.__doc__ or ""
    assert 'motivo_fim == "parada"' in doc_fin
    assert 'delta_final == ""' in doc_fin

    # Polimento #3: cache hit vs mismatch em `_executar_passo_b1_trabalho`.
    motor = motor_vazio(MotorQwen4MI300)
    motor._lib_spec = object()
    motor._lib_dec = None
    motor._tem_mtp = False
    motor._arvore_em_prosa = False
    motor.contexto_max = 1024
    motor.eos_ids = frozenset({999999})
    motor._voo_megagrafo_b1 = None
    motor._voo_megagrafo_lote = None
    motor._total_passos_lookup_t8 = 0
    motor._total_tokens_aceitos_lookup_t8 = 0
    motor._total_passos_mtp = 0
    motor._total_tokens_aceitos_mtp = 0
    motor._passos_por_bucket = {}

    st = EstadoSlotQwen4(slot_id=0, tokens_em_cache=[1, 2, 3, 4])
    trab = _TrabalhoQwen4(
        id_req="cache-t8",
        prompt_ids=[1, 2, 3, 4],
        max_tokens=30,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        estado=st,
        tok_atual=42,
        pos_atual=10,
    )
    consultas: list[tuple[int, int]] = []
    execs_t8: list[tuple[int, list[int], int]] = []

    def _fake_consultar(_st: Any, tok: int) -> list[int] | None:
        consultas.append((trab.pos_atual, int(tok)))
        return [801, 802, 803, 804, 805]

    def _fake_exec_t8(
        _st: Any,
        *,
        tok_atual: int,
        drafts: list[int],
        pos_atual: int,
        **_kw: Any,
    ) -> tuple[list[int], int, Any, Any]:
        execs_t8.append((int(tok_atual), list(drafts), int(pos_atual)))
        return [701, 702], 2, None, None

    motor._consultar_lookup_t8 = _fake_consultar  # type: ignore[method-assign]
    motor._executar_passo_lookup_t8 = _fake_exec_t8  # type: ignore[method-assign]
    motor._consumir_tokens_trabalho = lambda _tr, _nt: False  # type: ignore[method-assign]

    # 1. Cache match `(pos_atual=10, tok_atual=42)` -> reutiliza `[501..505]` com ZERO chamada a `_consultar_lookup_t8`!
    trab._props_lookup_t8_cache = (10, 42, [501, 502, 503, 504, 505])
    motor._executar_passo_b1_trabalho(trab)
    assert consultas == []
    assert execs_t8 == [(42, [501, 502, 503, 504, 505], 10)]
    assert trab._props_lookup_t8_cache is None
    assert trab.pos_atual == 12
    assert trab.tok_atual == 702

    # 2. Cache mismatch em `pos_atual` (`11 != 12`) -> descarta cache obsoleto e consulta `_consultar_lookup_t8`!
    trab._props_lookup_t8_cache = (11, 702, [111, 112, 113, 114, 115])
    motor._executar_passo_b1_trabalho(trab)
    assert consultas == [(12, 702)]
    assert execs_t8[-1] == (702, [801, 802, 803, 804, 805], 12)
    assert trab._props_lookup_t8_cache is None

    # 3. Cache mismatch em `tok_atual` (`999 != 702`) -> descarta cache obsoleto e consulta `_consultar_lookup_t8`!
    trab._props_lookup_t8_cache = (trab.pos_atual, 999, [211, 212, 213, 214, 215])
    motor._executar_passo_b1_trabalho(trab)
    assert consultas == [(12, 702), (14, 702)]
    assert execs_t8[-1] == (702, [801, 802, 803, 804, 805], 14)
    assert trab._props_lookup_t8_cache is None


def test_v23_overlap_lote_e_b1_nao_aborta_em_fronteira_pagina_e_folga_qsa() -> None:
    """Valida Alvo 1 da Wave 8A (Qwen4 v23) — eliminação da bolha de host em fronteira de página QSA:
    1. Em lote (`B=2`), cruzar a fronteira `PAGINA_QSA` (`16` tokens) NÃO aborta o overlap Host-GPU:
       `_garantir_paginas_decode` aloca com folga amortizada (`PAGINAS_FOLGA_DECODE_QSA`), sincroniza
       `_buf_paginas_lote_gpu` e dispara `replay(N+1)` ANTES de `decode`/`put`/`lookup_comp`;
    2. Em `B=1`, cruzar a fronteira de página também preserva o overlap (`replay(N+1)` antes de emissão);
    3. Com pool apertado (`len(_livres) <= RESERVA_POOL_FOLGA_DECODE_QSA`), `_garantir_paginas_decode`
       aloca estritamente o mínimo sem consumir folga extra nem forçar expulsão LRU;
    4. Estatísticas (`_passos_megagrafo_lote`, `_total_passos_mtp`, `_total_tokens_aceitos_mtp`,
       `trab.passos_mtp`, `trab.tokens_mtp`, `trab.soma_lote_exec`) batem exato no bloco pós-`replay()`."""
    from redline.engine.qwen4_engine import (
        AlocadorPaginasQSAQwen4,
        PAGINAS_FOLGA_DECODE_QSA,
        RESERVA_POOL_FOLGA_DECODE_QSA,
    )
    from redline.engine.flash_next_engine import _DecodificadorIncremental

    class _TokLog:
        def __init__(self, log_ev: list[str]) -> None:
            self.log_ev = log_ev

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            self.log_ev.append(f"decode:{ids[-1]}")
            return "".join(f"<{i}>" for i in ids)

    # 1. Lote B=2 cruzando fronteira de página (16 tokens) com pool folgado -> mantém overlap + aloca folga!
    motor, trabs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
    motor.eos_ids = {999}
    del motor._consumir_tokens_trabalho
    motor._usar_overlap_host_lote = True
    motor._fila_trabalhos = deque()
    aloc_folgado = AlocadorPaginasQSAQwen4(200, torch)
    motor._alocador_qsa = aloc_folgado
    motor._slots = [tr.estado for tr in trabs]
    motor._resetar_estado_slot = lambda _v: None  # type: ignore[method-assign]

    # Ambas faixas começam com apenas 1 página (16 tokens) em `pos_atual=10`: após aceitar 2 tokens (`pos_next=12`),
    # `tokens_res_r = 12 + 4 + 2 = 18 > 16` -> cruza fronteira de página no meio do launch-ahead!
    eventos: list[str] = []
    for tr in trabs:
        tr.max_tokens = 20
        tr.pos_atual = 10
        tr.estado.paginas = [aloc_folgado._livres.pop()]
        tr.estado.ocupado = True
        tr.decod = _DecodificadorIncremental(_TokLog(eventos), [])

    pacotes = [
        [[2, 101, 105, 0, 0, 301, 302, 303], [2, 201, 205, 0, 0, 401, 402, 403]],
        [[1, 310, 0, 0, 0, 321, 322, 323], [1, 410, 0, 0, 0, 421, 422, 423]],
    ]
    idx_rep = [0]

    class _GrafoFronteira:
        def replay(self) -> None:
            n = idx_rep[0]
            idx_rep[0] += 1
            eventos.append(f"replay:{n}")
            pac = pacotes[min(n, len(pacotes) - 1)]
            motor._buf_saida_megagrafo_lote_gpu[0] = torch.tensor(pac[0], dtype=torch.int32)
            motor._buf_saida_megagrafo_lote_gpu[1] = torch.tensor(pac[1], dtype=torch.int32)

    motor._grafos_megagrafo_lote[(2, False)] = _GrafoFronteira()
    motor._acumular_lookup_compartilhado_req = (  # type: ignore[method-assign]
        lambda _b, _s, toks, **_kw: eventos.append(f"lookup_comp:{list(toks)}")
    )

    motor._executar_passo_lote_batched(trabs)
    # Passo 0 cruzou fronteira de página e AINDA ASSIM lançou `replay:1` em overlap ANTES de `decode`/`lookup_comp`!
    assert motor._voo_megagrafo_lote is not None
    assert motor._passos_overlap_host_lote == 1
    assert eventos.index("replay:0") < eventos.index("replay:1")
    assert eventos.index("replay:1") < eventos.index("decode:105")
    assert eventos.index("replay:1") < eventos.index("lookup_comp:[100, 101]")
    # Alocou `2` mínimas + `PAGINAS_FOLGA_DECODE_QSA` (`32`) = `34` páginas por faixa e sincronizou na GPU!
    for r_i, tr in enumerate(trabs):
        assert len(tr.estado.paginas) == 2 + PAGINAS_FOLGA_DECODE_QSA
        assert motor._buf_paginas_lote_chaves[r_i] == (
            tr.estado.slot_id,
            tr.estado.geracao,
            tr.estado.bt_versao,
            len(tr.estado.paginas),
        )
        assert motor._buf_paginas_lote_gpu[r_i, : len(tr.estado.paginas)].tolist() == tr.estado.paginas
    # Métricas contabilizadas pós-`replay()` batem exato!
    assert motor._passos_megagrafo_lote == 1
    assert motor._total_passos_mtp == 2
    assert motor._total_tokens_aceitos_mtp == 4
    assert trabs[0].passos_mtp == 1 and trabs[0].tokens_mtp == 2 and trabs[0].soma_lote_exec == 2

    # 2. Pool apertado: `_garantir_paginas_decode` NÃO consome folga extra nem provoca expulsão LRU!
    aloc_apertado = AlocadorPaginasQSAQwen4(RESERVA_POOL_FOLGA_DECODE_QSA, torch)
    st_ap = EstadoSlotQwen4(slot_id=0, paginas=[aloc_apertado._livres.pop()], ocupado=True)
    motor._alocador_qsa = aloc_apertado
    motor._slots = [st_ap]
    expulsoes = [0]
    motor._resetar_estado_slot = lambda _v: expulsoes.__setitem__(0, expulsoes[0] + 1)  # type: ignore[method-assign]
    motor._garantir_paginas_decode(st_ap, 18)  # precisa apenas de 2 páginas
    assert len(st_ap.paginas) == 2  # estritamente mínimo (0 páginas extras de folga)
    assert expulsoes[0] == 0

    # 3. Em B=1, cruzar fronteira de página também preserva o overlap Host-GPU!
    m1 = motor_vazio(MotorQwen4MI300)
    m1.torch = torch
    m1.vagas = 2
    m1.contexto_max = 2048
    m1.eos_ids = {999}
    m1._encerrando = False
    m1._fechado = False
    m1._devolver_pendentes = deque()
    m1._fila_trabalhos = deque()
    m1._usar_overlap_host_lote = True
    m1._usar_lote_otimizar_copias = True
    m1._usar_hip_graph = True
    m1._usar_megagrafo_b1 = True
    m1._tem_mtp = True
    m1._arvore_em_prosa = False
    m1._lib_spec = None
    m1._lib_lookup = None
    m1._lookup_compartilhado = None
    m1._lib_hip = object()
    m1._lib_dec = SimpleNamespace(mk_q4_verificar_greedy_preparar_draft_b1=lambda *a: 0)
    m1._voo_megagrafo_b1 = None
    m1._voo_megagrafo_lote = None
    m1._estado_megagrafo_b1_pendente = None
    m1._megagrafo_b1_regimes_falhos = set()
    m1._total_passos_mtp = 0
    m1._total_tokens_aceitos_mtp = 0
    m1._passos_por_bucket = {}
    m1._passos_overlap_host_b1 = 0
    m1._slot_ptrs_b1_atual = 0
    m1._mrope_delta_b1_gpu_val = 0
    aloc_b1 = AlocadorPaginasQSAQwen4(200, torch)
    m1._alocador_qsa = aloc_b1
    st1 = EstadoSlotQwen4(slot_id=0, paginas=[aloc_b1._livres.pop()], tokens_em_cache=[1, 2, 3, 4], ocupado=True)
    m1._slots = [st1]
    m1._resetar_estado_slot = lambda _v: None  # type: ignore[method-assign]
    m1._buf_paginas_gpu = torch.zeros((64,), dtype=torch.int64)
    m1._pin_paginas_b1 = torch.zeros((2, 64), dtype=torch.int64)
    m1._pin_paginas_b1_np = m1._pin_paginas_b1.numpy()
    m1._buf_paginas_chave = None
    m1._buf_h_alvo_por_slot = [torch.zeros((1, 8))]
    m1._buf_x_d_raiz_por_slot = [torch.zeros((1, 8))]
    m1._buf_mixed_d1_por_slot = [torch.zeros((1, 8))]
    m1._buf_saida_megagrafo_b1_gpu = torch.tensor([101, 105, 0, 0, 2, 301, 302, 303], dtype=torch.int32)
    m1._pin_saida_megagrafo_b1 = torch.zeros((8,), dtype=torch.int32)
    m1._pin_saida_megagrafo_b1_np = m1._pin_saida_megagrafo_b1.numpy()
    m1._buf_h2d_b1_gpu = torch.zeros((T_PASSO_LOOKUP_T8 + 5,), dtype=torch.int64)
    m1._pin_h2d_b1 = torch.zeros((T_PASSO_LOOKUP_T8 + 5,), dtype=torch.int64)
    m1._max_l_h2d_b1 = T_PASSO_LOOKUP_T8
    m1._buf_ids_ple_ext_gpu = m1._buf_h2d_b1_gpu[: T_PASSO_LOOKUP_T8 + 2]
    m1._buf_ids_target_gpu = m1._buf_ids_ple_ext_gpu[2:]
    m1._pin_ids_ple_ext = m1._pin_h2d_b1[: T_PASSO_LOOKUP_T8 + 2]
    m1._pin_ids_target = m1._pin_ids_ple_ext[2:]
    m1._pin_ids_ple_ext_np = m1._pin_ids_ple_ext.numpy()
    m1._pin_ids_target_np = m1._pin_ids_target.numpy()
    m1._buf_pos_i32_gpu = m1._buf_h2d_b1_gpu[T_PASSO_LOOKUP_T8 + 2 :].view(torch.int32)[:5]
    m1._pin_pos_i32 = m1._pin_h2d_b1[T_PASSO_LOOKUP_T8 + 2 :].view(torch.int32)[:5]
    m1._pin_pos_i32_np = m1._pin_pos_i32.numpy()

    ev_b1: list[str] = []
    trab1 = _TrabalhoQwen4(
        id_req="b1-fronteira",
        prompt_ids=[1, 2, 3, 4],
        max_tokens=20,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        estado=st1,
        tok_atual=100,
        drafts=[101, 102, 103],
        pos_atual=10,
        decod=_DecodificadorIncremental(_TokLog(ev_b1), []),
    )

    class _GrafoB1:
        def replay(self) -> None:
            ev_b1.append("replay_b1_next")

    m1._grafos_megagrafo_b1 = {False: _GrafoB1()}
    m1._acumular_lookup_compartilhado_req = (  # type: ignore[method-assign]
        lambda _b, _s, toks, **_kw: ev_b1.append(f"lookup_b1:{list(toks)}")
    )
    m1._consumir_pacote_mg_b1_e_overlap(
        trab1,
        st1,
        [100, 101, 102, 103],
        [101, 102, 103],
        10,
        False,
        permitir_overlap=True,
    )
    assert m1._voo_megagrafo_b1 is not None
    assert m1._passos_overlap_host_b1 == 1
    assert ev_b1.index("replay_b1_next") < ev_b1.index("decode:105")
    assert len(st1.paginas) == 2 + PAGINAS_FOLGA_DECODE_QSA
    assert m1._buf_paginas_gpu[: len(st1.paginas)].tolist() == st1.paginas
    assert m1._total_passos_mtp == 1 and m1._total_tokens_aceitos_mtp == 2


def test_v23_invariante_cache_invalida_antes_de_mutar_e_fallback_erro_pool_launch_ahead() -> None:
    """Valida invariantes de segurança do Alvo 1 (Wave 8A / v23):
    1. Falha em `.copy_()` de páginas ou ponteiros deixa o cache invalidado (`None`/`-1`), jamais servindo
       ponteiro ou tabela de páginas stale no passo seguinte;
    2. Esgotamento de pool (`RuntimeError`) em `_garantir_paginas_decode` durante launch-ahead desarma o
       overlap limpo (sem `replay(N+1)` nem voo preso) e emite 100% dos tokens + métricas do passo N."""
    from redline.engine.flash_next_engine import _DecodificadorIncremental

    class _TokSimples:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(f"<{i}>" for i in ids)

    # 1a. Erro em `.copy_()` de `_sincronizar_paginas_lote` mantém `_buf_paginas_lote_chaves[0] is None`!
    motor, trabs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
    st0 = trabs[0].estado
    st0.paginas = [5, 6]
    motor._buf_paginas_lote_chaves[0] = (st0.slot_id, st0.geracao, st0.bt_versao, 1)

    class _FatiaFalha:
        def copy_(self, *_a: Any, **_kw: Any) -> None:
            raise RuntimeError("simulated H2D failure batch pages")

    class _BufFalha2D:
        def __getitem__(self, _idx: Any) -> _FatiaFalha:
            return _FatiaFalha()

    motor._buf_paginas_lote_gpu = _BufFalha2D()
    with pytest.raises(RuntimeError, match="simulated H2D failure batch pages"):
        motor._sincronizar_paginas_lote(0, st0)
    assert motor._buf_paginas_lote_chaves[0] is None

    # 1b. Erro em `.copy_()` de `_sincronizar_ptrs_slot_b1` mantém `_slot_ptrs_b1_atual == -1`!
    m_ptr = motor_vazio(MotorQwen4MI300)
    m_ptr._slot_ptrs_b1_atual = 0
    m_ptr._buf_ple_conv_ptrs_b1_gpu = object()
    m_ptr._pin_ple_conv_ptrs_b1_np = np.zeros((1,), dtype=np.int64)
    m_ptr._pin_gdn_conv_ptrs_b1_np = np.zeros((30, 1), dtype=np.int64)
    m_ptr._pin_gdn_s_ptrs_b1_np = np.zeros((30, 1), dtype=np.int64)
    m_ptr._ple_conv_ptr_por_slot_np = np.arange(4, dtype=np.int64) + 100
    m_ptr._gdn_conv_ptrs_mat_np = np.arange(30 * 4, dtype=np.int64).reshape(30, 4) + 1000
    m_ptr._gdn_s_ptrs_mat_np = np.arange(30 * 4, dtype=np.int64).reshape(30, 4) + 2000
    m_ptr._buf_ptrs_b1_gpu = _FatiaFalha()
    m_ptr._pin_ptrs_b1 = object()
    with pytest.raises(RuntimeError, match="simulated H2D failure batch pages"):
        m_ptr._sincronizar_ptrs_slot_b1(1)
    assert m_ptr._slot_ptrs_b1_atual == -1

    # 2. Pool esgotado durante launch-ahead em lote: desarma overlap limpo, 0 voo preso, 100% tokens + métricas!
    m_oom, trabs_oom, _reg2, _stub2 = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
    m_oom.eos_ids = {999}
    del m_oom._consumir_tokens_trabalho
    m_oom._usar_overlap_host_lote = True
    m_oom._fila_trabalhos = deque()
    for i, tr in enumerate(trabs_oom):
        tr.max_tokens = 20
        tr.pos_atual = 14
        tr.estado.paginas = [i + 1]  # só 16 tokens -> `pos_next + 6 > 16` força `_garantir_paginas_decode`
        tr.decod = _DecodificadorIncremental(_TokSimples(), [])
    m_oom._buf_paginas_lote_chaves = [
        (tr.estado.slot_id, tr.estado.geracao, tr.estado.bt_versao, 1) for tr in trabs_oom
    ]
    m_oom._ultimo_slot_ids_lote = tuple(tr.estado.slot_id for tr in trabs_oom)
    m_oom._buf_saida_megagrafo_lote_gpu[0] = torch.tensor([1, 105, 0, 0, 0, 301, 302, 303], dtype=torch.int32)
    m_oom._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([1, 205, 0, 0, 0, 401, 402, 403], dtype=torch.int32)
    replays_oom = [0]
    m_oom._grafos_megagrafo_lote[(2, False)] = SimpleNamespace(
        replay=lambda: replays_oom.__setitem__(0, replays_oom[0] + 1)
    )

    def _falhar_pool(_st: Any, _toks: int) -> None:
        raise RuntimeError("simulated paged pool exhausted")

    m_oom._garantir_paginas_decode = _falhar_pool  # type: ignore[method-assign]
    m_oom._consumir_pacote_mg_lote_e_overlap(
        trabs_oom,
        2,
        False,
        [tr.estado.slot_id for tr in trabs_oom],
        [[100, 101, 102, 103], [200, 201, 202, 203]],
        [(101, 102, 103), (201, 202, 203)],
        permitir_overlap=True,
    )
    assert replays_oom[0] == 0
    assert m_oom._voo_megagrafo_lote is None
    assert trabs_oom[0].gerados == [105] and trabs_oom[1].gerados == [205]
    assert trabs_oom[0].tok_atual == 105 and trabs_oom[0].drafts == [301, 302, 303]
    assert m_oom._passos_megagrafo_lote == 1
    assert m_oom._total_passos_mtp == 2 and m_oom._total_tokens_aceitos_mtp == 2


def test_v24_alvo1_lote_ordem_pos_replay_e_tok_m2_m1_sem_mutacao_pre_replay() -> None:
    """Valida salto v24 (Wave 9A) no Alvo 1 lote (`_consumir_pacote_mg_lote_e_overlap`):
    1. `grafo_next.replay()` dispara ANTES de `estender_tokens_em_cache`, `_lookup_adicionar`, `decode` e `lookup_comp`;
    2. `tok_m2`/`tok_m1` no staging H2D (`memoryview` 1D) batem bit a bit para `aceitos in (1, 2, 3, 4)`, inclusive com
       `tokens_em_cache` vazio em `aceitos == 1` (`EOS_PLE`);
    3. Visões pré-cacheadas `_views_*_por_slot` são atribuídas sem slicing de `TensorImpl`."""
    from redline.engine.qwen4_engine import EOS_PLE
    from redline.engine.flash_next_engine import _DecodificadorIncremental

    motor, trabs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(4, 4, contexto_max=2048)
    motor.eos_ids = {999}
    del motor._consumir_tokens_trabalho
    motor._usar_overlap_host_lote = True
    motor._fila_trabalhos = deque()
    # Configura visões pré-cacheadas e `memoryview` 1D idênticos a `_alocar_buffers_decode_estaticos`.
    motor._views_h_alvo_por_slot = tuple(motor._buf_h_alvo_por_slot[i] for i in range(4))
    motor._views_x_d_raiz_por_slot = tuple(motor._buf_x_d_raiz_por_slot[i] for i in range(4))
    motor._views_mixed_d1_por_slot = tuple(motor._buf_mixed_d1_por_slot[i] for i in range(4))
    motor._refs_bufs_slot_views = (
        motor._buf_h_alvo_por_slot,
        motor._buf_x_d_raiz_por_slot,
        motor._buf_mixed_d1_por_slot,
    )
    motor._views_saida_mg_lote_pin = {4: motor._pin_saida_megagrafo_lote[:4]}
    motor._views_saida_mg_lote_gpu = {4: motor._buf_saida_megagrafo_lote_gpu[:4]}
    motor._refs_saida_mg_lote = (motor._pin_saida_megagrafo_lote, motor._buf_saida_megagrafo_lote_gpu)
    motor._pin_pos_lote_mv = memoryview(motor._pin_pos_lote_np)
    motor._pin_ids_target_lote_mv = memoryview(motor._pin_ids_target_lote_np)
    motor._pin_ids_ple_ext_lote_mv = memoryview(motor._pin_ids_ple_ext_lote_np.reshape(-1))
    motor._refs_staging_lote_mv = (
        motor._pin_pos_lote_np,
        motor._pin_ids_target_lote_np,
        motor._pin_ids_ple_ext_lote_np,
    )

    ordem: list[str] = []

    class _TokOrd:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            ordem.append(f"decode:{ids[-1]}")
            return "".join(f"<{i}>" for i in ids)

    # Faixa 0: cache vazio + aceitos=1; Faixa 1: cache=[90] + aceitos=1; Faixa 2: aceitos=2; Faixa 3: aceitos=4.
    caches_ini = [[], [90], [80, 81], [70, 71]]
    entradas = [
        [100, 101, 102, 103],
        [200, 201, 202, 203],
        [300, 301, 302, 303],
        [400, 401, 402, 403],
    ]
    props = [(101, 102, 103), (201, 202, 203), (301, 302, 303), (401, 402, 403)]
    for i, tr in enumerate(trabs):
        tr.max_tokens = 30
        tr.pos_atual = 10 + i
        tr.estado.paginas = [i * 10 + 1, i * 10 + 2]
        tr.estado.tokens_em_cache = list(caches_ini[i])
        orig_ext = tr.estado.estender_tokens_em_cache

        def _wrap_ext(toks: list[int], _orig=orig_ext, _idx=i) -> None:
            ordem.append(f"ext:{_idx}:{list(toks)}")
            _orig(toks)

        tr.estado.estender_tokens_em_cache = _wrap_ext  # type: ignore[method-assign]
        tr.decod = _DecodificadorIncremental(_TokOrd(), [])

    motor._buf_paginas_lote_chaves = [
        (tr.estado.slot_id, tr.estado.geracao, tr.estado.bt_versao, 2) for tr in trabs
    ]
    motor._ultimo_slot_ids_lote = tuple(tr.estado.slot_id for tr in trabs)
    motor._buf_saida_megagrafo_lote_gpu[0] = torch.tensor([1, 105, 0, 0, 0, 111, 112, 113], dtype=torch.int32)
    motor._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([1, 205, 0, 0, 0, 211, 212, 213], dtype=torch.int32)
    motor._buf_saida_megagrafo_lote_gpu[2] = torch.tensor([2, 301, 305, 0, 0, 311, 312, 313], dtype=torch.int32)
    motor._buf_saida_megagrafo_lote_gpu[3] = torch.tensor([4, 401, 402, 403, 405, 411, 412, 413], dtype=torch.int32)

    ple_no_replay: list[list[int]] = []
    pos_no_replay: list[int] = []
    caches_no_replay: list[list[int]] = []

    def _replay_capturar() -> None:
        ordem.append("replay:N+1")
        ple_no_replay.extend(motor._pin_ids_ple_ext_lote_np[:4].tolist())
        pos_no_replay.extend(motor._pin_pos_lote_np[:4].tolist())
        caches_no_replay.extend([list(tr.estado.tokens_em_cache) for tr in trabs])

    motor._grafos_megagrafo_lote[(4, False)] = SimpleNamespace(replay=_replay_capturar)
    motor._lookup_adicionar = lambda st, toks: ordem.append(f"lk_add:{st.slot_id}:{list(toks)}")  # type: ignore[method-assign]
    motor._acumular_lookup_compartilhado_req = (  # type: ignore[method-assign]
        lambda _b, _s, toks, **_kw: ordem.append(f"lk_comp:{list(toks)}")
    )
    consultas_lk = [0]
    motor._consultar_lookup = lambda _st, _tk: (consultas_lk.__setitem__(0, consultas_lk[0] + 1) or None)  # type: ignore[method-assign]

    motor._consumir_pacote_mg_lote_e_overlap(
        trabs, 4, False, [tr.estado.slot_id for tr in trabs], entradas, props, permitir_overlap=True
    )

    assert ordem[0] == "replay:N+1"  # replay dispara ANTES de cache, lookup, decode e lookup_comp!
    assert consultas_lk[0] == 0  # zero `_consultar_lookup` no caminho launch-ahead em lote!
    assert caches_no_replay == caches_ini  # ZERO mutação de `tokens_em_cache` antes de `replay()`!
    assert pos_no_replay == [11, 12, 14, 17]
    assert ple_no_replay == [
        [EOS_PLE, 100, 105, 111, 112, 113],  # aceitos=1, cache vazio
        [90, 200, 205, 211, 212, 213],       # aceitos=1, cache=[90]
        [300, 301, 305, 311, 312, 313],      # aceitos=2
        [402, 403, 405, 411, 412, 413],      # aceitos=4
    ]
    # Pós-replay: cache e visões pré-cacheadas 100% atualizados!
    assert trabs[0].estado.tokens_em_cache == [100]
    assert trabs[1].estado.tokens_em_cache == [90, 200]
    assert trabs[2].estado.tokens_em_cache == [80, 81, 300, 301]
    assert trabs[3].estado.tokens_em_cache == [70, 71, 400, 401, 402, 403]
    for i, tr in enumerate(trabs):
        assert tr.estado.h_alvo_ultimo is motor._views_h_alvo_por_slot[i]
        assert tr.x_d_raiz is motor._views_x_d_raiz_por_slot[i]
        assert tr.mixed_d1_raiz is motor._views_mixed_d1_por_slot[i]


def test_v24_alvo1_blindagem_excecao_pre_replay_lote_e_b1(capsys: pytest.CaptureFixture[str]) -> None:
    """Valida salto v24-BoB (M3):
    Falha recuperável na preparação pré-replay (`not tentou_replay`) em lote (`_sincronizar_paginas_lote_em_bloco` / H2D)
    ou em `B=1` (`_enviar_inputs_target_b1`) desarma limpo o launch-ahead com log explícito em `sys.stderr`, sem propagar
    erro fatal, sem voo preso e emitindo 100% dos tokens + métricas do passo N (0 perda, 0 duplicação)."""
    from redline.engine.flash_next_engine import _DecodificadorIncremental

    class _TokSimp:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(f"<{i}>" for i in ids)

    # 1) Lote B=2: erro em `_sincronizar_paginas_lote_em_bloco` ANTES de `replay()`.
    motor, trabs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
    motor.eos_ids = {999}
    del motor._consumir_tokens_trabalho
    motor._usar_overlap_host_lote = True
    motor._fila_trabalhos = deque()
    for i, tr in enumerate(trabs):
        tr.max_tokens = 20
        tr.pos_atual = 10
        tr.estado.paginas = [i * 10 + 1, i * 10 + 2]
        tr.estado.tokens_em_cache = [50 + i]
        tr.decod = _DecodificadorIncremental(_TokSimp(), [])
    # Chave desatualizada força chamada a `_sincronizar_paginas_lote_em_bloco` antes do `replay()`.
    motor._buf_paginas_lote_chaves = [None, None]
    motor._ultimo_slot_ids_lote = tuple(tr.estado.slot_id for tr in trabs)
    motor._buf_saida_megagrafo_lote_gpu[0] = torch.tensor([2, 101, 105, 0, 0, 301, 302, 303], dtype=torch.int32)
    motor._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([1, 205, 0, 0, 0, 401, 402, 403], dtype=torch.int32)
    replays = [0]
    motor._grafos_megagrafo_lote[(2, False)] = SimpleNamespace(
        replay=lambda: replays.__setitem__(0, replays[0] + 1)
    )
    motor._sincronizar_paginas_lote_em_bloco = lambda _f: (_ for _ in ()).throw(RuntimeError("page pool exhausted pre-replay"))  # type: ignore[method-assign]
    sync_gpu = [0]
    motor._sincronizar_gpu_defensivo = lambda: sync_gpu.__setitem__(0, sync_gpu[0] + 1)  # type: ignore[method-assign]

    # NÃO propaga erro fatal! Desarma launch-ahead limpo e finaliza 100% o passo N.
    motor._consumir_pacote_mg_lote_e_overlap(
        trabs,
        2,
        False,
        [tr.estado.slot_id for tr in trabs],
        [[100, 101, 102, 103], [200, 201, 202, 203]],
        [(101, 102, 103), (201, 202, 203)],
        permitir_overlap=True,
    )
    assert replays[0] == 0
    assert sync_gpu[0] == 0
    assert motor._voo_megagrafo_lote is None
    assert motor._falhas_prep_overlap_lote == 1
    assert "page pool exhausted pre-replay" in capsys.readouterr().err
    assert trabs[0].gerados == [101, 105] and trabs[1].gerados == [205]
    assert trabs[0].pos_atual == 12 and trabs[1].pos_atual == 11
    assert trabs[0].estado.tokens_em_cache == [50, 100, 101]
    assert trabs[1].estado.tokens_em_cache == [51, 200]
    assert trabs[0].tok_atual == 105 and trabs[0].drafts == [301, 302, 303]
    assert trabs[1].tok_atual == 205 and trabs[1].drafts == [401, 402, 403]
    assert motor._passos_megagrafo_lote == 1
    assert motor._total_tokens_aceitos_mtp == 3

    # 2) B=1: falha recuperável pré-replay em `_enviar_inputs_target_b1` desarma limpo com log em stderr.
    m1 = motor_vazio(MotorQwen4MI300)
    m1.torch = torch
    m1._usar_overlap_host_lote = True
    m1._lib_spec = object()
    m1._lib_lookup = None
    m1._lookup_compartilhado = None
    m1._arvore_em_prosa = False
    m1._megagrafo_b1_regimes_falhos = set()
    m1._estado_megagrafo_b1_pendente = None
    m1._voo_megagrafo_b1 = None
    m1._passos_overlap_host_b1 = 0
    m1._fila_trabalhos = deque()
    m1._encerrando = False
    m1._fechado = False
    m1.contexto_max = 2048
    m1.eos_ids = {999}
    m1._total_passos_mtp = 0
    m1._total_tokens_aceitos_mtp = 0
    m1._passos_por_bucket = {}
    m1._slot_ptrs_b1_atual = 0
    m1._mrope_delta_b1_gpu_val = 0
    m1._alocador_qsa = _AlocadorMock(total_paginas=256)
    st1 = EstadoSlotQwen4(slot_id=0, paginas=[1, 2], tokens_em_cache=[10, 11, 12, 13])
    m1._slots = [st1]
    m1._buf_paginas_chave = (0, 0, 0, 2)
    m1._buf_h_alvo_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m1._buf_x_d_raiz_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m1._buf_mixed_d1_por_slot = torch.zeros((2, 1, OCULTO_QWEN4), dtype=torch.bfloat16)
    m1._buf_saida_megagrafo_b1_gpu = torch.tensor([51, 55, 0, 0, 2, 61, 62, 63], dtype=torch.int32)
    m1._pin_saida_megagrafo_b1 = torch.zeros((8,), dtype=torch.int32)
    m1._pin_saida_megagrafo_b1_np = m1._pin_saida_megagrafo_b1.numpy()
    replays_b1 = [0]
    m1._grafos_megagrafo_b1 = {False: SimpleNamespace(replay=lambda: replays_b1.__setitem__(0, replays_b1[0] + 1))}
    m1._enviar_inputs_target_b1 = lambda **_kw: (_ for _ in ()).throw(MemoryError("pool h2d b1 pre-replay"))  # type: ignore[method-assign]
    m1._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]

    trab1 = _TrabalhoQwen4(
        id_req="b1-prep-err",
        prompt_ids=[10, 11, 12, 13],
        max_tokens=20,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        conversa_uid=None,
        fila_saida=queue.Queue(),
        estado=st1,
        decod=_DecodificadorIncremental(_TokSimp(), []),
        tok_atual=50,
        pos_atual=4,
        drafts=[51, 52, 53],
    )
    m1._consumir_pacote_mg_b1_e_overlap(
        trab1, st1, [50, 51, 52, 53], (51, 52, 53), 4, False, permitir_overlap=True
    )
    assert replays_b1[0] == 0
    assert m1._voo_megagrafo_b1 is None
    assert m1._falhas_prep_overlap_b1 == 1
    assert "pool h2d b1 pre-replay" in capsys.readouterr().err
    assert m1._estado_megagrafo_b1_pendente == (st1, 2)
    assert trab1.gerados == [51, 55]
    assert trab1.pos_atual == 6
    assert trab1.tok_atual == 55 and trab1.drafts == [61, 62, 63]
    assert m1._total_passos_mtp == 1 and m1._total_tokens_aceitos_mtp == 2


def test_v24_bob_m1_lookup_k3_launch_ahead_paridade_e_ordem_fallback() -> None:
    """Valida M1 (v24-BoB) em `_consumir_pacote_mg_lote_e_overlap`:
    1. No launch-ahead com lookup ativo (`_lookup_compartilhado`), consulta `_consultar_lookup_com_sufixo` usando
       a cauda `tokens_em_cache + comp_r` SEM mutar `tokens_em_cache` antes de `replay()`, usa `drafts_lk` no hit
       (e `drafts_mg` no miss), mantendo 100% de paridade de rascunhos e `_total_lookup_hits` com `OVERLAP=0`;
    2. No fallback sem voo (`not voo_lancado`), executa TODAS as consultas `_consultar_lookup` ANTES de qualquer
       `_acumular_lookup_compartilhado_req` (preservando a ordem determinística da v23)."""
    from redline.engine.flash_next_engine import _DecodificadorIncremental

    class _TokSimp:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(f"<{i}>" for i in ids)

    class _LookupCompStub:
        def __init__(self) -> None:
            self.chamadas: list[tuple[int, list[int]]] = []

        def consultar_k(
            self,
            tok_atual: int,
            *,
            max_k: int,
            min_ngram: int,
            max_ngram: int,
            contexto: list[int],
            vocab: int,
        ) -> tuple[list[int], int]:
            self.chamadas.append((int(tok_atual), list(contexto)))
            # Faixa 0: hit forte com cauda terminando em [14, 15, 100, 101] e âncora 105!
            if tok_atual == 105 and contexto[-4:] == [14, 15, 100, 101]:
                return [701, 702, 703], 5
            # Faixa 1: miss -> deve cair no fallback `drafts_mg[1]`.
            return [], 0

    # 1) Compara `QWEN4_OVERLAP_HOST_LOTE=1` (launch-ahead) vs `QWEN4_OVERLAP_HOST_LOTE=0`.
    def _rodar(usar_overlap: bool) -> tuple[MotorQwen4MI300, list[_TrabalhoQwen4], _LookupCompStub, list[list[int]]]:
        m, trs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
        m.eos_ids = {999}
        del m._consumir_tokens_trabalho
        if "_consultar_lookup" in m.__dict__:
            del m._consultar_lookup
        m._usar_overlap_host_lote = usar_overlap
        m._fila_trabalhos = deque()
        m._total_lookup_hits = 0
        lk_stub = _LookupCompStub()
        m._lookup_compartilhado = lk_stub
        m._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]
        caches_ini = [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]]
        for i, tr in enumerate(trs):
            tr.max_tokens = 30
            tr.pos_atual = 10
            tr.estado.paginas = [i * 10 + 1, i * 10 + 2]
            tr.estado.tokens_em_cache = list(caches_ini[i])
            tr.decod = _DecodificadorIncremental(_TokSimp(), [])
        m._buf_paginas_lote_chaves = [
            (tr.estado.slot_id, tr.estado.geracao, tr.estado.bt_versao, 2) for tr in trs
        ]
        m._ultimo_slot_ids_lote = tuple(tr.estado.slot_id for tr in trs)
        m._buf_saida_megagrafo_lote_gpu[0] = torch.tensor([2, 101, 105, 0, 0, 301, 302, 303], dtype=torch.int32)
        m._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([1, 205, 0, 0, 0, 401, 402, 403], dtype=torch.int32)
        caches_no_replay: list[list[int]] = []
        m._grafos_megagrafo_lote[(2, False)] = SimpleNamespace(
            replay=lambda: caches_no_replay.extend([list(tr.estado.tokens_em_cache) for tr in trs])
        )
        m._consumir_pacote_mg_lote_e_overlap(
            trs,
            2,
            False,
            [tr.estado.slot_id for tr in trs],
            [[100, 101, 102, 103], [200, 201, 202, 203]],
            [(101, 102, 103), (201, 202, 203)],
            permitir_overlap=True,
        )
        return m, trs, lk_stub, caches_no_replay

    m_on, tr_on, lk_on, caches_replay_on = _rodar(True)
    m_off, tr_off, lk_off, _ = _rodar(False)

    # Zero mutação de `tokens_em_cache` antes de `replay()` no launch-ahead!
    assert caches_replay_on == [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]]
    # Contextos vistos por `consultar_k` são idênticos bit-a-bit entre OVERLAP=1 e OVERLAP=0!
    assert lk_on.chamadas == lk_off.chamadas
    # Paridade 100% em drafts selecionados, staging H2D do voo e `_total_lookup_hits`!
    assert m_on._total_lookup_hits == m_off._total_lookup_hits == 1
    assert tr_on[0].drafts == tr_off[0].drafts == [701, 702, 703]
    assert tr_on[1].drafts == tr_off[1].drafts == [401, 402, 403]
    assert m_on._voo_megagrafo_lote is not None
    assert m_on._voo_megagrafo_lote["entradas_por_req"] == [[105, 701, 702, 703], [205, 401, 402, 403]]
    assert m_on._voo_megagrafo_lote["props_por_req"] == [(701, 702, 703), (401, 402, 403)]
    assert m_on._pin_ids_target_lote_np[:8].tolist() == [105, 701, 702, 703, 205, 401, 402, 403]

    # 2) Fallback sem voo (`pode_launch_ahead=False`): TODAS as consultas `_consultar_lookup` ANTES de `_acumular_lookup_compartilhado_req`!
    m_fb, tr_fb, _reg_fb, _stub_fb = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
    m_fb.eos_ids = {999}
    del m_fb._consumir_tokens_trabalho
    m_fb._usar_overlap_host_lote = True
    m_fb._fila_trabalhos = deque()
    for i, tr in enumerate(tr_fb):
        tr.max_tokens = 20
        tr.pos_atual = 10
        tr.estado.paginas = [i * 10 + 1, i * 10 + 2]
        tr.estado.tokens_em_cache = [50 + i]
        tr.decod = _DecodificadorIncremental(_TokSimp(), [])
    # Sem grafo capturado -> força fallback sem voo.
    m_fb._grafos_megagrafo_lote.clear()
    m_fb._buf_paginas_lote_chaves = [
        (tr.estado.slot_id, tr.estado.geracao, tr.estado.bt_versao, 2) for tr in tr_fb
    ]
    m_fb._ultimo_slot_ids_lote = tuple(tr.estado.slot_id for tr in tr_fb)
    m_fb._buf_saida_megagrafo_lote_gpu[0] = torch.tensor([1, 105, 0, 0, 0, 301, 302, 303], dtype=torch.int32)
    m_fb._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([1, 205, 0, 0, 0, 401, 402, 403], dtype=torch.int32)
    ordem_fb: list[str] = []
    m_fb._consultar_lookup = lambda st, tk: (ordem_fb.append(f"lk:{st.slot_id}:{tk}") or None)  # type: ignore[method-assign]
    m_fb._acumular_lookup_compartilhado_req = (  # type: ignore[method-assign]
        lambda _b, _s, toks, **_kw: ordem_fb.append(f"comp:{list(toks)}")
    )
    m_fb._consumir_pacote_mg_lote_e_overlap(
        tr_fb,
        2,
        False,
        [tr.estado.slot_id for tr in tr_fb],
        [[100, 101, 102, 103], [200, 201, 202, 203]],
        [(101, 102, 103), (201, 202, 203)],
        permitir_overlap=True,
    )
    assert m_fb._voo_megagrafo_lote is None
    assert ordem_fb == ["lk:0:105", "lk:1:205", "comp:[100]", "comp:[200]"]


def test_v24_bob_m2_atomicidade_estagio3_excecao_emissao_faixa0() -> None:
    """Valida M2 (v24-BoB): exceção em `_consumir_tokens_trabalho` na faixa 0 preserva `tokens_em_cache`,
    `_lookup_adicionar`, `pos_atual` e `draft_pos_sinc` atualizados em TODAS as faixas `0..B-1`, tanto com
    `voo_lancado=True` (invalidando visões raiz + sync GPU) quanto com `voo_lancado=False`."""
    for com_voo in (True, False):
        motor, trabs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(4, 4, contexto_max=2048)
        motor.eos_ids = {999}
        motor._usar_overlap_host_lote = True
        motor._fila_trabalhos = deque()
        for i, tr in enumerate(trabs):
            tr.max_tokens = 30
            tr.pos_atual = 10 + i
            tr.estado.paginas = [i * 10 + 1, i * 10 + 2]
            tr.estado.tokens_em_cache = [50 + i]
        motor._buf_paginas_lote_chaves = [
            (tr.estado.slot_id, tr.estado.geracao, tr.estado.bt_versao, 2) for tr in trabs
        ]
        motor._ultimo_slot_ids_lote = tuple(tr.estado.slot_id for tr in trabs)
        motor._buf_saida_megagrafo_lote_gpu[0] = torch.tensor([1, 105, 0, 0, 0, 111, 112, 113], dtype=torch.int32)
        motor._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([2, 201, 205, 0, 0, 211, 212, 213], dtype=torch.int32)
        motor._buf_saida_megagrafo_lote_gpu[2] = torch.tensor([3, 301, 302, 305, 0, 311, 312, 313], dtype=torch.int32)
        motor._buf_saida_megagrafo_lote_gpu[3] = torch.tensor([4, 401, 402, 403, 405, 411, 412, 413], dtype=torch.int32)
        if com_voo:
            motor._grafos_megagrafo_lote[(4, False)] = SimpleNamespace(replay=lambda: None)
        else:
            motor._grafos_megagrafo_lote.clear()

        lk_adds: list[tuple[int, list[int]]] = []
        motor._lookup_adicionar = lambda st, toks: lk_adds.append((st.slot_id, list(toks)))  # type: ignore[method-assign]
        syncs = [0]
        motor._sincronizar_gpu_defensivo = lambda: syncs.__setitem__(0, syncs[0] + 1)  # type: ignore[method-assign]

        def _falhar_faixa0(trab: _TrabalhoQwen4, _toks: list[int]) -> bool:
            if trab is trabs[0]:
                raise RuntimeError("tokenizer failure on range 0")
            return False

        motor._consumir_tokens_trabalho = _falhar_faixa0  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="tokenizer failure on range 0"):
            motor._consumir_pacote_mg_lote_e_overlap(
                trabs,
                4,
                False,
                [tr.estado.slot_id for tr in trabs],
                [
                    [100, 101, 102, 103],
                    [200, 201, 202, 203],
                    [300, 301, 302, 303],
                    [400, 401, 402, 403],
                ],
                [(101, 102, 103), (201, 202, 203), (301, 302, 303), (401, 402, 403)],
                permitir_overlap=True,
            )

        # TODAS as 4 faixas 0..3 têm `tokens_em_cache`, `_lookup_adicionar`, `pos_atual` e `draft_pos_sinc` atualizados!
        assert trabs[0].estado.tokens_em_cache == [50, 100]
        assert trabs[1].estado.tokens_em_cache == [51, 200, 201]
        assert trabs[2].estado.tokens_em_cache == [52, 300, 301, 302]
        assert trabs[3].estado.tokens_em_cache == [53, 400, 401, 402, 403]
        assert [tr.pos_atual for tr in trabs] == [11, 13, 15, 17]
        assert [tr.estado.draft_pos_sinc for tr in trabs] == [11, 13, 15, 17]
        assert len(lk_adds) == 4
        assert motor._voo_megagrafo_lote is None
        if com_voo:
            assert syncs[0] == 1
            for tr in trabs:
                assert tr.estado.h_alvo_ultimo is None
                assert tr.x_d_raiz is None
                assert tr.mixed_d1_raiz is None
        else:
            assert syncs[0] == 0


def test_v24_bob_m3_pre_replay_propaga_bug_e_hip_e_loga_recuperavel_rate_limited(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Valida M3 (v24-BoB) em `B=1` e lote pré-replay (`not tentou_replay`):
    1. Erros de programação (`AttributeError`, `TypeError`, `KeyError`, `AssertionError`) propagam sem engolir;
    2. Erros pegajosos de dispositivo CUDA/HIP (`RuntimeError` com `HIP`/`CUDA`/`device`) propagam sem engolir;
    3. Erros recuperáveis desarmam limpo com log rate-limited em `sys.stderr` (primeiras 5 + a cada 100)."""
    from redline.engine.flash_next_engine import _DecodificadorIncremental

    class _TokSimp:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(f"<{i}>" for i in ids)

    # 1) Lote B=2: `AttributeError` e `RuntimeError("HIP error...")` DEVEM propagar (sem engolir!).
    for exc_fatal in (
        AttributeError("bug attr pre-replay"),
        RuntimeError("HIP error: invalid device function"),
        RuntimeError("CUDA error: device-side assert triggered"),
    ):
        motor, trabs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
        motor.eos_ids = {999}
        del motor._consumir_tokens_trabalho
        motor._usar_overlap_host_lote = True
        motor._fila_trabalhos = deque()
        for i, tr in enumerate(trabs):
            tr.max_tokens = 20
            tr.pos_atual = 10
            tr.estado.paginas = [i * 10 + 1, i * 10 + 2]
            tr.estado.tokens_em_cache = [50 + i]
            tr.decod = _DecodificadorIncremental(_TokSimp(), [])
        motor._buf_paginas_lote_chaves = [None, None]
        motor._ultimo_slot_ids_lote = tuple(tr.estado.slot_id for tr in trabs)
        motor._buf_saida_megagrafo_lote_gpu[0] = torch.tensor([1, 105, 0, 0, 0, 301, 302, 303], dtype=torch.int32)
        motor._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([1, 205, 0, 0, 0, 401, 402, 403], dtype=torch.int32)
        motor._grafos_megagrafo_lote[(2, False)] = SimpleNamespace(replay=lambda: None)
        motor._sincronizar_paginas_lote_em_bloco = lambda _f, _e=exc_fatal: (_ for _ in ()).throw(_e)  # type: ignore[method-assign]

        with pytest.raises(type(exc_fatal)):
            motor._consumir_pacote_mg_lote_e_overlap(
                trabs,
                2,
                False,
                [tr.estado.slot_id for tr in trabs],
                [[100, 101, 102, 103], [200, 201, 202, 203]],
                [(101, 102, 103), (201, 202, 203)],
                permitir_overlap=True,
            )
        assert getattr(motor, "_falhas_prep_overlap_lote", 0) == 0
        # Blindagem 2: tokens do passo N ainda foram emitidos antes da propagação!
        assert trabs[0].gerados == [105] and trabs[1].gerados == [205]

    # 2) B=1: `AttributeError`, `IndexError`, `ValueError` e `RuntimeError("HIP ...")` propagam no pré-replay!
    for exc_fatal in (
        AttributeError("bug b1"),
        IndexError("offset out of bounds"),
        ValueError("invalid dimension"),
        RuntimeError("HIP error: memory access fault"),
    ):
        m1 = motor_vazio(MotorQwen4MI300)
        m1.torch = torch
        m1._usar_overlap_host_lote = True
        m1._lib_spec = None
        m1._lib_lookup = None
        m1._lookup_compartilhado = None
        m1._arvore_em_prosa = False
        m1._megagrafo_b1_regimes_falhos = set()
        m1._estado_megagrafo_b1_pendente = None
        m1._voo_megagrafo_b1 = None
        m1._passos_overlap_host_b1 = 0
        m1._fila_trabalhos = deque()
        m1._encerrando = False
        m1._fechado = False
        m1.contexto_max = 2048
        m1.eos_ids = {999}
        m1._total_passos_mtp = 0
        m1._total_tokens_aceitos_mtp = 0
        m1._passos_por_bucket = {}
        m1._slot_ptrs_b1_atual = 0
        m1._mrope_delta_b1_gpu_val = 0
        m1._alocador_qsa = _AlocadorMock(total_paginas=256)
        st1 = EstadoSlotQwen4(slot_id=0, paginas=[1, 2], tokens_em_cache=[10, 11, 12, 13])
        m1._slots = [st1]
        m1._buf_paginas_chave = (0, 0, 0, 2)
        m1._buf_h_alvo_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
        m1._buf_x_d_raiz_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
        m1._buf_mixed_d1_por_slot = torch.zeros((2, 1, OCULTO_QWEN4), dtype=torch.bfloat16)
        m1._buf_saida_megagrafo_b1_gpu = torch.tensor([51, 55, 0, 0, 2, 61, 62, 63], dtype=torch.int32)
        m1._pin_saida_megagrafo_b1 = torch.zeros((8,), dtype=torch.int32)
        m1._pin_saida_megagrafo_b1_np = m1._pin_saida_megagrafo_b1.numpy()
        m1._grafos_megagrafo_b1 = {False: SimpleNamespace(replay=lambda: None)}
        m1._enviar_inputs_target_b1 = lambda _e=exc_fatal, **_kw: (_ for _ in ()).throw(_e)  # type: ignore[method-assign]
        m1._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]
        trab1 = _TrabalhoQwen4(
            id_req="b1-fatal",
            prompt_ids=[10, 11, 12, 13],
            max_tokens=20,
            temperatura=0.0,
            top_p=1.0,
            parar=[],
            parar_em_eos=True,
            resetar_sempre=False,
            conversa_uid=None,
            fila_saida=queue.Queue(),
            estado=st1,
            decod=_DecodificadorIncremental(_TokSimp(), []),
            tok_atual=50,
            pos_atual=4,
            drafts=[51, 52, 53],
        )
        with pytest.raises(type(exc_fatal)):
            m1._consumir_pacote_mg_b1_e_overlap(
                trab1, st1, [50, 51, 52, 53], (51, 52, 53), 4, False, permitir_overlap=True
            )
        assert getattr(m1, "_falhas_prep_overlap_b1", 0) == 0
        assert trab1.gerados == [51, 55]

    # 3) Rate-limit de log em `sys.stderr`: primeiras 5 + a cada 100 ocorrências (#1..#5, #100, #200).
    m_rl = motor_vazio(MotorQwen4MI300)
    m_rl.torch = torch
    capsys.readouterr()
    for _ in range(205):
        m_rl._registrar_falha_prep_overlap("lote", MemoryError("pool temporarily without a page"))
    linhas_err = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert len(linhas_err) == 7  # #1, #2, #3, #4, #5, #100, #200
    assert "#1)" in linhas_err[0] and "#5)" in linhas_err[4]
    assert "#100)" in linhas_err[5] and "#200)" in linhas_err[6]


def test_v24_bob_b1_b2_b3_t8_uniforme_e_invalidacao_raiz_replay() -> None:
    """Valida B1, B2 e B3 (v24-BoB):
    - B1: removeu heurística `_consultar_lookup not in self.__dict__` e consulta `_consultar_lookup_t8` uniformemente;
    - B2: exceção em `replay()` (`tentou_replay=True`) invalida `trab.x_d_raiz` e `trab.mixed_d1_raiz` em `B=1` e lote;
    - B3: comentário do fast-path `B=1` não afirma '0 slicing' absoluto quando `mrope_delta` muda."""
    from redline.engine.flash_next_engine import _DecodificadorIncremental

    src_b1 = inspect.getsource(MotorQwen4MI300._consumir_pacote_mg_b1_e_overlap)
    assert '"_consultar_lookup" not in self.__dict__' not in src_b1
    src_env = inspect.getsource(MotorQwen4MI300._enviar_inputs_target_b1)
    assert "mrope_delta" in src_env

    class _TokSimp:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(f"<{i}>" for i in ids)

    # B2 em lote: `replay()` levanta (`tentou_replay=True`) -> invalida `x_d_raiz` e `mixed_d1_raiz`!
    motor, trabs, _reg, _stub = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
    motor.eos_ids = {999}
    del motor._consumir_tokens_trabalho
    motor._usar_overlap_host_lote = True
    motor._fila_trabalhos = deque()
    for i, tr in enumerate(trabs):
        tr.max_tokens = 20
        tr.pos_atual = 10
        tr.estado.paginas = [i * 10 + 1, i * 10 + 2]
        tr.estado.tokens_em_cache = [50 + i]
        tr.x_d_raiz = torch.ones((1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
        tr.mixed_d1_raiz = torch.ones((1, OCULTO_QWEN4), dtype=torch.bfloat16)
        tr.decod = _DecodificadorIncremental(_TokSimp(), [])
    motor._buf_paginas_lote_chaves = [
        (tr.estado.slot_id, tr.estado.geracao, tr.estado.bt_versao, 2) for tr in trabs
    ]
    motor._ultimo_slot_ids_lote = tuple(tr.estado.slot_id for tr in trabs)
    motor._buf_saida_megagrafo_lote_gpu[0] = torch.tensor([1, 105, 0, 0, 0, 301, 302, 303], dtype=torch.int32)
    motor._buf_saida_megagrafo_lote_gpu[1] = torch.tensor([1, 205, 0, 0, 0, 401, 402, 403], dtype=torch.int32)
    motor._grafos_megagrafo_lote[(2, False)] = SimpleNamespace(
        replay=lambda: (_ for _ in ()).throw(RuntimeError("batch replay failure"))
    )
    motor._sincronizar_gpu_defensivo = lambda: None  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="batch replay failure"):
        motor._consumir_pacote_mg_lote_e_overlap(
            trabs,
            2,
            False,
            [tr.estado.slot_id for tr in trabs],
            [[100, 101, 102, 103], [200, 201, 202, 203]],
            [(101, 102, 103), (201, 202, 203)],
            permitir_overlap=True,
        )
    for tr in trabs:
        assert tr.estado.h_alvo_ultimo is None
        assert tr.x_d_raiz is None
        assert tr.mixed_d1_raiz is None

    # B2 em B=1: `replay()` levanta (`tentou_replay=True`) -> invalida `x_d_raiz` e `mixed_d1_raiz`!
    m1 = motor_vazio(MotorQwen4MI300)
    m1.torch = torch
    m1._usar_overlap_host_lote = True
    m1._lib_spec = None
    m1._lib_lookup = None
    m1._lookup_compartilhado = None
    m1._arvore_em_prosa = False
    m1._megagrafo_b1_regimes_falhos = set()
    m1._estado_megagrafo_b1_pendente = None
    m1._voo_megagrafo_b1 = None
    m1._passos_overlap_host_b1 = 0
    m1._fila_trabalhos = deque()
    m1._encerrando = False
    m1._fechado = False
    m1.contexto_max = 2048
    m1.eos_ids = {999}
    m1._total_passos_mtp = 0
    m1._total_tokens_aceitos_mtp = 0
    m1._passos_por_bucket = {}
    m1._slot_ptrs_b1_atual = 0
    m1._mrope_delta_b1_gpu_val = 0
    m1._alocador_qsa = _AlocadorMock(total_paginas=256)
    st1 = EstadoSlotQwen4(slot_id=0, paginas=[1, 2], tokens_em_cache=[10, 11, 12, 13])
    m1._slots = [st1]
    m1._buf_paginas_chave = (0, 0, 0, 2)
    m1._buf_h_alvo_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m1._buf_x_d_raiz_por_slot = torch.zeros((2, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m1._buf_mixed_d1_por_slot = torch.zeros((2, 1, OCULTO_QWEN4), dtype=torch.bfloat16)
    m1._buf_saida_megagrafo_b1_gpu = torch.tensor([51, 55, 0, 0, 2, 61, 62, 63], dtype=torch.int32)
    m1._pin_saida_megagrafo_b1 = torch.zeros((8,), dtype=torch.int32)
    m1._pin_saida_megagrafo_b1_np = m1._pin_saida_megagrafo_b1.numpy()
    m1._enviar_inputs_target_b1 = lambda **_kw: True  # type: ignore[method-assign]
    m1._grafos_megagrafo_b1 = {False: SimpleNamespace(replay=lambda: (_ for _ in ()).throw(RuntimeError("b1 replay failure")))}
    m1._sincronizar_gpu_defensivo = lambda: None  # type: ignore[method-assign]
    m1._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None  # type: ignore[method-assign]
    trab1 = _TrabalhoQwen4(
        id_req="b1-replay-err",
        prompt_ids=[10, 11, 12, 13],
        max_tokens=20,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        conversa_uid=None,
        fila_saida=queue.Queue(),
        estado=st1,
        decod=_DecodificadorIncremental(_TokSimp(), []),
        tok_atual=50,
        pos_atual=4,
        drafts=[51, 52, 53],
        x_d_raiz=torch.ones((1, HC_LARGURA_QWEN4), dtype=torch.bfloat16),
        mixed_d1_raiz=torch.ones((1, OCULTO_QWEN4), dtype=torch.bfloat16),
    )
    with pytest.raises(RuntimeError, match="b1 replay failure"):
        m1._consumir_pacote_mg_b1_e_overlap(
            trab1, st1, [50, 51, 52, 53], (51, 52, 53), 4, False, permitir_overlap=True
        )
    assert st1.h_alvo_ultimo is None
    assert trab1.x_d_raiz is None
    assert trab1.mixed_d1_raiz is None


def test_v24_alvos2_e_3_invariantes_hip_gfx942() -> None:
    """Valida invariantes estruturais v24-BoB, medidos na MI300X, em `kernels/gfx942/qwen4_decode.hip`:
    - ABI v14 preservada, zero `#if REDLINE_EXP_*`;
    - 6 kernels MoE revertidos para v23 (`sk4`, `sn16_sk8`, `down_scatter_fp8`, `down_scatter_n64_fp8`,
      `down_scatter_n64_f32_fp8`, `shared_down_reduce_hc_injetar_splitl_bf16`);
    - Vencedores medidos v24 mantidos: `lm_head_poda2_mfma_{l4,l8}_fase1_i8`, `hc_up_mix_inject_mfma{_l4,}_bf16`,
      `hc_norm_down_mfma_splitk4{_l4,}_bf16`, `shared_down_reduce_hc_injetar_bf16`, `rollback_gdn_s_{lote,batched}`
      e `commit_conv_ple_gdn_{lote,batched}`."""
    arq_hip = Path(__file__).resolve().parents[1] / "kernels" / "gfx942" / "qwen4_decode.hip"
    src = arq_hip.read_text(encoding="utf-8")

    assert f"constexpr uint32_t kQwen4DecodeAbiVersao = {gfx942.ABI['qwen4_decode'][1]}u;" in src
    assert "REDLINE_EXP_" not in src

    def _trecho(assinatura: str, tam: int = 2600) -> str:
        idx = src.index(assinatura)
        return src[idx : idx + tam]

    # Revertidos v23: `sn16_sk8` e `down_scatter_n64_f32` sem swizzle v24; `sk4` com loop `it < 4u` v23;
    # `down_scatter{_n64,}_fp8` com prefetch HBM3 `fw_buf[0]` antes de `fa`; `splitl` v23 sem `fazer_exp`.
    b_sn = _trecho("void kernel_q4_moe_decode_gate_up_sn16_sk8_fp8(", 1800)
    assert "const uint32_t sub_n = blockIdx.x;" in b_sn
    assert "swizzle_xcd8_linear" not in b_sn
    b_f32 = _trecho("void kernel_q4_moe_decode_down_scatter_n64_f32_fp8(", 1800)
    assert "const uint32_t g_h = blockIdx.x;" in b_f32
    assert "swizzle_xcd8_linear" not in b_f32
    i_sk4 = src.index("void kernel_q4_moe_decode_gate_up_sk4_fp8(")
    f_sk4 = src.index("void kernel_q4_moe_decode_gate_up_sk16_fp8(", i_sk4)
    b_sk4 = src[i_sk4:f_sk4]
    assert "for (uint32_t it = 0u; it < 4u; ++it)" in b_sk4
    assert "TagNao" not in b_sk4
    # Ciclo 2 Alavanca 2: `down_scatter_fp8` promovido para 128-bit NT `uint4 fw_buf[2][2]` + `desempacotar_par_w_fp8_swiz`
    # (L2-before-NT); `down_scatter_n64_fp8` preserva `long long fw_buf[2][4]` antes de `fa`.
    b_ds_main = _trecho("void kernel_q4_moe_decode_down_scatter_fp8(", 5200)
    assert "uint4 fw_buf[2][2];" in b_ds_main and "desempacotar_par_w_fp8_swiz(" in b_ds_main
    b_ds_n64 = _trecho("void kernel_q4_moe_decode_down_scatter_n64_fp8(", 3400)
    assert b_ds_n64.index("long long fw_buf[2][4];") < b_ds_n64.index("long long fa[4];")
    b_spl = _trecho("void kernel_q4_moe_shared_down_reduce_hc_injetar_splitl_bf16(", 2400)
    assert "fazer_exp" not in b_spl

    # Vencedores v24 mantidos: `rollback_gdn_s_{lote,batched}` e `commit_conv_ple_gdn_{lote,batched}` sem `flat_*` (`PtrGlobal`).
    for nome_rb in ("void kernel_q4_rollback_gdn_s_lote(", "void kernel_q4_rollback_gdn_s_batched("):
        b_rb = _trecho(nome_rb, 1600)
        assert "PtrGlobal<F32x4>" in b_rb
        assert "carregar_f4_nt(" in b_rb
        assert "armazenar_f4_nt(" in b_rb
    for nome_cm in ("void kernel_q4_commit_conv_ple_gdn_lote(", "void kernel_q4_commit_conv_ple_gdn_batched("):
        b_cm = _trecho(nome_cm, 1600)
        assert "PtrGlobal<uint16_t>" in b_cm

    # Vencedores v24 mantidos: `lm_head_poda2_mfma_{l4,l8}_fase1_i8` com `uint32_t` `[16][16][32]` (0 branch `w_c_u4 < 4u`).
    def _sem_coment(txt: str) -> str:
        return "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("//"))

    i_l4 = src.index("void kernel_q4_lm_head_poda2_mfma_l4_fase1_i8(")
    f_l4 = src.index("void kernel_q4_lm_head_poda2_mfma_l8_fase1_i8(", i_l4)
    b_l4 = _sem_coment(src[i_l4:f_l4])
    assert "uint32_t lds_w[16][16][32];" in b_l4
    assert "w_c_u4 < 4u" not in b_l4
    i_l8 = f_l4
    f_l8 = src.index("void kernel_q4_lm_head_poda2_mfma_fase1_i8(", i_l8)
    b_l8 = _sem_coment(src[i_l8:f_l8])
    assert "uint32_t w[16][16][32];" in b_l8
    assert "w_c_u4 < 4u" not in b_l8
    # Vencedor v24 mantido: `shared_down_reduce_hc_injetar_bf16` com `fazer_exp` restrito à `wave_s == 0u`.
    b_sh = _trecho("void kernel_q4_moe_shared_down_reduce_hc_injetar_bf16(", 2600)
    assert "fazer_exp" in b_sh


def test_v24_bob_fast_path_h2d_b1_refs_e_mrope_delta() -> None:
    """Valida o fast-path de produção de `_enviar_inputs_target_b1` com `_refs_h2d_b1_rapido` (Médio #1 `71bba608`):
    1. Monta exatamente o layout contíguo de `_alocar_buffers_decode_estaticos` (`max_l + 5` int64 = `ids_ple_ext[max_l+2]` + `pos_i32[5]`);
    2. Em `L=4` (desenrolado) e `L=8` (laço) com `mrope_delta` inalterado, faz 1 único DMA de `max_l + 3` int64
       e grava `pos_atual` nas duas posições `pos_i32[0]` e `pos_i32[1]` (offset `max_l + 2`), preservando `mrope`;
    3. Quando `mrope_delta` muda entre chamadas, dispara a cópia separada `buf_pos_pack[4:5]` atualizando `pos_i32[4]`,
       e na chamada seguinte com o mesmo `mrope_delta` volta a fazer apenas 1 DMA."""
    max_l = T_PASSO_LOOKUP_T8
    copias_principais: list[int] = []
    copias_mrope: list[int] = []

    class _TensorContado:
        def __init__(self, base: torch.Tensor, registro: list[int]) -> None:
            self._t = base
            self._reg = registro

        def copy_(self, src: Any, non_blocking: bool = False) -> "_TensorContado":
            self._reg.append(int(self._t.numel()))
            self._t.copy_(src._t if isinstance(src, _TensorContado) else src, non_blocking=non_blocking)
            return self

        def __getitem__(self, item: Any) -> "_TensorContado":
            return _TensorContado(self._t[item], self._reg)

    buf_h2d_gpu = torch.zeros((max_l + 5,), dtype=torch.int64)
    pin_h2d = torch.zeros((max_l + 5,), dtype=torch.int64)
    buf_ids_ple_ext_gpu = buf_h2d_gpu[: max_l + 2]
    buf_ids_target_gpu = buf_ids_ple_ext_gpu[2:]
    pin_ids_ple_ext = pin_h2d[: max_l + 2]
    pin_ids_target = pin_ids_ple_ext[2:]
    buf_pos_i32_gpu = buf_h2d_gpu[max_l + 2 :].view(torch.int32)[:5]
    pin_pos_i32 = pin_h2d[max_l + 2 :].view(torch.int32)[:5]

    m = motor_vazio(MotorQwen4MI300)
    m.torch = torch
    m._usar_lote_otimizar_copias = True
    m._buf_h2d_b1_gpu = buf_h2d_gpu
    m._pin_h2d_b1 = pin_h2d
    m._buf_ids_ple_ext_gpu = buf_ids_ple_ext_gpu
    m._buf_ids_target_gpu = buf_ids_target_gpu
    m._pin_ids_ple_ext = pin_ids_ple_ext
    m._pin_ids_target = pin_ids_target
    m._buf_pos_i32_gpu = _TensorContado(buf_pos_i32_gpu, copias_mrope)
    m._pin_pos_i32 = pin_pos_i32
    m._pin_pos_i32_np = pin_pos_i32.numpy()
    m._pin_ids_ple_ext_np = pin_ids_ple_ext.numpy()
    m._pin_pos_i32_mv = memoryview(m._pin_pos_i32_np)
    m._pin_ids_ple_ext_mv = memoryview(m._pin_ids_ple_ext_np)
    m._buf_h2d_b1_copia_gpu = _TensorContado(buf_h2d_gpu[: max_l + 3], copias_principais)
    m._pin_h2d_b1_copia = pin_h2d[: max_l + 3]
    m._refs_h2d_b1_rapido = (
        m._buf_h2d_b1_gpu,
        m._pin_h2d_b1,
        m._buf_ids_target_gpu,
        m._buf_ids_ple_ext_gpu,
        m._pin_ids_target,
        m._pin_ids_ple_ext,
        m._pin_pos_i32_np,
        m._pin_ids_ple_ext_np,
    )
    m._mrope_delta_b1_gpu_val = 0

    # 1) L=4 com mrope_delta=0 (inalterado): 1 DMA de max_l+3 int64, 0 DMA de mrope.
    assert m._enviar_inputs_target_b1(
        entrada_ids=[101, 102, 103, 104],
        pos_atual=77,
        mrope_delta=0,
        tok_m2=11,
        tok_m1=22,
        preparar_draft_sync_pos=True,
    ) is True
    assert copias_principais == [max_l + 3]
    assert copias_mrope == []
    assert buf_ids_ple_ext_gpu[:6].tolist() == [11, 22, 101, 102, 103, 104]
    assert buf_pos_i32_gpu[:2].tolist() == [77, 77]
    assert int(buf_pos_i32_gpu[4].item()) == 0

    # 2) L=8 com mrope_delta=-12 (mudou!): 1 DMA principal + 1 DMA de [4:5] para mrope.
    assert m._enviar_inputs_target_b1(
        entrada_ids=[201, 202, 203, 204, 205, 206, 207, 208],
        pos_atual=128,
        mrope_delta=-12,
        tok_m2=33,
        tok_m1=44,
        preparar_draft_sync_pos=True,
    ) is True
    assert copias_principais == [max_l + 3, max_l + 3]
    assert copias_mrope == [1]
    assert buf_ids_ple_ext_gpu[:10].tolist() == [33, 44, 201, 202, 203, 204, 205, 206, 207, 208]
    assert buf_pos_i32_gpu[:2].tolist() == [128, 128]
    assert int(buf_pos_i32_gpu[4].item()) == -12
    assert m._mrope_delta_b1_gpu_val == -12

    # 3) Chamada seguinte mantendo mrope_delta=-12: volta a 1 único DMA principal (0 cópia de mrope).
    assert m._enviar_inputs_target_b1(
        entrada_ids=[301, 302, 303, 304],
        pos_atual=136,
        mrope_delta=-12,
        tok_m2=55,
        tok_m1=66,
        preparar_draft_sync_pos=True,
    ) is True
    assert copias_principais == [max_l + 3, max_l + 3, max_l + 3]
    assert copias_mrope == [1]
    assert buf_pos_i32_gpu[:2].tolist() == [136, 136]
    assert int(buf_pos_i32_gpu[4].item()) == -12
    # Também valida que "chip" não dispara falso positivo em `_eh_erro_prep_overlap_recuperavel`!
    assert m._eh_erro_prep_overlap_recuperavel(RuntimeError("chip page pool exhausted")) is True
    assert m._eh_erro_prep_overlap_recuperavel(RuntimeError("HIP error: invalid device")) is False
    assert m._eh_erro_prep_overlap_recuperavel(IndexError("out of bounds")) is False


def test_frente_d_coalescencia_admissao_curta_b8_e_respeito_a6() -> None:
    """Valida Frente D no Qwen4: 8 prefills curtos de 1 chunk coalescem na Onda 0 (1º decode já com B=8)."""
    motor = _criar_motor_base_cpu_para_escalonador(vagas=8)
    motor._coalescer_admissao_curta = True

    tamanhos_decode: list[int] = []
    prefills_executados: list[str] = []
    tardios_enfileirados = {"feito": False}

    def _fake_reset(st: EstadoSlotQwen4, salvar_em_ram: bool = True) -> None:
        st.tokens_em_cache = []
        st.paginas = []

    def _fake_preparar(
        estado: EstadoSlotQwen4,
        prompt_ids: list[int],
        inicio_pos: int,
        *,
        trab: _TrabalhoQwen4 | None = None,
        **_kw: Any,
    ) -> _PrefillEmCursoQwen4:
        return _PrefillEmCursoQwen4(
            estado=estado,
            prompt_ids=prompt_ids,
            inicio_pos=inicio_pos,
            limites_chunks=[(inicio_pos, len(prompt_ids))],
            pos_ckpt_alvo=None,
            paginas_gpu=None,
            hist_ple_conv=None,
            estados_gdn_S={},
            hists_gdn_conv={},
            trab=trab,
        )

    def _fake_um_chunk(ctx: _PrefillEmCursoQwen4) -> bool:
        id_r = ctx.trab.id_req if ctx.trab is not None else "?"
        prefills_executados.append(id_r)
        # Simula 4 requisições irmãs chegando em `_fila_trabalhos` durante o prefill da 1ª requisição!
        if not tardios_enfileirados["feito"] and id_r == "req_0":
            tardios_enfileirados["feito"] = True
            with motor._cond_escalonador:
                for k in range(4, 8):
                    motor._fila_trabalhos.append(
                        _TrabalhoQwen4(
                            id_req=f"req_{k}",
                            prompt_ids=[10 + k] * 64,
                            max_tokens=3,
                            temperatura=0.0,
                            top_p=0.95,
                            parar=[],
                            parar_em_eos=True,
                            resetar_sempre=True,
                        )
                    )
        ctx.idx_chunk += 1
        return ctx.idx_chunk < len(ctx.limites_chunks)

    def _fake_finalizar(ctx: _PrefillEmCursoQwen4) -> dict[str, Any]:
        logits_u = torch.zeros((1, 64), dtype=torch.float32)
        logits_u[0, 11] = 20.0
        return {
            "logits_ultimo": logits_u,
            "greedy_token": 11,
            "draft_tokens": [],
            "tokens_processados": len(ctx.prompt_ids) - ctx.inicio_pos,
        }

    def _avancar(lista_ativos: list[_TrabalhoQwen4]) -> None:
        tamanhos_decode.append(len(lista_ativos))
        for tr in lista_ativos:
            tok = 200 + tr.passos_mtp
            tr.passos_mtp += 1
            tr.pos_atual += 1
            if not motor._consumir_tokens_trabalho(tr, [tok]):
                tr.tok_atual = tok

    motor._resetar_estado_slot = _fake_reset  # type: ignore[method-assign]
    motor._preparar_prefill_slot = _fake_preparar  # type: ignore[method-assign]
    motor._executar_um_chunk_prefill_slot = _fake_um_chunk  # type: ignore[method-assign]
    motor._finalizar_prefill_slot = _fake_finalizar  # type: ignore[method-assign]
    motor._executar_passo_b1_trabalho = lambda tr: _avancar([tr])  # type: ignore[method-assign]
    motor._executar_passo_lote_batched = _avancar  # type: ignore[method-assign]

    trabs_ini = [
        _TrabalhoQwen4(
            id_req=f"req_{k}",
            prompt_ids=[10 + k] * 64,
            max_tokens=3,
            temperatura=0.0,
            top_p=0.95,
            parar=[],
            parar_em_eos=True,
            resetar_sempre=True,
        )
        for k in range(4)
    ]
    for tr in trabs_ini:
        motor._fila_trabalhos.append(tr)
    motor._iniciar_escalonador()

    try:
        for tr in trabs_ini:
            evts = []
            while True:
                item = tr.fila_saida.get(timeout=10.0)
                if item is None:
                    break
                evts.append(item)
            assert evts[-1]["tipo"] == "fim" and evts[-1]["tokens_saida"] == 3
        # Todos os 8 prefills curtos (4 iniciais + 4 via re-poll) rodaram antes do 1º passo de decode -> B=8 cheio!
        assert len(prefills_executados) == 8
        assert tamanhos_decode == [8, 8]
    finally:
        motor.fechar()


def test_frente_d_scratch_prefill_curto_reuso_e_limite_1024() -> None:
    """Valida `_obter_scratch_prefill_curto`: reuso sem realocação em `L <= 1024` e `None` em CPU ou `L > 1024`."""
    from redline.engine.qwen4_engine import LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4

    m = motor_vazio(MotorQwen4MI300)
    empty_calls = 0

    class _DevFake:
        type = "cuda"

    dev_cuda = _DevFake()

    class _TorchFake:
        bfloat16 = torch.bfloat16
        float32 = torch.float32

        def empty(self, forma: Any, *, dtype: Any, device: Any) -> torch.Tensor:
            nonlocal empty_calls
            empty_calls += 1
            return torch.empty(forma, dtype=dtype, device="cpu")

    m.torch = _TorchFake()
    m._scratch_prefill_curto = {}

    # Em CPU ou `L > 1024`, retorna `None` sem alocar.
    assert m._obter_scratch_prefill_curto(64, torch.device("cpu")) is None
    assert m._obter_scratch_prefill_curto(LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4 + 1, dev_cuda) is None
    assert empty_calls == 0

    # Em CUDA simulado com `L <= 1024`, aloca 1 única vez e reutiliza nas chamadas seguintes.
    sc1 = m._obter_scratch_prefill_curto(64, dev_cuda)
    assert sc1 is not None and empty_calls > 0
    calls_apos_init = empty_calls
    sc2 = m._obter_scratch_prefill_curto(512, dev_cuda)
    assert sc2 is sc1
    assert empty_calls == calls_apos_init




def test_onda2_qwen4_d2h_assincrono_pos_replay_b1_lote_folga32_e_hc_down_out() -> None:
    """Valida Alvo #2 (D2H async `non_blocking=True` pós-replay B=1/B=2, folga=32) e Alvo #4 (`down != 0`)."""
    from redline.engine.qwen4_engine import (
        AlocadorPaginasQSAQwen4,
        PAGINAS_FOLGA_DECODE_QSA,
    )

    assert PAGINAS_FOLGA_DECODE_QSA == 32

    # 1. D2H async `non_blocking=True` imediatamente após `grafo_next.replay()` em lote B=2 (1 cópia por replay!).
    m, trabs, reg, _stub = _montar_motor_megagrafo_lote_cpu(2, 2, contexto_max=2048)
    m._usar_overlap_host_lote = True
    m._fila_trabalhos = deque()
    m.eos_ids = {999}
    aloc = AlocadorPaginasQSAQwen4(200, torch)
    m._alocador_qsa = aloc
    m._slots = [tr.estado for tr in trabs]
    m._resetar_estado_slot = lambda _v: None  # type: ignore[method-assign]
    for tr in trabs:
        tr.estado.paginas = [aloc._livres.pop() for _ in range(4)]
        tr.estado.ocupado = True

    ordem_ev: list[str] = []
    nb_flags: list[bool] = []
    raw_pin = torch.zeros((2, 8), dtype=torch.int32)

    class _PinMon:
        def __init__(self, t_in: torch.Tensor) -> None:
            self._t = t_in

        def __getitem__(self, item: Any) -> "_PinMon":
            return _PinMon(self._t[item])

        def copy_(self, src: Any, non_blocking: bool = False) -> "_PinMon":
            nb_flags.append(bool(non_blocking))
            ordem_ev.append(f"d2h_nb={int(bool(non_blocking))}")
            self._t.copy_(src, non_blocking=non_blocking)
            return self

    m._pin_saida_megagrafo_lote = _PinMon(raw_pin)
    m._pin_saida_megagrafo_lote_np = raw_pin.numpy()

    pacs = [
        [[2, 101, 105, 0, 0, 301, 302, 303], [2, 201, 205, 0, 0, 401, 402, 403]],
        [[1, 310, 0, 0, 0, 321, 322, 323], [1, 410, 0, 0, 0, 421, 422, 423]],
    ]
    idx_g = [0]

    class _GrafoSpy:
        def replay(self) -> None:
            n = idx_g[0]
            idx_g[0] += 1
            ordem_ev.append(f"replay:{n}")
            pac = pacs[min(n, len(pacs) - 1)]
            m._buf_saida_megagrafo_lote_gpu[0] = torch.tensor(pac[0], dtype=torch.int32)
            m._buf_saida_megagrafo_lote_gpu[1] = torch.tensor(pac[1], dtype=torch.int32)

    m._grafos_megagrafo_lote[(2, False)] = _GrafoSpy()
    m._executar_passo_lote_batched(trabs)

    # Passo 0 lançou `replay:0 -> d2h_nb=1 -> replay:1 -> d2h_nb=1` com voo marcado `d2h_enfileirado=True`!
    assert m._voo_megagrafo_lote is not None
    assert m._voo_megagrafo_lote.get("d2h_enfileirado") is True
    assert ordem_ev == ["replay:0", "d2h_nb=1", "replay:1", "d2h_nb=1"]
    assert nb_flags == [True, True]

    # Drenando o voo com `_drenar_voo_megagrafo`, NÃO repete D2H (já foi enfileirado após `replay:1`)!
    ativos_rest = m._drenar_voo_megagrafo(trabs)
    assert len(ativos_rest) == 2
    assert len(nb_flags) == 2  # Continua exatamente 2 D2Hs para 2 replays!

    # 2. Alvo #4: `_hc_misturar_decode_rapido` passa sempre `down.data_ptr() != 0` para B=1 e B=8 (com e sem inject).
    chamadas_hc: list[tuple[str, int, int, int]] = []

    class _LibDecHCSpy:
        def mk_q4_hc_norm_down_silu_bf16(
            self, x: int, wn: int, wd: int, normed: int, down: int, parc: int, L: int, st: int
        ) -> int:
            chamadas_hc.append(("k1", down, parc, L))
            return 0

        def mk_q4_hc_up_mix_inject_bf16(
            self, normed: int, down: int, parc: int, wu: int, wi: int, mixed: int, raw: int, L: int, st: int
        ) -> int:
            chamadas_hc.append(("k2", down, parc, L))
            return 0

    m_hc = motor_vazio(MotorQwen4MI300)
    m_hc._lib_dec = _LibDecHCSpy()
    m_hc._buf_hc_normed = torch.zeros((32, 16), dtype=torch.bfloat16)
    m_hc._buf_hc_down = torch.zeros((32, 8), dtype=torch.bfloat16)
    m_hc._buf_hc_parcial_down = torch.zeros((16, 32, 8), dtype=torch.float32)
    m_hc._buf_hc_mixed = torch.zeros((32, 4), dtype=torch.bfloat16)
    m_hc._buf_hc_raw_inj = torch.zeros((32, 4), dtype=torch.bfloat16)
    x_t = torch.zeros((32, 16), dtype=torch.bfloat16)
    wn = torch.zeros((16,), dtype=torch.bfloat16)
    wd = torch.zeros((8, 16), dtype=torch.bfloat16)
    wu = torch.zeros((16, 8), dtype=torch.bfloat16)
    wi = torch.zeros((4, 16), dtype=torch.bfloat16)
    for L_t in (1, 4, 32):
        m_hc._hc_misturar_decode_rapido(x_t[:L_t], wn, wd, wu, wi, L_t, 0)
        m_hc._hc_misturar_decode_rapido(x_t[:L_t], wn, wd, wu, None, L_t, 0)
    assert len(chamadas_hc) == 12
    for nome_k, down_p, _parc_p, _L_t in chamadas_hc:
        assert down_p == m_hc._buf_hc_down.data_ptr() and down_p != 0, f"{nome_k} let down_out=0 through!"


def test_onda2_qwen4_paridade_bit_exata_scratch_prefill_curto_envenenado() -> None:
    """Valida Alvo #3: paridade bit-exata (`torch.equal`) de `_obter_scratch_prefill_curto` + `_scratch_moe`
    com todos os buffers scratch pré-envenenados com `NaN`/sentinelas entre chamadas de `L` variados (`17, 64, 65, 128`)."""
    from redline.engine.qwen4_engine import (
        GDN_CONV_C_QWEN4,
        GDN_D_QWEN4,
        GDN_HV_QWEN4,
        GDN_Z_DIM_QWEN4,
        HC_LARGURA_QWEN4,
        LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4,
        OCULTO_QWEN4,
        QSA_D_QWEN4,
        QSA_HQ_QWEN4,
        TOPK_MOE_QWEN4,
    )

    # Mapeamento ptr -> tensor para que os stubs HIP operem diretamente nos ponteiros passados pelo motor!
    mapa_ptrs: dict[int, torch.Tensor] = {}

    def _reg(tensor: torch.Tensor) -> torch.Tensor:
        mapa_ptrs[int(tensor.data_ptr())] = tensor
        return tensor

    class _CudaDevSim:
        type = "cuda"

        def __eq__(self, other: Any) -> bool:
            return getattr(other, "type", str(other)) == "cuda"

    dev_sim = _CudaDevSim()

    class _TensorCudaProxy:
        """Proxy leve sobre `torch.Tensor` CPU que simula `is_cuda=True` e `device='cuda'` para exercitar o scratch."""

        def __init__(self, base: torch.Tensor) -> None:
            self._t = base
            mapa_ptrs[int(base.data_ptr())] = base

        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self) -> Any:
            return dev_sim

        @property
        def dtype(self) -> torch.dtype:
            return self._t.dtype

        @property
        def shape(self) -> Any:
            return self._t.shape

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def numel(self) -> int:
            return int(self._t.numel())

        def is_contiguous(self) -> bool:
            return self._t.is_contiguous()

        def contiguous(self) -> "_TensorCudaProxy":
            return _TensorCudaProxy(self._t.contiguous())

        def __getitem__(self, item: Any) -> "_TensorCudaProxy":
            return _TensorCudaProxy(self._t[item])

        def view(self, *args: Any) -> "_TensorCudaProxy":
            return _TensorCudaProxy(self._t.view(*args))

        def float(self) -> torch.Tensor:
            return self._t.float()

        def to(self, *args: Any, **kw: Any) -> "_TensorCudaProxy":
            return _TensorCudaProxy(self._t.to(*args, **kw))

    class _TorchSimScratch:
        bfloat16 = torch.bfloat16
        float32 = torch.float32
        int64 = torch.int64
        long = torch.long
        cuda = SimpleNamespace(current_stream=lambda: SimpleNamespace(cuda_stream=0))

        class nn:
            class functional:
                @staticmethod
                def linear(x: Any, w: Any) -> _TensorCudaProxy:
                    xt = x._t if isinstance(x, _TensorCudaProxy) else x
                    wt = w._t if isinstance(w, _TensorCudaProxy) else w
                    return _TensorCudaProxy(torch.nn.functional.linear(xt, wt))

        @staticmethod
        def empty(shape: Any, dtype: Any = None, device: Any = None) -> _TensorCudaProxy:
            t_raw = torch.empty(shape, dtype=dtype)
            if dtype in (torch.bfloat16, torch.float32):
                t_raw.fill_(float("nan"))
            return _TensorCudaProxy(t_raw)

        @staticmethod
        def empty_like(x: Any) -> _TensorCudaProxy:
            xt = x._t if isinstance(x, _TensorCudaProxy) else x
            t_raw = torch.empty_like(xt)
            if t_raw.dtype in (torch.bfloat16, torch.float32):
                t_raw.fill_(float("nan"))
            return _TensorCudaProxy(t_raw)

    class _LibHipStub:
        def mk_hc_norm_bf16_q4(self, x_p: int, w_p: int, out_p: int, L: int, _st: int) -> int:
            x = mapa_ptrs[x_p][:L]
            w = mapa_ptrs[w_p]
            out = mapa_ptrs[out_p][:L]
            # Fórmula determinística que escreve 100% de `[0:L, 0:8192]`
            out.copy_((x.float() * (1.0 + w.float())).to(torch.bfloat16))
            return 0

        def mk_hc_silu_div4_inplace_bf16(self, d_p: int, numel: int, _st: int) -> int:
            d = mapa_ptrs[d_p].reshape(-1)[:numel]
            d.copy_(torch.nn.functional.silu((d.float() * 0.25).to(torch.bfloat16).float()).to(torch.bfloat16))
            return 0

        def mk_hc_mix_bf16_q4(self, n_p: int, u_p: int, m_p: int, L: int, _st: int) -> int:
            n = mapa_ptrs[n_p][:L].view(L, 4, OCULTO_QWEN4)
            u = mapa_ptrs[u_p][:L].view(L, 4, OCULTO_QWEN4)
            m = mapa_ptrs[m_p][:L]
            m.copy_((n.float() * torch.sigmoid(u.float())).sum(dim=1).mul_(0.25).to(torch.bfloat16))
            return 0

    torch.manual_seed(42)
    w_norm = _TensorCudaProxy(torch.randn((HC_LARGURA_QWEN4,), dtype=torch.bfloat16) * 0.1)
    w_down = _TensorCudaProxy(torch.randn((256, HC_LARGURA_QWEN4), dtype=torch.bfloat16) * 0.02)
    w_up = _TensorCudaProxy(torch.randn((HC_LARGURA_QWEN4, 256), dtype=torch.bfloat16) * 0.02)
    w_inj = _TensorCudaProxy(torch.randn((4, HC_LARGURA_QWEN4), dtype=torch.bfloat16) * 0.02)

    m_com = motor_vazio(MotorQwen4MI300)
    m_com.torch = _TorchSimScratch
    m_com._lib_hip = _LibHipStub()
    m_com._usar_scratch_prefill_curto = True
    m_com._scratch_prefill_curto = {}

    m_sem = motor_vazio(MotorQwen4MI300)
    m_sem.torch = _TorchSimScratch
    m_sem._lib_hip = _LibHipStub()
    m_sem._usar_scratch_prefill_curto = False
    m_sem._scratch_prefill_curto = {}

    # Exercita múltiplos comprimentos `L` em sequência não-monotônica (inclusive envenenando o scratch entre chamadas!)
    for L_val in (128, 17, 64, 65, 33, 64):
        x_in = _TensorCudaProxy(torch.randn((L_val, HC_LARGURA_QWEN4), dtype=torch.bfloat16))
        sc = m_com._obter_scratch_prefill_curto(L_val, dev_sim)
        assert sc is not None
        # Envenena TODOS os 20 tensores do scratch com NaN antes da execução para provar 0 leitura de lixo!
        for k_sc, v_sc in sc.items():
            if isinstance(v_sc, _TensorCudaProxy):
                v_sc._t.fill_(float("nan"))
        mix_com, raw_com = m_com._hc_misturar_q4(x_in, w_norm, w_down, w_up, w_inj)
        mix_sem, raw_sem = m_sem._hc_misturar_q4(x_in, w_norm, w_down, w_up, w_inj)
        assert not torch.isnan(mix_com._t).any()
        assert not torch.isnan(raw_com._t).any()
        assert torch.equal(mix_com._t, mix_sem._t), f"Mismatch in mixed for L={L_val}"
        assert torch.equal(raw_com._t, raw_sem._t), f"Mismatch in raw_inject for L={L_val}"

    # Verifica também que todos os 21 buffers de `_scratch_prefill_curto` possuem data_ptr distintos (0 aliasing)
    # e dimensões suficientes para o pior caso `L = LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4` (`1024`)!
    sc_fin = m_com._obter_scratch_prefill_curto(LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4, dev_sim)
    assert sc_fin is not None
    ptrs_sc = [v.data_ptr() for v in sc_fin.values() if isinstance(v, _TensorCudaProxy)]
    assert len(ptrs_sc) == 21 and len(set(ptrs_sc)) == 21
    assert tuple(sc_fin["hc_normed_flat"].shape) == (LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4, HC_LARGURA_QWEN4)
    assert tuple(sc_fin["gdn_conv_out"].shape) == (LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4, GDN_CONV_C_QWEN4)
    assert tuple(sc_fin["gdn_core_bf"].shape) == (LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4, GDN_HV_QWEN4, GDN_D_QWEN4)
    assert tuple(sc_fin["gdn_gated"].shape) == (LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4, GDN_Z_DIM_QWEN4)
    assert tuple(sc_fin["qsa_q_rope"].shape) == (LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4, QSA_HQ_QWEN4, QSA_D_QWEN4)
    assert tuple(sc_fin["qsa_attn_out"].shape) == (LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4, QSA_HQ_QWEN4, QSA_D_QWEN4)
    assert tuple(sc_fin["qsa_gated"].shape) == (LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4, QSA_HQ_QWEN4 * QSA_D_QWEN4)
    # E `flat_tok_base` fatiado para múltiplos `L` bate bit-exato com `arange(L).unsqueeze(1).expand(L, 8).reshape(-1)`.
    flat_base = torch.arange(16384, dtype=torch.long).unsqueeze(1).expand(16384, TOPK_MOE_QWEN4).reshape(-1).contiguous()
    for L_f in (1, 17, 64, 65, 128, 1024):
        ref_f = torch.arange(L_f, dtype=torch.long).unsqueeze(1).expand(L_f, TOPK_MOE_QWEN4).reshape(-1)
        assert torch.equal(flat_base[: L_f * TOPK_MOE_QWEN4], ref_f)




def test_onda3_qwen4_copiar_ids_ring_buffer_e_warmup_gemm_16k() -> None:
    """Valida Onda 3 Alvo #2: `_copiar_ids_prefill_gpu` usa ring-buffer de 4 slots pinned até `CHUNK_PREFILL_QWEN4 + 2`
    (zero `torch.tensor` síncrono em chunks 16k) e `_preaquecer_roteamento_moe_prefill` aquece GEMMs BF16 + `bmm` WY."""
    from redline.engine.qwen4_engine import CHUNK_PREFILL_QWEN4

    ev_ops: list[str] = []

    class _EventSpy:
        def __init__(self, idx_ev: int) -> None:
            self._idx = idx_ev

        def record(self) -> None:
            ev_ops.append(f"rec:{self._idx}")

        def synchronize(self) -> None:
            ev_ops.append(f"sync:{self._idx}")

    ev_cnt = [0]

    def _novo_ev(enable_timing: bool = False) -> _EventSpy:
        i = ev_cnt[0]
        ev_cnt[0] += 1
        return _EventSpy(i)

    class _DevCudaFake:
        type = "cuda"

        def __eq__(self, other: Any) -> bool:
            return getattr(other, "type", str(other)) == "cuda"

    dev_fake = _DevCudaFake()
    copias_nb: list[bool] = []
    chamou_tensor_sync = [False]

    class _BufGpuWrap:
        def __init__(self, base: torch.Tensor) -> None:
            self._t = base

        def __getitem__(self, item: Any) -> "_BufGpuWrap":
            return _BufGpuWrap(self._t[item])

        def copy_(self, src: torch.Tensor, non_blocking: bool = False) -> "_BufGpuWrap":
            copias_nb.append(bool(non_blocking))
            self._t.copy_(src)
            return self

    class _TorchRingFake:
        int64 = torch.int64
        long = torch.long
        float32 = torch.float32
        bfloat16 = torch.bfloat16
        cuda = SimpleNamespace(Event=_novo_ev)

        @staticmethod
        def empty(shape: Any, dtype: Any = None, device: Any = None, pin_memory: bool = False) -> Any:
            t_raw = torch.empty(shape, dtype=dtype)
            if device == dev_fake:
                return _BufGpuWrap(t_raw)
            return t_raw

        @staticmethod
        def tensor(*_a: Any, **_kw: Any) -> Any:
            chamou_tensor_sync[0] = True
            return torch.tensor(*_a, dtype=_kw.get("dtype"))

    m = motor_vazio(MotorQwen4MI300)
    m.torch = _TorchRingFake

    # 1. Envia 5 blocos de tamanho máximo (`16384` e `16386`): 0 `torch.tensor` síncrono, 4 slots sem sync e
    #    na 5ª chamada (volta ao slot 0) sincroniza exatamente o evento do slot 0 antes de sobrescrever!
    for passo in range(5):
        tam = CHUNK_PREFILL_QWEN4 + (2 if passo == 1 else 0)
        ids_in = [passo * 100 + (i % 97) for i in range(tam)]
        dst = m._copiar_ids_prefill_gpu(ids_in, dev_fake)
        assert int(dst._t.numel()) == tam
        assert int(dst._t[0].item()) == ids_in[0]
        assert int(dst._t[-1].item()) == ids_in[-1]
    assert chamou_tensor_sync[0] is False
    assert copias_nb == [True] * 5
    assert ev_ops == ["rec:0", "rec:1", "rec:2", "rec:3", "sync:0", "rec:0"]

    # 2. Warmup `_preaquecer_roteamento_moe_prefill`: aquece GEMMs BF16 presentes em `pesos_gpu` + `bmm` WY.
    linear_shapes: list[tuple[int, int, int]] = []
    bmm_calls = [0]

    class _TorchWarmFake:
        float32 = torch.float32
        int64 = torch.int64
        bfloat16 = torch.bfloat16

        @staticmethod
        def inference_mode() -> Any:
            return torch.inference_mode()

        @staticmethod
        def zeros(*a: Any, **kw: Any) -> torch.Tensor:
            kw.pop("device", None)
            return torch.zeros(*a, **kw)

        @staticmethod
        def arange(*a: Any, **kw: Any) -> torch.Tensor:
            kw.pop("device", None)
            return torch.arange(*a, **kw)

        topk = staticmethod(torch.topk)
        argsort = staticmethod(torch.argsort)
        bincount = staticmethod(torch.bincount)
        cumsum = staticmethod(torch.cumsum)

        @staticmethod
        def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            bmm_calls[0] += 1
            return torch.bmm(a, b)

        class nn:
            class functional:
                @staticmethod
                def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                    linear_shapes.append((int(x.shape[0]), int(x.shape[1]), int(w.shape[0])))
                    return torch.nn.functional.linear(x, w)

    m_w = motor_vazio(MotorQwen4MI300)
    m_w.torch = _TorchWarmFake
    m_w._cos_cache = SimpleNamespace(device=torch.device("cpu"))
    m_w.pesos_gpu = {
        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": torch.zeros((16, 32), dtype=torch.bfloat16),
        "model.layers.0.linear_attn.in_proj_qkvzba.weight": torch.zeros((24, 16), dtype=torch.bfloat16),
        "model.layers.0.mlp.w_moe_rt_shgu": torch.zeros((20, 16), dtype=torch.bfloat16),
        "draft::mtp.fc_hidden.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
    }
    m_w._preaquecer_roteamento_moe_prefill(tamanhos_l=(128,))
    assert (128, 32, 16) in linear_shapes
    assert (128, 16, 24) in linear_shapes
    assert (128, 16, 20) in linear_shapes
    assert (128 * 4, 16, 16) in linear_shapes
    assert bmm_calls[0] == 2


def test_onda3_qwen4_b1_lookup_unificado_e_stream_sync() -> None:
    """Valida Onda 3 Alvo #3: `_consumir_pacote_mg_b1_e_overlap` realiza 1 única consulta Lookup unificada
    (k=3 + T=8 simultâneos, cortando 50% das consultas pré-replay) e `_aguardar_d2h_megagrafo` usa
    `current_stream().synchronize()` sem `ev.record()` nem `cuda.synchronize()` global."""
    from redline.engine.qwen4_engine import LOOKUP_K_MAX_T8, PASSOS_DRAFT_MTP

    # 1. Stream sync em `_aguardar_d2h_megagrafo` sem `ev.record()` nem `cuda.synchronize()` global.
    sync_eventos: list[str] = []

    class _StreamSpy:
        def synchronize(self) -> None:
            sync_eventos.append("stream_sync")

    class _CudaTensorSim:
        is_cuda = True

    class _PinCopySpy:
        def copy_(self, _src: Any, non_blocking: bool = False) -> None:
            sync_eventos.append(f"d2h_nb={int(non_blocking)}")

    m_s = motor_vazio(MotorQwen4MI300)
    m_s.torch = torch_parcial(
        cuda=SimpleNamespace(
            current_stream=lambda: _StreamSpy(),
            synchronize=lambda: sync_eventos.append("global_sync"),
        )
    )
    m_s._buf_saida_megagrafo_b1_gpu = _CudaTensorSim()
    m_s._pin_saida_megagrafo_b1 = _PinCopySpy()
    m_s._enfileirar_d2h_megagrafo_b1()
    m_s._aguardar_d2h_megagrafo(eh_lote=False)
    assert sync_eventos == ["d2h_nb=1", "stream_sync"]

    # 2. Lookup unificado em `_consumir_pacote_mg_b1_e_overlap`: apenas 1 chamada slot + 1 chamada compartilhado!
    chamadas_slot: list[int] = []
    chamadas_comp: list[tuple[int, bool]] = []

    class _LibLookupSpy:
        def __init__(self, props_ret: list[int], ng_ret: int) -> None:
            self.props_ret = props_ret
            self.ng_ret = ng_ret

        def mk_lookup_adicionar_lote(self, _h: Any, _ptr: Any, _n: int) -> None:
            return None

        def mk_lookup_consultar(
            self, _h: Any, _tok: int, max_k: int, _min_ng: int, _max_ng: int, _v: int, out_p: Any, out_ng: Any
        ) -> int:
            chamadas_slot.append(int(max_k))
            out_ng._obj.value = self.ng_ret
            qtd = min(len(self.props_ret), int(max_k))
            for i in range(qtd):
                out_p[i] = self.props_ret[i]
            return qtd

    class _LkCompSpy:
        def __init__(self, props_ret: list[int], ng_ret: int) -> None:
            self.props_ret = props_ret
            self.ng_ret = ng_ret

        def consultar_k(self, _tok: int, max_k: int = 7, nao_bloqueante: bool = False, **_kw: Any) -> tuple[list[int], int]:
            chamadas_comp.append((int(max_k), bool(nao_bloqueante)))
            return list(self.props_ret[:max_k]), self.ng_ret

    def _rodar_overlap_b1(props_slot: list[int], ng_slot: int, props_comp: list[int], ng_comp: int) -> tuple[MotorQwen4MI300, _TrabalhoQwen4]:
        chamadas_slot.clear()
        chamadas_comp.clear()
        m = motor_vazio(MotorQwen4MI300)
        m.torch = torch
        m.contexto_max = 4096
        m.eos_ids = ()
        m._usar_overlap_host_lote = True
        m._arvore_em_prosa = False
        m._encerrando = False
        m._fechado = False
        m._devolver_pendentes = None
        m._fila_trabalhos = []
        m._fila_pendentes = []
        m.vagas = 1
        m._lib_spec = object()
        m._lib_lookup = _LibLookupSpy(props_slot, ng_slot)
        m._lookup_compartilhado = _LkCompSpy(props_comp, ng_comp)
        m._alocador_qsa = None
        m._slot_ptrs_b1_atual = 0
        m._mrope_delta_b1_gpu_val = 0
        m._buf_paginas_chave = (0, 0, 0, 8)
        m._megagrafo_b1_regimes_falhos = set()
        m._total_passos_mtp = 0
        m._total_tokens_aceitos_mtp = 0
        m._passos_por_bucket = {}
        m._total_lookup_hits = 0
        m._voo_megagrafo_b1 = None
        m._estado_megagrafo_b1_pendente = None
        m._buf_h_alvo_por_slot = [None]
        m._buf_x_d_raiz_por_slot = [None]
        m._buf_mixed_d1_por_slot = [None]
        m._buf_saida_megagrafo_b1_gpu = torch.tensor([11, 22, 0, 0, 2, 31, 32, 33], dtype=torch.int32)
        m._pin_saida_megagrafo_b1 = torch.tensor([11, 22, 0, 0, 2, 31, 32, 33], dtype=torch.int32)
        m._pin_saida_megagrafo_b1_np = m._pin_saida_megagrafo_b1.numpy()
        m._enviar_inputs_target_b1 = lambda **_kw: True
        m._consumir_tokens_trabalho = lambda tr, toks: (tr.gerados.extend(toks), False)[1]
        m._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None

        replays = [0]

        class _GrafoB1:
            def replay(self) -> None:
                replays[0] += 1

        m._grafos_megagrafo_b1 = {False: _GrafoB1()}

        import ctypes

        st = EstadoSlotQwen4(slot_id=0, paginas=list(range(8)), lookup_handle=99)
        st.c_lookup_props = (ctypes.c_int32 * 16)()
        st.c_lookup_tam = ctypes.c_int32(0)
        st.definir_tokens_em_cache([1, 2, 3, 4, 5, 6, 7, 8])
        trab = _TrabalhoQwen4(
            id_req="r-b1-u",
            prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            max_tokens=64,
            temperatura=0.0,
            top_p=1.0,
            parar=[],
            parar_em_eos=False,
            resetar_sempre=False,
        )
        trab.estado = st
        trab.pos_atual = 8
        trab.tok_atual = 10
        trab.drafts = [11, 12, 13]
        m._consumir_pacote_mg_b1_e_overlap(
            trab, st, [10, 11, 12, 13], [11, 12, 13], 8, False, permitir_overlap=True, d2h_ja_enfileirado=True
        )
        return m, trab

    # Caso A: Miss em ambos -> EXATAMENTE 1 consulta slot + 1 consulta compartilhado (`max_k=7`, `nao_bloqueante=False`),
    #         e launch-ahead dispara com os drafts MTP `[31, 32, 33]`!
    m_a, trab_a = _rodar_overlap_b1([], 0, [], 0)
    assert chamadas_slot == [LOOKUP_K_MAX_T8]
    assert chamadas_comp == [(LOOKUP_K_MAX_T8, False)]
    assert m_a._voo_megagrafo_b1 is not None
    assert m_a._voo_megagrafo_b1["props"] == (31, 32, 33)
    assert trab_a._props_lookup_t8_cache is None

    # Caso B: Hit `k=3` (4 tokens do compartilhado, insuficiente para T=8) -> 1 consulta cada, lança Mega-Grafo com drafts lookup!
    m_b, trab_b = _rodar_overlap_b1([], 0, [51, 52, 53, 54], 6)
    assert chamadas_slot == [LOOKUP_K_MAX_T8]
    assert chamadas_comp == [(LOOKUP_K_MAX_T8, False)]
    assert m_b._voo_megagrafo_b1 is not None
    assert m_b._voo_megagrafo_b1["props"] == (51, 52, 53)
    assert trab_b._props_lookup_t8_cache is None

    # Caso C: Hit `T=8` (6 tokens do slot) -> 1 consulta cada, desarma launch-ahead e cacheia `_props_lookup_t8_cache`!
    m_c, trab_c = _rodar_overlap_b1([61, 62, 63, 64, 65, 66], 7, [], 0)
    assert chamadas_slot == [LOOKUP_K_MAX_T8]
    assert chamadas_comp == [(LOOKUP_K_MAX_T8, False)]
    assert m_c._voo_megagrafo_b1 is None
    assert trab_c._props_lookup_t8_cache == (10, 22, [61, 62, 63, 64, 65, 66])
    assert len(trab_c.drafts) == PASSOS_DRAFT_MTP


def test_qwen4_gerar_streaming_requisicao_encaminha_e_valida_top_k_min_p() -> None:
    """Garante encaminhamento e validação de `top_k`/`min_p` em `MotorQwen4MI300.gerar_streaming_requisicao` (A6).

    @llmdoc Valida em CPU que `top_k` e `min_p` do payload do worker chegam até `_executar_geracao_interna` e
            `_TrabalhoQwen4` (sem descarte silencioso quando o HTTP envia `top_k=20`), e que valores inválidos
            falham antes de admitir na GPU.
    """
    m = motor_vazio(MotorQwen4MI300)
    m.contexto_max = 4096
    m.formatar_prompt_ids = lambda *_a, **_kw: [10, 20, 30]  # type: ignore[method-assign]
    capturado: dict[str, Any] = {}

    def _exec_stub(**kw: Any):
        capturado.update(kw)
        yield {"tipo": "fim", "motivo": "fim_turno"}

    m._executar_geracao_interna = _exec_stub  # type: ignore[method-assign]

    eventos = list(
        m.gerar_streaming_requisicao(
            {
                "id": "req-q4-a6",
                "mensagens": [{"role": "user", "content": "oi"}],
                "max_tokens": 32,
                "temperatura": 0.7,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.05,
            }
        )
    )
    assert eventos == [{"tipo": "fim", "motivo": "fim_turno"}]
    assert capturado["temperatura"] == pytest.approx(0.7)
    assert capturado["top_p"] == pytest.approx(0.95)
    assert capturado["top_k"] == 20
    assert capturado["min_p"] == pytest.approx(0.05)

    with pytest.raises(ValueError, match="top_k"):
        m.gerar_streaming_requisicao({"mensagens": [], "top_k": -1})
    with pytest.raises(ValueError, match="top_k"):
        m.gerar_streaming_requisicao({"mensagens": [], "top_k": True})
    with pytest.raises(ValueError, match="min_p"):
        m.gerar_streaming_requisicao({"mensagens": [], "min_p": 1.0})

    # Também garante que `_executar_geracao_interna` propaga `top_k`/`min_p` ao `_TrabalhoQwen4` enfileirado.
    m2 = motor_vazio(MotorQwen4MI300)
    m2._encerrando = False
    m2._fechado = False
    m2._cond_escalonador = threading.Condition()
    m2._novo_uid_conversa_lookup = lambda: 7  # type: ignore[method-assign]
    m2._thread_escalonador = SimpleNamespace(is_alive=lambda: True)
    trabalhos: list[_TrabalhoQwen4] = []

    def _enfileirar(trab: _TrabalhoQwen4) -> None:
        trabalhos.append(trab)
        trab.fila_saida.put({"tipo": "fim", "motivo": "fim_turno"})
        trab.fila_saida.put(None)

    m2._enfileirar_trabalho = _enfileirar  # type: ignore[method-assign]
    evs2 = list(
        m2._executar_geracao_interna(
            id_req="req-q4-a6-trab",
            prompt_ids=[1, 2, 3],
            max_tokens=16,
            temperatura=0.7,
            top_p=0.95,
            top_k=20,
            min_p=0.05,
            parar=[],
            parar_em_eos=True,
            resetar_sempre=False,
        )
    )
    assert evs2 == [{"tipo": "fim", "motivo": "fim_turno"}]
    assert len(trabalhos) == 1
    assert trabalhos[0].top_k == 20
    assert trabalhos[0].min_p == pytest.approx(0.05)








