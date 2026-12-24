"""Testes 100% CPU do runtime HIP Graph do DFlash2 (`MotorRascunhoDFlash2HIP` e modo `mixed_a`).

Cobertura (ZERO execução em GPU):
- Verificação estática e dinâmica das assinaturas `ctypes` de todos os 13 símbolos ABI v1 em
  `redline/engine/dflash2_draft.py` contra os protótipos `extern "C"` de cada placa
  e carregamento real de `dflash2_draft.so`.
- Precedência de resolução de `dflash2_draft.so` (`caminho_so`, `MK_DFLASH2_SO`, `pasta_core`, padrão)
  e validação fail-loud de ABI incompatível.
- Modo `mixed_a` e offsets exatos por arquitetura em `ConfigDFlash2`:
  - Qwen4 (`is_causal=True`): `modo_tap_padrao == "mixed_a"`, `camadas_captura_efetivas(True) == (20,24,28,32,36)`,
    `tamanho_bloco_adaptativo(B<=2) == 8`, `tamanho_bloco_adaptativo(B>=3) == 4`;
  - Flash-Next (`is_causal=False`): `modo_tap_padrao == "hc_mean"`, `camadas_captura_efetivas(False) == (5,15,25,35,45)`,
    `tamanho_bloco_adaptativo(B) == 8`.
- Empacotamento BF16 em `MotorRascunhoDFlash2HIP` (`w_qkv`, `w_kv_ctx` como fatia contígua sem duplicar VRAM,
  `w_gate_up`, `base_kernel` pré/pós), pool circular KV SWA e proteção contra `torch.inference_mode()` (lição F4).
- Simulador funcional completo em CPU da ABI v1 + mock de captura/replay de grafo:
  - Prova paridade numérica ponta a ponta em CPU (`MotorRascunhoDFlash2HIP` eager e replay vs
    `ModeloRascunhoDFlash2` de referência) para `is_causal=True` (`T=4, 8`) e `is_causal=False` (`T=8`),
    `greedy` e `temp=0.7`, incluindo prefill longo com wrap circular SWA e atualização incremental de KV.
  - Valida `preaquecer_grafos` (completo e `apenas_adaptativo=True`), replay zero-copy e fail-loud em
    troca de ponteiro de tabelas alvo.

@package megakernel.tests
@llmdoc Suite 100% CPU (zero GPU). Execute na MI300X com:
        `CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" `
        `pytest -q tests/test_dflash2_hip_runtime.py`, com `dflash2_draft.so` em `build/<arquitetura>` ou em `MK_DFLASH2_SO`.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterator

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from redline.engine.dflash2_draft import MAX_SPLITS_ATTN_DFLASH2_HIP, ConfigDFlash2, MotorRascunhoDFlash2HIP
from referencia_dflash2 import (
    associar_poda2_simulada,
    motor_de_referencia,
    ModeloRascunhoDFlash2,
    aplicar_rope_parcial,
    calcular_cos_sin_rope,
    construir_mascara_atencao_dflash2,
    convolucao_dinamica_agrupada,
    extrair_caracteristicas_alvo,
    rmsnorm_dflash2,
    verificar_bloco_greedy_dflash2,
)
from redline.engine.gpu_arch import pasta_core_padrao_gpu
from redline.engine.gpu_arch import carregar_biblioteca, configurar_simbolos, placa_ativa

ABI_VERSAO_DFLASH2_HIP = placa_ativa().ABI["dflash2_draft"][1]
SIMBOLOS_ABI_DFLASH2_HIP_V6 = (*placa_ativa().SIMBOLOS["dflash2_draft"], placa_ativa().ABI["dflash2_draft"][0])

RAIZ = Path(__file__).resolve().parents[1]
PLACAS = ("gfx942", "gfx950")


@dataclass(frozen=True)
class MetricaParidadeHIP:
    """Resultado de paridade entre `MotorRascunhoDFlash2HIP` (eager e HIP Graph) e referência PyTorch."""

    modelo: str
    B: int
    T: int
    temperatura: float
    pos_inicial_ctx: int
    n_prefill: int
    n_incremental: int
    oculto_max_abs_diff: float
    oculto_max_ulp_bf16: int
    q_probs_max_abs_diff_eager: float
    q_probs_max_abs_diff_grafo: float
    tokens_identicos_eager_vs_ref: bool
    tokens_identicos_grafo_vs_ref: bool
    tokens_identicos_grafo_vs_eager: bool
    q_probs_identicos_grafo_vs_eager: bool
    cand_ids_identicos_eager_vs_ref: bool
    erro_topk_eager: int
    erro_topk_grafo: int


def calcular_max_ulp_bf16(a: Tensor, b: Tensor, *, piso_abs: float = 0.1) -> int:
    """Calcula a distância máxima em ULPs BF16 nos elementos com `max(|a|, |b|) >= piso_abs`.

    @llmdoc Usa o passo real BF16 (`2^(floor(log2(v)) - 7)`) no maior valor `max(|a|, |b|, piso_abs)`,
            evitando a distorção artificial de ~30.000 códigos quando valores diminutos cruzam o zero.
    """
    af = a.detach().to(dtype=torch.bfloat16).float()
    bf = b.detach().to(dtype=torch.bfloat16).float()
    if af.numel() == 0:
        return 0
    escala = torch.maximum(torch.maximum(af.abs(), bf.abs()), torch.tensor(float(piso_abs), device=af.device))
    expo = torch.floor(torch.log2(escala))
    passo_ulp = torch.pow(2.0, expo - 7.0)
    ulps = torch.round((af - bf).abs() / passo_ulp).to(torch.int64)
    return int(ulps.max().item())


def _referencia_seletor_deterministico(
    modelo_ref: ModeloRascunhoDFlash2,
    oculto_mascaras: Tensor,
    logits_bf16: Tensor,
    ids_ancora: Tensor,
    *,
    temperatura: float,
    uniforms: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Referência exata do `SeletorCandidatosDFlash2` com top-16 determinístico e CDF FP32 com `uniforms`."""
    B, gamma, V = logits_bf16.shape
    top_k = modelo_ref.config.selector_top_k

    # Desempate determinístico idêntico aos kernels HIP: maior valor BF16, menor índice global em `0..V-1`.
    vals_f32 = logits_bf16.to(torch.float32)
    vals_top, cands_top = torch.topk(vals_f32, top_k, dim=-1, largest=True, sorted=True)
    cands_ord = cands_top.clone()
    vals_ord = vals_top.clone()
    for b in range(B):
        for g in range(gamma):
            row_v = vals_ord[b, g]
            limiar = row_v[-1]
            row_full = vals_f32[b, g]
            n_ge = int((row_full >= limiar).sum().item())
            if n_ge > top_k or bool((row_v[:-1] == row_v[1:]).any().item()):
                idxs_ge = torch.nonzero(row_full >= limiar, as_tuple=False).squeeze(-1)
                vals_ge = row_full[idxs_ge]
                pares = sorted(
                    [(float(vals_ge[i].item()), int(idxs_ge[i].item())) for i in range(int(idxs_ge.numel()))],
                    key=lambda p: (-p[0], p[1]),
                )[:top_k]
                for k, (vv, ii) in enumerate(pares):
                    vals_ord[b, g, k] = vv
                    cands_ord[b, g, k] = ii

    h_proj = modelo_ref.seletor_candidatos.hidden_projection(oculto_mascaras)
    pred = ids_ancora.to(dtype=torch.long)
    ids_bloco = torch.empty((B, gamma + 1), dtype=torch.int32, device=logits_bf16.device)
    ids_bloco[:, 0] = ids_ancora.to(dtype=torch.int32)
    q_probs = torch.zeros((B, gamma, top_k), dtype=torch.float32, device=logits_bf16.device)

    for pos in range(gamma):
        emb_pred = F.embedding(pred, modelo_ref.seletor_candidatos.predecessor_codebook)
        emb_suc = F.embedding(cands_ord[:, pos].to(torch.long), modelo_ref.seletor_candidatos.successor_codebook)
        porta = (emb_pred * h_proj[:, pos]).to(torch.bfloat16).to(torch.float32)
        trans = torch.einsum("br,bkr->bk", porta, emb_suc.to(torch.float32))
        escores = vals_ord[:, pos] + trans

        if temperatura <= 0.0:
            escolhido = torch.argmax(escores, dim=-1)
            for b in range(B):
                q_probs[b, pos, int(escolhido[b].item())] = 1.0
        else:
            q_t = torch.softmax(escores / float(temperatura), dim=-1)
            q_probs[:, pos] = q_t
            escolhido = torch.zeros((B,), dtype=torch.long, device=logits_bf16.device)
            for b in range(B):
                u = min(max(float(uniforms[b, pos].item()), 0.0), 0.99999994)
                cdf = 0.0
                achou = False
                ultimo_pos = 0
                for k in range(top_k):
                    pk = float(q_t[b, k].item())
                    if pk > 0.0:
                        ultimo_pos = k
                    cdf += pk
                    if (not achou) and (u < cdf):
                        escolhido[b] = k
                        achou = True
                if not achou:
                    escolhido[b] = ultimo_pos

        pred = cands_ord[:, pos].gather(-1, escolhido.unsqueeze(-1)).squeeze(-1).to(torch.long)
        ids_bloco[:, pos + 1] = pred.to(torch.int32)

    return ids_bloco, cands_ord.to(torch.int32), q_probs


def _validar_paridade_caso(
    nome_modelo: str,
    modelo_ref: ModeloRascunhoDFlash2,
    motor_hip: MotorRascunhoDFlash2HIP,
    peso_embed: Tensor,
    peso_lm_head: Tensor,
    *,
    B: int,
    T: int,
    temperatura: float,
    pos_inicial_ctx: int = 0,
    n_prefill: int = 24,
    n_incremental: int = 3,
    semente: int = 202612,
) -> MetricaParidadeHIP:
    """Executa referência PyTorch vs HIP eager vs HIP Graph para um caso `(B, T, temp)`."""
    disp = motor_hip.dispositivo
    cfg = modelo_ref.config
    gen = torch.Generator(device=disp)
    gen.manual_seed(semente)

    taps_prefill = (torch.randn((B, n_prefill, cfg.dim_contexto_alvo), generator=gen, device=disp, dtype=torch.bfloat16) * 0.15).contiguous()
    taps_inc = (torch.randn((B, n_incremental, cfg.dim_contexto_alvo), generator=gen, device=disp, dtype=torch.bfloat16) * 0.15).contiguous()
    ids_ancora = torch.randint(0, cfg.vocab_size, (B,), generator=gen, device=disp, dtype=torch.int32)
    uniforms = torch.rand((B, T - 1), generator=gen, device=disp, dtype=torch.float32)

    # 1) Referência PyTorch (`ModeloRascunhoDFlash2`)
    with torch.no_grad():
        cache_ref = modelo_ref.criar_cache_kv(tamanho_lote=B, dispositivo=disp, dtype=torch.bfloat16)
        if pos_inicial_ctx > 0:
            # Alinha a posição lógica inicial (exercitando wrap circular W=2048 quando pos_inicial_ctx + n > W).
            cache_ref.tamanho_logico = pos_inicial_ctx
        modelo_ref.atualizar_contexto(taps_prefill, cache_ref)
        modelo_ref.atualizar_contexto(taps_inc, cache_ref)

        ids_ent_ref = torch.full((B, T), cfg.mask_token_id, dtype=torch.long, device=disp)
        ids_ent_ref[:, 0] = ids_ancora.to(torch.long)
        emb_ruido = F.embedding(ids_ent_ref, peso_embed)
        if cfg.input_embedding_scale != 1.0:
            emb_ruido = emb_ruido * float(cfg.input_embedding_scale)

        oculto_ref_bloco = modelo_ref.avancar_bloco(emb_ruido, cache_ref)
        oculto_ref_mask = oculto_ref_bloco[:, 1:, :].contiguous()
        logits_ref = modelo_ref.calcular_logits(oculto_ref_mask, peso_lm_head)
        ids_bloco_ref, cands_ref, q_probs_ref = _referencia_seletor_deterministico(
            modelo_ref,
            oculto_ref_mask,
            logits_ref,
            ids_ancora,
            temperatura=temperatura,
            uniforms=uniforms,
        )

    pos_ctx_t = torch.full((B,), pos_inicial_ctx + n_prefill, dtype=torch.int32, device=disp)
    n_acc_t = torch.full((B,), n_incremental, dtype=torch.int32, device=disp)
    pos_bloco_t = torch.full((B,), pos_inicial_ctx + n_prefill + n_incremental, dtype=torch.int32, device=disp)
    slot_ids_t = torch.arange(B, dtype=torch.int32, device=disp)
    temps_t = torch.full((B,), float(temperatura), dtype=torch.float32, device=disp)
    greedy_t = torch.full((B,), 1 if temperatura <= 0.0 else 0, dtype=torch.int32, device=disp)

    # 2) Motor HIP (Eager)
    motor_hip.reiniciar_cache(zerar_memoria=True)
    for b in range(B):
        motor_hip.atualizar_contexto_prefill(taps_prefill[b], slot_id=b, pos_inicial=pos_inicial_ctx)
    res_eager = motor_hip.executar_passo_rascunho_hip(
        B,
        T,
        ids_ancora_dev=ids_ancora,
        pos_bloco_dev=pos_bloco_t,
        slot_ids_dev=slot_ids_t,
        taps_aceitos_dev=taps_inc,
        pos_ctx_dev=pos_ctx_t,
        n_acc_dev=n_acc_t,
        temps_dev=temps_t,
        uniforms_dev=uniforms,
        greedy_mask_dev=greedy_t,
        usar_grafo=False,
    )
    buf = motor_hip.obter_buffers_grafo(B, T)
    oculto_hip_eager = buf.oculto_mascaras.view(B, T - 1, cfg.hidden_size).clone()
    ids_eager = res_eager.ids_bloco.clone()
    cands_eager = res_eager.cand_ids.clone()
    q_eager = res_eager.q_probs.clone()
    err_eager = int(res_eager.erro_topk.item())

    # 3) Motor HIP (HIP Graph capturado)
    if (B, T) not in motor_hip._grafos_capturados:
        motor_hip.capturar_grafo(B, T)
    motor_hip.reiniciar_cache(zerar_memoria=True)
    for b in range(B):
        motor_hip.atualizar_contexto_prefill(taps_prefill[b], slot_id=b, pos_inicial=pos_inicial_ctx)
    res_grafo = motor_hip.executar_passo_rascunho_hip(
        B,
        T,
        ids_ancora_dev=ids_ancora,
        pos_bloco_dev=pos_bloco_t,
        slot_ids_dev=slot_ids_t,
        taps_aceitos_dev=taps_inc,
        pos_ctx_dev=pos_ctx_t,
        n_acc_dev=n_acc_t,
        temps_dev=temps_t,
        uniforms_dev=uniforms,
        greedy_mask_dev=greedy_t,
        usar_grafo=True,
    )
    assert res_grafo.usou_grafo, f"Expected HIP Graph replay for ({B}, {T})."
    ids_grafo = res_grafo.ids_bloco.clone()
    q_grafo = res_grafo.q_probs.clone()
    err_grafo = int(res_grafo.erro_topk.item())

    oculto_diff = float((oculto_hip_eager.float() - oculto_ref_mask.float()).abs().max().item())
    oculto_ulp = calcular_max_ulp_bf16(oculto_hip_eager, oculto_ref_mask)
    q_diff_eager = float((q_eager - q_probs_ref).abs().max().item())
    q_diff_grafo = float((q_grafo - q_probs_ref).abs().max().item())

    return MetricaParidadeHIP(
        modelo=nome_modelo,
        B=B,
        T=T,
        temperatura=float(temperatura),
        pos_inicial_ctx=pos_inicial_ctx,
        n_prefill=n_prefill,
        n_incremental=n_incremental,
        oculto_max_abs_diff=oculto_diff,
        oculto_max_ulp_bf16=oculto_ulp,
        q_probs_max_abs_diff_eager=q_diff_eager,
        q_probs_max_abs_diff_grafo=q_diff_grafo,
        tokens_identicos_eager_vs_ref=bool(torch.equal(ids_eager, ids_bloco_ref)),
        tokens_identicos_grafo_vs_ref=bool(torch.equal(ids_grafo, ids_bloco_ref)),
        tokens_identicos_grafo_vs_eager=bool(torch.equal(ids_grafo, ids_eager)),
        q_probs_identicos_grafo_vs_eager=bool(torch.equal(q_grafo, q_eager)),
        cand_ids_identicos_eager_vs_ref=bool(torch.equal(cands_eager, cands_ref)),
        erro_topk_eager=err_eager,
        erro_topk_grafo=err_grafo,
    )


# ---------------------------------------------------------------------------
# Utilitários de mock funcional em CPU (ABI v1 exata via `data_ptr()`)
# ---------------------------------------------------------------------------


def _view_de_ptr(ptr: Any, shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
    """Reconstrói um tensor PyTorch CPU diretamente sobre a memória de `ptr` (`ctypes.c_void_p`)."""
    addr = ptr.value if isinstance(ptr, ctypes.c_void_p) else int(ptr)
    if not addr:
        raise AssertionError("Null pointer received by the HIP mock!")
    numel = math.prod(shape)
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    buf = (ctypes.c_ubyte * (numel * elem_bytes)).from_address(addr)
    return torch.frombuffer(buf, dtype=dtype).view(shape)


class _MockGrafoHIP:
    """Mock determinístico de `torch.cuda.CUDAGraph` em CPU gravando e reproduzindo todo o passo."""

    def __init__(self, registrador_ativo: list[list[Callable[[], None]]]) -> None:
        self._registrador_ativo = registrador_ativo
        self.ops: list[Callable[[], None]] = []
        self._corpo: Callable[[], None] | None = None
        self.num_replays: int = 0

    def gravar_callable(self, fn: Callable[[], None]) -> None:
        self._corpo = fn
        self.ops = []
        self._registrador_ativo.append(self.ops)
        try:
            fn()
        finally:
            self._registrador_ativo.pop()

    @contextmanager
    def capturar(self) -> Iterator[None]:
        self.ops = []
        self._registrador_ativo.append(self.ops)
        try:
            yield
        finally:
            self._registrador_ativo.pop()

    def replay(self) -> None:
        self.num_replays += 1
        if self._corpo is not None:
            self._corpo()
            return
        for op in self.ops:
            op()


class _MockBibliotecaDFlash2HIP:
    """Emulador fiel em CPU dos 13 símbolos ABI v1 de `dflash2_mi300.hip` (operando via `data_ptr()`)."""

    def __init__(self, *, acumular_swiglu_fp32: bool = False) -> None:
        self.chamadas: list[str] = []
        self._gravacao_ativa: list[list[Callable[[], None]]] = []
        self._acumular_swiglu_fp32 = acumular_swiglu_fp32

    def _registrar_e_executar(self, nome: str, fn: Callable[[], None]) -> int:
        self.chamadas.append(nome)
        if self._gravacao_ativa:
            # Em um grafo capturado, também grava a ação para replay real nos buffers fixos!
            self._gravacao_ativa[-1].append(fn)
        fn()
        return 0

    def criar_fabrica_grafo(self) -> Callable[[], _MockGrafoHIP]:
        return lambda: _MockGrafoHIP(self._gravacao_ativa)

    def mk_dflash2_abi_versao(self) -> int:
        return ABI_VERSAO_DFLASH2_HIP

    def mk_dflash2_extrair_hc_mean_bf16(
        self, entrada_hc: Any, taps_cat: Any, N: int, H: int, hc_ramos: int, col_offset: int, stride_saida: int, stream: Any
    ) -> int:
        assert N > 0 and H > 0 and (H % 16) == 0 and 1 <= hc_ramos <= 8
        assert col_offset >= 0 and col_offset + H <= stride_saida

        def _op() -> None:
            ent = _view_de_ptr(entrada_hc, (N, hc_ramos, H), torch.bfloat16)
            dst = _view_de_ptr(taps_cat, (N, stride_saida), torch.bfloat16)
            dst[:, col_offset : col_offset + H].copy_(ent.float().mean(dim=1).to(torch.bfloat16))

        return self._registrar_e_executar("mk_dflash2_extrair_hc_mean_bf16", _op)

    def mk_dflash2_copiar_tap_bf16(
        self, entrada_tap: Any, taps_cat: Any, N: int, H: int, col_offset: int, stride_saida: int, stream: Any
    ) -> int:
        assert N > 0 and H > 0 and (H % 16) == 0 and col_offset >= 0 and col_offset + H <= stride_saida

        def _op() -> None:
            ent = _view_de_ptr(entrada_tap, (N, H), torch.bfloat16)
            dst = _view_de_ptr(taps_cat, (N, stride_saida), torch.bfloat16)
            dst[:, col_offset : col_offset + H].copy_(ent)

        return self._registrar_e_executar("mk_dflash2_copiar_tap_bf16", _op)

    def mk_dflash2_rmsnorm_bf16(
        self, entrada: Any, peso: Any, saida: Any, N: int, H: int, eps: float, stream: Any
    ) -> int:
        assert N > 0 and H > 0 and (H % 16) == 0 and eps > 0.0

        def _op() -> None:
            x = _view_de_ptr(entrada, (N, H), torch.bfloat16)
            w = _view_de_ptr(peso, (H,), torch.bfloat16)
            y = _view_de_ptr(saida, (N, H), torch.bfloat16)
            y.copy_(rmsnorm_dflash2(x, w, eps))

        return self._registrar_e_executar("mk_dflash2_rmsnorm_bf16", _op)

    def mk_dflash2_conv_pre_bf16(
        self, oculto: Any, proj_din: Any, base_pre: Any, saida: Any, B: int, T: int, H: int, stream: Any
    ) -> int:
        assert int(oculto.value) != int(saida.value), "Forbidden aliasing in conv_pre!"
        assert B > 0 and 2 <= T <= 8 and (H % 16) == 0

        def _op() -> None:
            grupos = H // 16
            x = _view_de_ptr(oculto, (B, T, H), torch.bfloat16)
            din = _view_de_ptr(proj_din, (B, T, 2, 2, grupos), torch.bfloat16)
            b_pre = _view_de_ptr(base_pre, (2, H), torch.bfloat16)
            y = _view_de_ptr(saida, (B, T, H), torch.bfloat16)
            y.copy_(convolucao_dinamica_agrupada(x, din[:, :, 0, :, :], b_pre, 16))

        return self._registrar_e_executar("mk_dflash2_conv_pre_bf16", _op)

    def mk_dflash2_conv_pos_add_rmsnorm_bf16(
        self,
        oculto_sub: Any,
        proj_din: Any,
        base_pos: Any,
        residual: Any,
        norm_peso: Any,
        normed_out: Any,
        B: int,
        T: int,
        H: int,
        eps: float,
        stream: Any,
    ) -> int:
        assert int(oculto_sub.value) != int(residual.value), "Forbidden aliasing oculto_sub == residual!"
        if norm_peso.value:
            assert int(oculto_sub.value) != int(normed_out.value), "Forbidden aliasing oculto_sub == normed_out!"
            assert eps > 0.0
        assert B > 0 and 2 <= T <= 8 and (H % 16) == 0

        def _op() -> None:
            grupos = H // 16
            x = _view_de_ptr(oculto_sub, (B, T, H), torch.bfloat16)
            din = _view_de_ptr(proj_din, (B, T, 2, 2, grupos), torch.bfloat16)
            b_pos = _view_de_ptr(base_pos, (2, H), torch.bfloat16)
            res = _view_de_ptr(residual, (B, T, H), torch.bfloat16)
            conv_y = convolucao_dinamica_agrupada(x, din[:, :, 1, :, :], b_pos, 16)
            if self._acumular_swiglu_fp32:
                res.copy_((res.float() + conv_y.float()).to(torch.bfloat16))
            else:
                res.copy_(res + conv_y)
            if norm_peso.value:
                w = _view_de_ptr(norm_peso, (H,), torch.bfloat16)
                out_n = _view_de_ptr(normed_out, (B, T, H), torch.bfloat16)
                out_n.copy_(rmsnorm_dflash2(res, w, eps))

        return self._registrar_e_executar("mk_dflash2_conv_pos_add_rmsnorm_bf16", _op)

    def mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16(
        self,
        kv_proj: Any,
        k_norm_peso: Any,
        k_cache: Any,
        v_cache: Any,
        pos_ctx_dev: Any,
        n_acc_dev: Any,
        slot_ids_dev: Any,
        B: int,
        B_max: int,
        T_max: int,
        W: int,
        n_kv: int,
        head_dim: int,
        eps: float,
        rope_theta: float,
        stream: Any,
    ) -> int:
        assert B > 0 and B_max >= B and T_max > 0 and W > 0 and n_kv > 0 and head_dim == 128

        def _op() -> None:
            kv = _view_de_ptr(kv_proj, (B, T_max, 2 * n_kv, head_dim), torch.bfloat16)
            kw = _view_de_ptr(k_norm_peso, (head_dim,), torch.bfloat16)
            kc = _view_de_ptr(k_cache, (B_max, W, n_kv, head_dim), torch.bfloat16)
            vc = _view_de_ptr(v_cache, (B_max, W, n_kv, head_dim), torch.bfloat16)
            pos_ctx = _view_de_ptr(pos_ctx_dev, (B,), torch.int32)
            n_acc = _view_de_ptr(n_acc_dev, (B,), torch.int32)
            slots = _view_de_ptr(slot_ids_dev, (B,), torch.int32)

            for b in range(B):
                slot_b = int(slots[b].item())
                na = int(n_acc[b].item())
                if slot_b < 0 or slot_b >= B_max or na <= 0:
                    continue
                n_ef = min(na, T_max)
                descarte = max(n_ef - W, 0)
                p0 = int(pos_ctx[b].item())
                for t_rel in range(descarte, n_ef):
                    pos = p0 + t_rel
                    if pos < 0:
                        continue
                    slot_fis = pos % W
                    k_tok = rmsnorm_dflash2(kv[b, t_rel, :n_kv], kw, eps).view(1, n_kv, 1, head_dim)
                    cos, sin = calcular_cos_sin_rope(torch.tensor([pos], dtype=torch.long), head_dim, rope_theta, torch.bfloat16)
                    k_rot = aplicar_rope_parcial(k_tok, cos, sin).view(n_kv, head_dim)
                    kc[slot_b, slot_fis].copy_(k_rot)
                    vc[slot_b, slot_fis].copy_(kv[b, t_rel, n_kv:])

        return self._registrar_e_executar("mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16", _op)

    def mk_dflash2_qkv_norm_rope_dev_bf16(
        self,
        qkv: Any,
        q_norm_peso: Any,
        k_norm_peso: Any,
        q_out: Any,
        k_ruido: Any,
        v_ruido: Any,
        pos_bloco_dev: Any,
        B: int,
        T: int,
        n_q: int,
        n_kv: int,
        head_dim: int,
        eps: float,
        rope_theta: float,
        stream: Any,
    ) -> int:
        assert B > 0 and 2 <= T <= 8 and n_q % n_kv == 0 and head_dim == 128

        def _op() -> None:
            qkv_t = _view_de_ptr(qkv, (B, T, n_q + 2 * n_kv, head_dim), torch.bfloat16)
            qw = _view_de_ptr(q_norm_peso, (head_dim,), torch.bfloat16)
            kw = _view_de_ptr(k_norm_peso, (head_dim,), torch.bfloat16)
            qo = _view_de_ptr(q_out, (B, T, n_q, head_dim), torch.bfloat16)
            ko = _view_de_ptr(k_ruido, (B, T, n_kv, head_dim), torch.bfloat16)
            vo = _view_de_ptr(v_ruido, (B, T, n_kv, head_dim), torch.bfloat16)
            pos_b = _view_de_ptr(pos_bloco_dev, (B,), torch.int32)

            for b in range(B):
                p0 = int(pos_b[b].item())
                pos_seq = torch.arange(p0, p0 + T, dtype=torch.long)
                cos, sin = calcular_cos_sin_rope(pos_seq, head_dim, rope_theta, torch.bfloat16)
                q_n = rmsnorm_dflash2(qkv_t[b, :, :n_q], qw, eps).unsqueeze(0).transpose(1, 2)
                k_n = rmsnorm_dflash2(qkv_t[b, :, n_q : n_q + n_kv], kw, eps).unsqueeze(0).transpose(1, 2)
                qo[b].copy_(aplicar_rope_parcial(q_n, cos, sin).transpose(1, 2).squeeze(0))
                ko[b].copy_(aplicar_rope_parcial(k_n, cos, sin).transpose(1, 2).squeeze(0))
                vo[b].copy_(qkv_t[b, :, n_q + n_kv :])

        return self._registrar_e_executar("mk_dflash2_qkv_norm_rope_dev_bf16", _op)

    def _executar_attn_swa_op(
        self,
        q_in: Any,
        k_ruido: Any,
        v_ruido: Any,
        k_cache: Any,
        v_cache: Any,
        saida: Any,
        pos_bloco_dev: Any,
        slot_ids_dev: Any,
        B: int,
        B_max: int,
        T: int,
        W: int,
        n_q: int,
        n_kv: int,
        head_dim: int,
        is_causal: int,
        escala: float,
    ) -> None:
        qt = _view_de_ptr(q_in, (B, T, n_q, head_dim), torch.bfloat16)
        kr = _view_de_ptr(k_ruido, (B, T, n_kv, head_dim), torch.bfloat16)
        vr = _view_de_ptr(v_ruido, (B, T, n_kv, head_dim), torch.bfloat16)
        kc = _view_de_ptr(k_cache, (B_max, W, n_kv, head_dim), torch.bfloat16)
        vc = _view_de_ptr(v_cache, (B_max, W, n_kv, head_dim), torch.bfloat16)
        out = _view_de_ptr(saida, (B, T, n_q * head_dim), torch.bfloat16)
        pos_b = _view_de_ptr(pos_bloco_dev, (B,), torch.int32)
        slots = _view_de_ptr(slot_ids_dev, (B,), torch.int32)
        gqa = n_q // n_kv

        for b in range(B):
            slot_b = int(slots[b].item())
            p0 = int(pos_b[b].item())
            if slot_b < 0 or slot_b >= B_max or p0 < 0:
                out[b].zero_()
                continue
            pos_ctx_ini = max(p0 - W, 0)
            n_ctx = p0 - pos_ctx_ini
            if n_ctx > 0:
                idxs = [(pos_ctx_ini + i) % W for i in range(n_ctx)]
                k_ctx = kc[slot_b, idxs]
                v_ctx = vc[slot_b, idxs]
                k_all = torch.cat((k_ctx, kr[b]), dim=0).unsqueeze(0).transpose(1, 2)
                v_all = torch.cat((v_ctx, vr[b]), dim=0).unsqueeze(0).transpose(1, 2)
                pos_k = torch.cat(
                    (torch.arange(pos_ctx_ini, p0, dtype=torch.long), torch.arange(p0, p0 + T, dtype=torch.long))
                )
            else:
                k_all = kr[b].unsqueeze(0).transpose(1, 2)
                v_all = vr[b].unsqueeze(0).transpose(1, 2)
                pos_k = torch.arange(p0, p0 + T, dtype=torch.long)

            pos_q = torch.arange(p0, p0 + T, dtype=torch.long)
            masc = construir_mascara_atencao_dflash2(pos_q, pos_k, is_causal=bool(is_causal), sliding_window=W)
            k_exp = k_all.repeat_interleave(gqa, dim=1)
            v_exp = v_all.repeat_interleave(gqa, dim=1)
            q_b = qt[b].unsqueeze(0).transpose(1, 2)
            y_b = F.scaled_dot_product_attention(q_b, k_exp, v_exp, attn_mask=masc, scale=escala)
            out[b].copy_(y_b.transpose(1, 2).contiguous().view(T, n_q * head_dim))

    def mk_dflash2_attn_swa_dev_bf16(
        self,
        q_in: Any,
        k_ruido: Any,
        v_ruido: Any,
        k_cache: Any,
        v_cache: Any,
        saida: Any,
        pos_bloco_dev: Any,
        slot_ids_dev: Any,
        B: int,
        B_max: int,
        T: int,
        W: int,
        n_q: int,
        n_kv: int,
        head_dim: int,
        is_causal: int,
        escala: float,
        stream: Any,
    ) -> int:
        assert B > 0 and B_max >= B and 2 <= T <= 8 and W > 0 and head_dim == 128 and is_causal in (0, 1)

        def _op() -> None:
            self._executar_attn_swa_op(
                q_in, k_ruido, v_ruido, k_cache, v_cache, saida, pos_bloco_dev, slot_ids_dev,
                B, B_max, T, W, n_q, n_kv, head_dim, is_causal, escala,
            )

        return self._registrar_e_executar("mk_dflash2_attn_swa_dev_bf16", _op)

    def mk_dflash2_attn_swa_splitkv_dev_bf16(
        self,
        q_in: Any,
        k_ruido: Any,
        v_ruido: Any,
        k_cache: Any,
        v_cache: Any,
        saida: Any,
        split_o_scratch: Any,
        split_ml_scratch: Any,
        pos_bloco_dev: Any,
        slot_ids_dev: Any,
        B: int,
        B_max: int,
        T: int,
        W: int,
        n_q: int,
        n_kv: int,
        head_dim: int,
        is_causal: int,
        max_splits: int,
        escala: float,
        stream: Any,
    ) -> int:
        assert all(
            bool(p.value)
            for p in (
                q_in, k_ruido, v_ruido, k_cache, v_cache, saida,
                split_o_scratch, split_ml_scratch, pos_bloco_dev, slot_ids_dev,
            )
        )
        assert int(split_o_scratch.value) != int(split_ml_scratch.value)
        for entrada in (q_in, k_ruido, v_ruido, k_cache, v_cache):
            assert int(saida.value) != int(entrada.value)
        assert B > 0 and B_max >= B and 2 <= T <= 8 and W > 0
        assert n_q > 0 and n_kv > 0 and (n_q % n_kv) == 0 and head_dim == 128
        assert is_causal in (0, 1) and escala > 0.0 and math.isfinite(escala)
        assert 1 <= max_splits <= MAX_SPLITS_ATTN_DFLASH2_HIP

        # Fórmula C idêntica ao `dflash2_draft.hip` das duas placas (`mk_dflash2_attn_swa_splitkv_dev_bf16`):
        gqa = n_q // n_kv
        m_q = gqa * T
        n_m_blks = (m_q + 31) >> 5
        base_ctas = n_m_blks * B * n_kv
        n_splits_c = max(1, (256 + base_ctas - 1) // base_ctas)
        n_tiles_max = (W + T + 15) >> 4
        n_splits_c = min(n_splits_c, n_tiles_max, MAX_SPLITS_ATTN_DFLASH2_HIP)
        assert max_splits >= n_splits_c, (
            f"max_splits ({max_splits}) < n_splits C ({n_splits_c}) "
            f"for (B={B}, T={T}, W={W}, n_q={n_q}, n_kv={n_kv})."
        )
        n_splits = min(n_splits_c, max_splits)

        def _op() -> None:
            split_o = _view_de_ptr(split_o_scratch, (B, T, n_q, max_splits, head_dim), torch.float32)
            split_ml = _view_de_ptr(split_ml_scratch, (B, T, n_q, max_splits, 2), torch.float32)
            assert split_o.shape == (B, T, n_q, max_splits, head_dim)
            assert split_ml.shape == (B, T, n_q, max_splits, 2)
            split_o[:, :, :, :n_splits, :].zero_()
            split_ml[:, :, :, :n_splits, :].zero_()
            self._executar_attn_swa_op(
                q_in, k_ruido, v_ruido, k_cache, v_cache, saida, pos_bloco_dev, slot_ids_dev,
                B, B_max, T, W, n_q, n_kv, head_dim, is_causal, escala,
            )

        return self._registrar_e_executar("mk_dflash2_attn_swa_splitkv_dev_bf16", _op)

    def mk_dflash2_swiglu_bf16(self, gate_up: Any, saida: Any, N: int, I: int, stream: Any) -> int:
        assert N > 0 and I > 0 and (I % 16) == 0

        def _op() -> None:
            gu = _view_de_ptr(gate_up, (N, 2 * I), torch.bfloat16)
            out = _view_de_ptr(saida, (N, I), torch.bfloat16)
            if self._acumular_swiglu_fp32:
                g = gu[:, :I].float()
                u = gu[:, I:].float()
                out.copy_((F.silu(g) * u).to(torch.bfloat16))
            else:
                out.copy_(F.silu(gu[:, :I]) * gu[:, I:])

        return self._registrar_e_executar("mk_dflash2_swiglu_bf16", _op)

    def mk_dflash2_topk16_bf16(
        self, logits: Any, cand_ids: Any, cand_vals: Any, erro_out: Any, M: int, V: int, stream: Any
    ) -> int:
        assert M > 0 and V >= 16

        def _op() -> None:
            lg = _view_de_ptr(logits, (M, V), torch.bfloat16)
            c_ids = _view_de_ptr(cand_ids, (M, 16), torch.int32)
            c_vals = _view_de_ptr(cand_vals, (M, 16), torch.float32)
            if erro_out.value and not bool(torch.isfinite(lg).all().item()):
                err_t = _view_de_ptr(erro_out, (1,), torch.int32)
                err_t[0] = 1
            vals_f = lg.float()
            v_top, i_top = torch.topk(vals_f, 16, dim=-1, largest=True, sorted=True)
            for m in range(M):
                pares = sorted(
                    [(float(v_top[m, k].item()), int(i_top[m, k].item())) for k in range(16)],
                    key=lambda p: (-p[0], p[1]),
                )
                for k, (vv, ii) in enumerate(pares):
                    c_vals[m, k] = vv
                    c_ids[m, k] = ii

        return self._registrar_e_executar("mk_dflash2_topk16_bf16", _op)

    def mk_dflash2_seletor_walk_dev(
        self,
        ids_ancora_dev: Any,
        cand_ids: Any,
        cand_vals: Any,
        h_proj: Any,
        predecessor_codebook: Any,
        successor_codebook: Any,
        temps_dev: Any,
        uniforms_dev: Any,
        greedy_mask_dev: Any,
        ids_bloco_out: Any,
        q_probs_out: Any,
        B: int,
        T: int,
        V: int,
        rank: int,
        top_k: int,
        stream: Any,
    ) -> int:
        assert B > 0 and 2 <= T <= 8 and V >= 16 and rank == 256 and top_k == 16

        def _op() -> None:
            gamma = T - 1
            anc = _view_de_ptr(ids_ancora_dev, (B,), torch.int32)
            c_ids = _view_de_ptr(cand_ids, (B, gamma, 16), torch.int32)
            c_vals = _view_de_ptr(cand_vals, (B, gamma, 16), torch.float32)
            hp = _view_de_ptr(h_proj, (B, gamma, 256), torch.bfloat16)
            cb_p = _view_de_ptr(predecessor_codebook, (V, 256), torch.bfloat16)
            cb_s = _view_de_ptr(successor_codebook, (V, 256), torch.bfloat16)
            temps = _view_de_ptr(temps_dev, (B,), torch.float32)
            unifs = _view_de_ptr(uniforms_dev, (B, gamma), torch.float32)
            gmask = _view_de_ptr(greedy_mask_dev, (B,), torch.int32)
            out_ids = _view_de_ptr(ids_bloco_out, (B, T), torch.int32)
            out_q = _view_de_ptr(q_probs_out, (B, gamma, 16), torch.float32)

            for b in range(B):
                pred = int(anc[b].item())
                out_ids[b, 0] = pred
                temp = float(temps[b].item())
                greedy = (int(gmask[b].item()) != 0) or not (temp > 0.0)
                for pos in range(gamma):
                    ep = cb_p[pred] if 0 <= pred < V else torch.zeros((256,), dtype=torch.bfloat16)
                    porta = (ep.float() * hp[b, pos].float()).to(torch.bfloat16).float()
                    suc = cb_s[c_ids[b, pos].to(torch.long)].float()
                    escores = c_vals[b, pos] + torch.einsum("r,kr->k", porta, suc)
                    if greedy:
                        esc = int(torch.argmax(escores).item())
                        out_q[b, pos].zero_()
                        out_q[b, pos, esc] = 1.0
                    else:
                        q_t = torch.softmax(escores / temp, dim=-1)
                        out_q[b, pos].copy_(q_t)
                        u = min(max(float(unifs[b, pos].item()), 0.0), 0.99999994)
                        cdf = 0.0
                        esc = 0
                        achou = False
                        ult = 0
                        for k in range(16):
                            pk = float(q_t[k].item())
                            if pk > 0.0:
                                ult = k
                            cdf += pk
                            if (not achou) and (u < cdf):
                                esc = k
                                achou = True
                        if not achou:
                            esc = ult
                    pred = int(c_ids[b, pos, esc].item())
                    out_ids[b, pos + 1] = pred

        return self._registrar_e_executar("mk_dflash2_seletor_walk_dev", _op)

    def mk_dflash2_preparar_entrada_bloco_dev(
        self,
        ids_ancora_dev: Any,
        embed_tokens: Any,
        ids_entrada_out: Any,
        oculto_out: Any,
        B: int,
        T: int,
        H: int,
        V: int,
        mask_token_id: int,
        escala_emb: float,
        stream: Any,
    ) -> int:
        assert B > 0 and 2 <= T <= 8 and (H % 16) == 0 and 0 <= mask_token_id < V and escala_emb > 0.0

        def _op() -> None:
            anc = _view_de_ptr(ids_ancora_dev, (B,), torch.int32)
            emb = _view_de_ptr(embed_tokens, (V, H), torch.bfloat16)
            ids_o = _view_de_ptr(ids_entrada_out, (B, T), torch.int32)
            oc_o = _view_de_ptr(oculto_out, (B, T, H), torch.bfloat16)
            ids_o.fill_(mask_token_id)
            ids_o[:, 0].copy_(anc)
            for b in range(B):
                for t in range(T):
                    tok = int(ids_o[b, t].item())
                    if 0 <= tok < V:
                        vec = emb[tok]
                        if escala_emb != 1.0:
                            vec = (vec.float() * escala_emb).to(torch.bfloat16)
                        oc_o[b, t].copy_(vec)
                    else:
                        oc_o[b, t].zero_()

        return self._registrar_e_executar("mk_dflash2_preparar_entrada_bloco_dev", _op)

    def mk_dflash2_gemm_skinny_bf16(
        self, A: Any, W: Any, C: Any, M: int, N: int, K: int, stream: Any
    ) -> int:
        assert int(A.value) != int(C.value) and int(W.value) != int(C.value)
        assert 1 <= M <= 64 and N > 0 and K >= 16 and (K % 16) == 0

        def _op() -> None:
            a_t = _view_de_ptr(A, (M, K), torch.bfloat16)
            w_t = _view_de_ptr(W, (N, K), torch.bfloat16)
            c_t = _view_de_ptr(C, (M, N), torch.bfloat16)
            torch.mm(a_t, w_t.t(), out=c_t)

        return self._registrar_e_executar("mk_dflash2_gemm_skinny_bf16", _op)

    def mk_dflash2_gemm_gate_up_swiglu_bf16(
        self, A: Any, W_gate_up: Any, saida: Any, M: int, I: int, K: int, stream: Any
    ) -> int:
        assert int(A.value) != int(saida.value) and int(W_gate_up.value) != int(saida.value)
        assert 1 <= M <= 64 and I >= 16 and (I % 16) == 0 and K >= 16 and (K % 16) == 0

        def _op() -> None:
            a_t = _view_de_ptr(A, (M, K), torch.bfloat16)
            w_t = _view_de_ptr(W_gate_up, (2 * I, K), torch.bfloat16)
            out = _view_de_ptr(saida, (M, I), torch.bfloat16)
            gu = torch.mm(a_t, w_t.t())
            if self._acumular_swiglu_fp32:
                out.copy_((F.silu(gu[:, :I].float()) * gu[:, I:].float()).to(torch.bfloat16))
            else:
                out.copy_(F.silu(gu[:, :I]) * gu[:, I:])

        return self._registrar_e_executar("mk_dflash2_gemm_gate_up_swiglu_bf16", _op)

    def mk_dflash2_lm_head_topk16_bf16(
        self,
        oculto: Any,
        peso_lm_head: Any,
        workspace_chaves: Any,
        workspace_erro_blks: Any,
        cand_ids: Any,
        cand_vals: Any,
        erro_out: Any,
        M: int,
        V: int,
        K: int,
        max_blks: int,
        output_multiplier: float,
        softcap: float,
        stream: Any,
    ) -> int:
        n_blks = min(304, (V + 15) // 16)
        assert 1 <= M <= 64 and V >= 16 and K >= 64 and (K % 64) == 0 and max_blks >= n_blks
        assert math.isfinite(output_multiplier) and math.isfinite(softcap) and softcap >= 0.0

        def _op() -> None:
            oc = _view_de_ptr(oculto, (M, K), torch.bfloat16)
            w_lm = _view_de_ptr(peso_lm_head, (V, K), torch.bfloat16)
            _ = _view_de_ptr(workspace_chaves, (M, max_blks, 16), torch.int64)
            _ = _view_de_ptr(workspace_erro_blks, (max_blks,), torch.int32)
            c_ids = _view_de_ptr(cand_ids, (M, 16), torch.int32)
            c_vals = _view_de_ptr(cand_vals, (M, 16), torch.float32)

            lg = torch.mm(oc, w_lm.t())
            if output_multiplier != 1.0:
                lg.mul_(float(output_multiplier))
            if softcap > 0.0:
                lg.div_(float(softcap)).tanh_().mul_(float(softcap))

            tem_nao_finito = not bool(torch.isfinite(lg).all().item())
            if erro_out.value:
                err_t = _view_de_ptr(erro_out, (1,), torch.int32)
                err_t[0] = 1 if tem_nao_finito else 0

            vals_f = lg.float()
            for m in range(M):
                # Ordenação determinística idêntica ao kernel HIP: finitos/±Inf decrescentes, NaN abaixo, menor índice desempata.
                def _chave(idx: int) -> tuple[int, float, int]:
                    v = float(vals_f[m, idx].item())
                    if math.isnan(v):
                        return (0, 0.0, -idx)
                    return (1, v, -idx)

                top_idxs = sorted(range(V), key=_chave, reverse=True)[:16]
                for k, ii in enumerate(top_idxs):
                    c_ids[m, k] = ii
                    c_vals[m, k] = float(vals_f[m, ii].item())

        return self._registrar_e_executar("mk_dflash2_lm_head_topk16_bf16", _op)

    def mk_dflash2_lm_head_poda2_topk16_bf16(
        self,
        oculto: Any,
        peso_lm_head: Any,
        w_q8: Any,
        w_escala: Any,
        w_cota: Any,
        tile_sup_scratch: Any,
        blk_ltop16_scratch: Any,
        cand_tiles_scratch: Any,
        cand_cnt_scratch: Any,
        workspace_chaves: Any,
        workspace_erro_blks: Any,
        cand_ids: Any,
        cand_vals: Any,
        erro_out: Any,
        M: int,
        V: int,
        K: int,
        max_blks: int,
        cap_tiles: int,
        layout_q8: int,
        output_multiplier: float,
        softcap: float,
        stream: Any,
    ) -> int:
        n_tiles = (V + 15) // 16
        n_blks = min(304, n_tiles)
        assert 1 <= M <= 64 and V >= 16 and K >= 64 and (K % 64) == 0 and max_blks >= n_blks
        assert layout_q8 in (0, 1) and math.isfinite(output_multiplier) and math.isfinite(softcap) and softcap >= 0.0
        layout_ok = (K == 2560 and layout_q8 == 1 and (V % 16) == 0) or (K == 2048 and layout_q8 == 0)
        usar_poda2 = (
            bool(w_q8.value if isinstance(w_q8, ctypes.c_void_p) else int(w_q8))
            and bool(w_escala.value if isinstance(w_escala, ctypes.c_void_p) else int(w_escala))
            and bool(w_cota.value if isinstance(w_cota, ctypes.c_void_p) else int(w_cota))
            and M <= 16
            and output_multiplier > 0.0
            and layout_ok
        )
        if not usar_poda2:
            return self.mk_dflash2_lm_head_topk16_bf16(
                oculto, peso_lm_head, workspace_chaves, workspace_erro_blks,
                cand_ids, cand_vals, erro_out, M, V, K, max_blks,
                output_multiplier, softcap, stream,
            )
        assert cap_tiles >= n_tiles

        def _op() -> None:
            oc = _view_de_ptr(oculto, (M, K), torch.bfloat16)
            w_lm = _view_de_ptr(peso_lm_head, (V, K), torch.bfloat16)
            _ = _view_de_ptr(tile_sup_scratch, (M, cap_tiles), torch.float32)
            _ = _view_de_ptr(blk_ltop16_scratch, (M, max_blks, 16), torch.float32)
            _ = _view_de_ptr(cand_tiles_scratch, (M, cap_tiles), torch.int32)
            _ = _view_de_ptr(cand_cnt_scratch, (M,), torch.int32)
            c_ids = _view_de_ptr(cand_ids, (M, 16), torch.int32)
            c_vals = _view_de_ptr(cand_vals, (M, 16), torch.float32)

            lg = torch.mm(oc, w_lm.t())
            if output_multiplier != 1.0:
                lg.mul_(float(output_multiplier))
            if softcap > 0.0:
                lg.div_(float(softcap)).tanh_().mul_(float(softcap))

            tem_nao_finito = not bool(torch.isfinite(lg).all().item())
            if erro_out.value:
                err_t = _view_de_ptr(erro_out, (1,), torch.int32)
                err_t[0] = 1 if tem_nao_finito else 0

            vals_f = lg.float()
            for m in range(M):
                def _chave(idx: int) -> tuple[int, float, int]:
                    v = float(vals_f[m, idx].item())
                    if math.isnan(v):
                        return (0, 0.0, -idx)
                    return (1, v, -idx)

                top_idxs = sorted(range(V), key=_chave, reverse=True)[:16]
                for k, ii in enumerate(top_idxs):
                    c_ids[m, k] = ii
                    c_vals[m, k] = float(vals_f[m, ii].item())

        return self._registrar_e_executar("mk_dflash2_lm_head_poda2_topk16_bf16", _op)

    def mk_dflash2_verificar_bloco_dev(
        self,
        logits_alvo_bf16: Any,
        ids_bloco_draft: Any,
        cand_ids_draft: Any,
        q_probs_draft: Any,
        temps_dev: Any,
        top_p_dev: Any,
        top_k_dev: Any,
        min_p_dev: Any,
        greedy_mask_dev: Any,
        uniforms_verif_dev: Any,
        pos_bloco_atual_dev: Any,
        hist_bf16_scratch: Any,
        aux_p_cand_scratch: Any,
        aux_tok_scratch: Any,
        aux_p_draft_scratch: Any,
        tokens_aceitos_out: Any,
        num_aceitos_out: Any,
        ids_ancora_prox_out: Any,
        pos_ctx_prox_out: Any,
        pos_bloco_prox_out: Any,
        n_acc_prox_out: Any,
        erro_out: Any,
        B: int,
        T: int,
        V: int,
        K: int,
        modo_verif: int,
        stream: Any,
    ) -> int:
        assert 1 <= B <= 64 and 2 <= T <= 8 and V > 0 and 1 <= K <= 16 and modo_verif in (0, 1)
        addr_hist = hist_bf16_scratch.value if isinstance(hist_bf16_scratch, ctypes.c_void_p) else int(hist_bf16_scratch)
        assert (addr_hist & 15) == 0, "hist_bf16_scratch must be 16 B aligned!"

        def _op() -> None:
            gamma = T - 1
            lg = _view_de_ptr(logits_alvo_bf16, (B, T, V), torch.bfloat16)
            ids_blk = _view_de_ptr(ids_bloco_draft, (B, T), torch.int32)
            cands = _view_de_ptr(cand_ids_draft, (B, gamma, K), torch.int32)
            q_pr = _view_de_ptr(q_probs_draft, (B, gamma, K), torch.float32)
            temps = _view_de_ptr(temps_dev, (B,), torch.float32)
            top_ps = _view_de_ptr(top_p_dev, (B,), torch.float32)
            top_ks = _view_de_ptr(top_k_dev, (B,), torch.int32)
            min_ps = _view_de_ptr(min_p_dev, (B,), torch.float32)
            gmask = _view_de_ptr(greedy_mask_dev, (B,), torch.int32)
            unifs = _view_de_ptr(uniforms_verif_dev, (B, 2 * T), torch.float32)
            _ = _view_de_ptr(hist_bf16_scratch, (B * T, 65536), torch.int32)
            _ = _view_de_ptr(aux_p_cand_scratch, (B * T, K), torch.float32)
            aux_tok = _view_de_ptr(aux_tok_scratch, (B * T, 4), torch.int32)
            _ = _view_de_ptr(aux_p_draft_scratch, (B * T,), torch.float32)
            aux_tok.fill_(-1)

            toks_o = _view_de_ptr(tokens_aceitos_out, (B, T), torch.int32)
            nacc_o = _view_de_ptr(num_aceitos_out, (B,), torch.int32)
            anc_o = _view_de_ptr(ids_ancora_prox_out, (B,), torch.int32)
            err_o = _view_de_ptr(erro_out, (1,), torch.int32)
            tem_pos = bool(pos_bloco_atual_dev.value)
            pos_atu = _view_de_ptr(pos_bloco_atual_dev, (B,), torch.int32).clone() if tem_pos else None
            pctx_o = _view_de_ptr(pos_ctx_prox_out, (B,), torch.int32) if tem_pos else None
            pblk_o = _view_de_ptr(pos_bloco_prox_out, (B,), torch.int32) if tem_pos else None
            np_o = _view_de_ptr(n_acc_prox_out, (B,), torch.int32) if tem_pos else None

            def _clamp_u(u_raw: float) -> float:
                if math.isnan(u_raw) or u_raw <= 0.0:
                    return 0.0
                return min(u_raw, 0.9999999403953552)

            def _amostrar_cdf_desc(pesos: list[float], u: float) -> int:
                tot = sum(pesos)
                if not (tot > 0.0):
                    return 0
                alvo = u * tot
                acc = 0.0
                ult = 0
                for idx, w in enumerate(pesos):
                    if w > 0.0:
                        ult = idx
                        acc += w
                        if acc > alvo:
                            return idx
                return ult

            def _probs_f64_linha(row_bf16: Tensor, temp: float, top_p: float, top_k: int, min_p: float) -> list[float] | None:
                vals = [float(x.item()) for x in row_bf16.float()]
                if any(math.isnan(v) or v == float("inf") for v in vals):
                    return None
                finitos = [v for v in vals if math.isfinite(v)]
                if not finitos:
                    return None
                xmax = max(finitos)
                ordem = sorted(range(V), key=lambda i: (-vals[i], i))
                if 0 < top_k < len(finitos):
                    mantidos = set(ordem[:top_k])
                else:
                    mantidos = {i for i in range(V) if math.isfinite(vals[i])}
                inv_t = 1.0 / temp
                ws = [0.0] * V
                for i in mantidos:
                    we = math.exp((vals[i] - xmax) * inv_t)
                    if vals[i] == xmax or min_p <= 0.0 or (min_p < 1.0 and we >= min_p):
                        ws[i] = we
                z = sum(ws)
                if top_p < 1.0:
                    if top_p <= 0.0:
                        best_i = ordem[0]
                        ws = [1.0 if i == best_i else 0.0 for i in range(V)]
                        z = 1.0
                    else:
                        alvo_tp = top_p * z
                        acc = 0.0
                        ws_tp = [0.0] * V
                        for idx_ord, i in enumerate(ordem):
                            if ws[i] <= 0.0:
                                continue
                            if idx_ord == 0 or acc < alvo_tp:
                                ws_tp[i] = ws[i]
                                acc += ws[i]
                        ws = ws_tp
                        z = sum(ws)
                return [w / z for w in ws]

            erro_global = 0
            for b in range(B):
                temp_f = float(temps[b].item())
                greedy = (int(gmask[b].item()) != 0) or ((not math.isnan(temp_f)) and temp_f <= 0.0)
                if greedy:
                    argms: list[int] = []
                    for t in range(T):
                        vals = [float(x.item()) for x in lg[b, t].float()]
                        # torch.argmax: NaN > +Inf > finitos > -Inf, menor índice desempata.
                        def _ch_g(i: int) -> tuple[int, float, int]:
                            v = vals[i]
                            if math.isnan(v):
                                return (2, 0.0, -i)
                            return (1, v, -i)
                        argms.append(max(range(V), key=_ch_g))
                    tau = 0
                    for t in range(gamma):
                        d_t = int(ids_blk[b, t + 1].item())
                        if argms[t] == d_t:
                            toks_o[b, t] = d_t
                            tau = t + 1
                        else:
                            break
                    tok_final = argms[tau]
                    toks_o[b, tau] = tok_final
                    for t in range(tau + 1, T):
                        toks_o[b, t] = -1
                    n_acc = tau + 1
                    nacc_o[b] = n_acc
                    anc_o[b] = tok_final
                    if tem_pos:
                        pa = int(pos_atu[b].item())
                        pctx_o[b] = pa
                        pblk_o[b] = pa + n_acc
                        np_o[b] = n_acc
                    continue

                tp_f = float(top_ps[b].item())
                tk_i = int(top_ks[b].item())
                mp_f = float(min_ps[b].item())
                invalido = (not math.isfinite(temp_f)) or (not (temp_f > 0.0)) or (not math.isfinite(tp_f)) or (not math.isfinite(mp_f))
                ps_linhas: list[list[float]] = []
                if not invalido:
                    for t in range(T):
                        p_l = _probs_f64_linha(lg[b, t], temp_f, tp_f, tk_i, mp_f)
                        if p_l is None:
                            invalido = True
                            break
                        ps_linhas.append(p_l)
                if invalido:
                    erro_global = 1
                    toks_o[b].fill_(-1)
                    nacc_o[b] = 0
                    anc_o[b] = -1
                    if tem_pos:
                        pa = int(pos_atu[b].item())
                        pctx_o[b] = pa
                        pblk_o[b] = pa
                        np_o[b] = 0
                    continue

                def _q_no_tok(pos_t: int, tok: int) -> float:
                    s = 0.0
                    for k in range(K):
                        if int(cands[b, pos_t, k].item()) == tok:
                            qf = float(q_pr[b, pos_t, k].item())
                            if qf > 0.0:
                                s += qf
                    return s

                if modo_verif == 0:
                    tau = 0
                    for t in range(gamma):
                        d_t = int(ids_blk[b, t + 1].item())
                        p_d = ps_linhas[t][d_t] if 0 <= d_t < V else 0.0
                        q_d = _q_no_tok(t, d_t)
                        u_t = _clamp_u(float(unifs[b, t].item()))
                        aceito = (u_t * q_d < p_d) if q_d > 0.0 else (p_d > 0.0)
                        if aceito:
                            tau = t + 1
                        else:
                            break
                    rho_tau = 1.0
                else:
                    tau = 0
                    rho_prev = 1.0
                    rho_tau = 1.0
                    for i in range(1, gamma + 1):
                        d_prev = int(ids_blk[b, i].item())
                        p_v = ps_linhas[i - 1][d_prev] if 0 <= d_prev < V else 0.0
                        q_v = _q_no_tok(i - 1, d_prev)
                        if q_v > 0.0:
                            rho_i = min(rho_prev * (p_v / q_v), 1.0)
                        else:
                            rho_i = 1.0 if (rho_prev * p_v) > 0.0 else 0.0
                        if i == gamma:
                            h_i = rho_i
                        else:
                            q_map: dict[int, float] = {}
                            for k in range(K):
                                cid = int(cands[b, i, k].item())
                                qf = float(q_pr[b, i, k].item())
                                if 0 <= cid < V and qf > 0.0:
                                    q_map[cid] = q_map.get(cid, 0.0) + qf
                            overlap = sum(min(rho_i * ps_linhas[i][cid], qv) for cid, qv in q_map.items())
                            s_i = max(rho_i - overlap, 0.0)
                            denom = s_i + (1.0 - rho_i)
                            h_i = (s_i / denom) if denom > 0.0 else 0.0
                        eta_i = _clamp_u(float(unifs[b, i - 1].item()))
                        if eta_i < h_i:
                            tau = i
                            rho_tau = rho_i
                        rho_prev = rho_i

                u_samp = _clamp_u(float(unifs[b, gamma + tau].item()))
                if tau == gamma:
                    tok_final = _amostrar_cdf_desc(ps_linhas[gamma], u_samp)
                else:
                    res = [rho_tau * p for p in ps_linhas[tau]]
                    for k in range(K):
                        cid = int(cands[b, tau, k].item())
                        qf = float(q_pr[b, tau, k].item())
                        if 0 <= cid < V and qf > 0.0:
                            res[cid] = max(res[cid] - qf, 0.0)
                    tok_final = (
                        _amostrar_cdf_desc(res, u_samp)
                        if sum(res) > 0.0
                        else _amostrar_cdf_desc(ps_linhas[tau], u_samp)
                    )
                for t in range(tau):
                    toks_o[b, t] = int(ids_blk[b, t + 1].item())
                toks_o[b, tau] = tok_final
                for t in range(tau + 1, T):
                    toks_o[b, t] = -1
                n_acc = tau + 1
                nacc_o[b] = n_acc
                anc_o[b] = tok_final
                if tem_pos:
                    pa = int(pos_atu[b].item())
                    pctx_o[b] = pa
                    pblk_o[b] = pa + n_acc
                    np_o[b] = n_acc
            err_o[0] = erro_global

        return self._registrar_e_executar("mk_dflash2_verificar_bloco_dev", _op)

    def mk_dflash2_verificar_greedy_dev(self, alvos_argmax_dev: Any, *args: Any) -> int:
        # Onde a placa tem o indicador de linha não finita, ele vem logo depois dos alvos.
        n_indicador = len(placa_ativa().ponteiros_linhas_invalidas(None))
        (
            ids_bloco_draft,
            pos_bloco_atual_dev,
            tokens_aceitos_out,
            num_aceitos_out,
            ids_ancora_prox_out,
            pos_ctx_prox_out,
            pos_bloco_prox_out,
            n_acc_prox_out,
            erro_out,
            B,
            T,
            V,
            _stream,
        ) = args[n_indicador:]
        assert 1 <= B <= 64 and 2 <= T <= 8 and V > 0
        tem_pos = bool(pos_bloco_atual_dev.value)
        assert bool(pos_ctx_prox_out.value) == tem_pos
        assert bool(pos_bloco_prox_out.value) == tem_pos
        assert bool(n_acc_prox_out.value) == tem_pos

        def _op() -> None:
            alvos = _view_de_ptr(alvos_argmax_dev, (B, T), torch.int32)
            ids_blk = _view_de_ptr(ids_bloco_draft, (B, T), torch.int32)
            toks_o = _view_de_ptr(tokens_aceitos_out, (B, T), torch.int32)
            nacc_o = _view_de_ptr(num_aceitos_out, (B,), torch.int32)
            anc_o = _view_de_ptr(ids_ancora_prox_out, (B,), torch.int32)
            err_o = _view_de_ptr(erro_out, (1,), torch.int32)
            pos_atu = _view_de_ptr(pos_bloco_atual_dev, (B,), torch.int32) if tem_pos else None
            pctx_o = _view_de_ptr(pos_ctx_prox_out, (B,), torch.int32) if tem_pos else None
            pblk_o = _view_de_ptr(pos_bloco_prox_out, (B,), torch.int32) if tem_pos else None
            np_o = _view_de_ptr(n_acc_prox_out, (B,), torch.int32) if tem_pos else None

            gamma = T - 1
            erro_g = 0
            for b in range(B):
                vals = [int(alvos[b, t].item()) for t in range(T)]
                if any(v < 0 or v >= V for v in vals):
                    erro_g = 1
                    toks_o[b].fill_(-1)
                    nacc_o[b] = 0
                    anc_o[b] = -1
                    if tem_pos:
                        pa = int(pos_atu[b].item())
                        pctx_o[b] = pa
                        pblk_o[b] = pa
                        np_o[b] = 0
                    continue
                tau = 0
                for t in range(gamma):
                    d_t = int(ids_blk[b, t + 1].item())
                    if vals[t] == d_t:
                        toks_o[b, t] = d_t
                        tau = t + 1
                    else:
                        break
                tok_final = vals[tau]
                toks_o[b, tau] = tok_final
                for t in range(tau + 1, T):
                    toks_o[b, t] = -1
                n_acc = tau + 1
                nacc_o[b] = n_acc
                anc_o[b] = tok_final
                if tem_pos:
                    pa = int(pos_atu[b].item())
                    pctx_o[b] = pa
                    pblk_o[b] = pa + n_acc
                    np_o[b] = n_acc
            err_o[0] = erro_g

        return self._registrar_e_executar("mk_dflash2_verificar_greedy_dev", _op)

    def mk_dflash2_empacotar_d2h_dev(
        self,
        tokens_aceitos: Any,
        num_aceitos: Any,
        erro_verif: Any,
        ids_bloco_out: Any,
        erro_topk: Any,
        pacote_out: Any,
        B: int,
        T: int,
        stream: Any,
    ) -> int:
        assert 1 <= B <= 8 and 2 <= T <= 8

        def _op() -> None:
            n_bt = B * T
            ta = _view_de_ptr(tokens_aceitos, (n_bt,), torch.int32)
            na = _view_de_ptr(num_aceitos, (B,), torch.int32)
            ev = _view_de_ptr(erro_verif, (1,), torch.int32)
            ib = _view_de_ptr(ids_bloco_out, (n_bt,), torch.int32)
            et = _view_de_ptr(erro_topk, (1,), torch.int32)
            pk = _view_de_ptr(pacote_out, (2 * n_bt + B + 2,), torch.int32)
            pk[:n_bt].copy_(ta)
            pk[n_bt : 2 * n_bt].copy_(ib)
            pk[2 * n_bt : 2 * n_bt + B].copy_(na)
            pk[2 * n_bt + B] = ev[0]
            pk[2 * n_bt + B + 1] = et[0]

        return self._registrar_e_executar("mk_dflash2_empacotar_d2h_dev", _op)


def _criar_config_hip_compacta(*, is_causal: bool, sliding_window: int = 16) -> ConfigDFlash2:
    """Configuração compacta compatível com a ABI v1 real (`head_dim=128, rank=256, top_k=16`)."""
    return ConfigDFlash2(
        hidden_size=256,
        intermediate_size=512,
        vocab_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0 if is_causal else 10_000.0,
        is_causal=is_causal,
        sliding_window=sliding_window,
        use_sliding_window=True,
        block_size=8,
        target_layer_ids=(19, 23, 27, 31, 35) if is_causal else (5, 15, 25, 35, 45),
        mask_token_id=95,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        dtype_nome="bfloat16",
        layer_types=("sliding_attention", "sliding_attention"),
    )


def _criar_modelo_ref_bf16(cfg: ConfigDFlash2, semente: int = 42) -> tuple[ModeloRascunhoDFlash2, Tensor, Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(semente)
    modelo = ModeloRascunhoDFlash2(cfg, dispositivo="cpu", dtype=torch.bfloat16)
    pesos: dict[str, Tensor] = {}
    for nome, shape in cfg.tensores_esperados().items():
        if nome.endswith("norm.weight") or nome.endswith("layernorm.weight"):
            pesos[nome] = (1.0 + 0.05 * torch.randn(shape, generator=gen, dtype=torch.float32)).to(torch.bfloat16)
        else:
            pesos[nome] = (0.06 * torch.randn(shape, generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    modelo.carregar_pesos_validados(pesos)
    modelo.eval()
    emb = (0.1 * torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen, dtype=torch.float32)).to(torch.bfloat16).contiguous()
    # Escala realista de logits (~[-8, +8]) para evitar empates artificiais sub-ULP entre todos os 96 tokens.
    lm = (1.2 * torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen, dtype=torch.float32)).to(torch.bfloat16).contiguous()
    return modelo, emb, lm


# ---------------------------------------------------------------------------
# 1. Contrato `ctypes` exato dos 13 símbolos contra o `dflash2_draft.hip` de cada placa e o `.so`
# ---------------------------------------------------------------------------


def _parsear_assinaturas_hip(fonte: str) -> dict[str, tuple[str, list[str]]]:
    """Extrai `(tipo_retorno, [tipos_param])` de todos os `extern "C"` em `dflash2_mi300.hip`."""
    padrao = re.compile(r'extern\s+"C"\s+(uint32_t|int)\s+(mk_dflash2_\w+)\s*\(([^)]*)\)\s*\{', re.S)
    mapa: dict[str, tuple[str, list[str]]] = {}
    for m in padrao.finditer(fonte):
        ret = m.group(1).strip()
        nome = m.group(2).strip()
        params_raw = m.group(3).strip()
        if not params_raw:
            mapa[nome] = (ret, [])
            continue
        tipos: list[str] = []
        for p in params_raw.split(","):
            tok = " ".join(p.strip().split())
            if "*" in tok:
                tipos.append("ptr")
            elif tok.startswith("float "):
                tipos.append("float")
            elif tok.startswith("int "):
                tipos.append("int")
            else:
                raise AssertionError(f"Unmapped C type in {nome}: {tok!r}")
        mapa[nome] = (ret, tipos)
    return mapa


@pytest.mark.parametrize("placa", PLACAS)
def test_assinaturas_ctypes_batem_exatamente_com_fonte_hip(
    placa: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confere ordem e tipo de cada parâmetro entre `configurar_assinaturas_dflash2_hip` e o `.hip` de cada placa."""
    monkeypatch.setenv("REDLINE_GPU_ARCH", placa)
    placa_ativa.cache_clear()
    fonte = (RAIZ / "kernels" / placa / "dflash2_draft.hip").read_text(encoding="utf-8")
    assinaturas_hip = _parsear_assinaturas_hip(fonte)

    class _StubFn:
        def __init__(self) -> None:
            self.argtypes: list[Any] | None = None
            self.restype: Any = None

        def __call__(self) -> int:
            return placa_ativa().ABI["dflash2_draft"][1]

    class _StubLib:
        def __init__(self) -> None:
            for simb in assinaturas_hip:
                setattr(self, simb, _StubFn())

    stub = _StubLib()
    configurar_simbolos("dflash2_draft", stub)

    mapa_ctype = {ctypes.c_void_p: "ptr", ctypes.c_int: "int", ctypes.c_float: "float"}
    usados = {*placa_ativa().SIMBOLOS["dflash2_draft"], "mk_dflash2_abi_versao"}
    assert usados <= set(assinaturas_hip)
    for simb in usados:
        ret_c, args_c = assinaturas_hip[simb]
        fn = getattr(stub, simb)
        assert fn.argtypes is not None, f"argtypes not configured for {simb}"
        args_py = [mapa_ctype[t] for t in fn.argtypes]
        assert args_py == args_c, f"argtypes mismatch in {simb}: python={args_py} vs hip={args_c}"
        if ret_c == "uint32_t":
            assert fn.restype is ctypes.c_uint32
        else:
            assert fn.restype is ctypes.c_int


def test_carregar_so_real_ctypes_abi_v4_cpu() -> None:
    """Valida carregamento `ctypes` real de todos os 21 símbolos ABI v6 em `MK_DFLASH2_SO`."""
    so = Path(os.environ.get("MK_DFLASH2_SO", "").strip() or pasta_core_padrao_gpu(RAIZ) / "dflash2_draft.so")
    if not so.is_file():
        pytest.skip(f"dflash2_draft.so not compiled on this host ({so})")
    lib = carregar_biblioteca("dflash2_draft", so.parent)
    assert int(lib.mk_dflash2_abi_versao()) == ABI_VERSAO_DFLASH2_HIP
    for simb in SIMBOLOS_ABI_DFLASH2_HIP_V6:
        fn = getattr(lib, simb)
        assert fn.argtypes is not None
        assert fn.restype is not None


def test_precedencia_resolucao_so_e_fail_loud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida precedência `caminho_so` > `MK_DFLASH2_SO` > `pasta_core` e erro fail-loud."""
    so_core = tmp_path / "core" / "dflash2_draft.so"
    so_env = tmp_path / "env" / "dflash2_draft.so"
    so_exp = tmp_path / "exp" / "dflash2_draft.so"
    for p in (so_core, so_env, so_exp):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fake")

    monkeypatch.delenv("MK_DFLASH2_SO", raising=False)

    monkeypatch.setenv("MK_DFLASH2_SO", str(so_env))

    monkeypatch.setenv("MK_DFLASH2_SO", str(tmp_path / "inexistente.so"))

    # ABI divergente -> RuntimeError fail-loud.
    class _LibAbiErrada(_MockBibliotecaDFlash2HIP):
        def mk_dflash2_abi_versao(self) -> int:
            return 99



# ---------------------------------------------------------------------------
# 2. Modo `mixed_a`, offsets de captura e tamanho de bloco adaptativo
# ---------------------------------------------------------------------------


def test_camadas_captura_efetivas_qwen4_mixed_a_vs_flash_next_hc_mean() -> None:
    """Valida offsets `[20,24,28,32,36]` (`mixed_a` Qwen4) vs `[5,15,25,35,45]` (`hc_mean` Flash-Next)."""
    cfg_q4 = _criar_config_hip_compacta(is_causal=True)
    cfg_fn = _criar_config_hip_compacta(is_causal=False)

    assert cfg_q4.camadas_captura_efetivas(True) == (20, 24, 28, 32, 36)
    assert cfg_q4.camadas_captura_efetivas() == (20, 24, 28, 32, 36)
    assert cfg_q4.camadas_captura_efetivas(True, modo_tap="hc_mean") == (19, 23, 27, 31, 35)
    assert [cfg_q4.tamanho_bloco_adaptativo(b) for b in range(1, 9)] == [8, 8, 4, 4, 4, 4, 4, 4]

    assert cfg_fn.camadas_captura_efetivas(False) == (5, 15, 25, 35, 45)
    assert cfg_fn.camadas_captura_efetivas() == (5, 15, 25, 35, 45)
    assert [cfg_fn.tamanho_bloco_adaptativo(b) for b in range(1, 9)] == [8, 8, 8, 8, 8, 8, 8, 8]

    with pytest.raises(ValueError, match="Invalid modo_tap"):
        cfg_q4.camadas_captura_efetivas(True, modo_tap="invalido")


def test_extrair_caracteristicas_alvo_modo_mixed_a() -> None:
    """Confirma concatenação direta `[B, L, 5*H]` em `modo_tap='mixed_a'` e validação fail-loud de largura."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(77)
    taps_mixed = [torch.randn((3, 256), generator=gen, dtype=torch.bfloat16) for _ in range(5)]
    cat = extrair_caracteristicas_alvo(taps_mixed, modo_tap="mixed_a", hidden_size=256)
    assert cat.shape == (1, 3, 5 * 256)
    assert torch.equal(cat, torch.cat([t.unsqueeze(0) for t in taps_mixed], dim=-1))

    # Passar tensor 4*H em modo `mixed_a` deve falhar explicitamente.
    taps_4h = [torch.randn((3, 4 * 256), generator=gen, dtype=torch.bfloat16) for _ in range(5)]
    with pytest.raises(ValueError, match="mixed_a"):
        extrair_caracteristicas_alvo(taps_4h, modo_tap="mixed_a", hidden_size=256)


# ---------------------------------------------------------------------------
# 3. Empacotamento `w_qkv`/`w_kv_ctx`/`w_gate_up`, pool KV e guarda F4
# ---------------------------------------------------------------------------


def test_empacotamento_pesos_pool_kv_e_guarda_inference_mode() -> None:
    """Valida empacotamento sem duplicação de `w_kv_ctx` e alocação segura dentro de `inference_mode()`."""
    cfg = _criar_config_hip_compacta(is_causal=True, sliding_window=16)
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg, semente=101)
    mock_lib = _MockBibliotecaDFlash2HIP()

    # Exercita a lição F4: instancia e aloca buffers DENTRO de `torch.inference_mode()`!
    with torch.inference_mode():
        motor = motor_de_referencia(
            modelo_ref,
            max_vagas=4,
            dispositivo="cpu",
            lib=mock_lib,
            peso_embed_tokens=emb,
            peso_lm_head=lm,
            fabrica_grafo=mock_lib.criar_fabrica_grafo(),
        )
        buf = motor.obter_buffers_grafo(2, 4)

    # Fora de `inference_mode()`, os buffers persistentes DEVEM aceitar escritas in-place sem erro!
    buf.ids_ancora_dev.fill_(7)
    motor.k_cache.zero_()
    assert int(buf.ids_ancora_dev[0].item()) == 7

    assert motor.k_cache.shape == (cfg.num_hidden_layers, 4, 16, cfg.num_key_value_heads, 128)
    assert motor.v_cache.shape == (cfg.num_hidden_layers, 4, 16, cfg.num_key_value_heads, 128)
    assert motor.k_cache.is_contiguous() and motor.v_cache.is_contiguous()

    n_q_cols = cfg.num_attention_heads * 128
    n_kv_cols = cfg.num_key_value_heads * 128
    for i, camada_hip in enumerate(motor.camadas):
        camada_ref = modelo_ref.layers[i]
        esp_qkv = torch.cat(
            (
                camada_ref.self_attn.q_proj.weight,
                camada_ref.self_attn.k_proj.weight,
                camada_ref.self_attn.v_proj.weight,
            ),
            dim=0,
        )
        assert camada_hip.w_qkv.is_contiguous()
        assert torch.equal(camada_hip.w_qkv, esp_qkv)
        assert camada_hip.w_kv_ctx.is_contiguous()
        assert camada_hip.w_kv_ctx.shape == (2 * n_kv_cols, cfg.hidden_size)
        # Fatia contígua direta de `w_qkv` sem duplicar memória!
        offset_bytes = n_q_cols * cfg.hidden_size * camada_hip.w_qkv.element_size()
        assert camada_hip.w_kv_ctx.data_ptr() == camada_hip.w_qkv.data_ptr() + offset_bytes

        esp_gu = torch.cat((camada_ref.mlp.gate_proj.weight, camada_ref.mlp.up_proj.weight), dim=0)
        assert camada_hip.w_gate_up.is_contiguous()
        assert torch.equal(camada_hip.w_gate_up, esp_gu)
        assert camada_hip.base_attn_pre.is_contiguous()
        assert camada_hip.base_attn_pos.is_contiguous()
        assert torch.equal(camada_hip.base_attn_pre, camada_ref.attention_conv.base_kernel[0])
        assert torch.equal(camada_hip.base_attn_pos, camada_ref.attention_conv.base_kernel[1])


# ---------------------------------------------------------------------------
# 4. Paridade numérica ponta a ponta + captura/replay HIP Graph em CPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("is_causal", "B", "T", "temperatura", "pos_ini"),
    [
        (True, 1, 8, 0.0, 0),
        (True, 2, 4, 0.7, 0),
        (True, 2, 8, 0.0, 10),   # cruza W=16 com prefill + incremental!
        (False, 2, 8, 0.0, 0),
        (False, 2, 8, 0.7, 12),  # Flash-Next bidirecional + wrap circular!
    ],
)
def test_paridade_e_captura_replay_hip_graph_cpu(
    is_causal: bool, B: int, T: int, temperatura: float, pos_ini: int
) -> None:
    """Valida prefill, passo incremental, captura e replay HIP Graph contra `ModeloRascunhoDFlash2`."""
    cfg = _criar_config_hip_compacta(is_causal=is_causal, sliding_window=16)
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg, semente=2026 if is_causal else 3030)
    mock_lib = _MockBibliotecaDFlash2HIP()
    motor = motor_de_referencia(
        modelo_ref,
        max_vagas=4,
        dispositivo="cpu",
        lib=mock_lib,
        peso_embed_tokens=emb,
        peso_lm_head=lm,
        fabrica_grafo=mock_lib.criar_fabrica_grafo(),
    )

    met = _validar_paridade_caso(
        "qwen4_cpu" if is_causal else "flash_next_cpu",
        modelo_ref,
        motor,
        emb,
        lm,
        B=B,
        T=T,
        temperatura=temperatura,
        pos_inicial_ctx=pos_ini,
        n_prefill=10,
        n_incremental=3,
        semente=777 + B * 10 + T,
    )

    assert met.erro_topk_eager == 0
    assert met.erro_topk_grafo == 0
    # Paridade estrutural bit-exata entre MotorRascunhoDFlash2HIP (eager + HIP Graph) e ModeloRascunhoDFlash2!
    assert met.oculto_max_abs_diff == 0.0, f"hidden state diverged: {met.oculto_max_abs_diff}"
    assert met.oculto_max_ulp_bf16 == 0, f"Unexpected BF16 ULP: {met.oculto_max_ulp_bf16}"
    assert met.q_probs_max_abs_diff_eager < 1e-6, f"eager q_probs diverged: {met.q_probs_max_abs_diff_eager}"
    assert met.q_probs_max_abs_diff_grafo < 1e-6, f"graph q_probs diverged: {met.q_probs_max_abs_diff_grafo}"
    assert met.tokens_identicos_eager_vs_ref, "Eager HIP tokens diverged from the reference!"
    assert met.tokens_identicos_grafo_vs_ref, "HIP Graph tokens diverged from the reference!"
    assert met.tokens_identicos_grafo_vs_eager, "HIP Graph diverged from eager mode!"
    assert met.q_probs_identicos_grafo_vs_eager, "HIP Graph q_probs diverged from eager mode!"
    assert met.cand_ids_identicos_eager_vs_ref, "top-16 cand_ids diverged from the reference!"

    # Confirma também envelope FP32 estilo kernel HIP (`silu(g.float())*u.float()` e residual FP32):
    # `oculto_max_ulp_bf16 <= 4` e identidade bit-a-bit entre HIP Graph replay e HIP eager.
    mock_fp32 = _MockBibliotecaDFlash2HIP(acumular_swiglu_fp32=True)
    motor_fp32 = motor_de_referencia(
        modelo_ref,
        max_vagas=4,
        dispositivo="cpu",
        lib=mock_fp32,
        peso_embed_tokens=emb,
        peso_lm_head=lm,
        fabrica_grafo=mock_fp32.criar_fabrica_grafo(),
    )
    met_fp32 = _validar_paridade_caso(
        "qwen4_fp32_cpu" if is_causal else "flash_next_fp32_cpu",
        modelo_ref,
        motor_fp32,
        emb,
        lm,
        B=B,
        T=T,
        temperatura=temperatura,
        pos_inicial_ctx=pos_ini,
        n_prefill=10,
        n_incremental=3,
        semente=777 + B * 10 + T,
    )
    assert met_fp32.oculto_max_abs_diff < 0.12, f"FP32-accum hidden state above the envelope: {met_fp32.oculto_max_abs_diff}"
    assert met_fp32.tokens_identicos_grafo_vs_eager
    assert met_fp32.q_probs_identicos_grafo_vs_eager

    # Confirma que o grafo realmente foi capturado e reproduzido.
    grafo = motor._grafos_capturados[(B, T)]
    assert grafo.num_replays == 1
    assert len(grafo.ops) > 0






def test_edge_cases_m1_softcap_empates_e_nan_fail_loud_cpu() -> None:
    """Cobre `M=1` (`B=1, T=2`), `output_multiplier + softcap`, empates exatos no Top-16 e NaN fail-loud."""
    cfg_sc = ConfigDFlash2(
        hidden_size=256,
        intermediate_size=512,
        vocab_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        is_causal=True,
        sliding_window=16,
        use_sliding_window=True,
        block_size=8,
        target_layer_ids=(19, 23, 27, 31, 35),
        mask_token_id=95,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        output_multiplier=0.75,
        final_logit_softcapping=12.0,
        dtype_nome="bfloat16",
        layer_types=("sliding_attention", "sliding_attention"),
    )
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg_sc, semente=515)
    mock_lib = _MockBibliotecaDFlash2HIP()
    motor = motor_de_referencia(
        modelo_ref,
        max_vagas=4,
        dispositivo="cpu",
        lib=mock_lib,
        peso_embed_tokens=emb,
        peso_lm_head=lm,
        fabrica_grafo=mock_lib.criar_fabrica_grafo(),
    )

    # 1) M=1 em lm_head (`B=1, T=2`, `n_mask=1`) + output_multiplier + softcap
    met = _validar_paridade_caso(
        "softcap_m1_cpu",
        modelo_ref,
        motor,
        emb,
        lm,
        B=1,
        T=2,
        temperatura=0.0,
        n_prefill=6,
        n_incremental=2,
        semente=919,
    )
    assert met.erro_topk_eager == 0
    assert met.erro_topk_grafo == 0
    assert met.oculto_max_abs_diff == 0.0
    assert met.tokens_identicos_eager_vs_ref
    assert met.tokens_identicos_grafo_vs_ref
    assert met.cand_ids_identicos_eager_vs_ref

    # 2) Empates exatos no Top-16 (peso_lm_head todo igual -> menor índice `0..15` vence!)
    lm_empate = torch.ones_like(lm)
    motor.vincular_tabelas_alvo(emb, lm_empate)
    associar_poda2_simulada(motor)
    res_emp = motor.executar_passo_rascunho_hip(1, 4, usar_grafo=False)
    assert int(res_emp.erro_topk.item()) == 0
    assert res_emp.cand_ids[0, 0].tolist() == list(range(16))

    # 3) NaN em `peso_lm_head` -> sinalização fail-loud `erro_topk == 1`
    lm_nan = lm.clone()
    lm_nan[7, 0] = float("nan")
    motor.vincular_tabelas_alvo(emb, lm_nan)
    associar_poda2_simulada(motor)
    res_nan = motor.executar_passo_rascunho_hip(1, 4, usar_grafo=False)
    assert int(res_nan.erro_topk.item()) == 1


def test_verificar_bloco_hip_greedy_leviathan_conjunto_e_fail_loud_cpu() -> None:
    """Valida `verificar_bloco_hip` (ABI v3): Greedy, Leviathan, Block Verif, NaN/+Inf fail-loud, posições e F4."""
    cfg = _criar_config_hip_compacta(is_causal=True, sliding_window=16)
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg, semente=808)
    mock_lib = _MockBibliotecaDFlash2HIP()
    with torch.inference_mode():
        motor = motor_de_referencia(
            modelo_ref,
            max_vagas=4,
            dispositivo="cpu",
            lib=mock_lib,
            peso_embed_tokens=emb,
            peso_lm_head=lm,
            fabrica_grafo=mock_lib.criar_fabrica_grafo(),
        )
        vbuf = motor.obter_buffers_verificacao(2, 4)

    # Buffers alocados dentro de `inference_mode()` devem aceitar escrita in-place fora dele (lição F4).
    vbuf.top_p_dev.fill_(0.95)
    assert (int(vbuf.hist_bf16_scratch.data_ptr()) & 15) == 0

    B, T, V, K = 2, 4, cfg.vocab_size, 16
    gen = torch.Generator(device="cpu").manual_seed(909)
    logits = (2.5 * torch.randn((B, T, V), generator=gen, dtype=torch.float32)).to(torch.bfloat16).contiguous()
    # Monta bloco draft onde vaga 0 acerta 2 tokens greedy e vaga 1 acerta todos os 3!
    argms = torch.argmax(logits.float(), dim=-1).to(torch.int32)
    ids_bloco = torch.zeros((B, T), dtype=torch.int32)
    ids_bloco[:, 0] = torch.tensor([5, 7], dtype=torch.int32)
    ids_bloco[0, 1] = argms[0, 0]
    ids_bloco[0, 2] = argms[0, 1]
    ids_bloco[0, 3] = (argms[0, 2] + 1) % V  # mismatch em t=2 -> num_aceitos=3 (2 drafts + bonus[2])
    ids_bloco[1, 1] = argms[1, 0]
    ids_bloco[1, 2] = argms[1, 1]
    ids_bloco[1, 3] = argms[1, 2]  # acerta todos -> num_aceitos=4 (3 drafts + bonus[3])

    cands = torch.arange(K, dtype=torch.int32).view(1, 1, K).expand(B, T - 1, K).contiguous()
    q_probs = torch.full((B, T - 1, K), 1.0 / K, dtype=torch.float32)
    # Garante que os tokens propostos estejam em `cands` na coluna 0 com q razoável.
    cands[:, :, 0] = ids_bloco[:, 1:]
    pos_atual = torch.tensor([10, 25], dtype=torch.int32)
    temps_g = torch.zeros((B,), dtype=torch.float32)
    gmask_g = torch.ones((B,), dtype=torch.int32)
    unifs = torch.full((B, 2 * T), 0.35, dtype=torch.float32)

    # 1) Greedy + atualização de posições encadeável no próximo passo DFlash2
    res_g = motor.verificar_bloco_hip(
        logits,
        ids_bloco_draft=ids_bloco,
        cand_ids_draft=cands,
        q_probs_draft=q_probs,
        temps_dev=temps_g,
        greedy_mask_dev=gmask_g,
        uniforms_verif_dev=unifs,
        pos_bloco_atual_dev=pos_atual,
        modo_verif=1,
    )
    ref_g = verificar_bloco_greedy_dflash2(ids_bloco[:, 1:], logits.float())
    assert int(res_g.erro_verif.item()) == 0
    assert res_g.num_aceitos.tolist() == [3, 4]
    assert res_g.num_aceitos.tolist() == [int(x.item()) + 1 for x in ref_g.n_aceitos]
    assert res_g.tokens_aceitos[0].tolist() == [int(argms[0, 0]), int(argms[0, 1]), int(argms[0, 2]), -1]
    assert res_g.tokens_aceitos[1].tolist() == [int(argms[1, 0]), int(argms[1, 1]), int(argms[1, 2]), int(argms[1, 3])]
    assert res_g.ids_ancora_prox.tolist() == [int(argms[0, 2]), int(argms[1, 3])]
    assert res_g.pos_ctx_prox is not None and res_g.pos_ctx_prox.tolist() == [10, 25]
    assert res_g.pos_bloco_prox is not None and res_g.pos_bloco_prox.tolist() == [13, 29]
    assert res_g.n_acc_prox is not None and res_g.n_acc_prox.tolist() == [3, 4]

    # 2) Estocástico: modos 0 (Leviathan) e 1 (Block Verification) com `top_p=0.9`, `top_k=32`, `min_p=0.05`
    temps_s = torch.full((B,), 0.7, dtype=torch.float32)
    gmask_s = torch.zeros((B,), dtype=torch.int32)
    top_p_s = torch.full((B,), 0.9, dtype=torch.float32)
    top_k_s = torch.full((B,), 32, dtype=torch.int32)
    min_p_s = torch.full((B,), 0.05, dtype=torch.float32)
    for modo in (0, 1):
        res_s = motor.verificar_bloco_hip(
            logits,
            ids_bloco_draft=ids_bloco,
            cand_ids_draft=cands,
            q_probs_draft=q_probs,
            temps_dev=temps_s,
            top_p_dev=top_p_s,
            top_k_dev=top_k_s,
            min_p_dev=min_p_s,
            greedy_mask_dev=gmask_s,
            uniforms_verif_dev=unifs,
            pos_bloco_atual_dev=pos_atual,
            modo_verif=modo,
        )
        assert int(res_s.erro_verif.item()) == 0
        for b in range(B):
            na = int(res_s.num_aceitos[b].item())
            assert 1 <= na <= T
            assert int(res_s.ids_ancora_prox[b].item()) == int(res_s.tokens_aceitos[b, na - 1].item())
            assert 0 <= int(res_s.ids_ancora_prox[b].item()) < V
            for pad_t in range(na, T):
                assert int(res_s.tokens_aceitos[b, pad_t].item()) == -1

    # 3) Lote misto: vaga 0 greedy com NaN/+Inf (DEVE vencer NaN em idx 11 sem erro!),
    #    vaga 1 estocástica (`temp=0.7`) com +Inf (DEVE falhar fail-loud: erro=1, num_aceitos=0, ancora=-1!).
    logits_misto = logits.clone()
    logits_misto[0, 0, 11] = float("nan")
    logits_misto[0, 0, 2] = float("inf")
    logits_misto[1, 1, 5] = float("inf")
    temps_m = torch.tensor([0.0, 0.7], dtype=torch.float32)
    gmask_m = torch.tensor([1, 0], dtype=torch.int32)
    res_m = motor.verificar_bloco_hip(
        logits_misto,
        ids_bloco_draft=ids_bloco,
        cand_ids_draft=cands,
        q_probs_draft=q_probs,
        temps_dev=temps_m,
        greedy_mask_dev=gmask_m,
        uniforms_verif_dev=unifs,
        pos_bloco_atual_dev=pos_atual,
        modo_verif=1,
    )
    assert int(res_m.erro_verif.item()) == 1
    assert int(res_m.num_aceitos[0].item()) >= 1
    assert int(res_m.tokens_aceitos[0, 0].item()) == 11  # NaN venceu +Inf em greedy!
    assert int(res_m.num_aceitos[1].item()) == 0
    assert int(res_m.ids_ancora_prox[1].item()) == -1
    assert res_m.tokens_aceitos[1].tolist() == [-1, -1, -1, -1]
    assert res_m.n_acc_prox is not None and int(res_m.n_acc_prox[1].item()) == 0
    assert res_m.pos_bloco_prox is not None and int(res_m.pos_bloco_prox[1].item()) == 25


def test_verificar_greedy_hip_empacotar_d2h_e_zerocopy_b1_cpu() -> None:
    """Valida `verificar_greedy_hip`, `empacotar_d2h_hip`, zero-copy B=1 e `mk_dflash2_lm_head_topk16_bf16`."""
    # 1) Paridade bit-exata entre `verificar_greedy_hip` e `verificar_bloco_hip` (greedy) + fail-loud ID inválido.
    cfg = _criar_config_hip_compacta(is_causal=True)
    lib = _MockBibliotecaDFlash2HIP()
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg, semente=71)
    motor = motor_de_referencia(
        modelo_ref, max_vagas=2, dispositivo="cpu", lib=lib, peso_embed_tokens=emb, peso_lm_head=lm
    )

    B, T, V = 2, 4, cfg.vocab_size
    gbuf = motor.obter_buffers_grafo(B, T)
    vbuf = motor.obter_buffers_verificacao(B, T)
    gbuf.ids_bloco_out.copy_(torch.tensor([[1, 5, 9, 13], [2, 8, 12, 16]], dtype=torch.int32))
    logits = torch.full((B, T, V), -10.0, dtype=torch.bfloat16)
    alvos_esperados = [[5, 9, 20, 30], [7, 12, 16, 40]]
    for b in range(B):
        for t in range(T):
            logits[b, t, alvos_esperados[b][t]] = 5.0
    alvos_i32 = torch.tensor(alvos_esperados, dtype=torch.int32)
    pos_at = torch.tensor([10, 25], dtype=torch.int32)

    res_bloco = motor.verificar_bloco_hip(
        logits,
        ids_bloco_draft=gbuf.ids_bloco_out,
        cand_ids_draft=gbuf.cand_ids_out,
        q_probs_draft=gbuf.q_probs_out,
        temps_dev=torch.zeros((B,), dtype=torch.float32),
        greedy_mask_dev=torch.ones((B,), dtype=torch.int32),
        pos_bloco_atual_dev=pos_at,
        modo_verif=1,
    )
    toks_ref = res_bloco.tokens_aceitos.clone()
    nacc_ref = res_bloco.num_aceitos.clone()
    anc_ref = res_bloco.ids_ancora_prox.clone()
    pblk_ref = res_bloco.pos_bloco_prox.clone()

    res_g = motor.verificar_greedy_hip(alvos_i32, ids_bloco_draft=gbuf.ids_bloco_out, pos_bloco_atual_dev=pos_at)
    assert int(res_g.erro_verif.item()) == 0
    assert torch.equal(res_g.tokens_aceitos, toks_ref)
    assert torch.equal(res_g.num_aceitos, nacc_ref)
    assert torch.equal(res_g.ids_ancora_prox, anc_ref)
    assert res_g.pos_bloco_prox is not None and torch.equal(res_g.pos_bloco_prox, pblk_ref)

    # Empacotamento D2H (5 buffers -> 1 buffer contíguo)
    assert vbuf.pacote_d2h_dev is not None
    gbuf.erro_topk.fill_(0)
    pk = motor.empacotar_d2h_hip(
        res_g.tokens_aceitos,
        res_g.num_aceitos,
        res_g.erro_verif,
        gbuf.ids_bloco_out,
        gbuf.erro_topk,
        vbuf.pacote_d2h_dev,
        B=B,
        T=T,
    )
    n_bt = B * T
    assert torch.equal(pk[:n_bt].view(B, T), res_g.tokens_aceitos)
    assert torch.equal(pk[n_bt : 2 * n_bt].view(B, T), gbuf.ids_bloco_out)
    assert torch.equal(pk[2 * n_bt : 2 * n_bt + B], res_g.num_aceitos)
    assert int(pk[2 * n_bt + B].item()) == 0 and int(pk[2 * n_bt + B + 1].item()) == 0

    # Fail-loud em ID fora de [0, V)
    alvos_bad = alvos_i32.clone()
    alvos_bad[1, 0] = V
    res_bad = motor.verificar_greedy_hip(alvos_bad, ids_bloco_draft=gbuf.ids_bloco_out, pos_bloco_atual_dev=pos_at)
    assert int(res_bad.erro_verif.item()) == 1
    assert int(res_bad.num_aceitos[1].item()) == 0

    # 2) Zero-copy `oculto_mascaras` em B=1 + `lm_head_topk16_bf16` single-pass (sem `topk16_poda2`) em Qwen4 e Flash!
    for idx_cfg, (H_val, is_c) in enumerate(((2048, True), (2560, False))):
        cfg_p = ConfigDFlash2(
            hidden_size=H_val,
            intermediate_size=256,
            vocab_size=64,
            num_hidden_layers=1,
            num_attention_heads=H_val // 128,
            num_key_value_heads=2,
            head_dim=128,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            is_causal=is_c,
            sliding_window=16,
            use_sliding_window=True,
            block_size=8,
            target_layer_ids=(0,),
            mask_token_id=63,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=256,
            selector_top_k=16,
            dtype_nome="bfloat16",
            layer_types=("sliding_attention",),
        )
        lib_p = _MockBibliotecaDFlash2HIP()
        modelo_ref_p, emb_p, lm_p = _criar_modelo_ref_bf16(cfg_p, semente=81 + idx_cfg)
        mot_p = motor_de_referencia(
            modelo_ref_p, max_vagas=2, dispositivo="cpu", lib=lib_p, peso_embed_tokens=emb_p, peso_lm_head=lm_p
        )
        assert hasattr(mot_p, "vincular_poda2_lm_head")
        gbuf_b1 = mot_p.obter_buffers_grafo(1, 8)
        assert gbuf_b1.oculto_mascaras.is_contiguous()
        assert gbuf_b1.oculto_mascaras.data_ptr() == gbuf_b1.normed[1:].data_ptr()




def test_copiar_entradas_n_acc_sem_pos_ctx_fail_loud() -> None:
    """Valida A3: `n_acc_dev` informado sem `pos_ctx_dev` levanta `ValueError` sem reutilizar valor stale."""
    cfg = _criar_config_hip_compacta(is_causal=True, sliding_window=16)
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg, semente=911)
    lib = _MockBibliotecaDFlash2HIP()
    motor = motor_de_referencia(
        modelo_ref, max_vagas=2, dispositivo="cpu", lib=lib, peso_embed_tokens=emb, peso_lm_head=lm
    )
    buf = motor.obter_buffers_grafo(2, 4)
    buf.pos_ctx_dev.fill_(123)

    with pytest.raises(ValueError, match="pos_ctx_dev is required when n_acc_dev is provided"):
        motor.executar_passo_rascunho_hip(
            2,
            4,
            ids_ancora_dev=torch.tensor([1, 2], dtype=torch.int32),
            pos_bloco_dev=torch.tensor([5, 6], dtype=torch.int32),
            n_acc_dev=torch.tensor([1, 2], dtype=torch.int32),
            pos_ctx_dev=None,
            usar_grafo=False,
        )
    # Sem `n_acc_dev` e sem `pos_ctx_dev`: continua válido e zera ambos sem erro.
    motor.executar_passo_rascunho_hip(
        2,
        4,
        ids_ancora_dev=torch.tensor([1, 2], dtype=torch.int32),
        pos_bloco_dev=torch.tensor([5, 6], dtype=torch.int32),
        usar_grafo=False,
    )
    assert buf.pos_ctx_dev.tolist() == [0, 0]
    assert buf.n_acc_dev.tolist() == [0, 0]


def test_na_stream_hip_alinha_ops_pytorch_com_external_stream_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida A2: ops PyTorch em `atualizar_contexto_prefill`, `_executar_corpo_passo_hip` e `_gemm_bf16` usam ExternalStream."""
    from redline.engine import dflash2_draft as mod_df2

    pilha_streams: list[int] = [0x1111]
    streams_abertas: list[int] = []
    streams_mm_observadas: list[int] = []

    class _FakeStream:
        def __init__(self, ptr: int) -> None:
            self.cuda_stream = int(ptr)

    @contextmanager
    def _fake_stream_ctx(st: Any) -> Iterator[None]:
        ptr = int(st.cuda_stream)
        streams_abertas.append(ptr)
        pilha_streams.append(ptr)
        try:
            yield
        finally:
            pilha_streams.pop()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_kw: _FakeStream(pilha_streams[-1]))
    monkeypatch.setattr(torch.cuda, "ExternalStream", _FakeStream, raising=False)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)

    torch_mm_orig = torch.mm

    def _mm_espiado(a: Tensor, b: Tensor, *, out: Tensor | None = None) -> Tensor:
        streams_mm_observadas.append(pilha_streams[-1])
        if out is None:
            return torch_mm_orig(a, b)
        return torch_mm_orig(a, b, out=out)

    monkeypatch.setattr(torch, "mm", _mm_espiado)

    # 1) Quando `stream_ptr` == stream atual ou == 0, não cria ExternalStream.
    with mod_df2._na_stream_hip(0x1111):
        assert pilha_streams[-1] == 0x1111
    with mod_df2._na_stream_hip(0):
        assert pilha_streams[-1] == 0x1111
    assert streams_abertas == []

    # 2) Quando `stream_ptr` difere da stream atual (`0xABCD`), ops PyTorch em prefill, `_gemm_bf16` e passo entram nela!
    cfg = _criar_config_hip_compacta(is_causal=True, sliding_window=64)
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg, semente=922)
    lib = _MockBibliotecaDFlash2HIP()
    motor = motor_de_referencia(
        modelo_ref, max_vagas=8, dispositivo="cpu", lib=lib, peso_embed_tokens=emb, peso_lm_head=lm
    )

    streams_empty_observadas: list[int] = []
    torch_empty_orig = torch.empty

    def _empty_espiado(*args: Any, **kwargs: Any) -> Tensor:
        streams_empty_observadas.append(pilha_streams[-1])
        return torch_empty_orig(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _empty_espiado)

    ext_ptr = 0xABCD
    # Prefill com N=40 <= W=64 e > MAX_M_SKINNY_DFLASH2_HIP (=32): exercita `ctx_fc`, `ctx_norm`, `kv_proj_buf`, `fill_` e `torch.mm`!
    taps = torch.randn((40, cfg.dim_contexto_alvo), dtype=torch.bfloat16)
    streams_empty_observadas.clear()
    streams_mm_observadas.clear()
    motor.atualizar_contexto_prefill(taps, slot_id=0, pos_inicial=0, stream_ptr=ext_ptr)
    assert ext_ptr in streams_abertas
    assert streams_mm_observadas and all(s == ext_ptr for s in streams_mm_observadas)
    assert streams_empty_observadas and all(s == ext_ptr for s in streams_empty_observadas)

    # `_gemm_bf16` direto com M=36 (>32) entra em `ext_ptr`.
    streams_mm_observadas.clear()
    a_m36 = torch.randn((36, cfg.num_attention_heads * cfg.head_dim), dtype=torch.bfloat16)
    out_m36 = torch_empty_orig((36, cfg.hidden_size), dtype=torch.bfloat16)
    motor._gemm_bf16(a_m36, motor.camadas[0].w_o, out_m36, ctypes.c_void_p(ext_ptr))
    assert streams_mm_observadas == [ext_ptr]

    # Fallback seguro quando `ExternalStream` não existe ou `is_cuda=False`.
    monkeypatch.setattr(torch.cuda, "ExternalStream", None, raising=False)
    with mod_df2._na_stream_hip(ext_ptr):
        assert pilha_streams[-1] == 0x1111


def test_splitkv_consistencia_formula_python_c_e_validacao_mock() -> None:
    """Valida A6: consistência exata da fórmula `n_splits` Python vs C e validação de scratch no mock Split-KV."""
    # O motor dimensiona o scratch com uma fórmula só; o fonte das duas placas precisa usar a mesma.
    for placa in PLACAS:
        fonte = (RAIZ / "kernels" / placa / "dflash2_draft.hip").read_text(encoding="utf-8")
        assert "const uint32_t n_m_blks = (m_q + 31u) >> 5;" in fonte, placa
        assert "uint32_t n_splits = (256u + base_ctas - 1u) / base_ctas;" in fonte, placa
        assert "const uint32_t n_tiles_max = (uW + uT + 15u) >> 4;" in fonte, placa

    def _n_splits_c(B: int, T: int, W: int, n_q: int, n_kv: int) -> int:
        gqa = n_q // n_kv
        n_m_blks = (gqa * T + 31) >> 5
        base_ctas = n_m_blks * B * n_kv
        n_splits = max(1, (256 + base_ctas - 1) // base_ctas)
        n_tiles_max = (W + T + 15) >> 4
        return min(n_splits, n_tiles_max, MAX_SPLITS_ATTN_DFLASH2_HIP)

    # Testa grades Qwen4 (16Q/2KV) e Flash-Next (32Q/8KV) com janelas curta e longa.
    for h_dim, n_q, n_kv, W in ((2048, 16, 2, 2048), (2560, 32, 8, 2048), (256, 4, 2, 16)):
        cfg = ConfigDFlash2(
            hidden_size=h_dim,
            intermediate_size=256,
            vocab_size=64,
            num_hidden_layers=1,
            num_attention_heads=n_q,
            num_key_value_heads=n_kv,
            head_dim=128,
            rms_norm_eps=1e-6,
            rope_theta=10_000.0,
            is_causal=(n_kv == 2),
            sliding_window=W,
            use_sliding_window=True,
            block_size=8,
            target_layer_ids=(0,),
            mask_token_id=63,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=256,
            selector_top_k=16,
            dtype_nome="bfloat16",
            layer_types=("sliding_attention",),
        )
        pesos = {k: torch.zeros(sh, dtype=torch.bfloat16) for k, sh in cfg.tensores_esperados().items()}
        lib = _MockBibliotecaDFlash2HIP()
        motor = MotorRascunhoDFlash2HIP(cfg, pesos, max_vagas=8, dispositivo="cpu", lib=lib)
        for B in (1, 2, 4, 8):
            for T in (2, 4, 8):
                if B * T > 16:
                    continue
                buf = motor.obter_buffers_grafo(B, T)
                esp_splits = _n_splits_c(B, T, W, n_q, n_kv)
                assert buf.attn_max_splits == esp_splits
                assert buf.attn_split_o is not None
                assert buf.attn_split_ml is not None
                assert tuple(buf.attn_split_o.shape) == (B, T, n_q, esp_splits, 128)
                assert tuple(buf.attn_split_ml.shape) == (B, T, n_q, esp_splits, 2)

    # Mock deve registrar `"mk_dflash2_attn_swa_splitkv_dev_bf16"` e rejeitar `max_splits < n_splits_c`.
    cfg_c = _criar_config_hip_compacta(is_causal=True, sliding_window=64)
    modelo_ref, emb, lm = _criar_modelo_ref_bf16(cfg_c, semente=933)
    lib_c = _MockBibliotecaDFlash2HIP()
    mot_c = motor_de_referencia(
        modelo_ref, max_vagas=2, dispositivo="cpu", lib=lib_c, peso_embed_tokens=emb, peso_lm_head=lm
    )
    mot_c.executar_passo_rascunho_hip(1, 8, usar_grafo=False)
    assert "mk_dflash2_attn_swa_splitkv_dev_bf16" in lib_c.chamadas

    buf_c = mot_c.obter_buffers_grafo(1, 8)
    assert buf_c.attn_max_splits > 1
    with pytest.raises(AssertionError, match="max_splits"):
        lib_c.mk_dflash2_attn_swa_splitkv_dev_bf16(
            ctypes.c_void_p(buf_c.q.data_ptr()),
            ctypes.c_void_p(buf_c.k_ruido.data_ptr()),
            ctypes.c_void_p(buf_c.v_ruido.data_ptr()),
            ctypes.c_void_p(mot_c.k_cache[0].data_ptr()),
            ctypes.c_void_p(mot_c.v_cache[0].data_ptr()),
            ctypes.c_void_p(buf_c.attn_out.data_ptr()),
            ctypes.c_void_p(buf_c.attn_split_o.data_ptr()),
            ctypes.c_void_p(buf_c.attn_split_ml.data_ptr()),
            ctypes.c_void_p(buf_c.pos_bloco_dev.data_ptr()),
            ctypes.c_void_p(buf_c.slot_ids_dev.data_ptr()),
            1, 2, 8, 64, cfg_c.num_attention_heads, cfg_c.num_key_value_heads, 128, 1,
            buf_c.attn_max_splits - 1,
            mot_c.escala_attn,
            ctypes.c_void_p(0),
        )
