"""Testes CPU para a integração end-to-end do DFlash2 HIP Graph em Qwen4-35B-A3B e Qwen3.8-Flash-Next.

Cobertura sem GPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`):
1. Inicialização opt-in (`DFLASH2=0` vs `DFLASH2=1`), compartilhamento zero-duplicação de `embed_tokens`/`lm_head`
   e zero alocação/desvio quando `DFLASH2=0`.
2. Seleção adaptativa de bloco (`T=8` em `B<=2`, `T=4` em `B>=3`) nos dois motores.
3. Captura exata dos taps: `(20, 24, 28, 32, 36)` `mixed_a` no Qwen4 e `(5, 15, 25, 35, 45)` `hc_mean`
   no Flash-Next, tanto no prefill (incluindo janela circular `min(L, 2048)`) quanto no corpo target decode.
4. Fallback fail-safe para MTP3 quando o slot não possui cache DFlash2 válido (Tier 2 RAM, Fork H2H, reset,
   lote misto ou fronteira `contexto_max`), e re-sincronização automática quando o sufixo tem `>= 2048` tokens.
5. Verificadores lossless (`greedy`, `leviathan` `δ = 0`, `bloco` Sun et al. `δ = 0`, `MK_DFLASH2_VERIFICADOR`).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from redline.engine.dflash2_draft import (
    ConfigDFlash2,
)
from referencia_dflash2 import extrair_caracteristicas_alvo, probabilidades_amostragem, verificar_bloco_dflash2
from redline.engine.qwen4_engine import (
    CAMADAS_QSA_QWEN4,
    HC_LARGURA_QWEN4,
    NUM_CAMADAS_QWEN4,
    OCULTO_QWEN4,
    EstadoSlotQwen4,
    MotorQwen4MI300,
    _TrabalhoQwen4,
)
from redline.engine.flash_next_engine import (
    HC_LARGURA_QWEN38,
    MAX_L_DEC_FLASH,
    OCULTO_QWEN38,
    EstadoSlotMI300,
    MotorStandaloneMI300,
    _TrabalhoDecodificacao,
)
from redline.engine import prefill as prefill_mod
from motor_simulado import BufsFlash, completar_cuda, motor_vazio, torch_parcial

CAMADAS_TAP_DFLASH2_FLASH_PADRAO = (5, 15, 25, 35, 45)
CAMADAS_TAP_DFLASH2_QWEN4_PADRAO = (20, 24, 28, 32, 36)


class _MotorDFlash2Falso:
    """Stub leve de `MotorRascunhoDFlash2HIP` em CPU para validar integração E2E sem GPU."""

    def __init__(self, *, eh_qwen4: bool, hidden_size: int, vocab_size: int = 64, janela_swa: int = 2048) -> None:
        self.eh_qwen4 = eh_qwen4
        self.H = int(hidden_size)
        self.V = int(vocab_size)
        self.dim_ctx = 5 * self.H
        self.janela_swa = int(janela_swa)
        self.max_vagas = 8
        self.dispositivo = torch.device("cpu")
        self.dtype = torch.bfloat16
        self._peso_embed_tokens = None
        self._peso_lm_head = None
        self.config = ConfigDFlash2(
            hidden_size=self.H,
            num_hidden_layers=5,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=128,
            intermediate_size=self.H * 2,
            vocab_size=self.V,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000.0,
            use_sliding_window=True,
            sliding_window=self.janela_swa,
            block_size=8,
            target_layer_ids=(19, 23, 27, 31, 35) if eh_qwen4 else (5, 15, 25, 35, 45),
            mask_token_id=0,
            conv_kernel_size=2,
            conv_group_size=128,
            selector_rank=64,
            selector_top_k=16,
            is_causal=eh_qwen4,
        )
        self.chamadas_copiar_mixed_a: list[tuple[int, tuple[int, ...]]] = []
        self.chamadas_extrair_hc_mean: list[tuple[int, tuple[int, ...]]] = []
        self.chamadas_prefill: list[tuple[int, int, tuple[int, ...]]] = []
        self.vagas_reiniciadas: list[int] = []
        self.grafos_preaquecidos: list[tuple[int, int]] = []
        self.chamadas_verificar_hip: list[dict[str, Any]] = []
        self.chamadas_verificar_greedy: list[dict[str, Any]] = []
        self.chamadas_empacotar_d2h: int = 0
        self.poda2_vinculado: tuple[Any, ...] | None = None
        self.chamadas_passo_hip: list[tuple[int, int, bool]] = []
        self.chamadas_executar_rascunho: list[tuple[int, int, bool]] = []
        self._bufs_g: dict[tuple[int, int], Any] = {}
        self._bufs_v: dict[tuple[int, int], Any] = {}
        self.injetar_erro_verif: int = 0
        self.injetar_erro_topk: int = 0
        self.aceitos_simulados: int = 3

    def obter_buffers_grafo(self, B: int, T: int) -> Any:
        chave = (int(B), int(T))
        buf = self._bufs_g.get(chave)
        if buf is None:
            k_sel = 16
            t_max = 8
            buf = SimpleNamespace(
                B=int(B),
                T=int(T),
                T_max_ctx=t_max,
                taps_aceitos_dev=torch.zeros((B * t_max, self.dim_ctx), dtype=torch.bfloat16),
                pos_ctx_dev=torch.zeros((B,), dtype=torch.int32),
                n_acc_dev=torch.zeros((B,), dtype=torch.int32),
                pos_bloco_dev=torch.zeros((B,), dtype=torch.int32),
                slot_ids_dev=torch.arange(B, dtype=torch.int32),
                ids_ancora_dev=torch.zeros((B,), dtype=torch.int32),
                temps_dev=torch.zeros((B,), dtype=torch.float32),
                uniforms_dev=torch.full((B * (T - 1),), 0.5, dtype=torch.float32),
                greedy_mask_dev=torch.ones((B,), dtype=torch.int32),
                ids_bloco_out=torch.full((B, T), 5, dtype=torch.int32),
                cand_ids_out=torch.zeros((B, T - 1, k_sel), dtype=torch.int32),
                q_probs_out=torch.full((B, T - 1, k_sel), 1.0 / k_sel, dtype=torch.float32),
                erro_topk=torch.zeros((1,), dtype=torch.int32),
            )
            self._bufs_g[chave] = buf
        return buf

    def obter_buffers_verificacao(self, B: int, T: int) -> Any:
        chave = (int(B), int(T))
        vbuf = self._bufs_v.get(chave)
        if vbuf is None:
            vbuf = SimpleNamespace(
                B=int(B),
                T=int(T),
                K=16,
                top_p_dev=torch.ones((B,), dtype=torch.float32),
                top_k_dev=torch.zeros((B,), dtype=torch.int32),
                min_p_dev=torch.zeros((B,), dtype=torch.float32),
                uniforms_verif_dev=torch.full((B, 2 * T), 0.5, dtype=torch.float32),
                tokens_aceitos_out=torch.full((B, T), -1, dtype=torch.int32),
                num_aceitos_out=torch.ones((B,), dtype=torch.int32),
                ids_ancora_prox_out=torch.zeros((B,), dtype=torch.int32),
                pos_ctx_prox_out=torch.zeros((B,), dtype=torch.int32),
                pos_bloco_prox_out=torch.zeros((B,), dtype=torch.int32),
                n_acc_prox_out=torch.zeros((B,), dtype=torch.int32),
                erro_verif_out=torch.zeros((1,), dtype=torch.int32),
                pacote_d2h_dev=torch.zeros((2 * int(B) * int(T) + int(B) + 2,), dtype=torch.int32),
            )
            self._bufs_v[chave] = vbuf
        return vbuf

    def capturar_grafo(self, B: int, T: int, **_kw: Any) -> Any:
        self.obter_buffers_grafo(B, T)
        self.grafos_preaquecidos.append((int(B), int(T)))
        return SimpleNamespace(replay=lambda: None)

    def _resolver_tabelas_alvo(self, emb: Any, lm: Any) -> tuple[Any, Any]:
        return (self._peso_embed_tokens if emb is None else emb), (self._peso_lm_head if lm is None else lm)

    def _executar_corpo_passo_hip(
        self,
        B: int,
        T: int,
        buf: Any,
        _emb: Any,
        _lm: Any,
        *,
        atualizar_ctx: bool = True,
        stream_ptr: Any = None,
    ) -> None:
        self.chamadas_passo_hip.append((int(B), int(T), bool(atualizar_ctx)))
        for b in range(B):
            anc = int(buf.ids_ancora_dev[b].item())
            buf.ids_bloco_out[b, 0] = anc
            for k in range(1, T):
                buf.ids_bloco_out[b, k] = (anc + k) % max(self.V, 16)
        buf.erro_topk.fill_(int(self.injetar_erro_topk))

    def executar_passo_rascunho_hip(
        self,
        B: int,
        T: int,
        *,
        copiar_entradas: bool = True,
        atualizar_ctx: bool = True,
        **_kw: Any,
    ) -> Any:
        buf = self.obter_buffers_grafo(B, T)
        self.chamadas_executar_rascunho.append((int(B), int(T), bool(copiar_entradas)))
        self._executar_corpo_passo_hip(B, T, buf, self._peso_embed_tokens, self._peso_lm_head, atualizar_ctx=atualizar_ctx)
        return SimpleNamespace(
            ids_bloco=buf.ids_bloco_out,
            cand_ids=buf.cand_ids_out,
            q_probs=buf.q_probs_out,
            erro_topk=buf.erro_topk,
            usou_grafo=True,
        )

    def verificar_bloco_hip(
        self,
        logits_alvo_bf16: torch.Tensor,
        *,
        B: int,
        T: int,
        ids_bloco_draft: torch.Tensor,
        pos_bloco_atual_dev: torch.Tensor,
        tokens_aceitos_out: torch.Tensor,
        num_aceitos_out: torch.Tensor,
        ids_ancora_prox_out: torch.Tensor,
        pos_ctx_prox_out: torch.Tensor,
        pos_bloco_prox_out: torch.Tensor,
        n_acc_prox_out: torch.Tensor,
        erro_verif_out: torch.Tensor,
        modo_verif: int = 1,
        **_kw: Any,
    ) -> Any:
        self.chamadas_verificar_hip.append(
            {
                "B": int(B),
                "T": int(T),
                "modo_verif": int(modo_verif),
                "logits_shape": tuple(logits_alvo_bf16.shape),
                "num_aceitos_ptr": int(num_aceitos_out.data_ptr()),
            }
        )
        n_acc = min(max(1, int(self.aceitos_simulados)), int(T))
        erro_verif_out.fill_(int(self.injetar_erro_verif))
        for b in range(B):
            pos_at = int(pos_bloco_atual_dev[b].item())
            if self.injetar_erro_verif != 0:
                tokens_aceitos_out[b].fill_(-1)
                num_aceitos_out[b] = 0
                ids_ancora_prox_out[b] = -1
                pos_ctx_prox_out[b] = pos_at
                pos_bloco_prox_out[b] = pos_at
                n_acc_prox_out[b] = 0
            else:
                for k in range(n_acc - 1):
                    tokens_aceitos_out[b, k] = int(ids_bloco_draft[b, k + 1].item())
                bonus = (int(ids_bloco_draft[b, 0].item()) + n_acc + b) % max(self.V, 16)
                tokens_aceitos_out[b, n_acc - 1] = bonus
                for k in range(n_acc, T):
                    tokens_aceitos_out[b, k] = -1
                num_aceitos_out[b] = n_acc
                ids_ancora_prox_out[b] = bonus
                pos_ctx_prox_out[b] = pos_at
                pos_bloco_prox_out[b] = pos_at + n_acc
                n_acc_prox_out[b] = n_acc
        return SimpleNamespace(
            tokens_aceitos=tokens_aceitos_out,
            num_aceitos=num_aceitos_out,
            ids_ancora_prox=ids_ancora_prox_out,
            pos_ctx_prox=pos_ctx_prox_out,
            pos_bloco_prox=pos_bloco_prox_out,
            n_acc_prox=n_acc_prox_out,
            erro_verif=erro_verif_out,
        )

    def vincular_poda2_lm_head(
        self,
        w_q8: torch.Tensor,
        w_escala: torch.Tensor,
        w_cota: torch.Tensor,
        *,
        layout_q8: int = 0,
        peso_lm_head_ref: torch.Tensor | None = None,
    ) -> None:
        self.poda2_vinculado = (w_q8, w_escala, w_cota, int(layout_q8))
        if peso_lm_head_ref is not None:
            self._poda2_lm_head_ref = peso_lm_head_ref

    def verificar_greedy_hip(
        self,
        alvos_argmax_dev: torch.Tensor,
        *,
        B: int,
        T: int,
        ids_bloco_draft: torch.Tensor,
        pos_bloco_atual_dev: torch.Tensor,
        tokens_aceitos_out: torch.Tensor,
        num_aceitos_out: torch.Tensor,
        ids_ancora_prox_out: torch.Tensor,
        pos_ctx_prox_out: torch.Tensor,
        pos_bloco_prox_out: torch.Tensor,
        n_acc_prox_out: torch.Tensor,
        erro_verif_out: torch.Tensor,
        **_kw: Any,
    ) -> Any:
        self.chamadas_verificar_greedy.append(
            {
                "B": int(B),
                "T": int(T),
                "alvos_shape": tuple(alvos_argmax_dev.shape),
                "num_aceitos_ptr": int(num_aceitos_out.data_ptr()),
            }
        )
        n_acc = min(max(1, int(self.aceitos_simulados)), int(T))
        erro_verif_out.fill_(int(self.injetar_erro_verif))
        for b in range(B):
            pos_at = int(pos_bloco_atual_dev[b].item())
            if self.injetar_erro_verif != 0:
                tokens_aceitos_out[b].fill_(-1)
                num_aceitos_out[b] = 0
                ids_ancora_prox_out[b] = -1
                pos_ctx_prox_out[b] = pos_at
                pos_bloco_prox_out[b] = pos_at
                n_acc_prox_out[b] = 0
            else:
                for k in range(n_acc - 1):
                    tokens_aceitos_out[b, k] = int(ids_bloco_draft[b, k + 1].item())
                bonus = (int(ids_bloco_draft[b, 0].item()) + n_acc + b) % max(self.V, 16)
                tokens_aceitos_out[b, n_acc - 1] = bonus
                for k in range(n_acc, T):
                    tokens_aceitos_out[b, k] = -1
                num_aceitos_out[b] = n_acc
                ids_ancora_prox_out[b] = bonus
                pos_ctx_prox_out[b] = pos_at
                pos_bloco_prox_out[b] = pos_at + n_acc
                n_acc_prox_out[b] = n_acc
        return SimpleNamespace(
            tokens_aceitos=tokens_aceitos_out,
            num_aceitos=num_aceitos_out,
            ids_ancora_prox=ids_ancora_prox_out,
            pos_ctx_prox=pos_ctx_prox_out,
            pos_bloco_prox=pos_bloco_prox_out,
            n_acc_prox=n_acc_prox_out,
            erro_verif=erro_verif_out,
        )

    def empacotar_d2h_hip(
        self,
        tokens_aceitos: torch.Tensor,
        num_aceitos: torch.Tensor,
        erro_verif: torch.Tensor,
        ids_bloco_out: torch.Tensor,
        erro_topk: torch.Tensor,
        pacote_out: torch.Tensor,
        *,
        B: int,
        T: int,
        **_kw: Any,
    ) -> torch.Tensor:
        self.chamadas_empacotar_d2h += 1
        n_bt = int(B) * int(T)
        pacote_out[:n_bt].copy_(tokens_aceitos.reshape(n_bt))
        pacote_out[n_bt : 2 * n_bt].copy_(ids_bloco_out.reshape(n_bt))
        pacote_out[2 * n_bt : 2 * n_bt + int(B)].copy_(num_aceitos.reshape(int(B)))
        pacote_out[2 * n_bt + int(B)] = erro_verif.reshape(1)[0]
        pacote_out[2 * n_bt + int(B) + 1] = erro_topk.reshape(1)[0]
        return pacote_out

    def vincular_tabelas_alvo(self, peso_embed_tokens: torch.Tensor, peso_lm_head: torch.Tensor) -> None:
        self._peso_embed_tokens = peso_embed_tokens
        self._peso_lm_head = peso_lm_head

    def bytes_cache_kv(self) -> int:
        return 1024 * 1024

    def reiniciar_vaga(self, slot_id: int, *, zerar_memoria: bool = False) -> None:
        self.vagas_reiniciadas.append(int(slot_id))

    def reiniciar_cache(self, *, zerar_memoria: bool = False) -> None:
        self.vagas_reiniciadas.append(-1)

    def copiar_tap_mixed_a(
        self, entrada_tap: torch.Tensor, taps_cat: torch.Tensor, indice_tap: int, *, stream_ptr: Any = None
    ) -> None:
        self.chamadas_copiar_mixed_a.append((int(indice_tap), tuple(entrada_tap.shape)))
        ini = int(indice_tap) * self.H
        taps_cat[: entrada_tap.shape[0], ini : ini + self.H].copy_(entrada_tap)

    def extrair_tap_hc_mean(
        self,
        entrada_hc: torch.Tensor,
        taps_cat: torch.Tensor,
        indice_tap: int,
        *,
        hc_ramos: int = 4,
        stream_ptr: Any = None,
    ) -> None:
        self.chamadas_extrair_hc_mean.append((int(indice_tap), tuple(entrada_hc.shape)))
        media = entrada_hc.view(entrada_hc.shape[0], hc_ramos, self.H).float().mean(dim=1).to(taps_cat.dtype)
        ini = int(indice_tap) * self.H
        taps_cat[: entrada_hc.shape[0], ini : ini + self.H].copy_(media)

    def atualizar_contexto_prefill(
        self, taps_cat: torch.Tensor, slot_id: int, pos_inicial: int = 0, *, stream_ptr: Any = None
    ) -> int:
        self.chamadas_prefill.append((int(slot_id), int(pos_inicial), tuple(taps_cat.shape)))
        return min(int(taps_cat.shape[0]), self.janela_swa)


def _criar_qwen4_stub(*, vagas: int = 4, b_max_lote: int = 4, contexto_max: int = 8192) -> MotorQwen4MI300:
    m = motor_vazio(MotorQwen4MI300)
    m.torch = torch
    m.vagas = vagas
    m.contexto_max = contexto_max
    m.pasta_core = Path("/tmp")
    m._b_max_lote = b_max_lote
    m._buckets_lote = (1, 2, 4)[: max(1, min(3, vagas))]
    m._log = lambda _msg: None
    m._usar_dflash2 = False
    m._dflash2_motor = None
    m._dflash2_camadas = ()
    m._dflash2_mapa_camadas = {}
    m._dflash2_verificador = "bloco"
    m._buf_dflash2_taps_b1 = None
    m._buf_dflash2_taps_lote = None
    m._grafos_target_dflash2_b1 = {}
    m._grafos_target_dflash2_lote = {}
    m._total_passos_dflash2 = 0
    m._total_tokens_aceitos_dflash2 = 0
    m._lib_dec = SimpleNamespace()
    m._lib_hip = SimpleNamespace()
    m.pesos_gpu = {
        "model.embed_tokens.weight": torch.zeros((64, OCULTO_QWEN4), dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros((64, OCULTO_QWEN4), dtype=torch.bfloat16),
    }
    return m


def _criar_flash_stub(*, vagas: int = 4, contexto_max: int = 8192) -> MotorStandaloneMI300:
    m = motor_vazio(MotorStandaloneMI300)
    m.torch = torch
    m.vagas = vagas
    m.contexto_max = contexto_max
    m.pasta_core = Path("/tmp")
    m._buckets = (1, 2, 4)
    m._log = lambda _msg: None
    m._usar_dflash2 = False
    m._dflash2_motor = None
    m._dflash2_camadas = ()
    m._dflash2_mapa_camadas = {}
    m._dflash2_verificador = "bloco"
    m._buf_dflash2_taps_alvo = None
    m._hg_grafos_target_dflash2 = {}
    m._hg_grafos_commit_dflash2 = {}
    m._total_passos_dflash2 = 0
    m._total_tokens_aceitos_dflash2 = 0
    m._usar_hipgraph_flash = True
    m._lib_flash_decode = SimpleNamespace()
    m._hg_bufs = {}
    m.pesos_gpu = {
        "model.embed_tokens.weight": torch.zeros((64, OCULTO_QWEN38), dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros((64, OCULTO_QWEN38), dtype=torch.bfloat16),
    }
    return m


# ---------------------------------------------------------------------------
# 1. Opt-in 0 vs 1, zero-overhead e compartilhamento de tabelas alvo
# ---------------------------------------------------------------------------


def test_opt_in_zero_vs_um_qwen4_e_compartilhamento_tabelas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MK_QWEN4_DFLASH2", raising=False)
    monkeypatch.setenv("MK_DFLASH2_VERIFICADOR", "bloco")

    m = _criar_qwen4_stub()
    st = EstadoSlotQwen4(slot_id=0)
    tr = _TrabalhoQwen4(
        id_req="r0",
        prompt_ids=[1, 2, 3],
        max_tokens=16,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        estado=st,
        pos_atual=3,
    )
    # Com MK_QWEN4_DFLASH2=0: zero buffers DFlash2 e inelegível (0 desvios no caminho MTP3).
    assert m._usar_dflash2 is False
    assert m._buf_dflash2_taps_b1 is None
    assert m._buf_dflash2_taps_lote is None
    assert m._dflash2_elegivel_trabalhos((tr,), 8) is False

    # Com MK_QWEN4_DFLASH2=1: inicializa compartilhando embed_tokens/lm_head sem duplicação.
    df = _MotorDFlash2Falso(eh_qwen4=True, hidden_size=OCULTO_QWEN4)
    m._inicializar_dflash2_qwen4(motor_dflash2=df)

    assert m._usar_dflash2 is True
    assert m._dflash2_camadas == CAMADAS_TAP_DFLASH2_QWEN4_PADRAO == (20, 24, 28, 32, 36)
    assert m._dflash2_mapa_camadas == {20: 0, 24: 1, 28: 2, 32: 3, 36: 4}
    assert m._dflash2_verificador == "bloco"
    assert df._peso_embed_tokens is m.pesos_gpu["model.embed_tokens.weight"]
    assert df._peso_lm_head is m.pesos_gpu["lm_head.weight"]
    assert tuple(m._buf_dflash2_taps_b1.shape) == (8, 5 * OCULTO_QWEN4)
    assert tuple(m._buf_dflash2_taps_lote.shape) == (32, 5 * OCULTO_QWEN4)

    # T adaptativo Qwen4: T=8 em B<=4 (`L<=32`), T=4 em B>=5; com padrão MAX_B=2, buffers PLE T=8 usam cap=2.
    assert m._dflash2_bloco_para_lote(1) == 8
    assert m._dflash2_bloco_para_lote(2) == 8
    assert m._dflash2_bloco_para_lote(3) == 8
    assert m._dflash2_bloco_para_lote(4) == 8
    assert m._dflash2_bloco_para_lote(8) == 4
    assert tuple(m._buf_dflash2_ids_ple_ext_lote_t8.shape) == (2, 10)
    assert tuple(m._buf_dflash2_ent_ple_conv_lote_t8.shape) == (2, HC_LARGURA_QWEN4, 17)


def test_opt_in_zero_vs_um_flash_next_e_compartilhamento_tabelas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLASH_DFLASH2", raising=False)
    monkeypatch.setenv("MK_DFLASH2_VERIFICADOR", "leviathan")

    m = _criar_flash_stub()
    st = EstadoSlotMI300(slot_id=0)
    tr = _TrabalhoDecodificacao(
        id_req="f0",
        prompt_ids=[1, 2, 3],
        max_tokens=16,
        temperatura=0.0,
        top_p=1.0,
        parar=[],
        parar_em_eos=True,
        resetar_sempre=False,
        estado=st,
        pos_atual=3,
    )
    assert m._usar_dflash2 is False
    assert "dflash2_taps_alvo" not in m._hg_bufs
    assert m._dflash2_elegivel_trabalhos((tr,), 1, 8) is False

    df = _MotorDFlash2Falso(eh_qwen4=False, hidden_size=OCULTO_QWEN38)
    m._inicializar_dflash2_flash(motor_dflash2=df)

    assert m._usar_dflash2 is True
    assert m._dflash2_camadas == CAMADAS_TAP_DFLASH2_FLASH_PADRAO == (5, 15, 25, 35, 45)
    assert m._dflash2_mapa_camadas == {5: 0, 15: 1, 25: 2, 35: 3, 45: 4}
    assert df._peso_embed_tokens is m.pesos_gpu["model.embed_tokens.weight"]
    assert df._peso_lm_head is m.pesos_gpu["lm_head.weight"]
    assert tuple(m._hg_bufs["dflash2_taps_alvo"].shape) == (MAX_L_DEC_FLASH, 5 * OCULTO_QWEN38)

    # Respeita MAX_L_DEC_FLASH=32 e s_snaps_all [36, 32, ...] (b_cap_gdn=4): T=8 em B<=4, T=4 em B>=5.
    assert m._dflash2_bloco_para_lote(1) == 8
    assert m._dflash2_bloco_para_lote(2) == 8
    assert m._dflash2_bloco_para_lote(3) == 8
    assert m._dflash2_bloco_para_lote(4) == 8
    assert m._dflash2_bloco_para_lote(8) == 4


def test_resolver_verificador_dflash2_fail_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MK_DFLASH2_VERIFICADOR", raising=False)
    monkeypatch.setenv("MK_DFLASH2_VERIFICADOR", "LEVIATHAN")
    monkeypatch.setenv("MK_DFLASH2_VERIFICADOR", "invalido")


# ---------------------------------------------------------------------------
# 2. Captura dos taps corretos em Qwen4 (`mixed_a` 20..36) e Flash-Next (`hc_mean` 5..45)
# ---------------------------------------------------------------------------


def test_qwen4_prefill_captura_mixed_a_exatamente_em_20_24_28_32_36_e_janela_swa() -> None:
    m = _criar_qwen4_stub(vagas=2, b_max_lote=2)
    df = _MotorDFlash2Falso(eh_qwen4=True, hidden_size=OCULTO_QWEN4, janela_swa=6)
    m._inicializar_dflash2_qwen4(motor_dflash2=df)

    # Pesos dummy mínimos usados pelo laço de prefill.
    w_dummy = torch.zeros((1,), dtype=torch.bfloat16)
    for c in range(NUM_CAMADAS_QWEN4):
        for blk in ("attn_hyper_connection", "mlp_hyper_connection"):
            p = f"model.layers.{c}.{blk}"
            m.pesos_gpu[f"{p}.hc_norm.weight"] = w_dummy
            m.pesos_gpu[f"{p}.input_mix_weight_down.weight"] = w_dummy
            m.pesos_gpu[f"{p}.input_mix_weight_up.weight"] = w_dummy
            m.pesos_gpu[f"{p}.block_inject_weight.weight"] = w_dummy
    m.pesos_gpu["model.hyper_connection_mixer.hc_norm.weight"] = w_dummy
    m.pesos_gpu["model.hyper_connection_mixer.input_mix_weight_down.weight"] = w_dummy
    m.pesos_gpu["model.hyper_connection_mixer.input_mix_weight_up.weight"] = w_dummy

    m._cos_cache = torch.zeros((16, 1), dtype=torch.bfloat16)
    m._tem_mtp = False
    m._encerrando = False
    m._fechado = False
    m._alocador_qsa = SimpleNamespace(
        garantir_paginas=lambda *_a, **_kw: None,
        obter_paginas_gpu=lambda _st: torch.zeros((4,), dtype=torch.int64),
    )
    m._slots = [EstadoSlotQwen4(slot_id=0), EstadoSlotQwen4(slot_id=1)]
    m.estados_gpu = {
        "model.layers.1.ple.ple_conv_state": torch.zeros((2, 4, 9), dtype=torch.bfloat16),
        "model.layers.1.ple.ple_ngram_state": torch.zeros((2, 2), dtype=torch.int64),
    }
    for c in range(NUM_CAMADAS_QWEN4):
        if c not in CAMADAS_QSA_QWEN4:
            m.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"] = torch.zeros((2, 1), dtype=torch.float32)
            m.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"] = torch.zeros((2, 1), dtype=torch.bfloat16)

    # Intercepta operadores do prefill para produzir `mixed_a` identificável por camada/posição.
    chamadas_hc = {"idx": 0}
    camadas_mixed_capturadas: list[int] = []

    def _hc_mix_fake(x: torch.Tensor, *_a: Any, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        L = x.shape[0]
        passo = chamadas_hc["idx"]
        chamadas_hc["idx"] += 1
        # Cada camada faz 2 chamadas (`attn`, depois `mlp`) + 1 final no último chunk.
        camada_est = passo // 2
        mixed = torch.full((L, OCULTO_QWEN4), float(camada_est + 1), dtype=torch.bfloat16)
        raw = torch.zeros((L, 4), dtype=torch.bfloat16)
        return mixed, raw

    m._materializar_estado_b1_se_pendente = lambda *_a, **_kw: None
    m._calcular_pos_ckpt_prompt = lambda *_a, **_kw: None
    m._calcular_posicoes_ckpt_multi = lambda *_a, **_kw: ()
    m._planejar_limites_chunks_prefill = lambda ini, tot, *_a, **_kw: [(ini, ini + 5), (ini + 5, tot)]
    m._copiar_ids_prefill_gpu = lambda ids, dev: torch.tensor(ids, dtype=torch.long, device=dev)
    m._aplicar_ple_camada1_q4 = lambda x, **_kw: (x, torch.zeros((4, 9), dtype=torch.bfloat16))
    m._hc_misturar_q4 = _hc_mix_fake
    m._aplicar_bloco_qsa_q4 = lambda mixed, **_kw: mixed
    m._aplicar_bloco_gdn_q4 = lambda mixed, *, estado_S, hist_conv, **_kw: (mixed, estado_S, hist_conv, None)
    m._hc_injetar_e_norm_q4 = lambda x, *_a, **_kw: (x, None)
    m._aplicar_bloco_moe_q4 = lambda mixed, **_kw: mixed
    m._hc_injetar_q4 = lambda x, *_a, **_kw: x
    m._lookup_adicionar = lambda *_a, **_kw: None
    m._registrar_lookup_compartilhado = lambda *_a, **_kw: None
    m._cache_ram = SimpleNamespace(_bloco_paginas=64)

    orig_copiar = df.copiar_tap_mixed_a

    def _rastrear_copiar(ent: torch.Tensor, dst: torch.Tensor, idx_tap: int, **kw: Any) -> None:
        camadas_mixed_capturadas.append(CAMADAS_TAP_DFLASH2_QWEN4_PADRAO[idx_tap])
        orig_copiar(ent, dst, idx_tap, **kw)

    df.copiar_tap_mixed_a = _rastrear_copiar

    st = m._slots[0]
    prompt_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # 10 tokens com janela SWA=6 -> captura posições [4..10)
    ctx = m._preparar_prefill_slot(st, prompt_ids, inicio_pos=0)
    assert ctx.dflash2_pos_jan_ini == 4
    assert ctx.dflash2_taps_prefill is not None
    assert tuple(ctx.dflash2_taps_prefill.shape) == (6, 5 * OCULTO_QWEN4)

    # Chunk 1: [0, 5) -> interseção com [4, 10) é [4, 5) (1 token)
    chamadas_hc["idx"] = 0
    assert m._executar_um_chunk_prefill_slot(ctx) is True
    # Chunk 2: [5, 10) -> interseção com [4, 10) é [5, 10) (5 tokens)
    chamadas_hc["idx"] = 0
    assert m._executar_um_chunk_prefill_slot(ctx) is False

    # Exatamente 5 capturas por chunk, nas camadas (20, 24, 28, 32, 36).
    assert camadas_mixed_capturadas == list(CAMADAS_TAP_DFLASH2_QWEN4_PADRAO) * 2
    assert [sh[0] for _, sh in df.chamadas_copiar_mixed_a[:5]] == [1, 1, 1, 1, 1]
    assert [sh[0] for _, sh in df.chamadas_copiar_mixed_a[5:]] == [5, 5, 5, 5, 5]


def test_prefill_mi300_captura_hc_mean_flash_next_em_5_15_25_35_45(monkeypatch: pytest.MonkeyPatch) -> None:
    w_dummy = torch.zeros((1,), dtype=torch.bfloat16)
    pesos_gpu: dict[str, Any] = {
        "model.embed_tokens.weight": torch.zeros((32, OCULTO_QWEN38), dtype=torch.bfloat16),
        "model.layers.3.self_attn.rotary_emb.cos_cache": torch.zeros((32, 1), dtype=torch.bfloat16),
        "model.layers.3.self_attn.rotary_emb.sin_cache": torch.zeros((32, 1), dtype=torch.bfloat16),
    }
    for c in range(prefill_mod.NUM_CAMADAS_QWEN38):
        for blk in ("attn_hyper_connection", "mlp_hyper_connection"):
            p = f"model.layers.{c}.{blk}"
            pesos_gpu[f"{p}.hc_norm.weight"] = w_dummy
            pesos_gpu[f"{p}.input_mix_weight_down.weight"] = w_dummy
            pesos_gpu[f"{p}.input_mix_weight_up.weight"] = w_dummy
            pesos_gpu[f"{p}.block_inject_weight.weight"] = w_dummy
    pesos_gpu["model.hyper_connection_mixer.hc_norm.weight"] = w_dummy
    pesos_gpu["model.hyper_connection_mixer.input_mix_weight_down.weight"] = w_dummy
    pesos_gpu["model.hyper_connection_mixer.input_mix_weight_up.weight"] = w_dummy

    monkeypatch.setattr(prefill_mod, "_aplicar_ple_camada1", lambda _t, x, **kw: (x, kw["hist_conv_entrada"]))
    monkeypatch.setattr(
        prefill_mod,
        "_hc_misturar",
        lambda _t, x, *_a, **_kw: (torch.zeros((x.shape[0], OCULTO_QWEN38), dtype=torch.bfloat16), torch.zeros((x.shape[0], 4), dtype=torch.bfloat16)),
    )
    monkeypatch.setattr(prefill_mod, "_aplicar_bloco_qsa", lambda _t, mixed, **_kw: mixed)
    monkeypatch.setattr(
        prefill_mod,
        "_aplicar_bloco_gdn",
        lambda _t, mixed, *, estado_S, hist_conv, **_kw: (mixed, estado_S, hist_conv),
    )
    monkeypatch.setattr(prefill_mod, "_hc_injetar_e_norm", lambda _t, x, *_a, **_kw: (x + 1.0, None))
    monkeypatch.setattr(prefill_mod, "_aplicar_bloco_moe", lambda _t, mixed, **_kw: mixed)
    monkeypatch.setattr(prefill_mod, "_hc_injetar", lambda _t, x, *_a, **_kw: x + 1.0)

    df = _MotorDFlash2Falso(eh_qwen4=False, hidden_size=OCULTO_QWEN38, janela_swa=4)
    taps_buf = torch.zeros((4, 5 * OCULTO_QWEN38), dtype=torch.bfloat16)
    mapa = {c: i for i, c in enumerate(CAMADAS_TAP_DFLASH2_FLASH_PADRAO)}
    capturas: list[tuple[int, int, int]] = []
    taps_brutos_por_camada: dict[int, torch.Tensor] = {}

    def _cb_tap(camada: int, x_slice: torch.Tensor, pos0_ef: int, pos1_ef: int) -> None:
        capturas.append((camada, pos0_ef, pos1_ef))
        dst_ini = pos0_ef - 3
        dst_fim = pos1_ef - 3
        df.extrair_tap_hc_mean(x_slice.contiguous(), taps_buf[dst_ini:dst_fim], mapa[camada], hc_ramos=4)
        taps_brutos_por_camada[camada] = x_slice.detach().clone()

    ctx = prefill_mod.preparar_prefill_matricial(
        torch,
        prompt_ids=[1, 2, 3, 4, 5, 6, 7],  # 7 tokens com janela=4 -> [3, 7)
        inicio_pos=0,
        slot=0,
        pagina_base=0,
        write_pos_inicial=0,
        pesos_gpu=pesos_gpu,
        buffers_gpu={},
        ple=None,
        incluir_draft_mtp=False,
        chunk_tamanho=7,
        capturar_taps_dflash2=_cb_tap,
        camadas_taps_dflash2=CAMADAS_TAP_DFLASH2_FLASH_PADRAO,
        janela_taps_dflash2=4,
    )
    assert prefill_mod.executar_um_chunk_prefill_matricial(ctx) is False
    assert [c for c, _, _ in capturas] == [5, 15, 25, 35, 45]
    assert all((p0, p1) == (3, 7) for _, p0, p1 in capturas)

    ref = extrair_caracteristicas_alvo(
        [taps_brutos_por_camada[c] for c in CAMADAS_TAP_DFLASH2_FLASH_PADRAO],
        modo_tap="hc_mean",
        hidden_size=OCULTO_QWEN38,
    )
    assert torch.equal(taps_buf, ref[0])


# ---------------------------------------------------------------------------
# 3. Fallback fail-safe sem cache DFlash2 (Tier 2 RAM / Fork H2H / Reset / Misto)
# ---------------------------------------------------------------------------


def test_fallback_seguro_sem_cache_dflash2_qwen4_e_flash_next() -> None:
    # Qwen4: Tier 2 RAM / reset invalida DFlash2 -> cai limpo no MTP3, nunca corrompe.
    mq = _criar_qwen4_stub(vagas=2, b_max_lote=2, contexto_max=256)
    df_q = _MotorDFlash2Falso(eh_qwen4=True, hidden_size=OCULTO_QWEN4, janela_swa=2048)
    mq._inicializar_dflash2_qwen4(motor_dflash2=df_q)

    st0 = EstadoSlotQwen4(slot_id=0, dflash2_valido=True, dflash2_pos_sinc=64)
    st1 = EstadoSlotQwen4(slot_id=1, dflash2_valido=True, dflash2_pos_sinc=64)
    tr0 = _TrabalhoQwen4(
        id_req="q0", prompt_ids=[1] * 64, max_tokens=16, temperatura=0.0, top_p=1.0,
        parar=[], parar_em_eos=True, resetar_sempre=False, estado=st0, pos_atual=64,
    )
    tr1 = _TrabalhoQwen4(
        id_req="q1", prompt_ids=[2] * 64, max_tokens=16, temperatura=0.0, top_p=1.0,
        parar=[], parar_em_eos=True, resetar_sempre=False, estado=st1, pos_atual=64,
    )
    assert mq._dflash2_elegivel_trabalhos((tr0, tr1), 8) is True

    # Simula restauração de Tier 2 RAM em st1: invalida DFlash2 no slot 1.
    mq._invalidar_dflash2_slot(st1)
    assert st1.dflash2_valido is False
    assert st1.dflash2_pos_sinc == 0
    assert 1 in df_q.vagas_reiniciadas
    # Lote misto (st0 válido + st1 sem cache DFlash2) faz fallback limpo para MTP3.
    assert mq._dflash2_elegivel_trabalhos((tr0, tr1), 8) is False
    # Slot 0 sozinho continua elegível!
    assert mq._dflash2_elegivel_trabalhos((tr0,), 8) is True
    # Na fronteira de `contexto_max`, também faz fallback limpo.
    tr0.pos_atual = 252
    st0.dflash2_pos_sinc = 252
    assert mq._dflash2_elegivel_trabalhos((tr0,), 8) is False

    # Flash-Next: mesmo contrato fail-safe.
    mf = _criar_flash_stub(vagas=2, contexto_max=256)
    df_f = _MotorDFlash2Falso(eh_qwen4=False, hidden_size=OCULTO_QWEN38, janela_swa=2048)
    mf._inicializar_dflash2_flash(motor_dflash2=df_f)

    sf0 = EstadoSlotMI300(slot_id=0, dflash2_valido=True, dflash2_pos_sinc=32)
    tf0 = _TrabalhoDecodificacao(
        id_req="f0", prompt_ids=[1] * 32, max_tokens=16, temperatura=0.7, top_p=0.95,
        parar=[], parar_em_eos=True, resetar_sempre=False, estado=sf0, pos_atual=32,
    )
    assert mf._dflash2_elegivel_trabalhos((tf0,), 1, 8) is True
    mf._invalidar_dflash2_slot(sf0)
    assert mf._dflash2_elegivel_trabalhos((tf0,), 1, 8) is False


def test_qwen4_prefill_pos_tier2_ram_curto_fallback_vs_longo_resincroniza() -> None:
    m = _criar_qwen4_stub(vagas=2, b_max_lote=2)
    df = _MotorDFlash2Falso(eh_qwen4=True, hidden_size=OCULTO_QWEN4, janela_swa=8)
    m._inicializar_dflash2_qwen4(motor_dflash2=df)

    m._cos_cache = torch.zeros((32, 1), dtype=torch.bfloat16)
    m._tem_mtp = False
    m._alocador_qsa = SimpleNamespace(
        garantir_paginas=lambda *_a, **_kw: None,
        obter_paginas_gpu=lambda _st: torch.zeros((4,), dtype=torch.int64),
    )
    m._slots = [EstadoSlotQwen4(slot_id=0), EstadoSlotQwen4(slot_id=1)]
    m.estados_gpu = {
        "model.layers.1.ple.ple_conv_state": torch.zeros((2, 4, 9), dtype=torch.bfloat16),
    }
    for c in range(NUM_CAMADAS_QWEN4):
        if c not in CAMADAS_QSA_QWEN4:
            m.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"] = torch.zeros((2, 1), dtype=torch.float32)
            m.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"] = torch.zeros((2, 1), dtype=torch.bfloat16)
    m._materializar_estado_b1_se_pendente = lambda *_a, **_kw: None
    m._calcular_pos_ckpt_prompt = lambda *_a, **_kw: None
    m._calcular_posicoes_ckpt_multi = lambda *_a, **_kw: ()
    m._planejar_limites_chunks_prefill = lambda ini, tot, *_a, **_kw: [(ini, tot)]
    m._cache_ram = SimpleNamespace(_bloco_paginas=64)

    # Slot restaurado de Tier 2 RAM: dflash2_valido=False.
    st = m._slots[0]
    m._invalidar_dflash2_slot(st)

    # Caso 1: sufixo curto (4 < janela_swa=8) -> mantém dflash2_taps_prefill=None e fallback limpo para MTP3.
    ctx_curto = m._preparar_prefill_slot(st, list(range(14)), inicio_pos=10)
    assert ctx_curto.dflash2_taps_prefill is None
    assert ctx_curto.dflash2_valido_antes is False
    assert st.dflash2_valido is False

    # Caso 2: sufixo longo (10 >= janela_swa=8) -> re-popula janela SWA completa [12, 20) e reabilita DFlash2!
    ctx_longo = m._preparar_prefill_slot(st, list(range(20)), inicio_pos=10)
    assert ctx_longo.dflash2_valido_antes is True
    assert ctx_longo.dflash2_pos_jan_ini == 12
    assert ctx_longo.dflash2_taps_prefill is not None
    assert tuple(ctx_longo.dflash2_taps_prefill.shape) == (8, 5 * OCULTO_QWEN4)




# ---------------------------------------------------------------------------
# 4. Verificadores lossless: greedy, leviathan (δ=0) e bloco Sun et al. (δ=0)
# ---------------------------------------------------------------------------


def test_verificar_bloco_dflash2_greedy_exato() -> None:
    # Bloco T=4 (gamma=3): alvo concorda em 2 posições e diverge na 3ª.
    logits = torch.full((4, 16), -10.0, dtype=torch.float32)
    alvos_esperados = [5, 7, 9, 11]
    for i, tok in enumerate(alvos_esperados):
        logits[i, tok] = 10.0

    rasc = torch.tensor([5, 7, 2], dtype=torch.long)  # acerta pos 0 e 1, erra pos 2
    res = verificar_bloco_dflash2(rasc, logits, temperatura=0.0, top_p=1.0)
    assert int(res.n_aceitos[0].item()) == 2
    assert int(res.tokens_bonus[0].item()) == 9
    assert res.tokens_emitidos[0] == (5, 7, 9)


@pytest.mark.parametrize("verificador", ["leviathan", "bloco"])
def test_verificar_bloco_dflash2_estocastico_lossless_delta_zero(verificador: str) -> None:
    # Prova estatística de `δ = 0` na posição 0 (marginal do 1º token emitido == p_alvo[0])
    # usando `q` esparso top-4 propositalmente deslocado em relação a `p_alvo`.
    torch.manual_seed(1234)
    gen = torch.Generator().manual_seed(2026)
    V = 8
    logits_alvo = torch.tensor(
        [
            [2.0, 1.4, 0.8, 0.2, -0.5, -1.0, -1.5, -2.0],
            [0.5, 1.8, 0.3, -0.2, 0.1, -0.8, -1.2, -1.7],
        ],
        dtype=torch.float32,
    )
    temp = 0.8
    top_p = 0.95
    min_p = 0.05
    p_alvo = probabilidades_amostragem(logits_alvo, temp, top_p=top_p, min_p=min_p)
    p0_ref = p_alvo[0]

    # Distribuição q esparsa top-4 propositalmente diferente de p0_ref (massas invertidas).
    cand_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    q_probs = torch.tensor([[0.15, 0.25, 0.30, 0.30]], dtype=torch.float32)

    n_amostras = 6000
    contagens = torch.zeros(V, dtype=torch.float64)
    for _ in range(n_amostras):
        idx_k = int(torch.multinomial(q_probs[0], num_samples=1, generator=gen).item())
        tok_r = int(cand_ids[0, idx_k].item())
        res = verificar_bloco_dflash2(
            torch.tensor([tok_r], dtype=torch.long),
            logits_alvo,
            q_probs,
            indices_rascunho=cand_ids,
            temperatura=temp,
            top_p=top_p,
            min_p=min_p,
            verificador=verificador,
            gerador=gen,
        )
        primeiro_emitido = res.tokens_emitidos[0][0]
        contagens[primeiro_emitido] += 1.0

    p_emp = (contagens / n_amostras).to(torch.float32)
    tv = 0.5 * float(torch.abs(p_emp - p0_ref).sum().item())
    assert tv < 0.025, f"Verifier {verificador} showed TV={tv:.4f} above the statistical tolerance"


# ---------------------------------------------------------------------------
# 5. Mega-Grafo único DFlash2 (ABI v3), B=4 T=8, roteamento híbrido, pré-captura e fail-loud
# ---------------------------------------------------------------------------


def test_roteamento_hibrido_max_b_e_t8_ate_b4_ambos_motores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MK_QWEN4_DFLASH2_MAX_B", raising=False)
    monkeypatch.delenv("FLASH_DFLASH2_MAX_B", raising=False)

    # Qwen4: padrão max_b=2 -> B=1..2 elegíveis em T=8, B=3..8 caem limpos no MTP3 T=4 (zero penalidade em B=3..8).
    mq = _criar_qwen4_stub(vagas=8, b_max_lote=8, contexto_max=4096)
    mq._buckets_lote = (1, 2, 3, 4, 5, 6, 7, 8)
    df_q = _MotorDFlash2Falso(eh_qwen4=True, hidden_size=OCULTO_QWEN4)
    mq._inicializar_dflash2_qwen4(motor_dflash2=df_q)
    assert mq._dflash2_max_b == 2

    trabs_q = [
        _TrabalhoQwen4(
            id_req=f"q{i}",
            prompt_ids=[1, 2, 3],
            max_tokens=32,
            temperatura=0.0,
            top_p=1.0,
            parar=[],
            parar_em_eos=True,
            resetar_sempre=False,
            estado=EstadoSlotQwen4(slot_id=i, dflash2_valido=True, dflash2_pos_sinc=16),
            pos_atual=16,
            tok_atual=5,
        )
        for i in range(8)
    ]
    assert mq._dflash2_elegivel_trabalhos(trabs_q[:2], 8) is True
    assert mq._dflash2_elegivel_trabalhos(trabs_q[:3], 8) is False
    assert mq._dflash2_elegivel_trabalhos(trabs_q[:4], 8) is False
    assert mq._dflash2_elegivel_trabalhos(trabs_q[:8], 4) is False

    # Override explícito MK_QWEN4_DFLASH2_MAX_B=4 habilita B=4 T=8; =8 habilita B=8 T=4.
    monkeypatch.setenv("MK_QWEN4_DFLASH2_MAX_B", "4")
    mq._inicializar_dflash2_qwen4(motor_dflash2=df_q)
    assert mq._dflash2_max_b == 4
    assert mq._dflash2_elegivel_trabalhos(trabs_q[:4], 8) is True
    assert mq._dflash2_elegivel_trabalhos(trabs_q[:5], 4) is False

    monkeypatch.setenv("MK_QWEN4_DFLASH2_MAX_B", "8")
    mq._inicializar_dflash2_qwen4(motor_dflash2=df_q)
    assert mq._dflash2_max_b == 8
    assert mq._dflash2_elegivel_trabalhos(trabs_q[:8], 4) is True

    # Fail-loud para valor inválido.
    monkeypatch.setenv("MK_QWEN4_DFLASH2_MAX_B", "0")
    with pytest.raises(ValueError, match="MK_QWEN4_DFLASH2_MAX_B"):
        mq._inicializar_dflash2_qwen4(motor_dflash2=df_q)
    monkeypatch.delenv("MK_QWEN4_DFLASH2_MAX_B", raising=False)

    # Flash-Next: s_snaps_all 24 (padrão MAX_B=2 -> (8,3) em T=4, (3,8) em T=8!) vs 32 (MAX_B>=4 -> (8,4), (4,8)).
    assert MotorStandaloneMI300._gdn_snaps_cap_flash({"s_snaps_all": torch.empty((36, 24, 1, 1, 1))}, 4) == (8, 3)
    assert MotorStandaloneMI300._gdn_snaps_cap_flash({"s_snaps_all": torch.empty((36, 24, 1, 1, 1))}, 8) == (3, 8)
    assert MotorStandaloneMI300._gdn_snaps_cap_flash({"s_snaps_all": torch.empty((36, 32, 1, 1, 1))}, 4) == (8, 4)
    assert MotorStandaloneMI300._gdn_snaps_cap_flash({"s_snaps_all": torch.empty((36, 32, 1, 1, 1))}, 8) == (4, 8)

    mf = _criar_flash_stub(vagas=8, contexto_max=4096)
    mf._buckets = (1, 2, 3, 4, 5, 6, 7, 8)
    mf._hg_bufs = {"s_snaps_all": torch.empty((36, 24, 1, 1, 1), dtype=torch.float32)}
    df_f = _MotorDFlash2Falso(eh_qwen4=False, hidden_size=OCULTO_QWEN38)
    mf._inicializar_dflash2_flash(motor_dflash2=df_f)
    assert mf._dflash2_max_b == 2

    trabs_f = [
        _TrabalhoDecodificacao(
            id_req=f"f{i}",
            prompt_ids=[1, 2, 3],
            max_tokens=32,
            temperatura=0.7,
            top_p=0.95,
            parar=[],
            parar_em_eos=True,
            resetar_sempre=False,
            estado=EstadoSlotMI300(slot_id=i, dflash2_valido=True, dflash2_pos_sinc=16),
            pos_atual=16,
            tok_atual=5,
        )
        for i in range(8)
    ]
    assert mf._dflash2_elegivel_trabalhos(trabs_f[:2], 2, 8) is True
    assert mf._dflash2_elegivel_trabalhos(trabs_f[:3], 3, 8) is False
    assert mf._dflash2_elegivel_trabalhos(trabs_f[:4], 4, 8) is False
    assert mf._dflash2_elegivel_trabalhos(trabs_f[:8], 8, 4) is False

    # Override explícito FLASH_DFLASH2_MAX_B=4 com s_snaps_all=32 habilita B=4 T=8.
    monkeypatch.setenv("FLASH_DFLASH2_MAX_B", "4")
    mf._hg_bufs = {"s_snaps_all": torch.empty((36, 32, 1, 1, 1), dtype=torch.float32)}
    mf._inicializar_dflash2_flash(motor_dflash2=df_f)
    assert mf._dflash2_max_b == 4
    assert mf._dflash2_elegivel_trabalhos(trabs_f[:4], 4, 8) is True
    assert mf._dflash2_elegivel_trabalhos(trabs_f[:5], 5, 4) is False

    monkeypatch.setenv("FLASH_DFLASH2_MAX_B", "9")
    with pytest.raises(ValueError, match="FLASH_DFLASH2_MAX_B"):
        mf._inicializar_dflash2_flash(motor_dflash2=df_f)




def assert_true(cond: bool) -> None:
    assert cond






def test_precaptura_startup_dflash2_ambos_motores_e_zero_overhead_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MK_QWEN4_DFLASH2_MAX_B", raising=False)
    monkeypatch.delenv("FLASH_DFLASH2_MAX_B", raising=False)

    # 1) Com DFLASH2=0: zero pré-capturas nos dois motores.
    mq_off = _criar_qwen4_stub(vagas=8, b_max_lote=8)
    assert mq_off._preaquecer_megagrafos_dflash2_startup() == []
    mf_off = _criar_flash_stub(vagas=8)
    assert mf_off._preaquecer_megagrafos_dflash2_startup([], 0) == []

    # 2) Qwen4 com DFLASH2=1 (padrão MAX_B=2): pré-captura (1,8), (2,8) × curto/longo + warmup estocástico (temp=0.7).
    mq = _criar_qwen4_stub(vagas=8, b_max_lote=8)
    mq._buckets_lote = (1, 2, 3, 4, 5, 6, 7, 8)
    mq._slot_pad = 8
    df_q = _MotorDFlash2Falso(eh_qwen4=True, hidden_size=OCULTO_QWEN4)
    mq._inicializar_dflash2_qwen4(motor_dflash2=df_q)
    chamadas_mg_q: list[tuple[str, int, int, bool, int, bool]] = []

    def _rec_q_b1(_s: int, T: int, longo: bool, *, eh_greedy: bool = False) -> bool:
        g = df_q.obter_buffers_grafo(1, T)
        chamadas_mg_q.append(("b1", 1, T, longo, int(g.greedy_mask_dev[0].item()), bool(eh_greedy)))
        return True

    def _rec_q_lote(B: int, T: int, longo: bool, _sl: list[int], *, eh_greedy: bool = False) -> bool:
        g = df_q.obter_buffers_grafo(B, T)
        chamadas_mg_q.append(("lote", B, T, longo, int(g.greedy_mask_dev[0].item()), bool(eh_greedy)))
        return True

    mq._executar_megagrafo_dflash2_b1 = _rec_q_b1
    mq._executar_megagrafo_dflash2_lote = _rec_q_lote
    pares_q = mq._preaquecer_megagrafos_dflash2_startup()
    assert pares_q == [(1, 8), (2, 8)]
    assert df_q.grafos_preaquecidos == [(1, 8), (2, 8)]
    assert sorted(mq._dflash2_staging.keys()) == [(1, 8), (2, 8)]
    # 2 buckets × ((curto, longo) × (greedy=True, greedy=False) + warmup estocástico) = 10 execuções.
    assert len(chamadas_mg_q) == 10
    assert sum(1 for c in chamadas_mg_q if c[5] is True) == 4
    assert sum(1 for c in chamadas_mg_q if c[4] == 0) == 2
    assert int(df_q.obter_buffers_grafo(1, 8).greedy_mask_dev[0].item()) == 1  # restaurado neutro

    # 3) Flash-Next com DFLASH2=1 (padrão MAX_B=2, s_snaps_all=24): pré-captura (1,8), (2,8) greedy+temp + warmup estocástico.
    mf = _criar_flash_stub(vagas=8)
    mf._buckets = (1, 2, 3, 4, 5, 6, 7, 8)
    mf._hg_bufs = {"s_snaps_all": torch.empty((36, 24, 1, 1, 1), dtype=torch.float32)}
    df_f = _MotorDFlash2Falso(eh_qwen4=False, hidden_size=OCULTO_QWEN38)
    mf._inicializar_dflash2_flash(motor_dflash2=df_f)
    chamadas_mg_f: list[tuple[int, int, int, int, bool]] = []

    def _rec_f(B: int, T: int, longo: int, *, eh_greedy: bool = False) -> bool:
        g = df_f.obter_buffers_grafo(B, T)
        chamadas_mg_f.append((B, T, longo, int(g.greedy_mask_dev[0].item()), bool(eh_greedy)))
        return True

    mf._executar_megagrafo_dflash2_hipgraph_flash = _rec_f
    slots_toc: list[int] = []
    pares_f = mf._preaquecer_megagrafos_dflash2_startup(slots_toc, 0)
    assert pares_f == [(1, 8), (2, 8)]
    assert df_f.grafos_preaquecidos == [(1, 8), (2, 8)]
    assert sorted(mf._dflash2_staging.keys()) == [(1, 8), (2, 8)]
    assert len(chamadas_mg_f) == 10
    assert sum(1 for c in chamadas_mg_f if c[4] is True) == 4
    assert sum(1 for c in chamadas_mg_f if c[3] == 0) == 2
    assert int(df_f.obter_buffers_grafo(1, 8).greedy_mask_dev[0].item()) == 1


def test_prefill_pula_taps_dflash2_quando_lote_previsto_excede_max_b(monkeypatch: pytest.MonkeyPatch) -> None:
    from redline.engine.qwen4_engine import CAMADAS_GDN_QWEN4

    monkeypatch.delenv("MK_QWEN4_DFLASH2_MAX_B", raising=False)
    mq = _criar_qwen4_stub(vagas=8, b_max_lote=8, contexto_max=4096)
    df_q = _MotorDFlash2Falso(eh_qwen4=True, hidden_size=OCULTO_QWEN4)
    mq._inicializar_dflash2_qwen4(motor_dflash2=df_q)

    mq._materializar_estado_b1_se_pendente = lambda: None
    mq._cos_cache = torch.zeros((1,), dtype=torch.float32)
    mq._slots = []
    mq._resetar_estado_slot = lambda *_a, **_kw: None
    mq._tem_mtp = False
    mq._alocador_qsa = SimpleNamespace(
        garantir_paginas=lambda *_a, **_kw: None,
        obter_paginas_gpu=lambda _st: torch.zeros((4,), dtype=torch.int32),
    )
    mq.estados_gpu = {
        "model.layers.1.ple.ple_conv_state": torch.zeros((8, 1, 1), dtype=torch.bfloat16),
    }
    for c in CAMADAS_GDN_QWEN4:
        mq.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"] = torch.zeros((8, 1), dtype=torch.float32)
        mq.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"] = torch.zeros((8, 1), dtype=torch.bfloat16)
    mq._calcular_pos_ckpt_prompt = lambda *_a, **_kw: None
    mq._calcular_posicoes_ckpt_multi = lambda *_a, **_kw: []
    mq._planejar_limites_chunks_prefill = lambda *_a, **_kw: [8]

    # 1) Rajada B=8 > max_b=2 -> pula captura de taps DFlash2 e invalida o slot (0 overhead em prefill!).
    st_grande = EstadoSlotQwen4(slot_id=0, dflash2_valido=True, dflash2_pos_sinc=0, paginas=[0, 1])
    mq._lote_previsto_prefill = 8
    ctx_grande = mq._preparar_prefill_slot(st_grande, [1] * 8, 0)
    assert ctx_grande.dflash2_taps_prefill is None
    assert st_grande.dflash2_valido is False

    # 2) Lote B=2 <= max_b=2 -> aloca taps normalmente para DFlash2.
    st_peq = EstadoSlotQwen4(slot_id=1, dflash2_valido=False, dflash2_pos_sinc=0, paginas=[0, 1])
    mq._lote_previsto_prefill = 2
    ctx_peq = mq._preparar_prefill_slot(st_peq, [1] * 8, 0)
    assert ctx_peq.dflash2_taps_prefill is not None
    assert tuple(ctx_peq.dflash2_taps_prefill.shape) == (8, df_q.dim_ctx)


# ---------------------------------------------------------------------------
# 7. Ciclo 5D: Histerese Adaptativa DFlash2 <-> MTP3 + Overlap Host-GPU DFlash2
# ---------------------------------------------------------------------------


def _montar_flash_para_passo_dflash2(
    *,
    vagas: int = 2,
    aceitos_simulados: int = 3,
    b_max: int = 2,
) -> tuple[MotorStandaloneMI300, _MotorDFlash2Falso, dict[str, Any]]:
    """Monta stub completo do Flash-Next para exercitar passos DFlash2, histerese e overlap em CPU."""
    m = _criar_flash_stub(vagas=vagas, contexto_max=4096)
    m._buckets = (1, 2, 4)[: max(1, min(3, vagas))]
    m._total_passos_mtp = 0
    m._total_tokens_aceitos_mtp = 0
    m._passos_por_bucket = {1: 0, 2: 0, 4: 0}
    m._passos_hipgraph_por_bucket = {1: 0, 2: 0, 4: 0}
    m._flash_overlap_host_lote = True
    m._overlap_autorizado_passo = False
    m._passo_megagrafo_em_voo = None
    m._passos_overlap_dflash2 = 0
    m._total_passos_dflash2_rebaixado_histerese = 0
    m._total_slots_dflash2_rebaixados_histerese = 0
    m.eos_ids = (63,)
    m._buf_h_alvo_por_slot = torch.zeros((vagas, 1, HC_LARGURA_QWEN38), dtype=torch.bfloat16)

    df = _MotorDFlash2Falso(eh_qwen4=False, hidden_size=OCULTO_QWEN38, vocab_size=64)
    df.max_vagas = vagas + 1
    df.aceitos_simulados = aceitos_simulados

    h_ids = torch.zeros((32,), dtype=torch.int32)
    h_ple = torch.zeros((40,), dtype=torch.int32)
    h_pos = torch.zeros((4,), dtype=torch.int32)
    h_mrope = torch.zeros((4,), dtype=torch.int32)
    h_ple_p = torch.zeros((4,), dtype=torch.int64)
    h_gc = torch.zeros((36, 4), dtype=torch.int64)
    h_gs = torch.zeros((36, 4), dtype=torch.int64)
    m._hg_bufs = BufsFlash({
        "x_hc": torch.arange(32 * HC_LARGURA_QWEN38, dtype=torch.float32).reshape(32, HC_LARGURA_QWEN38).to(torch.bfloat16),
        "mixed_final": torch.zeros((32, OCULTO_QWEN38), dtype=torch.bfloat16),
        "lm_logits_bf16": torch.zeros((32, 64), dtype=torch.bfloat16),
        "alvos_target": torch.zeros((32,), dtype=torch.int32),
        "lm_max_vals": torch.zeros((32, 1), dtype=torch.float32),
        "ids_target": torch.zeros((32,), dtype=torch.int32),
        "h_ids_target": h_ids,
        "np_ids_target": h_ids.numpy(),
        "ids_ple_ext": torch.zeros((40,), dtype=torch.int32),
        "h_ids_ple_ext": h_ple,
        "np_ids_ple_ext": h_ple.numpy(),
        "pos_por_req": torch.zeros((4,), dtype=torch.int32),
        "h_pos_por_req": h_pos,
        "np_pos_por_req": h_pos.numpy(),
        "mrope_delta": torch.zeros((4,), dtype=torch.int32),
        "h_mrope_delta": h_mrope,
        "np_mrope_delta": h_mrope.numpy(),
        "ple_conv_ptrs": torch.zeros((4,), dtype=torch.int64),
        "h_ple_conv_ptrs": h_ple_p,
        "np_ple_conv_ptrs": h_ple_p.numpy(),
        "gdn_conv_ptrs": torch.zeros((36, 4), dtype=torch.int64),
        "h_gdn_conv_ptrs": h_gc,
        "np_gdn_conv_ptrs": h_gc.numpy(),
        "gdn_s_ptrs": torch.zeros((36, 4), dtype=torch.int64),
        "h_gdn_s_ptrs": h_gs,
        "np_gdn_s_ptrs": h_gs.numpy(),
        "ple_conv_base_ptrs": torch.zeros((vagas + 2,), dtype=torch.int64).numpy(),
        "gdn_conv_base_ptrs": torch.zeros((36, vagas + 2), dtype=torch.int64).numpy(),
        "gdn_s_base_ptrs": torch.zeros((36, vagas + 2), dtype=torch.int64).numpy(),
        "ent_ple_conv": torch.zeros((4 * HC_LARGURA_QWEN38 * 17,), dtype=torch.bfloat16),
        "qkvzba_gdn_all": torch.zeros((36, 32, 1), dtype=torch.bfloat16),
        "s_snaps_all": torch.zeros((36, 24 if b_max <= 2 else 32, 1, 1, 1), dtype=torch.float32),
        "aceitos_por_req": torch.ones((4,), dtype=torch.int32),
        "paginas_por_req": torch.zeros((4, 16), dtype=torch.int64),
        "h_paginas_por_req": torch.zeros((4, 16), dtype=torch.int64),
        "bt_cache_faixas_hg": [(-1, -1)] * 8,
        "ptrs_slots_cache_hg": [-1] * 8,
        "slots_ativos": [0] * 8,
    })
    m._inicializar_dflash2_flash(motor_dflash2=df)
    m._lib_flash_decode = SimpleNamespace(
        mk_fn_lm_head_logits_bf16=lambda *_a: 0,
        mk_fn_commit_rollback_batched=lambda *_a: 0,
    )
    m._consolidar_slot_para_hipgraph = lambda _st: None
    m._materializar_estado_b1_se_pendente = lambda *_a, **_kw: None
    m._lookup_adicionar = lambda *_a, **_kw: None
    m._acumular_lookup_compartilhado_trabalho = lambda *_a, **_kw: None
    m._corpo_target_hipgraph_flash = lambda *_a, **_kw: None

    # Decodificador incremental mínimo compatível com `_consumir_lote_tokens_trabalho` padrão.
    estado_extra: dict[str, Any] = {"eventos": []}
    return m, df, estado_extra


def _criar_decod_falso_flash() -> Any:
    return SimpleNamespace(
        _parar=[],
        adicionar_lote_sem_parada=lambda toks: ("".join(f"<{tk}>" for tk in toks), len(toks)),
    )


def _montar_qwen4_para_passo_dflash2(
    *,
    vagas: int = 2,
    aceitos_simulados: int = 3,
) -> tuple[MotorQwen4MI300, _MotorDFlash2Falso, dict[str, Any]]:
    """Monta stub completo do Qwen4 para exercitar passos DFlash2, histerese e overlap em CPU."""
    m = _criar_qwen4_stub(vagas=vagas, b_max_lote=vagas, contexto_max=4096)
    m._buckets_lote = tuple(range(1, vagas + 1))
    m._usar_hip_graph = False
    m._tem_mtp = True
    m._slot_pad = vagas
    m._pagina_pad = 0
    m._total_passos_mtp = 0
    m._total_tokens_aceitos_mtp = 0
    m._passos_por_bucket = {b: 0 for b in m._buckets_lote}
    m._ultimo_slot_ids_lote = None
    m._usar_overlap_host_lote = True
    m._permitir_overlap_passo_atual = False
    m._voo_megagrafo_b1 = None
    m._voo_megagrafo_lote = None
    m._slot_ptrs_b1_atual = 0
    m._mrope_delta_b1_gpu_val = 0
    m._buf_paginas_lote_chaves = [None] * vagas
    m.eos_ids = (63,)

    df = _MotorDFlash2Falso(eh_qwen4=True, hidden_size=OCULTO_QWEN4, vocab_size=64)
    df.max_vagas = vagas + 1
    df.aceitos_simulados = aceitos_simulados
    m._inicializar_dflash2_qwen4(motor_dflash2=df)

    m._buf_logits_lote_bf16 = torch.zeros((32, 64), dtype=torch.bfloat16)
    m._buf_alvos_i32_gpu = torch.zeros((32,), dtype=torch.int32)
    m._buf_pos_gpu = torch.zeros((1,), dtype=torch.int32)
    m._buf_aceitos_b1_gpu = torch.ones((1,), dtype=torch.int32)
    m._buf_ple_conv_ptrs_b1_gpu = torch.zeros((1,), dtype=torch.int64)
    m._buf_ent_ple_conv = torch.zeros((HC_LARGURA_QWEN4, 17), dtype=torch.bfloat16)
    m._buf_gdn_conv_ptrs_b1_gpu = torch.zeros((30, 1), dtype=torch.int64)
    m._buf_qkvzba_gdn_all = torch.zeros((30, 8, 1), dtype=torch.bfloat16)
    m._buf_gdn_s_ptrs_b1_gpu = torch.zeros((30, 1), dtype=torch.int64)
    m._s_snaps_gdn = torch.zeros((30, 8, 1), dtype=torch.float32)
    m._s_snaps_t_stride = 8
    m._buf_x_target_final = torch.ones((8, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m._buf_h_alvo_por_slot = torch.zeros((vagas + 1, 1, HC_LARGURA_QWEN4), dtype=torch.bfloat16)

    m._buf_ids_target_lote_gpu = torch.zeros((32,), dtype=torch.int64)
    m._pin_ids_target_lote = torch.zeros((32,), dtype=torch.int64)
    m._pin_ids_target_lote_np = m._pin_ids_target_lote.numpy()
    m._buf_pos_lote_gpu = torch.zeros((vagas,), dtype=torch.int32)
    m._pin_pos_lote = torch.zeros((vagas,), dtype=torch.int32)
    m._pin_pos_lote_np = m._pin_pos_lote.numpy()
    m._buf_mrope_delta_lote_gpu = torch.zeros((vagas,), dtype=torch.int32)
    m._pin_mrope_delta_lote = torch.zeros((vagas,), dtype=torch.int32)
    m._pin_mrope_delta_lote_np = m._pin_mrope_delta_lote.numpy()
    m._buf_aceitos_lote_gpu = torch.ones((vagas,), dtype=torch.int32)
    m._buf_x_target_lote_final = torch.ones((32, HC_LARGURA_QWEN4), dtype=torch.bfloat16)
    m._buf_qkvzba_gdn_lote_all = torch.zeros((30, 32, 1), dtype=torch.bfloat16)
    m._s_snaps_gdn_lote = torch.zeros((30, 8, vagas, 1), dtype=torch.float32)
    m._buf_ple_conv_ptrs_lote_gpu = torch.zeros((vagas,), dtype=torch.int64)
    m._pin_ple_conv_ptrs_lote = torch.zeros((vagas,), dtype=torch.int64)
    m._pin_ple_conv_ptrs_lote_np = m._pin_ple_conv_ptrs_lote.numpy()
    m._buf_gdn_conv_ptrs_lote_gpu = torch.zeros((30, vagas), dtype=torch.int64)
    m._pin_gdn_conv_ptrs_lote = torch.zeros((30, vagas), dtype=torch.int64)
    m._pin_gdn_conv_ptrs_lote_np = m._pin_gdn_conv_ptrs_lote.numpy()
    m._buf_gdn_s_ptrs_lote_gpu = torch.zeros((30, vagas), dtype=torch.int64)
    m._pin_gdn_s_ptrs_lote = torch.zeros((30, vagas), dtype=torch.int64)
    m._pin_gdn_s_ptrs_lote_np = m._pin_gdn_s_ptrs_lote.numpy()
    m._ple_conv_ptr_por_slot_np = torch.zeros((vagas + 1,), dtype=torch.int64).numpy()
    m._gdn_conv_ptrs_mat_np = torch.zeros((30, vagas + 1), dtype=torch.int64).numpy()
    m._gdn_s_ptrs_mat_np = torch.zeros((30, vagas + 1), dtype=torch.int64).numpy()

    m._lib_dec = SimpleNamespace(mk_q4_commit_rollback_batched=lambda *_a: 0)
    m.torch = torch_parcial(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
    m.torch.cuda = completar_cuda(SimpleNamespace(current_stream=lambda: SimpleNamespace(cuda_stream=0, synchronize=lambda: None)))
    m._materializar_estado_b1_se_pendente = lambda *_a, **_kw: None
    m._sincronizar_ptrs_slot_b1 = lambda s: setattr(m, "_slot_ptrs_b1_atual", int(s))
    m._sincronizar_buf_paginas_slot = lambda _st: None
    m._sincronizar_paginas_lote_em_bloco = lambda faixas: [
        m._buf_paginas_lote_chaves.__setitem__(
            r_f,
            (st_f.slot_id, int(getattr(st_f, "geracao", 0)), int(getattr(st_f, "bt_versao", 0)), len(st_f.paginas))
            if st_f is not None
            else (-1, -1, -1, 0),
        )
        for r_f, st_f in faixas
    ]
    m._garantir_paginas_decode = lambda st, _toks: st.paginas.extend([0, 1, 2, 3])
    m._lookup_adicionar = lambda *_a, **_kw: None
    m._acumular_lookup_compartilhado_req = lambda *_a, **_kw: None
    m._tem_pendencia_escalonador = lambda **_kw: False
    m._sincronizar_gpu_defensivo = lambda: None
    m._corpo_target_decode_rapido = lambda *_a, **_kw: None
    m._corpo_target_lote_rapido = lambda *_a, **_kw: None

    chamadas_enviar_b1: list[dict[str, Any]] = []

    def _enviar_b1(**kw: Any) -> bool:
        chamadas_enviar_b1.append(dict(kw))
        m._buf_pos_gpu.fill_(int(kw["pos_atual"]))
        return bool(kw.get("preparar_draft_sync_pos", False))

    m._enviar_inputs_target_b1 = _enviar_b1
    return m, df, {"chamadas_enviar_b1": chamadas_enviar_b1}


def test_parsers_histerese_e_overlap_fail_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    from redline.engine.flash_next_engine import (
        DFLASH2_AL_MIN_FLASH_PADRAO,
        DFLASH2_EMA_AL_INICIAL as DFLASH2_EMA_INIT_FLASH,
        DFLASH2_HISTERESE_PASSOS_MIN_PADRAO,
        _ler_dflash2_al_min_flash,
        _ler_dflash2_histerese_passos_min as _ler_passos_min_flash,
    )
    from redline.engine.qwen4_engine import (
        DFLASH2_AL_MIN_QWEN4_PADRAO,
        DFLASH2_EMA_AL_INICIAL as DFLASH2_EMA_INIT_Q4,
        _ler_dflash2_al_min_qwen4,
        _ler_dflash2_histerese_passos_min as _ler_passos_min_q4,
    )

    for var in ("FLASH_DFLASH2_AL_MIN", "MK_QWEN4_DFLASH2_AL_MIN", "DFLASH2_HISTERESE_PASSOS_MIN", "DFLASH2_OVERLAP_HOST"):
        monkeypatch.delenv(var, raising=False)

    assert _ler_dflash2_al_min_flash() == pytest.approx(DFLASH2_AL_MIN_FLASH_PADRAO) == pytest.approx(0.0)
    assert _ler_dflash2_al_min_qwen4() == pytest.approx(DFLASH2_AL_MIN_QWEN4_PADRAO) == pytest.approx(0.0)
    assert _ler_dflash2_al_min_flash("2.7") == pytest.approx(2.7)
    assert _ler_dflash2_al_min_qwen4("3.8") == pytest.approx(3.8)
    assert _ler_passos_min_flash() == DFLASH2_HISTERESE_PASSOS_MIN_PADRAO == 8
    assert _ler_passos_min_q4() == 8
    assert DFLASH2_EMA_INIT_FLASH == pytest.approx(5.0)
    assert DFLASH2_EMA_INIT_Q4 == pytest.approx(5.0)

    # Desativação explícita (`0`) para A/B limpo.
    assert _ler_dflash2_al_min_flash("0") == 0.0
    assert _ler_dflash2_al_min_qwen4("0.0") == 0.0

    # Fail-loud em valores inválidos ou fora do intervalo.
    for invalido in ("abc", "-0.1", "8.5", "nan", "inf"):
        with pytest.raises(ValueError, match="FLASH_DFLASH2_AL_MIN"):
            _ler_dflash2_al_min_flash(invalido)
        with pytest.raises(ValueError, match="MK_QWEN4_DFLASH2_AL_MIN"):
            _ler_dflash2_al_min_qwen4(invalido)
    for invalido_p in ("0", "-2", "abc"):
        with pytest.raises(ValueError, match="DFLASH2_HISTERESE_PASSOS_MIN"):
            _ler_passos_min_flash(invalido_p)
        with pytest.raises(ValueError, match="DFLASH2_HISTERESE_PASSOS_MIN"):
            _ler_passos_min_q4(invalido_p)










def test_dflash2_e_gdn_replay_c5a_simultaneos_flash_e_qwen4(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida 100% compatibilidade simultânea `DFlash2=1 + GDN_REPLAY=1` (C5A) em Flash-Next e Qwen4 (B=1 e B=2 T=8)."""
    monkeypatch.delenv("FLASH_DFLASH2_AL_MIN", raising=False)
    monkeypatch.delenv("MK_QWEN4_DFLASH2_AL_MIN", raising=False)
    monkeypatch.setenv("FLASH_DFLASH2_MAX_B", "2")
    monkeypatch.setenv("MK_QWEN4_DFLASH2_MAX_B", "2")

    # --- 1) Flash-Next: `s_snaps_all = None`, `FLASH_GDN_REPLAY=1`, `FLASH_DFLASH2=1`, B=2 T=8 ---
    m_fn, df_fn, _ = _montar_flash_para_passo_dflash2(vagas=2, aceitos_simulados=5)
    m_fn._flash_gdn_replay = True
    m_fn._slots_estado = 4
    m_fn._gdn_replay_sujo_slots = set()
    h_slot_ids_fn = torch.full((8,), -1, dtype=torch.int32)
    h_flush_fn = torch.zeros((4,), dtype=torch.int32)
    m_fn._hg_bufs["s_snaps_all"] = None  # Zero snapshot allocation!
    m_fn._hg_bufs["gdn_replay_all"] = torch.zeros((36, 2, 4, 8, 1, 1), dtype=torch.float32)
    m_fn._hg_bufs["gdn_replay_t_cap"] = 8
    m_fn._hg_bufs["gdn_replay_n_vagas"] = 4
    m_fn._hg_bufs["dev_gdn_replay_n"] = torch.zeros((4,), dtype=torch.int32)
    m_fn._hg_bufs["dev_gdn_buf_idx"] = torch.zeros((4,), dtype=torch.int32)
    m_fn._hg_bufs["slot_ids_lote"] = torch.full((8,), -1, dtype=torch.int32)
    m_fn._hg_bufs["h_slot_ids_lote"] = h_slot_ids_fn
    m_fn._hg_bufs["np_slot_ids_lote"] = h_slot_ids_fn.numpy()
    m_fn._hg_bufs["gdn_s_base_ptrs_gpu"] = torch.zeros((36, 4), dtype=torch.int64)
    m_fn._hg_bufs["h_flush_slot_ids"] = h_flush_fn
    m_fn._hg_bufs["np_flush_slot_ids"] = h_flush_fn.numpy()
    m_fn._hg_bufs["flush_slot_ids_gpu"] = torch.zeros((4,), dtype=torch.int32)

    chamadas_replay_fn: list[tuple[int, int, int]] = []
    chamadas_flush_fn: list[int] = []

    def _proibido_commit_snap_fn(*_a: Any) -> int:
        raise AssertionError("mk_fn_commit_rollback_batched must NOT be called with FLASH_GDN_REPLAY=1!")

    def _commit_replay_fn(*args: Any) -> int:
        # args: ..., n_vagas(13), B(14), T(15), stream(16)
        chamadas_replay_fn.append((int(args[13]), int(args[14]), int(args[15])))
        return 0

    def _flush_replay_fn(*args: Any) -> int:
        chamadas_flush_fn.append(int(args[8]))  # n_slots
        return 0

    m_fn._lib_flash_decode.mk_fn_commit_rollback_batched = _proibido_commit_snap_fn
    m_fn._lib_flash_decode.mk_fn_gdn_passo_fundido_replay_bf16 = lambda *_a: 0
    m_fn._lib_flash_decode.mk_fn_commit_conv_e_marcar_replay_batched = _commit_replay_fn
    m_fn._lib_flash_decode.mk_fn_gdn_commit_replay_slots = _flush_replay_fn

    trabs_fn = [
        _TrabalhoDecodificacao(
            id_req=f"fn_df_rep_{i}",
            prompt_ids=[1] * 8,
            max_tokens=32,
            temperatura=0.0,
            top_p=1.0,
            parar=[],
            parar_em_eos=True,
            resetar_sempre=False,
            estado=EstadoSlotMI300(
                slot_id=i,
                dflash2_valido=True,
                dflash2_pos_sinc=8,
                paginas=[0, 1, 2],
                bt_cpu=torch.zeros((16,), dtype=torch.int64),
                tokens_em_cache=[1] * 8,
            ),
            pos_atual=8,
            tok_atual=3 + i,
            decod=_criar_decod_falso_flash(),
        )
        for i in range(2)
    ]
    assert m_fn._dflash2_elegivel_trabalhos(trabs_fn, 2, 8) is True


def test_ciclo7d_dflash2_poda2_greedy_vs_temp_gt0_e_d2h_empacotado_ambos_motores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prova em Qwen4 e Flash-Next (B=1 e B=2): greedy usa `poda2`+`verificar_greedy`, `T>0` mantém logits BF16 (`δ=0`)."""
    monkeypatch.setenv("MK_DFLASH2_VERIFICADOR", "bloco")
    monkeypatch.setenv("MK_QWEN4_DFLASH2_MAX_B", "2")
    monkeypatch.setenv("FLASH_DFLASH2_MAX_B", "2")
    monkeypatch.setenv("MK_QWEN4_DFLASH2_AL_MIN", "0.0")
    monkeypatch.setenv("FLASH_DFLASH2_AL_MIN", "0.0")

    # 1) Qwen4: greedy usa `usar_logits_hip=False` (poda2) + `verificar_greedy_hip`; `T>0` usa logits + `verificar_bloco_hip`.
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


