#!/usr/bin/env python3
"""Benchmark de paridade numérica e latência HIP Graph na MI300X para `MotorRascunhoDFlash2HIP`.

Responsabilidades:
- Provar paridade numérica exata (`max_abs_diff`, `max_ulp_bf16`, `100%` identidade de tokens propostos
  e paridade de `q_probs`) entre `MotorRascunhoDFlash2HIP` (modo eager **e** HIP Graph) e a referência
  PyTorch `ModeloRascunhoDFlash2` para:
  - `Qwen4` (`T=4` e `T=8`, `B=1, 2, 4, 8`, `greedy` e `temp=0.7`, com modo de captura `mixed_a` em
    `[20, 24, 28, 32, 36]`);
  - `Flash-Next` (`T=8`, `B=1, 2, 4, 8`, `greedy` e `temp=0.7`, com modo de captura `hc_mean` em
    `[5, 15, 25, 35, 45]`);
  - Incluindo caso com atualização incremental de contexto KV cruzando a fronteira circular `W=2048`.
- Medir a latência real em silício (`ms/passo` de draft completo: `ctx_kv + 5L + lm_head + topk16 + seletor`)
  em `B = 1, 2, 3, 4, 5, 6, 7, 8` para `T = 4` e `T = 8`, comparando eager vs HIP Graph com eventos CUDA/HIP.
- Em modo `--somente-plano-cpu`, audita checkpoints, `dflash2_mi300.so` (ABI v2) e matriz de execução
  100% em CPU sem tocar na GPU.

@package megakernel.scripts
@llmdoc Harness autocontido de validação em silício MI300X para `MotorRascunhoDFlash2HIP` (100% pt-BR,
        zero ATOM/aiter/SHA gate). Execute na GPU somente quando `em_curso == 0`, preferencialmente via
        `scripts/gpu.sh`. Em CPU, use `--somente-plano-cpu`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

RAIZ_REPO = Path(__file__).resolve().parents[1]
if str(RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO))

import torch
from torch import Tensor
from torch.nn import functional as F

from redline.engine.dflash2_draft import (
    CAMINHOS_CHECKPOINTS_DFLASH2_MI300,
    CarregadorDFlash2,
    ConfigDFlash2,
    ModeloRascunhoDFlash2,
    MotorRascunhoDFlash2HIP,
    carregar_biblioteca_dflash2_hip,
)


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


@dataclass(frozen=True)
class MetricaLatenciaHIP:
    """Latência medida em silício (`ms/passo`) para um par `(modelo, B, T)` em eager vs HIP Graph."""

    modelo: str
    B: int
    T: int
    ms_eager_mediana: float
    ms_eager_p95: float
    ms_grafo_mediana: float
    ms_grafo_p95: float
    ms_grafo_min: float
    speedup_grafo: float
    tokens_rascunho_por_s_grafo: float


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
    if not motor_hip.tem_grafo_capturado(B, T):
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
    assert res_grafo.usou_grafo, f"Esperava replay de HIP Graph para ({B}, {T})."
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


def _medir_latencia_par(
    nome_modelo: str,
    motor_hip: MotorRascunhoDFlash2HIP,
    *,
    B: int,
    T: int,
    n_ctx_preenchido: int = 512,
    n_incremental: int = 3,
    warmup: int = 20,
    iteracoes: int = 100,
) -> MetricaLatenciaHIP:
    """Mede latência (`ms/passo` completo: `ctx_kv + 5L + lm_head + topk16 + seletor`) em eager vs HIP Graph."""
    disp = motor_hip.dispositivo
    buf = motor_hip.obter_buffers_grafo(B, T)

    with torch.inference_mode(False), torch.no_grad():
        buf.pos_ctx_dev.fill_(n_ctx_preenchido)
        buf.n_acc_dev.fill_(n_incremental)
        buf.pos_bloco_dev.fill_(n_ctx_preenchido + n_incremental)
        buf.slot_ids_dev.copy_(torch.arange(B, dtype=torch.int32, device=disp))
        buf.ids_ancora_dev.fill_(42)
        buf.temps_dev.fill_(0.7)
        buf.greedy_mask_dev.zero_()
        buf.uniforms_dev.fill_(0.37)

    if not motor_hip.tem_grafo_capturado(B, T):
        motor_hip.capturar_grafo(B, T)

    def _rodar_medicao(usar_grafo: bool) -> list[float]:
        for _ in range(warmup):
            motor_hip.executar_passo_rascunho_hip(B, T, usar_grafo=usar_grafo, copiar_entradas=False)
        torch.cuda.synchronize(disp)
        tempos_ms: list[float] = []
        ev_ini = torch.cuda.Event(enable_timing=True)
        ev_fim = torch.cuda.Event(enable_timing=True)
        for _ in range(iteracoes):
            ev_ini.record()
            motor_hip.executar_passo_rascunho_hip(B, T, usar_grafo=usar_grafo, copiar_entradas=False)
            ev_fim.record()
            ev_fim.synchronize()
            tempos_ms.append(float(ev_ini.elapsed_time(ev_fim)))
        return tempos_ms

    ms_eager = _rodar_medicao(usar_grafo=False)
    ms_grafo = _rodar_medicao(usar_grafo=True)

    def _p95(vals: list[float]) -> float:
        s = sorted(vals)
        idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
        return float(s[idx])

    med_e = float(statistics.median(ms_eager))
    med_g = float(statistics.median(ms_grafo))
    min_g = float(min(ms_grafo))
    toks_s = (float(B * (T - 1)) / (med_g * 1e-3)) if med_g > 0.0 else 0.0

    return MetricaLatenciaHIP(
        modelo=nome_modelo,
        B=B,
        T=T,
        ms_eager_mediana=med_e,
        ms_eager_p95=_p95(ms_eager),
        ms_grafo_mediana=med_g,
        ms_grafo_p95=_p95(ms_grafo),
        ms_grafo_min=min_g,
        speedup_grafo=(med_e / med_g) if med_g > 0.0 else 0.0,
        tokens_rascunho_por_s_grafo=toks_s,
    )


def _auditar_somente_plano_cpu(
    modelos: Sequence[tuple[str, Path, bool]],
    buckets_lat: Sequence[int],
    blocos_lat: Sequence[int],
    caminho_so: Path | None,
) -> dict[str, Any]:
    """Audita checkpoints e biblioteca `dflash2_mi300.so` ABI v2 em CPU sem tocar na GPU."""
    plano_modelos: list[dict[str, Any]] = []
    for nome, pasta, eh_qwen4 in modelos:
        item: dict[str, Any] = {"modelo": nome, "pasta": str(pasta), "eh_qwen4": eh_qwen4}
        if pasta.is_dir():
            aud = CarregadorDFlash2.inspecionar_cabecalho(pasta)
            cfg: ConfigDFlash2 = aud["config"]
            item.update(
                {
                    "disponivel": True,
                    "total_tensores": aud["total_tensores"],
                    "total_parametros": aud["total_parametros"],
                    "dtypes": aud["dtypes"],
                    "is_causal": cfg.is_causal,
                    "modo_tap_padrao": cfg.modo_tap_padrao,
                    "camadas_captura_efetivas": list(cfg.camadas_captura_efetivas(eh_qwen4)),
                    "blocos_adaptativos": {str(b): cfg.tamanho_bloco_adaptativo(b) for b in buckets_lat},
                }
            )
        else:
            item["disponivel"] = False
        plano_modelos.append(item)

    so_info: dict[str, Any] = {"carregada": False}
    try:
        lib, caminho_res = carregar_biblioteca_dflash2_hip(caminho_so=caminho_so)
        so_info = {
            "carregada": True,
            "caminho": str(caminho_res) if caminho_res is not None else None,
            "abi_versao": int(lib.mk_dflash2_abi_versao()),
        }
    except Exception as exc:
        so_info["erro"] = str(exc)

    return {
        "modo": "somente_plano_cpu",
        "biblioteca_hip": so_info,
        "modelos": plano_modelos,
        "matriz_paridade": {
            "qwen4": {"blocos": [4, 8], "buckets": [1, 2, 4, 8], "temperaturas": [0.0, 0.7]},
            "flash_next": {"blocos": [8], "buckets": [1, 2, 4, 8], "temperaturas": [0.0, 0.7]},
        },
        "matriz_latencia": {"buckets": list(buckets_lat), "blocos": list(blocos_lat)},
    }


def _construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Validação de paridade numérica e benchmark de latência HIP Graph para DFlash2 na MI300X."
    )
    p.add_argument(
        "--modelos",
        default="qwen4,flash_next",
        help="Modelos a avaliar separados por vírgula: qwen4, flash_next.",
    )
    p.add_argument(
        "--ckpt-qwen4",
        default=str(CAMINHOS_CHECKPOINTS_DFLASH2_MI300["qwen4_radixark"]),
        help="Pasta do checkpoint DFlash2 para Qwen4.",
    )
    p.add_argument(
        "--ckpt-flash-next",
        default=str(CAMINHOS_CHECKPOINTS_DFLASH2_MI300["flash_next_incoai"]),
        help="Pasta do checkpoint DFlash2 para Flash-Next.",
    )
    p.add_argument("--so", default=None, help="Caminho explícito de dflash2_mi300.so (opcional).")
    p.add_argument("--buckets", default="1,2,3,4,5,6,7,8", help="Buckets B para benchmark de latência.")
    p.add_argument("--blocos", default="4,8", help="Larguras de bloco T para benchmark de latência.")
    p.add_argument("--warmup-bench", type=int, default=20, help="Passos de warmup antes da medição.")
    p.add_argument("--iteracoes-bench", type=int, default=100, help="Iterações medidas por par (B, T).")
    p.add_argument("--somente-plano-cpu", action="store_true", help="Audita checkpoints e ABI v2 em CPU sem usar GPU.")
    p.add_argument("--saida-json", default=None, help="Caminho opcional para gravar relatório JSON.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _construir_parser().parse_args(argv)
    nomes_modelos = [m.strip().lower() for m in args.modelos.split(",") if m.strip()]
    buckets_lat = [int(x) for x in args.buckets.split(",") if x.strip()]
    blocos_lat = [int(x) for x in args.blocos.split(",") if x.strip()]
    caminho_so = Path(args.so) if args.so else None

    mapa_modelos: dict[str, tuple[str, Path, bool]] = {
        "qwen4": ("qwen4", Path(args.ckpt_qwen4), True),
        "flash_next": ("flash_next", Path(args.ckpt_flash_next), False),
    }
    selecionados: list[tuple[str, Path, bool]] = []
    for nm in nomes_modelos:
        if nm not in mapa_modelos:
            raise ValueError(f"Modelo desconhecido em --modelos: {nm!r}. Use qwen4 ou flash_next.")
        selecionados.append(mapa_modelos[nm])

    if args.somente_plano_cpu:
        relatorio = _auditar_somente_plano_cpu(selecionados, buckets_lat, blocos_lat, caminho_so)
        if args.saida_json:
            Path(args.saida_json).write_text(json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(relatorio, indent=2, ensure_ascii=False))
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("GPU ROCm/CUDA não disponível. Use --somente-plano-cpu para auditoria em CPU.")

    disp = torch.device("cuda:0")
    relatorio_paridade: list[dict[str, Any]] = []
    relatorio_latencia: list[dict[str, Any]] = []
    falhas_paridade: list[str] = []

    for nome, pasta, eh_qwen4 in selecionados:
        print(f"\n=== [{nome}] Carregando checkpoint {pasta} ===")
        modelo_ref = CarregadorDFlash2.carregar_modelo(pasta, dispositivo=disp, dtype=torch.bfloat16)
        cfg = modelo_ref.config

        # Tabelas sintéticas BF16 determinísticas representando embed_tokens e lm_head compartilhados.
        gen_tab = torch.Generator(device=disp)
        gen_tab.manual_seed(4040 if eh_qwen4 else 5050)
        peso_embed = (torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen_tab, device=disp, dtype=torch.bfloat16) * 0.05).contiguous()
        peso_lm_head = (torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen_tab, device=disp, dtype=torch.bfloat16) * 0.05).contiguous()

        motor_hip = MotorRascunhoDFlash2HIP.de_modelo_referencia(
            modelo_ref,
            max_vagas=max(8, max(buckets_lat)),
            dispositivo=disp,
            caminho_so=caminho_so,
            peso_embed_tokens=peso_embed,
            peso_lm_head=peso_lm_head,
        )

        # Matriz de paridade solicitada: Qwen4 (T=4,8; B=1,2,4,8; greedy,0.7), Flash-Next (T=8; B=1,2,4,8; greedy,0.7).
        blocos_par = (4, 8) if eh_qwen4 else (8,)
        buckets_par = (1, 2, 4, 8)
        temps_par = (0.0, 0.7)

        for t_par in blocos_par:
            for b_par in buckets_par:
                for temp_par in temps_par:
                    # Em B=2, T=8 exercita também wrap circular SWA-2048 (`pos_inicial=2035` -> cruza 2048!).
                    pos_ini = 2035 if (b_par == 2 and t_par == 8 and temp_par == 0.0) else 0
                    met = _validar_paridade_caso(
                        nome,
                        modelo_ref,
                        motor_hip,
                        peso_embed,
                        peso_lm_head,
                        B=b_par,
                        T=t_par,
                        temperatura=temp_par,
                        pos_inicial_ctx=pos_ini,
                    )
                    relatorio_paridade.append(asdict(met))
                    ok_caso = (
                        met.tokens_identicos_eager_vs_ref
                        and met.tokens_identicos_grafo_vs_ref
                        and met.tokens_identicos_grafo_vs_eager
                        and met.q_probs_identicos_grafo_vs_eager
                        and met.erro_topk_eager == 0
                        and met.erro_topk_grafo == 0
                    )
                    status_str = "OK" if ok_caso else "FALHA"
                    print(
                        f"  [PARIDADE {status_str}] {nome} B={b_par} T={t_par} temp={temp_par:.1f} pos0={pos_ini} | "
                        f"oculto_diff={met.oculto_max_abs_diff:.4e} (ulp={met.oculto_max_ulp_bf16}) "
                        f"q_diff={met.q_probs_max_abs_diff_grafo:.4e} "
                        f"toks_eq=(e:{met.tokens_identicos_eager_vs_ref},g:{met.tokens_identicos_grafo_vs_ref})"
                    )
                    if not ok_caso:
                        falhas_paridade.append(f"{nome} B={b_par} T={t_par} temp={temp_par}")

        # Benchmark de latência real em silício: B=1..8 para T=4 e T=8.
        motor_hip.preaquecer_grafos(buckets=buckets_lat, blocos=blocos_lat)
        print(f"  --- Latência em silício ({nome}, draft completo ctx_kv+5L+lm_head+topk16+seletor) ---")
        for t_lat in blocos_lat:
            for b_lat in buckets_lat:
                ml = _medir_latencia_par(
                    nome,
                    motor_hip,
                    B=b_lat,
                    T=t_lat,
                    warmup=args.warmup_bench,
                    iteracoes=args.iteracoes_bench,
                )
                relatorio_latencia.append(asdict(ml))
                print(
                    f"  [LATENCIA] {nome} B={b_lat} T={t_lat} | "
                    f"eager={ml.ms_eager_mediana:.3f}ms (p95={ml.ms_eager_p95:.3f}ms) | "
                    f"hip_graph={ml.ms_grafo_mediana:.3f}ms (min={ml.ms_grafo_min:.3f}ms, p95={ml.ms_grafo_p95:.3f}ms) | "
                    f"speedup={ml.speedup_grafo:.2f}x | {ml.tokens_rascunho_por_s_grafo:.0f} draft_tok/s"
                )

        del motor_hip, modelo_ref, peso_embed, peso_lm_head
        torch.cuda.empty_cache()

    relatorio_final = {
        "modo": "silicio_mi300x",
        "paridade": relatorio_paridade,
        "latencia": relatorio_latencia,
        "falhas_paridade": falhas_paridade,
        "paridade_total_ok": len(falhas_paridade) == 0,
    }
    if args.saida_json:
        Path(args.saida_json).write_text(json.dumps(relatorio_final, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0 if not falhas_paridade else 1


if __name__ == "__main__":
    raise SystemExit(main())
