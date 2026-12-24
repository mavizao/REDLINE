"""Forma dos limites que cada placa declara no seu próprio arquivo. Aqui não há valor, só nome e significado.

@package redline.engine.placas.esquema
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limites:
    """Limites e formato FP8 de uma placa. Todo campo é obrigatório: placa nova não herda valor de outra."""

    arquitetura: str
    vram_gb: int
    sclk_nominal_mhz: int
    filas_hardware: int                # `GPU_MAX_HW_QUEUES` do worker
    ambiente_rocr: tuple[tuple[str, str], ...]  # variáveis do ROCr que o lançamento do worker fixa, sem opção
    reservar_contadores: bool          # o worker reserva os contadores da placa na partida
    folga_fora_torch_mib: int          # HBM que o teto do PyTorch deixa para o ROCm depois da carga; 0 = sem teto
    precisao_fp8: str
    fator_escala_fp8: float            # multiplica `weight_scale_inv` do checkpoint E4M3FN
    apagar_zero_negativo_fp8: bool     # troca o byte 0x80 por 0x00 na carga dos especialistas
    qwen4_teto_paginas_qsa: int        # páginas de 16 tokens do pool QSA
    flash_teto_paginas_qsa: int
    blocos_fase1_poda2: int            # grupos da Fase 1 da cabeça podada
    qwen4_moe_sn16_max_l: int          # MoE `sn16_sk8` com `down_scatter` F32 até este L
    qwen4_gdn_fundir_min_b: int        # GDN com norma e gate fundidos a partir deste lote
    qwen4_poda2_max_l: int             # cabeça podada gulosa até este L
    qwen4_poda2_topk_max_l: int        # cabeça podada com Top-K até este L
    flash_moe_f32_lote_max_l: int      # MoE F32 em lote até este L
    flash_poda2_topk_max_l: int
    qsa_splitkv_prefill_max_l: int     # atenção esparsa Split-KV no prefill até este L
    qwen4_passo_decode_inicial_ms: float   # primeira estimativa do passo, na preempção do prefill
    flash_passo_decode_inicial_ms: float
