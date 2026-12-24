"""Tudo que é específico da MI350X no motor em Python: símbolos nativos, formato FP8, limites, rota do MoE no prefill e tabela PLE.

Este arquivo vale só para a `gfx950`. Nenhum valor daqui é lido pela outra placa. O esquema dos limites está em
`redline.engine.placas.esquema`.

Responsabilidades:
- Declarar os limites de hardware, precisão FP8 E4M3FN e ambiente ROCr da MI350X (`gfx950`).
- Registrar as assinaturas `ctypes` e versões de ABI de todas as bibliotecas `.so` nativas da placa.
- Implementar os despachantes Python da rota do MoE no prefill e o registrador `PleFlash` em RAM do host.

@package redline.engine.placas.gfx950
@llmdoc Catálogo de símbolos `ctypes`, limites físicos e rotinas auxiliares exclusivas da placa CDNA4 MI350X (`gfx950`).
"""

from __future__ import annotations

import ctypes
import time
from typing import Any

from redline.engine.placas.esquema import Limites

u64, u32, i32, i64 = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int64
vp, f32 = ctypes.c_void_p, ctypes.c_float
p_i32, p_u64 = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64)

ALVO = "gfx950"

LIMITES = Limites(
    arquitetura="CDNA4 MI350X",
    vram_gb=288,
    sclk_nominal_mhz=2200,
    # Com 8, duas filas do grafo podem cair no mesmo pipe (`fila % 4`) e o passo do Mistral 5 fica mais lento.
    filas_hardware=4,
    # Quando falta HBM, o ROCr suspende e retoma as filas para recolher scratch. Nesta placa o driver 7.2.3 perde o
    # `ACCUM_OFFSET` do despacho interrompido, e as ondas seguintes corrompem registradores: NaN ou acesso inválido.
    ambiente_rocr=(("HSA_ENABLE_SCRATCH_ASYNC_RECLAIM", "0"),),
    reservar_contadores=True,
    # Grafos HIP e hipBLASLt alocam por fora do PyTorch e cresceram até 800 MiB depois da carga (Mistral 5); 2 GiB dão sobra.
    folga_fora_torch_mib=2048,
    precisao_fp8="FP8 E4M3FN",
    # O silício lê E4M3FN: os bytes do checkpoint entram sem conversão.
    fator_escala_fp8=1.0,
    apagar_zero_negativo_fp8=False,
    qwen4_teto_paginas_qsa=524288,
    flash_teto_paginas_qsa=262144,
    blocos_fase1_poda2=256,
    qwen4_moe_sn16_max_l=32,
    qwen4_gdn_fundir_min_b=8,
    qwen4_poda2_max_l=32,
    qwen4_poda2_topk_max_l=16,
    flash_moe_f32_lote_max_l=8,
    flash_poda2_topk_max_l=8,
    qsa_splitkv_prefill_max_l=256,
    qwen4_passo_decode_inicial_ms=5.0,
    flash_passo_decode_inicial_ms=18.0,
)

# Símbolo que devolve a versão da ABI e a versão exigida; `mistral5.so` não exporta versão.
ABI: dict[str, tuple[str, int]] = {
    "prefill": ("mk_prefill_aux_abi_versao", 8),
    "qwen4_decode": ("mk_q4_decode_abi_versao", 18),
    "flash_decode": ("mk_fn_decode_abi_versao", 9),
    "speculative_tree": ("mk_spec_abi_versao", 1),
    "dflash2_draft": ("mk_dflash2_abi_versao", 7),
}

# Nome no motor -> nome exportado, só onde os dois diferem nesta placa.
NOMES_EXPORTADOS: dict[str, str] = {}

SIMBOLOS: dict[str, dict[str, tuple[Any, list[Any]]]] = {
    "prefill": {
        "mk_hc_norm_bf16": (i32, [u64] * 3 + [i32, vp]),
        "mk_hc_mix_bf16": (i32, [u64] * 3 + [i32, vp]),
        "mk_hc_injetar_inplace_bf16": (i32, [u64] * 3 + [i32, vp]),
        "mk_hc_silu_div4_inplace_bf16": (i32, [u64, u64, vp]),
        "mk_ple_hash_gather_dequant_bf16": (i32, [u64] * 7 + [i32, vp]),
        "mk_moe_quant_a_1x128_fp8": (i32, [u64] * 3 + [i32, i32, vp]),
        "mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto": (i32, [u64] * 11 + [i32, vp]),
        "mk_moe_grouped_down_scatter_fp8_mfma": (i32, [u64] * 11 + [i32, vp]),
        "mk_gdn_wy_interchunk_bf16_mfma": (i32, [u64] * 8 + [i32] * 4 + [vp]),
        "mk_gdn_conv1d_silu_bf16": (i32, [u64] * 5 + [i32, vp]),
        "mk_gdn_gate_rmsnorm_bf16": (i32, [u64] * 4 + [i32, vp]),
        "mk_gdn_preparar_chunks_bf16": (i32, [u64] * 9 + [i32] * 3 + [vp]),
        "mk_gdn_wy_prep_inv_attn_bf16": (i32, [u64] * 8 + [i32, i32, vp]),
        "mk_gdn_escalar_wy_bf16": (i32, [u64] * 9 + [i32, i32, vp]),
        "mk_hc_norm_bf16_q4": (i32, [u64] * 3 + [i32, vp]),
        "mk_hc_mix_bf16_q4": (i32, [u64] * 3 + [i32, vp]),
        "mk_hc_injetar_inplace_bf16_q4": (i32, [u64] * 3 + [i32, vp]),
        "mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto_q4": (i32, [u64] * 11 + [i32, vp]),
        "mk_moe_grouped_down_scatter_fp8_mfma_q4": (i32, [u64] * 11 + [i32, vp]),
        "mk_gdn_conv1d_silu_bf16_q4": (i32, [u64] * 5 + [i32, vp]),
        "mk_gdn_preparar_chunks_bf16_q4": (i32, [u64] * 9 + [i32] * 3 + [vp]),
        "mk_gdn_gate_rmsnorm_bf16_q4": (i32, [u64] * 4 + [i32, vp]),
        "mk_ple_hash_gather_dequant_bf16_q4": (i32, [u64] * 7 + [i32, vp]),
        "mk_qsa_atencao_esparsa_prefill_bf16": (i32, [u64] * 6 + [i32] * 5 + [i64, vp]),
        "mk_qsa_indexer_radix_top512": (i32, [u64] * 4 + [u32] * 4 + [vp]),
        "mk_qsa_prefill_norm_rope_scatter_bf16": (i32, [u64] * 13 + [i32] * 3 + [i64, vp]),
        "mk_qsa_prefill_attn_gate_bf16": (i32, [u64] * 3 + [i32] * 4 + [vp]),
        "mk_moe_prefill_shared_silu_mul_bf16": (i32, [u64, u64] + [i32] * 3 + [vp]),
        "mk_moe_prefill_shared_gate_accum_bf16": (i32, [u64] * 4 + [i32] * 5 + [vp]),
        "mk_lookup_criar": (vp, []),
        "mk_lookup_destruir": (None, [vp]),
        "mk_lookup_limpar": (None, [vp]),
        "mk_lookup_adicionar_lote": (None, [vp, p_i32, i32]),
        "mk_lookup_consultar": (i32, [vp] + [i32] * 4 + [i64, p_i32, p_i32]),
        "mk_moe_prefill_topk_hist_fatias_bf16": (i32, [u64] * 4 + [i32] * 3 + [vp]),
        "mk_moe_prefill_ordenar_tarefas": (i32, [u64] * 10 + [i32, i32, vp]),
        "mk_qsa_atencao_esparsa_prefill_splitkv_bf16": (i32, [u64] * 8 + [i32] * 5 + [i64, vp]),
        "mk_lookup_truncar_se_prefixo": (i32, [vp, p_i32, i32]),
        "mk_lookup_clonar_ate": (i32, [vp, vp, p_i32, i32]),
        "mk_qsa_prefill_pool_comp_cauda_bf16": (i32, [u64] * 7 + [i32] * 9 + [i64, vp]),
        "mk_hc_injetar_norm_bf16": (i32, [u64] * 5 + [i32, vp]),
        "mk_hc_injetar_norm_bf16_q4": (i32, [u64] * 5 + [i32, vp]),
    },
    "qwen4_decode": {
        "mk_q4_hc_norm_down_silu_bf16": (i32, [u64] * 6 + [i32, vp]),
        "mk_q4_hc_up_mix_inject_bf16": (i32, [u64] * 7 + [i32, vp]),
        "mk_q4_draft_somar_h_e_bf16": (i32, [u64] * 3 + [i32, vp]),
        "mk_q4_qsa_indexer_paginado_top512": (i32, [u64] * 6 + [i32] * 3 + [vp]),
        "mk_q4_qsa_atencao_decode_splitkv_bf16": (i32, [u64] * 10 + [i32] * 3 + [vp]),
        "mk_q4_moe_rotear_silu_quant_a": (i32, [u64] * 12 + [i32] * 3 + [vp]),
        "mk_q4_moe_shared_sigmoid_mul_f32": (i32, [u64] * 3 + [i32, i32, vp]),
        "mk_q4_moe_decode_gate_up_indireto_fp8": (i32, [u64] * 11 + [i32, vp]),
        "mk_q4_moe_decode_gate_up_splitn8_indireto_fp8": (i32, [u64] * 12 + [i32, i32, vp]),
        "mk_q4_moe_decode_down_scatter_fp8": (i32, [u64] * 12 + [i32, i32, vp]),
        "mk_q4_moe_decode_down_scatter_rotas_fp8": (i32, [u64] * 10 + [i32, vp]),
        "mk_q4_moe_decode_down_scatter_rotas_f32_fp8": (i32, [u64] * 9 + [i32, vp]),
        "mk_q4_moe_shared_down_reduce_hc_injetar_bf16": (i32, [u64] * 7 + [i32, i32, vp]),
        "mk_q4_out_proj_hc_injetar_bf16": (i32, [u64] * 4 + [i32, vp]),
        "mk_q4_gemm_skinny_bf16": (i32, [u64] * 3 + [i32] * 3 + [vp]),
        "mk_q4_lm_head_poda2_argmax_bf16": (i32, [u64] * 11 + [i32, i32, vp]),
        "mk_q4_ple_hash_gather_batched_bf16": (i32, [u64] * 7 + [i32, i32, vp]),
        "mk_q4_ple_decode_batched_bf16": (i32, [u64] * 10 + [i32, i32, vp]),
        "mk_q4_selecionar_raiz_draft_batched": (i32, [u64] * 5 + [i32, i32, vp]),
        "mk_q4_embed_broadcast_hc_bf16": (i32, [u64] * 3 + [i32, i32, vp]),
        "mk_q4_verificar_greedy_preparar_draft_b1": (i32, [u64] * 7 + [vp]),
        "mk_q4_empacotar_saida_megagrafo_b1": (i32, [u64] * 6 + [vp]),
        "mk_q4_espalhar_estados_lote_bf16": (i32, [u64] * 8 + [i32] * 3 + [vp]),
        "mk_q4_verificar_greedy_preparar_draft_batched": (i32, [u64] * 9 + [i32, i32, vp]),
        "mk_q4_empacotar_saida_megagrafo_batched": (i32, [u64] * 6 + [i32, i32, vp]),
        "mk_q4_lm_head_logits_lote_bf16": (i32, [u64] * 4 + [i32, i32, vp]),
        "mk_q4_amostrar_leviathan_preparar_draft_lote": (i32, [u64] * 14 + [i32] * 3 + [vp]),
        "mk_q4_gdn_passo_fundido_replay_bf16": (i32, [u64] * 12 + [i32] * 5 + [vp]),
        "mk_q4_gdn_commit_replay_slots": (i32, [u64] * 5 + [i32] * 4 + [vp]),
        "mk_q4_commit_conv_e_marcar_replay_batched": (i32, [u64] * 8 + [i32] * 6 + [vp]),
        "mk_q4_gemm_skinny_duplo_bf16": (i32, [u64] * 5 + [i32] * 4 + [vp]),
        "mk_q4_draft_prologo_norm_bf16": (i32, [u64, i32] + [u64] * 6 + [i32, i32, vp]),
        "mk_q4_aplicar_presence_penalty_lote_bf16": (i32, [u64] * 4 + [i32, u64, u64] + [i32] * 4 + [vp]),
        "mk_q4_marcar_presenca_aceitos_lote": (i32, [u64] * 4 + [i32] * 5 + [vp]),
        "mk_q4_lm_head_poda2_topk_logits_bf16": (i32, [u64] * 17 + [i32] * 3 + [u64] + [i32] * 4 + [vp]),
        "mk_q4_qsa_norm_rope_scatter_pool_cauda_bf16": (i32, [u64] * 17 + [i32] * 3 + [u64, i32, vp]),
        "mk_q4_qsa_batched_cauda_bf16": (i32, [u64] * 22 + [i32] * 8 + [u64, i32, vp]),
    },
    "flash_decode": {
        "mk_fn_embed_hc_expand_bf16": (i32, [vp] * 3 + [i32, vp]),
        "mk_fn_hc_norm_down_silu_bf16": (i32, [vp] * 6 + [i32, vp]),
        "mk_fn_hc_up_mix_inject_bf16": (i32, [vp] * 7 + [i32, vp]),
        "mk_fn_draft_somar_h_e_bf16": (i32, [vp] * 3 + [i32, vp]),
        "mk_fn_ple_hash_gather_batched_bf16": (i32, [vp] * 7 + [i32, i32, vp]),
        "mk_fn_ple_decode_batched_bf16": (i32, [vp] * 10 + [i32] * 3 + [vp]),
        "mk_fn_moe_rotear_silu_quant_a": (i32, [vp] * 12 + [i32] * 3 + [vp]),
        "mk_fn_moe_decode_gate_up_indireto_fp8": (i32, [vp] * 11 + [i32, vp]),
        "mk_fn_moe_decode_gate_up_f32_lote_fp8": (i32, [vp] * 10 + [i32, vp]),
        "mk_fn_moe_decode_down_scatter_f32_lote_fp8": (i32, [vp] * 9 + [i32, vp]),
        "mk_fn_moe_decode_down_scatter_rotas_fp8": (i32, [vp] * 10 + [i32, vp]),
        "mk_fn_moe_shared_down_reduce_hc_injetar_bf16": (i32, [vp] * 7 + [i32, i32, vp]),
        "mk_fn_out_proj_hc_injetar_bf16": (i32, [vp] * 4 + [i32, vp]),
        "mk_fn_gemm_skinny_bf16": (i32, [vp] * 3 + [i32] * 3 + [vp]),
        "mk_fn_gemm_skinny_duplo_bf16": (i32, [vp] * 5 + [i32] * 4 + [vp]),
        "mk_fn_lm_head_poda2_argmax_bf16": (i32, [vp] * 11 + [i32, i32, vp]),
        "mk_fn_selecionar_raiz_draft_batched": (i32, [vp] * 5 + [i32, i32, vp]),
        "mk_fn_verificar_greedy_preparar_draft_b1": (i32, [vp] * 7 + [i32, vp]),
        "mk_fn_empacotar_saida_megagrafo_b1": (i32, [vp] * 6 + [i32, vp]),
        "mk_fn_verificar_greedy_preparar_draft_batched": (i32, [vp] * 7 + [i32, i32, vp]),
        "mk_fn_empacotar_saida_megagrafo_batched": (i32, [vp] * 6 + [i32, i32, vp]),
        "mk_fn_lm_head_logits_bf16": (i32, [vp] * 4 + [i32, i32, vp]),
        "mk_fn_amostrar_leviathan_preparar_draft_b1": (i32, [vp] * 12 + [i32, i32, vp]),
        "mk_fn_amostrar_leviathan_preparar_draft_lote": (i32, [vp] * 13 + [i32] * 3 + [vp]),
        "mk_fn_gdn_passo_fundido_replay_bf16": (i32, [vp] * 12 + [i32] * 5 + [vp]),
        "mk_fn_gdn_commit_replay_slots": (i32, [vp] * 5 + [i32] * 4 + [vp]),
        "mk_fn_commit_conv_e_marcar_replay_batched": (i32, [vp] * 8 + [i32] * 8 + [vp]),
        "mk_fn_draft_prologo_embed_norms_bf16": (i32, [vp] * 7 + [i32, vp]),
        "mk_fn_out_proj_hc_injetar_sk2_bf16": (i32, [vp] * 5 + [i32, vp]),
        "mk_fn_aplicar_presence_penalty_lote_bf16": (i32, [vp] * 6 + [i32] * 4 + [vp]),
        "mk_fn_marcar_presenca_aceitos_lote": (i32, [vp] * 4 + [i32] * 5 + [vp]),
        "mk_fn_lm_head_poda2_topk_logits_bf16": (i32, [vp] * 18 + [i32, i32, vp] + [i32] * 4 + [vp]),
        "mk_fn_qsa_batched_cauda_bf16": (i32, [vp] * 22 + [i32] * 8 + [vp, i32, vp]),
    },
    "speculative_tree": {
        "mk_gdn_passo_t8_bf16_q4": (i32, [u64] * 8 + [i32, vp]),
        "mk_lookup_compartilhado_criar": (vp, [u32]),
        "mk_lookup_compartilhado_destruir": (None, [vp]),
        "mk_lookup_compartilhado_limpar": (None, [vp]),
        "mk_lookup_compartilhado_adicionar_lote": (i32, [vp, p_i32, i32]),
        "mk_lookup_compartilhado_adicionar_lote_conversa": (i32, [vp, u64, p_i32, i32]),
        "mk_lookup_compartilhado_consultar_contexto_k": (i32, [vp, p_i32] + [i32] * 4 + [p_i32, p_i32]),
        "mk_lookup_compartilhado_estatisticas_anel": (i32, [vp] + [p_u64] * 4),
    },
    "dflash2_draft": {
        "mk_dflash2_extrair_hc_mean_bf16": (i32, [vp, vp] + [i32] * 5 + [vp]),
        "mk_dflash2_copiar_tap_bf16": (i32, [vp, vp] + [i32] * 4 + [vp]),
        "mk_dflash2_rmsnorm_bf16": (i32, [vp] * 3 + [i32, i32, f32, vp]),
        "mk_dflash2_conv_pre_bf16": (i32, [vp] * 4 + [i32] * 3 + [vp]),
        "mk_dflash2_conv_pos_add_rmsnorm_bf16": (i32, [vp] * 6 + [i32] * 3 + [f32, vp]),
        "mk_dflash2_kv_ctx_norm_rope_scatter_dev_bf16": (i32, [vp] * 7 + [i32] * 6 + [f32, f32, vp]),
        "mk_dflash2_qkv_norm_rope_dev_bf16": (i32, [vp] * 7 + [i32] * 5 + [f32, f32, vp]),
        "mk_dflash2_attn_swa_splitkv_dev_bf16": (i32, [vp] * 10 + [i32] * 9 + [f32, vp]),
        "mk_dflash2_seletor_walk_dev": (i32, [vp] * 11 + [i32] * 5 + [vp]),
        "mk_dflash2_preparar_entrada_bloco_dev": (i32, [vp] * 4 + [i32] * 5 + [f32, vp]),
        "mk_dflash2_gemm_skinny_bf16": (i32, [vp] * 3 + [i32] * 3 + [vp]),
        "mk_dflash2_gemm_gate_up_swiglu_bf16": (i32, [vp] * 3 + [i32] * 3 + [vp]),
        "mk_dflash2_lm_head_poda2_topk16_bf16": (i32, [vp] * 14 + [i32] * 6 + [f32, f32, vp]),
        "mk_dflash2_verificar_bloco_dev": (i32, [vp] * 22 + [i32] * 5 + [vp]),
        "mk_dflash2_verificar_greedy_dev": (i32, [vp] * 11 + [i32] * 3 + [vp]),
        "mk_dflash2_empacotar_d2h_dev": (i32, [vp] * 6 + [i32, i32, vp]),
    },
    "mistral5": {
        "mk_m5_embed_wide_init_bf16": (i32, [vp] * 3 + [i32, vp]),
        "mk_m5_wide_write_read_norm_bf16": (i32, [vp] * 5 + [f32] + [vp] * 6 + [f32, i32, vp]),
        "mk_m5_rmsnorm_bf16": (i32, [vp] * 4 + [f32, i32, i32, vp]),
        "mk_m5_clamped_relu2_bf16": (i32, [vp, vp, f32, i64, vp]),
        "mk_m5_moe_rotear_rapido_w256": (i32, [vp] * 4 + [f32, i32, vp]),
        "mk_m5_gemv_bf16_gate_down_nt": (i32, [vp] * 5),
        "mk_m5_moe_decode_w1_mxfp4_bf16": (i32, [vp] * 5 + [f32, i32, vp]),
        "mk_m5_moe_decode_w2_norm_mxfp4_bf16": (i32, [vp] * 8 + [f32, i32, vp]),
        "mk_m5_dsa_attn_splitkv_bf16": (i32, [vp] * 10 + [i32] * 6 + [vp]),
        "mk_m5_layernorm_bf16": (i32, [vp] * 4 + [f32, i32, i32, vp]),
        "mk_m5_gemv_bf16_nt": (i32, [vp] * 3 + [i32] * 3 + [f32, vp]),
        "mk_m5_poda2_construir_sombra_i8": (i32, [vp] * 4 + [i32, vp]),
        "mk_m5_gemm_bf16_mfma_m16_nt": (i32, [vp] * 3 + [i32] * 4 + [f32, vp]),
        "mk_m5_gemm_bf16_mfma_m16_sk_nt": (i32, [vp] * 4 + [i32] * 4 + [vp]),
        "mk_m5_mtp_combinar_eh_bf16": (i32, [vp] * 6 + [f32, i32, vp]),
        "mk_m5_mtp_chain_prep": (i32, [vp] * 8 + [i32] * 4 + [vp]),
        "mk_m5_mtp_batch_prep_pass0": (i32, [vp] * 10 + [i32] * 4 + [vp]),
        "mk_m5_mtp_batch_chain_prep": (i32, [vp] * 10 + [i32] * 6 + [vp]),
        "mk_m5_moe_grouped_bm128_bn128_w1_quant_mxfp8_bf16": (i32, [vp] * 9 + [f32, i32, i32, vp]),
        "mk_m5_moe_grouped_bm128_bn128_w2_scatter_f32": (i32, [vp] * 9 + [i32, i32, vp]),
        "mk_m5_moe_grouped_bm64_bn128_w1_quant_mxfp8_bf16": (i32, [vp] * 9 + [f32, i32, i32, vp]),
        "mk_m5_moe_grouped_bm64_bn128_w2_scatter_f32": (i32, [vp] * 9 + [i32, i32, vp]),
        "mk_m5_moe_reduzir10_rmsnorm_bf16": (i32, [vp] * 3 + [f32, i32, vp]),
        "mk_m5_dsa_attn_prefill_mfma_fp8": (i32, [vp] * 7 + [i32] * 5 + [vp]),
        "mk_m5_dsa_indexer_scores_prefill_mfma_fp8": (i32, [vp] * 7 + [i32] * 5 + [vp]),
        "mk_m5_moe_csort_tiles_i32": (i32, [vp] * 9 + [i32, i32, vp]),
        "mk_m5_moe_rotear_sigmoid_topk10_strided_bf16": (i32, [vp] * 4 + [f32, i32, i32, vp]),
        "mk_m5_quant_bf16_para_mxfp8_strided": (i32, [vp] * 3 + [i32] * 4 + [vp]),
        "mk_m5_gdp_conv1d_silu_strided_bf16": (i32, [vp, i32] + [vp] * 3 + [i32, i32, vp]),
        "mk_m5_gdp_hh3_onorm_bf16": (i32, [vp] * 11 + [i32, i32, f32, f32, i32, i32, vp]),
        "mk_m5_gdp_prefill_wy_strided_bf16": (i32, [vp] * 7 + [i32] + [vp] * 4 + [i32, f32, f32] + [i32] * 3 + [vp]),
        "mk_m5_gemm_bf16_mfma_m32_nt": (i32, [vp] * 3 + [i32] * 4 + [f32, vp]),
        "mk_m5_gemm_bf16_mfma_m32_sk_nt": (i32, [vp] * 4 + [i32] * 4 + [vp]),
        "mk_m5_poda2_amostrar_leviathan_bf16": (i32, [vp] * 18 + [i32] * 4 + [vp]),
        "mk_m5_gdp_commit_spec_all": (i32, [vp] * 6 + [i32] * 3 + [vp]),
        "mk_m5_gemm_bf16_gate_down_sk_decode_nt": (i32, [vp] * 5 + [i32, vp]),
        "mk_m5_moe_rotear_agrupar_fast": (i32, [vp] * 8 + [f32, i32, vp]),
        "mk_m5_moe_m16_persist_sem_agrupar": (i32, [vp] * 14 + [f32, f32, i32, vp]),
        "mk_m5_moe_m32_persist_sem_agrupar": (i32, [vp] * 14 + [f32, f32, i32, vp]),
        "mk_m5_gdp_completo_strided_bf16": (i32, [vp] * 10 + [i32, i32, f32, f32, vp]),
        "mk_m5_gdp_spec_strided_bf16": (i32, [vp] * 12 + [i32, i32, f32, f32, vp]),
        "mk_m5_dsa_kv_write_strided_fp8": (i32, [vp] * 3 + [i32] * 3 + [vp]),
        "mk_m5_dsa_kv_write_strided_bf16": (i32, [vp] * 4 + [i32] * 3 + [vp]),
        "mk_m5_dsa_indexer_k_write_strided_fp8": (i32, [vp] * 5 + [f32, f32] + [i32] * 4 + [vp]),
        "mk_m5_dsa_attn_splitkv_strided_fp8": (i32, [vp] * 9 + [i32] * 6 + [vp]),
        "mk_m5_dsa_indexer_scores_decode_strided_mfma_fp8": (i32, [vp] * 7 + [i32] * 6 + [vp]),
        "mk_m5_mtp_batch_gather_pass0_ultimo": (i32, [vp] * 11 + [i32, i32, vp]),
        "mk_m5_poda2_draft_argmax_fase1_bf16": (i32, [vp] * 7 + [i32, i32, vp]),
        "mk_m5_gdp_prefill_wy_workspace_bytes": (i64, [i32]),
        "mk_m5_wide_write_read_norm_ln_bf16": (i32, [vp] * 5 + [f32] + [vp] * 6 + [f32, i32] + [vp] * 3 + [f32, vp]),
        "mk_m5_wide_abrir_ramo_bf16": (i32, [vp] * 6 + [f32] + [vp] * 3 + [f32, i32] + [vp] * 3 + [f32, vp]),
        "mk_m5_dsa_projetar_qkv_qb_bf16": (i32, [vp] * 7 + [i32, vp]),
        "mk_m5_dsa_gravar_kv_idx_fp8": (i32, [vp] * 8 + [f32, f32, i32, i32, vp]),
        "mk_m5_dsa_topk_f32": (i32, [vp] * 4 + [i32] * 4 + [vp]),
        "mk_m5_add2_rmsnorm_bf16": (i32, [vp] * 5 + [f32, i32, i32, vp]),
        "mk_m5_gemm_bf16_fast_m16_nt": (i32, [vp] * 3 + [i32] * 4 + [f32, vp]),
        "mk_m5_gemm_bf16_fast_m16_sk_nt": (i32, [vp] * 4 + [i32] * 5 + [f32, vp]),
        "mk_m5_gemm_bf16_fast_m32_nt": (i32, [vp] * 3 + [i32] * 4 + [f32, vp]),
        "mk_m5_gemm_bf16_fast_m32_sk_nt": (i32, [vp] * 4 + [i32] * 5 + [f32, vp]),
        "mk_m5_gemm_bf16_gate_down_fast_nt": (i32, [vp] * 5 + [i32, vp]),
        "mk_m5_dsa_attn_splitkv_mfma_bf16": (i32, [vp] * 10 + [i32] * 6 + [vp]),
        "mk_m5_dsa_attn_splitkv_strided_mfma_bf16": (i32, [vp] * 10 + [i32] * 6 + [vp]),
        "mk_m5_dsa_indexer_scores_decode_seq_mfma_fp8": (i32, [vp] * 7 + [i32] * 6 + [vp]),
        "mk_m5_dsa_topk_seq_f32": (i32, [vp] * 5 + [i32] * 4 + [vp]),
        "mk_m5_dsa_topk_fatias_otimo": (i32, [i32, i32, i32, i32]),
        "mk_m5_poda2_construir_sombra_i4": (i32, [vp] * 4 + [i32, vp]),
        "mk_m5_poda2_draft_argmax_2estagios_bf16": (i32, [vp] * 10 + [i32, i32, vp]),
    },
}

# Fatias de tokens do histograma do roteador; é `kFatiasOrdemMoe` em `prefill_ordem_moe.cuh`.
FATIAS_ORDEM_MOE = 32


def ponteiros_linhas_invalidas(*ponteiros: Any) -> tuple[Any, ...]:
    """Argumentos dos kernels do decode que carregam o indicador de linha não finita.

    @param ponteiros Endereços do indicador, na ordem do kernel.
    @return Os próprios endereços: nesta placa os kernels gravam e leem o indicador.
    @llmdoc Repassa sem alteração os ponteiros de erro numérico D-R32-1 suportados pelos kernels `gfx950`.
    """
    return ponteiros


def vagas_com_erro_dflash2(erro_verif: int, erro_topk: int, B: int, T: int) -> list[bool]:
    """Traduz os dois sinais de erro do DFlash 2 em um indicador por vaga.

    @param erro_verif Máscara da verificação do alvo: um bit por vaga.
    @param erro_topk Máscara da cabeça do rascunho: um bit por linha, com `T - 1` linhas por vaga.
    @param B Vagas do bucket.
    @param T Largura do bloco.
    @return Lista `[B]`, verdadeira na vaga com valor não finito.
    @llmdoc Combina os bits de falha numérica da verificação e do rascunho por vaga ativa.
    """
    linhas = (1 << (T - 1)) - 1
    return [bool((erro_verif >> b) & 1 or (erro_topk >> (b * (T - 1))) & linhas) for b in range(B)]


def buffers_moe_prefill(
    torch: Any, max_tokens: int, oculto: int, device: Any, *, rotas: int, especialistas: int
) -> dict[str, Any]:
    """Aloca os buffers da rota do MoE do prefill que dependem desta placa.

    @param torch Módulo torch.
    @param max_tokens Maior número de tokens de um chunk.
    @param oculto Largura do modelo.
    @param device Dispositivo dos buffers.
    @param rotas Especialistas por token.
    @param especialistas Quantidade de especialistas do modelo.
    @return `parcial_f32`, uma linha FP32 por contribuição, sem conteúdo inicial exigido, e os buffers do roteador.
    @llmdoc Pré-aloca em HBM3E os buffers de histograma, ordenação e acumulação parcial FP32 do MoE de prefill.
    """
    linhas = max_tokens * rotas
    return {
        "parcial_f32": torch.empty((linhas, oculto), dtype=torch.float32, device=device),
        "topk_ids_i32": torch.empty((max_tokens, rotas), dtype=torch.int32, device=device),
        "topk_w_f32": torch.empty((max_tokens, rotas), dtype=torch.float32, device=device),
        "cnts_i32": torch.empty((especialistas, FATIAS_ORDEM_MOE), dtype=torch.int32, device=device),
        "ordem_i64": torch.empty((linhas,), dtype=torch.int64, device=device),
        "tok_ord_i64": torch.empty((linhas,), dtype=torch.int64, device=device),
        "w_ord_f32": torch.empty((linhas,), dtype=torch.float32, device=device),
    }


def saida_moe_prefill(
    lib: Any,
    bufs: dict[str, Any],
    pesos: tuple[Any, Any, Any, Any],
    ordem: tuple[Any, Any, Any],
    compartilhado: Any,
    portas: Any,
    saida: Any,
    *,
    qwen4: bool,
    especialistas: int,
    max_blocos: int,
    stream: int,
) -> None:
    """Calcula os especialistas do chunk, soma as contribuições por token e grava a saída do MoE.

    @param lib `prefill.so` carregada.
    @param bufs Buffers do MoE do motor, com a lista de tarefas de `ordenar_moe_prefill`, e os de `buffers_moe_prefill`.
    @param pesos `(w13, escala_w13, w2, escala_w2)` dos especialistas.
    @param ordem `(permutação, token, peso)` de cada rota, agrupadas por especialista.
    @param compartilhado Saída BF16 do especialista compartilhado `[L, oculto]`.
    @param portas Logits BF16 do roteador, com a porta do compartilhado na última coluna.
    @param saida Destino BF16 `[L, oculto]`.
    @param qwen4 `True` para os kernels do Qwen4 e `False` para os do Flash.
    @param especialistas Quantidade de especialistas.
    @param max_blocos Teto de tarefas do chunk.
    @param stream Stream HIP.
    @return None
    @throws RuntimeError Se um kernel falhar.
    @llmdoc Despacha `gate_up`, `down` e redução com o especialista compartilhado sobre `prefill.so`.
    """
    w13, s13, w2, s2 = pesos
    ordem_e, tok_ord, w_ord = ordem
    parcial = bufs["parcial_f32"].data_ptr()
    if qwen4:
        gate_up = lib.mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto_q4
        down = lib.mk_moe_grouped_down_scatter_fp8_mfma_q4
    else:
        gate_up = lib.mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto
        down = lib.mk_moe_grouped_down_scatter_fp8_mfma
    tarefas = [bufs[k].data_ptr() for k in ("t_e", "t_m0", "t_cnt", "n_tar")]
    inter = [bufs[k].data_ptr() for k in ("inter_fp8", "s_inter")]
    entrada = [bufs[k].data_ptr() for k in ("mixed_fp8", "s_mixed")]
    rc = gate_up(*entrada, tok_ord.data_ptr(), w13.data_ptr(), s13.data_ptr(), *tarefas, *inter, max_blocos, stream)
    if rc != 0:
        raise RuntimeError(f"Prefill MoE gate_up failed with HIP code {rc}")
    rc = down(*inter, w2.data_ptr(), s2.data_ptr(), ordem_e.data_ptr(), w_ord.data_ptr(), *tarefas, parcial,
              max_blocos, stream)
    if rc != 0:
        raise RuntimeError(f"Prefill MoE down failed with HIP code {rc}")
    rc = lib.mk_moe_prefill_shared_gate_accum_bf16(
        parcial, compartilhado.data_ptr(), portas.data_ptr(), saida.data_ptr(), int(saida.shape[0]),
        int(saida.shape[1]), int(portas.shape[1]), especialistas, int(ordem_e.numel()) // int(saida.shape[0]), stream)
    if rc != 0:
        raise RuntimeError(f"mk_moe_prefill_shared_gate_accum_bf16 failed with HIP code {rc}")


def preaquecer_ordem_moe_prefill(
    torch: Any, tamanhos: tuple[int, ...], device: Any, *, rotas: int, especialistas: int
) -> None:
    """Não faz nada nesta placa: a ordenação das rotas usa só kernels do `prefill.so`, que já estão carregados.

    @param torch Módulo torch.
    @param tamanhos Quantidades de tokens do motor.
    @param device Dispositivo.
    @param rotas Especialistas por token.
    @param especialistas Quantidade de especialistas do modelo.
    @return None
    @llmdoc Hook sem operação na `gfx950`, onde a ordenação por contagem já reside em `prefill.so`.
    """


def rotear_moe_prefill(
    lib: Any, bufs: dict[str, Any], logits: Any, *, rotas: int, especialistas: int, stream: int
) -> None:
    """Escolhe os especialistas de cada token e conta quantas rotas cada especialista recebeu em cada fatia de tokens.

    @param lib `prefill.so` carregada.
    @param bufs Buffers de `buffers_moe_prefill`; recebe `topk_ids_i32`, `topk_w_f32` e `cnts_i32`.
    @param logits Logits BF16 contíguos do roteador, uma linha por token.
    @param rotas Especialistas por token.
    @param especialistas Quantidade de especialistas do modelo.
    @param stream Stream HIP.
    @return None
    @throws RuntimeError Se o kernel falhar.
    @llmdoc Executa `mk_moe_prefill_topk_hist_fatias_bf16` populando top-k e contagens por fatia em GPU.
    """
    rc = lib.mk_moe_prefill_topk_hist_fatias_bf16(
        logits.data_ptr(), bufs["topk_ids_i32"].data_ptr(), bufs["topk_w_f32"].data_ptr(), bufs["cnts_i32"].data_ptr(),
        int(logits.shape[0]), especialistas, int(logits.shape[1]), stream)
    if rc != 0:
        raise RuntimeError(f"mk_moe_prefill_topk_hist_fatias_bf16 failed with HIP code {rc}")


def ordenar_moe_prefill(
    torch: Any, lib: Any, bufs: dict[str, Any], tokens: int, *, rotas: int, especialistas: int, stream: int
) -> tuple[Any, Any, Any]:
    """Agrupa por especialista as rotas que `rotear_moe_prefill` deixou nos buffers e monta a lista de tarefas.

    @param torch Módulo torch.
    @param lib `prefill.so` carregada.
    @param bufs Buffers de `buffers_moe_prefill`; recebe também `t_e`, `t_m0`, `t_cnt` e `n_tar`, alocados pelo motor.
    @param tokens Tokens do chunk.
    @param rotas Especialistas por token.
    @param especialistas Quantidade de especialistas do modelo.
    @param stream Stream HIP.
    @return `(permutação, token, peso)` de cada rota. A permutação vale token * rotas + posição do especialista.
    @throws RuntimeError Se o kernel falhar.
    @llmdoc Executa `mk_moe_prefill_ordenar_tarefas` sem sincronização CPU-GPU.
    """
    linhas = tokens * rotas
    ordem, tok_ord, w_ord = (bufs[k][:linhas] for k in ("ordem_i64", "tok_ord_i64", "w_ord_f32"))
    entradas = (bufs[k].data_ptr() for k in ("topk_ids_i32", "topk_w_f32", "cnts_i32"))
    tarefas = (bufs[k].data_ptr() for k in ("t_e", "t_m0", "t_cnt", "n_tar"))
    rc = lib.mk_moe_prefill_ordenar_tarefas(
        *entradas, ordem.data_ptr(), tok_ord.data_ptr(), w_ord.data_ptr(), *tarefas, tokens, especialistas, stream)
    if rc != 0:
        raise RuntimeError(f"mk_moe_prefill_ordenar_tarefas failed with HIP code {rc}")
    return ordem, tok_ord, w_ord


class PleFlash:
    """Tabela PLE do Flash nesta placa: inteira na RAM do host, registrada no HIP e lida pela GPU sem cópia.

    @llmdoc Mantém a tabela PLE FP8 registrada em memória de host acessível via PCIe pela MI350X.
    """

    def __init__(self, torch: Any, tabela: Any, lut: Any, constantes: tuple[Any, Any, Any], log: Any) -> None:
        """Registra a tabela já carregada na RAM.

        @param torch Módulo torch.
        @param tabela `TabelaPLEHostRegistrada` com todas as linhas lidas do checkpoint.
        @param lut Tabela BF16 de 256 entradas que converte cada byte FP8.
        @param constantes `(multiplicadores, tamanhos, deslocamentos)` do hash, na GPU.
        @param log Função que recebe a mensagem de carga.
        @return None
        @throws RuntimeError Se o HIP recusar o registro.
        @llmdoc Fixa as referências dos tensores auxiliares na GPU e obtém o ponteiro device da tabela em RAM.
        """
        inicio = time.monotonic()
        torch.cuda.synchronize()
        # Os kernels guardam só os ponteiros; a referência mantém os tensores vivos.
        self._tensores = (lut, *constantes)
        self._fixos = (tabela.registrar(0), *(t.data_ptr() for t in self._tensores))
        self._gib = tabela.total_bytes / 1024**3
        log(f"[engine] PLE table registered in host RAM in {time.monotonic() - inicio:.2f}s ({self._gib:.2f} GiB).")

    def juntar_prefill(self, lib: Any, ids_ext: Any, emb: Any, tokens: int, stream: int) -> None:
        """Calcula o hash de n-gramas do chunk e grava as linhas da tabela convertidas para BF16.

        @param lib `prefill.so` carregada.
        @param ids_ext `int64` com os dois tokens anteriores ao chunk e os `tokens` do chunk.
        @param emb Destino BF16 `[tokens, 2560]`.
        @param tokens Tokens do chunk.
        @param stream Stream HIP.
        @return None
        @throws RuntimeError Se o kernel falhar.
        @llmdoc Aciona `mk_ple_hash_gather_dequant_bf16` no prefill do Flash-Next.
        """
        rc = lib.mk_ple_hash_gather_dequant_bf16(ids_ext.data_ptr(), *self._fixos, emb.data_ptr(), tokens, stream)
        if rc != 0:
            raise RuntimeError(f"mk_ple_hash_gather_dequant_bf16 failed with HIP code {rc}")

    def juntar_decode(self, lib: Any, ids_ext: Any, emb: Any, lote: int, tokens: int, stream: int) -> None:
        """Faz o mesmo no passo de decode, com `lote` pedidos de `tokens` tokens.

        @param lib `flash_decode.so` carregada.
        @param ids_ext `int64` com `tokens + 2` posições por pedido.
        @param emb Destino BF16 `[lote * tokens, 2560]`.
        @param lote Pedidos no passo.
        @param tokens Tokens por pedido.
        @param stream Stream HIP.
        @return None
        @throws RuntimeError Se o kernel falhar.
        @llmdoc Aciona `mk_fn_ple_hash_gather_batched_bf16` dentro ou fora do HIP Graph.
        """
        rc = lib.mk_fn_ple_hash_gather_batched_bf16(
            ids_ext.data_ptr(), *self._fixos, emb.data_ptr(), lote, tokens, stream)
        if rc != 0:
            raise RuntimeError(f"mk_fn_ple_hash_gather_batched_bf16 failed with HIP code {rc}")

    def resumo(self) -> str:
        """Descreve onde a tabela está, para o log de início.

        @return Texto curto com a origem e o tamanho em GiB.
        @llmdoc Formata o resumo exibido no boot do motor Flash-Next.
        """
        return f"RAM({self._gib:.2f} GiB)"

    def estatisticas(self) -> dict[str, Any]:
        """Devolve os campos da tabela PLE que entram nas estatísticas do motor.

        @return Dicionário com `ple_ram_gib`.
        @llmdoc Expõe o consumo de RAM registrada da tabela PLE para telemetria.
        """
        return {"ple_ram_gib": round(self._gib, 2)}
