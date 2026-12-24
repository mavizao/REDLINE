"""Tudo que é específico da MI300X no motor em Python: símbolos nativos, formato FP8, limites, rota do MoE no prefill e tabela PLE.

Este arquivo vale só para a `gfx942`. Nenhum valor daqui é lido pela outra placa. O esquema dos limites está em
`redline.engine.placas.esquema`.

@package redline.engine.placas.gfx942
"""

from __future__ import annotations

import ctypes
import math
import os
import time
from typing import Any

from redline.engine.placas.esquema import Limites

u64, u32, i32, i64 = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int64
vp, f32 = ctypes.c_void_p, ctypes.c_float
p_i32, p_u64 = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64)

ALVO = "gfx942"

LIMITES = Limites(
    arquitetura="CDNA3 MI300X",
    vram_gb=192,
    sclk_nominal_mhz=2100,
    filas_hardware=8,
    ambiente_rocr=(),
    reservar_contadores=False,
    folga_fora_torch_mib=0,
    precisao_fp8="FP8 E4M3FNUZ",
    # O silício lê E4M3FNUZ: o expoente do checkpoint E4M3FN vale o dobro e o byte 0x80 vira NaN.
    fator_escala_fp8=2.0,
    apagar_zero_negativo_fp8=True,
    qwen4_teto_paginas_qsa=131072,
    flash_teto_paginas_qsa=65536,
    blocos_fase1_poda2=304,
    qwen4_moe_sn16_max_l=8,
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
    "prefill": ("mk_prefill_aux_abi_versao", 7),
    "qwen4_decode": ("mk_q4_decode_abi_versao", 17),
    "flash_decode": ("mk_fn_decode_abi_versao", 8),
    "speculative_tree": ("mk_spec_abi_versao", 1),
    "dflash2_draft": ("mk_dflash2_abi_versao", 6),
}

# Nome no motor -> nome exportado, só onde os dois diferem nesta placa.
NOMES_EXPORTADOS: dict[str, str] = {
    "mk_moe_quant_a_1x128_fp8": "mk_moe_quant_a_1x128_fnuz",
}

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
        "mk_moe_prefill_topk_softmax_hist_bf16": (i32, [u64] * 4 + [i32] * 4 + [vp]),
        "mk_moe_prefill_mapear_ordem_fp32": (i32, [u64] * 4 + [i32, i32, vp]),
        "mk_moe_construir_tarefas_hist_i32_gpu": (i32, [u64] * 5 + [i32, vp]),
        "mk_qsa_atencao_esparsa_prefill_splitkv_bf16": (i32, [u64] * 8 + [i32] * 5 + [i64, vp]),
        "mk_lookup_truncar_se_prefixo": (i32, [vp, p_i32, i32]),
        "mk_lookup_clonar_ate": (i32, [vp, vp, p_i32, i32]),
        "mk_ple_hash_gather_hibrido_dequant_bf16": (i32, [u64] * 10 + [i32, vp]),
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
        "mk_q4_lm_head_poda2_argmax_bf16": (i32, [u64] * 10 + [i32, i32, vp]),
        "mk_q4_ple_hash_gather_batched_bf16": (i32, [u64] * 7 + [i32, i32, vp]),
        "mk_q4_ple_decode_batched_bf16": (i32, [u64] * 10 + [i32, i32, vp]),
        "mk_q4_selecionar_raiz_draft_batched": (i32, [u64] * 5 + [i32, i32, vp]),
        "mk_q4_embed_broadcast_hc_bf16": (i32, [u64] * 3 + [i32, i32, vp]),
        "mk_q4_verificar_greedy_preparar_draft_b1": (i32, [u64] * 7 + [vp]),
        "mk_q4_empacotar_saida_megagrafo_b1": (i32, [u64] * 4 + [vp]),
        "mk_q4_espalhar_estados_lote_bf16": (i32, [u64] * 8 + [i32] * 3 + [vp]),
        "mk_q4_verificar_greedy_preparar_draft_batched": (i32, [u64] * 9 + [i32, i32, vp]),
        "mk_q4_empacotar_saida_megagrafo_batched": (i32, [u64] * 4 + [i32, i32, vp]),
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
        "mk_fn_lm_head_poda2_argmax_bf16": (i32, [vp] * 10 + [i32, i32, vp]),
        "mk_fn_selecionar_raiz_draft_batched": (i32, [vp] * 5 + [i32, i32, vp]),
        "mk_fn_verificar_greedy_preparar_draft_b1": (i32, [vp] * 7 + [i32, vp]),
        "mk_fn_empacotar_saida_megagrafo_b1": (i32, [vp] * 4 + [i32, vp]),
        "mk_fn_verificar_greedy_preparar_draft_batched": (i32, [vp] * 7 + [i32, i32, vp]),
        "mk_fn_empacotar_saida_megagrafo_batched": (i32, [vp] * 4 + [i32, i32, vp]),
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
        "mk_fn_ple_hash_gather_hibrido_batched_bf16": (i32, [vp] * 8 + [u64, u64, i32, i32, vp]),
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
        "mk_dflash2_verificar_greedy_dev": (i32, [vp] * 10 + [i32] * 3 + [vp]),
        "mk_dflash2_empacotar_d2h_dev": (i32, [vp] * 6 + [i32, i32, vp]),
    },
}


def ponteiros_linhas_invalidas(*ponteiros: Any) -> tuple[Any, ...]:
    """Argumentos dos kernels do decode que carregam o indicador de linha não finita.

    @param ponteiros Endereços do indicador, na ordem do kernel.
    @return Tupla vazia: os kernels desta placa não têm o indicador, que fica sempre em zero.
    """
    return ()


def vagas_com_erro_dflash2(erro_verif: int, erro_topk: int, B: int, T: int) -> list[bool]:
    """Traduz os dois sinais de erro do DFlash 2 em um indicador por vaga.

    @param erro_verif Sinal único da verificação do alvo.
    @param erro_topk Sinal único da cabeça do rascunho.
    @param B Vagas do bucket.
    @param T Largura do bloco.
    @return Lista `[B]` com o mesmo valor: nesta placa o sinal não diz qual vaga falhou.
    """
    return [bool(erro_verif or erro_topk)] * B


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
    @return Acumulador FP32 zerado, que o kernel da soma devolve zerado para a próxima camada, e os buffers do roteador.
    """
    linhas = max_tokens * rotas
    return {
        "saida_acc_f32": torch.zeros((max_tokens, oculto), dtype=torch.float32, device=device),
        "topk_ids_i32": torch.empty((max_tokens, rotas), dtype=torch.int32, device=device),
        "topk_w_f32": torch.empty((max_tokens, rotas), dtype=torch.float32, device=device),
        "cnts_i32": torch.empty((especialistas,), dtype=torch.int32, device=device),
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
    """Monta as tarefas, calcula os especialistas do chunk, soma as contribuições por token e grava a saída do MoE.

    @param lib `prefill.so` carregada.
    @param bufs Buffers do MoE do motor, com o histograma `cnts_i32` e os de `buffers_moe_prefill`.
    @param pesos `(w13, escala_w13, w2, escala_w2)` dos especialistas.
    @param ordem `(permutação do argsort, token, peso)` de cada rota, agrupadas por especialista.
    @param compartilhado Saída BF16 do especialista compartilhado `[L, oculto]`.
    @param portas Logits BF16 do roteador, com a porta do compartilhado na última coluna.
    @param saida Destino BF16 `[L, oculto]`.
    @param qwen4 `True` para os kernels do Qwen4 e `False` para os do Flash.
    @param especialistas Quantidade de especialistas.
    @param max_blocos Teto de tarefas do chunk.
    @param stream Stream HIP.
    @return None
    @throws RuntimeError Se um kernel falhar; o acumulador volta zerado.
    """
    w13, s13, w2, s2 = pesos
    _, tok_ord, w_ord = ordem
    acc = bufs["saida_acc_f32"]
    if qwen4:
        gate_up = lib.mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto_q4
        down = lib.mk_moe_grouped_down_scatter_fp8_mfma_q4
    else:
        gate_up = lib.mk_moe_grouped_gate_up_silu_quant_fp8_mfma_indireto
        down = lib.mk_moe_grouped_down_scatter_fp8_mfma
    tarefas = [bufs[k].data_ptr() for k in ("t_e", "t_m0", "t_cnt", "n_tar")]
    inter = [bufs[k].data_ptr() for k in ("inter_fp8", "s_inter")]
    entrada = [bufs[k].data_ptr() for k in ("mixed_fp8", "s_mixed")]
    rc = lib.mk_moe_construir_tarefas_hist_i32_gpu(bufs["cnts_i32"].data_ptr(), *tarefas, especialistas, stream)
    if rc != 0:
        raise RuntimeError(f"Prefill MoE task list failed with HIP code {rc}")
    try:
        rc = gate_up(*entrada, tok_ord.data_ptr(), w13.data_ptr(), s13.data_ptr(), *tarefas, *inter, max_blocos, stream)
        if rc != 0:
            raise RuntimeError(f"Prefill MoE gate_up failed with HIP code {rc}")
        rc = down(*inter, w2.data_ptr(), s2.data_ptr(), tok_ord.data_ptr(), w_ord.data_ptr(), *tarefas, acc.data_ptr(),
                  max_blocos, stream)
        if rc != 0:
            raise RuntimeError(f"Prefill MoE down failed with HIP code {rc}")
        rc = lib.mk_moe_prefill_shared_gate_accum_bf16(
            acc.data_ptr(), compartilhado.data_ptr(), portas.data_ptr(), saida.data_ptr(), int(saida.shape[0]),
            int(saida.shape[1]), int(portas.shape[1]), especialistas, 1, stream)
        if rc != 0:
            raise RuntimeError(f"mk_moe_prefill_shared_gate_accum_bf16 failed with HIP code {rc}")
    except Exception:
        acc.zero_()
        raise


def preaquecer_ordem_moe_prefill(
    torch: Any, tamanhos: tuple[int, ...], device: Any, *, rotas: int, especialistas: int
) -> None:
    """Carrega os kernels do rocPRIM que a ordenação das rotas usa nesta placa.

    @param torch Módulo torch.
    @param tamanhos Quantidades de tokens a aquecer.
    @param device Dispositivo.
    @param rotas Especialistas por token.
    @param especialistas Quantidade de especialistas do modelo.
    @return None
    """
    for tokens in tamanhos:
        logits = torch.zeros((tokens, especialistas), dtype=torch.float32, device=device)
        torch.topk(logits, k=rotas, dim=-1, largest=True, sorted=True)
        rota_e = torch.arange(tokens * rotas, device=device, dtype=torch.int64) % especialistas
        torch.argsort(rota_e, stable=False)
        torch.cumsum(torch.bincount(rota_e, minlength=especialistas), dim=0)


def rotear_moe_prefill(
    lib: Any, bufs: dict[str, Any], logits: Any, *, rotas: int, especialistas: int, stream: int
) -> None:
    """Escolhe os especialistas de cada token e conta quantas rotas cada especialista recebeu.

    @param lib `prefill.so` carregada.
    @param bufs Buffers de `buffers_moe_prefill`; recebe `topk_ids_i32`, `topk_w_f32` e `cnts_i32`.
    @param logits Logits BF16 contíguos do roteador, uma linha por token.
    @param rotas Especialistas por token.
    @param especialistas Quantidade de especialistas do modelo.
    @param stream Stream HIP.
    @return None
    @throws RuntimeError Se o kernel falhar.
    """
    rc = lib.mk_moe_prefill_topk_softmax_hist_bf16(
        logits.data_ptr(), bufs["topk_ids_i32"].data_ptr(), bufs["topk_w_f32"].data_ptr(), bufs["cnts_i32"].data_ptr(),
        int(logits.shape[0]), especialistas, rotas, int(logits.shape[1]), stream)
    if rc != 0:
        raise RuntimeError(f"mk_moe_prefill_topk_softmax_hist_bf16 failed with HIP code {rc}")


def ordenar_moe_prefill(
    torch: Any, lib: Any, bufs: dict[str, Any], tokens: int, *, rotas: int, especialistas: int, stream: int
) -> tuple[Any, Any, Any]:
    """Agrupa por especialista as rotas que `rotear_moe_prefill` deixou nos buffers.

    @param torch Módulo torch.
    @param lib `prefill.so` carregada.
    @param bufs Buffers de `buffers_moe_prefill`.
    @param tokens Tokens do chunk.
    @param rotas Especialistas por token.
    @param especialistas Quantidade de especialistas do modelo.
    @param stream Stream HIP.
    @return `(permutação, token, peso)` de cada rota. A permutação vale token * rotas + posição do especialista.
    @throws RuntimeError Se o kernel falhar.
    """
    linhas = tokens * rotas
    ordem = torch.argsort(bufs["topk_ids_i32"][:tokens].reshape(-1), stable=False)
    tok_ord, w_ord = bufs["tok_ord_i64"][:linhas], bufs["w_ord_f32"][:linhas]
    rc = lib.mk_moe_prefill_mapear_ordem_fp32(
        ordem.data_ptr(), bufs["topk_w_f32"].data_ptr(), tok_ord.data_ptr(), w_ord.data_ptr(), linhas, rotas, stream)
    if rc != 0:
        raise RuntimeError(f"mk_moe_prefill_mapear_ordem_fp32 failed with HIP code {rc}")
    return ordem, tok_ord, w_ord


def _config_ple() -> tuple[str, float, float | None]:
    """Lê e valida as variáveis que dividem a tabela PLE do Flash entre a HBM3 e a RAM.

    @return `(modo, reserva_gib, max_gib)`, de `FLASH_PLE_MODO`, `FLASH_PLE_RESERVA_HBM3_GIB` e `FLASH_PLE_HBM3_MAX_GIB`.
    @throws ValueError Se um valor for inválido.
    @llmdoc `auto` (padrão) ocupa a HBM3 livre acima da reserva (padrão 8 GiB); `ram` deixa tudo na RAM; `hbm3` exige a
            tabela inteira na HBM3.
    """
    modo = os.environ.get("FLASH_PLE_MODO", "auto").strip().lower() or "auto"
    if modo not in ("auto", "ram", "hbm3"):
        raise ValueError(f"FLASH_PLE_MODO invalid: {modo!r} (expected 'auto', 'ram' or 'hbm3').")

    def gib(nome: str, padrao: float | None, minimo: float) -> float | None:
        bruto = os.environ.get(nome, "").strip()
        if not bruto:
            return padrao
        try:
            valor = float(bruto)
        except ValueError as exc:
            raise ValueError(f"{nome} invalid: {bruto!r}") from exc
        if not math.isfinite(valor) or valor < minimo:
            raise ValueError(f"{nome} must be >= {minimo} GiB, got {valor}")
        return valor

    return modo, gib("FLASH_PLE_RESERVA_HBM3_GIB", 8.0, 0.5), gib("FLASH_PLE_HBM3_MAX_GIB", None, 0.0)


class PleFlash:
    """Tabela PLE do Flash nesta placa: um prefixo na HBM3, do tamanho que couber, e a cauda na RAM lida sem cópia.

    @llmdoc `linhas_hbm3`, `ponteiro_hbm3` e `ponteiro_cauda` descrevem a divisão que os kernels híbridos recebem; com zero
            linhas na HBM3, `ponteiro_cauda` cobre a tabela inteira e os kernels são os de RAM.
    """

    def __init__(self, torch: Any, tabela: Any, lut: Any, constantes: tuple[Any, Any, Any], log: Any) -> None:
        """Divide a tabela já carregada na RAM conforme as variáveis de ambiente e a HBM3 livre.

        @param torch Módulo torch.
        @param tabela `TabelaPLEHostRegistrada` com todas as linhas lidas do checkpoint.
        @param lut Tabela BF16 de 256 entradas que converte cada byte FP8.
        @param constantes `(multiplicadores, tamanhos, deslocamentos)` do hash, na GPU.
        @param log Função que recebe as mensagens de carga.
        @return None
        @throws ValueError Se uma variável de ambiente for inválida.
        @throws RuntimeError Se `FLASH_PLE_MODO=hbm3` e a tabela não couber, ou se o HIP recusar o registro.
        """
        inicio = time.monotonic()
        self.modo, reserva_gib, max_gib = _config_ple()
        torch.cuda.synchronize()
        # Os kernels guardam só os ponteiros; a referência mantém os tensores vivos.
        self._tensores = (lut, *constantes)
        self._fixos = tuple(t.data_ptr() for t in self._tensores)
        self.total_linhas = int(tabela.total_linhas)
        self.linhas_hbm3 = 0
        self.ponteiro_hbm3 = 0
        self.ponteiro_cauda = 0
        self.bytes_hbm3 = 0
        self.bytes_ram = int(tabela.total_bytes)
        if self.modo == "ram":
            self.ponteiro_cauda = tabela.registrar(0)
            log(f"[engine] PLE 100% RAM registered in {time.monotonic() - inicio:.2f}s ({self.bytes_ram / 1024**3:.2f} GiB, "
                f"ptr_device=0x{self.ponteiro_cauda:x}).")
            return

        livre, total = torch.cuda.mem_get_info(0)
        disponivel = max(0, int(livre) - int(round(reserva_gib * 1024**3)))
        if max_gib is not None:
            disponivel = min(disponivel, int(round(max_gib * 1024**3)))
        if disponivel >= tabela.total_bytes:
            linhas = self.total_linhas
        elif self.modo == "hbm3":
            raise RuntimeError(
                f"FLASH_PLE_MODO=hbm3: free HBM3 after reserve ({disponivel / 1024**3:.2f} GiB; "
                f"free={livre / 1024**3:.2f} GiB, reserve={reserva_gib:.2f} GiB) insufficient for "
                f"100% of the PLE ({tabela.total_bytes / 1024**3:.2f} GiB). "
                f"Reduce FLASH_PAGINAS_POOL_QSA_TETO or use FLASH_PLE_MODO=auto."
            )
        else:
            # Blocos de 131.072 linhas (20 MiB) alinham o registro da cauda e o descarte do prefixo às páginas de 2 MiB.
            linhas = disponivel // int(tabela.colunas) // 131072 * 131072
        if linhas > 0:
            self._promover(torch, tabela, linhas, log)
        if linhas < self.total_linhas:
            self.ponteiro_cauda = tabela.registrar(linhas)
        log(f"[engine] Hybrid HBM3+RAM PLE configured in {time.monotonic() - inicio:.2f}s (modo={self.modo}, "
            f"HBM3={self.bytes_hbm3 / 1024**3:.2f} GiB [{100.0 * linhas / self.total_linhas:.1f}% = {linhas:,} rows], "
            f"RAM={self.bytes_ram / 1024**3:.2f} GiB [{self.total_linhas - linhas:,} rows], "
            f"reserva_hbm3={reserva_gib:.2f} GiB / total_hbm3={total / 1024**3:.2f} GiB).")

    def _promover(self, torch: Any, tabela: Any, linhas: int, log: Any) -> None:
        """Copia as primeiras `linhas` para a HBM3 e devolve ao sistema a RAM que elas ocupavam.

        @param torch Módulo torch.
        @param tabela Tabela na RAM, ainda sem registro no HIP.
        @param linhas Linhas a promover.
        @param log Função que recebe o aviso, se o sistema não aceitar a RAM de volta.
        @return None
        """
        origem = tabela.array_u8
        destino = torch.empty((linhas, tabela.colunas), dtype=torch.uint8, device="cuda:0")
        fatia = max(1, (256 * 1024 * 1024) // tabela.colunas)
        fixado = torch.empty((min(linhas, fatia), tabela.colunas), dtype=torch.uint8, pin_memory=True)
        visao = fixado.numpy()
        for ini in range(0, linhas, fatia):
            n = min(linhas - ini, fatia)
            visao[:n] = origem[ini : ini + n]
            destino[ini : ini + n].copy_(fixado[:n], non_blocking=False)
        torch.cuda.synchronize()
        self._hbm3 = destino
        self.linhas_hbm3 = linhas
        self.ponteiro_hbm3 = int(destino.data_ptr())
        self.bytes_hbm3 = linhas * int(tabela.colunas)

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.madvise.argtypes, libc.madvise.restype = [vp, ctypes.c_size_t, ctypes.c_int], ctypes.c_int
        rc = libc.madvise(vp(int(origem.ctypes.data)), ctypes.c_size_t(self.bytes_hbm3), 4)  # MADV_DONTNEED
        if rc == 0:
            self.bytes_ram -= self.bytes_hbm3
        else:
            log(f"[engine] Warning: madvise(MADV_DONTNEED) did not release the PLE prefix in RAM "
                f"(rc={rc}, errno={ctypes.get_errno()}); keeping full RSS accounting.")

    def juntar_prefill(self, lib: Any, ids_ext: Any, emb: Any, tokens: int, stream: int) -> None:
        """Calcula o hash de n-gramas do chunk e grava as linhas da tabela convertidas para BF16.

        @param lib `prefill.so` carregada.
        @param ids_ext `int64` com os dois tokens anteriores ao chunk e os `tokens` do chunk.
        @param emb Destino BF16 `[tokens, 2560]`.
        @param tokens Tokens do chunk.
        @param stream Stream HIP.
        @return None
        @throws RuntimeError Se o kernel falhar.
        """
        if self.linhas_hbm3 > 0:
            nome = "mk_ple_hash_gather_hibrido_dequant_bf16"
            rc = lib.mk_ple_hash_gather_hibrido_dequant_bf16(
                ids_ext.data_ptr(), self.ponteiro_hbm3, self.ponteiro_cauda, *self._fixos, emb.data_ptr(),
                self.total_linhas, self.linhas_hbm3, tokens, stream)
        else:
            nome = "mk_ple_hash_gather_dequant_bf16"
            rc = lib.mk_ple_hash_gather_dequant_bf16(
                ids_ext.data_ptr(), self.ponteiro_cauda, *self._fixos, emb.data_ptr(), tokens, stream)
        if rc != 0:
            raise RuntimeError(f"{nome} failed with HIP code {rc}")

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
        """
        if self.linhas_hbm3 > 0:
            nome = "mk_fn_ple_hash_gather_hibrido_batched_bf16"
            rc = lib.mk_fn_ple_hash_gather_hibrido_batched_bf16(
                ids_ext.data_ptr(), self.ponteiro_hbm3, self.ponteiro_cauda, *self._fixos, emb.data_ptr(),
                self.total_linhas, self.linhas_hbm3, lote, tokens, stream)
        else:
            nome = "mk_fn_ple_hash_gather_batched_bf16"
            rc = lib.mk_fn_ple_hash_gather_batched_bf16(
                ids_ext.data_ptr(), self.ponteiro_cauda, *self._fixos, emb.data_ptr(), lote, tokens, stream)
        if rc != 0:
            raise RuntimeError(f"{nome} failed with HIP code {rc}")

    def resumo(self) -> str:
        """Descreve onde a tabela está, para o log de início."""
        return f"HBM3({self.bytes_hbm3 / 1024**3:.2f} GiB)+RAM({self.bytes_ram / 1024**3:.2f} GiB)"

    def estatisticas(self) -> dict[str, Any]:
        """Devolve os campos da tabela PLE que entram nas estatísticas do motor."""
        return {
            "ple_modo": self.modo,
            "ple_hbm3_gib": round(self.bytes_hbm3 / 1024**3, 2),
            "ple_ram_gib": round(self.bytes_ram / 1024**3, 2),
            "ple_hbm3_fracao": round(self.linhas_hbm3 / self.total_linhas, 4),
        }
