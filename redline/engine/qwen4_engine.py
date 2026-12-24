"""Motor do `Qwen4-35B-A3B-FP8`: carga, prefill, decode especulativo e escalonador contínuo.

- Carga: shards `.safetensors` lidos em paralelo; pesos, tabela PLE e pools ficam inteiros na HBM.
- Prefill: kernels nativos de `prefill.so`, em blocos de até 16.384 tokens.
- Decode: HIP Graphs de `qwen4_decode.so` para B = 1 a 8, com três fontes de rascunho: MTP3 (T = 4), lookup de prompt
  (T = 5 a 8) e DFlash2 (T = 8, B <= 2). O modelo alvo verifica todo rascunho.
- Contexto: pool paginado de KV com cópia na escrita e cache de prefixo em RAM.

Tudo o que depende da placa (símbolos, formato FP8, limites) vem de `redline.engine.placas`.

@package redline.engine.qwen4_engine
"""

from __future__ import annotations

import array
import contextlib
import ctypes
import json
import math
import os
import queue
import random
import re
import struct
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from redline.engine.controle_saida import ControleSaida, VocabularioControle
from redline.engine.flash_next_engine import (
    MARCADORES_FIM_PREENCHIMENTO_QWEN,
    _DecodificadorIncremental,
    _construir_tabela_rope,
    _decompor_runs_copia_paginas,
    _deintercalar_q_gate_bf16,
    _shuffle_fp8_16x16,
    _validar_parametros_amostragem,
    codificar_prompt_cru,
    criar_controle_saida,
    tem_folga_paginas_entre_chunks,
)
from redline.engine.formato_qwen import CodificadorQwen4, ordenar_midias_qwen4
from redline.engine.prefill import (
    EntradaMultimodalPreparada,
    _gemma_rmsnorm,
    carregar_lib_prefill,
    carregar_torre_visual_opcional,
    construir_lut_ple_fp8_bf16,
    corte_dentro_do_bloco,
    digest_midias_ate,
    preparar_entrada_multimodal,
)
from redline.engine.gpu_arch import (
    bytes_fp8_da_placa,
    carregar_biblioteca,
    limitar_alocador_torch,
    pasta_core_padrao_gpu,
    placa_ativa,
)
from redline.engine.midia_prefill import EmbeddingsPrompt
from redline.engine.vision_tower import montar_cos_sin_mrope_3d
from redline.engine.host_resources import (
    ESPERA_OCIOSO_S,
    CachePrefixoTier2RAM,
    CarregadorShardsParalelo,
    EntradaPrefixoRAM,
    IndiceLookupCompartilhadoCPU,
    PerfilRecursosHost,
    PoolPreprocessamentoCPU,
)


PASTA_MODELO_QWEN4_PADRAO = Path("./models/qwen4-35b-a3b-fp8")

NUM_CAMADAS_QWEN4 = 40
CAMADAS_QSA_QWEN4 = tuple(range(3, NUM_CAMADAS_QWEN4, 4))
CAMADAS_GDN_QWEN4 = tuple(i for i in range(NUM_CAMADAS_QWEN4) if i not in CAMADAS_QSA_QWEN4)
MAPA_INDICE_GDN_QWEN4 = {cam: idx for idx, cam in enumerate(CAMADAS_GDN_QWEN4)}

OCULTO_QWEN4 = 2048
HC_RAMOS = 4
HC_LARGURA_QWEN4 = OCULTO_QWEN4 * HC_RAMOS  # 8192
HC_LOWRANK_QWEN4 = 256

EXPERTS_QWEN4 = 256
TOPK_MOE_QWEN4 = 8
INTERMEDIARIO_MOE_QWEN4 = 512
MOE_RT_SHGU_LINHAS = (EXPERTS_QWEN4 + 1) + 2 * INTERMEDIARIO_MOE_QWEN4  # 257 + 1024 = 1281
MAX_L_DEC = 32
FALHA_NUMERICA_DECODE = "numerical fault: non-finite hidden state in decode"
MAX_R_DEC = 256

GDN_HV_QWEN4 = 32
GDN_D_QWEN4 = 128
GDN_CONV_C_QWEN4 = 8192       # 2048 Q + 2048 K + 4096 V
GDN_Z_DIM_QWEN4 = 4096        # 32 * 128
GDN_QKVZBA_QWEN4 = 12352      # 8192 + 4096 + 32 + 32

QSA_HQ_QWEN4 = 16
QSA_HKV_QWEN4 = 2
QSA_D_QWEN4 = 256
QSA_QKV_QWEN4 = 9216          # 4096 gate + 4096 q + 512 k + 512 v

PLE_COLUNAS_QWEN4 = 128
PLE_SHARDS_QWEN4 = 128
EOS_PLE = 248044

VOCAB_QWEN4 = 248320
CONTEXTO_MAXIMO_QWEN4 = 1048576

PAGINA_QSA = 16
RATIO_QSA = 4
PAGINA_COMPRIMIDA_QSA = 4
BUDGET_QSA_GRUPOS = 512       # 512 * 4 = 2048 tokens selecionados pelo indexer QSA
PAGINAS_POOL_QSA_TETO = 131072  # 131.072 páginas = 2.097.152 tokens (2M) 192 GiB
PAGINAS_FOLGA_DECODE_QSA = 32   # Folga amortizada em decode (+512 tokens/alocação -> paridade com Flash, 4× menos H2D de página em B=8)
RESERVA_POOL_FOLGA_DECODE_QSA = 32  # Páginas livres preservadas no pool sem disparar expulsão LRU por folga

CHUNK_PREFILL_QWEN4 = 16384
# @llmdoc Particionamento adaptativo A6 (`4096` com decode concorrente vs `16384` ocioso): troca intencional de justiça
#         de latência sob carga.
CHUNK_PREFILL_PREEMPTIVO_QWEN4_PADRAO = 4096
DECODE_PASSOS_POR_CHUNK_PREEMPTIVO_QWEN4_PADRAO = 6
A6_PASSOS_DECODE_MIN_ADAPTATIVO_QWEN4 = 4
A6_PASSOS_DECODE_MAX_ADAPTATIVO_QWEN4 = 16
A6_ORCAMENTO_DECODE_FRACAO_QWEN4_PADRAO = 0.45
PASSO_CKPT_MULTI_QWEN4 = CHUNK_PREFILL_QWEN4  # Checkpoints leves GDN+PLE a cada 16.384 tokens
FRONTEIRAS_CKPT_MULTI_CEDO_QWEN4 = (4096, 8192, 12288)
TETO_CKPTS_MULTI_POOL_PADRAO = 48             # 48 × ~61,6 MiB ≈ 2,95 GiB em pool pinado reciclável
TETO_CKPTS_MULTI_BYTES_PADRAO = 4 * 1024 * 1024 * 1024  # Teto rígido de 4 GiB para pool multi-checkpoint
BLOCO_COPIA_H2H_PAGINAS = 1024                # Bloco D2D (16 MiB/tensor) para Fork H2H sem pico de VRAM
BLOCO_COPIA_H2H_AVULSOS = BLOCO_COPIA_H2H_PAGINAS  # Teto por bloco de pares avulsos no fallback H2H sem CoW
LIMIAR_QSA_FLASH_CAUSAL = BUDGET_QSA_GRUPOS * RATIO_QSA  # 2048 (δ = 0 idêntico ao decode)
CHUNK_GDN_WY = 64
# @llmdoc Invariantes de grade canônica para deduplicação de blocos KV no Tier 2 RAM:
#         - `TAG_CAMINHO_DEDUP_PREFILL_QWEN4` (`c16384`): chunks completos de `16.384` desde `0`;
#         - `TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096` (`c4096`): chunks completos de `4.096` sob A6 preemptivo;
#         - `TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096_C16384` (`c4096_c16384`): 4×4096 em `[0, 16384)` seguidos de chunks
#           completos de `16.384` em `16384+`.
TAG_CAMINHO_DEDUP_PREFILL_QWEN4 = (
    f"qwen4_pre_c{CHUNK_PREFILL_QWEN4}_w{CHUNK_GDN_WY}_qsa{LIMIAR_QSA_FLASH_CAUSAL}"
)
TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096 = (
    f"qwen4_pre_c{CHUNK_PREFILL_PREEMPTIVO_QWEN4_PADRAO}_w{CHUNK_GDN_WY}_qsa{LIMIAR_QSA_FLASH_CAUSAL}"
)
TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096_C16384 = (
    f"qwen4_pre_c{CHUNK_PREFILL_PREEMPTIVO_QWEN4_PADRAO}_c{CHUNK_PREFILL_QWEN4}_w{CHUNK_GDN_WY}_qsa{LIMIAR_QSA_FLASH_CAUSAL}"
)

T_PASSO_MTP = 4
PASSOS_DRAFT_MTP = 3
T_PASSO_LOOKUP_T8 = 8
LOOKUP_K_MAX_T8 = 7
LOOKUP_MIN_PROPS_T8 = 5
LIMIAR_TOKENS_SALVAR_RAM = 512
TIER2_STAGING_SLOTS_GPU_PADRAO = 2
LIMIAR_PREFILL_CURTO_COALESCENCIA = 2048
ORCAMENTO_PREFILL_CURTO_COALESCENCIA = 4096
LIMIAR_PREFILL_CURTO_PRIORIDADE_QWEN4 = 4096
MAX_FURAFILA_CURTOS_POR_LONGO_QWEN4 = 8
LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4 = 1024
GDN_REPLAY_STRIDE_QWEN4 = 260
LM_HEAD_ARGMAX_BLOCOS = (VOCAB_QWEN4 + 511) // 512  # 485 blocos × 512 linhas = 248.320
LM_HEAD_PODA2_TILES = (VOCAB_QWEN4 + 15) // 16      # 15.520 tiles × 16 linhas = 248.320
PODA2_Q4_D_ADICOES = OCULTO_QWEN4 + 2               # 2050 adições no pior caminho FP32
PODA2_Q4_EPS = 2.0 ** -23
PODA2_Q4_GAMMA = (1.0 + PODA2_Q4_EPS) ** PODA2_Q4_D_ADICOES - 1.0
PODA2_Q4_FOLGA_COTA = 1.0 + 2.0 ** -20
PODA2_Q4_PISO_COTA = 2.0 ** -100
MAX_B_LOTE_QWEN4 = 8
BUCKETS_LOTE_QWEN4 = (1, 2, 3, 4, 5, 6, 7, 8)
DFLASH2_MAX_B_QWEN4_PADRAO = 2
QSA_DECODE_NSPLIT = 16
LIMIAR_STAGING_SHARD_BYTES = 512 * 1024 * 1024
LIMITE_DRAFT_PENDENTE_TOKENS = 256
LOOKUP_MIN_NGRAM = 5
LOOKUP_MAX_NGRAM = 16
# Tokens que o caminho rápido pode aceitar antes de o escalonador perguntar de novo ao controle: o passo de agora e o antecipado,
# cada um com o maior bloco (lookup e DFlash2, `T = 8`).
MARGEM_PASSO_UNICO_QWEN4 = 2 * T_PASSO_LOOKUP_T8


DFLASH2_AL_MIN_QWEN4_PADRAO = 0.0
DFLASH2_HISTERESE_PASSOS_MIN_PADRAO = 8
DFLASH2_EMA_AL_INICIAL = 5.0
DFLASH2_EMA_AL_PESO_ANT = 0.65
DFLASH2_EMA_AL_PESO_ATUAL = 0.35
DFLASH2_REHABILITAR_COOLDOWN_BASE_PADRAO = 24
DFLASH2_REHABILITAR_COOLDOWN_MAX_PADRAO = 96
DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO = 6
DFLASH2_TAPS_PEND_CAP_PADRAO = 512
DFLASH2_MIN_NOVOS_REATIVAR_PADRAO = 64


def _interpretar_flag_bool_qwen4(nome_env: str, valor: Any = None, *, padrao: bool = False) -> bool:
    """Interpreta uma flag booleana de ambiente do Qwen4 em modo fail-loud.

    @param nome_env Nome da variável de ambiente.
    @param valor Sobrescrita explícita opcional (`None` lê `os.environ.get(nome_env)`).
    @param padrao Valor booleano padrão quando a variável está ausente ou vazia.
    @return Booleano validado.
    @throws ValueError Se o valor informado não pertencer ao conjunto booleano aceito.
    @llmdoc Rejeita valores ambíguos (fail-loud), alinhado a `_interpretar_flag_bool_flash`.
    """
    bruto = os.environ.get(nome_env) if valor is None else valor
    if bruto is None:
        return bool(padrao)
    if isinstance(bruto, bool):
        return bruto
    texto = str(bruto).strip().lower()
    if texto == "":
        return bool(padrao)
    if texto in ("1", "true", "sim", "yes", "on"):
        return True
    if texto in ("0", "false", "nao", "não", "no", "off"):
        return False
    raise ValueError(
        f"{nome_env} invalid: {bruto!r} (expected 1/true/sim/yes/on or 0/false/nao/no/off)"
    )


def _ler_dflash2_max_b_qwen4(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud o teto de lote `MK_QWEN4_DFLASH2_MAX_B` (`1..8`, padrão `2`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `MK_QWEN4_DFLASH2_MAX_B`).
    @return Inteiro em `1..MAX_B_LOTE_QWEN4` definindo o maior bucket `B` roteado ao Mega-Grafo DFlash2.
    @throws ValueError Se o valor informado não for inteiro válido em `1..8`.
    @llmdoc Roteamento híbrido adaptativo: em `B <= 2` usa Mega-Grafo DFlash2 `T=8` (`L <= 16`) com sonda de 1 passo e
            histerese; em lotes maiores usa MTP3 `T=4`. Os kernels aceitam até 16 linhas: um teto que leve `B * T` acima
            disso falha ao montar o grafo.
    """
    bruto = os.environ.get("MK_QWEN4_DFLASH2_MAX_B", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_MAX_B_QWEN4_PADRAO
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(f"MK_QWEN4_DFLASH2_MAX_B invalid: {bruto!r} (expected integer in 1..{MAX_B_LOTE_QWEN4}).") from exc
    if not (1 <= val <= MAX_B_LOTE_QWEN4):
        raise ValueError(f"MK_QWEN4_DFLASH2_MAX_B out of range [1, {MAX_B_LOTE_QWEN4}]: {val}.")
    return val


def _ler_dflash2_al_min_qwen4(bruto_env: str | None = None) -> float:
    """Resolve e valida fail-loud o limiar de histerese `MK_QWEN4_DFLASH2_AL_MIN`.

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `MK_QWEN4_DFLASH2_AL_MIN`).
    @return Float finito em `[0.0, 8.0]` (`0.0` desativa a histerese para A/B puro).
    @throws ValueError Se o valor informado não for numérico finito em `[0.0, 8.0]`.
    @llmdoc Histerese adaptativa lossless (`DFlash2 T=8 <-> MTP3 T=4`): rebaixa prosa e baixa aceitação
            (`ema < 3.8`) após `DFLASH2_HISTERESE_PASSOS_MIN` passos para MTP3 com Overlap, preservando
            DFlash2 em código (`AL >= 4.0`) e raciocínio.
    """
    bruto = os.environ.get("MK_QWEN4_DFLASH2_AL_MIN", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_AL_MIN_QWEN4_PADRAO
    try:
        val = float(bruto)
    except ValueError as exc:
        raise ValueError(f"MK_QWEN4_DFLASH2_AL_MIN invalid: {bruto!r} (expected float in [0.0, 8.0]).") from exc
    if not math.isfinite(val) or not (0.0 <= val <= 8.0):
        raise ValueError(f"MK_QWEN4_DFLASH2_AL_MIN out of range [0.0, 8.0]: {val}.")
    return val


def _ler_dflash2_histerese_passos_min(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud o mínimo de passos `DFLASH2_HISTERESE_PASSOS_MIN` (`>= 1`, padrão `8`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_HISTERESE_PASSOS_MIN`).
    @return Inteiro `>= 1` definindo quantos passos DFlash2 executar antes de permitir rebaixamento.
    @throws ValueError Se o valor informado não for inteiro `>= 1`.
    @llmdoc Janela de estabilização limpa (`8` passos) longa o suficiente para atravessar cabeçalhos/introduções
            curtas de código e raciocínio sem rebaixamento prematuro, rebaixando prosa sustentada no 8º passo.
    """
    bruto = os.environ.get("DFLASH2_HISTERESE_PASSOS_MIN", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_HISTERESE_PASSOS_MIN_PADRAO
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(f"DFLASH2_HISTERESE_PASSOS_MIN invalid: {bruto!r} (expected integer >= 1).") from exc
    if val < 1:
        raise ValueError(f"DFLASH2_HISTERESE_PASSOS_MIN out of range [1, +inf): {val}.")
    return val


def _ler_dflash2_rehabilitar_cooldown_base(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud o cooldown base `DFLASH2_REHABILITAR_COOLDOWN_BASE` (`>= 0`, padrão `24`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_REHABILITAR_COOLDOWN_BASE`).
    @return Inteiro `>= 0` (`0` desativa re-habilitação contínua, preservando rebaixamento de mão única).
    @throws ValueError Se o valor informado não for inteiro `>= 0`.
    @llmdoc Backoff exponencial em passos MTP3 (`48 -> 96 -> 192` com padrão `48`) antes de re-sondar
            DFlash2 quando um slot foi rebaixado na prosa inicial (ex.: `<think>` do Claude Code) e depois
            entra em código/matemática.
    """
    bruto = os.environ.get("DFLASH2_REHABILITAR_COOLDOWN_BASE", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_REHABILITAR_COOLDOWN_BASE_PADRAO
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(
            f"DFLASH2_REHABILITAR_COOLDOWN_BASE invalid: {bruto!r} (expected integer >= 0)."
        ) from exc
    if val < 0:
        raise ValueError(f"DFLASH2_REHABILITAR_COOLDOWN_BASE out of range [0, +inf): {val}.")
    return val


def _ler_dflash2_rehabilitar_sonda_passos(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud a janela de sonda `DFLASH2_REHABILITAR_SONDA_PASSOS` (`>= 1`, padrão `6`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_REHABILITAR_SONDA_PASSOS`).
    @return Inteiro `>= 1` definindo quantos passos DFlash2 executar em cada re-sonda antes de decidir manter ou rebaixar.
    @throws ValueError Se o valor informado não for inteiro `>= 1`.
    @llmdoc Janela curta (`4` passos) com média exata sem viés inicial: limita o custo em prosa pura longa a
            ~1-2%, enquanto mantém 100% do ganho assim que o slot entra em código/raciocínio.
    """
    bruto = os.environ.get("DFLASH2_REHABILITAR_SONDA_PASSOS", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(
            f"DFLASH2_REHABILITAR_SONDA_PASSOS invalid: {bruto!r} (expected integer >= 1)."
        ) from exc
    if val < 1:
        raise ValueError(f"DFLASH2_REHABILITAR_SONDA_PASSOS out of range [1, +inf): {val}.")
    return val


def _ler_dflash2_min_novos_reativar(bruto_env: str | None = None) -> int:
    """Resolve e valida fail-loud o mínimo de tokens novos `DFLASH2_MIN_NOVOS_REATIVAR` (`>= 0`, padrão `64`).

    @param bruto_env Sobrescrita opcional para testes (quando `None`, lê `DFLASH2_MIN_NOVOS_REATIVAR`).
    @return Inteiro `>= 0` (`0` desativa reativação curta, exigindo `inicio_pos==0`, rewind exato ou `novos >= W`).
    @throws ValueError Se o valor informado não for inteiro `>= 0`.
    @llmdoc Em turnos multi-turn após Tier-2/Fork/B>=3 ou rewind profundo onde `novos < 2048`, permite reativar
            o DFlash2 100% lossless com `dflash2_pos_base = inicio_pos` (posição relativa 0), lendo estritamente
            os `novos` tokens frescos recém-prefillados sem nenhum slot antigo no anel SWA.
    """
    bruto = os.environ.get("DFLASH2_MIN_NOVOS_REATIVAR", "") if bruto_env is None else str(bruto_env)
    bruto = bruto.strip()
    if not bruto:
        return DFLASH2_MIN_NOVOS_REATIVAR_PADRAO
    try:
        val = int(bruto)
    except ValueError as exc:
        raise ValueError(
            f"DFLASH2_MIN_NOVOS_REATIVAR invalid: {bruto!r} (expected integer >= 0)."
        ) from exc
    if val < 0:
        raise ValueError(f"DFLASH2_MIN_NOVOS_REATIVAR out of range [0, +inf): {val}.")
    return val


def _resolver_flags_dflash2_qwen4_env(
    log_fn: Callable[[str], None] | None = None,
) -> tuple[bool, bool]:
    """Resolve e valida `MK_QWEN4_DFLASH2` (`0` | `1` | `auto`) e `MK_QWEN4_DFLASH2_SONDA_1PASSO` a partir do ambiente.

    @param log_fn Callback opcional de log para registrar o resultado da auto-detecção em `MK_QWEN4_DFLASH2=auto`.
    @return Tupla `(usar_dflash2, sonda_rapida_1passo)`.
    @throws ValueError Se `MK_QWEN4_DFLASH2` ou `MK_QWEN4_DFLASH2_SONDA_1PASSO` contiverem valores inválidos.
    @llmdoc Em modo `auto`, consulta `resolver_caminho_checkpoint_dflash2("qwen4")` (que exige `config.json` e
            `model.safetensors`), ativando o DFlash2 quando um checkpoint íntegro existe e mantendo MTP3 em
            `FileNotFoundError`.
    """
    modo_df_q4 = os.environ.get("MK_QWEN4_DFLASH2", "0").strip().lower()
    if modo_df_q4 in ("", "0", "false", "nao", "não", "no", "off"):
        usar_dflash2 = False
    elif modo_df_q4 in ("1", "true", "sim", "yes", "on"):
        usar_dflash2 = True
    elif modo_df_q4 == "auto":
        from redline.engine.dflash2_draft import resolver_caminho_checkpoint_dflash2

        try:
            ckpt_auto = resolver_caminho_checkpoint_dflash2("qwen4")
            usar_dflash2 = True
            if log_fn is not None:
                log_fn(f"[engine-q4] MK_QWEN4_DFLASH2=auto: checkpoint detected at {ckpt_auto}.")
        except FileNotFoundError:
            usar_dflash2 = False
            if log_fn is not None:
                log_fn("[engine-q4] MK_QWEN4_DFLASH2=auto: no DFlash2 checkpoint found; keeping MTP3.")
    else:
        raise ValueError(f"MK_QWEN4_DFLASH2 invalid: {modo_df_q4!r} (expected 0, 1 or auto).")

    sonda_1passo = _interpretar_flag_bool_qwen4("MK_QWEN4_DFLASH2_SONDA_1PASSO", padrao=False)
    return usar_dflash2, sonda_1passo


@dataclass
class _StagingDFlash2Qwen4:
    """Buffers pinned estáticos de staging H2D/D2H do Mega-Grafo DFlash2 `(B, T)` no Qwen4 (0 alocações por passo)."""

    B: int
    T: int
    h_slot_ids: Any
    np_slot_ids: Any
    h_temps: Any
    np_temps: Any
    h_greedy_mask: Any
    np_greedy_mask: Any
    h_top_p: Any
    np_top_p: Any
    h_top_k: Any
    np_top_k: Any
    h_min_p: Any
    np_min_p: Any
    h_ancora_ini: Any
    np_ancora_ini: Any
    h_pos_bloco_ini: Any
    np_pos_bloco_ini: Any
    h_pos_ctx_ini: Any
    np_pos_ctx_ini: Any
    h_n_acc_ini: Any
    np_n_acc_ini: Any
    h_tokens_aceitos: Any
    np_tokens_aceitos: Any
    h_num_aceitos: Any
    np_num_aceitos: Any
    mv_num_aceitos: Any
    h_erro_verif: Any
    np_erro_verif: Any
    mv_erro_verif: Any
    h_ids_bloco_out: Any
    np_ids_bloco_out: Any
    h_erro_topk: Any
    np_erro_topk: Any
    mv_erro_topk: Any
    h_pacote_d2h: Any = None
    ultima_chave_params: tuple[Any, ...] | None = None
    ultima_chave_rapida_b1: tuple[Any, ...] | None = None
    ultimo_algum_temp: bool = False
    ultima_assinatura_bloco: tuple[tuple[int, int, int], ...] | None = None
    view_aceitos_gpu: Any = None
    ref_aceitos_gpu_base: Any = None


def _normalizar_top_k_u32(top_k: Any, vocab: int = VOCAB_QWEN4) -> int:
    """Normaliza `top_k` antes de converter para `uint32` na ABI HIP (sem wrap `2^32`).

    @param top_k Limite inteiro `>= 0` (`0` = desabilitado; não-booleano).
    @param vocab Tamanho do vocabulário (`> 0`).
    @return Inteiro em `[0, vocab - 1]` (`0` quando `top_k <= 0` ou `top_k >= vocab`).
    @throws ValueError Se `top_k` for booleano, não inteiro ou negativo.
    @llmdoc Garante que nenhum valor negativo ou `>= vocab` sofra wrap para `uint32` no kernel GPU.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
        raise ValueError(f"top_k must be an integer >= 0, got {top_k!r}")
    top_k_i = int(top_k)
    if top_k_i < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k_i}")
    if top_k_i == 0 or top_k_i >= int(vocab):
        return 0
    return top_k_i


def _validar_filtros_extras_amostragem(
    top_k: Any = 0,
    min_p: Any = 0.0,
    *,
    vocab: int = VOCAB_QWEN4,
) -> tuple[int, float]:
    """Valida filtros opcionais `top_k` e `min_p` de amostragem antes de admitir ou empacotar na GPU.

    @param top_k Limite inteiro `>= 0` (`0` ou `>= vocab` normalizado para `0`).
    @param min_p Piso relativo finito em `[0.0, 1.0)` (`0.0` = desabilitado).
    @param vocab Tamanho do vocabulário para normalização de `top_k`.
    @return Tupla sanitizada `(top_k_norm, min_p_float)`.
    @throws ValueError Se `top_k` ou `min_p` forem de tipo inválido, não finitos ou fora da faixa.
    @llmdoc Complementa `_validar_parametros_amostragem` garantindo normalização segura de `top_k` antes de `u32`.
    """
    top_k_norm = _normalizar_top_k_u32(top_k, vocab=vocab)
    if isinstance(min_p, bool) or not isinstance(min_p, (int, float, np.number)):
        raise ValueError(f"min_p must be a finite number in [0.0, 1.0), got {min_p!r}")
    min_p_f = float(min_p)
    if not math.isfinite(min_p_f) or min_p_f < 0.0 or min_p_f >= 1.0:
        raise ValueError(f"min_p must be finite in [0.0, 1.0), got {min_p!r}")
    return top_k_norm, min_p_f


def _validar_presence_penalty(presence_penalty: Any = 0.0) -> float:
    """Valida e normaliza `presence_penalty` como número finito em `[-2.0, 2.0]`.

    @param presence_penalty Penalidade aditiva aplicada uma única vez por token já gerado na requisição.
    @return Float finito em `[-2.0, 2.0]` (com `-0.0` normalizado para `0.0`).
    @throws ValueError Se booleano, não numérico, overflow, não finito ou fora de `[-2.0, 2.0]`.
    @llmdoc Fail-loud alinhado ao contrato OpenAI/Anthropic/vLLM antes de admitir a requisição na GPU.
    """
    if isinstance(presence_penalty, bool) or not isinstance(presence_penalty, (int, float, np.number)):
        raise ValueError(f"presence_penalty must be a finite number in [-2.0, 2.0], got {presence_penalty!r}")
    try:
        pp_f = float(presence_penalty)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"presence_penalty invalid: {presence_penalty!r}") from exc
    if not math.isfinite(pp_f) or pp_f < -2.0 or pp_f > 2.0:
        raise ValueError(f"presence_penalty must be in [-2.0, 2.0], got {presence_penalty!r}")
    return 0.0 if pp_f == 0.0 else pp_f


def _resolver_presence_penalty_padrao_env(*, raciocinio_ativo: bool = True) -> float:
    """Lê eventual padrão de `presence_penalty` nas variáveis de ambiente `REDLINE_PRESENCE_PENALTY*` (padrão `0.0`).

    @param raciocinio_ativo `True` para modo Thinking; `False` para modo Non-thinking.
    @return Valor validado em `[-2.0, 2.0]`.
    @throws ValueError Se a variável de ambiente estiver definida com valor inválido.
    @llmdoc Alinhado à precedência de `base.resolver_presence_penalty_padrao`: checa primeiro a env específica
            do modo (`REDLINE_PRESENCE_PENALTY_THINKING` / `REDLINE_PRESENCE_PENALTY_NON_THINKING`) e depois
            `REDLINE_PRESENCE_PENALTY`; sem env definida, retorna `0.0` na IPC direta do worker (a camada HTTP
            aplica o default oficial `1.5` no modo Non-thinking).
    """
    chave_modo = "REDLINE_PRESENCE_PENALTY_THINKING" if raciocinio_ativo else "REDLINE_PRESENCE_PENALTY_NON_THINKING"
    for nome_env in (chave_modo, "REDLINE_PRESENCE_PENALTY"):
        bruto = os.environ.get(nome_env)
        if bruto is not None and bruto.strip() != "":
            try:
                num = float(bruto.strip())
            except ValueError as exc:
                raise ValueError(f"{nome_env} invalid: {bruto!r} (expected number in [-2.0, 2.0])") from exc
            return _validar_presence_penalty(num)
    return 0.0


def _aplicar_presence_penalty_logits(
    torch_mod: Any,
    logits_f: Any,
    presence_penalty: float,
    tokens_vistos: Any,
    drafts: Sequence[int] | None = None,
    *,
    arredondar_bf16: bool = False,
) -> Any:
    """Aplica `presence_penalty` exata (`logits[v] -= p` uma única vez por token presente) em 1D `[V]` ou 2D `[L, V]`.

    @param torch_mod Módulo PyTorch ativo.
    @param logits_f Tensor FP32 `[VOCAB]` ou `[L, VOCAB]` já validado quanto a `NaN`/`+Inf`.
    @param presence_penalty Penalidade finita em `[-2.0, 2.0]`; `0.0` retorna `logits_f` intacto (0 alocações).
    @param tokens_vistos Coleção/conjunto de IDs de tokens já gerados antes dos `drafts` deste passo.
    @param drafts Lista opcional `[d_0, ..., d_{L-2}]` para verificação especulativa `2D` (`L = len(drafts) + 1`):
                  a linha `k` penaliza exatamente `S_0 ∪ {d_0, ..., d_{k-1}}` (1× por token único, `δ = 0`).
    @param arredondar_bf16 Quando `True` (logits originais em BF16), arredonda os logits penalizados em BF16 RNE
                           (`.to(bfloat16).to(float32)`), garantindo paridade 0-ULP bit-exata com
                           `mk_q4_aplicar_presence_penalty_lote_bf16` para qualquer `presence_penalty in [-2, 2]`.
    @return Tensor FP32 com `presence_penalty` aplicada (clonado para nunca mutar buffer compartilhado).
    @llmdoc Preserva exatamente a semântica OpenAI/vLLM (penalidade binária por presença, nunca proporcional à
            frequência) tanto em `T=1` quanto em verificação especulativa `T=4`/`T=8`, usada no caminho fora do
            Mega-Grafo; quando os kernels nativos HIP estão presentes no `.so`, o Mega-Grafo `B=1..8` e o DFlash2
            aplicam `presence_penalty` diretamente em GPU sobre `_buf_presenca_bits_gpu` (0 overhead quando
            `presence_penalty == 0.0`).
    """
    pp = _validar_presence_penalty(presence_penalty)
    if pp == 0.0:
        return logits_f
    vocab = int(logits_f.shape[-1])
    vistos_set = {int(tid) for tid in (tokens_vistos or ()) if 0 <= int(tid) < vocab}
    drafts_seq = list(drafts) if drafts is not None else []
    if not vistos_set and not drafts_seq:
        return logits_f
    saida = logits_f.clone()

    def _sub_pen(valores: Any) -> Any:
        res = valores - pp
        return res.to(torch_mod.bfloat16).to(torch_mod.float32) if arredondar_bf16 else res

    if saida.ndim == 1:
        if vistos_set:
            idx_t = torch_mod.tensor(sorted(vistos_set), dtype=torch_mod.long, device=saida.device)
            saida[idx_t] = _sub_pen(saida[idx_t])
        return saida
    n_linhas = int(saida.shape[0])
    if vistos_set:
        idx_t = torch_mod.tensor(sorted(vistos_set), dtype=torch_mod.long, device=saida.device)
        saida[:, idx_t] = _sub_pen(saida[:, idx_t])
    if drafts_seq and n_linhas > 1:
        vistos_acum = set(vistos_set)
        for k, dk in enumerate(drafts_seq):
            if k + 1 >= n_linhas:
                break
            dk_i = int(dk)
            if 0 <= dk_i < vocab and dk_i not in vistos_acum:
                vistos_acum.add(dk_i)
                saida[k + 1 :, dk_i] = _sub_pen(saida[k + 1 :, dk_i])
    return saida


def _empacotar_params_amostragem_req(
    temperatura: float,
    top_p: float = 0.95,
    top_k: int = 0,
    min_p: float = 0.0,
    *,
    usar_spec: bool = True,
    vocab: int = VOCAB_QWEN4,
    seed64: int | None = None,
    contexto_max: int = 0,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Empacota os 8 `uint32` de controle por requisição para `mk_q4_amostrar_leviathan_preparar_draft_lote`.

    @param temperatura Temperatura finita (`<= 0.0` ou `top_p <= 0.0` ativa modo greedy na faixa).
    @param top_p Nucleus sampling finito em `[0.0, 1.0]`.
    @param top_k Filtro inteiro `>= 0` normalizado antes de `u32` (`0` quando `<= 0` ou `>= vocab`).
    @param min_p Filtro relativo finito em `[0.0, 1.0)`.
    @param usar_spec Se `True`, habilita verificação especulativa `T=4` (bit 1 de `modo_flags`); se `False`, `aceitos=1`.
    @param vocab Tamanho do vocabulário (`VOCAB_QWEN4`).
    @param seed64 Semente 64-bit opcional; quando omitida gera `random.getrandbits(64)` fresco a cada passo.
    @param contexto_max Limite máximo de contexto (`> 0` ativa clamp `pos_draft_* <= contexto_max - 1` no consolidador GPU).
    @return Tupla `(modo_flags, inv_temp_u32, top_p_u32, min_p_u32, top_k_u32, seed_lo, seed_hi, ctx_max_u32)`.
    @llmdoc Permite misturar requisições greedy e `temp > 0` no mesmo Mega-Grafo `B = 1..8` com 32 B/vaga
            e zero recaptura de HIP Graph ao variar `temperatura`, `top_p`, `top_k`, `min_p` ou RNG.
            Quando `contexto_max > 0`, `params[7]` limita `pos_draft_sync/s1/s2` a `[0, contexto_max - 1]` preservando ABI v15.
    """
    _, temp_f, top_p_f = _validar_parametros_amostragem(0, temperatura, top_p)
    top_k_u32, min_p_f = _validar_filtros_extras_amostragem(top_k, min_p, vocab=vocab)
    ctx_u32 = max(0, int(contexto_max)) & 0xFFFFFFFF
    bit_spec = 2 if usar_spec else 0
    if temp_f <= 0.0 or top_p_f <= 0.0:
        return (bit_spec, 0, 0, 0, 0, 0, 0, ctx_u32)
    inv_temp = 1.0 / max(temp_f, 1e-5)
    inv_temp_u32 = struct.unpack("<I", struct.pack("<f", inv_temp))[0]
    top_p_u32 = struct.unpack("<I", struct.pack("<f", top_p_f))[0]
    min_p_u32 = struct.unpack("<I", struct.pack("<f", min_p_f))[0]
    s64 = (random.getrandbits(64) if seed64 is None else int(seed64)) & 0xFFFFFFFFFFFFFFFF
    return (1 | bit_spec, inv_temp_u32, top_p_u32, min_p_u32, top_k_u32, s64 & 0xFFFFFFFF, (s64 >> 32) & 0xFFFFFFFF, ctx_u32)


def _f32_acima_q4(torch: Any, x64: Any) -> Any:
    """Converte tensor `float64` para `float32` arredondado rigorosamente para cima (`>= x64`).

    @param torch Módulo torch.
    @param x64 Tensor `float64` com valores finitos não negativos.
    @return Tensor `float32` cujo valor em `float64` é garantidamente `>= x64`.
    @llmdoc Usado na geração da cota matemática rigorosa da CABECA-PODA (`poda2 INT8 exata`).
    """
    f32 = x64.to(dtype=torch.float32)
    abaixo = f32.to(dtype=torch.float64) < x64
    return torch.where(abaixo, torch.nextafter(f32, torch.full_like(f32, float("inf"))), f32)


def _gerar_poda2_lm_head_q4(torch: Any, w_lm: Any, *, bloco: int = 16384) -> dict[str, Any] | None:
    """Gera em `float64` a cópia `int8`, escalas e cotas rigorosas de `lm_head.weight` para `poda2` exata.

    @param torch Módulo torch.
    @param w_lm Tensor `lm_head.weight` BF16 `[V, 2048]` (em GPU ou CPU).
    @param bloco Quantidade de linhas processadas por fatia `float64` para limitar memória temporária.
    @return Dicionário `{"q8": int8 [V, 2048], "escala": float32 [V], "cota": float32 [V]}` no mesmo dispositivo
            de `w_lm`, ou `None` se `w_lm` tiver forma/dtype fora do contrato ou contiver valor não finito.
    @llmdoc Implementa o mesmo teorema de Cauchy-Schwarz de `redline/engine/poda2_lm_head.py` adaptado para
            `K = 2048` (`d = 2050`), garantindo argmax 100% bit-idêntico ao `lm_head` BF16 com 2× menos HBM3.
    """
    if w_lm.ndim != 2 or int(w_lm.shape[1]) != OCULTO_QWEN4 or w_lm.dtype != torch.bfloat16:
        return None
    vocab = int(w_lm.shape[0])
    if vocab <= 0:
        return None
    dev = w_lm.device
    q8 = torch.empty((vocab, OCULTO_QWEN4), dtype=torch.int8, device=dev)
    escala = torch.empty((vocab,), dtype=torch.float32, device=dev)
    cota = torch.empty((vocab,), dtype=torch.float32, device=dev)
    for ini in range(0, vocab, bloco):
        fim = min(vocab, ini + bloco)
        w = w_lm[ini:fim].to(dtype=torch.float64)
        if not bool(torch.isfinite(w).all()):
            return None
        s = (w.abs().amax(dim=1) / 127.0).to(dtype=torch.float32)
        s64 = s.to(dtype=torch.float64)
        q = torch.where(
            s64[:, None] > 0.0,
            (w / s64.clamp_min(1e-300)[:, None]).round().clamp(-127.0, 127.0),
            torch.zeros_like(w),
        )
        erro = (w - s64[:, None] * q).norm(dim=1)
        nw = w.norm(dim=1)
        nq = q.norm(dim=1)
        c64 = (
            (erro + PODA2_Q4_GAMMA * (nw + s64 * nq)) * PODA2_Q4_FOLGA_COTA * (1.0 + 1e-9)
            + PODA2_Q4_PISO_COTA
        )
        q8[ini:fim] = q.to(dtype=torch.int8)
        escala[ini:fim] = s
        cota[ini:fim] = _f32_acima_q4(torch, c64)
    return {
        "q8": q8.contiguous(),
        "escala": escala.contiguous(),
        "cota": cota.contiguous(),
    }


def _shuffle_fp8_16x16_lote(peso_u8_3d: Any) -> Any:
    """Reordena em lote matrizes FP8 `[B, N, K]` (`uint8`) para o layout `shuffle16x16` de `gemm_fp8.h`.

    @param peso_u8_3d Tensor PyTorch `uint8` 3D de forma `(B, N, K)` com `N % 16 == 0` e `K % 32 == 0`.
    @return Tensor PyTorch contíguo `uint8` de forma `(B, N, K)` no layout `indice_aiter_16x16`.
    @throws ValueError Se o tensor não for 3D ou violar o alinhamento `N % 16 == 0` e `K % 32 == 0`.
    @llmdoc Aplica exatamente a mesma permutação de `_shuffle_fp8_16x16` sobre o eixo 0 (`100%` bit-idêntica
            para cada fatia `b in 0..B-1`), eliminando milhares de lançamentos minúsculos na carga dos experts MoE.
    """
    if peso_u8_3d.ndim != 3:
        raise ValueError(f"batched shuffle16x16 requires a 3D tensor, got {tuple(peso_u8_3d.shape)}")
    lote, linhas, colunas = int(peso_u8_3d.shape[0]), int(peso_u8_3d.shape[1]), int(peso_u8_3d.shape[2])
    if linhas % 16 != 0 or colunas % 32 != 0:
        raise ValueError(
            f"batched shuffle16x16 requires N%16==0 and K%32==0, got ({lote}, {linhas}, {colunas})"
        )
    return (
        peso_u8_3d.contiguous()
        .view(lote, linhas // 16, 16, colunas // 32, 2, 16)
        .permute(0, 1, 3, 4, 2, 5)
        .contiguous()
        .view(lote, linhas, colunas)
    )


def _criar_mv_tokens_u32(tokens: Any) -> memoryview:
    """Constrói `memoryview` 1D de `uint32` (`array.array('I')`) para comparação `memcmp` zero-copy em C.

    @param tokens Sequência de IDs de tokens não negativos (`0..2^32-1`) ou `memoryview` `'I'` 1D contíguo.
    @return `memoryview` 1D (`format == 'I'`) pronto para fatiamento O(1) sem alocação e `==` via `memcmp` em C.
    @llmdoc Elimina alocações `list`/`tuple` sob `_trava_gpu` em `_selecionar_slot` (A4).
    """
    if (
        isinstance(tokens, memoryview)
        and tokens.format == "I"
        and tokens.ndim == 1
        and tokens.c_contiguous
    ):
        return tokens
    return memoryview(array.array("I", tokens))


def _clonar_array_tokens_u32(tokens: Any, *, mv_origem: memoryview | None = None) -> array.array:
    """Cria `array.array('I')` independente copiando via `memcpy` (`cast('B')`) quando `mv_origem` já existe.

    @param tokens Sequência de IDs de tokens (fallback quando `mv_origem` é `None`).
    @param mv_origem `memoryview` `'I'` 1D contíguo opcional para cópia direta em C sem boxing Python.
    @return Nova instância independente de `array.array('I')` segura para `extend()` posterior no slot.
    @llmdoc Garante isolamento entre `tokens_em_cache_arr` mutável no decode e views imutáveis de checkpoints/prompts.
    """
    if (
        mv_origem is not None
        and isinstance(mv_origem, memoryview)
        and mv_origem.format == "I"
        and mv_origem.ndim == 1
        and mv_origem.c_contiguous
    ):
        arr = array.array("I")
        arr.frombytes(mv_origem.cast("B"))
        return arr
    return array.array("I", tokens)


@dataclass
class CheckpointGDNPLEQwen4:
    """Snapshot leve de estado recorrente GDN+conv+PLE (`~61,6 MiB`) em uma fronteira alinhada (`16k` ou `ckpt_prompt`).

    @llmdoc Armazena estados GDN (`estado_S` e `conv_state` das 30 camadas), PLE (`ple_conv_state` e
            `ple_ngram_state`) e `h_alvo` em buffers CPU pinados reciclados por `PoolCheckpointsGDNPLE`.
            Mantém `em_uso_fork`, `invalidado` e `mv_tokens` (`memoryview` `uint32` zero-copy para comparação
            `memcmp` sob `_trava_gpu` em `_selecionar_slot`, A4).
    """

    pos_tokens: int
    tokens: Sequence[int]
    estados_cpu: dict[str, Any]
    h_alvo: Any | None
    digest_midia: bytes = b""
    mrope_delta: int = 0
    evento_copia: Any | None = None
    evento_leitura_fork: Any | None = None
    criado_em: float = field(default_factory=time.monotonic)
    em_uso_fork: int = 0
    invalidado: bool = False
    do_pool: bool = True
    bytes_estimados: int = 0
    pos_prefill_puro: int = 0
    tag_prefill_puro: str = ""
    refcount: int = 1
    mv_tokens: memoryview | None = field(default=None, repr=False)
    _tokens_ref: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Inicializa `mv_tokens` (`memoryview` `uint32`) uma única vez na construção do checkpoint."""
        if self.mv_tokens is None:
            self.mv_tokens = _criar_mv_tokens_u32(self.tokens)
        self._tokens_ref = self.tokens

    def obter_mv_tokens(self) -> memoryview:
        """Retorna `mv_tokens` (`memoryview` `uint32`) em O(1) zero-copy para comparação `memcmp` em C.

        @return `memoryview` 1D de `uint32` sincronizado com `self.tokens`.
        @llmdoc Se algum chamador substituir `self.tokens` após a construção, reconstrói a view uma única vez.
        """
        if (
            self.mv_tokens is not None
            and self._tokens_ref is self.tokens
            and len(self.mv_tokens) == len(self.tokens)
        ):
            return self.mv_tokens
        self.mv_tokens = _criar_mv_tokens_u32(self.tokens)
        self._tokens_ref = self.tokens
        return self.mv_tokens


@dataclass
class _PlanoForkH2HQwen4:
    """Plano imutável de Fork H2H (Device-to-Device de páginas QSA + restauração de checkpoint GDN+PLE).

    @llmdoc Captura `geracao_origem`, `paginas_origem_snapshot` e referencia o `CheckpointGDNPLEQwen4` fixado
            (`em_uso_fork += 1`) sob `_trava_gpu` no momento de `_selecionar_slot`, permitindo validar se o slot
            origem sofreu mutação/reset antes da cópia D2D e degradar com segurança via `LookupError`.
    """

    slot_origem: EstadoSlotQwen4
    geracao_origem: int
    pos_tokens: int
    num_paginas: int
    paginas_origem_snapshot: tuple[int, ...]
    ckpt: CheckpointGDNPLEQwen4
    digest_midia: bytes = b""
    mrope_delta: int = 0


class PoolCheckpointsGDNPLE:
    """Pool pinado reciclável com teto explícito para checkpoints leves GDN+conv+PLE (`~61,6 MiB` cada).

    @llmdoc Evita fragmentação no `CachingHostAllocator` do PyTorch ao reciclar conjuntos idênticos de buffers
            CPU (`pin_memory=True` em GPU, CPU normal em testes) respeitando teto estrito de entradas e bytes.
    """

    def __init__(
        self,
        *,
        max_entradas: int = TETO_CKPTS_MULTI_POOL_PADRAO,
        max_bytes: int = TETO_CKPTS_MULTI_BYTES_PADRAO,
    ) -> None:
        """Inicializa o pool reciclável de checkpoints GDN+PLE.

        @param max_entradas Número máximo de conjuntos de buffers simultaneamente alocados (`>= 0`).
        @param max_bytes Teto máximo em bytes de RAM do host alocados pelo pool (`>= 0`).
        @return None
        @llmdoc Com `max_entradas == 0` ou `max_bytes == 0`, desabilita o pool de multi-checkpoints de forma limpa.
        """
        self.max_entradas = max(0, int(max_entradas))
        self.max_bytes = max(0, int(max_bytes))
        self._trava = threading.Lock()
        self._livres: list[tuple[dict[str, Any], int]] = []
        self._alocados_entradas: int = 0
        self._bytes_alocados: int = 0
        self._capturas: int = 0
        self._reciclagens: int = 0
        self._evictions: int = 0

    @staticmethod
    def _assinatura_fontes(fontes: dict[str, Any]) -> tuple[tuple[str, tuple[int, ...], Any], ...]:
        """Calcula assinatura estrutural `(nome, shape, dtype)` ordenada para validação de reuso no pool.

        @param fontes Mapa `{nome_estado: tensor}` fonte.
        @return Tupla ordenada comparável de chaves, formas e dtypes.
        @llmdoc Garante que um conjunto reciclado só seja reutilizado se todas as formas e dtypes forem idênticos.
        """
        return tuple(sorted((k, tuple(int(d) for d in v.shape), v.dtype) for k, v in fontes.items()))

    @staticmethod
    def _custo_fontes_bytes(fontes: dict[str, Any]) -> int:
        """Calcula o tamanho total em bytes de um mapa `{nome_estado: tensor}`.

        @param fontes Mapa de tensores GDN/PLE.
        @return Total em bytes (`>= 0`).
        @llmdoc Contabiliza o consumo exato de cada checkpoint contra `self.max_bytes`.
        """
        total = 0
        for v in fontes.values():
            total += int(v.element_size()) * int(v.nelement())
        return total

    def adquirir(
        self,
        fontes: dict[str, Any],
        *,
        usar_pinned: bool,
        alocar: Any,
    ) -> tuple[dict[str, Any] | None, int]:
        """Adquire um conjunto de buffers CPU (reciclado do pool ou recém-alocado) respeitando os tetos.

        @param fontes Mapa `{nome_estado: tensor}` definindo chaves, formas e dtypes necessários.
        @param usar_pinned Se `True`, aloca com `pin_memory=True`.
        @param alocar Função `(fontes, usar_pinned=...)` que obtém o conjunto inteiro, ou `None` se não há memória.
        @return Tupla `(estados_cpu_ou_None, bytes_custo)`. Retorna `(None, custo)` com o pool cheio ou sem memória.
        @llmdoc Prioriza reciclagem em `_livres` (zero alocação nova) antes de alocar até `max_entradas`/`max_bytes`.
        """
        custo = self._custo_fontes_bytes(fontes)
        if self.max_entradas <= 0 or self.max_bytes <= 0 or custo > self.max_bytes:
            return None, custo
        sig_alvo = self._assinatura_fontes(fontes)
        with self._trava:
            for idx in range(len(self._livres) - 1, -1, -1):
                bufs, bytes_b = self._livres[idx]
                if self._assinatura_fontes(bufs) == sig_alvo:
                    self._livres.pop(idx)
                    self._reciclagens += 1
                    self._capturas += 1
                    return bufs, bytes_b
            # Descarta conjuntos livres de assinatura incompatível para liberar cota se necessário.
            while self._livres and (
                self._alocados_entradas >= self.max_entradas or self._bytes_alocados + custo > self.max_bytes
            ):
                _b_desc, bytes_desc = self._livres.pop(0)
                self._alocados_entradas = max(0, self._alocados_entradas - 1)
                self._bytes_alocados = max(0, self._bytes_alocados - bytes_desc)
            if self._alocados_entradas >= self.max_entradas or self._bytes_alocados + custo > self.max_bytes:
                return None, custo
            self._alocados_entradas += 1
            self._bytes_alocados += custo
            self._capturas += 1

        bufs = None
        try:
            bufs = alocar(fontes, usar_pinned=usar_pinned)
        finally:
            if bufs is None:
                with self._trava:
                    self._alocados_entradas = max(0, self._alocados_entradas - 1)
                    self._bytes_alocados = max(0, self._bytes_alocados - custo)
        return bufs, custo

    def ceder(self, ckpt: CheckpointGDNPLEQwen4) -> None:
        """Tira do pool os buffers de `ckpt`, que passaram a pertencer a uma entrada do cache Tier-2.

        @param ckpt Checkpoint cujos `estados_cpu` o cache de RAM reteve por referência.
        @return None
        @llmdoc Depois disso `devolver` não recicla os buffers: eles são liberados quando a entrada sair da RAM.
        """
        if not ckpt.do_pool:
            return
        ckpt.do_pool = False
        with self._trava:
            self._alocados_entradas = max(0, self._alocados_entradas - 1)
            self._bytes_alocados = max(0, self._bytes_alocados - ckpt.bytes_estimados)

    def devolver(self, ckpt: CheckpointGDNPLEQwen4, *, contar_eviction: bool = False) -> None:
        """Sincroniza eventuais eventos DMA pendentes (D2H captura e H2D fork) e devolve os buffers de `ckpt` ao pool livre.

        @param ckpt Instância `CheckpointGDNPLEQwen4` já desconectada do slot e com `em_uso_fork == 0`.
        @param contar_eviction Se `True`, incrementa o contador de evictions do pool.
        @return None
        @llmdoc Seguro para chamada repetida; sincroniza `ckpt.evento_copia` e `ckpt.evento_leitura_fork` antes de
                reciclar ou descartar `ckpt.estados_cpu` (protegendo buffers pinned contra sobrescrita enquanto
                cópias D2H ou H2D de Fork H2H CoW ainda estão na fila da GPU) e limpa `ckpt.estados_cpu`.
        """
        ev = ckpt.evento_copia
        if ev is not None:
            try:
                ev.synchronize()
            finally:
                ckpt.evento_copia = None
        ev_fork = getattr(ckpt, "evento_leitura_fork", None)
        if ev_fork is not None:
            try:
                ev_fork.synchronize()
            finally:
                ckpt.evento_leitura_fork = None
        bufs = ckpt.estados_cpu
        if not bufs:
            return
        ckpt.estados_cpu = {}
        ckpt.h_alvo = None
        if not ckpt.do_pool:
            return
        with self._trava:
            if contar_eviction:
                self._evictions += 1
            if len(self._livres) < self.max_entradas:
                self._livres.append((bufs, ckpt.bytes_estimados))
            else:
                self._alocados_entradas = max(0, self._alocados_entradas - 1)
                self._bytes_alocados = max(0, self._bytes_alocados - ckpt.bytes_estimados)

    def limpar(self) -> None:
        """Descarta todos os buffers livres do pool (usado em `fechar()`).

        @return None
        @llmdoc Zera a lista `_livres` e ajusta contadores de alocação sem tocar checkpoints ainda ativos.
        """
        with self._trava:
            for _b, bytes_b in self._livres:
                self._alocados_entradas = max(0, self._alocados_entradas - 1)
                self._bytes_alocados = max(0, self._bytes_alocados - bytes_b)
            self._livres.clear()

    def metricas(self) -> dict[str, Any]:
        """Retorna telemetria atual do pool pinado de checkpoints GDN+PLE para `/api/state`.

        @return Dicionário JSON-compatível com ocupação, teto, reciclagens e evictions.
        @llmdoc Seguro para leitura concorrente por threads HTTP.
        """
        with self._trava:
            livres = len(self._livres)
            ativos = max(0, self._alocados_entradas - livres)
            return {
                "max_entradas": self.max_entradas,
                "max_bytes": self.max_bytes,
                "alocados": self._alocados_entradas,
                "ativos": ativos,
                "livres": livres,
                "bytes_alocados": self._bytes_alocados,
                "capturas": self._capturas,
                "reciclagens": self._reciclagens,
                "evictions": self._evictions,
            }


@dataclass
class EstadoSlotQwen4:
    """Estado lógico de um slot independente no pool paginado dinâmico.

    @llmdoc Cada slot mantém páginas físicas dinâmicas QSA (`paginas`), histórico de tokens comprometidos
            para reaproveitamento de prefixo LRU, checkpoint pré-sufixo (`ckpt_prompt_*`), multi-checkpoints
            periódicos GDN+PLE (`ckpts_prefixo` nas fronteiras de `16k` + `ckpt_prompt`), contador monotônico
            `geracao` para validação de Fork H2H concorrente e índice O(1) de Lookup (`lookup_handle`).
    """

    slot_id: int
    paginas: list[int] = field(default_factory=list)
    paginas_gpu: Any = None
    tokens_em_cache: list[int] = field(default_factory=list)
    ultimo_acesso: float = 0.0
    ocupado: bool = False
    geracao: int = 0
    bt_versao: int = 0
    bt_versao_prefixo: int = 0
    paginas_min_uso: int = 0
    lookup_handle: Any = None
    c_lookup_props: Any = None
    c_lookup_tam: Any = None
    draft_pendente_x: list[Any] = field(default_factory=list)
    draft_pendente_ids: list[int] = field(default_factory=list)
    draft_pos_sinc: int = 0
    digest_midia: bytes = b""
    mrope_delta: int = 0
    h_alvo_ultimo: Any = None
    ckpt_prompt_tokens: list[int] = field(default_factory=list)
    ckpt_prompt_estados: dict[str, Any] | None = None
    ckpt_prompt_h_alvo: Any = None
    ckpt_prompt_digest_midia: bytes = b""
    ckpt_prompt_mrope_delta: int = 0
    ckpt_prompt_evento: Any = None
    ckpt_prompt_evento_fork: Any = None
    ckpt_prompt_pos_prefill_puro: int = 0
    ckpt_prompt_tag_prefill_puro: str = ""
    ckpt_prompt_uid_geracao_cow: str = ""
    ckpt_prompt_pos_cow_compartilhado: int = 0
    ckpt_prompt_em_uso_fork: int = 0
    usar_ckpt_prompt_pendente: bool = False
    pos_prefill_puro: int = 0
    tag_prefill_puro: str = ""
    uid_geracao_cow: str = ""
    pos_cow_compartilhado: int = 0
    ckpts_prefixo: dict[int, CheckpointGDNPLEQwen4] = field(default_factory=dict)
    ckpt_pos_pendente: int | None = None
    fork_h2h_pendente: _PlanoForkH2HQwen4 | None = None
    tokens_em_cache_arr: array.array = field(default_factory=lambda: array.array("I"), repr=False)
    tokens_em_cache_mv: memoryview | None = field(default=None, repr=False)
    _tokens_em_cache_ref: list[int] | None = field(default=None, init=False, repr=False)
    ckpt_prompt_mv: memoryview | None = field(default=None, repr=False)
    _ckpt_prompt_ref: list[int] | None = field(default=None, init=False, repr=False)
    dflash2_valido: bool = False
    dflash2_pos_sinc: int = 0
    dflash2_pos_base: int = 0
    dflash2_taps_pend_n: int = 0
    dflash2_passos_slot: int = 0
    dflash2_ema_al: float = DFLASH2_EMA_AL_INICIAL
    dflash2_rebaixado: bool = False
    dflash2_cooldown_mtp: int = 0
    dflash2_rebaixamentos_consecutivos: int = 0
    dflash2_sonda_ativa: bool = False
    dflash2_sonda_soma_al: int = 0

    def __post_init__(self) -> None:
        """Sincroniza `tokens_em_cache_mv` e `ckpt_prompt_mv` na criação do slot."""
        if self.tokens_em_cache and len(self.tokens_em_cache_arr) != len(self.tokens_em_cache):
            self.tokens_em_cache_arr = array.array("I", self.tokens_em_cache)
        if self.tokens_em_cache_mv is None:
            self.tokens_em_cache_mv = memoryview(self.tokens_em_cache_arr)
        self._tokens_em_cache_ref = self.tokens_em_cache
        if self.ckpt_prompt_mv is None:
            self.ckpt_prompt_mv = _criar_mv_tokens_u32(self.ckpt_prompt_tokens)
        self._ckpt_prompt_ref = self.ckpt_prompt_tokens

    def definir_tokens_em_cache(self, tokens: Any, *, mv_origem: memoryview | None = None) -> None:
        """Substitui `tokens_em_cache` atualizando `tokens_em_cache_arr` e `tokens_em_cache_mv` sem race.

        @param tokens Nova sequência de tokens comprometidos no slot.
        @param mv_origem `memoryview` `uint32` opcional para cópia rápida via `memcpy` em C.
        @return None
        @llmdoc Aloca novo `array.array('I')` independente para não invalidar views externas e manter O(1)
                zero-copy nas comparações de `_selecionar_slot` (A4).
        """
        if mv_origem is not None and isinstance(tokens, list) and len(mv_origem) == len(tokens):
            self.tokens_em_cache = list(tokens)
        else:
            self.tokens_em_cache = [int(v) for v in tokens]
        self.tokens_em_cache_arr = _clonar_array_tokens_u32(self.tokens_em_cache, mv_origem=mv_origem)
        self.tokens_em_cache_mv = memoryview(self.tokens_em_cache_arr)
        self._tokens_em_cache_ref = self.tokens_em_cache

    def estender_tokens_em_cache(self, novos: Any) -> None:
        """Acrescenta tokens comprometidos no decode mantendo `tokens_em_cache_arr`/`tokens_em_cache_mv` em O(k).

        @param novos Sequência de tokens recém-comprometidos no passo de decode (`1..8` tokens).
        @return None
        @llmdoc Libera a view antes de `array.extend()` (evitando `BufferError`) e recria `memoryview` em O(1).
        """
        if not novos:
            return
        if (
            self._tokens_em_cache_ref is not self.tokens_em_cache
            or len(self.tokens_em_cache_arr) != len(self.tokens_em_cache)
        ):
            self.tokens_em_cache.extend(novos)
            self.tokens_em_cache_arr = array.array("I", self.tokens_em_cache)
            self.tokens_em_cache_mv = memoryview(self.tokens_em_cache_arr)
            self._tokens_em_cache_ref = self.tokens_em_cache
            return
        self.tokens_em_cache.extend(novos)
        if self.tokens_em_cache_mv is not None:
            self.tokens_em_cache_mv.release()
            self.tokens_em_cache_mv = None
        try:
            self.tokens_em_cache_arr.extend(novos)
        except BufferError:
            self.tokens_em_cache_arr = array.array("I", self.tokens_em_cache)
        self.tokens_em_cache_mv = memoryview(self.tokens_em_cache_arr)

    def obter_mv_tokens_em_cache(self) -> memoryview:
        """Retorna `tokens_em_cache_mv` em O(1) zero-copy, sincronizando uma única vez se mutado fora da API.

        @return `memoryview` 1D de `uint32` sincronizado com `self.tokens_em_cache`.
        @llmdoc Preserva compatibilidade transparente com testes que atribuam `st.tokens_em_cache = [...]` direto.
        """
        if (
            self.tokens_em_cache_mv is not None
            and self._tokens_em_cache_ref is self.tokens_em_cache
            and len(self.tokens_em_cache_mv) == len(self.tokens_em_cache)
        ):
            return self.tokens_em_cache_mv
        self.tokens_em_cache_arr = array.array("I", self.tokens_em_cache)
        self.tokens_em_cache_mv = memoryview(self.tokens_em_cache_arr)
        self._tokens_em_cache_ref = self.tokens_em_cache
        return self.tokens_em_cache_mv

    def definir_ckpt_prompt_tokens(self, tokens: Any, *, mv_origem: memoryview | None = None) -> None:
        """Substitui `ckpt_prompt_tokens` e gera nova `ckpt_prompt_mv` (`memoryview` imutável `uint32`).

        @param tokens Sequência de tokens do checkpoint pré-sufixo (`ckpt_prompt`).
        @param mv_origem `memoryview` `uint32` opcional para cópia rápida via `memcpy` em C.
        @return None
        @llmdoc Nunca chama `.release()` na view anterior para não afetar eventuais planos de Fork H2H ativos.
        """
        if mv_origem is not None and isinstance(tokens, list) and len(mv_origem) == len(tokens):
            self.ckpt_prompt_tokens = list(tokens)
        else:
            self.ckpt_prompt_tokens = [int(v) for v in tokens]
        arr = _clonar_array_tokens_u32(self.ckpt_prompt_tokens, mv_origem=mv_origem)
        self.ckpt_prompt_mv = memoryview(arr)
        self._ckpt_prompt_ref = self.ckpt_prompt_tokens

    def obter_mv_ckpt_prompt(self) -> memoryview:
        """Retorna `ckpt_prompt_mv` em O(1) zero-copy, sincronizando uma única vez se mutado fora da API.

        @return `memoryview` 1D de `uint32` sincronizado com `self.ckpt_prompt_tokens`.
        @llmdoc Preserva compatibilidade transparente com testes que atribuam `st.ckpt_prompt_tokens = [...]` direto.
        """
        if (
            self.ckpt_prompt_mv is not None
            and self._ckpt_prompt_ref is self.ckpt_prompt_tokens
            and len(self.ckpt_prompt_mv) == len(self.ckpt_prompt_tokens)
        ):
            return self.ckpt_prompt_mv
        self.ckpt_prompt_mv = _criar_mv_tokens_u32(self.ckpt_prompt_tokens)
        self._ckpt_prompt_ref = self.ckpt_prompt_tokens
        return self.ckpt_prompt_mv


@dataclass
class _TrabalhoQwen4:
    """Estado de uma requisição em curso dentro do escalonador contínuo `B = 1 / 2 / 4 / 8`.

    @llmdoc Criado pela thread de requisição (`gerar_streaming_requisicao` ou `gerar_ids_brutos`) e conduzido
            exclusivamente pela thread `_loop_escalonador` dona da GPU, emitindo eventos sem contenção via `fila_saida`.
    """

    id_req: str
    prompt_ids: list[int]
    max_tokens: int
    temperatura: float
    top_p: float
    parar: list[str]
    parar_em_eos: bool
    resetar_sempre: bool
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    fila_saida: queue.Queue[dict[str, Any] | None] = field(default_factory=queue.Queue)
    cancelado: threading.Event = field(default_factory=threading.Event)
    estado: EstadoSlotQwen4 | None = None
    reaproveitados: int = 0
    t_inicio: float = 0.0
    t_primeiro: float = 0.0
    tok_atual: int = 0
    drafts: list[int] = field(default_factory=list)
    pos_atual: int = 0
    gerados: list[int] = field(default_factory=list)
    tokens_gerados_unicos: set[int] = field(default_factory=set)
    x_d_raiz: Any = None
    mixed_d1_raiz: Any = None
    passos_mtp: int = 0
    tokens_mtp: int = 0
    soma_lote_exec: int = 0
    passos_lookup_t8: int = 0
    tokens_aceitos_lookup_t8: int = 0
    decod: _DecodificadorIncremental | None = None
    motivo_fim: str = "max_tokens"
    concluido: bool = False
    finalizado_saida: bool = False
    falha_numerica: bool = False
    conversa_uid: str = ""
    buf_lookup_comp: list[int] = field(default_factory=list)
    sobrep_lookup_comp: list[int] = field(default_factory=list)
    digest_midia: bytes = b""
    faixas_midias: tuple[tuple[int, int, bytes], ...] = ()
    pos_mrope_3d: Any = None
    mrope_delta: int = 0
    midias_imagens: tuple[Any, ...] = ()
    midias_videos: tuple[Any, ...] = ()
    mv_prompt: memoryview | None = field(default=None, repr=False)
    _props_lookup_t8_cache: tuple[int, int, list[int]] | None = field(default=None, repr=False)
    dflash2_bloco_ids: list[int] = field(default_factory=list)
    passos_dflash2: int = 0
    tokens_dflash2: int = 0
    controle: ControleSaida | None = None
    tokens_observados: int = 0  # quantos de `gerados` o controle já contou
    descartar_cache: bool = False
    leitura_fixa: bool = False  # pedido com semente: lê o prompt sempre em pedaços do mesmo tamanho


@dataclass
class _PrefillEmCursoQwen4:
    """Estado intermediário de um prefill chunked preemptivo no escalonador contínuo.

    @llmdoc Mantém o estado recorrente e o progresso entre chunks de até `CHUNK_PREFILL_QWEN4` (`16.384`) tokens
            (já particionados no corte exato `pos_ckpt_alvo` do checkpoint pré-sufixo) para permitir intercalar
            1 passo de decode das requisições em `ativos` entre cada chunk sem travar a latência concorrente.
    """

    estado: EstadoSlotQwen4
    prompt_ids: list[int]
    inicio_pos: int
    limites_chunks: list[tuple[int, int]]
    pos_ckpt_alvo: int | None
    paginas_gpu: Any
    hist_ple_conv: Any
    estados_gdn_S: dict[int, Any]
    hists_gdn_conv: dict[int, Any]
    pos_mrope_t: Any = None
    inputs_embeds: EmbeddingsPrompt | None = None
    mrope_delta: int = 0
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    mrope_interleaved: bool = True
    conversa_uid: str | None = None
    resetar_sempre: bool = False
    digest_midia: bytes = b""
    faixas_midias: tuple[tuple[int, int, bytes], ...] = ()
    callback_progresso: Any = None
    trab: _TrabalhoQwen4 | None = None
    idx_chunk: int = 0
    pos_atual_chunk: int = 0
    ckpt_salvo: bool = False
    restaurou_ckpt_ou_ram: bool = False
    prefill_puro_ativo: bool = False
    pos_prefill_puro_atual: int = 0
    tag_prefill_puro_atual: str = ""
    posicoes_ckpt_multi: set[int] = field(default_factory=set)
    partes_x_final: list[Any] = field(default_factory=list)
    ultimo_x_chunk: Any = None
    ultimo_h_alvo_chunk: Any = None
    mixed_final_ultimo: Any = None
    finito: Any = None
    dflash2_taps_prefill: Any = None
    dflash2_pos_jan_ini: int = 0
    dflash2_pos_kv_ini: int = 0
    dflash2_pos_base_novo: int = 0
    dflash2_valido_antes: bool = False
    modo_preemptivo: bool = False


def _calcular_orcamento_pool_ckpts_bytes(orcamento_cache_ram_bytes: int) -> int:
    """Calcula o orçamento máximo em bytes do pool de checkpoints GDN+PLE a partir do orçamento de RAM Tier 2.

    @param orcamento_cache_ram_bytes Orçamento total em bytes do cache Tier 2 na RAM (`<= 0` desabilita).
    @return Orçamento em bytes para `PoolCheckpointsGDNPLE` (`0` se `<= 0`; senão `min(4 GiB, orc // 8)`).
    @llmdoc Impede que o pool pinado de checkpoints aloque até 4 GiB quando o Tier 2 foi desligado por pouca
            RAM livre no host ou no cgroup.
    """
    orc = int(orcamento_cache_ram_bytes)
    if orc <= 0:
        return 0
    return min(TETO_CKPTS_MULTI_BYTES_PADRAO, max(0, orc // 8))


class AlocadorPaginasQSAQwen4:
    """Alocador dinâmico de páginas físicas QSA (`16` tokens/página) compartilhado entre os slots Qwen4 com CoW.

    @llmdoc Suporta crescimento sob demanda até `1.048.576` tokens por slot (`65.536`–`131.072` páginas físicas
            em 11 camadas QSA), Copy-on-Write (`_refcount`) em Fork H2H (0 bytes copiados no prefixo compartilhado)
            e expulsão LRU automática de slots ociosos respeitando referências vivas e quarentena D2H.
    """

    def __init__(self, total_paginas: int, torch: Any) -> None:
        """Inicializa a pilha de páginas físicas livres e a tabela de refcounts CoW do pool QSA.

        @param total_paginas Quantidade total de páginas físicas alocadas na HBM3.
        @param torch Módulo torch.
        @return None
        @throws ValueError Se `total_paginas < 16`.
        @llmdoc Aloca índices em ordem crescente para maximizar localidade espacial no início do pool.
                `_refcount` rastreia quantos donos (slots ou quarentena D2H) apontam para cada página física:
                alocação normal inicia `refcount=1`, e somente páginas com `refcount == 0` voltam a `_livres`.
        """
        if total_paginas < 16:
            raise ValueError(f"Qwen4 QSA paged pool requires >= 16 pages, got {total_paginas}")
        self.total_paginas = int(total_paginas)
        self.torch = torch
        self._livres: list[int] = list(range(self.total_paginas - 1, -1, -1))
        # Contagem de referências Copy-on-Write (`pag_fis -> refcount >= 1`).
        # Páginas ausentes possuem `refcount == 0`; páginas com `refcount > 0` nunca entram em `_livres`.
        self._refcount: dict[int, int] = {}
        self._paginas_compartilhadas: int = 0
        # Quarentena assíncrona de páginas QSA em voo D2H (Ciclo 6C): `(evento_d2h, [pags])`.
        # Impede reuso prematuro enquanto SDMA lê as páginas sem bloquear a stream principal de compute.
        self._paginas_em_voo_d2h: deque[tuple[Any, list[int]]] = deque()
        self._total_paginas_quarentena: int = 0

    @property
    def paginas_livres(self) -> int:
        """Retorna o número atual de páginas físicas livres.

        @return Inteiro `>= 0`.
        @llmdoc Reportado na telemetria de `_metricas_cache_radix()`.
        """
        return len(self._livres)

    @property
    def paginas_em_quarentena(self) -> int:
        """Retorna o número atual de páginas físicas em quarentena aguardando conclusão de D2H Tier-2.

        @return Inteiro `>= 0`.
        @llmdoc Páginas em quarentena nunca são entregues a novos slots antes do evento DMA concluir.
        """
        return self._total_paginas_quarentena

    @property
    def paginas_compartilhadas_total(self) -> int:
        """Quantidade atual de páginas físicas QSA compartilhadas por dois ou mais donos (`refcount > 1`).

        @return Inteiro `>= 0`.
        @llmdoc Mantido em O(1) nas transições de `refcount` (`1 <-> 2`) e exposto em `_metricas_cache_radix()`.
        """
        return self._paginas_compartilhadas

    @property
    def paginas_usadas(self) -> int:
        """Retorna o número atual de páginas físicas indisponíveis (slots ativos/LRU ou quarentena D2H).

        @return Inteiro `>= 0`.
        @llmdoc Igual a `total_paginas - paginas_livres`; com CoW, páginas compartilhadas contam apenas 1 vez.
        """
        return self.total_paginas - len(self._livres)

    def refcount_pagina(self, pag_fis: int) -> int:
        """Retorna o contador atual de referências (slots e quarentena D2H) da página física `pag_fis`.

        @param pag_fis Índice físico da página no pool QSA.
        @return Inteiro `>= 0` (`0` = livre/fora do pool, `1` = exclusiva, `>= 2` = compartilhada CoW).
        @llmdoc Consultada em O(1) antes de escritas CoW (`isolar_pagina_cow`) e na verificação de invariantes.
        """
        return int(self._refcount.get(int(pag_fis), 0))

    def _registrar_alocacao_paginas(self, paginas: Sequence[int]) -> None:
        """Registra `refcount = 1` para páginas recém-retiradas de `self._livres`.

        @param paginas Sequência de páginas físicas recém-alocadas.
        @return None
        @throws RuntimeError Se alguma página retirada de `_livres` já possuir `refcount > 0` ou índice inválido.
        @llmdoc Fail-loud contra corrupção de pool ou dupla devolução em `_livres`.
        """
        for p_raw in paginas:
            p = int(p_raw)
            if p < 0 or p >= self.total_paginas:
                raise RuntimeError(
                    f"Qwen4 QSA invariant violated: physical page {p} out of range [0, {self.total_paginas})"
                )
            rc_ant = self._refcount.get(p, 0)
            if rc_ant != 0:
                raise RuntimeError(
                    f"Qwen4 QSA invariant violated: physical page {p} taken from _livres already had refcount={rc_ant}"
                )
            self._refcount[p] = 1

    def _decrementar_refcount(self, pag_fis: int) -> bool:
        """Decrementa em 1 o `refcount` de `pag_fis` e informa se a página pode retornar a `_livres`.

        @param pag_fis Índice físico da página liberada por um slot ou pela quarentena D2H.
        @return `True` somente quando `refcount` atinge `0` (e `0 <= pag_fis < total_paginas`); `False` caso contrário.
        @throws RuntimeError Se `pag_fis` estiver dentro do pool com `refcount == 0` (liberação dupla / underflow).
        @llmdoc Garante que nenhuma página com `refcount > 0` nem página fora do pool (`_pagina_pad`) volte a `_livres`.
        """
        p = int(pag_fis)
        rc = self._refcount.get(p, 0)
        if rc == 0:
            if 0 <= p < self.total_paginas:
                raise RuntimeError(
                    f"Qwen4 QSA invariant violated: double free / refcount underflow of physical page {p}"
                )
            return False
        if rc == 1:
            del self._refcount[p]
            return 0 <= p < self.total_paginas
        novo_rc = rc - 1
        self._refcount[p] = novo_rc
        if novo_rc == 1:
            self._paginas_compartilhadas = max(0, self._paginas_compartilhadas - 1)
        return False

    def _validar_decremento_refcount_lote(self, paginas: Sequence[int]) -> dict[int, int]:
        """Valida atomicamente a demanda agregada de decremento de `refcount` sem mutar estado.

        @param paginas Sequência de índices físicos de páginas a validar para liberação em lote.
        @return Dicionário `{pagina_fisica: quantidade_decrementos}` das páginas dentro do pool.
        @throws RuntimeError Se qualquer página dentro do pool causar underflow / liberação dupla.
        @llmdoc Reutilizado por `_decrementar_refcount_lote`, `compartilhar_paginas_cow` e
                `liberar_paginas_slot` (inclusive antes de enfileirar quarentena D2H) para garantir
                fail-loud imediato e zero estado parcial.
        """
        demanda: dict[int, int] = {}
        for pag in paginas:
            p = int(pag)
            if 0 <= p < self.total_paginas:
                demanda[p] = demanda.get(p, 0) + 1
        for p, qtd in demanda.items():
            rc_atual = self._refcount.get(p, 0)
            if rc_atual < qtd:
                raise RuntimeError(
                    f"Qwen4 QSA invariant violated: double free / refcount underflow of physical page {p} "
                    f"(refcount={rc_atual}, decrement={qtd})"
                )
        return demanda

    def _decrementar_refcount_lote(self, paginas: Sequence[int]) -> list[int]:
        """Valida atomicamente todas as páginas antes de decrementar `refcount`, evitando estado parcial em underflow.

        @param paginas Sequência de índices físicos de páginas a liberar em lote.
        @return Lista das páginas cujo `refcount` atingiu `0` e podem retornar a `_livres`.
        @throws RuntimeError Se qualquer página dentro do pool causar underflow / liberação dupla.
        @llmdoc Calcula primeiro a demanda agregada por página física (cobrindo eventuais duplicatas no mesmo lote)
                e só aplica mutações em `_refcount` após validar 100% do lote.
        """
        self._validar_decremento_refcount_lote(paginas)
        devolvidas: list[int] = []
        for pag in paginas:
            if self._decrementar_refcount(pag):
                devolvidas.append(int(pag))
        return devolvidas

    def compartilhar_paginas_cow(
        self,
        estado_dst: EstadoSlotQwen4,
        paginas_src: Sequence[int],
    ) -> None:
        """Compartilha `paginas_src` com `estado_dst` via Copy-on-Write (`refcount += 1`, 0 páginas alocadas).

        @param estado_dst Slot destino que receberá uma cópia independente da lista de páginas físicas.
        @param paginas_src Sequência de páginas físicas já alocadas (`refcount >= 1`) do slot de origem.
        @return None
        @throws ValueError Se alguma página de `paginas_src` estiver fora do pool ou com `refcount == 0`.
        @throws RuntimeError Se a liberação das páginas antigas de `estado_dst` violar o invariante de
                             `refcount` (underflow ou compartilhamento sem dono distinto vivo em `paginas_src`).
        @llmdoc Valida 100% de `paginas_src` e das páginas antigas de `estado_dst` ANTES de qualquer
                mutação em `_refcount` ou `estado_dst` (operação atômica fail-loud).
                Atualiza `estado_dst.paginas`, `estado_dst.paginas_min_uso`, `bt_versao` e `bt_versao_prefixo`,
                permitindo Fork H2H `128k B=4` com 0 bytes copiados no prefixo compartilhado.
        """
        pags_copia = [int(p) for p in paginas_src]
        for p in pags_copia:
            if p < 0 or p >= self.total_paginas:
                raise ValueError(
                    f"Physical page {p} out of valid range [0, {self.total_paginas}) in compartilhar_paginas_cow"
                )
            if self._refcount.get(p, 0) <= 0:
                raise ValueError(
                    f"Physical page {p} not allocated (refcount=0); cannot share via CoW"
                )
        # Valida atomicamente as páginas antigas de `estado_dst` ANTES de mutar qualquer `_refcount`:
        # além de proibir underflow (Cenário A), exige que toda página em `pags_copia` permaneça viva
        # (`rc_apos >= 1`) após liberar `estado_dst.paginas` (Cenário B).
        if estado_dst.paginas:
            demanda_dst = self._validar_decremento_refcount_lote(estado_dst.paginas)
            for p in pags_copia:
                dec_dst = demanda_dst.get(p, 0)
                if dec_dst > 0 and self._refcount.get(p, 0) - dec_dst < 1:
                    raise RuntimeError(
                        f"Qwen4 QSA invariant violated in compartilhar_paginas_cow: physical page {p} "
                        f"is present in both source and destination with insufficient refcount "
                        f"(refcount={self._refcount.get(p, 0)}, decrement_dst={dec_dst})"
                    )
        # Incrementa refcounts antes de liberar as páginas antigas já validadas (evita trânsito por rc==0).
        for p in pags_copia:
            rc_ant = self._refcount[p]
            self._refcount[p] = rc_ant + 1
            if rc_ant == 1:
                self._paginas_compartilhadas += 1
        if estado_dst.paginas:
            devolvidas_ant = self._decrementar_refcount_lote(estado_dst.paginas)
            if devolvidas_ant:
                self._livres.extend(reversed(devolvidas_ant))
        estado_dst.paginas = pags_copia
        estado_dst.paginas_min_uso = len(pags_copia)
        estado_dst.paginas_gpu = None
        estado_dst.bt_versao += 1
        estado_dst.bt_versao_prefixo += 1

    def drenar_quarentena(self, *, forcar_sync: bool = False, paginas_min: int = 0) -> int:
        """Drena da quarentena D2H as páginas cujos eventos já concluíram (não-bloqueante por padrão).

        @param forcar_sync Se `True` (fail-safe sob pressão de pool ou encerramento), sincroniza os eventos
                           mais antigos da fila até liberar ao menos `paginas_min` páginas livres (ou esvaziar).
        @param paginas_min Meta mínima de `len(self._livres)` desejada quando `forcar_sync=True` (`0` = esvaziar).
        @return Quantidade de páginas efetivamente devolvidas a `self._livres`.
        @throws RuntimeError Se alguma página concluída violar o invariante de `refcount` (preservando `pendentes`).
        @llmdoc Caminho quente (`forcar_sync=False`) usa exclusivamente `ev.query()` sem bloquear CPU nem stream
                principal; sob pressão extrema (`forcar_sync=True`), faz `ev.synchronize()` no mínimo necessário
                para garantir zero deadlock e zero falso OOM. Respeita `refcount` CoW e preserva entradas
                pendentes anteriores caso uma entrada posterior falhe em `_decrementar_refcount_lote`.
        """
        if not self._paginas_em_voo_d2h:
            return 0
        liberadas = 0
        pendentes: deque[tuple[Any, list[int]]] = deque()
        try:
            while self._paginas_em_voo_d2h:
                ev, pags = self._paginas_em_voo_d2h[0]
                query_fn = getattr(ev, "query", None)
                if callable(query_fn) and bool(query_fn()):
                    devolvidas = self._decrementar_refcount_lote(pags)
                    self._paginas_em_voo_d2h.popleft()
                    if devolvidas:
                        self._livres.extend(reversed(devolvidas))
                    n_p = len(pags)
                    self._total_paginas_quarentena = max(0, self._total_paginas_quarentena - n_p)
                    liberadas += len(devolvidas)
                else:
                    self._paginas_em_voo_d2h.popleft()
                    pendentes.append((ev, pags))
        except Exception:
            if pendentes:
                pendentes.extend(self._paginas_em_voo_d2h)
                self._paginas_em_voo_d2h = pendentes
            raise
        self._paginas_em_voo_d2h = pendentes

        if forcar_sync and self._paginas_em_voo_d2h:
            meta = int(paginas_min)
            while self._paginas_em_voo_d2h and (meta <= 0 or len(self._livres) < meta):
                ev, pags = self._paginas_em_voo_d2h[0]
                sync_fn = getattr(ev, "synchronize", None)
                if callable(sync_fn):
                    sync_fn()
                devolvidas = self._decrementar_refcount_lote(pags)
                self._paginas_em_voo_d2h.popleft()
                if devolvidas:
                    self._livres.extend(reversed(devolvidas))
                n_p = len(pags)
                self._total_paginas_quarentena = max(0, self._total_paginas_quarentena - n_p)
                liberadas += len(devolvidas)
        return liberadas

    def liberar_paginas_slot(self, estado: EstadoSlotQwen4, *, evento_d2h: Any | None = None) -> None:
        """Libera a referência de `estado` sobre suas páginas físicas, devolvendo ao pool somente as de `refcount == 0`.

        @param estado Slot cujo mapeamento será esvaziado.
        @param evento_d2h Evento CUDA/ROCm opcional que sinaliza conclusão do D2H Tier-2 lendo `estado.paginas`.
                          Quando informado e ainda não concluído (`query() == False`), transfere a referência das
                          páginas à quarentena `_paginas_em_voo_d2h` (mantendo o `refcount` vivo enquanto o DMA lê).
        @return None
        @throws RuntimeError Se alguma página em `estado.paginas` causar underflow / liberação dupla (fail-loud
                             inclusive antes de enfileirar quarentena D2H).
        @llmdoc Invalida o cache GPU `estado.paginas_gpu` e incrementa `bt_versao` e `bt_versao_prefixo`.
                Com CoW, manter o `refcount` vivo na quarentena D2H impede que outro slot compartilhando a página
                sobrescreva os dados sem isolar via `isolar_pagina_cow` antes do DMA concluir.
        """
        if estado.paginas:
            colocar_quarentena = False
            if evento_d2h is not None:
                query_fn = getattr(evento_d2h, "query", None)
                if not (callable(query_fn) and bool(query_fn())):
                    colocar_quarentena = True
            if colocar_quarentena:
                self._validar_decremento_refcount_lote(estado.paginas)
                pags_q = list(estado.paginas)
                self._paginas_em_voo_d2h.append((evento_d2h, pags_q))
                self._total_paginas_quarentena += len(pags_q)
            else:
                devolvidas = self._decrementar_refcount_lote(estado.paginas)
                if devolvidas:
                    self._livres.extend(reversed(devolvidas))
            estado.paginas.clear()
        estado.paginas_min_uso = 0
        estado.paginas_gpu = None
        estado.bt_versao += 1
        estado.bt_versao_prefixo += 1

    def liberar_paginas_slot_com_evento(self, estado: EstadoSlotQwen4, evento_d2h: Any | None) -> None:
        """Wrapper explícito de quarentena D2H para liberação assíncrona das páginas de `estado` (Ciclo 6C).

        @param estado Slot cujo mapeamento será esvaziado.
        @param evento_d2h Evento de conclusão do D2H Tier-2 (ou `None` para devolução imediata).
        @return None
        """
        self.liberar_paginas_slot(estado, evento_d2h=evento_d2h)

    def truncar_paginas_slot(self, estado: EstadoSlotQwen4, num_paginas_manter: int) -> None:
        """Libera a referência das páginas excedentes além de `num_paginas_manter`, preservando o prefixo intacto.

        @param estado Slot cujo mapeamento será truncado ao prefixo válido.
        @param num_paginas_manter Quantidade de páginas iniciais a preservar em `estado.paginas`.
        @return None
        @throws RuntimeError Se alguma página excedente violar o invariante de `refcount` (atômico).
        @llmdoc Usado em `_abortar_prefill_em_curso` (A7) e na recuperação de folga sob pressão: decrementa
                `refcount` das excedentes, devolve a `_livres` apenas as de `refcount == 0` e incrementa
                `bt_versao` e `bt_versao_prefixo`.
        """
        manter = max(0, int(num_paginas_manter))
        if int(getattr(estado, "paginas_min_uso", 0)) > manter:
            estado.paginas_min_uso = manter
        if len(estado.paginas) > manter:
            excedentes = estado.paginas[manter:]
            devolvidas = self._decrementar_refcount_lote(excedentes)
            del estado.paginas[manter:]
            if devolvidas:
                self._livres.extend(reversed(devolvidas))
            estado.paginas_gpu = None
            estado.bt_versao += 1
            estado.bt_versao_prefixo += 1

    def encolher_paginas_slot(self, estado: EstadoSlotQwen4, manter_paginas: int) -> None:
        """Alias canônico de `truncar_paginas_slot` em paridade com `AlocadorPaginasQSA`.

        @param estado Slot cujo mapeamento de páginas será truncado.
        @param manter_paginas Quantidade de páginas iniciais a preservar (`>= 0`).
        @return None
        @llmdoc Encaminha diretamente para `truncar_paginas_slot` mantendo atomicidade de `refcount` e `bt_versao_prefixo`.
        """
        self.truncar_paginas_slot(estado, manter_paginas)

    def evictar_lru(
        self,
        faltam: int,
        estado_protegido: EstadoSlotQwen4,
        todos_slots: list[EstadoSlotQwen4],
        resetar_cb: Any,
    ) -> int:
        """Expulsa slots ociosos em ordem LRU até que `len(self._livres) >= faltam` ou acabem os ociosos.

        @param faltam Quantidade mínima de páginas livres desejada no pool.
        @param estado_protegido Slot que originou a alocação e nunca pode ser expulso.
        @param todos_slots Lista completa de slots de usuário do motor.
        @param resetar_cb Callback `resetar_cb(slot_vitima)` que limpa o slot ocioso e libera suas páginas.
        @return Quantidade líquida de páginas livres recuperadas durante a rodada de evicção.
        @llmdoc Nunca expulsa slots marcados com `ocupado=True` (incluindo `slot_src` protegido durante Fork H2H).
                Sob CoW, páginas ainda referenciadas por outros slots (`refcount > 1`) não incrementam `_livres`
                ao evictar uma única vítima, fazendo o laço continuar naturalmente até obter `faltam` páginas reais.
        """
        meta = int(faltam)
        if len(self._livres) >= meta:
            return 0
        livres_ini = len(self._livres)
        ociosos = sorted(
            (st for st in todos_slots if (not st.ocupado) and st is not estado_protegido and st.paginas),
            key=lambda st: st.ultimo_acesso,
        )
        for vitima in ociosos:
            if vitima.ocupado or not vitima.paginas:
                continue
            resetar_cb(vitima)
            if self._paginas_em_voo_d2h:
                self.drenar_quarentena(forcar_sync=False)
            if len(self._livres) >= meta:
                break
            if self._paginas_em_voo_d2h and (len(self._livres) + self._total_paginas_quarentena) >= meta:
                self.drenar_quarentena(forcar_sync=True, paginas_min=meta)
                if len(self._livres) >= meta:
                    break
        return max(0, len(self._livres) - livres_ini)

    def _preparar_paginas_livres(
        self,
        faltam: int,
        estado_protegido: EstadoSlotQwen4,
        todos_slots: list[EstadoSlotQwen4],
        resetar_cb: Any,
    ) -> bool:
        """Garante ao menos `faltam` páginas livres recuperando folga, drenando quarentena e evictando LRU.

        @param faltam Quantidade mínima de páginas livres obrigatórias.
        @param estado_protegido Slot protegido que não pode ser encolhido nem expulso.
        @param todos_slots Lista de todos os slots de usuário.
        @param resetar_cb Callback de reset/evicção de slot ocioso.
        @return `True` se houve recuperação de folga oportunista de outro slot.
        @throws RuntimeError Se nem após drenar quarentena e expulsar todos os ociosos houver `faltam` páginas livres.
        @llmdoc Política de prioridade: 1) quarentena concluída (não-bloqueante); 2) folga oportunista apenas de
                slots ociosos (`ocupado=False` e `paginas_min_uso > 0`), jamais encolhendo slots ativos em
                decode, lote ou fork; 3) quarentena sync; 4) evicção LRU de ociosos (`ocupado=False`);
                5) fail-loud explícito.
        """
        meta = int(faltam)
        if self._paginas_em_voo_d2h:
            self.drenar_quarentena(forcar_sync=False)
        houve_devolucao_folga = False
        if len(self._livres) < meta:
            for st in todos_slots:
                if st is estado_protegido or bool(getattr(st, "ocupado", False)) or not st.paginas:
                    continue
                min_uso_st = int(getattr(st, "paginas_min_uso", 0))
                if min_uso_st <= 0:
                    continue
                pags_cache_st = (len(st.tokens_em_cache) + PAGINA_QSA - 1) // PAGINA_QSA
                manter_st = max(min_uso_st, pags_cache_st)
                if len(st.paginas) > manter_st:
                    self.truncar_paginas_slot(st, manter_st)
                    houve_devolucao_folga = True
                    if len(self._livres) >= meta:
                        break
        if len(self._livres) < meta and self._paginas_em_voo_d2h:
            self.drenar_quarentena(forcar_sync=True, paginas_min=meta)
        if len(self._livres) < meta:
            self.evictar_lru(meta, estado_protegido, todos_slots, resetar_cb)
        if len(self._livres) < meta and self._paginas_em_voo_d2h:
            self.drenar_quarentena(forcar_sync=True, paginas_min=meta)
        if len(self._livres) < meta:
            raise RuntimeError(
                f"Qwen4 QSA paged pool exhausted: missing {meta} pages ({meta * PAGINA_QSA} tokens), "
                f"free={len(self._livres)}/{self.total_paginas} (quarantine={self._total_paginas_quarentena}, "
                f"shared={self._paginas_compartilhadas})"
            )
        return houve_devolucao_folga

    def isolar_pagina_cow(
        self,
        estado: EstadoSlotQwen4,
        idx_pag_logico: int,
        tensores_kv: Sequence[Any] | Mapping[Any, Any],
        slots_todos: list[EstadoSlotQwen4],
        fn_evictar: Any,
    ) -> int:
        """Isola (Copy-on-Write) a página lógica `idx_pag_logico` de `estado` se ela estiver compartilhada (`refcount > 1`).

        @param estado Slot que precisa de permissão exclusiva de escrita na página lógica `idx_pag_logico`.
        @param idx_pag_logico Índice lógico da página em `estado.paginas` (`0 <= idx < len(estado.paginas)`).
        @param tensores_kv Lista (ou dicionário) de tensores KV cuja dimensão 0 é indexada por `pag_fis`.
        @param slots_todos Lista de todos os slots de usuário (para eventual evicção LRU se `_livres` estiver vazio).
        @param fn_evictar Callback `fn_evictar(slot_vitima)` chamado em caso de evicção LRU.
        @return Índice físico exclusivo da página após o isolamento (`p_nova` se copiou; `p_ant` se já era exclusiva).
        @throws IndexError Se `idx_pag_logico` estiver fora de `[0, len(estado.paginas))`.
        @throws RuntimeError Se o pool HBM3 estiver esgotado e não houver 1 página livre para isolar.
        @llmdoc Se `refcount[p_ant] <= 1`, retorna `p_ant` em O(1) sem alocar nem copiar nada.
                Se `refcount[p_ant] > 1`, aloca 1 página exclusiva (`refcount=1`), copia apenas essa 1 página
                em todas as 11 camadas QSA (`t[p_nova].copy_(t[p_ant], non_blocking=...)`), decrementa
                `refcount[p_ant]`, atualiza `estado.paginas[idx]`, invalida `estado.paginas_gpu` e incrementa
                `estado.bt_versao` e `estado.bt_versao_prefixo`. Em caso de falha na cópia, devolve `p_nova`
                ao pool sem vazar páginas nem corromper `estado`.
        """
        idx = int(idx_pag_logico)
        if idx < 0 or idx >= len(estado.paginas):
            raise IndexError(
                f"idx_pag_logico={idx} out of range [0, {len(estado.paginas)}) in slot {estado.slot_id}"
            )
        p_ant = int(estado.paginas[idx])
        if self._refcount.get(p_ant, 0) <= 1:
            return p_ant

        self._preparar_paginas_livres(1, estado, slots_todos, fn_evictar)
        # Revalida: se evicção LRU durante `_preparar_paginas_livres` liberou todos os outros donos de `p_ant`,
        # a página já se tornou exclusiva de `estado` (`refcount == 1`) sem precisar copiar!
        if self._refcount.get(p_ant, 0) <= 1:
            return p_ant

        p_nova = int(self._livres.pop())
        self._registrar_alocacao_paginas((p_nova,))
        lista_kv = list(tensores_kv.values()) if isinstance(tensores_kv, Mapping) else list(tensores_kv)
        try:
            with self.torch.inference_mode():
                for tensor_kv in lista_kv:
                    eh_cuda = bool(getattr(tensor_kv, "is_cuda", False))
                    tensor_kv[p_nova].copy_(tensor_kv[p_ant], non_blocking=eh_cuda)
        except Exception:
            if self._decrementar_refcount(p_nova):
                self._livres.append(p_nova)
            raise

        if self._decrementar_refcount(p_ant):
            self._livres.append(p_ant)
        estado.paginas[idx] = p_nova
        estado.paginas_gpu = None
        estado.bt_versao += 1
        estado.bt_versao_prefixo += 1
        return p_nova

    def garantir_paginas(
        self,
        estado: EstadoSlotQwen4,
        tokens_necessarios: int,
        todos_slots: list[EstadoSlotQwen4],
        resetar_cb: Any,
        *,
        pos_escrita_inicio: int | None = None,
        tensores_kv: Sequence[Any] | Mapping[Any, Any] | None = None,
    ) -> None:
        """Garante páginas físicas suficientes em `estado` para `tokens_necessarios` e isoladas para escrita.

        @param estado Slot ativo que precisa crescer ou receber escritas KV.
        @param tokens_necessarios Quantidade total de tokens (posição + janela `T=4`/`T=8`).
        @param todos_slots Lista de todos os slots para eventual expulsão LRU de ociosos.
        @param resetar_cb Callback `resetar_cb(vitima)` chamado antes de devolver páginas de um slot ocioso.
        @param pos_escrita_inicio Menor posição lógica de token que será escrita (ex.: `inicio_pos - 1` na fronteira
                                  draft KV ou `pos_atual` em decode). Quando informado com `tensores_kv`, isola via
                                  CoW qualquer página existente em `[pos // 16, pags_alvo)` com `refcount > 1`.
        @param tensores_kv Coleção opcional de tensores KV usada no isolamento CoW quando `pos_escrita_inicio` é dado.
        @return None
        @throws RuntimeError Se nem expulsando todos os slots ociosos houver páginas livres suficientes.
        @llmdoc Nunca expulsa slots marcados como `ocupado=True` (fail-loud) e preserva `bt_versao`/`bt_versao_prefixo`
                inalterados em crescimento puro (append), mantendo a cópia incremental H2D do HIP Graph.
        """
        pags_alvo = (int(tokens_necessarios) + PAGINA_QSA - 1) // PAGINA_QSA
        if pags_alvo > int(getattr(estado, "paginas_min_uso", 0)):
            estado.paginas_min_uso = pags_alvo
        if self._paginas_em_voo_d2h:
            self.drenar_quarentena(forcar_sync=False)
        if (
            pos_escrita_inicio is not None
            and tensores_kv is not None
            and self._paginas_compartilhadas > 0
            and estado.paginas
        ):
            idx_ini_cow = max(0, int(pos_escrita_inicio) // PAGINA_QSA)
            idx_fim_cow = min(len(estado.paginas), max(idx_ini_cow + 1, pags_alvo))
            for idx_cow in range(idx_ini_cow, idx_fim_cow):
                if self._refcount.get(estado.paginas[idx_cow], 0) > 1:
                    self.isolar_pagina_cow(estado, idx_cow, tensores_kv, todos_slots, resetar_cb)
        atuais = len(estado.paginas)
        if atuais >= pags_alvo:
            return
        faltam = pags_alvo - atuais
        self._preparar_paginas_livres(faltam, estado, todos_slots, resetar_cb)
        novas = [self._livres.pop() for _ in range(faltam)]
        self._registrar_alocacao_paginas(novas)
        estado.paginas.extend(novas)
        estado.paginas_gpu = None

    def obter_paginas_gpu(self, estado: EstadoSlotQwen4) -> Any:
        """Retorna tensor GPU `torch.int64` `[len(estado.paginas)]` com os IDs físicos do slot (em cache).

        @param estado Slot ativo.
        @return Tensor `torch.int64` contíguo em `cuda:0`.
        @llmdoc Recriado somente quando novas páginas são anexadas ou isoladas no slot.
        """
        if estado.paginas_gpu is None:
            estado.paginas_gpu = self.torch.tensor(estado.paginas, dtype=self.torch.int64, device="cuda:0")
        return estado.paginas_gpu


class CarregadorPesosQwen4MI300:
    """Carrega todos os pesos de `Qwen4-35B-A3B-FP8` (target + `mtp.*` + PLE `19,07 GiB`) diretamente em HBM3.

    @llmdoc Abre cada um dos 33 arquivos `.safetensors` no máximo uma vez, descartando apenas `model.visual.*`,
            e carrega a tabela PLE inteira na HBM3 (`cuda:0`) eliminando qualquer tráfego PCIe ou `hipHostRegister`.
    """

    def __init__(
        self,
        pasta_modelo: Path,
        torch: Any,
        *,
        rope_posicoes: int = CONTEXTO_MAXIMO_QWEN4 + 16,
        perfil_host: PerfilRecursosHost | None = None,
        log: Any = None,
    ) -> None:
        """Inicializa o carregador com o diretório do checkpoint `Qwen4-35B-A3B-FP8`.

        @param pasta_modelo Diretório contendo `config.json` e `model.safetensors.index.json`.
        @param torch Módulo torch configurado em ROCm.
        @param rope_posicoes Número de posições pré-calculadas para `cos_cache`/`sin_cache`.
        @param perfil_host Perfil dinâmico de CPU/RAM do host para carga paralela de shards.
        @param log Callback opcional `log(msg)` para telemetria.
        @return None
        @throws FileNotFoundError Se `config.json` ou `model.safetensors.index.json` não existirem.
        @llmdoc Detecta automaticamente prefixos (`model.layers.*` vs `model.language_model.layers.*`),
                e exige `mtp.*`.
        """
        self.pasta_modelo = Path(pasta_modelo)
        self.torch = torch
        self.rope_posicoes = int(rope_posicoes)
        self.perfil_host = perfil_host or PerfilRecursosHost.detectar(reserva_ram_gb=24.0)
        self._log = log or (lambda _msg: None)

        arq_cfg = self.pasta_modelo / "config.json"
        arq_idx = self.pasta_modelo / "model.safetensors.index.json"
        if not arq_cfg.is_file() or not arq_idx.is_file():
            raise FileNotFoundError(
                f"Incomplete Qwen4 checkpoint at {self.pasta_modelo} (missing config.json or index.json)"
            )

        self.config = json.loads(arq_cfg.read_text(encoding="utf-8"))
        self.text_config = self.config.get("text_config") or self.config
        self.weight_map: dict[str, str] = json.loads(arq_idx.read_text(encoding="utf-8"))["weight_map"]
        if not any(k.startswith("mtp.") for k in self.weight_map):
            raise ValueError(f"{self.pasta_modelo} has no mtp.* tensors; the Qwen4 engine requires the MTP draft.")
        self.tensores_gpu: dict[str, Any] = {}
        self.tabela_ple_gpu: Any = None
        self.metricas_shards: dict[str, Any] = {}

    def _localizar_prefixo_ple(self) -> str:
        """Acha no índice do checkpoint o prefixo comum dos shards da tabela PLE.

        @return Prefixo, por exemplo `"model.layers.1.ple.ngram_embedding.shard_"`.
        @throws KeyError Se o checkpoint não tiver tabela PLE.
        """
        for chave in self.weight_map:
            if chave.endswith(".shard_0.weight") and ".ple." in chave:
                return chave[: -len("0.weight")]
        raise KeyError("No PLE shard (`*.ple.*.shard_0.weight`) found in weight_map")

    def carregar_todos(self) -> tuple[dict[str, Any], Any]:
        """Carrega todos os pesos target + MTP + tabela PLE diretamente na HBM3 (`cuda:0`).

        @return Tupla `(tensores_gpu, tabela_ple_gpu)`.
        @throws KeyError|ValueError Se faltar algum shard ou forma estiver fora do contrato Qwen4.
        @llmdoc Mantém a tabela PLE (`19,07 GiB`) integralmente em HBM3 sem tocar RAM pinned nem PCIe.
        """
        from safetensors import safe_open

        t = self.torch
        t0 = time.monotonic()
        prefixo_ple_shard = self._localizar_prefixo_ple()
        self._log(
            f"[loader-q4] Starting direct load of {self.pasta_modelo} into HBM3 "
            f"(rope_pos={self.rope_posicoes:,})..."
        )

        # 1. Pré-calcula tabela RoPE BF16 compartilhada (1M posições = apenas 128 MiB!).
        rope_params = self.text_config.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", self.text_config.get("rope_theta", 10_000_000.0)))
        cos_cache, sin_cache = _construir_tabela_rope(t, self.rope_posicoes, 64, rope_theta, "cuda:0")
        self.tensores_gpu["rotary_emb.cos_cache"] = cos_cache
        self.tensores_gpu["rotary_emb.sin_cache"] = sin_cache

        # 2. Pré-aloca bancos contíguos fundidos na HBM3 para GDN, QSA e MoE (target + draft MTP).
        bancos_gdn_in: dict[int, Any] = {}
        for camada in CAMADAS_GDN_QWEN4:
            bancos_gdn_in[camada] = t.empty((GDN_QKVZBA_QWEN4, OCULTO_QWEN4), dtype=t.bfloat16, device="cuda:0")
            self.tensores_gpu[f"model.layers.{camada}.linear_attn.in_proj_qkvzba.weight"] = bancos_gdn_in[camada]

        bancos_qsa_qkv: dict[str, Any] = {}
        for camada in CAMADAS_QSA_QWEN4:
            chave_q = f"model.layers.{camada}.self_attn"
            bancos_qsa_qkv[chave_q] = t.empty((QSA_QKV_QWEN4, OCULTO_QWEN4), dtype=t.bfloat16, device="cuda:0")
            self.tensores_gpu[f"{chave_q}.qkv_proj.weight"] = bancos_qsa_qkv[chave_q]
        chave_dq = "draft::model.layers.0.self_attn"
        bancos_qsa_qkv[chave_dq] = t.empty((QSA_QKV_QWEN4, OCULTO_QWEN4), dtype=t.bfloat16, device="cuda:0")
        self.tensores_gpu[f"{chave_dq}.qkv_proj.weight"] = bancos_qsa_qkv[chave_dq]

        bancos_moe_rt_shgu: dict[str, Any] = {}
        bancos_moe_gate: dict[str, Any] = {}
        bancos_moe_sgu: dict[str, Any] = {}
        bancos_moe_w13: dict[str, Any] = {}
        bancos_moe_s13: dict[str, Any] = {}
        bancos_moe_w2: dict[str, Any] = {}
        bancos_moe_s2: dict[str, Any] = {}

        prefixos_moe = [f"model.layers.{c}.mlp" for c in range(NUM_CAMADAS_QWEN4)]
        prefixos_moe.append("draft::model.layers.0.mlp")

        for p in prefixos_moe:
            # Peso contíguo fundido `[1281, 2048]` BF16 = `[gate 256 | shared_gate 1 | shared_gu 1024]` (0 aumento HBM3!).
            bancos_moe_rt_shgu[p] = t.empty(
                (MOE_RT_SHGU_LINHAS, OCULTO_QWEN4), dtype=t.bfloat16, device="cuda:0"
            )
            bancos_moe_gate[p] = bancos_moe_rt_shgu[p][0 : EXPERTS_QWEN4 + 1]
            bancos_moe_sgu[p] = bancos_moe_rt_shgu[p][EXPERTS_QWEN4 + 1 : MOE_RT_SHGU_LINHAS]
            bancos_moe_w13[p] = t.empty(
                (EXPERTS_QWEN4, 2 * INTERMEDIARIO_MOE_QWEN4, OCULTO_QWEN4), dtype=t.uint8, device="cuda:0"
            )
            bancos_moe_s13[p] = t.empty(
                (EXPERTS_QWEN4, 2 * (INTERMEDIARIO_MOE_QWEN4 // 128), OCULTO_QWEN4 // 128),
                dtype=t.float32,
                device="cuda:0",
            )
            bancos_moe_w2[p] = t.empty(
                (EXPERTS_QWEN4, OCULTO_QWEN4, INTERMEDIARIO_MOE_QWEN4), dtype=t.uint8, device="cuda:0"
            )
            bancos_moe_s2[p] = t.empty(
                (EXPERTS_QWEN4, OCULTO_QWEN4 // 128, INTERMEDIARIO_MOE_QWEN4 // 128),
                dtype=t.float32,
                device="cuda:0",
            )
            self.tensores_gpu[f"{p}.w_moe_rt_shgu"] = bancos_moe_rt_shgu[p]
            self.tensores_gpu[f"{p}.experts.w13_weight"] = bancos_moe_w13[p]
            self.tensores_gpu[f"{p}.experts.w13_weight_scale"] = bancos_moe_s13[p]
            self.tensores_gpu[f"{p}.experts.w2_weight"] = bancos_moe_w2[p]
            self.tensores_gpu[f"{p}.experts.w2_weight_scale"] = bancos_moe_s2[p]

        # 3. Mede o total de linhas dos 128 shards PLE abrindo cada arquivo `.safetensors` apenas 1 vez
        #    e aloca a tabela PLE DIRETAMENTE EM HBM3 (`19,07 GiB`)!
        por_arq_ple: dict[str, list[tuple[int, str]]] = {}
        for s_idx in range(PLE_SHARDS_QWEN4):
            chave = f"{prefixo_ple_shard}{s_idx}.weight"
            arq = self.weight_map[chave]
            por_arq_ple.setdefault(arq, []).append((s_idx, chave))

        linhas_por_shard_ple: dict[int, tuple[int, str]] = {}
        for arq_ple, lista_ple in por_arq_ple.items():
            with safe_open(str(self.pasta_modelo / arq_ple), framework="pt", device="cpu") as f:
                for s_idx, chave in lista_ple:
                    forma = f.get_slice(chave).get_shape()
                    if len(forma) != 2 or int(forma[1]) != PLE_COLUNAS_QWEN4:
                        raise ValueError(f"Qwen4 PLE shard {s_idx} has unexpected shape: {forma}")
                    linhas_por_shard_ple[s_idx] = (int(forma[0]), chave)

        formas_ple: list[tuple[int, int, str]] = []
        linhas_totais_ple = 0
        for s_idx in range(PLE_SHARDS_QWEN4):
            n_lin, chave = linhas_por_shard_ple[s_idx]
            formas_ple.append((linhas_totais_ple, n_lin, chave))
            linhas_totais_ple += n_lin

        self._log(
            f"[loader-q4] Allocating PLE Engram table directly in HBM3: "
            f"{linhas_totais_ple:,} x {PLE_COLUNAS_QWEN4} = {(linhas_totais_ple * PLE_COLUNAS_QWEN4) / 1024**3:.2f} GiB..."
        )
        self.tabela_ple_gpu = t.empty((linhas_totais_ple, PLE_COLUNAS_QWEN4), dtype=t.uint8, device="cuda:0")
        mapa_ple_shard = {chave: (inicio, n_lin) for inicio, n_lin, chave in formas_ple}

        # 4. Agrupa chaves por shard .safetensors e lê os shards em paralelo via CarregadorShardsParalelo
        #    (`auto_cpus` threads), empilhando experts MoE por grupo na CPU fora de `secao_gpu()` e
        #    entrando em `secao_gpu()` exclusivamente para cópias H2D vetorizadas e shuffle em lote.
        por_arquivo: dict[str, list[str]] = {}
        for chave, arq in self.weight_map.items():
            if chave.startswith("model.visual."):
                continue
            por_arquivo.setdefault(arq, []).append(chave)

        itens_shards = sorted(por_arquivo.items())
        carregador_par = CarregadorShardsParalelo(perfil=self.perfil_host, torch_mod=t)
        fator_escala_moe = placa_ativa().LIMITES.fator_escala_fp8
        self._log(
            f"[loader-q4] Parallel read of {len(itens_shards)} shards with "
            f"{carregador_par.max_workers} CPU threads ("
            f"fator_escala_moe={fator_escala_moe}, MoE experts stacked in batches on CPU + vectorized H2D)..."
        )

        def _despachar_lote_gpu(
            lote_ple: list[tuple[int, int, Any]],
            lote_moe: dict[tuple[str, str, str], list[tuple[int, Any]]],
            lote_outros: list[tuple[str, Any]],
        ) -> None:
            if not lote_ple and not lote_moe and not lote_outros:
                return

            # Empilha e ordena grupos MoE por `(prefixo_moe, proj, campo)` na CPU, FORA de `secao_gpu()`.
            grupos_moe_prontos: list[tuple[str, str, str, list[int], bool, Any, Any | None]] = []
            for chave_grp in list(lote_moe.keys()):
                prefixo_moe, proj, campo = chave_grp
                pares = lote_moe.pop(chave_grp)
                pares.sort(key=lambda par: par[0])
                eids = [par[0] for par in pares]
                contiguo = len(eids) == 1 or all(
                    eids[i] + 1 == eids[i + 1] for i in range(len(eids) - 1)
                )
                if campo == "weight":
                    if len(pares) == 1:
                        t_stack = pares[0][1].unsqueeze(0)
                    else:
                        t_stack = t.stack([par[1] for par in pares], dim=0)
                    if not t_stack.is_contiguous():
                        t_stack = t_stack.contiguous()
                else:
                    if len(pares) == 1:
                        t_stack = pares[0][1].to(dtype=t.float32).unsqueeze(0)
                    else:
                        t_stack = t.stack([par[1] for par in pares], dim=0).to(dtype=t.float32)
                    if fator_escala_moe != 1.0:
                        t_stack = t_stack * fator_escala_moe
                    if not t_stack.is_contiguous():
                        t_stack = t_stack.contiguous()
                eids_cpu = None if contiguo else t.tensor(eids, dtype=t.int64)
                grupos_moe_prontos.append((prefixo_moe, proj, campo, eids, contiguo, t_stack, eids_cpu))

            with carregador_par.secao_gpu():
                for inicio_ple, n_lin_ple, tensor_cpu in lote_ple:
                    self.tabela_ple_gpu[inicio_ple : inicio_ple + n_lin_ple].copy_(
                        tensor_cpu, non_blocking=True
                    )
                for prefixo_moe, proj, campo, eids, contiguo, t_stack, eids_cpu in grupos_moe_prontos:
                    self._despachar_grupo_moe_lote(
                        prefixo_moe,
                        proj,
                        campo,
                        eids,
                        contiguo,
                        t_stack,
                        eids_cpu,
                        bancos_moe_w13=bancos_moe_w13,
                        bancos_moe_s13=bancos_moe_s13,
                        bancos_moe_w2=bancos_moe_w2,
                        bancos_moe_s2=bancos_moe_s2,
                    )
                for chave_l, tensor_cpu in lote_outros:
                    self._despachar_tensor_checkpoint(
                        chave_l,
                        tensor_cpu,
                        bancos_gdn_in=bancos_gdn_in,
                        bancos_qsa_qkv=bancos_qsa_qkv,
                        bancos_moe_gate=bancos_moe_gate,
                        bancos_moe_sgu=bancos_moe_sgu,
                        bancos_moe_w13=bancos_moe_w13,
                        bancos_moe_s13=bancos_moe_s13,
                        bancos_moe_w2=bancos_moe_w2,
                        bancos_moe_s2=bancos_moe_s2,
                    )
                t.cuda.current_stream().synchronize()
            lote_ple.clear()
            grupos_moe_prontos.clear()
            lote_outros.clear()

        def _processar_shard(_idx: int, item: tuple[str, list[str]]) -> int:
            arq, chaves = item
            lote_ple: list[tuple[int, int, Any]] = []
            lote_moe: dict[tuple[str, str, str], list[tuple[int, Any]]] = {}
            lote_outros: list[tuple[str, Any]] = []
            bytes_lote = 0
            with safe_open(str(self.pasta_modelo / arq), framework="pt", device="cpu") as f:
                for chave in chaves:
                    if chave in mapa_ple_shard:
                        tensor_cpu = f.get_tensor(chave).view(t.uint8)
                        if not tensor_cpu.is_contiguous():
                            tensor_cpu = tensor_cpu.contiguous()
                        inicio_ple, n_lin_ple = mapa_ple_shard[chave]
                        lote_ple.append((inicio_ple, n_lin_ple, tensor_cpu))
                    else:
                        info_moe = self._extrair_chave_expert_moe(chave)
                        if info_moe is not None:
                            prefixo_moe, eid, proj, campo = info_moe
                            tensor_cpu = f.get_tensor(chave)
                            if campo == "weight":
                                tensor_cpu = tensor_cpu.view(t.uint8)
                            lote_moe.setdefault((prefixo_moe, proj, campo), []).append((eid, tensor_cpu))
                        else:
                            tensor_cpu = f.get_tensor(chave)
                            lote_outros.append((chave, tensor_cpu))
                    bytes_lote += int(tensor_cpu.element_size()) * int(tensor_cpu.nelement())
                    if bytes_lote >= LIMIAR_STAGING_SHARD_BYTES:
                        _despachar_lote_gpu(lote_ple, lote_moe, lote_outros)
                        bytes_lote = 0
            _despachar_lote_gpu(lote_ple, lote_moe, lote_outros)
            return len(chaves)

        def _progresso_shards(concluidos: int, total: int, _decorrido_s: float) -> None:
            if concluidos % 8 == 0 or concluidos == total:
                self._log(
                    f"[loader-q4] Shards read: {concluidos}/{total} ({time.monotonic() - t0:.1f}s)"
                )

        carregador_par.carregar_shards(
            itens_shards,
            _processar_shard,
            callback_progresso=_progresso_shards,
        )
        self.metricas_shards = carregador_par.metricas()

        if "lm_head.weight" not in self.tensores_gpu and "model.embed_tokens.weight" in self.tensores_gpu:
            self.tensores_gpu["lm_head.weight"] = self.tensores_gpu["model.embed_tokens.weight"]

        t.cuda.synchronize()
        livre_fim, total_gpu = t.cuda.mem_get_info(0)
        self._log(
            f"[loader-q4] Parallel load ({carregador_par.max_workers} threads) completed in "
            f"{time.monotonic() - t0:.1f}s "
            f"(HBM3 free={(livre_fim / 1024**3):.2f} / {(total_gpu / 1024**3):.2f} GiB, "
            f"PLE 100% resident in HBM3)"
        )
        return self.tensores_gpu, self.tabela_ple_gpu

    def _despachar_subbloco_qsa(
        self,
        prefixo_qsa: str,
        sub: str,
        tensor_cpu: Any,
        bancos_qsa_qkv: dict[str, Any],
    ) -> None:
        """Carrega um tensor de `self_attn.*` (target ou draft MTP) para os bancos QSA Qwen4 na HBM3.

        @param prefixo_qsa Ex.: `'model.layers.3.self_attn'` ou `'draft::model.layers.0.self_attn'`.
        @param sub Sufixo após `self_attn.`.
        @param tensor_cpu Tensor lido do safetensors na CPU.
        @param bancos_qsa_qkv Mapa de bancos `qkv_proj.weight` (`[9216, 2048]`).
        @return None
        @llmdoc De-intercala `q_proj [8192, 2048]` (`[16, 2, 256, 2048]`) em `gate [0:4096] | q [4096:8192]`.
        """
        t = self.torch
        if sub == "q_proj.weight":
            q_gpu = tensor_cpu.to(device="cuda:0", dtype=t.bfloat16)
            gate, q = _deintercalar_q_gate_bf16(q_gpu, num_cabecas=QSA_HQ_QWEN4, dim_cabeca=QSA_D_QWEN4)
            bancos_qsa_qkv[prefixo_qsa][0:4096].copy_(gate)
            bancos_qsa_qkv[prefixo_qsa][4096:8192].copy_(q)
        elif sub == "k_proj.weight":
            bancos_qsa_qkv[prefixo_qsa][8192:8704].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
        elif sub == "v_proj.weight":
            bancos_qsa_qkv[prefixo_qsa][8704:9216].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
        elif sub in (
            "indexer.index_qk_proj.weight",
            "o_proj.weight",
            "q_norm.weight",
            "k_norm.weight",
            "indexer.q_layernorm.weight",
            "indexer.k_layernorm.weight",
        ):
            self.tensores_gpu[f"{prefixo_qsa}.{sub}"] = (
                tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
            )

    def _despachar_subbloco_moe(
        self,
        prefixo_moe: str,
        sub: str,
        tensor_cpu: Any,
        *,
        bancos_moe_gate: dict[str, Any],
        bancos_moe_sgu: dict[str, Any],
        bancos_moe_w13: dict[str, Any],
        bancos_moe_s13: dict[str, Any],
        bancos_moe_w2: dict[str, Any],
        bancos_moe_s2: dict[str, Any],
    ) -> None:
        """Carrega um tensor de `mlp.*` (target ou draft MTP) para os bancos MoE Qwen4 na HBM3.

        @param prefixo_moe Ex.: `'model.layers.0.mlp'` ou `'draft::model.layers.0.mlp'`.
        @param sub Sufixo após `mlp.`.
        @param tensor_cpu Tensor lido do safetensors na CPU.
        @return None
        @llmdoc Aplica o formato FP8 da placa, `shuffle16x16` e o fator de escala da placa.
        """
        t = self.torch
        fator_escala = placa_ativa().LIMITES.fator_escala_fp8
        if sub == "gate.weight":
            bancos_moe_gate[prefixo_moe][0:EXPERTS_QWEN4].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
        elif sub == "shared_expert_gate.weight":
            bancos_moe_gate[prefixo_moe][EXPERTS_QWEN4 : EXPERTS_QWEN4 + 1].copy_(
                tensor_cpu.reshape(1, OCULTO_QWEN4).to(dtype=t.bfloat16), non_blocking=False
            )
        elif sub == "shared_expert.gate_proj.weight":
            bancos_moe_sgu[prefixo_moe][0:INTERMEDIARIO_MOE_QWEN4].copy_(
                tensor_cpu.to(dtype=t.bfloat16), non_blocking=False
            )
        elif sub == "shared_expert.up_proj.weight":
            bancos_moe_sgu[prefixo_moe][INTERMEDIARIO_MOE_QWEN4 : 2 * INTERMEDIARIO_MOE_QWEN4].copy_(
                tensor_cpu.to(dtype=t.bfloat16), non_blocking=False
            )
        elif sub == "shared_expert.down_proj.weight":
            self.tensores_gpu[f"{prefixo_moe}.shared_expert.down_proj.weight"] = (
                tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
            )
        elif sub.startswith("experts."):
            p_exp = sub.split(".")
            if len(p_exp) != 4 or not p_exp[1].isdigit():
                return
            eid = int(p_exp[1])
            proj = p_exp[2]
            campo = p_exp[3]
            if campo == "weight":
                u8_gpu = bytes_fp8_da_placa(tensor_cpu.view(t.uint8).to(device="cuda:0"))
                shuf = _shuffle_fp8_16x16(u8_gpu)
                if proj == "gate_proj":
                    bancos_moe_w13[prefixo_moe][eid, 0:INTERMEDIARIO_MOE_QWEN4, :].copy_(shuf)
                elif proj == "up_proj":
                    bancos_moe_w13[prefixo_moe][
                        eid, INTERMEDIARIO_MOE_QWEN4 : 2 * INTERMEDIARIO_MOE_QWEN4, :
                    ].copy_(shuf)
                elif proj == "down_proj":
                    bancos_moe_w2[prefixo_moe][eid].copy_(shuf)
            elif campo == "weight_scale_inv":
                esc = tensor_cpu.to(device="cuda:0", dtype=t.float32) * fator_escala
                ni = INTERMEDIARIO_MOE_QWEN4 // 128  # 4
                if proj == "gate_proj":
                    bancos_moe_s13[prefixo_moe][eid, 0:ni, :].copy_(esc)
                elif proj == "up_proj":
                    bancos_moe_s13[prefixo_moe][eid, ni : 2 * ni, :].copy_(esc)
                elif proj == "down_proj":
                    bancos_moe_s2[prefixo_moe][eid].copy_(esc)

    @staticmethod
    def _extrair_chave_expert_moe(chave: str) -> tuple[str, int, str, str] | None:
        """Identifica tensores de experts MoE (`weight` ou `weight_scale_inv`) para agrupamento em lote na CPU.

        @param chave Nome completo do tensor no `model.safetensors.index.json`.
        @return Tupla `(prefixo_moe, eid, proj, campo)` se for tensor de expert MoE suportado, ou `None`.
        @llmdoc Aceita tanto `model.language_model.layers.*` quanto `model.layers.*` e `mtp.layers.0.*`,
                preservando correspondência exata com `_despachar_tensor_checkpoint` e `_despachar_subbloco_moe`.
        """
        chave_norm = (
            "model." + chave[len("model.language_model.") :]
            if chave.startswith("model.language_model.")
            else chave
        )
        prefixo_moe: str | None = None
        sub: str | None = None
        if chave_norm.startswith("mtp.layers.0.mlp.experts."):
            prefixo_moe = "draft::model.layers.0.mlp"
            sub = chave_norm[len("mtp.layers.0.mlp.") :]
        elif chave_norm.startswith("model.layers."):
            resto = chave_norm[len("model.layers.") :]
            partes = resto.split(".", 1)
            if len(partes) == 2 and partes[0].isdigit() and partes[1].startswith("mlp.experts."):
                prefixo_moe = f"model.layers.{int(partes[0])}.mlp"
                sub = partes[1][len("mlp.") :]
        if prefixo_moe is None or sub is None:
            return None
        p_exp = sub.split(".")
        if len(p_exp) != 4 or not p_exp[1].isdigit():
            return None
        proj = p_exp[2]
        campo = p_exp[3]
        if proj not in ("gate_proj", "up_proj", "down_proj") or campo not in ("weight", "weight_scale_inv"):
            return None
        return prefixo_moe, int(p_exp[1]), proj, campo

    def _despachar_grupo_moe_lote(
        self,
        prefixo_moe: str,
        proj: str,
        campo: str,
        eids: list[int],
        contiguo: bool,
        t_stack: Any,
        eids_cpu: Any | None,
        *,
        bancos_moe_w13: dict[str, Any],
        bancos_moe_s13: dict[str, Any],
        bancos_moe_w2: dict[str, Any],
        bancos_moe_s2: dict[str, Any],
    ) -> None:
        """Transfere e grava em lote na HBM3 um grupo homogêneo `(prefixo_moe, proj, campo)` de experts MoE.

        @param prefixo_moe Prefixo do bloco MoE (`'model.layers.L.mlp'` ou `'draft::model.layers.0.mlp'`).
        @param proj Projeção (`'gate_proj'`, `'up_proj'` ou `'down_proj'`).
        @param campo Campo do expert (`'weight'` ou `'weight_scale_inv'`).
        @param eids Lista ordenada dos índices de experts presentes em `t_stack`.
        @param contiguo Se `True`, `eids` forma faixa contígua `[e0, e0 + len(eids))`, permitindo fatia direta.
        @param t_stack Tensor CPU contíguo `[B, N, K]` (`uint8` para pesos, `float32` já escalado para escalas).
        @param eids_cpu Tensor CPU `int64` `[B]` quando `contiguo=False`, ou `None` quando `contiguo=True`.
        @return None
        @llmdoc Executa 1 única transferência H2D, 1 única adaptação ao FP8 da placa, 1 único
                `_shuffle_fp8_16x16_lote` e 1 única cópia em lote (`slice.copy_` ou `index_copy_`) por grupo,
                com equivalência bit-a-bit ao caminho individual de `_despachar_subbloco_moe`.
        """
        e0 = eids[0]
        n_exp = len(eids)
        if campo == "weight":
            u8_gpu = bytes_fp8_da_placa(t_stack.to(device="cuda:0", non_blocking=True))
            shuf = _shuffle_fp8_16x16_lote(u8_gpu)
            if proj == "gate_proj":
                alvo = bancos_moe_w13[prefixo_moe][:, 0:INTERMEDIARIO_MOE_QWEN4, :]
            elif proj == "up_proj":
                alvo = bancos_moe_w13[prefixo_moe][
                    :, INTERMEDIARIO_MOE_QWEN4 : 2 * INTERMEDIARIO_MOE_QWEN4, :
                ]
            elif proj == "down_proj":
                alvo = bancos_moe_w2[prefixo_moe]
            else:
                return
            if contiguo:
                alvo[e0 : e0 + n_exp].copy_(shuf)
            else:
                eids_gpu = eids_cpu.to(device="cuda:0", non_blocking=True)
                alvo.index_copy_(0, eids_gpu, shuf)
        elif campo == "weight_scale_inv":
            esc_gpu = t_stack.to(device="cuda:0", non_blocking=True)
            ni = INTERMEDIARIO_MOE_QWEN4 // 128  # 4
            if proj == "gate_proj":
                alvo = bancos_moe_s13[prefixo_moe][:, 0:ni, :]
            elif proj == "up_proj":
                alvo = bancos_moe_s13[prefixo_moe][:, ni : 2 * ni, :]
            elif proj == "down_proj":
                alvo = bancos_moe_s2[prefixo_moe]
            else:
                return
            if contiguo:
                alvo[e0 : e0 + n_exp].copy_(esc_gpu)
            else:
                eids_gpu = eids_cpu.to(device="cuda:0", non_blocking=True)
                alvo.index_copy_(0, eids_gpu, esc_gpu)

    def _despachar_tensor_checkpoint(
        self,
        chave: str,
        tensor_cpu: Any,
        *,
        bancos_gdn_in: dict[int, Any],
        bancos_qsa_qkv: dict[str, Any],
        bancos_moe_gate: dict[str, Any],
        bancos_moe_sgu: dict[str, Any],
        bancos_moe_w13: dict[str, Any],
        bancos_moe_s13: dict[str, Any],
        bancos_moe_w2: dict[str, Any],
        bancos_moe_s2: dict[str, Any],
    ) -> None:
        """Encaminha um tensor do checkpoint Qwen4 (target ou `mtp.*`) para o destino exato na HBM3.

        @param chave Nome completo do tensor no `model.safetensors.index.json`.
        @param tensor_cpu Tensor carregado na CPU pelo `safe_open`.
        @return None
        @llmdoc Aceita tanto `model.language_model.*` quanto `model.*` (normalização transparente).
        """
        t = self.torch
        chave_norm = (
            "model." + chave[len("model.language_model.") :]
            if chave.startswith("model.language_model.")
            else chave
        )

        if chave_norm == "lm_head.weight":
            self.tensores_gpu["lm_head.weight"] = tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
            return
        if chave_norm == "model.embed_tokens.weight":
            self.tensores_gpu["model.embed_tokens.weight"] = (
                tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
            )
            return
        if chave_norm.startswith("model.hyper_connection_mixer."):
            self.tensores_gpu[chave_norm] = tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
            return

        # Bloco MTP draft (`mtp.*`).
        if chave_norm.startswith("mtp."):
            suf_mtp = chave_norm[len("mtp.") :]
            if suf_mtp in (
                "fc_embedding.weight",
                "fc_hidden.weight",
                "pre_fc_norm_embedding.weight",
                "pre_fc_norm_hidden.weight",
            ):
                self.tensores_gpu[f"draft::mtp.{suf_mtp}"] = (
                    tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
                )
                return
            if suf_mtp.startswith("hyper_connection_mixer."):
                self.tensores_gpu[f"draft::model.{suf_mtp}"] = (
                    tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
                )
                return
            if suf_mtp.startswith("layers.0."):
                sub0 = suf_mtp[len("layers.0.") :]
                if sub0.startswith("attn_hyper_connection.") or sub0.startswith("mlp_hyper_connection."):
                    self.tensores_gpu[f"draft::model.layers.0.{sub0}"] = (
                        tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
                    )
                    return
                if sub0.startswith("self_attn."):
                    self._despachar_subbloco_qsa(
                        "draft::model.layers.0.self_attn", sub0[len("self_attn.") :], tensor_cpu, bancos_qsa_qkv
                    )
                    return
                if sub0.startswith("mlp."):
                    self._despachar_subbloco_moe(
                        "draft::model.layers.0.mlp",
                        sub0[len("mlp.") :],
                        tensor_cpu,
                        bancos_moe_gate=bancos_moe_gate,
                        bancos_moe_sgu=bancos_moe_sgu,
                        bancos_moe_w13=bancos_moe_w13,
                        bancos_moe_s13=bancos_moe_s13,
                        bancos_moe_w2=bancos_moe_w2,
                        bancos_moe_s2=bancos_moe_s2,
                    )
            return

        prefixo_camada = "model.layers."
        if not chave_norm.startswith(prefixo_camada):
            return

        resto = chave_norm[len(prefixo_camada) :]
        partes = resto.split(".", 1)
        if len(partes) != 2 or not partes[0].isdigit():
            return
        camada = int(partes[0])
        suf = partes[1]
        base_buf = f"model.layers.{camada}"

        # 1. Hyper-Connections (attn e mlp).
        if suf.startswith("attn_hyper_connection.") or suf.startswith("mlp_hyper_connection."):
            self.tensores_gpu[f"{base_buf}.{suf}"] = tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
            return

        # 2. PLE da camada 1.
        if camada == 1 and suf.startswith("ple."):
            suf_ple = suf[len("ple.") :]
            if suf_ple == "conv1d.weight":
                self.tensores_gpu["model.layers.1.ple.conv1d.weight"] = (
                    tensor_cpu.reshape(HC_LARGURA_QWEN4, 4).to(device="cuda:0", dtype=t.bfloat16).contiguous()
                )
            elif suf_ple in ("ple_embedding.ngram_embedding.weight_scale", "ngram_embedding.weight_scale"):
                self.tensores_gpu["model.layers.1.ple.ngram_embedding.weight_scale"] = (
                    tensor_cpu.to(device="cuda:0", dtype=t.float32).reshape(1).contiguous()
                )
            elif suf_ple.startswith("ple_embedding."):
                nome_const = suf_ple[len("ple_embedding.") :]
                self.tensores_gpu[f"model.layers.1.ple.{nome_const}"] = (
                    tensor_cpu.to(device="cuda:0", dtype=t.int64).contiguous()
                )
            elif suf_ple in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                self.tensores_gpu[f"model.layers.1.ple.{suf_ple}"] = (
                    tensor_cpu.to(device="cuda:0", dtype=t.int64).contiguous()
                )
            else:
                self.tensores_gpu[f"model.layers.1.ple.{suf_ple}"] = (
                    tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
                )
            return

        # 3. Camadas GDN (`linear_attn`).
        if suf.startswith("linear_attn."):
            sub = suf[len("linear_attn.") :]
            if sub == "in_proj_qkv.weight":
                bancos_gdn_in[camada][0:GDN_CONV_C_QWEN4].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
            elif sub == "in_proj_z.weight":
                bancos_gdn_in[camada][GDN_CONV_C_QWEN4 : GDN_CONV_C_QWEN4 + GDN_Z_DIM_QWEN4].copy_(
                    tensor_cpu.to(dtype=t.bfloat16), non_blocking=False
                )
            elif sub == "in_proj_b.weight":
                off_b = GDN_CONV_C_QWEN4 + GDN_Z_DIM_QWEN4
                bancos_gdn_in[camada][off_b : off_b + GDN_HV_QWEN4].copy_(
                    tensor_cpu.to(dtype=t.bfloat16), non_blocking=False
                )
            elif sub == "in_proj_a.weight":
                off_a = GDN_CONV_C_QWEN4 + GDN_Z_DIM_QWEN4 + GDN_HV_QWEN4
                bancos_gdn_in[camada][off_a : off_a + GDN_HV_QWEN4].copy_(
                    tensor_cpu.to(dtype=t.bfloat16), non_blocking=False
                )
            elif sub == "in_proj_qkvzba.weight":
                bancos_gdn_in[camada].copy_(tensor_cpu.to(dtype=t.bfloat16), non_blocking=False)
            elif sub == "conv1d.weight":
                self.tensores_gpu[f"{base_buf}.linear_attn.conv1d.weight"] = (
                    tensor_cpu.reshape(GDN_CONV_C_QWEN4, 4).to(device="cuda:0", dtype=t.bfloat16).contiguous()
                )
            elif sub in ("A_log", "dt_bias", "norm.weight", "out_proj.weight"):
                self.tensores_gpu[f"{base_buf}.linear_attn.{sub}"] = (
                    tensor_cpu.to(device="cuda:0", dtype=t.bfloat16).contiguous()
                )
            return

        # 4. Camadas QSA (`self_attn`).
        if suf.startswith("self_attn."):
            self._despachar_subbloco_qsa(
                f"{base_buf}.self_attn", suf[len("self_attn.") :], tensor_cpu, bancos_qsa_qkv
            )
            return

        # 5. Camadas MoE (`mlp`).
        if suf.startswith("mlp."):
            self._despachar_subbloco_moe(
                f"{base_buf}.mlp",
                suf[len("mlp.") :],
                tensor_cpu,
                bancos_moe_gate=bancos_moe_gate,
                bancos_moe_sgu=bancos_moe_sgu,
                bancos_moe_w13=bancos_moe_w13,
                bancos_moe_s13=bancos_moe_s13,
                bancos_moe_w2=bancos_moe_w2,
                bancos_moe_s2=bancos_moe_s2,
            )


class MotorQwen4MI300:
    """Motor standalone nativo para `Qwen4-35B-A3B-FP8` (contexto 1M, PLE em HBM3, MTP3).

    @llmdoc Combina prefill matricial HIP (`CHUNK=16384`, `*_q4` + `mk_qsa_atencao_esparsa_prefill_bf16`)
            com decode especulativo `T=4` MTP3 + Prompt/Suffix Lookup O(1), rollback bit-exato por replay dos tokens
            aceitos (`mk_q4_gdn_passo_fundido_replay_bf16`) e pool paginado dinâmico QSA até `1.048.576` tokens.
    """

    _vocabulario_controle: VocabularioControle | None = None

    def __init__(
        self,
        *,
        pasta_modelo: Path = PASTA_MODELO_QWEN4_PADRAO,
        pasta_core: Path | None = None,
        contexto_max: int = CONTEXTO_MAXIMO_QWEN4,
        vagas: int = 8,
        habilitar_lookup_compartilhado: bool = True,
        log: Any = None,
    ) -> None:
        """Carrega `Qwen4-35B-A3B-FP8` e tabela PLE diretamente na HBM3 e inicializa o pool paginado 1M.

        @param pasta_modelo Caminho do checkpoint `Qwen4-35B-A3B-FP8`.
        @param pasta_core Diretório contendo os binários HIP compilados (`qwen4_decode.so`, `prefill.so`, `dflash2_draft.so`).
                          Quando `None`, resolve dinamicamente via `pasta_core_padrao_gpu(torch_mod=torch)`.
        @param contexto_max Contexto máximo por vaga em tokens (múltiplo de 16 até `1.048.576`).
        @param vagas Número de slots independentes em cache LRU (`1..16`, padrão `8`).
        @param log Callback opcional `log(msg)`.
        @return None
        @throws ValueError Se `contexto_max` ou `vagas` forem inválidos.
        @throws RuntimeError Se não houver GPU ROCm disponível.
        @llmdoc Mantém a mesma assinatura pública de `MotorStandaloneMI300.__init__`.
        """
        if contexto_max < 256 or contexto_max > CONTEXTO_MAXIMO_QWEN4 or contexto_max % PAGINA_QSA != 0:
            raise ValueError(
                f"contexto_max must be a multiple of {PAGINA_QSA} in [256, {CONTEXTO_MAXIMO_QWEN4}], "
                f"got {contexto_max}"
            )
        if vagas < 1 or vagas > 16:
            raise ValueError(f"vagas must be in [1, 16], got {vagas}")

        self.pasta_modelo = Path(pasta_modelo)
        self.contexto_max = int(contexto_max)
        self.vagas = int(vagas)
        self.colunas_qsa = self.contexto_max // PAGINA_QSA
        self._log = log or (lambda msg: print(msg, flush=True))
        self._trava_gpu = threading.Lock()
        self._cond_slots = threading.Condition(self._trava_gpu)
        self._fechado = False
        self._encerrando = False

        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("ROCm GPU unavailable on this host")

        self.pasta_core = pasta_core_padrao_gpu() if pasta_core is None else Path(pasta_core)

        self._limites = placa_ativa().LIMITES
        self._teto_paginas_qsa = self._limites.qwen4_teto_paginas_qsa
        self.paginas_qsa = min(self.vagas * self.colunas_qsa, self._teto_paginas_qsa)

        self._lib_hip = carregar_lib_prefill(self.pasta_core)
        self._lib_lookup = self._lib_hip
        self._lib_spec = carregar_biblioteca("speculative_tree", self.pasta_core)
        self._lib_dec = carregar_biblioteca("qwen4_decode", self.pasta_core)
        self._lib_dflash2 = carregar_biblioteca("dflash2_draft", self.pasta_core)
        self._limiar_prefill_curto_prioridade: int = LIMIAR_PREFILL_CURTO_PRIORIDADE_QWEN4
        self._max_furafila_curtos_por_longo: int = MAX_FURAFILA_CURTOS_POR_LONGO_QWEN4
        self._total_admissoes_prioridade_curta: int = 0
        self._total_admissoes_entre_chunks: int = 0
        self._qwen4_chunk_prefill_preemptivo: int = CHUNK_PREFILL_PREEMPTIVO_QWEN4_PADRAO
        self._qwen4_decode_passos_por_chunk_preemptivo: int = (
            DECODE_PASSOS_POR_CHUNK_PREEMPTIVO_QWEN4_PADRAO
        )
        self._qwen4_a6_orcamento_decode_fracao: float = A6_ORCAMENTO_DECODE_FRACAO_QWEN4_PADRAO
        self._qwen4_a6_ema_decode_ms: float = self._limites.qwen4_passo_decode_inicial_ms
        # DFlash2 HIP Graph (`MK_QWEN4_DFLASH2`: `0` desativa, `1` exige checkpoint fail-loud, `auto` ativa se checkpoint existir).
        self._usar_dflash2, self._dflash2_sonda_rapida_1passo = _resolver_flags_dflash2_qwen4_env(self._log)
        self._dflash2_max_b: int = _ler_dflash2_max_b_qwen4()
        self._dflash2_al_min: float = _ler_dflash2_al_min_qwen4()
        self._dflash2_histerese_passos_min: int = _ler_dflash2_histerese_passos_min()
        self._dflash2_rehabilitar_cooldown_base: int = _ler_dflash2_rehabilitar_cooldown_base()
        self._dflash2_rehabilitar_sonda_passos: int = _ler_dflash2_rehabilitar_sonda_passos()
        self._dflash2_min_novos_reativar: int = _ler_dflash2_min_novos_reativar()
        self._dflash2_motor: Any = None
        self._dflash2_camadas: tuple[int, ...] = ()
        self._dflash2_mapa_camadas: dict[int, int] = {}
        self._buf_dflash2_taps_b1: Any = None
        self._buf_dflash2_taps_lote: Any = None
        self._buf_dflash2_pos_atual: Any = None
        self._dflash2_taps_pend_slots: dict[int, Any] = {}
        self._buf_dflash2_ids_ple_ext_lote_t8: Any = None
        self._pin_dflash2_ids_ple_ext_lote_t8: Any = None
        self._pin_dflash2_ids_ple_ext_lote_t8_np: Any = None
        self._buf_dflash2_ent_ple_conv_lote_t8: Any = None
        self._grafos_megagrafo_dflash2_b1: dict[tuple[int, bool, bool], Any] = {}
        self._grafos_megagrafo_dflash2_lote: dict[tuple[int, int, bool, bool], Any] = {}
        self._dflash2_staging: dict[tuple[int, int], _StagingDFlash2Qwen4] = {}
        self._total_passos_dflash2: int = 0
        self._total_tokens_aceitos_dflash2: int = 0
        self._total_passos_megagrafo_dflash2: int = 0
        self._total_passos_dflash2_rebaixado_histerese: int = 0
        self._total_slots_dflash2_rebaixados_histerese: int = 0
        self._total_repromocoes_dflash2: int = 0
        self._total_repromocoes_dflash2_sucesso: int = 0
        self._total_taps_ressinc_dflash2: int = 0
        self._total_rewinds_dflash2: int = 0
        self._total_reativacoes_curtas_dflash2: int = 0
        self._passos_overlap_dflash2: int = 0
        self._scratch_prefill_curto: dict[str, Any] = {}

        # Detecta dinamicamente CPU+RAM do host para carga paralela, Tier 2 RAM, tokenização e lookup compartilhado.
        self._perfil_host = PerfilRecursosHost.detectar(reserva_ram_gb=24.0)
        self._log(self._perfil_host.resumo_log())

        self._log("[engine-q4] Loading the official Qwen4-35B-A3B-FP8 tokenizer...")
        pasta_tok = self.pasta_modelo / "tokenizer-compat"
        origem_tok = pasta_tok if (pasta_tok / "tokenizer.json").is_file() else self.pasta_modelo
        self.tokenizador = AutoTokenizer.from_pretrained(str(origem_tok), local_files_only=True)
        self._formato_conversa = CodificadorQwen4(self.pasta_modelo)
        self.eos_ids = self._extrair_eos_ids()
        self._vocabulario_controle = VocabularioControle.de_tokenizador_hf(
            self.tokenizador, tamanho_logits=VOCAB_QWEN4, ids_fim=self.eos_ids
        )

        # Carrega pesos target + MTP + tabela PLE (19,07 GiB) em paralelo multi-thread direto para HBM3.
        carregador = CarregadorPesosQwen4MI300(
            self.pasta_modelo,
            torch,
            rope_posicoes=self.contexto_max + 16,
            perfil_host=self._perfil_host,
            log=self._log,
        )
        self.pesos_gpu, self.tabela_ple_gpu = carregador.carregar_todos()
        self._metricas_carga_shards = dict(carregador.metricas_shards)
        self._cos_cache = self.pesos_gpu["rotary_emb.cos_cache"]
        self._sin_cache = self.pesos_gpu["rotary_emb.sin_cache"]

        # Custo fixo no startup: `~487 MiB` de HBM3 (`q8` INT8 + `escala`/`cota` FP32) e `~0,25 s` de quantização.
        self._lm_head_poda2_max_l: int = self._limites.qwen4_poda2_max_l
        # GDN Deferred Register-Replay: slots com tokens aceitos que `S` ainda não recebeu.
        self._gdn_replay_sujo_slots: set[int] = set()
        try:
            pass
        except ValueError:
            pass
        # A/B medido em silício (v18): fusão `sn16_sk8_fp8` (0,503 ms, 12,0 us/call, 100% das 304 CUs) +
        # `mk_q4_moe_decode_down_scatter_rotas_f32_fp8` (`down_scatter_n64_f32_fp8`, 0,311 ms, 0 launch de
        # `quant_inter`) venceu `sk16` + `down_n64` em `B=1` (`5,60 ms/p` vs `5,89 ms/p`, `-0,29 ms/p`!) e `B=4`
        # (`1.128,9 tok/s`).
        self._lm_head_poda2: dict[str, Any] | None = None
        if "lm_head.weight" in self.pesos_gpu:
            t_poda = time.monotonic()
            with torch.inference_mode():
                self._lm_head_poda2 = _gerar_poda2_lm_head_q4(torch, self.pesos_gpu["lm_head.weight"])
            bytes_poda = sum(int(v.numel()) * int(v.element_size()) for v in self._lm_head_poda2.values())
            self._log(
                f"[engine-q4] CABECA-PODA (exact poda2 INT8) generated in {time.monotonic() - t_poda:.2f}s "
                f"({bytes_poda / 1024**2:.1f} MiB HBM3, 2× less read traffic in lm_head_argmax)."
            )

        # Carrega a torre visual standalone BF16 (`out_hidden_size=2048`, ~0,9 GiB HBM3) se `vision_config` existir.
        self._cfg_visao, self._torre_visual, self._prep_visao = carregar_torre_visual_opcional(
            self.pasta_modelo,
            device="cuda:0",
            dtype=torch.bfloat16,
            log=self._log,
            tokenizador=self.tokenizador,
            limite_tokens=self.contexto_max,
        )

        self._lut_ple_bf16 = construir_lut_ple_fp8_bf16(
            torch,
            self.pesos_gpu["model.layers.1.ple.ngram_embedding.weight_scale"],
            device="cuda:0",
        )
        self._ple_mult_u64 = (
            self.pesos_gpu["model.layers.1.ple.layer_multipliers"].cpu().numpy().astype(np.uint64)
        )
        self._ple_sizes_i64 = (
            self.pesos_gpu["model.layers.1.ple.ngram_heads_vocab_sizes"].cpu().numpy().astype(np.int64)
        )
        self._ple_offs_i64 = (
            self.pesos_gpu["model.layers.1.ple.ngram_heads_offsets"].cpu().numpy().astype(np.int64)
        )

        self._prefixos_qsa: list[str] = [f"model.layers.{c}.self_attn" for c in CAMADAS_QSA_QWEN4]
        self._prefixos_qsa.append("draft::model.layers.0.self_attn")
        self.estados_gpu: dict[str, Any] = {}
        self._pagina_pad: int = self.paginas_qsa
        self._slot_pad: int = self.vagas
        self._buckets_lote: tuple[int, ...] = tuple(b for b in BUCKETS_LOTE_QWEN4 if b <= self.vagas)
        self._b_max_lote: int = max(self._buckets_lote)
        self._alocar_estados_gpu()
        self._scratch_moe: dict[str, Any] = {}
        self._gdn_replay_n_vagas: int = self.vagas + 1
        self._gdn_replay_t_cap: int = T_PASSO_LOOKUP_T8
        self._gdn_replay_buf_all: Any = (
            (torch.zeros(
                (
                    len(CAMADAS_GDN_QWEN4),
                    2,
                    self._gdn_replay_n_vagas,
                    self._gdn_replay_t_cap,
                    GDN_HV_QWEN4,
                    GDN_REPLAY_STRIDE_QWEN4,
                ),
                dtype=torch.float32,
                device="cuda:0",
            ))
        )
        self._dev_gdn_replay_n: Any = torch.zeros((self._gdn_replay_n_vagas,), dtype=torch.int32, device="cuda:0")
        self._dev_gdn_buf_idx: Any = torch.zeros((self._gdn_replay_n_vagas,), dtype=torch.int32, device="cuda:0")
        self._gdn_s_base_ptrs_gpu: Any = None
        self._pin_flush_slot_ids: Any = torch.zeros((self._gdn_replay_n_vagas,), dtype=torch.int32, pin_memory=True)
        self._pin_flush_slot_ids_np: Any = self._pin_flush_slot_ids.numpy()
        self._buf_flush_slot_ids_gpu: Any = torch.zeros((self._gdn_replay_n_vagas,), dtype=torch.int32, device="cuda:0")
        self._ev_flush_slot_ids_obj: Any = None
        self._ev_flush_slot_ids_pendente: Any = None
        self._pin_slot_id_b1: Any = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
        self._pin_aceitos_b1: Any = torch.ones((1,), dtype=torch.int32, pin_memory=True)

        # Buffers estáticos pré-alocados de decode e cache de HIP Graphs (`torch.cuda.CUDAGraph`).
        # `B=1` é 100% agnóstico a slot: chave `(L, eh_longo, salvar_logits_t1)` serve TODOS os slots sem recaptura!
        self._buf_paginas_chave: tuple[int, int, int, int] | None = None
        self._buf_paginas_prefixo_versao_hg: int = -1
        self._slot_ptrs_b1_atual: int | None = None
        self._grafos_target: dict[tuple[int, bool, bool], Any] = {}
        self._grafos_draft_sync: dict[tuple[int, bool], Any] = {}
        self._grafos_draft_cadeia: dict[bool, Any] = {}
        self._grafos_megagrafo_b1: dict[bool, Any] = {}
        self._grafos_megagrafo_b1_temp: dict[bool, Any] = {}
        self._passos_megagrafo_b1_temp: int = 0
        self._estado_megagrafo_b1_pendente: tuple[EstadoSlotQwen4, int] | None = None
        self._grafos_target_lote: dict[tuple[int, bool], Any] = {}
        self._grafos_draft_lote: dict[tuple[int, bool], Any] = {}
        self._grafos_megagrafo_lote: dict[tuple[int, bool], Any] = {}
        self._grafos_megagrafo_lote_temp: dict[tuple[int, bool], Any] = {}
        self._passos_megagrafo_lote: int = 0
        self._passos_megagrafo_lote_temp: int = 0
        self._voo_megagrafo_lote: dict[str, Any] | None = None
        self._voo_megagrafo_b1: dict[str, Any] | None = None
        self._passos_overlap_host_lote: int = 0
        self._passos_overlap_host_b1: int = 0
        self._stream_captura: Any = torch.cuda.Stream()
        self._pool_grafos: Any = (
            torch.cuda.graphs.graph_pool_handle()
            if (hasattr(torch.cuda, "graphs"))
            else None
        )
        self._alocar_buffers_decode_estaticos()
        if self._usar_dflash2:
            self._inicializar_dflash2_qwen4()

        # Recursos host dinâmicos: Cache Multi-Prefixo Tier 2 na RAM, Pool CPU de tokenização, Lookup e Checkpoints GDN+PLE.
        self._cache_ram = CachePrefixoTier2RAM(
            self._perfil_host.orcamento_cache_ram_bytes,
            usar_pinned=True,
            tokens_por_pagina=PAGINA_QSA,
            torch_mod=torch,
        )
        self._passo_ckpt_multi: int = PASSO_CKPT_MULTI_QWEN4
        max_ckpts_env = 48
        orc_ckpt_bytes = _calcular_orcamento_pool_ckpts_bytes(self._perfil_host.orcamento_cache_ram_bytes)
        self._pool_ckpts_gdn = PoolCheckpointsGDNPLE(
            max_entradas=max(0, max_ckpts_env),
            max_bytes=orc_ckpt_bytes,
        )
        self._pool_prep = PoolPreprocessamentoCPU(perfil=self._perfil_host)
        self._habilitar_lookup_compartilhado = bool(habilitar_lookup_compartilhado)
        # Nota de isolamento (A19): índice compartilhado entre conversas/subagentes pressupõe implantação
        # single-tenant (servidor privado isolado por UFW); desabilite com `habilitar_lookup_compartilhado=False`
        # em cenários multi-tenant onde telemetria de aceitação/latência não possa cruzar sessões.
        self._lookup_compartilhado = (
            IndiceLookupCompartilhadoCPU(
                perfil=self._perfil_host,
                lib=self._lib_spec,
            )
            if self._habilitar_lookup_compartilhado
            else None
        )

        # Alocador paginado dinâmico QSA e slots LRU com Prompt/Suffix Lookup O(1) até K=7.
        self._alocador_qsa = AlocadorPaginasQSAQwen4(self.paginas_qsa, torch)
        self._slots: list[EstadoSlotQwen4] = [
            EstadoSlotQwen4(
                slot_id=s,
                lookup_handle=self._lib_lookup.mk_lookup_criar(),
                c_lookup_props=(ctypes.c_int32 * LOOKUP_K_MAX_T8)(),
                c_lookup_tam=ctypes.c_int32(0),
            )
            for s in range(self.vagas)
        ]
        for st in self._slots:
            self._resetar_estado_slot(st, salvar_em_ram=False)
        # Buffer ctypes reutilizável para `_lookup_adicionar` em decode (`1..8` tokens -> 0 alocação NumPy/passo).
        self._c_lookup_add_buf = (ctypes.c_int32 * 8)()

        # Telemetria global.
        self._total_prefix_hits: int = 0
        self._total_tier2_restores: int = 0
        self._total_forks_h2h: int = 0
        self._total_tokens_fork_h2h: int = 0
        self._total_ckpts_multi_hits: int = 0
        self._mrope_delta_b1_gpu_val: int | None = None
        self._seq_conversa_lookup: int = 0
        self._total_requisicoes: int = 0
        self._total_passos_mtp: int = 0
        self._total_tokens_aceitos_mtp: int = 0
        self._total_lookup_hits: int = 0
        self._total_passos_lookup_t8: int = 0
        self._total_tokens_aceitos_lookup_t8: int = 0
        self._em_curso_gpu: int = 0
        self._passos_por_bucket: dict[int, int] = {b: 0 for b in self._buckets_lote}
        self._fila_trabalhos: deque[_TrabalhoQwen4] = deque()
        self._cond_escalonador = threading.Condition()
        self._thread_escalonador: threading.Thread | None = None

        self._preaquecer_prefill_startup()

        self._preaquecer_grafos_startup()

        self._preaquecer_tier2_startup()
        self._cache_ram.reservar_estagio_restauracao()
        limitar_alocador_torch()

        self._iniciar_escalonador()

        torch.cuda.synchronize()
        livre_fim, total_fim = torch.cuda.mem_get_info(0)
        self._log(
            f"[engine-q4] MotorQwen4MI300 ready! vagas={self.vagas}x{self.contexto_max:,} "
            f"(pool QSA={self.paginas_qsa:,} pages = {self.paginas_qsa * PAGINA_QSA:,} tok), "
            f"buckets_lote={list(self._buckets_lote)}, mtp={True}, hip_nativo={True}, "
            f"decode_aux={True}, hip_graph={True}, "
            f"tier2_ram={self._perfil_host.orcamento_cache_ram_bytes / 1024**3:.1f} GiB, "
            f"PLE=HBM3 ({self.tabela_ple_gpu.numel() / 1024**3:.2f} GiB), "
            f"HBM3 used={((total_fim - livre_fim) / 1024**3):.2f} / {(total_fim / 1024**3):.2f} GiB"
        )

    def _extrair_eos_ids(self) -> set[int]:
        """Coleta o conjunto de IDs de fim de turno do tokenizador Qwen4.

        @return Conjunto de inteiros com IDs EOS / `<|im_end|>`.
        @llmdoc Evita emissão de tokens especiais de controle na saída ao cliente.
        """
        eos: set[int] = {EOS_PLE}
        if getattr(self.tokenizador, "eos_token_id", None) is not None:
            v = self.tokenizador.eos_token_id
            if isinstance(v, (list, tuple)):
                eos.update(int(x) for x in v)
            else:
                eos.add(int(v))
        for especial in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizador.convert_tokens_to_ids(especial)
            if isinstance(tid, int) and tid >= 0:
                eos.add(tid)
        return eos

    def _alocar_estados_gpu(self) -> None:
        """Aloca pools de estado QSA paginados (10 target + 1 draft + 1 página pad), GDN (30 camadas) e PLE em HBM3.

        @return None
        @llmdoc Aloca `paginas_qsa + 1` páginas físicas (índice `self._pagina_pad = self.paginas_qsa`) e
                `vagas + 1` slots GDN/PLE (índice `self._slot_pad = self.vagas`) para padding seguro nos buckets
                `B = 2..8` sem corromper nenhum slot de usuário.
        """
        t = self.torch
        total_pags_fis = self.paginas_qsa + 1
        total_slots_fis = self.vagas + 1
        for p in self._prefixos_qsa:
            self.estados_gpu[f"{p}.k_cache"] = t.empty(
                (total_pags_fis, PAGINA_QSA, QSA_HKV_QWEN4, QSA_D_QWEN4), dtype=t.bfloat16, device="cuda:0"
            )
            self.estados_gpu[f"{p}.v_cache"] = t.empty(
                (total_pags_fis, PAGINA_QSA, QSA_HKV_QWEN4, QSA_D_QWEN4), dtype=t.bfloat16, device="cuda:0"
            )
            self.estados_gpu[f"{p}.raw_key_cache"] = t.zeros(
                (total_slots_fis, 64, 128), dtype=t.bfloat16, device="cuda:0"
            )
            self.estados_gpu[f"{p}.compressed_key_cache"] = t.empty(
                (total_pags_fis, PAGINA_COMPRIMIDA_QSA, 128), dtype=t.bfloat16, device="cuda:0"
            )

        for c in CAMADAS_GDN_QWEN4:
            p = f"model.layers.{c}.linear_attn"
            self.estados_gpu[f"{p}.estado_S"] = t.zeros(
                (total_slots_fis, GDN_HV_QWEN4, GDN_D_QWEN4, GDN_D_QWEN4), dtype=t.float32, device="cuda:0"
            )
            self.estados_gpu[f"{p}.conv_state"] = t.zeros(
                (total_slots_fis, GDN_CONV_C_QWEN4, 3), dtype=t.bfloat16, device="cuda:0"
            )

        self.estados_gpu["model.layers.1.ple.ple_ngram_state"] = t.full(
            (total_slots_fis, 2), EOS_PLE, dtype=t.int64, device="cuda:0"
        )
        self.estados_gpu["model.layers.1.ple.ple_conv_state"] = t.zeros(
            (total_slots_fis, HC_LARGURA_QWEN4, 9), dtype=t.bfloat16, device="cuda:0"
        )

    def _alocar_buffers_decode_estaticos(self) -> None:
        """Pré-aloca buffers estáticos GPU e CPU pinned para decode `B=1` e Continuous Batching `B=2..8` (HIP Graphs).

        @return None
        @llmdoc Mantém endereços fixos na HBM3 para `paginas_slot`, `pos_ptr`, ativações HC/PLE/GDN/QSA/MoE (`L<=32`),
                parciais de `lm_head_argmax` (`124 KiB` em L2) e descritores multi-slot `B=2..8`, permitindo
                captura integral em `torch.cuda.CUDAGraph` invariante à posição de 1 a 1M tokens.
        """
        t = self.torch
        dev = "cuda:0"
        max_l = T_PASSO_LOOKUP_T8  # 8 (cobre B=1: T=1, T=4 e T=5..8)
        max_moe_l = MAX_L_DEC  # 32 (cobre B=1..8, T=1/4/8 e até L=32)
        max_moe_r = MAX_R_DEC  # 256 (32 * 8 rotas; parcial_rotas = 2 MiB HBM3)

        self._buf_paginas_gpu = t.zeros((self.colunas_qsa,), dtype=t.int64, device=dev)
        # Compactação H2D B=1 (HIP Graph safe): 1 único bloco contíguo `[ids_ple_ext[0..max_l+1], pos_i32[0..4]]`
        # (`13 × int64 = 104 B`): permite 1 único DMA de `88 B` (`[:max_l+3]`) enviando `ids_ple_ext + pos + pos_ds`
        # no Mega-Grafo B=1 sem tocar `[pos_s1, pos_s2, mrope_delta]` e preservando todas as visões e endereços fixos!
        self._buf_h2d_b1_gpu = t.zeros((max_l + 2 + 3,), dtype=t.int64, device=dev)
        self._buf_ids_ple_ext_gpu = self._buf_h2d_b1_gpu[: max_l + 2]
        self._buf_ids_ple_ext_gpu.fill_(EOS_PLE)
        self._buf_ids_target_gpu = self._buf_ids_ple_ext_gpu[2:]
        self._buf_ids_target_gpu.zero_()
        self._buf_pos_i32_gpu = self._buf_h2d_b1_gpu[max_l + 2 :].view(t.int32)[:5]
        self._buf_pos_gpu = self._buf_pos_i32_gpu[0:1]
        self._buf_pos_draft_sync_gpu = self._buf_pos_i32_gpu[1:2]
        self._buf_pos_draft_s1_gpu = self._buf_pos_i32_gpu[2:3]
        self._buf_pos_draft_s2_gpu = self._buf_pos_i32_gpu[3:4]
        self._buf_mrope_delta_gpu = self._buf_pos_i32_gpu[4:5]
        self._mrope_delta_b1_gpu_val = 0
        self._buf_ids_draft_sync_gpu = t.zeros((T_PASSO_MTP,), dtype=t.int64, device=dev)
        # Os IDs e, logo depois, o indicador de linha não finita: uma cópia para o host leva os dois.
        self._buf_alvos_e_invalidas_gpu = t.zeros((2 * max_moe_l,), dtype=t.int32, device=dev)
        self._buf_alvos_i32_gpu = self._buf_alvos_e_invalidas_gpu[:max_moe_l]
        self._buf_linhas_invalidas_gpu = self._buf_alvos_e_invalidas_gpu[max_moe_l:]
        self._buf_drafts_out_i32_gpu = t.zeros((PASSOS_DRAFT_MTP,), dtype=t.int32, device=dev)
        self._buf_aceitos_b1_gpu = t.ones((1,), dtype=t.int32, device=dev)
        self._buf_pacote_mg_b1_gpu = t.zeros((9,), dtype=t.int32, device=dev)
        self._buf_saida_megagrafo_b1_gpu = self._buf_pacote_mg_b1_gpu[:8]
        self._buf_vaga_invalida_b1_gpu = self._buf_pacote_mg_b1_gpu[8:]
        self._buf_lm_max_vals = t.empty((max_moe_l, LM_HEAD_ARGMAX_BLOCOS), dtype=t.float32, device=dev)
        self._buf_poda_tile_sup = t.empty((max_moe_l, LM_HEAD_PODA2_TILES), dtype=t.float32, device=dev)
        self._buf_poda_blk_lmax = t.empty((max_moe_l, LM_HEAD_ARGMAX_BLOCOS), dtype=t.float32, device=dev)
        self._buf_poda_wave_lmax = t.empty(
            (max_moe_l, self._limites.blocos_fase1_poda2 * 16), dtype=t.float32, device=dev
        )
        self._buf_poda_cand_tiles = t.empty((max_moe_l, LM_HEAD_PODA2_TILES), dtype=t.int32, device=dev)
        self._buf_poda_cand_cnt = t.empty((max_moe_l,), dtype=t.int32, device=dev)

        self._buf_x_target_final = t.empty((max_l, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_x_draft_sync_bkp = t.empty((T_PASSO_MTP, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_x_d_raiz = t.empty((1, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_mixed_d1 = t.empty((1, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
        b_t8_df_cap = (
            min(self._b_max_lote, min(int(getattr(self, "_dflash2_max_b", 4)), 4))
            if getattr(self, "_usar_dflash2", False)
            else 0
        )
        max_l_logits_temp = max(
            T_PASSO_LOOKUP_T8,
            self._b_max_lote * T_PASSO_MTP,
            b_t8_df_cap * T_PASSO_LOOKUP_T8,
        )
        self._buf_logits_lote_bf16 = t.empty((max_l_logits_temp, VOCAB_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_logits_t1 = self._buf_logits_lote_bf16[:T_PASSO_LOOKUP_T8]
        self._buf_hist_leviathan_u32 = t.empty(
            (self._b_max_lote * T_PASSO_MTP, 65536), dtype=t.int32, device=dev
        )
        self._buf_scratch_leviathan_i32 = t.zeros((self._b_max_lote * 8,), dtype=t.int32, device=dev)
        self._buf_slot_id_b1_gpu = t.zeros((1,), dtype=t.int32, device=dev)
        self._buf_params_amostragem_b1_gpu = t.zeros((8,), dtype=t.int32, device=dev)
        self._pin_params_amostragem_b1 = t.zeros((8,), dtype=t.int32, pin_memory=True)
        self._pin_params_amostragem_b1_u32_np = self._pin_params_amostragem_b1.numpy().view(np.uint32)
        self._buf_params_amostragem_lote_gpu = t.zeros((self._b_max_lote, 8), dtype=t.int32, device=dev)
        self._pin_params_amostragem_lote = t.zeros((self._b_max_lote, 8), dtype=t.int32, pin_memory=True)
        self._pin_params_amostragem_lote_u32_np = self._pin_params_amostragem_lote.numpy().view(np.uint32)
        # Bitmask persistente de `presence_penalty` nativo em GPU (`31 KB/vaga`, L2-residente) + staging `pp` por vaga.
        self._presenca_v_words = (VOCAB_QWEN4 + 31) // 32
        self._buf_presenca_bits_gpu = t.zeros((int(self.vagas), self._presenca_v_words), dtype=t.int32, device=dev)
        self._buf_pp_b1_gpu = t.zeros((1,), dtype=t.float32, device=dev)
        self._pin_pp_b1 = t.zeros((1,), dtype=t.float32, pin_memory=True)
        self._pin_pp_b1_np = self._pin_pp_b1.numpy()
        self._buf_pp_lote_gpu = t.zeros((self._b_max_lote,), dtype=t.float32, device=dev)
        self._pin_pp_lote = t.zeros((self._b_max_lote,), dtype=t.float32, pin_memory=True)
        self._pin_pp_lote_np = self._pin_pp_lote.numpy()
        self._buf_presenca_tmp_toks_gpu = t.zeros((16,), dtype=t.int32, device=dev)
        self._buf_presenca_tmp_cnt_gpu = t.zeros((1,), dtype=t.int32, device=dev)
        self._buf_presenca_tmp_slot_gpu = t.zeros((1,), dtype=t.int32, device=dev)
        # Buffers fixos por slot para eliminar `24× detach().clone()` na GPU por passo (< 300 KiB totais).
        self._buf_h_alvo_por_slot = t.empty((self.vagas, 1, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_x_d_raiz_por_slot = t.empty((self.vagas, 1, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_mixed_d1_por_slot = t.empty((self.vagas, 1, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
        # Visões pré-cacheadas por slot: elimina 24 alocações de `TensorImpl` PyTorch por passo!
        self._views_h_alvo_por_slot: tuple[Any, ...] = tuple(
            self._buf_h_alvo_por_slot[s_i] for s_i in range(self.vagas)
        )
        self._views_x_d_raiz_por_slot: tuple[Any, ...] = tuple(
            self._buf_x_d_raiz_por_slot[s_i] for s_i in range(self.vagas)
        )
        self._views_mixed_d1_por_slot: tuple[Any, ...] = tuple(
            self._buf_mixed_d1_por_slot[s_i] for s_i in range(self.vagas)
        )

        self._buf_hc_normed = t.empty((max_moe_l, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_hc_down = t.empty((max_moe_l, HC_LOWRANK_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_hc_parcial_down = t.empty(
            (HC_RAMOS * 4, MAX_L_DEC, HC_LOWRANK_QWEN4), dtype=t.float32, device=dev
        )
        self._buf_hc_mixed = t.empty((max_moe_l, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_hc_raw_inj = t.empty((max_moe_l, HC_RAMOS), dtype=t.bfloat16, device=dev)

        self._buf_ple_emb = t.empty((max_moe_l, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_ple_key = t.empty((max_moe_l, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_ple_val = t.empty((max_moe_l, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_ple_gated = t.empty((max_moe_l, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_ent_ple_conv = t.empty((HC_LARGURA_QWEN4, 9 + max_l), dtype=t.bfloat16, device=dev)

        self._buf_gdn_gated = t.empty((max_moe_l, GDN_Z_DIM_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_qkvzba_gdn_all = t.empty(
            (len(CAMADAS_GDN_QWEN4), max_l, GDN_QKVZBA_QWEN4), dtype=t.bfloat16, device=dev
        )

        self._buf_qsa_qkv = t.empty((max_moe_l, QSA_QKV_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_qsa_idx_qk = t.empty((max_moe_l, 640), dtype=t.bfloat16, device=dev)
        self._buf_qsa_q_rope = t.empty((max_moe_l, QSA_HQ_QWEN4, QSA_D_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_qsa_iq_rope = t.empty((max_moe_l, 4, 128), dtype=t.bfloat16, device=dev)
        self._buf_qsa_tmp_o = t.empty(
            (max_moe_l, QSA_HQ_QWEN4, QSA_DECODE_NSPLIT, QSA_D_QWEN4), dtype=t.float32, device=dev
        )
        self._buf_qsa_tmp_ml = t.empty(
            (max_moe_l, QSA_HQ_QWEN4, QSA_DECODE_NSPLIT, 2), dtype=t.float32, device=dev
        )
        self._buf_qsa_gated = t.empty((max_moe_l, 4096), dtype=t.bfloat16, device=dev)
        self._buf_qsa_top_g = t.empty((max_moe_l, BUDGET_QSA_GRUPOS), dtype=t.int64, device=dev)
        self._g_stride_qsa: int = max(BUDGET_QSA_GRUPOS, self.contexto_max // RATIO_QSA)
        self._buf_qsa_scores = t.empty((max_moe_l, self._g_stride_qsa), dtype=t.float32, device=dev)

        self._buf_moe_dec: dict[str, Any] = {
            "rt_shgu": t.empty((max_moe_l, MOE_RT_SHGU_LINHAS), dtype=t.bfloat16, device=dev),
            "tok_ord": t.empty((max_moe_r,), dtype=t.int64, device=dev),
            "w_ord": t.empty((max_moe_r,), dtype=t.float32, device=dev),
            "t_e": t.empty((max_moe_r,), dtype=t.int32, device=dev),
            "t_m0": t.empty((max_moe_r,), dtype=t.int32, device=dev),
            "t_cnt": t.empty((max_moe_r,), dtype=t.int32, device=dev),
            "n_tar": t.empty((1,), dtype=t.int32, device=dev),
            "mixed_fp8": t.empty((max_moe_l, OCULTO_QWEN4), dtype=t.uint8, device=dev),
            "s_mixed": t.empty((max_moe_l, OCULTO_QWEN4 // 128), dtype=t.float32, device=dev),
            "a_fp8": t.empty((max_moe_r, OCULTO_QWEN4), dtype=t.uint8, device=dev),
            "sa": t.empty((max_moe_r, OCULTO_QWEN4 // 128), dtype=t.float32, device=dev),
            "inter_f32": t.empty((max_moe_r, INTERMEDIARIO_MOE_QWEN4), dtype=t.float32, device=dev),
            "inter_fp8": t.empty((max_moe_r, INTERMEDIARIO_MOE_QWEN4), dtype=t.uint8, device=dev),
            "s_inter": t.empty((max_moe_r, INTERMEDIARIO_MOE_QWEN4 // 128), dtype=t.float32, device=dev),
            "sh_act": t.empty((max_moe_l, INTERMEDIARIO_MOE_QWEN4), dtype=t.bfloat16, device=dev),
            "parcial_rotas": t.empty((max_moe_r, OCULTO_QWEN4), dtype=t.float32, device=dev),
            "saida_acc": t.empty((max_moe_l, OCULTO_QWEN4), dtype=t.float32, device=dev),
        }

        self._buf_draft_en = t.empty((T_PASSO_MTP, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_draft_hn = t.empty((T_PASSO_MTP, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_draft_efc = t.empty((T_PASSO_MTP, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_draft_hfc = t.empty((T_PASSO_MTP * HC_RAMOS, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
        self._buf_draft_xd = t.empty((T_PASSO_MTP, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)

        # Vetores GPU de ponteiros das 30 camadas GDN por slot para commit/rollback em 1 lançamento HIP.
        self._ptrs_gdn_h_por_slot: list[Any] = []
        self._ptrs_gdn_s_por_slot: list[Any] = []
        self._ple_conv_ptr_por_slot: list[int] = [
            int(self.estados_gpu["model.layers.1.ple.ple_conv_state"][s].data_ptr())
            for s in range(self.vagas + 1)
        ]
        self._gdn_conv_ptrs_mat: list[list[int]] = [
            [
                int(self.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"][s].data_ptr())
                for s in range(self.vagas + 1)
            ]
            for c in CAMADAS_GDN_QWEN4
        ]
        self._gdn_s_ptrs_mat: list[list[int]] = [
            [
                int(self.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"][s].data_ptr())
                for s in range(self.vagas + 1)
            ]
            for c in CAMADAS_GDN_QWEN4
        ]
        self._ple_conv_ptr_por_slot_np = np.asarray(self._ple_conv_ptr_por_slot, dtype=np.int64)
        self._gdn_conv_ptrs_mat_np = np.asarray(self._gdn_conv_ptrs_mat, dtype=np.int64)
        self._gdn_s_ptrs_mat_np = np.asarray(self._gdn_s_ptrs_mat, dtype=np.int64)
        self._gdn_s_base_ptrs_gpu = t.as_tensor(self._gdn_s_ptrs_mat_np, dtype=t.int64, device=dev)
        for s in range(self.vagas):
            h_ptrs = [self._gdn_conv_ptrs_mat[idx_c][s] for idx_c in range(len(CAMADAS_GDN_QWEN4))]
            s_ptrs = [self._gdn_s_ptrs_mat[idx_c][s] for idx_c in range(len(CAMADAS_GDN_QWEN4))]
            self._ptrs_gdn_h_por_slot.append(t.tensor(h_ptrs, dtype=t.int64, device=dev))
            self._ptrs_gdn_s_por_slot.append(t.tensor(s_ptrs, dtype=t.int64, device=dev))

        # Buffers CPU pinned para H2D `non_blocking=True` e D2H de latência mínima (`B=1`) + visões `.numpy()` zero-copy.
        # Ponteiros de slot B=1 empacotados em 1 único bloco contíguo (`61 × int64 = 488 B` -> 1 H2D em vez de 3).
        n_gdn_b1 = len(CAMADAS_GDN_QWEN4)
        self._buf_ptrs_b1_gpu = t.zeros((1 + 2 * n_gdn_b1,), dtype=t.int64, device=dev)
        self._buf_ple_conv_ptrs_b1_gpu = self._buf_ptrs_b1_gpu[0:1]
        self._buf_gdn_conv_ptrs_b1_gpu = self._buf_ptrs_b1_gpu[1 : 1 + n_gdn_b1].view(n_gdn_b1, 1)
        self._buf_gdn_s_ptrs_b1_gpu = self._buf_ptrs_b1_gpu[1 + n_gdn_b1 :].view(n_gdn_b1, 1)
        self._pin_ptrs_b1 = t.empty((1 + 2 * n_gdn_b1,), dtype=t.int64, pin_memory=True)
        self._pin_ple_conv_ptrs_b1 = self._pin_ptrs_b1[0:1]
        self._pin_gdn_conv_ptrs_b1 = self._pin_ptrs_b1[1 : 1 + n_gdn_b1].view(n_gdn_b1, 1)
        self._pin_gdn_s_ptrs_b1 = self._pin_ptrs_b1[1 + n_gdn_b1 :].view(n_gdn_b1, 1)
        self._pin_ple_conv_ptrs_b1_np = self._pin_ple_conv_ptrs_b1.numpy()
        self._pin_gdn_conv_ptrs_b1_np = self._pin_gdn_conv_ptrs_b1.numpy()
        self._pin_gdn_s_ptrs_b1_np = self._pin_gdn_s_ptrs_b1.numpy()

        self._pin_h2d_b1 = t.zeros((max_l + 2 + 3,), dtype=t.int64, pin_memory=True)
        self._pin_ids_ple_ext = self._pin_h2d_b1[: max_l + 2]
        self._pin_pos_i32 = self._pin_h2d_b1[max_l + 2 :].view(t.int32)[:5]
        # 1 buffer pinned dedicado por slot (`[vagas + 1, colunas_qsa]`, ~1 MiB em 8 slots) elimina
        # estruturalmente qualquer risco de aliasing H2D `non_blocking=True` entre slots consecutivos em `B=1`.
        self._pin_paginas_b1 = t.zeros((self.vagas + 1, self.colunas_qsa), dtype=t.int64, pin_memory=True)
        self._pin_paginas_b1_np = self._pin_paginas_b1.numpy()
        self._pin_ids_draft_sync = t.empty((T_PASSO_MTP,), dtype=t.int64, pin_memory=True)
        # Buffers pinned dedicados (40 B) ao sync pendente rápido (R2-1): zero aliasing com DMAs `non_blocking=True` de `B=1`.
        self._pin_ids_draft_sync_pend = t.empty((T_PASSO_MTP,), dtype=t.int64, pin_memory=True)
        self._pin_pos_draft_sync_pend = t.empty((2,), dtype=t.int32, pin_memory=True)
        self._pin_ple_ngram_por_slot = t.empty((self.vagas, 2), dtype=t.int64, pin_memory=True)
        self._pin_alvos_e_invalidas = t.zeros((2 * max_moe_l,), dtype=t.int32, pin_memory=True)
        self._pin_alvos_i32 = self._pin_alvos_e_invalidas[:max_moe_l]
        self._pin_linhas_invalidas_np = self._pin_alvos_e_invalidas[max_moe_l:].numpy()
        self._pin_drafts_i32 = t.empty((PASSOS_DRAFT_MTP,), dtype=t.int32, pin_memory=True)
        self._pin_pacote_mg_b1 = t.zeros((9,), dtype=t.int32, pin_memory=True)
        self._pin_saida_megagrafo_b1 = self._pin_pacote_mg_b1[:8]
        self._pin_vaga_invalida_b1_np = self._pin_pacote_mg_b1[8:].numpy()
        self._pin_ids_ple_ext_np = self._pin_ids_ple_ext.numpy()
        self._pin_pos_i32_np = self._pin_pos_i32.numpy()
        self._pin_ids_draft_sync_np = self._pin_ids_draft_sync.numpy()
        self._pin_ids_draft_sync_pend_np = self._pin_ids_draft_sync_pend.numpy()
        self._pin_pos_draft_sync_pend_np = self._pin_pos_draft_sync_pend.numpy()
        self._pin_ple_ngram_por_slot_np = self._pin_ple_ngram_por_slot.numpy()
        self._pin_alvos_i32_np = self._pin_alvos_i32.numpy()
        self._pin_drafts_i32_np = self._pin_drafts_i32.numpy()
        self._pin_saida_megagrafo_b1_np = self._pin_saida_megagrafo_b1.numpy()
        # Visões e referências pré-cacheadas do fast-path H2D `B=1`: zero `data_ptr()`, e zero slicing no caminho
        # comum (slicing pontual apenas quando `mrope_delta` muda).
        self._buf_h2d_b1_copia_gpu = self._buf_h2d_b1_gpu[: max_l + 3]
        self._pin_h2d_b1_copia = self._pin_h2d_b1[: max_l + 3]
        self._pin_pos_i32_mv = memoryview(self._pin_pos_i32_np)
        self._pin_ids_ple_ext_mv = memoryview(self._pin_ids_ple_ext_np)
        self._ultimo_slot_ids_lote: tuple[int, ...] | None = None

        # Buffers estáticos para Continuous Batching `B = 2..8` (100% CUDAGraph-safe).
        b_max = self._b_max_lote
        if b_max >= 2:
            l_lote = (
                max(b_max * T_PASSO_MTP, b_t8_df_cap * T_PASSO_LOOKUP_T8)
                if getattr(self, "_usar_dflash2", False)
                else (b_max * T_PASSO_MTP)
            )
            n_gdn = len(CAMADAS_GDN_QWEN4)
            n_ple_lote = b_max * (T_PASSO_MTP + 2)
            n_meta_t_i64 = (3 * b_max + 1) // 2
            # Compactação H2D alvo lote: 1 único bloco contíguo `[ids_target, ids_ple_ext, pos, mrope, slot_ids]`
            # (`736 B` em `b_max=8`) -> substitui 3 DMAs H2D separados por 1 única cópia `non_blocking=True`!
            self._buf_h2d_target_lote_gpu = t.zeros((l_lote + n_ple_lote + n_meta_t_i64,), dtype=t.int64, device=dev)
            self._buf_ids_target_lote_gpu = self._buf_h2d_target_lote_gpu[:l_lote]
            self._buf_ids_ple_ext_lote_gpu = self._buf_h2d_target_lote_gpu[l_lote : l_lote + n_ple_lote].view(
                b_max, T_PASSO_MTP + 2
            )
            self._buf_ids_ple_ext_lote_gpu.fill_(EOS_PLE)
            self._buf_meta_target_lote_i32_gpu = (
                self._buf_h2d_target_lote_gpu[l_lote + n_ple_lote :].view(t.int32)[: 3 * b_max].view(3, b_max)
            )
            self._buf_pos_lote_gpu = self._buf_meta_target_lote_i32_gpu[0]
            self._buf_mrope_delta_lote_gpu = self._buf_meta_target_lote_i32_gpu[1]
            self._buf_slot_ids_lote_gpu = self._buf_meta_target_lote_i32_gpu[2]
            self._buf_slot_ids_lote_gpu.fill_(-1)
            # +1 coluna sentinela preenchida com `_pagina_pad` garante segurança OOB quando o draft atinge `contexto_max` (A1).
            self._pag_stride_lote = self.colunas_qsa + 1
            self._buf_paginas_lote_gpu = t.full(
                (b_max, self._pag_stride_lote), self._pagina_pad, dtype=t.int64, device=dev
            )
            self._buf_ptrs_lote_gpu = t.zeros((1 + 2 * n_gdn, b_max), dtype=t.int64, device=dev)
            self._buf_ple_conv_ptrs_lote_gpu = self._buf_ptrs_lote_gpu[0]
            self._buf_gdn_conv_ptrs_lote_gpu = self._buf_ptrs_lote_gpu[1 : 1 + n_gdn]
            self._buf_gdn_s_ptrs_lote_gpu = self._buf_ptrs_lote_gpu[1 + n_gdn :]
            self._buf_ent_ple_conv_lote = t.empty(
                (b_max, HC_LARGURA_QWEN4, 9 + T_PASSO_MTP), dtype=t.bfloat16, device=dev
            )
            self._buf_qkvzba_gdn_lote_all = t.empty(
                (n_gdn, l_lote, GDN_QKVZBA_QWEN4), dtype=t.bfloat16, device=dev
            )
            self._buf_x_target_lote_final = t.empty((l_lote, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
            self._buf_mixed_final_lote = t.empty((l_lote, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
            # Compactação H2D do draft lote: 1 único bloco contíguo `[ids_draft_sync, aceitos, pos_ds, s1, s2]` (`384
            # B` em `b_max=8`) -> substitui 2 DMAs H2D separados por 1 única cópia `non_blocking=True`!
            self._buf_h2d_draft_lote_gpu = t.zeros((l_lote + 2 * b_max,), dtype=t.int64, device=dev)
            self._buf_ids_draft_sync_lote_gpu = self._buf_h2d_draft_lote_gpu[:l_lote]
            self._buf_meta_draft_lote_i32_gpu = self._buf_h2d_draft_lote_gpu[l_lote:].view(t.int32).view(4, b_max)
            self._buf_aceitos_lote_gpu = self._buf_meta_draft_lote_i32_gpu[0]
            self._buf_aceitos_lote_gpu.fill_(1)
            self._buf_pos_draft_sync_lote_gpu = self._buf_meta_draft_lote_i32_gpu[1]
            self._buf_pos_draft_s1_lote_gpu = self._buf_meta_draft_lote_i32_gpu[2]
            self._buf_pos_draft_s2_lote_gpu = self._buf_meta_draft_lote_i32_gpu[3]
            self._buf_draft_en_lote = t.empty((l_lote, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
            self._buf_draft_hn_lote = t.empty((l_lote, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
            self._buf_draft_efc_lote = t.empty((l_lote, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
            self._buf_draft_hfc_lote = t.empty((l_lote * HC_RAMOS, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
            self._buf_draft_xd_lote = t.empty((l_lote, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
            self._buf_x_d_raiz_lote = t.empty((b_max, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=dev)
            self._buf_mixed_d1_lote = t.empty((b_max, OCULTO_QWEN4), dtype=t.bfloat16, device=dev)
            self._buf_drafts_out_lote_i32_gpu = t.zeros((PASSOS_DRAFT_MTP, b_max), dtype=t.int32, device=dev)
            # Linha 0: vagas inválidas. Linhas 1 em diante: um pacote por vaga.
            self._buf_pacote_mg_lote_gpu = t.zeros((b_max + 1, 8), dtype=t.int32, device=dev)
            self._buf_vagas_invalidas_lote_gpu = self._buf_pacote_mg_lote_gpu[0]
            self._buf_saida_megagrafo_lote_gpu = self._buf_pacote_mg_lote_gpu[1:]

            self._pin_h2d_target_lote = t.zeros((l_lote + n_ple_lote + n_meta_t_i64,), dtype=t.int64, pin_memory=True)
            self._pin_ids_target_lote = self._pin_h2d_target_lote[:l_lote]
            self._pin_ids_ple_ext_lote = self._pin_h2d_target_lote[l_lote : l_lote + n_ple_lote].view(
                b_max, T_PASSO_MTP + 2
            )
            self._pin_ids_ple_ext_lote.fill_(EOS_PLE)
            self._pin_meta_target_lote_i32 = (
                self._pin_h2d_target_lote[l_lote + n_ple_lote :].view(t.int32)[: 3 * b_max].view(3, b_max)
            )
            self._pin_pos_lote = self._pin_meta_target_lote_i32[0]
            self._pin_mrope_delta_lote = self._pin_meta_target_lote_i32[1]
            self._pin_slot_ids_lote = self._pin_meta_target_lote_i32[2]
            self._pin_slot_ids_lote.fill_(-1)
            self._pin_ptrs_lote = t.zeros((1 + 2 * n_gdn, b_max), dtype=t.int64, pin_memory=True)
            self._pin_ple_conv_ptrs_lote = self._pin_ptrs_lote[0]
            self._pin_gdn_conv_ptrs_lote = self._pin_ptrs_lote[1 : 1 + n_gdn]
            self._pin_gdn_s_ptrs_lote = self._pin_ptrs_lote[1 + n_gdn :]
            self._pin_h2d_draft_lote = t.zeros((l_lote + 2 * b_max,), dtype=t.int64, pin_memory=True)
            self._pin_ids_draft_sync_lote = self._pin_h2d_draft_lote[:l_lote]
            self._pin_meta_draft_lote_i32 = self._pin_h2d_draft_lote[l_lote:].view(t.int32).view(4, b_max)
            self._pin_aceitos_lote = self._pin_meta_draft_lote_i32[0]
            self._pin_aceitos_lote.fill_(1)
            self._pin_pos_draft_sync_lote = self._pin_meta_draft_lote_i32[1]
            self._pin_pos_draft_s1_lote = self._pin_meta_draft_lote_i32[2]
            self._pin_pos_draft_s2_lote = self._pin_meta_draft_lote_i32[3]
            self._pin_drafts_lote_i32 = t.empty((PASSOS_DRAFT_MTP, b_max), dtype=t.int32, pin_memory=True)
            self._pin_pacote_mg_lote = t.zeros((b_max + 1, 8), dtype=t.int32, pin_memory=True)
            self._pin_vagas_invalidas_lote_np = self._pin_pacote_mg_lote[0].numpy()
            self._pin_saida_megagrafo_lote = self._pin_pacote_mg_lote[1:]
            self._pin_paginas_lote = t.full(
                (b_max, self._pag_stride_lote), self._pagina_pad, dtype=t.int64, pin_memory=True
            )
            self._pin_ids_target_lote_np = self._pin_ids_target_lote.numpy()
            self._pin_ids_ple_ext_lote_np = self._pin_ids_ple_ext_lote.numpy()
            self._pin_pos_lote_np = self._pin_pos_lote.numpy()
            self._pin_mrope_delta_lote_np = self._pin_mrope_delta_lote.numpy()
            self._pin_slot_ids_lote_np = self._pin_slot_ids_lote.numpy()
            self._pin_ple_conv_ptrs_lote_np = self._pin_ple_conv_ptrs_lote.numpy()
            self._pin_gdn_conv_ptrs_lote_np = self._pin_gdn_conv_ptrs_lote.numpy()
            self._pin_gdn_s_ptrs_lote_np = self._pin_gdn_s_ptrs_lote.numpy()
            self._pin_aceitos_lote_np = self._pin_aceitos_lote.numpy()
            self._pin_ids_draft_sync_lote_np = self._pin_ids_draft_sync_lote.numpy()
            self._pin_pos_draft_sync_lote_np = self._pin_pos_draft_sync_lote.numpy()
            self._pin_pos_draft_s1_lote_np = self._pin_pos_draft_s1_lote.numpy()
            self._pin_pos_draft_s2_lote_np = self._pin_pos_draft_s2_lote.numpy()
            self._pin_drafts_lote_i32_np = self._pin_drafts_lote_i32.numpy()
            self._pin_saida_megagrafo_lote_np = self._pin_saida_megagrafo_lote.numpy()
            self._pin_paginas_lote_np = self._pin_paginas_lote.numpy()
            self._buf_paginas_lote_chaves: list[tuple[int, int, int, int] | None] = [None] * b_max
            self._buf_paginas_lote_prefixo_versao_hg: list[int] = [-1] * b_max
            # Visões pré-cacheadas de D2H e `memoryview` 1D do staging H2D de lote.
            self._views_saida_mg_lote_pin: dict[int, Any] = {
                b_v: self._pin_pacote_mg_lote[: b_v + 1] for b_v in self._buckets_lote if 2 <= b_v <= b_max
            }
            self._views_saida_mg_lote_gpu: dict[int, Any] = {
                b_v: self._buf_pacote_mg_lote_gpu[: b_v + 1] for b_v in self._buckets_lote if 2 <= b_v <= b_max
            }
            self._pin_pos_lote_mv = memoryview(self._pin_pos_lote_np)
            self._pin_ids_target_lote_mv = memoryview(self._pin_ids_target_lote_np)
            self._pin_ids_ple_ext_lote_mv = memoryview(self._pin_ids_ple_ext_lote_np.reshape(-1))
        else:
            self._buf_pos_lote_gpu = None
            self._buf_slot_ids_lote_gpu = None
            self._buf_saida_megagrafo_lote_gpu = None
            self._pin_saida_megagrafo_lote = None
            self._pin_saida_megagrafo_lote_np = None
            self._buf_paginas_lote_chaves = []
            self._buf_paginas_lote_prefixo_versao_hg = []
            self._views_saida_mg_lote_pin = {}
            self._views_saida_mg_lote_gpu = {}

    def _invalidar_cache_paginas_hg(self) -> None:
        """Invalida os caches de versão de `block_table` (B=1 e Lote) dos caminhos HIP Graph.

        @return None
        @llmdoc Reseta `_buf_paginas_chave`, `_buf_paginas_prefixo_versao_hg`, `_buf_paginas_lote_chaves` e
                `_buf_paginas_lote_prefixo_versao_hg` de forma sincronizada para forçar reenvio completo `[0:n]`.
        """
        self._buf_paginas_chave = None
        self._buf_paginas_prefixo_versao_hg = -1
        if getattr(self, "_buf_paginas_lote_chaves", None):
            self._buf_paginas_lote_chaves = [None] * len(self._buf_paginas_lote_chaves)
        if getattr(self, "_buf_paginas_lote_prefixo_versao_hg", None):
            self._buf_paginas_lote_prefixo_versao_hg = [-1] * len(self._buf_paginas_lote_prefixo_versao_hg)

    def _precisa_isolar_cow_faixa(
        self,
        estado: EstadoSlotQwen4,
        pos_escrita_inicio: int | None,
        tokens_necessarios: int,
    ) -> bool:
        """Verifica em O(1) (ou sobre o pequeno intervalo alvo) se há páginas CoW compartilhadas na faixa de escrita.

        @param estado Slot ativo que receberá escritas KV.
        @param pos_escrita_inicio Menor posição lógica de token a ser escrita (ou `None`).
        @param tokens_necessarios Quantidade total de tokens (posição + janela especulativa).
        @return `True` se ao menos uma página em `[pos // 16, pags_alvo)` tiver `refcount > 1`.
        @llmdoc Custo O(1) (`paginas_compartilhadas_total == 0`) no caso sem páginas compartilhadas.
        """
        if pos_escrita_inicio is None or not estado.paginas:
            return False
        aloc = self._alocador_qsa
        if (
            int(getattr(aloc, "paginas_compartilhadas_total", 0)) <= 0
            or not hasattr(aloc, "refcount_pagina")
        ):
            return False
        pags_alvo = (int(tokens_necessarios) + PAGINA_QSA - 1) // PAGINA_QSA
        idx_ini = max(0, int(pos_escrita_inicio) // PAGINA_QSA)
        idx_fim = min(len(estado.paginas), max(idx_ini + 1, pags_alvo))
        for idx_p in range(idx_ini, idx_fim):
            if aloc.refcount_pagina(estado.paginas[idx_p]) > 1:
                return True
        return False

    def _isolar_paginas_escrita_cow(
        self,
        estado: EstadoSlotQwen4,
        pos_escrita_inicio: int | None,
        tokens_necessarios: int,
    ) -> bool:
        """Isola via CoW todas as páginas compartilhadas (`refcount > 1`) na faixa de escrita KV de `estado`.

        @param estado Slot ativo que receberá escritas KV.
        @param pos_escrita_inicio Menor posição lógica de token a ser escrita (ou `None`).
        @param tokens_necessarios Quantidade total de tokens (posição + janela especulativa).
        @return `True` se ao menos uma página foi isolada; `False` caso contrário.
        @llmdoc Custo O(1) quando `paginas_compartilhadas_total == 0`. Copia tensores KV reais via `_mapa_kv_qsa()`
                preservando integralmente qualquer outro slot que compartilhe a página antiga.
        """
        if pos_escrita_inicio is None or not estado.paginas:
            return False
        aloc = self._alocador_qsa
        if (
            int(getattr(aloc, "paginas_compartilhadas_total", 0)) <= 0
            or not hasattr(aloc, "isolar_pagina_cow")
            or not hasattr(aloc, "refcount_pagina")
        ):
            return False
        pags_alvo = (int(tokens_necessarios) + PAGINA_QSA - 1) // PAGINA_QSA
        idx_ini = max(0, int(pos_escrita_inicio) // PAGINA_QSA)
        idx_fim = min(len(estado.paginas), max(idx_ini + 1, pags_alvo))
        tensores_kv: list[Any] | None = None
        isolou = False
        for idx_p in range(idx_ini, idx_fim):
            if aloc.refcount_pagina(estado.paginas[idx_p]) > 1:
                if tensores_kv is None:
                    kv_mapa = self._mapa_kv_qsa()
                    if not kv_mapa:
                        return False
                    tensores_kv = list(kv_mapa.values())
                aloc.isolar_pagina_cow(
                    estado,
                    idx_p,
                    tensores_kv,
                    self._slots,
                    self._resetar_estado_slot,
                )
                isolou = True
        return isolou

    def _garantir_paginas_slot(
        self,
        estado: EstadoSlotQwen4,
        tokens_necessarios: int,
        *,
        pos_escrita_inicio: int | None = None,
    ) -> None:
        """Garante páginas físicas QSA para `estado` e isola via CoW qualquer página compartilhada antes de escrita.

        @param estado Slot ativo que crescerá ou receberá escritas KV.
        @param tokens_necessarios Quantidade total de tokens (posição + janela especulativa).
        @param pos_escrita_inicio Menor posição lógica de token que será escrita (ou `None` se só alocação).
        @return None
        """
        self._isolar_paginas_escrita_cow(estado, pos_escrita_inicio, tokens_necessarios)
        self._alocador_qsa.garantir_paginas(estado, tokens_necessarios, self._slots, self._resetar_estado_slot)

    def _garantir_paginas_decode(
        self,
        estado: EstadoSlotQwen4,
        tokens_necessarios: int,
        *,
        pos_escrita_inicio: int | None = None,
    ) -> None:
        """Garante páginas QSA em decode com folga amortizada e isolamento CoW sob escrita.

        @param estado Slot ativo em decode.
        @param tokens_necessarios Quantidade mínima de tokens exigida pelo passo (posição + janela `T + draft`).
        @param pos_escrita_inicio Menor posição lógica de token que será escrita (opcional; quando informada,
                                  isola páginas compartilhadas com `refcount > 1` antes de escrever).
        @return None
        @throws RuntimeError Se o pool paginado estiver esgotado mesmo após expulsão LRU de slots ociosos.
        """
        tokens_min = min(int(tokens_necessarios), int(self.contexto_max))
        pags_min = (tokens_min + PAGINA_QSA - 1) // PAGINA_QSA
        min_uso_ant = int(getattr(estado, "paginas_min_uso", 0))
        if pags_min > min_uso_ant:
            estado.paginas_min_uso = pags_min
            min_uso_ant = pags_min
        if pos_escrita_inicio is not None:
            self._isolar_paginas_escrita_cow(estado, pos_escrita_inicio, tokens_min)
        atuais = len(estado.paginas)
        if tokens_min <= (atuais << 4):
            return
        aloc_qsa = self._alocador_qsa
        tokens_alvo = tokens_min
        usou_folga = False
        livres_prop = getattr(aloc_qsa, "paginas_livres", None)
        if isinstance(livres_prop, int):
            faltam_min = pags_min - atuais
            extras_disp = livres_prop - faltam_min - RESERVA_POOL_FOLGA_DECODE_QSA
            if extras_disp > 0:
                extras = PAGINAS_FOLGA_DECODE_QSA if extras_disp >= PAGINAS_FOLGA_DECODE_QSA else extras_disp
                tokens_folga = (pags_min + extras) * PAGINA_QSA
                tokens_alvo = tokens_folga if tokens_folga <= int(self.contexto_max) else int(self.contexto_max)
                usou_folga = tokens_alvo > tokens_min
        aloc_qsa.garantir_paginas(estado, tokens_alvo, self._slots, self._resetar_estado_slot)
        if usou_folga:
            estado.paginas_min_uso = max(min_uso_ant, pags_min)

    def _pagina_b1_dessincronizada(self, estado: EstadoSlotQwen4, n_pags: int | None = None) -> bool:
        """Indica se `_buf_paginas_gpu` (B=1) precisa ser ressincronizado com `estado` (inclui `bt_versao_prefixo`).

        @param estado Slot ativo.
        @param n_pags Comprimento pré-calculado de `estado.paginas` (opcional).
        @return `True` se a chave 4-tupla ou `bt_versao_prefixo` divergir do último commit pós-`.copy_()`.
        """
        n_p = len(estado.paginas) if n_pags is None else int(n_pags)
        chave = (
            estado.slot_id,
            int(getattr(estado, "geracao", 0)),
            int(getattr(estado, "bt_versao", 0)),
            n_p,
        )
        if getattr(self, "_buf_paginas_chave", None) != chave:
            return True
        pref_v = int(getattr(estado, "bt_versao_prefixo", 0))
        pref_ant = getattr(self, "_buf_paginas_prefixo_versao_hg", None)
        return (pref_ant != pref_v) if pref_ant is not None else (pref_v != 0)

    def _pagina_lote_dessincronizada(
        self,
        idx_lote: int,
        estado: EstadoSlotQwen4,
        n_pags: int | None = None,
    ) -> bool:
        """Indica se a linha `idx_lote` de `_buf_paginas_lote_gpu` precisa ser ressincronizada com `estado`.

        @param idx_lote Índice `0..B-1` dentro do bucket ativo.
        @param estado Slot ativo.
        @param n_pags Comprimento pré-calculado de `estado.paginas` (opcional).
        @return `True` se a chave 4-tupla ou `bt_versao_prefixo` divergir do último commit pós-`.copy_()`.
        """
        pag_chaves = getattr(self, "_buf_paginas_lote_chaves", None)
        if pag_chaves is None or idx_lote >= len(pag_chaves):
            return True
        n_p = len(estado.paginas) if n_pags is None else int(n_pags)
        chave = (
            estado.slot_id,
            int(getattr(estado, "geracao", 0)),
            int(getattr(estado, "bt_versao", 0)),
            n_p,
        )
        if pag_chaves[idx_lote] != chave:
            return True
        pref_v = int(getattr(estado, "bt_versao_prefixo", 0))
        pref_lote = getattr(self, "_buf_paginas_lote_prefixo_versao_hg", None)
        if pref_lote is not None and idx_lote < len(pref_lote):
            return int(pref_lote[idx_lote]) != pref_v
        return pref_v != 0

    def _sincronizar_buf_paginas_slot(self, estado: EstadoSlotQwen4) -> Any:
        """Mantém `self._buf_paginas_gpu` (endereço fixo p/ HIP Graph) sincronizado com as páginas físicas de `estado`.

        @param estado Slot ativo.
        @return Tensor GPU `int64` `self._buf_paginas_gpu`.
        @llmdoc Versionado por `(slot_id, geracao, bt_versao, n_pags)` + `bt_versao_prefixo`: quando o mesmo slot
                apenas cresce de página (`bt_versao_prefixo` inalterado), copia via buffer pinned `_pin_paginas_b1`
                somente a fatia incremental `[prev_n_pags:n_pags]`; qualquer mutação não-append
                (`compartilhar_paginas_cow`, `isolar_pagina_cow`, `liberar_paginas_slot`, `truncar_paginas_slot`)
                incrementa `bt_versao_prefixo` e força reenvio completo `[0:n_pags]`. Invariante estrita de cache:
                invalida `_buf_paginas_chave = None` e `_buf_paginas_prefixo_versao_hg = -1` ANTES de mutar o staging
                host `_pin_paginas_b1_np` e só commita ambos APÓS `.copy_()` concluir sem erro.
        """
        n_pags = len(estado.paginas)
        ger = int(getattr(estado, "geracao", 0))
        bt_v = int(getattr(estado, "bt_versao", 0))
        pref_v = int(getattr(estado, "bt_versao_prefixo", 0))
        chave = (estado.slot_id, ger, bt_v, n_pags)
        ant = self._buf_paginas_chave
        pref_ant = getattr(self, "_buf_paginas_prefixo_versao_hg", None)
        pref_mudou = (pref_ant != pref_v) if pref_ant is not None else (pref_v != 0)
        if ant != chave or pref_mudou:
            if n_pags > 0:
                pin_b1 = self._pin_paginas_b1
                pin_b1_np = self._pin_paginas_b1_np
                mesmo_slot_cresceu = (
                    not pref_mudou
                    and isinstance(ant, tuple)
                    and len(ant) == 4
                    and ant[0] == estado.slot_id
                    and ant[1] == ger
                    and ant[2] == bt_v
                    and 0 <= int(ant[3]) < n_pags
                )
                ini = int(ant[3]) if mesmo_slot_cresceu else 0
                self._buf_paginas_chave = None
                self._buf_paginas_prefixo_versao_hg = -1
                if getattr(pin_b1, "ndim", 1) == 2 and 0 <= estado.slot_id < int(pin_b1.shape[0]):
                    pin_b1_np[estado.slot_id, ini:n_pags] = estado.paginas[ini:n_pags]
                    self._buf_paginas_gpu[ini:n_pags].copy_(
                        pin_b1[estado.slot_id, ini:n_pags], non_blocking=True
                    )
                else:
                    pin_b1_np[ini:n_pags] = estado.paginas[ini:n_pags]
                    self._buf_paginas_gpu[ini:n_pags].copy_(pin_b1[ini:n_pags], non_blocking=True)
            self._buf_paginas_chave = chave
            self._buf_paginas_prefixo_versao_hg = pref_v
        self._sincronizar_ptrs_slot_b1(estado.slot_id)
        return self._buf_paginas_gpu

    def _sincronizar_ptrs_slot_b1(self, slot_id: int) -> None:
        """Mantém os buffers estáticos de ponteiros `B=1` sincronizados com `slot_id` (HIP Graph agnóstico a slot).

        @param slot_id Índice do slot ativo (`0..vagas-1` ou `_slot_pad`).
        @return None
        @llmdoc Copia apenas 61 ponteiros `int64` (`488 B`) via visões `.numpy()` zero-copy e `non_blocking=True`
                somente quando o slot muda; invalida `_slot_ptrs_b1_atual = -1` antes de mutar o staging host e só
                atualiza após `.copy_()` (invariante estrita de cache v23).
        """
        if getattr(self, "_slot_ptrs_b1_atual", None) == slot_id:
            return
        self._slot_ptrs_b1_atual = -1
        ple_np = self._pin_ple_conv_ptrs_b1_np
        ple_np[0] = self._ple_conv_ptr_por_slot_np[slot_id]
        self._pin_gdn_conv_ptrs_b1_np[:, 0] = self._gdn_conv_ptrs_mat_np[:, slot_id]
        self._pin_gdn_s_ptrs_b1_np[:, 0] = self._gdn_s_ptrs_mat_np[:, slot_id]
        buf_ptrs_pack = self._buf_ptrs_b1_gpu
        pin_ptrs_pack = self._pin_ptrs_b1
        buf_ptrs_pack.copy_(pin_ptrs_pack, non_blocking=True)
        buf_sid_b1 = self._buf_slot_id_b1_gpu
        pin_sid_b1 = getattr(self, "_pin_slot_id_b1", None)
        if pin_sid_b1 is not None:
            pin_sid_b1[0] = int(slot_id)
            buf_sid_b1.copy_(pin_sid_b1, non_blocking=True)
        else:
            buf_sid_b1.fill_(int(slot_id))
        self._slot_ptrs_b1_atual = slot_id

    def _marcar_presenca_tokens_host(self, slot_id: int, tokens: Sequence[int]) -> None:
        """Marca 1..16 tokens recém-gerados no bitmask GPU `_buf_presenca_bits_gpu[slot_id]` fora do Mega-Grafo.

        @param slot_id Índice físico da vaga (`0 <= slot_id < self.vagas`).
        @param tokens Sequência de IDs de tokens gerados a registrar no bitmask persistente.
        @return None
        @throws ValueError Se `slot_id` estiver fora de `[0, self.vagas)` com HIP nativo ativo.
        @throws RuntimeError Se buffers temporários estiverem ausentes ou o kernel retornar código != `0`.
        @llmdoc Usado exclusivamente na admissão do 1º token pós-prefill e nos caminhos fora do Mega-Grafo
                (Lookup `T=8` e fallback de 2 grafos) quando `presence_penalty != 0.0`; 0 overhead no hot-path
                do Mega-Grafo (onde o próprio grafo chama `mk_q4_marcar_presenca_aceitos_lote` em GPU).
        """
        if not tokens:
            return
        if not (0 <= int(slot_id) < int(self.vagas)):
            raise ValueError(f"slot_id={slot_id} out of [0, {self.vagas}) in _marcar_presenca_tokens_host")
        validos = [int(tk) for tk in tokens if 0 <= int(tk) < VOCAB_QWEN4]
        if not validos:
            return
        buf_toks = self._buf_presenca_tmp_toks_gpu
        buf_cnt = self._buf_presenca_tmp_cnt_gpu
        buf_slot = self._buf_presenca_tmp_slot_gpu
        t = self.torch
        cap = int(buf_toks.shape[0])
        with t.inference_mode():
            stream = t.cuda.current_stream().cuda_stream
            for ini in range(0, len(validos), cap):
                fatia = validos[ini : ini + cap]
                n_f = len(fatia)
                buf_toks[:n_f].copy_(t.tensor(fatia, dtype=t.int32))
                buf_cnt.fill_(n_f)
                buf_slot.fill_(int(slot_id))
                if (
                    self._lib_dec.mk_q4_marcar_presenca_aceitos_lote(
                        buf_toks.data_ptr(),
                        buf_cnt.data_ptr(),
                        buf_slot.data_ptr(),
                        self._buf_presenca_bits_gpu.data_ptr(),
                        1,
                        cap,
                        cap,
                        int(self.vagas),
                        VOCAB_QWEN4,
                        stream,
                    )
                    != 0
                ):
                    raise RuntimeError("mk_q4_marcar_presenca_aceitos_lote (host) failed")

    def _inicializar_presenca_slot_gpu(
        self,
        slot_id: int,
        tok_inicial: int | None = None,
        *,
        presence_penalty: float = 0.0,
    ) -> None:
        """Zera o bitmask de `presence_penalty` da vaga `slot_id` ao iniciar nova requisição e marca `tok_inicial`.

        @param slot_id Índice físico da vaga (`0 <= slot_id < self.vagas`).
        @param tok_inicial 1º token gerado pelo prefill (marcado quando válido e `presence_penalty != 0.0`).
        @param presence_penalty Penalidade efetiva da requisição.
        @return None
        @llmdoc Garante isolamento estrito entre requisições reutilizando a mesma vaga física (`31 KB` zero async).
        """
        buf = self._buf_presenca_bits_gpu
        if not (0 <= int(slot_id) < int(buf.shape[0])):
            return
        with self.torch.inference_mode():
            buf[int(slot_id)].zero_()
        if tok_inicial is not None and float(presence_penalty) != 0.0:
            self._marcar_presenca_tokens_host(int(slot_id), (int(tok_inicial),))

    def _registrar_gdn_replay_sujo(self, slots: Any) -> None:
        """Marca os índices físicos `slots` como possuindo replay GDN pendente de materialização em HBM3.

        @param slots Iterável de índices físicos de slots (`0..vagas`).
        @return None
        @llmdoc Garante fast-path O(1) em `_garantir_gdn_comitado_slots` quando o slot já está limpo.
        """
        sujos = getattr(self, "_gdn_replay_sujo_slots", None)
        if sujos is None:
            sujos = set()
            self._gdn_replay_sujo_slots = sujos
        n_vagas = int(getattr(self, "_gdn_replay_n_vagas", getattr(self, "vagas", 0) + 1))
        for s in slots:
            si = int(s)
            if 0 <= si < n_vagas:
                sujos.add(si)

    def _zerar_gdn_replay_slots(self, slots: Any) -> None:
        """Zera `dev_gdn_replay_n[s]` e `dev_gdn_buf_idx[s]` e limpa o marcador de replay pendente de `slots`.

        @param slots Iterável de índices físicos de slots recém-resetados, pós-prefill ou pós-restauração Tier-2/Fork.
        @return None
        @llmdoc Impede reaplicação de replay obsoleto em slots novos, resetados ou restaurados.
        """
        sujos = getattr(self, "_gdn_replay_sujo_slots", None)
        dev_n = getattr(self, "_dev_gdn_replay_n", None)
        dev_b = getattr(self, "_dev_gdn_buf_idx", None)
        n_vagas = int(dev_n.shape[0]) if dev_n is not None and hasattr(dev_n, "shape") else 0
        for s in slots:
            si = int(s)
            if sujos is not None:
                sujos.discard(si)
            if 0 <= si < n_vagas and dev_n is not None and dev_b is not None:
                dev_n[si : si + 1].fill_(0)
                dev_b[si : si + 1].fill_(0)

    def _garantir_gdn_comitado_slots(
        self,
        slots: Any = None,
        *,
        forcar: bool = False,
    ) -> int:
        """Materializa em HBM3 (`estado_S`) o Deferred Register-Replay pendente dos `slots` indicados (0-ULP).

        @param slots Iterável de índices físicos de slots a comitar; se `None`, comita todos os slots pendentes.
        @param forcar Se `True`, invoca `mk_q4_gdn_commit_replay_slots` mesmo sem marcador host.
        @return Quantidade de slots submetidos a `mk_q4_gdn_commit_replay_slots` (`0` quando no-op O(1)).
        @throws RuntimeError Se `mk_q4_gdn_commit_replay_slots` retornar código diferente de `0`.
        """
        sujos = getattr(self, "_gdn_replay_sujo_slots", None)
        if sujos is None:
            sujos = set()
            self._gdn_replay_sujo_slots = sujos
        n_vagas = int(getattr(self, "_gdn_replay_n_vagas", self._dev_gdn_replay_n.shape[0]))
        if slots is None:
            alvos = sorted(s for s in sujos if 0 <= int(s) < n_vagas)
        else:
            cand = sorted({int(s) for s in slots if 0 <= int(s) < n_vagas})
            alvos = cand if forcar else [s for s in cand if s in sujos]
        if not alvos:
            return 0
        n_slots = len(alvos)
        # Sincroniza o evento da cópia H2D anterior antes de sobrescrever `_pin_flush_slot_ids` (achado 7644a689 #4).
        ev_ant = getattr(self, "_ev_flush_slot_ids_pendente", None)
        if ev_ant is not None:
            ev_ant.synchronize()
            self._ev_flush_slot_ids_pendente = None
        pin_np = getattr(self, "_pin_flush_slot_ids_np", None)
        if pin_np is not None:
            pin_np[:n_slots] = alvos
        else:
            for i_s, s_val in enumerate(alvos):
                self._pin_flush_slot_ids[i_s] = s_val
        self._buf_flush_slot_ids_gpu[:n_slots].copy_(self._pin_flush_slot_ids[:n_slots], non_blocking=True)
        cuda_mod = getattr(self.torch, "cuda", None)
        cuda_disp = (
            cuda_mod is not None
            and callable(getattr(cuda_mod, "is_available", None))
            and cuda_mod.is_available()
            and callable(getattr(cuda_mod, "current_stream", None))
        )
        stream_obj = cuda_mod.current_stream() if cuda_disp else None
        stream = int(stream_obj.cuda_stream) if stream_obj is not None else 0
        if cuda_disp and stream_obj is not None:
            ev_cls = getattr(cuda_mod, "Event", None)
            if callable(ev_cls):
                ev_flush = getattr(self, "_ev_flush_slot_ids_obj", None)
                if ev_flush is None:
                    ev_flush = ev_cls(enable_timing=False)
                    self._ev_flush_slot_ids_obj = ev_flush
                ev_flush.record(stream_obj)
                self._ev_flush_slot_ids_pendente = ev_flush
        t_cap = int(getattr(self, "_gdn_replay_t_cap", T_PASSO_LOOKUP_T8))
        if (
            self._lib_dec.mk_q4_gdn_commit_replay_slots(
                self._gdn_s_base_ptrs_gpu.data_ptr(),
                self._buf_flush_slot_ids_gpu.data_ptr(),
                self._dev_gdn_replay_n.data_ptr(),
                self._dev_gdn_buf_idx.data_ptr(),
                self._gdn_replay_buf_all.data_ptr(),
                len(CAMADAS_GDN_QWEN4),
                n_vagas,
                t_cap,
                n_slots,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_gdn_commit_replay_slots failed")
        for s_val in alvos:
            sujos.discard(s_val)
        return n_slots

    def _enviar_inputs_target_b1(
        self,
        *,
        pos_atual: int,
        mrope_delta: int,
        tok_m2: int,
        tok_m1: int,
        entrada_ids: list[int],
        preparar_draft_sync_pos: bool = False,
    ) -> bool:
        """Compacta as pequenas cópias H2D do passo target `B=1` preservando endereços fixos do HIP Graph.

        @param pos_atual Posição lógica inicial do passo.
        @param mrope_delta Deslocamento M-RoPE do slot (`0` em texto puro).
        @param tok_m2 Token `pos_atual - 2` (ou `EOS_PLE`).
        @param tok_m1 Token `pos_atual - 1` (ou `EOS_PLE`).
        @param entrada_ids Lista de `L` tokens do passo (`1..8`).
        @param preparar_draft_sync_pos Se `True`, envia `pos_draft_sync = pos_atual` junto no mesmo DMA `[0:2]`.
        @return `True` se `_buf_pos_draft_sync_gpu` já foi atualizado nesta chamada; `False` caso contrário.
        """
        L = len(entrada_ids)
        pos_np = self._pin_pos_i32_np
        ids_ple_np = self._pin_ids_ple_ext_np
        buf_pos_pack = self._buf_pos_i32_gpu

        if preparar_draft_sync_pos:
            pos_int = int(pos_atual)
            pos_mv = self._pin_pos_i32_mv
            ids_mv = self._pin_ids_ple_ext_mv
            pos_mv[0] = pos_int
            pos_mv[1] = pos_int
            ids_mv[0] = int(tok_m2)
            ids_mv[1] = int(tok_m1)
            if L == 4:
                ids_mv[2] = entrada_ids[0]
                ids_mv[3] = entrada_ids[1]
                ids_mv[4] = entrada_ids[2]
                ids_mv[5] = entrada_ids[3]
            elif L == 8:
                ids_mv[2] = entrada_ids[0]
                ids_mv[3] = entrada_ids[1]
                ids_mv[4] = entrada_ids[2]
                ids_mv[5] = entrada_ids[3]
                ids_mv[6] = entrada_ids[4]
                ids_mv[7] = entrada_ids[5]
                ids_mv[8] = entrada_ids[6]
                ids_mv[9] = entrada_ids[7]
            else:
                for idx_e in range(L):
                    ids_mv[idx_e + 2] = entrada_ids[idx_e]
            self._buf_h2d_b1_copia_gpu.copy_(self._pin_h2d_b1_copia, non_blocking=True)
            mrope_int = int(mrope_delta)
            if self._mrope_delta_b1_gpu_val != mrope_int:
                self._mrope_delta_b1_gpu_val = None
                pos_mv[4] = mrope_int
                buf_pos_pack[4:5].copy_(self._pin_pos_i32[4:5], non_blocking=True)
                self._mrope_delta_b1_gpu_val = mrope_int
            return True

        pos_np[0] = int(pos_atual)
        ids_ple_np[0] = int(tok_m2)
        ids_ple_np[1] = int(tok_m1)
        for idx_e, tk_e in enumerate(entrada_ids):
            ids_ple_np[idx_e + 2] = tk_e
        buf_pos_pack[0:1].copy_(self._pin_pos_i32[0:1], non_blocking=True)
        mrope_int = int(mrope_delta)
        if self._mrope_delta_b1_gpu_val != mrope_int:
            self._mrope_delta_b1_gpu_val = None
            pos_np[4] = mrope_int
            buf_pos_pack[4:5].copy_(self._pin_pos_i32[4:5], non_blocking=True)
            self._mrope_delta_b1_gpu_val = mrope_int
        # `_buf_ids_target_gpu` é a cauda deste mesmo buffer: uma cópia serve ao target e ao PLE.
        self._buf_ids_ple_ext_gpu[: L + 2].copy_(self._pin_ids_ple_ext[: L + 2], non_blocking=True)
        return False

    def _enviar_pos_draft_cadeia_b1(
        self,
        pos_s1: int,
        pos_s2: int,
        *,
        mrope_delta: int | None = None,
    ) -> None:
        """Envia `[pos_s1, pos_s2]` (e opcionalmente `mrope_delta`) em 1 DMA contíguo para `draft_cadeia` `B=1`.

        @param pos_s1 Posição lógica do 1º passo da cadeia draft (`d2`).
        @param pos_s2 Posição lógica do 2º passo da cadeia draft (`d3`).
        @param mrope_delta Quando informado, sincroniza `_buf_mrope_delta_gpu` somente se mudou.
        @return None
        @llmdoc Substitui 2–3 DMAs de 4 B por 1 único DMA de 8 B (`_buf_pos_i32_gpu[2:4]`) sem alterar endereços.
        """
        pos_np = self._pin_pos_i32_np
        pos_np[2] = int(pos_s1)
        pos_np[3] = int(pos_s2)

        buf_pos_pack = self._buf_pos_i32_gpu
        if mrope_delta is not None and self._mrope_delta_b1_gpu_val != int(mrope_delta):
            pos_np[4] = int(mrope_delta)
            buf_pos_pack[2:5].copy_(self._pin_pos_i32[2:5], non_blocking=True)
            self._mrope_delta_b1_gpu_val = int(mrope_delta)
        else:
            buf_pos_pack[2:4].copy_(self._pin_pos_i32[2:4], non_blocking=True)

    def _materializar_estado_b1_se_pendente(
        self,
        estado: EstadoSlotQwen4 | None = None,
        *,
        descartar: bool = False,
    ) -> bool:
        """Sincroniza sob demanda `h_alvo_ultimo`, `x_d_raiz` e `mixed_d1` do último Mega-Grafo `B=1`.

        @param estado Quando informado, materializa apenas se o slot pendente coincidir com `estado`;
                      quando `None`, materializa qualquer slot pendente antes de sobrescrever buffers estáticos.
        @param descartar Se `True` (ex.: reset sem salvar em RAM), descarta a pendência sem copiar dados.
        @return `True` se havia estado pendente que foi materializado/descartado; `False` caso contrário.
        """
        pend = getattr(self, "_estado_megagrafo_b1_pendente", None)
        if pend is None:
            return False
        st_pend, aceitos_pend = pend
        if estado is not None and st_pend is not estado and int(st_pend.slot_id) != int(estado.slot_id):
            return False
        self._estado_megagrafo_b1_pendente = None
        if descartar:
            return True
        s_p = int(st_pend.slot_id)
        aceitos_c = int(aceitos_pend)
        if not (1 <= aceitos_c <= T_PASSO_MTP):
            raise RuntimeError(
                f"Mega-Graph B=1 pending with invalid aceitos={aceitos_c} (expected 1..{T_PASSO_MTP})"
            )
        buf_h_slots = self._buf_h_alvo_por_slot
        buf_x_tgt = self._buf_x_target_final
        dst_h = buf_h_slots[s_p]
        dst_h.copy_(buf_x_tgt[aceitos_c - 1 : aceitos_c], non_blocking=True)
        st_pend.h_alvo_ultimo = dst_h
        buf_xd_slots = self._buf_x_d_raiz_por_slot
        buf_xd = self._buf_x_d_raiz
        buf_xd_slots[s_p].copy_(buf_xd, non_blocking=True)
        buf_md_slots = self._buf_mixed_d1_por_slot
        buf_md = self._buf_mixed_d1
        buf_md_slots[s_p].copy_(buf_md, non_blocking=True)
        return True

    def _sincronizar_ple_ngram_slot(self, estado: EstadoSlotQwen4) -> None:
        """Sincroniza `ple_ngram_state[slot_id]` na GPU sob demanda (sob `_trava_gpu`) a partir de `estado.tokens_em_cache`.

        @param estado Slot ativo ou em encerramento/eviction.
        @return None
        @llmdoc Usa linha pinned dedicada por slot (`_pin_ple_ngram_por_slot[slot_id]`, `16 B`) com cópia síncrona
                (`non_blocking=False`), eliminando qualquer corrida de DMA H2D em cancelamentos simultâneos ou
                evictions consecutivas no Tier 2 RAM, e mantendo zero cópias H2D de `ple_ngram_state` no hot-path
                de decode `B=1..8`.
        """
        est_gpu = getattr(self, "estados_gpu", None)
        if not est_gpu or "model.layers.1.ple.ple_ngram_state" not in est_gpu:
            return
        cache_toks = estado.tokens_em_cache
        tok_f2 = cache_toks[-2] if len(cache_toks) >= 2 else EOS_PLE
        tok_f1 = cache_toks[-1] if len(cache_toks) >= 1 else EOS_PLE
        s_id = int(estado.slot_id)
        pin_ng = self._pin_ple_ngram_por_slot
        pin_ng_np = self._pin_ple_ngram_por_slot_np
        if 0 <= s_id < int(pin_ng.shape[0]):
            pin_ng_np[s_id, 0] = int(tok_f2)
            pin_ng_np[s_id, 1] = int(tok_f1)
            est_gpu["model.layers.1.ple.ple_ngram_state"][s_id].copy_(
                pin_ng[s_id], non_blocking=False
            )
        else:
            est_gpu["model.layers.1.ple.ple_ngram_state"][s_id, 0] = int(tok_f2)
            est_gpu["model.layers.1.ple.ple_ngram_state"][s_id, 1] = int(tok_f1)

    def _executar_lm_head_argmax_rapido(
        self,
        mixed_ptr: int,
        alvos_out_ptr: int,
        L: int,
        stream: int,
        contexto: str,
        linhas_invalidas_ptr: int = 0,
    ) -> None:
        """Despacha `lm_head + argmax` greedy usando `poda2` INT8 exata em `L <= _lm_head_poda2_max_l` (padrão `32`).

        @param mixed_ptr Endereço GPU BF16 `[L, 2048]` da entrada misturada.
        @param alvos_out_ptr Endereço GPU `int32 [L]` onde gravar os IDs vencedores.
        @param L Quantidade de tokens (`1..32`).
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @param contexto Rótulo curto para mensagem de erro fail-loud.
        @param linhas_invalidas_ptr Endereço GPU `int32 [L]` que recebe 1 na linha não finita. O rascunho passa `0`:
                                    um rascunho inválido só perde a verificação do alvo.
        @return None
        @throws RuntimeError Se o kernel HIP retornar erro diferente de `0`.
        """
        lib_dec = self._lib_dec
        poda2 = self._lm_head_poda2
        if (
            lib_dec.mk_q4_lm_head_poda2_argmax_bf16(
                mixed_ptr,
                self.pesos_gpu["lm_head.weight"].data_ptr(),
                poda2["q8"].data_ptr(),
                poda2["escala"].data_ptr(),
                poda2["cota"].data_ptr(),
                self._buf_poda_tile_sup.data_ptr(),
                self._buf_poda_blk_lmax.data_ptr(),
                self._buf_poda_cand_tiles.data_ptr(),
                self._buf_poda_cand_cnt.data_ptr(),
                alvos_out_ptr,
                *placa_ativa().ponteiros_linhas_invalidas(linhas_invalidas_ptr),
                L,
                VOCAB_QWEN4,
                stream,
            )
            != 0
        ):
            raise RuntimeError(f"mk_q4_lm_head_poda2_argmax_bf16 ({contexto}) failed")
        return

    def _executar_lm_head_logits_rapido(
        self,
        mixed_ptr: int,
        logits_out_ptr: int,
        L: int,
        stream: int,
        contexto: str,
    ) -> None:
        """Despacha `mk_q4_lm_head_logits_lote_bf16` (ABI v15) lendo `lm_head.weight` 1 única vez por passo.

        @param mixed_ptr Endereço GPU BF16 `[L, 2048]` da entrada misturada.
        @param logits_out_ptr Endereço GPU BF16 `[L, VOCAB_QWEN4]` onde gravar os logits.
        @param L Quantidade de tokens (`1..32`; `L = 4 * B` nos Mega-Grafos `temp > 0`).
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @param contexto Rótulo curto para diagnóstico fail-loud.
        @return None
        @throws RuntimeError Se `mk_q4_lm_head_logits_lote_bf16` retornar código diferente de `0`.
        @llmdoc Grava `logits_out_bf16 [L, V]` + `_buf_lm_max_vals [L, n_blks]` eliminando a leitura duplicada
                `lm_head_argmax + B × F.linear` em `temperatura > 0`.
        """
        if (
            self._lib_dec.mk_q4_lm_head_logits_lote_bf16(
                mixed_ptr,
                self.pesos_gpu["lm_head.weight"].data_ptr(),
                logits_out_ptr,
                self._buf_lm_max_vals.data_ptr(),
                L,
                VOCAB_QWEN4,
                stream,
            )
            != 0
        ):
            raise RuntimeError(f"mk_q4_lm_head_logits_lote_bf16 ({contexto}) failed")

    def _executar_gemm_skinny_bf16(
        self,
        a: Any,
        w: Any,
        out_buf: Any | None,
        stream: int,
        contexto: str,
    ) -> Any:
        """Executa `C = A @ W^T` BF16 via `mk_q4_gemm_skinny_bf16` (MFMA Split-K=4) ou fallback `mm`/`F.linear`.

        @param a Ativação de entrada BF16 `[L, K]`.
        @param w Matriz de pesos BF16 `[N, K]` row-major contígua.
        @param out_buf Buffer estático pré-alocado BF16 `[>=L, N]` (CUDAGraph-safe), ou `None` em fallback.
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @param contexto Rótulo curto para mensagem de erro fail-loud.
        @return Tensor BF16 `[L, N]` contíguo (`out_buf[:L]` quando `out_buf` é fornecido).
        @throws RuntimeError Se `mk_q4_gemm_skinny_bf16` retornar código diferente de `0`.
        @llmdoc Atua nas projeções skinny quentes de decode (`K=2048, 1 <= L <= 32`): `w_moe_rt_shgu` (`N=1281`), `GDN
                in_proj_qkvzba` (`N=12352`), `QSA qkv_proj` (`N=9216`), `QSA idx_proj` (`N=640`) e
                `draft::mtp.fc_embedding`/`fc_hidden` (`N=2048`). Regime skinny (`L * HC_RAMOS <= 32`, cobrindo
                integralmente `B=1` e `B=2`): elimina rocBLAS; em `L * HC_RAMOS > 32` (`B >= 4`, `M >= 64` em
                `fc_hidden`), mantém deliberadamente `torch.mm` (rocBLAS), onde GEMMs grandes já são ótimas.
        """
        L = int(a.shape[0])
        K = int(a.shape[1])
        N = int(w.shape[0])
        lib_dec = self._lib_dec
        bf16 = self.torch.bfloat16
        if (
            out_buf is not None
            and 1 <= L <= MAX_L_DEC
            and K > 0
            and (K & 63) == 0
            and int(w.shape[1]) == K
            and int(out_buf.shape[0]) >= L
            and int(out_buf.shape[1]) == N
            and a.dtype == bf16
            and w.dtype == bf16
            and out_buf.dtype == bf16
            and w.is_contiguous()
            and out_buf.is_contiguous()
        ):
            a_c = a if a.is_contiguous() else a.contiguous()
            dst = out_buf[:L]
            if ((a_c.data_ptr() | w.data_ptr()) & 15) == 0:
                if (
                    lib_dec.mk_q4_gemm_skinny_bf16(
                        a_c.data_ptr(),
                        w.data_ptr(),
                        dst.data_ptr(),
                        L,
                        N,
                        K,
                        stream,
                    )
                    != 0
                ):
                    raise RuntimeError(f"mk_q4_gemm_skinny_bf16 ({contexto}) failed")
                return dst
        if out_buf is not None and int(out_buf.shape[0]) >= L and int(out_buf.shape[1]) == N:
            dst = out_buf[:L]
            self.torch.mm(a, w.t(), out=dst)
            return dst
        return self.torch.nn.functional.linear(a, w).contiguous()

    def _executar_gemm_skinny_duplo_bf16(
        self,
        a: Any,
        w1: Any,
        w2: Any,
        out_buf1: Any | None,
        out_buf2: Any | None,
        stream: int,
        contexto: str,
        *,
        fallback_skinny: bool = True,
    ) -> tuple[Any, Any]:
        """Executa `C1 = A @ W1^T` e `C2 = A @ W2^T` em 1 único lançamento `mk_q4_gemm_skinny_duplo_bf16`.

        @param a Ativação compartilhada BF16 `[L, K]`.
        @param w1,w2 Matrizes de pesos BF16 `[N1, K]` e `[N2, K]` row-major contíguas.
        @param out_buf1,out_buf2 Buffers estáticos pré-alocados BF16 `[>=L, N1]` e `[>=L, N2]` (ou `None`).
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @param contexto Rótulo curto para diagnóstico fail-loud.
        @param fallback_skinny Se `True`, faz fallback para 2× `_executar_gemm_skinny_bf16`; se `False`, para 2× `F.linear`.
        @return Tupla `(C1 [L, N1], C2 [L, N2])` contígua em BF16.
        @throws RuntimeError Se `mk_q4_gemm_skinny_duplo_bf16` retornar código diferente de `0`.
                - QSA `qkv+idx` (`L=1..32`) e `eh_longo` Top-512 nas `10/10` camadas QSA: **`native_dentro`**.
                - `PLE val` (`L=1..32`) e `PLE key` (`L=1, 4`): **`native_dentro`**.
                - `PLE key` (`L=8, 16, 32`): estrito **`native_fora`** no teto `<=4 ULP` por `1` elemento de
                  cancelamento próximo a zero (`cnt_gt_4=1` em `65.536..262.144`, `frac_gt_0ulp<=0,024%`,
                  `max_abs=9,77e-4`, `max_ulp=5..16`; contra FP32 em `L=32`, Native `24 ULP` vs rocBLAS `40 ULP`). No
                  PLE (`fallback_skinny=False`), mantém fallback deliberado para `F.linear` caso alguma pré-condição
                  de alinhamento, contiguidade ou limite `L <= 32` não seja atendida.
        """
        L = int(a.shape[0])
        K = int(a.shape[1])
        N1 = int(w1.shape[0])
        N2 = int(w2.shape[0])
        lib_dec = self._lib_dec
        bf16 = self.torch.bfloat16
        if (
            out_buf1 is not None
            and out_buf2 is not None
            and 1 <= L <= MAX_L_DEC
            and K > 0
            and (K & 63) == 0
            and int(w1.shape[1]) == K
            and int(w2.shape[1]) == K
            and int(out_buf1.shape[0]) >= L
            and int(out_buf1.shape[1]) == N1
            and int(out_buf2.shape[0]) >= L
            and int(out_buf2.shape[1]) == N2
            and a.dtype == bf16
            and w1.dtype == bf16
            and w2.dtype == bf16
            and out_buf1.dtype == bf16
            and out_buf2.dtype == bf16
            and w1.is_contiguous()
            and w2.is_contiguous()
            and out_buf1.is_contiguous()
            and out_buf2.is_contiguous()
        ):
            a_c = a if a.is_contiguous() else a.contiguous()
            dst1 = out_buf1[:L]
            dst2 = out_buf2[:L]
            if ((a_c.data_ptr() | w1.data_ptr() | w2.data_ptr()) & 15) == 0:
                if (
                    lib_dec.mk_q4_gemm_skinny_duplo_bf16(
                        a_c.data_ptr(),
                        w1.data_ptr(),
                        w2.data_ptr(),
                        dst1.data_ptr(),
                        dst2.data_ptr(),
                        L,
                        N1,
                        N2,
                        K,
                        stream,
                    )
                    != 0
                ):
                    raise RuntimeError(f"mk_q4_gemm_skinny_duplo_bf16 ({contexto}) failed")
                return dst1, dst2
        if fallback_skinny:
            c1 = self._executar_gemm_skinny_bf16(a, w1, out_buf1, stream, f"{contexto} #1")
            c2 = self._executar_gemm_skinny_bf16(a, w2, out_buf2, stream, f"{contexto} #2")
            return c1, c2
        F = self.torch.nn.functional
        return F.linear(a, w1), F.linear(a, w2)

    def _executar_out_proj_hc_injetar_q4(
        self,
        x_in: Any,
        w_out: Any,
        raw_inject: Any,
        x_hc: Any,
        L: int,
        stream: int,
        contexto: str,
    ) -> None:
        """Executa `out_proj + hc_injetar` Qwen4.

        @param x_in Ativação BF16 `[L, 4096]`.
        @param w_out Peso `out_proj`/`o_proj` BF16 `[2048, 4096]`.
        @param raw_inject Logits HC BF16 `[L, 4]`.
        @param x_hc Resíduo HC BF16 `[L, 8192]` atualizado in-place.
        @param L Quantidade de tokens (`1 <= L <= 32`).
        @param stream Ponteiro `hipStream_t`.
        @param contexto Rótulo curto (`'QSA'`, `'GDN'`, `'QSA lote'`, `'GDN lote'`).
        @return None
        @throws RuntimeError Se o símbolo HIP retornar código diferente de `0`.
        @llmdoc Restringe Split-K=2 a `17 <= L <= 32` (`B = 5..8`) e reutiliza `self._buf_moe_dec["parcial_rotas"]`
                (`2,0 MiB >= 512 KiB`) sem alocação extra na HBM3; em `1 <= L <= 16` usa o caminho 1-launch legado.
        """
        lib_dec = self._lib_dec
        if (
            lib_dec.mk_q4_out_proj_hc_injetar_bf16(
                x_in.data_ptr(),
                w_out.data_ptr(),
                raw_inject.data_ptr(),
                x_hc.data_ptr(),
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError(f"mk_q4_out_proj_hc_injetar_bf16 ({contexto}) failed")

    def _mapa_kv_qsa(self) -> dict[str, Any]:
        """Retorna mapa `{chave: tensor_pool}` de todas as camadas QSA (target + draft) para snapshot/restauração Tier 2.

        @return Dicionário com `k_cache`, `v_cache`, `compressed_key_cache` (e `raw_key_cache` quando paginado) de cada camada QSA.
        @llmdoc Reutilizado por `_salvar_slot_em_ram_se_elegivel`, `_restaurar_slot_de_ram` e isolamento CoW.
        """
        mapa: dict[str, Any] = {}
        sufixos = (
            ("k_cache", "v_cache", "compressed_key_cache")
        )
        for p in self._prefixos_qsa:
            for suf in sufixos:
                chave = f"{p}.{suf}"
                mapa[chave] = self.estados_gpu[chave]
        return mapa

    def _mapa_estados_gdn_ple(self, slot_id: int | None = None) -> dict[str, Any]:
        """Retorna mapa `{chave: tensor}` dos estados recorrentes por slot (GDN, PLE e `raw_key_cache` circular quando ativo).

        @param slot_id Quando informado, fatia cada tensor no eixo `0` retornando apenas a visão do slot.
        @return Dicionário de estados recorrentes por slot.
        @llmdoc Compatível diretamente com `CachePrefixoTier2RAM.salvar_slot_assincrono` e `restaurar_slot_gpu`.
        """
        mapa: dict[str, Any] = {}
        for c in CAMADAS_GDN_QWEN4:
            p = f"model.layers.{c}.linear_attn"
            for suf in ("estado_S", "conv_state"):
                chave = f"{p}.{suf}"
                t_est = self.estados_gpu[chave]
                mapa[chave] = t_est[slot_id] if slot_id is not None else t_est
        for chave in ("model.layers.1.ple.ple_ngram_state", "model.layers.1.ple.ple_conv_state"):
            t_est = self.estados_gpu[chave]
            mapa[chave] = t_est[slot_id] if slot_id is not None else t_est
        for p_qsa in self._prefixos_qsa:
            chave_raw = f"{p_qsa}.raw_key_cache"
            t_raw = self.estados_gpu.get(chave_raw)
            if t_raw is not None:
                mapa[chave_raw] = t_raw[slot_id] if slot_id is not None else t_raw
        return mapa

    def _executar_draft_sync_pendente_rapido(
        self,
        estado: EstadoSlotQwen4,
        ids_pendentes: list[int],
        h_alvo_pendentes: Any,
        pos_inicio: int,
        eh_longo: bool,
        *,
        preservar_buf_target: bool = True,
        sincronizar_paginas: bool = True,
        copiar_saida_slot: bool = True,
    ) -> tuple[Any | None, Any | None]:
        """Executa a sincronização de `1 <= L_pend <= 4` tokens pendentes do draft MTP via HIP Graph pré-capturado.

        @param estado Slot ativo cujo KV draft está defasado após acertos de `T=8` Lookup.
        @param ids_pendentes Lista de `1..4` IDs deslocados (`+1`) a sincronizar no KV draft.
        @param h_alvo_pendentes Tensor GPU BF16 `[L_pend, 8192]` com os estados ocultos do target.
        @param pos_inicio Posição lógica inicial no KV cache do draft (`estado.draft_pos_sinc`).
        @param eh_longo `True` quando `(pos_inicio + L_pend) > LIMIAR_QSA_FLASH_CAUSAL`.
        @param preservar_buf_target Se `True`, faz backup/restore de `_buf_x_target_final[:L_pend]` (falso quando o
                                    chamador `_sincronizar_draft_pendente` já protegeu o buffer 1× fora do loop).
        @param sincronizar_paginas Se `True`, chama `_sincronizar_buf_paginas_slot(estado)`.
        @param copiar_saida_slot Se `True`, copia `x_d_raiz` e `mixed_d1` para os buffers por slot (falso nos blocos
                                 intermediários de um flush multi-bloco para eliminar cópias D2D redundantes).
        @return Tupla `(x_d_ultimo [1, 8192], mixed_d1 [1, 2048])` nos buffers fixos do slot, ou `(None, None)`
                quando `copiar_saida_slot=False`.
        """
        L_pend = len(ids_pendentes)
        bkp_fatia: Any = None
        if preservar_buf_target:
            bkp_buf = self._buf_x_draft_sync_bkp
            bkp_fatia = bkp_buf[:L_pend]
            bkp_fatia.copy_(self._buf_x_target_final[:L_pend], non_blocking=True)

        try:
            if sincronizar_paginas:
                self._sincronizar_buf_paginas_slot(estado)
            self._buf_x_target_final[:L_pend].copy_(h_alvo_pendentes[:L_pend], non_blocking=True)

            # Usa buffers pinned dedicados (`_pin_*_draft_sync_pend`) sem tocar `_pin_ids_draft_sync`/`_pin_pos_i32`
            # (que podem ter DMAs `non_blocking=True` em voo do passo `B=1`, R2-1).
            ids_pend_t = self._pin_ids_draft_sync_pend
            ids_pend_np = self._pin_ids_draft_sync_pend_np
            if ids_pend_t is None:
                ids_pend_t = self.torch.empty((T_PASSO_MTP,), dtype=self.torch.int64)
                self._pin_ids_draft_sync_pend = ids_pend_t
                ids_pend_np = ids_pend_t.numpy()
                self._pin_ids_draft_sync_pend_np = ids_pend_np
            if ids_pend_np is not None:
                for idx_p, tk_p in enumerate(ids_pendentes):
                    ids_pend_np[idx_p] = int(tk_p)
            else:
                for idx_p, tk_p in enumerate(ids_pendentes):
                    ids_pend_t[idx_p] = int(tk_p)

            pos_pend_t = self._pin_pos_draft_sync_pend
            pos_pend_np = self._pin_pos_draft_sync_pend_np
            if pos_pend_t is None:
                pos_pend_t = self.torch.empty((2,), dtype=self.torch.int32)
                self._pin_pos_draft_sync_pend = pos_pend_t
                pos_pend_np = pos_pend_t.numpy()
                self._pin_pos_draft_sync_pend_np = pos_pend_np
            mrope_val = int(estado.mrope_delta)
            mrope_mudou = self._mrope_delta_b1_gpu_val != mrope_val
            if pos_pend_np is not None:
                pos_pend_np[0] = int(pos_inicio)
                if mrope_mudou:
                    pos_pend_np[1] = mrope_val
            else:
                pos_pend_t[0] = int(pos_inicio)
                if mrope_mudou:
                    pos_pend_t[1] = mrope_val

            # Cópias H2D síncronas (32..40 B) sobre buffers dedicados garantem zero corrida de entrada e de saída;
            # `mrope_delta` só é reenviado quando diverge do valor já residente na GPU.
            self._buf_ids_draft_sync_gpu[:L_pend].copy_(
                ids_pend_t[:L_pend], non_blocking=False
            )
            self._buf_pos_draft_sync_gpu.copy_(pos_pend_t[0:1], non_blocking=False)
            if mrope_mudou:
                self._buf_mrope_delta_gpu.copy_(pos_pend_t[1:2], non_blocking=False)
                self._mrope_delta_b1_gpu_val = mrope_val

            self._executar_draft_sync_rapido(L_pend, eh_longo)

            if not copiar_saida_slot:
                return None, None
            s = estado.slot_id
            buf_xd_slots = self._buf_x_d_raiz_por_slot
            buf_md_slots = self._buf_mixed_d1_por_slot
            dst_xd = buf_xd_slots[s]
            dst_md1 = buf_md_slots[s]
            dst_xd.copy_(self._buf_x_d_raiz, non_blocking=True)
            dst_md1.copy_(self._buf_mixed_d1, non_blocking=True)
            return dst_xd, dst_md1
        finally:
            if bkp_fatia is not None:
                self._buf_x_target_final[:L_pend].copy_(bkp_fatia, non_blocking=True)

    def _sincronizar_draft_pendente(
        self,
        estado: EstadoSlotQwen4,
        paginas_gpu: Any | None = None,
    ) -> tuple[Any | None, Any | None]:
        """Descarrega os tokens pendentes do draft MTP acumulados durante `T=8` Lookup.

        @param estado Slot ativo.
        @param paginas_gpu Tensor `int64` opcional já materializado com as páginas do slot.
        @return Tupla `(x_d_ultimo [1, 8192], mixed_d1 [1, 2048])` ou `(None, None)` quando não havia pendências.
        @llmdoc Para qualquer `p_qtd >= 1` sem M-RoPE 3D e com `qwen4_decode_aux` ativo, fatia em blocos de até
                `T_PASSO_MTP` (`4`) tokens via `_executar_draft_sync_pendente_rapido` (HIP Graph pré-capturado),
                fazendo backup/restore de `_buf_x_target_final` e sync de páginas 1 única vez fora do loop e copiando
                `x_d_raiz`/`mixed_d1` somente no último bloco.
        """
        self._materializar_estado_b1_se_pendente()
        if not estado.draft_pendente_x:
            return None, None
        t = self.torch
        x_cat = (
            estado.draft_pendente_x[0]
            if len(estado.draft_pendente_x) == 1
            else t.cat(estado.draft_pendente_x, dim=0)
        )
        p_qtd = len(estado.draft_pendente_ids)
        if p_qtd > 0 and self._isolar_paginas_escrita_cow(
            estado, int(estado.draft_pos_sinc), int(estado.draft_pos_sinc) + p_qtd
        ):
            paginas_gpu = None
        tem_mrope_3d = getattr(estado, "pos_mrope_3d", None) is not None or getattr(
            estado, "mrope_deltas_3d", None
        ) is not None
        if (
            p_qtd >= 1
            and not tem_mrope_3d
        ):
            pos_ini = int(estado.draft_pos_sinc)
            x_d_ult: Any = None
            mixed_d1: Any = None
            l_bkp = min(p_qtd, T_PASSO_MTP)
            bkp_buf = self._buf_x_draft_sync_bkp
            with t.inference_mode():
                bkp_fatia = bkp_buf[:l_bkp]
                bkp_fatia.copy_(self._buf_x_target_final[:l_bkp], non_blocking=True)
                try:
                    self._sincronizar_buf_paginas_slot(estado)
                    for off in range(0, p_qtd, T_PASSO_MTP):
                        fim = min(p_qtd, off + T_PASSO_MTP)
                        pos_blk = pos_ini + off
                        eh_longo = (pos_blk + (fim - off)) > LIMIAR_QSA_FLASH_CAUSAL
                        eh_ultimo = fim >= p_qtd
                        x_d_ult, mixed_d1 = self._executar_draft_sync_pendente_rapido(
                            estado,
                            estado.draft_pendente_ids[off:fim],
                            x_cat[off:fim],
                            pos_blk,
                            eh_longo,
                            preservar_buf_target=False,
                            sincronizar_paginas=False,
                            copiar_saida_slot=eh_ultimo,
                        )
                finally:
                    self._buf_x_target_final[:l_bkp].copy_(bkp_fatia, non_blocking=True)
            estado.draft_pos_sinc += p_qtd
            estado.draft_pendente_x.clear()
            estado.draft_pendente_ids.clear()
            return x_d_ult, mixed_d1

        ids_cat = t.tensor(estado.draft_pendente_ids, dtype=t.long, device="cuda:0")
        if paginas_gpu is None:
            paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
        with t.inference_mode():
            x_d_cat, mixed_d1 = self._executar_camada_draft_mtp_q4(
                x_cat,
                ids_cat,
                inicio_pos=estado.draft_pos_sinc,
                paginas_slot=paginas_gpu,
                rope_deslocamento=1 + int(estado.mrope_delta),
                slot=estado.slot_id,
            )
        estado.draft_pos_sinc += p_qtd
        estado.draft_pendente_x.clear()
        estado.draft_pendente_ids.clear()
        return x_d_cat[-1:], mixed_d1

    def _obter_pool_ckpts_gdn(self) -> PoolCheckpointsGDNPLE:
        """Retorna o pool reciclável de checkpoints GDN+PLE.

        @return Instância `PoolCheckpointsGDNPLE`.
        @llmdoc Mantém compatibilidade com testes que constroem `MotorQwen4MI300.__new__` sem `__init__`.
        """
        pool = self._pool_ckpts_gdn
        if pool is None:
            pool = PoolCheckpointsGDNPLE()
            self._pool_ckpts_gdn = pool
        return pool

    def _liberar_ckpts_multi_slot(self, estado: EstadoSlotQwen4) -> None:
        """Desvincula todos os multi-checkpoints GDN+PLE de `estado`, devolvendo ao pool quando `refcount == 0`.

        @param estado Slot sendo resetado ou encerrado.
        @return None
        @llmdoc Suporta herança zero-copy de multi-checkpoints entre slots após Fork H2H via `refcount`:
                enquanto outro slot ou fork em andamento referenciar o checkpoint, ele permanece intacto;
                ao atingir `refcount == 0` e `em_uso_fork <= 0`, devolve os buffers ao pool.
        """
        ckpts = getattr(estado, "ckpts_prefixo", None)
        if not ckpts:
            return
        pool = self._obter_pool_ckpts_gdn()
        for ckpt in list(ckpts.values()):
            ckpt.refcount = max(0, int(getattr(ckpt, "refcount", 1)) - 1)
            if ckpt.refcount <= 0:
                ckpt.invalidado = True
                if ckpt.em_uso_fork <= 0:
                    pool.devolver(ckpt)
        ckpts.clear()

    def _invalidar_ckpts_apos_pos(self, estado: EstadoSlotQwen4, pos_limite: int) -> bool:
        """Remove todos os multi-checkpoints de `estado` estritamente após `pos_limite`, respeitando `refcount`.

        @param estado Slot cujos multi-checkpoints `ckpts_prefixo` serão podados.
        @param pos_limite Maior posição de token ainda válida no slot (`>= 0`).
        @return `True` se ao menos um checkpoint foi removido; `False` caso contrário.
        @llmdoc Só marca `invalidado=True` e devolve ao pool quando nenhum outro slot (`refcount == 0`) nem fork
                em andamento (`em_uso_fork == 0`) referenciar o checkpoint.
        """
        ckpts = getattr(estado, "ckpts_prefixo", None)
        if not ckpts:
            return False
        lim = max(0, int(pos_limite))
        remover = [p for p in list(ckpts.keys()) if p > lim]
        if not remover:
            return False
        pool = self._obter_pool_ckpts_gdn()
        for pos_k in remover:
            ck_velho = ckpts.pop(pos_k, None)
            if ck_velho is not None:
                ck_velho.refcount = max(0, int(getattr(ck_velho, "refcount", 1)) - 1)
                if ck_velho.refcount <= 0:
                    ck_velho.invalidado = True
                    if ck_velho.em_uso_fork <= 0:
                        pool.devolver(ck_velho)
        return True

    def _liberar_plano_fork_pendente(self, estado: EstadoSlotQwen4) -> None:
        """Cancela eventual plano de Fork H2H pendente em `estado`, liberando a contagem `em_uso_fork`.

        @param estado Slot destino que teve o plano de fork abortado ou sobrescrito.
        @return None
        @llmdoc Garante que nenhum checkpoint (do pool ou `ckpt_prompt` da origem) fique preso com `em_uso_fork > 0`.
        """
        plano = getattr(estado, "fork_h2h_pendente", None)
        if plano is None:
            return
        estado.fork_h2h_pendente = None
        plano.ckpt.em_uso_fork = max(0, plano.ckpt.em_uso_fork - 1)
        if not plano.ckpt.do_pool:
            plano.slot_origem.ckpt_prompt_em_uso_fork = max(
                0, getattr(plano.slot_origem, "ckpt_prompt_em_uso_fork", 0) - 1
            )
        if plano.ckpt.invalidado and plano.ckpt.em_uso_fork == 0:
            self._obter_pool_ckpts_gdn().devolver(plano.ckpt)

    def _evictar_ckpt_multi_lru(self) -> bool:
        """Expulsa o checkpoint GDN+PLE periódico mais antigo (sem fork em uso) para liberar espaço no pool.

        @return `True` se algum checkpoint foi expulso e reciclado; `False` se nenhum era elegível.
        @llmdoc Prefere expulsar checkpoints não referenciados por nenhum slot ocupado antes dos compartilhados
                com slots ativos, removendo-o de todos os slots que compartilham o mesmo objeto `ckpt` antes de
                devolver os buffers ao `PoolCheckpointsGDNPLE`.
        """
        slots = getattr(self, "_slots", ())
        refs_por_id: dict[int, tuple[CheckpointGDNPLEQwen4, list[tuple[EstadoSlotQwen4, int]]]] = {}
        for st in slots:
            ckpts = getattr(st, "ckpts_prefixo", None)
            if not ckpts:
                continue
            for pos_c, ckpt in ckpts.items():
                if ckpt.em_uso_fork > 0 or ckpt.invalidado or not ckpt.do_pool:
                    continue
                cid = id(ckpt)
                if cid not in refs_por_id:
                    refs_por_id[cid] = (ckpt, [(st, pos_c)])
                else:
                    refs_por_id[cid][1].append((st, pos_c))
        if not refs_por_id:
            return False
        candidato: tuple[tuple[int, float], CheckpointGDNPLEQwen4, list[tuple[EstadoSlotQwen4, int]]] | None = None
        for ckpt, lista_refs in refs_por_id.values():
            algum_ocupado = 1 if any(st.ocupado for st, _ in lista_refs) else 0
            prioridade = (algum_ocupado, ckpt.criado_em)
            if candidato is None or prioridade < candidato[0]:
                candidato = (prioridade, ckpt, lista_refs)
        assert candidato is not None
        _, ckpt_vit, refs_vit = candidato
        for st_vit, pos_vit in refs_vit:
            if st_vit.ckpts_prefixo.get(pos_vit) is ckpt_vit:
                st_vit.ckpts_prefixo.pop(pos_vit, None)
        ckpt_vit.refcount = 0
        ckpt_vit.invalidado = True
        self._obter_pool_ckpts_gdn().devolver(ckpt_vit, contar_eviction=True)
        return True

    def _min_tokens_tier2_salvar(self) -> int:
        """Retorna o piso mínimo de tokens para salvar snapshot no cache Tier 2 RAM (Ciclo 6C).

        @return Inteiro `>= 1` lido de `MK_TIER2_MIN_TOKENS_SALVAR` ou `LIMIAR_TOKENS_SALVAR_RAM` (`512`) por padrão.
        @llmdoc Permite ajustar o limiar via ambiente preservando compatibilidade integral com os testes existentes.
        """
        bruto = ''
        if bruto:
            try:
                val = int(bruto)
                if val >= 1:
                    return val
            except ValueError:
                pass
        return LIMIAR_TOKENS_SALVAR_RAM

    def _preaquecer_tier2_startup(self) -> None:
        """Reserva slabs `uint8` pinados do Tier-2 e os buffers de staging na GPU, uma vez, na carga.

        @return None
        @llmdoc Depois da carga, só o escalonador ocioso aloca memória fixada (`crescer_no_ocioso`).
        """
        est_0 = self._mapa_estados_gdn_ple(slot_id=0)
        # Os dois buffers nascem aqui: em serviço, um pedido de HBM que não coubesse faria o ROCr mexer nas filas em uso.
        self._staging_estados_tier2_gpu = [
            {
                "estados": {nome: self.torch.empty_like(tensor) for nome, tensor in est_0.items()},
                "h_alvo": self.torch.empty_like(self._buf_h_alvo_por_slot[0]),
                "evento_d2h": None,
            }
            for _ in range(TIER2_STAGING_SLOTS_GPU_PADRAO)
        ]
        bytes_stg = sum(int(v.numel()) * int(v.element_size()) for v in est_0.values())
        self._log(
            f"[engine-q4] Tier-2 staging reserved: {TIER2_STAGING_SLOTS_GPU_PADRAO} buffers of "
            f"{bytes_stg / 1024**2:.1f} MiB outside the KV pool."
        )
        cache_ram = self._cache_ram
        if int(getattr(cache_ram, "_orcamento_bytes", 0)) <= 0:
            return
        self._log(f"[engine-q4] {cache_ram.reservar_na_carga(PerfilRecursosHost.detectar())}")
        self._prealocar_ckpt_prompt_pinned_startup()

    def _novo_uid_geracao_cow(self) -> str:
        """Gera um identificador único de geração CoW para deduplicação exata de páginas físicas compartilhadas no Tier 2.

        @return String única no formato `q4cow_<seq>`.
        @llmdoc Escopo isolado de páginas CoW imutáveis (`[0, pos_cow_compartilhado)`): nunca cruza slots sem
                compartilhamento físico de páginas HBM3.
        """
        seq = int(getattr(self, "_seq_uid_cow", 0)) + 1
        self._seq_uid_cow = seq
        return f"q4cow_{seq}"

    def _alocar_dict_ckpt_prompt_pinned(self, fontes: Mapping[str, Any], *, usar_pinned: bool) -> dict[str, Any] | None:
        """Obtém os buffers CPU de um checkpoint dos estados GDN/PLE.

        @param fontes Mapa `{nome_estado: tensor}` definindo shapes e dtypes dos estados do slot.
        @param usar_pinned Se `True`, usa memória fixada da reserva do Tier-2; `False` só ocorre sem GPU.
        @return Mapa `{nome_estado: tensor_cpu}`, ou `None` quando a reserva não consegue liberar o bastante.
        @llmdoc Nunca aloca memória fixada: isso parava a GPU de 40 a 45 ms por prompt de 16k.
        """
        if usar_pinned:
            return self._cache_ram.emprestar_estados(
                {nome: (tuple(src.shape), src.dtype, src.nelement() * src.element_size()) for nome, src in fontes.items()}
            )
        return {nome: self.torch.empty(tuple(src.shape), dtype=src.dtype, device="cpu") for nome, src in fontes.items()}

    def _prealocar_ckpt_prompt_pinned_startup(self) -> None:
        """Pré-aloca 1 slab pinado contíguo de `ckpt_prompt_estados` por slot no startup, eliminando `hipHostMalloc` em runtime.

        @return None
        @llmdoc Elimina os `~29,7 ms × 7 = 208 ms` de alocação fria `pin_memory=True` na 1ª onda `B=8` CoW.
        """
        t = self.torch
        cuda_mod = getattr(t, "cuda", None)
        if cuda_mod is None or not callable(getattr(cuda_mod, "is_available", None)) or not cuda_mod.is_available():
            return
        try:
            fontes_0 = self._mapa_estados_gdn_ple(slot_id=0)
        except Exception:
            return
        if not fontes_0 or not any(bool(getattr(v, "is_cuda", False)) for v in fontes_0.values()):
            return
        t0 = time.monotonic()
        alocados = 0
        bytes_tot = 0
        with t.inference_mode(False):
            for st in self._slots:
                if st.ckpt_prompt_estados is not None:
                    continue
                try:
                    st.ckpt_prompt_estados = self._alocar_dict_ckpt_prompt_pinned(fontes_0, usar_pinned=True)
                    if st.ckpt_prompt_estados is None:
                        break
                    alocados += 1
                    bytes_tot += sum(int(v.numel()) * int(v.element_size()) for v in st.ckpt_prompt_estados.values())
                except Exception:
                    break
        if alocados > 0:
            self._log(
                f"[engine-q4] Pinned ckpt_prompt buffers preallocated at startup: {alocados}/{len(self._slots)} slots "
                f"({bytes_tot / (1024.0 * 1024.0):.1f} MiB) in {(time.monotonic() - t0) * 1000.0:.1f} ms."
            )

    def _sincronizar_d2h_tier2_seguro(self) -> None:
        """Drena a stream DMA do cache Tier-2 em caminhos de erro/fallback antes de liberar páginas/staging (`77eab502` #3).

        @return None
        @llmdoc Evita race read-after-free de SDMA caso `salvar_slot_assincrono` falhe no meio da fila D2H ou retorne
                sem `evento_copia` após iniciar transferências assíncronas.
        """
        cache = self._cache_ram
        sinc_cache = getattr(cache, "sincronizar_stream_copia", None)
        if callable(sinc_cache):
            try:
                sinc_cache()
                return
            except Exception:
                pass
        cuda_mod = getattr(self.torch, "cuda", None)
        sinc_cuda = getattr(cuda_mod, "synchronize", None)
        is_avail = getattr(cuda_mod, "is_available", None)
        if callable(sinc_cuda) and (not callable(is_avail) or bool(is_avail())):
            try:
                sinc_cuda()
            except Exception:
                pass

    def _estagiar_estados_gpu_para_tier2(
        self,
        estados_salvar: dict[str, Any],
        h_salvar: Any,
    ) -> tuple[dict[str, Any], Any, dict[str, Any] | None]:
        """Copia estados recorrentes CUDA do slot para um buffer de staging HBM3 (~12 µs D2D) antes do D2H (Ciclo 6C).

        @param estados_salvar Mapa `{nome: tensor}` dos estados recorrentes do slot a salvar.
        @param h_salvar Tensor opcional do último estado oculto `h_alvo_ultimo`.
        @return Tupla `(estados_para_d2h, h_para_d2h, descritor_staging_ou_None)`.
        @llmdoc Quando todos os tensores já estão em CPU (`ckpt_prompt_estados`), retorna os objetos originais sem
                cópia. Para tensores CUDA, faz D2D em HBM3 (`5,3 TB/s`) na `current_stream()`, liberando o slot
                para reuso imediato enquanto o D2H GPU->RAM corre 100% assíncrono em `stream_copia`.
        """
        tem_est_cuda = any(bool(getattr(v, "is_cuda", False)) for v in estados_salvar.values())
        tem_h_cuda = h_salvar is not None and bool(getattr(h_salvar, "is_cuda", False))
        if not tem_est_cuda and not tem_h_cuda:
            return estados_salvar, h_salvar, None

        anel = self._staging_estados_tier2_gpu
        stg = next((c for c in anel if c["evento_d2h"] is None or c["evento_d2h"].query()), None)
        if stg is None:
            cursor = int(getattr(self, "_staging_estados_tier2_cursor", 0)) % len(anel)
            self._staging_estados_tier2_cursor = (cursor + 1) % len(anel)
            stg = anel[cursor]
            self.torch.cuda.current_stream().wait_event(stg["evento_d2h"])
        stg["evento_d2h"] = None

        mapa_staged: dict[str, Any] = {}
        for nome_e, src_e in estados_salvar.items():
            if bool(getattr(src_e, "is_cuda", False)):
                mapa_staged[nome_e] = stg["estados"][nome_e].copy_(src_e.detach(), non_blocking=True)
            else:
                mapa_staged[nome_e] = src_e
        h_staged = h_salvar
        if tem_h_cuda:
            h_staged = stg["h_alvo"].view(h_salvar.shape).copy_(h_salvar.detach(), non_blocking=True)
        return mapa_staged, h_staged, stg

    def _copiar_estados_para_ram(self, fontes: Mapping[str, Any], destinos: Mapping[str, Any]) -> Any:
        """Copia os estados de um checkpoint para a RAM sem parar a stream principal.

        @param fontes Mapa `{nome: tensor}` dos estados na GPU (ou já na CPU).
        @param destinos Mapa `{nome: tensor fixado}` do checkpoint, sem cópia pendente.
        @return Evento que marca o fim da cópia.
        @llmdoc A stream principal só copia para o staging na HBM; a transferência PCIe corre na stream de cópia.
        """
        estagio, _h, descritor = self._estagiar_estados_gpu_para_tier2(dict(fontes), None)
        pares = []
        for nome, origem in estagio.items():
            if bool(getattr(origem, "is_cuda", False)):
                pares.append((destinos[nome], origem))
            else:
                destinos[nome].copy_(origem)
        evento = self._cache_ram.copiar_para_ram(pares)
        if descritor is not None:
            descritor["evento_d2h"] = evento
        return evento

    def _salvar_slot_em_ram_se_elegivel(self, estado: EstadoSlotQwen4) -> Any | None:
        """Salva snapshot compacto do slot no Cache Tier 2 na RAM antes de despejá-lo quando elegível.

        @param estado Slot ocioso prestes a ser resetado ou despejado.
        @return Último evento CUDA/ROCm (`evento_copia`) de D2H KV pendente para quarentena assíncrona das
                páginas QSA em `_resetar_estado_slot`, ou `None` quando não há D2H pendente.
        @llmdoc Prefere salvar o checkpoint pré-sufixo (`ckpt_prompt_*`) quando válido em texto puro para maximizar
                cache hits em Tier 2 RAM sob `thinking`/`xhigh`; caso contrário, sincroniza eventual draft MTP pendente,
                faz staging rápido D2D em HBM3 dos estados GDN/PLE e dispara D2H 100% assíncrono em `stream_copia`
                sem `current_stream().wait_event(evento_copia)`, delegando a proteção das páginas QSA à quarentena
                assíncrona do alocador (Ciclo 6C).
        """
        if self._fechado or self._encerrando or not estado.paginas:
            return None
        self._materializar_estado_b1_se_pendente(estado)
        self._garantir_gdn_comitado_slots([estado.slot_id])

        min_toks_ram = self._min_tokens_tier2_salvar()
        tokens_salvar: list[int] | None = None
        estados_salvar: dict[str, Any] | None = None
        h_salvar: Any = None
        pos_puro_salvar = 0
        tag_dedup_salvar = TAG_CAMINHO_DEDUP_PREFILL_QWEN4
        uid_cow_salvar = ""
        pos_cow_salvar = 0

        if (
            len(estado.ckpt_prompt_tokens) >= min_toks_ram
            and estado.ckpt_prompt_estados is not None
            and estado.ckpt_prompt_h_alvo is not None
            and not estado.ckpt_prompt_digest_midia
        ):
            n_pags_ckpt = (len(estado.ckpt_prompt_tokens) + PAGINA_QSA - 1) // PAGINA_QSA
            if 0 < n_pags_ckpt <= len(estado.paginas):
                self._sincronizar_evento_ckpt_prompt(estado)
                tokens_salvar = estado.ckpt_prompt_tokens
                mv_salvar = estado.obter_mv_ckpt_prompt()
                estados_salvar = estado.ckpt_prompt_estados
                h_salvar = estado.ckpt_prompt_h_alvo
                pos_puro_salvar = min(
                    len(tokens_salvar),
                    max(0, int(getattr(estado, "ckpt_prompt_pos_prefill_puro", 0))),
                )
                tag_dedup_salvar = (
                    str(getattr(estado, "ckpt_prompt_tag_prefill_puro", "") or "")
                    or TAG_CAMINHO_DEDUP_PREFILL_QWEN4
                )
                uid_cow_salvar = str(getattr(estado, "ckpt_prompt_uid_geracao_cow", "") or "")
                pos_cow_salvar = min(
                    len(tokens_salvar),
                    max(0, int(getattr(estado, "ckpt_prompt_pos_cow_compartilhado", 0))),
                )

        if tokens_salvar is None:
            if (
                estado.digest_midia
                or estado.h_alvo_ultimo is None
                or len(estado.tokens_em_cache) < min_toks_ram
            ):
                return None
            if estado.draft_pendente_x:
                self._sincronizar_draft_pendente(estado)
            self._sincronizar_ple_ngram_slot(estado)
            tokens_salvar = estado.tokens_em_cache
            mv_salvar = estado.obter_mv_tokens_em_cache()
            estados_salvar = self._mapa_estados_gdn_ple(slot_id=estado.slot_id)
            h_salvar = estado.h_alvo_ultimo
            pos_puro_salvar = min(
                len(tokens_salvar),
                max(0, int(getattr(estado, "pos_prefill_puro", 0))),
            )
            tag_dedup_salvar = (
                str(getattr(estado, "tag_prefill_puro", "") or "")
                or TAG_CAMINHO_DEDUP_PREFILL_QWEN4
            )
            uid_cow_salvar = str(getattr(estado, "uid_geracao_cow", "") or "")
            pos_cow_salvar = min(
                len(tokens_salvar),
                max(0, int(getattr(estado, "pos_cow_compartilhado", 0))),
            )

        n_pags_efetivas = min(
            len(estado.paginas),
            (len(tokens_salvar) + PAGINA_QSA - 1) // PAGINA_QSA,
        )
        if n_pags_efetivas <= 0 or estados_salvar is None:
            return None
        kv_mapa = self._mapa_kv_qsa()
        evento_kv_d2h: Any | None = None
        seq_desp = int(getattr(self, "_seq_despejo_tier2", 0)) + 1
        self._seq_despejo_tier2 = seq_desp
        tag_intra_despejo = f"q4_s{estado.slot_id}_g{int(getattr(estado, 'geracao', 0))}_d{seq_desp}"
        ja_existe_princ = bool(
            isinstance(self._cache_ram, CachePrefixoTier2RAM)
            and len(tokens_salvar) > 0
            and self._cache_ram.tocar_se_existe(
                tokens_salvar,
                pos_prefill_puro_min=pos_puro_salvar,
                tag_caminho_dedup=tag_dedup_salvar if pos_puro_salvar > 0 else "",
                exigir_h_alvo=True,
                mv_tokens=mv_salvar,
            )
        )
        if not ja_existe_princ:
            tem_est_cuda_orig = any(bool(getattr(v, "is_cuda", False)) for v in estados_salvar.values()) or (
                h_salvar is not None and bool(getattr(h_salvar, "is_cuda", False))
            )
            estados_d2h = estados_salvar
            h_d2h = h_salvar
            stg_usado: dict[str, Any] | None = None
            if tem_est_cuda_orig:
                estados_d2h, h_d2h, stg_usado = self._estagiar_estados_gpu_para_tier2(estados_salvar, h_salvar)

            entrada: Any | None = None
            try:
                entrada = self._cache_ram.salvar_slot_assincrono(
                    tokens=tokens_salvar,
                    kv_paginas=kv_mapa,
                    estados_gdn_ple=estados_d2h,
                    h_alvo_ultimo=h_d2h,
                    paginas_usadas=estado.paginas[:n_pags_efetivas],
                    pos_prefill_puro=pos_puro_salvar,
                    tag_caminho_dedup=tag_dedup_salvar,
                    registrar_evento_estados=True,
                    tag_intra_slot=tag_intra_despejo,
                    tag_cow_compartilhado=uid_cow_salvar,
                    pos_cow_compartilhado=pos_cow_salvar,
                )
            except Exception as exc:
                # Exceção no meio do D2H: drena stream DMA antes de liberar staging, preservando laço `ckpts_multi` (`20f21cb1` #2).
                self._sincronizar_d2h_tier2_seguro()
                if stg_usado is not None:
                    stg_usado["evento_d2h"] = None
                self._log(f"[engine-q4] Warning: failed to save slot {estado.slot_id} to Tier 2 RAM: {exc}")
                entrada = None

            if entrada is not None:
                if estados_salvar is estado.ckpt_prompt_estados:
                    # Os buffers passaram a ser da entrada na RAM: a vaga não escreve mais neles.
                    estado.ckpt_prompt_estados = None
                ev_copia = getattr(entrada, "evento_copia", None)
                ev_est = getattr(entrada, "evento_estados_copia", None)
                if stg_usado is not None:
                    ev_stg = ev_est if ev_est is not None else ev_copia
                    if ev_stg is not None:
                        stg_usado["evento_d2h"] = ev_stg
                    else:
                        self._sincronizar_d2h_tier2_seguro()
                        stg_usado["evento_d2h"] = None
                if ev_copia is not None:
                    evento_kv_d2h = ev_copia
                else:
                    self._sincronizar_d2h_tier2_seguro()
            else:
                self._sincronizar_d2h_tier2_seguro()
                if stg_usado is not None:
                    stg_usado["evento_d2h"] = None

        # Persiste também fronteiras periódicas `4k/8k/12k/16k` em texto puro (em ordem decrescente):
        # todos os blocos KV cheios atingem 100% de dedup (global, CoW ou intra-slot), elevando hits sem D2H extra.
        # Sob decode ativo ou rajada multi-vaga (`_lote_previsto_prefill > 1`), preserva latência de admissão
        # persistindo apenas a entrada principal e pulando a gravação secundária dos sub-checkpoints.
        em_rajada_ou_decode = (
            bool(getattr(self, "_decode_ativo_durante_admissao", False))
            or int(getattr(self, "_lote_previsto_prefill", 0)) > 1
        )
        ckpts_multi = getattr(estado, "ckpts_prefixo", None)
        if ckpts_multi and not em_rajada_ou_decode and isinstance(self._cache_ram, CachePrefixoTier2RAM):
            tam_principal = len(tokens_salvar)
            for pos_c, ckpt in sorted(ckpts_multi.items(), key=lambda par: par[0], reverse=True):
                if (
                    ckpt.invalidado
                    or ckpt.digest_midia
                    or pos_c < min_toks_ram
                    or pos_c >= tam_principal
                    or not ckpt.estados_cpu
                    or (ckpt.h_alvo is None or estado.draft_pos_sinc < pos_c)
                ):
                    continue
                n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                if n_pags_c <= 0 or n_pags_c > len(estado.paginas):
                    continue
                try:
                    # Alinha a tag de dedup KV com a entrada principal quando `pos_puro_salvar > 0`
                    # (ex.: `4k..16k` capturados como `c4096` antes do 1º chunk `16k` passam a compartilhar
                    # 100% os blocos KV já gravados sob `c4096_c16384`, evitando duplicação de 480 MiB).
                    if pos_puro_salvar > 0:
                        pos_puro_c = min(len(ckpt.tokens), pos_puro_salvar)
                        tag_puro_c = tag_dedup_salvar or TAG_CAMINHO_DEDUP_PREFILL_QWEN4
                    elif tag_intra_despejo:
                        pos_puro_c = 0
                        tag_puro_c = TAG_CAMINHO_DEDUP_PREFILL_QWEN4
                    else:
                        pos_puro_c = min(len(ckpt.tokens), max(0, int(getattr(ckpt, "pos_prefill_puro", 0))))
                        tag_puro_c = str(getattr(ckpt, "tag_prefill_puro", "") or tag_dedup_salvar)
                    if len(ckpt.tokens) > 0 and self._cache_ram.tocar_se_existe(
                        ckpt.tokens,
                        pos_prefill_puro_min=pos_puro_c,
                        tag_caminho_dedup=tag_puro_c if pos_puro_c > 0 else "",
                        exigir_h_alvo=True,
                        mv_tokens=ckpt.obter_mv_tokens(),
                    ):
                        continue
                    if ckpt.evento_copia is not None:
                        ckpt.evento_copia.synchronize()
                        ckpt.evento_copia = None
                    ent_c = self._cache_ram.salvar_slot_assincrono(
                        tokens=ckpt.tokens,
                        kv_paginas=kv_mapa,
                        estados_gdn_ple=ckpt.estados_cpu,
                        h_alvo_ultimo=ckpt.h_alvo,
                        paginas_usadas=estado.paginas[:n_pags_c],
                        pos_prefill_puro=pos_puro_c,
                        tag_caminho_dedup=tag_puro_c,
                        tag_intra_slot=tag_intra_despejo,
                        tag_cow_compartilhado=uid_cow_salvar,
                        pos_cow_compartilhado=min(pos_c, pos_cow_salvar),
                    )
                    if ent_c is not None:
                        self._obter_pool_ckpts_gdn().ceder(ckpt)
                    if ent_c is not None and getattr(ent_c, "evento_copia", None) is not None:
                        evento_kv_d2h = ent_c.evento_copia
                    else:
                        self._sincronizar_d2h_tier2_seguro()
                except Exception as exc_c:
                    self._sincronizar_d2h_tier2_seguro()
                    self._log(
                        f"[engine-q4] Warning: failed to save multi-ckpt {pos_c} of slot {estado.slot_id} to Tier 2 RAM: {exc_c}"
                    )
        return evento_kv_d2h

    def _restaurar_slot_de_ram(self, estado: EstadoSlotQwen4, entrada_ram: EntradaPrefixoRAM) -> bool:
        """Restaura um snapshot de prefixo do Cache Tier 2 na RAM para o slot GPU `estado`.

        @param estado Slot reservado sob `_trava_gpu`.
        @param entrada_ram Entrada retornada por `self._cache_ram.buscar_melhor_prefixo`.
        @return `True` se a restauração concluiu; `False` se `entrada_ram` foi expulsa antes da cópia (tratar como miss, A22).
        @llmdoc Salva o conteúdo anterior de `estado` em RAM (se elegível), aloca páginas físicas necessárias,
                restaura páginas QSA + estados GDN/PLE via DMA e reconstrói o índice Lookup do slot; em caso de
                `LookupError` (entrada expulsa do Tier 2), reseta o slot sem salvar e sinaliza miss limpo.
        """
        self._resetar_estado_slot(estado, salvar_em_ram=True)
        toks_alvo = max(len(entrada_ram.tokens), entrada_ram.num_paginas * PAGINA_QSA)
        self._alocador_qsa.garantir_paginas(estado, toks_alvo, self._slots, self._resetar_estado_slot)
        try:
            info_rest = self._cache_ram.restaurar_slot_gpu(
                entrada_ram,
                kv_destino=self._mapa_kv_qsa(),
                estados_gdn_ple_destino=self._mapa_estados_gdn_ple(),
                paginas_destino=estado.paginas[: entrada_ram.num_paginas],
                slot_id=estado.slot_id,
                sincronizar=True,
            )
        except LookupError:
            self._resetar_estado_slot(estado, salvar_em_ram=False)
            return False
        estado.h_alvo_ultimo = info_rest["h_alvo_ultimo"]
        if estado.h_alvo_ultimo is None:
            self._resetar_estado_slot(estado, salvar_em_ram=False)
            return False
        estado.definir_tokens_em_cache(entrada_ram.tokens)
        estado.pos_prefill_puro = min(
            len(estado.tokens_em_cache),
            max(0, int(getattr(entrada_ram, "pos_prefill_puro", 0))),
        )
        estado.tag_prefill_puro = str(getattr(entrada_ram, "tag_caminho_dedup", "") or "")
        estado.uid_geracao_cow = self._novo_uid_geracao_cow()
        estado.pos_cow_compartilhado = len(estado.tokens_em_cache)
        estado.draft_pendente_x.clear()
        estado.draft_pendente_ids.clear()
        estado.draft_pos_sinc = len(estado.tokens_em_cache)
        self._invalidar_dflash2_slot(estado)
        estado.digest_midia = b""
        estado.mrope_delta = 0
        estado.bt_versao += 1
        estado.bt_versao_prefixo += 1
        self._invalidar_cache_paginas_hg()
        self._lookup_adicionar(estado, estado.tokens_em_cache)
        self._zerar_gdn_replay_slots([estado.slot_id])
        self._total_tier2_restores += 1
        return True

    def _resetar_estado_slot(self, estado: EstadoSlotQwen4, *, salvar_em_ram: bool = True) -> None:
        """Salva snapshot opcional em RAM Tier 2, zera estados GDN/PLE, libera páginas QSA e limpa Lookup do slot.

        @param estado Instância `EstadoSlotQwen4` a limpar.
        @param salvar_em_ram Se True (padrão em eviction/reuso), salva em Tier 2 RAM quando `>= 512` tokens;
                             passar `False` em erro, inicialização ou `fechar()`.
        @return None
        @llmdoc Incrementa `estado.geracao` (invalidando qualquer Fork H2H pendente contra este slot), devolve
                todos os multi-checkpoints ao pool pinado e preserva integralmente os demais slots em cache LRU.
        """
        evento_kv_d2h: Any | None = None
        if salvar_em_ram:
            evento_kv_d2h = self._salvar_slot_em_ram_se_elegivel(estado)
        # Descarta incondicionalmente eventual pendência do Mega-Grafo para este slot mesmo se
        # `_salvar_slot_em_ram_se_elegivel` retornou cedo (ex.: `_encerrando`, `_fechado` ou `not estado.paginas`).
        self._materializar_estado_b1_se_pendente(estado, descartar=True)
        estado.geracao += 1
        self._liberar_plano_fork_pendente(estado)
        self._liberar_ckpts_multi_slot(estado)
        s = estado.slot_id
        for c in CAMADAS_GDN_QWEN4:
            p = f"model.layers.{c}.linear_attn"
            self.estados_gpu[f"{p}.estado_S"][s].zero_()
            self.estados_gpu[f"{p}.conv_state"][s].zero_()
        self._zerar_gdn_replay_slots([s])
        self.estados_gpu["model.layers.1.ple.ple_ngram_state"][s].fill_(EOS_PLE)
        self.estados_gpu["model.layers.1.ple.ple_conv_state"][s].zero_()
        for p_qsa in self._prefixos_qsa:
            t_raw = self.estados_gpu.get(f"{p_qsa}.raw_key_cache")
            if t_raw is not None:
                t_raw[s].zero_()
        if evento_kv_d2h is not None and hasattr(self._alocador_qsa, "liberar_paginas_slot_com_evento"):
            self._alocador_qsa.liberar_paginas_slot_com_evento(estado, evento_kv_d2h)
        else:
            if evento_kv_d2h is not None:
                cuda_mod = getattr(self.torch, "cuda", None)
                if cuda_mod is not None and callable(getattr(cuda_mod, "current_stream", None)):
                    cuda_mod.current_stream().wait_event(evento_kv_d2h)
            self._alocador_qsa.liberar_paginas_slot(estado)
        self._invalidar_cache_paginas_hg()
        estado.definir_tokens_em_cache(())
        estado.pos_prefill_puro = 0
        estado.tag_prefill_puro = ""
        estado.uid_geracao_cow = ""
        estado.pos_cow_compartilhado = 0
        estado.draft_pendente_x.clear()
        estado.draft_pendente_ids.clear()
        estado.draft_pos_sinc = 0
        estado.digest_midia = b""
        estado.mrope_delta = 0
        estado.h_alvo_ultimo = None
        self._sincronizar_evento_ckpt_prompt(estado)
        estado.definir_ckpt_prompt_tokens(())
        if self._fechado or self._encerrando or getattr(estado, "ckpt_prompt_em_uso_fork", 0) > 0:
            estado.ckpt_prompt_estados = None
        estado.ckpt_prompt_h_alvo = None
        estado.ckpt_prompt_digest_midia = b""
        estado.ckpt_prompt_mrope_delta = 0
        estado.ckpt_prompt_pos_prefill_puro = 0
        estado.ckpt_prompt_tag_prefill_puro = ""
        estado.ckpt_prompt_uid_geracao_cow = ""
        estado.ckpt_prompt_pos_cow_compartilhado = 0
        estado.usar_ckpt_prompt_pendente = False
        estado.ckpt_pos_pendente = None
        self._invalidar_dflash2_slot(estado, reiniciar_histerese=True)
        if estado.lookup_handle:
            self._lib_lookup.mk_lookup_limpar(estado.lookup_handle)

    def _novo_uid_conversa_lookup(self) -> str:
        """Gera um identificador monotonicamente único por requisição para isolamento de sentinelas (A10).

        @return String única no formato `q4_<seq>`.
        @llmdoc Usa `_cond_escalonador` (ou `_cond_slots` em fallback) para evitar contenção com `_trava_gpu`.
        """
        trava = getattr(self, "_cond_escalonador", None) or self._cond_slots
        with trava:
            self._seq_conversa_lookup += 1
            return f"q4_{self._seq_conversa_lookup}"

    def _acumular_lookup_compartilhado_req(
        self,
        buf_estado: list[int],
        sobreposicao_box: list[int],
        tokens: list[int],
        *,
        forcar_flush: bool = False,
    ) -> None:
        """Acumula tokens gerados de uma requisição e envia blocos contíguos (`>= 32`) ao índice compartilhado (A9/A10).

        @param buf_estado Lista mutável por requisição com a cauda de sobreposição + tokens novos.
        @param sobreposicao_box Lista de 1 inteiro contendo a quantidade de tokens de sobreposição já presentes em `buf_estado`.
        @param tokens Novos tokens comprometidos neste passo (ou lista vazia no flush final).
        @param forcar_flush Se `True`, descarrega o resíduo ao encerrar a requisição.
        @return None
        @llmdoc Evita que requisições concorrentes em slots distintos intercalem 1..8 tokens separando-os por
                sentinela a cada passo: envia blocos contíguos `>= 32` com `id_origem=None` preservando sobreposição
                de `LOOKUP_MAX_NGRAM - 1` tokens.
        """
        if self._lookup_compartilhado is None or self._fechado or self._encerrando:
            buf_estado.clear()
            sobreposicao_box[0] = 0
            return
        if tokens:
            buf_estado.extend(int(tk) for tk in tokens)
        bloco_min = 32
        sobreposicao = max(0, LOOKUP_MAX_NGRAM - 1)
        novos_acum = len(buf_estado) - sobreposicao_box[0]
        if novos_acum <= 0:
            return
        if not forcar_flush and len(buf_estado) < bloco_min:
            return
        if forcar_flush and len(buf_estado) < LOOKUP_MIN_NGRAM:
            buf_estado.clear()
            sobreposicao_box[0] = 0
            return
        bloco_enviar = list(buf_estado)
        if forcar_flush:
            buf_estado.clear()
            sobreposicao_box[0] = 0
        else:
            cauda = bloco_enviar[-sobreposicao:] if sobreposicao > 0 else []
            buf_estado[:] = cauda
            sobreposicao_box[0] = len(cauda)
        self._registrar_lookup_compartilhado(bloco_enviar, id_origem=None)

    def _registrar_lookup_compartilhado(self, tokens: list[int], *, id_origem: str | int | None = None) -> None:
        """Alimenta assincronamente o índice de Lookup Compartilhado Multi-Conversa em segundo plano.

        @param tokens Lista de IDs recém-comprometidos.
        @param id_origem Identificador da conversa/slot para manter passos consecutivos contíguos sem quebrar
               n-grams >= 5, inserindo sentinela `-1` apenas na troca de conversa (A9/A10).
        @return None
        @llmdoc Nunca bloqueia o loop GPU; ignora com segurança quando desabilitado ou durante encerramento.
        """
        if self._lookup_compartilhado is None or not tokens or self._fechado or self._encerrando:
            return
        try:
            self._lookup_compartilhado.registrar_assincrono(tokens, id_origem=id_origem)
        except RuntimeError:
            pass

    def _lookup_adicionar(self, estado: EstadoSlotQwen4, tokens: list[int]) -> None:
        """Anexa tokens comprometidos ao índice O(1) de Prompt/Suffix Lookup do slot.

        @param estado Slot ativo.
        @param tokens Lista de IDs recém-comprometidos.
        @return None
        @llmdoc Mantém o índice C++ sincronizado com `estado.tokens_em_cache`.
        """
        if not estado.lookup_handle or not tokens:
            return
        n_toks = len(tokens)
        if n_toks <= 8:
            buf_c = getattr(self, "_c_lookup_add_buf", None)
            if buf_c is None:
                buf_c = (ctypes.c_int32 * 8)()
                self._c_lookup_add_buf = buf_c
            for i_tk in range(n_toks):
                buf_c[i_tk] = int(tokens[i_tk])
            self._lib_lookup.mk_lookup_adicionar_lote(estado.lookup_handle, buf_c, n_toks)
            return
        arr = None
        if tokens is estado.tokens_em_cache:
            mv_cache = estado.obter_mv_tokens_em_cache()
            if len(mv_cache) == n_toks:
                arr = np.frombuffer(mv_cache, dtype=np.int32)
        if arr is None:
            arr = np.asarray(tokens, dtype=np.int32)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        self._lib_lookup.mk_lookup_adicionar_lote(estado.lookup_handle, ptr, int(arr.size))

    def _sincronizar_lookup_prefixo_slot(
        self,
        estado: EstadoSlotQwen4,
        tokens: list[int],
        *,
        slot_src: EstadoSlotQwen4 | None = None,
    ) -> None:
        """Sincroniza o índice C++ `IndiceLookupSufixo` do slot com `tokens` via truncamento `O(removidos)` ou clone `memcpy`.

        @param estado Slot destino cujo `lookup_handle` deve refletir exatamente `tokens`.
        @param tokens Sequência completa de tokens em cache restaurada/clonada no slot.
        @param slot_src Slot origem opcional em Fork H2H CoW para clonagem vetorial rápida quando `estado` estava vazio.
        @return None
        @llmdoc Elimina a re-indexação escalar `O(L)` (`~28 ms` por vaga em `130k` tokens sob `_trava_gpu`) em rollbacks
                `ckpt_prompt`/`ckpt_multi` (`mk_lookup_truncar_se_prefixo`, `~15 µs`) e em Fork H2H CoW
                (`mk_lookup_clonar_ate`, `~120 µs`), validando `100%` dos tokens por `memcmp` em C (`0-ULP`).
        """
        lib_lk = self._lib_lookup
        if not estado.lookup_handle:
            return
        n_toks = len(tokens)
        if n_toks == 0:
            lib_lk.mk_lookup_limpar(estado.lookup_handle)
            return
        arr = None
        if tokens is estado.tokens_em_cache:
            mv_cache = estado.obter_mv_tokens_em_cache()
            if len(mv_cache) == n_toks:
                arr = np.frombuffer(mv_cache, dtype=np.int32)
        if arr is None:
            arr = np.asarray(tokens, dtype=np.int32)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        n_c = int(arr.size)
        fn_trunc = lib_lk.mk_lookup_truncar_se_prefixo
        if int(fn_trunc(estado.lookup_handle, ptr, n_c)) == 1:
            return
        if (
            slot_src is not None
            and slot_src is not estado
            and getattr(slot_src, "lookup_handle", None)
        ):
            fn_clon = lib_lk.mk_lookup_clonar_ate
            if int(fn_clon(slot_src.lookup_handle, estado.lookup_handle, ptr, n_c)) == 1:
                return
        lib_lk.mk_lookup_limpar(estado.lookup_handle)
        lib_lk.mk_lookup_adicionar_lote(estado.lookup_handle, ptr, n_c)

    def _fork_destino_dispensa_salvar_ram_q4(
        self,
        estado_dst: EstadoSlotQwen4,
        plano: _PlanoForkH2HQwen4,
    ) -> bool:
        """Verifica se `estado_dst` já compartilha `[0, plano.pos_tokens)` com cauda descartada `< _min_tokens_tier2_salvar()`.

        @param estado_dst Slot livre prestes a receber `plano` via Fork H2H.
        @param plano Descritor do Fork H2H (`pos_tokens`, `ckpt`, `digest_midia`).
        @return `True` somente quando `estado_dst` começa pelo mesmo prefixo `[0, plano.pos_tokens)` e perderá menos de
                `_min_tokens_tier2_salvar()` tokens exclusivos na cauda (dispensando despejo redundante no Tier 2 RAM).
        @llmdoc Evita despejar `300+ MiB` de páginas KV de cauda não-canônica por vaga em rajadas CoW multi-turno
                onde `plano.pos_tokens` permanece vivo em HBM3, preservando 100% do despejo Tier 2 para conversas
                distintas ou sufixos longos (`>= _min_tokens_tier2_salvar()`).
        """
        pos_f = int(plano.pos_tokens)
        if pos_f <= 0 or not estado_dst.paginas:
            return False
        if estado_dst.digest_midia != plano.digest_midia:
            return False
        dig_cp_dst = getattr(estado_dst, "ckpt_prompt_digest_midia", b"")
        if estado_dst.ckpt_prompt_tokens and dig_cp_dst != plano.digest_midia:
            return False
        n_cache_dst = len(estado_dst.tokens_em_cache)
        n_cp_dst = len(estado_dst.ckpt_prompt_tokens)
        if n_cache_dst < pos_f:
            return False
        if n_cp_dst > 0 and n_cp_dst < pos_f:
            return False
        min_ram = int(self._min_tokens_tier2_salvar())
        if max(n_cache_dst, n_cp_dst) - pos_f >= min_ram:
            return False
        try:
            mv_ref = plano.ckpt.obter_mv_tokens()
            if len(mv_ref) < pos_f:
                return False
            mv_ref_p = mv_ref[:pos_f]
            if estado_dst.obter_mv_tokens_em_cache()[:pos_f] != mv_ref_p:
                return False
            if n_cp_dst > 0 and estado_dst.obter_mv_ckpt_prompt()[:pos_f] != mv_ref_p:
                return False
        except Exception:
            return False
        return True

    def _consultar_lookup_com_sufixo(
        self,
        estado: EstadoSlotQwen4,
        tok_atual: int,
        sufixo_cache: Sequence[int] = (),
    ) -> list[int] | None:
        """Consulta o índice O(1) do slot e o compartilhado lendo a cauda de `tokens_em_cache` + `sufixo_cache` sem copiar a lista inteira.

        @param estado Slot ativo cujo histórico (mais `sufixo_cache`) precede `tok_atual`.
        @param tok_atual Token âncora atual.
        @param sufixo_cache Tokens recém-comprometidos ainda não anexados a `estado.tokens_em_cache` (vazio no caso padrão).
        @return Lista `[d1, d2, d3]` em caso de acerto forte (`>= 5` tokens), ou `None`.
        """
        melhor_props: list[int] | None = None
        melhor_ng = 0
        n_suf = len(sufixo_cache)
        n_cache_eff = len(estado.tokens_em_cache) + n_suf
        lib_lk = self._lib_lookup
        if (
            estado.lookup_handle
            and n_cache_eff >= LOOKUP_MIN_NGRAM
        ):
            estado.c_lookup_tam.value = 0
            n_prop = int(
                lib_lk.mk_lookup_consultar(
                    estado.lookup_handle,
                    int(tok_atual),
                    PASSOS_DRAFT_MTP,
                    LOOKUP_MIN_NGRAM,
                    LOOKUP_MAX_NGRAM,
                    VOCAB_QWEN4,
                    estado.c_lookup_props,
                    ctypes.byref(estado.c_lookup_tam),
                )
            )
            ng = int(estado.c_lookup_tam.value)
            if n_prop == PASSOS_DRAFT_MTP and ng >= LOOKUP_MIN_NGRAM:
                melhor_props = [int(estado.c_lookup_props[i]) for i in range(PASSOS_DRAFT_MTP)]
                melhor_ng = ng

        lk_comp = getattr(self, "_lookup_compartilhado", None)
        if lk_comp is not None and n_cache_eff >= LOOKUP_MIN_NGRAM - 1:
            jan = LOOKUP_MAX_NGRAM - 1
            if n_suf == 0:
                ctx_lk = estado.tokens_em_cache[-jan:]
            elif n_suf >= jan:
                ctx_lk = list(sufixo_cache[-jan:])
            else:
                falta = jan - n_suf
                cache_toks = estado.tokens_em_cache
                ctx_lk = (cache_toks[-falta:] + list(sufixo_cache)) if cache_toks else list(sufixo_cache)
            props_c, ng_c = lk_comp.consultar_k(
                int(tok_atual),
                max_k=PASSOS_DRAFT_MTP,
                min_ngram=LOOKUP_MIN_NGRAM,
                max_ngram=LOOKUP_MAX_NGRAM,
                contexto=ctx_lk,
                vocab=VOCAB_QWEN4,
            )
            if len(props_c) == PASSOS_DRAFT_MTP and ng_c >= LOOKUP_MIN_NGRAM and ng_c > melhor_ng:
                melhor_props = [int(x) for x in props_c]

        if melhor_props is not None:
            self._total_lookup_hits = int(getattr(self, "_total_lookup_hits", 0)) + 1
            return melhor_props
        return None

    def _consultar_lookup(self, estado: EstadoSlotQwen4, tok_atual: int) -> list[int] | None:
        """Consulta o índice O(1) do slot e o compartilhado buscando 3 rascunhos determinísticos (`ngram >= 5`).

        @param estado Slot ativo cujo histórico precede `tok_atual`.
        @param tok_atual Token âncora atual.
        @return Lista `[d1, d2, d3]` em caso de acerto forte (`>= 5` tokens), ou `None`.
        @llmdoc Em caso de acerto, dispensa as 2 passadas extras M=1 do draft MTP elevando a vazão.
        """
        return self._consultar_lookup_com_sufixo(estado, tok_atual)

    def _consultar_lookup_t8(
        self,
        estado: EstadoSlotQwen4,
        tok_atual: int,
        *,
        sufixo_cache: Sequence[int] = (),
    ) -> list[int] | None:
        """Consulta índice do slot + `IndiceLookupCompartilhadoCPU` buscando `5..7` rascunhos para verify `T=8`.

        @param estado Slot ativo cujo histórico precede `tok_atual`.
        @param tok_atual Token âncora atual.
        @param sufixo_cache Tokens recém-comprometidos ainda não anexados a `estado.tokens_em_cache`.
        @return Lista com `5..7` propostas válidas em caso de acerto forte (`ngram >= 5`), ou `None`.
        @llmdoc Permite verify linear `T = 5..8` com `0 ms` de draft GPU.
        """
        melhor_props: list[int] = []
        melhor_chave: tuple[int, int] = (0, 0)
        lib_lk = self._lib_lookup
        n_suf = len(sufixo_cache)
        n_cache_eff = len(estado.tokens_em_cache) + n_suf

        if (
            estado.lookup_handle
            and n_cache_eff >= LOOKUP_MIN_NGRAM
        ):
            estado.c_lookup_tam.value = 0
            n_prop = int(
                lib_lk.mk_lookup_consultar(
                    estado.lookup_handle,
                    int(tok_atual),
                    LOOKUP_K_MAX_T8,
                    LOOKUP_MIN_NGRAM,
                    LOOKUP_MAX_NGRAM,
                    VOCAB_QWEN4,
                    estado.c_lookup_props,
                    ctypes.byref(estado.c_lookup_tam),
                )
            )
            ng_slot = int(estado.c_lookup_tam.value)
            if n_prop >= LOOKUP_MIN_PROPS_T8 and ng_slot >= LOOKUP_MIN_NGRAM:
                melhor_props = [int(estado.c_lookup_props[i]) for i in range(min(n_prop, LOOKUP_K_MAX_T8))]
                melhor_chave = (ng_slot, len(melhor_props))

        lk_comp = getattr(self, "_lookup_compartilhado", None)
        if lk_comp is not None and n_cache_eff >= LOOKUP_MIN_NGRAM - 1:
            jan = LOOKUP_MAX_NGRAM - 1
            if n_suf == 0:
                ctx_lk = estado.tokens_em_cache[-jan:]
            elif n_suf >= jan:
                ctx_lk = list(sufixo_cache[-jan:])
            else:
                falta = jan - n_suf
                cache_toks = estado.tokens_em_cache
                ctx_lk = (cache_toks[-falta:] + list(sufixo_cache)) if cache_toks else list(sufixo_cache)
            props_comp, ng_comp = lk_comp.consultar_k(
                int(tok_atual),
                max_k=LOOKUP_K_MAX_T8,
                min_ngram=LOOKUP_MIN_NGRAM,
                max_ngram=LOOKUP_MAX_NGRAM,
                contexto=ctx_lk,
                vocab=VOCAB_QWEN4,
            )
            if len(props_comp) >= LOOKUP_MIN_PROPS_T8 and ng_comp >= LOOKUP_MIN_NGRAM:
                chave_comp = (ng_comp, len(props_comp))
                if chave_comp > melhor_chave:
                    melhor_props = [int(x) for x in props_comp[:LOOKUP_K_MAX_T8]]
                    melhor_chave = chave_comp

        if len(melhor_props) >= LOOKUP_MIN_PROPS_T8:
            self._total_lookup_hits += 1
            return melhor_props
        return None

    def _consultar_lookup_unificado_b1(
        self,
        estado: EstadoSlotQwen4,
        tok_atual: int,
        sufixo_cache: Sequence[int] = (),
        *,
        incluir_t8: bool = True,
    ) -> tuple[list[int] | None, list[int] | None]:
        """Consulta slot + índice compartilhado em 1 única passagem resolvendo k=3 e `T=8` simultaneamente.

        @param estado Slot ativo cujo histórico (mais `sufixo_cache`) precede `tok_atual`.
        @param tok_atual Token âncora atual.
        @param sufixo_cache Tokens recém-comprometidos ainda não anexados a `estado.tokens_em_cache`.
        @param incluir_t8 Quando `True`, pede `max_k = LOOKUP_K_MAX_T8` (`7`) para detectar hit `T=8` (`5..7`)
               e `k=3` na mesma consulta; quando `False`, pede apenas `max_k = PASSOS_DRAFT_MTP` (`3`).
               em `IndiceLookupCompartilhadoCPU.consultar_k` (pode variar a escolha entre `L=4`/`L=8` sob contenção).
        @return Tupla `(drafts_k3_ou_None, props_t8_ou_None)`.
        @llmdoc Quando `incluir_t8=True`, a busca com `max_k=7` ordena candidatos por `(ngram_match desc,
                min(len_cont, 7) desc, pos_match desc)`, priorizando continuações mais longas até 7 tokens antes do
                desempate por recência — em empate de `ngram_match` entre um casamento recente de 3 tokens e um antigo
                de 4+ tokens, os `k=3` derivados saem do casamento com continuação mais longa (diferente da consulta
                legada separada com `max_k=3`).
        """
        k_alvo = LOOKUP_K_MAX_T8 if incluir_t8 else PASSOS_DRAFT_MTP
        melhor_k3: list[int] | None = None
        melhor_ng_k3 = 0
        melhor_t8: list[int] | None = None
        melhor_chave_t8: tuple[int, int] = (0, 0)

        n_suf = len(sufixo_cache)
        cache_toks = estado.tokens_em_cache
        n_cache_eff = len(cache_toks) + n_suf
        lib_lk = self._lib_lookup
        if estado.lookup_handle and n_cache_eff >= LOOKUP_MIN_NGRAM:
            estado.c_lookup_tam.value = 0
            n_prop = int(
                lib_lk.mk_lookup_consultar(
                    estado.lookup_handle,
                    int(tok_atual),
                    k_alvo,
                    LOOKUP_MIN_NGRAM,
                    LOOKUP_MAX_NGRAM,
                    VOCAB_QWEN4,
                    estado.c_lookup_props,
                    ctypes.byref(estado.c_lookup_tam),
                )
            )
            ng_slot = int(estado.c_lookup_tam.value)
            if ng_slot >= LOOKUP_MIN_NGRAM:
                if n_prop >= PASSOS_DRAFT_MTP:
                    melhor_k3 = [int(estado.c_lookup_props[i]) for i in range(PASSOS_DRAFT_MTP)]
                    melhor_ng_k3 = ng_slot
                if incluir_t8 and n_prop >= LOOKUP_MIN_PROPS_T8:
                    qtd_t8 = min(n_prop, LOOKUP_K_MAX_T8)
                    melhor_t8 = [int(estado.c_lookup_props[i]) for i in range(qtd_t8)]
                    melhor_chave_t8 = (ng_slot, qtd_t8)

        lk_comp = getattr(self, "_lookup_compartilhado", None)
        if lk_comp is not None and n_cache_eff >= LOOKUP_MIN_NGRAM - 1:
            jan = LOOKUP_MAX_NGRAM - 1
            if n_suf == 0:
                ctx_lk = cache_toks[-jan:]
            elif n_suf >= jan:
                ctx_lk = list(sufixo_cache[-jan:])
            else:
                falta = jan - n_suf
                ctx_lk = (cache_toks[-falta:] + list(sufixo_cache)) if cache_toks else list(sufixo_cache)
            props_c, ng_c = lk_comp.consultar_k(
                int(tok_atual),
                max_k=k_alvo,
                min_ngram=LOOKUP_MIN_NGRAM,
                max_ngram=LOOKUP_MAX_NGRAM,
                contexto=ctx_lk,
                vocab=VOCAB_QWEN4,
            )
            if ng_c >= LOOKUP_MIN_NGRAM:
                n_pc = len(props_c)
                if n_pc >= PASSOS_DRAFT_MTP and ng_c > melhor_ng_k3:
                    melhor_k3 = [int(props_c[i]) for i in range(PASSOS_DRAFT_MTP)]
                    melhor_ng_k3 = ng_c
                if incluir_t8 and n_pc >= LOOKUP_MIN_PROPS_T8:
                    qtd_c = min(n_pc, LOOKUP_K_MAX_T8)
                    chave_c = (ng_c, qtd_c)
                    if chave_c > melhor_chave_t8:
                        melhor_t8 = [int(props_c[i]) for i in range(qtd_c)]
                        melhor_chave_t8 = chave_c

        if melhor_k3 is not None or melhor_t8 is not None:
            self._total_lookup_hits = int(getattr(self, "_total_lookup_hits", 0)) + 1
        return melhor_k3, melhor_t8

    def _calcular_pos_ckpt_prompt(
        self,
        prompt_ids: list[int],
        inicio_pos: int,
        resetar_sempre: bool,
        digest_midia: bytes = b"",
        faixas_midias: tuple[tuple[int, int, bytes], ...] = (),
    ) -> int | None:
        """Calcula a posição de corte pré-sufixo (`ckpt_prompt`) alinhada globalmente a blocos WY (`64`).

        @param prompt_ids Lista completa de tokens do prompt de entrada.
        @param inicio_pos Quantidade de tokens já reaproveitados do cache.
        @param resetar_sempre Se `True`, desabilita a captura de checkpoint pré-sufixo.
        @param digest_midia Digest BLAKE2b de 16 bytes das mídias (`b""` em texto puro).
        @param faixas_midias Tupla ordenada de `(pos_inicio, pos_fim_exclusivo, reg_blake2b)` das mídias.
        @return Posição `pos_ckpt_alvo` em `(inicio_pos, n_entrada - 24]` satisfazendo
                `pos_ckpt_alvo % CHUNK_GDN_WY == 0` (e portanto `pos_ckpt_alvo % PAGINA_QSA == 0`)
                fora de qualquer faixa de mídia, ou `None`.
        @llmdoc Alinha `cand_ckpt` à grade absoluta de `CHUNK_GDN_WY` (`64`, múltiplo de `PAGINA_QSA`),
                independentemente de `inicio_pos % PAGINA_QSA`, evitando que turnos incrementais após
                decode deixem `ckpt_prompt` congelado. Quando `faixas_midias` é fornecida, usa
                `digest_midias_ate` para recuar em múltiplos de `64` se `cand_ckpt` cair dentro de uma
                imagem tardia, mantendo fallback por `ultimo_tok_vis` quando só `digest_midia` existe.
        """
        n_entrada = len(prompt_ids)
        if (
            resetar_sempre
            or inicio_pos < 0
            or n_entrada < LIMIAR_TOKENS_SALVAR_RAM + 32
            or (n_entrada - 24) <= inicio_pos
            or not getattr(self, "estados_gpu", None)
        ):
            return None
        cand_ckpt = ((n_entrada - 24) // CHUNK_GDN_WY) * CHUNK_GDN_WY
        if faixas_midias:
            while cand_ckpt > inicio_pos and cand_ckpt >= LIMIAR_TOKENS_SALVAR_RAM:
                if digest_midias_ate(faixas_midias, cand_ckpt, digest_midia) is not None:
                    return cand_ckpt
                cand_ckpt -= CHUNK_GDN_WY
            return None
        ultimo_tok_vis = -1
        cfg_v = getattr(self, "_cfg_visao", None)
        if digest_midia and cfg_v is not None:
            ids_vis = (cfg_v.image_token_id, cfg_v.video_token_id)
            for idx_v in range(n_entrada - 1, -1, -1):
                if prompt_ids[idx_v] in ids_vis:
                    ultimo_tok_vis = idx_v
                    break
        if cand_ckpt > inicio_pos and cand_ckpt >= LIMIAR_TOKENS_SALVAR_RAM and cand_ckpt > ultimo_tok_vis:
            return cand_ckpt
        return None

    def _calcular_posicoes_ckpt_multi(
        self,
        prompt_ids: list[int],
        inicio_pos: int,
        resetar_sempre: bool,
        digest_midia: bytes = b"",
        faixas_midias: tuple[tuple[int, int, bytes], ...] = (),
    ) -> list[int]:
        """Calcula fronteiras antecipadas (`4k, 8k, 12k`) e periódicas (`16k, 32k, ...`) alinhadas à grade WY (`64`).

        @param prompt_ids Lista completa de tokens do prompt de entrada.
        @param inicio_pos Quantidade de tokens já reaproveitados do cache.
        @param resetar_sempre Se `True`, desabilita a captura de multi-checkpoints.
        @param digest_midia Digest BLAKE2b das mídias (`b""` em texto puro).
        @param faixas_midias Tupla ordenada de `(pos_inicio, pos_fim_exclusivo, reg_blake2b)` das mídias.
        @return Lista crescente de posições elegíveis em `(inicio_pos, len(prompt_ids))` alinhadas à grade
                absoluta de página/WY (`4k, 8k, 12k, 16k, 32k, ...`).
        @llmdoc Permite capturar novas fronteiras periódicas (`16k, 32k, 48k, ...`) e antecipadas
                (`4k, 8k, 12k`) inclusive durante crescimento incremental multi-turno com `inicio_pos % 64 != 0`
                (após decode); todas as posições retornadas permanecem alinhadas à grade absoluta
                (`pos % PAGINA_QSA == 0` e múltiplas de `64` na grade padrão) e respeitam
                `digest_midias_ate(faixas_midias, pos, digest_midia) is not None`, enquanto a deduplicação
                global do Tier 2 segue protegida por `prefill_puro_ativo`.
        """
        passo = int(getattr(self, "_passo_ckpt_multi", PASSO_CKPT_MULTI_QWEN4))
        fronteiras_cedo = tuple(
            p for p in FRONTEIRAS_CKPT_MULTI_CEDO_QWEN4 if p > 0 and p % CHUNK_GDN_WY == 0 and p < passo
        )
        menor_fronteira = min(fronteiras_cedo[0], passo) if fronteiras_cedo else passo
        n_entrada = len(prompt_ids)
        if (
            resetar_sempre
            or inicio_pos < 0
            or passo < PAGINA_QSA
            or passo % PAGINA_QSA != 0
            or n_entrada <= menor_fronteira
            or not getattr(self, "estados_gpu", None)
        ):
            return []
        pool = self._obter_pool_ckpts_gdn()
        if pool.max_entradas <= 0 or pool.max_bytes <= 0:
            return []

        ultimo_tok_vis = -1
        if not faixas_midias:
            cfg_v = getattr(self, "_cfg_visao", None)
            if digest_midia and cfg_v is not None:
                ids_vis = (cfg_v.image_token_id, cfg_v.video_token_id)
                for idx_v in range(n_entrada - 1, -1, -1):
                    if prompt_ids[idx_v] in ids_vis:
                        ultimo_tok_vis = idx_v
                        break

        posicoes: list[int] = []
        incluir_cedo = (
            n_entrada <= passo
            or 0 < inicio_pos < passo
            or inicio_pos == 0
        )
        if incluir_cedo:
            for pos_cedo in fronteiras_cedo:
                if inicio_pos < pos_cedo < n_entrada:
                    valido_cedo = (
                        digest_midias_ate(faixas_midias, pos_cedo, digest_midia) is not None
                        if faixas_midias
                        else (pos_cedo > ultimo_tok_vis)
                    )
                    if valido_cedo:
                        posicoes.append(pos_cedo)

        primeiro = ((max(inicio_pos, 0) // passo) + 1) * passo
        pos = primeiro
        while pos < n_entrada:
            valido_midia = (
                digest_midias_ate(faixas_midias, pos, digest_midia) is not None
                if faixas_midias
                else (pos > ultimo_tok_vis)
            )
            if valido_midia:
                posicoes.append(pos)
            pos += passo
        return posicoes

    def _planejar_limites_chunks_prefill(
        self,
        inicio_pos: int,
        total_prompt: int,
        pos_ckpt_alvo: int | None,
        posicoes_ckpt_extra: Any = None,
    ) -> list[tuple[int, int]]:
        """Particiona `[inicio_pos, total_prompt)` em chunks de até `CHUNK_PREFILL_QWEN4` cortando nas fronteiras de checkpoint.

        @param inicio_pos Posição inicial do trecho novo do prompt.
        @param total_prompt Comprimento total de `prompt_ids`.
        @param pos_ckpt_alvo Posição opcional de captura do checkpoint pré-sufixo (`ckpt_prompt`).
        @param posicoes_ckpt_extra Coleção opcional de fronteiras periódicas `16k` a cortar exatamente.
        @return Lista ordenada de intervalos `(pos0, pos1)` contíguos cobrindo `[inicio_pos, total_prompt)`.
        @llmdoc Fronteira periódica dentro de um chunk divide o intervalo. `pos_ckpt_alvo` só divide quando a recorrência
                não passa por ela (`corte_dentro_do_bloco`): no caso comum o estado sai do meio do bloco.
        """
        cortes_set: set[int] = {int(p_ext) for p_ext in (posicoes_ckpt_extra or ())}
        if pos_ckpt_alvo is not None:
            pos0_ckpt = max([c for c in cortes_set if inicio_pos < c <= pos_ckpt_alvo], default=inicio_pos)
            pos0_ckpt = max(pos0_ckpt, pos_ckpt_alvo - (pos_ckpt_alvo - inicio_pos) % CHUNK_PREFILL_QWEN4)
            if not corte_dentro_do_bloco(pos0_ckpt, int(pos_ckpt_alvo), total_prompt):
                cortes_set.add(int(pos_ckpt_alvo))
        cortes_ord = sorted(c for c in cortes_set if inicio_pos < c < total_prompt)

        limites: list[tuple[int, int]] = []
        for pos0 in range(inicio_pos, total_prompt, CHUNK_PREFILL_QWEN4):
            pos1 = min(total_prompt, pos0 + CHUNK_PREFILL_QWEN4)
            cortes_no_chunk = [c for c in cortes_ord if pos0 < c < pos1]
            if not cortes_no_chunk:
                limites.append((pos0, pos1))
            else:
                cur = pos0
                for c in cortes_no_chunk:
                    limites.append((cur, c))
                    cur = c
                limites.append((cur, pos1))
        return limites

    def _sincronizar_evento_ckpt_prompt(self, estado: EstadoSlotQwen4) -> None:
        """Aguarda a conclusão de eventuais DMAs pendentes em `ckpt_prompt_evento` (D2H) e `ckpt_prompt_evento_fork` (H2D).

        @param estado Slot cujo snapshot CPU `ckpt_prompt_estados` será lido, sobrescrito ou descartado.
        @return None
        @llmdoc Elimina `torch.cuda.synchronize()` global na captura de `ckpt_prompt` (A9) e no Fork H2H CoW,
                sincronizando apenas os eventos específicos do slot sob demanda antes de sobrescrever,
                restaurar, salvar em Tier 2 ou descartar os buffers pinned.
        """
        ev = getattr(estado, "ckpt_prompt_evento", None)
        if ev is not None:
            try:
                ev.synchronize()
            finally:
                estado.ckpt_prompt_evento = None
        ev_fork = getattr(estado, "ckpt_prompt_evento_fork", None)
        if ev_fork is not None:
            try:
                ev_fork.synchronize()
            finally:
                estado.ckpt_prompt_evento_fork = None

    def _montar_fontes_ckpt_gdn_ple(
        self,
        prompt_ids: list[int],
        pos_salva: int,
        estados_gdn_S: dict[int, Any],
        hists_gdn_conv: dict[int, Any],
        hist_ple_conv: Any,
        *,
        slot_id: int | None = None,
    ) -> dict[str, Any]:
        """Monta o dicionário padrão de tensores fonte GDN+conv+PLE (+ `raw_key_cache` circular) para captura em `pos_salva`.

        @param prompt_ids Lista completa de tokens do prompt.
        @param pos_salva Quantidade de tokens comprometidos até este checkpoint.
        @param estados_gdn_S Mapa `{camada: tensor}` com `estado_S` no corte `pos_salva`.
        @param hists_gdn_conv Mapa `{camada: tensor}` com `conv_state` no corte `pos_salva`.
        @param hist_ple_conv Tensor com `ple_conv_state` no corte `pos_salva`.
        @param slot_id Índice opcional do slot para capturar a fatia `[64, 128]` de `raw_key_cache` por camada QSA.
        @return Dicionário `{nome_estado: tensor}` compatível com `self.estados_gpu` e `CachePrefixoTier2RAM`.
        @llmdoc Inclui `ple_ngram_state` correspondente a `[pos_salva - 2, pos_salva - 1]` com padding `EOS_PLE`.
        """
        t = self.torch
        fontes: dict[str, Any] = {}
        for c in CAMADAS_GDN_QWEN4:
            p = f"model.layers.{c}.linear_attn"
            if c in estados_gdn_S:
                fontes[f"{p}.estado_S"] = estados_gdn_S[c]
            if c in hists_gdn_conv:
                fontes[f"{p}.conv_state"] = hists_gdn_conv[c]
        if hist_ple_conv is not None:
            fontes["model.layers.1.ple.ple_conv_state"] = hist_ple_conv
        tok_m2 = int(prompt_ids[pos_salva - 2]) if pos_salva >= 2 else EOS_PLE
        tok_m1 = int(prompt_ids[pos_salva - 1]) if pos_salva >= 1 else EOS_PLE
        fontes["model.layers.1.ple.ple_ngram_state"] = t.tensor([tok_m2, tok_m1], dtype=t.int64)
        if slot_id is not None:
            for p_qsa in self._prefixos_qsa:
                chave_raw = f"{p_qsa}.raw_key_cache"
                t_raw = self.estados_gpu.get(chave_raw)
                if t_raw is not None:
                    fontes[chave_raw] = t_raw[int(slot_id)]
        return fontes

    def _capturar_ckpt_multi_slot(
        self,
        estado: EstadoSlotQwen4,
        prompt_ids: list[int],
        pos_salva: int,
        h_ckpt: Any,
        estados_gdn_S: dict[int, Any],
        hists_gdn_conv: dict[int, Any],
        hist_ple_conv: Any,
        digest_midia: bytes,
        mrope_delta: int,
        *,
        pos_prefill_puro: int | None = None,
        tag_prefill_puro: str | None = None,
        mv_origem: memoryview | None = None,
    ) -> CheckpointGDNPLEQwen4 | None:
        """Captura checkpoint periódico GDN+PLE (`~61,6 MiB`) em `estado.ckpts_prefixo[pos_salva]` usando pool pinado.

        @param estado Slot ativo sendo prefillado.
        @param prompt_ids Lista completa de tokens do prompt.
        @param pos_salva Posição exata do corte (múltipla de `PAGINA_QSA`).
        @param h_ckpt Estado oculto do target `[1, 8192]` na posição `pos_salva - 1`.
        @param estados_gdn_S Mapa `{camada: tensor}` com `estado_S` no corte `pos_salva`.
        @param hists_gdn_conv Mapa `{camada: tensor}` com `conv_state` no corte `pos_salva`.
        @param hist_ple_conv Tensor com `ple_conv_state` no corte `pos_salva`.
        @param digest_midia Digest BLAKE2b das mídias (`b""` em texto puro).
        @param mrope_delta Deslocamento M-RoPE acumulado do prompt.
        @param pos_prefill_puro Limite opcional de tokens produzidos por prefill puro determinístico.
        @param tag_prefill_puro Tag de grade canônica do prefill puro (`c16384`, `c4096` ou `c4096_c16384`).
        @param mv_origem `memoryview` 1D `uint32` opcional correspondente a `prompt_ids[:pos_salva]` para clonagem C.
        @return Instância `CheckpointGDNPLEQwen4` armazenada ou `None` se o pool estiver saturado/desabilitado.
        @llmdoc Recicla buffers de `PoolCheckpointsGDNPLE` com eviction LRU sob teto explícito e grava via D2H
                assíncrono com `cuda.Event()` sem chamar `cuda.synchronize()` global.
        """
        t = self.torch
        pool = self._obter_pool_ckpts_gdn()
        if pool.max_entradas <= 0 or pool.max_bytes <= 0:
            return None

        fontes = self._montar_fontes_ckpt_gdn_ple(
            prompt_ids, pos_salva, estados_gdn_S, hists_gdn_conv, hist_ple_conv, slot_id=estado.slot_id
        )
        cuda_mod = getattr(t, "cuda", None)
        tem_cuda_src = any(bool(getattr(v, "is_cuda", False)) for v in fontes.values())
        usar_pinned = bool(
            tem_cuda_src
            and cuda_mod is not None
            and callable(getattr(cuda_mod, "is_available", None))
            and cuda_mod.is_available()
        )

        # Se já existe um checkpoint nesta posição no mesmo slot, desvincula respeitando refcount.
        antigo = estado.ckpts_prefixo.pop(pos_salva, None)
        if antigo is not None:
            antigo.refcount = max(0, int(getattr(antigo, "refcount", 1)) - 1)
            if antigo.refcount <= 0:
                antigo.invalidado = True
                if antigo.em_uso_fork <= 0:
                    pool.devolver(antigo)

        bufs_cpu, custo_b = pool.adquirir(fontes, usar_pinned=usar_pinned, alocar=self._alocar_dict_ckpt_prompt_pinned)
        while bufs_cpu is None and self._evictar_ckpt_multi_lru():
            bufs_cpu, custo_b = pool.adquirir(fontes, usar_pinned=usar_pinned, alocar=self._alocar_dict_ckpt_prompt_pinned)
        if bufs_cpu is None:
            return None

        ev_ckpt: Any = None
        with t.inference_mode(False):
            if usar_pinned:
                ev_ckpt = self._copiar_estados_para_ram(fontes, bufs_cpu)
            else:
                for nome_est, src_est in fontes.items():
                    bufs_cpu[nome_est].copy_(src_est.detach())
            h_copia = h_ckpt.detach().clone() if h_ckpt is not None else None

        pos_puro_ckpt = (
            min(int(pos_salva), max(0, int(getattr(estado, "pos_prefill_puro", 0))))
            if pos_prefill_puro is None
            else max(0, min(int(pos_salva), int(pos_prefill_puro)))
        )
        tag_puro_ckpt = (
            str(getattr(estado, "tag_prefill_puro", "") or "")
            if tag_prefill_puro is None
            else str(tag_prefill_puro or "")
        )
        if mv_origem is not None and isinstance(prompt_ids, list) and len(mv_origem) == int(pos_salva):
            toks_ckpt = tuple(prompt_ids[:pos_salva])
            mv_ckpt = memoryview(_clonar_array_tokens_u32(toks_ckpt, mv_origem=mv_origem))
        else:
            toks_ckpt = tuple(int(x) for x in prompt_ids[:pos_salva])
            mv_ckpt = None
        ckpt = CheckpointGDNPLEQwen4(
            pos_tokens=int(pos_salva),
            tokens=toks_ckpt,
            estados_cpu=bufs_cpu,
            h_alvo=h_copia,
            digest_midia=digest_midia,
            mrope_delta=int(mrope_delta),
            evento_copia=ev_ckpt,
            do_pool=True,
            bytes_estimados=custo_b,
            pos_prefill_puro=pos_puro_ckpt,
            tag_prefill_puro=tag_puro_ckpt if pos_puro_ckpt > 0 else "",
            refcount=1,
            mv_tokens=mv_ckpt,
        )
        estado.ckpts_prefixo[int(pos_salva)] = ckpt
        return ckpt

    def _restaurar_ckpt_multi_slot(self, estado: EstadoSlotQwen4, pos_alvo: int) -> bool:
        """Restaura in-place no próprio slot um multi-checkpoint periódico (`16k, 32k, ...`) preservando páginas QSA.

        @param estado Slot ocioso selecionado cujo melhor hit veio de `estado.ckpts_prefixo[pos_alvo]`.
        @param pos_alvo Posição exata do checkpoint a restaurar.
        @return `True` se restaurado com sucesso; `False` se o checkpoint foi invalidado (tratar como miss).
        @llmdoc Copia apenas GDN+PLE de CPU pinned para `self.estados_gpu[nome][slot_id]`, descarta checkpoints
                posteriores (`> pos_alvo`), incrementa `estado.geracao` e reconstrói o índice lookup do slot.
        """
        estado.ckpt_pos_pendente = None
        ckpt = estado.ckpts_prefixo.get(int(pos_alvo))
        if ckpt is None or ckpt.invalidado or not ckpt.estados_cpu:
            return False
        if ckpt.evento_copia is not None:
            ckpt.evento_copia.synchronize()
            ckpt.evento_copia = None

        s_id = estado.slot_id
        estados_gpu = getattr(self, "estados_gpu", None) or {}
        teve_cuda_dst = False
        for nome_est, snap_cpu in ckpt.estados_cpu.items():
            tensor_gpu = estados_gpu.get(nome_est)
            if tensor_gpu is not None and snap_cpu is not None:
                eh_cuda = bool(getattr(tensor_gpu, "is_cuda", False))
                tensor_gpu[s_id].copy_(snap_cpu, non_blocking=eh_cuda)
                if eh_cuda:
                    teve_cuda_dst = True
        if teve_cuda_dst:
            cuda_mod = getattr(self.torch, "cuda", None)
            if cuda_mod is not None and callable(getattr(cuda_mod, "synchronize", None)):
                cuda_mod.synchronize()

        estado.geracao += 1
        # Remove checkpoints estritamente posteriores ao ponto restaurado (suas páginas serão sobrescritas).
        self._invalidar_ckpts_apos_pos(estado, int(pos_alvo))

        estado.definir_tokens_em_cache(ckpt.tokens, mv_origem=ckpt.obter_mv_tokens())
        estado.pos_prefill_puro = min(
            len(estado.tokens_em_cache),
            max(0, int(getattr(ckpt, "pos_prefill_puro", 0))),
        )
        estado.tag_prefill_puro = (
            str(getattr(ckpt, "tag_prefill_puro", "") or "")
            if estado.pos_prefill_puro > 0
            else ""
        )
        if estado.uid_geracao_cow:
            estado.pos_cow_compartilhado = min(len(estado.tokens_em_cache), int(estado.pos_cow_compartilhado))
        estado.h_alvo_ultimo = ckpt.h_alvo.detach().clone() if ckpt.h_alvo is not None else None
        estado.digest_midia = ckpt.digest_midia
        estado.mrope_delta = int(ckpt.mrope_delta)
        estado.draft_pos_sinc = len(estado.tokens_em_cache)
        estado.draft_pendente_x.clear()
        estado.draft_pendente_ids.clear()
        self._invalidar_dflash2_slot(estado)
        estado.usar_ckpt_prompt_pendente = False
        self._sincronizar_evento_ckpt_prompt(estado)
        estado.definir_ckpt_prompt_tokens(())
        if self._fechado or self._encerrando or getattr(estado, "ckpt_prompt_em_uso_fork", 0) > 0:
            estado.ckpt_prompt_estados = None
        estado.ckpt_prompt_h_alvo = None
        estado.ckpt_prompt_digest_midia = b""
        estado.ckpt_prompt_mrope_delta = 0
        estado.ckpt_prompt_pos_prefill_puro = 0
        estado.ckpt_prompt_tag_prefill_puro = ""
        estado.ckpt_prompt_uid_geracao_cow = ""
        estado.ckpt_prompt_pos_cow_compartilhado = 0

        self._sincronizar_lookup_prefixo_slot(estado, estado.tokens_em_cache)

        self._total_ckpts_multi_hits = getattr(self, "_total_ckpts_multi_hits", 0) + 1
        self._zerar_gdn_replay_slots([estado.slot_id])
        return True

    def _copiar_fork_h2h_slot(
        self,
        estado_dst: EstadoSlotQwen4,
        plano: _PlanoForkH2HQwen4,
    ) -> None:
        """Materializa Fork H2H via Copy-on-Write ou cópia por runs contíguos e restaura GDN+PLE.

        @param estado_dst Slot livre reservado sob `_trava_gpu` que receberá o fork.
        @param plano Descritor `_PlanoForkH2HQwen4` criado em `_selecionar_slot`.
        @return None
        @throws LookupError Se o slot origem ou o checkpoint foram mutados/invalidados antes ou durante a alocação.
        @llmdoc Protege `plano.slot_origem.ocupado = True` num `try/finally` antes de qualquer reset/alocação,
                impedindo evicção da origem durante `garantir_paginas`/`isolar_pagina_cow`. No modo CoW padrão,
                compartilha `[0, n_pags)` com 0 bytes copiados em HBM3 e isola apenas a última página `n_pags - 1`
                para escritas na fronteira draft KV (`inicio_pos - 1`) e eventual cauda não-múltipla de 16, sem
                `cuda.synchronize()` bloqueante; após as cópias H2D assíncronas de GDN+PLE a partir de buffers pinned,
                registra um `cuda.Event` em `ckpt.evento_leitura_fork` (e `slot_src.ckpt_prompt_evento_fork` quando
                `not ckpt.do_pool`), sincronizado em `PoolCheckpointsGDNPLE.devolver()` e
                `_sincronizar_evento_ckpt_prompt()` antes de reciclar ou sobrescrever o buffer pinned. No modo
                fallback (`=0`), decompõe `(pags_src, pags_dst)` via `_decompor_runs_copia_paginas` em runs contíguos
                `(s0, d0, qtd)` com `.copy_(..., non_blocking=...)` e `index_copy_` em blocos `<=
                BLOCO_COPIA_H2H_AVULSOS` (`1024`) apenas para pares avulsos.
        """
        slot_src = plano.slot_origem
        self._materializar_estado_b1_se_pendente(slot_src)
        ckpt = plano.ckpt
        n_pags = int(plano.num_paginas)

        def _validar_origem() -> None:
            if (
                ckpt.invalidado
                or not ckpt.estados_cpu
                or slot_src.geracao != plano.geracao_origem
                or len(slot_src.paginas) < n_pags
                or tuple(slot_src.paginas[:n_pags]) != plano.paginas_origem_snapshot
            ):
                raise LookupError(
                    f"Source slot {slot_src.slot_id} mutated or invalidated before the H2H Fork "
                    f"(geracao_atual={slot_src.geracao}, expected={plano.geracao_origem})"
                )

        _validar_origem()

        # Garante que nenhuma alocação ou isolamento CoW evicte o próprio slot origem enquanto este fork ocorre.
        era_ocupado_src = bool(slot_src.ocupado)
        slot_src.ocupado = True
        salvar_dst_ram = not self._fork_destino_dispensa_salvar_ram_q4(estado_dst, plano)
        lk_handle_dst = estado_dst.lookup_handle
        try:
            estado_dst.lookup_handle = None
            try:
                self._resetar_estado_slot(estado_dst, salvar_em_ram=salvar_dst_ram)
            finally:
                estado_dst.lookup_handle = lk_handle_dst
            _validar_origem()

            # Sincroniza eventual D2H pendente do checkpoint antes de lê-lo (sem aguardar H2D de forks anteriores).
            if ckpt.evento_copia is not None:
                try:
                    ckpt.evento_copia.synchronize()
                finally:
                    ckpt.evento_copia = None
            if not ckpt.do_pool:
                ev_prompt_d2h = getattr(slot_src, "ckpt_prompt_evento", None)
                if ev_prompt_d2h is not None:
                    try:
                        ev_prompt_d2h.synchronize()
                    finally:
                        slot_src.ckpt_prompt_evento = None

            t = self.torch
            pags_src = list(plano.paginas_origem_snapshot)
            usar_cow = (
                hasattr(self._alocador_qsa, "compartilhar_paginas_cow")
                and hasattr(self._alocador_qsa, "isolar_pagina_cow")
            )
            if usar_cow:
                try:
                    self._alocador_qsa.compartilhar_paginas_cow(estado_dst, pags_src)
                    if n_pags > 0:
                        kv_mapa = self._mapa_kv_qsa()
                        self._alocador_qsa.isolar_pagina_cow(
                            estado_dst,
                            n_pags - 1,
                            list(kv_mapa.values()),
                            self._slots,
                            self._resetar_estado_slot,
                        )
                except Exception:
                    self._resetar_estado_slot(estado_dst, salvar_em_ram=False)
                    raise

                with t.inference_mode():
                    s_dst = estado_dst.slot_id
                    estados_gpu = getattr(self, "estados_gpu", None) or {}
                    tem_copia_assinc = False
                    try:
                        for nome_est, snap_cpu in ckpt.estados_cpu.items():
                            tensor_gpu = estados_gpu.get(nome_est)
                            if tensor_gpu is not None and snap_cpu is not None:
                                eh_cuda = bool(getattr(tensor_gpu, "is_cuda", False))
                                fn_pin = getattr(snap_cpu, "is_pinned", None)
                                eh_pinned = bool(callable(fn_pin) and fn_pin())
                                if eh_cuda or eh_pinned:
                                    tem_copia_assinc = True
                                tensor_gpu[s_dst].copy_(snap_cpu, non_blocking=eh_cuda)
                    finally:
                        if tem_copia_assinc:
                            cuda_mod = getattr(t, "cuda", None)
                            if cuda_mod is not None and callable(getattr(cuda_mod, "Event", None)):
                                ev_fork = cuda_mod.Event()
                                ev_fork.record()
                                ckpt.evento_leitura_fork = ev_fork
                                if not ckpt.do_pool:
                                    slot_src.ckpt_prompt_evento_fork = ev_fork
                            elif cuda_mod is not None and callable(getattr(cuda_mod, "synchronize", None)):
                                cuda_mod.synchronize()
            else:
                toks_alvo = max(plano.pos_tokens, n_pags * PAGINA_QSA)
                self._alocador_qsa.garantir_paginas(estado_dst, toks_alvo, self._slots, self._resetar_estado_slot)
                _validar_origem()

                pags_dst = [int(p) for p in estado_dst.paginas[:n_pags]]
                runs_cont, avulsos_src, avulsos_dst = _decompor_runs_copia_paginas(pags_src, pags_dst)
                kv_mapa = self._mapa_kv_qsa()
                with t.inference_mode():
                    for tensor_kv in kv_mapa.values():
                        eh_cuda_kv = bool(getattr(tensor_kv, "is_cuda", False))
                        dev_kv = tensor_kv.device
                        for s0, d0, qtd in runs_cont:
                            tensor_kv[d0 : d0 + qtd].copy_(tensor_kv[s0 : s0 + qtd], non_blocking=eh_cuda_kv)
                        if avulsos_src:
                            for ini in range(0, len(avulsos_src), BLOCO_COPIA_H2H_AVULSOS):
                                fim = min(len(avulsos_src), ini + BLOCO_COPIA_H2H_AVULSOS)
                                idx_s = t.as_tensor(avulsos_src[ini:fim], dtype=t.long, device=dev_kv)
                                idx_d = t.as_tensor(avulsos_dst[ini:fim], dtype=t.long, device=dev_kv)
                                tensor_kv.index_copy_(0, idx_d, tensor_kv.index_select(0, idx_s))

                    s_dst = estado_dst.slot_id
                    estados_gpu = getattr(self, "estados_gpu", None) or {}
                    teve_cuda_dst = False
                    for nome_est, snap_cpu in ckpt.estados_cpu.items():
                        tensor_gpu = estados_gpu.get(nome_est)
                        if tensor_gpu is not None and snap_cpu is not None:
                            eh_cuda = bool(getattr(tensor_gpu, "is_cuda", False))
                            tensor_gpu[s_dst].copy_(snap_cpu, non_blocking=eh_cuda)
                            if eh_cuda:
                                teve_cuda_dst = True
                    if teve_cuda_dst:
                        cuda_mod = getattr(t, "cuda", None)
                        if cuda_mod is not None and callable(getattr(cuda_mod, "synchronize", None)):
                            cuda_mod.synchronize()
        except Exception:
            if lk_handle_dst:
                self._lib_lookup.mk_lookup_limpar(lk_handle_dst)
            raise
        finally:
            slot_src.ocupado = era_ocupado_src

        estado_dst.definir_tokens_em_cache(ckpt.tokens, mv_origem=ckpt.obter_mv_tokens())
        estado_dst.pos_prefill_puro = min(
            len(estado_dst.tokens_em_cache),
            max(0, int(getattr(ckpt, "pos_prefill_puro", 0))),
        )
        estado_dst.tag_prefill_puro = str(getattr(ckpt, "tag_prefill_puro", "") or "")
        uid_src_cow = str(getattr(slot_src, "uid_geracao_cow", "") or "")
        if not uid_src_cow:
            uid_src_cow = self._novo_uid_geracao_cow()
            slot_src.uid_geracao_cow = uid_src_cow
            slot_src.pos_cow_compartilhado = max(int(getattr(slot_src, "pos_cow_compartilhado", 0)), plano.pos_tokens)
            if slot_src.ckpt_prompt_tokens and not getattr(slot_src, "ckpt_prompt_uid_geracao_cow", ""):
                slot_src.ckpt_prompt_uid_geracao_cow = uid_src_cow
                slot_src.ckpt_prompt_pos_cow_compartilhado = min(
                    len(slot_src.ckpt_prompt_tokens), int(slot_src.pos_cow_compartilhado)
                )
        estado_dst.uid_geracao_cow = uid_src_cow
        estado_dst.pos_cow_compartilhado = min(
            plano.pos_tokens,
            int(getattr(slot_src, "pos_cow_compartilhado", 0)),
        )
        # Herança zero-copy de multi-checkpoints válidos do prefixo comum [0, plano.pos_tokens] via refcount.
        ckpts_src = getattr(slot_src, "ckpts_prefixo", None)
        if ckpts_src:
            for pos_c, ck_s in ckpts_src.items():
                if (
                    pos_c <= plano.pos_tokens
                    and pos_c not in estado_dst.ckpts_prefixo
                    and ck_s.do_pool
                    and not ck_s.invalidado
                    and ck_s.estados_cpu
                    and ck_s.h_alvo is not None
                ):
                    ck_s.refcount = int(getattr(ck_s, "refcount", 1)) + 1
                    estado_dst.ckpts_prefixo[pos_c] = ck_s
        estado_dst.h_alvo_ultimo = ckpt.h_alvo.detach().clone() if ckpt.h_alvo is not None else None
        estado_dst.digest_midia = plano.digest_midia
        estado_dst.mrope_delta = int(plano.mrope_delta)
        estado_dst.draft_pos_sinc = len(estado_dst.tokens_em_cache)
        estado_dst.draft_pendente_x.clear()
        estado_dst.draft_pendente_ids.clear()
        self._invalidar_cache_paginas_hg()
        self._sincronizar_lookup_prefixo_slot(estado_dst, estado_dst.tokens_em_cache, slot_src=slot_src)
        self._total_forks_h2h = getattr(self, "_total_forks_h2h", 0) + 1
        self._total_tokens_fork_h2h = getattr(self, "_total_tokens_fork_h2h", 0) + plano.pos_tokens

    def _executar_fork_h2h(self, estado_dst: EstadoSlotQwen4) -> bool:
        """Executa o plano `estado_dst.fork_h2h_pendente` degradando com segurança para miss em `LookupError`.

        @param estado_dst Slot destino reservado com `fork_h2h_pendente` preenchido por `_selecionar_slot`.
        @return `True` se o Fork H2H concluiu; `False` se invalidado/ausente (slot resetado limpo para miss).
        @llmdoc Sempre decrementa `plano.ckpt.em_uso_fork` no bloco `finally` e devolve buffers ao pool caso o
                checkpoint tenha sido invalidado durante a espera pelo fork.
        """
        plano = getattr(estado_dst, "fork_h2h_pendente", None)
        if plano is None:
            return False
        estado_dst.fork_h2h_pendente = None
        try:
            self._copiar_fork_h2h_slot(estado_dst, plano)
            self._zerar_gdn_replay_slots([estado_dst.slot_id])
            self._invalidar_dflash2_slot(estado_dst)
            return True
        except LookupError:
            self._resetar_estado_slot(estado_dst, salvar_em_ram=False)
            return False
        finally:
            plano.ckpt.em_uso_fork = max(0, plano.ckpt.em_uso_fork - 1)
            if not plano.ckpt.do_pool:
                plano.slot_origem.ckpt_prompt_em_uso_fork = max(
                    0, getattr(plano.slot_origem, "ckpt_prompt_em_uso_fork", 0) - 1
                )
            if plano.ckpt.invalidado and plano.ckpt.em_uso_fork == 0:
                self._obter_pool_ckpts_gdn().devolver(plano.ckpt)

    def _capturar_ckpt_prompt_slot(
        self,
        estado: EstadoSlotQwen4,
        prompt_ids: list[int],
        pos_salva: int,
        h_ckpt: Any,
        estados_gdn_S: dict[int, Any],
        hists_gdn_conv: dict[int, Any],
        hist_ple_conv: Any,
        digest_midia: bytes,
        mrope_delta: int,
        *,
        pos_prefill_puro: int | None = None,
        tag_prefill_puro: str | None = None,
        mv_origem: memoryview | None = None,
    ) -> None:
        """Captura em CPU (pinned em CUDA) o snapshot pré-sufixo dos estados recorrentes GDN/PLE e `h_alvo`.

        @param estado Slot ativo sendo prefillado.
        @param prompt_ids Lista completa de tokens do prompt.
        @param pos_salva Posição exata do corte salvo (`len(ckpt_prompt_tokens)`).
        @param h_ckpt Estado oculto do target `[1, 8192]` na posição `pos_salva - 1`.
        @param estados_gdn_S Mapa `{camada: tensor}` com o estado recorrente `estado_S` no corte `pos_salva`.
        @param hists_gdn_conv Mapa `{camada: tensor}` com o histórico `conv_state` no corte `pos_salva`.
        @param hist_ple_conv Tensor com o histórico `ple_conv_state` no corte `pos_salva`.
        @param digest_midia Digest BLAKE2b das mídias (`b""` em texto puro).
        @param mrope_delta Deslocamento M-RoPE acumulado do prompt.
        @param pos_prefill_puro Limite opcional de tokens produzidos por prefill puro determinístico.
        @param tag_prefill_puro Tag de grade canônica do prefill puro (`c16384`, `c4096` ou `c4096_c16384`).
        @param mv_origem `memoryview` 1D `uint32` opcional correspondente a `prompt_ids[:pos_salva]` para clonagem C.
        @return None
        @llmdoc Usa memória pinned quando há tensores CUDA (e CPU normal em testes sem GPU), incrementa
                `estado.geracao` para invalidar eventuais planos de Fork H2H baseados no corte anterior e aloca
                novos buffers quando `estado.ckpt_prompt_em_uso_fork > 0` para impedir sobrescrita in-place
                enquanto um fork concorrente estiver referenciando o snapshot antigo.
        """
        t = self.torch
        fontes = self._montar_fontes_ckpt_gdn_ple(
            prompt_ids, pos_salva, estados_gdn_S, hists_gdn_conv, hist_ple_conv, slot_id=estado.slot_id
        )

        cuda_mod = getattr(t, "cuda", None)
        tem_cuda_src = any(bool(getattr(v, "is_cuda", False)) for v in fontes.values())
        usar_pinned = bool(
            tem_cuda_src
            and cuda_mod is not None
            and callable(getattr(cuda_mod, "is_available", None))
            and cuda_mod.is_available()
        )

        with t.inference_mode(False):
            self._sincronizar_evento_ckpt_prompt(estado)
            em_uso_fork = getattr(estado, "ckpt_prompt_em_uso_fork", 0) > 0
            precisa_alocar = (
                em_uso_fork
                or estado.ckpt_prompt_estados is None
                or set(estado.ckpt_prompt_estados.keys()) != set(fontes.keys())
            )
            if not precisa_alocar and estado.ckpt_prompt_estados is not None:
                for nome_est, src_est in fontes.items():
                    dst_est = estado.ckpt_prompt_estados[nome_est]
                    fn_inf = getattr(dst_est, "is_inference", None)
                    eh_inf = bool(callable(fn_inf) and fn_inf())
                    if eh_inf or tuple(dst_est.shape) != tuple(src_est.shape) or dst_est.dtype != src_est.dtype:
                        precisa_alocar = True
                        break
            if precisa_alocar:
                estado.ckpt_prompt_estados = self._alocar_dict_ckpt_prompt_pinned(
                    fontes, usar_pinned=usar_pinned
                )
                if estado.ckpt_prompt_estados is None:
                    # Reserva toda com as outras vagas: este prompt fica sem o checkpoint pré-sufixo.
                    estado.definir_ckpt_prompt_tokens(())
                    estado.ckpt_prompt_h_alvo = None
                    estado.geracao += 1
                    return

            assert estado.ckpt_prompt_estados is not None
            if usar_pinned:
                estado.ckpt_prompt_evento = self._copiar_estados_para_ram(fontes, estado.ckpt_prompt_estados)
            else:
                for nome_est, src_est in fontes.items():
                    estado.ckpt_prompt_estados[nome_est].copy_(src_est.detach())

            estado.definir_ckpt_prompt_tokens(prompt_ids[:pos_salva], mv_origem=mv_origem)
            estado.ckpt_prompt_h_alvo = h_ckpt.detach().clone() if h_ckpt is not None else None
            estado.ckpt_prompt_digest_midia = digest_midia
            estado.ckpt_prompt_mrope_delta = int(mrope_delta)
            estado.ckpt_prompt_pos_prefill_puro = (
                min(int(pos_salva), max(0, int(getattr(estado, "pos_prefill_puro", 0))))
                if pos_prefill_puro is None
                else max(0, min(int(pos_salva), int(pos_prefill_puro)))
            )
            estado.ckpt_prompt_tag_prefill_puro = (
                (
                    str(getattr(estado, "tag_prefill_puro", "") or "")
                    if tag_prefill_puro is None
                    else str(tag_prefill_puro or "")
                )
                if estado.ckpt_prompt_pos_prefill_puro > 0
                else ""
            )
            if not getattr(estado, "uid_geracao_cow", ""):
                estado.uid_geracao_cow = self._novo_uid_geracao_cow()
                estado.pos_cow_compartilhado = int(pos_salva)
            estado.ckpt_prompt_uid_geracao_cow = str(estado.uid_geracao_cow)
            estado.ckpt_prompt_pos_cow_compartilhado = min(
                int(pos_salva),
                max(0, int(getattr(estado, "pos_cow_compartilhado", 0))),
            )
            estado.geracao += 1

    def _restaurar_ckpt_prompt_slot(self, estado: EstadoSlotQwen4) -> None:
        """Restaura no slot o snapshot pré-sufixo (`ckpt_prompt_*`), preservando as páginas QSA já na HBM3.

        @param estado Slot selecionado cujo melhor hit veio de `ckpt_prompt_tokens`.
        @return None
        @llmdoc Copia apenas GDN `estado_S`/`conv_state` e PLE `ple_conv_state`/`ple_ngram_state` de CPU pinned
                para `self.estados_gpu[nome][slot_id]`, invalida e devolve ao pool eventuais `ckpts_prefixo` com
                `pos > len(ckpt_prompt_tokens)`, ajusta `tokens_em_cache`, `pos_prefill_puro`, `h_alvo_ultimo`,
                `digest_midia`, `mrope_delta`, `draft_pos_sinc = len(ckpt_prompt_tokens)`, limpa pendências de
                draft e reconstrói o índice lookup local do slot.
        """
        if estado.ckpt_prompt_estados is None or not estado.ckpt_prompt_tokens:
            estado.usar_ckpt_prompt_pendente = False
            return
        self._sincronizar_evento_ckpt_prompt(estado)
        s_id = estado.slot_id
        estados_gpu = getattr(self, "estados_gpu", None) or {}
        teve_cuda_dst = False
        for nome_est, snap_cpu in estado.ckpt_prompt_estados.items():
            tensor_gpu = estados_gpu.get(nome_est)
            if tensor_gpu is not None and snap_cpu is not None:
                eh_cuda = bool(getattr(tensor_gpu, "is_cuda", False))
                tensor_gpu[s_id].copy_(snap_cpu, non_blocking=eh_cuda)
                if eh_cuda:
                    teve_cuda_dst = True
        if teve_cuda_dst:
            cuda_mod = getattr(self.torch, "cuda", None)
            if cuda_mod is not None and callable(getattr(cuda_mod, "Event", None)):
                ev_rest = cuda_mod.Event()
                ev_rest.record()
                estado.ckpt_prompt_evento_fork = ev_rest
            elif cuda_mod is not None and callable(getattr(cuda_mod, "synchronize", None)):
                cuda_mod.synchronize()

        pos_ckpt = len(estado.ckpt_prompt_tokens)
        estado.geracao += 1
        # Invalida e devolve ao pool multi-checkpoints estritamente posteriores ao corte restaurado.
        self._invalidar_ckpts_apos_pos(estado, pos_ckpt)
        estado.definir_tokens_em_cache(estado.ckpt_prompt_tokens, mv_origem=estado.obter_mv_ckpt_prompt())
        estado.pos_prefill_puro = min(
            len(estado.tokens_em_cache),
            max(0, int(getattr(estado, "ckpt_prompt_pos_prefill_puro", 0))),
        )
        estado.tag_prefill_puro = (
            str(getattr(estado, "ckpt_prompt_tag_prefill_puro", "") or "")
            if estado.pos_prefill_puro > 0
            else ""
        )
        if getattr(estado, "ckpt_prompt_uid_geracao_cow", ""):
            estado.uid_geracao_cow = str(estado.ckpt_prompt_uid_geracao_cow)
            estado.pos_cow_compartilhado = min(
                len(estado.tokens_em_cache),
                max(0, int(getattr(estado, "ckpt_prompt_pos_cow_compartilhado", 0))),
            )
        estado.h_alvo_ultimo = (
            estado.ckpt_prompt_h_alvo.detach().clone() if estado.ckpt_prompt_h_alvo is not None else None
        )
        estado.digest_midia = estado.ckpt_prompt_digest_midia
        estado.mrope_delta = int(estado.ckpt_prompt_mrope_delta)
        estado.draft_pos_sinc = len(estado.tokens_em_cache)
        estado.draft_pendente_x.clear()
        estado.draft_pendente_ids.clear()
        self._invalidar_dflash2_slot(estado)
        estado.usar_ckpt_prompt_pendente = False

        self._sincronizar_lookup_prefixo_slot(estado, estado.tokens_em_cache)
        self._zerar_gdn_replay_slots([s_id])

    @staticmethod
    def _encontrar_primeiro_token_divergente_mv(mv_a: memoryview, mv_b: memoryview) -> int:
        """Localiza em `O(N)` bytes (`memcmp` em C sobre fatias crescentes) o 1º token divergente entre dois `memoryview` `uint32`.

        @param mv_a `memoryview` `uint32` do prompt de entrada.
        @param mv_b `memoryview` `uint32` dos tokens em cache de um slot candidato.
        @return Menor índice `i` em `[0, min(len(mv_a), len(mv_b)))` com `mv_a[i] != mv_b[i]`,
                ou `min(len(mv_a), len(mv_b))` se todo o trecho comum for idêntico.
        @llmdoc Usa `cast('B')` (comparação direta de bytes `memcmp` em C) comparando somente o trecho ainda não
                verificado `[lo*4 : meio*4]`, limitando o trabalho total a `<= 2 * n_comum` elementos (`< 50 µs`
                em 150k tokens) e executando apenas em eventos raros de recuo de prefixo.
        """
        n_comum = min(len(mv_a), len(mv_b))
        if n_comum <= 0:
            return 0
        mv_a_b = mv_a.cast("B")
        mv_b_b = mv_b.cast("B")
        if mv_a_b[: n_comum * 4] == mv_b_b[: n_comum * 4]:
            return n_comum
        lo = 0
        hi = n_comum
        while lo < hi:
            meio = (lo + hi + 1) // 2
            if mv_a_b[lo * 4 : meio * 4] == mv_b_b[lo * 4 : meio * 4]:
                lo = meio
            else:
                hi = meio - 1
        return lo

    def _logar_recuo_prefixo_se_longo(
        self,
        mv_p: memoryview,
        n_prompt: int,
        reap_escolhido: int,
        modo: str,
    ) -> None:
        """Registra log diagnóstico enxuto quando um prompt `> 32k` sofre recuo de prefixo (`< 50%` de reuso).

        @param mv_p `memoryview` `uint32` do prompt de entrada.
        @param n_prompt Comprimento total do prompt em tokens.
        @param reap_escolhido Quantidade de tokens efetivamente reaproveitados pelo slot selecionado.
        @param modo Origem do acerto (`cache`, `ckpt_prompt`, `ckpt_multi`, `fork_h2h`, `tier2_ram` ou `frio`).
        @return None
        @llmdoc Sem custo no caminho quente (`n_prompt <= 32768` ou reuso `>= 50%`). Puramente diagnóstico e
                blindado contra qualquer exceção de leitura de `memoryview` ou de `self._log` para jamais
                derrubar a admissão de uma requisição. Quando há recuo significativo e existe ao menos um slot
                com `len(tokens_em_cache) > reap_escolhido`, identifica o melhor/maior slot candidato e registra
                apenas a posição exata do 1º token divergente (e os IDs de token divergentes).
        """
        if n_prompt <= 32768 or reap_escolhido * 2 >= n_prompt:
            return
        log_fn = getattr(self, "_log", None)
        if not callable(log_fn):
            return
        melhor_st: EstadoSlotQwen4 | None = None
        melhor_chave: tuple[int, int] = (-1, -1)
        melhor_pos_div = 0
        melhor_mv_c: memoryview | None = None
        for st in self._slots:
            n_cand = len(st.tokens_em_cache)
            if n_cand <= reap_escolhido:
                continue
            try:
                mv_c = st.obter_mv_tokens_em_cache()
                pos_div = self._encontrar_primeiro_token_divergente_mv(mv_p, mv_c)
            except Exception:
                continue
            chave = (pos_div, n_cand)
            if chave > melhor_chave:
                melhor_chave = chave
                melhor_st = st
                melhor_pos_div = pos_div
                melhor_mv_c = mv_c
        if melhor_st is None or melhor_mv_c is None:
            return
        n_cand = len(melhor_mv_c)
        n_comum = min(n_prompt, n_cand)
        pct = 100.0 * reap_escolhido / max(1, n_prompt)
        if melhor_pos_div < n_comum:
            detalhe_tok = f" (prompt={int(mv_p[melhor_pos_div])} cache={int(melhor_mv_c[melhor_pos_div])})"
        else:
            detalhe_tok = f" (sem_div_tokens_ate={n_comum})"
        try:
            log_fn(
                f"[engine-q4] recuo_prefixo: n_prompt={n_prompt} reap={reap_escolhido} ({pct:.1f}%) "
                f"modo={modo} slot_cand={melhor_st.slot_id}(len={n_cand}) "
                f"primeiro_tok_div={melhor_pos_div}{detalhe_tok}"
            )
        except Exception:
            pass

    def _selecionar_slot(
        self,
        prompt_ids: list[int],
        resetar_sempre: bool,
        digest_midia: bytes = b"",
        *,
        mv_prompt: memoryview | None = None,
        faixas_midias: tuple[tuple[int, int, bytes], ...] = (),
    ) -> tuple[EstadoSlotQwen4, int, EntradaPrefixoRAM | None]:
        """Seleciona o melhor slot ocioso (HBM3 direto, multi-ckpt `16k`, Fork H2H concorrente, Tier 2 RAM ou LRU).

        @param prompt_ids Lista de IDs do prompt de entrada.
        @param resetar_sempre Se True, ignora cache HBM3 e Tier 2 RAM reutilizando o slot LRU.
        @param digest_midia Digest BLAKE2b de 16 bytes das mídias (`b""` em texto puro) para isolamento do prefix cache.
        @param mv_prompt `memoryview` `uint32` (`array.array('I')`) opcional de `prompt_ids` preparado fora de
                         `_trava_gpu` para comparação `memcmp` zero-copy em C (construído sob demanda se `None`).
        @return Tupla `(estado, tokens_reaproveitados, entrada_ram_ou_None)`.
        @throws RuntimeError Se todos os slots estiverem ocupados.
        @llmdoc Garante `reaproveitados < len(prompt_ids)`, correspondência exata de `digest_midia` e zero alocação
                `list`/`tuple` nas comparações de prefixo sob `_trava_gpu` (A4): todos os prefixos (`cache`,
                `ckpt_prompt`, `ckpts_prefixo` e fork) são comparados via `mv_prompt[:pos] == mv_cand` (`memcmp` em
                C). Quando um slot ocupado (ou outro slot ocioso com sufixo maior preservável) possui checkpoint `16k`
                ou `ckpt_prompt` com prefixo comum maior, agenda Fork H2H em `estado.fork_h2h_pendente` montando
                eventual `CheckpointGDNPLEQwen4` wrapper de `ckpt_prompt` somente depois de decidido o vencedor.
        """
        livres = [st for st in self._slots if not st.ocupado]
        if not livres:
            raise RuntimeError("All MotorQwen4MI300 slots are busy")
        if not resetar_sempre:
            melhor_slot_direto: EstadoSlotQwen4 | None = None
            melhor_pref_direto = 0
            modo_direto = ""  # "cache" | "ckpt_prompt" | "ckpt_multi"
            pos_ckpt_direto: int | None = None

            # Candidato de Fork H2H (pode partir de slot OCUPADO em decode ou de slot ocioso sem destruir seu sufixo).
            # 3º campo é `None` quando o candidato vem de `ckpt_prompt` (wrapper montado só se o fork vencer!).
            melhor_fork: tuple[EstadoSlotQwen4, int, CheckpointGDNPLEQwen4 | None, bytes, int] | None = None
            melhor_pref_fork = 0

            n_prompt = len(prompt_ids)
            mv_p = (
                mv_prompt
                if (
                    mv_prompt is not None
                    and isinstance(mv_prompt, memoryview)
                    and mv_prompt.format == "I"
                    and mv_prompt.ndim == 1
                    and mv_prompt.c_contiguous
                    and len(mv_prompt) == n_prompt
                )
                else _criar_mv_tokens_u32(prompt_ids)
            )

            def _mv_prefixo_bate(mv_cand: memoryview, tam: int) -> bool:
                if len(mv_cand) != tam:
                    return False
                if tam == 0:
                    return True
                if (
                    mv_p[0] != mv_cand[0]
                    or mv_p[tam - 1] != mv_cand[tam - 1]
                    or mv_p[tam >> 1] != mv_cand[tam >> 1]
                ):
                    return False
                return mv_p[:tam] == mv_cand

            cache_dig_prefixo: dict[int, bytes | None] = {}
            min_cache_livre = min(len(s_l.tokens_em_cache) for s_l in livres)

            def _dig_ate(pos_cand: int) -> bytes | None:
                if pos_cand not in cache_dig_prefixo:
                    cache_dig_prefixo[pos_cand] = digest_midias_ate(faixas_midias, pos_cand, digest_midia)
                return cache_dig_prefixo[pos_cand]

            for st in livres:
                n_cache = len(st.tokens_em_cache)
                if n_cache > melhor_pref_direto and n_prompt > n_cache:
                    dig_c = _dig_ate(n_cache)
                    if (
                        dig_c is not None
                        and st.digest_midia == dig_c
                        and st.h_alvo_ultimo is not None
                        and _mv_prefixo_bate(st.obter_mv_tokens_em_cache(), n_cache)
                    ):
                        melhor_pref_direto = n_cache
                        melhor_slot_direto = st
                        modo_direto = "cache"
                        pos_ckpt_direto = None

                n_cp = len(st.ckpt_prompt_tokens)
                if n_cp > melhor_pref_direto and n_prompt > n_cp:
                    dig_cp = _dig_ate(n_cp)
                    if (
                        dig_cp is not None
                        and st.ckpt_prompt_digest_midia == dig_cp
                        and st.ckpt_prompt_h_alvo is not None
                        and st.ckpt_prompt_estados is not None
                        and _mv_prefixo_bate(st.obter_mv_ckpt_prompt(), n_cp)
                    ):
                        melhor_pref_direto = n_cp
                        melhor_slot_direto = st
                        modo_direto = "ckpt_prompt"
                        pos_ckpt_direto = None

                # Quando só existe 1 slot livre OU todos os slots livres já possuem `>= pos_c` tokens em cache
                # (nenhum slot vazio/curto disponível, logo um Fork H2H descartaria sufixo `>= pos_c` de todo modo),
                # aceita restaurar multi-ckpt 16k in-place no slot LRU sem cópia D2D nem despejo Tier 2.
                if st.ckpts_prefixo and (len(livres) == 1 or min_cache_livre > 0):
                    for pos_c, ckpt in sorted(st.ckpts_prefixo.items(), key=lambda par: par[0], reverse=True):
                        if len(livres) > 1 and pos_c > min_cache_livre:
                            continue
                        empate_lru_multi = (
                            pos_c == melhor_pref_direto
                            and modo_direto == "ckpt_multi"
                            and melhor_slot_direto is not None
                            and st.ultimo_acesso < melhor_slot_direto.ultimo_acesso
                        )
                        if pos_c < melhor_pref_direto or (pos_c == melhor_pref_direto and not empate_lru_multi):
                            break
                        n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                        dig_m = _dig_ate(pos_c)
                        if (
                            n_prompt > pos_c
                            and dig_m is not None
                            and not ckpt.invalidado
                            and ckpt.estados_cpu
                            and ckpt.digest_midia == dig_m
                            and (ckpt.h_alvo is not None and st.draft_pos_sinc >= pos_c)
                            and 0 < n_pags_c <= len(st.paginas)
                            and _mv_prefixo_bate(ckpt.obter_mv_tokens(), pos_c)
                        ):
                            melhor_pref_direto = pos_c
                            melhor_slot_direto = st
                            modo_direto = "ckpt_multi"
                            pos_ckpt_direto = pos_c
                            break

            # Busca Fork H2H em TODOS os slots (inclusive ocupados em decode!) nas fronteiras 16k e `ckpt_prompt`.
            for st_src in self._slots:
                if st_src.ckpts_prefixo:
                    # Só faz fork de slot ocioso quando há outro slot livre disponível para preservar o sufixo da origem.
                    if st_src.ocupado or len(livres) >= 2:
                        for pos_c, ckpt in sorted(st_src.ckpts_prefixo.items(), key=lambda par: par[0], reverse=True):
                            if pos_c <= melhor_pref_fork:
                                break
                            n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                            dig_m = _dig_ate(pos_c)
                            if (
                                n_prompt > pos_c
                                and dig_m is not None
                                and not ckpt.invalidado
                                and ckpt.estados_cpu
                                and pos_c % PAGINA_QSA == 0
                                and ckpt.digest_midia == dig_m
                                and (ckpt.h_alvo is not None and st_src.draft_pos_sinc >= pos_c)
                                and 0 < n_pags_c <= len(st_src.paginas)
                                and _mv_prefixo_bate(ckpt.obter_mv_tokens(), pos_c)
                            ):
                                melhor_pref_fork = pos_c
                                melhor_fork = (st_src, pos_c, ckpt, ckpt.digest_midia, ckpt.mrope_delta)
                                break

                # Slot ocupado com `ckpt_prompt` pronto (ex.: subagente A decodificando após prefill): fork H2H!
                pos_cp = len(st_src.ckpt_prompt_tokens)
                if st_src.ocupado and pos_cp > melhor_pref_fork and n_prompt > pos_cp and pos_cp % PAGINA_QSA == 0:
                    dig_cp_src = _dig_ate(pos_cp)
                    if (
                        dig_cp_src is not None
                        and st_src.ckpt_prompt_digest_midia == dig_cp_src
                        and st_src.ckpt_prompt_estados is not None
                        and (st_src.ckpt_prompt_h_alvo is not None and st_src.draft_pos_sinc >= pos_cp)
                        and 0 < (pos_cp // PAGINA_QSA) <= len(st_src.paginas)
                        and _mv_prefixo_bate(st_src.obter_mv_ckpt_prompt(), pos_cp)
                    ):
                        melhor_pref_fork = pos_cp
                        melhor_fork = (
                            st_src,
                            pos_cp,
                            None,
                            st_src.ckpt_prompt_digest_midia,
                            int(st_src.ckpt_prompt_mrope_delta),
                        )

            # Decide melhor candidato HBM3 (em empate, prefere hit direto zero-copy a Fork H2H).
            melhor_hbm3 = max(melhor_pref_direto, melhor_pref_fork)

            # Consulta Tier 2 RAM quando não há hit HBM3 OU quando o Tier 2 possui prefixo estritamente maior
            # (em prompts com mídia tardia, permite hit de texto puro no Tier 2 se `[0, len)` precede todas as mídias).
            entrada_ram: EntradaPrefixoRAM | None = None
            pode_ram = bool((not digest_midia) or bool(faixas_midias))
            if pode_ram:
                deve_consultar_ram = melhor_hbm3 == 0
                if not deve_consultar_ram and isinstance(self._cache_ram, CachePrefixoTier2RAM):
                    with self._cache_ram._trava:
                        deve_consultar_ram = any(
                            melhor_hbm3 < tam_r < n_prompt for tam_r in self._cache_ram._contagem_tamanhos
                        )
                if deve_consultar_ram:
                    cand_ram = self._cache_ram.buscar_melhor_prefixo(
                        prompt_ids,
                        min_tokens=melhor_hbm3,
                        contar_miss=(melhor_hbm3 == 0),
                    )
                    if (
                        cand_ram is not None
                        and melhor_hbm3 < len(cand_ram.tokens) < n_prompt
                        and _dig_ate(len(cand_ram.tokens)) == b""
                        and cand_ram.h_alvo_ultimo is not None
                    ):
                        entrada_ram = cand_ram

            if entrada_ram is not None:
                self._logar_recuo_prefixo_se_longo(mv_p, n_prompt, len(entrada_ram.tokens), "tier2_ram")
                escolhido = min(livres, key=lambda st: st.ultimo_acesso)
                self._liberar_plano_fork_pendente(escolhido)
                escolhido.ocupado = True
                escolhido.ultimo_acesso = time.monotonic()
                escolhido.usar_ckpt_prompt_pendente = False
                escolhido.ckpt_pos_pendente = None
                return escolhido, len(entrada_ram.tokens), entrada_ram

            if melhor_pref_direto > 0 and melhor_pref_direto >= melhor_pref_fork and melhor_slot_direto is not None:
                self._logar_recuo_prefixo_se_longo(mv_p, n_prompt, melhor_pref_direto, modo_direto)
                self._liberar_plano_fork_pendente(melhor_slot_direto)
                melhor_slot_direto.ocupado = True
                melhor_slot_direto.ultimo_acesso = time.monotonic()
                melhor_slot_direto.usar_ckpt_prompt_pendente = modo_direto == "ckpt_prompt"
                melhor_slot_direto.ckpt_pos_pendente = pos_ckpt_direto if modo_direto == "ckpt_multi" else None
                return melhor_slot_direto, melhor_pref_direto, None

            if melhor_fork is not None and melhor_pref_fork > 0:
                st_src, pos_f, ckpt_f, dig_f, mrope_f = melhor_fork
                self._logar_recuo_prefixo_se_longo(mv_p, n_prompt, pos_f, "fork_h2h")
                if ckpt_f is None:
                    assert st_src.ckpt_prompt_estados is not None
                    ckpt_f = CheckpointGDNPLEQwen4(
                        pos_tokens=pos_f,
                        tokens=st_src.ckpt_prompt_tokens,
                        estados_cpu=dict(st_src.ckpt_prompt_estados),
                        h_alvo=st_src.ckpt_prompt_h_alvo,
                        digest_midia=dig_f,
                        mrope_delta=int(mrope_f),
                        evento_copia=st_src.ckpt_prompt_evento,
                        do_pool=False,
                        pos_prefill_puro=int(getattr(st_src, "ckpt_prompt_pos_prefill_puro", 0)),
                        tag_prefill_puro=str(getattr(st_src, "ckpt_prompt_tag_prefill_puro", "") or ""),
                        mv_tokens=st_src.obter_mv_ckpt_prompt(),
                    )
                livres_dst = [st for st in livres if st is not st_src] or livres
                escolhido = min(livres_dst, key=lambda st: st.ultimo_acesso)
                self._liberar_plano_fork_pendente(escolhido)
                escolhido.ocupado = True
                escolhido.ultimo_acesso = time.monotonic()
                escolhido.usar_ckpt_prompt_pendente = False
                escolhido.ckpt_pos_pendente = None
                n_pags_f = (pos_f + PAGINA_QSA - 1) // PAGINA_QSA
                ckpt_f.em_uso_fork += 1
                if not ckpt_f.do_pool:
                    st_src.ckpt_prompt_em_uso_fork = getattr(st_src, "ckpt_prompt_em_uso_fork", 0) + 1
                escolhido.fork_h2h_pendente = _PlanoForkH2HQwen4(
                    slot_origem=st_src,
                    geracao_origem=st_src.geracao,
                    pos_tokens=pos_f,
                    num_paginas=n_pags_f,
                    paginas_origem_snapshot=tuple(int(p) for p in st_src.paginas[:n_pags_f]),
                    ckpt=ckpt_f,
                    digest_midia=dig_f,
                    mrope_delta=int(mrope_f),
                )
                return escolhido, pos_f, None

            self._logar_recuo_prefixo_se_longo(mv_p, n_prompt, 0, "frio")

        escolhido = min(livres, key=lambda st: st.ultimo_acesso)
        self._liberar_plano_fork_pendente(escolhido)
        escolhido.ocupado = True
        escolhido.ultimo_acesso = time.monotonic()
        escolhido.usar_ckpt_prompt_pendente = False
        escolhido.ckpt_pos_pendente = None
        return escolhido, 0, None

    # =============================================================================================
    # PRIMITIVAS DE FORWARD QWEN4 (HIP NATIVO `*_q4`)
    # =============================================================================================

    def _obter_scratch_prefill_curto(self, L: int, device: Any) -> dict[str, Any] | None:
        """Obtém (alocando sob demanda 1x) buffers scratch GPU reutilizáveis para prefills curtos (`L <= 1024`).

        @param L Comprimento do bloco de entrada.
        @param device Dispositivo PyTorch alvo (retorna `None` fora de CUDA, se desabilitado ou para `L > 1024`).
        @return Dicionário de tensores scratch pré-alocados (~90 MiB) ou `None`.
        @llmdoc Elimina centenas de `torch.empty` por prefill curto (40 camadas × HC/GDN/QSA) sem reter VRAM excessiva
                para chunks longos `16k` (que continuam usando alocações transitórias).
        """
        if L <= 0 or L > LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4:
            return None
        t = self.torch
        if not getattr(device, "type", str(device)).startswith("cuda"):
            return None
        sc = getattr(self, "_scratch_prefill_curto", None)
        if not isinstance(sc, dict):
            sc = {}
            self._scratch_prefill_curto = sc
        if sc.get("device") != device or sc.get("cap_l", 0) < LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4:
            cap_l = LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4
            cap_chunks = (cap_l + CHUNK_GDN_WY - 1) // CHUNK_GDN_WY
            cap_nmat = cap_chunks * GDN_HV_QWEN4
            sc.clear()
            sc["device"] = device
            sc["cap_l"] = cap_l
            sc["hc_normed_flat"] = t.empty((cap_l, HC_LARGURA_QWEN4), dtype=t.bfloat16, device=device)
            sc["gdn_conv_out"] = t.empty((cap_l, GDN_CONV_C_QWEN4), dtype=t.bfloat16, device=device)
            sc["gdn_q_c"] = t.empty((cap_nmat * CHUNK_GDN_WY * GDN_D_QWEN4,), dtype=t.bfloat16, device=device)
            sc["gdn_k_c"] = t.empty((cap_nmat * CHUNK_GDN_WY * GDN_D_QWEN4,), dtype=t.bfloat16, device=device)
            sc["gdn_v_c"] = t.empty((cap_nmat * CHUNK_GDN_WY * GDN_D_QWEN4,), dtype=t.bfloat16, device=device)
            sc["gdn_g_c"] = t.empty((cap_nmat * CHUNK_GDN_WY,), dtype=t.float32, device=device)
            sc["gdn_b_c"] = t.empty((cap_nmat * CHUNK_GDN_WY,), dtype=t.float32, device=device)
            sc["gdn_t_inv"] = t.empty((cap_nmat * CHUNK_GDN_WY * CHUNK_GDN_WY,), dtype=t.bfloat16, device=device)
            sc["gdn_att"] = t.empty((cap_nmat * CHUNK_GDN_WY * CHUNK_GDN_WY,), dtype=t.bfloat16, device=device)
            sc["gdn_g_cum"] = t.empty((cap_nmat * CHUNK_GDN_WY,), dtype=t.float32, device=device)
            sc["gdn_decay_fim"] = t.empty((cap_chunks * GDN_HV_QWEN4,), dtype=t.float32, device=device)
            sc["gdn_q_dec"] = t.empty((cap_nmat * CHUNK_GDN_WY * GDN_D_QWEN4,), dtype=t.bfloat16, device=device)
            sc["gdn_k_dec"] = t.empty((cap_nmat * CHUNK_GDN_WY * GDN_D_QWEN4,), dtype=t.bfloat16, device=device)
            sc["gdn_k_sc"] = t.empty((cap_nmat * CHUNK_GDN_WY * GDN_D_QWEN4,), dtype=t.bfloat16, device=device)
            sc["gdn_v_sc"] = t.empty((cap_nmat * CHUNK_GDN_WY * GDN_D_QWEN4,), dtype=t.bfloat16, device=device)
            sc["gdn_core_bf"] = t.empty((cap_l, GDN_HV_QWEN4, GDN_D_QWEN4), dtype=t.bfloat16, device=device)
            sc["gdn_gated"] = t.empty((cap_l, GDN_Z_DIM_QWEN4), dtype=t.bfloat16, device=device)
            sc["qsa_q_rope"] = t.empty((cap_l, QSA_HQ_QWEN4, QSA_D_QWEN4), dtype=t.bfloat16, device=device)
            sc["qsa_iq_rope"] = t.empty((cap_l, 4, 128), dtype=t.bfloat16, device=device)
            sc["qsa_attn_out"] = t.empty((cap_l, QSA_HQ_QWEN4, QSA_D_QWEN4), dtype=t.bfloat16, device=device)
            sc["qsa_gated"] = t.empty((cap_l, QSA_HQ_QWEN4 * QSA_D_QWEN4), dtype=t.bfloat16, device=device)
        return sc

    def _copiar_ids_prefill_gpu(self, ids: Sequence[int], device: Any) -> Any:
        """Envia lista de IDs `int64` para a GPU via ring-buffer pinned (`non_blocking=True`) até `CHUNK_PREFILL_QWEN4 + 2`.

        @param ids Sequência de IDs de tokens (ex.: chunk curto `L <= 1024`, chunk longo `16.384` ou `ids_ext` `L + 2`).
        @param device Dispositivo PyTorch alvo.
        @return Tensor `int64` `[len(ids)]` no dispositivo alvo (slice do slot corrente do ring-buffer pinned em CUDA).
        @llmdoc Protege a reciclagem de cada slot com `cuda.Event` próprio (zero race condition mesmo com fila
                assíncrona profunda).
        """
        t = self.torch
        n = len(ids)
        cap_ids = CHUNK_PREFILL_QWEN4 + 2
        if n <= 0 or n > cap_ids or not getattr(device, "type", str(device)).startswith("cuda"):
            seq_ids = ids if isinstance(ids, (list, tuple)) else list(ids)
            return t.tensor(seq_ids, dtype=t.int64, device=device)
        n_slots = 4
        cache_ids = getattr(self, "_scratch_ids_prefill_curto", None)
        if (
            not isinstance(cache_ids, dict)
            or cache_ids.get("device") != device
            or int(cache_ids.get("cap", 0)) < cap_ids
        ):
            try:
                pin_ids = t.empty((n_slots, cap_ids), dtype=t.int64, device="cpu", pin_memory=True)
            except (RuntimeError, TypeError):
                pin_ids = t.empty((n_slots, cap_ids), dtype=t.int64, device="cpu")
            gpu_ids = t.empty((n_slots, cap_ids), dtype=t.int64, device=device)
            cuda_mod = getattr(t, "cuda", None)
            ev_cls = getattr(cuda_mod, "Event", None) if cuda_mod is not None else None
            eventos = [ev_cls(enable_timing=False) if callable(ev_cls) else None for _ in range(n_slots)]
            cache_ids = {
                "device": device,
                "cap": cap_ids,
                "n_slots": n_slots,
                "cursor": 0,
                "pin": pin_ids,
                "pin_np": pin_ids.numpy(),
                "gpu": gpu_ids,
                "eventos": eventos,
                "usado": [False] * n_slots,
            }
            self._scratch_ids_prefill_curto = cache_ids
        slot_i = int(cache_ids["cursor"])
        cache_ids["cursor"] = (slot_i + 1) % int(cache_ids["n_slots"])
        ev_slot = cache_ids["eventos"][slot_i]
        if cache_ids["usado"][slot_i] and ev_slot is not None:
            ev_slot.synchronize()
        cache_ids["pin_np"][slot_i, :n] = ids
        dst = cache_ids["gpu"][slot_i, :n]
        dst.copy_(cache_ids["pin"][slot_i, :n], non_blocking=True)
        if ev_slot is not None:
            ev_slot.record()
            cache_ids["usado"][slot_i] = True
        return dst

    def _hc_misturar_q4(
        self,
        x: Any,
        w_norm: Any,
        w_down: Any,
        w_up: Any,
        w_inject: Any | None = None,
        *,
        normed_precomputado: Any | None = None,
    ) -> tuple[Any, Any | None]:
        """Executa Hyper-Connection mix Qwen4 (`[L, 8192] -> [L, 2048]`) via kernels HIP `*_q4`.

        @param x Resíduo HC BF16 `[L, 8192]`.
        @param w_norm Peso Gemma RMSNorm `[8192]`.
        @param w_down Peso down `[256, 8192]`.
        @param w_up Peso up `[8192, 256]`.
        @param w_inject Peso opcional `block_inject_weight` `[4, 8192]`.
        @param normed_precomputado Tensor opcional `[L, 8192]` BF16 já normalizado por `_hc_injetar_e_norm_q4`
               (elimina `mk_hc_norm_bf16_q4` e releitura de 16 KiB/tok da HBM3).
        @return Tupla `(mixed [L, 2048] BF16, raw_inject [L, 4] BF16 ou None)`.
        @llmdoc Quando `normed_precomputado` é fornecido, pula `mk_hc_norm_bf16_q4` de forma bit-exata.
        """
        t = self.torch
        F = t.nn.functional
        L = int(x.shape[0])
        lib = self._lib_hip
        stream = t.cuda.current_stream().cuda_stream
        if normed_precomputado is not None:
            normed_flat = (
                normed_precomputado
                if normed_precomputado.is_contiguous()
                else normed_precomputado.contiguous()
            )
        else:
            x_c = x if x.is_contiguous() else x.contiguous()
            sc_pre = (
                self._obter_scratch_prefill_curto(L, x_c.device)
                if L <= LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4
                else None
            )
            normed_flat = (
                sc_pre["hc_normed_flat"][:L]
                if (sc_pre is not None and x_c.dtype == t.bfloat16)
                else t.empty_like(x_c)
            )
            w_norm_c = w_norm if w_norm.is_contiguous() else w_norm.contiguous()
            if (
                lib.mk_hc_norm_bf16_q4(x_c.data_ptr(), w_norm_c.data_ptr(), normed_flat.data_ptr(), L, stream)
                != 0
            ):
                raise RuntimeError("mk_hc_norm_bf16_q4 failed")
        down = F.linear(normed_flat, w_down).contiguous()
        if lib.mk_hc_silu_div4_inplace_bf16(down.data_ptr(), int(down.numel()), stream) != 0:
            raise RuntimeError("mk_hc_silu_div4_inplace_bf16 failed")
        silu_down = down
        up = F.linear(silu_down, w_up).contiguous()
        mixed = t.empty((L, OCULTO_QWEN4), dtype=t.bfloat16, device=x.device)
        if lib.mk_hc_mix_bf16_q4(normed_flat.data_ptr(), up.data_ptr(), mixed.data_ptr(), L, stream) != 0:
            raise RuntimeError("mk_hc_mix_bf16_q4 failed")
        raw_inject = F.linear(normed_flat, w_inject) if w_inject is not None else None
        return mixed, raw_inject


    def _hc_injetar_q4(self, x: Any, saida_bloco: Any, raw_inject: Any) -> Any:
        """Executa injeção residual HC in-place Qwen4 via `mk_hc_injetar_inplace_bf16_q4`.

        @param x Resíduo HC BF16 `[L, 8192]`.
        @param saida_bloco Saída do bloco BF16 `[L, 2048]`.
        @param raw_inject Logits `[L, 4]` BF16 vindos de `_hc_misturar_q4`.
        @return Resíduo atualizado BF16 `[L, 8192]`.
        @llmdoc `gate_h = 2 * sigmoid(bf16(raw_h * 0.25))`, `x_h += saida_bloco * gate_h`.
        """
        t = self.torch
        L = int(x.shape[0])
        lib = self._lib_hip
        stream = t.cuda.current_stream().cuda_stream
        x_c = x if x.is_contiguous() else x.contiguous()
        sb_c = saida_bloco if saida_bloco.is_contiguous() else saida_bloco.contiguous()
        rw_c = raw_inject if raw_inject.is_contiguous() else raw_inject.contiguous()
        if (
            lib.mk_hc_injetar_inplace_bf16_q4(x_c.data_ptr(), sb_c.data_ptr(), rw_c.data_ptr(), L, stream)
            != 0
        ):
            raise RuntimeError("mk_hc_injetar_inplace_bf16_q4 failed")
        return x_c


    def _hc_injetar_e_norm_q4(
        self,
        x: Any,
        saida_bloco: Any,
        raw_inject: Any,
        w_norm_prox: Any,
    ) -> tuple[Any, Any | None]:
        """Funde `HC_INJETAR` + `HC_NORM` da etapa seguinte Qwen4 em 1 passada HBM3 (`-16 KiB/tok`).

        @param x Resíduo HC BF16 `[L, 8192]`.
        @param saida_bloco Saída do bloco (GDN/QSA/MoE) BF16 `[L, 2048]`.
        @param raw_inject Logits de injeção `[L, 4]` BF16 vindos de `_hc_misturar_q4`.
        @param w_norm_prox Peso Gemma RMSNorm `[8192]` da próxima etapa HC.
        @return Tupla `(x_novo [L, 8192] BF16, normed_prox [L, 8192] BF16 ou None em fallback sem fusão)`.
        @llmdoc Em CPU ou `.so` legado sem o símbolo, recua automaticamente para `_hc_injetar_q4` + `normed_prox =
                None`.
        """
        t = self.torch
        L = int(x.shape[0])
        if x.dtype == t.bfloat16:
            stream = t.cuda.current_stream().cuda_stream
            x_c = x if x.is_contiguous() else x.contiguous()
            sb_c = saida_bloco if saida_bloco.is_contiguous() else saida_bloco.contiguous()
            rw_c = raw_inject if raw_inject.is_contiguous() else raw_inject.contiguous()
            wn_c = w_norm_prox if w_norm_prox.is_contiguous() else w_norm_prox.contiguous()
            sc_pre = (
                self._obter_scratch_prefill_curto(L, x_c.device)
                if L <= LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4
                else None
            )
            normed_prox = (
                sc_pre["hc_normed_flat"][:L]
                if (sc_pre is not None and x_c.dtype == t.bfloat16)
                else t.empty_like(x_c)
            )
            if (
                self._lib_hip.mk_hc_injetar_norm_bf16_q4(
                    x_c.data_ptr(),
                    sb_c.data_ptr(),
                    rw_c.data_ptr(),
                    wn_c.data_ptr(),
                    normed_prox.data_ptr(),
                    L,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_hc_injetar_norm_bf16_q4 failed")
            return x_c, normed_prox

        x_novo = self._hc_injetar_q4(x, saida_bloco, raw_inject)
        return x_novo, None

    def _aplicar_ple_camada1_q4(
        self,
        x: Any,
        *,
        tokens_bloco: list[int],
        tok_m2: int,
        tok_m1: int,
        hist_conv_entrada: Any,
    ) -> tuple[Any, Any]:
        """Executa a camada 1 PLE Engram Qwen4 diretamente sobre a tabela residente em HBM3 (`19,07 GiB`).

        @param x Resíduo HC BF16 `[L, 8192]`.
        @param tokens_bloco Lista de `L` IDs do bloco atual.
        @param tok_m2 Token na posição `inicio - 2` (ou `EOS_PLE`).
        @param tok_m1 Token na posição `inicio - 1` (ou `EOS_PLE`).
        @param hist_conv_entrada Histórico conv1d `[8192, 9]` BF16 na GPU.
        @return Tupla `(x_saida [L, 8192] BF16, entrada_conv [8192, 9 + L] BF16)` para corte exato de rollback.
        @llmdoc Usa `mk_ple_hash_gather_dequant_bf16_q4` direto em HBM3 (zero PCIe!).
        """
        t = self.torch
        F = t.nn.functional
        L = len(tokens_bloco)
        p = "model.layers.1.ple"
        lib = self._lib_hip

        ids_ext = self._copiar_ids_prefill_gpu(
            [int(tok_m2), int(tok_m1)] + [int(v) for v in tokens_bloco],
            x.device,
        )
        emb = t.empty((L, OCULTO_QWEN4), dtype=t.bfloat16, device=x.device)
        stream = t.cuda.current_stream().cuda_stream
        if (
            lib.mk_ple_hash_gather_dequant_bf16_q4(
                ids_ext.data_ptr(),
                self.tabela_ple_gpu.data_ptr(),
                self._lut_ple_bf16.data_ptr(),
                self.pesos_gpu[f"{p}.layer_multipliers"].data_ptr(),
                self.pesos_gpu[f"{p}.ngram_heads_vocab_sizes"].data_ptr(),
                self.pesos_gpu[f"{p}.ngram_heads_offsets"].data_ptr(),
                emb.data_ptr(),
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_ple_hash_gather_dequant_bf16_q4 failed")

        key = F.linear(emb, self.pesos_gpu[f"{p}.key_proj.weight"])
        val = F.linear(emb, self.pesos_gpu[f"{p}.value_proj.weight"])
        key_n = _gemma_rmsnorm(
            t, key.view(L, HC_RAMOS, OCULTO_QWEN4), self.pesos_gpu[f"{p}.norm_key.weight"].view(1, HC_RAMOS, OCULTO_QWEN4)
        )
        qry_n = _gemma_rmsnorm(
            t, x.view(L, HC_RAMOS, OCULTO_QWEN4), self.pesos_gpu[f"{p}.norm_query.weight"].view(1, HC_RAMOS, OCULTO_QWEN4)
        )

        score = (key_n.float() * qry_n.float()).sum(dim=-1) * (OCULTO_QWEN4 ** -0.5)
        sinal = t.sign(score)
        mag = t.clamp(score.abs(), min=1e-6)
        gate = t.sigmoid(sinal * t.sqrt(mag)).to(dtype=t.bfloat16)
        gated = (gate.float().unsqueeze(-1) * val.float().unsqueeze(1)).to(dtype=t.bfloat16).view(L, HC_LARGURA_QWEN4)

        normed = _gemma_rmsnorm(
            t,
            gated.view(L, HC_RAMOS, OCULTO_QWEN4),
            self.pesos_gpu[f"{p}.norm_conv.weight"].view(1, HC_RAMOS, OCULTO_QWEN4),
        ).view(L, HC_LARGURA_QWEN4)

        normed_t = normed.transpose(0, 1).contiguous()  # [8192, L]
        entrada_conv = t.cat([hist_conv_entrada, normed_t], dim=1)  # [8192, 9 + L]
        w_conv = self.pesos_gpu[f"{p}.conv1d.weight"].view(HC_LARGURA_QWEN4, 1, 4)
        conv_bruto = F.conv1d(
            entrada_conv.unsqueeze(0),
            w_conv,
            groups=HC_LARGURA_QWEN4,
            dilation=3,
        ).squeeze(0)  # [8192, L]
        conv_y = F.silu(conv_bruto.float()).to(dtype=t.bfloat16).transpose(0, 1).contiguous()
        x_saida = (x.float() + (gated.float() + conv_y.float())).to(dtype=t.bfloat16)
        return x_saida, entrada_conv

    def _aplicar_bloco_gdn_q4(
        self,
        mixed: Any,
        *,
        camada: int,
        estado_S: Any,
        hist_conv: Any,
        corte: int | None = None,
        S_no_corte: dict[int, Any] | None = None,
    ) -> tuple[Any, Any, Any, Any]:
        """Executa uma camada GDN Qwen4 (`HV=32, HK=16, D=128, C=8192`) no prefill.

        @param mixed Entrada misturada pelo HC BF16 `[L, 2048]`.
        @param camada Índice da camada GDN (`0..39` fora de `CAMADAS_QSA_QWEN4`).
        @param estado_S Tensor `[32, 128, 128]`, atualizado in-place se já for FP32 contíguo.
        @param hist_conv Histórico conv1d `[8192, 3]` BF16.
        @param corte Posição no bloco, múltipla de `64`, em que o estado deve ser guardado em `S_no_corte[camada]`.
        @param S_no_corte Mapa que recebe a cópia do estado no corte.
        @return Tupla `(saida [L, 2048] BF16, novo_S [32, 128, 128] F32, novo_hist_conv [8192, 3] BF16, qkv_bruto [L, 8192])`.
        @llmdoc Para `L <= 8` dispara `mk_gdn_passo_t8_bf16_q4` (fusão completa com RMSNorm+gate);
                para `L > 8` dispara o pipeline WY chunkwise 64 BF16 MFMA (`*_q4` + `mk_gdn_wy_interchunk_bf16_mfma`).
        """
        t = self.torch
        F = t.nn.functional
        L = int(mixed.shape[0])
        dev = mixed.device
        p = f"model.layers.{camada}.linear_attn"
        lib = self._lib_hip

        qkvzba = F.linear(mixed, self.pesos_gpu[f"{p}.in_proj_qkvzba.weight"]).contiguous()
        w_conv_2d = self.pesos_gpu[f"{p}.conv1d.weight"]

        sc_pre = (
            self._obter_scratch_prefill_curto(L, dev)
            if (L <= LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4)
            else None
        )
        stream = t.cuda.current_stream().cuda_stream
        hist_c = hist_conv if hist_conv.is_contiguous() else hist_conv.contiguous()
        conv_out = (
            sc_pre["gdn_conv_out"][:L]
            if sc_pre is not None
            else t.empty((L, GDN_CONV_C_QWEN4), dtype=t.bfloat16, device=dev)
        )
        novo_hist_conv = t.empty((GDN_CONV_C_QWEN4, 3), dtype=t.bfloat16, device=dev)
        if (
            lib.mk_gdn_conv1d_silu_bf16_q4(
                qkvzba.data_ptr(),
                hist_c.data_ptr(),
                w_conv_2d.data_ptr(),
                conv_out.data_ptr(),
                novo_hist_conv.data_ptr(),
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_gdn_conv1d_silu_bf16_q4 failed")

        a_log_bf = self.pesos_gpu[f"{p}.A_log"]
        dt_bias_bf = self.pesos_gpu[f"{p}.dt_bias"]
        w_norm = self.pesos_gpu[f"{p}.norm.weight"]

        # Bloco curto: um só kernel fundido até L = 8.
        if L <= T_PASSO_LOOKUP_T8:
            stream = t.cuda.current_stream().cuda_stream
            novo_S = estado_S if (estado_S.dtype == t.float32 and estado_S.is_contiguous()) else estado_S.float().contiguous()
            gated = (
                sc_pre["gdn_gated"][:L]
                if sc_pre is not None
                else t.empty((L, GDN_Z_DIM_QWEN4), dtype=t.bfloat16, device=dev)
            )
            if (
                self._lib_spec.mk_gdn_passo_t8_bf16_q4(
                    conv_out.data_ptr(),
                    qkvzba.data_ptr(),
                    a_log_bf.data_ptr(),
                    dt_bias_bf.data_ptr(),
                    w_norm.data_ptr(),
                    novo_S.data_ptr(),
                    0,
                    gated.data_ptr(),
                    L,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_gdn_passo_t8_bf16_q4 failed")
            saida = F.linear(gated, self.pesos_gpu[f"{p}.out_proj.weight"])
            return saida, novo_S, novo_hist_conv, qkvzba[:, :GDN_CONV_C_QWEN4]

        # Caminho prefill matricial WY chunkwise 64 BF16 MFMA (100% HIP nativo `*_q4`).
        stream = t.cuda.current_stream().cuda_stream
        CS = min(CHUNK_GDN_WY, L)
        num_chunks = (L + CS - 1) // CS
        N_mat = num_chunks * GDN_HV_QWEN4

        q_c = (
            sc_pre["gdn_q_c"][: N_mat * CS * GDN_D_QWEN4].view(N_mat, CS, GDN_D_QWEN4)
            if sc_pre is not None
            else t.empty((N_mat, CS, GDN_D_QWEN4), dtype=t.bfloat16, device=dev)
        )
        k_c = (
            sc_pre["gdn_k_c"][: N_mat * CS * GDN_D_QWEN4].view(N_mat, CS, GDN_D_QWEN4)
            if sc_pre is not None
            else t.empty((N_mat, CS, GDN_D_QWEN4), dtype=t.bfloat16, device=dev)
        )
        v_c = (
            sc_pre["gdn_v_c"][: N_mat * CS * GDN_D_QWEN4].view(N_mat, CS, GDN_D_QWEN4)
            if sc_pre is not None
            else t.empty((N_mat, CS, GDN_D_QWEN4), dtype=t.bfloat16, device=dev)
        )
        g_c = (
            sc_pre["gdn_g_c"][: N_mat * CS].view(N_mat, CS)
            if sc_pre is not None
            else t.empty((N_mat, CS), dtype=t.float32, device=dev)
        )
        b_c = (
            sc_pre["gdn_b_c"][: N_mat * CS].view(N_mat, CS)
            if sc_pre is not None
            else t.empty((N_mat, CS), dtype=t.float32, device=dev)
        )

        if (
            lib.mk_gdn_preparar_chunks_bf16_q4(
                conv_out.data_ptr(),
                qkvzba.data_ptr(),
                a_log_bf.data_ptr(),
                dt_bias_bf.data_ptr(),
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                g_c.data_ptr(),
                b_c.data_ptr(),
                L,
                num_chunks,
                CS,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_gdn_preparar_chunks_bf16_q4 failed")

        kk_bf = t.bmm(k_c, k_c.transpose(1, 2)).contiguous()
        qk_bf = t.bmm(q_c, k_c.transpose(1, 2)).contiguous()

        t_inv_bf = (
            sc_pre["gdn_t_inv"][: N_mat * CS * CS].view(N_mat, CS, CS)
            if sc_pre is not None
            else t.empty((N_mat, CS, CS), dtype=t.bfloat16, device=dev)
        )
        att_bf = (
            sc_pre["gdn_att"][: N_mat * CS * CS].view(N_mat, CS, CS)
            if sc_pre is not None
            else t.empty((N_mat, CS, CS), dtype=t.bfloat16, device=dev)
        )
        g_cum = (
            sc_pre["gdn_g_cum"][: N_mat * CS].view(N_mat, CS)
            if sc_pre is not None
            else t.empty((N_mat, CS), dtype=t.float32, device=dev)
        )
        decay_fim = (
            sc_pre["gdn_decay_fim"][: num_chunks * GDN_HV_QWEN4].view(num_chunks, GDN_HV_QWEN4)
            if sc_pre is not None
            else t.empty((num_chunks, GDN_HV_QWEN4), dtype=t.float32, device=dev)
        )

        if (
            lib.mk_gdn_wy_prep_inv_attn_bf16(
                kk_bf.data_ptr(),
                qk_bf.data_ptr(),
                g_c.data_ptr(),
                b_c.data_ptr(),
                t_inv_bf.data_ptr(),
                att_bf.data_ptr(),
                g_cum.data_ptr(),
                decay_fim.data_ptr(),
                N_mat,
                CS,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_gdn_wy_prep_inv_attn_bf16 failed")

        q_dec_bf = (
            sc_pre["gdn_q_dec"][: N_mat * CS * GDN_D_QWEN4].view(N_mat, CS, GDN_D_QWEN4)
            if sc_pre is not None
            else t.empty_like(q_c)
        )
        k_dec_bf = (
            sc_pre["gdn_k_dec"][: N_mat * CS * GDN_D_QWEN4].view(N_mat, CS, GDN_D_QWEN4)
            if sc_pre is not None
            else t.empty_like(k_c)
        )
        k_sc_bf = (
            sc_pre["gdn_k_sc"][: N_mat * CS * GDN_D_QWEN4].view(N_mat, CS, GDN_D_QWEN4)
            if sc_pre is not None
            else t.empty_like(k_c)
        )
        v_sc_bf = (
            sc_pre["gdn_v_sc"][: N_mat * CS * GDN_D_QWEN4].view(N_mat, CS, GDN_D_QWEN4)
            if sc_pre is not None
            else t.empty_like(v_c)
        )

        if (
            lib.mk_gdn_escalar_wy_bf16(
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                g_cum.data_ptr(),
                b_c.data_ptr(),
                q_dec_bf.data_ptr(),
                k_dec_bf.data_ptr(),
                k_sc_bf.data_ptr(),
                v_sc_bf.data_ptr(),
                N_mat,
                CS,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_gdn_escalar_wy_bf16 failed")

        w_bf = t.bmm(t_inv_bf, k_sc_bf).contiguous()
        u_bf = t.bmm(t_inv_bf, v_sc_bf).contiguous()

        novo_S = estado_S.float().contiguous()
        core_bf = (
            sc_pre["gdn_core_bf"][:L]
            if sc_pre is not None
            else t.empty((L, GDN_HV_QWEN4, GDN_D_QWEN4), dtype=t.bfloat16, device=dev)
        )
        # Com corte, a recorrência roda em duas partes e o estado passa de uma para a outra em FP32: mesma conta.
        c_corte = 0 if corte is None else corte // CS
        for c_ini, c_fim in ((0, num_chunks),) if corte is None else ((0, c_corte), (c_corte, num_chunks)):
            m_ini = c_ini * GDN_HV_QWEN4
            t_ini = c_ini * CS
            if (
                lib.mk_gdn_wy_interchunk_bf16_mfma(
                    w_bf[m_ini:].data_ptr(),
                    u_bf[m_ini:].data_ptr(),
                    q_dec_bf[m_ini:].data_ptr(),
                    k_dec_bf[m_ini:].data_ptr(),
                    att_bf[m_ini:].data_ptr(),
                    decay_fim[c_ini:].data_ptr(),
                    novo_S.data_ptr(),
                    core_bf[t_ini:].data_ptr(),
                    c_fim - c_ini,
                    GDN_HV_QWEN4,
                    CS,
                    min(L, c_fim * CS) - t_ini,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_gdn_wy_interchunk_bf16_mfma failed")
            if corte is not None and c_fim == c_corte:
                S_no_corte[camada] = novo_S.clone()

        gated = (
            sc_pre["gdn_gated"][:L]
            if sc_pre is not None
            else t.empty((L, GDN_Z_DIM_QWEN4), dtype=t.bfloat16, device=dev)
        )
        if (
            lib.mk_gdn_gate_rmsnorm_bf16_q4(
                core_bf.data_ptr(),
                qkvzba.data_ptr(),
                w_norm.data_ptr(),
                gated.data_ptr(),
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_gdn_gate_rmsnorm_bf16_q4 failed")

        saida = F.linear(gated, self.pesos_gpu[f"{p}.out_proj.weight"])
        return saida, novo_S, novo_hist_conv, qkvzba[:, :GDN_CONV_C_QWEN4]

    def _aplicar_bloco_qsa_q4(
        self,
        mixed: Any,
        *,
        prefixo_camada: str,
        inicio_pos: int,
        paginas_slot: Any,
        rope_deslocamento: int = 0,
        posicoes_mrope_3d: Any = None,
        mrope_section: tuple[int, int, int] = (11, 11, 10),
        mrope_interleaved: bool = True,
        slot: int = 0,
    ) -> Any:
        """Executa uma camada QSA Qwen4 (`HQ=16, HKV=2, D=256`) em prefill ou decode paginado até 1M tokens.

        @param mixed Entrada misturada pelo HC BF16 `[L, 2048]`.
        @param prefixo_camada Ex.: `'model.layers.3.self_attn'` ou `'draft::model.layers.0.self_attn'`.
        @param inicio_pos Posição lógica inicial deste bloco na sequência.
        @param paginas_slot Tensor GPU `int64` `[n_paginas]` mapeando página lógica -> física.
        @param rope_deslocamento `0` para target, `1` para draft MTP, ou deslocamento somado a `mrope_delta`.
        @param posicoes_mrope_3d Tensor opcional `[3, >= fim_pos]` (`int64`) com posições 3D M-RoPE `[T, H, W]`.
               Quando `None` (texto puro), aplica fatiamento direto em `_cos_cache`/`_sin_cache` sem overhead.
        @param mrope_section Seções `(t, h, w)` do M-RoPE somando `32` (padrão `(11, 11, 10)`).
        @param mrope_interleaved Se `True`, usa intercalação `T, H, W, ...`.
        @return Saída `o_proj` BF16 `[L, 2048]`.
        @llmdoc Usa FlashAttention causal para `fim_pos <= 2048` (`BUDGET_QSA_GRUPOS * RATIO_QSA`, `δ = 0` idêntico ao
                decode) e o pipeline 100% HIP nativo `mk_qsa_indexer_radix_top512` +
                `mk_qsa_atencao_esparsa_prefill_bf16(..., HQ=16)` (MFMA `16×16×16` 0-spill) para `fim_pos > 2048`
                até `1.048.576` tokens.
        """
        t = self.torch
        F = t.nn.functional
        L = int(mixed.shape[0])
        fim_pos = inicio_pos + L
        device = mixed.device
        p = prefixo_camada

        qkv = F.linear(mixed, self.pesos_gpu[f"{p}.qkv_proj.weight"])

        if posicoes_mrope_3d is None:
            pos_rope_ini = max(0, inicio_pos + rope_deslocamento)
            pos_rope_fim = pos_rope_ini + L
            cos_chunk = self._cos_cache[pos_rope_ini:pos_rope_fim]
            sin_chunk = self._sin_cache[pos_rope_ini:pos_rope_fim]
        else:
            pos_3d_chunk = posicoes_mrope_3d[:, inicio_pos:fim_pos]
            if rope_deslocamento != 0:
                pos_3d_chunk = pos_3d_chunk + int(rope_deslocamento)
            cos_chunk, sin_chunk = montar_cos_sin_mrope_3d(
                pos_3d_chunk,
                self._cos_cache,
                self._sin_cache,
                mrope_section=mrope_section,
                interleaved=mrope_interleaved,
            )

        k_cache = self.estados_gpu[f"{p}.k_cache"]
        v_cache = self.estados_gpu[f"{p}.v_cache"]
        raw_cache = self.estados_gpu[f"{p}.raw_key_cache"]
        comp_cache = self.estados_gpu[f"{p}.compressed_key_cache"]
        n_slots_raw = int(raw_cache.shape[0])
        slot_ef = int(slot)
        if slot_ef < 0 or slot_ef >= n_slots_raw:
            raise ValueError(
                f"slot out of range in Qwen4 circular raw_key_cache ({p}): slot={slot_ef}, n_slots={n_slots_raw}"
            )


        idx_qk = F.linear(mixed, self.pesos_gpu[f"{p}.indexer.index_qk_proj.weight"])

        g_ini = inicio_pos // RATIO_QSA
        g_fim = fim_pos // RATIO_QSA
        n_pags_uso = (fim_pos + PAGINA_QSA - 1) // PAGINA_QSA
        if int(paginas_slot.shape[0]) < n_pags_uso:
            raise ValueError(
                f"paginas_slot insufficient for fim_pos={fim_pos}: "
                f"got={int(paginas_slot.shape[0])}, required>={n_pags_uso}"
            )
        pags_i64 = (
            paginas_slot
            if (paginas_slot.dtype == t.int64 and paginas_slot.is_contiguous())
            else paginas_slot.to(dtype=t.int64).contiguous()
        )
        pags_uso = pags_i64[:n_pags_uso]
        precisa_iq = fim_pos > LIMIAR_QSA_FLASH_CAUSAL
        iq_rope: Any = None
        attn_transposto = 0

        lib = self._lib_hip
        # Caminho HIP fundido (prefill.so ABI v5): Gemma RMSNorm + RoPE-64 (1D ou 3D) + scatter direto
        # de K/V/raw + idx_q em 1 único kernel de 0-spill, seguido por compressão `pool_comp` em 1 kernel HIP.
        if int(cos_chunk.shape[0]) < L or int(sin_chunk.shape[0]) < L:
            raise ValueError(
                f"cos_chunk/sin_chunk insufficient for L={L}: "
                f"cos={tuple(cos_chunk.shape)}, sin={tuple(sin_chunk.shape)}"
            )
        stream = t.cuda.current_stream().cuda_stream
        qkv_c = (
            qkv
            if (qkv.dtype == t.bfloat16 and qkv.is_contiguous())
            else qkv.to(dtype=t.bfloat16).contiguous()
        )
        idx_qk_c = (
            idx_qk
            if (idx_qk.dtype == t.bfloat16 and idx_qk.is_contiguous())
            else idx_qk.to(dtype=t.bfloat16).contiguous()
        )
        cos_c = (
            cos_chunk
            if (cos_chunk.dtype == t.bfloat16 and cos_chunk.is_contiguous())
            else cos_chunk.to(dtype=t.bfloat16).contiguous()
        )
        sin_c = (
            sin_chunk
            if (sin_chunk.dtype == t.bfloat16 and sin_chunk.is_contiguous())
            else sin_chunk.to(dtype=t.bfloat16).contiguous()
        )
        w_qn = self.pesos_gpu[f"{p}.q_norm.weight"]
        w_qn_c = (
            w_qn
            if (w_qn.dtype == t.bfloat16 and w_qn.is_contiguous())
            else w_qn.to(dtype=t.bfloat16).contiguous()
        )
        w_kn = self.pesos_gpu[f"{p}.k_norm.weight"]
        w_kn_c = (
            w_kn
            if (w_kn.dtype == t.bfloat16 and w_kn.is_contiguous())
            else w_kn.to(dtype=t.bfloat16).contiguous()
        )

        sc_pre = self._obter_scratch_prefill_curto(L, device) if L <= LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4 else None
        q_rope = (
            sc_pre["qsa_q_rope"][:L]
            if sc_pre is not None
            else t.empty((L, QSA_HQ_QWEN4, QSA_D_QWEN4), dtype=t.bfloat16, device=device)
        )
        if precisa_iq:
            w_iqn = self.pesos_gpu[f"{p}.indexer.q_layernorm.weight"]
            w_iqn_c = (
                w_iqn
                if (w_iqn.dtype == t.bfloat16 and w_iqn.is_contiguous())
                else w_iqn.to(dtype=t.bfloat16).contiguous()
            )
            iq_rope = (
                sc_pre["qsa_iq_rope"][:L]
                if sc_pre is not None
                else t.empty((L, 4, 128), dtype=t.bfloat16, device=device)
            )
            w_iqn_ptr = int(w_iqn_c.data_ptr())
            iq_out_ptr = int(iq_rope.data_ptr())
        else:
            w_iqn_ptr = 0
            iq_out_ptr = 0

        rc_pre = lib.mk_qsa_prefill_norm_rope_scatter_bf16(
            qkv_c.data_ptr(),
            w_qn_c.data_ptr(),
            w_kn_c.data_ptr(),
            cos_c.data_ptr(),
            sin_c.data_ptr(),
            pags_i64.data_ptr(),
            q_rope.data_ptr(),
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            idx_qk_c.data_ptr(),
            w_iqn_ptr,
            0,
            iq_out_ptr,
            L,
            QSA_HQ_QWEN4,
            inicio_pos,
            0,
            stream,
        )
        if rc_pre != 0:
            raise RuntimeError(f"mk_qsa_prefill_norm_rope_scatter_bf16 failed with HIP code {rc_pre}")

        w_ikn_ptr = 0
        cos_pc_ptr = 0
        sin_pc_ptr = 0
        usar_tab_dir = 1
        w_ikn_c: Any = None
        cos_pc: Any = None
        sin_pc: Any = None
        if g_fim > g_ini:
            w_ikn = self.pesos_gpu[f"{p}.indexer.k_layernorm.weight"]
            w_ikn_c = (
                w_ikn
                if (w_ikn.dtype == t.bfloat16 and w_ikn.is_contiguous())
                else w_ikn.to(dtype=t.bfloat16).contiguous()
            )
            if posicoes_mrope_3d is None:
                max_pos_comp = max(0, (g_fim - 1) * RATIO_QSA + int(rope_deslocamento))
                if int(self._cos_cache.shape[0]) <= max_pos_comp or int(self._sin_cache.shape[0]) <= max_pos_comp:
                    raise ValueError(
                        f"cos_cache/sin_cache insufficient for pool_comp (max_pos={max_pos_comp}): "
                        f"cos={tuple(self._cos_cache.shape)}, sin={tuple(self._sin_cache.shape)}"
                    )
                cos_pc = (
                    self._cos_cache
                    if (self._cos_cache.dtype == t.bfloat16 and self._cos_cache.is_contiguous())
                    else self._cos_cache.to(dtype=t.bfloat16).contiguous()
                )
                sin_pc = (
                    self._sin_cache
                    if (self._sin_cache.dtype == t.bfloat16 and self._sin_cache.is_contiguous())
                    else self._sin_cache.to(dtype=t.bfloat16).contiguous()
                )
                usar_tab_dir = 1
            else:
                g_vec = t.arange(g_ini, g_fim, dtype=t.long, device=device)
                pos_comp_3d = posicoes_mrope_3d[:, g_vec * RATIO_QSA]
                if rope_deslocamento != 0:
                    pos_comp_3d = pos_comp_3d + int(rope_deslocamento)
                cos_pc_raw, sin_pc_raw = montar_cos_sin_mrope_3d(
                    pos_comp_3d,
                    self._cos_cache,
                    self._sin_cache,
                    mrope_section=mrope_section,
                    interleaved=mrope_interleaved,
                )
                if int(cos_pc_raw.shape[0]) < (g_fim - g_ini) or int(sin_pc_raw.shape[0]) < (g_fim - g_ini):
                    raise ValueError(
                        f"cos_pc/sin_pc 3D insufficient for n_grupos={g_fim - g_ini}: "
                        f"cos={tuple(cos_pc_raw.shape)}, sin={tuple(sin_pc_raw.shape)}"
                    )
                cos_pc = (
                    cos_pc_raw
                    if (cos_pc_raw.dtype == t.bfloat16 and cos_pc_raw.is_contiguous())
                    else cos_pc_raw.to(dtype=t.bfloat16).contiguous()
                )
                sin_pc = (
                    sin_pc_raw
                    if (sin_pc_raw.dtype == t.bfloat16 and sin_pc_raw.is_contiguous())
                    else sin_pc_raw.to(dtype=t.bfloat16).contiguous()
                )
                usar_tab_dir = 0
            w_ikn_ptr = int(w_ikn_c.data_ptr())
            cos_pc_ptr = int(cos_pc.data_ptr())
            sin_pc_ptr = int(sin_pc.data_ptr())

        rc_pc = lib.mk_qsa_prefill_pool_comp_cauda_bf16(
            raw_cache.data_ptr(),
            idx_qk_c.data_ptr(),
            w_ikn_ptr,
            cos_pc_ptr,
            sin_pc_ptr,
            pags_i64.data_ptr(),
            comp_cache.data_ptr(),
            g_ini,
            g_fim,
            inicio_pos,
            L,
            int(idx_qk_c.shape[1]),
            slot_ef,
            n_slots_raw,
            int(rope_deslocamento),
            usar_tab_dir,
            0,
            stream,
        )
        if rc_pc != 0:
            raise RuntimeError(f"mk_qsa_prefill_pool_comp_cauda_bf16 failed with HIP code {rc_pc}")

        if fim_pos <= LIMIAR_QSA_FLASH_CAUSAL:
            k_all = k_cache[pags_uso].view(-1, QSA_HKV_QWEN4, QSA_D_QWEN4)[:fim_pos]
            v_all = v_cache[pags_uso].view(-1, QSA_HKV_QWEN4, QSA_D_QWEN4)[:fim_pos]
            q_bh = q_rope.transpose(0, 1).unsqueeze(0)
            k_bh = k_all.transpose(0, 1).unsqueeze(0)
            v_bh = v_all.transpose(0, 1).unsqueeze(0)
            if inicio_pos == 0:
                attn = F.scaled_dot_product_attention(
                    q_bh, k_bh, v_bh, is_causal=True, scale=256.0 ** -0.5, enable_gqa=True
                )
                attn_3d = attn.squeeze(0)  # [16, L, 256]
                attn_lhd = attn_3d.transpose(0, 1)  # [L, 16, 256]
                if attn_lhd.is_contiguous():
                    attn_out = attn_lhd
                    attn_transposto = 0
                elif attn_3d.is_contiguous():
                    attn_out = attn_3d
                    attn_transposto = 1
                else:
                    attn_out = attn_lhd.contiguous()
                    attn_transposto = 0
            else:
                q_idx = t.arange(inicio_pos, fim_pos, device=device)[:, None]
                k_idx = t.arange(0, fim_pos, device=device)[None, :]
                attn = F.scaled_dot_product_attention(
                    q_bh, k_bh, v_bh, attn_mask=(k_idx <= q_idx), scale=256.0 ** -0.5, enable_gqa=True
                )
                attn_out = attn.squeeze(0).transpose(0, 1).contiguous()  # [L, 16, 256]
        else:
            n_comp_total = (fim_pos // RATIO_QSA + 3) & ~3  # o radix lê os escores em blocos de 4
            comp_all = comp_cache[pags_uso].view(-1, 128)[:n_comp_total]
            sc_pre_qsa = (
                self._obter_scratch_prefill_curto(L, device) if L <= LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4 else None
            )
            attn_out = (
                sc_pre_qsa["qsa_attn_out"][:L]
                if sc_pre_qsa is not None
                else t.empty((L, QSA_HQ_QWEN4, QSA_D_QWEN4), dtype=t.bfloat16, device=device)
            )
            k_top = min(BUDGET_QSA_GRUPOS, n_comp_total)

            # Caminho HIP 100% nativo (Indexer MFMA BF16 + Radix Top-512 1-passada + Atenção Esparsa MFMA 16x16x16):
            # ZERO `matmul + sum + masked_fill + torch.topk`, ZERO materialização de `k_sel`/`v_sel` na HBM3!
            stream = t.cuda.current_stream().cuda_stream
            pags_c = pags_i64
            # Prefill v11 (QSA 2-Pass Desacoplado): executa todos os sub-blocos do indexer primeiro
            # gravando `top_g_all [L, k_top]` (pico transitório de 64 MiB em chunk 16k), libera
            # `scores_scratch` antes da atenção e dispara 1 único `mk_qsa_atencao_esparsa_prefill_bf16`
            # cobrindo `nb = L` (validação em silício, sem alegações não medidas de PMC).
            sub_q = min(L, max(16, (128 * 1024 * 1024) // max(n_comp_total * 4, 1)))
            comp_c = comp_all if comp_all.is_contiguous() else comp_all.contiguous()
            iq_c = iq_rope if iq_rope.is_contiguous() else iq_rope.contiguous()
            scores_scratch = t.empty((sub_q, n_comp_total), dtype=t.float32, device=device)
            top_g_all = t.empty((L, k_top), dtype=t.int64, device=device)
            for q0 in range(0, L, sub_q):
                q1 = min(L, q0 + sub_q)
                nb = q1 - q0
                iq_sub = iq_c[q0:q1]
                top_g_sub = top_g_all[q0:q1]
                rc_idx = lib.mk_qsa_indexer_radix_top512(
                    iq_sub.data_ptr(),
                    comp_c.data_ptr(),
                    scores_scratch.data_ptr(),
                    top_g_sub.data_ptr(),
                    nb,
                    inicio_pos + q0,
                    n_comp_total,
                    k_top,
                    stream,
                )
                if rc_idx != 0:
                    raise RuntimeError(f"mk_qsa_indexer_radix_top512 failed with HIP code {rc_idx}")
            del scores_scratch
            q_c = q_rope if q_rope.is_contiguous() else q_rope.contiguous()
            usar_splitkv_curto = bool(L <= self._limites.qsa_splitkv_prefill_max_l
                and k_top >= 64)
            if usar_splitkv_curto:
                rc = lib.mk_qsa_atencao_esparsa_prefill_splitkv_bf16(
                    q_c.data_ptr(),
                    k_cache.data_ptr(),
                    v_cache.data_ptr(),
                    pags_c.data_ptr(),
                    top_g_all.data_ptr(),
                    self._buf_qsa_tmp_o.data_ptr(),
                    self._buf_qsa_tmp_ml.data_ptr(),
                    attn_out.data_ptr(),
                    L,
                    inicio_pos,
                    fim_pos,
                    k_top,
                    QSA_HQ_QWEN4,
                    0,
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(
                        f"mk_qsa_atencao_esparsa_prefill_splitkv_bf16 failed with HIP code {rc}"
                    )
            if not usar_splitkv_curto:
                rc = lib.mk_qsa_atencao_esparsa_prefill_bf16(
                    q_c.data_ptr(),
                    k_cache.data_ptr(),
                    v_cache.data_ptr(),
                    pags_c.data_ptr(),
                    top_g_all.data_ptr(),
                    attn_out.data_ptr(),
                    L,
                    inicio_pos,
                    fim_pos,
                    k_top,
                    QSA_HQ_QWEN4,
                    0,
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(f"mk_qsa_atencao_esparsa_prefill_bf16 failed with HIP code {rc}")
            del top_g_all

        qkv_g = (
            qkv
            if (qkv.dtype == t.bfloat16 and qkv.is_contiguous())
            else qkv.to(dtype=t.bfloat16).contiguous()
        )
        attn_g = (
            attn_out
            if (attn_out.dtype == t.bfloat16 and attn_out.is_contiguous())
            else attn_out.to(dtype=t.bfloat16).contiguous()
        )
        sc_pre_gate = (
            self._obter_scratch_prefill_curto(L, device) if L <= LIMIAR_SCRATCH_PREFILL_CURTO_QWEN4 else None
        )
        gated = (
            sc_pre_gate["qsa_gated"][:L]
            if sc_pre_gate is not None
            else t.empty((L, QSA_HQ_QWEN4 * QSA_D_QWEN4), dtype=t.bfloat16, device=device)
        )
        stream = t.cuda.current_stream().cuda_stream
        rc_gate = lib.mk_qsa_prefill_attn_gate_bf16(
            attn_g.data_ptr(),
            qkv_g.data_ptr(),
            gated.data_ptr(),
            L,
            QSA_HQ_QWEN4,
            int(qkv_g.shape[1]),
            attn_transposto,
            stream,
        )
        if rc_gate != 0:
            raise RuntimeError(f"mk_qsa_prefill_attn_gate_bf16 failed with HIP code {rc_gate}")
        return F.linear(gated, self.pesos_gpu[f"{p}.o_proj.weight"])

    def _aplicar_bloco_moe_q4(self, mixed: Any, *, prefixo_camada: str) -> Any:
        """Executa uma camada MoE Qwen4 (`E=256, topk=8, I=512` + shared expert BF16) via MFMA FP8 `*_q4`.

        @param mixed Entrada misturada pelo HC BF16 `[L, 2048]`.
        @param prefixo_camada Ex.: `'model.layers.0.mlp'` ou `'draft::model.layers.0.mlp'`.
        @return Saída combinada BF16 `[L, 2048]`.
        @llmdoc Usa limite apertado `max_blocos = min(R, (R // 64) + min(R, 256))` para evitar CTAs ociosas no decode.
        """
        t = self.torch
        F = t.nn.functional
        L = int(mixed.shape[0])
        device = mixed.device
        p = prefixo_camada

        # Caminho ultrarrápido de decode (`L <= 32`, `MAX_R_DEC = 256`) em `qwen4_decode_aux.so`:
        # ZERO `torch.bincount` (elimina 40+ syncs ocultos CPU↔GPU!) + projeção fundida `w_moe_rt_shgu [1281, 2048]`
        # + roteamento/agrupamento em 1 CTA LDS + Split-K×4 MFMA FP8 sem staging LDS de pesos!
        lib_dec = self._lib_dec
        lib = self._lib_hip
        if (
            L <= MAX_L_DEC
        ):
            stream = t.cuda.current_stream().cuda_stream
            mixed_c = mixed if mixed.is_contiguous() else mixed.contiguous()
            rt_shgu = F.linear(mixed_c, self.pesos_gpu[f"{p}.w_moe_rt_shgu"]).contiguous()
            sh_gu_view = rt_shgu[:, EXPERTS_QWEN4 + 1 :]
            b = self._buf_moe_dec
            sh_act = b["sh_act"][:L]
            saida_c = b["saida_acc"][:L]
            if (
                lib_dec.mk_q4_moe_rotear_silu_quant_a(
                    rt_shgu.data_ptr(),
                    b["tok_ord"].data_ptr(),
                    b["w_ord"].data_ptr(),
                    b["t_e"].data_ptr(),
                    b["t_m0"].data_ptr(),
                    b["t_cnt"].data_ptr(),
                    b["n_tar"].data_ptr(),
                    sh_gu_view.data_ptr(),
                    sh_act.data_ptr(),
                    mixed_c.data_ptr(),
                    b["mixed_fp8"].data_ptr(),
                    b["s_mixed"].data_ptr(),
                    L,
                    MOE_RT_SHGU_LINHAS,
                    MOE_RT_SHGU_LINHAS,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_moe_rotear_silu_quant_a failed")
            sh_down = F.linear(sh_act, self.pesos_gpu[f"{p}.shared_expert.down_proj.weight"]).contiguous()
            if (
                lib_dec.mk_q4_moe_shared_sigmoid_mul_f32(
                    sh_down.data_ptr(), rt_shgu.data_ptr(), saida_c.data_ptr(), L, MOE_RT_SHGU_LINHAS, stream
                )
                != 0
            ):
                raise RuntimeError("mk_q4_moe_shared_sigmoid_mul_f32 failed")
            R = L * TOPK_MOE_QWEN4
            w13_banco = self.pesos_gpu[f"{p}.experts.w13_weight"]
            s13_banco = self.pesos_gpu[f"{p}.experts.w13_weight_scale"]
            w2_banco = self.pesos_gpu[f"{p}.experts.w2_weight"]
            s2_banco = self.pesos_gpu[f"{p}.experts.w2_weight_scale"]
            usar_splitn8 = (
                L <= T_PASSO_LOOKUP_T8
            )
            if usar_splitn8:
                buf_inter_f32 = (
                    b["inter_f32"]
                    if (int(b["inter_f32"].shape[0]) >= R)
                    else b["parcial_rotas"]
                )
                if (
                    lib_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8(
                        b["mixed_fp8"].data_ptr(),
                        b["s_mixed"].data_ptr(),
                        b["tok_ord"].data_ptr(),
                        w13_banco.data_ptr(),
                        s13_banco.data_ptr(),
                        b["t_e"].data_ptr(),
                        b["t_m0"].data_ptr(),
                        b["t_cnt"].data_ptr(),
                        b["n_tar"].data_ptr(),
                        buf_inter_f32.data_ptr(),
                        b["inter_fp8"].data_ptr(),
                        b["s_inter"].data_ptr(),
                        R,
                        R,
                        stream,
                    )
                    != 0
                ):
                    raise RuntimeError("mk_q4_moe_decode_gate_up_splitn8_indireto_fp8 failed")
            elif (
                lib_dec.mk_q4_moe_decode_gate_up_indireto_fp8(
                    b["mixed_fp8"].data_ptr(),
                    b["s_mixed"].data_ptr(),
                    b["tok_ord"].data_ptr(),
                    w13_banco.data_ptr(),
                    s13_banco.data_ptr(),
                    b["t_e"].data_ptr(),
                    b["t_m0"].data_ptr(),
                    b["t_cnt"].data_ptr(),
                    b["n_tar"].data_ptr(),
                    b["inter_fp8"].data_ptr(),
                    b["s_inter"].data_ptr(),
                    R,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_moe_decode_gate_up_indireto_fp8 failed")
            if (
                lib_dec.mk_q4_moe_decode_down_scatter_fp8(
                    b["inter_fp8"].data_ptr(),
                    b["s_inter"].data_ptr(),
                    w2_banco.data_ptr(),
                    s2_banco.data_ptr(),
                    b["tok_ord"].data_ptr(),
                    b["w_ord"].data_ptr(),
                    b["t_e"].data_ptr(),
                    b["t_m0"].data_ptr(),
                    b["t_cnt"].data_ptr(),
                    b["n_tar"].data_ptr(),
                    b["parcial_rotas"].data_ptr(),
                    saida_c.data_ptr(),
                    R,
                    L,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_moe_decode_down_scatter_fp8 failed")
            return saida_c.to(dtype=t.bfloat16)

        # 1. Router + shared_expert_gate + shared_expert.gate_up_proj fundidos em 1 única GEMM `[L, 1281]`.
        rt_shgu = F.linear(mixed, self.pesos_gpu[f"{p}.w_moe_rt_shgu"])

        lib = self._lib_hip

        R = L * TOPK_MOE_QWEN4
        bufs_moe = self._scratch_moe
        precisa_recriar = bufs_moe.get("cap_r", 0) < R or bufs_moe.get("device") != device
        if bufs_moe.get("cap_l", 0) < L:
            precisa_recriar = True
        if precisa_recriar:
            cap_l = max(L, CHUNK_PREFILL_QWEN4)
            cap_r = max(R, CHUNK_PREFILL_QWEN4 * TOPK_MOE_QWEN4)
            cap_blk = (cap_r // 64) + EXPERTS_QWEN4 + 1
            bufs_moe["cap_l"] = cap_l
            bufs_moe["cap_r"] = cap_r
            bufs_moe["device"] = device
            bufs_moe["sh_act"] = t.empty((cap_l, INTERMEDIARIO_MOE_QWEN4), dtype=t.bfloat16, device=device)
            bufs_moe["mixed_fp8"] = t.empty((cap_l, OCULTO_QWEN4), dtype=t.uint8, device=device)
            bufs_moe["s_mixed"] = t.empty((cap_l, OCULTO_QWEN4 // 128), dtype=t.float32, device=device)
            bufs_moe["inter_fp8"] = t.empty((cap_r, INTERMEDIARIO_MOE_QWEN4), dtype=t.uint8, device=device)
            bufs_moe["s_inter"] = t.empty((cap_r, INTERMEDIARIO_MOE_QWEN4 // 128), dtype=t.float32, device=device)
            bufs_moe["t_e"] = t.empty((cap_blk,), dtype=t.int32, device=device)
            bufs_moe["t_m0"] = t.empty((cap_blk,), dtype=t.int32, device=device)
            bufs_moe["t_cnt"] = t.empty((cap_blk,), dtype=t.int32, device=device)
            bufs_moe["n_tar"] = t.empty((1,), dtype=t.int32, device=device)
            bufs_moe.update(
                placa_ativa().buffers_moe_prefill(t, cap_l, OCULTO_QWEN4, device, rotas=TOPK_MOE_QWEN4, especialistas=EXPERTS_QWEN4)
            )

        stream = t.cuda.current_stream().cuda_stream
        rt_shgu_c = (
            rt_shgu
            if (rt_shgu.dtype == t.bfloat16 and rt_shgu.is_contiguous())
            else rt_shgu.to(dtype=t.bfloat16).contiguous()
        )
        placa_ativa().rotear_moe_prefill(lib, bufs_moe, rt_shgu_c, rotas=TOPK_MOE_QWEN4, especialistas=EXPERTS_QWEN4, stream=stream)

        # 2. Shared expert BF16 (`I_shared = 512`): fundido em HIP ABI v5 no caminho GPU; PyTorch eager em CPU/fallback.
        stream = t.cuda.current_stream().cuda_stream
        if rt_shgu_c is None:
            rt_shgu_c = (
                rt_shgu
                if (rt_shgu.dtype == t.bfloat16 and rt_shgu.is_contiguous())
                else rt_shgu.to(dtype=t.bfloat16).contiguous()
            )
        sh_gu_view = rt_shgu_c[:, EXPERTS_QWEN4 + 1 :]
        sh_act_buf = bufs_moe.get("sh_act") if bufs_moe.get("device") == device else None
        if sh_act_buf is not None and int(sh_act_buf.shape[0]) >= L:
            sh_act = sh_act_buf[:L]
        else:
            sh_act = t.empty((L, INTERMEDIARIO_MOE_QWEN4), dtype=t.bfloat16, device=device)
        rc_silu = lib.mk_moe_prefill_shared_silu_mul_bf16(
            sh_gu_view.data_ptr(),
            sh_act.data_ptr(),
            L,
            INTERMEDIARIO_MOE_QWEN4,
            int(rt_shgu_c.shape[1]),
            stream,
        )
        if rc_silu != 0:
            raise RuntimeError(f"mk_moe_prefill_shared_silu_mul_bf16 failed with HIP code {rc_silu}")
        sh_down = F.linear(sh_act, self.pesos_gpu[f"{p}.shared_expert.down_proj.weight"])

        # 3. Experts roteados FP8 MFMA agrupado direto sobre `shuffle16x16` (ZERO sync CPU-GPU!).
        w13_banco = self.pesos_gpu[f"{p}.experts.w13_weight"]
        s13_banco = self.pesos_gpu[f"{p}.experts.w13_weight_scale"]
        w2_banco = self.pesos_gpu[f"{p}.experts.w2_weight"]
        s2_banco = self.pesos_gpu[f"{p}.experts.w2_weight_scale"]

        ordem = placa_ativa().ordenar_moe_prefill(
            t, lib, bufs_moe, L, rotas=TOPK_MOE_QWEN4, especialistas=EXPERTS_QWEN4, stream=t.cuda.current_stream().cuda_stream
        )

        max_blocos = max(1, min(R, (R // 64) + min(R, EXPERTS_QWEN4)))
        bufs = bufs_moe
        stream = t.cuda.current_stream().cuda_stream
        mixed_c = mixed if mixed.is_contiguous() else mixed.contiguous()

        if (
            lib.mk_moe_quant_a_1x128_fp8(
                mixed_c.data_ptr(),
                bufs["mixed_fp8"].data_ptr(),
                bufs["s_mixed"].data_ptr(),
                L,
                OCULTO_QWEN4,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_moe_quant_a_1x128_fp8 failed")


        sh_down_c = (
            sh_down
            if (sh_down.dtype == t.bfloat16 and sh_down.is_contiguous())
            else sh_down.to(dtype=t.bfloat16).contiguous()
        )
        out_bf16 = t.empty((L, OCULTO_QWEN4), dtype=t.bfloat16, device=device)

        placa_ativa().saida_moe_prefill(
            lib,
            bufs,
            (w13_banco, s13_banco, w2_banco, s2_banco),
            ordem,
            sh_down_c,
            rt_shgu_c,
            out_bf16,
            qwen4=True,
            especialistas=EXPERTS_QWEN4,
            max_blocos=max_blocos,
            stream=stream,
        )
        return out_bf16


    def _executar_camada_draft_mtp_q4(
        self,
        x_hidden: Any,
        ids_entrada: Any,
        *,
        inicio_pos: int,
        paginas_slot: Any,
        inputs_embeds: Any = None,
        inputs_embeds_offset: int = 0,
        posicoes_mrope_3d: Any = None,
        rope_deslocamento: int = 1,
        mrope_section: tuple[int, int, int] = (11, 11, 10),
        mrope_interleaved: bool = True,
        slot: int = 0,
    ) -> tuple[Any, Any]:
        """Executa 1 passada da camada draft `mtp.layers.0` Qwen4 (prólogo + QSA + MoE + mixer final).

        @param x_hidden Hidden HC BF16 `[L, 8192]` vindo do target ou da passada anterior do draft.
        @param ids_entrada Tensor `long` `[L]` na GPU com os tokens deslocados (`+1`).
        @param inicio_pos Posição lógica inicial no KV cache do draft (RoPE usa `pos + rope_deslocamento`).
        @param paginas_slot Tensor GPU `int64` `[n_paginas]` do slot.
        @param inputs_embeds Embeddings opcionais `[L, 2048]` BF16 já mesclados (multimodal).
        @param posicoes_mrope_3d Tensor opcional `[3, >= inicio_pos + L]` com posições 3D M-RoPE.
        @param rope_deslocamento Deslocamento RoPE do draft (`1` padrão; `1 + mrope_delta` em decode multimodal).
        @param mrope_section Seções `(t, h, w)` do M-RoPE.
        @param mrope_interleaved Se `True`, usa intercalação `T, H, W, ...`.
        @return Tupla `(x_draft [L, 8192] BF16, mixed_ultimo [1, 2048] BF16)`.
        """
        t = self.torch
        F = t.nn.functional
        L = int(x_hidden.shape[0])

        if inputs_embeds is not None:
            emb = inputs_embeds.to(device=x_hidden.device, dtype=t.bfloat16)
        else:
            emb = self.pesos_gpu["model.embed_tokens.weight"][ids_entrada]
        e_n = _gemma_rmsnorm(t, emb, self.pesos_gpu["draft::mtp.pre_fc_norm_embedding.weight"])
        e_fc = F.linear(e_n, self.pesos_gpu["draft::mtp.fc_embedding.weight"])

        # `pre_fc_norm_hidden` normaliza sobre os 8192 elementos inteiros (um grupo único!).
        h_n = _gemma_rmsnorm(t, x_hidden, self.pesos_gpu["draft::mtp.pre_fc_norm_hidden.weight"])
        h_fc = F.linear(
            h_n.view(L * HC_RAMOS, OCULTO_QWEN4), self.pesos_gpu["draft::mtp.fc_hidden.weight"]
        ).view(L, HC_RAMOS, OCULTO_QWEN4)
        x_d = (h_fc.float() + e_fc.float().unsqueeze(1)).to(dtype=t.bfloat16).view(L, HC_LARGURA_QWEN4)

        pa = "draft::model.layers.0.attn_hyper_connection"
        mixed_a, raw_a = self._hc_misturar_q4(
            x_d,
            self.pesos_gpu[f"{pa}.hc_norm.weight"],
            self.pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
            self.pesos_gpu[f"{pa}.block_inject_weight.weight"],
        )
        out_a = self._aplicar_bloco_qsa_q4(
            mixed_a,
            prefixo_camada="draft::model.layers.0.self_attn",
            inicio_pos=inicio_pos,
            paginas_slot=paginas_slot,
            rope_deslocamento=rope_deslocamento,
            posicoes_mrope_3d=posicoes_mrope_3d,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            slot=slot,
        )
        pm = "draft::model.layers.0.mlp_hyper_connection"
        x_d, normed_m_d = self._hc_injetar_e_norm_q4(
            x_d, out_a, raw_a, self.pesos_gpu[f"{pm}.hc_norm.weight"]
        )
        if normed_m_d is not None:
            mixed_m, raw_m = self._hc_misturar_q4(
                x_d,
                self.pesos_gpu[f"{pm}.hc_norm.weight"],
                self.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
                self.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
                self.pesos_gpu[f"{pm}.block_inject_weight.weight"],
                normed_precomputado=normed_m_d,
            )
            del normed_m_d
        else:
            mixed_m, raw_m = self._hc_misturar_q4(
                x_d,
                self.pesos_gpu[f"{pm}.hc_norm.weight"],
                self.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
                self.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
                self.pesos_gpu[f"{pm}.block_inject_weight.weight"],
            )
        out_m = self._aplicar_bloco_moe_q4(mixed_m, prefixo_camada="draft::model.layers.0.mlp")
        x_d = self._hc_injetar_q4(x_d, out_m, raw_m)

        pf = "draft::model.hyper_connection_mixer"
        mixed_f, _ = self._hc_misturar_q4(
            x_d[-1:],
            self.pesos_gpu[f"{pf}.hc_norm.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_up.weight"],
            None,
        )
        return x_d, mixed_f

    # =============================================================================================
    # CAMINHO RÁPIDO DE DECODE FUNDIDO + CAPTURA DE HIP GRAPH (`torch.cuda.CUDAGraph`, BF16/FP32)
    # =============================================================================================

    def _hc_misturar_decode_rapido(
        self,
        x: Any,
        w_norm: Any,
        w_down: Any,
        w_up: Any,
        w_inject: Any | None,
        L: int,
        stream: int,
        *,
        mixed_out_buf: Any | None = None,
    ) -> tuple[Any, Any | None]:
        """Executa HC mix + projeção `w_inject` fundidos em exatamente 2 kernels HIP dedicados (CUDAGraph-safe).

        @param x Resíduo HC BF16 `[L, 8192]` contíguo.
        @param w_norm Peso Gemma RMSNorm `[8192]`.
        @param w_down Peso down `[256, 8192]`.
        @param w_up Peso up `[8192, 256]`.
        @param w_inject Peso `block_inject_weight` `[4, 8192]` ou `None` (mixer final).
        @param L Tamanho fixo do passo (`1..32`).
        @param stream Ponteiro `hipStream_t` da stream ativa (inclusive durante captura de grafo).
        @param mixed_out_buf Buffer opcional BF16 `[L, 2048]` de destino direto (elimina `copy_` em `mixed_final`).
        @return Tupla `(mixed [L, 2048], raw_inject [L, 4] ou None)`.
        @llmdoc Executa `mk_q4_hc_norm_down_silu_bf16` + `mk_q4_hc_up_mix_inject_bf16` em todo `1 <= L <= 32`.
        """
        lib_dec = self._lib_dec
        normed = self._buf_hc_normed[:L]
        down = self._buf_hc_down[:L]
        mixed = mixed_out_buf if mixed_out_buf is not None else self._buf_hc_mixed[:L]
        parcial_ptr = int(self._buf_hc_parcial_down.data_ptr()) if L >= 2 else 0

        if (
            lib_dec.mk_q4_hc_norm_down_silu_bf16(
                x.data_ptr(),
                w_norm.data_ptr(),
                w_down.data_ptr(),
                normed.data_ptr(),
                down.data_ptr(),
                parcial_ptr,
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_hc_norm_down_silu_bf16 failed")
        if w_inject is not None:
            raw_inj = self._buf_hc_raw_inj[:L]
            if (
                lib_dec.mk_q4_hc_up_mix_inject_bf16(
                    normed.data_ptr(),
                    down.data_ptr(),
                    parcial_ptr,
                    w_up.data_ptr(),
                    w_inject.data_ptr(),
                    mixed.data_ptr(),
                    raw_inj.data_ptr(),
                    L,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_hc_up_mix_inject_bf16 failed")
            return mixed, raw_inj
        if (
            lib_dec.mk_q4_hc_up_mix_inject_bf16(
                normed.data_ptr(),
                down.data_ptr(),
                parcial_ptr,
                w_up.data_ptr(),
                0,
                mixed.data_ptr(),
                0,
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_hc_up_mix_inject_bf16 failed")
        return mixed, None

    def _aplicar_ple_camada1_decode_rapido(self, x: Any, s: int, L: int, stream: int) -> None:
        """Executa a camada 1 PLE Engram inteiramente na GPU em buffers estáticos (CUDAGraph-safe, agnóstico a slot).

        @param x Resíduo HC BF16 `[L, 8192]` atualizado in-place.
        @param s Índice do slot ativo (`0..vagas-1`; usado apenas se `_buf_ple_conv_ptrs_b1_gpu` não estiver presente).
        @param L Tamanho do passo (`1..8`).
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @return None
        @llmdoc Usa `mk_q4_ple_decode_batched_bf16(B=1, T=L)` lendo `_buf_ple_conv_ptrs_b1_gpu` para manter o HIP
                Graph `B=1` 100% agnóstico a slot; grava `ent_ple_conv` `[8192, 9 + L]` para rollback exato.
        """
        lib = self._lib_hip
        lib_dec = self._lib_dec
        p = "model.layers.1.ple"
        emb = self._buf_ple_emb[:L]
        if (
            lib.mk_ple_hash_gather_dequant_bf16_q4(
                self._buf_ids_ple_ext_gpu.data_ptr(),
                self.tabela_ple_gpu.data_ptr(),
                self._lut_ple_bf16.data_ptr(),
                self.pesos_gpu[f"{p}.layer_multipliers"].data_ptr(),
                self.pesos_gpu[f"{p}.ngram_heads_vocab_sizes"].data_ptr(),
                self.pesos_gpu[f"{p}.ngram_heads_offsets"].data_ptr(),
                emb.data_ptr(),
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_ple_hash_gather_dequant_bf16_q4 failed")
        key, val = self._executar_gemm_skinny_duplo_bf16(
            emb,
            self.pesos_gpu[f"{p}.key_proj.weight"],
            self.pesos_gpu[f"{p}.value_proj.weight"],
            self._buf_ple_key,
            self._buf_ple_val,
            stream,
            "PLE key+val",
            fallback_skinny=False,
        )
        gated = self._buf_ple_gated[:L]
        ent_conv = self._buf_ent_ple_conv.view(-1)[: HC_LARGURA_QWEN4 * (9 + L)]
        ple_ptrs_b1 = self._buf_ple_conv_ptrs_b1_gpu
        if (
            lib_dec.mk_q4_ple_decode_batched_bf16(
                x.data_ptr(),
                key.data_ptr(),
                val.data_ptr(),
                self.pesos_gpu[f"{p}.norm_key.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.norm_query.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.norm_conv.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.conv1d.weight"].data_ptr(),
                ple_ptrs_b1.data_ptr(),
                gated.data_ptr(),
                ent_conv.data_ptr(),
                1,
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_ple_decode_batched_bf16 (B=1) failed")
        return

    def _aplicar_qsa_decode_rapido(
        self,
        mixed: Any,
        *,
        prefixo_camada: str,
        pos_ptr_gpu: Any,
        rope_deslocamento: int,
        L: int,
        eh_longo: bool,
        stream: int,
        rope_delta_ptr_gpu: Any = None,
        x_hc_injetar: Any = None,
        raw_inject: Any = None,
    ) -> Any:
        """Executa uma camada QSA de decode invariante à posição `pos_ptr_gpu` e `rope_delta_ptr_gpu` (CUDAGraph-safe).

        @param mixed Entrada misturada pelo HC BF16 `[L, 2048]`.
        @param prefixo_camada Ex.: `'model.layers.3.self_attn'` ou `'draft::model.layers.0.self_attn'`.
        @param pos_ptr_gpu Tensor GPU `int32 [1]` contendo `inicio_pos`.
        @param rope_deslocamento Deslocamento base assinado (`0` target, `1` draft, ou `mrope_delta` quando sem ponteiro).
        @param L Tamanho fixo do passo (`1..8`).
        @param eh_longo Se `False`, usa atenção densa; se `True`, usa indexer paginado Radix Top-512 + Split-KV
               esparsa (`fim_pos > 2048` até 1M).
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @param rope_delta_ptr_gpu Tensor GPU opcional `int32 [1]` contendo `mrope_delta` (somado a `rope_deslocamento`
               na GPU para reusar o mesmo HIP Graph em qualquer `mrope_delta` negativo, zero ou positivo).
        @param x_hc_injetar Quando informado junto com `raw_inject`, funde `o_proj + hc_injetar` in-place via
               `mk_q4_out_proj_hc_injetar_bf16` e retorna `None`.
        @param raw_inject Logits de injeção HC BF16 `[L, 4]` para fusão com `o_proj`.
        @return Saída `o_proj` BF16 `[L, 2048]` ou `None` quando fundido in-place em `x_hc_injetar`.
        @llmdoc Zero cópia de `k_cache`/`v_cache`/`comp_cache`, zero máscara booleana e epílogo `* sigmoid(gate)`
                fundido; suporta `rope_desl` assinado (`int32`) e clampeia em `[0, max_rope_pos - 1]`. Split-KV
                preservado em `eh_longo=True`.
        """
        F = self.torch.nn.functional
        lib_dec = self._lib_dec
        p = prefixo_camada

        qkv, idx_qk = self._executar_gemm_skinny_duplo_bf16(
            mixed,
            self.pesos_gpu[f"{p}.qkv_proj.weight"],
            self.pesos_gpu[f"{p}.indexer.index_qk_proj.weight"],
            self._buf_qsa_qkv,
            self._buf_qsa_idx_qk,
            stream,
            "QSA qkv+idx",
            fallback_skinny=True,
        )

        k_cache = self.estados_gpu[f"{p}.k_cache"]
        v_cache = self.estados_gpu[f"{p}.v_cache"]
        raw_cache = self.estados_gpu[f"{p}.raw_key_cache"]
        comp_cache = self.estados_gpu[f"{p}.compressed_key_cache"]
        rope_delta_ptr = int(rope_delta_ptr_gpu.data_ptr()) if rope_delta_ptr_gpu is not None else 0
        max_rope_pos = int(self._cos_cache.shape[0])

        if (
            lib_dec.mk_q4_qsa_norm_rope_scatter_pool_cauda_bf16(
                qkv.data_ptr(),
                idx_qk.data_ptr(),
                self.pesos_gpu[f"{p}.q_norm.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.k_norm.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.indexer.q_layernorm.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.indexer.k_layernorm.weight"].data_ptr(),
                self._cos_cache.data_ptr(),
                self._sin_cache.data_ptr(),
                self._buf_paginas_gpu.data_ptr(),
                pos_ptr_gpu.data_ptr(),
                rope_delta_ptr,
                self._buf_qsa_q_rope.data_ptr(),
                self._buf_qsa_iq_rope.data_ptr(),
                k_cache.data_ptr(),
                v_cache.data_ptr(),
                raw_cache.data_ptr(),
                comp_cache.data_ptr(),
                int(rope_deslocamento),
                max_rope_pos,
                L,
                self._buf_slot_id_b1_gpu.data_ptr(),
                int(raw_cache.shape[0]),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_qsa_norm_rope_scatter_pool_cauda_bf16 failed")

        if eh_longo:
            if (
                lib_dec.mk_q4_qsa_indexer_paginado_top512(
                    self._buf_qsa_iq_rope.data_ptr(),
                    comp_cache.data_ptr(),
                    self._buf_paginas_gpu.data_ptr(),
                    pos_ptr_gpu.data_ptr(),
                    self._buf_qsa_scores.data_ptr(),
                    self._buf_qsa_top_g.data_ptr(),
                    L,
                    self._g_stride_qsa,
                    BUDGET_QSA_GRUPOS,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_qsa_indexer_paginado_top512 failed")

        if (
            lib_dec.mk_q4_qsa_atencao_decode_splitkv_bf16(
                self._buf_qsa_q_rope.data_ptr(),
                k_cache.data_ptr(),
                v_cache.data_ptr(),
                self._buf_paginas_gpu.data_ptr(),
                self._buf_qsa_top_g.data_ptr() if eh_longo else 0,
                pos_ptr_gpu.data_ptr(),
                qkv.data_ptr(),
                self._buf_qsa_tmp_o.data_ptr(),
                self._buf_qsa_tmp_ml.data_ptr(),
                self._buf_qsa_gated.data_ptr(),
                L,
                BUDGET_QSA_GRUPOS if eh_longo else 0,
                1 if eh_longo else 0,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_qsa_atencao_decode_splitkv_bf16 failed")

        if x_hc_injetar is not None and raw_inject is not None:
            self._executar_out_proj_hc_injetar_q4(
                self._buf_qsa_gated,
                self.pesos_gpu[f"{p}.o_proj.weight"],
                raw_inject,
                x_hc_injetar,
                L,
                stream,
                "QSA",
            )
            return None

        return F.linear(self._buf_qsa_gated[:L], self.pesos_gpu[f"{p}.o_proj.weight"])

    def _aplicar_moe_e_injetar_decode_rapido(
        self,
        x: Any,
        mixed: Any,
        raw_inject: Any,
        *,
        prefixo_camada: str,
        L: int,
        stream: int,
    ) -> None:
        """Executa camada MoE de decode (`L <= 32`, `MAX_R_DEC = 256`) + injeção residual HC in-place (CUDAGraph-safe).

        @param x Resíduo HC BF16 `[L, 8192]` atualizado in-place.
        @param mixed Entrada misturada pelo HC BF16 `[L, 2048]`.
        @param raw_inject Logits de injeção HC `[L, 4]` BF16.
        @param prefixo_camada Ex.: `'model.layers.0.mlp'` ou `'draft::model.layers.0.mlp'`.
        @param L Tamanho fixo do passo (`1..32`).
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @return None
        @llmdoc Funde `router + shared_gate + shared_gu` numa única GEMM `w_moe_rt_shgu [1281, 2048]`, funde
                `rotear_agrupar || (sh_silu + quant_a FP8)` no macro-kernel heterogêneo
                `mk_q4_moe_rotear_silu_quant_a` e substitui `F.linear(sh_down) + shared_sigmoid + moe_down_reduce +
                hc_injetar` pelo kernel MFMA único `mk_q4_moe_shared_down_reduce_hc_injetar_bf16`
                (5 lançamentos/camada em ABI v10, 0 `atomicAdd`, 0 `bincount`).
        """
        lib_dec = self._lib_dec
        p = prefixo_camada
        b = self._buf_moe_dec

        rt_shgu = self._executar_gemm_skinny_bf16(
            mixed,
            self.pesos_gpu[f"{p}.w_moe_rt_shgu"],
            b["rt_shgu"],
            stream,
            "MoE rt_shgu",
        )
        sh_gu_view = rt_shgu[:, EXPERTS_QWEN4 + 1 :]
        sh_act = b["sh_act"][:L]

        if (
            lib_dec.mk_q4_moe_rotear_silu_quant_a(
                rt_shgu.data_ptr(),
                b["tok_ord"].data_ptr(),
                b["w_ord"].data_ptr(),
                b["t_e"].data_ptr(),
                b["t_m0"].data_ptr(),
                b["t_cnt"].data_ptr(),
                b["n_tar"].data_ptr(),
                sh_gu_view.data_ptr(),
                sh_act.data_ptr(),
                mixed.data_ptr(),
                b["mixed_fp8"].data_ptr(),
                b["s_mixed"].data_ptr(),
                L,
                MOE_RT_SHGU_LINHAS,
                MOE_RT_SHGU_LINHAS,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_moe_rotear_silu_quant_a failed")

        R = L * TOPK_MOE_QWEN4
        usar_down_f32_fundido = L <= self._limites.qwen4_moe_sn16_max_l
        if usar_down_f32_fundido:
            if (
                lib_dec.mk_q4_moe_decode_gate_up_splitn8_indireto_fp8(
                    b["mixed_fp8"].data_ptr(),
                    b["s_mixed"].data_ptr(),
                    b["tok_ord"].data_ptr(),
                    self.pesos_gpu[f"{p}.experts.w13_weight"].data_ptr(),
                    self.pesos_gpu[f"{p}.experts.w13_weight_scale"].data_ptr(),
                    b["t_e"].data_ptr(),
                    b["t_m0"].data_ptr(),
                    b["t_cnt"].data_ptr(),
                    b["n_tar"].data_ptr(),
                    b["inter_f32"].data_ptr(),
                    0,
                    0,
                    R,
                    R,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_moe_decode_gate_up_splitn8_indireto_fp8 failed")
        elif (
            lib_dec.mk_q4_moe_decode_gate_up_indireto_fp8(
                b["mixed_fp8"].data_ptr(),
                b["s_mixed"].data_ptr(),
                b["tok_ord"].data_ptr(),
                self.pesos_gpu[f"{p}.experts.w13_weight"].data_ptr(),
                self.pesos_gpu[f"{p}.experts.w13_weight_scale"].data_ptr(),
                b["t_e"].data_ptr(),
                b["t_m0"].data_ptr(),
                b["t_cnt"].data_ptr(),
                b["n_tar"].data_ptr(),
                b["inter_fp8"].data_ptr(),
                b["s_inter"].data_ptr(),
                R,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_moe_decode_gate_up_indireto_fp8 failed")
        if usar_down_f32_fundido:
            if (
                lib_dec.mk_q4_moe_decode_down_scatter_rotas_f32_fp8(
                    b["inter_f32"].data_ptr(),
                    self.pesos_gpu[f"{p}.experts.w2_weight"].data_ptr(),
                    self.pesos_gpu[f"{p}.experts.w2_weight_scale"].data_ptr(),
                    b["w_ord"].data_ptr(),
                    b["t_e"].data_ptr(),
                    b["t_m0"].data_ptr(),
                    b["t_cnt"].data_ptr(),
                    b["n_tar"].data_ptr(),
                    b["parcial_rotas"].data_ptr(),
                    R,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_moe_decode_down_scatter_rotas_f32_fp8 failed")
        elif (
            lib_dec.mk_q4_moe_decode_down_scatter_rotas_fp8(
                b["inter_fp8"].data_ptr(),
                b["s_inter"].data_ptr(),
                self.pesos_gpu[f"{p}.experts.w2_weight"].data_ptr(),
                self.pesos_gpu[f"{p}.experts.w2_weight_scale"].data_ptr(),
                b["w_ord"].data_ptr(),
                b["t_e"].data_ptr(),
                b["t_m0"].data_ptr(),
                b["t_cnt"].data_ptr(),
                b["n_tar"].data_ptr(),
                b["parcial_rotas"].data_ptr(),
                R,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_moe_decode_down_scatter_rotas_fp8 failed")
        if (
            lib_dec.mk_q4_moe_shared_down_reduce_hc_injetar_bf16(
                sh_act.data_ptr(),
                self.pesos_gpu[f"{p}.shared_expert.down_proj.weight"].data_ptr(),
                rt_shgu.data_ptr(),
                b["tok_ord"].data_ptr(),
                b["parcial_rotas"].data_ptr(),
                raw_inject.data_ptr(),
                x.data_ptr(),
                MOE_RT_SHGU_LINHAS,
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_moe_shared_down_reduce_hc_injetar_bf16 failed")

    def _corpo_target_decode_rapido(
        self,
        s: int,
        L: int,
        eh_longo: bool,
        salvar_logits_t1: bool,
        *,
        usar_logits_hip: bool = False,
        taps_dflash2_dest: Any = None,
        pular_lm_head: bool = False,
    ) -> None:
        """Corpo completo das 40 camadas + `lm_head` do target para captura/replay de HIP Graph (`L = 1..8`).

        @param s Índice do slot ativo (`0..vagas-1`).
        @param L Número de tokens do passo (`1`, `4` ou `5..8`).
        @param eh_longo `False` para QSA denso (`fim_pos <= 2048`); `True` para esparso Radix Top-512 (`> 2048`).
        @param salvar_logits_t1 Se `True` (`temperatura > 0`, `L in (1..8)`), copia os `L` logits para
                                `self._buf_logits_t1[:L]`; se `False`, grava `argmax` em `self._buf_alvos_i32_gpu[:L]`.
        @return None
        @llmdoc Zero sync CPU↔GPU, zero alocação fora do caching allocator e 100% invariante a `pos_atual`.
        """
        t = self.torch
        F = t.nn.functional
        stream = t.cuda.current_stream().cuda_stream

        emb_peso = self.pesos_gpu["model.embed_tokens.weight"]
        x = self._buf_x_target_final[:L]
        if (
            self._lib_dec.mk_q4_embed_broadcast_hc_bf16(
                self._buf_ids_target_gpu.data_ptr(),
                emb_peso.data_ptr(),
                x.data_ptr(),
                L,
                int(emb_peso.shape[0]),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_embed_broadcast_hc_bf16 (target) failed")


        for camada in range(NUM_CAMADAS_QWEN4):
            if camada == 1:
                self._aplicar_ple_camada1_decode_rapido(x, s, L, stream)

            pa = f"model.layers.{camada}.attn_hyper_connection"
            mixed_a, raw_a = self._hc_misturar_decode_rapido(
                x,
                self.pesos_gpu[f"{pa}.hc_norm.weight"],
                self.pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
                self.pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
                self.pesos_gpu[f"{pa}.block_inject_weight.weight"],
                L,
                stream,
            )
            if taps_dflash2_dest is not None:
                idx_tap_df = self._dflash2_mapa_camadas.get(camada)
                if idx_tap_df is not None:
                    self._dflash2_motor.copiar_tap_mixed_a(
                        mixed_a, taps_dflash2_dest, idx_tap_df, stream_ptr=stream
                    )

            if camada in CAMADAS_QSA_QWEN4:
                self._aplicar_qsa_decode_rapido(
                    mixed_a,
                    prefixo_camada=f"model.layers.{camada}.self_attn",
                    pos_ptr_gpu=self._buf_pos_gpu,
                    rope_deslocamento=0,
                    L=L,
                    eh_longo=eh_longo,
                    stream=stream,
                    rope_delta_ptr_gpu=self._buf_mrope_delta_gpu,
                    x_hc_injetar=x,
                    raw_inject=raw_a,
                )
            else:
                idx_gdn = MAPA_INDICE_GDN_QWEN4[camada]
                pg = f"model.layers.{camada}.linear_attn"
                qkvzba_dst = self._buf_qkvzba_gdn_all[idx_gdn, :L]
                self._executar_gemm_skinny_bf16(
                    mixed_a,
                    self.pesos_gpu[f"{pg}.in_proj_qkvzba.weight"],
                    qkvzba_dst,
                    stream,
                    "GDN in_proj",
                )

                gated_gdn = self._buf_gdn_gated[:L]
                if (
                    self._lib_dec.mk_q4_gdn_passo_fundido_replay_bf16(
                        qkvzba_dst.data_ptr(),
                        self._buf_gdn_conv_ptrs_b1_gpu[idx_gdn].data_ptr(),
                        self._buf_gdn_s_ptrs_b1_gpu[idx_gdn].data_ptr(),
                        self._buf_slot_id_b1_gpu.data_ptr(),
                        self._dev_gdn_replay_n.data_ptr(),
                        self._dev_gdn_buf_idx.data_ptr(),
                        self._gdn_replay_buf_all[idx_gdn].data_ptr(),
                        self.pesos_gpu[f"{pg}.conv1d.weight"].data_ptr(),
                        self.pesos_gpu[f"{pg}.A_log"].data_ptr(),
                        self.pesos_gpu[f"{pg}.dt_bias"].data_ptr(),
                        self.pesos_gpu[f"{pg}.norm.weight"].data_ptr(),
                        gated_gdn.data_ptr(),
                        int(getattr(self, "_gdn_replay_n_vagas", self.vagas + 1)),
                        int(getattr(self, "_gdn_replay_t_cap", T_PASSO_LOOKUP_T8)),
                        1,
                        L,
                        0,
                        stream,
                    )
                    != 0
                ):
                    raise RuntimeError("mk_q4_gdn_passo_fundido_replay_bf16 (B=1) failed")
                self._executar_out_proj_hc_injetar_q4(
                    gated_gdn,
                    self.pesos_gpu[f"{pg}.out_proj.weight"],
                    raw_a,
                    x,
                    L,
                    stream,
                    "GDN",
                )

            pm = f"model.layers.{camada}.mlp_hyper_connection"
            mixed_m, raw_m = self._hc_misturar_decode_rapido(
                x,
                self.pesos_gpu[f"{pm}.hc_norm.weight"],
                self.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
                self.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
                self.pesos_gpu[f"{pm}.block_inject_weight.weight"],
                L,
                stream,
            )
            self._aplicar_moe_e_injetar_decode_rapido(
                x,
                mixed_m,
                raw_m,
                prefixo_camada=f"model.layers.{camada}.mlp",
                L=L,
                stream=stream,
            )

        pf = "model.hyper_connection_mixer"
        mixed_final, _ = self._hc_misturar_decode_rapido(
            x,
            self.pesos_gpu[f"{pf}.hc_norm.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_up.weight"],
            None,
            L,
            stream,
        )
        if pular_lm_head:
            return
        if usar_logits_hip:
            self._executar_lm_head_logits_rapido(
                mixed_final.data_ptr(),
                self._buf_logits_lote_bf16.data_ptr(),
                L,
                stream,
                "target B=1 temp",
            )
        elif salvar_logits_t1:
            if L > int(self._buf_logits_t1.shape[0]):
                raise ValueError(
                    f"Buffer _buf_logits_t1 supports up to {int(self._buf_logits_t1.shape[0])} rows, got L={L}"
                )
            logits = F.linear(mixed_final, self.pesos_gpu["lm_head.weight"])
            self._buf_logits_t1[:L].copy_(logits[:L])
        else:
            self._executar_lm_head_argmax_rapido(
                mixed_final.data_ptr(),
                self._buf_alvos_i32_gpu.data_ptr(),
                L,
                stream,
                "target",
                linhas_invalidas_ptr=self._buf_linhas_invalidas_gpu.data_ptr(),
            )

    def _executar_camada_draft_decode_rapido(
        self,
        x_hidden: Any,
        ids_entrada: Any,
        *,
        pos_ptr_gpu: Any,
        L: int,
        eh_longo: bool,
        stream: int,
        mixed_todos: bool = False,
    ) -> tuple[Any, Any]:
        """Executa 1 passada da camada draft `mtp.layers.0` em buffers estáticos invariantes a `pos_ptr_gpu`.

        @param x_hidden Hidden HC BF16 `[L, 8192]`.
        @param ids_entrada Tensor `int64` ou `int32 [L]` na GPU.
        @param pos_ptr_gpu Tensor `int32 [1]` na GPU com a posição lógica no KV do draft.
        @param L Quantidade de tokens (`1..4`).
        @param eh_longo `False` para QSA denso, `True` para QSA esparso Radix Top-512.
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @param mixed_todos Se `True` (Mega-Grafo `B=1`), calcula `mixed_f [L, 2048]` para todos os `L` tokens;
                           se `False`, calcula apenas o último token `mixed_f [1, 2048]`.
        @return Tupla `(x_d [L, 8192], mixed_f [L ou 1, 2048])`.
        @llmdoc 100% capturável em `torch.cuda.CUDAGraph`, independente de `slot_id` e zero `at::native::`. Prólogo
                MTP3: `mk_q4_draft_prologo_norm_bf16` funde `embed_gemma_rmsnorm(D=2048)` || `gemma_rmsnorm(D=8192)`
                em 1 lançamento (0-ULP vs os dois kernels legados).
        """
        lib_dec = self._lib_dec

        emb_peso = self.pesos_gpu["model.embed_tokens.weight"]
        e_n = self._buf_draft_en[:L]
        h_n = self._buf_draft_hn[:L]
        eh_i32 = 1 if ids_entrada.dtype == self.torch.int32 else 0
        if (
            lib_dec.mk_q4_draft_prologo_norm_bf16(
                ids_entrada.data_ptr(),
                eh_i32,
                emb_peso.data_ptr(),
                self.pesos_gpu["draft::mtp.pre_fc_norm_embedding.weight"].data_ptr(),
                e_n.data_ptr(),
                x_hidden.data_ptr(),
                self.pesos_gpu["draft::mtp.pre_fc_norm_hidden.weight"].data_ptr(),
                h_n.data_ptr(),
                L,
                int(emb_peso.shape[0]),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_draft_prologo_norm_bf16 (draft) failed")
        e_fc = self._executar_gemm_skinny_bf16(
            e_n,
            self.pesos_gpu["draft::mtp.fc_embedding.weight"],
            self._buf_draft_efc,
            stream,
            "MTP fc_embedding",
        )
        h_fc = self._executar_gemm_skinny_bf16(
            h_n.view(L * HC_RAMOS, OCULTO_QWEN4),
            self.pesos_gpu["draft::mtp.fc_hidden.weight"],
            self._buf_draft_hfc,
            stream,
            "MTP fc_hidden",
        )

        x_d = self._buf_draft_xd[:L]
        if lib_dec.mk_q4_draft_somar_h_e_bf16(h_fc.data_ptr(), e_fc.data_ptr(), x_d.data_ptr(), L, stream) != 0:
            raise RuntimeError("mk_q4_draft_somar_h_e_bf16 failed")

        pa = "draft::model.layers.0.attn_hyper_connection"
        mixed_a, raw_a = self._hc_misturar_decode_rapido(
            x_d,
            self.pesos_gpu[f"{pa}.hc_norm.weight"],
            self.pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
            self.pesos_gpu[f"{pa}.block_inject_weight.weight"],
            L,
            stream,
        )
        self._aplicar_qsa_decode_rapido(
            mixed_a,
            prefixo_camada="draft::model.layers.0.self_attn",
            pos_ptr_gpu=pos_ptr_gpu,
            rope_deslocamento=1,
            L=L,
            eh_longo=eh_longo,
            stream=stream,
            rope_delta_ptr_gpu=self._buf_mrope_delta_gpu,
            x_hc_injetar=x_d,
            raw_inject=raw_a,
        )

        x_mix_in = x_d if mixed_todos else x_d[L - 1 : L]
        l_mix = L if mixed_todos else 1

        pm = "draft::model.layers.0.mlp_hyper_connection"
        mixed_m, raw_m = self._hc_misturar_decode_rapido(
            x_d,
            self.pesos_gpu[f"{pm}.hc_norm.weight"],
            self.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
            self.pesos_gpu[f"{pm}.block_inject_weight.weight"],
            L,
            stream,
        )
        self._aplicar_moe_e_injetar_decode_rapido(
            x_d,
            mixed_m,
            raw_m,
            prefixo_camada="draft::model.layers.0.mlp",
            L=L,
            stream=stream,
        )

        pf = "draft::model.hyper_connection_mixer"
        # Nota honesta (Mega-Grafo B=1): com `mixed_todos=True` (`L=4`), o mixer HC executa no caminho `L=4`
        # (ordem de redução FP32 distinta de `L=1` no caminho de 3 grafos com `L=aceitos`), e o QSA do draft
        # grava KV em `pos..pos+3` (posições `pos+aceitos..pos+3` são sobrescritas no próximo passo).
        mixed_f, _ = self._hc_misturar_decode_rapido(
            x_mix_in,
            self.pesos_gpu[f"{pf}.hc_norm.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_up.weight"],
            None,
            l_mix,
            stream,
        )
        return x_d, mixed_f

    def _corpo_draft_sync_rapido(self, aceitos: int, eh_longo: bool) -> None:
        """Sincroniza o KV do draft MTP em `aceitos` tokens e popula `self._buf_x_d_raiz` + `self._buf_mixed_d1`."""
        stream = self.torch.cuda.current_stream().cuda_stream
        x_d, mixed_f = self._executar_camada_draft_decode_rapido(
            self._buf_x_target_final[:aceitos],
            self._buf_ids_draft_sync_gpu[:aceitos],
            pos_ptr_gpu=self._buf_pos_draft_sync_gpu,
            L=aceitos,
            eh_longo=eh_longo,
            stream=stream,
        )
        self._buf_x_d_raiz.copy_(x_d[aceitos - 1 : aceitos])
        self._buf_mixed_d1.copy_(mixed_f)

    def _corpo_draft_cadeia_rapido(self, eh_longo: bool) -> None:
        """Executa toda a cadeia MTP3 (`d1 -> draft -> d2 -> draft -> d3`) 100% na GPU via `lm_head_argmax`."""
        t = self.torch
        stream = t.cuda.current_stream().cuda_stream

        self._executar_lm_head_argmax_rapido(
            self._buf_mixed_d1.data_ptr(),
            self._buf_drafts_out_i32_gpu[0:1].data_ptr(),
            1,
            stream,
            "draft d1",
        )

        x_d2, mixed_d2 = self._executar_camada_draft_decode_rapido(
            self._buf_x_d_raiz,
            self._buf_drafts_out_i32_gpu[0:1],
            pos_ptr_gpu=self._buf_pos_draft_s1_gpu,
            L=1,
            eh_longo=eh_longo,
            stream=stream,
        )
        self._executar_lm_head_argmax_rapido(
            mixed_d2.data_ptr(),
            self._buf_drafts_out_i32_gpu[1:2].data_ptr(),
            1,
            stream,
            "draft d2",
        )

        _, mixed_d3 = self._executar_camada_draft_decode_rapido(
            x_d2,
            self._buf_drafts_out_i32_gpu[1:2],
            pos_ptr_gpu=self._buf_pos_draft_s2_gpu,
            L=1,
            eh_longo=eh_longo,
            stream=stream,
        )
        self._executar_lm_head_argmax_rapido(
            mixed_d3.data_ptr(),
            self._buf_drafts_out_i32_gpu[2:3].data_ptr(),
            1,
            stream,
            "draft d3",
        )

    def _corpo_megagrafo_b1_rapido(self, eh_longo: bool) -> None:
        """Corpo unificado do Mega-Grafo único `B = 1` Greedy `T = 4` MTP3 (100% GPU, agnóstico a slot).

        @param eh_longo `False` para QSA denso (`<= 2048`), `True` para esparso Radix Top-512 (`> 2048`).
        @return None
        @throws RuntimeError Se qualquer kernel HIP do pipeline retornar erro diferente de `0`.
        @llmdoc Encadeia num ÚNICO HIP Graph: `target(L=4)` -> `verificar_greedy_preparar_draft_b1` ->
                `commit_rollback_batched(B=1, T=4)` -> `draft_sync(L=4, mixed_todos=True)` ->
                `selecionar_raiz_draft_batched(B=1, T=4)` -> `draft_cadeia(d1, d2, d3)` ->
                `empacotar_saida_megagrafo_b1` (`[8]` int32 = `32 B`), reduzindo 3 replays + 2 syncs para
                1 único replay + 1 único D2H sync de `32 B` por passo.
                Semântica numérica: o target greedy é verificado, enquanto o `draft_sync` `L=4` (`mixed_todos=True`)
                usa ordem de redução FP32 distinta do caminho de 3 grafos (`L=aceitos`) e pode gravar KV draft nas
                posições `pos+aceitos..pos+3` (sobrescritas no próximo passo).
        """
        t = self.torch
        lib_dec = self._lib_dec
        T = T_PASSO_MTP
        stream = t.cuda.current_stream().cuda_stream

        taps_dest = self._taps_dest_mtp3_se_ativo(1, T)
        if taps_dest is not None:
            self._corpo_target_decode_rapido(0, T, eh_longo, False, taps_dflash2_dest=taps_dest)
        else:
            self._corpo_target_decode_rapido(0, T, eh_longo, False)

        if (
            lib_dec.mk_q4_verificar_greedy_preparar_draft_b1(
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_ids_target_gpu.data_ptr(),
                self._buf_pos_gpu.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_ids_draft_sync_gpu.data_ptr(),
                self._buf_pos_draft_s1_gpu.data_ptr(),
                self._buf_pos_draft_s2_gpu.data_ptr(),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_verificar_greedy_preparar_draft_b1 failed")

        if (
            lib_dec.mk_q4_commit_conv_e_marcar_replay_batched(
                self._buf_ple_conv_ptrs_b1_gpu.data_ptr(),
                self._buf_ent_ple_conv.data_ptr(),
                self._buf_gdn_conv_ptrs_b1_gpu.data_ptr(),
                self._buf_qkvzba_gdn_all.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_slot_id_b1_gpu.data_ptr(),
                self._dev_gdn_replay_n.data_ptr(),
                self._dev_gdn_buf_idx.data_ptr(),
                1,
                int(self._buf_qkvzba_gdn_all.shape[1]),
                GDN_QKVZBA_QWEN4,
                int(getattr(self, "_gdn_replay_n_vagas", self.vagas + 1)),
                1,
                T,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_commit_conv_e_marcar_replay_batched (megagrafo B=1) failed")

        # Target greedy já verificado acima; `draft_sync` roda com `L=4` (`mixed_todos=True`), cuja ordem de redução
        # FP32 difere do caminho de 3 grafos (`L=aceitos`) e grava KV draft em `pos+aceitos..pos+3` (sobrescrito no
        # passo seguinte).
        x_d_sync, mixed_sync = self._executar_camada_draft_decode_rapido(
            self._buf_x_target_final[:T],
            self._buf_ids_draft_sync_gpu[:T],
            pos_ptr_gpu=self._buf_pos_draft_sync_gpu,
            L=T,
            eh_longo=eh_longo,
            stream=stream,
            mixed_todos=True,
        )
        if (
            lib_dec.mk_q4_selecionar_raiz_draft_batched(
                x_d_sync.data_ptr(),
                mixed_sync.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_x_d_raiz.data_ptr(),
                self._buf_mixed_d1.data_ptr(),
                1,
                T,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_selecionar_raiz_draft_batched (megagrafo B=1) failed")

        self._corpo_draft_cadeia_rapido(eh_longo)

        if (
            lib_dec.mk_q4_empacotar_saida_megagrafo_b1(
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_drafts_out_i32_gpu.data_ptr(),
                *placa_ativa().ponteiros_linhas_invalidas(self._buf_linhas_invalidas_gpu.data_ptr()),
                self._buf_saida_megagrafo_b1_gpu.data_ptr(),
                *placa_ativa().ponteiros_linhas_invalidas(self._buf_vaga_invalida_b1_gpu.data_ptr()),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_empacotar_saida_megagrafo_b1 failed")

    def _executar_megagrafo_b1_rapido(self, s: int, eh_longo: bool) -> None:
        """Executa o Mega-Grafo único `B = 1` Greedy `T = 4` MTP3 via HIP Graph (agnóstico a slot).

        @param s Índice do slot ativo (`0..vagas-1`).
        @param eh_longo `False` para QSA denso (`<= 2048`), `True` para esparso Radix Top-512 (`> 2048`).
        @return None
        @llmdoc Captura 2 grafos fixos (`longo=False` e `longo=True`) no startup e reutiliza para todos os slots.
        """
        t = self.torch
        self._sincronizar_ptrs_slot_b1(s)
        grafo = self._grafos_megagrafo_b1.get(eh_longo)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo([s])
            return

        restaurar_bkp = self._backup_slots_gdn_ple([s])
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                self._corpo_megagrafo_b1_rapido(eh_longo)
                restaurar_bkp()
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                self._corpo_megagrafo_b1_rapido(eh_longo)
        cur_stream.wait_stream(s_cap)
        restaurar_bkp()
        self._grafos_megagrafo_b1[eh_longo] = g
        self._log(
            f"[engine-q4] Single B=1 Greedy T=4 MTP3 Mega-Graph captured "
            f"(slot-agnostic, longo={eh_longo}; total={len(self._grafos_megagrafo_b1)})."
        )
        g.replay()
        self._registrar_gdn_replay_sujo([s])

    def _corpo_megagrafo_b1_temp_rapido(self, eh_longo: bool) -> None:
        """Corpo unificado do Mega-Grafo único `B = 1` em `temperatura > 0` (Leviathan `δ = 0` 100% GPU, ABI v15).

        @param eh_longo `False` para QSA denso (`<= 2048`), `True` para esparso Radix Top-512 (`> 2048`).
        @return None
        @throws RuntimeError Se qualquer kernel HIP do pipeline retornar erro diferente de `0`.
        """
        t = self.torch
        lib_dec = self._lib_dec
        T = T_PASSO_MTP
        stream = t.cuda.current_stream().cuda_stream

        taps_dest = self._taps_dest_mtp3_se_ativo(1, T)
        usar_poda2_topk = (T <= self._limites.qwen4_poda2_topk_max_l)
        kwargs_tgt_b1: dict[str, Any] = {"usar_logits_hip": not usar_poda2_topk}
        if taps_dest is not None:
            kwargs_tgt_b1["taps_dflash2_dest"] = taps_dest
        if usar_poda2_topk:
            kwargs_tgt_b1["pular_lm_head"] = True
        self._corpo_target_decode_rapido(0, T, eh_longo, False, **kwargs_tgt_b1)

        if usar_poda2_topk:
            poda2 = self._lm_head_poda2
            if (
                lib_dec.mk_q4_lm_head_poda2_topk_logits_bf16(
                    self._buf_hc_mixed[:T].data_ptr(),
                    self.pesos_gpu["lm_head.weight"].data_ptr(),
                    poda2["q8"].data_ptr(),
                    poda2["escala"].data_ptr(),
                    poda2["cota"].data_ptr(),
                    self._buf_poda_tile_sup.data_ptr(),
                    self._buf_poda_wave_lmax.data_ptr(),
                    self._buf_poda_cand_tiles.data_ptr(),
                    self._buf_poda_cand_cnt.data_ptr(),
                    self._buf_logits_lote_bf16.data_ptr(),
                    self._buf_lm_max_vals.data_ptr(),
                    self._buf_slot_id_b1_gpu.data_ptr(),
                    self._buf_params_amostragem_b1_gpu.data_ptr(),
                    0,
                    0,
                    self._buf_presenca_bits_gpu.data_ptr(),
                    self._buf_ids_target_gpu.data_ptr(),
                    1,
                    T,
                    1,
                    self._buf_pp_b1_gpu.data_ptr(),
                    1,
                    T,
                    int(self.vagas),
                    VOCAB_QWEN4,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_lm_head_poda2_topk_logits_bf16 (megagrafo B=1 temp) failed")
        elif (
            (lib_dec.mk_q4_aplicar_presence_penalty_lote_bf16(
                self._buf_logits_lote_bf16.data_ptr(),
                self._buf_lm_max_vals.data_ptr(),
                self._buf_presenca_bits_gpu.data_ptr(),
                self._buf_ids_target_gpu.data_ptr(),
                1,
                self._buf_slot_id_b1_gpu.data_ptr(),
                self._buf_pp_b1_gpu.data_ptr(),
                1,
                T,
                int(self.vagas),
                VOCAB_QWEN4,
                stream,
            )
            != 0)
        ):
            raise RuntimeError("mk_q4_aplicar_presence_penalty_lote_bf16 (megagrafo B=1 temp) failed")

        if (
            lib_dec.mk_q4_amostrar_leviathan_preparar_draft_lote(
                self._buf_logits_lote_bf16.data_ptr(),
                self._buf_lm_max_vals.data_ptr(),
                self._buf_hist_leviathan_u32.data_ptr(),
                self._buf_ids_target_gpu.data_ptr(),
                self._buf_pos_gpu.data_ptr(),
                self._buf_slot_id_b1_gpu.data_ptr(),
                self._buf_params_amostragem_b1_gpu.data_ptr(),
                self._buf_scratch_leviathan_i32.data_ptr(),
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_ids_draft_sync_gpu.data_ptr(),
                self._buf_pos_draft_sync_gpu.data_ptr(),
                self._buf_pos_draft_s1_gpu.data_ptr(),
                self._buf_pos_draft_s2_gpu.data_ptr(),
                1,
                int(self.vagas),
                VOCAB_QWEN4,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_amostrar_leviathan_preparar_draft_lote (megagrafo B=1 temp) failed")

        if (
            (lib_dec.mk_q4_marcar_presenca_aceitos_lote(
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_slot_id_b1_gpu.data_ptr(),
                self._buf_presenca_bits_gpu.data_ptr(),
                1,
                T,
                T,
                int(self.vagas),
                VOCAB_QWEN4,
                stream,
            )
            != 0)
        ):
            raise RuntimeError("mk_q4_marcar_presenca_aceitos_lote (megagrafo B=1 temp) failed")

        if (
            lib_dec.mk_q4_commit_conv_e_marcar_replay_batched(
                self._buf_ple_conv_ptrs_b1_gpu.data_ptr(),
                self._buf_ent_ple_conv.data_ptr(),
                self._buf_gdn_conv_ptrs_b1_gpu.data_ptr(),
                self._buf_qkvzba_gdn_all.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_slot_id_b1_gpu.data_ptr(),
                self._dev_gdn_replay_n.data_ptr(),
                self._dev_gdn_buf_idx.data_ptr(),
                1,
                int(self._buf_qkvzba_gdn_all.shape[1]),
                GDN_QKVZBA_QWEN4,
                int(getattr(self, "_gdn_replay_n_vagas", self.vagas + 1)),
                1,
                T,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_commit_conv_e_marcar_replay_batched (megagrafo B=1 temp) failed")

        x_d_sync, mixed_sync = self._executar_camada_draft_decode_rapido(
            self._buf_x_target_final[:T],
            self._buf_ids_draft_sync_gpu[:T],
            pos_ptr_gpu=self._buf_pos_draft_sync_gpu,
            L=T,
            eh_longo=eh_longo,
            stream=stream,
            mixed_todos=True,
        )
        if (
            lib_dec.mk_q4_selecionar_raiz_draft_batched(
                x_d_sync.data_ptr(),
                mixed_sync.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_x_d_raiz.data_ptr(),
                self._buf_mixed_d1.data_ptr(),
                1,
                T,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_selecionar_raiz_draft_batched (megagrafo B=1 temp) failed")

        self._corpo_draft_cadeia_rapido(eh_longo)

        if (
            lib_dec.mk_q4_empacotar_saida_megagrafo_b1(
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_drafts_out_i32_gpu.data_ptr(),
                *placa_ativa().ponteiros_linhas_invalidas(0),
                self._buf_saida_megagrafo_b1_gpu.data_ptr(),
                *placa_ativa().ponteiros_linhas_invalidas(self._buf_vaga_invalida_b1_gpu.data_ptr()),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_empacotar_saida_megagrafo_b1 (temp) failed")

    def _executar_megagrafo_b1_temp_rapido(self, s: int, eh_longo: bool) -> None:
        """Executa o Mega-Grafo único `B = 1` em `temperatura > 0` via HIP Graph (agnóstico a slot e parâmetros).

        @param s Índice do slot ativo (`0..vagas-1`).
        @param eh_longo `False` para QSA denso (`<= 2048`), `True` para esparso Radix Top-512 (`> 2048`).
        @return None
        @llmdoc Invariante a `temperatura`, `top_p`, `top_k`, `min_p` e `seed64` via `_buf_params_amostragem_b1_gpu`.
        """
        t = self.torch
        self._sincronizar_ptrs_slot_b1(s)
        grafos = getattr(self, "_grafos_megagrafo_b1_temp", None)
        if grafos is None:
            grafos = {}
            self._grafos_megagrafo_b1_temp = grafos
        grafo = grafos.get(eh_longo)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo([s])
            return

        restaurar_bkp = self._backup_slots_gdn_ple([s])
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                self._corpo_megagrafo_b1_temp_rapido(eh_longo)
                restaurar_bkp()
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                self._corpo_megagrafo_b1_temp_rapido(eh_longo)
        cur_stream.wait_stream(s_cap)
        restaurar_bkp()
        grafos[eh_longo] = g
        self._log(
            f"[engine-q4] Single B=1 temp>0 Leviathan δ=0 Mega-Graph captured "
            f"(slot-agnostic, longo={eh_longo}; total={len(grafos)})."
        )
        g.replay()
        self._registrar_gdn_replay_sujo([s])

    def _executar_target_decode_rapido(
        self,
        s: int,
        L: int,
        eh_longo: bool,
        salvar_logits_t1: bool,
    ) -> None:
        """Executa o passo target `B=1` via HIP Graph 100% agnóstico a slot (`chave = (L, eh_longo, salvar_logits_t1)`).

        @param s Índice do slot ativo (`0..vagas-1`).
        @param L Tamanho do passo (`1..8`).
        @param eh_longo Modo QSA esparso (`fim_pos > 2048`).
        @param salvar_logits_t1 `True` quando `temperatura > 0` (`L in (1..8)`, grava `logits[:L]` em `_buf_logits_t1`).
        @return None
        @throws ValueError Se `salvar_logits_t1=True` com `L > _buf_logits_t1.shape[0]` (falha antes de tocar `_usar_hip_graph`).
        @llmdoc Sincroniza `_buf_*_ptrs_b1_gpu` apenas quando o slot muda e reutiliza o mesmo grafo para
                TODOS os slots (`0..vagas-1`), eliminando 100% das recapturas em runtime e stalls nos slots `4..7`.
        """
        if salvar_logits_t1 and L > int(self._buf_logits_t1.shape[0]):
            raise ValueError(
                f"Buffer _buf_logits_t1 supports up to {int(self._buf_logits_t1.shape[0])} rows, got L={L}"
            )
        t = self.torch
        self._sincronizar_ptrs_slot_b1(s)
        chave = (L, eh_longo, salvar_logits_t1)
        grafo = self._grafos_target.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo([s])
            return

        taps_dest = self._taps_dest_mtp3_se_ativo(1, L) if L <= T_PASSO_MTP else None

        # Backup integral do estado recorrente do slot antes de warmup + captura.
        restaurar_bkp = self._backup_slots_gdn_ple([s])
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                if taps_dest is not None:
                    self._corpo_target_decode_rapido(s, L, eh_longo, salvar_logits_t1, taps_dflash2_dest=taps_dest)
                else:
                    self._corpo_target_decode_rapido(s, L, eh_longo, salvar_logits_t1)
                restaurar_bkp()
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                if taps_dest is not None:
                    self._corpo_target_decode_rapido(
                        s, L, eh_longo, salvar_logits_t1, taps_dflash2_dest=taps_dest
                    )
                else:
                    self._corpo_target_decode_rapido(s, L, eh_longo, salvar_logits_t1)
        cur_stream.wait_stream(s_cap)
        restaurar_bkp()
        self._grafos_target[chave] = g
        self._log(
            f"[engine-q4] HIP Graph target B=1 captured (slot-agnostic, L={L}, longo={eh_longo}, "
            f"logits_t1={salvar_logits_t1}; total={len(self._grafos_target)})."
        )
        g.replay()
        self._registrar_gdn_replay_sujo([s])

    def _executar_draft_sync_rapido(self, aceitos: int, eh_longo: bool) -> None:
        """Executa o sync do draft MTP (`L = aceitos`) via HIP Graph (independente de `slot_id`)."""
        t = self.torch
        chave = (aceitos, eh_longo)
        grafo = self._grafos_draft_sync.get(chave)
        if grafo is not None:
            grafo.replay()
            return


        bkp_raw_ds = None
        t_raw_ds = self.estados_gpu.get("draft::model.layers.0.self_attn.raw_key_cache")
        s_ds = int(getattr(self, "_slot_ptrs_b1_atual", 0))
        if t_raw_ds is not None and 0 <= s_ds < int(t_raw_ds.shape[0]):
            bkp_raw_ds = (t_raw_ds, s_ds, t_raw_ds[s_ds].clone())
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                self._corpo_draft_sync_rapido(aceitos, eh_longo)
                if bkp_raw_ds is not None:
                    bkp_raw_ds[0][bkp_raw_ds[1]].copy_(bkp_raw_ds[2])
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                self._corpo_draft_sync_rapido(aceitos, eh_longo)
        cur_stream.wait_stream(s_cap)
        if bkp_raw_ds is not None:
            bkp_raw_ds[0][bkp_raw_ds[1]].copy_(bkp_raw_ds[2])
        self._grafos_draft_sync[chave] = g
        g.replay()

    def _executar_draft_cadeia_rapido(self, eh_longo: bool) -> None:
        """Executa a cadeia MTP3 (`d1 -> d2 -> d3`) em 1 único HIP Graph sem sync intermediário."""
        t = self.torch
        grafo = self._grafos_draft_cadeia.get(eh_longo)
        if grafo is not None:
            grafo.replay()
            return


        bkp_raw_dc = None
        t_raw_dc = self.estados_gpu.get("draft::model.layers.0.self_attn.raw_key_cache")
        s_dc = int(getattr(self, "_slot_ptrs_b1_atual", 0))
        if t_raw_dc is not None and 0 <= s_dc < int(t_raw_dc.shape[0]):
            bkp_raw_dc = (t_raw_dc, s_dc, t_raw_dc[s_dc].clone())
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                self._corpo_draft_cadeia_rapido(eh_longo)
                if bkp_raw_dc is not None:
                    bkp_raw_dc[0][bkp_raw_dc[1]].copy_(bkp_raw_dc[2])

            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                self._corpo_draft_cadeia_rapido(eh_longo)

        cur_stream.wait_stream(s_cap)
        if bkp_raw_dc is not None:
            bkp_raw_dc[0][bkp_raw_dc[1]].copy_(bkp_raw_dc[2])
        self._grafos_draft_cadeia[eh_longo] = g
        g.replay()

    # =============================================================================================
    # CONTINUOUS BATCHING `B = 2..8` COM HIP GRAPHS (`qwen4_decode_aux.so` ABI v5)
    # =============================================================================================

    def _sincronizar_paginas_lote(self, idx_lote: int, estado: EstadoSlotQwen4 | None) -> None:
        """Mantém a linha `idx_lote` de `_buf_paginas_lote_gpu` sincronizada com as páginas físicas do slot ou pad.

        @param idx_lote Índice `0..B-1` dentro do bucket ativo.
        @param estado Slot de usuário ou `None` (padding -> página física dedicada `self._pagina_pad`).
        @return None
        @llmdoc Versionado por `(slot_id, geracao, bt_versao, n_pags)` + `bt_versao_prefixo`: quando a mesma
                requisição apenas cresce em páginas (`bt_versao_prefixo` inalterado), envia via buffer pinned
                `_pin_paginas_lote` apenas a fatia incremental `[prev_n_pags:n_pags]`; qualquer mutação não-append
                incrementa `bt_versao_prefixo` e força reenvio completo `[0:n_pags]`. Invalida
                `_buf_paginas_lote_chaves[idx_lote] = None` e `_buf_paginas_lote_prefixo_versao_hg[idx_lote] = -1`
                ANTES de mutar o staging host e só commita ambos APÓS `.copy_()` concluir sem erro.
        """
        pin_lote = getattr(self, "_pin_paginas_lote", None)
        pin_lote_np = getattr(self, "_pin_paginas_lote_np", None)
        usar_pin = (
            pin_lote is not None
            and pin_lote_np is not None
        )
        chaves_lote = self._buf_paginas_lote_chaves
        pref_lote = getattr(self, "_buf_paginas_lote_prefixo_versao_hg", None)
        if pref_lote is not None and len(pref_lote) < len(chaves_lote):
            pref_lote.extend([-1] * (len(chaves_lote) - len(pref_lote)))
        if estado is None:
            chave: tuple[int, int, int, int] = (-1, -1, -1, 0)
            if chaves_lote[idx_lote] != chave:
                chaves_lote[idx_lote] = None
                if pref_lote is not None and idx_lote < len(pref_lote):
                    pref_lote[idx_lote] = -1
                if usar_pin:
                    pin_lote_np[idx_lote, 0] = int(self._pagina_pad)
                    self._buf_paginas_lote_gpu[idx_lote, :1].copy_(pin_lote[idx_lote, :1], non_blocking=True)
                else:
                    self._buf_paginas_lote_gpu[idx_lote, :1].fill_(self._pagina_pad)
                chaves_lote[idx_lote] = chave
                if pref_lote is not None and idx_lote < len(pref_lote):
                    pref_lote[idx_lote] = -1
            return
        n_pags = len(estado.paginas)
        ger = int(getattr(estado, "geracao", 0))
        bt_v = int(getattr(estado, "bt_versao", 0))
        pref_v = int(getattr(estado, "bt_versao_prefixo", 0))
        chave = (estado.slot_id, ger, bt_v, n_pags)
        ant = chaves_lote[idx_lote]
        pref_ant = pref_lote[idx_lote] if (pref_lote is not None and idx_lote < len(pref_lote)) else None
        pref_mudou = (pref_ant != pref_v) if pref_ant is not None else (pref_v != 0)
        if ant != chave or pref_mudou:
            if n_pags > 0:
                if usar_pin:
                    mesmo_slot_cresceu = (
                        not pref_mudou
                        and isinstance(ant, tuple)
                        and len(ant) == 4
                        and ant[0] == estado.slot_id
                        and ant[1] == ger
                        and ant[2] == bt_v
                        and 0 <= int(ant[3]) < n_pags
                    )
                    ini = int(ant[3]) if mesmo_slot_cresceu else 0
                    chaves_lote[idx_lote] = None
                    if pref_lote is not None and idx_lote < len(pref_lote):
                        pref_lote[idx_lote] = -1
                    pin_lote_np[idx_lote, ini:n_pags] = estado.paginas[ini:n_pags]
                    self._buf_paginas_lote_gpu[idx_lote, ini:n_pags].copy_(
                        pin_lote[idx_lote, ini:n_pags], non_blocking=True
                    )
                else:
                    chaves_lote[idx_lote] = None
                    if pref_lote is not None and idx_lote < len(pref_lote):
                        pref_lote[idx_lote] = -1
                    pags_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
                    self._buf_paginas_lote_gpu[idx_lote, :n_pags].copy_(pags_gpu, non_blocking=True)
            chaves_lote[idx_lote] = chave
            if pref_lote is None:
                pref_lote = [-1] * len(chaves_lote)
                self._buf_paginas_lote_prefixo_versao_hg = pref_lote
            if idx_lote < len(pref_lote):
                pref_lote[idx_lote] = pref_v

    def _sincronizar_paginas_lote_em_bloco(self, pares: list[tuple[int, EstadoSlotQwen4 | None]]) -> None:
        """Sincroniza múltiplas linhas de `_buf_paginas_lote_gpu` preparando todo o staging CPU antes dos DMAs H2D.

        @param pares Lista de tuplas `(idx_lote, estado_ou_none)` pendentes de sincronização.
        @return None
        @llmdoc Respeita eventual override de `_sincronizar_paginas_lote` na instância.
        """
        if not pares:
            return
        pin_lote = getattr(self, "_pin_paginas_lote", None)
        pin_lote_np = getattr(self, "_pin_paginas_lote_np", None)
        usar_pin = (
            pin_lote is not None
            and pin_lote_np is not None
        )
        if not usar_pin or len(pares) == 1:
            for idx_lote, st in pares:
                self._sincronizar_paginas_lote(idx_lote, st)
            return
        chaves_lote = self._buf_paginas_lote_chaves
        pref_lote = getattr(self, "_buf_paginas_lote_prefixo_versao_hg", None)
        if pref_lote is None or len(pref_lote) < len(chaves_lote):
            ant_pref = list(pref_lote) if pref_lote is not None else []
            pref_lote = ant_pref + [-1] * (len(chaves_lote) - len(ant_pref))
            self._buf_paginas_lote_prefixo_versao_hg = pref_lote
        dmas: list[tuple[int, int, int, tuple[int, int, int, int], int]] = []
        for idx_lote, estado in pares:
            if estado is None:
                chave_pad: tuple[int, int, int, int] = (-1, -1, -1, 0)
                if chaves_lote[idx_lote] != chave_pad:
                    chaves_lote[idx_lote] = None
                    pref_lote[idx_lote] = -1
                    pin_lote_np[idx_lote, 0] = int(self._pagina_pad)
                    dmas.append((idx_lote, 0, 1, chave_pad, -1))
                continue
            n_pags = len(estado.paginas)
            ger = int(getattr(estado, "geracao", 0))
            bt_v = int(getattr(estado, "bt_versao", 0))
            pref_v = int(getattr(estado, "bt_versao_prefixo", 0))
            chave = (estado.slot_id, ger, bt_v, n_pags)
            ant = chaves_lote[idx_lote]
            pref_mudou = int(pref_lote[idx_lote]) != pref_v
            if ant != chave or pref_mudou:
                if n_pags > 0:
                    mesmo_slot_cresceu = (
                        not pref_mudou
                        and isinstance(ant, tuple)
                        and len(ant) == 4
                        and ant[0] == estado.slot_id
                        and ant[1] == ger
                        and ant[2] == bt_v
                        and 0 <= int(ant[3]) < n_pags
                    )
                    ini = int(ant[3]) if mesmo_slot_cresceu else 0
                    chaves_lote[idx_lote] = None
                    pref_lote[idx_lote] = -1
                    pin_lote_np[idx_lote, ini:n_pags] = estado.paginas[ini:n_pags]
                    dmas.append((idx_lote, ini, n_pags, chave, pref_v))
                else:
                    chaves_lote[idx_lote] = chave
                    pref_lote[idx_lote] = pref_v
        buf_pags_gpu = self._buf_paginas_lote_gpu
        for idx_lote, ini, fim, chave, pref_v in dmas:
            buf_pags_gpu[idx_lote, ini:fim].copy_(pin_lote[idx_lote, ini:fim], non_blocking=True)
            chaves_lote[idx_lote] = chave
            pref_lote[idx_lote] = pref_v

    def _aplicar_ple_camada1_lote_rapido(
        self,
        x: Any,
        B: int,
        T: int,
        stream: int,
        *,
        ids_ple_ext_buf: Any = None,
        ent_ple_conv_buf: Any = None,
    ) -> None:
        """Executa a camada 1 PLE Engram em lote para `B` slots × `T` tokens (`B * T <= 32`, CUDAGraph-safe).

        @param x Resíduo HC BF16 `[B * T, 8192]` atualizado in-place.
        @param B Quantidade de requisições no bucket (`2`, `4` ou `8`).
        @param T Tokens por requisição (`4` ou `8` com `B * T <= 32`).
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @return None
        @llmdoc Usa `mk_q4_ple_hash_gather_batched_bf16` + `mk_q4_ple_decode_batched_bf16` sem loop em `B`. Mantém
                fallback deliberado `F.linear` (`fallback_skinny=False`) caso alguma pré-condição de
                alinhamento/contiguidade ou `L <= 32` não seja atendida.
        """
        lib_dec = self._lib_dec
        p = "model.layers.1.ple"
        L = B * T
        emb = self._buf_ple_emb[:L]
        ids_ple_src = self._buf_ids_ple_ext_lote_gpu if ids_ple_ext_buf is None else ids_ple_ext_buf
        ent_ple_dst = self._buf_ent_ple_conv_lote if ent_ple_conv_buf is None else ent_ple_conv_buf
        if (
            lib_dec.mk_q4_ple_hash_gather_batched_bf16(
                ids_ple_src.data_ptr(),
                self.tabela_ple_gpu.data_ptr(),
                self._lut_ple_bf16.data_ptr(),
                self.pesos_gpu[f"{p}.layer_multipliers"].data_ptr(),
                self.pesos_gpu[f"{p}.ngram_heads_vocab_sizes"].data_ptr(),
                self.pesos_gpu[f"{p}.ngram_heads_offsets"].data_ptr(),
                emb.data_ptr(),
                B,
                T,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_ple_hash_gather_batched_bf16 failed")
        key, val = self._executar_gemm_skinny_duplo_bf16(
            emb,
            self.pesos_gpu[f"{p}.key_proj.weight"],
            self.pesos_gpu[f"{p}.value_proj.weight"],
            self._buf_ple_key,
            self._buf_ple_val,
            stream,
            "PLE key+val",
            fallback_skinny=False,
        )
        gated = self._buf_ple_gated[:L]
        if (
            lib_dec.mk_q4_ple_decode_batched_bf16(
                x.data_ptr(),
                key.data_ptr(),
                val.data_ptr(),
                self.pesos_gpu[f"{p}.norm_key.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.norm_query.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.norm_conv.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.conv1d.weight"].data_ptr(),
                self._buf_ple_conv_ptrs_lote_gpu.data_ptr(),
                gated.data_ptr(),
                ent_ple_dst.data_ptr(),
                B,
                T,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_ple_decode_batched_bf16 failed")

    def _aplicar_qsa_lote_rapido(
        self,
        mixed: Any,
        x_hc: Any,
        raw_inject: Any,
        *,
        prefixo_camada: str,
        pos_ptr_gpu: Any,
        rope_deslocamento: int,
        B: int,
        T: int,
        eh_longo: bool,
        stream: int,
    ) -> None:
        """Executa atenção QSA batched multi-slot + `o_proj + hc_injetar` fundido in-place (`B * T <= 32`).

        @param mixed Entrada misturada BF16 `[B * T, 2048]`.
        @param x_hc Resíduo HC BF16 `[B * T, 8192]` atualizado in-place.
        @param raw_inject Logits de injeção HC BF16 `[B * T, 4]`.
        @param prefixo_camada Prefixo da camada QSA (`model.layers.X.self_attn` ou `draft::model.layers.0.self_attn`).
        @param pos_ptr_gpu Tensor GPU `int32 [B]` com `pos_atual` por requisição.
        @param rope_deslocamento Deslocamento base (`0` target, `1` draft).
        @param B Quantidade de requisições no bucket (`2`, `4` ou `8`).
        @param T Tokens por requisição (`4` target/draft_sync, `1` draft_cadeia).
        @param eh_longo `True` ativa indexer paginado Radix Top-512 (exato para lotes mistos curto+longo).
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @return None
        @llmdoc 100% CUDAGraph-safe com 1 chamada `mk_q4_qsa_batched_cauda_bf16`, para `pos` curto ou longo, + 1 chamada
                `mk_q4_out_proj_hc_injetar_bf16`.
        """
        lib_dec = self._lib_dec
        p = prefixo_camada
        L = B * T

        qkv, idx_qk = self._executar_gemm_skinny_duplo_bf16(
            mixed,
            self.pesos_gpu[f"{p}.qkv_proj.weight"],
            self.pesos_gpu[f"{p}.indexer.index_qk_proj.weight"],
            self._buf_qsa_qkv,
            self._buf_qsa_idx_qk,
            stream,
            "QSA qkv+idx",
            fallback_skinny=True,
        )

        k_cache = self.estados_gpu[f"{p}.k_cache"]
        v_cache = self.estados_gpu[f"{p}.v_cache"]
        raw_cache = self.estados_gpu[f"{p}.raw_key_cache"]
        comp_cache = self.estados_gpu[f"{p}.compressed_key_cache"]
        max_rope_pos = int(self._cos_cache.shape[0])

        if (
            lib_dec.mk_q4_qsa_batched_cauda_bf16(
                qkv.data_ptr(),
                idx_qk.data_ptr(),
                self.pesos_gpu[f"{p}.q_norm.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.k_norm.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.indexer.q_layernorm.weight"].data_ptr(),
                self.pesos_gpu[f"{p}.indexer.k_layernorm.weight"].data_ptr(),
                self._cos_cache.data_ptr(),
                self._sin_cache.data_ptr(),
                self._buf_paginas_lote_gpu.data_ptr(),
                pos_ptr_gpu.data_ptr(),
                self._buf_mrope_delta_lote_gpu.data_ptr(),
                self._buf_qsa_q_rope.data_ptr(),
                self._buf_qsa_iq_rope.data_ptr(),
                k_cache.data_ptr(),
                v_cache.data_ptr(),
                raw_cache.data_ptr(),
                comp_cache.data_ptr(),
                self._buf_qsa_scores.data_ptr() if eh_longo else 0,
                self._buf_qsa_top_g.data_ptr() if eh_longo else 0,
                self._buf_qsa_tmp_o.data_ptr(),
                self._buf_qsa_tmp_ml.data_ptr(),
                self._buf_qsa_gated.data_ptr(),
                int(rope_deslocamento),
                max_rope_pos,
                self._pag_stride_lote,
                self._g_stride_qsa,
                BUDGET_QSA_GRUPOS if eh_longo else 0,
                1 if eh_longo else 0,
                B,
                T,
                self._buf_slot_ids_lote_gpu.data_ptr(),
                int(raw_cache.shape[0]),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_qsa_batched_cauda_bf16 failed")

        self._executar_out_proj_hc_injetar_q4(
            self._buf_qsa_gated,
            self.pesos_gpu[f"{p}.o_proj.weight"],
            raw_inject,
            x_hc,
            L,
            stream,
            "QSA batch",
        )

    def _corpo_target_lote_rapido(
        self,
        B: int,
        eh_longo: bool,
        *,
        T: int = T_PASSO_MTP,
        usar_logits_hip: bool = False,
        taps_dflash2_dest: Any = None,
        ids_ple_ext_buf: Any = None,
        ent_ple_conv_buf: Any = None,
        com_argmax: bool = True,
    ) -> None:
        """Corpo completo das 40 camadas + `lm_head` para bucket `B in 2..8` (`L = B * T <= 32`).

        @param B Tamanho do bucket (`2..8`).
        @param eh_longo `True` se qualquer requisição do lote excede `LIMIAR_QSA_FLASH_CAUSAL`.
        @param T Tokens por requisição (`4` no caminho MTP3 e `B>=3` DFlash2; `8` em `B=2` DFlash2).
        @param usar_logits_hip Se `True`, executa `mk_q4_lm_head_logits_lote_bf16` (1 única leitura NT de `w_lm`)
                               em vez de `lm_head_argmax`, alimentando o Mega-Grafo lote `temp > 0` / misto.
        @param taps_dflash2_dest Buffer opcional `[L, 5*H]` BF16 para captura `mixed_a` DFlash2 em `(20,24,28,32,36)`.
        @param ids_ple_ext_buf Buffer opcional `ids_ple_ext [B, T+2]` (usado quando `T == 8`).
        @param ent_ple_conv_buf Buffer opcional `ent_ple_conv [B, 8192, 9+T]` (usado quando `T == 8`).
        @param com_argmax Se `False` (e `usar_logits_hip=False`), omite `lm_head_argmax` para lotes 100% `temp > 0`.
        @return None
        @llmdoc 100% slot-independente e capturável em 1 único HIP Graph por `(B, eh_longo)`. Salva
                `_buf_mixed_final_lote[:L]` (128 KiB) para fallback quando `usar_logits_hip=False`.
        """
        t = self.torch
        lib_dec = self._lib_dec
        T = int(T)
        L = B * T
        stream = t.cuda.current_stream().cuda_stream

        emb_peso = self.pesos_gpu["model.embed_tokens.weight"]
        x = self._buf_x_target_lote_final[:L]
        if (
            lib_dec.mk_q4_embed_broadcast_hc_bf16(
                self._buf_ids_target_lote_gpu.data_ptr(),
                emb_peso.data_ptr(),
                x.data_ptr(),
                L,
                int(emb_peso.shape[0]),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_embed_broadcast_hc_bf16 (target batch) failed")

        for camada in range(NUM_CAMADAS_QWEN4):
            if camada == 1:
                self._aplicar_ple_camada1_lote_rapido(
                    x,
                    B,
                    T,
                    stream,
                    ids_ple_ext_buf=ids_ple_ext_buf,
                    ent_ple_conv_buf=ent_ple_conv_buf,
                )

            pa = f"model.layers.{camada}.attn_hyper_connection"
            mixed_a, raw_a = self._hc_misturar_decode_rapido(
                x,
                self.pesos_gpu[f"{pa}.hc_norm.weight"],
                self.pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
                self.pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
                self.pesos_gpu[f"{pa}.block_inject_weight.weight"],
                L,
                stream,
            )
            if taps_dflash2_dest is not None:
                idx_tap_df = self._dflash2_mapa_camadas.get(camada)
                if idx_tap_df is not None:
                    self._dflash2_motor.copiar_tap_mixed_a(
                        mixed_a, taps_dflash2_dest, idx_tap_df, stream_ptr=stream
                    )

            if camada in CAMADAS_QSA_QWEN4:
                self._aplicar_qsa_lote_rapido(
                    mixed_a,
                    x,
                    raw_a,
                    prefixo_camada=f"model.layers.{camada}.self_attn",
                    pos_ptr_gpu=self._buf_pos_lote_gpu,
                    rope_deslocamento=0,
                    B=B,
                    T=T,
                    eh_longo=eh_longo,
                    stream=stream,
                )
            else:
                idx_gdn = MAPA_INDICE_GDN_QWEN4[camada]
                pg = f"model.layers.{camada}.linear_attn"
                qkvzba_dst = self._buf_qkvzba_gdn_lote_all[idx_gdn, :L]
                self._executar_gemm_skinny_bf16(
                    mixed_a,
                    self.pesos_gpu[f"{pg}.in_proj_qkvzba.weight"],
                    qkvzba_dst,
                    stream,
                    "GDN in_proj batch",
                )

                gated_gdn = self._buf_gdn_gated[:L]
                usar_gdn_fundido = (
                    B >= self._limites.qwen4_gdn_fundir_min_b
                )
                if (
                    lib_dec.mk_q4_gdn_passo_fundido_replay_bf16(
                        qkvzba_dst.data_ptr(),
                        self._buf_gdn_conv_ptrs_lote_gpu[idx_gdn].data_ptr(),
                        self._buf_gdn_s_ptrs_lote_gpu[idx_gdn].data_ptr(),
                        self._buf_slot_ids_lote_gpu.data_ptr(),
                        self._dev_gdn_replay_n.data_ptr(),
                        self._dev_gdn_buf_idx.data_ptr(),
                        self._gdn_replay_buf_all[idx_gdn].data_ptr(),
                        self.pesos_gpu[f"{pg}.conv1d.weight"].data_ptr(),
                        self.pesos_gpu[f"{pg}.A_log"].data_ptr(),
                        self.pesos_gpu[f"{pg}.dt_bias"].data_ptr(),
                        self.pesos_gpu[f"{pg}.norm.weight"].data_ptr(),
                        gated_gdn.data_ptr(),
                        int(getattr(self, "_gdn_replay_n_vagas", self.vagas + 1)),
                        int(getattr(self, "_gdn_replay_t_cap", T_PASSO_LOOKUP_T8)),
                        B,
                        T,
                        1 if usar_gdn_fundido else 0,
                        stream,
                    )
                    != 0
                ):
                    raise RuntimeError("mk_q4_gdn_passo_fundido_replay_bf16 (batch) failed")

                self._executar_out_proj_hc_injetar_q4(
                    gated_gdn,
                    self.pesos_gpu[f"{pg}.out_proj.weight"],
                    raw_a,
                    x,
                    L,
                    stream,
                    "GDN batch",
                )

            pm = f"model.layers.{camada}.mlp_hyper_connection"
            mixed_m, raw_m = self._hc_misturar_decode_rapido(
                x,
                self.pesos_gpu[f"{pm}.hc_norm.weight"],
                self.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
                self.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
                self.pesos_gpu[f"{pm}.block_inject_weight.weight"],
                L,
                stream,
            )
            self._aplicar_moe_e_injetar_decode_rapido(
                x,
                mixed_m,
                raw_m,
                prefixo_camada=f"model.layers.{camada}.mlp",
                L=L,
                stream=stream,
            )

        pf = "model.hyper_connection_mixer"
        mixed_final, _ = self._hc_misturar_decode_rapido(
            x,
            self.pesos_gpu[f"{pf}.hc_norm.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_up.weight"],
            None,
            L,
            stream,
            mixed_out_buf=self._buf_mixed_final_lote[:L],
        )
        if usar_logits_hip:
            self._executar_lm_head_logits_rapido(
                mixed_final.data_ptr(),
                self._buf_logits_lote_bf16.data_ptr(),
                L,
                stream,
                f"target batch B={B} temp",
            )
        elif com_argmax:
            self._executar_lm_head_argmax_rapido(
                mixed_final.data_ptr(),
                self._buf_alvos_i32_gpu.data_ptr(),
                L,
                stream,
                "target batch",
                linhas_invalidas_ptr=self._buf_linhas_invalidas_gpu.data_ptr(),
            )

    def _executar_camada_draft_lote_rapido(
        self,
        x_hidden: Any,
        ids_entrada: Any,
        *,
        pos_ptr_gpu: Any,
        B: int,
        T: int,
        eh_longo: bool,
        stream: int,
    ) -> tuple[Any, Any]:
        """Executa 1 passada da camada draft `mtp.layers.0` em lote (`L = B * T`, CUDAGraph-safe).

        @param x_hidden Hidden HC BF16 `[B * T, 8192]`.
        @param ids_entrada Tensor GPU `int32/int64 [B * T]`.
        @param pos_ptr_gpu Tensor GPU `int32 [B]` com a posição lógica de cada requisição no KV do draft.
        @param B Tamanho do bucket (`2`, `4` ou `8`).
        @param T Tokens por requisição (`4` no draft_sync, `1` na cadeia draft).
        @param eh_longo `True` para QSA esparso Radix Top-512.
        @param stream Ponteiro `hipStream_t` da stream ativa.
        @return Tupla `(x_d [B * T, 8192], mixed_f [B * T, 2048])`.
        @llmdoc Funde `o_proj + hc_injetar` e MoE 4-em-1 na camada draft para máxima eficiência em lote. Prólogo MTP3:
                `mk_q4_draft_prologo_norm_bf16` funde `embed_gemma_rmsnorm(D=2048)` || `gemma_rmsnorm(D=8192)` em 1
                lançamento (0-ULP vs os dois kernels legados).
        """
        F = self.torch.nn.functional
        lib_dec = self._lib_dec
        L = B * T

        emb_peso = self.pesos_gpu["model.embed_tokens.weight"]
        e_n = self._buf_draft_en_lote[:L]
        h_n = self._buf_draft_hn_lote[:L]
        eh_i32 = 1 if ids_entrada.dtype == self.torch.int32 else 0
        if (
            lib_dec.mk_q4_draft_prologo_norm_bf16(
                ids_entrada.data_ptr(),
                eh_i32,
                emb_peso.data_ptr(),
                self.pesos_gpu["draft::mtp.pre_fc_norm_embedding.weight"].data_ptr(),
                e_n.data_ptr(),
                x_hidden.data_ptr(),
                self.pesos_gpu["draft::mtp.pre_fc_norm_hidden.weight"].data_ptr(),
                h_n.data_ptr(),
                L,
                int(emb_peso.shape[0]),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_draft_prologo_norm_bf16 (draft batch) failed")
        if (
            getattr(self, "_buf_draft_efc_lote", None) is not None
        ):
            e_fc = self._executar_gemm_skinny_bf16(
                e_n,
                self.pesos_gpu["draft::mtp.fc_embedding.weight"],
                self._buf_draft_efc_lote,
                stream,
                "MTP fc_embedding batch",
            )
        else:
            e_fc = F.linear(e_n, self.pesos_gpu["draft::mtp.fc_embedding.weight"])
        if (
            getattr(self, "_buf_draft_hfc_lote", None) is not None
        ):
            h_fc = self._executar_gemm_skinny_bf16(
                h_n.view(L * HC_RAMOS, OCULTO_QWEN4),
                self.pesos_gpu["draft::mtp.fc_hidden.weight"],
                self._buf_draft_hfc_lote,
                stream,
                "MTP fc_hidden batch",
            )
        else:
            h_fc = F.linear(h_n.view(L * HC_RAMOS, OCULTO_QWEN4), self.pesos_gpu["draft::mtp.fc_hidden.weight"])

        x_d = self._buf_draft_xd_lote[:L]
        if lib_dec.mk_q4_draft_somar_h_e_bf16(h_fc.data_ptr(), e_fc.data_ptr(), x_d.data_ptr(), L, stream) != 0:
            raise RuntimeError("mk_q4_draft_somar_h_e_bf16 (batch) failed")

        pa = "draft::model.layers.0.attn_hyper_connection"
        mixed_a, raw_a = self._hc_misturar_decode_rapido(
            x_d,
            self.pesos_gpu[f"{pa}.hc_norm.weight"],
            self.pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
            self.pesos_gpu[f"{pa}.block_inject_weight.weight"],
            L,
            stream,
        )
        self._aplicar_qsa_lote_rapido(
            mixed_a,
            x_d,
            raw_a,
            prefixo_camada="draft::model.layers.0.self_attn",
            pos_ptr_gpu=pos_ptr_gpu,
            rope_deslocamento=1,
            B=B,
            T=T,
            eh_longo=eh_longo,
            stream=stream,
        )

        pm = "draft::model.layers.0.mlp_hyper_connection"
        mixed_m, raw_m = self._hc_misturar_decode_rapido(
            x_d,
            self.pesos_gpu[f"{pm}.hc_norm.weight"],
            self.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
            self.pesos_gpu[f"{pm}.block_inject_weight.weight"],
            L,
            stream,
        )
        self._aplicar_moe_e_injetar_decode_rapido(
            x_d,
            mixed_m,
            raw_m,
            prefixo_camada="draft::model.layers.0.mlp",
            L=L,
            stream=stream,
        )

        pf = "draft::model.hyper_connection_mixer"
        mixed_f, _ = self._hc_misturar_decode_rapido(
            x_d,
            self.pesos_gpu[f"{pf}.hc_norm.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_down.weight"],
            self.pesos_gpu[f"{pf}.input_mix_weight_up.weight"],
            None,
            L,
            stream,
        )
        return x_d, mixed_f

    def _corpo_draft_lote_rapido(self, B: int, eh_longo: bool) -> None:
        """Executa `commit_rollback + draft_sync (L=B*4) + selecionar_raiz + draft_cadeia (L=B)` em 1 HIP Graph.

        @param B Tamanho do bucket (`2`, `4` ou `8`).
        @param eh_longo `True` se qualquer requisição do lote excede `LIMIAR_QSA_FLASH_CAUSAL`.
        @return None
        @llmdoc Gera `[d1, d2, d3]` em `_buf_drafts_out_lote_i32_gpu[:, :B]` para todas as `B` requisições em paralelo.
        """
        t = self.torch
        lib_dec = self._lib_dec
        T = T_PASSO_MTP
        L = B * T
        stream = t.cuda.current_stream().cuda_stream

        if (
            lib_dec.mk_q4_commit_conv_e_marcar_replay_batched(
                self._buf_ple_conv_ptrs_lote_gpu.data_ptr(),
                self._buf_ent_ple_conv_lote.data_ptr(),
                self._buf_gdn_conv_ptrs_lote_gpu.data_ptr(),
                self._buf_qkvzba_gdn_lote_all.data_ptr(),
                self._buf_aceitos_lote_gpu.data_ptr(),
                self._buf_slot_ids_lote_gpu.data_ptr(),
                self._dev_gdn_replay_n.data_ptr(),
                self._dev_gdn_buf_idx.data_ptr(),
                self._b_max_lote,
                int(self._buf_qkvzba_gdn_lote_all.shape[1]),
                GDN_QKVZBA_QWEN4,
                int(getattr(self, "_gdn_replay_n_vagas", self.vagas + 1)),
                B,
                T,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_commit_conv_e_marcar_replay_batched (batch) failed")

        espalhar_ok = (
            getattr(self, "_buf_slot_ids_lote_gpu", None) is not None
        )

        x_d_sync, mixed_sync = self._executar_camada_draft_lote_rapido(
            self._buf_x_target_lote_final[:L],
            self._buf_ids_draft_sync_lote_gpu[:L],
            pos_ptr_gpu=self._buf_pos_draft_sync_lote_gpu,
            B=B,
            T=T,
            eh_longo=eh_longo,
            stream=stream,
        )
        if (
            lib_dec.mk_q4_selecionar_raiz_draft_batched(
                x_d_sync.data_ptr(),
                mixed_sync.data_ptr(),
                self._buf_aceitos_lote_gpu.data_ptr(),
                self._buf_x_d_raiz_lote.data_ptr(),
                self._buf_mixed_d1_lote.data_ptr(),
                B,
                T,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_selecionar_raiz_draft_batched failed")

        self._executar_lm_head_argmax_rapido(
            self._buf_mixed_d1_lote[:B].data_ptr(),
            self._buf_drafts_out_lote_i32_gpu[0, :B].data_ptr(),
            B,
            stream,
            "draft batch d1",
        )

        x_d2, mixed_d2 = self._executar_camada_draft_lote_rapido(
            self._buf_x_d_raiz_lote[:B],
            self._buf_drafts_out_lote_i32_gpu[0, :B],
            pos_ptr_gpu=self._buf_pos_draft_s1_lote_gpu,
            B=B,
            T=1,
            eh_longo=eh_longo,
            stream=stream,
        )
        self._executar_lm_head_argmax_rapido(
            mixed_d2.data_ptr(),
            self._buf_drafts_out_lote_i32_gpu[1, :B].data_ptr(),
            B,
            stream,
            "draft batch d2",
        )

        _, mixed_d3 = self._executar_camada_draft_lote_rapido(
            x_d2,
            self._buf_drafts_out_lote_i32_gpu[1, :B],
            pos_ptr_gpu=self._buf_pos_draft_s2_lote_gpu,
            B=B,
            T=1,
            eh_longo=eh_longo,
            stream=stream,
        )
        self._executar_lm_head_argmax_rapido(
            mixed_d3.data_ptr(),
            self._buf_drafts_out_lote_i32_gpu[2, :B].data_ptr(),
            B,
            stream,
            "draft batch d3",
        )

        if espalhar_ok:
            if (
                lib_dec.mk_q4_espalhar_estados_lote_bf16(
                    self._buf_x_target_lote_final.data_ptr(),
                    self._buf_x_d_raiz_lote.data_ptr(),
                    self._buf_mixed_d1_lote.data_ptr(),
                    self._buf_aceitos_lote_gpu.data_ptr(),
                    self._buf_slot_ids_lote_gpu.data_ptr(),
                    self._buf_h_alvo_por_slot.data_ptr(),
                    self._buf_x_d_raiz_por_slot.data_ptr(),
                    self._buf_mixed_d1_por_slot.data_ptr(),
                    self.vagas,
                    B,
                    T,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_espalhar_estados_lote_bf16 failed")

    def _backup_slots_gdn_ple(self, slot_ids: list[int], *, comitar_gdn: bool = True) -> Any:
        """Salva backup dos estados recorrentes GDN+PLE e metadados de replay de `slot_ids` antes de warmup+captura.

        @param slot_ids Lista de índices físicos dos slots a proteger durante warmup + captura de HIP Graph.
        @param comitar_gdn Quando `True` (padrão, antes do target executar), comita eventual replay pendente em
                           `estado_S`. Deve ser `False` quando o target do mesmo passo já consumiu o replay
                           pendente em `estado_S` sem zerar `dev_gdn_replay_n` (ex.: captura do draft em lote),
                           evitando duplo commit nas 30 camadas GDN.
        @return Callback `_restaurar()` que restaura integralmente os estados salvos.
        @llmdoc Protege `estado_S`, `conv_state`, `ple_conv_state`, `dev_gdn_replay_n`, `dev_gdn_buf_idx`,
                `_gdn_replay_sujo_slots`, máscara de `presence_penalty` e cauda `raw_key_cache`.
        """
        unicos = sorted(set(int(s) for s in slot_ids if int(s) >= 0))
        if comitar_gdn:
            self._garantir_gdn_comitado_slots(unicos)
        bkp_s = {
            s: [self.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"][s].clone() for c in CAMADAS_GDN_QWEN4]
            for s in unicos
        }
        bkp_h = {
            s: [self.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"][s].clone() for c in CAMADAS_GDN_QWEN4]
            for s in unicos
        }
        bkp_ple = {s: self.estados_gpu["model.layers.1.ple.ple_conv_state"][s].clone() for s in unicos}
        dev_n = getattr(self, "_dev_gdn_replay_n", None)
        dev_b = getattr(self, "_dev_gdn_buf_idx", None)
        bkp_rep_n = dev_n.clone() if dev_n is not None else None
        bkp_rep_b = dev_b.clone() if dev_b is not None else None
        bkp_sujos = set(getattr(self, "_gdn_replay_sujo_slots", set()))
        buf_pres = self._buf_presenca_bits_gpu
        bkp_pres = (
            {s: buf_pres[s].clone() for s in unicos if s < int(buf_pres.shape[0])}
        )
        bkp_raw: dict[int, list[tuple[Any, Any]]] = {}
        for s in unicos:
            itens_raw_s: list[tuple[Any, Any]] = []
            for p_qsa in self._prefixos_qsa:
                t_raw = self.estados_gpu.get(f"{p_qsa}.raw_key_cache")
                if t_raw is not None and s < int(t_raw.shape[0]):
                    itens_raw_s.append((t_raw, t_raw[s].clone()))
            if itens_raw_s:
                bkp_raw[s] = itens_raw_s

        def _restaurar() -> None:
            for s in unicos:
                for idx_c, c in enumerate(CAMADAS_GDN_QWEN4):
                    self.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"][s].copy_(bkp_s[s][idx_c])
                    self.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"][s].copy_(bkp_h[s][idx_c])
                self.estados_gpu["model.layers.1.ple.ple_conv_state"][s].copy_(bkp_ple[s])
                for t_raw_dst, snap_raw_s in bkp_raw.get(s, ()):
                    t_raw_dst[s].copy_(snap_raw_s)
            for s_p, b_p in bkp_pres.items():
                buf_pres[s_p].copy_(b_p)
            if dev_n is not None and bkp_rep_n is not None:
                dev_n.copy_(bkp_rep_n)
            if dev_b is not None and bkp_rep_b is not None:
                dev_b.copy_(bkp_rep_b)
            self._gdn_replay_sujo_slots = set(bkp_sujos)

        return _restaurar

    def _executar_target_lote_rapido(self, B: int, eh_longo: bool, slot_ids: list[int]) -> None:
        """Executa target batched `B in 2..8` via HIP Graph (1 grafo por `(B, eh_longo)`, independente de slots)."""
        t = self.torch
        chave = (B, eh_longo)
        grafo = self._grafos_target_lote.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(slot_ids)
            return

        taps_dest = self._taps_dest_mtp3_se_ativo(B, T_PASSO_MTP)

        restaurar = None
        restaurar = self._backup_slots_gdn_ple(slot_ids)
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                if taps_dest is not None:
                    self._corpo_target_lote_rapido(B, eh_longo, taps_dflash2_dest=taps_dest)
                else:
                    self._corpo_target_lote_rapido(B, eh_longo)
                restaurar()
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                if taps_dest is not None:
                    self._corpo_target_lote_rapido(B, eh_longo, taps_dflash2_dest=taps_dest)
                else:
                    self._corpo_target_lote_rapido(B, eh_longo)
        cur_stream.wait_stream(s_cap)
        restaurar()
        self._grafos_target_lote[chave] = g
        self._log(
            f"[engine-q4] HIP Graph target batch captured (B={B}, L={B * T_PASSO_MTP}, "
            f"longo={eh_longo}; total_lote={len(self._grafos_target_lote)})."
        )
        g.replay()
        self._registrar_gdn_replay_sujo(slot_ids)

    def _executar_draft_lote_rapido(self, B: int, eh_longo: bool, slot_ids: list[int]) -> None:
        """Executa `commit_rollback + draft_sync + draft_cadeia` batched `B in 2..8` via 1 HIP Graph."""
        t = self.torch
        chave = (B, eh_longo)
        grafo = self._grafos_draft_lote.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(slot_ids)
            return


        restaurar = None
        # O target do mesmo passo já aplicou o replay pendente em `estado_S` sem zerar `dev_gdn_replay_n`;
        # passar `comitar_gdn=False` evita duplo commit em `estado_S` nas 30 camadas GDN.
        restaurar = self._backup_slots_gdn_ple(slot_ids, comitar_gdn=False)
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                self._corpo_draft_lote_rapido(B, eh_longo)
                restaurar()
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                self._corpo_draft_lote_rapido(B, eh_longo)
        cur_stream.wait_stream(s_cap)
        restaurar()
        self._grafos_draft_lote[chave] = g
        self._log(
            f"[engine-q4] HIP Graph draft batch captured (B={B}, longo={eh_longo}; "
            f"total_draft_lote={len(self._grafos_draft_lote)})."
        )
        g.replay()
        self._registrar_gdn_replay_sujo(slot_ids)

    def _corpo_megagrafo_lote_rapido(self, B: int, eh_longo: bool) -> None:
        """Corpo unificado do Mega-Grafo batched Greedy `B in 2..8` (`T = 4`, MTP3, 100% GPU).

        @param B Tamanho do bucket (`2`, `4` ou `8`).
        @param eh_longo `False` para QSA denso (`<= 2048`), `True` para esparso Radix Top-512 (`> 2048`).
        @return None
        @throws RuntimeError Se qualquer kernel HIP do pipeline retornar erro diferente de `0`.
        @llmdoc Equivalência numérica sujeita à validação em silício (sem afirmação de paridade bit-a-bit não medida).
        """
        t = self.torch
        lib_dec = self._lib_dec
        stream = t.cuda.current_stream().cuda_stream

        taps_dest = self._taps_dest_mtp3_se_ativo(B, T_PASSO_MTP)
        if taps_dest is not None:
            self._corpo_target_lote_rapido(B, eh_longo, taps_dflash2_dest=taps_dest)
        else:
            self._corpo_target_lote_rapido(B, eh_longo)

        if (
            lib_dec.mk_q4_verificar_greedy_preparar_draft_batched(
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_ids_target_lote_gpu.data_ptr(),
                self._buf_pos_lote_gpu.data_ptr(),
                self._buf_slot_ids_lote_gpu.data_ptr(),
                self._buf_aceitos_lote_gpu.data_ptr(),
                self._buf_ids_draft_sync_lote_gpu.data_ptr(),
                self._buf_pos_draft_sync_lote_gpu.data_ptr(),
                self._buf_pos_draft_s1_lote_gpu.data_ptr(),
                self._buf_pos_draft_s2_lote_gpu.data_ptr(),
                B,
                int(self.vagas),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_verificar_greedy_preparar_draft_batched failed")

        self._corpo_draft_lote_rapido(B, eh_longo)

        if (
            lib_dec.mk_q4_empacotar_saida_megagrafo_batched(
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_aceitos_lote_gpu.data_ptr(),
                self._buf_drafts_out_lote_i32_gpu.data_ptr(),
                *placa_ativa().ponteiros_linhas_invalidas(self._buf_linhas_invalidas_gpu.data_ptr()),
                self._buf_saida_megagrafo_lote_gpu.data_ptr(),
                *placa_ativa().ponteiros_linhas_invalidas(self._buf_vagas_invalidas_lote_gpu.data_ptr()),
                B,
                int(self._b_max_lote),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_empacotar_saida_megagrafo_batched failed")

    def _executar_megagrafo_lote_rapido(self, B: int, eh_longo: bool, slot_ids: list[int]) -> None:
        """Executa o Mega-Grafo único batched Greedy `B in 2..8` via HIP Graph (agnóstico a slots).

        @param B Tamanho do bucket (`2`, `4` ou `8`).
        @param eh_longo `False` para QSA denso (`<= 2048`), `True` para esparso Radix Top-512 (`> 2048`).
        @param slot_ids Lista de slots do bucket usada para backup/restore GDN+PLE na primeira captura.
        @return None
        """
        t = self.torch
        chave = (B, eh_longo)
        grafos = getattr(self, "_grafos_megagrafo_lote", None)
        if grafos is None:
            grafos = {}
            self._grafos_megagrafo_lote = grafos
        grafo = grafos.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(slot_ids)
            return

        restaurar = None
        restaurar = self._backup_slots_gdn_ple(slot_ids)
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                self._corpo_megagrafo_lote_rapido(B, eh_longo)
                restaurar()
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                self._corpo_megagrafo_lote_rapido(B, eh_longo)
        cur_stream.wait_stream(s_cap)
        restaurar()
        grafos[chave] = g
        self._log(
            f"[engine-q4] Single batch Mega-Graph captured (B={B}, L={B * T_PASSO_MTP}, "
            f"longo={eh_longo}; total_megagrafo_lote={len(grafos)})."
        )
        g.replay()
        self._registrar_gdn_replay_sujo(slot_ids)

    def _corpo_megagrafo_lote_temp_rapido(self, B: int, eh_longo: bool) -> None:
        """Corpo unificado do Mega-Grafo batched `B in 2..8` em `temperatura > 0` e lotes mistos (ABI v15).

        @param B Tamanho do bucket (`2..8`, sem pad para `B=3, 5, 6, 7`).
        @param eh_longo `False` para QSA denso (`<= 2048`), `True` para esparso Radix Top-512 (`> 2048`).
        @return None
        @throws RuntimeError Se qualquer kernel HIP do pipeline retornar erro diferente de `0`.
        @llmdoc Encadeia num ÚNICO HIP Graph: `_corpo_target_lote_rapido(B, eh_longo, usar_logits_hip=True)` (1 única
                leitura NT de `lm_head.weight`!) -> `mk_q4_amostrar_leviathan_preparar_draft_lote` ->
                `_corpo_draft_lote_rapido(B, eh_longo)` -> `mk_q4_empacotar_saida_megagrafo_batched`.
        """
        t = self.torch
        lib_dec = self._lib_dec
        stream = t.cuda.current_stream().cuda_stream

        taps_dest = self._taps_dest_mtp3_se_ativo(B, T_PASSO_MTP)
        usar_poda2_topk = (B * T_PASSO_MTP <= self._limites.qwen4_poda2_topk_max_l)
        kwargs_tgt_lote: dict[str, Any] = {"usar_logits_hip": not usar_poda2_topk}
        if taps_dest is not None:
            kwargs_tgt_lote["taps_dflash2_dest"] = taps_dest
        if usar_poda2_topk:
            kwargs_tgt_lote["com_argmax"] = False
        self._corpo_target_lote_rapido(B, eh_longo, **kwargs_tgt_lote)

        if usar_poda2_topk:
            poda2 = self._lm_head_poda2
            if (
                lib_dec.mk_q4_lm_head_poda2_topk_logits_bf16(
                    self._buf_mixed_final_lote[: B * T_PASSO_MTP].data_ptr(),
                    self.pesos_gpu["lm_head.weight"].data_ptr(),
                    poda2["q8"].data_ptr(),
                    poda2["escala"].data_ptr(),
                    poda2["cota"].data_ptr(),
                    self._buf_poda_tile_sup.data_ptr(),
                    self._buf_poda_wave_lmax.data_ptr(),
                    self._buf_poda_cand_tiles.data_ptr(),
                    self._buf_poda_cand_cnt.data_ptr(),
                    self._buf_logits_lote_bf16.data_ptr(),
                    self._buf_lm_max_vals.data_ptr(),
                    self._buf_slot_ids_lote_gpu.data_ptr(),
                    self._buf_params_amostragem_lote_gpu.data_ptr(),
                    0,
                    0,
                    self._buf_presenca_bits_gpu.data_ptr(),
                    self._buf_ids_target_lote_gpu.data_ptr(),
                    1,
                    T_PASSO_MTP,
                    1,
                    self._buf_pp_lote_gpu.data_ptr(),
                    B,
                    T_PASSO_MTP,
                    int(self.vagas),
                    VOCAB_QWEN4,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_lm_head_poda2_topk_logits_bf16 (megagrafo batch temp) failed")
        elif (
            (lib_dec.mk_q4_aplicar_presence_penalty_lote_bf16(
                self._buf_logits_lote_bf16.data_ptr(),
                self._buf_lm_max_vals.data_ptr(),
                self._buf_presenca_bits_gpu.data_ptr(),
                self._buf_ids_target_lote_gpu.data_ptr(),
                1,
                self._buf_slot_ids_lote_gpu.data_ptr(),
                self._buf_pp_lote_gpu.data_ptr(),
                B,
                T_PASSO_MTP,
                int(self.vagas),
                VOCAB_QWEN4,
                stream,
            )
            != 0)
        ):
            raise RuntimeError("mk_q4_aplicar_presence_penalty_lote_bf16 (megagrafo batch temp) failed")

        if (
            lib_dec.mk_q4_amostrar_leviathan_preparar_draft_lote(
                self._buf_logits_lote_bf16.data_ptr(),
                self._buf_lm_max_vals.data_ptr(),
                self._buf_hist_leviathan_u32.data_ptr(),
                self._buf_ids_target_lote_gpu.data_ptr(),
                self._buf_pos_lote_gpu.data_ptr(),
                self._buf_slot_ids_lote_gpu.data_ptr(),
                self._buf_params_amostragem_lote_gpu.data_ptr(),
                self._buf_scratch_leviathan_i32.data_ptr(),
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_aceitos_lote_gpu.data_ptr(),
                self._buf_ids_draft_sync_lote_gpu.data_ptr(),
                self._buf_pos_draft_sync_lote_gpu.data_ptr(),
                self._buf_pos_draft_s1_lote_gpu.data_ptr(),
                self._buf_pos_draft_s2_lote_gpu.data_ptr(),
                B,
                int(self.vagas),
                VOCAB_QWEN4,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_amostrar_leviathan_preparar_draft_lote (megagrafo batch temp) failed")

        if (
            (lib_dec.mk_q4_marcar_presenca_aceitos_lote(
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_aceitos_lote_gpu.data_ptr(),
                self._buf_slot_ids_lote_gpu.data_ptr(),
                self._buf_presenca_bits_gpu.data_ptr(),
                B,
                T_PASSO_MTP,
                T_PASSO_MTP,
                int(self.vagas),
                VOCAB_QWEN4,
                stream,
            )
            != 0)
        ):
            raise RuntimeError("mk_q4_marcar_presenca_aceitos_lote (megagrafo batch temp) failed")

        self._corpo_draft_lote_rapido(B, eh_longo)

        if (
            lib_dec.mk_q4_empacotar_saida_megagrafo_batched(
                self._buf_alvos_i32_gpu.data_ptr(),
                self._buf_aceitos_lote_gpu.data_ptr(),
                self._buf_drafts_out_lote_i32_gpu.data_ptr(),
                *placa_ativa().ponteiros_linhas_invalidas(0),
                self._buf_saida_megagrafo_lote_gpu.data_ptr(),
                *placa_ativa().ponteiros_linhas_invalidas(self._buf_vagas_invalidas_lote_gpu.data_ptr()),
                B,
                int(self._b_max_lote),
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_empacotar_saida_megagrafo_batched (temp) failed")

    def _executar_megagrafo_lote_temp_rapido(self, B: int, eh_longo: bool, slot_ids: list[int]) -> None:
        """Executa o Mega-Grafo único batched `B in 2..8` em `temperatura > 0` / misto via HIP Graph.

        @param B Tamanho do bucket (`2..8`).
        @param eh_longo `False` para QSA denso (`<= 2048`), `True` para esparso Radix Top-512 (`> 2048`).
        @param slot_ids Lista de slots do bucket usada para backup/restore GDN+PLE na primeira captura.
        @return None
        @llmdoc Invariante a slots e a combinações de greedy/`temp > 0`/`top_p`/`top_k`/`min_p`/seeds por vaga.
        """
        t = self.torch
        chave = (B, eh_longo)
        grafos = getattr(self, "_grafos_megagrafo_lote_temp", None)
        if grafos is None:
            grafos = {}
            self._grafos_megagrafo_lote_temp = grafos
        grafo = grafos.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(slot_ids)
            return

        restaurar = None
        restaurar = self._backup_slots_gdn_ple(slot_ids)
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                self._corpo_megagrafo_lote_temp_rapido(B, eh_longo)
                restaurar()
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                self._corpo_megagrafo_lote_temp_rapido(B, eh_longo)
        cur_stream.wait_stream(s_cap)
        restaurar()
        grafos[chave] = g
        self._log(
            f"[engine-q4] Single batch temp>0 Mega-Graph captured (B={B}, L={B * T_PASSO_MTP}, "
            f"longo={eh_longo}; total_megagrafo_lote_temp={len(grafos)})."
        )
        g.replay()
        self._registrar_gdn_replay_sujo(slot_ids)

    def _preaquecer_roteamento_moe_prefill(
        self,
        tamanhos_l: tuple[int, ...] = (4096, CHUNK_PREFILL_QWEN4),
    ) -> None:
        """Aquece `rocprim` (`topk`/`argsort`/`bincount`/`cumsum`) e shapes `rocBLAS/Tensile` + `bmm` WY em `L = 16384`.

        @param tamanhos_l Tupla de comprimentos `L` representativos (padrão `(4096, 16384)`, i.e. `R = 32k` e `131k`).
        @return None
        @llmdoc Elimina o stall frio de `~1,81 s` de `rocprim` e a carga tardia de code objects Tensile BF16 / expansão
                de segmentos do caching allocator no 1º chunk longo `L = 16.384` (64k/128k), espelhando o warmup já
                validado no Flash-Next sem duplicar pesos em HBM3.
        """
        t = self.torch
        F = t.nn.functional
        pesos = getattr(self, "pesos_gpu", None) or {}
        cos_ref = getattr(self, "_cos_cache", None)
        dispositivo = cos_ref.device if cos_ref is not None else t.device("cuda:0")
        with t.inference_mode():
            placa_ativa().preaquecer_ordem_moe_prefill(t, tamanhos_l, dispositivo, rotas=TOPK_MOE_QWEN4, especialistas=EXPERTS_QWEN4)

            # Aquece shapes `rocBLAS/Tensile` de `L = max(tamanhos_l)` (1 chamada por família única de GEMM e `bmm` WY).
            tamanhos_pos = [int(v) for v in tamanhos_l if int(v) > 0]
            l_longo = max(tamanhos_pos) if tamanhos_pos else 0
            if l_longo > 0 and pesos:
                chaves_gemm = (
                    "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                    "model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                    "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                    "model.layers.0.linear_attn.in_proj_qkvzba.weight",
                    "model.layers.0.linear_attn.out_proj.weight",
                    "model.layers.3.self_attn.qkv_proj.weight",
                    "model.layers.3.self_attn.indexer.index_qk_proj.weight",
                    "model.layers.3.self_attn.o_proj.weight",
                    "model.layers.0.mlp.w_moe_rt_shgu",
                    "model.layers.0.mlp.shared_expert.down_proj.weight",
                    "model.layers.1.ple.key_proj.weight",
                    "model.layers.1.ple.value_proj.weight",
                    "draft::mtp.fc_embedding.weight",
                    "draft::mtp.fc_hidden.weight",
                )
                buf_in_por_k: dict[int, Any] = {}
                for ch_w in chaves_gemm:
                    w = pesos.get(ch_w)
                    if w is None or getattr(w, "ndim", 0) != 2:
                        continue
                    k_dim = int(w.shape[1])
                    m_alvo = l_longo * HC_RAMOS if ch_w == "draft::mtp.fc_hidden.weight" else l_longo
                    chave_buf = (m_alvo, k_dim)
                    x_in = buf_in_por_k.get(chave_buf)
                    if x_in is None:
                        x_in = t.zeros((m_alvo, k_dim), dtype=w.dtype, device=w.device)
                        buf_in_por_k[chave_buf] = x_in
                    _y = F.linear(x_in, w)
                    del _y
                buf_in_por_k.clear()

                # Aquece `torch.bmm` do pipeline WY GDN (`num_chunks * 32`, `CS=64`, `D=128`).
                n_mat = ((l_longo + CHUNK_GDN_WY - 1) // CHUNK_GDN_WY) * GDN_HV_QWEN4
                k_bmm = t.zeros((n_mat, CHUNK_GDN_WY, GDN_D_QWEN4), dtype=t.bfloat16, device=dispositivo)
                m_bmm = t.bmm(k_bmm, k_bmm.transpose(1, 2))
                _u_bmm = t.bmm(m_bmm, k_bmm)
                del k_bmm, m_bmm, _u_bmm

    def _preaquecer_prefill_startup(self) -> None:
        """Executa prefill sintético (`L = 64`) + warmup `rocprim` (`L = 4096/16384`) no slot 0 durante o startup.

        @return None
        @llmdoc Elimina o stall frio da 1ª requisição (~1,5 s rocBLAS + ~1,81 s rocprim/argsort em L=16384) aquecendo
                todos os kernels de prefill (`CHUNK_GDN_WY=64`, HC, PLE, QSA, MoE agrupado FP8, roteamento/ordenação
                `L=16384` e Draft MTP) sem poluir o índice de lookup compartilhado, restaurando 100% do estado do slot
                0 e buffers estáticos no bloco `finally`.
        """
        t = self.torch
        t0 = time.monotonic()
        slot_0 = self._slots[0]
        ids_pre = [1 + (i % 256) for i in range(64)]
        lk_comp_bkp = self._lookup_compartilhado
        self._log("[engine-q4] Prewarming prefill (rocBLAS + prefill.so L=64 + rocprim argsort L=16384)...")
        try:
            self._lookup_compartilhado = None
            self._executar_prefill_slot(slot_0, ids_pre, 0)
            self._preaquecer_roteamento_moe_prefill()
        except Exception as exc:
            self._log(f"[engine-q4] Warning: prefill prewarm failed ({type(exc).__name__}: {exc}); continuing.")
        finally:
            self._lookup_compartilhado = lk_comp_bkp
            t.cuda.synchronize()
            self._resetar_estado_slot(slot_0, salvar_em_ram=False)
            self._buf_paginas_gpu.zero_()
            self._buf_pos_gpu.zero_()
            self._buf_mrope_delta_gpu.zero_()
            self._buf_pos_draft_sync_gpu.zero_()
            self._buf_pos_draft_s1_gpu.zero_()
            self._buf_pos_draft_s2_gpu.zero_()
            self._mrope_delta_b1_gpu_val = None
            t.cuda.synchronize()
        self._log(
            f"[engine-q4] Prefill prewarm completed in {time.monotonic() - t0:.2f}s "
            f"(paginas_usadas={self._alocador_qsa.paginas_usadas})."
        )

    def _preaquecer_grafos_startup(self) -> None:
        """Pré-captura todos os HIP Graphs de decode no startup para eliminar qualquer stall frio no Req #1.

        @return None
        @llmdoc Como `B=1` é 100% agnóstico a slot (`chave = (L, eh_longo, salvar_logits_t1)`), captura
                1 única vez sobre o `slot_0`:
                - `salvar_logits=True` (`temperatura > 0`): `L in (1, 4, 5, 6, 7, 8)` × `eh_longo in (False, True)`
                  (cobre `T=1`, `T=4` MTP3 e todos os comprimentos `T=5..8` do Lookup Leviathan `δ=0`, curto e longo);
                - `salvar_logits=False` (greedy): `L in (1..8)` com `eh_longo=False` e `L in (4, 5, 6, 7, 8)` com
                  `eh_longo=True` (deixando `(L=4, eh_longo=True, logits=False)` por último para `draft_sync`);
                - Apenas eventuais formas raras `L in (2, 3)` com `eh_longo=True` ou `salvar_logits=True` ficam sob
                demanda. Captura também `draft_sync(1..4)`, `draft_cadeia` e os buckets `B=2..8` sobre `_slot_pad`,
                restaurando 100% no bloco `finally`.
        """
        t = self.torch
        t0 = time.monotonic()
        slot_0 = self._slots[0]
        self._log(
            f"[engine-q4] Prewarming HIP Graphs at startup "
            f"(slot-agnostic target B=1 for all {self.vagas} slots: L=1..8 short + L=4..8 long greedy + "
            f"L=1/4..8 temp>0 short/long, draft_mtp={True}, "
            f"buckets_lote={list(getattr(self, '_buckets_lote', (1,)))})..."
        )
        try:
            with t.inference_mode():
                # Aloca 1 página QSA temporária (16 tokens) em slot_0 e sincroniza `_buf_paginas_gpu` (compartilhado).
                self._alocador_qsa.garantir_paginas(
                    slot_0, PAGINA_QSA, self._slots, self._resetar_estado_slot
                )
                self._sincronizar_buf_paginas_slot(slot_0)

                self._buf_pos_gpu.zero_()
                self._buf_mrope_delta_gpu.zero_()
                self._buf_pos_draft_sync_gpu.zero_()
                self._buf_ids_ple_ext_gpu.fill_(EOS_PLE)
                self._buf_ids_target_gpu.zero_()
                self._buf_ids_draft_sync_gpu.zero_()
                self._mrope_delta_b1_gpu_val = 0

                # 1. Target `temperatura > 0` (`L=1` fallback, `L=4` MTP3 e `L=5..8` Lookup Leviathan δ=0, curto e longo).
                for L_temp in (1, T_PASSO_MTP, 5, 6, 7, T_PASSO_LOOKUP_T8):
                    for longo_temp in (False, True):
                        self._executar_target_decode_rapido(0, L_temp, longo_temp, True)

                # 2. Target greedy `L = 1..8` (`eh_longo=False`) + `L = 4..8` (`eh_longo=True`) para eliminar stall frio >2048.
                #    `(L=4, eh_longo=True)` roda por último deixando `_buf_x_target_final[:4]` válido e finito p/ `draft_sync(1..4)`.
                for L_pre in (1, 2, 3, 5, 6, 7, T_PASSO_LOOKUP_T8, T_PASSO_MTP):
                    self._executar_target_decode_rapido(0, L_pre, False, False)
                for L_longo in (5, 6, 7, T_PASSO_LOOKUP_T8, T_PASSO_MTP):
                    self._executar_target_decode_rapido(0, L_longo, True, False)

                # 3. Draft MTP (`draft_sync` para aceitos 1..4 e `draft_cadeia` em `eh_longo=False` e `eh_longo=True`),
                #    independentes de slot (elimina a pausa fria em `_sincronizar_draft_pendente` após `T=8` Lookup).
                for eh_longo_d in (False, True):
                    for aceitos in range(1, T_PASSO_MTP + 1):
                        self._executar_draft_sync_rapido(aceitos, eh_longo_d)
                self._enviar_pos_draft_cadeia_b1(T_PASSO_MTP, T_PASSO_MTP + 1)
                for eh_longo_d in (False, True):
                    self._executar_draft_cadeia_rapido(eh_longo_d)

                # 3b. Mega-Grafo único `B = 1` Greedy e `temp > 0` Leviathan `δ = 0` (`eh_longo = False` e `True`).
                self._buf_pos_gpu.zero_()
                self._buf_pos_draft_sync_gpu.zero_()
                self._buf_aceitos_b1_gpu.fill_(1)
                for eh_longo_mg in (False, True):
                    self._executar_megagrafo_b1_rapido(0, eh_longo_mg)
                self._pin_params_amostragem_b1_u32_np[:] = _empacotar_params_amostragem_req(
                    0.7, 0.95, 0, 0.0, usar_spec=True, seed64=0x123456789ABCDEF0, contexto_max=self.contexto_max
                )
                self._buf_params_amostragem_b1_gpu.copy_(
                    self._pin_params_amostragem_b1, non_blocking=True
                )
                self._buf_pp_b1_gpu.zero_()
                for eh_longo_mg in (False, True):
                    self._executar_megagrafo_b1_temp_rapido(0, eh_longo_mg)

                # 4. Buckets Continuous Batching `B = 2..8` (`eh_longo = False`) sobre o slot dummy `_slot_pad`!
                if (
                    getattr(self, "_buf_pos_lote_gpu", None) is not None
                    and getattr(self, "_b_max_lote", 1) >= 2
                ):
                    s_pad = self._slot_pad
                    n_gdn = len(CAMADAS_GDN_QWEN4)
                    ple_ptrs_np = getattr(self, "_pin_ple_conv_ptrs_lote_np", None)
                    for B_bkt in self._buckets_lote:
                        if B_bkt < 2:
                            continue
                        L_bkt = B_bkt * T_PASSO_MTP
                        self._buf_ids_target_lote_gpu[:L_bkt].zero_()
                        self._buf_ids_ple_ext_lote_gpu[:B_bkt].fill_(EOS_PLE)
                        self._buf_pos_lote_gpu[:B_bkt].zero_()
                        self._buf_mrope_delta_lote_gpu[:B_bkt].zero_()
                        if getattr(self, "_buf_slot_ids_lote_gpu", None) is not None:
                            self._buf_slot_ids_lote_gpu[:B_bkt].fill_(-1)
                        self._buf_paginas_lote_gpu[:B_bkt, :1].fill_(self._pagina_pad)
                        self._buf_aceitos_lote_gpu[:B_bkt].fill_(1)
                        self._buf_ids_draft_sync_lote_gpu[:L_bkt].zero_()
                        self._buf_pos_draft_sync_lote_gpu[:B_bkt].zero_()
                        self._buf_pos_draft_s1_lote_gpu[:B_bkt].fill_(1)
                        self._buf_pos_draft_s2_lote_gpu[:B_bkt].fill_(2)
                        if ple_ptrs_np is not None:
                            ple_ptrs_np[:B_bkt] = self._ple_conv_ptr_por_slot_np[s_pad]
                            self._pin_gdn_conv_ptrs_lote_np[:, :B_bkt] = self._gdn_conv_ptrs_mat_np[:, s_pad : s_pad + 1]
                            self._pin_gdn_s_ptrs_lote_np[:, :B_bkt] = self._gdn_s_ptrs_mat_np[:, s_pad : s_pad + 1]
                        else:
                            for r_i in range(B_bkt):
                                self._pin_ple_conv_ptrs_lote[r_i] = self._ple_conv_ptr_por_slot[s_pad]
                                for idx_c in range(n_gdn):
                                    self._pin_gdn_conv_ptrs_lote[idx_c, r_i] = self._gdn_conv_ptrs_mat[idx_c][s_pad]
                                    self._pin_gdn_s_ptrs_lote[idx_c, r_i] = self._gdn_s_ptrs_mat[idx_c][s_pad]
                        self._buf_ple_conv_ptrs_lote_gpu[:B_bkt].copy_(
                            self._pin_ple_conv_ptrs_lote[:B_bkt], non_blocking=True
                        )
                        self._buf_gdn_conv_ptrs_lote_gpu[:, :B_bkt].copy_(
                            self._pin_gdn_conv_ptrs_lote[:, :B_bkt], non_blocking=True
                        )
                        self._buf_gdn_s_ptrs_lote_gpu[:, :B_bkt].copy_(
                            self._pin_gdn_s_ptrs_lote[:, :B_bkt], non_blocking=True
                        )
                        regimes_lote = (False, True) if getattr(self, "contexto_max", 2048) > 2048 else (False,)
                        for eh_longo_lote in regimes_lote:
                            self._executar_target_lote_rapido(B_bkt, eh_longo_lote, [s_pad])
                            self._executar_draft_lote_rapido(B_bkt, eh_longo_lote, [s_pad])
                            if (
                                getattr(self, "_buf_saida_megagrafo_lote_gpu", None) is not None
                            ):
                                self._executar_megagrafo_lote_rapido(B_bkt, eh_longo_lote, [s_pad])
                                p_def = _empacotar_params_amostragem_req(
                                    0.7, 0.95, 0, 0.0, usar_spec=True, seed64=0x123456789ABCDEF0, contexto_max=self.contexto_max
                                )
                                self._pin_params_amostragem_lote_u32_np[:B_bkt] = p_def
                                self._buf_params_amostragem_lote_gpu[:B_bkt].copy_(
                                    self._pin_params_amostragem_lote[:B_bkt], non_blocking=True
                                )
                                self._buf_pp_lote_gpu[:B_bkt].zero_()
                                self._executar_megagrafo_lote_temp_rapido(B_bkt, eh_longo_lote, [s_pad])

                # 5. Pré-captura dos Mega-Grafos DFlash2 (0 overhead quando `MK_QWEN4_DFLASH2=0`).
                if getattr(self, "_usar_dflash2", False) and self._dflash2_motor is not None:
                    self._preaquecer_megagrafos_dflash2_startup()
        finally:
            t.cuda.synchronize()
            self._resetar_estado_slot(slot_0, salvar_em_ram=False)
            self._slot_ptrs_b1_atual = None
            self._ultimo_slot_ids_lote = None
            self._mrope_delta_b1_gpu_val = None
            self._buf_paginas_gpu.zero_()
            self._buf_pos_gpu.zero_()
            self._buf_mrope_delta_gpu.zero_()
            self._buf_pos_draft_sync_gpu.zero_()
            self._buf_pos_draft_s1_gpu.zero_()
            self._buf_pos_draft_s2_gpu.zero_()
            self._buf_ids_ple_ext_gpu.fill_(EOS_PLE)
            self._buf_ids_target_gpu.zero_()
            self._buf_ids_draft_sync_gpu.zero_()
            self._buf_alvos_e_invalidas_gpu.zero_()
            self._buf_drafts_out_i32_gpu.zero_()
            self._buf_aceitos_b1_gpu.fill_(1)
            self._buf_pacote_mg_b1_gpu.zero_()
            self._estado_megagrafo_b1_pendente = None
            if getattr(self, "_buf_pos_lote_gpu", None) is not None:
                self._buf_pos_lote_gpu.zero_()
                self._buf_mrope_delta_lote_gpu.zero_()
                self._buf_ids_target_lote_gpu.zero_()
                self._buf_ids_ple_ext_lote_gpu.fill_(EOS_PLE)
                if getattr(self, "_buf_dflash2_ids_ple_ext_lote_t8", None) is not None:
                    self._buf_dflash2_ids_ple_ext_lote_t8.fill_(EOS_PLE)
                if getattr(self, "_buf_saida_megagrafo_lote_gpu", None) is not None:
                    self._buf_pacote_mg_lote_gpu.zero_()
                self._buf_paginas_lote_chaves = [None] * len(self._buf_paginas_lote_chaves)
                if getattr(self, "_buf_paginas_lote_prefixo_versao_hg", None):
                    self._buf_paginas_lote_prefixo_versao_hg = [-1] * len(self._buf_paginas_lote_prefixo_versao_hg)
            if getattr(self, "_dev_gdn_replay_n", None) is not None:
                self._dev_gdn_replay_n.zero_()
            if getattr(self, "_dev_gdn_buf_idx", None) is not None:
                self._dev_gdn_buf_idx.zero_()
            if getattr(self, "_gdn_replay_sujo_slots", None) is not None:
                self._gdn_replay_sujo_slots.clear()
            if getattr(self, "_usar_dflash2", False) and self._dflash2_motor is not None:
                if getattr(self, "_buf_dflash2_pos_atual", None) is not None:
                    self._buf_dflash2_pos_atual.zero_()
                self._dflash2_motor.reiniciar_cache(zerar_memoria=False)
                for st_df in getattr(self, "_dflash2_staging", {}).values():
                    st_df.ultima_chave_params = None
                    st_df.ultima_assinatura_bloco = None
            t.cuda.synchronize()

        decorrido = time.monotonic() - t0
        self._log(
            f"[engine-q4] HIP Graphs prewarm completed in {decorrido:.2f}s "
            f"(target={len(self._grafos_target)}, draft_sync={len(self._grafos_draft_sync)}, "
            f"draft_cadeia={len(self._grafos_draft_cadeia)}, "
            f"lote_target={len(getattr(self, '_grafos_target_lote', {}))}, "
            f"lote_draft={len(getattr(self, '_grafos_draft_lote', {}))}, "
            f"megagrafo_lote={len(getattr(self, '_grafos_megagrafo_lote', {}))}, "
            f"megagrafo_df_b1={len(getattr(self, '_grafos_megagrafo_dflash2_b1', {}))}, "
            f"megagrafo_df_lote={len(getattr(self, '_grafos_megagrafo_dflash2_lote', {}))}, "
            f"paginas_usadas={self._alocador_qsa.paginas_usadas})."
        )

    def _commit_rollback_gdn_ple_rapido(self, s: int, L: int, aceitos: int) -> None:
        """Compromete os 30 `conv_state` GDN + PLE e marca os tokens aceitos para o replay de `S`, em 1 lançamento.

        @param s Índice do slot ativo.
        @param L Tamanho do passo verificado (`1..8`).
        @param aceitos Quantidade de tokens aceitos (`1..L`).
        @return None
        @llmdoc Substitui 30–120 operações eager Python por 1 kernel.
        """
        lib_dec = self._lib_dec
        stream = self.torch.cuda.current_stream().cuda_stream
        self._sincronizar_ptrs_slot_b1(s)
        pin_ac = getattr(self, "_pin_aceitos_b1", None)
        if pin_ac is not None:
            pin_ac[0] = int(aceitos)
            self._buf_aceitos_b1_gpu.copy_(pin_ac, non_blocking=True)
        else:
            self._buf_aceitos_b1_gpu.fill_(int(aceitos))
        if (
            lib_dec.mk_q4_commit_conv_e_marcar_replay_batched(
                self._buf_ple_conv_ptrs_b1_gpu.data_ptr(),
                self._buf_ent_ple_conv.data_ptr(),
                self._buf_gdn_conv_ptrs_b1_gpu.data_ptr(),
                self._buf_qkvzba_gdn_all.data_ptr(),
                self._buf_aceitos_b1_gpu.data_ptr(),
                self._buf_slot_id_b1_gpu.data_ptr(),
                self._dev_gdn_replay_n.data_ptr(),
                self._dev_gdn_buf_idx.data_ptr(),
                1,
                int(self._buf_qkvzba_gdn_all.shape[1]),
                GDN_QKVZBA_QWEN4,
                int(getattr(self, "_gdn_replay_n_vagas", self.vagas + 1)),
                1,
                L,
                stream,
            )
            != 0
        ):
            raise RuntimeError("mk_q4_commit_conv_e_marcar_replay_batched (B=1) failed")
        self._registrar_gdn_replay_sujo([s])
        return

    # =============================================================================================
    # PREFILL MATRICIAL + DECODE ESPECULATIVO `T=4` MTP3 + LOOKUP O(1)
    # =============================================================================================

    def _preparar_prefill_slot(
        self,
        estado: EstadoSlotQwen4,
        prompt_ids: list[int],
        inicio_pos: int,
        callback_progresso: Any = None,
        *,
        conversa_uid: str | None = None,
        inputs_embeds: EmbeddingsPrompt | None = None,
        posicoes_mrope_3d: Any = None,
        mrope_delta: int = 0,
        mrope_section: tuple[int, int, int] = (11, 11, 10),
        mrope_interleaved: bool = True,
        resetar_sempre: bool = False,
        digest_midia: bytes = b"",
        faixas_midias: tuple[tuple[int, int, bytes], ...] = (),
        trab: _TrabalhoQwen4 | None = None,
    ) -> _PrefillEmCursoQwen4:
        """Valida entradas, reserva páginas QSA e monta `_PrefillEmCursoQwen4` para execução chunk a chunk.

        @param estado Slot ativo já reservado sob `_trava_gpu`.
        @param prompt_ids Lista completa de tokens do prompt.
        @param inicio_pos Quantidade de tokens reaproveitados do cache do slot.
        @param callback_progresso Callback opcional `fn(fracao)` reportando progresso entre chunks.
        @param conversa_uid Identificador único da conversa para lookup compartilhado.
        @param inputs_embeds Embeddings sob demanda quando há mídia nova, ou `None` em texto puro.
        @param posicoes_mrope_3d Array ou Tensor opcional `[3, len(prompt_ids)]` (`int64`) para 3D M-RoPE.
        @param mrope_delta Deslocamento M-RoPE acumulado ao final do prompt (`0` em texto puro).
        @param mrope_section Seções `(t, h, w)` do M-RoPE somando `32`.
        @param mrope_interleaved Se `True`, usa intercalação `T, H, W, ...`.
        @param resetar_sempre Se `True`, desabilita a captura de checkpoint pré-sufixo (`ckpt_prompt`).
        @param digest_midia Digest BLAKE2b de 16 bytes das mídias (`b""` em texto puro).
        @param trab Referência opcional ao `_TrabalhoQwen4` para emissão de progresso `fase=lendo` entre chunks.
        @return Instância `_PrefillEmCursoQwen4` pronta para `_executar_um_chunk_prefill_slot`.
        @throws ValueError Se `posicoes_mrope_3d` tiver forma incompatível com `prompt_ids`.
        @llmdoc Calcula `pos_ckpt_alvo` (Frente F) e particiona os chunks de até `CHUNK_PREFILL_QWEN4` (`16.384`)
                inserindo corte exato em `pos_ckpt_alvo`, além de clonar estados recorrentes iniciais do slot.
        """
        self._materializar_estado_b1_se_pendente()
        t = self.torch
        s = estado.slot_id
        total_prompt = len(prompt_ids)
        cos_ref = getattr(self, "_cos_cache", None)
        dispositivo = cos_ref.device if cos_ref is not None else t.device("cuda:0")

        pos_mrope_t: Any = None
        if posicoes_mrope_3d is not None:
            if isinstance(posicoes_mrope_3d, t.Tensor):
                pos_mrope_t = posicoes_mrope_3d.to(device=dispositivo, dtype=t.long)
            else:
                pos_mrope_t = t.as_tensor(posicoes_mrope_3d, dtype=t.long, device=dispositivo)
            if pos_mrope_t.ndim != 2 or int(pos_mrope_t.shape[0]) != 3 or int(pos_mrope_t.shape[1]) != total_prompt:
                raise ValueError(
                    f"posicoes_mrope_3d must have shape [3, {total_prompt}], got {tuple(pos_mrope_t.shape)}"
                )

        pos_cow_prefill: int | None = None
        if inicio_pos > 0:
            pos_cow_prefill = max(0, int(inicio_pos) - 1)
            if estado.draft_pendente_x:
                pos_cow_prefill = min(pos_cow_prefill, max(0, int(estado.draft_pos_sinc)))
        self._garantir_paginas_slot(
            estado,
            min(total_prompt + T_PASSO_LOOKUP_T8, self.contexto_max),
            pos_escrita_inicio=pos_cow_prefill,
        )
        paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
        if inicio_pos > 0 and estado.draft_pendente_x:
            self._sincronizar_draft_pendente(estado, paginas_gpu)
            paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)

        if inicio_pos > 0:
            self._garantir_gdn_comitado_slots([s])
        hist_ple_conv = self.estados_gpu["model.layers.1.ple.ple_conv_state"][s].clone()
        estados_gdn_S = {
            c: self.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"][s].clone() for c in CAMADAS_GDN_QWEN4
        }
        hists_gdn_conv = {
            c: self.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"][s].clone() for c in CAMADAS_GDN_QWEN4
        }

        pos_ckpt_alvo = self._calcular_pos_ckpt_prompt(
            prompt_ids, inicio_pos, resetar_sempre, digest_midia, faixas_midias=faixas_midias
        )
        posicoes_ckpt_multi = self._calcular_posicoes_ckpt_multi(
            prompt_ids, inicio_pos, resetar_sempre, digest_midia, faixas_midias=faixas_midias
        )
        limites_chunks = self._planejar_limites_chunks_prefill(
            inicio_pos,
            total_prompt,
            pos_ckpt_alvo,
            posicoes_ckpt_extra=posicoes_ckpt_multi,
        )

        pos_puro_estado = max(0, int(getattr(estado, "pos_prefill_puro", 0)))
        tag_puro_estado = str(getattr(estado, "tag_prefill_puro", "") or "")
        if not tag_puro_estado and pos_puro_estado > 0:
            tag_puro_estado = TAG_CAMINHO_DEDUP_PREFILL_QWEN4
        grade_step = (
            CHUNK_PREFILL_PREEMPTIVO_QWEN4_PADRAO
            if tag_puro_estado == TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096
            else CHUNK_PREFILL_QWEN4
        )
        pos_puro_base = (min(pos_puro_estado, inicio_pos) // grade_step) * grade_step
        tag_puro_base = tag_puro_estado if pos_puro_base > 0 else ""
        if inicio_pos > 0:
            # Com MTP, `_finalizar_prefill_slot` recalcula a fronteira `inicio_pos - 1` do draft KV com `L = 1`
            # (caminho numérico distinto de um prefill canônico a partir de `0`), propagando-se a `>= inicio_pos`.
            # Trava `prefill_puro_ativo = False` e exclui também o bloco Tier 2 que contém `inicio_pos - 1`.
            bloco_pags = int(getattr(self._cache_ram, "_bloco_paginas", 64))
            bloco_toks = max(PAGINA_QSA, bloco_pags * PAGINA_QSA)
            pos_puro_base = min(pos_puro_base, ((inicio_pos - 1) // bloco_toks) * bloco_toks)
            if pos_puro_base <= 0:
                tag_puro_base = ""
            prefill_puro_ativo = False
        else:
            dig_ini_puro = digest_midias_ate(faixas_midias, inicio_pos, digest_midia) if inicio_pos > 0 else b""
            prefill_puro_ativo = (dig_ini_puro == b"") and (
                (inicio_pos == 0)
                or (
                    inicio_pos == pos_puro_estado
                    and inicio_pos % grade_step == 0
                    and pos_puro_base == inicio_pos
                )
            )

        dflash2_taps_prefill: Any = None
        dflash2_pos_jan_ini = 0
        dflash2_pos_kv_ini = 0
        dflash2_pos_base_novo = 0
        dflash2_valido_antes = False
        self._reiniciar_histerese_dflash2_slot(estado)
        lote_prev_df = int(getattr(self, "_lote_previsto_prefill", 0))
        max_b_df_pre = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_QWEN4_PADRAO))
        if getattr(self, "_usar_dflash2", False) and self._dflash2_motor is not None:
            if lote_prev_df > max_b_df_pre:
                # Lote acima de `MK_QWEN4_DFLASH2_MAX_B` (ex.: B=4..8) cairá no MTP3 no 1º passo:
                # pula alocação e extração de taps DFlash2 durante o prefill!
                estado.dflash2_valido = False
                estado.dflash2_pos_sinc = 0
                estado.dflash2_pos_base = 0
                estado.dflash2_taps_pend_n = 0
            else:
                motor_df = self._dflash2_motor
                janela_df = int(motor_df.janela_swa)
                novos_df = total_prompt - inicio_pos
                pend_df = int(getattr(estado, "dflash2_taps_pend_n", 0))
                pos_sinc_df = int(getattr(estado, "dflash2_pos_sinc", 0))
                pos_base_df = int(getattr(estado, "dflash2_pos_base", 0))
                min_novos_reativar = int(
                    getattr(self, "_dflash2_min_novos_reativar", DFLASH2_MIN_NOVOS_REATIVAR_PADRAO)
                )
                if inicio_pos == 0 or novos_df >= janela_df:
                    # 1) Prefill frio ou turno longo (>= W=2048): preenche 100% da janela circular com base 0.
                    estado.dflash2_taps_pend_n = 0
                    estado.dflash2_pos_base = 0
                    motor_df.reiniciar_vaga(s, zerar_memoria=False)
                    dflash2_pos_base_novo = 0
                    dflash2_valido_antes = True
                elif (
                    estado.dflash2_valido
                    and 0 <= pos_base_df <= inicio_pos
                    and (pos_sinc_df + pend_df) == inicio_pos
                ):
                    # 2) Acerto exato de prefixo: continua anel existente (flush de taps pendentes se houver).
                    dflash2_valido_antes = (
                        self._dflash2_flush_taps_pendentes_slot(estado) if pend_df > 0 else True
                    )
                    dflash2_pos_base_novo = pos_base_df
                elif (
                    estado.dflash2_valido
                    and 0 <= pos_base_df <= inicio_pos
                    and pos_sinc_df < inicio_pos < (pos_sinc_df + pend_df)
                ):
                    # 3a) Rewind dentro da fila de taps pendentes MTP3: flush parcial até `inicio_pos`.
                    k_flush = inicio_pos - pos_sinc_df
                    dflash2_valido_antes = self._dflash2_flush_taps_pendentes_slot(estado, max_tokens=k_flush)
                    dflash2_pos_base_novo = pos_base_df
                    if dflash2_valido_antes:
                        self._total_rewinds_dflash2 = int(getattr(self, "_total_rewinds_dflash2", 0)) + 1
                elif (
                    estado.dflash2_valido
                    and 0 <= pos_base_df <= inicio_pos <= pos_sinc_df
                    and max(pos_base_df, total_prompt - janela_df) >= max(pos_base_df, pos_sinc_df - janela_df)
                ):
                    # 3b) Rewind exato no anel circular SWA-2048 (ex.: remoção de `<think>` entre turnos):
                    #     todos os slots lidos em `[max(base, total_prompt-W) .. inicio_pos)` seguem 100% intactos!
                    estado.dflash2_taps_pend_n = 0
                    estado.dflash2_pos_sinc = inicio_pos
                    dflash2_pos_base_novo = pos_base_df
                    if hasattr(motor_df, "_tamanhos_logicos") and 0 <= s < len(motor_df._tamanhos_logicos):
                        motor_df._tamanhos_logicos[s] = inicio_pos - pos_base_df
                    dflash2_valido_antes = True
                    self._total_rewinds_dflash2 = int(getattr(self, "_total_rewinds_dflash2", 0)) + 1
                elif min_novos_reativar > 0 and novos_df >= min_novos_reativar:
                    # 4) Reativação limpa em turno curto (`novos >= 64`): reinicia anel com `pos_base = inicio_pos`
                    #    (`pos_inicial=0`), lendo estritamente os `novos` tokens frescos sem slots antigos/sujos!
                    estado.dflash2_taps_pend_n = 0
                    estado.dflash2_pos_base = inicio_pos
                    motor_df.reiniciar_vaga(s, zerar_memoria=False)
                    dflash2_pos_base_novo = inicio_pos
                    dflash2_valido_antes = True
                    self._total_reativacoes_curtas_dflash2 = (
                        int(getattr(self, "_total_reativacoes_curtas_dflash2", 0)) + 1
                    )
                else:
                    estado.dflash2_valido = False
                    estado.dflash2_pos_sinc = 0
                    estado.dflash2_pos_base = 0
                    estado.dflash2_taps_pend_n = 0
                if dflash2_valido_antes:
                    dflash2_pos_jan_ini = max(inicio_pos, total_prompt - janela_df)
                    dflash2_pos_kv_ini = dflash2_pos_jan_ini - dflash2_pos_base_novo
                    n_cap_df = total_prompt - dflash2_pos_jan_ini
                    if n_cap_df > 0:
                        inf_df = getattr(t, "inference_mode", None)
                        ctx_df = inf_df(False) if callable(inf_df) else contextlib.nullcontext()
                        with ctx_df:
                            dflash2_taps_prefill = t.empty(
                                (n_cap_df, motor_df.dim_ctx),
                                dtype=t.bfloat16,
                                device=dispositivo,
                            )

        return _PrefillEmCursoQwen4(
            estado=estado,
            prompt_ids=prompt_ids,
            inicio_pos=inicio_pos,
            limites_chunks=limites_chunks,
            pos_ckpt_alvo=pos_ckpt_alvo,
            paginas_gpu=paginas_gpu,
            hist_ple_conv=hist_ple_conv,
            estados_gdn_S=estados_gdn_S,
            hists_gdn_conv=hists_gdn_conv,
            pos_mrope_t=pos_mrope_t,
            inputs_embeds=inputs_embeds,
            mrope_delta=int(mrope_delta),
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            conversa_uid=conversa_uid,
            resetar_sempre=resetar_sempre,
            digest_midia=digest_midia,
            faixas_midias=faixas_midias,
            callback_progresso=callback_progresso,
            trab=trab,
            idx_chunk=0,
            pos_atual_chunk=inicio_pos,
            ckpt_salvo=False,
            prefill_puro_ativo=prefill_puro_ativo,
            pos_prefill_puro_atual=pos_puro_base,
            tag_prefill_puro_atual=tag_puro_base,
            posicoes_ckpt_multi=set(posicoes_ckpt_multi),
            dflash2_taps_prefill=dflash2_taps_prefill,
            dflash2_pos_jan_ini=dflash2_pos_jan_ini,
            dflash2_pos_kv_ini=dflash2_pos_kv_ini,
            dflash2_pos_base_novo=dflash2_pos_base_novo,
            dflash2_valido_antes=dflash2_valido_antes,
        )

    def _executar_um_chunk_prefill_slot(self, ctx: _PrefillEmCursoQwen4) -> bool:
        """Executa exatamente 1 chunk de prefill em `ctx`, capturando `ckpt_prompt` se atingir `pos_ckpt_alvo`.

        @param ctx Contexto `_PrefillEmCursoQwen4` preparado por `_preparar_prefill_slot`.
        @return `True` se ainda restam chunks a processar; `False` se este foi o último chunk.
        @throws RuntimeError Se o motor estiver em encerramento ou fechado.
        @llmdoc Permite prefill chunked preemptivo no escalonador contínuo (Frente G), intercalando passos de decode
                entre chunks de até `16.384` tokens, e captura `ckpt_prompt` (Frente F) na fronteira exata
                `pos_ckpt_alvo` imediatamente após concluir o sub-chunk correspondente. Com mídia, enquanto faltar bloco da
                torre visual para o chunk, cada chamada roda só um bloco e devolve `True`.
        """
        if self._encerrando or self._fechado:
            raise RuntimeError("MotorQwen4MI300 shutting down")
        self._materializar_estado_b1_se_pendente()
        if ctx.idx_chunk >= len(ctx.limites_chunks):
            return False

        t = self.torch
        prompt_ids = ctx.prompt_ids
        total_prompt = len(prompt_ids)
        novos = max(total_prompt - ctx.inicio_pos, 1)
        pos0_lim, pos1_lim = ctx.limites_chunks[ctx.idx_chunk]
        pos_cur = int(ctx.pos_atual_chunk)
        pos0 = pos_cur if pos0_lim <= pos_cur < pos1_lim else pos0_lim
        pos1 = pos1_lim
        # O corte dos pedaços muda o arredondamento: com semente, é sempre o mesmo, haja ou não outra vaga gerando.
        if ctx.modo_preemptivo or (ctx.trab is not None and ctx.trab.leitura_fixa):
            chunk_preemp = int(
                getattr(
                    self,
                    "_qwen4_chunk_prefill_preemptivo",
                    CHUNK_PREFILL_PREEMPTIVO_QWEN4_PADRAO,
                )
            )
            if chunk_preemp > 0 and (pos1 - pos0) > chunk_preemp:
                pos1 = pos0 + chunk_preemp
        if ctx.inputs_embeds is not None and ctx.inputs_embeds.codificar_um_bloco(pos0, pos1):
            # Um bloco da torre visual ocupa esta vez; o pedaço espera a próxima. Com outras vagas gerando, o tempo real do
            # bloco define quantos passos elas andam antes do próximo.
            if ctx.modo_preemptivo:
                self._sincronizar_gpu_defensivo()
            return True
        L = pos1 - pos0
        eh_ultimo = pos1 == total_prompt
        corte = (
            int(ctx.pos_ckpt_alvo) - pos0
            if not ctx.ckpt_salvo and corte_dentro_do_bloco(pos0, ctx.pos_ckpt_alvo, pos1)
            else None
        )
        S_no_corte: dict[int, Any] = {}
        hist_gdn_no_corte: dict[int, Any] = {}
        hist_ple_no_corte: Any = None
        puro_antes = (ctx.pos_prefill_puro_atual, ctx.tag_prefill_puro_atual)

        embed_w = self.pesos_gpu["model.embed_tokens.weight"]
        cos_ref = getattr(self, "_cos_cache", None)
        dispositivo = cos_ref.device if cos_ref is not None else embed_w.device

        with t.inference_mode():
            if ctx.inputs_embeds is not None:
                emb0 = ctx.inputs_embeds.trecho(pos0, pos1).to(device=dispositivo, dtype=t.bfloat16)
            else:
                ids_t = self._copiar_ids_prefill_gpu(prompt_ids[pos0:pos1], embed_w.device)
                emb0 = embed_w[ids_t]
            x = emb0.unsqueeze(1).expand(-1, HC_RAMOS, -1).reshape(L, HC_LARGURA_QWEN4).contiguous()

            normed_attn: Any | None = None
            for camada in range(NUM_CAMADAS_QWEN4):
                if camada == 1:
                    tok_m2 = prompt_ids[pos0 - 2] if pos0 >= 2 else EOS_PLE
                    tok_m1 = prompt_ids[pos0 - 1] if pos0 >= 1 else EOS_PLE
                    x, ent_ple = self._aplicar_ple_camada1_q4(
                        x,
                        tokens_bloco=prompt_ids[pos0:pos1],
                        tok_m2=tok_m2,
                        tok_m1=tok_m1,
                        hist_conv_entrada=ctx.hist_ple_conv,
                    )
                    ctx.hist_ple_conv = ent_ple[:, -9:].contiguous()
                    if corte is not None:
                        hist_ple_no_corte = ent_ple[:, corte : corte + 9].contiguous()
                    normed_attn = None

                pa = f"model.layers.{camada}.attn_hyper_connection"
                if normed_attn is not None:
                    mixed_a, raw_a = self._hc_misturar_q4(
                        x,
                        self.pesos_gpu[f"{pa}.hc_norm.weight"],
                        self.pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
                        self.pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
                        self.pesos_gpu[f"{pa}.block_inject_weight.weight"],
                        normed_precomputado=normed_attn,
                    )
                    normed_attn = None
                else:
                    mixed_a, raw_a = self._hc_misturar_q4(
                        x,
                        self.pesos_gpu[f"{pa}.hc_norm.weight"],
                        self.pesos_gpu[f"{pa}.input_mix_weight_down.weight"],
                        self.pesos_gpu[f"{pa}.input_mix_weight_up.weight"],
                        self.pesos_gpu[f"{pa}.block_inject_weight.weight"],
                    )
                if ctx.dflash2_taps_prefill is not None:
                    idx_tap_df = self._dflash2_mapa_camadas.get(camada)
                    if idx_tap_df is not None and pos1 > ctx.dflash2_pos_jan_ini:
                        ini_loc_df = max(0, ctx.dflash2_pos_jan_ini - pos0)
                        dst_ini_df = (pos0 + ini_loc_df) - ctx.dflash2_pos_jan_ini
                        dst_fim_df = pos1 - ctx.dflash2_pos_jan_ini
                        self._dflash2_motor.copiar_tap_mixed_a(
                            mixed_a[ini_loc_df:].contiguous(),
                            ctx.dflash2_taps_prefill[dst_ini_df:dst_fim_df],
                            idx_tap_df,
                        )
                if camada in CAMADAS_QSA_QWEN4:
                    out_a = self._aplicar_bloco_qsa_q4(
                        mixed_a,
                        prefixo_camada=f"model.layers.{camada}.self_attn",
                        inicio_pos=pos0,
                        paginas_slot=ctx.paginas_gpu,
                        rope_deslocamento=0,
                        posicoes_mrope_3d=ctx.pos_mrope_t,
                        mrope_section=ctx.mrope_section,
                        mrope_interleaved=ctx.mrope_interleaved,
                        slot=ctx.estado.slot_id,
                    )
                else:
                    out_a, ctx.estados_gdn_S[camada], ctx.hists_gdn_conv[camada], qkv_bruto = self._aplicar_bloco_gdn_q4(
                        mixed_a,
                        camada=camada,
                        estado_S=ctx.estados_gdn_S[camada],
                        hist_conv=ctx.hists_gdn_conv[camada],
                        corte=corte,
                        S_no_corte=S_no_corte,
                    )
                    if corte is not None:
                        hist_gdn_no_corte[camada] = qkv_bruto[corte - 3 : corte].transpose(0, 1).contiguous()

                pm = f"model.layers.{camada}.mlp_hyper_connection"
                x, normed_mlp = self._hc_injetar_e_norm_q4(
                    x, out_a, raw_a, self.pesos_gpu[f"{pm}.hc_norm.weight"]
                )
                if normed_mlp is not None:
                    mixed_m, raw_m = self._hc_misturar_q4(
                        x,
                        self.pesos_gpu[f"{pm}.hc_norm.weight"],
                        self.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
                        self.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
                        self.pesos_gpu[f"{pm}.block_inject_weight.weight"],
                        normed_precomputado=normed_mlp,
                    )
                    del normed_mlp
                else:
                    mixed_m, raw_m = self._hc_misturar_q4(
                        x,
                        self.pesos_gpu[f"{pm}.hc_norm.weight"],
                        self.pesos_gpu[f"{pm}.input_mix_weight_down.weight"],
                        self.pesos_gpu[f"{pm}.input_mix_weight_up.weight"],
                        self.pesos_gpu[f"{pm}.block_inject_weight.weight"],
                    )
                out_m = self._aplicar_bloco_moe_q4(mixed_m, prefixo_camada=f"model.layers.{camada}.mlp")
                if 1 <= camada < NUM_CAMADAS_QWEN4 - 1:
                    pa_prox = f"model.layers.{camada + 1}.attn_hyper_connection"
                    x, normed_attn = self._hc_injetar_e_norm_q4(
                        x, out_m, raw_m, self.pesos_gpu[f"{pa_prox}.hc_norm.weight"]
                    )
                else:
                    x = self._hc_injetar_q4(x, out_m, raw_m)
                    normed_attn = None

            # O rascunho também precisa do seu estado exato no corte: recebe as duas partes.
            ctx.partes_x_final.extend((x,) if corte is None else (x[:corte], x[corte:]))
            # Um valor não finito em qualquer camada chega ao estado oculto final do mesmo token.
            menor, maior = t.aminmax(x)
            finito = t.isfinite(menor) & t.isfinite(maior)
            ctx.finito = finito if ctx.finito is None else (ctx.finito & finito)

            ctx.ultimo_x_chunk = x[-1:].detach().clone()

            dig_ate_pos1 = digest_midias_ate(getattr(ctx, "faixas_midias", ()), pos1, ctx.digest_midia)
            if ctx.prefill_puro_ativo and pos0 == ctx.pos_prefill_puro_atual and dig_ate_pos1 == b"":
                tag_cur = str(getattr(ctx, "tag_prefill_puro_atual", "") or "")
                c4k = CHUNK_PREFILL_PREEMPTIVO_QWEN4_PADRAO
                c16k = CHUNK_PREFILL_QWEN4
                if pos0 == 0:
                    if L == c16k:
                        ctx.tag_prefill_puro_atual = TAG_CAMINHO_DEDUP_PREFILL_QWEN4
                        ctx.pos_prefill_puro_atual = pos1
                    elif L == c4k:
                        ctx.tag_prefill_puro_atual = TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096
                        ctx.pos_prefill_puro_atual = pos1
                    else:
                        ctx.prefill_puro_ativo = False
                elif tag_cur == TAG_CAMINHO_DEDUP_PREFILL_QWEN4:
                    if pos0 % c16k == 0 and L == c16k:
                        ctx.pos_prefill_puro_atual = pos1
                    else:
                        ctx.prefill_puro_ativo = False
                elif tag_cur == TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096:
                    if pos0 % c4k == 0 and L == c4k:
                        ctx.pos_prefill_puro_atual = pos1
                    elif pos0 == c16k and L == c16k:
                        ctx.tag_prefill_puro_atual = TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096_C16384
                        ctx.pos_prefill_puro_atual = pos1
                    else:
                        ctx.prefill_puro_ativo = False
                elif tag_cur == TAG_CAMINHO_DEDUP_PREFILL_QWEN4_C4096_C16384:
                    if pos0 % c16k == 0 and L == c16k:
                        ctx.pos_prefill_puro_atual = pos1
                    else:
                        ctx.prefill_puro_ativo = False
                else:
                    ctx.prefill_puro_ativo = False
            else:
                ctx.prefill_puro_ativo = False

            mv_prompt_ctx = ctx.trab.mv_prompt if ctx.trab is not None else None
            if pos1 in getattr(ctx, "posicoes_ckpt_multi", ()):
                dig_m_pos = dig_ate_pos1
                if dig_m_pos is not None:
                    self._capturar_ckpt_multi_slot(
                        ctx.estado,
                        prompt_ids,
                        pos1,
                        ctx.ultimo_x_chunk,
                        ctx.estados_gdn_S,
                        ctx.hists_gdn_conv,
                        ctx.hist_ple_conv,
                        dig_m_pos,
                        ctx.mrope_delta,
                        pos_prefill_puro=ctx.pos_prefill_puro_atual,
                        tag_prefill_puro=ctx.tag_prefill_puro_atual,
                        mv_origem=mv_prompt_ctx[:pos1] if mv_prompt_ctx is not None else None,
                    )

            if corte is not None:
                pos_corte = pos0 + corte
                dig_corte = digest_midias_ate(getattr(ctx, "faixas_midias", ()), pos_corte, ctx.digest_midia)
                if dig_corte is not None:
                    self._capturar_ckpt_prompt_slot(
                        ctx.estado,
                        prompt_ids,
                        pos_corte,
                        x[corte - 1 : corte],
                        S_no_corte,
                        hist_gdn_no_corte,
                        hist_ple_no_corte,
                        dig_corte,
                        ctx.mrope_delta,
                        pos_prefill_puro=puro_antes[0],
                        tag_prefill_puro=puro_antes[1],
                        mv_origem=mv_prompt_ctx[:pos_corte] if mv_prompt_ctx is not None else None,
                    )
                    ctx.ckpt_salvo = True

            if ctx.pos_ckpt_alvo is not None and pos1 == ctx.pos_ckpt_alvo and not ctx.ckpt_salvo:
                dig_cp_pos = dig_ate_pos1
                if dig_cp_pos is not None:
                    self._capturar_ckpt_prompt_slot(
                        ctx.estado,
                        prompt_ids,
                        pos1,
                        ctx.ultimo_x_chunk,
                        ctx.estados_gdn_S,
                        ctx.hists_gdn_conv,
                        ctx.hist_ple_conv,
                        dig_cp_pos,
                        ctx.mrope_delta,
                        pos_prefill_puro=ctx.pos_prefill_puro_atual,
                        tag_prefill_puro=ctx.tag_prefill_puro_atual,
                        mv_origem=mv_prompt_ctx[:pos1] if mv_prompt_ctx is not None else None,
                    )
                    ctx.ckpt_salvo = True

            if eh_ultimo:
                ctx.ultimo_h_alvo_chunk = ctx.ultimo_x_chunk
                pf = "model.hyper_connection_mixer"
                ctx.mixed_final_ultimo, _ = self._hc_misturar_q4(
                    x[-1:],
                    self.pesos_gpu[f"{pf}.hc_norm.weight"],
                    self.pesos_gpu[f"{pf}.input_mix_weight_down.weight"],
                    self.pesos_gpu[f"{pf}.input_mix_weight_up.weight"],
                    None,
                )

        ctx.pos_atual_chunk = pos1
        if pos1 >= pos1_lim:
            ctx.idx_chunk += 1
        tem_mais = ctx.idx_chunk < len(ctx.limites_chunks)
        fracao = (pos1 - ctx.inicio_pos) / novos
        if ctx.callback_progresso is not None:
            ctx.callback_progresso(fracao)
        if ctx.trab is not None and tem_mais:
            ctx.trab.fila_saida.put(
                {
                    "tipo": "fase",
                    "fase": "lendo",
                    "progresso": max(0.0, min(0.999, float(fracao))),
                    "consumidos": min(total_prompt, pos1),
                    "base": ctx.inicio_pos,
                }
            )
        return tem_mais

    def _finalizar_prefill_slot(self, ctx: _PrefillEmCursoQwen4) -> dict[str, Any]:
        """Persiste estados GDN/PLE do prefill, calcula `lm_head` + draft MTP3 e conclui `ckpt_prompt` fallback.

        @param ctx Contexto `_PrefillEmCursoQwen4` com todos os chunks já executados.
        @return Dicionário com `logits_ultimo`, `greedy_token`, `draft_tokens`, `x_d_ultimo`, `mixed_d_ultimo`,
                `tokens_processados`.
        @llmdoc Salva fallback de `ckpt_prompt` em `total_prompt` quando não houve corte intermediário elegível
                e `not ctx.resetar_sempre and total_prompt >= LIMIAR_TOKENS_SALVAR_RAM`. Libera buffers temporários
                de `ctx` (`partes_x_final`, `inputs_embeds`, `pos_mrope_t`) para não reter VRAM.
        """
        self._materializar_estado_b1_se_pendente()
        t = self.torch
        F = t.nn.functional
        estado = ctx.estado
        s = estado.slot_id
        prompt_ids = ctx.prompt_ids
        inicio_pos = ctx.inicio_pos
        total_prompt = len(prompt_ids)
        novos = total_prompt - inicio_pos
        paginas_gpu = ctx.paginas_gpu
        pos_mrope_t = ctx.pos_mrope_t
        inputs_embeds = ctx.inputs_embeds
        mrope_delta = ctx.mrope_delta
        mrope_section = ctx.mrope_section
        mrope_interleaved = ctx.mrope_interleaved
        h_alvo_ultimo = ctx.ultimo_h_alvo_chunk
        cos_ref = getattr(self, "_cos_cache", None)
        dispositivo = (
            cos_ref.device
            if cos_ref is not None
            else (h_alvo_ultimo.device if h_alvo_ultimo is not None else t.device("cuda:0"))
        )

        with t.inference_mode():
            # Persiste estados recorrentes (GDN e PLE) no slot.
            for c in CAMADAS_GDN_QWEN4:
                self.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"][s].copy_(
                    ctx.estados_gdn_S[c], non_blocking=True
                )
                self.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"][s].copy_(
                    ctx.hists_gdn_conv[c], non_blocking=True
                )
            self._zerar_gdn_replay_slots([s])
            self.estados_gpu["model.layers.1.ple.ple_conv_state"][s].copy_(ctx.hist_ple_conv, non_blocking=True)
            tok_f2 = prompt_ids[total_prompt - 2] if total_prompt >= 2 else EOS_PLE
            tok_f1 = prompt_ids[total_prompt - 1] if total_prompt >= 1 else EOS_PLE
            ple_ng_t = self.estados_gpu["model.layers.1.ple.ple_ngram_state"]
            if getattr(ple_ng_t, "is_cuda", False):
                pin_ng = getattr(self, "_pin_ple_ngram_2", None)
                if pin_ng is None:
                    inf_mode_ng = getattr(t, "inference_mode", None)
                    ctx_ng = inf_mode_ng(False) if callable(inf_mode_ng) else contextlib.nullcontext()
                    with ctx_ng:
                        try:
                            pin_ng = t.empty((2,), dtype=ple_ng_t.dtype, device="cpu", pin_memory=True)
                        except (RuntimeError, TypeError):
                            pin_ng = t.empty((2,), dtype=ple_ng_t.dtype, device="cpu")
                    self._pin_ple_ngram_2 = pin_ng
                    self._pin_ple_ngram_2_np = pin_ng.numpy()
                self._pin_ple_ngram_2_np[0] = int(tok_f2)
                self._pin_ple_ngram_2_np[1] = int(tok_f1)
                ple_ng_t[s].copy_(pin_ng, non_blocking=True)
            else:
                ple_ng_t[s, 0] = int(tok_f2)
                ple_ng_t[s, 1] = int(tok_f1)

            logits_ultimo = F.linear(ctx.mixed_final_ultimo, self.pesos_gpu["lm_head.weight"])
            # O indicador do prefill sai na mesma leitura do primeiro token.
            finito = ctx.finito & t.isfinite(logits_ultimo.amax())
            greedy_tok, prefill_finito = t.stack((t.argmax(logits_ultimo[0]), finito.to(t.long))).tolist()
            if not prefill_finito:
                self._cache_ram.descartar_prefixos(prompt_ids)
                raise RuntimeError("numerical fault: non-finite hidden state in prefill")

            draft_tokens: list[int] = []
            x_d_ultimo = None
            mixed_d_ultimo = None
            if inicio_pos > 0:
                if estado.h_alvo_ultimo is None:
                    raise ValueError(
                        f"Qwen4 prefix continuation with MTP draft (slot={s}, inicio_pos={inicio_pos}) "
                        "requires `estado.h_alvo_ultimo` to recompute the `inicio_pos - 1` boundary of the draft KV."
                    )
                h_prev_t = estado.h_alvo_ultimo.to(device=dispositivo, dtype=t.bfloat16).reshape(
                    1, HC_LARGURA_QWEN4
                )
                ids_prev = t.tensor([prompt_ids[inicio_pos]], dtype=t.long, device=dispositivo)
                emb_prev = (
                    inputs_embeds.trecho(inicio_pos, inicio_pos + 1)
                    if inputs_embeds is not None
                    else None
                )
                rope_desl_prev = 1 if pos_mrope_t is not None else (1 + int(mrope_delta))
                self._executar_camada_draft_mtp_q4(
                    h_prev_t,
                    ids_prev,
                    inicio_pos=inicio_pos - 1,
                    paginas_slot=paginas_gpu,
                    inputs_embeds=emb_prev,
                    posicoes_mrope_3d=pos_mrope_t,
                    rope_deslocamento=rope_desl_prev,
                    mrope_section=mrope_section,
                    mrope_interleaved=mrope_interleaved,
                    slot=s,
                )
            ids_shift_todos = prompt_ids[inicio_pos + 1 : total_prompt] + [greedy_tok]
            pos_d = inicio_pos
            for parte_x in ctx.partes_x_final:
                tam_p = int(parte_x.shape[0])
                off_rel = pos_d - inicio_pos
                ids_p = self._copiar_ids_prefill_gpu(ids_shift_todos[off_rel : off_rel + tam_p], dispositivo)
                emb_p: Any = None
                if inputs_embeds is not None:
                    ini_e = pos_d + 1
                    fim_e = min(pos_d + tam_p + 1, total_prompt)
                    if fim_e - ini_e == tam_p:
                        emb_p = inputs_embeds.trecho(ini_e, fim_e)
                    else:
                        emb_greedy = self.pesos_gpu["model.embed_tokens.weight"][ids_p[-1:]]
                        if fim_e > ini_e:
                            emb_p = t.cat(
                                [inputs_embeds.trecho(ini_e, fim_e).to(device=emb_greedy.device, dtype=t.bfloat16), emb_greedy],
                                dim=0,
                            )
                        else:
                            emb_p = emb_greedy
                x_d_chunk, mixed_d_ultimo = self._executar_camada_draft_mtp_q4(
                    parte_x,
                    ids_p,
                    inicio_pos=pos_d,
                    paginas_slot=paginas_gpu,
                    inputs_embeds=emb_p,
                    posicoes_mrope_3d=pos_mrope_t,
                    rope_deslocamento=1,
                    mrope_section=mrope_section,
                    mrope_interleaved=mrope_interleaved,
                    slot=s,
                )
                x_d_ultimo = x_d_chunk[-1:]
                pos_d += tam_p
                if ((ctx.pos_ckpt_alvo is not None and pos_d == ctx.pos_ckpt_alvo)
                    or (pos_d in getattr(ctx, "posicoes_ckpt_multi", ()))):
                    chave_dr = "draft::model.layers.0.self_attn.raw_key_cache"
                    src_dr = self.estados_gpu.get(chave_dr)
                    if src_dr is not None:
                        inf_dr = getattr(t, "inference_mode", None)
                        ctx_inf_dr = inf_dr(False) if callable(inf_dr) else contextlib.nullcontext()
                        with ctx_inf_dr:
                            fatia_dr = src_dr[s].detach()
                            eh_cuda_dr = bool(getattr(fatia_dr, "is_cuda", False))
                            destinos_dr: list[Any] = []
                            atualizou_cp = False
                            if (
                                ctx.pos_ckpt_alvo is not None
                                and pos_d == int(ctx.pos_ckpt_alvo)
                                and estado.ckpt_prompt_estados is not None
                                and len(estado.ckpt_prompt_tokens) == pos_d
                                and chave_dr in estado.ckpt_prompt_estados
                            ):
                                destinos_dr.append(estado.ckpt_prompt_estados[chave_dr])
                                atualizou_cp = True
                            ckpt_m_dr = estado.ckpts_prefixo.get(pos_d)
                            atualizou_cm = False
                            if ckpt_m_dr is not None and not ckpt_m_dr.invalidado and chave_dr in ckpt_m_dr.estados_cpu:
                                destinos_dr.append(ckpt_m_dr.estados_cpu[chave_dr])
                                atualizou_cm = True
                            if destinos_dr and eh_cuda_dr:
                                # Na stream de cópia, depois da captura: o evento novo cobre as duas.
                                copia_dr = fatia_dr.clone()
                                ev_dr = self._cache_ram.copiar_para_ram([(d, copia_dr) for d in destinos_dr])
                                if atualizou_cp:
                                    estado.ckpt_prompt_evento = ev_dr
                                if atualizou_cm:
                                    ckpt_m_dr.evento_copia = ev_dr
                            else:
                                for destino in destinos_dr:
                                    destino.copy_(fatia_dr)
            estado.draft_pos_sinc = total_prompt

            # ABI v4 suporta `rope_desl` assinado + `rope_delta_ptr` na GPU: HIP Graph funciona tanto em texto
            # puro (`mrope_delta == 0`) quanto em multimodal (`mrope_delta != 0`) sem recaptura!
            if (
                total_prompt + T_PASSO_MTP <= self.contexto_max
                and x_d_ultimo is not None
                and mixed_d_ultimo is not None
            ):
                self._sincronizar_buf_paginas_slot(estado)
                self._buf_x_d_raiz.copy_(x_d_ultimo, non_blocking=True)
                self._buf_mixed_d1.copy_(mixed_d_ultimo, non_blocking=True)
                self._enviar_pos_draft_cadeia_b1(
                    total_prompt, total_prompt + 1, mrope_delta=int(mrope_delta)
                )
                eh_longo_cad = (total_prompt + 2) > LIMIAR_QSA_FLASH_CAUSAL
                self._executar_draft_cadeia_rapido(eh_longo_cad)
                self._pin_drafts_i32.copy_(self._buf_drafts_out_i32_gpu)
                draft_tokens = self._pin_drafts_i32_np[:PASSOS_DRAFT_MTP].tolist()
            else:
                logits_d1 = F.linear(mixed_d_ultimo, self.pesos_gpu["lm_head.weight"])
                d1 = int(t.argmax(logits_d1[0]).item())
                draft_tokens.append(d1)

                if total_prompt + T_PASSO_MTP <= self.contexto_max:
                    x_cur = x_d_ultimo
                    tok_cur = d1
                    pos_spec = total_prompt
                    rope_desl_spec = 1 + int(mrope_delta)
                    for _ in range(PASSOS_DRAFT_MTP - 1):
                        ids_1 = t.tensor([tok_cur], dtype=t.long, device=dispositivo)
                        x_cur, mixed_cur = self._executar_camada_draft_mtp_q4(
                            x_cur,
                            ids_1,
                            inicio_pos=pos_spec,
                            paginas_slot=paginas_gpu,
                            rope_deslocamento=rope_desl_spec,
                            slot=s,
                        )
                        logits_dk = F.linear(mixed_cur, self.pesos_gpu["lm_head.weight"])
                        tok_cur = int(t.argmax(logits_dk[0]).item())
                        draft_tokens.append(tok_cur)
                        pos_spec += 1

        if h_alvo_ultimo is not None:
            fn_inf_h = getattr(h_alvo_ultimo, "is_inference", None)
            if callable(fn_inf_h) and fn_inf_h():
                inf_mode_h = getattr(t, "inference_mode", None)
                ctx_h = inf_mode_h(False) if callable(inf_mode_h) else contextlib.nullcontext()
                with ctx_h:
                    h_alvo_ultimo = h_alvo_ultimo.detach().clone()
        estado.definir_tokens_em_cache(
            prompt_ids, mv_origem=ctx.trab.mv_prompt if ctx.trab is not None else None
        )
        estado.pos_prefill_puro = min(total_prompt, max(0, int(getattr(ctx, "pos_prefill_puro_atual", 0))))
        estado.tag_prefill_puro = (
            str(getattr(ctx, "tag_prefill_puro_atual", "") or "")
            if estado.pos_prefill_puro > 0
            else ""
        )
        if not getattr(estado, "uid_geracao_cow", ""):
            estado.uid_geracao_cow = self._novo_uid_geracao_cow()
            estado.pos_cow_compartilhado = total_prompt
        estado.h_alvo_ultimo = h_alvo_ultimo
        estado.digest_midia = ctx.digest_midia
        estado.mrope_delta = int(mrope_delta)
        if (
            not ctx.ckpt_salvo
            and not ctx.resetar_sempre
            and total_prompt >= LIMIAR_TOKENS_SALVAR_RAM
            and getattr(self, "estados_gpu", None)
            and (not estado.ckpt_prompt_tokens or (total_prompt - len(estado.ckpt_prompt_tokens)) >= 256)
        ):
            self._capturar_ckpt_prompt_slot(
                estado,
                prompt_ids,
                total_prompt,
                h_alvo_ultimo,
                ctx.estados_gdn_S,
                ctx.hists_gdn_conv,
                ctx.hist_ple_conv,
                ctx.digest_midia,
                mrope_delta,
                pos_prefill_puro=estado.pos_prefill_puro,
                tag_prefill_puro=estado.tag_prefill_puro,
                mv_origem=(
                    ctx.trab.mv_prompt[:total_prompt]
                    if ctx.trab is not None and ctx.trab.mv_prompt is not None
                    else None
                ),
            )
            ctx.ckpt_salvo = True

        novos_tokens_prefill = prompt_ids[inicio_pos:]
        self._lookup_adicionar(estado, novos_tokens_prefill)
        self._registrar_lookup_compartilhado(novos_tokens_prefill, id_origem=ctx.conversa_uid)

        ctx.partes_x_final.clear()
        ctx.inputs_embeds = None
        ctx.pos_mrope_t = None

        self._reiniciar_histerese_dflash2_slot(estado)
        if ctx.dflash2_taps_prefill is not None and getattr(self, "_dflash2_motor", None) is not None:
            pos_kv_ini = int(getattr(ctx, "dflash2_pos_kv_ini", ctx.dflash2_pos_jan_ini))
            pos_base_novo = int(getattr(ctx, "dflash2_pos_base_novo", getattr(estado, "dflash2_pos_base", 0)))
            self._dflash2_motor.atualizar_contexto_prefill(
                ctx.dflash2_taps_prefill,
                slot_id=s,
                pos_inicial=pos_kv_ini,
            )
            estado.dflash2_valido = True
            estado.dflash2_pos_sinc = total_prompt
            estado.dflash2_pos_base = pos_base_novo
            ctx.dflash2_taps_prefill = None
        elif getattr(self, "_usar_dflash2", False):
            estado.dflash2_valido = False
            estado.dflash2_pos_sinc = 0
            estado.dflash2_pos_base = 0

        return {
            "logits_ultimo": logits_ultimo,
            "greedy_token": greedy_tok,
            "draft_tokens": draft_tokens,
            "x_d_ultimo": x_d_ultimo,
            "mixed_d_ultimo": mixed_d_ultimo,
            "tokens_processados": novos,
            "_sincronizado_gpu": True,
        }

    def _executar_prefill_slot(
        self,
        estado: EstadoSlotQwen4,
        prompt_ids: list[int],
        inicio_pos: int,
        callback_progresso: Any = None,
        *,
        conversa_uid: str | None = None,
        inputs_embeds: EmbeddingsPrompt | None = None,
        posicoes_mrope_3d: Any = None,
        mrope_delta: int = 0,
        mrope_section: tuple[int, int, int] = (11, 11, 10),
        mrope_interleaved: bool = True,
        resetar_sempre: bool = False,
        digest_midia: bytes = b"",
        faixas_midias: tuple[tuple[int, int, bytes], ...] = (),
    ) -> dict[str, Any]:
        """Executa prefill matricial em blocos de `16.384` tokens no `estado` e gera `[d1, d2, d3]` iniciais.

        @param estado Slot ativo já reservado sob `_trava_gpu`.
        @param prompt_ids Lista completa de tokens do prompt.
        @param inicio_pos Quantidade de tokens reaproveitados do cache do slot.
        @param callback_progresso Callback opcional `fn(fracao)` reportando progresso entre chunks.
        @param conversa_uid Identificador único da conversa para lookup compartilhado.
        @param inputs_embeds Embeddings sob demanda quando há mídia nova, ou `None` em texto puro.
        @param posicoes_mrope_3d Array ou Tensor opcional `[3, len(prompt_ids)]` (`int64`) para 3D M-RoPE.
        @param mrope_delta Deslocamento M-RoPE acumulado ao final do prompt (`0` em texto puro).
        @param mrope_section Seções `(t, h, w)` do M-RoPE somando `32`.
        @param mrope_interleaved Se `True`, usa intercalação `T, H, W, ...`.
        @param resetar_sempre Se `True`, desabilita captura do checkpoint pré-sufixo (`ckpt_prompt`).
        @param digest_midia Digest BLAKE2b de 16 bytes das mídias (`b""` em texto puro).
        @return Dicionário com `logits_ultimo`, `greedy_token`, `draft_tokens`, `tokens_processados`.
        @llmdoc Reutiliza `_preparar_prefill_slot`, `_executar_um_chunk_prefill_slot` e `_finalizar_prefill_slot`,
                mantendo target QSA, GDN, PLE, draft QSA e `ckpt_prompt` exatamente alinhados ao fim de `prompt_ids`.
                Em texto puro (`inputs_embeds=None`, `posicoes_mrope_3d=None`, `mrope_delta=0`), zero overhead.
        """
        ctx = self._preparar_prefill_slot(
            estado,
            prompt_ids,
            inicio_pos,
            callback_progresso=callback_progresso,
            conversa_uid=conversa_uid,
            inputs_embeds=inputs_embeds,
            posicoes_mrope_3d=posicoes_mrope_3d,
            mrope_delta=mrope_delta,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            resetar_sempre=resetar_sempre,
            digest_midia=digest_midia,
            faixas_midias=faixas_midias,
        )
        while self._executar_um_chunk_prefill_slot(ctx):
            pass
        return self._finalizar_prefill_slot(ctx)

    def _executar_passo_lookup_t8(
        self,
        estado: EstadoSlotQwen4,
        *,
        tok_atual: int,
        drafts: list[int],
        pos_atual: int,
        temperatura: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        tokens_vistos: Any = None,
        buf_lookup_comp: list[int] | None = None,
        sobrep_lookup_comp: list[int] | None = None,
    ) -> tuple[list[int], int, Any, Any]:
        """Executa 1 passo linear `T = L` (`5..8` tokens) de Prompt/Suffix Lookup O(1) com `0 ms` de draft GPU.

        @param estado Slot ativo sob `_trava_gpu`.
        @param tok_atual Token âncora na posição `pos_atual`.
        @param drafts Lista de `4..7` propostas determinísticas do índice do slot ou compartilhado.
        @param pos_atual Posição lógica de `tok_atual` na sequência.
        @param temperatura `0.0` usa verificação greedy; `> 0.0` usa rejeição especulativa exata Leviathan (`δ = 0`
                           sobre os logits `L` do target) sem alterar a distribuição alvo.
        @param top_p Nucleus sampling em `[0.0, 1.0]` quando `temperatura > 0.0`.
        @param top_k Limite inteiro `>= 0` de tokens mais prováveis (`0` = desabilitado).
        @param min_p Piso relativo finito em `[0.0, 1.0)` (`0.0` = desabilitado).
        @return Tupla `(novos_toks, aceitos, x_d_flushed, mixed_d1_flushed)` com `1 <= aceitos <= L` e os
                tensores de sincronização do draft MTP quando o buffer pendente é descarregado (ou `None`).
        @llmdoc Faz rollback bit-exato de GDN `S` (por replay dos tokens aceitos),
                conv1d GDN, PLE e QSA, adiando a sincronização do KV do draft MTP em lote (`draft_pendente_*`) para
                custo `0 ms` de draft GPU durante sequências de acertos (tanto em greedy quanto em `temperatura > 0`).
        """
        self._materializar_estado_b1_se_pendente()
        t = self.torch
        s = estado.slot_id
        entrada_ids = [int(tok_atual)] + [int(d) for d in drafts[:LOOKUP_K_MAX_T8]]
        L = len(entrada_ids)

        tokens_reserva = min(pos_atual + T_PASSO_LOOKUP_T8, self.contexto_max)
        self._garantir_paginas_slot(estado, tokens_reserva, pos_escrita_inicio=pos_atual)
        paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)

        with t.inference_mode():
            # Caminho rápido HIP Graph + `qwen4_decode_aux.so` (ABI v4) para `T=5..8` Lookup (`0 ms` draft GPU!),
            # suportando qualquer `estado.mrope_delta` (negativo, zero ou positivo) via `_buf_mrope_delta_gpu`.
            self._sincronizar_buf_paginas_slot(estado)
            cache_toks = estado.tokens_em_cache
            tok_m2 = cache_toks[-2] if len(cache_toks) >= 2 else EOS_PLE
            tok_m1 = cache_toks[-1] if len(cache_toks) >= 1 else EOS_PLE

            self._enviar_inputs_target_b1(
                pos_atual=pos_atual,
                mrope_delta=int(estado.mrope_delta),
                tok_m2=tok_m2,
                tok_m1=tok_m1,
                entrada_ids=entrada_ids,
                preparar_draft_sync_pos=False,
            )

            eh_longo = (pos_atual + L) > LIMIAR_QSA_FLASH_CAUSAL
            pp_ef = _validar_presence_penalty(presence_penalty)
            salvar_logits = temperatura > 0.0 or pp_ef != 0.0
            self._executar_target_decode_rapido(s, L, eh_longo, salvar_logits)

            if temperatura <= 0.0 and pp_ef == 0.0:
                n_lidos = MAX_L_DEC + L
                self._pin_alvos_e_invalidas[:n_lidos].copy_(self._buf_alvos_e_invalidas_gpu[:n_lidos])
                alvos = self._pin_alvos_i32_np[:L].tolist()
                nb = 0
                for k in range(L - 1):
                    if alvos[k] == entrada_ids[k + 1]:
                        nb += 1
                    else:
                        break
                aceitos = nb + 1
                if self._pin_linhas_invalidas_np[:aceitos].any():
                    raise self._erro_decode_nao_finito(estado)
                novos_toks = alvos[:aceitos]
            else:
                novos_toks, nb = self._amostrar_especulativo_lookup_nativo_gpu(
                    s,
                    self._buf_logits_t1[:L],
                    entrada_ids,
                    temperatura,
                    top_p,
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=pp_ef,
                )
                aceitos = nb + 1

            self._commit_rollback_gdn_ple_rapido(s, L, aceitos)
            if pp_ef != 0.0:
                self._marcar_presenca_tokens_host(s, novos_toks)
            if bool(getattr(estado, "dflash2_valido", False)):
                self._invalidar_dflash2_slot(estado)

            comprometidos = entrada_ids[:aceitos]
            estado.estender_tokens_em_cache(comprometidos)
            dst_h = self._buf_h_alvo_por_slot[s]
            dst_h.copy_(self._buf_x_target_final[aceitos - 1 : aceitos], non_blocking=True)
            estado.h_alvo_ultimo = dst_h
            self._lookup_adicionar(estado, comprometidos)
            if buf_lookup_comp is not None and sobrep_lookup_comp is not None:
                self._acumular_lookup_compartilhado_req(buf_lookup_comp, sobrep_lookup_comp, comprometidos)

            x_d_flushed = None
            mixed_d1_flushed = None
            estado.draft_pendente_x.append(self._buf_x_target_final[:aceitos].clone())
            estado.draft_pendente_ids.extend(novos_toks)
            if len(estado.draft_pendente_ids) >= LIMITE_DRAFT_PENDENTE_TOKENS:
                x_d_flushed, mixed_d1_flushed = self._sincronizar_draft_pendente(estado, paginas_gpu)
            return novos_toks, aceitos, x_d_flushed, mixed_d1_flushed


        return novos_toks, aceitos, x_d_flushed, mixed_d1_flushed

    def _executar_passo_decode_mtp3(
        self,
        estado: EstadoSlotQwen4,
        *,
        tok_atual: int,
        drafts: list[int],
        pos_atual: int,
        temperatura: float,
        top_p: float,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        tokens_vistos: Any = None,
        out_draft_ctx: dict[str, Any] | None = None,
        buf_lookup_comp: list[int] | None = None,
        sobrep_lookup_comp: list[int] | None = None,
    ) -> tuple[list[int], list[int], int]:
        """Executa 1 passo de decode especulativo `T=4` (ou `T=1` se sem drafts/MTP) com rollback exato.

        @param estado Slot ativo.
        @param tok_atual Token âncora na posição `pos_atual`.
        @param drafts Lista `[d1, d2, d3]` proposta (ou vazia para `T=1`).
        @param pos_atual Posição lógica de `tok_atual` na sequência.
        @param temperatura Temperatura (`0.0` = verificação greedy MTP3; `> 0.0` = verificação especulativa
                           exata Leviathan `δ = 0` em `T=4`, ou amostragem `T=1` quando sem drafts).
        @param top_p Nucleus sampling quando `temperatura > 0.0`.
        @return Tupla `(novos_toks, prox_drafts, aceitos)`.
        @llmdoc O rollback é bit-exato por replay: `mk_q4_commit_conv_e_marcar_replay_batched` marca os tokens aceitos,
                e o passo seguinte os aplica a `S`.
        """
        t = self.torch
        s = estado.slot_id
        usar_spec = len(drafts) == PASSOS_DRAFT_MTP
        entrada_ids = [int(tok_atual)] + [int(d) for d in drafts] if usar_spec else [int(tok_atual)]
        L = len(entrada_ids)

        # A16: respeita exatamente o limite `contexto_max` (`colunas_qsa` páginas p/ vagas=1, 1M) sem estourar o pool.
        tokens_reserva = min(pos_atual + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1), self.contexto_max)
        self._garantir_paginas_slot(estado, tokens_reserva, pos_escrita_inicio=pos_atual)
        paginas_gpu = None

        with t.inference_mode():
            # Caminho Mega-Grafo Único `B=1` Greedy `T=4` MTP3 (1 replay + 1 D2H de 32 B!) e fallback de 3 grafos.
            # Se havia estado Mega-Grafo pendente de OUTRO slot, materializa antes de tocar os buffers estáticos.
            pend_mg = getattr(self, "_estado_megagrafo_b1_pendente", None)
            if pend_mg is not None and pend_mg[0] is not estado:
                self._materializar_estado_b1_se_pendente()

            self._sincronizar_buf_paginas_slot(estado)
            cache_toks = estado.tokens_em_cache
            tok_m2 = cache_toks[-2] if len(cache_toks) >= 2 else EOS_PLE
            tok_m1 = cache_toks[-1] if len(cache_toks) >= 1 else EOS_PLE

            eh_longo_mg_min = (pos_atual + 1) > LIMIAR_QSA_FLASH_CAUSAL
            eh_longo_mg_max = (pos_atual + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1)) > LIMIAR_QSA_FLASH_CAUSAL
            eh_temp_b1 = temperatura > 0.0 and top_p > 0.0
            pp_ef = _validar_presence_penalty(presence_penalty)
            usar_mg_temp_b1 = eh_temp_b1 or (pp_ef != 0.0)
            elegivel_megagrafo_base = (
                L == T_PASSO_MTP
                and not estado.draft_pendente_x
                and (pos_atual + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1)) <= self.contexto_max
                and eh_longo_mg_min == eh_longo_mg_max
            )
            elegivel_megagrafo_greedy = (
                elegivel_megagrafo_base
                and not usar_mg_temp_b1
            )
            elegivel_megagrafo_temp = (
                elegivel_megagrafo_base
                and usar_mg_temp_b1
            )

            pos_ds_enviado = self._enviar_inputs_target_b1(
                pos_atual=pos_atual,
                mrope_delta=int(estado.mrope_delta),
                tok_m2=tok_m2,
                tok_m1=tok_m1,
                entrada_ids=entrada_ids,
                preparar_draft_sync_pos=bool(not estado.draft_pendente_x),
            )

            mg_b1_rodou = False
            if elegivel_megagrafo_greedy and pos_ds_enviado:
                self._executar_megagrafo_b1_rapido(s, eh_longo_mg_min)
                mg_b1_rodou = True
            elif elegivel_megagrafo_temp and pos_ds_enviado:
                self._pin_params_amostragem_b1_u32_np[:] = _empacotar_params_amostragem_req(
                    temperatura, top_p, top_k, min_p, usar_spec=True, contexto_max=self.contexto_max
                )
                self._buf_params_amostragem_b1_gpu.copy_(
                    self._pin_params_amostragem_b1, non_blocking=True
                )
                self._pin_pp_b1_np[0] = float(pp_ef)
                self._buf_pp_b1_gpu.copy_(self._pin_pp_b1, non_blocking=True)
                self._executar_megagrafo_b1_temp_rapido(s, eh_longo_mg_min)
                mg_b1_rodou = True

            if mg_b1_rodou:
                # 1 único D2H sync de 32 B (`[alvos[0..3], aceitos, d1, d2, d3]`)!
                self._pin_pacote_mg_b1.copy_(self._buf_pacote_mg_b1_gpu)
                pacote = self._pin_saida_megagrafo_b1_np.tolist()
                if self._pin_vaga_invalida_b1_np[0]:
                    raise self._erro_decode_nao_finito(estado)
                ac_raw = int(pacote[4])
                if not (1 <= ac_raw <= T_PASSO_MTP):
                    raise RuntimeError(
                        f"Mega-Graph B=1 returned invalid aceitos={ac_raw} (expected 1..{T_PASSO_MTP})"
                    )
                aceitos = ac_raw
                novos_toks = [int(pacote[k]) for k in range(aceitos)]
                for tk_chk in novos_toks:
                    if not (0 <= tk_chk < VOCAB_QWEN4):
                        raise RuntimeError(
                            f"Mega-Graph B=1 returned invalid token={tk_chk} (expected 0..{VOCAB_QWEN4 - 1})"
                        )
                prox_drafts_mtp = [int(pacote[5]), int(pacote[6]), int(pacote[7])]
                for dk_chk in prox_drafts_mtp:
                    if not (0 <= dk_chk < VOCAB_QWEN4):
                        raise RuntimeError(
                            f"Mega-Graph B=1 returned invalid draft={dk_chk} (expected 0..{VOCAB_QWEN4 - 1})"
                        )
                if elegivel_megagrafo_temp:
                    self._passos_megagrafo_b1_temp = int(getattr(self, "_passos_megagrafo_b1_temp", 0)) + 1

                self._registrar_taps_mtp3_estados((estado,), 1, T_PASSO_MTP, (aceitos,), (pos_atual,))

                comprometidos = entrada_ids[:aceitos]
                estado.estender_tokens_em_cache(comprometidos)
                estado.h_alvo_ultimo = self._buf_h_alvo_por_slot[s]
                estado.draft_pos_sinc = pos_atual + aceitos
                self._estado_megagrafo_b1_pendente = (estado, aceitos)
                if out_draft_ctx is not None:
                    out_draft_ctx["x_d_ultimo"] = self._buf_x_d_raiz_por_slot[s]
                    out_draft_ctx["mixed_d1"] = self._buf_mixed_d1_por_slot[s]

                self._lookup_adicionar(estado, comprometidos)
                if buf_lookup_comp is not None and sobrep_lookup_comp is not None:
                    self._acumular_lookup_compartilhado_req(buf_lookup_comp, sobrep_lookup_comp, comprometidos)

                prox_tok = novos_toks[-1]
                prox_pos = pos_atual + aceitos
                drafts_lookup = self._consultar_lookup(estado, prox_tok)
                if drafts_lookup is not None:
                    prox_drafts = drafts_lookup
                elif prox_pos + T_PASSO_MTP <= self.contexto_max:
                    prox_drafts = prox_drafts_mtp
                else:
                    prox_drafts = []
                return novos_toks, prox_drafts, aceitos

            # Caindo no caminho de 3 grafos (Lookup/fronteira 2048/temp>0/L!=4/captura): limpa pendência anterior.
            self._materializar_estado_b1_se_pendente()

            eh_longo = (pos_atual + L) > LIMIAR_QSA_FLASH_CAUSAL
            salvar_logits_t1 = temperatura > 0.0 or pp_ef != 0.0
            self._executar_target_decode_rapido(s, L, eh_longo, salvar_logits_t1)

            if temperatura <= 0.0 and pp_ef == 0.0:
                n_lidos = MAX_L_DEC + L
                self._pin_alvos_e_invalidas[:n_lidos].copy_(self._buf_alvos_e_invalidas_gpu[:n_lidos])
                alvos = self._pin_alvos_i32_np[:L].tolist()
                nb = 0
                if L > 1:
                    for k in range(PASSOS_DRAFT_MTP):
                        if alvos[k] == int(drafts[k]):
                            nb += 1
                        else:
                            break
                aceitos = nb + 1
                if self._pin_linhas_invalidas_np[:aceitos].any():
                    raise self._erro_decode_nao_finito(estado)
                novos_toks = alvos[:aceitos]
            elif L == T_PASSO_MTP:
                novos_toks, nb = self._amostrar_especulativo_t4(
                    self._buf_logits_t1[:T_PASSO_MTP],
                    drafts,
                    temperatura,
                    top_p,
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=pp_ef,
                    tokens_vistos=tokens_vistos,
                )
                aceitos = nb + 1
            else:
                s0 = self._amostrar_logits(
                    self._buf_logits_t1[0],
                    temperatura,
                    top_p,
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=pp_ef,
                    tokens_vistos=tokens_vistos,
                )
                aceitos = 1
                novos_toks = [s0]

            self._commit_rollback_gdn_ple_rapido(s, L, aceitos)
            if pp_ef != 0.0:
                self._marcar_presenca_tokens_host(s, novos_toks)
            self._registrar_taps_mtp3_estados((estado,), 1, L, (aceitos,), (pos_atual,))

            comprometidos = entrada_ids[:aceitos]
            estado.estender_tokens_em_cache(comprometidos)
            dst_h = self._buf_h_alvo_por_slot[s]
            dst_h.copy_(self._buf_x_target_final[aceitos - 1 : aceitos], non_blocking=True)
            estado.h_alvo_ultimo = dst_h
            self._lookup_adicionar(estado, comprometidos)
            if buf_lookup_comp is not None and sobrep_lookup_comp is not None:
                self._acumular_lookup_compartilhado_req(buf_lookup_comp, sobrep_lookup_comp, comprometidos)

            prox_tok = novos_toks[-1]
            prox_pos = pos_atual + aceitos
            prox_drafts: list[int] = []
            if estado.draft_pendente_x:
                if paginas_gpu is None:
                    paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
                self._sincronizar_draft_pendente(estado, paginas_gpu)
                pos_ds_enviado = False
            ids_ds_np = self._pin_ids_draft_sync_np
            for idx_a, tk_a in enumerate(novos_toks):
                ids_ds_np[idx_a] = tk_a
            if not pos_ds_enviado:
                self._pin_pos_i32_np[1] = int(pos_atual)
                self._buf_pos_draft_sync_gpu.copy_(self._pin_pos_i32[1:2], non_blocking=True)
            self._buf_ids_draft_sync_gpu[:aceitos].copy_(
                self._pin_ids_draft_sync[:aceitos], non_blocking=True
            )
            eh_longo_sync = (pos_atual + aceitos) > LIMIAR_QSA_FLASH_CAUSAL
            self._executar_draft_sync_rapido(aceitos, eh_longo_sync)
            estado.draft_pos_sinc = prox_pos
            if out_draft_ctx is not None:
                dst_xd = self._buf_x_d_raiz_por_slot[s]
                dst_md1 = self._buf_mixed_d1_por_slot[s]
                dst_xd.copy_(self._buf_x_d_raiz, non_blocking=True)
                dst_md1.copy_(self._buf_mixed_d1, non_blocking=True)
                out_draft_ctx["x_d_ultimo"] = dst_xd
                out_draft_ctx["mixed_d1"] = dst_md1

            drafts_lookup = self._consultar_lookup(estado, prox_tok)
            if drafts_lookup is not None:
                prox_drafts = drafts_lookup
            elif prox_pos + T_PASSO_MTP <= self.contexto_max:
                self._enviar_pos_draft_cadeia_b1(prox_pos, prox_pos + 1)
                eh_longo_cad = (prox_pos + 2) > LIMIAR_QSA_FLASH_CAUSAL
                self._executar_draft_cadeia_rapido(eh_longo_cad)
                self._pin_drafts_i32.copy_(self._buf_drafts_out_i32_gpu)
                prox_drafts = self._pin_drafts_i32_np[:PASSOS_DRAFT_MTP].tolist()

            return novos_toks, prox_drafts, aceitos


        return novos_toks, prox_drafts, aceitos

    def _executar_passo_controlado(
        self,
        estado: EstadoSlotQwen4,
        controle: ControleSaida,
        *,
        tok_atual: int,
        pos_atual: int,
        temperatura: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        buf_lookup_comp: list[int],
        sobrep_lookup_comp: list[int],
    ) -> int:
        """Executa 1 passo `T = 1` com a linha completa de logits e deixa `controle` escolher o próximo token.

        @param estado Slot ativo sob `_trava_gpu`.
        @param controle Controle de saída do pedido.
        @param tok_atual Token âncora na posição `pos_atual`.
        @param pos_atual Posição lógica de `tok_atual` na sequência.
        @param temperatura Temperatura (`0.0` = maior logit depois do controle).
        @param top_p Nucleus sampling em `[0.0, 1.0]`.
        @param top_k Limite inteiro `>= 0` de tokens mais prováveis (`0` = desabilitado).
        @param min_p Piso relativo finito em `[0.0, 1.0)` (`0.0` = desabilitado).
        @param presence_penalty Penalidade aditiva em `[-2.0, 2.0]`, contada pelo próprio controle.
        @param buf_lookup_comp Acumulador do pedido para o índice de lookup compartilhado.
        @param sobrep_lookup_comp Sobreposição já presente em `buf_lookup_comp`.
        @return ID do token escolhido.
        @throws RuntimeError Se a linha de logits tiver NaN ou infinito, ou se nenhum token permitido sobrar.
        @llmdoc Usa o grafo `(L=1, logits)`, pré-capturado no startup, sem rascunho. O que o caminho especulativo espera
                encontrar na vaga continua em dia: os taps entram na fila do DFlash2, os tokens entram nos índices de
                lookup e na marca de presença da placa, e o KV do rascunho MTP fica em `draft_pendente_*`, como no lookup
                `T=8`. Quem chama descarta os rascunhos já propostos, que eram para a posição anterior.
        """
        self._materializar_estado_b1_se_pendente()
        s = estado.slot_id
        self._garantir_paginas_slot(estado, min(pos_atual + 1, self.contexto_max), pos_escrita_inicio=pos_atual)
        with self.torch.inference_mode():
            self._sincronizar_buf_paginas_slot(estado)
            cache_toks = estado.tokens_em_cache
            self._enviar_inputs_target_b1(
                pos_atual=pos_atual,
                mrope_delta=int(estado.mrope_delta),
                tok_m2=cache_toks[-2] if len(cache_toks) >= 2 else EOS_PLE,
                tok_m1=cache_toks[-1] if len(cache_toks) >= 1 else EOS_PLE,
                entrada_ids=[int(tok_atual)],
            )
            self._executar_target_decode_rapido(s, 1, (pos_atual + 1) > LIMIAR_QSA_FLASH_CAUSAL, True)
            try:
                novo = controle.escolher(
                    self._buf_logits_t1[0],
                    temperatura=temperatura,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=presence_penalty,
                )
            except RuntimeError:
                # Pode ser logit não finito: como em `_erro_decode_nao_finito`, o prefixo do pedido sai do cache de RAM.
                self._cache_ram.descartar_prefixos(estado.tokens_em_cache)
                raise

            self._commit_rollback_gdn_ple_rapido(s, 1, 1)
            if presence_penalty != 0.0:
                self._marcar_presenca_tokens_host(s, (novo,))
            if self._dflash2_rehabilitar_ativo():
                self._registrar_taps_mtp3_estados((estado,), 1, 1, (1,), (pos_atual,))
            elif estado.dflash2_valido:
                self._invalidar_dflash2_slot(estado)

            comprometidos = [int(tok_atual)]
            estado.estender_tokens_em_cache(comprometidos)
            dst_h = self._buf_h_alvo_por_slot[s]
            dst_h.copy_(self._buf_x_target_final[:1], non_blocking=True)
            estado.h_alvo_ultimo = dst_h
            self._lookup_adicionar(estado, comprometidos)
            self._acumular_lookup_compartilhado_req(buf_lookup_comp, sobrep_lookup_comp, comprometidos)

            if int(estado.draft_pos_sinc) + len(estado.draft_pendente_ids) != pos_atual:
                # Os passos do DFlash2 não gravam o KV do rascunho MTP: recomeça daqui, como o passo MTP3 depois deles.
                estado.draft_pendente_x.clear()
                estado.draft_pendente_ids.clear()
                estado.draft_pos_sinc = pos_atual
            estado.draft_pendente_x.append(self._buf_x_target_final[:1].clone())
            estado.draft_pendente_ids.append(novo)
            if len(estado.draft_pendente_ids) >= LIMITE_DRAFT_PENDENTE_TOKENS:
                self._sincronizar_draft_pendente(estado)
        return novo

    def _amostrar_especulativo_lookup_nativo_gpu(
        self,
        slot_id: int,
        logits_l_bf16: Any,
        entrada_ids: Sequence[int],
        temperatura: float,
        top_p: float = 0.95,
        *,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
    ) -> tuple[list[int], int]:
        """Executa amostragem especulativa Leviathan `δ = 0` (`L in 2..8`) 100% GPU via `mk_dflash2_verificar_bloco_dev`.

        @param slot_id Índice do slot ativo (para `presence_penalty` na bitmask GPU).
        @param logits_l_bf16 Tensor BF16 contíguo `[L, VOCAB]` na GPU (pode ser penalizado in-place se `pp != 0`).
        @param entrada_ids Lista `[ancora, d_0, ..., d_{L-2}]` de comprimento `L in 2..8`.
        @param temperatura Temperatura finita `>= 0.0`.
        @param top_p Nucleus sampling em `[0.0, 1.0]`.
        @param top_k Limite inteiro `>= 0` (`0` desabilitado).
        @param min_p Piso relativo em `[0.0, 1.0)`.
        @param presence_penalty Penalidade aditiva finita em `[-2.0, 2.0]`.
        @return Tupla `(tokens_gerados [1..L], num_bonus [0..L-1])`.
        @throws RuntimeError Se o kernel GPU reportar `NaN`, `+Inf` ou massa degenerada.
        @llmdoc Elimina 50–80 `.item()` seriais, `t.sort` sobre `248.320` logits e alocação `[8, 248320]` FP32 no Lookup T=8
                com `temperatura > 0` ou `presence_penalty != 0`, mantendo distribuição exata Leviathan `δ = 0` e 1 único
                D2H de ~40 bytes. Usa só `dflash2_draft.so`; não depende do rascunhador DFlash2 estar ligado.
        """
        t = self.torch
        L = len(entrada_ids)
        pp_ef = _validar_presence_penalty(presence_penalty)
        if pp_ef != 0.0:
            # Aplica `presence_penalty` 100% GPU sobre `logits_l_bf16[:L]` (mesma semântica `S_0 U {d_0..d_{k-1}}`).
            self._pin_slot_id_b1[0] = int(slot_id)
            self._buf_slot_id_b1_gpu.copy_(self._pin_slot_id_b1, non_blocking=True)
            self._buf_pp_b1_gpu.fill_(float(pp_ef))
            stream = int(t.cuda.current_stream().cuda_stream)
            rc_pp = self._lib_dec.mk_q4_aplicar_presence_penalty_lote_bf16(
                logits_l_bf16.data_ptr(),
                0,
                self._buf_presenca_bits_gpu.data_ptr(),
                self._buf_ids_target_gpu.data_ptr(),
                1,
                self._buf_slot_id_b1_gpu.data_ptr(),
                self._buf_pp_b1_gpu.data_ptr(),
                1,
                L,
                int(self.vagas),
                VOCAB_QWEN4,
                stream,
            )
            if rc_pp != 0:
                raise RuntimeError(f"mk_q4_aplicar_presence_penalty_lote_bf16 (lookup T={L}) failed (rc={rc_pp})")

        _, temperatura_ef, top_p_ef = _validar_parametros_amostragem(0, temperatura, top_p)
        top_k_norm, min_p_f = _validar_filtros_extras_amostragem(top_k, min_p, vocab=VOCAB_QWEN4)
        eh_greedy = temperatura_ef <= 0.0 or top_p_ef <= 0.0

        cache_lk = getattr(self, "_bufs_lookup_verif_gpu", None)
        if cache_lk is None:
            cache_lk = {}
            self._bufs_lookup_verif_gpu = cache_lk
        b_lk = cache_lk.get(L)
        k_sel = 16
        if b_lk is None:
            dev = logits_l_bf16.device
            with t.inference_mode(False), t.no_grad():
                q_pr = t.zeros((1, L - 1, k_sel), dtype=t.float32, device=dev)
                q_pr[:, :, 0] = 1.0
                b_lk = {
                    "ids_bloco": t.zeros((1, L), dtype=t.int32, device=dev),
                    "cand_ids": t.zeros((1, L - 1, k_sel), dtype=t.int32, device=dev),
                    "q_probs": q_pr,
                    "temps": t.zeros((1,), dtype=t.float32, device=dev),
                    "top_p": t.ones((1,), dtype=t.float32, device=dev),
                    "top_k": t.zeros((1,), dtype=t.int32, device=dev),
                    "min_p": t.zeros((1,), dtype=t.float32, device=dev),
                    "greedy": t.zeros((1,), dtype=t.int32, device=dev),
                    "uniforms": t.zeros((1, 2 * L), dtype=t.float32, device=dev),
                    "h_ids_bloco": t.zeros((1, L), dtype=t.int32, pin_memory=True),
                    "h_cand_0": t.zeros((1, L - 1), dtype=t.int32, pin_memory=True),
                    "h_saida_pack": t.zeros((L + 2,), dtype=t.int32, pin_memory=True),
                    "d_saida_pack": t.zeros((L + 2,), dtype=t.int32, device=dev),
                }
            cache_lk[L] = b_lk

        for idx_i, tok_v in enumerate(entrada_ids):
            b_lk["h_ids_bloco"][0, idx_i] = int(tok_v)
            if idx_i > 0:
                b_lk["h_cand_0"][0, idx_i - 1] = int(tok_v)
        b_lk["ids_bloco"].copy_(b_lk["h_ids_bloco"], non_blocking=True)
        b_lk["cand_ids"][:, :, 0].copy_(b_lk["h_cand_0"], non_blocking=True)
        b_lk["temps"].fill_(0.0 if eh_greedy else max(float(temperatura_ef), 1e-5))
        b_lk["top_p"].fill_(float(top_p_ef))
        b_lk["top_k"].fill_(int(top_k_norm))
        b_lk["min_p"].fill_(float(min_p_f))
        b_lk["greedy"].fill_(1 if eh_greedy else 0)
        if not eh_greedy:
            b_lk["uniforms"].uniform_(0.0, 1.0)

        logits_c = logits_l_bf16.contiguous()
        dev = logits_c.device
        hist_comp = getattr(self, "_hist_lookup_verif_gpu", None)
        if hist_comp is None or hist_comp.device != dev:
            with t.inference_mode(False), t.no_grad():
                hist_comp = t.empty((T_PASSO_LOOKUP_T8, 65536), dtype=t.int32, device=dev)
                if (int(hist_comp.data_ptr()) & 15) != 0:
                    raw_h = t.empty((T_PASSO_LOOKUP_T8 * 65536 + 4,), dtype=t.int32, device=dev)
                    off_i32 = (4 - ((int(raw_h.data_ptr()) >> 2) & 3)) & 3
                    hist_comp = raw_h[off_i32 : off_i32 + T_PASSO_LOOKUP_T8 * 65536].view(
                        T_PASSO_LOOKUP_T8, 65536
                    )
            self._hist_lookup_verif_gpu = hist_comp
        if "aux_p_cand" not in b_lk:
            with t.inference_mode(False), t.no_grad():
                b_lk["aux_p_cand"] = t.empty((L, k_sel), dtype=t.float32, device=dev)
                b_lk["aux_tok"] = t.full((L, 4), -1, dtype=t.int32, device=dev)
                b_lk["aux_p_draft"] = t.empty((L,), dtype=t.float32, device=dev)
                b_lk["tokens_aceitos_out"] = t.full((1, L), -1, dtype=t.int32, device=dev)
                b_lk["num_aceitos_out"] = t.zeros((1,), dtype=t.int32, device=dev)
                b_lk["ids_ancora_prox_out"] = t.full((1,), -1, dtype=t.int32, device=dev)
                b_lk["erro_verif_out"] = t.zeros((1,), dtype=t.int32, device=dev)
        null_vp = ctypes.c_void_p(0)
        stream_vp = ctypes.c_void_p(int(t.cuda.current_stream().cuda_stream))
        rc_ver = int(
            self._lib_dflash2.mk_dflash2_verificar_bloco_dev(
                ctypes.c_void_p(int(logits_c.data_ptr())),
                ctypes.c_void_p(int(b_lk["ids_bloco"].data_ptr())),
                ctypes.c_void_p(int(b_lk["cand_ids"].data_ptr())),
                ctypes.c_void_p(int(b_lk["q_probs"].data_ptr())),
                ctypes.c_void_p(int(b_lk["temps"].data_ptr())),
                ctypes.c_void_p(int(b_lk["top_p"].data_ptr())),
                ctypes.c_void_p(int(b_lk["top_k"].data_ptr())),
                ctypes.c_void_p(int(b_lk["min_p"].data_ptr())),
                ctypes.c_void_p(int(b_lk["greedy"].data_ptr())),
                ctypes.c_void_p(int(b_lk["uniforms"].data_ptr())),
                null_vp,
                ctypes.c_void_p(int(hist_comp[:L].data_ptr())),
                ctypes.c_void_p(int(b_lk["aux_p_cand"].data_ptr())),
                ctypes.c_void_p(int(b_lk["aux_tok"].data_ptr())),
                ctypes.c_void_p(int(b_lk["aux_p_draft"].data_ptr())),
                ctypes.c_void_p(int(b_lk["tokens_aceitos_out"].data_ptr())),
                ctypes.c_void_p(int(b_lk["num_aceitos_out"].data_ptr())),
                ctypes.c_void_p(int(b_lk["ids_ancora_prox_out"].data_ptr())),
                null_vp,
                null_vp,
                null_vp,
                ctypes.c_void_p(int(b_lk["erro_verif_out"].data_ptr())),
                1,
                int(L),
                VOCAB_QWEN4,
                int(k_sel),
                0,
                stream_vp,
            )
        )
        if rc_ver != 0:
            raise RuntimeError(
                f"mk_dflash2_verificar_bloco_dev (standalone Lookup T={L}) failed (rc={rc_ver})"
            )
        toks_out_t = b_lk["tokens_aceitos_out"]
        nacc_out_t = b_lk["num_aceitos_out"]
        err_out_t = b_lk["erro_verif_out"]

        # Empacota `tokens_aceitos[0, :L]`, `num_aceitos[0]` e `erro_verif[0]` em 1 cópia D2H única!
        b_lk["d_saida_pack"][:L].copy_(toks_out_t[0, :L])
        b_lk["d_saida_pack"][L : L + 1].copy_(nacc_out_t[:1])
        b_lk["d_saida_pack"][L + 1 : L + 2].copy_(err_out_t[:1])
        b_lk["h_saida_pack"].copy_(b_lk["d_saida_pack"], non_blocking=True)
        t.cuda.current_stream().synchronize()
        pack = b_lk["h_saida_pack"].tolist()
        erro_v = int(pack[L + 1])
        ac_v = int(pack[L])
        if erro_v != 0 or not (1 <= ac_v <= L):
            raise RuntimeError(
                f"Logits contain NaN/+Inf or degenerate distribution in native Lookup T={L} verification "
                f"(erro={erro_v}, aceitos={ac_v})"
            )
        return [int(pack[k]) for k in range(ac_v)], ac_v - 1

    @staticmethod
    def _selecionar_topk_estavel(t: Any, lf: Any, pesos: Any, top_k_norm: int, vocab: int) -> tuple[Any, Any]:
        """Seleciona os `top_k_norm` maiores logits em `O(V)` preservando desempate determinístico por menor índice `v`.

        @param t Módulo torch.
        @param lf Vetor 1D FP32 de logits `[vocab]`.
        @param pesos Vetor 1D FP64 de pesos exponenciais `[vocab]`.
        @param top_k_norm Limite `top_k` (`0` = desabilitado, retorna ordenação completa estável).
        @param vocab Tamanho do vocabulário.
        @return Tupla `(indices_ordenados, pesos_ordenados)` bit-equivalente a `sort(stable=True)[:top_k_norm]`.
        @llmdoc Evita `t.sort` completo sobre `248.320` elementos quando `0 < top_k_norm < vocab`: usa `t.topk` e só
                reordena/desempata a fronteira se houver empate exato no valor do k-ésimo elemento.
        """
        if top_k_norm > 0 and top_k_norm < vocab:
            vals_k, idx_k = t.topk(lf, k=top_k_norm, largest=True, sorted=True)
            limiar = vals_k[-1]
            # Se não há empate no valor de fronteira (nem empates internos que alterem a ordem do top_p),
            # ordenação estável sobre os `k` selecionados custa O(k log k) com k <= 64.
            n_iguais_fronteira = int((lf == limiar).sum().item())
            if n_iguais_fronteira == 1:
                _, perm = t.sort(vals_k, descending=True, stable=True)
                indices = idx_k[perm]
                return indices, pesos[indices]
            # Caso raro de empate na fronteira: pega todos `> limiar` (ordenados) + menores índices `== limiar`.
            maiores = t.nonzero(lf > limiar, as_tuple=False).reshape(-1)
            if int(maiores.numel()) > 0:
                _, perm_m = t.sort(lf[maiores], descending=True, stable=True)
                maiores = maiores[perm_m]
            faltam = top_k_norm - int(maiores.numel())
            iguais = t.nonzero(lf == limiar, as_tuple=False).reshape(-1)[:faltam]
            indices = t.cat([maiores, iguais], dim=0) if int(maiores.numel()) > 0 else iguais
            return indices, pesos[indices]
        _, indices = t.sort(lf, descending=True, stable=True)
        return indices, pesos[indices]

    def _amostrar_logits(
        self,
        logits_1d: Any,
        temperatura: float,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        *,
        presence_penalty: float = 0.0,
        tokens_vistos: Any = None,
    ) -> int:
        """Amostra um token de um vetor 1D de logits BF16/F32 na GPU ou CPU com fail-loud D-R32-1 e desempate estável.

        @param logits_1d Tensor `[VOCAB]`.
        @param temperatura Temperatura (`0.0` usa argmax; deve ser finita `>= 0.0`).
        @param top_p Nucleus sampling quando `temperatura > 0` (finito em `[0.0, 1.0]`).
        @param top_k Limite inteiro `>= 0` de tokens mais prováveis (`0` ou `>= vocab` desabilitado).
        @param min_p Piso relativo finito em `[0.0, 1.0)` em relação ao pico de probabilidade.
        @param presence_penalty Penalidade aditiva finita em `[-2.0, 2.0]` aplicada 1× por token em `tokens_vistos`.
        @param tokens_vistos Coleção opcional de IDs já gerados na requisição.
        @return ID inteiro do token escolhido.
        @throws ValueError Se parâmetros forem inválidos.
        @throws RuntimeError Se `logits_1d` contiver `NaN`, `+Inf` ou massa nula/não-finita.
        """
        _, temperatura, top_p = _validar_parametros_amostragem(0, temperatura, top_p)
        vocab = int(logits_1d.shape[-1])
        top_k_norm, min_p_f = _validar_filtros_extras_amostragem(top_k, min_p, vocab=vocab)
        pp_ef = _validar_presence_penalty(presence_penalty)
        t = self.torch
        logits_f = logits_1d.float()
        if bool((t.isnan(logits_f) | t.isposinf(logits_f)).any().item()):
            raise RuntimeError("Logits contain NaN or +Inf in _amostrar_logits")
        if pp_ef != 0.0:
            logits_f = _aplicar_presence_penalty_logits(
                t,
                logits_f,
                pp_ef,
                tokens_vistos,
                arredondar_bf16=(getattr(logits_1d, "dtype", None) == t.bfloat16),
            )
        max_z = float(logits_f.max().item())
        if not math.isfinite(max_z):
            raise RuntimeError("Logits with no finite value in _amostrar_logits")
        if temperatura <= 0.0 or top_p <= 0.0:
            return int(t.argmax(logits_f).item())

        logits_esc = (logits_f.double() - max_z) / max(float(temperatura), 1e-5)
        pesos = t.where(t.isfinite(logits_esc), t.exp(logits_esc.clamp(min=-700.0, max=0.0)), t.zeros_like(logits_esc))
        pesos = t.where(logits_esc < -700.0, t.zeros_like(pesos), pesos)
        if min_p_f > 0.0:
            mascara_mp = (logits_f >= max_z) | (pesos >= min_p_f)
            pesos = t.where(mascara_mp, pesos, t.zeros_like(pesos))

        if top_k_norm > 0 or (0.0 < top_p < 1.0):
            # Seleção exata com desempate estável por menor índice `v` sem ordenar 248k quando `top_k < vocab`.
            indices, pesos_ord = self._selecionar_topk_estavel(t, logits_f, pesos, top_k_norm, vocab)
            soma_km = float(pesos_ord.sum().item())
            if not (soma_km > 0.0 and math.isfinite(soma_km)):
                raise RuntimeError("Zero/non-finite probability mass in _amostrar_logits")
            if 0.0 < top_p < 1.0:
                alvo_w = float(top_p) * soma_km
                acumulado = t.cumsum(pesos_ord, dim=-1)
                manter = (acumulado - pesos_ord <= alvo_w) & (pesos_ord > 0.0)
                if not bool(manter.any().item()):
                    manter[0] = True
                pesos_ord = t.where(manter, pesos_ord, t.zeros_like(pesos_ord))
            soma_f = float(pesos_ord.sum().item())
            if not (soma_f > 0.0 and math.isfinite(soma_f)):
                raise RuntimeError("Zero/non-finite final mass after top_p in _amostrar_logits")
            probs_f = (pesos_ord / soma_f).float()
            escolhido = int(t.multinomial(probs_f, num_samples=1).item())
            return int(indices[escolhido].item())

        soma = float(pesos.sum().item())
        if not (soma > 0.0 and math.isfinite(soma)):
            raise RuntimeError("Zero/non-finite probability mass in _amostrar_logits")
        return int(t.multinomial((pesos / soma).float(), num_samples=1).item())

    def _amostrar_especulativo_t4(
        self,
        logits_4: Any,
        drafts: list[int],
        temperatura: float,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        *,
        presence_penalty: float = 0.0,
        tokens_vistos: Any = None,
    ) -> tuple[list[int], int]:
        """Amostragem especulativa por rejeição exata (Leviathan et al., `δ = 0`) nos drafts em lote (fallback Python).

        @param logits_4 Tensor `[L, VOCAB]` (`L = len(drafts) + 1`, `L in 2..8`) com os logits do target.
        @param drafts Lista `[d0, ..., d_{L-2}]` proposta (distribuição determinística `q(d_k)=1`).
        @param temperatura Temperatura finita `>= 0.0`.
        @param top_p Nucleus sampling em `[0.0, 1.0]`.
        @param top_k Limite inteiro `>= 0` de tokens mais prováveis (`0` = desabilitado).
        @param min_p Piso relativo finito em `[0.0, 1.0)` (`0.0` = desabilitado).
        @param presence_penalty Penalidade aditiva finita em `[-2.0, 2.0]` aplicada 1× por token presente na linha `k`.
        @param tokens_vistos Coleção opcional de IDs já gerados antes dos `drafts` deste passo.
        @return Tupla `(tokens_gerados [1..L], num_bonus [0..L-1])`.
        @throws RuntimeError Se qualquer linha contiver `NaN`, `+Inf` ou massa nula/não-finita.
        """
        t = self.torch
        vocab = int(logits_4.shape[-1])
        top_k_norm, min_p_f = _validar_filtros_extras_amostragem(top_k, min_p, vocab=vocab)
        pp_ef = _validar_presence_penalty(presence_penalty)
        logits_f_all = logits_4.float()
        if bool((t.isnan(logits_f_all) | t.isposinf(logits_f_all)).any().item()):
            raise RuntimeError("Logits contain NaN or +Inf in _amostrar_especulativo_t4")
        if pp_ef != 0.0:
            logits_f_all = _aplicar_presence_penalty_logits(
                t,
                logits_f_all,
                pp_ef,
                tokens_vistos,
                drafts=drafts,
                arredondar_bf16=(getattr(logits_4, "dtype", None) == t.bfloat16),
            )
        if top_p <= 0.0 or temperatura <= 0.0:
            if not bool(t.isfinite(logits_f_all.max(dim=-1).values).all().item()):
                raise RuntimeError("Logits with no finite value in _amostrar_especulativo_t4")
            alvos = t.argmax(logits_f_all, dim=-1).cpu().tolist()
            nb = 0
            for k in range(len(drafts)):
                if int(alvos[k]) == int(drafts[k]):
                    nb += 1
                else:
                    break
            return [int(alvos[i]) for i in range(nb + 1)], nb

        temp = max(float(temperatura), 1e-5)

        def _pesos_filtrados_linha(linha_idx: int) -> Any:
            lf = logits_f_all[linha_idx]
            mz = float(lf.max().item())
            if not math.isfinite(mz):
                raise RuntimeError(
                    f"Logits with no finite value in row {linha_idx} in _amostrar_especulativo_t4"
                )
            esc = (lf.double() - mz) / temp
            pesos = t.where(t.isfinite(esc), t.exp(esc.clamp(min=-700.0, max=0.0)), t.zeros_like(esc))
            pesos = t.where(esc < -700.0, t.zeros_like(pesos), pesos)
            if min_p_f > 0.0:
                pesos = t.where((lf >= mz) | (pesos >= min_p_f), pesos, t.zeros_like(pesos))
            if top_k_norm > 0 or (0.0 < top_p < 1.0):
                # Desempate estável por menor índice `v`, sem ordenar 248k quando `0 < top_k_norm < vocab`.
                ord_i, p_ord = self._selecionar_topk_estavel(t, lf, pesos, top_k_norm, vocab)
                s_km = float(p_ord.sum().item())
                if not (s_km > 0.0 and math.isfinite(s_km)):
                    raise RuntimeError(
                        f"Zero/non-finite mass in row {linha_idx} in _amostrar_especulativo_t4"
                    )
                if 0.0 < top_p < 1.0:
                    alvo_w = float(top_p) * s_km
                    cum = t.cumsum(p_ord, dim=-1)
                    manter = (cum - p_ord <= alvo_w) & (p_ord > 0.0)
                    if not bool(manter.any().item()):
                        manter[0] = True
                    p_ord = t.where(manter, p_ord, t.zeros_like(p_ord))
                p_out = t.zeros_like(pesos)
                p_out.scatter_(0, ord_i, p_ord)
                pesos = p_out
            s_tot = float(pesos.sum().item())
            if not (s_tot > 0.0 and math.isfinite(s_tot)):
                raise RuntimeError(
                    f"Zero/non-finite final mass in row {linha_idx} in _amostrar_especulativo_t4"
                )
            return pesos / s_tot

        tokens_out: list[int] = []
        nb = 0
        n_drafts = len(drafts)
        for k in range(n_drafts):
            dk = int(drafts[k])
            p_linha = _pesos_filtrados_linha(k)
            p_dk = float(p_linha[dk].item()) if 0 <= dk < vocab else 0.0
            if random.random() < p_dk:
                tokens_out.append(dk)
                nb += 1
                continue
            p_res = p_linha.clone()
            if 0 <= dk < vocab:
                p_res[dk] = 0.0
            s_res = float(p_res.sum().item())
            if s_res > 0.0 and math.isfinite(s_res):
                tok_rep = int(t.multinomial((p_res / s_res).float(), num_samples=1).item())
            else:
                tok_rep = dk
            tokens_out.append(tok_rep)
            return tokens_out, nb

        p_bonus = _pesos_filtrados_linha(n_drafts)
        tokens_out.append(int(t.multinomial(p_bonus.float(), num_samples=1).item()))
        return tokens_out, nb

    # =============================================================================================
    # ESCALONADOR CONTÍNUO DE LOTES `B = 1 / 2 / 4 / 8` (THREAD ÚNICA DONA DA GPU)
    # =============================================================================================

    def _escolher_bucket_lote(self, n_ativos: int) -> int:
        """Escolhe o menor bucket `B in self._buckets_lote` (`1` a `8`) capaz de acomodar `n_ativos`.

        @param n_ativos Número de requisições ativas simultaneamente em decode (`>= 1`).
        @return Inteiro `B in 1..8`.
        @llmdoc `n_ativos == 1` sempre seleciona `B = 1` (preservando `T=8` Lookup + `T=4` MTP3 sem overhead).
        """
        if n_ativos <= 1:
            return 1
        buckets = getattr(self, "_buckets_lote", BUCKETS_LOTE_QWEN4)
        for b in buckets:
            if b >= n_ativos:
                return b
        return buckets[-1]

    def _iniciar_escalonador(self) -> None:
        """Inicia a thread daemon `_loop_escalonador` dedicada ao Continuous Batching `B = 1 / 2 / 4 / 8`.

        @return None
        @llmdoc Seguro para chamada repetida; não cria nova thread se o escalonador já estiver vivo ou encerrado.
        """
        if self._fechado or self._encerrando:
            return
        if self._thread_escalonador is not None and self._thread_escalonador.is_alive():
            return
        self._thread_escalonador = threading.Thread(
            target=self._loop_escalonador,
            name="escalonador-qwen4-mi300",
            daemon=True,
        )
        self._thread_escalonador.start()

    def _enfileirar_trabalho(self, trab: _TrabalhoQwen4) -> None:
        """Submete um `_TrabalhoQwen4` ao escalonador contínuo de forma segura contra encerramento.

        @param trab Instância `_TrabalhoQwen4` já validada.
        @return None
        @throws RuntimeError Se o motor já estiver em encerramento.
        @llmdoc Acorda imediatamente `_loop_escalonador` sem adquirir `_trava_gpu`.
        """
        trab.max_tokens, trab.temperatura, trab.top_p = _validar_parametros_amostragem(
            trab.max_tokens, trab.temperatura, trab.top_p
        )
        with self._cond_escalonador:
            if self._encerrando or self._fechado:
                raise RuntimeError("MotorQwen4MI300 is already shut down")
            self._fila_trabalhos.append(trab)
            self._cond_escalonador.notify()

    def _consumir_tokens_trabalho(self, trab: _TrabalhoQwen4, lote_toks: list[int]) -> bool:
        """Aplica EOS, sequências de parada e `max_tokens` a um lote de tokens emitidos por `trab`.

        @param trab Trabalho ativo.
        @param lote_toks Lista de IDs gerados no passo atual.
        @return `True` se o trabalho atingiu condição de parada (`trab.concluido = True`).
        @llmdoc Com `trab.parar` ativo, mantém verificação exata token a token.
        """
        if trab.concluido:
            return True
        if trab.max_tokens <= 0:
            trab.motivo_fim = "max_tokens"
            trab.concluido = True
            return True

        if not trab.parar:
            restantes = trab.max_tokens - len(trab.gerados)
            lote_efetivo: list[int] = []
            parou_eos = False
            eos_ids = self.eos_ids
            parar_eos = trab.parar_em_eos
            for tk in lote_toks:
                if parar_eos and tk in eos_ids:
                    parou_eos = True
                    break
                lote_efetivo.append(int(tk))
                if len(lote_efetivo) >= restantes:
                    break

            if lote_efetivo:
                trab.gerados.extend(lote_efetivo)
                unicos_g = getattr(trab, "tokens_gerados_unicos", None)
                if unicos_g is not None:
                    unicos_g.update(lote_efetivo)
                decod = trab.decod
                if decod is not None:
                    if hasattr(decod, "adicionar_lote_sem_parada"):
                        delta, toks_emit = decod.adicionar_lote_sem_parada(lote_efetivo)
                    else:
                        partes: list[str] = []
                        toks_emit = 0
                        for tk_e in lote_efetivo:
                            d_e, _ = decod.adicionar_token(tk_e)
                            if d_e:
                                partes.append(d_e)
                                toks_emit += 1
                        delta = "".join(partes)
                    if delta:
                        trab.fila_saida.put({"tipo": "texto", "delta": delta, "tokens": toks_emit})

            if parou_eos:
                trab.motivo_fim = "fim_turno"
                trab.concluido = True
                return True
            if len(trab.gerados) >= trab.max_tokens:
                trab.motivo_fim = "max_tokens"
                trab.concluido = True
                return True
            if trab.pos_atual + T_PASSO_MTP > self.contexto_max:
                trab.motivo_fim = "max_tokens"
                trab.concluido = True
                return True
            return False

        for tk in lote_toks:
            if trab.parar_em_eos and tk in self.eos_ids:
                trab.motivo_fim = "fim_turno"
                trab.concluido = True
                return True
            trab.gerados.append(int(tk))
            unicos_g = getattr(trab, "tokens_gerados_unicos", None)
            if unicos_g is not None:
                unicos_g.add(int(tk))
            if trab.decod is not None:
                delta, parou_seq = trab.decod.adicionar_token(int(tk))
                toks_tok = int(getattr(trab.decod, "ultimos_tokens_emitidos", 1)) if delta else 0
            else:
                delta, parou_seq, toks_tok = "", False, 0
            if delta:
                trab.fila_saida.put({"tipo": "texto", "delta": delta, "tokens": toks_tok if toks_tok > 0 else 1})
            if parou_seq:
                trab.motivo_fim = "parada"
                trab.concluido = True
                return True
            if len(trab.gerados) >= trab.max_tokens:
                trab.motivo_fim = "max_tokens"
                trab.concluido = True
                return True

        if trab.pos_atual + T_PASSO_MTP > self.contexto_max:
            trab.motivo_fim = "max_tokens"
            trab.concluido = True
            return True
        return False

    def _falhar_trabalho(
        self,
        trab: _TrabalhoQwen4,
        mensagem: str,
        *,
        resetar_slot: bool = True,
        limite_ckpts_validos: int | None = None,
    ) -> None:
        """Encerra um trabalho com evento `erro`, limpa o slot ou poda checkpoints inválidos e notifica `fila_saida`.

        @param trab Trabalho em curso a encerrar com erro.
        @param mensagem Descrição do erro a publicar na fila do cliente.
        @param resetar_slot Se `True`, executa `_resetar_estado_slot(..., salvar_em_ram=False)`.
        @param limite_ckpts_validos Quando `resetar_slot=False`, maior posição de prefixo ainda garantidamente
                                    sincronizada (inclusive draft MTP); checkpoints `> limite_ckpts_validos` são
                                    invalidados e devolvidos ao pool para impedir uso de KV de draft não escrito.
        @return None
        @llmdoc Idempotente: retorna imediatamente se `trab.finalizado_saida` já for `True`, evitando duplicar
                eventos `erro` + `None` na `fila_saida` após encerramento anterior (`fim` + `None`). Mesmo em falha
                fatal com `resetar_slot=False`, garante que nenhum checkpoint capturado durante um prefill incompleto
                permaneça utilizável por Fork H2H ou hit `ckpt_multi`/`ckpt_prompt`.
        """
        if trab.finalizado_saida:
            return
        log_fn = getattr(self, "_log", None)
        if callable(log_fn):
            tb_txt = traceback.format_exc() if sys.exc_info()[0] is not None else ""
            if tb_txt and tb_txt.strip() != "NoneType: None":
                log_fn(f"[engine-q4] Job failure req={trab.id_req}: {mensagem}\n{tb_txt.rstrip()}")
            else:
                log_fn(f"[engine-q4] Job failure req={trab.id_req}: {mensagem}")
        trab._props_lookup_t8_cache = None
        try:
            self._acumular_lookup_compartilhado_req(trab.buf_lookup_comp, trab.sobrep_lookup_comp, [], forcar_flush=True)
        except Exception:
            pass
        st = trab.estado
        if st is not None:
            if (resetar_slot or trab.descartar_cache) and not self._fechado:
                try:
                    self._resetar_estado_slot(st, salvar_em_ram=False)
                except Exception:
                    pass
            elif not self._fechado:
                try:
                    self._materializar_estado_b1_se_pendente(st, descartar=True)
                    self._liberar_plano_fork_pendente(st)
                    st.ckpt_pos_pendente = None
                    st.usar_ckpt_prompt_pendente = False
                    if limite_ckpts_validos is not None:
                        lim_val = max(0, int(limite_ckpts_validos))
                    else:
                        lim_val = len(st.tokens_em_cache)
                        lim_val = min(lim_val, max(0, int(st.draft_pos_sinc)))
                    invalidou = self._invalidar_ckpts_apos_pos(st, lim_val)
                    if len(st.ckpt_prompt_tokens) > lim_val:
                        self._sincronizar_evento_ckpt_prompt(st)
                        st.definir_ckpt_prompt_tokens(())
                        st.ckpt_prompt_estados = None
                        st.ckpt_prompt_h_alvo = None
                        st.ckpt_prompt_digest_midia = b""
                        st.ckpt_prompt_mrope_delta = 0
                        st.ckpt_prompt_pos_prefill_puro = 0
                        invalidou = True
                    st.draft_pos_sinc = min(int(st.draft_pos_sinc), lim_val)
                    st.pos_prefill_puro = min(int(st.pos_prefill_puro), lim_val)
                    if invalidou or limite_ckpts_validos is not None:
                        st.geracao += 1
                except Exception:
                    pass
            st.ultimo_acesso = time.monotonic()
            st.ocupado = False
            trab.estado = None
        trab.concluido = True
        trab.finalizado_saida = True
        trab.fila_saida.put({"tipo": "erro", "mensagem": mensagem})
        trab.fila_saida.put(None)

    def _finalizar_trabalho(self, trab: _TrabalhoQwen4) -> None:
        """Emite eventual cauda de texto, publica evento `fim` com métricas completas e libera o slot LRU.

        @param trab Trabalho finalizado (normalmente por EOS ou `max_tokens`).
        @return None
        @llmdoc Quando `trab.decod` expõe `finalizar_com_tokens()` e `trab.motivo_fim != "parada"`, emite o evento
                interno `{"tipo": "texto", ...}` também quando `resto == ""` e `toks_pend > 0`, garantindo
                `sum(ev["tokens"]) == len(trab.gerados)` nos eventos internos do motor (consumidores HTTP/SSE que
                filtram `delta == ""` contabilizam `usage` pelo evento `fim`, não por deltas vazios).
                Exceção intencional para `trab.motivo_fim == "parada"` quando `delta_final == ""` (sequência de parada
                casada no início do buffer em `_DecodificadorIncremental.adicionar_token`): `_consumir_tokens_trabalho`
                não emite evento `texto` vazio e `_finalizar_trabalho` omite `finalizar_com_tokens()` para nunca vazar
                texto da sequência de parada; nesse caso `sum(ev["tokens"])` exclui os tokens da própria sequência de
                parada, enquanto `fim["tokens_saida"] == len(trab.gerados)` permanece exato.
        """
        if trab.falha_numerica:
            if trab.estado is not None:
                self._cache_ram.descartar_prefixos(trab.estado.tokens_em_cache)
            self._falhar_trabalho(trab, f"RuntimeError: {FALHA_NUMERICA_DECODE}", resetar_slot=True)
            return
        trab._props_lookup_t8_cache = None
        st = trab.estado
        slot_id_fim = st.slot_id if st is not None else -1
        try:
            self._acumular_lookup_compartilhado_req(trab.buf_lookup_comp, trab.sobrep_lookup_comp, [], forcar_flush=True)
            if trab.decod is not None and trab.motivo_fim != "parada":
                if hasattr(trab.decod, "finalizar_com_tokens"):
                    resto, toks_pend = trab.decod.finalizar_com_tokens()
                else:
                    resto, toks_pend = trab.decod.finalizar(), 0
                if resto or toks_pend > 0:
                    trab.fila_saida.put({"tipo": "texto", "delta": resto, "tokens": int(toks_pend)})

            if st is not None and not self._fechado and trab.descartar_cache:
                self._resetar_estado_slot(st, salvar_em_ram=False)
            elif st is not None and not self._fechado:
                self._materializar_estado_b1_se_pendente(st)
                self._sincronizar_ple_ngram_slot(st)
                if bool(getattr(st, "dflash2_valido", False)) and int(getattr(st, "dflash2_taps_pend_n", 0)) > 0:
                    self._dflash2_flush_taps_pendentes_slot(st)

            if st is not None:
                self._garantir_gdn_comitado_slots([st.slot_id])
                st.ultimo_acesso = time.monotonic()
                st.ocupado = False
                trab.estado = None

            if not self._fechado:
                cuda_mod = getattr(self.torch, "cuda", None)
                if cuda_mod is not None and hasattr(cuda_mod, "synchronize"):
                    cuda_mod.synchronize()
            if getattr(self, "_em_curso_gpu", 0) > 0:
                self._em_curso_gpu = max(0, int(self._em_curso_gpu) - 1)
            cache_radix_fim = self._metricas_cache_radix()

            t_fim = time.monotonic()
            n_entrada = len(trab.prompt_ids)
            novos_prompt = n_entrada - trab.reaproveitados
            ttft_s = max(trab.t_primeiro - trab.t_inicio, 1e-6)
            decode_s = max(t_fim - trab.t_primeiro, 1e-6)
            duracao_s = max(t_fim - trab.t_inicio, 1e-6)
            decode_tok_s = (trab.tokens_mtp / decode_s) if trab.tokens_mtp > 0 else (len(trab.gerados) / ttft_s)
            prefill_tok_s = novos_prompt / ttft_s if novos_prompt > 0 else 0.0
            media_mtp = round(trab.tokens_mtp / trab.passos_mtp, 3) if trab.passos_mtp > 0 else 0.0
            lote_medio = round(trab.soma_lote_exec / trab.passos_mtp, 2) if trab.passos_mtp > 0 else 1.0

            if trab.passos_lookup_t8 > 0:
                self._log(
                    f"[engine-q4] req={trab.id_req} tok/s={decode_tok_s:.1f} aceitacao={media_mtp:.2f} "
                    f"lote_medio={lote_medio:.2f} (passos_lookup_t8={trab.passos_lookup_t8}, "
                    f"tokens_aceitos_lookup_t8={trab.tokens_aceitos_lookup_t8})"
                )

            trab.fila_saida.put(
                {
                    "tipo": "fim",
                    "motivo": trab.motivo_fim,
                    "tokens_entrada": n_entrada,
                    "tokens_saida": len(trab.gerados),
                    "tokens_saida_ids": list(trab.gerados),
                    "latch": {"armado": False},
                    "cache_radix": cache_radix_fim,
                    "metricas": {
                        "ttft_ms": round(ttft_s * 1000.0, 3),
                        "tok_s": round(decode_tok_s, 3),
                        "decode_tok_s": round(decode_tok_s, 3),
                        "prefill_tok_s": round(prefill_tok_s, 3),
                        "duracao_ms": round(duracao_s * 1000.0, 3),
                        "tempo_por_token_ms": round((decode_s * 1000.0) / trab.tokens_mtp, 3)
                        if trab.tokens_mtp > 0
                        else 0.0,
                        "mtp_aceitacao": media_mtp,
                        "mtp_tokens_por_passo": media_mtp,
                        "passos_mtp": trab.passos_mtp,
                        "passos_lookup_t8": trab.passos_lookup_t8,
                        "tokens_aceitos_lookup_t8": trab.tokens_aceitos_lookup_t8,
                        "lote_medio": lote_medio,
                        "slot": slot_id_fim,
                    },
                }
            )
        except Exception as exc:
            trab.fila_saida.put({"tipo": "erro", "mensagem": f"{type(exc).__name__}: {exc}"})
        finally:
            if st is not None and trab.estado is st:
                st.ultimo_acesso = time.monotonic()
                st.ocupado = False
                trab.estado = None
            trab.concluido = True
            trab.finalizado_saida = True
            trab.fila_saida.put(None)

    def _iniciar_prefill_trabalho(
        self, trab: _TrabalhoQwen4
    ) -> tuple[_PrefillEmCursoQwen4 | None, bool]:
        """Executa a fase de admissão (seleção de slot, restauração de cache/ckpt, visão) e prepara o prefill.

        @param trab Trabalho recém-retirado da fila pendente (executado sob `_trava_gpu`).
        @return Tupla `(prefill_em_curso, entrou_decode_imediato)`. Quando `prefill_em_curso` não é `None`,
                o chamador deve conduzir os chunks via `_executar_um_chunk_prefill_slot` e `_finalizar_prefill_slot`.
        @llmdoc Restaura `entrada_ram` (Tier 2), Fork H2H, multi-ckpt `16k` ou `ckpt_prompt` (Frente F) antes de
                emitir `inicio` e `fase=lendo 0.0`, preparando sempre o contexto `_PrefillEmCursoQwen4` para o
                caminho único preemptivo chunk-a-chunk.
        """
        trab.t_inicio = time.monotonic()
        n_entrada = len(trab.prompt_ids)
        cauda_lk = trab.prompt_ids[-(LOOKUP_MAX_NGRAM - 1) :] if LOOKUP_MAX_NGRAM > 1 else []
        trab.buf_lookup_comp = [int(tk) for tk in cauda_lk]
        trab.sobrep_lookup_comp = [len(trab.buf_lookup_comp)]

        estado: EstadoSlotQwen4 | None = None
        sucesso_handoff = False
        try:
            estado, reaproveitados, entrada_ram = self._selecionar_slot(
                trab.prompt_ids,
                trab.resetar_sempre,
                trab.digest_midia,
                mv_prompt=trab.mv_prompt,
                faixas_midias=getattr(trab, "faixas_midias", ()),
            )
            trab.estado = estado
            self._total_requisicoes += 1

            restaurou_ckpt_ou_ram = False
            if entrada_ram is not None:
                estado.usar_ckpt_prompt_pendente = False
                estado.ckpt_pos_pendente = None
                self._liberar_plano_fork_pendente(estado)
                if self._restaurar_slot_de_ram(estado, entrada_ram):
                    restaurou_ckpt_ou_ram = True
                else:
                    reaproveitados = 0
            elif getattr(estado, "fork_h2h_pendente", None) is not None:
                estado.usar_ckpt_prompt_pendente = False
                estado.ckpt_pos_pendente = None
                if self._executar_fork_h2h(estado):
                    restaurou_ckpt_ou_ram = True
                else:
                    reaproveitados = 0
            elif getattr(estado, "ckpt_pos_pendente", None) is not None and reaproveitados > 0:
                if self._restaurar_ckpt_multi_slot(estado, int(estado.ckpt_pos_pendente)):
                    restaurou_ckpt_ou_ram = True
                else:
                    self._resetar_estado_slot(estado, salvar_em_ram=False)
                    reaproveitados = 0
            elif estado.usar_ckpt_prompt_pendente and reaproveitados > 0:
                self._restaurar_ckpt_prompt_slot(estado)
                restaurou_ckpt_ou_ram = True
            elif reaproveitados == 0:
                self._resetar_estado_slot(estado, salvar_em_ram=True)

            trab.reaproveitados = reaproveitados
            if reaproveitados > 0:
                self._total_prefix_hits += 1
                self._total_tokens_reaproveitados = getattr(self, "_total_tokens_reaproveitados", 0) + reaproveitados

            trab.fila_saida.put(
                {
                    "tipo": "inicio",
                    "id": trab.id_req,
                    "tokens_entrada": n_entrada,
                    "tokens_reaproveitados": reaproveitados,
                    "cache_radix": self._metricas_cache_radix(),
                }
            )
            trab.fila_saida.put(
                {
                    "tipo": "fase",
                    "fase": "lendo",
                    "progresso": 0.0,
                    "consumidos": reaproveitados,
                    "base": reaproveitados,
                }
            )

            embeddings_mm = EmbeddingsPrompt.da_parte_nova(
                getattr(self, "_torre_visual", None),
                getattr(self, "_cfg_visao", None),
                self.pesos_gpu["model.embed_tokens.weight"],
                trab.prompt_ids,
                reaproveitados,
                trab.midias_imagens,
                trab.midias_videos,
            )

            cfg_mrope = getattr(self, "_cfg_visao", None)
            mrope_sec = cfg_mrope.mrope_section if cfg_mrope is not None else (11, 11, 10)
            mrope_inter = cfg_mrope.mrope_interleaved if cfg_mrope is not None else True

            ctx = self._preparar_prefill_slot(
                estado,
                trab.prompt_ids,
                reaproveitados,
                conversa_uid=trab.conversa_uid,
                inputs_embeds=embeddings_mm,
                posicoes_mrope_3d=trab.pos_mrope_3d,
                mrope_delta=trab.mrope_delta,
                mrope_section=mrope_sec,
                mrope_interleaved=mrope_inter,
                resetar_sempre=trab.resetar_sempre,
                digest_midia=trab.digest_midia,
                faixas_midias=getattr(trab, "faixas_midias", ()),
                trab=trab,
            )
            ctx.restaurou_ckpt_ou_ram = restaurou_ckpt_ou_ram
            sucesso_handoff = True
            return ctx, False
        except Exception as exc:
            self._falhar_trabalho(trab, f"{type(exc).__name__}: {exc}", resetar_slot=True)
            return None, False
        finally:
            if not sucesso_handoff and estado is not None and trab.estado is estado and estado.ocupado:
                self._liberar_plano_fork_pendente(estado)
                estado.ckpt_pos_pendente = None
                estado.ultimo_acesso = time.monotonic()
                estado.ocupado = False
                trab.estado = None

    def _concluir_admissao_trabalho(
        self,
        trab: _TrabalhoQwen4,
        estado: EstadoSlotQwen4,
        reaproveitados: int,
        res_pre: dict[str, Any],
    ) -> bool:
        """Conclui a admissão pós-prefill: amostra 1º token, prepara drafts iniciais e decide ingresso em `ativos`.

        @param trab Trabalho cujo prefill acaba de finalizar.
        @param estado Slot ocupado por `trab`.
        @param reaproveitados Quantidade de tokens reaproveitados do prefix cache.
        @param res_pre Saída de `_finalizar_prefill_slot` ou `_executar_prefill_slot`.
        @return `True` se `trab` deve ingressar em `ativos` para decode; `False` se já concluiu no 1º token.
        @llmdoc Consulta `_consultar_lookup` também em `temperatura > 0.0` (verificado por Leviathan `δ = 0`),
                preservando A13 (agendamento de regravação de `n_entrada - 1` no draft KV quando o token amostrado
                diverge do greedy). Emite `fase=lendo 1.0` e `fase=gerando`.
        """
        n_entrada = len(trab.prompt_ids)
        estado.digest_midia = trab.digest_midia
        estado.mrope_delta = trab.mrope_delta
        if not res_pre.get("_sincronizado_gpu", False):
            cuda_mod = getattr(self.torch, "cuda", None)
            if cuda_mod is not None and hasattr(cuda_mod, "synchronize"):
                cuda_mod.synchronize()

        greedy_tok_pre = int(res_pre["greedy_token"])
        controle = getattr(trab, "controle", None) if trab.max_tokens > 0 else None
        if controle is not None:
            tok_atual = controle.escolher(
                res_pre["logits_ultimo"][0],
                temperatura=trab.temperatura,
                top_p=trab.top_p,
                top_k=trab.top_k,
                min_p=trab.min_p,
                presence_penalty=trab.presence_penalty,
            )
        else:
            tok_atual = (
                greedy_tok_pre
                if trab.temperatura <= 0.0
                else self._amostrar_logits(
                    res_pre["logits_ultimo"][0],
                    trab.temperatura,
                    trab.top_p,
                    top_k=int(getattr(trab, "top_k", 0)),
                    min_p=float(getattr(trab, "min_p", 0.0)),
                )
            )
        trab.tok_atual = tok_atual
        trab.pos_atual = n_entrada
        self._inicializar_presenca_slot_gpu(
            estado.slot_id,
            tok_atual,
            presence_penalty=float(getattr(trab, "presence_penalty", 0.0)),
        )
        trab.x_d_raiz = res_pre.get("x_d_ultimo")
        trab.mixed_d1_raiz = res_pre.get("mixed_d_ultimo")
        drafts_base = [int(d) for d in (res_pre.get("draft_tokens") or [])]
        drafts_lk = self._consultar_lookup(estado, tok_atual)
        if tok_atual != greedy_tok_pre:
            # A13: o prefill gravou a última posição do KV do draft com `greedy_tok_pre`; quando a amostragem ou o
            # controle de saída escolhe outro token, descarta os drafts MTP condicionados ao greedy e agenda a regravação de `n_entrada-1`.
            # Drafts de Lookup (se houver hit) permanecem válidos via verificação Leviathan `δ = 0`.
            trab.drafts = drafts_lk if drafts_lk is not None else []
            if estado.h_alvo_ultimo is not None and n_entrada > 0:
                estado.draft_pos_sinc = n_entrada - 1
                estado.draft_pendente_x = [estado.h_alvo_ultimo.detach().clone()]
                estado.draft_pendente_ids = [int(tok_atual)]
                trab.x_d_raiz = None
                trab.mixed_d1_raiz = None
        else:
            trab.drafts = drafts_lk if drafts_lk is not None else drafts_base

        trab.fila_saida.put(
            {
                "tipo": "fase",
                "fase": "lendo",
                "progresso": 1.0,
                "consumidos": n_entrada,
                "base": reaproveitados,
            }
        )
        trab.t_primeiro = time.monotonic()
        trab.fila_saida.put({"tipo": "fase", "fase": "gerando"})
        trab.decod = _DecodificadorIncremental(self.tokenizador, trab.parar)

        if trab.max_tokens <= 0:
            trab.motivo_fim = "max_tokens"
            trab.concluido = True
            self._finalizar_trabalho(trab)
            return False

        if controle is not None:
            self._publicar_logprobs(trab)
        if self._consumir_tokens_trabalho(trab, [tok_atual]):
            self._finalizar_trabalho(trab)
            return False

        trab.tokens_observados = len(trab.gerados)  # o primeiro token saiu de `escolher`
        return True

    def _abortar_prefill_em_curso(
        self,
        ctx: _PrefillEmCursoQwen4,
        *,
        encerrar_trabalho: bool = True,
    ) -> None:
        """Cancela ou adia limpo um prefill em andamento entre chunks, preservando hit de prefixo válido ou resetando o slot.

        @param ctx Contexto `_PrefillEmCursoQwen4` cujo trabalho foi cancelado ou adiado.
        @param encerrar_trabalho Quando `True` (padrão, cancelamento), marca `trab.concluido = True` e encerra
                                 `fila_saida` com `None`; quando `False` (adiamento anti-HoL A1), devolve o slot
                                 mantendo `trab` aberto para voltar à fila.
        @return None
        @llmdoc Se o prefill partiu de um hit direto em `tokens_em_cache` (`ctx.inicio_pos > 0`,
                `not ctx.restaurou_ckpt_ou_ram`, `not ctx.ckpt_salvo` e `len(st.tokens_em_cache) == ctx.inicio_pos`),
                como os estados GDN/PLE do slot só são sobrescritos em `_finalizar_prefill_slot`, preserva integralmente
                `tokens_em_cache`, `h_alvo_ultimo` e as páginas `[:n_pags_reap]` devolvendo apenas páginas excedentes (A7).
                Nos demais casos (`inicio_pos == 0`, restauração Tier2/`ckpt_prompt` ou `ckpt_salvo=True`), reseta o slot
                com `salvar_em_ram=False`. Sempre libera `ocupado = False`.
        """
        ctx.partes_x_final.clear()
        ctx.inputs_embeds = None
        ctx.pos_mrope_t = None
        ctx.dflash2_taps_prefill = None
        st = ctx.estado
        trab = ctx.trab
        try:
            if st is not None and not self._fechado:
                pode_preservar_prefixo = (
                    ctx.inicio_pos > 0
                    and not ctx.restaurou_ckpt_ou_ram
                    and not ctx.ckpt_salvo
                    and len(st.tokens_em_cache) == ctx.inicio_pos
                )
                if pode_preservar_prefixo:
                    n_pags_reap = (ctx.inicio_pos + PAGINA_QSA - 1) // PAGINA_QSA
                    aloc = self._alocador_qsa
                    if hasattr(aloc, "truncar_paginas_slot"):
                        aloc.truncar_paginas_slot(st, n_pags_reap)
                    elif len(st.paginas) > n_pags_reap:
                        del st.paginas[n_pags_reap:]
                        st.paginas_gpu = None
                    # Descarta eventuais multi-checkpoints capturados após `ctx.inicio_pos` (suas páginas foram truncadas).
                    self._invalidar_ckpts_apos_pos(st, ctx.inicio_pos)
                    self._invalidar_cache_paginas_hg()
                else:
                    self._resetar_estado_slot(st, salvar_em_ram=False)
        except Exception as exc_ab:
            self._log(
                f"[engine-q4] Warning while aborting in-flight prefill req={trab.id_req if trab else '?'}: "
                f"{type(exc_ab).__name__}: {exc_ab}"
            )
        finally:
            if st is not None:
                self._liberar_plano_fork_pendente(st)
                st.ckpt_pos_pendente = None
                st.ultimo_acesso = time.monotonic()
                st.ocupado = False
            if trab is not None:
                trab.estado = None
                if encerrar_trabalho:
                    trab.concluido = True
                    trab.fila_saida.put(None)

    def _sincronizar_gpu_defensivo(self) -> None:
        """Executa `torch.cuda.synchronize()` defensivamente quando disponível.

        @return None
        @llmdoc Usado nas blindagens de overlap Host-GPU após `replay()` para garantir GPU ociosa antes de limpar voo/resetar slots.
        """
        t_mod = self.torch
        cuda_mod = getattr(t_mod, "cuda", None)
        if cuda_mod is not None and hasattr(cuda_mod, "synchronize"):
            try:
                cuda_mod.synchronize()
            except Exception:
                pass

    def _tem_pendencia_escalonador(self, n_ativos: int | None = None) -> bool:
        """Indica se há requisição admissível pendente, encerramento ou devolução que bloqueia launch-ahead.

        @param n_ativos Quantidade atual de trabalhos ativos em decode (`len(ativos)`). Quando informado e todas as
                        vagas de decode estão ocupadas (`n_ativos >= min(self.vagas, MAX_B_LOTE_QWEN4)`), backlog em
                        `_fila_trabalhos`/`_fila_pendentes` não bloqueia overlap porque nenhuma admissão é possível.
        @return `True` se o launch-ahead deve ser suprimido para dar prioridade ao escalonador.
        @llmdoc Checa `_encerrando`, `_fechado` e `_devolver_pendentes` sempre; só checa `_fila_trabalhos` e
                `_fila_pendentes` quando há vaga livre (`tem_vaga_livre = n_ativos < min(self.vagas, MAX_B_LOTE_QWEN4)`).
        """
        if (
            getattr(self, "_encerrando", False)
            or getattr(self, "_fechado", False)
        ):
            return True
        if n_ativos is None:
            tem_vaga_livre = True
        else:
            vagas_raw = getattr(self, "vagas", None)
            if vagas_raw is None:
                tem_vaga_livre = True
            else:
                cap_ativos = min(int(vagas_raw), MAX_B_LOTE_QWEN4)
                tem_vaga_livre = int(n_ativos) < cap_ativos
        if not tem_vaga_livre:
            return False
        return bool(
            getattr(self, "_fila_trabalhos", None)
            or getattr(self, "_fila_pendentes", None)
        )

    def _eh_erro_prep_overlap_recuperavel(self, exc: Exception) -> bool:
        """Classifica por lista de inclusão se uma exceção pré-replay do overlap Host-GPU é recuperável (M3).

        @param exc Exceção capturada antes de `grafo_next.replay()`.
        @return `True` apenas para falhas recuperáveis conhecidas de preparação pré-replay (`MemoryError`,
                `TimeoutError`, `BufferError` ou `RuntimeError` de esgotamento de pool/páginas sem erro HIP/CUDA);
                `False` para qualquer outro erro (incluindo `IndexError`, `ValueError`, `ZeroDivisionError`,
                `OverflowError`, `AssertionError`, `AttributeError`, `NameError`, `TypeError`, `KeyError` e
                erros de dispositivo CUDA/HIP), que devem propagar.
        """
        t_mod = self.torch
        acc_err = getattr(t_mod, "AcceleratorError", None)
        if isinstance(acc_err, type) and issubclass(acc_err, BaseException) and isinstance(exc, acc_err):
            return False
        if isinstance(exc, (MemoryError, TimeoutError, BufferError)):
            return True
        if isinstance(exc, RuntimeError):
            msg_low = str(exc).lower()
            if re.search(r"\b(hip|cuda|device)\b", msg_low):
                return False
            if any(chave in msg_low for chave in ("pool", "página", "pagina", "esgotad", "page", "exhausted")):
                return True
        return False

    def _registrar_falha_prep_overlap(self, modo: str, exc: Exception) -> int:
        """Incrementa `_falhas_prep_overlap_{modo}` e registra aviso rate-limited em `sys.stderr` (M3).

        @param modo Identificador do caminho (`"b1"` ou `"lote"`).
        @param exc Exceção recuperável que desarmou o launch-ahead antes de `replay()`.
        @return Contagem acumulada de falhas recuperáveis pré-replay no caminho informado.
        @llmdoc Rate-limit explícito: loga as primeiras 5 ocorrências e depois a cada 100 ocorrências.
        """
        attr = f"_falhas_prep_overlap_{modo}"
        cont = int(getattr(self, attr, 0)) + 1
        setattr(self, attr, cont)
        if cont <= 5 or (cont % 100 == 0):
            print(
                f"[Qwen4] Warning: recoverable failure in pre-replay overlap preparation ({modo}, "
                f"occurrence #{cont}): {type(exc).__name__}: {exc}; disarming launch-ahead for this step.",
                file=sys.stderr,
            )
        return cont

    def _erro_decode_nao_finito(self, estado: EstadoSlotQwen4) -> RuntimeError:
        """Tira do cache de RAM todo prefixo do pedido que falhou e devolve o erro a levantar.

        @param estado Vaga do pedido.
        @return `RuntimeError` com a mensagem da falha numérica do decode.
        """
        self._cache_ram.descartar_prefixos(estado.tokens_em_cache)
        return RuntimeError(FALHA_NUMERICA_DECODE)

    def _enfileirar_d2h_megagrafo_b1(self) -> None:
        """Enfileira D2H assíncrono de 32 B (`_buf_saida_megagrafo_b1_gpu -> _pin_saida_megagrafo_b1`) na stream ativa.

        @return None
        """
        self._pin_pacote_mg_b1.copy_(self._buf_pacote_mg_b1_gpu, non_blocking=True)

    def _enfileirar_d2h_megagrafo_lote(self, B_bkt: int) -> None:
        """Enfileira D2H assíncrono (`<= 256 B`) do Mega-Grafo lote imediatamente após `replay()`.

        @param B_bkt Tamanho do bucket (`2`, `4` ou `8`).
        @return None
        """
        self._views_saida_mg_lote_pin[B_bkt].copy_(self._views_saida_mg_lote_gpu[B_bkt], non_blocking=True)

    def _aguardar_d2h_megagrafo(self, *, eh_lote: bool) -> None:
        """Aguarda a conclusão do D2H assíncrono já enfileirado via `current_stream().synchronize()` (sem travar Tier-2).

        @param eh_lote `True` para Mega-Grafo lote (`B=2..8`); `False` para `B=1`.
        @return None
        """
        buf_gpu = self._buf_saida_megagrafo_lote_gpu if eh_lote else self._buf_saida_megagrafo_b1_gpu
        if not getattr(buf_gpu, "is_cuda", False):
            return
        cuda_mod = getattr(self.torch, "cuda", None)
        if cuda_mod is None:
            return
        fn_cur = getattr(cuda_mod, "current_stream", None)
        if callable(fn_cur):
            st_cur = fn_cur()
            if hasattr(st_cur, "synchronize"):
                st_cur.synchronize()
                return
        if hasattr(cuda_mod, "synchronize"):
            cuda_mod.synchronize()

    def _consumir_pacote_mg_b1_e_overlap(
        self,
        trab: _TrabalhoQwen4,
        estado: EstadoSlotQwen4,
        entrada_ids: list[int],
        props: list[int] | tuple[int, ...],
        pos_atual: int,
        eh_longo_mg: bool,
        *,
        permitir_overlap: bool,
        ignorar_cancelado: bool = False,
        d2h_ja_enfileirado: bool = False,
        eh_temp: bool = False,
    ) -> None:
        """Lê e valida fail-loud o pacote D2H `B=1` (`[8]` int32), atualiza estado e aplica overlap Host-GPU.

        @param trab Trabalho ativo único (`B = 1`).
        @param estado Slot ativo vinculado a `trab`.
        @param entrada_ids Lista `[tok_atual, d1, d2, d3]` enviada no passo N.
        @param props Drafts `[d1, d2, d3]` usados no passo N para validação fail-loud.
        @param pos_atual Posição lógica inicial do passo N.
        @param eh_longo_mg Regime QSA (`False` denso / `True` esparso) do passo N.
        @param permitir_overlap Se `True`, dispara `replay()` do passo N+1
                                antes de `decode` + `fila_saida.put` + ingestão de Lookup compartilhado.
        @param ignorar_cancelado Se `True` e `trab.cancelado.is_set()`, sincroniza estado GPU/cache sem emitir texto.
        @return None
        @throws RuntimeError Se o pacote D2H violar qualquer invariante fail-loud.
        """
        s = estado.slot_id
        try:
            if d2h_ja_enfileirado:
                self._aguardar_d2h_megagrafo(eh_lote=False)
            else:
                self._pin_pacote_mg_b1.copy_(self._buf_pacote_mg_b1_gpu)
            pacote = self._pin_saida_megagrafo_b1_np.tolist()
            if self._pin_vaga_invalida_b1_np[0] or (eh_temp and int(pacote[4]) == 0):
                raise self._erro_decode_nao_finito(estado)
            ac_raw = int(pacote[4])
            if not (1 <= ac_raw <= T_PASSO_MTP):
                raise RuntimeError(
                    f"Mega-Graph B=1 returned invalid aceitos={ac_raw} (expected 1..{T_PASSO_MTP})"
                )
            aceitos = ac_raw
            novos_toks = [int(pacote[k]) for k in range(aceitos)]
            prox_drafts_mtp = [int(pacote[5]), int(pacote[6]), int(pacote[7])]
            for tk in novos_toks:
                if not (0 <= tk < VOCAB_QWEN4):
                    raise RuntimeError(
                        f"Mega-Graph B=1 returned an emitted token outside the vocabulary: {tk} (vocab={VOCAB_QWEN4})"
                    )
            for dk in prox_drafts_mtp:
                if not (0 <= dk < VOCAB_QWEN4):
                    raise RuntimeError(
                        f"Mega-Graph B=1 returned a draft outside the vocabulary: {dk} (vocab={VOCAB_QWEN4})"
                    )
            for k in range(aceitos - 1):
                if novos_toks[k] != int(props[k]):
                    raise RuntimeError(
                        f"Mega-Graph B=1 inconsistent: toks[{k}]={novos_toks[k]} != draft[{k}]={int(props[k])} (aceitos={aceitos})"
                    )
            if aceitos < T_PASSO_MTP and novos_toks[aceitos - 1] == int(props[aceitos - 1]):
                raise RuntimeError(
                    f"Mega-Graph B=1 inconsistent: invalid rejection with toks[{aceitos - 1}]={novos_toks[aceitos - 1]} "
                    f"== draft[{aceitos - 1}]={int(props[aceitos - 1])} (aceitos={aceitos} < {T_PASSO_MTP})"
                )
        except Exception:
            estado.h_alvo_ultimo = None
            estado.draft_pendente_x.clear()
            estado.draft_pendente_ids.clear()
            self._estado_megagrafo_b1_pendente = None
            raise

        comprometidos = entrada_ids[:aceitos]
        pos_next = pos_atual + aceitos
        pausar_overlap_df = self._registrar_taps_mtp3_estados((estado,), 1, T_PASSO_MTP, (aceitos,), (pos_atual,))

        usar_overlap = bool(permitir_overlap
            and not pausar_overlap_df)
        if not usar_overlap:
            views_h = self._views_h_alvo_por_slot
            views_x = self._views_x_d_raiz_por_slot
            views_m = self._views_mixed_d1_por_slot
            estado.estender_tokens_em_cache(comprometidos)
            estado.h_alvo_ultimo = views_h[s]
            estado.draft_pos_sinc = pos_next
            self._estado_megagrafo_b1_pendente = (estado, aceitos)
            trab.x_d_raiz = views_x[s]
            trab.mixed_d1_raiz = views_m[s]
            self._lookup_adicionar(estado, comprometidos)
            trab.pos_atual = pos_next
            if eh_temp:
                self._passos_megagrafo_b1_temp = int(getattr(self, "_passos_megagrafo_b1_temp", 0)) + 1
            self._total_passos_mtp += 1
            self._total_tokens_aceitos_mtp += aceitos
            self._passos_por_bucket[1] = self._passos_por_bucket.get(1, 0) + 1
            trab.passos_mtp += 1
            trab.tokens_mtp += aceitos
            trab.soma_lote_exec += 1
            # Blindagem 3: preserva 100% a ordem anterior de Lookup compartilhado antes de consultar/emitir.
            self._acumular_lookup_compartilhado_req(trab.buf_lookup_comp, trab.sobrep_lookup_comp, comprometidos)
            if ignorar_cancelado and trab.cancelado.is_set():
                return
            if not self._consumir_tokens_trabalho(trab, novos_toks):
                prox_tok = int(novos_toks[-1])
                trab.tok_atual = prox_tok
                drafts_lk = self._consultar_lookup(estado, prox_tok)
                if drafts_lk is not None:
                    trab.drafts = drafts_lk
                elif pos_next + T_PASSO_MTP <= self.contexto_max:
                    trab.drafts = prox_drafts_mtp
                else:
                    trab.drafts = []
            return

        # Caminho Overlap Host-GPU `B=1`: mínimo absoluto antes de `grafo_next.replay()` — unifica a consulta Lookup
        # `k=3` + `T=8` em 1 única passagem (cortando 50% das consultas com GPU ociosa) e empurra visões de slot,
        # `estender_tokens_em_cache`, métricas e emissão para pós-`replay()`.
        prox_tok = int(novos_toks[-1])
        restantes_next = trab.max_tokens - (len(trab.gerados) + aceitos)
        eos_ids = getattr(self, "eos_ids", ())
        sem_eos = not (trab.parar_em_eos and any(tk in eos_ids for tk in novos_toks))
        eh_longo_min_next = (pos_next + 1) > LIMIAR_QSA_FLASH_CAUSAL
        eh_longo_max_next = (pos_next + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1)) > LIMIAR_QSA_FLASH_CAUSAL
        tokens_res_next = pos_next + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1)
        precisa_pag_b1 = (len(estado.paginas) << 4) < tokens_res_next
        precisa_cow_b1 = self._precisa_isolar_cow_faixa(estado, pos_next, tokens_res_next)
        pp_next_b1 = float(getattr(trab, "presence_penalty", 0.0))
        eh_temp_next = bool((trab.temperatura > 0.0 and trab.top_p > 0.0) or pp_next_b1 != 0.0)
        if eh_temp_next:
            grafo_next = (
                getattr(self, "_grafos_megagrafo_b1_temp", {}).get(eh_longo_min_next)
            )
        else:
            grafo_next = getattr(self, "_grafos_megagrafo_b1", {}).get(eh_longo_min_next)
        ctx_max = self.contexto_max

        pode_launch_ahead_base = bool(not self._tem_pendencia_escalonador(n_ativos=1)
            and not trab.cancelado.is_set()
            and not trab.concluido
            and not trab.parar
            and sem_eos
            and trab.max_tokens > 0
            and restantes_next > 0
            and not estado.draft_pendente_x
            and tokens_res_next <= ctx_max
            and getattr(self, "_slot_ptrs_b1_atual", None) == s
            and self._mrope_delta_b1_gpu_val == int(estado.mrope_delta)
            and eh_longo_min_next == eh_longo_max_next
            and grafo_next is not None)
        precisa_checar_t8 = bool(pode_launch_ahead_base
            and (pos_next + T_PASSO_LOOKUP_T8) <= ctx_max
            and restantes_next >= LOOKUP_MIN_PROPS_T8)

        lk_comp = getattr(self, "_lookup_compartilhado", None)
        tem_lk_slot = bool(estado.lookup_handle)
        cache_estendido_pre = False
        lookup_adicionado_pre = False
        props_t8: list[int] | None = None
        if tem_lk_slot or lk_comp is not None:
            if tem_lk_slot:
                self._lookup_adicionar(estado, comprometidos)
                lookup_adicionado_pre = True
            drafts_lk, props_t8 = self._consultar_lookup_unificado_b1(
                estado,
                prox_tok,
                comprometidos,
                incluir_t8=precisa_checar_t8,
            )
        else:
            drafts_lk = None

        if drafts_lk is not None:
            prox_drafts = drafts_lk
        elif pos_next + T_PASSO_MTP <= ctx_max:
            prox_drafts = prox_drafts_mtp
        else:
            prox_drafts = []

        pode_launch_ahead = pode_launch_ahead_base and len(prox_drafts) == PASSOS_DRAFT_MTP
        trab._props_lookup_t8_cache = None
        if pode_launch_ahead and props_t8 is not None and len(props_t8) >= LOOKUP_MIN_PROPS_T8:
            pode_launch_ahead = False
            trab._props_lookup_t8_cache = (pos_next, int(prox_tok), props_t8)

        if pode_launch_ahead:
            pags_min_b1 = (min(tokens_res_next, ctx_max) + PAGINA_QSA - 1) // PAGINA_QSA
            if pags_min_b1 > int(getattr(estado, "paginas_min_uso", 0)):
                estado.paginas_min_uso = pags_min_b1
        if pode_launch_ahead and (precisa_pag_b1 or precisa_cow_b1):
            try:
                if precisa_cow_b1:
                    self._isolar_paginas_escrita_cow(estado, pos_next, tokens_res_next)
                if precisa_pag_b1:
                    self._garantir_paginas_decode(estado, tokens_res_next)
            except RuntimeError:
                pode_launch_ahead = False

        voo_lancado = False
        tentou_replay = False
        if pode_launch_ahead:
            ent_next = [prox_tok, int(prox_drafts[0]), int(prox_drafts[1]), int(prox_drafts[2])]
            if cache_estendido_pre:
                cache_toks = estado.tokens_em_cache
                tok_m2 = cache_toks[-2] if len(cache_toks) >= 2 else EOS_PLE
                tok_m1 = cache_toks[-1] if len(cache_toks) >= 1 else EOS_PLE
            elif aceitos >= 2:
                tok_m2 = int(comprometidos[aceitos - 2])
                tok_m1 = int(comprometidos[aceitos - 1])
            else:
                cache_toks = estado.tokens_em_cache
                tok_m2 = int(cache_toks[-1]) if cache_toks else EOS_PLE
                tok_m1 = int(comprometidos[0])
            try:
                if self._pagina_b1_dessincronizada(estado):
                    self._sincronizar_buf_paginas_slot(estado)
                pos_ds_ok = self._enviar_inputs_target_b1(
                    pos_atual=pos_next,
                    mrope_delta=int(estado.mrope_delta),
                    tok_m2=tok_m2,
                    tok_m1=tok_m1,
                    entrada_ids=ent_next,
                    preparar_draft_sync_pos=True,
                )
                if pos_ds_ok:
                    if eh_temp_next:
                        self._pin_params_amostragem_b1_u32_np[:] = _empacotar_params_amostragem_req(
                            trab.temperatura,
                            trab.top_p,
                            int(getattr(trab, "top_k", 0)),
                            float(getattr(trab, "min_p", 0.0)),
                            usar_spec=True,
                            contexto_max=self.contexto_max,
                        )
                        self._buf_params_amostragem_b1_gpu.copy_(
                            self._pin_params_amostragem_b1, non_blocking=True
                        )
                        self._pin_pp_b1_np[0] = pp_next_b1
                        self._buf_pp_b1_gpu.copy_(self._pin_pp_b1, non_blocking=True)
                    tentou_replay = True
                    self._estado_megagrafo_b1_pendente = None
                    grafo_next.replay()
                    self._enfileirar_d2h_megagrafo_b1()
                    self._voo_megagrafo_b1 = {
                        "trab": trab,
                        "estado": estado,
                        "slot_id": s,
                        "eh_longo_mg": eh_longo_min_next,
                        "entrada_ids": ent_next,
                        "props": (int(prox_drafts[0]), int(prox_drafts[1]), int(prox_drafts[2])),
                        "pos_atual": pos_next,
                        "d2h_enfileirado": True,
                        "eh_temp": eh_temp_next,
                    }
                    self._passos_overlap_host_b1 = int(getattr(self, "_passos_overlap_host_b1", 0)) + 1
                    voo_lancado = True
            except Exception as exc:
                if not tentou_replay and self._eh_erro_prep_overlap_recuperavel(exc):
                    self._voo_megagrafo_b1 = None
                    self._registrar_falha_prep_overlap("b1", exc)
                    voo_lancado = False
                else:
                    if tentou_replay:
                        self._sincronizar_gpu_defensivo()
                    self._voo_megagrafo_b1 = None
                    self._estado_megagrafo_b1_pendente = None
                    if not cache_estendido_pre:
                        estado.estender_tokens_em_cache(comprometidos)
                        cache_estendido_pre = True
                    if not lookup_adicionado_pre:
                        try:
                            self._lookup_adicionar(estado, comprometidos)
                            lookup_adicionado_pre = True
                        except Exception:
                            pass
                    estado.h_alvo_ultimo = None
                    estado.draft_pos_sinc = pos_next
                    estado.draft_pendente_x.clear()
                    estado.draft_pendente_ids.clear()
                    trab.x_d_raiz = None
                    trab.mixed_d1_raiz = None
                    trab.pos_atual = pos_next
                    if eh_temp:
                        self._passos_megagrafo_b1_temp = int(getattr(self, "_passos_megagrafo_b1_temp", 0)) + 1
                    self._total_passos_mtp += 1
                    self._total_tokens_aceitos_mtp += aceitos
                    self._passos_por_bucket[1] = self._passos_por_bucket.get(1, 0) + 1
                    trab.passos_mtp += 1
                    trab.tokens_mtp += aceitos
                    trab.soma_lote_exec += 1
                    # Blindagem 2: emite os tokens já validados do passo N antes de propagar (0 perda, 0 duplicação).
                    try:
                        self._acumular_lookup_compartilhado_req(
                            trab.buf_lookup_comp, trab.sobrep_lookup_comp, comprometidos
                        )
                    except Exception:
                        pass
                    try:
                        if not (ignorar_cancelado and trab.cancelado.is_set()):
                            self._consumir_tokens_trabalho(trab, novos_toks)
                    except Exception:
                        pass
                    raise

        try:
            if not cache_estendido_pre:
                estado.estender_tokens_em_cache(comprometidos)
            if not lookup_adicionado_pre:
                self._lookup_adicionar(estado, comprometidos)
            views_h = self._views_h_alvo_por_slot
            views_x = self._views_x_d_raiz_por_slot
            views_m = self._views_mixed_d1_por_slot
            estado.h_alvo_ultimo = views_h[s]
            estado.draft_pos_sinc = pos_next
            self._estado_megagrafo_b1_pendente = None if voo_lancado else (estado, aceitos)
            trab.x_d_raiz = views_x[s]
            trab.mixed_d1_raiz = views_m[s]
            trab.pos_atual = pos_next
            if eh_temp:
                self._passos_megagrafo_b1_temp = int(getattr(self, "_passos_megagrafo_b1_temp", 0)) + 1
            self._total_passos_mtp += 1
            self._total_tokens_aceitos_mtp += aceitos
            self._passos_por_bucket[1] = self._passos_por_bucket.get(1, 0) + 1
            trab.passos_mtp += 1
            trab.tokens_mtp += aceitos
            trab.soma_lote_exec += 1
            if not (ignorar_cancelado and trab.cancelado.is_set()):
                terminou = self._consumir_tokens_trabalho(trab, novos_toks)
                if terminou:
                    trab._props_lookup_t8_cache = None
                else:
                    trab.tok_atual = prox_tok
                    trab.drafts = prox_drafts
            self._acumular_lookup_compartilhado_req(
                trab.buf_lookup_comp, trab.sobrep_lookup_comp, comprometidos
            )
        except Exception:
            if voo_lancado:
                self._sincronizar_gpu_defensivo()
                self._voo_megagrafo_b1 = None
                self._estado_megagrafo_b1_pendente = None
                estado.h_alvo_ultimo = None
                estado.draft_pendente_x.clear()
                estado.draft_pendente_ids.clear()
                trab.x_d_raiz = None
                trab.mixed_d1_raiz = None
            raise

    def _consumir_pacote_mg_lote_e_overlap(
        self,
        ativos: list[_TrabalhoQwen4],
        B_bkt: int,
        eh_longo_mg: bool,
        slot_ids_bkt: list[int] | tuple[int, ...],
        entradas_por_req: list[list[int]],
        props_por_req: list[list[int] | tuple[int, ...]],
        *,
        permitir_overlap: bool,
        ignorar_cancelados: bool = False,
        d2h_ja_enfileirado: bool = False,
        eh_temp: bool = False,
        usar_spec_por_req: list[bool] | tuple[bool, ...] | None = None,
    ) -> None:
        """Lê e valida fail-loud o pacote D2H `[B, 8]` `int32` do Mega-Grafo lote, atualiza estado e aplica overlap Host-GPU.

        @param ativos Lista dos `2..8` trabalhos ativos do passo N.
        @param B_bkt Tamanho do bucket (`2`, `4` ou `8`).
        @param eh_longo_mg Regime QSA (`False` denso / `True` esparso) do passo N.
        @param slot_ids_bkt Slots do bucket (ativos + padding) usados no passo N.
        @param entradas_por_req Listas `[tok_atual, d1, d2, d3]` enviadas no passo N.
        @param props_por_req Drafts `[d1, d2, d3]` usados no passo N para validação fail-loud.
        @param permitir_overlap Se `True`, dispara `replay()` do passo N+1
                                antes de emitir eventos (`decode` + `fila_saida.put`) + Lookup compartilhado.
        @param ignorar_cancelados Se `True`, não emite texto para trabalhos já marcados com `cancelado.is_set()`,
                                  mantendo o estado GPU/cache 100% sincronizado com o passo executado.
        @return None
        @throws RuntimeError Se qualquer faixa violar a validação fail-loud.
        """
        n_ativos = len(ativos)
        T = T_PASSO_MTP
        try:
            if d2h_ja_enfileirado:
                self._aguardar_d2h_megagrafo(eh_lote=True)
            else:
                self._views_saida_mg_lote_pin[B_bkt].copy_(self._views_saida_mg_lote_gpu[B_bkt])
            pacotes = self._pin_saida_megagrafo_lote_np[:B_bkt].tolist()
            vagas_invalidas = self._pin_vagas_invalidas_lote_np.tolist()

            aceitos_mg: list[int] = []
            novos_mg: list[list[int]] = []
            drafts_mg: list[list[int]] = []
            for r_idx in range(n_ativos):
                pac_r = pacotes[r_idx]
                ac_r = int(pac_r[0])
                if vagas_invalidas[r_idx] or (eh_temp and ac_r == 0):
                    # A vaga termina este passo sem publicar nada e sai com erro em `_finalizar_trabalho`.
                    ativos[r_idx].falha_numerica = ativos[r_idx].concluido = True
                    aceitos_mg.append(1)
                    novos_mg.append([0])
                    drafts_mg.append([0] * PASSOS_DRAFT_MTP)
                    continue
                if not (1 <= ac_r <= T):
                    raise RuntimeError(
                        f"Mega-Graph batch B={B_bkt} returned invalid aceitos={ac_r} "
                        f"in lane {r_idx} (expected 1..{T})"
                    )
                toks_r = [int(pac_r[1 + k]) for k in range(ac_r)]
                dr_r = [int(pac_r[5]), int(pac_r[6]), int(pac_r[7])]
                for tk in toks_r:
                    if not (0 <= tk < VOCAB_QWEN4):
                        raise RuntimeError(
                            f"Mega-Graph batch B={B_bkt} returned an emitted token outside the vocabulary: "
                            f"{tk} (lane {r_idx}, vocab={VOCAB_QWEN4})"
                        )
                for dk in dr_r:
                    if not (0 <= dk < VOCAB_QWEN4):
                        raise RuntimeError(
                            f"Mega-Graph batch B={B_bkt} returned a draft outside the vocabulary: "
                            f"{dk} (lane {r_idx}, vocab={VOCAB_QWEN4})"
                        )
                props_r = props_por_req[r_idx]
                spec_r = True if usar_spec_por_req is None else bool(usar_spec_por_req[r_idx])
                if not spec_r:
                    if ac_r != 1:
                        raise RuntimeError(
                            f"Mega-Graph batch B={B_bkt} inconsistent in lane {r_idx}: "
                            f"usar_spec=False returned aceitos={ac_r} (expected 1)"
                        )
                else:
                    for k in range(ac_r - 1):
                        if toks_r[k] != int(props_r[k]):
                            raise RuntimeError(
                                f"Mega-Graph batch B={B_bkt} inconsistent in lane {r_idx}: "
                                f"toks[{k}]={toks_r[k]} != draft[{k}]={int(props_r[k])} (aceitos={ac_r})"
                            )
                    if ac_r < T and toks_r[ac_r - 1] == int(props_r[ac_r - 1]):
                        raise RuntimeError(
                            f"Mega-Graph batch B={B_bkt} inconsistent in lane {r_idx}: "
                            f"invalid rejection with toks[{ac_r - 1}]={toks_r[ac_r - 1]} "
                            f"== draft[{ac_r - 1}]={int(props_r[ac_r - 1])} (aceitos={ac_r} < {T})"
                        )
                aceitos_mg.append(ac_r)
                novos_mg.append(toks_r)
                drafts_mg.append(dr_r)
        except Exception:
            for trab_err in ativos:
                st_err = trab_err.estado
                if st_err is not None:
                    st_err.h_alvo_ultimo = None
                    st_err.draft_pendente_x.clear()
                    st_err.draft_pendente_ids.clear()
            raise

        views_h = self._views_h_alvo_por_slot
        views_x = self._views_x_d_raiz_por_slot
        views_m = self._views_mixed_d1_por_slot

        pos_ant_lote = [int(tr.pos_atual) for tr in ativos]
        pausar_overlap_df = self._registrar_taps_mtp3_para_dflash2(
            ativos, B_bkt, T_PASSO_MTP, aceitos_mg, pos_ant_lote
        )

        usar_overlap = bool(permitir_overlap
            and not pausar_overlap_df)
        if not usar_overlap:
            self._passos_megagrafo_lote = int(getattr(self, "_passos_megagrafo_lote", 0)) + 1
            if eh_temp:
                self._passos_megagrafo_lote_temp = int(getattr(self, "_passos_megagrafo_lote_temp", 0)) + 1
            self._passos_por_bucket[B_bkt] = self._passos_por_bucket.get(B_bkt, 0) + 1
            # Blindagem 3: preserva 100% a ordem anterior de Lookup compartilhado por faixa antes de consultar/emitir.
            for r_idx, trab in enumerate(ativos):
                st = trab.estado
                assert st is not None
                aceitos_r = aceitos_mg[r_idx]
                novos_r = novos_mg[r_idx]
                drafts_r = drafts_mg[r_idx]
                comprometidos = entradas_por_req[r_idx][:aceitos_r]
                st.estender_tokens_em_cache(comprometidos)
                st.h_alvo_ultimo = views_h[st.slot_id]
                self._lookup_adicionar(st, comprometidos)
                self._acumular_lookup_compartilhado_req(
                    trab.buf_lookup_comp, trab.sobrep_lookup_comp, comprometidos
                )

                self._total_passos_mtp += 1
                self._total_tokens_aceitos_mtp += aceitos_r
                trab.passos_mtp += 1
                trab.tokens_mtp += aceitos_r
                trab.soma_lote_exec += n_ativos
                trab.pos_atual += aceitos_r

                st.draft_pos_sinc = trab.pos_atual
                trab.x_d_raiz = views_x[st.slot_id]
                trab.mixed_d1_raiz = views_m[st.slot_id]

                if ignorar_cancelados and trab.cancelado.is_set():
                    continue
                if not self._consumir_tokens_trabalho(trab, novos_r):
                    prox_tok = int(novos_r[-1])
                    trab.tok_atual = prox_tok
                    drafts_lk = self._consultar_lookup(st, prox_tok)
                    if drafts_lk is not None:
                        trab.drafts = drafts_lk
                    elif trab.pos_atual + T <= self.contexto_max:
                        trab.drafts = drafts_r
                    else:
                        trab.drafts = []
            return

        # Caminho Overlap Host-GPU: 1) Caminho crítico pré-replay mínimo: ZERO `estender_tokens_em_cache` e ZERO
        # criação de `TensorImpl` antes de `grafo_next.replay()`, preservando rascunhos k=3 via
        # `_consultar_lookup_com_sufixo` (M1) quando lookup está ativo e empurrando cache/visões/emissão para rodar em
        # paralelo no estágio 3 (M2)!
        pos_next_mg: list[int] = []
        prox_toks_mg: list[int] = []
        faixas_garantir_pag: list[tuple[int, EstadoSlotQwen4, int]] = []
        faixas_cow_pag: list[tuple[int, EstadoSlotQwen4, int, int]] = []
        faixas_sync_pag: list[tuple[int, EstadoSlotQwen4 | None]] = []
        pag_chaves = getattr(self, "_buf_paginas_lote_chaves", None)
        eos_ids = getattr(self, "eos_ids", ())
        max_ctx = self.contexto_max
        pode_launch_ahead = (
            not self._tem_pendencia_escalonador(n_ativos=n_ativos)
            and pag_chaves is not None
            and len(pag_chaves) >= B_bkt
            and getattr(self, "_ultimo_slot_ids_lote", None) == tuple(slot_ids_bkt)
        )
        eh_longo_next = False
        eh_longo_definido = False
        tem_temp_next = False

        for r_idx, trab in enumerate(ativos):
            st = trab.estado
            assert st is not None
            aceitos_r = aceitos_mg[r_idx]
            novos_r = novos_mg[r_idx]
            pos_next_r = trab.pos_atual + aceitos_r
            pos_next_mg.append(pos_next_r)
            prox_toks_mg.append(int(novos_r[-1]))

            if pode_launch_ahead:
                tokens_res_r = pos_next_r + T + (PASSOS_DRAFT_MTP - 1)
                eh_longo_min_r = (pos_next_r + 1) > LIMIAR_QSA_FLASH_CAUSAL
                eh_longo_max_r = tokens_res_r > LIMIAR_QSA_FLASH_CAUSAL
                sem_eos_r = not (trab.parar_em_eos and any(tk in eos_ids for tk in novos_r))
                n_pags_r = len(st.paginas)
                precisa_pag_r = (n_pags_r << 4) < tokens_res_r
                precisa_cow_r = self._precisa_isolar_cow_faixa(st, pos_next_r, tokens_res_r)
                pp_r_next = float(getattr(trab, "presence_penalty", 0.0))
                eh_temp_r = bool((trab.temperatura > 0.0 and trab.top_p > 0.0) or pp_r_next != 0.0)
                if eh_temp_r:
                    tem_temp_next = True
                if (
                    trab.cancelado.is_set()
                    or trab.concluido
                    or bool(trab.parar)
                    or not sem_eos_r
                    or trab.max_tokens <= 0
                    or (len(trab.gerados) + len(novos_r)) >= trab.max_tokens
                    or bool(st.draft_pendente_x)
                    or tokens_res_r > max_ctx
                    or eh_longo_min_r != eh_longo_max_r
                ):
                    pode_launch_ahead = False
                else:
                    if precisa_cow_r:
                        faixas_cow_pag.append((r_idx, st, pos_next_r, tokens_res_r))
                    if precisa_pag_r:
                        faixas_garantir_pag.append((r_idx, st, tokens_res_r))
                    if precisa_pag_r or precisa_cow_r or self._pagina_lote_dessincronizada(r_idx, st, n_pags_r):
                        faixas_sync_pag.append((r_idx, st))
                    if not eh_longo_definido:
                        eh_longo_next = eh_longo_min_r
                        eh_longo_definido = True
                    elif eh_longo_min_r != eh_longo_next:
                        if eh_longo_min_r:
                            eh_longo_next = True

        grafo_next = None
        if pode_launch_ahead:
            chave_next = (B_bkt, eh_longo_next)
            if tem_temp_next:
                grafo_next = getattr(self, "_grafos_megagrafo_lote_temp", {}).get(chave_next)
                if grafo_next is None:
                    pode_launch_ahead = False
            else:
                grafo_next = getattr(self, "_grafos_megagrafo_lote", {}).get(chave_next)
                if grafo_next is None:
                    pode_launch_ahead = False

        if pode_launch_ahead:
            for r_u, trab_u in enumerate(ativos):
                st_u = trab_u.estado
                assert st_u is not None
                pags_min_u = (min(pos_next_mg[r_u] + T + (PASSOS_DRAFT_MTP - 1), max_ctx) + PAGINA_QSA - 1) // PAGINA_QSA
                if pags_min_u > int(getattr(st_u, "paginas_min_uso", 0)):
                    st_u.paginas_min_uso = pags_min_u
        if pode_launch_ahead and (faixas_cow_pag or faixas_garantir_pag):
            try:
                for _r_c, st_c, pos_c, toks_c in faixas_cow_pag:
                    self._isolar_paginas_escrita_cow(st_c, pos_c, toks_c)
                for _r_p, st_p, toks_res_p in faixas_garantir_pag:
                    self._garantir_paginas_decode(st_p, toks_res_p)
            except RuntimeError:
                pode_launch_ahead = False

        def _registrar_metricas_lote() -> None:
            self._passos_megagrafo_lote = int(getattr(self, "_passos_megagrafo_lote", 0)) + 1
            if eh_temp:
                self._passos_megagrafo_lote_temp = int(getattr(self, "_passos_megagrafo_lote_temp", 0)) + 1
            self._passos_por_bucket[B_bkt] = self._passos_por_bucket.get(B_bkt, 0) + 1
            for r_m, trab_m in enumerate(ativos):
                ac_m = aceitos_mg[r_m]
                self._total_passos_mtp += 1
                self._total_tokens_aceitos_mtp += ac_m
                trab_m.passos_mtp += 1
                trab_m.tokens_mtp += ac_m
                trab_m.soma_lote_exec += n_ativos

        # 2) Preenche o staging CPU via `memoryview` 1D (consultando lookup k=3 sem mutar `tokens_em_cache` quando ativo),
        #    emite DMA H2D e dispara `grafo_next.replay()` ANTES de atualizar cache/visões e emitir os eventos do passo N!
        lookup_adicionado_mg: list[bool] = [False] * n_ativos
        drafts_lk_consultado: list[bool] = [False] * n_ativos
        drafts_lk_res: list[list[int] | None] = [None] * n_ativos
        drafts_lancados_mg: list[list[int]] = []
        lk_comp = getattr(self, "_lookup_compartilhado", None)

        voo_lancado = False
        tentou_replay = False
        if pode_launch_ahead and grafo_next is not None:
            entradas_next: list[list[int]] = []
            props_next: list[tuple[int, int, int]] = []
            try:
                pos_mv = self._pin_pos_lote_mv
                ids_t_mv = self._pin_ids_target_lote_mv
                ids_p_mv = self._pin_ids_ple_ext_lote_mv
                for r_idx, trab in enumerate(ativos):
                    st = trab.estado
                    assert st is not None
                    ac_r = aceitos_mg[r_idx]
                    ent_prev = entradas_por_req[r_idx]
                    prox_tok_r = prox_toks_mg[r_idx]
                    tem_lk_slot = bool(st.lookup_handle)
                    if tem_lk_slot or lk_comp is not None:
                        comp_r_lk = ent_prev[:ac_r]
                        if tem_lk_slot and not lookup_adicionado_mg[r_idx]:
                            self._lookup_adicionar(st, comp_r_lk)
                            lookup_adicionado_mg[r_idx] = True
                        drafts_lk_r = self._consultar_lookup_com_sufixo(
                            st, prox_tok_r, comp_r_lk
                        )
                        drafts_lk_consultado[r_idx] = True
                        drafts_lk_res[r_idx] = drafts_lk_r
                        p_dr = drafts_lk_r if drafts_lk_r is not None else drafts_mg[r_idx]
                    else:
                        p_dr = drafts_mg[r_idx]
                    d0, d1, d2 = int(p_dr[0]), int(p_dr[1]), int(p_dr[2])
                    ent_r = [prox_tok_r, d0, d1, d2]
                    entradas_next.append(ent_r)
                    props_next.append((d0, d1, d2))
                    drafts_lancados_mg.append(p_dr)
                    if ac_r >= 2:
                        tok_m2 = int(ent_prev[ac_r - 2])
                        tok_m1 = int(ent_prev[ac_r - 1])
                    else:
                        cache_toks = st.tokens_em_cache
                        tok_m2 = int(cache_toks[-1]) if cache_toks else EOS_PLE
                        tok_m1 = int(ent_prev[0])
                    pos_r = int(pos_next_mg[r_idx])
                    base_t = r_idx * T
                    pos_mv[r_idx] = pos_r
                    ids_t_mv[base_t] = prox_tok_r
                    ids_t_mv[base_t + 1] = d0
                    ids_t_mv[base_t + 2] = d1
                    ids_t_mv[base_t + 3] = d2
                    base_p = r_idx * (T + 2)
                    ids_p_mv[base_p] = tok_m2
                    ids_p_mv[base_p + 1] = tok_m1
                    ids_p_mv[base_p + 2] = prox_tok_r
                    ids_p_mv[base_p + 3] = d0
                    ids_p_mv[base_p + 4] = d1
                    ids_p_mv[base_p + 5] = d2

                if faixas_sync_pag:
                    self._sincronizar_paginas_lote_em_bloco(faixas_sync_pag)

                buf_h2d_t = self._buf_h2d_target_lote_gpu
                pin_h2d_t = self._pin_h2d_target_lote
                buf_h2d_t.copy_(pin_h2d_t, non_blocking=True)

                if tem_temp_next:
                    params_np = self._pin_params_amostragem_lote_u32_np
                    for r_p in range(B_bkt):
                        if r_p < n_ativos:
                            tr_p = ativos[r_p]
                            params_np[r_p] = _empacotar_params_amostragem_req(
                                tr_p.temperatura,
                                tr_p.top_p,
                                int(getattr(tr_p, "top_k", 0)),
                                float(getattr(tr_p, "min_p", 0.0)),
                                usar_spec=True,
                                contexto_max=self.contexto_max,
                            )
                        else:
                            params_np[r_p] = (0, 0, 0, 0, 0, 0, 0, 0)
                    self._buf_params_amostragem_lote_gpu[:B_bkt].copy_(
                        self._pin_params_amostragem_lote[:B_bkt], non_blocking=True
                    )
                    pp_np = self._pin_pp_lote_np
                    for r_p in range(B_bkt):
                        pp_np[r_p] = float(getattr(ativos[r_p], "presence_penalty", 0.0)) if r_p < n_ativos else 0.0
                    self._buf_pp_lote_gpu[:B_bkt].copy_(self._pin_pp_lote[:B_bkt], non_blocking=True)

                tentou_replay = True
                grafo_next.replay()
                self._enfileirar_d2h_megagrafo_lote(B_bkt)
                self._voo_megagrafo_lote = {
                    "ativos": tuple(ativos),
                    "B_bkt": B_bkt,
                    "eh_longo_mg": eh_longo_next,
                    "slot_ids_bkt": tuple(slot_ids_bkt),
                    "entradas_por_req": entradas_next,
                    "props_por_req": props_next,
                    "d2h_enfileirado": True,
                    "eh_temp": tem_temp_next,
                    "usar_spec_por_req": tuple(True for _ in range(n_ativos)),
                }
                self._passos_overlap_host_lote = int(getattr(self, "_passos_overlap_host_lote", 0)) + 1
                voo_lancado = True
            except Exception as exc:
                if not tentou_replay and self._eh_erro_prep_overlap_recuperavel(exc):
                    self._voo_megagrafo_lote = None
                    self._registrar_falha_prep_overlap("lote", exc)
                    voo_lancado = False
                else:
                    if tentou_replay:
                        self._sincronizar_gpu_defensivo()
                    self._voo_megagrafo_lote = None
                    _registrar_metricas_lote()
                    # Blindagem 2 + B2: atualiza cache/lookup, invalida visões raiz e emite TODOS os tokens já
                    # validados do passo N antes de propagar.
                    for r_err, trab_err in enumerate(ativos):
                        st_err = trab_err.estado
                        comp_err = entradas_por_req[r_err][: aceitos_mg[r_err]]
                        trab_err.x_d_raiz = None
                        trab_err.mixed_d1_raiz = None
                        if st_err is not None:
                            st_err.estender_tokens_em_cache(comp_err)
                            trab_err.pos_atual = pos_next_mg[r_err]
                            st_err.draft_pos_sinc = pos_next_mg[r_err]
                            st_err.h_alvo_ultimo = None
                            st_err.draft_pendente_x.clear()
                            st_err.draft_pendente_ids.clear()
                            if not lookup_adicionado_mg[r_err]:
                                try:
                                    self._lookup_adicionar(st_err, comp_err)
                                    lookup_adicionado_mg[r_err] = True
                                except Exception:
                                    pass
                        try:
                            self._acumular_lookup_compartilhado_req(
                                trab_err.buf_lookup_comp, trab_err.sobrep_lookup_comp, comp_err
                            )
                        except Exception:
                            pass
                        try:
                            if not (ignorar_cancelados and trab_err.cancelado.is_set()):
                                self._consumir_tokens_trabalho(trab_err, novos_mg[r_err])
                        except Exception:
                            pass
                    raise

        # 3) Estágio 3 pós-replay dividido em dois laços estritos (M2 — atomicidade):
        #    - Laço 3a (estado puro, sem IO/tokenizador): atualiza `tokens_em_cache`, `_lookup_adicionar`,
        #      `pos_atual`, `draft_pos_sinc`, visões de slot e métricas puras de passo para TODAS as faixas `0..B-1`;
        #    - Consultas `_consultar_lookup` no fallback sem voo ANTES de qualquer `_acumular_lookup_compartilhado_req` (M1);
        #    - Laço 3b (emissão + lookup compartilhado): `_consumir_tokens_trabalho` e `_acumular_lookup_compartilhado_req`.
        try:
            _registrar_metricas_lote()
            comp_mg: list[list[int]] = []
            for r_idx, trab in enumerate(ativos):
                st = trab.estado
                assert st is not None
                ac_r = aceitos_mg[r_idx]
                pos_next_r = pos_next_mg[r_idx]
                comp_r = entradas_por_req[r_idx][:ac_r]
                comp_mg.append(comp_r)
                slot_r = st.slot_id
                st.estender_tokens_em_cache(comp_r)
                st.h_alvo_ultimo = views_h[slot_r]
                if not lookup_adicionado_mg[r_idx]:
                    self._lookup_adicionar(st, comp_r)
                    lookup_adicionado_mg[r_idx] = True
                trab.pos_atual = pos_next_r
                st.draft_pos_sinc = pos_next_r
                trab.x_d_raiz = views_x[slot_r]
                trab.mixed_d1_raiz = views_m[slot_r]

            if not voo_lancado:
                prox_drafts_final: list[list[int]] = []
                for r_idx, trab in enumerate(ativos):
                    st = trab.estado
                    assert st is not None
                    if drafts_lk_consultado[r_idx]:
                        drafts_lk_r = drafts_lk_res[r_idx]
                    else:
                        drafts_lk_r = self._consultar_lookup(st, prox_toks_mg[r_idx])
                    if drafts_lk_r is not None:
                        prox_drafts_final.append(drafts_lk_r)
                    elif pos_next_mg[r_idx] + T <= max_ctx:
                        prox_drafts_final.append(drafts_mg[r_idx])
                    else:
                        prox_drafts_final.append([])
            else:
                prox_drafts_final = drafts_lancados_mg

            for r_idx, trab in enumerate(ativos):
                if not (ignorar_cancelados and trab.cancelado.is_set()):
                    terminou = self._consumir_tokens_trabalho(trab, novos_mg[r_idx])
                    if not terminou:
                        trab.tok_atual = prox_toks_mg[r_idx]
                        trab.drafts = prox_drafts_final[r_idx]
                self._acumular_lookup_compartilhado_req(
                    trab.buf_lookup_comp, trab.sobrep_lookup_comp, comp_mg[r_idx]
                )
        except Exception:
            if voo_lancado:
                self._sincronizar_gpu_defensivo()
                self._voo_megagrafo_lote = None
                for trab_err in ativos:
                    st_err = trab_err.estado
                    if st_err is not None:
                        st_err.h_alvo_ultimo = None
                        st_err.draft_pendente_x.clear()
                        st_err.draft_pendente_ids.clear()
                    trab_err.x_d_raiz = None
                    trab_err.mixed_d1_raiz = None
            raise

    def _drenar_voo_megagrafo(
        self,
        ativos: list[_TrabalhoQwen4],
        *,
        encerrando: bool = False,
    ) -> list[_TrabalhoQwen4]:
        """Drena qualquer passo de Mega-Grafo em voo (`B=2..8` ou `B=1`) garantindo estado GPU 100% coerente.

        @param ativos Lista atual de trabalhos ativos no escalonador (sob `_trava_gpu`).
        @param encerrando Se `True`, sincroniza a GPU, limpa o voo e falha os trabalhos com `resetar_slot=True`
                          (jamais preservando slot com estado GDN adiantado).
        @return Lista atualizada de trabalhos ativos (removendo trabalhos concluídos ou falhados na drenagem).
        @llmdoc Blindagem 1 obrigatória do Overlap Host-GPU: nunca descarta silenciosamente um passo em voo que a GPU
                já executou (`replay()`); em trabalho vivo, consome integralmente o D2H com `permitir_overlap=False`
                (ou falha todos os trabalhos do voo com `resetar_slot=True` em caso de erro/encerramento).
        """
        voo_lote = getattr(self, "_voo_megagrafo_lote", None)
        if voo_lote is not None:
            self._voo_megagrafo_lote = None
            trabs_voo: list[_TrabalhoQwen4] = list(voo_lote["ativos"])
            if encerrando:
                self._sincronizar_gpu_defensivo()
                for tr_v in trabs_voo:
                    if not tr_v.concluido:
                        self._falhar_trabalho(tr_v, "MotorQwen4MI300 shutting down", resetar_slot=True)
                ativos = [tr for tr in ativos if tr not in trabs_voo]
            else:
                try:
                    if voo_lote.get("modo") == "dflash2":
                        self._consumir_pacote_dflash2_lote_e_overlap(
                            trabs_voo,
                            int(voo_lote["B_bkt"]),
                            int(voo_lote["T"]),
                            voo_lote["slot_ids_bkt"],
                            voo_lote["entradas_por_req"],
                            voo_lote["pos_antes_por_req"],
                            int(voo_lote["slot_pad_df"]),
                            algum_temp=bool(voo_lote.get("algum_temp", False)),
                            permitir_overlap=False,
                            ignorar_cancelados=True,
                            d2h_ja_enfileirado=bool(voo_lote.get("d2h_enfileirado", False)),
                        )
                    else:
                        with self.torch.inference_mode():
                            self._consumir_pacote_mg_lote_e_overlap(
                                trabs_voo,
                                int(voo_lote["B_bkt"]),
                                bool(voo_lote["eh_longo_mg"]),
                                voo_lote["slot_ids_bkt"],
                                voo_lote["entradas_por_req"],
                                voo_lote["props_por_req"],
                                permitir_overlap=False,
                                ignorar_cancelados=True,
                                d2h_ja_enfileirado=bool(voo_lote.get("d2h_enfileirado", False)),
                                eh_temp=bool(voo_lote.get("eh_temp", False)),
                                usar_spec_por_req=voo_lote.get("usar_spec_por_req"),
                            )
                except Exception as exc_dr:
                    self._sincronizar_gpu_defensivo()
                    msg_dr = f"{type(exc_dr).__name__}: {exc_dr}"
                    for tr_v in trabs_voo:
                        if tr_v.falha_numerica or not tr_v.concluido:
                            self._falhar_trabalho(tr_v, msg_dr, resetar_slot=True)
                    ativos = [tr for tr in ativos if tr not in trabs_voo]
                else:
                    restantes_l: list[_TrabalhoQwen4] = []
                    for tr in ativos:
                        if tr.falha_numerica or (tr.concluido and not tr.cancelado.is_set()):
                            self._finalizar_trabalho(tr)
                        else:
                            restantes_l.append(tr)
                    ativos = restantes_l

        voo_b1 = getattr(self, "_voo_megagrafo_b1", None)
        if voo_b1 is not None:
            self._voo_megagrafo_b1 = None
            tr_b1: _TrabalhoQwen4 = voo_b1["trab"]
            st_b1: EstadoSlotQwen4 = voo_b1["estado"]
            if encerrando:
                self._sincronizar_gpu_defensivo()
                if not tr_b1.concluido:
                    self._falhar_trabalho(tr_b1, "MotorQwen4MI300 shutting down", resetar_slot=True)
                ativos = [tr for tr in ativos if tr is not tr_b1]
            else:
                try:
                    if voo_b1.get("modo") == "dflash2":
                        self._consumir_pacote_dflash2_b1_e_overlap(
                            tr_b1,
                            st_b1,
                            int(voo_b1["T"]),
                            voo_b1["entrada_ids"],
                            int(voo_b1["pos_atual"]),
                            int(voo_b1["slot_pad_df"]),
                            algum_temp=bool(voo_b1.get("algum_temp", False)),
                            permitir_overlap=False,
                            ignorar_cancelado=True,
                            d2h_ja_enfileirado=bool(voo_b1.get("d2h_enfileirado", False)),
                        )
                    else:
                        with self.torch.inference_mode():
                            self._consumir_pacote_mg_b1_e_overlap(
                                tr_b1,
                                st_b1,
                                voo_b1["entrada_ids"],
                                voo_b1["props"],
                                int(voo_b1["pos_atual"]),
                                bool(voo_b1["eh_longo_mg"]),
                                permitir_overlap=False,
                                ignorar_cancelado=True,
                                d2h_ja_enfileirado=bool(voo_b1.get("d2h_enfileirado", False)),
                                eh_temp=bool(voo_b1.get("eh_temp", False)),
                            )
                except Exception as exc_dr1:
                    self._sincronizar_gpu_defensivo()
                    if not tr_b1.concluido:
                        self._falhar_trabalho(tr_b1, f"{type(exc_dr1).__name__}: {exc_dr1}", resetar_slot=True)
                    ativos = [tr for tr in ativos if tr is not tr_b1]
                else:
                    restantes_1: list[_TrabalhoQwen4] = []
                    for tr in ativos:
                        if tr.falha_numerica or (tr.concluido and not tr.cancelado.is_set()):
                            self._finalizar_trabalho(tr)
                        else:
                            restantes_1.append(tr)
                    ativos = restantes_1
        return ativos

    def _inicializar_dflash2_qwen4(
        self,
        *,
        motor_dflash2: Any = None,
        caminho_checkpoint: str | Path | None = None,
    ) -> None:
        """Inicializa `MotorRascunhoDFlash2HIP` compartilhando `embed_tokens` e `lm_head`.

        @param motor_dflash2 Instância pré-construída.
        @param caminho_checkpoint Caminho do checkpoint DFlash2 (padrão `MK_QWEN4_DFLASH2_PATH` ou `PASTA_DFLASH2_QWEN4_PADRAO`).
        @return None
        @llmdoc Zero duplicação de VRAM: vincula `pesos_gpu["model.embed_tokens.weight"]` e `pesos_gpu["lm_head.weight"]`
                diretamente ao `MotorRascunhoDFlash2HIP` (com `max_vagas = self.vagas + 1` para vaga pad dedicada),
                aloca buffers compactos `mixed_a` em `(20, 24, 28, 32, 36)` e suporta `T=8` em `B <= 4` (`L <= 32`)
                no Mega-Grafo único DFlash2. Quando `MK_QWEN4_DFLASH2=0`, este método nunca é chamado.
        """
        from redline.engine.dflash2_draft import MotorRascunhoDFlash2HIP

        t = self.torch
        self._dflash2_max_b = _ler_dflash2_max_b_qwen4()
        self._dflash2_al_min = _ler_dflash2_al_min_qwen4()
        self._dflash2_histerese_passos_min = _ler_dflash2_histerese_passos_min()
        self._dflash2_rehabilitar_cooldown_base = _ler_dflash2_rehabilitar_cooldown_base()
        self._dflash2_rehabilitar_sonda_passos = _ler_dflash2_rehabilitar_sonda_passos()
        self._dflash2_min_novos_reativar = _ler_dflash2_min_novos_reativar()
        emb_w = self.pesos_gpu["model.embed_tokens.weight"]
        lm_w = self.pesos_gpu["lm_head.weight"]
        disp = emb_w.device

        poda2_raw = self._lm_head_poda2
        poda2_pesos: dict[str, Any] | None = None
        if (
            isinstance(poda2_raw, dict)
            and "q8" in poda2_raw
            and "escala" in poda2_raw
            and "cota" in poda2_raw
        ):
            poda2_pesos = {
                "w_q8": poda2_raw["q8"],
                "w_escala": poda2_raw["escala"],
                "w_cota": poda2_raw["cota"],
                "layout_q8": 0,
            }

        if motor_dflash2 is not None:
            motor_df = motor_dflash2
            if hasattr(motor_df, "vincular_tabelas_alvo"):
                motor_df.vincular_tabelas_alvo(emb_w, lm_w)
            if poda2_pesos is not None and hasattr(motor_df, "vincular_poda2_lm_head"):
                motor_df.vincular_poda2_lm_head(
                    poda2_pesos["w_q8"],
                    poda2_pesos["w_escala"],
                    poda2_pesos["w_cota"],
                    layout_q8=0,
                    peso_lm_head_ref=lm_w,
                )
        else:
            from redline.engine.dflash2_draft import resolver_caminho_checkpoint_dflash2

            pasta_df = resolver_caminho_checkpoint_dflash2("qwen4", caminho_explicito=caminho_checkpoint)
            motor_df = MotorRascunhoDFlash2HIP.de_checkpoint(
                pasta_df,
                max_vagas=self.vagas + 1,
                max_taps_passo=T_PASSO_LOOKUP_T8,
                dispositivo=disp,
                lib=self._lib_dflash2,
                peso_embed_tokens=emb_w,
                peso_lm_head=lm_w,
                poda2_pesos=poda2_pesos,
            )

        self._dflash2_motor = motor_df
        self._dflash2_camadas = tuple(
            int(c) for c in motor_df.config.camadas_captura_efetivas(eh_qwen4=True, modo_tap="mixed_a")
        )
        self._dflash2_mapa_camadas = {c: idx for idx, c in enumerate(self._dflash2_camadas)}
        dim_ctx = int(motor_df.dim_ctx)
        with t.inference_mode(False), t.no_grad():
            self._buf_dflash2_taps_b1 = t.empty((T_PASSO_LOOKUP_T8, dim_ctx), dtype=t.bfloat16, device=disp)
            self._buf_dflash2_taps_lote = t.empty((MAX_L_DEC, dim_ctx), dtype=t.bfloat16, device=disp)
            self._buf_dflash2_pos_atual = t.zeros((max(int(self.vagas), 1),), dtype=t.int32, device=disp)
            if getattr(self, "_b_max_lote", 1) >= 2:
                b_t8_cap = min(int(self._b_max_lote), min(int(self._dflash2_max_b), 4))
                self._buf_dflash2_ids_ple_ext_lote_t8 = t.full(
                    (b_t8_cap, T_PASSO_LOOKUP_T8 + 2), EOS_PLE, dtype=t.int64, device=disp
                )
                eh_cuda = bool(getattr(disp, "type", str(disp)) == "cuda")
                try:
                    self._pin_dflash2_ids_ple_ext_lote_t8 = t.full(
                        (b_t8_cap, T_PASSO_LOOKUP_T8 + 2), EOS_PLE, dtype=t.int64, pin_memory=eh_cuda
                    )
                except (RuntimeError, TypeError):
                    self._pin_dflash2_ids_ple_ext_lote_t8 = t.full(
                        (b_t8_cap, T_PASSO_LOOKUP_T8 + 2), EOS_PLE, dtype=t.int64
                    )
                self._pin_dflash2_ids_ple_ext_lote_t8_np = self._pin_dflash2_ids_ple_ext_lote_t8.numpy()
                self._buf_dflash2_ent_ple_conv_lote_t8 = t.empty(
                    (b_t8_cap, HC_LARGURA_QWEN4, 9 + T_PASSO_LOOKUP_T8), dtype=t.bfloat16, device=disp
                )
        self._grafos_megagrafo_dflash2_b1 = {}
        self._grafos_megagrafo_dflash2_lote = {}
        self._dflash2_staging = {}
        self._total_passos_megagrafo_dflash2 = 0
        self._usar_dflash2 = True
        log_fn = getattr(self, "_log", None)
        if callable(log_fn):
            log_fn(
                f"[engine-q4] DFlash2 HIP Mega-Graph enabled: layers mixed_a={self._dflash2_camadas}, "
                f"max_b={self._dflash2_max_b}, "
                f"hysteresis=(al_min={self._dflash2_al_min:.2f}, passos_min={self._dflash2_histerese_passos_min}, "
                f"rehab_cd={self._dflash2_rehabilitar_cooldown_base}, sonda={self._dflash2_rehabilitar_sonda_passos}), "
                f"overlap_host={True}, "
                f"cache_kv={motor_df.bytes_cache_kv() / 1024**2:.1f} MiB (embed/lm_head 100% shared)."
            )

    def _dflash2_rehabilitar_ativo(self) -> bool:
        """Indica se a re-habilitação contínua de DFlash2 após rebaixamento por histerese está ativa.

        @return `True` quando `MK_QWEN4_DFLASH2=1`, `MK_QWEN4_DFLASH2_AL_MIN > 0` e `DFLASH2_REHABILITAR_COOLDOWN_BASE > 0`.
        @llmdoc Com `DFLASH2_REHABILITAR_COOLDOWN_BASE=0` ou `MK_QWEN4_DFLASH2_AL_MIN=0`, retorna `False` e preserva
                100% o comportamento anterior sem nenhum tap capturado em MTP3.
        """
        return (
            bool(getattr(self, "_usar_dflash2", False))
            and getattr(self, "_dflash2_motor", None) is not None
            and float(getattr(self, "_dflash2_al_min", DFLASH2_AL_MIN_QWEN4_PADRAO)) > 0.0
            and int(getattr(self, "_dflash2_rehabilitar_cooldown_base", 0)) > 0
        )

    def _taps_dest_mtp3_se_ativo(self, B: int, T: int) -> Any:
        """Retorna a fatia `_buf_dflash2_taps_{b1,lote}[:B*T]` para captura dos 5 taps `mixed_a` em MTP3 só em `B <= max_b`.

        @param B Bucket de lote do grafo MTP3 (`1..8`).
        @param T Janela de tokens por requisição (`1..4`).
        @return Tensor `[B*T, 5*H]` em BF16 quando re-habilitação ativa e `B <= MK_QWEN4_DFLASH2_MAX_B`; `None` caso contrário.
        @llmdoc Garante 0 kernels extras e 0% de overhead nos grafos HIP de `B=3..8` (`B > MK_QWEN4_DFLASH2_MAX_B`) e
                quando a re-habilitação estiver desativada (`COOLDOWN_BASE=0` ou `AL_MIN=0`).
        """
        if not self._dflash2_rehabilitar_ativo():
            return None
        max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_QWEN4_PADRAO))
        if int(B) > max_b_df or int(B) <= 0 or int(T) <= 0:
            return None
        taps_buf = (
            getattr(self, "_buf_dflash2_taps_b1", None)
            if int(B) == 1
            else getattr(self, "_buf_dflash2_taps_lote", None)
        )
        L = int(B) * int(T)
        if taps_buf is None or int(getattr(taps_buf, "shape", (0,))[0]) < L:
            return None
        return taps_buf[:L]

    def _obter_buf_taps_pend_dflash2(self, slot_id: int) -> Any:
        """Retorna (alocando sob demanda fora de `inference_mode()`) o buffer GPU `[cap, 5*H]` de taps pendentes do slot.

        @param slot_id Índice da vaga (`0 <= slot_id < self.vagas`).
        @return Tensor BF16 `[DFLASH2_TAPS_PEND_CAP_PADRAO, dim_ctx]` residente na GPU do `MotorRascunhoDFlash2HIP`.
        @llmdoc Aloca sob demanda apenas quando a vaga efetivamente acumula taps em MTP3 para re-sync DFlash2.
        """
        mapa = getattr(self, "_dflash2_taps_pend_slots", None)
        if mapa is None:
            mapa = {}
            self._dflash2_taps_pend_slots = mapa
        s_id = int(slot_id)
        existente = mapa.get(s_id)
        if existente is not None:
            return existente
        motor_df = self._dflash2_motor
        t = self.torch
        with t.inference_mode(False), t.no_grad():
            buf = t.empty(
                (DFLASH2_TAPS_PEND_CAP_PADRAO, int(motor_df.dim_ctx)),
                dtype=t.bfloat16,
                device=motor_df.dispositivo,
            )
        mapa[s_id] = buf
        return buf

    def _dflash2_flush_taps_pendentes_slot(
        self,
        estado: EstadoSlotQwen4,
        *,
        max_tokens: int | None = None,
    ) -> bool:
        """Executa micro-prefill dos taps acumulados em MTP3 no cache circular KV 5-camadas do DFlash2.

        @param estado Slot cuja fila de taps pendentes será projetada via `atualizar_contexto_prefill`.
        @param max_tokens Limite opcional para flush parcial em rewind multi-turn (`0 < max_tokens <= pend`).
        @return `True` se o KV 5-camadas do slot permanece válido e sincronizado; `False` se foi invalidado.
        @llmdoc Usa o mesmo `MotorRascunhoDFlash2HIP.atualizar_contexto_prefill` (100% lossless, zero kernel/ABI nova),
                respeitando `dflash2_pos_base` (coordenada relativa do anel SWA-2048) e atualizando `dflash2_pos_sinc`.
        """
        if not bool(getattr(estado, "dflash2_valido", False)):
            estado.dflash2_taps_pend_n = 0
            return False
        pend = int(getattr(estado, "dflash2_taps_pend_n", 0))
        if pend <= 0:
            return True
        n_flush = pend if max_tokens is None else min(pend, int(max_tokens))
        if n_flush <= 0:
            estado.dflash2_taps_pend_n = 0
            return True
        motor_df = getattr(self, "_dflash2_motor", None)
        mapa = getattr(self, "_dflash2_taps_pend_slots", None) or {}
        slot_buf = mapa.get(int(estado.slot_id))
        pos_ini = int(getattr(estado, "dflash2_pos_sinc", 0))
        pos_base = int(getattr(estado, "dflash2_pos_base", 0))
        pos_ini_df = pos_ini - pos_base
        if motor_df is None or slot_buf is None or n_flush > int(slot_buf.shape[0]) or pos_ini_df < 0:
            self._invalidar_dflash2_slot(estado)
            return False
        motor_df.atualizar_contexto_prefill(
            slot_buf[:n_flush],
            slot_id=int(estado.slot_id),
            pos_inicial=pos_ini_df,
        )
        estado.dflash2_pos_sinc = pos_ini + n_flush
        estado.dflash2_taps_pend_n = 0
        self._total_taps_ressinc_dflash2 = int(getattr(self, "_total_taps_ressinc_dflash2", 0)) + n_flush
        return True

    def _registrar_taps_mtp3_estados(
        self,
        estados: Sequence[EstadoSlotQwen4 | None],
        b_exec: int,
        t_passo: int,
        aceitos_por_req: Sequence[int],
        pos_antes_por_req: Sequence[int],
    ) -> bool:
        """Copia os taps `mixed_a` aceitos no passo MTP3 (`B <= max_b`) para o buffer pendente de cada slot em ordem FIFO.

        @param estados Slots ativos do passo MTP3 concluído.
        @param b_exec Bucket executado (`1..8`).
        @param t_passo Largura de tokens por faixa (`1..4`).
        @param aceitos_por_req Quantidade de tokens aceitos por faixa neste passo (`1..t_passo`).
        @param pos_antes_por_req Posição lógica inicial de cada faixa antes deste passo.
        @return `True` se TODOS os slots ativos estão prontos para re-entrar/re-sondar DFlash2 no próximo passo
                (sinalizando para pausar 1 único passo de Overlap Host-GPU MTP3); `False` caso contrário.
        @llmdoc Chamado imediatamente após a sincronização D2H do passo N e ANTES de eventual `grafo_next.replay()`
                de Overlap: a cópia D2D na stream corrente é estritamente ordenada antes do passo N+1 sobrescrever
                `_buf_dflash2_taps_{b1,lote}` (0 sincronizações extras). Invariante estrito `pos_sinc + pend == pos_ant`
                com invalidação fail-safe em qualquer divergência ou em `B > MK_QWEN4_DFLASH2_MAX_B`.
        """
        if not self._dflash2_rehabilitar_ativo():
            return False
        max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_QWEN4_PADRAO))
        taps_src = (
            getattr(self, "_buf_dflash2_taps_b1", None)
            if int(b_exec) == 1
            else getattr(self, "_buf_dflash2_taps_lote", None)
        )
        L_req = int(b_exec) * int(t_passo)
        if int(b_exec) > max_b_df or taps_src is None or int(getattr(taps_src, "shape", (0,))[0]) < L_req:
            for st in estados:
                if st is not None and bool(getattr(st, "dflash2_valido", False)):
                    self._invalidar_dflash2_slot(st)
            return False

        t = self.torch
        nb = bool(getattr(getattr(taps_src, "device", None), "type", "") == "cuda")
        todos_prontos = bool(estados)
        for r, st in enumerate(estados):
            if st is None or not bool(getattr(st, "dflash2_valido", False)):
                todos_prontos = False
                continue
            ac = int(aceitos_por_req[r])
            pos_ant = int(pos_antes_por_req[r])
            pend = int(getattr(st, "dflash2_taps_pend_n", 0))
            pos_esp = int(getattr(st, "dflash2_pos_sinc", 0)) + pend
            if pos_esp != pos_ant or ac <= 0 or ac > int(t_passo):
                self._invalidar_dflash2_slot(st)
                todos_prontos = False
                continue
            slot_buf = self._obter_buf_taps_pend_dflash2(st.slot_id)
            cap = int(slot_buf.shape[0])
            if pend + ac > cap:
                if not self._dflash2_flush_taps_pendentes_slot(st):
                    todos_prontos = False
                    continue
                pend = int(getattr(st, "dflash2_taps_pend_n", 0))
            row0 = r * int(t_passo)
            with t.inference_mode(False), t.no_grad():
                slot_buf[pend : pend + ac].copy_(taps_src[row0 : row0 + ac], non_blocking=nb)
            st.dflash2_taps_pend_n = pend + ac
            if bool(getattr(st, "dflash2_rebaixado", False)) and int(getattr(st, "dflash2_cooldown_mtp", 0)) > 0:
                st.dflash2_cooldown_mtp = int(st.dflash2_cooldown_mtp) - 1
            if bool(getattr(st, "dflash2_rebaixado", False)) and int(getattr(st, "dflash2_cooldown_mtp", 0)) > 0:
                todos_prontos = False
            elif int(getattr(st, "dflash2_pos_sinc", 0)) + int(getattr(st, "dflash2_taps_pend_n", 0)) != (pos_ant + ac):
                todos_prontos = False
        return todos_prontos

    def _registrar_taps_mtp3_para_dflash2(
        self,
        trabalhos: Sequence[_TrabalhoQwen4],
        b_exec: int,
        t_passo: int,
        aceitos_por_req: Sequence[int],
        pos_antes_por_req: Sequence[int],
    ) -> bool:
        """Encaminha os slots dos `trabalhos` ativos para `_registrar_taps_mtp3_estados` mantendo paridade com Flash-Next.

        @param trabalhos Trabalhos ativos do passo MTP3 concluído.
        @param b_exec Bucket executado (`1..8`).
        @param t_passo Largura de tokens por faixa (`1..4`).
        @param aceitos_por_req Quantidade de tokens aceitos por faixa neste passo (`1..t_passo`).
        @param pos_antes_por_req Posição lógica inicial de cada faixa antes deste passo.
        @return `True` se TODOS os trabalhos ativos estão prontos para re-entrar/re-sondar DFlash2 no próximo passo.
        @llmdoc Envoltório leve para paridade de contrato com `MotorStandaloneMI300._registrar_taps_mtp3_para_dflash2`.
        """
        return self._registrar_taps_mtp3_estados(
            [tr.estado for tr in trabalhos],
            b_exec,
            t_passo,
            aceitos_por_req,
            pos_antes_por_req,
        )

    def _preparar_repromocao_dflash2_trabalhos(
        self,
        trabalhos: Sequence[_TrabalhoQwen4],
        b_exec: int,
        t_passo: int,
    ) -> bool:
        """Verifica se o lote inteiro está pronto para re-entrar/re-sondar DFlash2 e sincroniza taps pendentes atomicamente.

        @param trabalhos Trabalhos ativos do passo atual (`1 <= len <= max_b`).
        @param b_exec Bucket de lote escolhido para o passo.
        @param t_passo Largura de bloco DFlash2 (`8` ou `4`).
        @return `True` se realizou re-sync/re-promoção e o lote está sincronizado para `_dflash2_elegivel_trabalhos`.
        @llmdoc Só age quando TODOS os trabalhos do lote satisfazem `dflash2_valido`, invariante `pos_sinc + pend == pos_atual`,
                limite de contexto e `(not rebaixado or cooldown == 0)`. Ao re-promover um slot rebaixado, ativa modo sonda
                curta (`DFLASH2_REHABILITAR_SONDA_PASSOS`, média exata sem viés inicial) e força proposta inicial fresca.
        """
        if (
            not self._dflash2_rehabilitar_ativo()
        ):
            return False
        max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_QWEN4_PADRAO))
        if not trabalhos or int(b_exec) > max_b_df or (int(b_exec) * int(t_passo)) > MAX_L_DEC:
            return False

        precisa_acao = False
        for tr in trabalhos:
            st = tr.estado
            if st is None or not bool(getattr(st, "dflash2_valido", False)):
                return False
            if int(tr.pos_atual) + int(t_passo) > int(self.contexto_max):
                return False
            pend = int(getattr(st, "dflash2_taps_pend_n", 0))
            pos_base = int(getattr(st, "dflash2_pos_base", 0))
            if pos_base < 0 or pos_base > int(tr.pos_atual):
                return False
            if int(getattr(st, "dflash2_pos_sinc", -1)) + pend != int(tr.pos_atual):
                return False
            reb = bool(getattr(st, "dflash2_rebaixado", False))
            if reb and int(getattr(st, "dflash2_cooldown_mtp", 0)) > 0:
                return False
            if reb or pend > 0:
                precisa_acao = True
        if not precisa_acao:
            return False

        for tr in trabalhos:
            st = tr.estado
            assert st is not None
            if int(getattr(st, "dflash2_taps_pend_n", 0)) > 0:
                if not self._dflash2_flush_taps_pendentes_slot(st):
                    return False

        for tr in trabalhos:
            st = tr.estado
            assert st is not None
            if bool(getattr(st, "dflash2_rebaixado", False)):
                st.dflash2_rebaixado = False
                st.dflash2_cooldown_mtp = 0
                st.dflash2_sonda_ativa = True
                st.dflash2_sonda_soma_al = 0
                st.dflash2_passos_slot = 0
                self._total_repromocoes_dflash2 = int(getattr(self, "_total_repromocoes_dflash2", 0)) + 1
            tr.dflash2_bloco_ids = []
            tr.dflash2_cand_ids = None
            tr.dflash2_q_probs = None

        st_df = getattr(self, "_dflash2_staging", {}).get((int(b_exec), int(t_passo)))
        if st_df is not None:
            st_df.ultima_assinatura_bloco = None
        return True

    def _reiniciar_histerese_dflash2_slot(self, estado: EstadoSlotQwen4) -> None:
        """Zera acumuladores da histerese adaptativa e cooldown DFlash2 de `estado` ao iniciar novo pedido ou resetar slot.

        @param estado Slot cuja histerese será reinicializada.
        @return None
        @llmdoc Garante que cada nova requisição inicie elegível em DFlash2 (`ema=5.0, passos=0, rebaixado=False,
                cooldown=0, sonda=False`), sem zerar `dflash2_taps_pend_n` para permitir flush no reuso multi-turn.
        """
        estado.dflash2_passos_slot = 0
        estado.dflash2_ema_al = DFLASH2_EMA_AL_INICIAL
        estado.dflash2_rebaixado = False
        estado.dflash2_cooldown_mtp = 0
        estado.dflash2_rebaixamentos_consecutivos = 0
        estado.dflash2_sonda_ativa = False
        estado.dflash2_sonda_soma_al = 0

    def _atualizar_histerese_dflash2_slot(self, estado: EstadoSlotQwen4, aceitos: int) -> bool:
        """Atualiza EMA/sonda de aceitação do slot e aplica rebaixamento com cooldown exponencial (`48 -> 96 -> 192`).

        @param estado Slot que concluiu 1 passo DFlash2.
        @param aceitos Quantidade de tokens aceitos (`1..T`) no passo concluído.
        @return `True` se o slot está (ou acabou de ser) rebaixado para MTP3; `False` caso permaneça em DFlash2.
        @llmdoc Histerese 100% lossless (`DFlash2 T=8 <-> MTP3 T=4`):
                - Em modo normal: EMA (`0.65 * ant + 0.35 * aceitos`, init `5.0`), aborto rápido opcional no 1º passo da
                  abertura (`passos == 1` e `aceitos <= 2` quando `MK_QWEN4_DFLASH2_SONDA_1PASSO=1`), rebaixamento se
                  `passos >= passos_min` e `ema < MK_QWEN4_DFLASH2_AL_MIN`, e reset do backoff após `2 * passos_min` passos saudáveis.
                - Em modo re-sonda (`dflash2_sonda_ativa=True`): aborta no 1º passo se `aceitos <= 2` (com sonda rápida),
                  ou acumula média exata sem viés por `sonda_passos`; se `media >= al_min`, confirma re-promoção preservando
                  `dflash2_passos_slot = passos_s` (evitando falso aborto de 1 passo no passo normal seguinte).
        """
        al_min = float(getattr(self, "_dflash2_al_min", DFLASH2_AL_MIN_QWEN4_PADRAO))
        passos_min = int(getattr(self, "_dflash2_histerese_passos_min", DFLASH2_HISTERESE_PASSOS_MIN_PADRAO))
        cooldown_base = int(getattr(self, "_dflash2_rehabilitar_cooldown_base", 0))
        sonda_passos = max(
            1, int(getattr(self, "_dflash2_rehabilitar_sonda_passos", DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO))
        )

        def _agendar_cooldown() -> None:
            n_reb = int(getattr(estado, "dflash2_rebaixamentos_consecutivos", 0)) + 1
            estado.dflash2_rebaixamentos_consecutivos = n_reb
            if cooldown_base > 0:
                teto_cd = max(DFLASH2_REHABILITAR_COOLDOWN_MAX_PADRAO, cooldown_base)
                estado.dflash2_cooldown_mtp = min(teto_cd, cooldown_base << min(n_reb - 1, 6))
            else:
                estado.dflash2_cooldown_mtp = 0

        if bool(getattr(estado, "dflash2_sonda_ativa", False)):
            passos_s = int(getattr(estado, "dflash2_passos_slot", 0)) + 1
            soma_s = int(getattr(estado, "dflash2_sonda_soma_al", 0)) + int(aceitos)
            media_s = float(soma_s) / float(passos_s)
            estado.dflash2_passos_slot = passos_s
            estado.dflash2_sonda_soma_al = soma_s
            estado.dflash2_ema_al = media_s
            if (
                bool(getattr(self, "_dflash2_sonda_rapida_1passo", False))
                and al_min > 0.0
                and passos_s == 1
                and int(aceitos) <= 2
            ):
                estado.dflash2_sonda_ativa = False
                estado.dflash2_sonda_soma_al = 0
                estado.dflash2_rebaixado = True
                _agendar_cooldown()
                self._total_slots_dflash2_rebaixados_histerese = (
                    int(getattr(self, "_total_slots_dflash2_rebaixados_histerese", 0)) + 1
                )
                return True
            if passos_s < sonda_passos:
                return False
            estado.dflash2_sonda_ativa = False
            estado.dflash2_sonda_soma_al = 0
            if al_min > 0.0 and media_s < al_min:
                estado.dflash2_rebaixado = True
                _agendar_cooldown()
                self._total_slots_dflash2_rebaixados_histerese = (
                    int(getattr(self, "_total_slots_dflash2_rebaixados_histerese", 0)) + 1
                )
                return True
            estado.dflash2_rebaixado = False
            estado.dflash2_passos_slot = passos_s
            self._total_repromocoes_dflash2_sucesso = (
                int(getattr(self, "_total_repromocoes_dflash2_sucesso", 0)) + 1
            )
            return False

        passos = int(getattr(estado, "dflash2_passos_slot", 0)) + 1
        ema_ant = float(getattr(estado, "dflash2_ema_al", DFLASH2_EMA_AL_INICIAL))
        ema_novo = DFLASH2_EMA_AL_PESO_ANT * ema_ant + DFLASH2_EMA_AL_PESO_ATUAL * float(aceitos)
        estado.dflash2_passos_slot = passos
        estado.dflash2_ema_al = ema_novo
        if (
            bool(getattr(self, "_dflash2_sonda_rapida_1passo", False))
            and al_min > 0.0
            and passos == 1
            and int(aceitos) <= 2
        ):
            if not bool(getattr(estado, "dflash2_rebaixado", False)):
                estado.dflash2_rebaixado = True
                _agendar_cooldown()
                self._total_slots_dflash2_rebaixados_histerese = (
                    int(getattr(self, "_total_slots_dflash2_rebaixados_histerese", 0)) + 1
                )
            return True
        if al_min > 0.0 and passos >= passos_min and ema_novo < al_min:
            if not bool(getattr(estado, "dflash2_rebaixado", False)):
                estado.dflash2_rebaixado = True
                _agendar_cooldown()
                self._total_slots_dflash2_rebaixados_histerese = (
                    int(getattr(self, "_total_slots_dflash2_rebaixados_histerese", 0)) + 1
                )
            return True
        if (
            al_min > 0.0
            and not bool(getattr(estado, "dflash2_rebaixado", False))
            and passos >= 2 * passos_min
            and ema_novo >= al_min
            and int(getattr(estado, "dflash2_rebaixamentos_consecutivos", 0)) > 0
        ):
            estado.dflash2_rebaixamentos_consecutivos = 0
        return bool(getattr(estado, "dflash2_rebaixado", False))

    def _invalidar_dflash2_slot(
        self,
        estado: EstadoSlotQwen4,
        *,
        zerar_memoria: bool = False,
        reiniciar_histerese: bool = False,
    ) -> None:
        """Invalida o cache circular DFlash2 de `estado` (fail-safe em reset/Tier 2 RAM/Fork H2H/rollback).

        @param estado Slot cuja coerência de contexto DFlash2 deixou de ser garantida.
        @param zerar_memoria Se `True`, também zera os tensores físicos do cache circular dessa vaga.
        @param reiniciar_histerese Se `True` (reset de slot), também zera `dflash2_passos_slot`/`ema_al`/`rebaixado`.
        @return None
        @llmdoc Quando `MK_QWEN4_DFLASH2=0`, retorna imediatamente após zerar os campos de estado do slot.
        """
        estado.dflash2_valido = False
        estado.dflash2_pos_sinc = 0
        estado.dflash2_pos_base = 0
        estado.dflash2_taps_pend_n = 0
        estado.dflash2_cooldown_mtp = 0
        estado.dflash2_sonda_ativa = False
        estado.dflash2_sonda_soma_al = 0
        if reiniciar_histerese:
            self._reiniciar_histerese_dflash2_slot(estado)
        motor_df = getattr(self, "_dflash2_motor", None)
        if motor_df is not None:
            motor_df.reiniciar_vaga(estado.slot_id, zerar_memoria=zerar_memoria)
        for st_df in getattr(self, "_dflash2_staging", {}).values():
            st_df.ultima_assinatura_bloco = None
            st_df.ultima_chave_params = None
            st_df.ultima_chave_rapida_b1 = None

    def _dflash2_bloco_para_lote(self, tamanho_lote: int) -> int:
        """Retorna a largura de bloco `T` adaptativa DFlash2 (`T=8` em `B<=4` com `L<=32`, `T=4` em `B>=5`)."""
        motor_df = getattr(self, "_dflash2_motor", None)
        max_b_cfg = int(motor_df.config.block_size) if motor_df is not None else T_PASSO_LOOKUP_T8
        if int(tamanho_lote) <= 4:
            return min(T_PASSO_LOOKUP_T8, max_b_cfg)
        return min(T_PASSO_MTP, max_b_cfg)

    def _dflash2_slot_pad(self, trabalhos: Sequence[_TrabalhoQwen4]) -> int:
        """Retorna uma vaga segura do pool DFlash2 para faixas de padding (nunca colide com slots ativos)."""
        motor_df = self._dflash2_motor
        max_v = int(getattr(motor_df, "max_vagas", self.vagas))
        if max_v > self.vagas:
            return int(self.vagas)
        usados = {int(tr.estado.slot_id) for tr in trabalhos if tr.estado is not None}
        for cand in range(max_v - 1, -1, -1):
            if cand not in usados:
                return cand
        return max(0, max_v - 1)

    def _dflash2_elegivel_trabalhos(self, trabalhos: Sequence[_TrabalhoQwen4], t_bloco: int) -> bool:
        """Verifica se TODOS os `trabalhos` têm cache DFlash2 coerente e estão dentro de `MK_QWEN4_DFLASH2_MAX_B`.

        @param trabalhos Trabalhos ativos no passo atual.
        @param t_bloco Largura do bloco DFlash2 (`8` em `B<=4`, `4` em `B>=5`).
        @return `True` se seguro executar Mega-Grafo DFlash2.
        @llmdoc Garante roteamento híbrido adaptativo (`B <= max_b` no DFlash2 `T=8`; `B > max_b` no MTP3 `T=4`)
                e fail-safe 100% lossless em slots restaurados do Tier 2 RAM / Fork H2H ou fronteira `contexto_max`.
        """
        if (
            not getattr(self, "_usar_dflash2", False)
            or getattr(self, "_dflash2_motor", None) is None
        ):
            return False
        if not trabalhos:
            return False
        n_at = len(trabalhos)
        b_ef = 1 if n_at == 1 else self._escolher_bucket_lote(n_at)
        max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_QWEN4_PADRAO))
        if b_ef > max_b_df or (b_ef * int(t_bloco)) > MAX_L_DEC:
            return False
        for tr in trabalhos:
            st = tr.estado
            if st is None or not bool(getattr(st, "dflash2_valido", False)):
                return False
            if bool(getattr(st, "dflash2_rebaixado", False)):
                return False
            if int(getattr(st, "dflash2_pos_sinc", -1)) != int(tr.pos_atual):
                return False
            pos_base = int(getattr(st, "dflash2_pos_base", 0))
            if pos_base < 0 or pos_base > int(tr.pos_atual):
                return False
            if int(tr.pos_atual) + int(t_bloco) > int(self.contexto_max):
                return False
        return True

    def _obter_staging_dflash2(self, B: int, T: int) -> _StagingDFlash2Qwen4:
        """Retorna (alocando uma única vez fora de `inference_mode()`) os buffers pinned de staging para `(B, T)`."""
        chave = (int(B), int(T))
        cache = getattr(self, "_dflash2_staging", None)
        if cache is None:
            cache = {}
            self._dflash2_staging = cache
        existente = cache.get(chave)
        if existente is not None:
            return existente

        t = self.torch
        disp = self._dflash2_motor.dispositivo
        eh_cuda = bool(getattr(disp, "type", str(disp)) == "cuda")

        def _pin(shape: tuple[int, ...], dtype: Any, valor: Any | None = None) -> tuple[Any, Any]:
            try:
                buf = t.empty(shape, dtype=dtype, pin_memory=eh_cuda)
            except (RuntimeError, TypeError):
                buf = t.empty(shape, dtype=dtype)
            if valor is not None:
                buf.fill_(valor)
            return buf, buf.numpy()

        with t.inference_mode(False), t.no_grad():
            h_slot_ids, np_slot_ids = _pin((B,), t.int32, 0)
            h_temps, np_temps = _pin((B,), t.float32, 0.0)
            h_greedy_mask, np_greedy_mask = _pin((B,), t.int32, 1)
            h_top_p, np_top_p = _pin((B,), t.float32, 1.0)
            h_top_k, np_top_k = _pin((B,), t.int32, 0)
            h_min_p, np_min_p = _pin((B,), t.float32, 0.0)
            h_ancora_ini, np_ancora_ini = _pin((B,), t.int32, 0)
            h_pos_bloco_ini, np_pos_bloco_ini = _pin((B,), t.int32, 0)
            h_pos_ctx_ini, np_pos_ctx_ini = _pin((B,), t.int32, 0)
            h_n_acc_ini, np_n_acc_ini = _pin((B,), t.int32, 0)
            n_bt = int(B) * int(T)
            h_pacote_d2h, _ = _pin((2 * n_bt + int(B) + 2,), t.int32, 0)
            h_tokens_aceitos = h_pacote_d2h[:n_bt].view(B, T)
            h_tokens_aceitos.fill_(-1)
            np_tokens_aceitos = h_tokens_aceitos.numpy()
            h_ids_bloco_out = h_pacote_d2h[n_bt : 2 * n_bt].view(B, T)
            np_ids_bloco_out = h_ids_bloco_out.numpy()
            h_num_aceitos = h_pacote_d2h[2 * n_bt : 2 * n_bt + int(B)]
            h_num_aceitos.fill_(1)
            np_num_aceitos = h_num_aceitos.numpy()
            h_erro_verif = h_pacote_d2h[2 * n_bt + int(B) : 2 * n_bt + int(B) + 1]
            np_erro_verif = h_erro_verif.numpy()
            h_erro_topk = h_pacote_d2h[2 * n_bt + int(B) + 1 : 2 * n_bt + int(B) + 2]
            np_erro_topk = h_erro_topk.numpy()

        st_df = _StagingDFlash2Qwen4(
            B=int(B),
            T=int(T),
            h_slot_ids=h_slot_ids,
            np_slot_ids=np_slot_ids,
            h_temps=h_temps,
            np_temps=np_temps,
            h_greedy_mask=h_greedy_mask,
            np_greedy_mask=np_greedy_mask,
            h_top_p=h_top_p,
            np_top_p=np_top_p,
            h_top_k=h_top_k,
            np_top_k=np_top_k,
            h_min_p=h_min_p,
            np_min_p=np_min_p,
            h_ancora_ini=h_ancora_ini,
            np_ancora_ini=np_ancora_ini,
            h_pos_bloco_ini=h_pos_bloco_ini,
            np_pos_bloco_ini=np_pos_bloco_ini,
            h_pos_ctx_ini=h_pos_ctx_ini,
            np_pos_ctx_ini=np_pos_ctx_ini,
            h_n_acc_ini=h_n_acc_ini,
            np_n_acc_ini=np_n_acc_ini,
            h_tokens_aceitos=h_tokens_aceitos,
            np_tokens_aceitos=np_tokens_aceitos,
            h_num_aceitos=h_num_aceitos,
            np_num_aceitos=np_num_aceitos,
            mv_num_aceitos=memoryview(np_num_aceitos),
            h_erro_verif=h_erro_verif,
            np_erro_verif=np_erro_verif,
            mv_erro_verif=memoryview(np_erro_verif),
            h_ids_bloco_out=h_ids_bloco_out,
            np_ids_bloco_out=np_ids_bloco_out,
            h_erro_topk=h_erro_topk,
            np_erro_topk=np_erro_topk,
            mv_erro_topk=memoryview(np_erro_topk),
            h_pacote_d2h=h_pacote_d2h,
        )
        cache[chave] = st_df
        return st_df

    def _dflash2_staging_params_e_uniforms(
        self,
        B: int,
        T: int,
        trabalhos: Sequence[_TrabalhoQwen4],
        slot_pad: int,
        *,
        gerar_uniforms: bool = True,
    ) -> tuple[_StagingDFlash2Qwen4, Any, Any, bool]:
        """Atualiza os buffers device estáticos de `gbuf`/`vbuf` com zero alocações e fast-path O(1) em estado estacionário."""
        t = self.torch
        motor_df = self._dflash2_motor
        st_df = self._obter_staging_dflash2(B, T)
        gbuf = motor_df.obter_buffers_grafo(B, T)
        vbuf = motor_df.obter_buffers_verificacao(B, T)
        nb = bool(getattr(motor_df.dispositivo, "type", str(motor_df.dispositivo)) == "cuda")
        n_at = len(trabalhos)

        # Fast-path O(1) para `B == 1` estacionário: evita alocar 6 listas e 6 tuplas a cada passo.
        if B == 1 and n_at == 1:
            tr0 = trabalhos[0]
            assert tr0.estado is not None
            chave_b1 = (
                int(tr0.estado.slot_id),
                float(tr0.temperatura),
                float(tr0.top_p),
                int(getattr(tr0, "top_k", 0)),
                float(getattr(tr0, "min_p", 0.0)),
            )
            if st_df.ultima_chave_rapida_b1 == chave_b1:
                algum_temp = st_df.ultimo_algum_temp
                if gerar_uniforms and algum_temp:
                    with t.inference_mode(False), t.no_grad():
                        gbuf.uniforms_dev.uniform_(0.0, 1.0)
                        vbuf.uniforms_verif_dev.uniform_(0.0, 1.0)
                return st_df, gbuf, vbuf, algum_temp

        slots_l: list[int] = []
        temps_l: list[float] = []
        gmask_l: list[int] = []
        top_p_l: list[float] = []
        top_k_l: list[int] = []
        min_p_l: list[float] = []
        algum_temp = False

        for r in range(B):
            if r < n_at:
                tr = trabalhos[r]
                assert tr.estado is not None
                eh_t = bool(tr.temperatura > 0.0 and tr.top_p > 0.0)
                if eh_t:
                    algum_temp = True
                slots_l.append(int(tr.estado.slot_id))
                temps_l.append(float(tr.temperatura) if eh_t else 0.0)
                gmask_l.append(0 if eh_t else 1)
                top_p_l.append(float(tr.top_p) if eh_t else 1.0)
                top_k_l.append(int(getattr(tr, "top_k", 0)) if eh_t else 0)
                min_p_l.append(float(getattr(tr, "min_p", 0.0)) if eh_t else 0.0)
            else:
                slots_l.append(int(slot_pad))
                temps_l.append(0.0)
                gmask_l.append(1)
                top_p_l.append(1.0)
                top_k_l.append(0)
                min_p_l.append(0.0)

        chave_params = (
            tuple(slots_l),
            tuple(temps_l),
            tuple(gmask_l),
            tuple(top_p_l),
            tuple(top_k_l),
            tuple(min_p_l),
        )
        with t.inference_mode(False), t.no_grad():
            if st_df.ultima_chave_params != chave_params:
                st_df.np_slot_ids[:] = slots_l
                st_df.np_temps[:] = temps_l
                st_df.np_greedy_mask[:] = gmask_l
                st_df.np_top_p[:] = top_p_l
                st_df.np_top_k[:] = top_k_l
                st_df.np_min_p[:] = min_p_l
                gbuf.slot_ids_dev.copy_(st_df.h_slot_ids, non_blocking=nb)
                gbuf.temps_dev.copy_(st_df.h_temps, non_blocking=nb)
                gbuf.greedy_mask_dev.copy_(st_df.h_greedy_mask, non_blocking=nb)
                vbuf.top_p_dev.copy_(st_df.h_top_p, non_blocking=nb)
                vbuf.top_k_dev.copy_(st_df.h_top_k, non_blocking=nb)
                vbuf.min_p_dev.copy_(st_df.h_min_p, non_blocking=nb)
                st_df.ultima_chave_params = chave_params
            st_df.ultimo_algum_temp = algum_temp
            if B == 1 and n_at == 1:
                tr0 = trabalhos[0]
                assert tr0.estado is not None
                st_df.ultima_chave_rapida_b1 = (
                    int(tr0.estado.slot_id),
                    float(tr0.temperatura),
                    float(tr0.top_p),
                    int(getattr(tr0, "top_k", 0)),
                    float(getattr(tr0, "min_p", 0.0)),
                )
            else:
                st_df.ultima_chave_rapida_b1 = None
            if gerar_uniforms and algum_temp:
                # Geração RNG 100% in-place na GPU (0 alocações, 0 H2D DMA).
                gbuf.uniforms_dev.uniform_(0.0, 1.0)
                vbuf.uniforms_verif_dev.uniform_(0.0, 1.0)
        return st_df, gbuf, vbuf, algum_temp

    def _dflash2_propor_inicial_lote(
        self,
        B: int,
        T: int,
        trabalhos: Sequence[_TrabalhoQwen4],
        slot_pad: int,
    ) -> list[list[int]]:
        """Propõe o bloco inicial (`n_acc=0`) diretamente em `gbuf` usando buffers pinned estáticos (0 `t.tensor`)."""
        t = self.torch
        motor_df = self._dflash2_motor
        st_df, gbuf, _vbuf, algum_temp = self._dflash2_staging_params_e_uniforms(
            B, T, trabalhos, slot_pad, gerar_uniforms=False
        )
        nb = bool(getattr(motor_df.dispositivo, "type", str(motor_df.dispositivo)) == "cuda")
        n_at = len(trabalhos)

        for r in range(B):
            if r < n_at:
                tr = trabalhos[r]
                pos_base_r = int(getattr(tr.estado, "dflash2_pos_base", 0)) if tr.estado is not None else 0
                pos_rel_r = int(tr.pos_atual) - pos_base_r
                if pos_rel_r < 0:
                    raise ValueError(
                        f"negative DFlash2 pos_relativa ({pos_rel_r}) in _dflash2_propor_inicial_lote "
                        f"(pos_atual={tr.pos_atual}, pos_base={pos_base_r})."
                    )
                st_df.np_ancora_ini[r] = int(tr.tok_atual)
                st_df.np_pos_bloco_ini[r] = pos_rel_r
                st_df.np_pos_ctx_ini[r] = pos_rel_r
            else:
                st_df.np_ancora_ini[r] = 0
                st_df.np_pos_bloco_ini[r] = 0
                st_df.np_pos_ctx_ini[r] = 0
            st_df.np_n_acc_ini[r] = 0

        with t.inference_mode(False), t.no_grad():
            gbuf.ids_ancora_dev.copy_(st_df.h_ancora_ini, non_blocking=nb)
            gbuf.pos_bloco_dev.copy_(st_df.h_pos_bloco_ini, non_blocking=nb)
            gbuf.pos_ctx_dev.copy_(st_df.h_pos_ctx_ini, non_blocking=nb)
            gbuf.n_acc_dev.copy_(st_df.h_n_acc_ini, non_blocking=nb)
            if algum_temp:
                gbuf.uniforms_dev.uniform_(0.0, 1.0)
            motor_df.executar_passo_rascunho_hip(
                B,
                T,
                usar_grafo=True,
                copiar_entradas=False,
                atualizar_ctx=True,
            )
            st_df.h_ids_bloco_out.copy_(gbuf.ids_bloco_out, non_blocking=nb)
            st_df.h_erro_topk.copy_(gbuf.erro_topk, non_blocking=nb)
            if nb:
                t.cuda.current_stream().synchronize()

        if int(st_df.np_erro_topk[0]) != 0:
            raise RuntimeError(
                "Numerical failure (NaN/+Inf) detected in mk_dflash2_lm_head_poda2_topk16_bf16 in the initial DFlash2 step."
            )
        blocos = [[int(v) for v in st_df.np_ids_bloco_out[r].tolist()] for r in range(n_at)]
        for r in range(n_at):
            tr = trabalhos[r]
            tr.dflash2_bloco_ids = blocos[r]
            tr.dflash2_cand_ids = None
            tr.dflash2_q_probs = None
        return blocos

    def _corpo_megagrafo_dflash2_b1(
        self, T: int, eh_longo: bool, eh_greedy: bool = False
    ) -> None:
        """Corpo do Mega-Grafo único DFlash2 `B = 1` (`T = 8`): Target -> Verify GPU -> Commit -> DFlash2 Draft ABI v4.

        @param T Largura do bloco DFlash2 (`8`).
        @param eh_longo `True` para QSA esparso Radix Top-512 (`> 2048`).
        @param eh_greedy Se `True` (`T = 0.0`), usa `lm_head_poda2` INT8 exato + `verificar_greedy_hip` (`-190 µs`);
                         se `False` (`T > 0`), mantém `lm_head_logits_bf16` completos + `verificar_bloco_hip` (`δ = 0`).
        @return None
        @llmdoc 100% GPU + 100% HIP Graph + 0 sync intermediário + 1 único D2H empacotado:
                - Greedy (`eh_greedy=True`): `usar_logits_hip=False` (`mk_q4_lm_head_poda2_argmax_bf16`) ->
                  `mk_dflash2_verificar_greedy_dev` (100% bit-exato ao BF16, 0 leitura de logits BF16);
                - Estocástico (`eh_greedy=False`): `usar_logits_hip=True` (`mk_q4_lm_head_logits_lote_bf16`) ->
                  `mk_dflash2_verificar_bloco_dev` (Leviathan / Sun et al. `δ = 0`).
        """
        t = self.torch
        lib_dec = self._lib_dec
        motor_df = self._dflash2_motor
        gbuf = motor_df.obter_buffers_grafo(1, T)
        vbuf = motor_df.obter_buffers_verificacao(1, T)
        stream = t.cuda.current_stream().cuda_stream
        zero_copia_taps = int(gbuf.T_max_ctx) == int(T)
        taps_dest = gbuf.taps_aceitos_dev if zero_copia_taps else self._buf_dflash2_taps_b1[:T]
        usar_greedy_poda2 = bool(eh_greedy and hasattr(motor_df, "verificar_greedy_hip"))
        usar_poda2_topk_df = (not usar_greedy_poda2) and (T <= self._limites.qwen4_poda2_topk_max_l)

        kwargs_df_b1: dict[str, Any] = {
            "usar_logits_hip": (not usar_greedy_poda2) and (not usar_poda2_topk_df),
            "taps_dflash2_dest": taps_dest,
        }
        if usar_poda2_topk_df:
            kwargs_df_b1["pular_lm_head"] = True
        self._corpo_target_decode_rapido(0, T, eh_longo, False, **kwargs_df_b1)
        if usar_poda2_topk_df:
            poda2 = self._lm_head_poda2
            if (
                lib_dec.mk_q4_lm_head_poda2_topk_logits_bf16(
                    self._buf_hc_mixed[:T].data_ptr(),
                    self.pesos_gpu["lm_head.weight"].data_ptr(),
                    poda2["q8"].data_ptr(),
                    poda2["escala"].data_ptr(),
                    poda2["cota"].data_ptr(),
                    self._buf_poda_tile_sup.data_ptr(),
                    self._buf_poda_wave_lmax.data_ptr(),
                    self._buf_poda_cand_tiles.data_ptr(),
                    self._buf_poda_cand_cnt.data_ptr(),
                    self._buf_logits_lote_bf16.data_ptr(),
                    0,
                    self._buf_slot_id_b1_gpu.data_ptr(),
                    0,
                    vbuf.top_k_dev.data_ptr(),
                    gbuf.greedy_mask_dev.data_ptr(),
                    self._buf_presenca_bits_gpu.data_ptr(),
                    gbuf.ids_bloco_out.data_ptr(),
                    0,
                    T,
                    1,
                    self._buf_pp_b1_gpu.data_ptr(),
                    1,
                    T,
                    int(self.vagas),
                    VOCAB_QWEN4,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_lm_head_poda2_topk_logits_bf16 (Mega-Graph DFlash2 B=1) failed")

        pos_df_buf = getattr(self, "_buf_dflash2_pos_atual", None)
        pos_bloco_atual_df = pos_df_buf[:1] if pos_df_buf is not None else self._buf_pos_gpu
        with t.inference_mode(False), t.no_grad():
            if usar_greedy_poda2:
                motor_df.verificar_greedy_hip(
                    self._buf_alvos_i32_gpu[:T],
                    B=1,
                    T=T,
                    linhas_invalidas_dev=self._buf_linhas_invalidas_gpu[:T],
                    ids_bloco_draft=gbuf.ids_bloco_out,
                    pos_bloco_atual_dev=pos_bloco_atual_df,
                    tokens_aceitos_out=vbuf.tokens_aceitos_out,
                    num_aceitos_out=self._buf_aceitos_b1_gpu,
                    ids_ancora_prox_out=gbuf.ids_ancora_dev,
                    pos_ctx_prox_out=gbuf.pos_ctx_dev,
                    pos_bloco_prox_out=gbuf.pos_bloco_dev,
                    n_acc_prox_out=gbuf.n_acc_dev,
                    erro_verif_out=vbuf.erro_verif_out,
                    stream_ptr=stream,
                )
            else:
                if (
                    not usar_poda2_topk_df
                    and (lib_dec.mk_q4_aplicar_presence_penalty_lote_bf16(
                        self._buf_logits_lote_bf16.data_ptr(),
                        0,
                        self._buf_presenca_bits_gpu.data_ptr(),
                        gbuf.ids_bloco_out.data_ptr(),
                        0,
                        self._buf_slot_id_b1_gpu.data_ptr(),
                        self._buf_pp_b1_gpu.data_ptr(),
                        1,
                        T,
                        int(self.vagas),
                        VOCAB_QWEN4,
                        stream,
                    )
                    != 0)
                ):
                    raise RuntimeError("mk_q4_aplicar_presence_penalty_lote_bf16 (Mega-Graph DFlash2 B=1) failed")
                motor_df.verificar_bloco_hip(
                    self._buf_logits_lote_bf16[:T],
                    B=1,
                    T=T,
                    ids_bloco_draft=gbuf.ids_bloco_out,
                    cand_ids_draft=gbuf.cand_ids_out,
                    q_probs_draft=gbuf.q_probs_out,
                    temps_dev=gbuf.temps_dev,
                    top_p_dev=vbuf.top_p_dev,
                    top_k_dev=vbuf.top_k_dev,
                    min_p_dev=vbuf.min_p_dev,
                    greedy_mask_dev=gbuf.greedy_mask_dev,
                    uniforms_verif_dev=vbuf.uniforms_verif_dev,
                    pos_bloco_atual_dev=pos_bloco_atual_df,
                    tokens_aceitos_out=vbuf.tokens_aceitos_out,
                    num_aceitos_out=self._buf_aceitos_b1_gpu,
                    ids_ancora_prox_out=gbuf.ids_ancora_dev,
                    pos_ctx_prox_out=gbuf.pos_ctx_dev,
                    pos_bloco_prox_out=gbuf.pos_bloco_dev,
                    n_acc_prox_out=gbuf.n_acc_dev,
                    erro_verif_out=vbuf.erro_verif_out,
                    modo_verif=1,
                    stream_ptr=stream,
                )
                if (
                    (lib_dec.mk_q4_marcar_presenca_aceitos_lote(
                        vbuf.tokens_aceitos_out.data_ptr(),
                        self._buf_aceitos_b1_gpu.data_ptr(),
                        self._buf_slot_id_b1_gpu.data_ptr(),
                        self._buf_presenca_bits_gpu.data_ptr(),
                        1,
                        T,
                        T,
                        int(self.vagas),
                        VOCAB_QWEN4,
                        stream,
                    )
                    != 0)
                ):
                    raise RuntimeError("mk_q4_marcar_presenca_aceitos_lote (Mega-Graph DFlash2 B=1) failed")

            if (
                lib_dec.mk_q4_commit_conv_e_marcar_replay_batched(
                    self._buf_ple_conv_ptrs_b1_gpu.data_ptr(),
                    self._buf_ent_ple_conv.data_ptr(),
                    self._buf_gdn_conv_ptrs_b1_gpu.data_ptr(),
                    self._buf_qkvzba_gdn_all.data_ptr(),
                    self._buf_aceitos_b1_gpu.data_ptr(),
                    self._buf_slot_id_b1_gpu.data_ptr(),
                    self._dev_gdn_replay_n.data_ptr(),
                    self._dev_gdn_buf_idx.data_ptr(),
                    1,
                    int(self._buf_qkvzba_gdn_all.shape[1]),
                    GDN_QKVZBA_QWEN4,
                    int(getattr(self, "_gdn_replay_n_vagas", self.vagas + 1)),
                    1,
                    T,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_commit_conv_e_marcar_replay_batched (Mega-Graph DFlash2 B=1) failed")

            if not zero_copia_taps:
                gbuf.taps_aceitos_dev[:T].copy_(taps_dest)

            emb_w, lm_w = motor_df._resolver_tabelas_alvo(None, None)
            motor_df._executar_corpo_passo_hip(
                1, T, gbuf, emb_w, lm_w, atualizar_ctx=True, stream_ptr=stream
            )
            pacote_d2h = getattr(vbuf, "pacote_d2h_dev", None)
            if pacote_d2h is not None and hasattr(motor_df, "empacotar_d2h_hip"):
                motor_df.empacotar_d2h_hip(
                    vbuf.tokens_aceitos_out,
                    self._buf_aceitos_b1_gpu,
                    vbuf.erro_verif_out,
                    gbuf.ids_bloco_out,
                    gbuf.erro_topk,
                    pacote_d2h,
                    B=1,
                    T=T,
                    stream_ptr=stream,
                )

    def _executar_megagrafo_dflash2_b1(
        self, s: int, T: int, eh_longo: bool, *, eh_greedy: bool = False
    ) -> None:
        """Executa o Mega-Grafo único DFlash2 `B = 1` via HIP Graph (separado em greedy `poda2` e `temp > 0`)."""
        t = self.torch
        self._sincronizar_ptrs_slot_b1(s)
        chave = (int(T), bool(eh_longo), bool(eh_greedy))
        grafos = getattr(self, "_grafos_megagrafo_dflash2_b1", None)
        if grafos is None:
            grafos = {}
            self._grafos_megagrafo_dflash2_b1 = grafos
        grafo = grafos.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo([s])
            self._total_passos_megagrafo_dflash2 = int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1
            return


        motor_df = self._dflash2_motor
        gbuf = motor_df.obter_buffers_grafo(1, T)
        slot_pad_df = self.vagas if int(getattr(motor_df, "max_vagas", self.vagas)) > self.vagas else None
        self._garantir_gdn_comitado_slots([s])
        with t.inference_mode(False), t.no_grad():
            bkp_s = [self.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"][s].clone() for c in CAMADAS_GDN_QWEN4]
            bkp_h = [self.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"][s].clone() for c in CAMADAS_GDN_QWEN4]
            bkp_ple = self.estados_gpu["model.layers.1.ple.ple_conv_state"][s].clone()
            buf_pres_df = self._buf_presenca_bits_gpu
            bkp_pres_df = (
                buf_pres_df[s].clone()
                if 0 <= s < int(buf_pres_df.shape[0])
                else None
            )
            dev_rep_n = getattr(self, "_dev_gdn_replay_n", None)
            dev_rep_b = getattr(self, "_dev_gdn_buf_idx", None)
            bkp_rep_n = dev_rep_n.clone() if dev_rep_n is not None else None
            bkp_rep_b = dev_rep_b.clone() if dev_rep_b is not None else None
            bkp_sujos = set(getattr(self, "_gdn_replay_sujo_slots", set()))
            bkp_ids_blk = gbuf.ids_bloco_out.clone()
            bkp_cands = gbuf.cand_ids_out.clone()
            bkp_qprobs = gbuf.q_probs_out.clone()
            bkp_slot_df = gbuf.slot_ids_dev.clone()
            bkp_kv = None
            if slot_pad_df is not None:
                gbuf.slot_ids_dev.fill_(slot_pad_df)
            elif hasattr(motor_df, "k_cache") and hasattr(motor_df, "v_cache"):
                bkp_kv = (motor_df.k_cache[:, s].clone(), motor_df.v_cache[:, s].clone())

        def _restaurar_bkp(*, incluir_slot_df: bool = False) -> None:
            with t.inference_mode(False), t.no_grad():
                for idx_c, c in enumerate(CAMADAS_GDN_QWEN4):
                    self.estados_gpu[f"model.layers.{c}.linear_attn.estado_S"][s].copy_(bkp_s[idx_c])
                    self.estados_gpu[f"model.layers.{c}.linear_attn.conv_state"][s].copy_(bkp_h[idx_c])
                self.estados_gpu["model.layers.1.ple.ple_conv_state"][s].copy_(bkp_ple)
                if bkp_pres_df is not None:
                    buf_pres_df[s].copy_(bkp_pres_df)
                if dev_rep_n is not None and bkp_rep_n is not None:
                    dev_rep_n.copy_(bkp_rep_n)
                if dev_rep_b is not None and bkp_rep_b is not None:
                    dev_rep_b.copy_(bkp_rep_b)
                self._gdn_replay_sujo_slots = set(bkp_sujos)
                gbuf.ids_bloco_out.copy_(bkp_ids_blk)
                gbuf.cand_ids_out.copy_(bkp_cands)
                gbuf.q_probs_out.copy_(bkp_qprobs)
                if incluir_slot_df:
                    gbuf.slot_ids_dev.copy_(bkp_slot_df)
                    if bkp_kv is not None:
                        motor_df.k_cache[:, s].copy_(bkp_kv[0])
                        motor_df.v_cache[:, s].copy_(bkp_kv[1])

        restaurar_bkp = _restaurar_bkp
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                self._corpo_megagrafo_dflash2_b1(T, eh_longo, eh_greedy=eh_greedy)
                restaurar_bkp(incluir_slot_df=False)
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                self._corpo_megagrafo_dflash2_b1(T, eh_longo, eh_greedy=eh_greedy)
        cur_stream.wait_stream(s_cap)
        restaurar_bkp(incluir_slot_df=True)
        grafos[chave] = g
        self._log(
            f"[engine-q4] Single DFlash2 B=1 Mega-Graph captured (T={T}, longo={eh_longo}, "
            f"greedy={eh_greedy}; total={len(grafos)})."
        )
        g.replay()
        self._registrar_gdn_replay_sujo([s])
        self._total_passos_megagrafo_dflash2 = int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1

    def _corpo_megagrafo_dflash2_lote(
        self, B: int, T: int, eh_longo: bool, eh_greedy: bool = False
    ) -> None:
        """Corpo do Mega-Grafo único DFlash2 Lote `(B, T)` (`B=2..4 T=8`, `L<=32`): Target -> Verify -> Commit -> Draft."""
        t = self.torch
        lib_dec = self._lib_dec
        motor_df = self._dflash2_motor
        L = B * T
        gbuf = motor_df.obter_buffers_grafo(B, T)
        vbuf = motor_df.obter_buffers_verificacao(B, T)
        stream = t.cuda.current_stream().cuda_stream
        zero_copia_taps = int(gbuf.T_max_ctx) == int(T)
        taps_dest = gbuf.taps_aceitos_dev if zero_copia_taps else self._buf_dflash2_taps_lote[:L]
        ids_ple_buf = self._buf_dflash2_ids_ple_ext_lote_t8 if T == T_PASSO_LOOKUP_T8 else None
        ent_ple_buf = self._buf_dflash2_ent_ple_conv_lote_t8 if T == T_PASSO_LOOKUP_T8 else None
        usar_greedy_poda2 = bool(eh_greedy and hasattr(motor_df, "verificar_greedy_hip"))
        usar_poda2_topk_df = (not usar_greedy_poda2) and (L <= self._limites.qwen4_poda2_topk_max_l)

        self._corpo_target_lote_rapido(
            B,
            eh_longo,
            T=T,
            usar_logits_hip=(not usar_greedy_poda2) and (not usar_poda2_topk_df),
            taps_dflash2_dest=taps_dest,
            ids_ple_ext_buf=ids_ple_buf,
            ent_ple_conv_buf=ent_ple_buf,
            com_argmax=usar_greedy_poda2,
        )
        if usar_poda2_topk_df:
            poda2 = self._lm_head_poda2
            if (
                lib_dec.mk_q4_lm_head_poda2_topk_logits_bf16(
                    self._buf_mixed_final_lote[:L].data_ptr(),
                    self.pesos_gpu["lm_head.weight"].data_ptr(),
                    poda2["q8"].data_ptr(),
                    poda2["escala"].data_ptr(),
                    poda2["cota"].data_ptr(),
                    self._buf_poda_tile_sup.data_ptr(),
                    self._buf_poda_wave_lmax.data_ptr(),
                    self._buf_poda_cand_tiles.data_ptr(),
                    self._buf_poda_cand_cnt.data_ptr(),
                    self._buf_logits_lote_bf16.data_ptr(),
                    0,
                    self._buf_slot_ids_lote_gpu.data_ptr(),
                    0,
                    vbuf.top_k_dev.data_ptr(),
                    gbuf.greedy_mask_dev.data_ptr(),
                    self._buf_presenca_bits_gpu.data_ptr(),
                    gbuf.ids_bloco_out.data_ptr(),
                    0,
                    T,
                    1,
                    self._buf_pp_lote_gpu.data_ptr(),
                    B,
                    T,
                    int(self.vagas),
                    VOCAB_QWEN4,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_lm_head_poda2_topk_logits_bf16 (Mega-Graph DFlash2 batch) failed")

        pos_df_buf = getattr(self, "_buf_dflash2_pos_atual", None)
        pos_bloco_atual_df = pos_df_buf[:B] if pos_df_buf is not None else self._buf_pos_lote_gpu[:B]
        with t.inference_mode(False), t.no_grad():
            if usar_greedy_poda2:
                motor_df.verificar_greedy_hip(
                    self._buf_alvos_i32_gpu[:L],
                    B=B,
                    T=T,
                    linhas_invalidas_dev=self._buf_linhas_invalidas_gpu[:L],
                    ids_bloco_draft=gbuf.ids_bloco_out,
                    pos_bloco_atual_dev=pos_bloco_atual_df,
                    tokens_aceitos_out=vbuf.tokens_aceitos_out,
                    num_aceitos_out=self._buf_aceitos_lote_gpu[:B],
                    ids_ancora_prox_out=gbuf.ids_ancora_dev,
                    pos_ctx_prox_out=gbuf.pos_ctx_dev,
                    pos_bloco_prox_out=gbuf.pos_bloco_dev,
                    n_acc_prox_out=gbuf.n_acc_dev,
                    erro_verif_out=vbuf.erro_verif_out,
                    stream_ptr=stream,
                )
            else:
                if (
                    not usar_poda2_topk_df
                    and (lib_dec.mk_q4_aplicar_presence_penalty_lote_bf16(
                        self._buf_logits_lote_bf16.data_ptr(),
                        0,
                        self._buf_presenca_bits_gpu.data_ptr(),
                        gbuf.ids_bloco_out.data_ptr(),
                        0,
                        self._buf_slot_ids_lote_gpu.data_ptr(),
                        self._buf_pp_lote_gpu.data_ptr(),
                        B,
                        T,
                        int(self.vagas),
                        VOCAB_QWEN4,
                        stream,
                    )
                    != 0)
                ):
                    raise RuntimeError("mk_q4_aplicar_presence_penalty_lote_bf16 (Mega-Graph DFlash2 batch) failed")
                motor_df.verificar_bloco_hip(
                    self._buf_logits_lote_bf16[:L],
                    B=B,
                    T=T,
                    ids_bloco_draft=gbuf.ids_bloco_out,
                    cand_ids_draft=gbuf.cand_ids_out,
                    q_probs_draft=gbuf.q_probs_out,
                    temps_dev=gbuf.temps_dev,
                    top_p_dev=vbuf.top_p_dev,
                    top_k_dev=vbuf.top_k_dev,
                    min_p_dev=vbuf.min_p_dev,
                    greedy_mask_dev=gbuf.greedy_mask_dev,
                    uniforms_verif_dev=vbuf.uniforms_verif_dev,
                    pos_bloco_atual_dev=pos_bloco_atual_df,
                    tokens_aceitos_out=vbuf.tokens_aceitos_out,
                    num_aceitos_out=self._buf_aceitos_lote_gpu[:B],
                    ids_ancora_prox_out=gbuf.ids_ancora_dev,
                    pos_ctx_prox_out=gbuf.pos_ctx_dev,
                    pos_bloco_prox_out=gbuf.pos_bloco_dev,
                    n_acc_prox_out=gbuf.n_acc_dev,
                    erro_verif_out=vbuf.erro_verif_out,
                    modo_verif=1,
                    stream_ptr=stream,
                )
                if (
                    (lib_dec.mk_q4_marcar_presenca_aceitos_lote(
                        vbuf.tokens_aceitos_out.data_ptr(),
                        self._buf_aceitos_lote_gpu.data_ptr(),
                        self._buf_slot_ids_lote_gpu.data_ptr(),
                        self._buf_presenca_bits_gpu.data_ptr(),
                        B,
                        T,
                        T,
                        int(self.vagas),
                        VOCAB_QWEN4,
                        stream,
                    )
                    != 0)
                ):
                    raise RuntimeError("mk_q4_marcar_presenca_aceitos_lote (Mega-Graph DFlash2 batch) failed")

            ent_ple_commit = (
                self._buf_dflash2_ent_ple_conv_lote_t8
                if T == T_PASSO_LOOKUP_T8
                else self._buf_ent_ple_conv_lote
            )
            l_cap_commit = int(self._buf_qkvzba_gdn_lote_all.shape[1])
            if (
                lib_dec.mk_q4_commit_conv_e_marcar_replay_batched(
                    self._buf_ple_conv_ptrs_lote_gpu.data_ptr(),
                    ent_ple_commit.data_ptr(),
                    self._buf_gdn_conv_ptrs_lote_gpu.data_ptr(),
                    self._buf_qkvzba_gdn_lote_all.data_ptr(),
                    self._buf_aceitos_lote_gpu.data_ptr(),
                    self._buf_slot_ids_lote_gpu.data_ptr(),
                    self._dev_gdn_replay_n.data_ptr(),
                    self._dev_gdn_buf_idx.data_ptr(),
                    self._b_max_lote,
                    l_cap_commit,
                    GDN_QKVZBA_QWEN4,
                    int(getattr(self, "_gdn_replay_n_vagas", self.vagas + 1)),
                    B,
                    T,
                    stream,
                )
                != 0
            ):
                raise RuntimeError("mk_q4_commit_conv_e_marcar_replay_batched (Mega-Graph DFlash2 batch) failed")

            if not zero_copia_taps:
                gbuf.taps_aceitos_dev.view(B, gbuf.T_max_ctx, motor_df.dim_ctx)[:, :T, :].copy_(
                    taps_dest.view(B, T, motor_df.dim_ctx)
                )

            emb_w, lm_w = motor_df._resolver_tabelas_alvo(None, None)
            motor_df._executar_corpo_passo_hip(
                B, T, gbuf, emb_w, lm_w, atualizar_ctx=True, stream_ptr=stream
            )
            pacote_d2h = getattr(vbuf, "pacote_d2h_dev", None)
            if pacote_d2h is not None and hasattr(motor_df, "empacotar_d2h_hip"):
                motor_df.empacotar_d2h_hip(
                    vbuf.tokens_aceitos_out,
                    self._buf_aceitos_lote_gpu[:B],
                    vbuf.erro_verif_out,
                    gbuf.ids_bloco_out,
                    gbuf.erro_topk,
                    pacote_d2h,
                    B=B,
                    T=T,
                    stream_ptr=stream,
                )

    def _executar_megagrafo_dflash2_lote(
        self,
        B: int,
        T: int,
        eh_longo: bool,
        slot_ids: list[int],
        *,
        eh_greedy: bool = False,
    ) -> None:
        """Executa o Mega-Grafo único DFlash2 lote `(B, T)` via HIP Graph (separado em greedy `poda2` e `temp > 0`)."""
        t = self.torch
        chave = (int(B), int(T), bool(eh_longo), bool(eh_greedy))
        grafos = getattr(self, "_grafos_megagrafo_dflash2_lote", None)
        if grafos is None:
            grafos = {}
            self._grafos_megagrafo_dflash2_lote = grafos
        grafo = grafos.get(chave)
        if grafo is not None:
            grafo.replay()
            self._registrar_gdn_replay_sujo(slot_ids)
            self._total_passos_megagrafo_dflash2 = int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1
            return


        motor_df = self._dflash2_motor
        gbuf = motor_df.obter_buffers_grafo(B, T)
        slot_pad_df = self.vagas if int(getattr(motor_df, "max_vagas", self.vagas)) > self.vagas else None
        restaurar = None
        restaurar_df = None
        restaurar = self._backup_slots_gdn_ple(slot_ids)
        with t.inference_mode(False), t.no_grad():
            bkp_ids_blk = gbuf.ids_bloco_out.clone()
            bkp_cands = gbuf.cand_ids_out.clone()
            bkp_qprobs = gbuf.q_probs_out.clone()
            bkp_slot_df = gbuf.slot_ids_dev.clone()
            bkp_kv_l: dict[int, tuple[Any, Any]] = {}
            if slot_pad_df is not None:
                gbuf.slot_ids_dev.fill_(slot_pad_df)
            elif hasattr(motor_df, "k_cache") and hasattr(motor_df, "v_cache"):
                for s_i in set(int(x) for x in slot_ids if 0 <= int(x) < motor_df.max_vagas):
                    bkp_kv_l[s_i] = (motor_df.k_cache[:, s_i].clone(), motor_df.v_cache[:, s_i].clone())

        def _restaurar_df(*, incluir_slot_df: bool = False) -> None:
            with t.inference_mode(False), t.no_grad():
                gbuf.ids_bloco_out.copy_(bkp_ids_blk)
                gbuf.cand_ids_out.copy_(bkp_cands)
                gbuf.q_probs_out.copy_(bkp_qprobs)
                if incluir_slot_df:
                    gbuf.slot_ids_dev.copy_(bkp_slot_df)
                    for s_i, (bk_k, bk_v) in bkp_kv_l.items():
                        motor_df.k_cache[:, s_i].copy_(bk_k)
                        motor_df.v_cache[:, s_i].copy_(bk_v)

        restaurar_df = _restaurar_df
        s_cap = self._stream_captura
        cur_stream = t.cuda.current_stream()
        s_cap.wait_stream(cur_stream)
        with t.cuda.stream(s_cap):
            for _ in range(2):
                self._corpo_megagrafo_dflash2_lote(B, T, eh_longo, eh_greedy=eh_greedy)
                restaurar()
                restaurar_df(incluir_slot_df=False)
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self._pool_grafos, stream=s_cap):
                self._corpo_megagrafo_dflash2_lote(B, T, eh_longo, eh_greedy=eh_greedy)
        cur_stream.wait_stream(s_cap)
        restaurar()
        restaurar_df(incluir_slot_df=True)
        grafos[chave] = g
        self._log(
            f"[engine-q4] Single DFlash2 batch Mega-Graph captured (B={B}, T={T}, longo={eh_longo}, "
            f"greedy={eh_greedy}; total={len(grafos)})."
        )
        g.replay()
        self._registrar_gdn_replay_sujo(slot_ids)
        self._total_passos_megagrafo_dflash2 = int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1

    def _preaquecer_megagrafos_dflash2_startup(self) -> list[tuple[int, int]]:
        """Pré-captura no startup os grafos DFlash2 (draft inicial + Mega-Grafo único `B<=max_b`, curto e longo).

        @return Lista de pares `(B, T)` pré-capturados.
        @llmdoc Elimina 100% da captura preguiçosa na 1ª requisição; zero overhead quando `MK_QWEN4_DFLASH2=0`.
        """
        if not getattr(self, "_usar_dflash2", False) or getattr(self, "_dflash2_motor", None) is None:
            return []
        t = self.torch
        motor_df = self._dflash2_motor
        max_b_df = min(int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_QWEN4_PADRAO)), int(motor_df.max_vagas))
        buckets_df = tuple(b for b in getattr(self, "_buckets_lote", (1,)) if 1 <= b <= max_b_df)
        if 1 not in buckets_df:
            buckets_df = (1,) + buckets_df

        slot_pad_df = self.vagas if int(getattr(motor_df, "max_vagas", self.vagas)) > self.vagas else 0
        s_pad = int(getattr(self, "_slot_pad", 0))
        pares: list[tuple[int, int]] = []
        for b_df in buckets_df:
            t_df = self._dflash2_bloco_para_lote(b_df)
            if (b_df * t_df) > MAX_L_DEC:
                continue
            # Pré-aloca staging pinned fora de `inference_mode()` no startup (evita `hipHostMalloc` síncrono na 1ª req).
            self._obter_staging_dflash2(b_df, t_df)
            motor_df.capturar_grafo(b_df, t_df)
            gbuf = motor_df.obter_buffers_grafo(b_df, t_df)
            vbuf = motor_df.obter_buffers_verificacao(b_df, t_df)
            eh_cuda = bool(getattr(motor_df.dispositivo, "type", str(motor_df.dispositivo)) == "cuda")
            with t.inference_mode(False), t.no_grad():
                gbuf.slot_ids_dev.fill_(slot_pad_df)
                gbuf.temps_dev.zero_()
                gbuf.greedy_mask_dev.fill_(1)
                gbuf.uniforms_dev.fill_(0.5)
                gbuf.ids_bloco_out.fill_(1)
                gbuf.cand_ids_out.copy_(
                    t.arange(gbuf.cand_ids_out.shape[-1], dtype=t.int32, device=gbuf.cand_ids_out.device)
                    .view(1, 1, -1)
                    .expand_as(gbuf.cand_ids_out)
                )
                gbuf.q_probs_out.fill_(1.0 / float(gbuf.q_probs_out.shape[-1]))
                vbuf.top_p_dev.fill_(1.0)
                vbuf.top_k_dev.zero_()
                vbuf.min_p_dev.zero_()
                vbuf.uniforms_verif_dev.fill_(0.5)
                vbuf.erro_verif_out.zero_()
                if getattr(self, "_buf_dflash2_pos_atual", None) is not None:
                    self._buf_dflash2_pos_atual[:b_df].zero_()
                self._buf_pp_b1_gpu.zero_()
                self._buf_pp_lote_gpu[:b_df].zero_()
            if b_df == 1:
                self._buf_pos_gpu.zero_()
                self._buf_mrope_delta_gpu.zero_()
                self._buf_ids_ple_ext_gpu.fill_(EOS_PLE)
                self._buf_ids_target_gpu.zero_()
                for eh_longo_df in (False, True):
                    self._executar_megagrafo_dflash2_b1(0, t_df, eh_longo_df, eh_greedy=True)
                    self._executar_megagrafo_dflash2_b1(0, t_df, eh_longo_df, eh_greedy=False)
            else:
                L_df = b_df * t_df
                if getattr(self, "_buf_pos_lote_gpu", None) is not None:
                    self._buf_ids_target_lote_gpu[:L_df].zero_()
                    if t_df == T_PASSO_LOOKUP_T8 and getattr(self, "_buf_dflash2_ids_ple_ext_lote_t8", None) is not None:
                        self._buf_dflash2_ids_ple_ext_lote_t8[:b_df].fill_(EOS_PLE)
                    elif getattr(self, "_buf_ids_ple_ext_lote_gpu", None) is not None:
                        self._buf_ids_ple_ext_lote_gpu[:b_df].fill_(EOS_PLE)
                    self._buf_pos_lote_gpu[:b_df].zero_()
                    self._buf_mrope_delta_lote_gpu[:b_df].zero_()
                    if getattr(self, "_buf_paginas_lote_gpu", None) is not None:
                        self._buf_paginas_lote_gpu[:b_df, :1].fill_(getattr(self, "_pagina_pad", 0))
                    if getattr(self, "_pin_ple_conv_ptrs_lote_np", None) is not None:
                        self._pin_ple_conv_ptrs_lote_np[:b_df] = self._ple_conv_ptr_por_slot_np[s_pad]
                        self._pin_gdn_conv_ptrs_lote_np[:, :b_df] = self._gdn_conv_ptrs_mat_np[:, s_pad : s_pad + 1]
                        self._pin_gdn_s_ptrs_lote_np[:, :b_df] = self._gdn_s_ptrs_mat_np[:, s_pad : s_pad + 1]
                        self._buf_ple_conv_ptrs_lote_gpu[:b_df].copy_(
                            self._pin_ple_conv_ptrs_lote[:b_df], non_blocking=True
                        )
                        self._buf_gdn_conv_ptrs_lote_gpu[:, :b_df].copy_(
                            self._pin_gdn_conv_ptrs_lote[:, :b_df], non_blocking=True
                        )
                        self._buf_gdn_s_ptrs_lote_gpu[:, :b_df].copy_(
                            self._pin_gdn_s_ptrs_lote[:, :b_df], non_blocking=True
                        )
                    if (
                        getattr(self, "_pin_slot_ids_lote_np", None) is not None
                        and getattr(self, "_buf_slot_ids_lote_gpu", None) is not None
                    ):
                        self._pin_slot_ids_lote_np[0] = s_pad
                        if b_df > 1:
                            self._pin_slot_ids_lote_np[1:b_df] = -1
                        self._buf_slot_ids_lote_gpu[:b_df].copy_(
                            self._pin_slot_ids_lote[:b_df], non_blocking=True
                        )
                for eh_longo_df in (False, True):
                    self._executar_megagrafo_dflash2_lote(b_df, t_df, eh_longo_df, [s_pad], eh_greedy=True)
                    self._executar_megagrafo_dflash2_lote(b_df, t_df, eh_longo_df, [s_pad], eh_greedy=False)

            # Warmup estocástico real (`temp=0.7, top_p=0.95, greedy_mask=0`) no grafo JÁ capturado (0 recaptura!):
            # aquece `uniform_()`, histograma duplo LDS (Fase 1), Block/Leviathan (Fase 2), resíduo (Fase 3) e
            # `seletor_walk` estocástico no startup para eliminar qualquer pico na 1ª requisição `temp > 0`.
            with t.inference_mode(False), t.no_grad():
                gbuf.slot_ids_dev.fill_(slot_pad_df)
                gbuf.temps_dev.fill_(0.7)
                gbuf.greedy_mask_dev.zero_()
                vbuf.top_p_dev.fill_(0.95)
                vbuf.top_k_dev.zero_()
                vbuf.min_p_dev.zero_()
                gbuf.uniforms_dev.uniform_(0.0, 1.0)
                vbuf.uniforms_verif_dev.uniform_(0.0, 1.0)
                gbuf.n_acc_dev.zero_()
                gbuf.pos_bloco_dev.zero_()
                gbuf.pos_ctx_dev.zero_()
                motor_df.executar_passo_rascunho_hip(
                    b_df, t_df, usar_grafo=True, copiar_entradas=False, atualizar_ctx=True
                )
            if b_df == 1:
                self._executar_megagrafo_dflash2_b1(0, t_df, False, eh_greedy=False)
            else:
                self._executar_megagrafo_dflash2_lote(b_df, t_df, False, [s_pad], eh_greedy=False)
            if eh_cuda:
                t.cuda.synchronize()
            with t.inference_mode(False), t.no_grad():
                gbuf.temps_dev.zero_()
                gbuf.greedy_mask_dev.fill_(1)
                vbuf.top_p_dev.fill_(1.0)
                vbuf.erro_verif_out.zero_()
            pares.append((b_df, t_df))
        return pares

    def _enfileirar_d2h_dflash2_qwen4(
        self,
        st_df: _StagingDFlash2Qwen4,
        gbuf: Any,
        vbuf: Any,
        aceitos_base: Any,
        B: int,
        nb: bool,
    ) -> None:
        """Enfileira D2H compacto (<= 280 B) do Mega-Grafo DFlash2 Qwen4 sem slicing por passo.

        @param st_df Staging pinned pré-alocado de `(B, T)`.
        @param gbuf Buffers de grafo do `MotorRascunhoDFlash2HIP`.
        @param vbuf Buffers do verificador GPU.
        @param aceitos_base Tensor device `_buf_aceitos_b1_gpu` ou `_buf_aceitos_lote_gpu`.
        @param B Tamanho do bucket (`1..max_b`).
        @param nb Se `True` (CUDA/HIP), realiza cópias assíncronas `non_blocking=True`.
        @return None
        @llmdoc Cacheia `aceitos_base[:B]` em `st_df` (0 `TensorImpl` temporário) e enfileira D2H logo após
                `grafo.replay()` sem `cuda.Event`.
        """
        if st_df.ref_aceitos_gpu_base is not aceitos_base or st_df.view_aceitos_gpu is None:
            st_df.view_aceitos_gpu = aceitos_base[:B]
            st_df.ref_aceitos_gpu_base = aceitos_base
        t = self.torch
        pacote_gpu = getattr(vbuf, "pacote_d2h_dev", None)
        pacote_host = getattr(st_df, "h_pacote_d2h", None)
        motor_df = getattr(self, "_dflash2_motor", None)
        with t.inference_mode(False), t.no_grad():
            if (
                pacote_gpu is not None
                and pacote_host is not None
                and motor_df is not None
                and hasattr(motor_df, "empacotar_d2h_hip")
            ):
                pacote_host.copy_(pacote_gpu, non_blocking=nb)
            else:
                st_df.h_tokens_aceitos.copy_(vbuf.tokens_aceitos_out, non_blocking=nb)
                st_df.h_num_aceitos.copy_(st_df.view_aceitos_gpu, non_blocking=nb)
                st_df.h_erro_verif.copy_(vbuf.erro_verif_out, non_blocking=nb)
                st_df.h_ids_bloco_out.copy_(gbuf.ids_bloco_out, non_blocking=nb)
                st_df.h_erro_topk.copy_(gbuf.erro_topk, non_blocking=nb)

    def _aguardar_d2h_dflash2_qwen4(self, nb: bool) -> None:
        """Aguarda a stream ativa após D2H do Mega-Grafo DFlash2 Qwen4."""
        if not nb:
            return
        cuda_mod = getattr(self.torch, "cuda", None)
        if cuda_mod is None:
            return
        fn_cur = getattr(cuda_mod, "current_stream", None)
        if callable(fn_cur):
            st_cur = fn_cur()
            if hasattr(st_cur, "synchronize"):
                st_cur.synchronize()
                return
        if hasattr(cuda_mod, "synchronize"):
            cuda_mod.synchronize()

    def _consumir_pacote_dflash2_b1_e_overlap(
        self,
        trab: _TrabalhoQwen4,
        estado: EstadoSlotQwen4,
        T: int,
        entrada_ids: list[int],
        pos_ant: int,
        slot_pad_df: int,
        *,
        algum_temp: bool,
        permitir_overlap: bool,
        ignorar_cancelado: bool = False,
        d2h_ja_enfileirado: bool = False,
    ) -> None:
        """Sincroniza/valida o pacote D2H DFlash2 `B=1`, dispara overlap N+1 antes do Estágio 3 host e finaliza o passo N.

        @param trab Trabalho ativo único (`B = 1`).
        @param estado Slot ativo vinculado a `trab`.
        @param T Largura do bloco DFlash2 (`8`).
        @param entrada_ids Bloco `[T]` enviado no passo N.
        @param pos_ant Posição lógica inicial do passo N.
        @param slot_pad_df Vaga segura de padding DFlash2.
        @param algum_temp Se `True`, requisição usa `temp > 0`.
        @param permitir_overlap Se `True`, dispara `grafo_next.replay()` do passo N+1 antes de extend/lookup/decode.
        @param ignorar_cancelado Se `True` (drenagem), sincroniza estado sem emitir texto quando cancelado.
        @param d2h_ja_enfileirado Se `True`, o D2H já foi enfileirado após `replay()`.
        @return None
        @throws RuntimeError Se `erro_verif != 0` ou `erro_topk != 0`.
        @throws ValueError Se `aceitos` estiver fora de `[1, T]`.
        @llmdoc Ciclo 5D: une histerese adaptativa (`MK_QWEN4_DFLASH2_AL_MIN=3.8`) + Overlap Host-GPU de 1 passo
                + fast-path H2D contíguo de 88 B (`preparar_draft_sync_pos=True`) no Qwen4 `B=1`. Acumula
                `draft_pendente_x` somente durante a janela inicial de avaliação da histerese para garantir
                transição `DFlash2 -> MTP3` 100% sincronizada (`δ = 0`).
        """
        t = self.torch
        s = estado.slot_id
        motor_df = self._dflash2_motor
        st_df = self._obter_staging_dflash2(1, T)
        gbuf = motor_df.obter_buffers_grafo(1, T)
        vbuf = motor_df.obter_buffers_verificacao(1, T)
        nb = bool(getattr(motor_df.dispositivo, "type", str(motor_df.dispositivo)) == "cuda")

        if not d2h_ja_enfileirado:
            self._enfileirar_d2h_dflash2_qwen4(st_df, gbuf, vbuf, self._buf_aceitos_b1_gpu, 1, nb)
        self._aguardar_d2h_dflash2_qwen4(nb)

        if int(st_df.mv_erro_verif[0]) != 0:
            st_df.ultima_assinatura_bloco = None
            raise self._erro_decode_nao_finito(estado)
        if int(st_df.mv_erro_topk[0]) != 0:
            st_df.ultima_assinatura_bloco = None
            raise RuntimeError(
                "Numerical failure (NaN/+Inf) detected in mk_dflash2_lm_head_poda2_topk16_bf16 (Qwen4 B=1)."
            )

        aceitos = int(st_df.mv_num_aceitos[0])
        if not (1 <= aceitos <= T):
            st_df.ultima_assinatura_bloco = None
            raise ValueError(f"aceitos={aceitos} out of [1, {T}] in _executar_passo_dflash2_b1")
        novos_toks: list[int] = st_df.np_tokens_aceitos[0, :aceitos].tolist()
        prox_bloco: list[int] = st_df.np_ids_bloco_out[0].tolist()
        comprometidos = entrada_ids[:aceitos]
        pos_next = pos_ant + aceitos

        al_min = float(getattr(self, "_dflash2_al_min", DFLASH2_AL_MIN_QWEN4_PADRAO))
        passos_min = int(getattr(self, "_dflash2_histerese_passos_min", DFLASH2_HISTERESE_PASSOS_MIN_PADRAO))
        passos_antes = int(getattr(estado, "dflash2_passos_slot", 0))
        estava_em_sonda = bool(getattr(estado, "dflash2_sonda_ativa", False))
        limite_cap_draft = (
            int(getattr(self, "_dflash2_rehabilitar_sonda_passos", DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO))
            if estava_em_sonda
            else passos_min
        )
        if (
            al_min > 0.0
            and passos_antes < limite_cap_draft
            and (int(getattr(estado, "draft_pos_sinc", -1)) + len(estado.draft_pendente_ids)) == pos_ant
        ):
            with t.inference_mode():
                estado.draft_pendente_x.append(self._buf_x_target_final[:aceitos].clone())
            estado.draft_pendente_ids.extend(novos_toks)

        rebaixou = self._atualizar_histerese_dflash2_slot(estado, aceitos)
        if (
            not rebaixou
            and (
                (estava_em_sonda and not bool(getattr(estado, "dflash2_sonda_ativa", False)))
                or (not estava_em_sonda and estado.dflash2_passos_slot >= passos_min)
            )
            and estado.draft_pendente_x
        ):
            estado.draft_pendente_x.clear()
            estado.draft_pendente_ids.clear()

        # Estágio 2: launch-ahead Overlap Host-GPU `B=1` (passo N+1) ANTES de extend/lookup/decode/fila_saida.put!
        voo_lancado = False
        eos_ids = getattr(self, "eos_ids", ())
        sem_eos = not (trab.parar_em_eos and any(tk in eos_ids for tk in novos_toks))
        pode_ov = bool(permitir_overlap
            and not rebaixou
            and not self._tem_pendencia_escalonador(n_ativos=1)
            and not trab.cancelado.is_set()
            and not trab.concluido
            and not trab.parar
            and sem_eos
            and trab.max_tokens > 0
            and len(trab.gerados) + aceitos < trab.max_tokens
            and pos_next + T <= self.contexto_max
            and (len(estado.paginas) << 4) >= pos_next + T
            and not self._precisa_isolar_cow_faixa(estado, pos_next, pos_next + T)
            and getattr(self, "_slot_ptrs_b1_atual", None) == s
            and self._mrope_delta_b1_gpu_val == int(estado.mrope_delta)
            and all(0 <= tk < VOCAB_QWEN4 for tk in prox_bloco))
        if pode_ov:
            pags_min_ov = (min(pos_next + T, self.contexto_max) + PAGINA_QSA - 1) // PAGINA_QSA
            if pags_min_ov > int(getattr(estado, "paginas_min_uso", 0)):
                estado.paginas_min_uso = pags_min_ov
            eh_longo_next = (pos_next + T) > LIMIAR_QSA_FLASH_CAUSAL
            pp_b1_ov_df = float(getattr(trab, "presence_penalty", 0.0))
            eh_greedy_df_ov = (not bool(algum_temp)) and (pp_b1_ov_df == 0.0)
            grafo_next = getattr(self, "_grafos_megagrafo_dflash2_b1", {}).get(
                (int(T), bool(eh_longo_next), eh_greedy_df_ov)
            )
            if grafo_next is not None:
                tentou_replay = False
                try:
                    if aceitos >= 2:
                        tok_m2 = comprometidos[aceitos - 2]
                        tok_m1 = comprometidos[aceitos - 1]
                    else:
                        cache_toks = estado.tokens_em_cache
                        tok_m2 = int(cache_toks[-1]) if cache_toks else EOS_PLE
                        tok_m1 = comprometidos[0]
                    with t.inference_mode():
                        self._sincronizar_buf_paginas_slot(estado)
                        self._enviar_inputs_target_b1(
                            pos_atual=pos_next,
                            mrope_delta=int(estado.mrope_delta),
                            tok_m2=tok_m2,
                            tok_m1=tok_m1,
                            entrada_ids=prox_bloco,
                            preparar_draft_sync_pos=True,
                        )
                    pos_df_buf = getattr(self, "_buf_dflash2_pos_atual", None)
                    if pos_df_buf is not None:
                        st_df.np_pos_bloco_ini[0] = pos_next - int(getattr(estado, "dflash2_pos_base", 0))
                        with t.inference_mode(False), t.no_grad():
                            pos_df_buf[:1].copy_(st_df.h_pos_bloco_ini[:1], non_blocking=nb)
                    if algum_temp:
                        with t.inference_mode(False), t.no_grad():
                            gbuf.uniforms_dev.uniform_(0.0, 1.0)
                            vbuf.uniforms_verif_dev.uniform_(0.0, 1.0)
                    tentou_replay = True
                    grafo_next.replay()
                    self._registrar_gdn_replay_sujo([s])
                    self._enfileirar_d2h_dflash2_qwen4(st_df, gbuf, vbuf, self._buf_aceitos_b1_gpu, 1, nb)
                    self._total_passos_megagrafo_dflash2 = (
                        int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1
                    )
                    self._passos_overlap_dflash2 = int(getattr(self, "_passos_overlap_dflash2", 0)) + 1
                    self._voo_megagrafo_b1 = {
                        "modo": "dflash2",
                        "trab": trab,
                        "estado": estado,
                        "slot_id": int(s),
                        "T": int(T),
                        "eh_longo_mg": bool(eh_longo_next),
                        "entrada_ids": list(prox_bloco),
                        "pos_atual": int(pos_next),
                        "slot_pad_df": int(slot_pad_df),
                        "algum_temp": bool(algum_temp),
                        "d2h_enfileirado": True,
                    }
                    voo_lancado = True
                except Exception as exc:
                    if not tentou_replay and self._eh_erro_prep_overlap_recuperavel(exc):
                        self._voo_megagrafo_b1 = None
                        self._registrar_falha_prep_overlap("dflash2_b1", exc)
                        voo_lancado = False
                    else:
                        if tentou_replay:
                            self._sincronizar_gpu_defensivo()
                        self._voo_megagrafo_b1 = None
                        raise

        # Só materializa `h_alvo_ultimo` quando não há passo N+1 DFlash2 já em voo (0 cópia D2D em estado estacionário!).
        if not voo_lancado:
            with t.inference_mode():
                dst_h = self._buf_h_alvo_por_slot[s]
                dst_h.copy_(self._buf_x_target_final[aceitos - 1 : aceitos], non_blocking=nb)
                estado.h_alvo_ultimo = dst_h

        # Estágio 3: atualiza estado canônico, Lookup, métricas e emite eventos (em paralelo com a GPU rodando N+1!).
        try:
            with t.inference_mode():
                estado.estender_tokens_em_cache(comprometidos)
                self._lookup_adicionar(estado, comprometidos)
                self._acumular_lookup_compartilhado_req(trab.buf_lookup_comp, trab.sobrep_lookup_comp, comprometidos)

            self._total_passos_mtp += 1
            self._total_tokens_aceitos_mtp += aceitos
            self._total_passos_dflash2 += 1
            self._total_tokens_aceitos_dflash2 += aceitos
            self._passos_por_bucket[1] = self._passos_por_bucket.get(1, 0) + 1
            trab.passos_mtp += 1
            trab.tokens_mtp += aceitos
            trab.passos_dflash2 += 1
            trab.tokens_dflash2 += aceitos
            trab.soma_lote_exec += 1
            trab.pos_atual = pos_next
            estado.dflash2_pos_sinc = pos_next

            if ignorar_cancelado and trab.cancelado.is_set():
                st_df.ultima_assinatura_bloco = None
                return

            parou = self._consumir_tokens_trabalho(trab, novos_toks)
            if not parou:
                prox_ancora = int(novos_toks[-1])
                trab.tok_atual = prox_ancora
                if rebaixou:
                    trab.dflash2_bloco_ids = []
                    trab.dflash2_cand_ids = None
                    trab.dflash2_q_probs = None
                    st_df.ultima_assinatura_bloco = None
                    # Transição limpa DFlash2 -> MTP3 em B=1:
                    # se há `draft_pendente_x` acumulado, zera `trab.drafts`/`x_d_raiz`/`mixed_d1_raiz` para que o
                    # próximo passo MTP3 sincronize o KV cache draft + gere drafts MTP3 frescos; senão semeia `prox_bloco[1:4]`.
                    if estado.draft_pendente_x:
                        trab.drafts = []
                        trab.x_d_raiz = None
                        trab.mixed_d1_raiz = None
                    elif len(prox_bloco) >= 1 + PASSOS_DRAFT_MTP and all(
                        0 <= int(prox_bloco[k]) < VOCAB_QWEN4 for k in range(1, 1 + PASSOS_DRAFT_MTP)
                    ):
                        trab.drafts = [int(prox_bloco[1]), int(prox_bloco[2]), int(prox_bloco[3])]
                else:
                    trab.dflash2_bloco_ids = prox_bloco
                    trab.dflash2_cand_ids = None
                    trab.dflash2_q_probs = None
                    st_df.ultima_assinatura_bloco = ((int(s), int(trab.pos_atual), int(prox_ancora)),)
            else:
                trab.dflash2_bloco_ids = []
                trab.dflash2_cand_ids = None
                trab.dflash2_q_probs = None
                st_df.ultima_assinatura_bloco = None
        except Exception:
            if voo_lancado:
                self._sincronizar_gpu_defensivo()
                self._voo_megagrafo_b1 = None
                estado.h_alvo_ultimo = None
            raise

    def _executar_passo_dflash2_b1(self, trab: _TrabalhoQwen4) -> None:
        """Executa 1 passo completo `B = 1` (`T = 8`) no Mega-Grafo único DFlash2 (100% GPU + Overlap + histerese, `δ = 0`).

        @param trab Único trabalho ativo em decode com `estado.dflash2_valido == True`.
        @return None
        @llmdoc Funde Target (`mixed_a` + `lm_head_logits_bf16`) -> `mk_dflash2_verificar_bloco_dev` (`greedy`/`bloco`/`leviathan`)
                -> `mk_q4_commit_conv_e_marcar_replay_batched` -> DFlash2 Draft ABI v3 em 1 único HIP Graph replay, usando fast-path
                H2D contíguo de 88 B (`preparar_draft_sync_pos=True`), Overlap Host-GPU de 1 passo e histerese adaptativa.
        """
        self._materializar_estado_b1_se_pendente()
        t = self.torch
        estado = trab.estado
        assert estado is not None
        s = estado.slot_id
        T = self._dflash2_bloco_para_lote(1)
        slot_pad_df = self._dflash2_slot_pad((trab,))
        permitir_overlap = bool(getattr(self, "_permitir_overlap_passo_atual", True))

        st_df = self._obter_staging_dflash2(1, T)
        assinatura_esperada = ((int(s), int(trab.pos_atual), int(trab.tok_atual)),)
        precisa_propor = (
            st_df.ultima_assinatura_bloco != assinatura_esperada
            or len(trab.dflash2_bloco_ids) != T
            or int(trab.dflash2_bloco_ids[0]) != int(trab.tok_atual)
        )
        if precisa_propor:
            self._dflash2_propor_inicial_lote(1, T, (trab,), slot_pad_df)
            st_df.ultima_assinatura_bloco = assinatura_esperada

        entrada_ids = list(trab.dflash2_bloco_ids)
        for tk_chk in entrada_ids:
            if tk_chk < 0 or tk_chk >= VOCAB_QWEN4:
                raise ValueError(f"DFlash2 token outside the Qwen4 vocabulary [0, {VOCAB_QWEN4}): {tk_chk}")

        pos_ant = int(trab.pos_atual)
        tokens_reserva = min(pos_ant + T, self.contexto_max)
        pags_min_res = (tokens_reserva + PAGINA_QSA - 1) // PAGINA_QSA
        if pags_min_res > int(getattr(estado, "paginas_min_uso", 0)):
            estado.paginas_min_uso = pags_min_res
        self._isolar_paginas_escrita_cow(estado, pos_ant, tokens_reserva)
        if tokens_reserva > (len(estado.paginas) << 4):
            self._garantir_paginas_decode(estado, tokens_reserva)

        st_df, gbuf, vbuf, algum_temp = self._dflash2_staging_params_e_uniforms(
            1, T, (trab,), slot_pad_df, gerar_uniforms=True
        )
        nb = bool(getattr(self._dflash2_motor.dispositivo, "type", str(self._dflash2_motor.dispositivo)) == "cuda")
        pos_df_buf = getattr(self, "_buf_dflash2_pos_atual", None)
        if pos_df_buf is not None:
            st_df.np_pos_bloco_ini[0] = pos_ant - int(getattr(estado, "dflash2_pos_base", 0))
            with t.inference_mode(False), t.no_grad():
                pos_df_buf[:1].copy_(st_df.h_pos_bloco_ini[:1], non_blocking=nb)

        with t.inference_mode():
            self._sincronizar_buf_paginas_slot(estado)
            cache_toks = estado.tokens_em_cache
            tok_m2 = cache_toks[-2] if len(cache_toks) >= 2 else EOS_PLE
            tok_m1 = cache_toks[-1] if len(cache_toks) >= 1 else EOS_PLE
            self._enviar_inputs_target_b1(
                pos_atual=pos_ant,
                mrope_delta=int(estado.mrope_delta),
                tok_m2=tok_m2,
                tok_m1=tok_m1,
                entrada_ids=entrada_ids,
                preparar_draft_sync_pos=True,
            )
            eh_longo = (pos_ant + T) > LIMIAR_QSA_FLASH_CAUSAL
            pp_b1_df = float(getattr(trab, "presence_penalty", 0.0))
            self._pin_pp_b1_np[0] = pp_b1_df
            self._buf_pp_b1_gpu.copy_(self._pin_pp_b1, non_blocking=nb)
            self._executar_megagrafo_dflash2_b1(
                s, T, eh_longo, eh_greedy=(not algum_temp and pp_b1_df == 0.0)
            )

        self._enfileirar_d2h_dflash2_qwen4(st_df, gbuf, vbuf, self._buf_aceitos_b1_gpu, 1, nb)
        self._consumir_pacote_dflash2_b1_e_overlap(
            trab,
            estado,
            T,
            entrada_ids,
            pos_ant,
            slot_pad_df,
            algum_temp=algum_temp,
            permitir_overlap=permitir_overlap,
            d2h_ja_enfileirado=True,
        )

    def _consumir_pacote_dflash2_lote_e_overlap(
        self,
        ativos: list[_TrabalhoQwen4],
        B_bkt: int,
        T: int,
        slot_ids_bkt: list[int],
        entradas_por_req: list[list[int]],
        pos_antes_por_req: list[int],
        slot_pad_df: int,
        *,
        algum_temp: bool,
        permitir_overlap: bool,
        ignorar_cancelados: bool = False,
        d2h_ja_enfileirado: bool = False,
    ) -> None:
        """Sincroniza/valida D2H DFlash2 Lote, dispara overlap N+1 antes do Estágio 3 host e finaliza o passo N.

        @param ativos Trabalhos ativos (`2 <= len <= max_b`).
        @param B_bkt Bucket de lote (`2..max_b`).
        @param T Largura do bloco DFlash2 (`8` ou `4`).
        @param slot_ids_bkt Slots mapeados para as faixas `0..B_bkt-1`.
        @param entradas_por_req Blocos `[T]` enviados ao target no passo N.
        @param pos_antes_por_req Posições lógicas iniciais no passo N.
        @param slot_pad_df Vaga segura de padding DFlash2.
        @param algum_temp Se `True`, algum trabalho do lote usa `temp > 0`.
        @param permitir_overlap Se `True`, dispara `grafo_next.replay()` do passo N+1 antes de extend/lookup/decode.
        @param ignorar_cancelados Se `True` (drenagem), sincroniza estado sem emitir texto para trabalhos cancelados.
        @param d2h_ja_enfileirado Se `True`, o D2H já foi enfileirado após `replay()`.
        @return None
        @throws RuntimeError Se `erro_verif != 0` ou `erro_topk != 0`.
        @throws ValueError Se `aceitos_r` estiver fora de `1..T`.
        @llmdoc Ciclo 5D: aplica histerese adaptativa por slot + Overlap Host-GPU de 1 passo em lote `B=2..max_b`
                com H2D enxuto (3 buffers mínimos sem copiar `mrope_delta`/`slot_ids`/`ptrs` inalterados).
        """
        t = self.torch
        motor_df = self._dflash2_motor
        st_df = self._obter_staging_dflash2(B_bkt, T)
        gbuf = motor_df.obter_buffers_grafo(B_bkt, T)
        vbuf = motor_df.obter_buffers_verificacao(B_bkt, T)
        nb = bool(getattr(motor_df.dispositivo, "type", str(motor_df.dispositivo)) == "cuda")
        n_ativos = len(ativos)
        L_bkt = B_bkt * T

        if not d2h_ja_enfileirado:
            self._enfileirar_d2h_dflash2_qwen4(st_df, gbuf, vbuf, self._buf_aceitos_lote_gpu, B_bkt, nb)
        self._aguardar_d2h_dflash2_qwen4(nb)

        erro_verif, erro_topk = int(st_df.mv_erro_verif[0]), int(st_df.mv_erro_topk[0])
        if erro_verif or erro_topk:
            # Cada vaga inválida termina este passo sem publicar nada e sai com erro em `_finalizar_trabalho`.
            st_df.ultima_assinatura_bloco = None
            for trab, com_erro in zip(ativos, placa_ativa().vagas_com_erro_dflash2(erro_verif, erro_topk, B_bkt, T)):
                if com_erro:
                    trab.falha_numerica = trab.concluido = True

        mv_acc = st_df.mv_num_aceitos
        np_toks = st_df.np_tokens_aceitos
        np_blks = st_df.np_ids_bloco_out
        aceitos_por_req: list[int] = []
        novos_por_req: list[list[int]] = []
        comprometidos_por_req: list[list[int]] = []
        pos_next_por_req: list[int] = []
        prox_blocos_por_req: list[list[int]] = []
        rebaixou_algum = False

        al_min = float(getattr(self, "_dflash2_al_min", DFLASH2_AL_MIN_QWEN4_PADRAO))
        passos_min = int(getattr(self, "_dflash2_histerese_passos_min", DFLASH2_HISTERESE_PASSOS_MIN_PADRAO))
        x_lote_buf = getattr(self, "_buf_x_target_lote_final", None)

        for r_idx in range(n_ativos):
            if ativos[r_idx].falha_numerica:
                aceitos_por_req.append(1)
                novos_por_req.append([0])
                comprometidos_por_req.append(entradas_por_req[r_idx][:1])
                pos_next_por_req.append(pos_antes_por_req[r_idx] + 1)
                prox_blocos_por_req.append([0] * T)
                continue
            aceitos_r = int(mv_acc[r_idx])
            if not (1 <= aceitos_r <= T):
                st_df.ultima_assinatura_bloco = None
                raise ValueError(f"aceitos_r={aceitos_r} out of 1..{T} in _executar_passo_dflash2_lote")
            novos_r: list[int] = np_toks[r_idx, :aceitos_r].tolist()
            pos_ant_r = pos_antes_por_req[r_idx]
            pos_next_r = pos_ant_r + aceitos_r
            prox_blk_r: list[int] = np_blks[r_idx].tolist()

            aceitos_por_req.append(aceitos_r)
            novos_por_req.append(novos_r)
            comprometidos_por_req.append(entradas_por_req[r_idx][:aceitos_r])
            pos_next_por_req.append(pos_next_r)
            prox_blocos_por_req.append(prox_blk_r)

            st = ativos[r_idx].estado
            assert st is not None
            passos_antes = int(getattr(st, "dflash2_passos_slot", 0))
            estava_em_sonda = bool(getattr(st, "dflash2_sonda_ativa", False))
            limite_cap_draft = (
                int(getattr(self, "_dflash2_rehabilitar_sonda_passos", DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO))
                if estava_em_sonda
                else passos_min
            )
            if (
                al_min > 0.0
                and passos_antes < limite_cap_draft
                and x_lote_buf is not None
                and (int(getattr(st, "draft_pos_sinc", -1)) + len(st.draft_pendente_ids)) == pos_ant_r
            ):
                base_r = r_idx * T
                with t.inference_mode():
                    st.draft_pendente_x.append(x_lote_buf[base_r : base_r + aceitos_r].clone())
                st.draft_pendente_ids.extend(novos_r)

            rebaixou_r = self._atualizar_histerese_dflash2_slot(st, aceitos_r)
            if rebaixou_r:
                rebaixou_algum = True
            elif (
                (estava_em_sonda and not bool(getattr(st, "dflash2_sonda_ativa", False)))
                or (not estava_em_sonda and st.dflash2_passos_slot >= passos_min)
            ) and st.draft_pendente_x:
                st.draft_pendente_x.clear()
                st.draft_pendente_ids.clear()

        # Estágio 2: launch-ahead Overlap Host-GPU Lote (passo N+1) ANTES de extend/lookup/decode/fila_saida.put!
        voo_lancado = False
        overlap_ativo = bool(permitir_overlap
            and not rebaixou_algum
            and not self._tem_pendencia_escalonador(n_ativos=n_ativos)
            and getattr(self, "_ultimo_slot_ids_lote", None) == tuple(slot_ids_bkt))
        if overlap_ativo:
            eos_ids = getattr(self, "eos_ids", ())
            max_ctx = self.contexto_max
            pag_chaves = getattr(self, "_buf_paginas_lote_chaves", None)
            tem_pag_chaves = pag_chaves is not None and len(pag_chaves) >= B_bkt
            pode_ov = True
            eh_longo_next = False
            for r_idx, trab in enumerate(ativos):
                st = trab.estado
                assert st is not None
                aceitos_r = aceitos_por_req[r_idx]
                novos_r = novos_por_req[r_idx]
                pos_next_r = pos_next_por_req[r_idx]
                prox_blk_r = prox_blocos_por_req[r_idx]
                if (
                    trab.cancelado.is_set()
                    or trab.concluido
                    or bool(trab.parar)
                    or (trab.parar_em_eos and any(tk in eos_ids for tk in novos_r))
                    or trab.max_tokens <= 0
                    or (len(trab.gerados) + aceitos_r >= trab.max_tokens)
                    or (pos_next_r + T > max_ctx)
                    or ((len(st.paginas) << 4) < pos_next_r + T)
                    or self._precisa_isolar_cow_faixa(st, pos_next_r, pos_next_r + T)
                    or (tem_pag_chaves and self._pagina_lote_dessincronizada(r_idx, st, len(st.paginas)))
                    or any(tk < 0 or tk >= VOCAB_QWEN4 for tk in prox_blk_r)
                ):
                    pode_ov = False
                    break
                if (pos_next_r + T) > LIMIAR_QSA_FLASH_CAUSAL:
                    eh_longo_next = True

            if pode_ov:
                for r_u, trab_u in enumerate(ativos):
                    st_u = trab_u.estado
                    assert st_u is not None
                    pags_min_u = (min(pos_next_por_req[r_u] + T, max_ctx) + PAGINA_QSA - 1) // PAGINA_QSA
                    if pags_min_u > int(getattr(st_u, "paginas_min_uso", 0)):
                        st_u.paginas_min_uso = pags_min_u
                algum_pp_df_ov = any(float(getattr(tr_p, "presence_penalty", 0.0)) != 0.0 for tr_p in ativos)
                eh_greedy_df_lote_ov = (not bool(algum_temp)) and (not algum_pp_df_ov)
                grafo_next = getattr(self, "_grafos_megagrafo_dflash2_lote", {}).get(
                    (int(B_bkt), int(T), bool(eh_longo_next), eh_greedy_df_lote_ov)
                )
                if grafo_next is not None:
                    tentou_replay = False
                    try:
                        pos_lote_np = self._pin_pos_lote_np
                        ids_target_lote_np = self._pin_ids_target_lote_np
                        ids_ple_np = (
                            self._pin_dflash2_ids_ple_ext_lote_t8_np
                            if T == T_PASSO_LOOKUP_T8
                            else self._pin_ids_ple_ext_lote_np
                        )
                        for r_idx, trab in enumerate(ativos):
                            st = trab.estado
                            assert st is not None
                            aceitos_r = aceitos_por_req[r_idx]
                            comp_r = comprometidos_por_req[r_idx]
                            prox_blk_r = prox_blocos_por_req[r_idx]
                            if aceitos_r >= 2:
                                tok_m2 = comp_r[aceitos_r - 2]
                                tok_m1 = comp_r[aceitos_r - 1]
                            else:
                                cache_toks = st.tokens_em_cache
                                tok_m2 = int(cache_toks[-1]) if cache_toks else EOS_PLE
                                tok_m1 = comp_r[0]
                            base_r = r_idx * T
                            pos_lote_np[r_idx] = pos_next_por_req[r_idx]
                            st_df.np_pos_bloco_ini[r_idx] = pos_next_por_req[r_idx] - int(
                                getattr(st, "dflash2_pos_base", 0)
                            )
                            ids_target_lote_np[base_r : base_r + T] = prox_blk_r
                            ids_ple_np[r_idx, 0] = tok_m2
                            ids_ple_np[r_idx, 1] = tok_m1
                            ids_ple_np[r_idx, 2 : T + 2] = prox_blk_r
                        for r_pad_df in range(n_ativos, B_bkt):
                            st_df.np_pos_bloco_ini[r_pad_df] = 0

                        with t.inference_mode():
                            if T == T_PASSO_LOOKUP_T8:
                                self._buf_ids_target_lote_gpu[:L_bkt].copy_(
                                    self._pin_ids_target_lote[:L_bkt], non_blocking=nb
                                )
                                self._buf_dflash2_ids_ple_ext_lote_t8[:B_bkt].copy_(
                                    self._pin_dflash2_ids_ple_ext_lote_t8[:B_bkt], non_blocking=nb
                                )
                                self._buf_pos_lote_gpu[:B_bkt].copy_(self._pin_pos_lote[:B_bkt], non_blocking=nb)
                            else:
                                buf_h2d_t = self._buf_h2d_target_lote_gpu
                                pin_h2d_t = self._pin_h2d_target_lote
                                buf_h2d_t.copy_(pin_h2d_t, non_blocking=nb)
                        pos_df_buf = getattr(self, "_buf_dflash2_pos_atual", None)
                        if pos_df_buf is not None:
                            with t.inference_mode(False), t.no_grad():
                                pos_df_buf[:B_bkt].copy_(st_df.h_pos_bloco_ini[:B_bkt], non_blocking=nb)
                        if algum_temp:
                            with t.inference_mode(False), t.no_grad():
                                gbuf.uniforms_dev.uniform_(0.0, 1.0)
                                vbuf.uniforms_verif_dev.uniform_(0.0, 1.0)
                        tentou_replay = True
                        grafo_next.replay()
                        self._registrar_gdn_replay_sujo(slot_ids_bkt)
                        self._enfileirar_d2h_dflash2_qwen4(st_df, gbuf, vbuf, self._buf_aceitos_lote_gpu, B_bkt, nb)
                        self._total_passos_megagrafo_dflash2 = (
                            int(getattr(self, "_total_passos_megagrafo_dflash2", 0)) + 1
                        )
                        self._passos_overlap_dflash2 = int(getattr(self, "_passos_overlap_dflash2", 0)) + 1
                        self._voo_megagrafo_lote = {
                            "modo": "dflash2",
                            "ativos": tuple(ativos),
                            "B_bkt": int(B_bkt),
                            "T": int(T),
                            "eh_longo_mg": bool(eh_longo_next),
                            "slot_ids_bkt": list(slot_ids_bkt),
                            "entradas_por_req": [list(b_p) for b_p in prox_blocos_por_req],
                            "pos_antes_por_req": list(pos_next_por_req),
                            "slot_pad_df": int(slot_pad_df),
                            "algum_temp": bool(algum_temp),
                            "d2h_enfileirado": True,
                        }
                        voo_lancado = True
                    except Exception as exc:
                        if not tentou_replay and self._eh_erro_prep_overlap_recuperavel(exc):
                            self._voo_megagrafo_lote = None
                            self._registrar_falha_prep_overlap("dflash2_lote", exc)
                            voo_lancado = False
                        else:
                            if tentou_replay:
                                self._sincronizar_gpu_defensivo()
                            self._voo_megagrafo_lote = None
                            raise

        # Só materializa `h_alvo_ultimo` quando não há passo N+1 DFlash2 em voo (0 cópia D2D em sequência contínua!).
        if not voo_lancado and x_lote_buf is not None:
            with t.inference_mode():
                for r_idx, trab in enumerate(ativos):
                    st = trab.estado
                    assert st is not None
                    base_r = r_idx * T
                    aceitos_r = aceitos_por_req[r_idx]
                    dst_h = self._buf_h_alvo_por_slot[st.slot_id]
                    dst_h.copy_(x_lote_buf[base_r + aceitos_r - 1 : base_r + aceitos_r], non_blocking=nb)
                    st.h_alvo_ultimo = dst_h

        # Estágio 3: atualiza estado canônico dos slots, Lookup, métricas e emite eventos (em paralelo com N+1!).
        self._passos_por_bucket[B_bkt] = self._passos_por_bucket.get(B_bkt, 0) + 1
        prox_assinatura: list[tuple[int, int, int]] = []
        todos_continuam = True

        try:
            with t.inference_mode():
                for r_idx, trab in enumerate(ativos):
                    st = trab.estado
                    assert st is not None
                    aceitos_r = aceitos_por_req[r_idx]
                    novos_r = novos_por_req[r_idx]
                    comprometidos = comprometidos_por_req[r_idx]
                    pos_next_r = pos_next_por_req[r_idx]
                    prox_blk_r = prox_blocos_por_req[r_idx]

                    st.estender_tokens_em_cache(comprometidos)
                    self._lookup_adicionar(st, comprometidos)
                    self._acumular_lookup_compartilhado_req(
                        trab.buf_lookup_comp, trab.sobrep_lookup_comp, comprometidos
                    )

                    self._total_passos_mtp += 1
                    self._total_tokens_aceitos_mtp += aceitos_r
                    self._total_passos_dflash2 += 1
                    self._total_tokens_aceitos_dflash2 += aceitos_r
                    trab.passos_mtp += 1
                    trab.tokens_mtp += aceitos_r
                    trab.passos_dflash2 += 1
                    trab.tokens_dflash2 += aceitos_r
                    trab.soma_lote_exec += n_ativos
                    trab.pos_atual = pos_next_r
                    st.dflash2_pos_sinc = pos_next_r

                    if ignorar_cancelados and trab.cancelado.is_set():
                        todos_continuam = False
                        continue

                    parou_r = self._consumir_tokens_trabalho(trab, novos_r)
                    if not parou_r:
                        prox_anc = int(novos_r[-1])
                        trab.tok_atual = prox_anc
                        if rebaixou_algum:
                            todos_continuam = False
                            trab.dflash2_bloco_ids = []
                            trab.dflash2_cand_ids = None
                            trab.dflash2_q_probs = None
                            if len(prox_blk_r) >= 1 + PASSOS_DRAFT_MTP and all(
                                0 <= int(prox_blk_r[k]) < VOCAB_QWEN4 for k in range(1, 1 + PASSOS_DRAFT_MTP)
                            ):
                                trab.drafts = [int(prox_blk_r[1]), int(prox_blk_r[2]), int(prox_blk_r[3])]
                        else:
                            trab.dflash2_bloco_ids = prox_blk_r
                            trab.dflash2_cand_ids = None
                            trab.dflash2_q_probs = None
                            prox_assinatura.append((int(st.slot_id), int(trab.pos_atual), prox_anc))
                    else:
                        todos_continuam = False
                        trab.dflash2_bloco_ids = []
                        trab.dflash2_cand_ids = None
                        trab.dflash2_q_probs = None
        except Exception:
            if voo_lancado:
                self._sincronizar_gpu_defensivo()
                self._voo_megagrafo_lote = None
                for tr_e in ativos:
                    if tr_e.estado is not None:
                        tr_e.estado.h_alvo_ultimo = None
            raise

        st_df.ultima_assinatura_bloco = (
            tuple(prox_assinatura) if (todos_continuam and len(prox_assinatura) == n_ativos) else None
        )

    def _executar_passo_dflash2_lote(self, ativos: list[_TrabalhoQwen4]) -> None:
        """Executa 1 passo batched `B = 2..max_b` (`T = 8` em `B<=4`, `L<=32`) no Mega-Grafo único DFlash2 (`δ = 0`).

        @param ativos Lista com `2..max_b` trabalhos ativos todos elegíveis a DFlash2 (`estado.dflash2_valido == True`).
        @return None
        @llmdoc 1 único replay de HIP Graph executa Target (`mixed_a` + `lm_head_logits_bf16`) ->
                `mk_dflash2_verificar_bloco_dev` (greedy, `bloco` Sun et al., `leviathan` ou lote misto) ->
                `mk_q4_commit_conv_e_marcar_replay_batched` -> DFlash2 Draft ABI v3, com H2D enxuto (pula `mrope`/`slot_ids`/
                `ptrs` inalterados), Overlap Host-GPU de 1 passo e histerese adaptativa por slot.
        """
        self._materializar_estado_b1_se_pendente()
        t = self.torch
        n_ativos = len(ativos)
        B_bkt = self._escolher_bucket_lote(n_ativos)
        T = self._dflash2_bloco_para_lote(B_bkt)
        L_bkt = B_bkt * T
        s_pad = self._slot_pad
        slot_pad_df = self._dflash2_slot_pad(ativos)
        permitir_overlap = bool(getattr(self, "_permitir_overlap_passo_atual", True))

        # 1. Garante que `gbuf(B_bkt, T)` contém os blocos/probs coerentes do lote atual (0 re-propostas no estado estacionário).
        st_df = self._obter_staging_dflash2(B_bkt, T)
        assinatura_esperada = tuple(
            (int(tr.estado.slot_id), int(tr.pos_atual), int(tr.tok_atual))
            for tr in ativos
            if tr.estado is not None
        )
        precisa_propor = (
            st_df.ultima_assinatura_bloco != assinatura_esperada
            or any(
                len(tr.dflash2_bloco_ids) != T or int(tr.dflash2_bloco_ids[0]) != int(tr.tok_atual)
                for tr in ativos
            )
        )
        if precisa_propor:
            self._dflash2_propor_inicial_lote(B_bkt, T, ativos, slot_pad_df)
            st_df.ultima_assinatura_bloco = assinatura_esperada

        # 2. Prepara staging H2D target para `(B_bkt, T)`.
        pos_lote_np = self._pin_pos_lote_np
        mrope_lote_np = self._pin_mrope_delta_lote_np
        slot_ids_lote_np = getattr(self, "_pin_slot_ids_lote_np", None)
        ids_target_lote_np = self._pin_ids_target_lote_np
        ids_ple_np = (
            self._pin_dflash2_ids_ple_ext_lote_t8_np
            if T == T_PASSO_LOOKUP_T8
            else self._pin_ids_ple_ext_lote_np
        )
        pag_chaves = getattr(self, "_buf_paginas_lote_chaves", None)
        tem_pag_chaves = pag_chaves is not None and len(pag_chaves) >= B_bkt
        max_ctx = self.contexto_max

        entradas_por_req: list[list[int]] = []
        pos_antes_por_req: list[int] = []
        slot_ids_bkt: list[int] = []
        mropes_bkt: list[int] = []
        faixas_sync_pag: list[tuple[int, EstadoSlotQwen4 | None]] = []
        eh_longo_target = False

        for r_idx in range(B_bkt):
            base_r = r_idx * T
            if r_idx < n_ativos:
                trab = ativos[r_idx]
                st = trab.estado
                assert st is not None
                pos_r = int(trab.pos_atual)
                tokens_reserva = min(pos_r + T, max_ctx)
                pags_min_res = (tokens_reserva + PAGINA_QSA - 1) // PAGINA_QSA
                if pags_min_res > int(getattr(st, "paginas_min_uso", 0)):
                    st.paginas_min_uso = pags_min_res
                self._isolar_paginas_escrita_cow(st, pos_r, tokens_reserva)
                n_pags = len(st.paginas)
                if tokens_reserva > (n_pags << 4):
                    self._garantir_paginas_decode(st, tokens_reserva)
                    n_pags = len(st.paginas)
                slot_s = st.slot_id
                if not tem_pag_chaves or self._pagina_lote_dessincronizada(r_idx, st, n_pags):
                    faixas_sync_pag.append((r_idx, st))
                slot_ids_bkt.append(slot_s)
                if slot_ids_lote_np is not None:
                    slot_ids_lote_np[r_idx] = int(slot_s)
                ent_r = list(trab.dflash2_bloco_ids)
                for tk_chk in ent_r:
                    if tk_chk < 0 or tk_chk >= VOCAB_QWEN4:
                        raise ValueError(f"DFlash2 token outside the Qwen4 vocabulary [0, {VOCAB_QWEN4}): {tk_chk}")
                entradas_por_req.append(ent_r)
                pos_antes_por_req.append(pos_r)
                cache_toks = st.tokens_em_cache
                n_cache = len(cache_toks)
                tok_m2 = int(cache_toks[-2]) if n_cache >= 2 else EOS_PLE
                tok_m1 = int(cache_toks[-1]) if n_cache >= 1 else EOS_PLE
                mrope_r = int(st.mrope_delta)
                mropes_bkt.append(mrope_r)
                pos_lote_np[r_idx] = pos_r
                mrope_lote_np[r_idx] = mrope_r
                ids_target_lote_np[base_r : base_r + T] = ent_r
                ids_ple_np[r_idx, 0] = tok_m2
                ids_ple_np[r_idx, 1] = tok_m1
                ids_ple_np[r_idx, 2 : T + 2] = ent_r
                if (pos_r + T) > LIMIAR_QSA_FLASH_CAUSAL:
                    eh_longo_target = True
            else:
                if not tem_pag_chaves or pag_chaves[r_idx] != (-1, -1, -1, 0):
                    faixas_sync_pag.append((r_idx, None))
                slot_ids_bkt.append(s_pad)
                mropes_bkt.append(0)
                if slot_ids_lote_np is not None:
                    slot_ids_lote_np[r_idx] = -1
                entradas_por_req.append([0] * T)
                pos_lote_np[r_idx] = 0
                mrope_lote_np[r_idx] = 0
                ids_target_lote_np[base_r : base_r + T] = 0
                ids_ple_np[r_idx, : T + 2] = EOS_PLE

        chave_slots_lote = tuple(slot_ids_bkt)
        chave_mrope_lote = tuple(mropes_bkt)
        slots_mudaram = chave_slots_lote != self._ultimo_slot_ids_lote
        mrope_mudou = slots_mudaram or getattr(self, "_ultimo_mrope_dflash2_lote", None) != chave_mrope_lote
        if slots_mudaram:
            self._ultimo_slot_ids_lote = None
            self._pin_ple_conv_ptrs_lote_np[:B_bkt] = self._ple_conv_ptr_por_slot_np[slot_ids_bkt]
            self._pin_gdn_conv_ptrs_lote_np[:, :B_bkt] = self._gdn_conv_ptrs_mat_np[:, slot_ids_bkt]
            self._pin_gdn_s_ptrs_lote_np[:, :B_bkt] = self._gdn_s_ptrs_mat_np[:, slot_ids_bkt]

        st_df, gbuf, vbuf, algum_temp = self._dflash2_staging_params_e_uniforms(
            B_bkt, T, ativos, slot_pad_df, gerar_uniforms=True
        )
        nb = bool(getattr(self._dflash2_motor.dispositivo, "type", str(self._dflash2_motor.dispositivo)) == "cuda")
        pos_df_buf = getattr(self, "_buf_dflash2_pos_atual", None)
        if pos_df_buf is not None:
            for r_p_df in range(B_bkt):
                if r_p_df < n_ativos:
                    st_p_df = ativos[r_p_df].estado
                    pos_base_p_df = int(getattr(st_p_df, "dflash2_pos_base", 0)) if st_p_df is not None else 0
                    st_df.np_pos_bloco_ini[r_p_df] = pos_antes_por_req[r_p_df] - pos_base_p_df
                else:
                    st_df.np_pos_bloco_ini[r_p_df] = 0
            with t.inference_mode(False), t.no_grad():
                pos_df_buf[:B_bkt].copy_(st_df.h_pos_bloco_ini[:B_bkt], non_blocking=nb)

        with t.inference_mode():
            if faixas_sync_pag:
                self._sincronizar_paginas_lote_em_bloco(faixas_sync_pag)
            if T == T_PASSO_LOOKUP_T8:
                self._buf_ids_target_lote_gpu[:L_bkt].copy_(self._pin_ids_target_lote[:L_bkt], non_blocking=nb)
                self._buf_dflash2_ids_ple_ext_lote_t8[:B_bkt].copy_(
                    self._pin_dflash2_ids_ple_ext_lote_t8[:B_bkt], non_blocking=nb
                )
                self._buf_pos_lote_gpu[:B_bkt].copy_(self._pin_pos_lote[:B_bkt], non_blocking=nb)
                if mrope_mudou:
                    self._buf_mrope_delta_lote_gpu[:B_bkt].copy_(self._pin_mrope_delta_lote[:B_bkt], non_blocking=nb)
                    self._ultimo_mrope_dflash2_lote = chave_mrope_lote
                if slots_mudaram and getattr(self, "_buf_slot_ids_lote_gpu", None) is not None:
                    self._buf_slot_ids_lote_gpu[:B_bkt].copy_(self._pin_slot_ids_lote[:B_bkt], non_blocking=nb)
            else:
                buf_h2d_t = self._buf_h2d_target_lote_gpu
                pin_h2d_t = self._pin_h2d_target_lote
                buf_h2d_t.copy_(pin_h2d_t, non_blocking=nb)
            if slots_mudaram:
                buf_ptrs_l = getattr(self, "_buf_ptrs_lote_gpu", None)
                pin_ptrs_l = getattr(self, "_pin_ptrs_lote", None)
                if buf_ptrs_l is not None and pin_ptrs_l is not None:
                    buf_ptrs_l.copy_(pin_ptrs_l, non_blocking=nb)
                else:
                    self._buf_ple_conv_ptrs_lote_gpu[:B_bkt].copy_(
                        self._pin_ple_conv_ptrs_lote[:B_bkt], non_blocking=nb
                    )
                    self._buf_gdn_conv_ptrs_lote_gpu[:, :B_bkt].copy_(
                        self._pin_gdn_conv_ptrs_lote[:, :B_bkt], non_blocking=nb
                    )
                    self._buf_gdn_s_ptrs_lote_gpu[:, :B_bkt].copy_(
                        self._pin_gdn_s_ptrs_lote[:, :B_bkt], non_blocking=nb
                    )
                self._ultimo_slot_ids_lote = chave_slots_lote

            # 3. Mega-Grafo único DFlash2 `(B_bkt, T)`: Target (`poda2` greedy ou `logits` temp>0/pp!=0) + Verify + Commit + Draft!
            algum_pp_df_lote = any(float(getattr(tr_p, "presence_penalty", 0.0)) != 0.0 for tr_p in ativos)
            pp_np_df = self._pin_pp_lote_np
            for r_pp_df in range(B_bkt):
                pp_np_df[r_pp_df] = (
                    float(getattr(ativos[r_pp_df], "presence_penalty", 0.0)) if r_pp_df < n_ativos else 0.0
                )
            self._buf_pp_lote_gpu[:B_bkt].copy_(self._pin_pp_lote[:B_bkt], non_blocking=nb)
            self._executar_megagrafo_dflash2_lote(
                B_bkt, T, eh_longo_target, slot_ids_bkt, eh_greedy=(not algum_temp and not algum_pp_df_lote)
            )

        # 4+5.
        self._enfileirar_d2h_dflash2_qwen4(st_df, gbuf, vbuf, self._buf_aceitos_lote_gpu, B_bkt, nb)
        self._consumir_pacote_dflash2_lote_e_overlap(
            ativos,
            B_bkt,
            T,
            slot_ids_bkt,
            entradas_por_req,
            pos_antes_por_req,
            slot_pad_df,
            algum_temp=algum_temp,
            permitir_overlap=permitir_overlap,
            d2h_ja_enfileirado=True,
        )

    def _executar_passo_b1_trabalho(self, trab: _TrabalhoQwen4) -> None:
        """Executa 1 passo de decode no caminho ultra-rápido `B = 1`.

        @param trab Único trabalho ativo em decode (sob `_trava_gpu`).
        @return None
        """
        permitir_overlap = bool(getattr(self, "_permitir_overlap_passo_atual", True))
        voo_b1 = getattr(self, "_voo_megagrafo_b1", None)
        if voo_b1 is not None and voo_b1["trab"] is trab:
            self._voo_megagrafo_b1 = None
            if voo_b1.get("modo") == "dflash2":
                self._consumir_pacote_dflash2_b1_e_overlap(
                    trab,
                    voo_b1["estado"],
                    int(voo_b1["T"]),
                    voo_b1["entrada_ids"],
                    int(voo_b1["pos_atual"]),
                    int(voo_b1["slot_pad_df"]),
                    algum_temp=bool(voo_b1.get("algum_temp", False)),
                    permitir_overlap=permitir_overlap,
                    d2h_ja_enfileirado=bool(voo_b1.get("d2h_enfileirado", False)),
                )
                return
            with self.torch.inference_mode():
                self._consumir_pacote_mg_b1_e_overlap(
                    trab,
                    voo_b1["estado"],
                    voo_b1["entrada_ids"],
                    voo_b1["props"],
                    int(voo_b1["pos_atual"]),
                    bool(voo_b1["eh_longo_mg"]),
                    permitir_overlap=permitir_overlap,
                    d2h_ja_enfileirado=bool(voo_b1.get("d2h_enfileirado", False)),
                    eh_temp=bool(voo_b1.get("eh_temp", False)),
                )
            return
        if voo_b1 is not None or getattr(self, "_voo_megagrafo_lote", None) is not None:
            self._drenar_voo_megagrafo([trab])
            if trab.concluido or trab.estado is None:
                return

        if getattr(self, "_usar_dflash2", False):
            t_df_b1 = self._dflash2_bloco_para_lote(1)
            if self._dflash2_rehabilitar_ativo():
                self._preparar_repromocao_dflash2_trabalhos((trab,), 1, t_df_b1)
            if self._dflash2_elegivel_trabalhos((trab,), t_df_b1):
                self._executar_passo_dflash2_b1(trab)
                return
            if trab.estado is not None and bool(getattr(trab.estado, "dflash2_rebaixado", False)):
                self._total_passos_dflash2_rebaixado_histerese = (
                    int(getattr(self, "_total_passos_dflash2_rebaixado_histerese", 0)) + 1
                )
            preservar_taps_rehab = (
                self._dflash2_rehabilitar_ativo()
                and 1 <= int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_QWEN4_PADRAO))
            )
            if trab.estado is not None and trab.estado.dflash2_valido and not preservar_taps_rehab:
                self._invalidar_dflash2_slot(trab.estado)
            trab.dflash2_bloco_ids = []
            trab.dflash2_cand_ids = None
            trab.dflash2_q_probs = None

        estado = trab.estado
        assert estado is not None
        restantes = trab.max_tokens - len(trab.gerados)
        usou_caminho_especial = False
        prox_drafts: list[int] = []

        cache_t8 = getattr(trab, "_props_lookup_t8_cache", None)
        trab._props_lookup_t8_cache = None
        # 1. Prioridade 1: `T = 8` Prompt/Suffix Lookup O(1) (`K = 7`, 0 ms draft GPU — greedy ou Leviathan `δ = 0` em `temp > 0`).
        if (
            trab.pos_atual + T_PASSO_LOOKUP_T8 <= self.contexto_max
            and restantes >= LOOKUP_MIN_PROPS_T8
        ):
            if (
                cache_t8 is not None
                and cache_t8[0] == trab.pos_atual
                and cache_t8[1] == int(trab.tok_atual)
            ):
                props_t8: list[int] | None = cache_t8[2]
            else:
                props_t8 = self._consultar_lookup_t8(estado, trab.tok_atual)
            if props_t8 is not None and len(props_t8) >= LOOKUP_MIN_PROPS_T8:
                k_usar = min(
                    len(props_t8),
                    LOOKUP_K_MAX_T8,
                    max(LOOKUP_MIN_PROPS_T8 - 1, restantes - 1),
                )
                if estado.dflash2_valido:
                    self._invalidar_dflash2_slot(estado)
                novos_toks, aceitos, trab.x_d_raiz, trab.mixed_d1_raiz = self._executar_passo_lookup_t8(
                    estado,
                    tok_atual=trab.tok_atual,
                    drafts=props_t8[:k_usar],
                    pos_atual=trab.pos_atual,
                    temperatura=trab.temperatura,
                    top_p=trab.top_p,
                    top_k=int(getattr(trab, "top_k", 0)),
                    min_p=float(getattr(trab, "min_p", 0.0)),
                    presence_penalty=float(getattr(trab, "presence_penalty", 0.0)),
                    tokens_vistos=trab.tokens_gerados_unicos,
                    buf_lookup_comp=trab.buf_lookup_comp,
                    sobrep_lookup_comp=trab.sobrep_lookup_comp,
                )
                self._total_passos_lookup_t8 += 1
                self._total_tokens_aceitos_lookup_t8 += aceitos
                trab.passos_lookup_t8 += 1
                trab.tokens_aceitos_lookup_t8 += aceitos
                usou_caminho_especial = True


        # 3. Prioridade 3: Caminho principal `T = 4` MTP3 (HIP Graph — greedy ou Leviathan `δ = 0` em `temp > 0`).
        if not usou_caminho_especial:
            if len(trab.drafts) != PASSOS_DRAFT_MTP:
                drafts_lk = self._consultar_lookup(estado, trab.tok_atual)
                if drafts_lk is not None:
                    trab.drafts = drafts_lk
                elif trab.pos_atual + T_PASSO_MTP <= self.contexto_max:
                    pos_cow_mtp = (
                        min(trab.pos_atual, max(0, int(estado.draft_pos_sinc)))
                        if estado.draft_pendente_x
                        else trab.pos_atual
                    )
                    self._garantir_paginas_slot(
                        estado,
                        min(trab.pos_atual + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1), self.contexto_max),
                        pos_escrita_inicio=pos_cow_mtp,
                    )
                    paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
                    if (trab.x_d_raiz is None or trab.mixed_d1_raiz is None) and estado.draft_pendente_x:
                        trab.x_d_raiz, trab.mixed_d1_raiz = self._sincronizar_draft_pendente(estado, paginas_gpu)
                        paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
                    if trab.x_d_raiz is not None and trab.mixed_d1_raiz is not None:
                        self._materializar_estado_b1_se_pendente(estado)
                        t_m = self.torch
                        with t_m.inference_mode():
                            self._sincronizar_buf_paginas_slot(estado)
                            self._buf_x_d_raiz.copy_(trab.x_d_raiz)
                            self._buf_mixed_d1.copy_(trab.mixed_d1_raiz)
                            self._enviar_pos_draft_cadeia_b1(
                                trab.pos_atual,
                                trab.pos_atual + 1,
                                mrope_delta=int(estado.mrope_delta),
                            )
                            eh_longo_cad = (trab.pos_atual + 2) > LIMIAR_QSA_FLASH_CAUSAL
                            self._executar_draft_cadeia_rapido(eh_longo_cad)
                            self._pin_drafts_i32.copy_(self._buf_drafts_out_i32_gpu)
                            trab.drafts = self._pin_drafts_i32_np[:PASSOS_DRAFT_MTP].tolist()

            # Fast-path Mega-Grafo `B=1` com Overlap Host-GPU (greedy e `temp > 0` / `pp != 0` Leviathan `δ = 0`):
            # executa H2D + `replay()` e delega D2H/validação/overlap/emissão a `_consumir_pacote_mg_b1_e_overlap`.
            pp_b1_ov = float(getattr(trab, "presence_penalty", 0.0))
            eh_temp_b1_ov = bool((trab.temperatura > 0.0 and trab.top_p > 0.0) or pp_b1_ov != 0.0)
            b1_mg_base_ov = (
                permitir_overlap
                and len(trab.drafts) == PASSOS_DRAFT_MTP
                and not estado.draft_pendente_x
                and (trab.pos_atual + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1)) <= self.contexto_max
            )
            b1_mg_eleg_ov = (
                b1_mg_base_ov
                    and (not eh_temp_b1_ov
                        or eh_temp_b1_ov)
            )
            if b1_mg_eleg_ov:
                eh_longo_mg_min = (trab.pos_atual + 1) > LIMIAR_QSA_FLASH_CAUSAL
                eh_longo_mg_max = (trab.pos_atual + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1)) > LIMIAR_QSA_FLASH_CAUSAL
                if eh_longo_mg_min == eh_longo_mg_max:
                    s = estado.slot_id
                    tokens_reserva = min(trab.pos_atual + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1), self.contexto_max)
                    pags_min_res = (tokens_reserva + PAGINA_QSA - 1) // PAGINA_QSA
                    if pags_min_res > int(getattr(estado, "paginas_min_uso", 0)):
                        estado.paginas_min_uso = pags_min_res
                    self._isolar_paginas_escrita_cow(estado, trab.pos_atual, tokens_reserva)
                    if tokens_reserva > (len(estado.paginas) << 4):
                        self._garantir_paginas_decode(estado, tokens_reserva)
                    pend_mg = getattr(self, "_estado_megagrafo_b1_pendente", None)
                    if pend_mg is not None and pend_mg[0] is not estado:
                        self._materializar_estado_b1_se_pendente()
                    with self.torch.inference_mode():
                        self._sincronizar_buf_paginas_slot(estado)
                        cache_toks = estado.tokens_em_cache
                        tok_m2 = cache_toks[-2] if len(cache_toks) >= 2 else EOS_PLE
                        tok_m1 = cache_toks[-1] if len(cache_toks) >= 1 else EOS_PLE
                        props_b1 = [int(d) for d in trab.drafts]
                        entrada_b1 = [int(trab.tok_atual), props_b1[0], props_b1[1], props_b1[2]]
                        pos_ds_enviado = self._enviar_inputs_target_b1(
                            pos_atual=trab.pos_atual,
                            mrope_delta=int(estado.mrope_delta),
                            tok_m2=tok_m2,
                            tok_m1=tok_m1,
                            entrada_ids=entrada_b1,
                            preparar_draft_sync_pos=True,
                        )
                        mg_ok_ov = False
                        if pos_ds_enviado:
                            if eh_temp_b1_ov:
                                self._pin_params_amostragem_b1_u32_np[:] = _empacotar_params_amostragem_req(
                                    trab.temperatura,
                                    trab.top_p,
                                    int(getattr(trab, "top_k", 0)),
                                    float(getattr(trab, "min_p", 0.0)),
                                    usar_spec=True,
                                    contexto_max=self.contexto_max,
                                )
                                self._buf_params_amostragem_b1_gpu.copy_(
                                    self._pin_params_amostragem_b1, non_blocking=True
                                )
                                self._pin_pp_b1_np[0] = pp_b1_ov
                                self._buf_pp_b1_gpu.copy_(self._pin_pp_b1, non_blocking=True)
                                self._executar_megagrafo_b1_temp_rapido(s, eh_longo_mg_min)
                                mg_ok_ov = True
                            else:
                                self._executar_megagrafo_b1_rapido(s, eh_longo_mg_min)
                                mg_ok_ov = True
                        if mg_ok_ov:
                            self._enfileirar_d2h_megagrafo_b1()
                            self._consumir_pacote_mg_b1_e_overlap(
                                trab,
                                estado,
                                entrada_b1,
                                props_b1,
                                trab.pos_atual,
                                eh_longo_mg_min,
                                permitir_overlap=permitir_overlap,
                                d2h_ja_enfileirado=True,
                                eh_temp=eh_temp_b1_ov,
                            )
                            return

            draft_ctx: dict[str, Any] = {}
            novos_toks, prox_drafts, aceitos = self._executar_passo_decode_mtp3(
                estado,
                tok_atual=trab.tok_atual,
                drafts=trab.drafts,
                pos_atual=trab.pos_atual,
                temperatura=trab.temperatura,
                top_p=trab.top_p,
                top_k=int(getattr(trab, "top_k", 0)),
                min_p=float(getattr(trab, "min_p", 0.0)),
                presence_penalty=float(getattr(trab, "presence_penalty", 0.0)),
                tokens_vistos=trab.tokens_gerados_unicos,
                out_draft_ctx=draft_ctx,
                buf_lookup_comp=trab.buf_lookup_comp,
                sobrep_lookup_comp=trab.sobrep_lookup_comp,
            )
            trab.x_d_raiz = draft_ctx.get("x_d_ultimo")
            trab.mixed_d1_raiz = draft_ctx.get("mixed_d1")

        self._total_passos_mtp += 1
        self._total_tokens_aceitos_mtp += aceitos
        self._passos_por_bucket[1] = self._passos_por_bucket.get(1, 0) + 1
        trab.passos_mtp += 1
        trab.tokens_mtp += aceitos
        trab.soma_lote_exec += 1
        trab.pos_atual += aceitos

        if not self._consumir_tokens_trabalho(trab, novos_toks):
            trab.tok_atual = int(novos_toks[-1])
            trab.drafts = prox_drafts

    def _executar_passo_lote_batched(self, ativos: list[_TrabalhoQwen4]) -> None:
        """Executa 1 passo de Continuous Batching real `B in 2..8` (`L = B * 4`) via Mega-Grafo único ou 2 HIP Graphs.

        @param ativos Lista com `2..8` trabalhos ativos em decode (sob `_trava_gpu`).
        @return None
                - Fast-path O(1) em `pre_mg_prep_e_h2d`: checa `tokens_reserva > (n_pags << 4)` e `pag_chaves[r_idx]`
                  inline antes de invocar `garantir_paginas`/`_sincronizar_paginas_lote`, preenche slices NumPy em lote
                  e só atualiza `slot_ids_lote_np`/ponteiros quando `slots_mudaram`.
                - Overlap Host-GPU: quando há passo em voo para o mesmo lote, consome diretamente o D2H sem repetir
                  H2D/`replay()`, e dispara N+1 antes da emissão de eventos + Lookup compartilhado do passo N (com
                  blindagens 1/2/3 completas).
        """
        permitir_overlap = bool(getattr(self, "_permitir_overlap_passo_atual", True))
        voo_lote = getattr(self, "_voo_megagrafo_lote", None)
        if voo_lote is not None and voo_lote["ativos"] == tuple(ativos):
            self._voo_megagrafo_lote = None
            if voo_lote.get("modo") == "dflash2":
                self._consumir_pacote_dflash2_lote_e_overlap(
                    ativos,
                    int(voo_lote["B_bkt"]),
                    int(voo_lote["T"]),
                    voo_lote["slot_ids_bkt"],
                    voo_lote["entradas_por_req"],
                    voo_lote["pos_antes_por_req"],
                    int(voo_lote["slot_pad_df"]),
                    algum_temp=bool(voo_lote.get("algum_temp", False)),
                    permitir_overlap=permitir_overlap,
                    d2h_ja_enfileirado=bool(voo_lote.get("d2h_enfileirado", False)),
                )
                return
            with self.torch.inference_mode():
                self._consumir_pacote_mg_lote_e_overlap(
                    ativos,
                    int(voo_lote["B_bkt"]),
                    bool(voo_lote["eh_longo_mg"]),
                    voo_lote["slot_ids_bkt"],
                    voo_lote["entradas_por_req"],
                    voo_lote["props_por_req"],
                    permitir_overlap=permitir_overlap,
                    d2h_ja_enfileirado=bool(voo_lote.get("d2h_enfileirado", False)),
                    eh_temp=bool(voo_lote.get("eh_temp", False)),
                    usar_spec_por_req=voo_lote.get("usar_spec_por_req"),
                )
            return
        if voo_lote is not None or getattr(self, "_voo_megagrafo_b1", None) is not None:
            ativos = [
                tr
                for tr in self._drenar_voo_megagrafo(ativos)
                if not tr.concluido and tr.estado is not None
            ]
            if not ativos:
                return
            if len(ativos) == 1:
                self._executar_passo_b1_trabalho(ativos[0])
                return

        if getattr(self, "_usar_dflash2", False):
            B_df = self._escolher_bucket_lote(len(ativos))
            T_df = self._dflash2_bloco_para_lote(B_df)
            if self._dflash2_rehabilitar_ativo():
                self._preparar_repromocao_dflash2_trabalhos(ativos, B_df, T_df)
            if self._dflash2_elegivel_trabalhos(ativos, T_df):
                self._executar_passo_dflash2_lote(ativos)
                return
            if any(
                tr_fb.estado is not None and bool(getattr(tr_fb.estado, "dflash2_rebaixado", False))
                for tr_fb in ativos
            ):
                self._total_passos_dflash2_rebaixado_histerese = (
                    int(getattr(self, "_total_passos_dflash2_rebaixado_histerese", 0)) + 1
                )
            max_b_df = int(getattr(self, "_dflash2_max_b", DFLASH2_MAX_B_QWEN4_PADRAO))
            preservar_taps_rehab = (
                self._dflash2_rehabilitar_ativo()
                and B_df <= max_b_df
            )
            for tr_fb in ativos:
                if tr_fb.estado is not None and tr_fb.estado.dflash2_valido and not preservar_taps_rehab:
                    self._invalidar_dflash2_slot(tr_fb.estado)
                tr_fb.dflash2_bloco_ids = []
                tr_fb.dflash2_cand_ids = None
                tr_fb.dflash2_q_probs = None

        self._materializar_estado_b1_se_pendente()
        t = self.torch
        F = t.nn.functional
        n_ativos = len(ativos)
        B_bkt = self._escolher_bucket_lote(n_ativos)
        T = T_PASSO_MTP
        L_bkt = B_bkt * T
        s_pad = self._slot_pad

        # 1. Garante páginas QSA e sincroniza eventual draft pendente de `T=8` Lookup com fast-path O(1) em `bt_versao`.
        pos_lote_np = self._pin_pos_lote_np
        mrope_lote_np = self._pin_mrope_delta_lote_np
        slot_ids_lote_np = getattr(self, "_pin_slot_ids_lote_np", None)
        ids_target_lote_np = self._pin_ids_target_lote_np
        ids_ple_lote_np = self._pin_ids_ple_ext_lote_np
        aceitos_lote_np = self._pin_aceitos_lote_np
        pos_ds_lote_np = self._pin_pos_draft_sync_lote_np
        pos_s1_lote_np = self._pin_pos_draft_s1_lote_np
        pos_s2_lote_np = self._pin_pos_draft_s2_lote_np
        ids_ds_lote_np = self._pin_ids_draft_sync_lote_np
        pag_chaves = getattr(self, "_buf_paginas_lote_chaves", None)
        tem_pag_chaves = pag_chaves is not None and len(pag_chaves) >= B_bkt
        aloc_qsa = self._alocador_qsa
        max_ctx = self.contexto_max

        entradas_por_req: list[list[int]] = []
        props_por_req: list[list[int] | tuple[int, ...]] = []
        usar_spec_por_req: list[bool] = []
        slot_ids_bkt: list[int] = []
        faixas_sync_pag: list[tuple[int, EstadoSlotQwen4 | None]] = []
        eh_longo_target = False
        todos_elegiveis_mg_greedy = True
        todos_elegiveis_mg_temp = True
        tem_temp_no_lote = False
        for r_idx in range(B_bkt):
            base_r = r_idx * T
            if r_idx < n_ativos:
                trab = ativos[r_idx]
                st = trab.estado
                assert st is not None
                pos_r = trab.pos_atual
                tokens_reserva = pos_r + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1)
                if tokens_reserva > max_ctx:
                    tokens_reserva = max_ctx
                pags_min_res = (tokens_reserva + PAGINA_QSA - 1) // PAGINA_QSA
                if pags_min_res > int(getattr(st, "paginas_min_uso", 0)):
                    st.paginas_min_uso = pags_min_res
                self._isolar_paginas_escrita_cow(st, pos_r, tokens_reserva)
                n_pags = len(st.paginas)
                if tokens_reserva > (n_pags << 4):
                    self._garantir_paginas_decode(st, tokens_reserva)
                    n_pags = len(st.paginas)
                if st.draft_pendente_x:
                    pags_gpu = aloc_qsa.obter_paginas_gpu(st)
                    self._sincronizar_draft_pendente(st, pags_gpu)
                    n_pags = len(st.paginas)
                slot_s = st.slot_id
                if not tem_pag_chaves or self._pagina_lote_dessincronizada(r_idx, st, n_pags):
                    faixas_sync_pag.append((r_idx, st))
                slot_ids_bkt.append(slot_s)
                if slot_ids_lote_np is not None:
                    slot_ids_lote_np[r_idx] = int(slot_s)
                dr_r = trab.drafts
                tk0 = int(trab.tok_atual)
                if len(dr_r) == PASSOS_DRAFT_MTP:
                    d0, d1, d2 = int(dr_r[0]), int(dr_r[1]), int(dr_r[2])
                    ent_r = [tk0, d0, d1, d2]
                    props_por_req.append((d0, d1, d2))
                    usar_spec_por_req.append(True)
                else:
                    ent_r = [tk0, 0, 0, 0]
                    props_por_req.append((0, 0, 0))
                    usar_spec_por_req.append(False)
                    todos_elegiveis_mg_greedy = False
                entradas_por_req.append(ent_r)
                cache_toks = st.tokens_em_cache
                n_cache = len(cache_toks)
                tok_m2 = int(cache_toks[-2]) if n_cache >= 2 else EOS_PLE
                tok_m1 = int(cache_toks[-1]) if n_cache >= 1 else EOS_PLE
                pos_lote_np[r_idx] = int(pos_r)
                mrope_lote_np[r_idx] = int(st.mrope_delta)
                ids_target_lote_np[base_r : base_r + T] = ent_r
                ids_ple_lote_np[r_idx, : T + 2] = (tok_m2, tok_m1, ent_r[0], ent_r[1], ent_r[2], ent_r[3])
                if (pos_r + T) > LIMIAR_QSA_FLASH_CAUSAL:
                    eh_longo_target = True
                eh_longo_mg_min_r = (pos_r + 1) > LIMIAR_QSA_FLASH_CAUSAL
                eh_longo_mg_max_r = (pos_r + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1)) > LIMIAR_QSA_FLASH_CAUSAL
                eh_temp_r = trab.temperatura > 0.0 and trab.top_p > 0.0
                pp_r_lote = float(getattr(trab, "presence_penalty", 0.0))
                if eh_temp_r or pp_r_lote != 0.0:
                    tem_temp_no_lote = True
                    todos_elegiveis_mg_greedy = False
                if (
                    (pos_r + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1)) > max_ctx
                    or eh_longo_mg_min_r != eh_longo_mg_max_r
                ):
                    todos_elegiveis_mg_greedy = False
                    todos_elegiveis_mg_temp = False
            else:
                if not tem_pag_chaves or pag_chaves[r_idx] != (-1, -1, -1, 0):
                    faixas_sync_pag.append((r_idx, None))
                slot_s = s_pad
                slot_ids_bkt.append(slot_s)
                if slot_ids_lote_np is not None:
                    slot_ids_lote_np[r_idx] = -1
                entradas_por_req.append([0, 0, 0, 0])
                props_por_req.append((0, 0, 0))
                pos_lote_np[r_idx] = 0
                mrope_lote_np[r_idx] = 0
                ids_ple_lote_np[r_idx, :] = EOS_PLE
                ids_target_lote_np[base_r : base_r + T] = 0

        chave_slots_lote = tuple(slot_ids_bkt)
        slots_mudaram = chave_slots_lote != self._ultimo_slot_ids_lote
        if slots_mudaram:
            # Invariante estrita de cache (v23): invalida ANTES de mutar o staging host e só atualiza após `.copy_()`.
            self._ultimo_slot_ids_lote = None
            self._pin_ple_conv_ptrs_lote_np[:B_bkt] = self._ple_conv_ptr_por_slot_np[slot_ids_bkt]
            self._pin_gdn_conv_ptrs_lote_np[:, :B_bkt] = self._gdn_conv_ptrs_mat_np[:, slot_ids_bkt]
            self._pin_gdn_s_ptrs_lote_np[:, :B_bkt] = self._gdn_s_ptrs_mat_np[:, slot_ids_bkt]

        espalhar_em_grafo = bool(getattr(self, "_buf_slot_ids_lote_gpu", None) is not None)
        eh_longo_mg = eh_longo_target
        mg_lote_base_ok = bool(2 <= B_bkt <= MAX_B_LOTE_QWEN4
            and espalhar_em_grafo
            and getattr(self, "_buf_saida_megagrafo_lote_gpu", None) is not None
            and getattr(self, "_pin_saida_megagrafo_lote", None) is not None
            and getattr(self, "_pin_saida_megagrafo_lote_np", None) is not None)
        elegivel_megagrafo_lote = bool(mg_lote_base_ok
            and not tem_temp_no_lote
            and todos_elegiveis_mg_greedy)
        elegivel_megagrafo_lote_temp = bool(mg_lote_base_ok
            and tem_temp_no_lote
            and todos_elegiveis_mg_temp)

        with t.inference_mode():
            # 2. H2D assíncrono colado (páginas em bloco quando pendentes + 1 bloco contíguo target + ponteiros se mudaram).
            if faixas_sync_pag:
                self._sincronizar_paginas_lote_em_bloco(faixas_sync_pag)
            buf_h2d_t = self._buf_h2d_target_lote_gpu
            pin_h2d_t = self._pin_h2d_target_lote
            buf_h2d_t.copy_(pin_h2d_t, non_blocking=True)
            if slots_mudaram:
                buf_ptrs_l = getattr(self, "_buf_ptrs_lote_gpu", None)
                pin_ptrs_l = getattr(self, "_pin_ptrs_lote", None)
                if buf_ptrs_l is not None and pin_ptrs_l is not None:
                    buf_ptrs_l.copy_(pin_ptrs_l, non_blocking=True)
                else:
                    self._buf_ple_conv_ptrs_lote_gpu[:B_bkt].copy_(
                        self._pin_ple_conv_ptrs_lote[:B_bkt], non_blocking=True
                    )
                    self._buf_gdn_conv_ptrs_lote_gpu[:, :B_bkt].copy_(
                        self._pin_gdn_conv_ptrs_lote[:, :B_bkt], non_blocking=True
                    )
                    self._buf_gdn_s_ptrs_lote_gpu[:, :B_bkt].copy_(
                        self._pin_gdn_s_ptrs_lote[:, :B_bkt], non_blocking=True
                    )
                self._ultimo_slot_ids_lote = chave_slots_lote

            # 2b. Caminho Mega-Grafo Único Batched `B=2..8` (Greedy ou `temp > 0` / Misto + Overlap Host-GPU):
            if elegivel_megagrafo_lote or elegivel_megagrafo_lote_temp:
                try:
                    if elegivel_megagrafo_lote_temp:
                        params_np = self._pin_params_amostragem_lote_u32_np
                        for r_p in range(B_bkt):
                            if r_p < n_ativos:
                                tr_p = ativos[r_p]
                                params_np[r_p] = _empacotar_params_amostragem_req(
                                    tr_p.temperatura,
                                    tr_p.top_p,
                                    int(getattr(tr_p, "top_k", 0)),
                                    float(getattr(tr_p, "min_p", 0.0)),
                                    usar_spec=usar_spec_por_req[r_p],
                                    contexto_max=self.contexto_max,
                                )
                            else:
                                params_np[r_p] = (0, 0, 0, 0, 0, 0, 0, 0)
                        self._buf_params_amostragem_lote_gpu[:B_bkt].copy_(
                            self._pin_params_amostragem_lote[:B_bkt], non_blocking=True
                        )
                        pp_np = self._pin_pp_lote_np
                        for r_p in range(B_bkt):
                            pp_np[r_p] = (
                                float(getattr(ativos[r_p], "presence_penalty", 0.0)) if r_p < n_ativos else 0.0
                            )
                        self._buf_pp_lote_gpu[:B_bkt].copy_(self._pin_pp_lote[:B_bkt], non_blocking=True)
                        self._executar_megagrafo_lote_temp_rapido(B_bkt, eh_longo_mg, slot_ids_bkt)
                    else:
                        self._executar_megagrafo_lote_rapido(B_bkt, eh_longo_mg, slot_ids_bkt)
                except Exception:
                    for trab_err in ativos:
                        st_err = trab_err.estado
                        if st_err is not None:
                            st_err.h_alvo_ultimo = None
                            st_err.draft_pendente_x.clear()
                            st_err.draft_pendente_ids.clear()
                    raise
                self._enfileirar_d2h_megagrafo_lote(B_bkt)
                self._consumir_pacote_mg_lote_e_overlap(
                    ativos,
                    B_bkt,
                    eh_longo_mg,
                    slot_ids_bkt,
                    entradas_por_req,
                    props_por_req,
                    permitir_overlap=permitir_overlap,
                    d2h_ja_enfileirado=True,
                    eh_temp=elegivel_megagrafo_lote_temp,
                    usar_spec_por_req=usar_spec_por_req,
                )
                return

            self._executar_target_lote_rapido(B_bkt, eh_longo_target, slot_ids_bkt)

            # 3. Verificação greedy (0 logits HBM3) ou Leviathan `δ = 0` para `temperatura > 0`.
            n_lidos = MAX_L_DEC + L_bkt
            self._pin_alvos_e_invalidas[:n_lidos].copy_(self._buf_alvos_e_invalidas_gpu[:n_lidos])
            invalidas_lote = self._pin_linhas_invalidas_np[:L_bkt].tolist()
            alvos_lote = self._pin_alvos_i32_np[:L_bkt].tolist()
            novos_por_req: list[list[int]] = []
            aceitos_por_req: list[int] = []
            eh_longo_draft = eh_longo_target

            for r_idx in range(B_bkt):
                base_r = r_idx * T
                if r_idx >= n_ativos:
                    aceitos_lote_np[r_idx] = 1
                    pos_ds_lote_np[r_idx] = 0
                    pos_s1_lote_np[r_idx] = 1
                    pos_s2_lote_np[r_idx] = 2
                    ids_ds_lote_np[base_r : base_r + T] = 0
                    continue

                trab = ativos[r_idx]
                st = trab.estado
                assert st is not None
                pp_r = float(getattr(trab, "presence_penalty", 0.0))
                if trab.temperatura <= 0.0 and pp_r == 0.0:
                    alvos_r = alvos_lote[base_r : base_r + T]
                    nb = 0
                    if len(trab.drafts) == PASSOS_DRAFT_MTP:
                        for k in range(PASSOS_DRAFT_MTP):
                            if alvos_r[k] == int(trab.drafts[k]):
                                nb += 1
                            else:
                                break
                    aceitos_r = nb + 1
                    novos_r = alvos_r[:aceitos_r]
                    if any(invalidas_lote[base_r : base_r + aceitos_r]):
                        trab.falha_numerica = trab.concluido = True
                else:
                    logits_4 = F.linear(
                        self._buf_mixed_final_lote[base_r : base_r + T], self.pesos_gpu["lm_head.weight"]
                    )
                    if len(trab.drafts) == PASSOS_DRAFT_MTP:
                        novos_r, nb = self._amostrar_especulativo_t4(
                            logits_4,
                            trab.drafts,
                            trab.temperatura,
                            trab.top_p,
                            top_k=int(getattr(trab, "top_k", 0)),
                            min_p=float(getattr(trab, "min_p", 0.0)),
                            presence_penalty=pp_r,
                            tokens_vistos=trab.tokens_gerados_unicos,
                        )
                        aceitos_r = nb + 1
                    else:
                        s0 = self._amostrar_logits(
                            logits_4[0],
                            trab.temperatura,
                            trab.top_p,
                            top_k=int(getattr(trab, "top_k", 0)),
                            min_p=float(getattr(trab, "min_p", 0.0)),
                            presence_penalty=pp_r,
                            tokens_vistos=trab.tokens_gerados_unicos,
                        )
                        aceitos_r = 1
                        novos_r = [s0]

                if not (1 <= aceitos_r <= T):
                    raise ValueError(
                        f"Invariant violated in _executar_passo_lote_batched: aceitos_r={aceitos_r} out of 1..{T}"
                    )
                aceitos_por_req.append(aceitos_r)
                novos_por_req.append(novos_r)

                pos_ant = trab.pos_atual
                prox_pos = pos_ant + aceitos_r
                aceitos_lote_np[r_idx] = aceitos_r
                pos_ds_lote_np[r_idx] = int(pos_ant)
                pos_s1_lote_np[r_idx] = int(prox_pos)
                pos_s2_lote_np[r_idx] = int(prox_pos + 1)
                for j_t in range(T):
                    ids_ds_lote_np[base_r + j_t] = novos_r[j_t] if j_t < aceitos_r else 0
                if (prox_pos + 2) > LIMIAR_QSA_FLASH_CAUSAL:
                    eh_longo_draft = True

                comprometidos = entradas_por_req[r_idx][:aceitos_r]
                st.estender_tokens_em_cache(comprometidos)
                dst_h = self._buf_h_alvo_por_slot[st.slot_id]
                if not espalhar_em_grafo:
                    dst_h.copy_(
                        self._buf_x_target_lote_final[base_r + aceitos_r - 1 : base_r + aceitos_r],
                        non_blocking=True,
                    )
                    st.h_alvo_ultimo = dst_h
                else:
                    # Invalida referência do passo anterior até `_executar_draft_lote_rapido` espalhar o novo `h_alvo` na GPU.
                    st.h_alvo_ultimo = None
                self._lookup_adicionar(st, comprometidos)
                self._acumular_lookup_compartilhado_req(trab.buf_lookup_comp, trab.sobrep_lookup_comp, comprometidos)

            # 4. Validação fail-loud no host (`1 <= aceitos <= T` em todos os `B_bkt` slots, ativos + padding, A3)
            #    seguida do replay do 2º HIP Graph (`commit_rollback + draft_sync + selecionar_raiz + draft_cadeia + espalhar`).
            for r_chk in range(B_bkt):
                ac_chk = int(aceitos_lote_np[r_chk])
                if not (1 <= ac_chk <= T):
                    raise ValueError(
                        f"Invariant violated before H2D in _executar_passo_lote_batched: "
                        f"aceitos_lote[{r_chk}]={ac_chk} out of 1..{T}"
                    )
            buf_h2d_d = getattr(self, "_buf_h2d_draft_lote_gpu", None)
            pin_h2d_d = getattr(self, "_pin_h2d_draft_lote", None)
            if (
                buf_h2d_d is not None
                and pin_h2d_d is not None
            ):
                buf_h2d_d.copy_(pin_h2d_d, non_blocking=True)
            else:
                self._buf_ids_draft_sync_lote_gpu[:L_bkt].copy_(self._pin_ids_draft_sync_lote[:L_bkt], non_blocking=True)
                buf_meta_d = getattr(self, "_buf_meta_draft_lote_i32_gpu", None)
                pin_meta_d = getattr(self, "_pin_meta_draft_lote_i32", None)
                if buf_meta_d is not None and pin_meta_d is not None:
                    buf_meta_d.copy_(pin_meta_d, non_blocking=True)
                else:
                    self._buf_aceitos_lote_gpu[:B_bkt].copy_(self._pin_aceitos_lote[:B_bkt], non_blocking=True)
                    self._buf_pos_draft_sync_lote_gpu[:B_bkt].copy_(self._pin_pos_draft_sync_lote[:B_bkt], non_blocking=True)
                    self._buf_pos_draft_s1_lote_gpu[:B_bkt].copy_(self._pin_pos_draft_s1_lote[:B_bkt], non_blocking=True)
                    self._buf_pos_draft_s2_lote_gpu[:B_bkt].copy_(self._pin_pos_draft_s2_lote[:B_bkt], non_blocking=True)

            try:
                self._executar_draft_lote_rapido(B_bkt, eh_longo_draft, slot_ids_bkt)
            except Exception:
                for trab_err in ativos:
                    st_err = trab_err.estado
                    if st_err is not None:
                        st_err.h_alvo_ultimo = None
                        st_err.draft_pendente_x.clear()
                        st_err.draft_pendente_ids.clear()
                raise

            if espalhar_em_grafo:
                for trab_ok in ativos:
                    st_ok = trab_ok.estado
                    if st_ok is not None:
                        st_ok.h_alvo_ultimo = self._buf_h_alvo_por_slot[st_ok.slot_id]

            self._pin_drafts_lote_i32[:, :B_bkt].copy_(self._buf_drafts_out_lote_i32_gpu[:, :B_bkt])
            drafts_lote_np = self._pin_drafts_lote_i32_np

            self._registrar_taps_mtp3_para_dflash2(
                ativos,
                B_bkt,
                T,
                aceitos_por_req,
                [int(tr.pos_atual) for tr in ativos],
            )
            for r_pp_fb, trab_pp_fb in enumerate(ativos):
                if float(getattr(trab_pp_fb, "presence_penalty", 0.0)) != 0.0 and trab_pp_fb.estado is not None:
                    self._marcar_presenca_tokens_host(trab_pp_fb.estado.slot_id, novos_por_req[r_pp_fb])

        # 5. Atualiza métricas, emite tokens nas filas de saída e prepara próximos drafts por requisição.
        self._passos_por_bucket[B_bkt] = self._passos_por_bucket.get(B_bkt, 0) + 1
        for r_idx, trab in enumerate(ativos):
            st = trab.estado
            assert st is not None
            aceitos_r = aceitos_por_req[r_idx]
            novos_r = novos_por_req[r_idx]
            self._total_passos_mtp += 1
            self._total_tokens_aceitos_mtp += aceitos_r
            trab.passos_mtp += 1
            trab.tokens_mtp += aceitos_r
            trab.soma_lote_exec += n_ativos
            trab.pos_atual += aceitos_r

            st.draft_pos_sinc = trab.pos_atual
            dst_xd = self._buf_x_d_raiz_por_slot[st.slot_id]
            dst_md1 = self._buf_mixed_d1_por_slot[st.slot_id]
            if not espalhar_em_grafo:
                dst_xd.copy_(self._buf_x_d_raiz_lote[r_idx : r_idx + 1], non_blocking=True)
                dst_md1.copy_(self._buf_mixed_d1_lote[r_idx : r_idx + 1], non_blocking=True)
            trab.x_d_raiz = dst_xd
            trab.mixed_d1_raiz = dst_md1

            if not self._consumir_tokens_trabalho(trab, novos_r):
                prox_tok = int(novos_r[-1])
                trab.tok_atual = prox_tok
                drafts_lk = self._consultar_lookup(st, prox_tok)
                if drafts_lk is not None:
                    trab.drafts = drafts_lk
                elif drafts_lote_np is not None and trab.pos_atual + T_PASSO_MTP <= self.contexto_max:
                    trab.drafts = drafts_lote_np[:PASSOS_DRAFT_MTP, r_idx].tolist()
                else:
                    trab.drafts = []

    @staticmethod
    def _publicar_logprobs(trab: _TrabalhoQwen4) -> None:
        """Põe na fila de saída as probabilidades que o controle registrou para os tokens recém-escolhidos.

        @param trab Trabalho com `controle`.
        @return None
        @llmdoc Chamado antes de `_consumir_tokens_trabalho`: o evento precede o texto do token, mesmo quando o texto fica
                retido por caractere incompleto ou sequência de parada, e inclui o token de fim, que não gera texto.
        """
        tokens = trab.controle.drenar_logprobs()
        if tokens:
            trab.fila_saida.put({"tipo": "logprobs", "tokens": tokens})

    @staticmethod
    def _exige_passo_unico(trab: _TrabalhoQwen4) -> bool:
        """Conta ao controle os tokens que o caminho rápido aceitou e diz se a vaga tem de andar 1 token neste passo.

        @param trab Trabalho ativo, com ou sem `controle`.
        @return `False` para o pedido comum e para o que só tem orçamento de raciocínio longe do limite ou já cumprido.
        """
        if trab.controle is None:
            return False
        if len(trab.gerados) > trab.tokens_observados:
            trab.controle.observar(trab.gerados[trab.tokens_observados :])
            trab.tokens_observados = len(trab.gerados)
        return trab.controle.exige_passo_unico(MARGEM_PASSO_UNICO_QWEN4)

    def _executar_passo_com_controle(self, ativos: list[_TrabalhoQwen4]) -> None:
        """Executa 1 passo de um lote em que ao menos uma vaga tem controle de saída.

        @param ativos Trabalhos ativos em decode (sob `_trava_gpu`).
        @return None
        @llmdoc Quem não exige passo único anda primeiro, pelo mesmo caminho que seguiria sem as outras (`B = 1` ou lote). Depois
                cada vaga que exige anda 1 token em `B = 1`. Nesse caso o passo antecipado fica desligado, porque ela reescreve
                os buffers estáticos do `B = 1`. A falha de uma vaga em passo único encerra só o pedido dela.
        """
        unicos = [trab for trab in ativos if self._exige_passo_unico(trab)]
        if unicos:
            self._permitir_overlap_passo_atual = False
            if self._voo_megagrafo_lote is not None or self._voo_megagrafo_b1 is not None:
                # O passo em voo pode ser da própria vaga: os tokens dele contam antes de decidir de novo.
                ativos = [trab for trab in self._drenar_voo_megagrafo(ativos) if not trab.concluido]
                unicos = [trab for trab in ativos if self._exige_passo_unico(trab)]
        ids_unicos = {id(trab) for trab in unicos}
        rapidos = [trab for trab in ativos if id(trab) not in ids_unicos]
        if len(rapidos) == 1:
            self._executar_passo_b1_trabalho(rapidos[0])
        elif rapidos:
            self._executar_passo_lote_batched(rapidos)

        for trab in unicos:
            assert trab.controle is not None and trab.estado is not None
            try:
                novo = self._executar_passo_controlado(
                    trab.estado,
                    trab.controle,
                    tok_atual=trab.tok_atual,
                    pos_atual=trab.pos_atual,
                    temperatura=trab.temperatura,
                    top_p=trab.top_p,
                    top_k=trab.top_k,
                    min_p=trab.min_p,
                    presence_penalty=trab.presence_penalty,
                    buf_lookup_comp=trab.buf_lookup_comp,
                    sobrep_lookup_comp=trab.sobrep_lookup_comp,
                )
            except Exception as exc:
                self._sincronizar_gpu_defensivo()
                self._falhar_trabalho(trab, f"{type(exc).__name__}: {exc}", resetar_slot=True)
                continue
            self._passos_por_bucket[1] = self._passos_por_bucket.get(1, 0) + 1
            trab.passos_mtp += 1
            trab.tokens_mtp += 1
            trab.soma_lote_exec += 1
            trab.pos_atual += 1
            trab.tok_atual = novo
            trab.drafts = []
            trab.x_d_raiz = trab.mixed_d1_raiz = None
            self._publicar_logprobs(trab)
            self._consumir_tokens_trabalho(trab, [novo])
            trab.tokens_observados = len(trab.gerados)

    def _estimar_novos_tokens_coalescencia(
        self,
        p_cand: _TrabalhoQwen4,
        *,
        limiar_curto: int | None = None,
    ) -> int:
        """Estima a quantidade líquida de novos tokens de prefill de `p_cand` sem tocar GPU nem mutar slots.

        @param p_cand Trabalho pendente candidato à coalescência ou priorização de admissão curta.
        @param limiar_curto Limiar opcional de atalho O(1) para prompts curtos (`None` usa o limiar de coalescência).
        @return Inteiro `>= 0` com o total estimado de tokens novos após descontar hits HBM3 ou Fork H2H.
        @llmdoc Consulta apenas em CPU os slots livres/ocupados (`tokens_em_cache`, `ckpt_prompt_tokens` e
                `ckpts_prefixo`) via `memoryview` zero-copy com fast-reject O(1) em 3 pontos (`0`, `tam-1`, `tam>>1`),
                espelhando exatamente `_selecionar_slot`. Permite coalescer lotes `4×128k` via Fork H2H CoW com
                sufixo líquido curto (`<= limiar`) e priorizar pedidos curtos/cache-hit (`<= 4096`) à frente de
                prefills frios multi-chunk (anti-HoL), preservando intacta a proteção A6.
        """
        prompt_ids = p_cand.prompt_ids
        n_prompt = len(prompt_ids)
        limiar_ef = int(
            limiar_curto
            if limiar_curto is not None
            else LIMIAR_PREFILL_CURTO_COALESCENCIA
        )
        if n_prompt <= limiar_ef or bool(getattr(p_cand, "resetar_sempre", False)):
            return n_prompt
        slots = getattr(self, "_slots", ())
        if not slots:
            return n_prompt
        livres_n = sum(1 for st in slots if not st.ocupado)
        if livres_n <= 0:
            return n_prompt

        digest_midia = getattr(p_cand, "digest_midia", b"")
        mv_cand_raw = getattr(p_cand, "mv_prompt", None)
        mv_p = (
            mv_cand_raw
            if (
                mv_cand_raw is not None
                and isinstance(mv_cand_raw, memoryview)
                and mv_cand_raw.format == "I"
                and mv_cand_raw.ndim == 1
                and mv_cand_raw.c_contiguous
                and len(mv_cand_raw) == n_prompt
            )
            else _criar_mv_tokens_u32(prompt_ids)
        )

        def _mv_prefixo_bate(mv_cand: memoryview, tam: int) -> bool:
            if len(mv_cand) != tam:
                return False
            if tam == 0:
                return True
            if (
                mv_p[0] != mv_cand[0]
                or mv_p[tam - 1] != mv_cand[tam - 1]
                or mv_p[tam >> 1] != mv_cand[tam >> 1]
            ):
                return False
            return mv_p[:tam] == mv_cand

        faixas_trab = getattr(p_cand, "faixas_midias", ())
        cache_dig_est: dict[int, bytes | None] = {}

        def _dig_ate_est(pos_cand: int) -> bytes | None:
            if pos_cand not in cache_dig_est:
                cache_dig_est[pos_cand] = digest_midias_ate(faixas_trab, pos_cand, digest_midia)
            return cache_dig_est[pos_cand]

        melhor_pref = 0
        for st in slots:
            draft_sinc = int(getattr(st, "draft_pos_sinc", 0))
            if not st.ocupado:
                n_cache = len(st.tokens_em_cache)
                if melhor_pref < n_cache < n_prompt:
                    dig_c = _dig_ate_est(n_cache)
                    if (
                        dig_c is not None
                        and st.digest_midia == dig_c
                        and st.h_alvo_ultimo is not None
                        and _mv_prefixo_bate(st.obter_mv_tokens_em_cache(), n_cache)
                    ):
                        melhor_pref = n_cache

                n_cp = len(st.ckpt_prompt_tokens)
                if melhor_pref < n_cp < n_prompt:
                    dig_cp = _dig_ate_est(n_cp)
                    if (
                        dig_cp is not None
                        and st.ckpt_prompt_digest_midia == dig_cp
                        and st.ckpt_prompt_h_alvo is not None
                        and st.ckpt_prompt_estados is not None
                        and _mv_prefixo_bate(st.obter_mv_ckpt_prompt(), n_cp)
                    ):
                        melhor_pref = n_cp

                ckpts_st = getattr(st, "ckpts_prefixo", None)
                if ckpts_st and livres_n == 1:
                    for pos_c, ckpt in sorted(ckpts_st.items(), key=lambda par: par[0], reverse=True):
                        if pos_c <= melhor_pref:
                            break
                        n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                        dig_m = _dig_ate_est(pos_c)
                        if (
                            n_prompt > pos_c
                            and dig_m is not None
                            and not ckpt.invalidado
                            and ckpt.estados_cpu
                            and ckpt.digest_midia == dig_m
                            and (ckpt.h_alvo is not None and draft_sinc >= pos_c)
                            and 0 < n_pags_c <= len(st.paginas)
                            and _mv_prefixo_bate(ckpt.obter_mv_tokens(), pos_c)
                        ):
                            melhor_pref = pos_c
                            break

            ckpts_src = getattr(st, "ckpts_prefixo", None)
            if ckpts_src and (st.ocupado or livres_n >= 2):
                for pos_c, ckpt in sorted(ckpts_src.items(), key=lambda par: par[0], reverse=True):
                    if pos_c <= melhor_pref:
                        break
                    n_pags_c = (pos_c + PAGINA_QSA - 1) // PAGINA_QSA
                    dig_m = _dig_ate_est(pos_c)
                    if (
                        n_prompt > pos_c
                        and dig_m is not None
                        and pos_c % PAGINA_QSA == 0
                        and not ckpt.invalidado
                        and ckpt.estados_cpu
                        and ckpt.digest_midia == dig_m
                        and (ckpt.h_alvo is not None and draft_sinc >= pos_c)
                        and 0 < n_pags_c <= len(st.paginas)
                        and _mv_prefixo_bate(ckpt.obter_mv_tokens(), pos_c)
                    ):
                        melhor_pref = pos_c
                        break

            pos_cp_src = len(st.ckpt_prompt_tokens)
            if st.ocupado and melhor_pref < pos_cp_src < n_prompt and pos_cp_src % PAGINA_QSA == 0:
                dig_cp_s = _dig_ate_est(pos_cp_src)
                if (
                    dig_cp_s is not None
                    and st.ckpt_prompt_digest_midia == dig_cp_s
                    and st.ckpt_prompt_estados is not None
                    and (st.ckpt_prompt_h_alvo is not None and draft_sinc >= pos_cp_src)
                    and 0 < (pos_cp_src // PAGINA_QSA) <= len(st.paginas)
                    and _mv_prefixo_bate(st.obter_mv_ckpt_prompt(), pos_cp_src)
                ):
                    melhor_pref = pos_cp_src

        return max(0, n_prompt - melhor_pref)

    def _prefill_elegivel_coalescencia_curta(self, ctx: _PrefillEmCursoQwen4) -> bool:
        """Indica se um prefill recém-preparado é curto o bastante para coalescer na subida de lote sem violar A6.

        @param ctx Contexto `_PrefillEmCursoQwen4` retornado por `_iniciar_prefill_trabalho`.
        @return `True` somente quando o trecho novo tem `<= limiar` tokens e no máximo
                1 chunk (ou 2 chunks apenas pelo corte `pos_ckpt_alvo` pré-sufixo).
        @llmdoc Garante que qualquer prefill longo/multi-chunk siga estritamente pelo caminho preemptivo A6
                intercalando decode entre chunks, enquanto rajadas de prefills curtos (ou forks 128k com sufixo curto)
                saltam direto ao bucket cheio sem desperdiçar passos de subida/descida B=1/2/4/5/6/7.
        """
        limiar_curto = int(
            LIMIAR_PREFILL_CURTO_COALESCENCIA
        )
        n_novos = max(0, len(ctx.prompt_ids) - int(ctx.inicio_pos))
        if n_novos > limiar_curto:
            return False
        n_chunks = len(ctx.limites_chunks)
        if n_chunks <= 1:
            return True
        return n_chunks == 2 and ctx.pos_ckpt_alvo is not None

    def _atualizar_ema_decode_a6_ms(self, dt_ms: float) -> None:
        """Atualiza a EMA suavizada da duração de um passo de decode para dimensionar rajadas A6.

        @param dt_ms Duração medida do passo de decode em milissegundos.
        @return None
        @llmdoc Ignora amostras não finitas ou fora de faixa razoável (`<= 0` ou `> 500 ms`).
        """
        if not math.isfinite(dt_ms) or dt_ms <= 0.0 or dt_ms > 500.0:
            return
        anterior = float(getattr(self, "_qwen4_a6_ema_decode_ms", self._limites.qwen4_passo_decode_inicial_ms))
        self._qwen4_a6_ema_decode_ms = (0.75 * anterior) + (0.25 * dt_ms)

    def _calcular_passos_decode_preemptivo_a6(self, dt_chunk_ms: float) -> int:
        """Calcula quantos passos de decode intercalar após um chunk preemptivo A6 de duração `dt_chunk_ms`.

        @param dt_chunk_ms Duração em milissegundos do chunk preemptivo recém-executado.
        @return Inteiro `>= 1` de passos de decode para a rajada antes do próximo chunk de prefill.
        @llmdoc No modo adaptativo padrão, escala em `[4..16]` (piso `6`), evitando inanição de decodes concorrentes
                durante prefills longos (paridade com `flash_next_engine.py`).
        """
        piso_cfg = max(1, int(getattr(self, "_qwen4_decode_passos_por_chunk_preemptivo", 1)))
        fracao = float(getattr(self, "_qwen4_a6_orcamento_decode_fracao", 0.0))
        if fracao <= 0.0 or not math.isfinite(dt_chunk_ms) or dt_chunk_ms <= 0.0:
            return piso_cfg
        ema_dec_ms = max(0.5, float(getattr(self, "_qwen4_a6_ema_decode_ms", self._limites.qwen4_passo_decode_inicial_ms)))
        passos_adapt = int(math.ceil((fracao * dt_chunk_ms) / ema_dec_ms))
        piso_efetivo = min(
            A6_PASSOS_DECODE_MAX_ADAPTATIVO_QWEN4,
            max(A6_PASSOS_DECODE_MIN_ADAPTATIVO_QWEN4, piso_cfg),
        )
        return min(A6_PASSOS_DECODE_MAX_ADAPTATIVO_QWEN4, max(piso_efetivo, passos_adapt))

    def _retirar_fila_com_prioridade_curta(
        self,
        max_retirar: int,
        *,
        somente_curtos: bool,
        furafila_atual: int,
    ) -> tuple[list[_TrabalhoQwen4], int]:
        """Retira trabalhos de `self._fila_trabalhos` priorizando prompts curtos ou com cache hit (`<= 4096` novos).

        @param max_retirar Limite máximo de trabalhos a retirar nesta rodada.
        @param somente_curtos Quando `True` (há `prefill_em_curso` longo pausado entre chunks), retira exclusivamente
                              candidatos com `<= limiar` tokens novos para admissão imediata sem bloquear o longo.
        @param furafila_atual Contador consecutivo de pedidos curtos que passaram à frente de um longo pendente/ativo.
        @return Tupla `(selecionados, novo_furafila_atual)`.
        @llmdoc Deve ser chamada sob `with self._cond_escalonador:` pela thread do escalonador. Elimina Head-of-Line
                Blocking de agentes curtos/cache-hit atrás de prefills frios gigantes (`100k–155k`) preservando ordem
                FIFO dentro de cada classe e aplicando teto anti-starvation (`MAX_FURAFILA_CURTOS_POR_LONGO_QWEN4=8`).
        """
        if max_retirar <= 0 or not self._fila_trabalhos or self._encerrando or self._fechado:
            return [], furafila_atual

        # Classifica sobre snapshot somente-leitura antes de mutar `self._fila_trabalhos` (segurança forte contra
        # exceções A3: se `_estimar_novos_tokens_coalescencia` falhar, nenhum pedido é perdido da fila).
        snapshot = list(self._fila_trabalhos)
        vivos: list[_TrabalhoQwen4] = []
        cancelados: list[_TrabalhoQwen4] = []
        for p_raw in snapshot:
            if p_raw.cancelado.is_set():
                cancelados.append(p_raw)
            else:
                vivos.append(p_raw)

        if not vivos:
            self._fila_trabalhos.clear()
            for p_canc in cancelados:
                p_canc.fila_saida.put(None)
            return [], furafila_atual


        limiar_prio = max(
            0,
            int(getattr(self, "_limiar_prefill_curto_prioridade", LIMIAR_PREFILL_CURTO_PRIORIDADE_QWEN4)),
        )
        max_furafila = max(
            1,
            int(getattr(self, "_max_furafila_curtos_por_longo", MAX_FURAFILA_CURTOS_POR_LONGO_QWEN4)),
        )

        curtos: list[tuple[int, _TrabalhoQwen4]] = []
        longos: list[tuple[int, _TrabalhoQwen4]] = []
        for idx_f, p_f in enumerate(vivos):
            if bool(getattr(p_f, "_desqualificado_prioridade_curta", False)):
                longos.append((idx_f, p_f))
                continue
            novos_est = self._estimar_novos_tokens_coalescencia(p_f, limiar_curto=limiar_prio)
            if novos_est <= limiar_prio:
                curtos.append((idx_f, p_f))
            else:
                longos.append((idx_f, p_f))

        selecionados_idxs: set[int] = set()
        selecionados: list[_TrabalhoQwen4] = []
        novo_furafila = int(furafila_atual)

        if somente_curtos:
            cota_fura = max(0, max_furafila - novo_furafila)
            limite_ef = min(max_retirar, cota_fura)
            for idx_c, p_c in curtos[:limite_ef]:
                selecionados.append(p_c)
                selecionados_idxs.add(idx_c)
                novo_furafila += 1
        elif not curtos or not longos:
            for idx_v, p_v in enumerate(vivos[:max_retirar]):
                selecionados.append(p_v)
                selecionados_idxs.add(idx_v)
            if longos:
                novo_furafila = 0
        else:
            idx_primeiro_longo = longos[0][0]
            if novo_furafila >= max_furafila:
                # Anti-starvation: garante admissão do longo mais antigo após `max_furafila` fura-filas seguidos.
                idx_l0, p_l0 = longos[0]
                selecionados.append(p_l0)
                selecionados_idxs.add(idx_l0)
                novo_furafila = 0
                rest_curtos = [par for par in curtos if par[0] not in selecionados_idxs]
                for idx_c, p_c in rest_curtos:
                    if len(selecionados) >= max_retirar:
                        break
                    selecionados.append(p_c)
                    selecionados_idxs.add(idx_c)
                for idx_l, p_l in longos[1:]:
                    if len(selecionados) >= max_retirar:
                        break
                    selecionados.append(p_l)
                    selecionados_idxs.add(idx_l)
            else:
                cota_fura = max(0, max_furafila - novo_furafila)
                for idx_c, p_c in curtos:
                    if len(selecionados) >= max_retirar:
                        break
                    eh_fura = idx_c > idx_primeiro_longo
                    if eh_fura:
                        if cota_fura <= 0:
                            break
                        cota_fura -= 1
                        novo_furafila += 1
                        self._total_admissoes_prioridade_curta = (
                            int(getattr(self, "_total_admissoes_prioridade_curta", 0)) + 1
                        )
                    selecionados.append(p_c)
                    selecionados_idxs.add(idx_c)
                for idx_l, p_l in longos:
                    if len(selecionados) >= max_retirar:
                        break
                    selecionados.append(p_l)
                    selecionados_idxs.add(idx_l)
                    if idx_l == idx_primeiro_longo:
                        novo_furafila = 0

        # Commit atômico na fila somente após classificação/seleção bem-sucedida.
        self._fila_trabalhos.clear()
        for p_canc in cancelados:
            p_canc.fila_saida.put(None)
        for idx_r, p_r in enumerate(vivos):
            if idx_r not in selecionados_idxs:
                self._fila_trabalhos.append(p_r)
        return selecionados, novo_furafila

    def _tem_folga_paginas_admissao_entre_chunks(
        self,
        p_cand: _TrabalhoQwen4,
        ativos: Sequence[_TrabalhoQwen4],
        prefill_em_curso: _PrefillEmCursoQwen4 | None = None,
    ) -> bool:
        """Verifica se há folga segura de páginas QSA para admitir `p_cand` entre chunks sem risco de OOM no decode (A4).

        @param p_cand Candidato curto/cache-hit a admitir enquanto `prefill_em_curso` pausa entre chunks.
        @param ativos Trabalhos atualmente em decode.
        @param prefill_em_curso Prefill longo pausado cuja margem futura de decode (`max_tokens`) também precisa
                                permanecer garantida no pool.
        @return `True` quando o pool comporta integralmente o prompt + `max_tokens` de `p_cand`, o crescimento
                restante (`max_tokens - len(gerados)`) de todos os `ativos` e o decode futuro (`max_tokens`) de
                `prefill_em_curso.trab`; `False` para manter `p_cand` na fila.
        """
        return tem_folga_paginas_entre_chunks(
            self._alocador_qsa,
            getattr(self, "_slots", ()),
            max(1, int(getattr(self, "contexto_max", 262144))),
            p_cand,
            ativos,
            prefill_em_curso.trab if prefill_em_curso is not None else None,
        )

    def _admitir_curtos_entre_chunks(
        self,
        candidatos: list[_TrabalhoQwen4],
        ativos: list[_TrabalhoQwen4],
        max_ativos: int,
        prefill_em_curso: _PrefillEmCursoQwen4 | None = None,
    ) -> tuple[list[_TrabalhoQwen4], list[_TrabalhoQwen4]]:
        """Admite pedidos curtos/cache-hit (`<= 4096` novos) em vagas livres enquanto `prefill_em_curso` pausa entre chunks.

        @param candidatos Pedidos previamente classificados como curtos retirados da fila.
        @param ativos Lista atual de trabalhos em decode (recebe os admitidos in-place).
        @param max_ativos Limite máximo de vagas simultâneas (`min(self.vagas, MAX_B_LOTE_QWEN4)`).
        @return Tupla `(ativos_atualizados, sobras_para_devolver_a_fila)`.
        @llmdoc Deve ser chamada sob `with self._trava_gpu:` com `prefill_em_curso is not None` e nenhum passo em voo.
                Revalida estimativa e folga completa de páginas QSA (A4) antes de cada candidato; após
                `_iniciar_prefill_trabalho`, confere o tamanho real `len(prompt_ids) - ctx_c.inicio_pos` (A1) e, se
                divergiu para multi-chunk `> limiar`, aborta com `encerrar_trabalho=False`, marca
                `_desqualificado_prioridade_curta = True` e devolve em `sobras`. Em exceção fatal inesperada, libera
                eventual slot do candidato em andamento e devolve à fila `p_atual` + `sobras` + cauda não processada
                (A3/A5), garantindo que nenhum consumidor fique pendurado nem falhe em dobro.
        """
        limiar_prio = max(
            0,
            int(getattr(self, "_limiar_prefill_curto_prioridade", LIMIAR_PREFILL_CURTO_PRIORIDADE_QWEN4)),
        )
        sobras: list[_TrabalhoQwen4] = []
        idx_k = 0
        p_atual: _TrabalhoQwen4 | None = None
        try:
            while idx_k < len(candidatos):
                p_c = candidatos[idx_k]
                idx_k += 1
                p_atual = p_c
                if p_c.cancelado.is_set():
                    p_c.fila_saida.put(None)
                    p_atual = None
                    continue
                if self._encerrando or self._fechado:
                    sobras.append(p_c)
                    p_atual = None
                    sobras.extend(candidatos[idx_k:])
                    idx_k = len(candidatos)
                    break
                # Reserva 1 vaga física para o `prefill_em_curso` longo que está pausado em sua própria vaga.
                if len(ativos) + 1 >= max_ativos:
                    sobras.append(p_c)
                    p_atual = None
                    sobras.extend(candidatos[idx_k:])
                    idx_k = len(candidatos)
                    break
                novos_agora = self._estimar_novos_tokens_coalescencia(p_c, limiar_curto=limiar_prio)
                if novos_agora > limiar_prio or not self._tem_folga_paginas_admissao_entre_chunks(
                    p_c, ativos, prefill_em_curso
                ):
                    sobras.append(p_c)
                    p_atual = None
                    continue
                self._em_curso_gpu = len(ativos) + 2
                self._lote_previsto_prefill = (
                    len(ativos) + 2 + (len(candidatos) - idx_k) + len(self._fila_trabalhos)
                )
                try:
                    ctx_c, entrou_c = self._iniciar_prefill_trabalho(p_c)
                finally:
                    self._lote_previsto_prefill = 0
                if ctx_c is None:
                    if entrou_c:
                        ativos.append(p_c)
                        self._total_admissoes_entre_chunks = (
                            int(getattr(self, "_total_admissoes_entre_chunks", 0)) + 1
                        )
                    p_atual = None
                    continue
                # A1: confere o tamanho REAL pós-seleção/restauração antes de executar síncrono entre chunks.
                novos_real_c = max(0, len(ctx_c.prompt_ids) - int(ctx_c.inicio_pos))
                if novos_real_c > limiar_prio:
                    self._abortar_prefill_em_curso(ctx_c, encerrar_trabalho=False)
                    setattr(p_c, "_desqualificado_prioridade_curta", True)
                    sobras.append(p_c)
                    p_atual = None
                    continue
                try:
                    abortado_c = False
                    while True:
                        if p_c.cancelado.is_set():
                            self._abortar_prefill_em_curso(ctx_c)
                            abortado_c = True
                            break
                        ctx_c.modo_preemptivo = False
                        if not self._executar_um_chunk_prefill_slot(ctx_c):
                            break
                    if not abortado_c:
                        res_c = self._finalizar_prefill_slot(ctx_c)
                        if self._concluir_admissao_trabalho(p_c, ctx_c.estado, ctx_c.inicio_pos, res_c):
                            ativos.append(p_c)
                            self._total_admissoes_entre_chunks = (
                                int(getattr(self, "_total_admissoes_entre_chunks", 0)) + 1
                            )
                except Exception as exc_c:
                    ctx_c.partes_x_final.clear()
                    ctx_c.inputs_embeds = None
                    ctx_c.pos_mrope_t = None
                    self._falhar_trabalho(p_c, f"{type(exc_c).__name__}: {exc_c}", resetar_slot=True)
                p_atual = None
        except Exception:
            restantes_exc: list[_TrabalhoQwen4] = []
            if p_atual is not None:
                if p_atual.estado is not None:
                    p_atual.estado.ocupado = False
                    p_atual.estado = None
                restantes_exc.append(p_atual)
            restantes_exc.extend(sobras)
            restantes_exc.extend(candidatos[idx_k:])
            if restantes_exc:
                with self._cond_escalonador:
                    for p_exc in reversed(restantes_exc):
                        self._fila_trabalhos.appendleft(p_exc)
            raise
        return ativos, sobras

    def _loop_escalonador(self) -> None:
        """Laço principal da thread única dona da GPU: admite prefills preemptivos e executa Batching `B=1..8`.

        @return None
        @llmdoc Agrupa automaticamente requisições simultâneas no menor bucket `B in 1..8`, mantendo
                `B=1` no caminho `T=8` Lookup + `T=4` MTP3. Prioriza na fila pedidos curtos/cache-hit (`<= 4096`
                tokens novos) à frente de prefills frios multi-chunk (anti-HoL com anti-starvation após `8` saltos) e
                permite admiti-los em vagas livres entre chunks de um `prefill_em_curso` longo mesmo quando `ativos`
                está vazio, executando chunks preemptivos A6 (`4096` tokens intercalados com `6..16` passos de decode
                em overlap Host-GPU) assim que houver decode concorrente.
        """
        ativos: list[_TrabalhoQwen4] = []
        novos_admitir: list[_TrabalhoQwen4] = []
        prefill_em_curso: _PrefillEmCursoQwen4 | None = None
        passos_decode_restantes_preemp: int = 0
        furafila_consecutivos: int = 0
        max_ativos = min(self.vagas, MAX_B_LOTE_QWEN4)
        try:
            while True:
                # 1. Drena cancelamentos sob `_trava_gpu` (tanto em `ativos` quanto em `prefill_em_curso`).
                precisa_drenar_ativos = bool(ativos and any(trab.cancelado.is_set() for trab in ativos))
                precisa_drenar_prefill = bool(
                    prefill_em_curso is not None
                    and prefill_em_curso.trab is not None
                    and prefill_em_curso.trab.cancelado.is_set()
                )
                if precisa_drenar_ativos or precisa_drenar_prefill:
                    restantes: list[_TrabalhoQwen4] = []
                    with self._trava_gpu:
                        if getattr(self, "_voo_megagrafo_lote", None) is not None or getattr(self, "_voo_megagrafo_b1", None) is not None:
                            ativos = self._drenar_voo_megagrafo(ativos)
                        if precisa_drenar_prefill and prefill_em_curso is not None:
                            self._abortar_prefill_em_curso(prefill_em_curso)
                            prefill_em_curso = None
                        for trab in ativos:
                            if trab.cancelado.is_set():
                                try:
                                    self._acumular_lookup_compartilhado_req(
                                        trab.buf_lookup_comp, trab.sobrep_lookup_comp, [], forcar_flush=True
                                    )
                                    if trab.estado is not None and not self._fechado:
                                        if trab.descartar_cache:
                                            self._resetar_estado_slot(trab.estado, salvar_em_ram=False)
                                        else:
                                            self._sincronizar_ple_ngram_slot(trab.estado)
                                except Exception as exc_canc:
                                    self._log(
                                        f"[engine-q4] Warning while draining cancellation req={trab.id_req}: "
                                        f"{type(exc_canc).__name__}: {exc_canc}"
                                    )
                                finally:
                                    if trab.estado is not None:
                                        trab.estado.ultimo_acesso = time.monotonic()
                                        trab.estado.ocupado = False
                                        trab.estado = None
                                    trab.concluido = True
                                    trab.finalizado_saida = True
                                    trab.fila_saida.put(None)
                            else:
                                restantes.append(trab)
                    ativos = restantes

                # 2. Aguarda trabalho quando ocioso e retira novos trabalhos respeitando prefill preemptivo.
                novos_admitir = []
                with self._cond_escalonador:
                    espera_s = ESPERA_OCIOSO_S
                    while (
                        not ativos
                        and prefill_em_curso is None
                        and not self._fila_trabalhos
                        and not self._encerrando
                        and not self._fechado
                    ):
                        if not self._cond_escalonador.wait(timeout=espera_s):
                            espera_s = 0.001 if self._cache_ram.crescer_no_ocioso() else 0.5
                    if (self._encerrando or self._fechado) and not ativos and prefill_em_curso is None:
                        while self._fila_trabalhos:
                            p = self._fila_trabalhos.popleft()
                            p.fila_saida.put({"tipo": "erro", "mensagem": "MotorQwen4MI300 shutting down"})
                            p.fila_saida.put(None)
                        self._em_curso_gpu = 0
                        return
                    if prefill_em_curso is not None:
                        pode_curto_entre_chunks = (
                            len(ativos) + 1 < max_ativos
                            and (not ativos or passos_decode_restantes_preemp <= 0)
                        )
                        if pode_curto_entre_chunks:
                            novos_admitir, furafila_consecutivos = self._retirar_fila_com_prioridade_curta(
                                max_ativos - len(ativos) - 1,
                                somente_curtos=True,
                                furafila_atual=furafila_consecutivos,
                            )
                    else:
                        vagas_livres = (1 if len(ativos) < max_ativos else 0) if ativos else max_ativos
                        novos_admitir, furafila_consecutivos = self._retirar_fila_com_prioridade_curta(
                            vagas_livres,
                            somente_curtos=False,
                            furafila_atual=furafila_consecutivos,
                        )

                # 3. Admite prefills (direto se `ativos` vazio; 1 chunk preemptivo se `ativos` não vazio) + 1 decode.
                with self._trava_gpu:
                    if self._encerrando or self._fechado:
                        if getattr(self, "_voo_megagrafo_lote", None) is not None or getattr(self, "_voo_megagrafo_b1", None) is not None:
                            ativos = self._drenar_voo_megagrafo(ativos, encerrando=True)
                        if prefill_em_curso is not None:
                            trab_pre = prefill_em_curso.trab
                            prefill_em_curso.partes_x_final.clear()
                            prefill_em_curso.inputs_embeds = None
                            prefill_em_curso.pos_mrope_t = None
                            prefill_em_curso = None
                            if trab_pre is not None:
                                self._falhar_trabalho(
                                    trab_pre, "MotorQwen4MI300 shutting down", resetar_slot=True
                                )
                        for p in novos_admitir:
                            p.fila_saida.put({"tipo": "erro", "mensagem": "MotorQwen4MI300 shutting down"})
                            p.fila_saida.put(None)
                        novos_admitir.clear()
                        for trab in ativos:
                            self._falhar_trabalho(trab, "MotorQwen4MI300 shutting down", resetar_slot=False)
                        ativos.clear()
                        self._em_curso_gpu = 0
                        return

                    # Blindagem 1: drena qualquer passo Mega-Grafo em voo antes de rodar prefill ou mudar `ativos`.
                    vai_rodar_chunk_preemp = bool(
                        prefill_em_curso is not None and (not ativos or passos_decode_restantes_preemp <= 0)
                    )
                    if (
                        (getattr(self, "_voo_megagrafo_lote", None) is not None or getattr(self, "_voo_megagrafo_b1", None) is not None)
                        and (bool(novos_admitir) or vai_rodar_chunk_preemp or not ativos)
                    ):
                        ativos = self._drenar_voo_megagrafo(ativos)

                    # Anti-HoL entre chunks: se há um `prefill_em_curso` longo pausado e chegaram pedidos
                    # curtos/cache-hit (`<= 4096` novos) com vaga física livre, admite-os imediatamente antes do
                    # próximo chunk (mesmo quando `ativos` estava vazio!).
                    if prefill_em_curso is not None and novos_admitir:
                        candidatos_curtos = novos_admitir
                        novos_admitir = []
                        ativos, sobras_curtos = self._admitir_curtos_entre_chunks(
                            candidatos_curtos, ativos, max_ativos, prefill_em_curso
                        )
                        if sobras_curtos:
                            with self._cond_escalonador:
                                for p_s in reversed(sobras_curtos):
                                    self._fila_trabalhos.appendleft(p_s)

                    if not ativos:
                        passos_decode_restantes_preemp = 0
                        # Sem ninguém decodificando: executa 1 chunk cheio (`modo_preemptivo=False`, 16k -> preserva
                        # grade canônica Tier-2 `c16384` e 0 overhead extra quando só há longos na fila, A2) e cede
                        # ao topo do laço para admitir eventuais curtos/cache-hit que cheguem durante o chunk.
                        if prefill_em_curso is not None:
                            ctx_dir = prefill_em_curso
                            trab_dir = ctx_dir.trab
                            self._em_curso_gpu = 1
                            if trab_dir is not None and trab_dir.cancelado.is_set():
                                self._abortar_prefill_em_curso(ctx_dir)
                                prefill_em_curso = None
                            else:
                                try:
                                    ctx_dir.modo_preemptivo = False
                                    tem_mais_dir = self._executar_um_chunk_prefill_slot(ctx_dir)
                                    furafila_consecutivos = 0
                                    if not tem_mais_dir:
                                        res_pre = self._finalizar_prefill_slot(ctx_dir)
                                        prefill_em_curso = None
                                        if trab_dir is not None and self._concluir_admissao_trabalho(
                                            trab_dir, ctx_dir.estado, ctx_dir.inicio_pos, res_pre
                                        ):
                                            ativos.append(trab_dir)
                                except Exception as exc_dir:
                                    ctx_dir.partes_x_final.clear()
                                    ctx_dir.inputs_embeds = None
                                    ctx_dir.pos_mrope_t = None
                                    prefill_em_curso = None
                                    if trab_dir is not None:
                                        self._falhar_trabalho(
                                            trab_dir,
                                            f"{type(exc_dir).__name__}: {exc_dir}",
                                            resetar_slot=True,
                                        )

                        # A6 + Coalescência de Admissão Curta:
                        # - Quando `ativos` está vazio e chegam múltiplos prefills CURTOS de 1 chunk (ex. rajada B=8),
                        #   coalesce até `max_ativos` dentro de `ORCAMENTO_PREFILL_CURTO_COALESCENCIA` (com re-poll
                        #   não-bloqueante da fila) para saltar direto ao bucket cheio sem desperdiçar 14 passos
                        #   subutilizados de rampa de subida/descida.
                        # - Assim que encontrar qualquer prefill multi-chunk ou exceder o orçamento curto, interrompe
                        #   imediatamente preservando 100% o contrato A6 (decodifica `ativos` antes do 1º chunk longo).
                        limiar_curto = int(
                            LIMIAR_PREFILL_CURTO_COALESCENCIA
                        )
                        orcamento_curto = int(
                            ORCAMENTO_PREFILL_CURTO_COALESCENCIA
                        )
                        tokens_rajada = 0
                        rajada_curta_ativa = False
                        while novos_admitir and not ativos and prefill_em_curso is None:
                            p = novos_admitir.pop(0)
                            if p.cancelado.is_set():
                                p.fila_saida.put(None)
                                continue
                            self._em_curso_gpu = len(ativos) + 1
                            self._lote_previsto_prefill = (
                                len(ativos) + len(novos_admitir) + len(self._fila_trabalhos) + 1
                            )
                            try:
                                ctx_p0, entrou_p0 = self._iniciar_prefill_trabalho(p)
                            finally:
                                self._lote_previsto_prefill = 0
                            if ctx_p0 is None:
                                if entrou_p0:
                                    ativos.append(p)
                                    novos_p0_im = max(0, len(p.prompt_ids) - int(getattr(p, "reaproveitados", 0)))
                                    rajada_curta_ativa = novos_p0_im <= limiar_curto
                                    tokens_rajada += novos_p0_im
                                continue
                            era_curto_p0 = self._prefill_elegivel_coalescencia_curta(ctx_p0)
                            novos_p0 = max(0, len(ctx_p0.prompt_ids) - int(ctx_p0.inicio_pos))
                            try:
                                abortado_p0 = False
                                if not era_curto_p0:
                                    # Prefill longo multi-chunk ocioso: roda 1 chunk cheio (`modo_preemptivo=False`,
                                    # 16k -> preserva grade canônica Tier-2 `c16384`, A2) e cede ao topo do laço para
                                    # admitir eventuais pedidos curtos/cache-hit que cheguem durante o chunk!
                                    if p.cancelado.is_set():
                                        self._abortar_prefill_em_curso(ctx_p0)
                                        abortado_p0 = True
                                    else:
                                        ctx_p0.modo_preemptivo = False
                                        tem_mais_p0 = self._executar_um_chunk_prefill_slot(ctx_p0)
                                        furafila_consecutivos = 0
                                        if tem_mais_p0:
                                            prefill_em_curso = ctx_p0
                                            break
                                else:
                                    while True:
                                        if p.cancelado.is_set():
                                            self._abortar_prefill_em_curso(ctx_p0)
                                            abortado_p0 = True
                                            break
                                        ctx_p0.modo_preemptivo = False
                                        if not self._executar_um_chunk_prefill_slot(ctx_p0):
                                            break
                                if not abortado_p0:
                                    res_p0 = self._finalizar_prefill_slot(ctx_p0)
                                    if self._concluir_admissao_trabalho(p, ctx_p0.estado, ctx_p0.inicio_pos, res_p0):
                                        ativos.append(p)
                                        rajada_curta_ativa = era_curto_p0
                                        tokens_rajada += novos_p0
                            except Exception as exc_p0:
                                ctx_p0.partes_x_final.clear()
                                ctx_p0.inputs_embeds = None
                                ctx_p0.pos_mrope_t = None
                                self._falhar_trabalho(p, f"{type(exc_p0).__name__}: {exc_p0}", resetar_slot=True)

                        while (
                            rajada_curta_ativa
                            and ativos
                            and prefill_em_curso is None
                            and len(ativos) < max_ativos
                            and tokens_rajada < orcamento_curto
                            and not self._encerrando
                            and not self._fechado
                        ):
                            if not novos_admitir:
                                with self._cond_escalonador:
                                    folga_q = max_ativos - len(ativos)
                                    while folga_q > 0 and self._fila_trabalhos and not self._encerrando and not self._fechado:
                                        p_rep = self._fila_trabalhos.popleft()
                                        if p_rep.cancelado.is_set():
                                            p_rep.fila_saida.put(None)
                                            continue
                                        novos_admitir.append(p_rep)
                                        folga_q -= 1
                            if not novos_admitir:
                                break
                            p_cand = novos_admitir[0]
                            if p_cand.cancelado.is_set():
                                novos_admitir.pop(0)
                                p_cand.fila_saida.put(None)
                                continue
                            novos_est = self._estimar_novos_tokens_coalescencia(p_cand)
                            if (
                                novos_est > limiar_curto
                                or tokens_rajada + novos_est > orcamento_curto
                            ):
                                break
                            novos_admitir.pop(0)
                            self._em_curso_gpu = len(ativos) + 1
                            self._lote_previsto_prefill = (
                                len(ativos) + len(novos_admitir) + len(self._fila_trabalhos) + 1
                            )
                            try:
                                ctx_c, entrou_c = self._iniciar_prefill_trabalho(p_cand)
                            finally:
                                self._lote_previsto_prefill = 0
                            if ctx_c is None:
                                if entrou_c:
                                    ativos.append(p_cand)
                                    tokens_rajada += max(
                                        0, len(p_cand.prompt_ids) - int(getattr(p_cand, "reaproveitados", 0))
                                    )
                                continue
                            if not self._prefill_elegivel_coalescencia_curta(ctx_c):
                                # Multi-chunk detectado: preserva A6 sem rodar nenhum chunk antes do 1º decode de `ativos`.
                                prefill_em_curso = ctx_c
                                break
                            novos_c = max(0, len(ctx_c.prompt_ids) - int(ctx_c.inicio_pos))
                            try:
                                abortado_c = False
                                while True:
                                    if p_cand.cancelado.is_set():
                                        self._abortar_prefill_em_curso(ctx_c)
                                        abortado_c = True
                                        break
                                    ctx_c.modo_preemptivo = False
                                    if not self._executar_um_chunk_prefill_slot(ctx_c):
                                        break
                                if not abortado_c:
                                    res_c = self._finalizar_prefill_slot(ctx_c)
                                    if self._concluir_admissao_trabalho(p_cand, ctx_c.estado, ctx_c.inicio_pos, res_c):
                                        ativos.append(p_cand)
                                        tokens_rajada += novos_c
                            except Exception as exc_c:
                                ctx_c.partes_x_final.clear()
                                ctx_c.inputs_embeds = None
                                ctx_c.pos_mrope_t = None
                                self._falhar_trabalho(p_cand, f"{type(exc_c).__name__}: {exc_c}", resetar_slot=True)

                        if novos_admitir and (ativos or prefill_em_curso is not None):
                            with self._cond_escalonador:
                                for p_sobra in reversed(novos_admitir):
                                    self._fila_trabalhos.appendleft(p_sobra)
                            novos_admitir.clear()
                    else:
                        # Há requisições decodificando: executa 1 chunk preemptivo A6 a cada rajada adaptativa de
                        # `6..16` passos de decode, evitando inanição de decode durante prefills longos.
                        if prefill_em_curso is not None and passos_decode_restantes_preemp > 0:
                            passos_decode_restantes_preemp -= 1
                        else:
                            passos_decode_restantes_preemp = 0
                            if prefill_em_curso is None and novos_admitir:
                                p = novos_admitir.pop(0)
                                if p.cancelado.is_set():
                                    p.fila_saida.put(None)
                                else:
                                    self._lote_previsto_prefill = (
                                        len(ativos) + len(novos_admitir) + len(self._fila_trabalhos) + 1
                                    )
                                    try:
                                        ctx_novo, entrou_imed = self._iniciar_prefill_trabalho(p)
                                    finally:
                                        self._lote_previsto_prefill = 0
                                    if ctx_novo is not None:
                                        prefill_em_curso = ctx_novo
                                    elif entrou_imed:
                                        ativos.append(p)

                            if prefill_em_curso is not None:
                                self._em_curso_gpu = len(ativos) + 1
                                pre_concluir = prefill_em_curso
                                trab_pre = pre_concluir.trab
                                if trab_pre is not None and trab_pre.cancelado.is_set():
                                    self._abortar_prefill_em_curso(pre_concluir)
                                    prefill_em_curso = None
                                else:
                                    try:
                                        pre_concluir.modo_preemptivo = True
                                        t0_chunk_pre = time.perf_counter()
                                        tem_mais = self._executar_um_chunk_prefill_slot(pre_concluir)
                                        dt_chunk_ms = (time.perf_counter() - t0_chunk_pre) * 1000.0
                                        furafila_consecutivos = 0
                                        if not tem_mais:
                                            res_pre = self._finalizar_prefill_slot(pre_concluir)
                                            prefill_em_curso = None
                                            if trab_pre is not None and self._concluir_admissao_trabalho(
                                                trab_pre, pre_concluir.estado, pre_concluir.inicio_pos, res_pre
                                            ):
                                                ativos.append(trab_pre)
                                        else:
                                            passos_cfg = self._calcular_passos_decode_preemptivo_a6(dt_chunk_ms)
                                            passos_decode_restantes_preemp = max(0, passos_cfg - 1)
                                    except Exception as exc_pre:
                                        pre_concluir.partes_x_final.clear()
                                        pre_concluir.inputs_embeds = None
                                        pre_concluir.pos_mrope_t = None
                                        prefill_em_curso = None
                                        passos_decode_restantes_preemp = 0
                                        if trab_pre is not None:
                                            self._falhar_trabalho(
                                                trab_pre,
                                                f"{type(exc_pre).__name__}: {exc_pre}",
                                                resetar_slot=True,
                                            )

                    self._em_curso_gpu = len(ativos) + (1 if prefill_em_curso is not None else 0)
                    if not ativos:
                        continue

                    em_rajada_preemp = prefill_em_curso is not None and passos_decode_restantes_preemp > 0
                    if em_rajada_preemp:
                        self._permitir_overlap_passo_atual = bool(
                            not self._fechado
                            and not any(trab.cancelado.is_set() for trab in ativos)
                            and (prefill_em_curso.trab is None or not prefill_em_curso.trab.cancelado.is_set())
                        )
                    else:
                        self._permitir_overlap_passo_atual = bool(
                            prefill_em_curso is None
                            and not self._tem_pendencia_escalonador(n_ativos=len(ativos))
                        )
                    try:
                        t0_dec_passo = time.perf_counter()
                        if any(trab.controle is not None for trab in ativos):
                            self._executar_passo_com_controle(ativos)
                        elif len(ativos) == 1:
                            self._executar_passo_b1_trabalho(ativos[0])
                        else:
                            self._executar_passo_lote_batched(ativos)
                        self._atualizar_ema_decode_a6_ms((time.perf_counter() - t0_dec_passo) * 1000.0)
                    except Exception as exc:
                        self._sincronizar_gpu_defensivo()
                        self._voo_megagrafo_lote = None
                        self._voo_megagrafo_b1 = None
                        msg = f"{type(exc).__name__}: {exc}"
                        for trab in ativos:
                            self._falhar_trabalho(trab, msg, resetar_slot=True)
                        ativos.clear()
                        self._em_curso_gpu = 1 if prefill_em_curso is not None else 0
                        continue

                    proximos: list[_TrabalhoQwen4] = []
                    for trab in ativos:
                        if trab.concluido:
                            if not getattr(trab, "finalizado_saida", False):
                                self._finalizar_trabalho(trab)
                        else:
                            proximos.append(trab)
                    ativos = proximos
                    self._em_curso_gpu = len(ativos) + (1 if prefill_em_curso is not None else 0)
        except Exception as exc_fatal:
            # A11: garante que nenhuma falha inesperada deixe consumidores pendurados em `fila_saida.get()` ou slots presos.
            tinha_voo_fatal = bool(
                getattr(self, "_voo_megagrafo_lote", None) is not None
                or getattr(self, "_voo_megagrafo_b1", None) is not None
            )
            if tinha_voo_fatal:
                self._sincronizar_gpu_defensivo()
                self._voo_megagrafo_lote = None
                self._voo_megagrafo_b1 = None
            msg_fatal = f"Fatal failure in the Qwen4 scheduler: {type(exc_fatal).__name__}: {exc_fatal}"
            self._log(f"[engine-q4] {msg_fatal}")
            if prefill_em_curso is not None:
                trab_pre_f = prefill_em_curso.trab
                st_pre_f = prefill_em_curso.estado
                pode_manter_base = (
                    st_pre_f is not None
                    and prefill_em_curso.inicio_pos > 0
                    and not prefill_em_curso.restaurou_ckpt_ou_ram
                    and len(st_pre_f.tokens_em_cache) == prefill_em_curso.inicio_pos
                )
                lim_ckpts_pre = prefill_em_curso.inicio_pos if pode_manter_base else 0
                prefill_em_curso.partes_x_final.clear()
                prefill_em_curso.inputs_embeds = None
                prefill_em_curso.pos_mrope_t = None
                prefill_em_curso = None
                if trab_pre_f is not None:
                    self._falhar_trabalho(
                        trab_pre_f,
                        msg_fatal,
                        resetar_slot=False,
                        limite_ckpts_validos=lim_ckpts_pre,
                    )
                elif st_pre_f is not None and not self._fechado:
                    try:
                        self._invalidar_ckpts_apos_pos(st_pre_f, lim_ckpts_pre)
                        if len(st_pre_f.ckpt_prompt_tokens) > lim_ckpts_pre:
                            self._sincronizar_evento_ckpt_prompt(st_pre_f)
                            st_pre_f.definir_ckpt_prompt_tokens(())
                            st_pre_f.ckpt_prompt_estados = None
                            st_pre_f.ckpt_prompt_h_alvo = None
                            st_pre_f.ckpt_prompt_digest_midia = b""
                            st_pre_f.ckpt_prompt_mrope_delta = 0
                            st_pre_f.ckpt_prompt_pos_prefill_puro = 0
                        st_pre_f.draft_pos_sinc = min(int(st_pre_f.draft_pos_sinc), lim_ckpts_pre)
                        st_pre_f.pos_prefill_puro = min(int(st_pre_f.pos_prefill_puro), lim_ckpts_pre)
                        st_pre_f.geracao += 1
                    except Exception:
                        pass
            for trab in ativos:
                self._falhar_trabalho(trab, msg_fatal, resetar_slot=tinha_voo_fatal)
            ativos.clear()
            for p in novos_admitir:
                self._falhar_trabalho(p, msg_fatal, resetar_slot=False)
            novos_admitir.clear()
            with self._cond_escalonador:
                while self._fila_trabalhos:
                    p = self._fila_trabalhos.popleft()
                    p.fila_saida.put({"tipo": "erro", "mensagem": msg_fatal})
                    p.fila_saida.put(None)
            self._em_curso_gpu = 0

    # =============================================================================================
    # API PÚBLICA COMPATÍVEL COM `MotorStandaloneMI300`
    # =============================================================================================

    def _formatar_prompt_ids_sync(
        self,
        mensagens: list[dict[str, Any]],
        *,
        sistema: str = "",
        ferramentas: list[Any] | None = None,
        variaveis_template: dict[str, Any] | None = None,
        prefixo_forcado: str = "",
        midias: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Codifica a conversa no formato oficial do Qwen4 de forma síncrona (executado dentro de `_pool_prep`).

        @param mensagens Lista de mensagens `{papel, conteudo, ...}`.
        @param sistema Prompt de sistema opcional.
        @param ferramentas Lista opcional de ferramentas.
        @param variaveis_template Opções do formato (`enable_thinking`, `reasoning_effort`, `preserve_thinking`).
        @param prefixo_forcado Prefixo de saída forçada quando aplicável.
        @param midias Lista opcional de mídias reais, na ordem das partes visuais das mensagens.
        @return Lista de IDs inteiros prontos para prefill.
        @throws ErroFormatoConversa Conversa ou opção que o formato oficial recusa.
        @llmdoc Isolada fora de `_trava_gpu` no `PoolPreprocessamentoCPU` para não bloquear o escalonador GPU. O adaptador
                HTTP conta tokens com o mesmo `CodificadorQwen4`.
        """
        return self._formato_conversa.formatar(
            mensagens,
            sistema=sistema,
            ferramentas=ferramentas,
            variaveis_template=variaveis_template,
            prefixo_forcado=prefixo_forcado,
            midias=midias,
        )

    def formatar_prompt_ids(
        self,
        mensagens: list[dict[str, Any]],
        *,
        sistema: str = "",
        ferramentas: list[Any] | None = None,
        variaveis_template: dict[str, Any] | None = None,
        prefixo_forcado: str = "",
        midias: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Converte mensagens do contrato HTTP em IDs de tokens no `PoolPreprocessamentoCPU` fora de `_trava_gpu`.

        @param mensagens Lista de mensagens `{papel, conteudo, ...}`.
        @param sistema Prompt de sistema opcional.
        @param ferramentas Lista opcional de ferramentas.
        @param variaveis_template Opções de template (ex.: `enable_thinking`).
        @param prefixo_forcado Prefixo de saída forçada quando aplicável.
        @param midias Lista opcional de mídias reais cujos marcadores posicionais devem ser preservados intactos.
        @return Lista de IDs inteiros prontos para prefill.
        @llmdoc Contrato idêntico ao de `MotorStandaloneMI300.formatar_prompt_ids`, executando a formatação e
                tokenização no pool dedicado de CPU (`self._pool_prep`) sem adquirir `_trava_gpu`.
        """
        if not self._fechado and not self._encerrando:
            try:
                fut = self._pool_prep.tokenizar_async(
                    self._formatar_prompt_ids_sync,
                    mensagens,
                    sistema=sistema,
                    ferramentas=ferramentas,
                    variaveis_template=variaveis_template,
                    prefixo_forcado=prefixo_forcado,
                    midias=midias,
                )
                return fut.result()
            except RuntimeError:
                pass
        return self._formatar_prompt_ids_sync(
            mensagens,
            sistema=sistema,
            ferramentas=ferramentas,
            variaveis_template=variaveis_template,
            prefixo_forcado=prefixo_forcado,
            midias=midias,
        )

    def _executar_geracao_interna(
        self,
        *,
        id_req: str,
        prompt_ids: list[int],
        max_tokens: int,
        temperatura: float,
        top_p: float,
        parar: list[str],
        parar_em_eos: bool,
        resetar_sempre: bool,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        midias: list[dict[str, Any]] | None = None,
        midias_prep: EntradaMultimodalPreparada | None = None,
        controle: ControleSaida | None = None,
        descartar_cache: bool = False,
        leitura_fixa: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Executa prefill + decode especulativo MTP3 em streaming adquirindo `_trava_gpu` apenas por passo GPU.

        @param id_req Identificador da requisição.
        @param prompt_ids Lista não vazia de IDs de entrada (já expandidos quando `midias_prep` é fornecido).
        @param max_tokens Máximo de tokens novos (`>= 0`).
        @param temperatura Temperatura finita (`>= 0.0`; `0.0` = greedy MTP3).
        @param top_p Nucleus sampling finito (`0.0..1.0`).
        @param parar Lista de sequências textuais de parada.
        @param parar_em_eos Se True, para ao emitir qualquer token em `self.eos_ids`.
        @param resetar_sempre Se True, ignora cache de prefixo (provas reprodutíveis).
        @param midias Lista opcional de mídias brutas (usada quando `midias_prep` não foi pré-processado antes).
        @param midias_prep Resultado opcional de `preparar_entrada_multimodal` já processado em CPU fora da trava GPU.
        @param controle Controle de saída do pedido; enquanto ele exigir, a vaga anda 1 token por passo, sem rascunho.
        @param descartar_cache Se True, o slot é zerado ao fim e nada do pedido fica em cache de prefixo.
        @param leitura_fixa True no pedido com semente: lê o prompt em pedaços do mesmo tamanho, com ou sem vizinhos.
        @return Iterador de eventos `inicio`/`fase`/`logprobs`/`texto`/`fim`/`erro`.
        @llmdoc Nunca segura `_trava_gpu` através de `yield` (A15), impedindo que clientes lentos bloqueiem
                outras requisições ou o `fechar()` em SIGTERM. Em caso de erro, reseta o slot antes de liberar.
        """
        max_tokens, temperatura, top_p = _validar_parametros_amostragem(max_tokens, temperatura, top_p)
        top_k, min_p = _validar_filtros_extras_amostragem(top_k, min_p)
        presence_penalty = _validar_presence_penalty(presence_penalty)
        if self._encerrando or self._fechado:
            yield {"tipo": "erro", "mensagem": "MotorQwen4MI300 is already shut down"}
            return

        if midias_prep is None and midias:
            if getattr(self, "_torre_visual", None) is None or getattr(self, "_prep_visao", None) is None:
                yield {
                    "tipo": "erro",
                    "mensagem": "Loaded checkpoint has no vision tower enabled for multimodal inputs",
                    "pedido_invalido": True,
                }
                return
            try:
                midias_prep = preparar_entrada_multimodal(prompt_ids, midias, self._prep_visao)
                prompt_ids = midias_prep.prompt_ids
            except (ValueError, TypeError) as exc:
                yield {"tipo": "erro", "mensagem": str(exc), "pedido_invalido": True}
                return

        digest_midia = midias_prep.digest_midia if midias_prep is not None else b""
        pos_mrope_3d = midias_prep.pos_mrope_3d if midias_prep is not None else None
        mrope_delta = midias_prep.mrope_delta if midias_prep is not None else 0

        # Caminho padrão Continuous Batching `B = 1 / 2 / 4 / 8`: enfileira no escalonador e consome `fila_saida`.
        th_esc = getattr(self, "_thread_escalonador", None)
        if th_esc is not None and th_esc.is_alive():
            prompt_ids_int = [int(x) for x in prompt_ids]
            trab = _TrabalhoQwen4(
                id_req=id_req,
                prompt_ids=prompt_ids_int,
                mv_prompt=_criar_mv_tokens_u32(prompt_ids_int),
                max_tokens=max_tokens,
                temperatura=temperatura,
                top_p=top_p,
                top_k=int(top_k),
                min_p=float(min_p),
                presence_penalty=float(presence_penalty),
                parar=list(parar),
                parar_em_eos=bool(parar_em_eos),
                resetar_sempre=bool(resetar_sempre),
                conversa_uid=self._novo_uid_conversa_lookup(),
                digest_midia=digest_midia,
                faixas_midias=midias_prep.faixas_midias if midias_prep is not None else (),
                pos_mrope_3d=pos_mrope_3d,
                mrope_delta=mrope_delta,
                midias_imagens=midias_prep.midias_imagens if midias_prep is not None else (),
                midias_videos=midias_prep.midias_videos if midias_prep is not None else (),
                controle=controle,
                descartar_cache=descartar_cache,
                leitura_fixa=leitura_fixa,
            )
            try:
                self._enfileirar_trabalho(trab)
            except RuntimeError as exc:
                yield {"tipo": "erro", "mensagem": str(exc)}
                return
            try:
                while True:
                    ev = trab.fila_saida.get()
                    if ev is None:
                        break
                    yield ev
            finally:
                trab.cancelado.set()
                with self._cond_escalonador:
                    self._cond_escalonador.notify()
            return

        n_entrada = len(prompt_ids)
        estado: EstadoSlotQwen4 | None = None
        reaproveitados = 0
        entrada_ram: EntradaPrefixoRAM | None = None
        evento_inicio: dict[str, Any] | None = None
        t_inicio = time.monotonic()

        # 1. Prepara `memoryview` uint32 FORA de `_trava_gpu` e reserva slot livre (sem segurar trava em yield).
        mv_prompt = _criar_mv_tokens_u32(prompt_ids)
        with self._cond_slots:
            while not self._encerrando and not self._fechado and all(st.ocupado for st in self._slots):
                self._cond_slots.wait(timeout=0.1)
            if not self._encerrando and not self._fechado:
                estado, reaproveitados, entrada_ram = self._selecionar_slot(
                    prompt_ids,
                    resetar_sempre,
                    digest_midia,
                    mv_prompt=mv_prompt,
                    faixas_midias=midias_prep.faixas_midias if midias_prep is not None else (),
                )
                self._total_requisicoes += 1

        if estado is None:
            yield {"tipo": "erro", "mensagem": "MotorQwen4MI300 is already shut down"}
            return

        estado_liberado = False
        slot_corrompido = False
        conversa_uid = self._novo_uid_conversa_lookup()
        cauda_prompt_lk = prompt_ids[-(LOOKUP_MAX_NGRAM - 1) :] if LOOKUP_MAX_NGRAM > 1 else []
        buf_lookup_comp: list[int] = [int(tk) for tk in cauda_prompt_lk]
        sobrep_lookup_comp: list[int] = [len(buf_lookup_comp)]

        def _liberar_slot(*, resetar: bool = False) -> None:
            nonlocal estado_liberado
            if estado_liberado:
                return
            with self._cond_slots:
                if estado_liberado:
                    return
                if (resetar or descartar_cache) and not self._fechado:
                    try:
                        self._resetar_estado_slot(estado, salvar_em_ram=False)
                    except Exception:
                        pass
                elif not self._fechado:
                    try:
                        self._materializar_estado_b1_se_pendente(estado)
                        self._sincronizar_ple_ngram_slot(estado)
                    except Exception:
                        pass
                self._liberar_plano_fork_pendente(estado)
                estado.ckpt_pos_pendente = None
                estado.ultimo_acesso = time.monotonic()
                estado.ocupado = False
                estado_liberado = True
                self._cond_slots.notify_all()

        try:
            # 1b. Restaura eventual snapshot Tier 2, Fork H2H, multi-ckpt `16k` ou `ckpt_prompt` ANTES de contabilizar prefix hit (A24).
            if (
                entrada_ram is not None
                or getattr(estado, "fork_h2h_pendente", None) is not None
                or (getattr(estado, "ckpt_pos_pendente", None) is not None and reaproveitados > 0)
                or (estado.usar_ckpt_prompt_pendente and reaproveitados > 0)
            ):
                encerrado_rest = False
                with self._trava_gpu:
                    if self._encerrando or self._fechado:
                        encerrado_rest = True
                    else:
                        slot_corrompido = True
                        if entrada_ram is not None:
                            estado.usar_ckpt_prompt_pendente = False
                            estado.ckpt_pos_pendente = None
                            self._liberar_plano_fork_pendente(estado)
                            if not self._restaurar_slot_de_ram(estado, entrada_ram):
                                # A22: entrada expulsa antes da cópia Tier 2 -> recua para miss limpo.
                                reaproveitados = 0
                        elif getattr(estado, "fork_h2h_pendente", None) is not None:
                            estado.usar_ckpt_prompt_pendente = False
                            estado.ckpt_pos_pendente = None
                            if not self._executar_fork_h2h(estado):
                                reaproveitados = 0
                        elif getattr(estado, "ckpt_pos_pendente", None) is not None and reaproveitados > 0:
                            if not self._restaurar_ckpt_multi_slot(estado, int(estado.ckpt_pos_pendente)):
                                self._resetar_estado_slot(estado, salvar_em_ram=False)
                                reaproveitados = 0
                        elif estado.usar_ckpt_prompt_pendente and reaproveitados > 0:
                            self._restaurar_ckpt_prompt_slot(estado)
                        slot_corrompido = False
                if encerrado_rest:
                    _liberar_slot(resetar=False)
                    yield {"tipo": "erro", "mensagem": "MotorQwen4MI300 shutting down"}
                    return

            with self._cond_slots:
                if reaproveitados > 0:
                    self._total_prefix_hits += 1
                    self._total_tokens_reaproveitados = getattr(self, "_total_tokens_reaproveitados", 0) + reaproveitados
                evento_inicio = {
                    "tipo": "inicio",
                    "id": id_req,
                    "tokens_entrada": n_entrada,
                    "tokens_reaproveitados": reaproveitados,
                    "cache_radix": self._metricas_cache_radix(),
                }

            yield evento_inicio

            if self._encerrando or self._fechado:
                _liberar_slot(resetar=False)
                yield {"tipo": "erro", "mensagem": "MotorQwen4MI300 shutting down"}
                return

            # 2. Executa prefill sob `_trava_gpu` e libera a trava ANTES de emitir eventos de streaming.
            encerrado = False
            x_d_raiz: Any = None
            mixed_d1_raiz: Any = None
            with self._trava_gpu:
                if self._encerrando or self._fechado:
                    encerrado = True
                else:
                    slot_corrompido = True
                    if entrada_ram is None and reaproveitados == 0:
                        self._resetar_estado_slot(estado, salvar_em_ram=True)

                    embeddings_mm = EmbeddingsPrompt.da_parte_nova(
                        getattr(self, "_torre_visual", None),
                        getattr(self, "_cfg_visao", None),
                        self.pesos_gpu["model.embed_tokens.weight"],
                        prompt_ids,
                        reaproveitados,
                        midias_prep.midias_imagens if midias_prep is not None else (),
                        midias_prep.midias_videos if midias_prep is not None else (),
                    )

                    cfg_mrope = getattr(self, "_cfg_visao", None)
                    res_pre = self._executar_prefill_slot(
                        estado,
                        prompt_ids,
                        reaproveitados,
                        conversa_uid=conversa_uid,
                        inputs_embeds=embeddings_mm,
                        posicoes_mrope_3d=pos_mrope_3d,
                        mrope_delta=mrope_delta,
                        mrope_section=cfg_mrope.mrope_section if cfg_mrope is not None else (11, 11, 10),
                        mrope_interleaved=cfg_mrope.mrope_interleaved if cfg_mrope is not None else True,
                        resetar_sempre=resetar_sempre,
                        digest_midia=digest_midia,
                        faixas_midias=midias_prep.faixas_midias if midias_prep is not None else (),
                    )
                    estado.digest_midia = digest_midia
                    estado.mrope_delta = mrope_delta
                    self.torch.cuda.synchronize()

                    greedy_tok_pre = int(res_pre["greedy_token"])
                    if controle is not None and max_tokens > 0:
                        tok_atual = controle.escolher(
                            res_pre["logits_ultimo"][0],
                            temperatura=temperatura,
                            top_p=top_p,
                            top_k=top_k,
                            min_p=min_p,
                            presence_penalty=presence_penalty,
                        )
                    else:
                        tok_atual = (
                            greedy_tok_pre
                            if temperatura <= 0.0
                            else self._amostrar_logits(
                                res_pre["logits_ultimo"][0], temperatura, top_p, top_k=top_k, min_p=min_p
                            )
                        )
                    x_d_raiz = res_pre.get("x_d_ultimo")
                    mixed_d1_raiz = res_pre.get("mixed_d_ultimo")
                    drafts_base = [int(d) for d in (res_pre.get("draft_tokens") or [])]
                    drafts_lk = self._consultar_lookup(estado, tok_atual)
                    if tok_atual != greedy_tok_pre:
                        drafts = drafts_lk if drafts_lk is not None else []
                        if estado.h_alvo_ultimo is not None and n_entrada > 0:
                            estado.draft_pos_sinc = n_entrada - 1
                            estado.draft_pendente_x = [estado.h_alvo_ultimo.detach().clone()]
                            estado.draft_pendente_ids = [int(tok_atual)]
                            x_d_raiz = None
                            mixed_d1_raiz = None
                    else:
                        drafts = drafts_lk if drafts_lk is not None else drafts_base
                    if max_tokens > 0:
                        self._inicializar_presenca_slot_gpu(
                            estado.slot_id,
                            tok_atual,
                            presence_penalty=presence_penalty,
                        )
                    slot_corrompido = False

            if encerrado:
                _liberar_slot(resetar=False)
                yield {"tipo": "erro", "mensagem": "MotorQwen4MI300 shutting down"}
                return

            yield {
                "tipo": "fase",
                "fase": "lendo",
                "progresso": 1.0,
                "consumidos": n_entrada,
                "base": reaproveitados,
            }
            t_primeiro = time.monotonic()
            yield {"tipo": "fase", "fase": "gerando"}

            decod = _DecodificadorIncremental(self.tokenizador, parar)
            gerados: list[int] = []
            gerados_unicos: set[int] = set()
            pos_atual = n_entrada
            passos_mtp = 0
            tokens_mtp = 0
            passos_lookup_t8 = 0
            tokens_aceitos_lookup_t8 = 0
            motivo_fim = "max_tokens"
            parou = max_tokens <= 0

            if not parou:
                if controle is not None and (lp_tokens := controle.drenar_logprobs()):
                    yield {"tipo": "logprobs", "tokens": lp_tokens}
                if parar_em_eos and tok_atual in self.eos_ids:
                    motivo_fim = "fim_turno"
                    parou = True
                else:
                    gerados.append(tok_atual)
                    if presence_penalty != 0.0:
                        gerados_unicos.add(int(tok_atual))
                    delta, parou_seq = decod.adicionar_token(tok_atual)
                    if delta:
                        toks_tok = int(getattr(decod, "ultimos_tokens_emitidos", 1)) or 1
                        yield {"tipo": "texto", "delta": delta, "tokens": toks_tok}
                    if parou_seq:
                        motivo_fim = "parada"
                        parou = True
                    elif len(gerados) >= max_tokens or pos_atual + T_PASSO_MTP > self.contexto_max:
                        motivo_fim = "max_tokens"
                        parou = True

            # 3. Decode: adquire `_trava_gpu` somente durante cada passo na GPU, liberando antes dos `yield`s (A15).
            while not parou:
                if self._encerrando or self._fechado:
                    _liberar_slot(resetar=False)
                    yield {"tipo": "erro", "mensagem": "MotorQwen4MI300 shutting down"}
                    return

                restantes = max_tokens - len(gerados)
                encerrado = False
                with self._trava_gpu:
                    if self._encerrando or self._fechado:
                        encerrado = True
                    else:
                        slot_corrompido = True
                        usou_caminho_especial = False
                        prox_drafts: list[int] = []

                        passo_unico = controle is not None and controle.exige_passo_unico(MARGEM_PASSO_UNICO_QWEN4)
                        if passo_unico:
                            novos_toks = [
                                self._executar_passo_controlado(
                                    estado,
                                    controle,
                                    tok_atual=tok_atual,
                                    pos_atual=pos_atual,
                                    temperatura=temperatura,
                                    top_p=top_p,
                                    top_k=top_k,
                                    min_p=min_p,
                                    presence_penalty=presence_penalty,
                                    buf_lookup_comp=buf_lookup_comp,
                                    sobrep_lookup_comp=sobrep_lookup_comp,
                                )
                            ]
                            aceitos = 1
                            x_d_raiz = mixed_d1_raiz = None
                            usou_caminho_especial = True

                        # 3A. Prioridade 1: `T = 8` Prompt/Suffix Lookup O(1) (`K = 7`, 0 ms draft GPU — greedy ou Leviathan `δ = 0`).
                        elif (
                            pos_atual + T_PASSO_LOOKUP_T8 <= self.contexto_max
                            and restantes >= LOOKUP_MIN_PROPS_T8
                        ):
                            props_t8 = self._consultar_lookup_t8(estado, tok_atual)
                            if props_t8 is not None and len(props_t8) >= LOOKUP_MIN_PROPS_T8:
                                k_usar = min(
                                    len(props_t8),
                                    LOOKUP_K_MAX_T8,
                                    max(LOOKUP_MIN_PROPS_T8 - 1, restantes - 1),
                                )
                                novos_toks, aceitos, x_d_raiz, mixed_d1_raiz = self._executar_passo_lookup_t8(
                                    estado,
                                    tok_atual=tok_atual,
                                    drafts=props_t8[:k_usar],
                                    pos_atual=pos_atual,
                                    temperatura=temperatura,
                                    top_p=top_p,
                                    top_k=top_k,
                                    min_p=min_p,
                                    presence_penalty=presence_penalty,
                                    tokens_vistos=gerados_unicos if presence_penalty != 0.0 else None,
                                    buf_lookup_comp=buf_lookup_comp,
                                    sobrep_lookup_comp=sobrep_lookup_comp,
                                )
                                self._total_passos_lookup_t8 += 1
                                self._total_tokens_aceitos_lookup_t8 += aceitos
                                passos_lookup_t8 += 1
                                tokens_aceitos_lookup_t8 += aceitos
                                usou_caminho_especial = True

                        # 3B.

                        # 3C. Prioridade 3: Caminho principal `T = 4` MTP3 (greedy ou Leviathan `δ = 0` em `temp > 0`).
                        if not usou_caminho_especial:
                            if len(drafts) != PASSOS_DRAFT_MTP:
                                drafts_lk = self._consultar_lookup(estado, tok_atual)
                                if drafts_lk is not None:
                                    drafts = drafts_lk
                                elif pos_atual + T_PASSO_MTP <= self.contexto_max:
                                    pos_cow_mtp = (
                                        min(pos_atual, max(0, int(estado.draft_pos_sinc)))
                                        if estado.draft_pendente_x
                                        else pos_atual
                                    )
                                    self._garantir_paginas_slot(
                                        estado,
                                        min(pos_atual + T_PASSO_MTP + (PASSOS_DRAFT_MTP - 1), self.contexto_max),
                                        pos_escrita_inicio=pos_cow_mtp,
                                    )
                                    paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
                                    if (x_d_raiz is None or mixed_d1_raiz is None) and estado.draft_pendente_x:
                                        x_d_raiz, mixed_d1_raiz = self._sincronizar_draft_pendente(estado, paginas_gpu)
                                        paginas_gpu = self._alocador_qsa.obter_paginas_gpu(estado)
                                    if x_d_raiz is not None and mixed_d1_raiz is not None:
                                        self._materializar_estado_b1_se_pendente(estado)
                                        t_m = self.torch
                                        with t_m.inference_mode():
                                            self._sincronizar_buf_paginas_slot(estado)
                                            self._buf_x_d_raiz.copy_(x_d_raiz)
                                            self._buf_mixed_d1.copy_(mixed_d1_raiz)
                                            self._enviar_pos_draft_cadeia_b1(
                                                pos_atual,
                                                pos_atual + 1,
                                                mrope_delta=int(estado.mrope_delta),
                                            )
                                            eh_longo_cad = (pos_atual + 2) > LIMIAR_QSA_FLASH_CAUSAL
                                            self._executar_draft_cadeia_rapido(eh_longo_cad)
                                            self._pin_drafts_i32.copy_(self._buf_drafts_out_i32_gpu)
                                            drafts = self._pin_drafts_i32_np[:PASSOS_DRAFT_MTP].tolist()

                            draft_ctx: dict[str, Any] = {}
                            novos_toks, prox_drafts, aceitos = self._executar_passo_decode_mtp3(
                                estado,
                                tok_atual=tok_atual,
                                drafts=drafts,
                                pos_atual=pos_atual,
                                temperatura=temperatura,
                                top_p=top_p,
                                top_k=top_k,
                                min_p=min_p,
                                presence_penalty=presence_penalty,
                                tokens_vistos=gerados_unicos if presence_penalty != 0.0 else None,
                                out_draft_ctx=draft_ctx,
                                buf_lookup_comp=buf_lookup_comp,
                                sobrep_lookup_comp=sobrep_lookup_comp,
                            )
                            x_d_raiz = draft_ctx.get("x_d_ultimo")
                            mixed_d1_raiz = draft_ctx.get("mixed_d1")

                        if not passo_unico:
                            self._total_passos_mtp += 1
                            self._total_tokens_aceitos_mtp += aceitos
                            if controle is not None:
                                controle.observar(novos_toks)
                        slot_corrompido = False

                if encerrado:
                    _liberar_slot(resetar=False)
                    yield {"tipo": "erro", "mensagem": "MotorQwen4MI300 shutting down"}
                    return

                passos_mtp += 1
                tokens_mtp += aceitos
                pos_atual += aceitos

                if controle is not None and (lp_tokens := controle.drenar_logprobs()):
                    yield {"tipo": "logprobs", "tokens": lp_tokens}
                for tk in novos_toks:
                    if parar_em_eos and tk in self.eos_ids:
                        motivo_fim = "fim_turno"
                        parou = True
                        break
                    gerados.append(tk)
                    if presence_penalty != 0.0:
                        gerados_unicos.add(int(tk))
                    delta, parou_seq = decod.adicionar_token(tk)
                    if delta:
                        toks_tok = int(getattr(decod, "ultimos_tokens_emitidos", 1)) or 1
                        yield {"tipo": "texto", "delta": delta, "tokens": toks_tok}
                    if parou_seq:
                        motivo_fim = "parada"
                        parou = True
                        break
                    if len(gerados) >= max_tokens:
                        motivo_fim = "max_tokens"
                        parou = True
                        break

                if not parou and pos_atual + T_PASSO_MTP > self.contexto_max:
                    motivo_fim = "max_tokens"
                    parou = True

                if not parou:
                    tok_atual = novos_toks[-1]
                    drafts = prox_drafts

            if motivo_fim != "parada":
                if hasattr(decod, "finalizar_com_tokens"):
                    resto, toks_pend = decod.finalizar_com_tokens()
                else:
                    resto, toks_pend = decod.finalizar(), 0
                if resto or toks_pend > 0:
                    yield {"tipo": "texto", "delta": resto, "tokens": toks_pend}

            with self._trava_gpu:
                if not self._fechado:
                    self.torch.cuda.synchronize()
                cache_radix_fim = self._metricas_cache_radix()

            t_fim = time.monotonic()
            novos_prompt = n_entrada - reaproveitados
            ttft_s = max(t_primeiro - t_inicio, 1e-6)
            decode_s = max(t_fim - t_primeiro, 1e-6)
            duracao_s = max(t_fim - t_inicio, 1e-6)
            decode_tok_s = (tokens_mtp / decode_s) if tokens_mtp > 0 else (len(gerados) / ttft_s)
            prefill_tok_s = novos_prompt / ttft_s if novos_prompt > 0 else 0.0
            media_mtp = round(tokens_mtp / passos_mtp, 3) if passos_mtp > 0 else 0.0

            if passos_lookup_t8 > 0:
                self._log(
                    f"[engine-q4] req={id_req} tok/s={decode_tok_s:.1f} aceitacao={media_mtp:.2f} "
                    f"(passos_lookup_t8={passos_lookup_t8}, tokens_aceitos_lookup_t8={tokens_aceitos_lookup_t8})"
                )

            _liberar_slot(resetar=False)
            yield {
                "tipo": "fim",
                "motivo": motivo_fim,
                "tokens_entrada": n_entrada,
                "tokens_saida": len(gerados),
                "tokens_saida_ids": list(gerados),
                "latch": {"armado": False},
                "cache_radix": cache_radix_fim,
                "metricas": {
                    "ttft_ms": round(ttft_s * 1000.0, 3),
                    "tok_s": round(decode_tok_s, 3),
                    "decode_tok_s": round(decode_tok_s, 3),
                    "prefill_tok_s": round(prefill_tok_s, 3),
                    "duracao_ms": round(duracao_s * 1000.0, 3),
                    "tempo_por_token_ms": round((decode_s * 1000.0) / tokens_mtp, 3)
                    if tokens_mtp > 0
                    else 0.0,
                    "mtp_aceitacao": media_mtp,
                    "mtp_tokens_por_passo": media_mtp,
                    "passos_mtp": passos_mtp,
                    "passos_lookup_t8": passos_lookup_t8,
                    "tokens_aceitos_lookup_t8": tokens_aceitos_lookup_t8,
                    "lote_medio": 1.0,
                    "slot": estado.slot_id,
                },
            }
        except Exception as exc:
            slot_corrompido = True
            _liberar_slot(resetar=True)
            yield {"tipo": "erro", "mensagem": f"{type(exc).__name__}: {exc}"}
        finally:
            self._acumular_lookup_compartilhado_req(buf_lookup_comp, sobrep_lookup_comp, [], forcar_flush=True)
            _liberar_slot(resetar=slot_corrompido)

    def gerar_ids_brutos(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 64,
        temperatura: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        parar_em_eos: bool = True,
        midias: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Executa prefill + decode `T=4` MTP3 direto sobre IDs de tokens (provas e benchmarks).

        @param prompt_ids Lista não vazia de IDs de entrada.
        @param max_tokens Máximo de tokens novos a gerar.
        @param temperatura Temperatura (`0.0` = greedy MTP3).
        @param top_p Nucleus sampling quando `temperatura > 0`.
        @param parar_em_eos Se True, interrompe ao emitir qualquer EOS.
        @param midias Lista opcional de mídias (`imagem`/`video`/`pdf`) alinhadas aos placeholders em `prompt_ids`.
        @return Dicionário com `tokens_entrada`, `tokens_saida`, `tokens_saida_ids`, `texto`, `ttft_ms`,
                `prefill_tok_s`, `decode_tok_s`, `passos_mtp`, `mtp_tokens_por_passo`, `lote_medio`,
                `duracao_ms` e `latch`.
        @throws ValueError Se `prompt_ids` for vazio ou exceder `contexto_max`.
        @llmdoc Contrato idêntico ao de `MotorStandaloneMI300.gerar_ids_brutos`.
        """
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        max_tokens_v, temperatura_v, top_p_v = _validar_parametros_amostragem(max_tokens, temperatura, top_p)
        top_k_v, min_p_v = _validar_filtros_extras_amostragem(top_k, min_p)
        presence_penalty_v = _validar_presence_penalty(presence_penalty)

        ids_finais = [int(x) for x in prompt_ids]
        prep_mm: EntradaMultimodalPreparada | None = None
        if midias:
            if getattr(self, "_torre_visual", None) is None or getattr(self, "_prep_visao", None) is None:
                raise RuntimeError("Loaded checkpoint has no vision tower enabled to process 'midias'")
            prep_mm = preparar_entrada_multimodal(ids_finais, midias, self._prep_visao)
            ids_finais = prep_mm.prompt_ids

        if len(ids_finais) + T_PASSO_MTP > self.contexto_max:
            raise ValueError(f"prompt ({len(ids_finais)}) exceeds contexto_max ({self.contexto_max})")

        partes_texto: list[str] = []
        evento_fim: dict[str, Any] | None = None
        for ev in self._executar_geracao_interna(
            id_req="prova_ids_q4",
            prompt_ids=ids_finais,
            max_tokens=max_tokens_v,
            temperatura=temperatura_v,
            top_p=top_p_v,
            top_k=top_k_v,
            min_p=min_p_v,
            presence_penalty=presence_penalty_v,
            parar=[],
            parar_em_eos=bool(parar_em_eos),
            resetar_sempre=True,
            midias_prep=prep_mm,
        ):
            if ev.get("tipo") == "erro":
                raise RuntimeError(str(ev.get("mensagem") or "unknown GPU error"))
            if ev.get("tipo") == "texto":
                partes_texto.append(str(ev.get("delta") or ""))
            elif ev.get("tipo") == "fim":
                evento_fim = ev
        if evento_fim is None:
            raise RuntimeError("Qwen4 generation ended without a fim event")
        m = evento_fim["metricas"]
        return {
            "tokens_entrada": evento_fim["tokens_entrada"],
            "tokens_saida": evento_fim["tokens_saida"],
            "tokens_saida_ids": evento_fim.get("tokens_saida_ids", []),
            "texto": "".join(partes_texto),
            "ttft_ms": m["ttft_ms"],
            "prefill_tok_s": m["prefill_tok_s"],
            "decode_tok_s": m["decode_tok_s"],
            "passos_mtp": m["passos_mtp"],
            "mtp_tokens_por_passo": m["mtp_tokens_por_passo"],
            "lote_medio": m.get("lote_medio", 1.0),
            "duracao_ms": m["duracao_ms"],
            "latch": evento_fim.get("latch", {"armado": False}),
        }

    def gerar_streaming_requisicao(
        self,
        requisicao: dict[str, Any],
        *,
        midias: list[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Processa uma requisição IPC completa no protocolo NDJSON de `MotorMI300`.

        @param requisicao Dicionário recebido do socket Unix (`/run/redline/worker-mi300.sock`).
        @param midias Lista opcional de mídias (`imagem`/`video`/`pdf`); quando omitida usa `requisicao.get("midias")`.
        @return Iterador de eventos `inicio`/`fase`/`logprobs`/`texto`/`fim`/`erro`.
        @throws ValueError Se `max_tokens`, `temperatura` ou `top_p` forem inválidos (`NaN`, `Inf`, negativos ou fora da faixa).
        @llmdoc Valida parâmetros de amostragem antes de admitir na GPU (A14), pré-processa mídias em CPU fora da
                trava GPU, respeita `max_tokens=0` e `top_p=0.0` e nunca segura `_trava_gpu` através de `yield` (A15).
                Campos opcionais: `prompt_cru` (texto ou ids, no lugar das mensagens), `sufixo` (preencher o meio),
                `ignorar_eos`, `usar_cache: false` e os de `ControleSaida.do_pedido`. Valor inválido em qualquer um deles
                vira `erro` com `pedido_invalido` antes da fila da GPU. Sem os campos de controle, `controle` é `None` e o
                pedido segue o decode especulativo de sempre; só com `orcamento_raciocinio`, sai dele apenas perto do limite.
        """
        id_req = str(requisicao.get("id") or "req_qwen4_mi300")
        mensagens = requisicao.get("mensagens") or []
        sistema = str(requisicao.get("sistema") or "")
        ferramentas = requisicao.get("ferramentas")
        variaveis = requisicao.get("variaveis_template")
        prefixo_forcado = str(requisicao.get("prefixo_forcado") or "")
        midias_req = midias if midias is not None else (requisicao.get("midias") or None)
        max_tokens_bruto = requisicao.get("max_tokens")
        temp_bruta = requisicao.get("temperatura")
        top_p_bruto = requisicao.get("top_p")
        top_k_bruto = requisicao.get("top_k")
        min_p_bruto = requisicao.get("min_p")
        pp_bruto = requisicao.get("presence_penalty")
        raciocinio_req = not prefixo_forcado and bool(
            (
                variaveis.get("enable_thinking", False)
                or ("reasoning_effort" in variaveis and variaveis.get("enable_thinking") is not False)
            )
            if isinstance(variaveis, dict)
            else False
        )
        max_tokens, temperatura, top_p = _validar_parametros_amostragem(
            16384 if max_tokens_bruto is None else max_tokens_bruto,
            (1.0 if raciocinio_req else 0.7) if temp_bruta is None else temp_bruta,
            (0.95 if raciocinio_req else 0.80) if top_p_bruto is None else top_p_bruto,
        )
        top_k, min_p = _validar_filtros_extras_amostragem(
            20 if top_k_bruto is None else top_k_bruto,
            0.0 if min_p_bruto is None else min_p_bruto,
        )
        presence_penalty = (
            _resolver_presence_penalty_padrao_env(raciocinio_ativo=raciocinio_req)
            if pp_bruto is None
            else _validar_presence_penalty(pp_bruto)
        )
        parar = [str(p) for p in (requisicao.get("parar") or []) if p]
        prompt_cru = requisicao.get("prompt_cru")
        sufixo = requisicao.get("sufixo")
        ignorar_eos = requisicao.get("ignorar_eos")
        usar_cache = requisicao.get("usar_cache")

        def _iter_eventos() -> Iterator[dict[str, Any]]:
            eh_cru = prompt_cru is not None or sufixo is not None
            if not eh_cru:
                prompt_ids = self.formatar_prompt_ids(
                    mensagens,
                    sistema=sistema,
                    ferramentas=ferramentas,
                    variaveis_template=variaveis,
                    prefixo_forcado=prefixo_forcado,
                    midias=midias_req,
                )
            try:
                for nome, valor in (("ignore_eos", ignorar_eos), ("cache_prompt", usar_cache)):
                    if valor is not None and not isinstance(valor, bool):
                        raise ValueError(f"{nome} must be a boolean")
                if eh_cru:
                    if mensagens or sistema or ferramentas or prefixo_forcado or midias_req:
                        raise ValueError("a raw prompt cannot be combined with messages, tools or media")
                    prompt_ids = codificar_prompt_cru(self._formato_conversa, prompt_cru, sufixo, vocab=VOCAB_QWEN4)
                    if sufixo is not None and not ignorar_eos:
                        parar.extend(MARCADORES_FIM_PREENCHIMENTO_QWEN)
                controle = criar_controle_saida(requisicao, prompt_ids, self._vocabulario_controle)
            except ValueError as exc:
                yield {"tipo": "erro", "mensagem": str(exc), "pedido_invalido": True}
                return

            prep_mm: EntradaMultimodalPreparada | None = None
            if midias_req:
                if getattr(self, "_torre_visual", None) is None or getattr(self, "_prep_visao", None) is None:
                    yield {
                        "tipo": "erro",
                        "mensagem": "Loaded checkpoint has no vision tower enabled for multimodal inputs",
                        "pedido_invalido": True,
                    }
                    return
                pool_prep = self._pool_prep
                try:
                    prep_mm = pool_prep.tokenizar_async(
                        preparar_entrada_multimodal,
                        prompt_ids,
                        ordenar_midias_qwen4(mensagens, midias_req),
                        self._prep_visao,
                    ).result()
                    prompt_ids = prep_mm.prompt_ids
                except (ValueError, TypeError) as exc:
                    yield {"tipo": "erro", "mensagem": str(exc), "pedido_invalido": True}
                    return
                except Exception as exc:
                    yield {"tipo": "erro", "mensagem": f"{type(exc).__name__}: {exc}"}
                    return

            n_entrada = len(prompt_ids)
            if n_entrada <= 0:
                yield {"tipo": "erro", "mensagem": "empty prompt after tokenization", "pedido_invalido": True}
                return
            if n_entrada + T_PASSO_MTP > self.contexto_max:
                yield {
                    "tipo": "erro",
                    "mensagem": f"prompt ({n_entrada} tokens) exceeds maximum context ({self.contexto_max})",
                    "pedido_invalido": True,
                }
                return
            max_tok_efetivo = min(max_tokens, self.contexto_max - n_entrada)
            if controle is not None:
                controle.iniciar_prompt(prompt_ids)

            for ev in self._executar_geracao_interna(
                id_req=id_req,
                prompt_ids=prompt_ids,
                max_tokens=max_tok_efetivo,
                temperatura=temperatura,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                parar=parar,
                parar_em_eos=not ignorar_eos,
                resetar_sempre=usar_cache is False,
                midias_prep=prep_mm,
                controle=controle,
                descartar_cache=usar_cache is False,
                leitura_fixa=controle is not None and requisicao.get("semente") is not None,
            ):
                if ev.get("tipo") == "fim":
                    yield {k: v for k, v in ev.items() if k not in ("tokens_saida_ids", "latch")}
                else:
                    yield ev

        return _iter_eventos()

    def _metricas_cache_radix(self) -> dict[str, Any]:
        """Monta snapshot de telemetria do pool paginado QSA, Tier 2 RAM, recursos host, `T=8` Lookup e Tree `M=16`.

        @return Dicionário compatível com o campo `cache_radix` de `MotorMI300`.
        @llmdoc Reportado nos eventos `inicio`, `fim` e na ação `estado` do worker IPC.
        """
        media_mtp = (
            round(self._total_tokens_aceitos_mtp / self._total_passos_mtp, 3)
            if self._total_passos_mtp > 0
            else 0.0
        )
        media_t8 = (
            round(self._total_tokens_aceitos_lookup_t8 / self._total_passos_lookup_t8, 3)
            if self._total_passos_lookup_t8 > 0
            else 0.0
        )
        suf_spec = (
            "dflash2"
            if getattr(self, "_usar_dflash2", False)
            else ("t8_m16_mtp3")
        )
        media_df = (
            round(self._total_tokens_aceitos_dflash2 / self._total_passos_dflash2, 3)
            if getattr(self, "_total_passos_dflash2", 0) > 0
            else 0.0
        )
        return {
            "modo": f"qwen4_continuous_batch_paginado_{self.vagas}x{self.contexto_max // 1024}k_{suf_spec}",
            "arquitetura": "qwen4_moe",
            "pid_worker": os.getpid(),
            "vagas": self.vagas,
            "vagas_ocupadas": sum(1 for s in self._slots if s.ocupado),
            "posicoes_por_vaga": [len(s.tokens_em_cache) for s in self._slots],
            "em_curso_gpu": getattr(self, "_em_curso_gpu", 0),
            "buckets_lote": list(getattr(self, "_buckets_lote", (1,))),
            "passos_por_bucket": dict(getattr(self, "_passos_por_bucket", {})),
            "paginas_usadas": self._alocador_qsa.paginas_usadas,
            "paginas_livres": self._alocador_qsa.paginas_livres,
            "paginas_em_quarentena": int(getattr(self._alocador_qsa, "paginas_em_quarentena", 0)),
            "paginas_compartilhadas_total": int(getattr(self._alocador_qsa, "paginas_compartilhadas_total", 0)),
            "paginas_totais": self._alocador_qsa.total_paginas,
            "teto_paginas_qsa": getattr(self, "_teto_paginas_qsa", PAGINAS_POOL_QSA_TETO),
            "raw_key_cauda_por_slot": True,
            "tokens_em_cache": sum(len(s.tokens_em_cache) for s in self._slots),
            "tokens_reaproveitados_total": getattr(self, "_total_tokens_reaproveitados", 0),
            "forks_h2h_total": getattr(self, "_total_forks_h2h", 0),
            "tokens_fork_h2h_total": getattr(self, "_total_tokens_fork_h2h", 0),
            "ckpts_multi_hits": getattr(self, "_total_ckpts_multi_hits", 0),
            "ckpts_multi_ativos": sum(len(getattr(s, "ckpts_prefixo", {})) for s in self._slots),
            "pool_ckpts_gdn": (
                self._pool_ckpts_gdn.metricas()
            ),
            "contexto_max": self.contexto_max,
            "mtp_ativo": True,
            "mtp_drafts": PASSOS_DRAFT_MTP,
            "mtp_tokens_por_passo": media_mtp,
            "dflash2_ativo": bool(getattr(self, "_usar_dflash2", False)),
            "dflash2_verificador": "bloco",
            "dflash2_camadas_tap": list(getattr(self, "_dflash2_camadas", ())),
            "passos_dflash2": int(getattr(self, "_total_passos_dflash2", 0)),
            "tokens_aceitos_dflash2": int(getattr(self, "_total_tokens_aceitos_dflash2", 0)),
            "media_aceitos_dflash2": media_df,
            "dflash2_al_min": float(getattr(self, "_dflash2_al_min", DFLASH2_AL_MIN_QWEN4_PADRAO)),
            "dflash2_histerese_passos_min": int(
                getattr(self, "_dflash2_histerese_passos_min", DFLASH2_HISTERESE_PASSOS_MIN_PADRAO)
            ),
            "passos_dflash2_rebaixado_histerese": int(
                getattr(self, "_total_passos_dflash2_rebaixado_histerese", 0)
            ),
            "slots_dflash2_rebaixados_histerese": int(
                getattr(self, "_total_slots_dflash2_rebaixados_histerese", 0)
            ),
            "dflash2_rehabilitar_cooldown_base": int(getattr(self, "_dflash2_rehabilitar_cooldown_base", 0)),
            "dflash2_rehabilitar_sonda_passos": int(
                getattr(self, "_dflash2_rehabilitar_sonda_passos", DFLASH2_REHABILITAR_SONDA_PASSOS_PADRAO)
            ),
            "repromocoes_dflash2": int(getattr(self, "_total_repromocoes_dflash2", 0)),
            "repromocoes_dflash2_sucesso": int(getattr(self, "_total_repromocoes_dflash2_sucesso", 0)),
            "taps_ressinc_dflash2": int(getattr(self, "_total_taps_ressinc_dflash2", 0)),
            "rewinds_dflash2": int(getattr(self, "_total_rewinds_dflash2", 0)),
            "reativacoes_curtas_dflash2": int(getattr(self, "_total_reativacoes_curtas_dflash2", 0)),
            "dflash2_min_novos_reativar": int(
                getattr(self, "_dflash2_min_novos_reativar", DFLASH2_MIN_NOVOS_REATIVAR_PADRAO)
            ),
            "passos_overlap_dflash2": int(getattr(self, "_passos_overlap_dflash2", 0)),
            "decode_aux_ativo": True,
            "lm_head_poda2_ativo": True,
            "lm_head_poda2_max_l": int(getattr(self, "_lm_head_poda2_max_l", MAX_L_DEC)),
            "hip_graph_ativo": True,
            "grafos_capturados_target": len(self._grafos_target),
            "grafos_capturados_draft": len(self._grafos_draft_sync) + len(self._grafos_draft_cadeia),
            "grafos_capturados_lote_target": len(getattr(self, "_grafos_target_lote", {})),
            "grafos_capturados_lote_draft": len(getattr(self, "_grafos_draft_lote", {})),
            "grafos_megagrafo_lote": len(getattr(self, "_grafos_megagrafo_lote", {})),
            "grafos_megagrafo_b1_temp": len(getattr(self, "_grafos_megagrafo_b1_temp", {})),
            "grafos_megagrafo_lote_temp": len(getattr(self, "_grafos_megagrafo_lote_temp", {})),
            "passos_megagrafo_lote": int(getattr(self, "_passos_megagrafo_lote", 0)),
            "passos_megagrafo_b1_temp": int(getattr(self, "_passos_megagrafo_b1_temp", 0)),
            "passos_megagrafo_lote_temp": int(getattr(self, "_passos_megagrafo_lote_temp", 0)),
            "megagrafo_lote_habilitado": True,
            "megagrafo_temp_habilitado": True,
            "overlap_host_lote_habilitado": True,
            "passos_overlap_host_lote": int(getattr(self, "_passos_overlap_host_lote", 0)),
            "passos_overlap_host_b1": int(getattr(self, "_passos_overlap_host_b1", 0)),
            "lookup_hits": self._total_lookup_hits,
            "passos_lookup_t8": self._total_passos_lookup_t8,
            "tokens_aceitos_lookup_t8": self._total_tokens_aceitos_lookup_t8,
            "media_aceitos_lookup_t8": media_t8,
            "acertos_prefixo": self._total_prefix_hits,
            "restauracoes_tier2_ram": self._total_tier2_restores,
            "total_requisicoes": self._total_requisicoes,
            "ple_hbm3_gib": round(self.tabela_ple_gpu.numel() / 1024**3, 2),
            "recursos_host": self._perfil_host.para_dict(),
            "carga_shards": dict(self._metricas_carga_shards),
            "cache_tier2_ram": self._cache_ram.metricas(),
            "preprocessamento_cpu": self._pool_prep.metricas(),
            "lookup_compartilhado": (
                self._lookup_compartilhado.metricas() if self._lookup_compartilhado is not None else {"habilitado": False}
            ),
            "multimodal": {
                "ativo": getattr(self, "_torre_visual", None) is not None,
                "imagens": True,
                "videos": True,
                "pdf_visual": True,
                "audio": False,
            },
        }

    def fechar(self) -> None:
        """Encerra o escalonador contínuo, pools CPU, cache Tier 2 RAM e índices nativos de Lookup sem vazamentos.

        @return None
        @llmdoc Sinaliza `_encerrando = True`, acorda e aguarda `_thread_escalonador` terminar antes de liberar
                grafos HIP, pools CPU e cache Tier 2 RAM; seguro para chamada repetida.
        """
        self._encerrando = True
        cond_esc = getattr(self, "_cond_escalonador", None)
        if cond_esc is not None:
            with cond_esc:
                cond_esc.notify_all()
        th_esc = getattr(self, "_thread_escalonador", None)
        if th_esc is not None and th_esc.is_alive() and th_esc is not threading.current_thread():
            th_esc.join(timeout=15.0)
        with self._cond_slots:
            self._cond_slots.notify_all()
            if self._fechado:
                return
            self._fechado = True
            self._grafos_target.clear()
            self._grafos_draft_sync.clear()
            self._grafos_draft_cadeia.clear()
            if getattr(self, "_grafos_megagrafo_b1", None) is not None:
                self._grafos_megagrafo_b1.clear()
            if getattr(self, "_grafos_megagrafo_b1_temp", None) is not None:
                self._grafos_megagrafo_b1_temp.clear()
            if getattr(self, "_grafos_target_lote", None) is not None:
                self._grafos_target_lote.clear()
            if getattr(self, "_grafos_draft_lote", None) is not None:
                self._grafos_draft_lote.clear()
            if getattr(self, "_grafos_megagrafo_lote", None) is not None:
                self._grafos_megagrafo_lote.clear()
            if getattr(self, "_grafos_megagrafo_lote_temp", None) is not None:
                self._grafos_megagrafo_lote_temp.clear()
            if getattr(self, "_grafos_megagrafo_dflash2_b1", None) is not None:
                self._grafos_megagrafo_dflash2_b1.clear()
            if getattr(self, "_grafos_megagrafo_dflash2_lote", None) is not None:
                self._grafos_megagrafo_dflash2_lote.clear()
            if getattr(self, "_bufs_lookup_verif_gpu", None) is not None:
                self._bufs_lookup_verif_gpu.clear()
            self._hist_lookup_verif_gpu = None
            if getattr(self, "_dflash2_taps_pend_slots", None) is not None:
                self._dflash2_taps_pend_slots.clear()
            for st in self._slots:
                st.draft_pendente_x.clear()
                st.draft_pendente_ids.clear()
                st.h_alvo_ultimo = None
                self._liberar_plano_fork_pendente(st)
                self._liberar_ckpts_multi_slot(st)
                if st.lookup_handle:
                    try:
                        self._lib_lookup.mk_lookup_destruir(st.lookup_handle)
                    finally:
                        st.lookup_handle = None
        try:
            self._pool_ckpts_gdn.limpar()
        except Exception:
            pass
        try:
            self._pool_prep.fechar(wait=True)
        except Exception:
            pass
        try:
            if getattr(self, "_lookup_compartilhado", None) is not None:
                self._lookup_compartilhado.fechar(wait=True)
        except Exception:
            pass
        try:
            aloc = self._alocador_qsa
            if hasattr(aloc, "drenar_quarentena"):
                aloc.drenar_quarentena(forcar_sync=True)
        except Exception:
            pass
        try:
            anel_stg = getattr(self, "_staging_estados_tier2_gpu", None)
            if anel_stg:
                for stg in anel_stg:
                    ev_s = stg.get("evento_d2h")
                    if ev_s is not None and callable(getattr(ev_s, "synchronize", None)):
                        ev_s.synchronize()
                anel_stg.clear()
        except Exception:
            pass
        try:
            if hasattr(self._cache_ram, "fechar"):
                self._cache_ram.fechar()
            self._cache_ram.limpar()
        except Exception:
            pass
